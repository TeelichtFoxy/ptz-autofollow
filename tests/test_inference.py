import asyncio
import io
import os
import pickle
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from unittest.mock import Mock

from fastapi import HTTPException
import cv2
import numpy as np

import app
import cuda_worker
from cuda_inference import CudaWorkerNet
from yolo_filter import YoloScoreFilter, load_native_filter


class InferenceDeviceTests(unittest.TestCase):
    def test_worker_process_limits_cuda_visibility_to_selected_uuid(self):
        gpu = "GPU-12345678-1234-1234-1234-123456789abc"
        process = Mock()
        process.poll.return_value = 0
        with patch("cuda_inference.subprocess.Popen", return_value=process) as popen:
            worker = CudaWorkerNet("worker.exe", "model.onnx", 0, visible_device=gpu)
            try:
                self.assertEqual(popen.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], gpu)
            finally:
                worker.close()

    def test_windows_worker_maps_selected_nvidia_index_to_physical_uuid(self):
        gpu = "GPU-12345678-1234-1234-1234-123456789abc"
        worker_path = Path("worker.exe")
        model_path = Path("model.onnx")
        created = []

        class FakeWorker:
            def __init__(self, executable, model, device_index, visible_device=None):
                created.append((executable, model, device_index, visible_device))

            def close(self):
                pass

        detector = app.Detector()
        with (
            patch.object(app.sys, "platform", "win32"),
            patch.object(app, "inference_device", "cuda:1"),
            patch.object(app, "ensure_inference_device_available"),
            patch.object(app, "load_model_file", return_value=model_path),
            patch.object(app, "cuda_worker_path", return_value=worker_path),
            patch.object(app, "CudaWorkerNet", FakeWorker),
            patch.object(app, "nvidia_devices", return_value=[
                {"index": "1", "name": "RTX", "uuid": gpu},
            ]),
        ):
            detector.ensure_models("full_body", "yolo11n")
        self.assertEqual(created, [(worker_path, model_path, 0, gpu)])

    def test_native_size_detection_skips_redundant_resize(self):
        frame = np.random.default_rng(42).integers(
            0, 256, (480, 640, 3), dtype=np.uint8
        )
        face_detector = SimpleNamespace(
            setInputSize=Mock(),
            detect=Mock(return_value=(None, np.array([[10, 20, 30, 40]], dtype=np.float32))),
        )
        net = SimpleNamespace(
            setInput=Mock(),
            forward=Mock(return_value=np.zeros((1, 84, 1), dtype=np.float32)),
        )
        detector = SimpleNamespace(
            ensure_models=Mock(),
            face_detector=face_detector,
            person_net=net,
            yolo_score_filter=SimpleNamespace(select=lambda _predictions: []),
        )
        with patch("app.cv2.resize", wraps=cv2.resize) as resize:
            self.assertEqual(app._detect_targets(frame, "face", "yolo11n", detector), [
                (10, 20, 30, 40)
            ])
            self.assertEqual(app._detect_targets(frame, "full_body", "yolo11n", detector), [])
            resize.assert_not_called()
        np.testing.assert_array_equal(face_detector.detect.call_args.args[0], frame)
        padded = cv2.copyMakeBorder(
            frame, 80, 80, 0, 0, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        expected = cv2.dnn.blobFromImage(padded, 1 / 255.0, (640, 640), swapRB=True)
        np.testing.assert_array_equal(net.setInput.call_args.args[0], expected)

    def test_source_app_uses_numpy_if_rust_library_is_missing(self):
        with patch.object(sys, "frozen", False, create=True), self.assertLogs(
            "uvicorn.error", level="INFO"
        ):
            result = load_native_filter.__wrapped__(
                lambda _path: Path("/not-present/accelerator")
            )
        self.assertIsNone(result)

    def test_packaged_app_reports_a_missing_rust_library(self):
        with patch.object(sys, "frozen", True, create=True):
            with self.assertRaisesRegex(RuntimeError, "Rust-YOLO-Beschleunigung fehlt"):
                load_native_filter.__wrapped__(lambda _path: Path("/not-present/accelerator"))

    def test_yolo_score_filter_matches_scalar_threshold_and_fallback(self):
        scores = np.array([
            0, np.nextafter(np.float32(0.35), np.float32(0)),
            np.float32(0.35), np.nextafter(np.float32(0.35), np.float32(1)),
            0.9, np.nan, np.inf, -np.inf,
        ], dtype=np.float32)
        raw = np.zeros((1, 84, len(scores)), dtype=np.float32)
        raw[0, 4] = scores
        predictions = raw[0].T
        expected = [
            index for index, prediction in enumerate(predictions)
            if not float(prediction[4]) < 0.35
        ]
        native_filter = YoloScoreFilter(app.resource_path)
        if native_filter.native is not None:
            self.assertEqual(native_filter.select(predictions).tolist(), expected)
            self.assertEqual(native_filter.select(np.ascontiguousarray(predictions)).tolist(), expected)
            self.assertEqual(native_filter.select(predictions.astype(np.float64)).tolist(), expected)
        with patch("yolo_filter.load_native_filter", return_value=None):
            fallback = YoloScoreFilter(app.resource_path)
        self.assertEqual(fallback.select(predictions).tolist(), expected)
        self.assertEqual(
            fallback.select(np.ascontiguousarray(predictions)).tolist(), expected
        )
        self.assertEqual(fallback.select(predictions.astype(np.float64)).tolist(), expected)
        self.assertEqual(list(fallback.select(predictions[:0])), [])

    def test_yolo_rust_and_fallback_preserve_detected_boxes(self):
        raw = np.zeros((1, 84, 8400), dtype=np.float32)
        raw[0, :5, 0] = [320, 320, 120, 240, 0.9]
        raw[0, :5, 1] = [322, 320, 120, 240, 0.8]
        raw[0, :5, 2] = [100, 160, 80, 120, 0.6]
        net = SimpleNamespace(setInput=Mock(), forward=Mock(return_value=raw))
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        native_filter = YoloScoreFilter(app.resource_path)
        if native_filter.native is None:
            if os.environ.get("PTZ_REQUIRE_RUST") == "1":
                self.fail("Rust-YOLO-Bibliothek ist nicht gebaut")
            self.skipTest("Rust-YOLO-Bibliothek ist nicht gebaut")
        with patch("yolo_filter.load_native_filter", return_value=None):
            fallback = YoloScoreFilter(app.resource_path)
        scalar = SimpleNamespace(select=lambda predictions: [
            index for index, prediction in enumerate(predictions)
            if not float(prediction[4]) < 0.35
        ])
        for mode in ("full_body", "upper_body"):
            results = []
            for score_filter in (scalar, fallback, native_filter):
                detector = SimpleNamespace(
                    ensure_models=Mock(), person_net=net, yolo_score_filter=score_filter
                )
                results.append(app._detect_targets(frame, mode, "yolo11n", detector))
            self.assertEqual(len(results[0]), 2)
            self.assertEqual(results[0], results[1])
            self.assertEqual(results[0], results[2])

    def test_native_filter_handles_varying_sizes_and_many_candidates(self):
        score_filter = YoloScoreFilter(app.resource_path)
        if score_filter.native is None:
            if os.environ.get("PTZ_REQUIRE_RUST") == "1":
                self.fail("Rust-YOLO-Bibliothek ist nicht gebaut")
            self.skipTest("Rust-YOLO-Bibliothek ist nicht gebaut")
        random = np.random.default_rng(42)
        for size in (0, 1, 8400, 5, 8500):
            with self.subTest(size=size):
                raw = np.zeros((1, 84, size), dtype=np.float32)
                raw[0, 4] = random.random(size, dtype=np.float32)
                predictions = raw[0].T
                expected = [
                    index for index, value in enumerate(predictions[:, 4])
                    if not float(value) < 0.35
                ]
                self.assertEqual(score_filter.select(predictions).tolist(), expected)

    def test_cuda_request_timeout_also_bounds_a_blocked_write(self):
        popen = subprocess.Popen
        program = (
            "import os, pickle, socket, struct, sys, time; "
            "port = int(sys.argv[sys.argv.index('--ipc-port') + 1]); "
            "s = socket.create_connection(('127.0.0.1', port)); "
            "s.sendall(bytes.fromhex(os.environ['PTZ_CUDA_IPC_TOKEN'])); "
            "data = pickle.dumps({'outputs': ['predictions']}); "
            "s.sendall(struct.pack('!Q', len(data)) + data); time.sleep(30)"
        )

        def start_worker(args, **kwargs):
            return popen([sys.executable, "-u", "-c", program, *args[1:]], **kwargs)

        finished = threading.Event()
        errors = []
        with patch("cuda_inference.subprocess.Popen", side_effect=start_worker):
            net = CudaWorkerNet("worker", "model.onnx", 0)
            thread = None
            try:
                net.getUnconnectedOutLayersNames()
                net.setInput(np.ones((1, 3, 640, 640), dtype=np.float32))

                def forward():
                    try:
                        net.forward()
                    except RuntimeError as exc:
                        errors.append(str(exc))
                    finally:
                        finished.set()

                with patch("cuda_inference.CUDA_REQUEST_TIMEOUT_SECONDS", 0.2):
                    thread = threading.Thread(target=forward, daemon=True)
                    thread.start()
                    self.assertTrue(finished.wait(timeout=2), "write did not time out")
                    self.assertTrue(errors)
                    self.assertTrue(net.closed.is_set())
                    self.assertIsNotNone(net.process.poll())
            finally:
                net.close()
                if thread is not None:
                    thread.join(timeout=3)
                    self.assertFalse(thread.is_alive())

    def test_closing_cuda_worker_interrupts_a_pending_response(self):
        popen = subprocess.Popen
        program = (
            "import os, pickle, socket, struct, sys, time; "
            "port = int(sys.argv[sys.argv.index('--ipc-port') + 1]); "
            "s = socket.create_connection(('127.0.0.1', port)); "
            "s.sendall(bytes.fromhex(os.environ['PTZ_CUDA_IPC_TOKEN'])); "
            "data = pickle.dumps({'outputs': ['predictions']}); "
            "s.sendall(struct.pack('!Q', len(data)) + data); "
            "s.recv(1024); time.sleep(30)"
        )

        def start_worker(args, **kwargs):
            return popen([sys.executable, "-u", "-c", program, *args[1:]], **kwargs)

        errors = []
        with patch("cuda_inference.subprocess.Popen", side_effect=start_worker):
            net = CudaWorkerNet("worker", "model.onnx", 0)
            thread = None
            try:
                net.getUnconnectedOutLayersNames()
                net.setInput(np.ones((1, 3), dtype=np.float32))
                receiving = threading.Event()
                receive = net._receive

                def notify_receive(deadline):
                    receiving.set()
                    return receive(deadline)

                def forward():
                    try:
                        net.forward()
                    except RuntimeError as exc:
                        errors.append(str(exc))

                with patch.object(net, "_receive", side_effect=notify_receive):
                    thread = threading.Thread(target=forward, daemon=True)
                    thread.start()
                    self.assertTrue(receiving.wait(timeout=2))
                    net.close()
                    thread.join(timeout=2)
                    self.assertFalse(thread.is_alive())
                    self.assertTrue(errors)
            finally:
                net.close()
                if thread is not None:
                    thread.join(timeout=2)

    def test_cuda_worker_protocol_reports_predictions_and_rejects_cpu_fallback(self):
        requests = io.BytesIO()
        pickle.dump({"input": np.ones((1, 3), dtype=np.float32), "outputs": None}, requests)
        requests.seek(0)
        responses = io.BytesIO()
        session = Mock()
        session.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        session.get_inputs.return_value = [SimpleNamespace(name="images")]
        session.get_outputs.return_value = [SimpleNamespace(name="predictions")]
        session.run.return_value = [np.array([42], dtype=np.float32)]
        fake_ort = SimpleNamespace(InferenceSession=Mock(return_value=session))
        with (
            patch.dict(sys.modules, {"onnxruntime": fake_ort}),
            patch.object(sys, "argv", ["worker", "--model", "model.onnx", "--device", "0"]),
            patch.object(sys, "stdin", SimpleNamespace(buffer=requests)),
            patch.object(sys, "stdout", SimpleNamespace(buffer=responses)),
        ):
            self.assertEqual(cuda_worker.main(), 0)
        responses.seek(0)
        self.assertEqual(pickle.load(responses), {"outputs": ["predictions"]})
        np.testing.assert_array_equal(pickle.load(responses)["outputs"][0], [42])

        session.get_providers.return_value = ["CPUExecutionProvider"]
        responses = io.BytesIO()
        with (
            patch.dict(sys.modules, {"onnxruntime": fake_ort}),
            patch.object(sys, "argv", ["worker", "--model", "model.onnx", "--device", "0"]),
            patch.object(sys, "stdout", SimpleNamespace(buffer=responses)),
        ):
            self.assertEqual(cuda_worker.main(), 1)
        responses.seek(0)
        self.assertIn("CUDAExecutionProvider", pickle.load(responses)["error"])

    def test_windows_lists_directml_and_detected_cuda_gpu_together(self):
        result = Mock(returncode=0, stdout="0, NVIDIA GeForce RTX 3060\n")
        with (
            patch("app.ort.get_available_providers", return_value=["DmlExecutionProvider"]),
            patch("app.cuda_worker_path", return_value=Path("PTZ-CUDA-Worker.exe")),
            patch("app.subprocess.run", return_value=result),
        ):
            devices = app.available_inference_devices()
        self.assertEqual(
            {device["id"] for device in devices}, {"cpu", "directml:0", "cuda:0"}
        )
        self.assertIn("RTX 3060", next(device["name"] for device in devices if device["id"] == "cuda:0"))

    def test_cuda_worker_runs_inference_and_reports_provider_errors(self):
        popen = subprocess.Popen
        program = """
import sys, types
import cuda_worker
class Session:
    def __init__(self, *args, **kwargs): pass
    def get_providers(self): return ['CUDAExecutionProvider']
    def get_inputs(self): return [types.SimpleNamespace(name='images')]
    def get_outputs(self): return [types.SimpleNamespace(name='predictions')]
    def run(self, names, inputs): return [inputs['images']]
sys.modules['onnxruntime'] = types.SimpleNamespace(InferenceSession=Session)
sys.exit(cuda_worker.main())
"""

        def start_worker(args, **kwargs):
            return popen([sys.executable, "-u", "-c", program, *args[1:]], **kwargs)

        with patch("cuda_inference.subprocess.Popen", side_effect=start_worker):
            net = CudaWorkerNet("worker.exe", "model.onnx", 0)
            try:
                net.setInput(np.ones((1, 3), dtype=np.float32))
                self.assertEqual(net.getUnconnectedOutLayersNames(), ["predictions"])
                np.testing.assert_array_equal(net.forward(), np.ones((1, 3), dtype=np.float32))
            finally:
                net.close()

        error_program = program.replace(
            "return ['CUDAExecutionProvider']", "return ['CPUExecutionProvider']"
        )

        def start_failing_worker(args, **kwargs):
            return popen([sys.executable, "-u", "-c", error_program, *args[1:]], **kwargs)

        with patch("cuda_inference.subprocess.Popen", side_effect=start_failing_worker):
            net = CudaWorkerNet("worker.exe", "model.onnx", 0)
            with self.assertRaisesRegex(RuntimeError, "CUDAExecutionProvider"):
                net.getUnconnectedOutLayersNames()
            net.close()

    def test_separate_detectors_do_not_wait_for_another_camera_or_director(self):
        first_detector = app.Detector()
        second_detector = app.Detector()
        pose_detector = app.Detector()
        started = threading.Event()
        unblock = threading.Event()
        finished = threading.Event()

        def fake_detection(_frame, _mode, _model, detector):
            if detector is first_detector:
                started.set()
                unblock.wait(timeout=3)
            else:
                finished.set()
            return []

        class FakeFace:
            def setInputSize(self, _size):
                pass

            def detect(self, _frame):
                return None, None

        frame = np.zeros((24, 32, 3), dtype=np.uint8)
        first = threading.Thread(
            target=app.detect_targets, args=(frame, "full_body", "yolo11n", first_detector)
        )
        second = threading.Thread(
            target=app.detect_targets, args=(frame, "full_body", "yolo11n", second_detector)
        )
        with (
            patch("app._detect_targets", side_effect=fake_detection),
            patch("app.create_face_detector", return_value=FakeFace()),
        ):
            try:
                first.start()
                self.assertTrue(started.wait(timeout=2))
                second.start()
                self.assertTrue(finished.wait(timeout=2))
                self.assertEqual(app.detect_head_pose_score(frame, detector=pose_detector), 0.0)
            finally:
                unblock.set()
                first.join(timeout=3)
                second.join(timeout=3)
                self.assertFalse(first.is_alive())
                self.assertFalse(second.is_alive())

    def test_onnx_adapter_preserves_opencv_single_and_named_output_shapes(self):
        output = np.zeros((1, 84, 8400), dtype=np.float32)

        class FakeSession:
            def get_providers(self):
                return ["CPUExecutionProvider"]

            def get_inputs(self):
                return [type("Input", (), {"name": "images"})()]

            def get_outputs(self):
                return [type("Output", (), {"name": "predictions"})()]

            def run(self, names, feed):
                self.names = names
                self.feed = feed
                return [output]

        session = FakeSession()
        with patch("app.ort.InferenceSession", return_value=session):
            net = app.OnnxRuntimeNet("model.onnx", "cpu")
            net.setInput(np.ones((1, 3, 640, 640), dtype=np.float32))

            self.assertEqual(net.forward().shape, output.shape)
            self.assertEqual(net.forward(["predictions"])[0].shape, output.shape)
            self.assertEqual(session.feed["images"].shape, (1, 3, 640, 640))

    def test_cpu_is_always_available_and_selects_the_cpu_provider(self):
        devices = app.available_inference_devices()

        self.assertIn("cpu", {device["id"] for device in devices})
        self.assertEqual(
            app.providers_for_device("cpu"),
            [("CPUExecutionProvider", {})],
        )

    def test_coreml_device_options_choose_the_requested_apple_compute_unit(self):
        if "CoreMLExecutionProvider" not in app.ort.get_available_providers():
            self.skipTest("Core ML execution provider is unavailable on this host")

        self.assertEqual(
            app.providers_for_device("coreml:gpu"),
            [
                (
                    "CoreMLExecutionProvider",
                    {"MLComputeUnits": "CPUAndGPU"},
                ),
                "CPUExecutionProvider",
            ],
        )
        self.assertEqual(
            app.providers_for_device("coreml:ane")[0][1]["MLComputeUnits"],
            "CPUAndNeuralEngine",
        )

    def test_inference_api_rejects_unavailable_devices_and_persists_selection(self):
        names = (
            "VAULT_PATH",
            "vault_key",
            "vault_salt",
            "vault_data",
            "vault_unlocked",
            "inference_device",
        )
        previous = {name: getattr(app, name) for name in names}
        previous_state = vars(app.state).copy()
        with tempfile.TemporaryDirectory() as directory:
            app.VAULT_PATH = Path(directory) / "vault.json"
            salt = b"inference-test!!"
            app.vault_key = app.derive_vault_key("test-password", salt)
            app.vault_salt = salt
            app.vault_unlocked = True
            app.persist_vault_settings(app.VaultSettings().model_dump())
            try:
                async def exercise_routes():
                    with (
                        patch(
                            "app.available_inference_devices",
                            return_value=[{"id": "cpu", "name": "CPU"}],
                        ),
                        patch("app.sync_camera_runtimes"),
                    ):
                        with self.assertRaises(HTTPException) as unavailable:
                            await app.update_inference_settings(
                                app.InferenceSettings(device="cuda:0")
                            )
                        self.assertEqual(unavailable.exception.status_code, 422)

                        result = await app.update_inference_settings(
                            app.InferenceSettings(device="cpu")
                        )
                        self.assertEqual(result["selected_device"], "cpu")
                        self.assertEqual(app.vault_data["inference_device"], "cpu")

                asyncio.run(exercise_routes())
            finally:
                for name, value in previous.items():
                    setattr(app, name, value)
                app.update_state(**previous_state)


if __name__ == "__main__":
    unittest.main()
