import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
import numpy as np

import app


class InferenceDeviceTests(unittest.TestCase):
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
