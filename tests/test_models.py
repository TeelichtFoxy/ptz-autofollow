import hashlib
import io
import ssl
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
from pydantic import ValidationError

import app


class ModelCatalogTests(unittest.TestCase):
    def test_catalog_models_have_pinned_checksums_and_supported_targets(self):
        self.assertIn("yolo11n", app.MODEL_CATALOG)
        self.assertIn("mediapipe_person", app.MODEL_CATALOG)
        self.assertIn("yunet_face", app.MODEL_CATALOG)
        for model in app.MODEL_CATALOG.values():
            self.assertEqual(len(model["sha256"]), 64)
            self.assertIn(model["target"], ("person", "face"))

    def test_media_pipe_anchor_grid_matches_model_output(self):
        anchors = app.generate_mediapipe_anchors()

        self.assertEqual(anchors.shape, (2254, 2))
        np.testing.assert_allclose(anchors[0], [1 / 56, 1 / 56])
        np.testing.assert_allclose(anchors[1568], [1 / 28, 1 / 28])
        np.testing.assert_allclose(anchors[1960], [1 / 14, 1 / 14])

    def test_media_pipe_decoder_filters_and_crops_person_boxes(self):
        box_deltas = np.zeros((1, 2254, 12), dtype=np.float32)
        score_logits = np.full((1, 2254, 1), -100, dtype=np.float32)
        box_deltas[0, 0, :4] = [0, 0, 50, 100]
        box_deltas[0, 1, :4] = [0, 0, 50, 100]
        score_logits[0, :2, 0] = 100

        full_body = app.decode_mediapipe_outputs(
            (score_logits, box_deltas),
            width=224,
            height=224,
            ratio=1,
            pad_left=0,
            pad_top=0,
            mode="full_body",
        )
        upper_body = app.decode_mediapipe_outputs(
            (score_logits, box_deltas),
            width=224,
            height=224,
            ratio=1,
            pad_left=0,
            pad_top=0,
            mode="upper_body",
        )

        self.assertEqual(full_body, [(0, 0, 29, 54)])
        self.assertEqual(upper_body, [(0, 4, 29, 31)])

    def test_media_pipe_preprocessing_preserves_model_input(self):
        rng = np.random.default_rng(42)
        outputs = (
            np.full((1, 2254, 1), -100, dtype=np.float32),
            np.zeros((1, 2254, 12), dtype=np.float32),
        )
        net = Mock()
        net.forward.return_value = outputs
        for height, width in ((1080, 1920), (360, 240), (224, 224), (9, 17)):
            with self.subTest(height=height, width=width):
                frame = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
                ratio = min(224 / height, 224 / width)
                resized_width = max(1, int(width * ratio))
                resized_height = max(1, int(height * ratio))
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
                resized = cv2.resize((rgb - 0.5) * 2, (resized_width, resized_height))
                pad_height = 224 - resized_height
                pad_width = 224 - resized_width
                expected = cv2.copyMakeBorder(
                    resized, pad_height // 2, pad_height - pad_height // 2,
                    pad_width // 2, pad_width - pad_width // 2,
                    cv2.BORDER_CONSTANT, value=(0, 0, 0),
                ).transpose(2, 0, 1)[np.newaxis, ...]

                self.assertEqual(app.detect_mediapipe_targets(frame, "full_body", net), [])
                np.testing.assert_array_equal(net.setInput.call_args.args[0], expected)

    def test_person_model_configuration_is_allowlisted(self):
        self.assertEqual(
            app.CameraConfig(person_model_id="mediapipe_person").person_model_id,
            "mediapipe_person",
        )
        with self.assertRaises(ValidationError):
            app.CameraConfig(person_model_id="untrusted_download")


class ModelDownloadTests(unittest.TestCase):
    def test_download_uses_verified_context_with_bundled_ca_roots(self):
        contents = b"test model"
        model = {
            "filename": "model.onnx",
            "url": "https://example.com/model.onnx",
            "sha256": hashlib.sha256(contents).hexdigest(),
        }
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(app, "MODEL_DIR", Path(directory)),
            patch.dict(app.MODEL_CATALOG, {"yolo11n": model}),
            patch("app.urllib.request.urlopen") as urlopen,
        ):
            urlopen.return_value.__enter__.return_value = io.BytesIO(contents)

            model_path = app.load_model_file("yolo11n")

            context = urlopen.call_args.kwargs["context"]
            self.assertTrue(context.check_hostname)
            self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
            self.assertTrue(context.get_ca_certs())
            self.assertEqual(model_path.read_bytes(), contents)


if __name__ == "__main__":
    unittest.main()
