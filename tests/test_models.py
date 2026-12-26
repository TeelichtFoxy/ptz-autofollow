import unittest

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

    def test_person_model_configuration_is_allowlisted(self):
        self.assertEqual(
            app.CameraConfig(person_model_id="mediapipe_person").person_model_id,
            "mediapipe_person",
        )
        with self.assertRaises(ValidationError):
            app.CameraConfig(person_model_id="untrusted_download")


if __name__ == "__main__":
    unittest.main()
