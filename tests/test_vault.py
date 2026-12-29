import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import app
from fastapi import HTTPException
from pydantic import ValidationError


class VaultTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.originals = {
            "VAULT_PATH": app.VAULT_PATH,
            "VAULT_ITERATIONS": app.VAULT_ITERATIONS,
            "vault_key": app.vault_key,
            "vault_salt": app.vault_salt,
            "vault_data": app.vault_data,
            "vault_unlocked": app.vault_unlocked,
        }
        app.VAULT_PATH = Path(self.temp_dir.name) / "vault.json"
        app.VAULT_ITERATIONS = 1000
        app.vault_key = None
        app.vault_salt = None
        app.vault_unlocked = False

    def tearDown(self):
        for name, value in self.originals.items():
            setattr(app, name, value)
        self.temp_dir.cleanup()

    def test_vault_round_trip_keeps_settings_encrypted(self):
        settings = app.VaultSettings(
            rtsp_url="rtsp://operator:sensitive@camera/stream",
            onvif_password="private-onvif-password",
            network_api_key="A" * 43,
        ).model_dump()
        salt = b"vault-test-salt!"
        key = app.derive_vault_key("a-long-test-password", salt)

        app.persist_vault_settings(settings, key=key, salt=salt)

        stored = app.VAULT_PATH.read_text(encoding="utf-8")
        self.assertNotIn("sensitive", stored)
        self.assertNotIn("private-onvif-password", stored)
        self.assertNotIn("A" * 43, stored)
        loaded, loaded_key, loaded_salt = app.decrypt_vault("a-long-test-password")
        self.assertEqual(loaded, settings)
        self.assertEqual(loaded_key, key)
        self.assertEqual(loaded_salt, salt)

    def test_master_password_accepts_one_character_but_not_empty(self):
        created = app.VaultCreate(master_password="x", confirmation="x")
        changed = app.VaultPasswordChange(
            current_password="x",
            new_password="y",
            confirmation="y",
        )

        self.assertEqual(created.master_password, "x")
        self.assertEqual(changed.new_password, "y")
        with self.assertRaises(ValidationError):
            app.VaultCreate(master_password="", confirmation="")
        with self.assertRaises(ValidationError):
            app.VaultPasswordChange(
                current_password="x",
                new_password="",
                confirmation="",
            )

    def test_wrong_password_is_distinguished_from_corrupt_ciphertext(self):
        key = app.derive_vault_key("a-long-test-password", b"vault-test-salt!")
        app.persist_vault_settings(
            app.VaultSettings().model_dump(),
            key=key,
            salt=b"vault-test-salt!",
        )

        with self.assertRaises(HTTPException) as wrong_password:
            app.decrypt_vault("incorrect-password")
        self.assertEqual(wrong_password.exception.status_code, 401)

        document = json.loads(app.VAULT_PATH.read_text(encoding="utf-8"))
        document["ciphertext"] = document["ciphertext"][:-1] + (
            "A" if document["ciphertext"][-1] != "A" else "B"
        )
        app.VAULT_PATH.write_text(json.dumps(document), encoding="utf-8")
        with self.assertRaises(HTTPException) as corrupt_file:
            app.decrypt_vault("a-long-test-password")
        self.assertEqual(corrupt_file.exception.status_code, 500)

    def test_vault_lifecycle_migrates_settings_and_rotates_password(self):
        names = (
            "rtsp_url",
            "onvif_host",
            "onvif_port",
            "onvif_username",
            "onvif_password",
            "tracking_mode",
            "detection_interval_ms",
            "person_model_id",
            "follow_zone",
            "follow_speed",
            "lost_target_action",
            "lost_target_delay_seconds",
            "fallback_preset_token",
            "selected_target_id",
            "vault_key",
            "vault_salt",
            "vault_data",
            "vault_unlocked",
        )
        previous = {name: getattr(app, name) for name in names}
        previous_state = vars(app.state).copy()
        try:
            app.update_state(follow_enabled=False)

            async def exercise_routes():
                legacy = app.LegacyBrowserSettings(
                    remember_credentials=True,
                    camera=app.BrowserCameraSettings(
                        rtsp_url="rtsp://operator:sensitive@camera/stream",
                        onvif_host="camera.local",
                        onvif_password="private-onvif-password",
                    ),
                )
                await app.create_vault(app.VaultCreate(
                    master_password="x",
                    confirmation="x",
                    legacy_settings=legacy,
                ))
                config = await app.get_vault_config()
                self.assertTrue(config["rtsp_saved"])
                self.assertEqual(app.vault_data["onvif_host"], "camera.local")

                await app.lock_vault()
                self.assertFalse(app.vault_unlocked)
                with self.assertRaises(HTTPException):
                    await app.get_vault_config()

                await app.unlock_vault(app.VaultUnlock(
                    master_password="x",
                ))
                await app.change_vault_password(app.VaultPasswordChange(
                    current_password="x",
                    new_password="y",
                    confirmation="y",
                ))
                await app.lock_vault()
                with self.assertRaises(HTTPException):
                    await app.unlock_vault(app.VaultUnlock(
                        master_password="x",
                    ))
                await app.unlock_vault(app.VaultUnlock(
                    master_password="y",
                ))
                await app.delete_vault(app.VaultDeleteRequest(
                    master_password="y",
                ))
                self.assertFalse(app.VAULT_PATH.exists())
                self.assertFalse(app.vault_unlocked)

            with patch("app.sync_camera_runtimes"):
                asyncio.run(exercise_routes())
        finally:
            for name, value in previous.items():
                setattr(app, name, value)
            app.update_state(**previous_state)


if __name__ == "__main__":
    unittest.main()
