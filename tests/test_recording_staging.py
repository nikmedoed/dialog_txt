import errno
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dialog_txt.config import MIC_FILE_NAME
from dialog_txt.storage import (
    clean_staging_workspace,
    create_staged_session,
    publish_staged_session,
    read_session_metadata,
    recover_staged_sessions,
    update_session_metadata,
    write_session_metadata,
)


class RecordingStagingTests(unittest.TestCase):
    def setUp(self):
        profile = tempfile.TemporaryDirectory()
        self.addCleanup(profile.cleanup)
        self.destination = Path(profile.name) / "OneDrive" / "recordings"
        env = patch.dict("os.environ", {"LOCALAPPDATA": str(Path(profile.name) / "Local")})
        env.start()
        self.addCleanup(env.stop)
        _, self.session, self.lock = create_staged_session(self.destination)
        self.addCleanup(self.lock.close)
        (self.session / MIC_FILE_NAME).write_bytes(b"audio")

    def test_destination_is_untouched_until_publish_and_existing_session_is_kept(self):
        self.assertFalse(self.destination.exists())
        existing = self.destination / self.session.name
        existing.mkdir(parents=True)
        (existing / MIC_FILE_NAME).write_bytes(b"existing")

        published = publish_staged_session(self.session, self.destination)

        self.assertEqual(published, existing.with_name(f"{existing.name}_1"))
        self.assertEqual((published / MIC_FILE_NAME).read_bytes(), b"audio")
        self.assertEqual((existing / MIC_FILE_NAME).read_bytes(), b"existing")
        self.lock.close()
        clean_staging_workspace(self.session.parent)
        self.assertFalse(self.session.parent.exists())

    def test_cross_volume_publish_and_failed_copy(self):
        rename = Path.rename

        def cross_volume_rename(source, target):
            if source == self.session:
                raise OSError(errno.EXDEV, "Cross-volume move")
            return rename(source, target)

        def fail_copy(source, target, **kwargs):
            (target / MIC_FILE_NAME).write_bytes(b"partial")
            raise OSError(errno.ENOSPC, "Destination disk full")

        with patch.object(Path, "rename", cross_volume_rename):
            with patch("dialog_txt.storage.shutil.copytree", side_effect=fail_copy):
                with self.assertRaisesRegex(OSError, "Destination disk full"):
                    publish_staged_session(self.session, self.destination)

            self.assertEqual(list(self.destination.iterdir()), [])
            self.assertEqual((self.session / MIC_FILE_NAME).read_bytes(), b"audio")
            published = publish_staged_session(self.session, self.destination)

        self.assertEqual(list(self.destination.iterdir()), [published])
        self.assertEqual((published / MIC_FILE_NAME).read_bytes(), b"audio")
        self.lock.close()
        clean_staging_workspace(self.session.parent)
        self.assertFalse(self.session.parent.exists())


    def test_restart_skips_live_recording_then_delivers_interrupted_audio(self):
        self.assertEqual(list(recover_staged_sessions()), [])
        self.lock.close()

        [(local, published, error)] = list(recover_staged_sessions())

        self.assertEqual(local, self.session)
        self.assertIsNone(error)
        self.assertEqual(published.parent, self.destination)
        self.assertTrue(read_session_metadata(published)["interrupted"])
        self.assertEqual((published / MIC_FILE_NAME).read_bytes(), b"audio")
        self.assertEqual(list(recover_staged_sessions()), [])

    def test_restart_retries_original_destination(self):
        update_session_metadata(self.session, 5)
        self.lock.close()
        self.destination.parent.mkdir()
        self.destination.write_text("destination unavailable")

        [(local, published, error)] = list(recover_staged_sessions())
        self.assertIsNone(published)
        self.assertIsInstance(error, OSError)
        self.assertTrue(local.is_dir())
        self.destination.unlink()

        [(local, published, error)] = list(recover_staged_sessions())
        self.assertIsNone(error)
        self.assertEqual(published.parent, self.destination)
        self.assertFalse(read_session_metadata(published).get("interrupted"))
        self.assertFalse(local.exists())

    def test_restart_does_not_duplicate_already_published_session(self):
        self.lock.close()
        # Simulate a crash between publishing on another drive and cleaning
        # up the local source.
        self.destination.mkdir(parents=True)
        published = self.destination / self.session.name
        payload = read_session_metadata(self.session)
        payload["recording_id"] = self.session.parent.name
        write_session_metadata(self.session, payload)
        shutil.copytree(self.session, published)

        self.assertEqual(list(recover_staged_sessions()), [(self.session, published, None)])
        self.assertEqual(list(self.destination.iterdir()), [published])
        self.assertFalse(self.session.parent.exists())
