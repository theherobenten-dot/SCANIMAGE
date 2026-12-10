import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import app


class StartupRecoveryTests(unittest.TestCase):
    def test_missing_cache_restarts_indexing_for_persisted_dataset(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            dataset_dir = data_dir / "dataset"
            dataset_dir.mkdir()
            (dataset_dir / "photo.jpg").touch()

            with (
                patch.object(app, "DATASET_DIR", dataset_dir),
                patch.object(app, "CACHE_FILE", data_dir / "face_index.pkl"),
                patch.object(app, "restore_cache", return_value=False),
                patch.object(app, "start_indexing", return_value=True) as start_indexing,
                patch.object(app, "update_state") as update_state,
            ):
                app.restore_or_start_indexing()

            start_indexing.assert_called_once_with()
            update_state.assert_called_once_with(
                status="queued",
                message="Recovering the saved dataset after a service restart...",
                progress=0,
                processed=0,
                total=1,
                faces=0,
                images=1,
                error=None,
            )

    def test_valid_cache_does_not_restart_indexing(self):
        with (
            patch.object(app, "restore_cache", return_value=True),
            patch.object(app, "count_images") as count_images,
            patch.object(app, "start_indexing") as start_indexing,
        ):
            app.restore_or_start_indexing()

        count_images.assert_not_called()
        start_indexing.assert_not_called()


if __name__ == "__main__":
    unittest.main()
