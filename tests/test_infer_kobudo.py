import tempfile
import unittest
from pathlib import Path

from infer_kobudo import model_loading_options


class ModelLoadingOptionsTests(unittest.TestCase):
    def test_remote_model_requires_full_commit_revision(self) -> None:
        with self.assertRaisesRegex(ValueError, "40-character commit hash"):
            model_loading_options("llava-hf/llava-onevision-qwen2-0.5b-ov-hf", None)
        with self.assertRaisesRegex(ValueError, "40-character commit hash"):
            model_loading_options("llava-hf/llava-onevision-qwen2-0.5b-ov-hf", "main")

    def test_remote_model_uses_immutable_revision(self) -> None:
        revision = "0123456789abcdef0123456789abcdef01234567"

        self.assertEqual(
            model_loading_options(
                "llava-hf/llava-onevision-qwen2-0.5b-ov-hf", revision
            ),
            {"revision": revision},
        )

    def test_local_model_disables_hub_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(
                model_loading_options(str(Path(directory)), None),
                {"local_files_only": True},
            )


if __name__ == "__main__":
    unittest.main()
