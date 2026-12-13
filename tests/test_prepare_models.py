import hashlib
import io
from importlib.util import module_from_spec, spec_from_file_location
import sys
import tarfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

spec = spec_from_file_location("prepare_models", Path(__file__).parents[1] / "scripts/prepare_models.py")
models = module_from_spec(spec)
spec.loader.exec_module(models)


class ModelSetupTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name) / "models"
        self.log = io.StringIO()

    def run_tool(self, *args):
        with redirect_stdout(self.log):
            return models.main([*args, "--models-dir", str(self.root)])

    def test_offline_check_is_read_only_and_profiles_select_the_right_files(self):
        with patch.object(models, "fetch") as fetch:
            self.assertEqual(self.run_tool("check", "--gateway-only"), 1)
            fetch.assert_not_called()
        self.assertFalse(self.root.exists())
        self.assertIn("silero_vad.onnx", self.log.getvalue())
        self.assertIn("sensevoice-small-int8/tokens.txt", self.log.getvalue())
        self.assertNotIn("Qwen", self.log.getvalue())
        cpu = models.manifest("vits")
        gpu = models.manifest("qwen")
        self.assertIn("vits-icefall-zh-aishell3/number.fst", cpu)
        self.assertNotIn("vits-icefall-zh-aishell3/number.fst", gpu)
        self.assertFalse(any("Qwen3-TTS" in item for item in cpu))
        self.assertIn("Qwen3-TTS-12Hz-0.6B-CustomVoice/speech_tokenizer/model.safetensors", gpu)
        for values in (cpu, gpu):
            self.assertIn("wav2lip256.pth", values)
            for digest in values.values():
                self.assertRegex(digest, "^[0-9a-f]{64}$")

    def test_fetch_publishes_only_verified_new_files_and_never_replaces_existing_ones(self):
        good = b"verified model"
        digest = hashlib.sha256(good).hexdigest()
        manifest = dict.fromkeys(["sensevoice-small-int8/tokens.txt", "silero_vad.onnx", "wav2lip256.pth"], digest)

        def download(name, work):
            path = work / Path(name).name
            path.write_bytes(good)
            return path

        self.root.mkdir()
        conflict = self.root / "silero_vad.onnx"
        conflict.write_bytes(b"custom")
        with patch.object(models, "manifest", return_value=manifest), \
                patch.object(models, "fetch", side_effect=download) as fetch:
            self.assertEqual(self.run_tool("fetch"), 1)
            self.assertEqual(fetch.call_count, 1)
            self.assertEqual((self.root / "sensevoice-small-int8/tokens.txt").read_bytes(), good)
            self.assertEqual(conflict.read_bytes(), b"custom")
            self.assertFalse((self.root / "wav2lip256.pth").exists())
            conflict.write_bytes(good)
            (self.root / "wav2lip256.pth").write_bytes(good)
            self.assertEqual(self.run_tool("fetch"), 0)
            self.assertEqual(fetch.call_count, 1)

    def test_reject_incomplete_download_and_linked_model_destination(self):
        with patch.object(models, "manifest", return_value={"silero_vad.onnx": "0" * 64}), \
                patch.object(models, "fetch", return_value=Path(__file__)):
            self.assertNotEqual(self.run_tool("fetch"), 0)
            self.assertFalse((self.root / "silero_vad.onnx").exists())
        self.root.mkdir(exist_ok=True)
        (self.root / "sensevoice-small-int8").symlink_to(self.root.parent, target_is_directory=True)
        with patch.object(models, "manifest", return_value={"sensevoice-small-int8/tokens.txt": "0" * 64}), \
                patch.object(models, "fetch") as fetch:
            self.assertNotEqual(self.run_tool("fetch"), 0)
            fetch.assert_not_called()
        self.assertFalse((self.root.parent / "tokens.txt").exists())

    def test_hub_uses_public_revision_and_does_not_print_signed_download_urls(self):
        source = Mock()
        source.hf_hub_download.side_effect = RuntimeError("sensitive download URL")
        with patch.dict(sys.modules, huggingface_hub=source):
            self.assertEqual(self.run_tool("fetch", "--gateway-only"), 2)
        self.assertNotIn("sensitive", self.log.getvalue())
        request = source.hf_hub_download.call_args
        self.assertRegex(request.kwargs["revision"], "^[0-9a-f]{40}$")
        self.assertFalse(request.kwargs["token"])
        self.assertFalse(any(self.root.iterdir()))

    def test_direct_download_is_checked_before_becoming_visible(self):
        good = b"silero reference file"
        digest = hashlib.sha256(good).hexdigest()
        with patch.object(models, "manifest", return_value={"silero_vad.onnx": digest}), \
                patch.object(models, "urlopen", side_effect=[io.BytesIO(b"partial"), io.BytesIO(good)]):
            self.assertEqual(self.run_tool("fetch"), 2)
            self.assertFalse((self.root / "silero_vad.onnx").exists())
            self.assertEqual(self.run_tool("fetch"), 0)
        self.assertEqual((self.root / "silero_vad.onnx").read_bytes(), good)

    def test_empty_truncated_or_ambiguous_manifest_fails_before_network_or_disk_writes(self):
        text = Path(models.__file__).with_name("models.sha256").read_text()
        first = text.splitlines()[0]
        for contents in ("", first, "bad", text + first + "\n", text.replace("config.json", "../file", 1),
                         "x" + text[1:]):
            with self.subTest(example=contents[:32]), patch.object(Path, "read_text", return_value=contents), \
                    patch.object(models, "fetch") as fetch:
                self.assertEqual(self.run_tool("fetch", "--gateway-only"), 2)
                fetch.assert_not_called()
                self.assertFalse(self.root.exists())

    def test_new_symlink_during_download_cannot_redirect_publication(self):
        self.root.mkdir()
        target = self.root.parent / "shared"
        target.mkdir()

        def change_directory(name, work):
            (self.root / "sensevoice-small-int8").symlink_to(target, target_is_directory=True)
            path = work / "tokens.txt"
            path.write_bytes(b"model")
            return path

        digest = hashlib.sha256(b"model").hexdigest()
        with patch.object(models, "manifest", return_value={"sensevoice-small-int8/tokens.txt": digest}), \
                patch.object(models, "fetch", side_effect=change_directory):
            self.assertNotEqual(self.run_tool("fetch"), 0)
        self.assertEqual(list(target.iterdir()), [])
        self.root = self.root / "sensevoice-small-int8" / "nested"
        with patch.object(models, "fetch") as fetch:
            self.assertEqual(self.run_tool("fetch", "--gateway-only"), 2)
            fetch.assert_not_called()
        self.assertEqual(list(target.iterdir()), [])

    def test_vits_unpacks_only_expected_regular_files(self):
        archive = self.root.parent / "vits.tar.bz2"
        with tarfile.open(archive, "w:bz2") as tar:
            for name in ("vits-icefall-zh-aishell3/date.fst", "../outside"):
                member = tarfile.TarInfo(name)
                member.size = 2
                tar.addfile(member, io.BytesIO(b"ok"))
            link = tarfile.TarInfo("vits-icefall-zh-aishell3/phone.fst")
            link.type, link.linkname = tarfile.SYMTYPE, "../outside"
            tar.addfile(link)
        self.root.mkdir()
        with self.assertRaises(ValueError):
            models.unpack_vits(archive, self.root)
        self.assertFalse((self.root.parent / "outside").exists())
        self.assertFalse((self.root / "vits-icefall-zh-aishell3/phone.fst").is_symlink())
