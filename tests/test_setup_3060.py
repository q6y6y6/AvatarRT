"""The installer never executes pip in these tests."""
from contextlib import redirect_stdout
from importlib.util import module_from_spec, spec_from_file_location
from io import StringIO
import os
from pathlib import Path
from subprocess import CalledProcessError
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

spec = spec_from_file_location("setup_3060", Path(__file__).parents[1] / "scripts/setup_3060.py")
setup = module_from_spec(spec)
spec.loader.exec_module(setup)


class SetupTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "work dir"
        self.repo = self.root / "repo"
        self.repo.mkdir(parents=True)
        self.output = StringIO()
        self.enterContext(patch.object(setup, "REPO", self.repo))
        self.enterContext(patch.object(setup.sys, "version_info", (3, 12, 1)))
        self.run_process = self.enterContext(patch.object(setup.subprocess, "run"))
        self.enterContext(redirect_stdout(self.output))

    def commands(self):
        return [list(map(str, call.args[0])) for call in self.run_process.call_args_list]

    def test_plan_makes_no_directories_and_never_downloads(self):
        self.assertEqual(setup.main(["--plan", "--fetch-models"]), 0)
        self.assertIn("tts-env", self.output.getvalue())
        self.assertIn("prepare_models.py", self.output.getvalue())
        self.assertEqual(list(self.root.iterdir()), [self.repo])
        self.run_process.assert_not_called()

    def test_vits_uses_only_the_main_venv_and_offline_packages(self):
        wheels = self.root / "wheel house"
        wheels.mkdir()
        args = ["--wheelhouse", str(wheels), "--tts", "vits", "--vp8"]
        self.assertEqual(setup.main(args), 0)
        self.assertTrue((self.root / "env").is_dir())
        self.assertFalse((self.root / "tts-env").exists())
        installs = [cmd for cmd in self.commands() if "install" in cmd]
        self.assertTrue(any("av>=17,<18" in cmd for cmd in installs))
        for cmd in installs:
            self.assertIn("--no-index", cmd)
            self.assertIn(str(wheels), cmd)
            self.assertNotIn("--index-url", cmd)
        self.assertNotIn("prepare_models.py", str(self.commands()))

    def test_do_not_mutate_unrelated_environments_even_if_the_first_one_is_free(self):
        (self.root / "tts-env").symlink_to(self.repo, target_is_directory=True)
        self.assertNotEqual(setup.main([]), 0)
        self.assertFalse((self.root / "env").exists())
        self.run_process.assert_not_called()

    def test_preexisting_link_cannot_turn_an_unrelated_directory_into_a_managed_venv(self):
        folder = self.root / "env"
        folder.mkdir()
        owned = self.root / "owned"
        owned.write_text("preserve")
        (folder / setup.MARKER).symlink_to(owned)
        self.assertNotEqual(setup.main([]), 0)
        self.run_process.assert_not_called()

    def test_venv_config_cannot_redirect_a_retry_to_an_external_file(self):
        folder = self.root / "env"
        folder.mkdir()
        (folder / setup.MARKER).touch()
        config = self.root / "other.cfg"
        config.write_text("preserve")
        (folder / "pyvenv.cfg").symlink_to(config)
        self.assertNotEqual(setup.main([]), 0)
        self.run_process.assert_not_called()

    def test_do_not_adopt_a_directory_created_during_the_first_install(self):
        second = self.root / "tts-env"

        def create_other_env(*args, **kwargs):
            if not second.exists():
                second.mkdir()

        self.run_process.side_effect = create_other_env
        self.assertNotEqual(setup.main([]), 0)
        self.assertNotIn(str(second), str(self.commands()))

    def test_pip_ignores_redirection_and_only_writes_to_the_venv(self):
        with patch.dict(os.environ, PIP_CONFIG_FILE="/srv/private.ini", PIP_TARGET="/shared"):
            self.assertEqual(setup.main(["--fetch-models"]), 0)
        for call in self.run_process.call_args_list:
            cmd = call.args[0]
            if "pip" not in cmd:
                continue
            self.assertIn("--isolated", cmd)
            self.assertIn("--require-virtualenv", cmd)
            self.assertEqual(call.kwargs["env"]["PIP_CONFIG_FILE"], os.devnull)
            self.assertNotIn("PIP_TARGET", call.kwargs["env"])

    def test_retry_after_failed_pip_keeps_model_download_last(self):
        self.run_process.side_effect = [None, CalledProcessError(1, "pip")]
        self.assertNotEqual(setup.main(["--fetch-models"]), 0)
        self.assertNotIn("prepare_models.py", str(self.commands()))
        self.run_process.side_effect = None
        self.assertEqual(setup.main(["--fetch-models"]), 0)
        commands = self.commands()
        self.assertTrue(any("qwen-tts==0.1.1" in cmd and "/tts-env/" in cmd[0] for cmd in commands))
        self.assertIn(str(self.repo / "scripts/prepare_models.py"), commands[-1])
        self.assertEqual(commands[-1][-3:], ["fetch", "--tts", "qwen"])
