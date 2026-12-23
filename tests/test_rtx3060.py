"""Exercise the public launcher in an isolated checkout with fake host tools."""
from importlib.util import find_spec
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

REPO = Path(__file__).resolve().parents[1]

TOOLS = r'''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path

tool, args = Path(sys.argv[0]).name, sys.argv[1:]
root = Path(os.environ["XDG_RUNTIME_DIR"])
state = {file.name: json.loads(file.read_text()) for file in root.glob("*.service")}
by_port = {s["port"]: s for s in state.values()}

def option(prefix):
    return next(arg[len(prefix):] for arg in args if arg.startswith(prefix))

def log(event):
    with (root / "mutations").open("a") as fh:
        print(event, file=fh)

if tool == "systemd-run":
    unit = option("--unit=")
    assert unit not in state
    role = unit.split("-")[-1].split(".")[0]
    log("start " + role)
    port = args[args.index("--port") + 1]
    desc = option("--description=")
    if role == os.getenv("REPLACED"):
        desc = "AvatarRT " + role + " " + "a" * 36
    (root / unit).write_text(json.dumps(dict(role=role, port=port, pid=int(port) + 10,
        desc=desc, wd=option("--working-directory="), args=args)))
elif tool == "systemctl":
    _, action, unit = args[:3]
    if action == "stop":
        log("stop " + state[unit]["role"])
        (root / unit).unlink()
    elif unit not in state:
        print("LoadState=not-found")
    else:
        s = state[unit]
        print("LoadState=loaded\nActiveState=active\nWorkingDirectory=" + s["wd"])
        print("Description=" + s["desc"] + "\nMainPID=" + str(s["pid"]))
elif tool == "nvidia-smi":
    if "--query-compute-apps=pid" in args:
        for s in state.values():
            print(s["pid"])
        if os.getenv("BUSY_GPU") or os.getenv("BUSY_AFTER") in (s["role"] for s in state.values()):
            print(90001)
    else:
        print("Fake GPU, 9999, 12288")
elif tool == "ss":
    port = args[-1].split(":")[-1]
    if port in by_port or os.getenv("BUSY_PORT") == port:
        pid = 90002 if os.getenv("BUSY_PORT") == port else by_port[port]["pid"]
        print(f'LISTEN 0 10 127.0.0.1:{port} 0.0.0.0:* users:(("python",pid={pid},fd=5))')
elif tool == "curl":
    port, path = args[-1].split(":")[-1].split("/")
    s = by_port[port]
    assert path == ("ready" if s["role"] == "web" else "health")
    print(json.dumps(dict(ready=True, backend=os.getenv("BACKEND", "wav2lip"),
                          voice=s["args"][s["args"].index("--voice")+1] if s["role"] == "speech" else "")))
elif tool == "python":
    if os.getenv("MISSING") in args:
        print(os.environ["MISSING"])
    elif args[-1] == str(root / "assets/portrait.mp4"):
        assert "-IB" in args and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        if os.getenv("VIDEO_PROBE"):
            python = os.environ["TEST_PYTHON"]
            os.execv(python, [python, *args])
    elif args[3:] == ["av"]:  # Only the dedicated -Bs -c <probe> av check runs the real VP8 probe.
        python = os.environ["TEST_PYTHON"]
        os.execv(python, [python, *args])
else:
    raise AssertionError(tool)
'''


@unittest.skipUnless(sys.platform == "linux", "Linux systemd launcher")
class LaunchTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix="AvatarRT test ")
        self.addCleanup(temp.cleanup)
        self.root = root = Path(temp.name)
        self.repo = root / "checkout"
        self.script = self.repo / "scripts/rtx3060"
        for path in ("scripts/rtx3060", "scripts/rtx3060.py", "avatarrt/__init__.py", "avatarrt/settings.py",
                     "avatarrt/vp8.py", "avatarrt/adapters/__init__.py", "avatarrt/adapters/contracts.py",
                     "avatarrt/adapters/avatar/__init__.py", "avatarrt/adapters/avatar/library.py",
                     "avatarrt/adapters/avatar/frames.py"):
            (self.repo / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REPO / path, self.repo / path)
        tools = root / "bin"
        tools.mkdir()
        (tools / "python3").symlink_to(sys.executable)
        for name in ("bash", "dirname"):
            (tools / name).symlink_to(shutil.which(name))
        for name in ("systemd-run", "systemctl", "ss", "curl", "nvidia-smi", "python"):
            (tools / name).write_text(TOOLS)
            (tools / name).chmod(0o755)
        (root / "env/bin").mkdir(parents=True)
        (root / "env/bin/python").symlink_to(tools / "python")
        self.env = dict(PATH=str(tools), XDG_RUNTIME_DIR=str(root), PYTHONDONTWRITEBYTECODE="1",
                        TEST_PYTHON=sys.executable)
        llm = root / "models/Qwen3-1.7B"
        tts = root / "models/Qwen3-TTS-12Hz-0.6B-CustomVoice"
        for path in (llm / "config.json", llm / "tokenizer.json", llm / "part.safetensors",
                     llm / "tokenizer_config.json", tts / "tokenizer_config.json",
                     tts / "model.safetensors", tts / "preprocessor_config.json", tts / "merges.txt",
                     tts / "vocab.json", tts / "speech_tokenizer/config.json",
                     tts / "speech_tokenizer/model.safetensors", tts / "speech_tokenizer/preprocessor_config.json",
                     root / "assets/portrait.mp4", root / "models/wav2lip256.pth", root / "models/s3fd-619a316812.pth",
                     root / "models/silero_vad.onnx", root / "models/sensevoice-small-int8/model.int8.onnx",
                     root / "models/sensevoice-small-int8/tokens.txt"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}")
        (llm / "model.safetensors.index.json").write_text('{"weight_map":{"key":"part.safetensors"}}')
        (tts / "config.json").write_text('{"talker_config":{"spk_id":{"serena":1,"ryan":2,"vivian":3,"uncle_fu":4}}}')

    def invoke(self, *args, code=0, **env):
        result = subprocess.run([self.script, *args], text=True, cwd=self.root, capture_output=True,
                                env={**self.env, **env}, timeout=15)
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, code, output)
        return output

    def unit(self, name):
        return self.root / f"avatarrt-3060-{name}.service"

    def args(self, name):
        return json.loads(self.unit(name).read_text())["args"]

    def test_doctor_reports_independent_errors_without_launching(self):
        (self.root / "models/Qwen3-1.7B/part.safetensors").unlink()
        (self.root / "models/silero_vad.onnx").write_bytes(b"")
        output = self.invoke("doctor", code=1, BUSY_GPU="1", BUSY_PORT="19383",
                             AVATARRT_TTS_VOICE="Missing", MISSING="sherpa_onnx")
        for item in ("part.safetensors", "silero_vad.onnx", "19383", "SHARE_GPU", "TTS_VOICE", "sherpa_onnx"):
            self.assertIn(item, output)
        self.assertFalse((self.root / "logs").exists())
        self.assertFalse((self.root / "mutations").exists())

    def test_initial_video_dependency_failure_does_not_hide_other_errors(self):
        library = self.repo / "avatarrt/adapters/avatar/library.py"
        library.write_text("raise ImportError('missing cv2')")
        output = self.invoke("doctor", code=1, VIDEO_PROBE="1", BUSY_PORT="19383", MISSING="sherpa_onnx")
        for item in ("portrait.mp4", "OpenCV", "19383", "sherpa_onnx"):
            self.assertIn(item, output)
        self.assertNotIn("Traceback", output)

    @unittest.skipUnless(find_spec("cv2"), "requires the avatar environment")
    def test_initial_video_checked_before_first_worker(self):
        import cv2
        import numpy as np

        video = self.root / "assets/portrait.mp4"
        self.env["VIDEO_PROBE"] = "1"
        broken = self.invoke("start", code=1, MISSING="sherpa_onnx")
        self.assertIn("sherpa_onnx", broken)
        self.assertIn("portrait.mp4", broken)
        self.assertNotIn("Traceback", broken)
        for fps in (30, 25):
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 64))
            writer.write(np.zeros((64, 64, 3), np.uint8))
            writer.release()
            if fps == 30:
                self.assertIn("25 fps", self.invoke("start", code=1))
            else:
                self.invoke("doctor")
        self.assertFalse((self.root / "mutations").exists())
        self.assertFalse((self.root / "logs").exists())

    def test_legacy_defaults_idempotence_and_owned_ports(self):
        self.invoke("start")
        self.invoke("start")
        self.assertEqual(self.invoke("status").count(" ready"), 4)
        self.assertIn("PYTHONPATH=" + str(self.root / "tts-packages"), self.args("speech"))
        for role, port in (("web", 19380), ("dialogue", 19381), ("speech", 19382), ("avatar", 19383)):
            args = self.args(role)
            self.assertEqual(args[args.index("--port")+1], str(port))
            self.assertIn("UMask=0077", args)
        self.assertIn("--asr-model-dir", self.args("web"))
        self.assertIn("--vad-model", self.args("web"))
        self.assertIn("--early-clause", self.args("web"))
        for role, option in (("web", "--tts-speakers"), ("speech", "--speakers")):
            args = self.args(role)
            self.assertEqual(args[args.index(option)+1:args.index(option)+3], ["Vivian", "Uncle_Fu"])
            self.assertNotIn("Ryan", args)
        self.assertIn("--first-batch", self.args("avatar"))
        self.assertIn("--adaptive-batch", self.args("avatar"))
        self.assertIn("fp16", self.args("avatar"))
        self.assertIn("--cuda-graph", self.args("dialogue"))
        self.assertIn("--early-asr", self.args("web"))
        self.assertIn("--trim-opening", self.args("web"))
        self.assertIn("not-ready", self.invoke("status", BUSY_PORT="19380"))
        self.assertIn("stop", self.invoke("start", code=1, AVATARRT_MAX_SESSIONS="2"))
        self.invoke("stop")
        self.assertEqual((self.root / "mutations").read_text().splitlines(),
                         ["start dialogue", "start speech", "start avatar", "start web",
                          "stop web", "stop avatar", "stop speech", "stop dialogue"])

    def test_empty_legacy_variables_keep_shell_defaults(self):
        self.env.update(AVATARRT_AVATAR_INPUT="", AVATARRT_AVATAR_BACKEND="", AVATARRT_TTS_FORMAT="",
                        AVATARRT_PLAYBACK_PROFILE="", AVATARRT_LATENCY_TRIAL="")
        self.invoke("doctor")
        self.invoke("start", AVATARRT_LATENCY_TRIAL="0")
        web = self.args("web")
        self.assertEqual(web[web.index("--tts-format")+1], "pcm")
        self.assertEqual(web[web.index("--avatar-input")+1], "stream")
        self.assertNotIn("--early-clause", web)
        self.assertNotIn("--cuda-graph", self.args("dialogue"))

    def test_realtime_is_conditioned_on_concurrency_and_audio_format(self):
        self.invoke("start", AVATARRT_MAX_SESSIONS="2", AVATARRT_TTS_FORMAT="wav")
        self.assertNotIn("--early-asr", self.args("web"))
        self.assertNotIn("--trim-opening", self.args("web"))
        self.assertIn("fp16", self.args("avatar"))
        self.invoke("stop")
        self.invoke("start", AVATARRT_PLAYBACK_PROFILE="stable", AVATARRT_LATENCY_TRIAL="0")
        self.assertIn("--early-clause", self.args("web"))
        self.assertNotIn("--early-asr", self.args("web"))
        self.assertNotIn("--trim-opening", self.args("web"))
        self.assertNotIn("--cuda-graph", self.args("dialogue"))
        self.assertNotIn("fp16", self.args("avatar"))
        self.assertNotIn("--adaptive-batch", self.args("avatar"))
        args = self.args("avatar")
        self.assertEqual(args[args.index("--first-batch")+1], "2")

    def test_named_instance_explicit_sharing_and_environment_override(self):
        (self.root / "tts-env").symlink_to(self.root / "env", target_is_directory=True)
        (self.root / "lab.env").write_text("# example\nAVATARRT_INSTANCE=lab\nAVATARRT_BASE_PORT=40000\n"
                                           "AVATARRT_TTS_VOICE=Ryan\nAVATARRT_SHARE_GPU=1\n"
                                           "AVATARRT_MAX_SESSIONS=3\nAVATARRT_LATENCY_TRIAL=0\n")
        self.env.update(AVATARRT_BASE_PORT="41100", BUSY_GPU="1", AVATARRT_PUBLIC_ORIGIN="https://avatar.test")
        self.invoke("--env-file", "lab.env", "start")
        web = self.args("lab-web")
        self.assertEqual(web[web.index("--max-sessions")+1], "3")
        self.assertEqual(web[web.index("--public-origin")+1], "https://avatar.test")
        self.assertIn("http://127.0.0.1:41101/v1/chat/completions", web)
        self.assertIn("http://127.0.0.1:41102/v1/audio/speech", web)
        self.assertIn("http://127.0.0.1:41103", web)
        self.assertIn(str(self.root / "tts-env/bin/python"), self.args("lab-speech"))
        self.assertIn(str(self.root / "instances/lab/data/portrait-library"), self.args("lab-avatar"))
        self.assertNotIn("--early-clause", web)
        self.assertNotIn("--first-batch", self.args("lab-avatar"))
        self.assertIn("Ryan", self.args("lab-speech"))
        self.assertIn("Ryan", web)
        self.invoke("stop")
        self.assertTrue(self.unit("lab-web").exists())
        self.invoke("stop", "--env-file", "lab.env")
        self.assertFalse(self.unit("lab-web").exists())

    def test_vp8_is_an_optional_gateway_dependency(self):
        self.invoke("doctor", MISSING="av")
        self.assertIn("av", self.invoke("doctor", code=1, AVATARRT_VIDEO_CODEC="vp8", MISSING="av"))
        codec = self.repo / "av.py"
        codec.write_text("def Codec(name, mode):\n    if name == 'libvpx':\n        raise ValueError('unavailable')\n")
        self.assertIn("libvpx", self.invoke("start", code=1, AVATARRT_VIDEO_CODEC="vp8"))
        self.assertFalse((self.root / "mutations").exists())
        codec.write_text("def Codec(name, mode): pass\n")
        self.invoke("start", AVATARRT_VIDEO_CODEC="vp8")
        args = self.args("web")
        self.assertEqual(args[args.index("--video-codec") + 1], "vp8")

    def test_indextts_uses_isolated_lora_and_wav(self):
        opts = dict(AVATARRT_TTS_BACKEND="indextts", MISSING="faster_qwen3_tts")
        (self.root / "indextts-env").symlink_to(self.root / "env")
        lab = self.root / "indextts-lab"
        self.assertIn("adapter_model.safetensors", self.invoke("doctor", code=1, **opts))
        for name in ("runtime/indextts/infer_v2_5.py", "fixed_v1/lora_model.py", "fixed_v1/text_alignment.py",
                     "runtime/checkpoints/config.yaml", "runtime/checkpoints/gpt.pth",
                     "runtime/checkpoints/s2mel.pth", "runtime/checkpoints/codec.pth",
                     "data/aishell3_SSB0005/train/wav/SSB0005/SSB00050010.wav",
                     "results/SSB0005_lora_run001/checkpoints/epoch_008/adapter/adapter_config.json",
                     "results/SSB0005_lora_run001/checkpoints/epoch_008/adapter/adapter_model.safetensors"):
            (lab / name).parent.mkdir(parents=True, exist_ok=True)
            (lab / name).write_bytes(b"model")
        self.invoke("doctor", code=2, **opts, AVATARRT_TTS_FORMAT="pcm")
        self.invoke("doctor", code=1, **opts, AVATARRT_TTS_VOICE="other")
        self.invoke("start", **opts)
        self.assertIn("avatarrt.adapters.tts.indextts.worker", self.args("speech"))
        self.assertIn(str(self.root / "indextts-env/bin/python"), self.args("speech"))
        self.assertIn(str(lab), self.args("speech"))
        for value in ("wav", "IndexTTS-2.5", "SSB0005_v1"):
            self.assertIn(value, self.args("web"))

    def test_vits_requires_only_its_own_assets_and_uses_wav(self):
        opts = dict(AVATARRT_TTS_BACKEND="vits", MISSING="faster_qwen3_tts")
        models = self.root / "models"
        (models / "Qwen3-TTS-12Hz-0.6B-CustomVoice").rename(models / "unused")
        directory = models / "vits-icefall-zh-aishell3"
        directory.mkdir()
        self.assertIn("number.fst", self.invoke("doctor", code=1, **opts))
        for name in ("model.onnx", "tokens.txt", "lexicon.txt", "phone.fst", "date.fst", "number.fst"):
            (directory / name).write_bytes(b"model")
        self.invoke("start", **opts)
        self.assertIn("avatarrt.adapters.tts.vits.worker", self.args("speech"))
        self.assertIn("vits-icefall-zh-aishell3", self.args("web"))
        self.assertNotIn("--trim-opening", self.args("web"))
        self.assertNotIn("--tts-speakers", self.args("web"))
        for option, expected in (("--tts-format", "wav"), ("--tts-voice", "66")):
            web = self.args("web")
            self.assertEqual(web[web.index(option) + 1], expected)
        self.invoke("stop", **opts)
        self.invoke("start", **opts, AVATARRT_TTS_VOICE="0", AVATARRT_TTS_SPEAKERS="173,0,42,42")
        self.assertEqual(self.args("speech")[-7:-2], ["--voice", "0", "--speakers", "173", "42"])

    def test_vits_rejects_invalid_format_and_preset(self):
        for name, value in (("TTS_VOICE", "174"), ("TTS_VOICE", "-1"), ("TTS_SPEAKERS", "1,Serena"),
                            ("TTS_FORMAT", "pcm"), ("TTS_BACKEND", "bad")):
            settings = {"AVATARRT_TTS_BACKEND": "vits", f"AVATARRT_{name}": value}
            code = 1 if name == "TTS_SPEAKERS" or value == "174" else 2
            self.assertIn(f"AVATARRT_{name}", self.invoke("doctor", code=code, **settings))
        self.assertFalse((self.root / "mutations").exists())

    def test_speaker_choices_are_shared_and_may_be_disabled(self):
        self.invoke("start", AVATARRT_TTS_SPEAKERS="", AVATARRT_LIBRARY="0")
        self.assertIn("--no-library", self.args("web"))
        self.assertNotIn("--tts-speakers", self.args("web"))
        self.assertNotIn("--speakers", self.args("speech"))
        self.invoke("stop")
        self.assertIn("AVATARRT_TTS_SPEAKERS", self.invoke("doctor", code=1, AVATARRT_TTS_SPEAKERS="missing"))
        self.invoke("start", AVATARRT_TTS_SPEAKERS="Serena,Ryan,ryan")
        self.assertEqual(self.args("web").count("Ryan"), 1)
        self.assertEqual(self.args("speech").count("Ryan"), 1)
        self.assertEqual(self.args("web").count("Serena"), 1)

    def test_prompt_file_is_resolved_against_the_deployment_root(self):
        role = self.root / "role.txt"
        self.assertIn("SYSTEM_PROMPT_FILE", self.invoke("doctor", code=2, AVATARRT_SYSTEM_PROMPT_FILE="role.txt"))
        role.write_text("面向来访者简洁讲解。")
        self.invoke("start", AVATARRT_SYSTEM_PROMPT_FILE="role.txt")
        args = self.args("web")
        self.assertEqual(args[args.index("--system-prompt-file")+1], str(role))
        self.assertNotIn(role.read_text(), args)

    def test_foreign_owner_prevents_partial_stop(self):
        self.invoke("start")
        path = self.unit("dialogue")
        data = json.loads(path.read_text())
        path.write_text(json.dumps({**data, "wd": "/some/other/checkout"}))
        for action in ("doctor", "start", "stop"):
            self.assertIn("AVATARRT_INSTANCE", self.invoke(action, code=1, AVATARRT_SHARE_GPU="1"))
        self.assertNotIn("stop", (self.root / "mutations").read_text())

    def test_rollback_stops_only_new_units_and_rechecks_gpu(self):
        self.invoke("start", code=1, BUSY_AFTER="dialogue")
        self.assertFalse(self.unit("dialogue").exists())
        self.invoke("start", code=1, REPLACED="avatar")
        self.assertTrue(self.unit("avatar").exists())
        self.assertFalse(self.unit("speech").exists())
        self.assertFalse(self.unit("dialogue").exists())

    def test_invalid_settings_and_literal_env_file(self):
        for option, value in (("BASE_PORT", "65533"), ("INSTANCE", "../name"), ("MAX_SESSIONS", "0"),
                              ("MAX_SESSIONS", "33"), ("PUBLIC_ORIGIN", "http://x/app"),
                              ("SHARE_GPU", "yes"), ("TTS_FORMAT", "mp3")):
            self.assertIn(option, self.invoke("start", code=2, **{"AVATARRT_"+option: value}))
        (self.root / "bad.env").write_text("AVATARRT_TTS_VOICE=$(echo marker > executed)\n")
        self.invoke("doctor", "--env-file", "bad.env", code=2)
        self.assertFalse((self.root / "executed").exists())
        self.invoke("start", code=1, BUSY_GPU="1")
        self.invoke("start", code=1, AVATARRT_SHARE_GPU="1", BUSY_PORT="19380")
        self.assertFalse((self.root / "mutations").exists())

    def test_musetalk_graph_requires_the_realtime_profile(self):
        self.env.update(AVATARRT_AVATAR_BACKEND="musetalk", BACKEND="musetalk")
        (self.root / "musetalk-env").symlink_to(self.root / "env", target_is_directory=True)
        for file in ("musetalkV15/unet.pth", "musetalkV15/musetalk.json", "sd-vae/config.json",
                     "sd-vae/diffusion_pytorch_model.bin", "whisper/config.json",
                     "whisper/preprocessor_config.json", "whisper/model.safetensors"):
            target = self.root / "musetalk-models" / file
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"model")
        self.invoke("start")
        self.assertNotIn("--cuda-graph", self.args("avatar"))
        self.invoke("stop")
        self.invoke("start", AVATARRT_PLAYBACK_PROFILE="realtime")
        self.assertIn("--cuda-graph", self.args("avatar"))

    def test_livetalking_uses_registered_artifact_without_video_or_library(self):
        self.env.update(AVATARRT_AVATAR_BACKEND="livetalking", BACKEND="livetalking",
                        AVATARRT_AVATAR_PYTHON=str(self.root / "env/bin/python"))
        self.assertIn("LIVETALKING_AVATAR", self.invoke("doctor", code=2, AVATARRT_LIVETALKING_AVATAR="../bad"))
        (self.root / "assets/portrait.mp4").unlink()
        (self.root / "models/s3fd-619a316812.pth").unlink()
        (self.root / "models/wav2lip256.pth").unlink()
        self.assertIn("ditto.json", self.invoke("doctor", code=1))
        for name in ("livetalking/avatars/ditto_avatar.py", "livetalking/avatars/ditto/engines.py",
                     "livetalking/avatars/ditto/look.py", "livetalking/utils/logger.py", "livetalking/registry.py",
                     "livetalking/avatars/ditto/session.py", "livetalking/avatars/ditto/tags.py",
                     "livetalking/avatars/ditto/xemo.py", "livetalking/avatars/audio_features/pcm.py",
                     "ditto-probe/core/atomic_components/cfg.py",
                     "ditto-weights/ditto_cfg/v0.4_hubert_cfg_pytorch.pkl",
                     "ditto-weights/ditto_pytorch/aux_models/hubert_streaming_fix_kv.onnx",
                     "ditto-weights/ditto_pytorch/models/stitch_network.pth",
                     "ditto-weights/lmdm_v0.4_hubert_fp16_trt10.engine",
                     "ditto-weights/warp_b5_engines/decoder_b5_fp16.engine",
                     *(f"ditto-weights/warp_hybrid_engines/hyb_seg{s}.engine" for s in "ABC"),
                     *("livetalking/data/avatars/demo/" + file for file in (
                         "ditto.json", "M_c2o.pkl", "full_imgs/00000000.png", "f_s/00000000.npy",
                         "x_s_info/00000000.npz"))):
            path = self.root / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text("{}")
        config = {"AVATARRT_LIVETALKING_AVATAR": "demo"}
        self.assertIn("onnxruntime", self.invoke("doctor", code=1, MISSING="onnxruntime", **config))
        self.assertFalse((self.root / "mutations").exists())
        self.invoke("start", **config)
        self.assertIn("avatarrt.adapters.avatar.livetalking.worker", self.args("avatar"))
        self.assertIn("demo", self.args("avatar"))
        self.assertNotIn("--video", self.args("avatar"))
        self.assertIn("--avatar-emotions", self.args("web"))
        self.assertEqual(self.args("web")[self.args("web").index("--buffer-ms") + 1], "480")
        self.assertIn("--no-library", self.args("web"))

    def test_named_ditto_uses_private_workspace_and_shared_weights(self):
        weights = self.root / "ditto-weights"
        self.env.update(AVATARRT_INSTANCE="demo", AVATARRT_AVATAR_BACKEND="ditto", BACKEND="ditto",
                        AVATARRT_DITTO_DECODER_BATCH="", AVATARRT_AVATAR_PYTHON="")
        (self.root / "ditto-env").symlink_to(self.root / "env", target_is_directory=True)
        for file in ("ditto_cfg/v0.4_hubert_cfg_pytorch.pkl", "warp_b10_engines/decoder_b10_fp16.engine",
                     "warp_hybrid_engines/hyb_segA.engine", "warp_hybrid_engines/hyb_segB.engine",
                     "warp_hybrid_engines/hyb_segC.engine", "ditto_pytorch/aux_models/2d106det.onnx",
                     "ditto_pytorch/aux_models/det_10g.onnx", "ditto_pytorch/aux_models/face_landmarker.task",
                     "ditto_pytorch/aux_models/hubert_streaming_fix_kv.onnx", "ditto_pytorch/aux_models/landmark203.onnx",
                     "ditto_pytorch/models/appearance_extractor.pth", "ditto_pytorch/models/motion_extractor.pth",
                     "ditto_pytorch/models/stitch_network.pth", "ditto_pytorch/models/lmdm_v0.4_hubert.pth"):
            path = weights / file
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("fixture")
        work = self.root / "instances/demo"
        self.invoke("doctor")
        self.assertFalse(work.exists())
        self.invoke("start")
        args = self.args("demo-avatar")
        self.assertEqual(args[args.index("--workspace")+1], str(work))
        self.assertEqual((work / "ditto-weights").resolve(), weights)
        self.assertNotIn("--first-batch", args)

    def test_lock_and_stale_gpu_worker_preserve_prior_services(self):
        import fcntl
        with (self.root / "avatarrt-3060.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.invoke("start", code=1)
            self.assertFalse((self.root / "mutations").exists())
        self.invoke("start")
        for role in ("web", "avatar", "speech"):
            self.unit(role).unlink()
        self.invoke("start", code=1, BACKEND="ditto")
        self.assertTrue(self.unit("dialogue").exists())
        self.assertFalse(self.unit("speech").exists())
        self.assertFalse(self.unit("avatar").exists())
