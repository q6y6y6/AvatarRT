import argparse
from collections.abc import Callable
from functools import partial
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from aiohttp import web

from .adapters import Recognizer, VoiceActivityDetector
from .adapters.asr.paraformer import Paraformer
from .adapters.asr.sensevoice import SenseVoice
from .adapters.avatar.http_avatar import HTTPAvatar, StreamingHTTPAvatar
from .adapters.dialogue.http_dialogue import HTTPDialogue, SYSTEM_PROMPT
from .adapters.tts.http_speech import HTTPSpeech
from .adapters.vad.sherpa import PAUSE_OPTIONS_MS, WINDOW_SIZES, SherpaVAD, validate_vad_model
from .gateway import Services, create_gateway
from .settings import max_sessions as parse_max_sessions, prompt_text, public_origin
from .vp8 import check_vp8

RECOGNIZERS = {"sensevoice": SenseVoice, "paraformer": Paraformer}
DEFAULT_LLM_URL = "http://127.0.0.1:19190/v1/chat/completions"


def read_key(path):
    with path.open(encoding="ascii") as source:
        key = source.read(8193)
    if not key.strip() or len(key) > 8192 or any(not "!" <= char <= "~" for char in key.strip()):
        raise ValueError("密钥文件需要一行非空的 ASCII 令牌")
    return key.strip()


def service_probe(url, health_url, headers):
    # Never forward a credential to an inferred route or to another origin.
    if health_url is None:
        return urljoin(url, "/health"), None
    same_origin = urlsplit(health_url)[:2] == urlsplit(url)[:2]
    return health_url, headers if same_origin else None


def create_app(recognizer: Recognizer, detector_factory: Callable[[], VoiceActivityDetector], *,
               llm_url=DEFAULT_LLM_URL, llm_model="default_model", tts_url, tts_model, tts_voice,
               avatar_url, avatar_input="phrase", tts_format="wav", early_clause=False, buffer_ms=320,
               max_sessions=1, public_origin=None, llm_health_url=None, tts_health_url=None, tts_speakers=(),
               llm_key=None, tts_key=None, system_prompt=SYSTEM_PROMPT, library=True, trim_opening=False,
               video_codec="jpeg", pause_detectors=None, avatar_emotions=False):
    if video_codec == "vp8":
        check_vp8()
    elif video_codec != "jpeg":
        raise ValueError("未知的视频格式")
    max_sessions = parse_max_sessions(max_sessions)
    llm_headers = {"Authorization": f"Bearer {llm_key}"} if llm_key is not None else None
    tts_headers = {"Authorization": f"Bearer {tts_key}"} if tts_key is not None else None
    probes = {
        "dialogue": service_probe(llm_url, llm_health_url, llm_headers),
        "speech": service_probe(tts_url, tts_health_url, tts_headers),
        "avatar": (avatar_url.rstrip("/") + "/health", None),
    }

    def make_services(client):
        dialogue = HTTPDialogue(client, llm_url, llm_model, early_clause=early_clause,
                                system_prompt=system_prompt, headers=llm_headers)
        speakers = {voice: HTTPSpeech(client, tts_url, tts_model, voice, tts_format, headers=tts_headers)
                    for voice in (tts_voice, *tts_speakers)}
        if avatar_input == "phrase":
            avatar = HTTPAvatar(client, avatar_url)
        else:
            avatar = StreamingHTTPAvatar(client, avatar_url, pipeline=avatar_input == "pipeline")
        return Services(dialogue, speakers, avatar, pause_detectors, avatar_emotions)

    return create_gateway(recognizer, detector_factory, make_services, avatar_url=avatar_url, probes=probes,
                          buffer_ms=buffer_ms, max_sessions=max_sessions, public_origin=public_origin,
                          library=library, trim_opening=trim_opening, video_codec=video_codec)


def validate_endpoint(parser, flag, value, *, base=False):
    try:
        url = urlsplit(value)
        valid_location = not (url.query or url.fragment) if base else url.path not in ("", "/")
        if url.scheme in ("http", "https") and url.hostname and url.port != 0 and valid_location:
            return
    except ValueError:
        pass
    parser.error(f"{flag} 需要完整的 HTTP 或 HTTPS 接口地址")


def main(argv=None):
    parser = argparse.ArgumentParser(description="AvatarRT 实时语音数字人服务")
    parser.add_argument("--max-sessions", type=parse_max_sessions, default=1,
                        help="同时接入的通话数，1 至 32，默认 1")
    parser.add_argument("--no-library", action="store_true", help="保留当前人物，关闭网页人物库和管理 API")
    parser.add_argument("--public-origin", type=public_origin, help="反向代理的完整外部来源，如 https://avatar.example.org")
    parser.add_argument("--llm-health-url", help="外部对话服务的就绪检查地址，默认使用 /health")
    parser.add_argument("--tts-health-url", help="外部语音服务的就绪检查地址，默认使用 /health")
    parser.add_argument("--llm-key-file", type=Path, help="对话服务的 Bearer 令牌文件")
    parser.add_argument("--tts-key-file", type=Path, help="合成服务的 Bearer 令牌文件")
    parser.add_argument("--system-prompt-file", type=Path, help="服务端角色与回答风格，UTF-8 文本")
    parser.add_argument("--llm-url", default=DEFAULT_LLM_URL)
    parser.add_argument("--llm-model", default="default_model")
    parser.add_argument("--tts-url", required=True, help="完整的 HTTP 语音合成接口地址")
    parser.add_argument("--tts-model", required=True, help="语音合成服务使用的模型名或路径")
    parser.add_argument("--tts-voice", required=True, help="语音合成服务使用的音色")
    parser.add_argument("--tts-speakers", nargs="+", default=(), help="允许浏览器按轮选择的其他预设音色")
    parser.add_argument("--trim-opening", action="store_true",
                        help="首个回答句段仅在确认前导静音后缩短最多 120 毫秒，保留起音")
    parser.add_argument("--video-codec", choices=("jpeg", "vp8"), default="jpeg",
                        help="允许支持 WebCodecs 的浏览器使用 VP8，需安装可选依赖")
    parser.add_argument("--buffer-ms", type=int, choices=(80, 160, 320, 480), default=320,
                        help="浏览器未指定缓冲参数时使用的音画预缓冲时长")
    parser.add_argument("--avatar-input", choices=("phrase", "stream", "pipeline"), default="phrase",
                        help="整句人物接口、流式接口，或提前发送下一个 PCM 包的流式接口")
    parser.add_argument("--tts-format", choices=("wav", "pcm", "pcm-24k"), default="wav",
                        help="整句 WAV、带 X-PCM-Rate 的 PCM 或标准 24 kHz 裸 PCM")
    parser.add_argument("--avatar-emotions", action="store_true", help="启用支持表情参数的人物服务")
    parser.add_argument("--avatar-url", required=True, help="人物驱动 HTTP 服务的基础地址")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--asr", choices=RECOGNIZERS, default="sensevoice")
    parser.add_argument("--vad", choices=WINDOW_SIZES, default="silero")
    parser.add_argument("--asr-model-dir", type=Path, required=True,
                        help="包含 model.int8.onnx 和 tokens.txt 的识别模型目录")
    parser.add_argument("--vad-model", type=Path, required=True,
                        help="所选 VAD 的 ONNX 权重路径")
    parser.add_argument("--early-asr", action="store_true",
                        help="实验性提前识别，仅支持单会话 SenseVoice 和 Silero，仍等待完整句尾")
    parser.add_argument("--early-clause", action="store_true", help="允许在第一个完整分句处开始朗读")
    parser.add_argument("--vad-onset-ms", type=int, choices=(100, 150, 200), default=200,
                        help="确认开口所需的最短语音时长")
    args = parser.parse_args(argv)
    if args.early_asr and (args.max_sessions != 1 or args.asr != "sensevoice" or args.vad != "silero"):
        parser.error("--early-asr 需要 --max-sessions 1、--asr sensevoice 和 --vad silero")
    if not 1 <= args.port <= 65535:
        parser.error("--port 范围为 1 至 65535")
    for service in ("llm", "tts"):
        url = getattr(args, f"{service}_health_url")
        if url is not None:
            validate_endpoint(parser, f"--{service}-health-url", url)
    validate_endpoint(parser, "--llm-url", args.llm_url)
    validate_endpoint(parser, "--tts-url", args.tts_url)
    validate_endpoint(parser, "--avatar-url", args.avatar_url, base=True)
    for name in ("llm_model", "tts_model", "tts_voice"):
        if not getattr(args, name).strip():
            parser.error(f"--{name.replace('_', '-')} 不能为空")
    if args.tts_speakers and any(not v.strip() or v != v.strip() or len(v) > 64
                                 for v in (args.tts_voice, *args.tts_speakers)):
        parser.error("可选音色名称为 1 至 64 个字符，首尾不能有空格")
    try:
        llm_key = read_key(args.llm_key_file) if args.llm_key_file else None
        tts_key = read_key(args.tts_key_file) if args.tts_key_file else None
        prompt = prompt_text(args.system_prompt_file) if args.system_prompt_file else SYSTEM_PROMPT
    except (OSError, ValueError):
        parser.error("请检查密钥和系统提示文件是否可读、格式正确且非空")
    try:
        validate_vad_model(args.vad_model, args.vad)
        recognizer = RECOGNIZERS[args.asr](args.asr_model_dir)
        detector = partial(SherpaVAD, args.vad_model, args.vad, onset_ms=args.vad_onset_ms, early_asr=args.early_asr)
        app = create_app(recognizer, detector,
                         pause_detectors={ms: partial(detector, pause_ms=ms) for ms in PAUSE_OPTIONS_MS},
                         llm_url=args.llm_url, llm_model=args.llm_model, tts_url=args.tts_url,
                         tts_model=args.tts_model, tts_voice=args.tts_voice, tts_speakers=args.tts_speakers,
                         avatar_url=args.avatar_url, system_prompt=prompt, llm_key=llm_key, tts_key=tts_key,
                         library=not args.no_library, trim_opening=args.trim_opening, video_codec=args.video_codec,
                         avatar_input=args.avatar_input, avatar_emotions=args.avatar_emotions,
                         tts_format=args.tts_format, early_clause=args.early_clause,
                         buffer_ms=args.buffer_ms, max_sessions=args.max_sessions, public_origin=args.public_origin,
                         llm_health_url=args.llm_health_url, tts_health_url=args.tts_health_url)
    except ModuleNotFoundError as exc:
        parser.error(f"{exc}。请安装 requirements.txt 中的依赖。")
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    web.run_app(app, host="127.0.0.1", port=args.port, handler_cancellation=True, access_log=None)


if __name__ == "__main__":
    main()
