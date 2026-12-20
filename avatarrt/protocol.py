"""WebSocket commands for a single voice call."""
import asyncio
import json
from time import monotonic

from aiohttp import WSMsgType

from .adapters.avatar.expression import schedule
from .session import Session
from .voice_input import VoiceInput

WRITE_TIMEOUT = 15
ACK_INTERVAL = 16  # 512 ms of microphone samples.
VOICE_ACK_TIMEOUT_CODE = 4008


def number(data, key, *, minimum=1):
    value = data.get(key)
    if type(value) is not int or not minimum <= value < 2**32:
        raise ValueError(f"无效的 {key}")
    return value


async def conversation(ws, services, recognizer, detector_factory, metrics, *, binary, trim_opening=False,
                       encoder_factory=None):
    recognizing = started = first_phrase = None

    async def send(event):
        nonlocal recognizing, started, first_phrase
        try:
            async with asyncio.timeout(WRITE_TIMEOUT):
                if isinstance(event, bytes):
                    await ws.send_bytes(event)
                else:
                    await ws.send_json(event)
        except TimeoutError as exc:
            await ws.close(code=1013, message=b"Slow client", drain=False)
            raise ConnectionError("客户端写入超时") from exc
        kind = "media" if isinstance(event, bytes) else event["type"]
        if kind == "media":
            metrics.frames += 1
            if started is not None:
                metrics.first_frame.observe(monotonic() - started)
                started = None
        elif kind == "text" and first_phrase is not None:
            metrics.first_phrase.observe(monotonic() - first_phrase)
            first_phrase = None
        elif kind == "voice":
            if event["state"] == "recognizing":
                recognizing = monotonic()
            elif event["state"] == "transcript" and recognizing is not None:
                metrics.transcription.observe(monotonic() - recognizing)
                recognizing = None
            elif event["state"] == "error":
                metrics.failures += 1
        elif kind == "error":
            metrics.failures += 1

    default = next(iter(services.speakers.values()))
    session = Session(services.dialogue, default, services.avatar, send, binary_media=binary,
                      trim_opening=trim_opening, encoder_factory=encoder_factory, metrics=metrics)

    def interrupt():
        turn = session.active
        if turn is not None:
            session.interrupt(turn)
        return turn

    voice = VoiceInput(recognizer, detector_factory, send, interrupt)

    received_frames = None

    async def command(data):
        nonlocal started, first_phrase, received_frames
        if not isinstance(data, dict):
            raise ValueError("需要 JSON 对象")
        kind = data.get("type")
        if kind in ("voice_start", "voice_stop", "voice_commit"):
            capture = number(data, "capture")
            if kind == "voice_start":
                ack = data.get("ack", False)
                if not isinstance(ack, bool):
                    raise ValueError("无效的 ack")
                hold = data.get("hold", False)
                if not isinstance(hold, bool):
                    raise ValueError("无效的 hold")
                detector = None
                if "pause_ms" in data:
                    pause = number(data, "pause_ms")
                    if hold or not services.pause_detectors or pause not in services.pause_detectors:
                        raise ValueError("不支持所选的句尾等待时长")
                    detector = services.pause_detectors[pause]
                await voice.start(capture, hold=hold, detector_factory=detector)
                received_frames = 0 if ack and voice.capture == capture else None
                if received_frames is not None:
                    await send(dict(type="voice_ack", capture=capture, frames=0))
            elif capture == voice.capture:
                if kind == "voice_stop":
                    voice.stop()
                elif not await voice.commit():
                    return
                received_frames = None
            return
        turn = number(data, "turn")
        if kind == "ask":
            if turn <= session.last_turn:
                raise ValueError("轮次已过期")
            ref = data.get("voice")
            expressions = ()
            if services.avatar_emotions and "expressions" in data:
                expressions = schedule(data.pop("expressions"))
            if not data.keys() <= {"type", "turn", "voice", "speaker", "start_frame"} or not isinstance(ref, dict):
                raise ValueError("只接受语音提问")
            if ref.keys() != {"capture", "revision"}:
                raise ValueError("无效语音请求")
            speaker = default
            if "speaker" in data:
                name = data["speaker"]
                if not isinstance(name, str) or name not in services.speakers:
                    raise ValueError("无效音色")
                speaker = services.speakers[name]
            start_frame = None if data.get("start_frame") is None else number(data, "start_frame", minimum=0)
            question = voice.take_transcript(number(ref, "capture"), number(ref, "revision"))
            if question is None:
                await send(dict(type="error", turn=turn, text="这段语音已过期"))
                return
            session.start(turn, question, start_frame=start_frame, speech=speaker, expressions=expressions)
            started = first_phrase = monotonic()
        elif kind == "stop":
            session.interrupt(turn)
        elif kind == "played":
            session.played(turn)
        elif kind == "media_progress":
            session.media_progress(turn, number(data, "offset", minimum=0))
        else:
            raise ValueError("未知指令")

    invalid = False
    try:
        async for msg in ws:
            if msg.type == WSMsgType.BINARY:
                await voice.receive(msg.data)
                if received_frames is not None and voice.capture is not None:
                    received_frames += 1
                    if received_frames % ACK_INTERVAL == 0:
                        await send(dict(type="voice_ack", capture=voice.capture, frames=received_frames))
            elif msg.type == WSMsgType.TEXT:
                await command(json.loads(msg.data))
            else:
                break
    except (ValueError, RecursionError):
        metrics.invalid += 1
        invalid = True
    finally:
        if ws.close_code == VOICE_ACK_TIMEOUT_CODE:
            metrics.voice_ack_timeouts += 1
        voice.stop()
        await session.close()
    if invalid:
        # Cancel recognition and release the model before waiting for the peer's close reply.
        await ws.close(code=1008, message=b"Invalid request", drain=False)
