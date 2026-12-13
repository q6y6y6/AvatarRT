"""Measure one authorized utterance against a local AvatarRT gateway, without playing or saving media."""
import argparse
import asyncio
from contextlib import asynccontextmanager, suppress
import json
import struct
from time import monotonic
import wave

import aiohttp
import numpy as np

INPUT_RATE, BLOCK, RATE = 16000, 512, 22050
HEADER = struct.Struct("!IIII")
RECEIVE_TIMEOUT = 30


class ProbeError(Exception):
    """Only local descriptions, never server content."""


def read_wav(path):
    with wave.open(str(path), "rb") as wav:
        count = wav.getnframes()
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, INPUT_RATE):
            raise ProbeError("需要 16 kHz 单声道 PCM16 WAV")
        if not 0 < count <= 25 * INPUT_RATE:
            raise ProbeError("请使用不超过 25 秒的单句语音")
        pcm = wav.readframes(count)
    if len(pcm) != count * 2:
        raise ProbeError("WAV 数据不完整")
    active = np.flatnonzero(np.abs(np.frombuffer(pcm, "<i2").astype(np.float32)) >= 0.01 * 32768)
    if not len(active):
        raise ProbeError("输入未达到语音测量门限")
    return pcm, (int(active[-1]) + 1) / INPUT_RATE


@asynccontextmanager
async def background(coro):
    task = asyncio.create_task(coro)
    try:
        yield task
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


async def microphone(ws, pcm, start):
    # Deliver each complete 32 ms capture on the original sample clock, then let VAD see silence.
    pcm += bytes(2 * INPUT_RATE)
    for pos in range(0, len(pcm), 2 * BLOCK):
        end = pos + 2 * BLOCK
        await asyncio.sleep(start + end / (2 * INPUT_RATE) - monotonic())
        await ws.send_bytes(pcm[pos:end].ljust(2 * BLOCK, b"\0"))


def control(message):
    if message.type == aiohttp.WSMsgType.CLOSE:
        raise ProbeError(f"网关提前关闭连接（{message.data}）")
    if message.type != aiohttp.WSMsgType.TEXT:
        raise ProbeError("连接提前关闭或缺少控制消息")
    data = json.loads(message.data)
    if not isinstance(data, dict):
        raise ProbeError("无效控制消息")
    if data.get("type") == "error" or data.get("state") == "error":
        raise ProbeError("网关报告本轮失败")
    return data


async def voice(ws, state):
    event = control(await ws.receive(timeout=RECEIVE_TIMEOUT))
    revision = event.get("revision")
    if (event.get("type") != "voice" or event.get("state") != state
            or type(event.get("capture")) is not int or event["capture"] != 1
            or type(revision) is not int or not 1 <= revision < 2**32):
        raise ProbeError("语音事件与本轮采集不匹配")
    return event


async def submit(ws, pcm, last, speaker):
    await ws.send_json(dict(type="voice_start", capture=1))
    ready = await voice(ws, "listening")
    start = monotonic()
    async with background(microphone(ws, pcm, start)):
        speaking = await voice(ws, "speaking")
        recognizing = await voice(ws, "recognizing")
        transcript = await voice(ws, "transcript")
        received = monotonic()
    revision = transcript["revision"]
    text = transcript.get("text")
    if revision <= ready["revision"] or speaking["revision"] != revision or recognizing["revision"] != revision:
        raise ProbeError("转写编号与当前语音不匹配")
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 300 or received < start + last:
        raise ProbeError("转写无效或提前分段，请使用单句语音")
    ask = dict(type="ask", turn=1, voice=dict(capture=1, revision=revision))
    if speaker is not None:
        ask["speaker"] = speaker
    submitted = monotonic()
    await ws.send_json(ask)
    return start + last, received, submitted


def audio(packet, offset, frame):
    if len(packet) < HEADER.size:
        raise ProbeError("媒体包头不完整")
    turn, position, source_frame, size = HEADER.unpack_from(packet)
    jpeg = HEADER.size + size
    if ((turn, position, source_frame) != (1, offset, frame) or not 0 < size <= 2 * RATE // 25 or size % 2
            or not 4 <= len(packet) - jpeg <= 512 * 1024
            or not packet.startswith(b"\xff\xd8", jpeg) or not packet.endswith(b"\xff\xd9")):
        raise ProbeError("媒体编号、采样偏移或音画格式错误")
    return np.frombuffer(packet, "<i2", size // 2, HEADER.size).astype(np.float32) / 32768


async def consume(ws, queue):
    # Pace acknowledgements separately so waiting for virtual playback does not delay reads.
    deadline = offset = 0
    while item := await queue.get():
        arrived, samples = item
        deadline = max(deadline, arrived) + samples / RATE
        await asyncio.sleep(deadline - monotonic())
        offset += samples
        await ws.send_json(dict(type="media_progress", turn=1, offset=offset))


async def answer(ws):
    queue = asyncio.Queue(maxsize=32)
    first = audible = phrase_start = None
    frames = offset = 0
    async with background(consume(ws, queue)) as playback:
        while True:
            message = await ws.receive(timeout=RECEIVE_TIMEOUT)
            arrived = monotonic()
            if message.type == aiohttp.WSMsgType.BINARY:
                if phrase_start is None:
                    raise ProbeError("缺少回复句段")
                samples = audio(message.data, offset, frames)
                if first is None:
                    first = arrived
                if audible is None and np.mean(samples ** 2) > 0.004 ** 2:
                    audible = arrived
                frames += 1
                offset += len(samples)
                await queue.put((arrived, len(samples)))
                continue
            event = control(message)
            if type(event.get("turn")) is not int or event["turn"] != 1:
                raise ProbeError("响应轮次不匹配")
            if phrase_start == offset:
                raise ProbeError("回复句段缺少音画")
            if event.get("type") == "end":
                break
            text = event.get("text")
            if event.get("type") != "text" or not isinstance(text, str) or not text.strip():
                raise ProbeError("意外的响应消息")
            phrase_start = offset
        if audible is None:
            raise ProbeError("未收到达到音量门限的媒体")
        await queue.put(None)
        await playback
        await ws.send_json(dict(type="played", turn=1))
    return first, audible, frames, offset


async def probe(path, port=8765, speaker=None):
    pcm, last = read_wav(path)
    async with asyncio.timeout(120), aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as client:
        async with client.ws_connect(f"ws://127.0.0.1:{port}/ws?media=binary") as ws:
            if ws.get_extra_info("peername") != ("127.0.0.1", port):
                raise ProbeError("实际连接与指定网关不符")
            end, transcript, submitted = await submit(ws, pcm, last, speaker)
            first, audible, frames, samples = await answer(ws)
    return dict(transcript_ms=round((transcript - end) * 1000, 1),
                first_media_ms=round((first - end) * 1000, 1),
                first_audible_packet_ms=round((audible - end) * 1000, 1),
                ask_to_media_ms=round((first - submitted) * 1000, 1),
                frames=frames, audio_ms=round(samples * 1000 / RATE, 1))


def main():
    parser = argparse.ArgumentParser(description="测量本机网关的单轮音画包到达耗时，不测量扬声器播放延迟")
    parser.add_argument("wav", help="已授权的 16 kHz 单声道 PCM16 单句 WAV")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--speaker", help="网关允许的音色名称")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("端口须为 1 至 65535")
    try:
        print(json.dumps(asyncio.run(probe(args.wav, args.port, args.speaker))))
    except ProbeError as exc:
        parser.exit(1, f"{exc}\n")
    except TimeoutError:
        parser.exit(1, "等待网关超时\n")
    except (aiohttp.ClientError, OSError, EOFError, ValueError, wave.Error, RecursionError):
        parser.exit(1, "无法读取 WAV、连接网关或解析响应\n")


if __name__ == "__main__":
    main()
