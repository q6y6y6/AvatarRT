"""Pace a single WebRTC reply on its Opus clock. Only the audio consumer advances time."""
import asyncio
from collections import deque
from fractions import Fraction
import struct

import av
from aiortc import AudioStreamTrack, VideoStreamTrack

RATE = 22050
SAMPLES = RATE // 50
TICK = 2 * SAMPLES
HEADER = struct.Struct("!IIII")


class Playout:
    def __init__(self):
        self.phase = 0
        self.frames = deque()
        self.changes = asyncio.Event()
        self.receipts = asyncio.Queue(maxsize=8)
        self.time = 0
        self.clear()

    def clear(self, turn=0):
        self.turn = turn
        self.input_offset = 0
        self.output_offset = self.reported = 0
        self.frames.clear()
        self.part = b""
        self.playing = self.ended = self.finished = False
        self.picture = None

    def push(self, packet):
        turn, offset, phase, size = HEADER.unpack_from(packet)
        if not self.turn or turn != self.turn:
            return
        if (self.ended or offset != self.input_offset or size % 2 or not 0 < size <= 2 * TICK
                or len(packet) <= HEADER.size + size or len(self.frames) >= 64):
            raise ValueError("invalid upstream media")
        data = packet[HEADER.size:]
        self.frames.append((data[:size], data[size:], phase))
        self.input_offset += size // 2

    def end(self):
        if not self.input_offset:
            raise ValueError("upstream produced no audio")
        self.ended = True
        self._report()

    def _report(self):
        self.finished = self.ended and self.output_offset == self.input_offset
        if self.finished or self.output_offset - self.reported >= RATE // 5:
            self.reported = self.output_offset
            self.receipts.put_nowait((self.turn, self.output_offset, self.finished))

    def tick(self):
        if self.finished:
            return bytes(TICK)
        if not self.playing:
            if len(self.frames) < 4 and not self.ended:
                return bytes(TICK)
            self.playing = True
        if not self.part:
            if not self.frames:
                if not self.ended:
                    self.playing = False
                return bytes(TICK)
            self.part, self.picture, self.phase = self.frames.popleft()
        pcm, self.part = self.part[:TICK], self.part[TICK:]
        self.output_offset += len(pcm) // 2
        self._report()
        return pcm.ljust(TICK, b"\0")


class Audio(AudioStreamTrack):
    def __init__(self, call):
        super().__init__()
        self.call = call
        self.next_at = 0
        self.index = 0

    async def recv(self):
        loop = asyncio.get_running_loop()
        if self.next_at > loop.time():
            await asyncio.sleep(self.next_at - loop.time())
        self.next_at = max(loop.time(), self.next_at + 0.02) if self.next_at else loop.time() + 0.02
        frame = av.AudioFrame(format="s16", layout="mono", samples=SAMPLES)
        frame.sample_rate = RATE
        frame.time_base = Fraction(1, RATE)
        frame.pts = self.index * SAMPLES
        frame.planes[0].update(self.call.tick())
        if self.index % 2 == 0:
            self.call.time = self.index * 1800
            self.call.changes.set()
        self.index += 1
        return frame


class Video(VideoStreamTrack):
    def __init__(self, call, idle):
        super().__init__()
        self.call = call
        self.idle = idle
        self.decoder = av.CodecContext.create("mjpeg", "r")
        self.decoder.thread_count = 1

    async def recv(self):
        await self.call.changes.wait()
        self.call.changes.clear()
        pts, jpeg = self.call.time, self.call.picture
        if jpeg is None:
            phase = self.call.phase
            self.call.phase = (phase + 1) % self.idle.period
            jpeg = await self.idle.fetch(phase)
        frame, = await asyncio.to_thread(self.decoder.decode, av.Packet(jpeg))
        # A decoded JPEG is an intra frame. Let the negotiated encoder decide keyframes.
        frame.pict_type = 0
        frame.pts, frame.time_base = pts, Fraction(1, 90000)
        return frame


class MicrophoneStalled(Exception):
    pass


async def microphone(track, ws, listening):
    converter = av.AudioResampler(format="s16", layout="mono", rate=16000)
    pcm = bytearray()
    while True:
        try:
            async with asyncio.timeout(5 if listening.is_set() else 16):
                frame = await track.recv()
        except TimeoutError:
            raise MicrophoneStalled from None
        if not listening.is_set():
            continue
        for converted in converter.resample(frame):
            pcm.extend(converted.to_ndarray().tobytes())
        while len(pcm) >= 1024:
            await ws.send_bytes(bytes(pcm[:1024]))
            del pcm[:1024]
