"""Controlled microphone frames for voice and WebSocket tests."""
import unittest

from avatarrt.adapters.contracts import INPUT_FRAME_SAMPLES

SPEECH = b"\x01\x00" * INPUT_FRAME_SAMPLES
SILENCE = b"\x00\x00" * INPUT_FRAME_SAMPLES


class Detector:
    def __init__(self):
        self.speech = None

    def accept(self, samples):
        if samples[0] == 1 / 32768:
            self.speech = samples
            return True, []
        speech, self.speech = self.speech, None
        return False, [speech] if speech is not None else []


class VoiceGatewayTestCase(unittest.IsolatedAsyncioTestCase):
    async def start_microphone(self, socket):
        await socket.send_json(dict(type="voice_start", capture=1))
        event = await socket.receive_json(timeout=2)
        self.assertEqual((event["type"], event["state"], event["capture"]), ("voice", "listening", 1))

    async def ask_by_voice(self, socket, turn, question, *, stopped_turn=None):
        await socket.send_bytes(SPEECH)
        await socket.send_bytes(SILENCE)
        for state in ("speaking", "recognizing", "transcript"):
            event = await socket.receive_json(timeout=2)
            self.assertEqual((event["type"], event["state"], event["capture"]), ("voice", state, 1))
            if state == "speaking":
                self.assertEqual(event["stopped_turn"], stopped_turn)
        self.assertEqual(event["text"], question)
        await socket.send_json(dict(type="ask", turn=turn, voice=dict(capture=1, revision=event["revision"])))
