from fractions import Fraction
from importlib.util import find_spec
from unittest import TestCase, skipUnless

import numpy as np

from avatarrt.adapters.contracts import InvalidMedia
from avatarrt.vp8 import VP8Encoder, check_vp8


@skipUnless(find_spec("av"), "requires the optional VP8 extra")
class CodecTests(TestCase):
    def setUp(self):
        import av

        self.av = av
        check_vp8()

    def jpeg(self, width=160):
        pixels = np.tile(np.linspace(0, 255, width, dtype=np.uint8), (96, 1))
        frame = self.av.VideoFrame.from_ndarray(pixels, format="gray")
        writer = self.av.CodecContext.create("mjpeg", "w")
        writer.width, writer.height = width, 96
        writer.pix_fmt = "yuvj420p"
        writer.time_base = Fraction(1, 25)
        packet, = writer.encode(frame)
        return bytes(packet)

    def test_low_delay_keys_and_color_range(self):
        jpeg = self.jpeg()
        encoder = VP8Encoder()
        decoder = self.av.CodecContext.create("vp8", "r")
        decoder.thread_count = 1
        source, = self.av.CodecContext.create("mjpeg", "r").decode(self.av.Packet(jpeg))
        reference = source.to_ndarray(format="rgb24").astype(float)
        for index in range(51):
            payload = encoder.encode(jpeg)
            if index in (0, 50):
                self.assertEqual(payload[0] & 1, 0)
            if index == 1:
                self.assertEqual(payload[0] & 1, 1)
            picture, = decoder.decode(self.av.Packet(payload))
            self.assertEqual((picture.width, picture.height), (160, 96))
            error = np.abs(picture.to_ndarray(format="rgb24") - reference)
            self.assertLess(error.mean(), 4.0)

    def test_invalid_or_resized_images_end_only_their_own_stream(self):
        encoder = VP8Encoder()
        encoder.encode(self.jpeg())
        with self.assertRaises(InvalidMedia):
            encoder.encode(self.jpeg(120))
        with self.assertRaises(InvalidMedia):
            VP8Encoder().encode(b"truncated")
        self.assertEqual(VP8Encoder().encode(self.jpeg(120))[0] & 1, 0)
