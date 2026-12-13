"""Optional low-delay video for the browser. Audio and renderer interfaces stay unchanged."""
from fractions import Fraction

from .adapters.contracts import AVATAR_FPS, InvalidMedia


def check_vp8():
    try:
        import av

        av.Codec("mjpeg", "r")
        av.Codec("libvpx", "w")
    except (ImportError, OSError, ValueError) as exc:
        raise ValueError("VP8 需要带 libvpx 的 PyAV，请安装 avatarrt[vp8] 或选用 jpeg") from exc


class VP8Encoder:
    """One codec context per turn, shared across phrases, never across interruptions."""

    def __init__(self):
        import av

        self.reader = av.CodecContext.create("mjpeg", "r")
        self.reader.thread_count = 1
        self.reader.options = {"max_pixels": str(3840 * 2160)}
        self.converter = av.video.reformatter.VideoReformatter()
        self.writer = av.CodecContext.create("libvpx", "w")
        self.writer.thread_count = 2
        self.writer.time_base = Fraction(1, AVATAR_FPS)
        self.writer.framerate = Fraction(AVATAR_FPS, 1)
        self.writer.pix_fmt = "yuv420p"
        self.writer.gop_size = 2 * AVATAR_FPS
        self.writer.bit_rate = 1_500_000
        self.writer.options = {"deadline": "realtime", "cpu-used": "8", "lag-in-frames": "0",
                               "crf": "20", "auto-alt-ref": "0"}
        self.position = 0

    def encode(self, jpeg):
        import av

        try:
            frame, = self.reader.decode(av.Packet(jpeg))
            if not self.position:
                self.writer.width = frame.width
                self.writer.height = frame.height
            if (frame.width, frame.height) != (self.writer.width, self.writer.height):
                raise ValueError("画面尺寸变化")
            # JPEG carries full-range luma. VP8 decoders display limited-range YUV.
            picture = self.converter.reformat(frame, format="yuv420p", threads=1,
                                               src_color_range="JPEG", dst_color_range="MPEG")
            picture.pts = self.position
            picture.pict_type = av.video.frame.PictureType.NONE
            packet, = self.writer.encode(picture)
        except (av.FFmpegError, ValueError) as exc:
            raise InvalidMedia("VP8 画面编码失败，可使用 ?media=binary 切换到 JPEG") from exc
        self.position += 1
        return bytes(packet)
