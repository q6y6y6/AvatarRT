"""Drive the demo mouth from audio energy."""
import math
import struct


class EnergyMouth:
    def mouth(self, pcm: bytes) -> float:
        energy = sum(x*x for (x,) in struct.iter_unpack("<h", pcm))
        return min(1.0, math.sqrt(energy / (len(pcm) // 2)) / 3500)
