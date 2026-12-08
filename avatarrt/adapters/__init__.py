"""Adapter contracts and built-in demo backends."""
from .avatar.energy import EnergyMouth
from .contracts import RATE, Avatar, Dialogue, History, Speech
from .dialogue.demo import Echo, Scripted
from .tts.system import LocalSpeech

__all__ = ["RATE", "Avatar", "Dialogue", "History", "Speech",
           "Echo", "EnergyMouth", "LocalSpeech", "Scripted"]
