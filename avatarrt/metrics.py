"""Process-local measurements. No client, portrait or transcript labels."""
from bisect import bisect_left
from dataclasses import dataclass, field
from itertools import accumulate

BOUNDS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10)


class Latency:
    def __init__(self):
        self.buckets = [0] * (len(BOUNDS) + 1)
        self.total = 0.0

    def observe(self, seconds):
        self.buckets[bisect_left(BOUNDS, seconds)] += 1
        self.total += seconds

    def prometheus(self, stage, help_text):
        name = f"avatarrt_{stage}_seconds"
        lines = [f"# HELP {name} {help_text}", f"# TYPE {name} histogram"]
        for bound, count in zip((*BOUNDS, "+Inf"), accumulate(self.buckets), strict=True):
            lines.append(f'{name}_bucket{{le="{bound}"}} {count}')
        lines.extend([f"{name}_count {sum(self.buckets)}", f"{name}_sum {self.total:.6f}"])
        return "\n".join(lines) + "\n"


@dataclass
class TurnMetrics:
    turns: int = 0
    completed: int = 0
    interruptions: int = 0
    failed_turns: int = 0
    abandoned_turns: int = 0

    @property
    def active_turns(self):
        return self.turns - self.completed - self.interruptions - self.failed_turns - self.abandoned_turns


@dataclass
class Metrics(TurnMetrics):
    accepted: int = 0
    refused: int = 0
    failures: int = 0
    voice_ack_timeouts: int = 0
    invalid: int = 0
    frames: int = 0
    transcription: Latency = field(default_factory=Latency)
    first_phrase: Latency = field(default_factory=Latency)
    first_frame: Latency = field(default_factory=Latency)

    def prometheus(self, active, capacity):
        counts = (
            f"avatarrt_sessions {active}\n"
            f"avatarrt_session_limit {capacity}\n"
            f"avatarrt_sessions_total {self.accepted}\n"
            f"avatarrt_sessions_refused_total {self.refused}\n"
            f"avatarrt_turns_total {self.turns}\n"
            f"avatarrt_turns_played_total {self.completed}\n"
            f"avatarrt_turns_interrupted_total {self.interruptions}\n"
            f"avatarrt_turns_failed_total {self.failed_turns}\n"
            f"avatarrt_turns_abandoned_total {self.abandoned_turns}\n"
            f"avatarrt_turns_active {self.active_turns}\n"
            f"avatarrt_voice_ack_timeouts_total {self.voice_ack_timeouts}\n"
            f"avatarrt_errors_total {self.failures}\n"
            f"avatarrt_invalid_requests_total {self.invalid}\n"
            f"avatarrt_media_frames_total {self.frames}\n"
        )
        return "".join((
            counts,
            self.transcription.prometheus("transcription", "From confirmed voice endpoint to transcript write."),
            self.first_phrase.prometheus("first_phrase", "From accepted turn to first phrase write."),
            self.first_frame.prometheus("first_frame", "From accepted turn to first media write."),
        ))
