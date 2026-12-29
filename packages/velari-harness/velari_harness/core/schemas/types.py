from    enum import StrEnum, auto


class Status(StrEnum):
    """How a harness run or one trial ended; a trial is one candidate run on one input."""
    SUCCESS            = auto()
    ERROR              = auto()
