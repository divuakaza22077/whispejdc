"""Qwen checkpoint errors shared by the two loading paths."""

PREFIX = "stopped before transcription: the ASR model "


class QwenModelUnusable(RuntimeError):
    """A checkpoint is missing a required, unrecoverable projection."""
