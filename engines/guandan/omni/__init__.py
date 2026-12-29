"""Pinned GD108 V12 Omni policy for independent deals."""
from functools import cache
from threading import RLock

_LOCK = RLock()


@cache
def prepare():
    from .v12.engine import Player

    return Player()


def choose(view):
    with _LOCK:
        return prepare()(view)
