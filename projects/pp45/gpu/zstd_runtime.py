"""Resolve the system zstd library with and without Homebrew on the search path."""
import ctypes.util
from pathlib import Path

def library():
    candidate=ctypes.util.find_library('zstd')
    if candidate:return candidate
    for p in ('/opt/homebrew/lib/libzstd.dylib','/usr/local/lib/libzstd.dylib','/usr/lib/x86_64-linux-gnu/libzstd.so.1'):
        if Path(p).is_file():return p
    raise RuntimeError('Existing libzstd is required for compressed PP45 training archives')
