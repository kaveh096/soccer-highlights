"""Small helpers for building ffmpeg filter strings."""

from __future__ import annotations


def escape_filter_value(value: str) -> str:
    """Quote a value (a font path, here) for use inside an ffmpeg filter-option
    string, where ':' separates options.

    Both halves are required on ffmpeg 8.1.2 (all three alternatives were tried
    against the installed build on 2026-08-31): single-quoting alone leaves the
    drive-letter colon acting as an option separator (`No option name near
    '/Windows/Fonts/arial.ttf...'`), and backslash-escaping alone fails the same
    way. Only quoted AND escaped parses. Backslashes are normalised to forward
    slashes first -- Windows accepts them, and a literal '\\' is itself the
    filtergraph escape character."""
    return "'" + value.replace("\\", "/").replace(":", "\\:") + "'"
