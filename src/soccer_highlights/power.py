"""Keep Windows from idling to sleep while a long render runs.

2026-11-30: asking for the system alone (ES_SYSTEM_REQUIRED) did not stop this
laptop entering Modern Standby partway through a batch, and the memory card
reset on wake. The display is requested too, so the screen stays on while a
render runs. Sleep the user asks for (lid, power button) is unaffected."""

from __future__ import annotations

import contextlib
import ctypes
import sys
from collections.abc import Callable, Iterator

_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001
_ES_DISPLAY_REQUIRED = 0x00000002


@contextlib.contextmanager
def keep_awake(set_state: Callable[[int], object] | None = None) -> Iterator[None]:
    """Hold a "system and display in use" request for the body of the block.

    Changes no power setting: Windows drops the request when it is released
    here, or when the process exits. A no-op on other platforms. `set_state`
    stands in for SetThreadExecutionState in tests."""
    if set_state is None:
        if sys.platform != "win32":
            yield
            return
        set_state = ctypes.windll.kernel32.SetThreadExecutionState
    set_state(_ES_CONTINUOUS | _ES_SYSTEM_REQUIRED | _ES_DISPLAY_REQUIRED)
    try:
        yield
    finally:
        set_state(_ES_CONTINUOUS)
