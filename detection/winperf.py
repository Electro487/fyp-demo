"""Ask Windows not to slow this program down.

A laptop treats a program without a focused window as background work: it may move
it to the slow efficiency cores and stretch its timers ("power throttling"), most
of all while a game or another full-screen program is in front. For a detector that
has to keep up with a live camera that costs a factor of several in speed.

keep_fast() opts this process out of power throttling and raises its priority one
step (not to "realtime": the rest of the machine stays usable). On other systems it
does nothing. It never raises an error.
"""
from __future__ import annotations

import sys


def keep_fast(log=None) -> dict:
    """Returns what was done, e.g. {"power_throttling_off": True, "priority": "above normal"}."""
    done = {"power_throttling_off": False, "priority": None, "timer_1ms": False}
    if sys.platform != "win32":
        return done
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        handle = kernel32.GetCurrentProcess()

        class PowerThrottling(ctypes.Structure):
            _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

        # ControlMask selects what we set; StateMask 0 = "do not throttle":
        #   0x1 execution speed (efficiency cores, low clock), 0x4 ignore timer resolution
        state = PowerThrottling(1, 0x1 | 0x4, 0)
        kernel32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        kernel32.SetProcessInformation.restype = wintypes.BOOL
        PROCESS_POWER_THROTTLING = 4
        if kernel32.SetProcessInformation(handle, PROCESS_POWER_THROTTLING, ctypes.byref(state), ctypes.sizeof(state)):
            done["power_throttling_off"] = True
        else:                                    # older Windows: only the execution-speed bit exists
            state = PowerThrottling(1, 0x1, 0)
            done["power_throttling_off"] = bool(
                kernel32.SetProcessInformation(handle, PROCESS_POWER_THROTTLING, ctypes.byref(state), ctypes.sizeof(state)))

        kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.SetPriorityClass.restype = wintypes.BOOL
        ABOVE_NORMAL = 0x00008000
        if kernel32.SetPriorityClass(handle, ABOVE_NORMAL):
            done["priority"] = "above normal"

        try:                                     # 1 ms timers, so short sleeps and waits are not rounded up to 15 ms
            done["timer_1ms"] = ctypes.WinDLL("winmm").timeBeginPeriod(1) == 0
        except Exception:
            pass
    except Exception as e:                       # never stop the detector over a tuning step
        if log:
            log(f"[perf] could not change the Windows performance settings: {e}")
    if log:
        log(f"[perf] Windows: power throttling off: {done['power_throttling_off']}, priority: {done['priority']}")
    return done
