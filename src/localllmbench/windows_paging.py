"""Optional Windows PDH counters for paging activity."""
import ctypes
import os
from ctypes import wintypes


COUNTERS = {
    "memory_pages_in_s": r"\Memory\Pages Input/sec",
    "memory_pages_out_s": r"\Memory\Pages Output/sec",
    "pagefile_usage_percent": r"\Paging File(_Total)\% Usage",
}


class _CounterData(ctypes.Union):
    _fields_ = [("double", ctypes.c_double), ("padding", ctypes.c_longlong)]


class _FormattedCounter(ctypes.Structure):
    _fields_ = [("status", wintypes.DWORD), ("value", _CounterData)]


class WindowsPaging:
    def __init__(self):
        self.query = ctypes.c_void_p()
        self.handles: dict[str, ctypes.c_void_p] = {}
        if os.name != "nt":
            return
        try:
            self.pdh = ctypes.WinDLL("pdh")
            self.pdh.PdhOpenQueryW.argtypes = (wintypes.LPCWSTR, ctypes.c_size_t,
                                               ctypes.POINTER(ctypes.c_void_p))
            self.pdh.PdhAddEnglishCounterW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR, ctypes.c_size_t,
                                                       ctypes.POINTER(ctypes.c_void_p))
            self.pdh.PdhCollectQueryData.argtypes = (ctypes.c_void_p,)
            self.pdh.PdhGetFormattedCounterValue.argtypes = (
                ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
                ctypes.POINTER(_FormattedCounter),
            )
            self.pdh.PdhCloseQuery.argtypes = (ctypes.c_void_p,)
            if self.pdh.PdhOpenQueryW(None, 0, ctypes.byref(self.query)) != 0:
                return
            for name, path in COUNTERS.items():
                handle = ctypes.c_void_p()
                if self.pdh.PdhAddEnglishCounterW(self.query, path, 0, ctypes.byref(handle)) == 0:
                    self.handles[name] = handle
            self.pdh.PdhCollectQueryData(self.query)
        except (AttributeError, OSError):
            self.close()

    def sample(self) -> dict[str, float | None]:
        values = dict.fromkeys(COUNTERS)
        if not self.query or self.pdh.PdhCollectQueryData(self.query) != 0:
            return values
        for name, handle in self.handles.items():
            result = _FormattedCounter()
            status = self.pdh.PdhGetFormattedCounterValue(handle, 0x200, None, ctypes.byref(result))
            if status == 0 and result.status in (0, 1):
                values[name] = result.value.double
        return values

    def close(self) -> None:
        if self.query:
            self.pdh.PdhCloseQuery(self.query)
            self.query = ctypes.c_void_p()
