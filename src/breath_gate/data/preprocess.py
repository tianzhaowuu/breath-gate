"""Past-only samples and an independent raw-target clock, in seconds and mm."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.signal import firwin, freqz, lfilter

from breath_gate.config import Config
from breath_gate.data.records import Array, Raw, Record

Indices = NDArray[np.int64]


@dataclass
class Trace:
    record: Record
    time: Array
    x: Array
    current: Array
    target: Array
    available: Array

    def origins(self, width: int) -> Indices:
        missing = np.r_[0, np.cumsum(~np.isfinite(self.x))]
        return np.flatnonzero(missing[width:] == missing[:-width]) + width - 1

    def windows(self, origins: Indices, width: int) -> Array:
        if np.any(origins < width - 1):
            raise ValueError("Incomplete history")
        return np.lib.stride_tricks.sliding_window_view(self.x, width)[origins - width + 1]


def kernel(cfg: Config) -> Array:
    return firwin(cfg["fir_taps"], cfg["cutoff_hz"], fs=cfg["high_hz"])


def filter_check(cfg: Config) -> Config:
    h = kernel(cfg)
    impulse = lfilter(h, [1.0], np.r_[1.0, np.zeros(2 * len(h))])
    delay = np.argmax(abs(impulse)) / cfg["high_hz"]
    freq, out = freqz(h, fs=cfg["high_hz"], worN=8192)
    stop = np.max(abs(out[freq >= cfg["hz"] / 2]))
    return {"impulse_peak_ms": float(delay * 1000), "stopband_max_db": float(20 * np.log10(stop))}


def align(raw: Raw, cfg: Config) -> Trace:
    if raw.record.modality not in ("4DCT", "CBCT", "LINAC"):
        raise ValueError("Unknown sampling modality")
    rate = cfg["hz"] if raw.record.modality == "4DCT" else cfg["high_hz"]
    t, y = raw.time - raw.time[0], raw.mm
    if not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise ValueError("Stop: invalid or non-monotone source timestamps")
    limit = cfg["max_gap_periods"] / rate
    filtered = np.full_like(t, np.nan, dtype=float)
    finite = np.flatnonzero(np.isfinite(y))
    breaks = np.flatnonzero((np.diff(finite) != 1) | (np.diff(t[finite]) > limit)) + 1
    for part in np.split(finite, breaks):
        if not len(part):
            continue
        if rate == cfg["hz"]:
            filtered[part] = y[part]
        else:
            h = kernel(cfg)
            z = lfilter(h, [1.0], y[part])
            # Do not expose the zero-state startup transient.
            filtered[part[len(h) - 1 :]] = z[len(h) - 1 :]
    grid = np.arange(int(np.floor(t[-1] * cfg["hz"])) + 1) / cfg["hz"]
    left = np.searchsorted(t, grid, side="right") - 1
    right = np.searchsorted(t, grid, side="left").clip(max=len(t) - 1)
    x, current = filtered[left], y[left]
    stale = (grid - t[left]) > limit
    x[stale] = current[stale] = np.nan
    # The target and release time never enter x. No interpolation across gaps.
    target = np.interp(grid, t, y)
    target[(t[right] - t[left] > limit) | (grid > t[-1])] = np.nan
    available = np.maximum(grid, t[right])
    return Trace(raw.record, grid, x, current, target, available)
