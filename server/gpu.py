"""GPU readings for the web (temperature, clocks, load, power, throttling) from ``nvidia-smi``.

A background thread runs ``nvidia-smi`` every ``INTERVAL_S`` while somebody asks (``latest()``), so /api/status never
waits for it. In Docker, nvidia-smi comes with the NVIDIA runtime (NVIDIA_DRIVER_CAPABILITIES includes ``utility``).
Without nvidia-smi (CPU-only machine) ``latest()`` returns an empty list.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import threading
import time

INTERVAL_S = 2.0
IDLE_S = 15.0  # stop polling when nobody has asked for this long

FIELDS = (
    "index", "name", "temperature.gpu", "clocks.sm", "clocks.max.sm", "utilization.gpu", "power.draw",
    "power.limit", "memory.used", "memory.total", "clocks_throttle_reasons.active",
)

# Bits of clocks_throttle_reasons.active (nvml.h: nvmlClocksEventReason*). Idle and "applications clocks setting" are
# not a slowdown; the web shows the rest.
THROTTLE_REASONS = {
    0x4: "sw_power_cap",
    0x8: "hw_slowdown",
    0x20: "sw_thermal",
    0x40: "hw_thermal",
    0x80: "hw_power_brake",
}


def _number(text: str):
    try:
        return float(text)
    except ValueError:
        return None  # "[N/A]", "[Not Supported]"


class GpuMonitor:
    def __init__(self) -> None:
        self.binary = shutil.which("nvidia-smi")
        self.gpus: list[dict] = []
        self.limits: dict[int, dict] = {}
        self.error: str | None = None
        self.last_request = 0.0
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None

    def latest(self) -> list[dict]:
        """Last reading of every GPU (the thread keeps it fresh while this is called)."""
        if self.binary is None:
            return []
        self.last_request = time.time()
        with self.lock:
            if self.thread is None or not self.thread.is_alive():
                self.thread = threading.Thread(target=self._run, daemon=True, name="gpu-monitor")
                self.thread.start()
            return [dict(g) for g in self.gpus]

    def _run(self) -> None:
        if not self.limits:
            self.limits = self._read_limits()
        while time.time() - self.last_request < IDLE_S:
            gpus = self._read()
            with self.lock:
                self.gpus = gpus
            time.sleep(INTERVAL_S)

    def _read(self) -> list[dict]:
        try:
            out = subprocess.run(
                [self.binary, f"--query-gpu={','.join(FIELDS)}", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, check=True,
            ).stdout
        except (OSError, subprocess.SubprocessError) as error:
            self.error = str(error)
            return []
        gpus = []
        for line in out.strip().splitlines():
            values = [v.strip() for v in line.split(",")]
            if len(values) != len(FIELDS):
                continue
            row = dict(zip(FIELDS, values))
            index = int(row["index"])
            try:
                mask = int(row["clocks_throttle_reasons.active"], 16)
            except ValueError:
                mask = 0
            gpus.append({
                "index": index,
                "name": row["name"].replace("NVIDIA ", ""),
                "temperature": _number(row["temperature.gpu"]),
                "sm_clock": _number(row["clocks.sm"]),
                "sm_clock_max": _number(row["clocks.max.sm"]),
                "utilization": _number(row["utilization.gpu"]),
                "power": _number(row["power.draw"]),
                "power_limit": _number(row["power.limit"]),
                "memory_used": _number(row["memory.used"]),
                "memory_total": _number(row["memory.total"]),
                "throttle": [name for bit, name in THROTTLE_REASONS.items() if mask & bit],
                **self.limits.get(index, {}),
            })
        self.error = None
        return gpus

    def _read_limits(self) -> dict[int, dict]:
        """Temperature limits per GPU (``nvidia-smi -q``): max operating, slowdown and shutdown, in °C."""
        try:
            out = subprocess.run([self.binary, "-q", "-d", "TEMPERATURE"], capture_output=True, text=True,
                                 timeout=10, check=True).stdout
        except (OSError, subprocess.SubprocessError):
            return {}
        limits: dict[int, dict] = {}
        index = -1
        keys = {"GPU Max Operating Temp": "temp_max_operating", "GPU Slowdown Temp": "temp_slowdown",
                "GPU Shutdown Temp": "temp_shutdown"}
        for line in out.splitlines():
            if line.startswith("GPU "):  # "GPU 00000000:3B:00.0": a new GPU block, in index order
                index += 1
                limits[index] = {}
                continue
            label, _, value = line.partition(":")
            key = keys.get(label.strip())
            match = re.search(r"(\d+)\s*C", value)
            if key and match and index >= 0:
                limits[index][key] = float(match.group(1))
        return limits
