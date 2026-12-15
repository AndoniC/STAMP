"""Watch an RF-DETR training run (train_poly.py) by reading what it writes to disk.

Usage:
    python watch_train.py RUN_DIR [--log FILE.log] [--interval 60] [--gpu] [--pid PID]
    python watch_train.py RUN_DIR --status          # print a summary and exit

Prints one line per event, meant to be read in a terminal or fed to a monitor:

    WATCHING  at startup: run name, epochs done, training process PID
    EPOCH     after each epoch: box and polygon mAP, losses, duration, rate and estimated end time
    BEST      when the polygon mAP beats the previous best
    WARN      rate 30 % slower than in the previous epoch, or VRAM spilling into shared memory
    LOG       log lines with Traceback, out of memory, NaN...
    END       the training process has exited (exit code 0 if it completed every epoch, 1 otherwise)

Read-only: it only reads RUN_DIR/metrics.csv, RUN_DIR/training_config.json and the log.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from itertools import pairwise
from pathlib import Path

import psutil

ERRORS = ("Traceback", "MemoryError", "out of memory", "CUDA error", "Killed", "LLVM ERROR", "loss is nan", "NaN")
SHARED_WARN_GB = 0.5


def now() -> str:
    return datetime.now().strftime("%H:%M")  # noqa: DTZ005 (local time)


def fmt(row: dict, key: str, digits: int = 3) -> str:
    value = row.get(key)
    return f"{float(value):.{digits}f}" if value else "-"


def read_rows(run: Path) -> list[dict]:
    path = run / "metrics.csv"
    if not path.exists():
        return []
    try:
        with path.open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    except (OSError, csv.Error):  # being rewritten by Lightning
        return []


def total_epochs(run: Path) -> int | None:
    try:
        config = json.loads((run / "training_config.json").read_text(encoding="utf-8"))
        return int(config["train_config"]["epochs"])
    except (OSError, KeyError, TypeError, ValueError):
        return None


def find_process(run: Path, pid: int | None) -> psutil.Process | None:
    if pid:
        return psutil.Process(pid) if psutil.pid_exists(pid) else None
    name = run.name
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        cmdline = " ".join(proc.info.get("cmdline") or [])
        if "train_poly" in cmdline and name in cmdline:
            return proc
    return None


def gpu_memory(pid: int) -> tuple[float | None, float | None]:
    """(dedicated, shared) GB of the process on the GPU. Shared is only known on Windows."""
    if os.name == "nt":
        counter = f"\\GPU Process Memory(pid_{pid}_*)"
        command = (
            f"$s=(Get-Counter '{counter}\\Dedicated Usage','{counter}\\Shared Usage'"
            " -ErrorAction SilentlyContinue).CounterSamples;"
            "$d=($s|?{$_.Path -like '*dedicated*'}|Measure-Object CookedValue -Sum).Sum;"
            "$h=($s|?{$_.Path -like '*shared*'}|Measure-Object CookedValue -Sum).Sum;\"$d $h\""
        )
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command", command],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        ).stdout.split()
        try:
            return float(out[0]) / 1e9, float(out[1]) / 1e9
        except (IndexError, ValueError):
            return None, None
    out = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if parts and parts[0] == str(pid):
            return float(parts[1]) / 1024, None
    return None, None


def read_log(path: Path | None) -> str:
    if not path or not path.exists():
        return ""
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):  # PowerShell "Out-File" without -Encoding utf8
        return raw.decode("utf-16", errors="ignore")
    return raw.decode("utf-8", errors="ignore").replace("\x00", "")


class Watcher:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.run = args.run_dir
        self.epochs = total_epochs(self.run)
        self.seen: set[str] = set()
        self.waits: dict[str, int] = {}
        self.process_started: float | None = None  # create_time() of the training process
        self.best = -1.0
        self.samples: list[tuple[float, int]] = []  # (time, global step) to measure the rate
        self.epoch_rate: float | None = None
        self.log_offset = len(read_log(args.log))  # only report errors that appear from now on
        # Wall-clock time at which each epoch was seen finishing. Kept across restarts of the watcher (a monitor
        # that is re-armed every 30 min would otherwise never see two consecutive epoch ends).
        self.state_path = self.run / ".watch_train.json"
        try:
            self.ends: dict[str, float] = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.ends = {}

    def save_end(self, epoch: str) -> None:
        self.ends.setdefault(epoch, time.time())
        try:
            self.state_path.write_text(json.dumps(self.ends), encoding="utf-8")
        except OSError:
            pass

    def epoch_minutes(self, epoch: str) -> float | None:
        """Wall-clock duration of an epoch (training + validation) if both its end and the previous one were seen."""
        previous = str(int(epoch) - 1)
        if epoch not in self.ends:
            return None
        if previous not in self.ends:
            # First epoch of a run resumed from another folder: it began when the process started, if that was
            # after every epoch end seen so far.
            started = self.process_started
            if not started or any(t > started for e, t in self.ends.items() if e != epoch):
                return None
            return (self.ends[epoch] - started) / 60
        start = self.ends[previous]
        # After a stop and --resume, the epoch began when the new process started, not when the previous one ended.
        if self.process_started and self.process_started > start:
            start = self.process_started
        return (self.ends[epoch] - start) / 60

    def epochs_done(self) -> int:
        """Last finished epoch (1-based); metrics.csv may start mid-run, so not just the number of rows."""
        return max((int(e) + 1 for e in self.seen), default=0)

    def steps_per_epoch(self, val_rows: list[dict]) -> int | None:
        # Global step of the first validation row / its epoch count: also right when metrics.csv starts mid-run
        # (a run resumed from another folder's checkpoint, whose first row is, say, epoch 21).
        if not val_rows:
            return None
        return round((int(val_rows[0]["step"]) + 1) / (int(val_rows[0]["epoch"]) + 1))

    def rate(self) -> float | None:
        """Training steps per minute over the last ~15 minutes.

        Intervals in which the step did not move (validation, or metrics.csv not flushed yet) are left out, so
        validation time does not drag the rate down; eta() adds it back as a fixed share.
        """
        recent = [(t, s) for t, s in self.samples if self.samples[-1][0] - t <= 900]
        moving_steps = moving_time = 0.0
        for (t0, s0), (t1, s1) in pairwise(recent):
            if s1 > s0:
                moving_steps += s1 - s0
                moving_time += t1 - t0
        return moving_steps / (moving_time / 60) if moving_time > 0 else None

    def eta(self, step: int, per_epoch: int | None, epoch_minutes: float | None = None) -> str:
        if not (per_epoch and self.epochs):
            return "?"
        remaining_epochs = self.epochs - step / per_epoch
        if epoch_minutes:  # measured duration of a whole epoch, validation included: the best estimate
            minutes = remaining_epochs * epoch_minutes
        else:
            rate = self.rate()
            if not rate:
                return "?"
            # +6 % for the validation passes (~2 of ~36 min), which do not advance the step counter
            minutes = remaining_epochs * per_epoch / rate * 1.06
        end = datetime.now() + timedelta(minutes=minutes)  # noqa: DTZ005 (local time)
        return end.strftime("%d/%m %H:%M")

    def poll(self, quiet_existing: bool = False) -> None:
        rows = read_rows(self.run)
        if not rows:
            return
        step = max(int(r["step"]) for r in rows if r.get("step"))
        self.samples.append((time.time(), step))
        self.samples = self.samples[-60:]
        val_rows = [r for r in rows if r.get("val/mAP_50_95")]
        per_epoch = self.steps_per_epoch(val_rows)
        train = {r["epoch"]: r for r in rows if r.get("train/loss")}
        for row in val_rows:
            epoch = row["epoch"]
            if epoch in self.seen:
                continue
            poly = float(row.get("val/keypoint_map_50_95") or 0)
            if quiet_existing:
                self.seen.add(epoch)
                self.best = max(self.best, poly)
                continue
            # The epoch's mean training losses land in a separate row shortly after the validation row.
            if epoch not in train and self.waits.get(epoch, 0) < 3:
                self.waits[epoch] = self.waits.get(epoch, 0) + 1
                continue
            self.seen.add(epoch)
            self.save_end(epoch)
            minutes = self.epoch_minutes(epoch)
            rate = self.rate()
            t = train.get(epoch, {})
            total = f"/{self.epochs}" if self.epochs else ""
            duration = f"{minutes:.0f} min" if minutes else "duration ?"
            print(
                f"{now()} EPOCH {int(epoch) + 1}{total}: boxes mAP50:95 {fmt(row, 'val/mAP_50_95')} "
                f"mAP50 {fmt(row, 'val/mAP_50')} | polygon mAP50:95 {fmt(row, 'val/keypoint_map_50_95')} "
                f"mAP50 {fmt(row, 'val/keypoint_map_50')} | loss {fmt(t, 'train/loss')} "
                f"kp_l1 {fmt(t, 'train/loss_keypoints_l1')} | {duration}, "
                f"{rate or 0:.0f} steps/min, end ~{self.eta(step, per_epoch, minutes)}",
                flush=True,
            )
            if poly > self.best:
                if self.best >= 0:
                    print(f"{now()} BEST polygon mAP50:95 {self.best:.4f} -> {poly:.4f}", flush=True)
                self.best = poly
            if rate and self.epoch_rate and rate < 0.7 * self.epoch_rate:
                print(
                    f"{now()} WARN rate {rate:.0f} steps/min, previously {self.epoch_rate:.0f}: "
                    "another application using the GPU?",
                    flush=True,
                )
            self.epoch_rate = rate or self.epoch_rate

    def check_gpu(self, pid: int) -> None:
        dedicated, shared = gpu_memory(pid)
        if shared is not None and shared > SHARED_WARN_GB:
            print(
                f"{now()} WARN VRAM spilled: {shared:.2f} GB in shared memory "
                f"({dedicated or 0:.2f} GB dedicated). Close applications using the GPU",
                flush=True,
            )

    def check_log(self) -> None:
        text = read_log(self.args.log)
        new, self.log_offset = text[self.log_offset :], len(text)
        for line in new.splitlines():
            if any(key in line for key in ERRORS):
                print(f"{now()} LOG {line.strip()[:200]}", flush=True)

    def status(self) -> None:
        rows = read_rows(self.run)
        val_rows = [r for r in rows if r.get("val/mAP_50_95")]
        proc = find_process(self.run, self.args.pid)
        step = max((int(r["step"]) for r in rows if r.get("step")), default=0)
        per_epoch = self.steps_per_epoch(val_rows)
        print(f"Run: {self.run}")
        print(f"Process: {'PID ' + str(proc.pid) if proc else 'not found (finished or on another machine)'}")
        last = max((int(r["epoch"]) + 1 for r in val_rows), default=0)
        print(f"Epochs completed: {last}/{self.epochs or '?'} | global step {step}", end="")
        print(f" (current epoch {step % per_epoch}/{per_epoch})" if per_epoch else "")
        for row in val_rows:
            print(
                f"  epoch {int(row['epoch']) + 1:>2}: boxes {fmt(row, 'val/mAP_50_95')} / {fmt(row, 'val/mAP_50')}"
                f"   polygon {fmt(row, 'val/keypoint_map_50_95')} / {fmt(row, 'val/keypoint_map_50')}"
            )
        if proc:
            dedicated, shared = gpu_memory(proc.pid)
            if dedicated is not None:
                extra = f", shared {shared:.2f} GB" if shared is not None else ""
                print(f"Process GPU memory: dedicated {dedicated:.2f} GB{extra}")
        mtime = (self.run / "metrics.csv").stat().st_mtime if (self.run / "metrics.csv").exists() else None
        if mtime:
            print(f"metrics.csv updated {(time.time() - mtime) / 60:.0f} min ago")

    def loop(self) -> int:
        self.poll(quiet_existing=True)
        proc = find_process(self.run, self.args.pid)
        done = self.epochs_done()
        print(
            f"{now()} WATCHING {self.run.name}: {done}/{self.epochs or '?'} epochs done, "
            f"process {'PID ' + str(proc.pid) if proc else 'NOT found'}",
            flush=True,
        )
        if not proc:
            return 1
        self.process_started = proc.create_time()
        last_gpu = 0.0
        while True:
            time.sleep(self.args.interval)
            self.poll()
            self.check_log()
            if self.args.gpu and time.time() - last_gpu > 600:
                last_gpu = time.time()
                try:
                    self.check_gpu(proc.pid)
                except (OSError, subprocess.SubprocessError):
                    pass
            if not proc.is_running() or proc.status() == psutil.STATUS_ZOMBIE:
                self.poll()
                complete = bool(self.epochs) and self.epochs_done() >= self.epochs
                print(
                    f"{now()} END process exited: {self.epochs_done()}/{self.epochs or '?'} epochs "
                    f"({'complete' if complete else 'INCOMPLETE, check the log'})",
                    flush=True,
                )
                return 0 if complete else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="train_poly.py output directory")
    parser.add_argument("--log", type=Path, help="training log (stdout+stderr), scanned for errors")
    parser.add_argument("--interval", type=float, default=60, help="seconds between polls (60)")
    parser.add_argument("--gpu", action="store_true", help="warn if VRAM spills into shared memory (checked every 10 min)")
    parser.add_argument("--pid", type=int, help="training PID, if it is not found automatically")
    parser.add_argument("--status", action="store_true", help="print a summary and exit")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    watcher = Watcher(args)
    if args.status:
        watcher.status()
        return 0
    try:
        return watcher.loop()
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
