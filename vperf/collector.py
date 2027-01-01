"""Collection passes: wrap the target under perf stat + perf record."""

from __future__ import annotations

import glob
import json
import os
import platform
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass

from . import doctor
from .doctor import probe_ibs, probe_intel_mem, probe_wait, wait_denial_reason
from .memory import parse_mem_report
from .parsers import (
    StatData,
    ThreadStatMap,
    parse_per_thread_stat_csv,
    parse_stat_csv,
)
from .perf import PerfError, PerfProcess, PerfResult, perf_version, run_perf, start_perf


class _FreqSampler:
    """Daemon thread that reads CPU frequency from sysfs periodically."""

    def __init__(self, interval_ms: int = 500):
        self.interval_s = interval_ms / 1000.0
        self._samples: list[list] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _read_freqs(self) -> dict[int, float]:
        freqs = {}
        for p in glob.glob("/sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq"):
            try:
                base = os.path.basename(os.path.dirname(os.path.dirname(p)))
                cpu = int(base.replace("cpu", ""))
                with open(p) as f:
                    freqs[cpu] = float(f.read().strip()) / 1e3  # kHz -> MHz
            except (OSError, ValueError):
                continue
        return freqs

    def _loop(self) -> None:
        t0 = time.monotonic()
        while not self._stop.is_set():
            freqs = self._read_freqs()
            if freqs:
                self._samples.append([time.monotonic() - t0, freqs])
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    @property
    def samples(self) -> list[list]:
        return self._samples


@dataclass
class ProfileData:
    outdir: str
    meta: dict
    stat: StatData
    elapsed: float | None
    script_path: str | None
    mem_report_path: str | None
    wait_path: str | None
    warnings: list[str]
    freq_timeline: list | None = None
    rss_timeline: list | None = None
    thread_stats: ThreadStatMap | None = None
    gpu_timeline: list | None = None
    cpu_sensor_timeline: list | None = None


@dataclass
class _MemoryPlan:
    backend: str
    events: list[str]
    data_file: str


def _memory_meta(*, enabled: bool, backend: str | None, period: int,
                 events: list[str], data_file: str | None,
                 cojoined: bool, time_quantum_ms: int | None = None) -> dict:
    """Metadata for the memory pass, describing the knob each backend honours.

    IBS is driven by a sampling *period*; PEBS is driven by a load-latency
    *threshold* and has no period at all, so reporting ``period`` for a PEBS
    profile would claim a knob that was never applied.
    """
    return {
        "enabled": enabled,
        "backend": backend,
        "period": period if enabled and backend == "ibs" else None,
        "ldlat": doctor.INTEL_LDLAT if enabled and backend == "pebs" else None,
        "events": events,
        "data_file": data_file,
        "cojoined": cojoined,
        # the perf mem report --time-quantum these samples were bucketed by;
        # None when memory analysis did not run
        "time_quantum_ms": time_quantum_ms if enabled else None,
    }


def _wait_meta(*, enabled: bool, reason: str | None = None,
               detail: str | None = None) -> dict:
    """Metadata for the wait pass, carrying *why* it produced nothing.

    The Threads tab reads n/a across nine columns when there are no scheduler
    records, and the reader has no way to tell a pass nobody asked for from one
    the host could not give: the note above the table used to blame the
    capability for both, which is wrong whenever --no-wait was the reason.  So the
    cause travels in meta.json and the report words the one that applies.

    *reason* is None whenever the pass ran, whatever it found, and *detail* is the
    host-specific explanation only the "unavailable" case has - a report
    re-rendered from a profile directory written before this key existed simply
    has neither, and the report falls back to wording that is true of all of them.
    """
    return {"enabled": enabled, "reason": reason, "detail": detail}


DEFAULT_CALLGRAPH = "fp"
DEFAULT_STACK_DEPTH = 127      # perf's own default; kept explicit, see _callgraph_args
# Written the instant before the collectors are monitored, so a driver knows when
# it may start the workload it wants profiled - see _write_recording_marker.
RECORDING_MARKER = "recording.started"

# `perf report -s` accepts: pid, comm, dso, symbol, parent, cpu, socket, srcline,
# weight, local_weight, cgroup_id, addr.  There is no `tgid` key, and a rejected
# key makes perf exit 0 with an *empty* report, so a bogus key silently costs the
# whole memory analysis.  `pid` already means "command and tid", which is the
# column parse_mem_report() uses for per-thread views, so no tgid sort is needed.
#
# `time` leads the sort so the report also carries the --time-quantum slice each
# row's samples fell in, which is what lets the HTML Memory tab answer a time
# selection.  It costs no extra perf pass and leaves the whole-run numbers
# identical - only the report text grows (the same rows, split by slice).
_MEMORY_SORT = "time,pid,comm,local_weight,mem,sym,dso,tlb"
_MEMORY_SORT_NO_TIME = "pid,comm,local_weight,mem,sym,dso,tlb"
_MEMORY_SORT_FALLBACK = "comm,pid,local_weight,mem,sym,dso,tlb"

# perf buckets time-sorted samples by floor(time / quantum), so a finer quantum
# is a finer Memory timeline and a fatter report.  Aim for ~100 slices over the
# run, never finer than 25ms (that is 100MB of report text for a short run) and
# never coarser than a second.  `--mem-time-quantum` overrides it.
MEM_TIME_QUANTUM_MS = 100
MEM_TIME_QUANTUM_MIN_MS = 25
MEM_TIME_QUANTUM_MAX_MS = 1000


def mem_time_quantum_ms(elapsed_s: float | None) -> int:
    """The `--time-quantum` to ask `perf mem report` for, from the run length."""
    if not elapsed_s or elapsed_s <= 0:
        return MEM_TIME_QUANTUM_MS
    target = round(elapsed_s * 1000 / 100)
    return max(MEM_TIME_QUANTUM_MIN_MS, min(MEM_TIME_QUANTUM_MAX_MS, target))


def _intel_memory_events(ldlat: int = doctor.INTEL_LDLAT) -> list[str]:
    result = run_perf(["mem", "record", "-v", "-e", "list"], timeout=30)
    lines = (result.stdout + "\n" + result.stderr).splitlines()
    if not result.ok:
        result = run_perf(["list", "--details"], timeout=30)
        lines = (result.stdout + "\n" + result.stderr).splitlines()
    groups: dict[str, dict[str, str]] = {}
    for raw in lines:
        for token in raw.replace(":", " ").split():
            selector = token.strip(".,")
            if "/" not in selector or selector.startswith("..."):
                continue
            if "mem-loads-aux" in selector:
                continue
            if "mem-loads" not in selector and "mem-stores" not in selector:
                continue
            prefix, event = selector.split("/", 1)
            if "mem-loads" in event:
                if "ldlat=" not in event:
                    if event.endswith("/P"):
                        event = event[:-2] + f",ldlat={ldlat}/P"
                    elif event.endswith("/"):
                        event = event[:-1] + f",ldlat={ldlat}/P"
                    else:
                        event += f",ldlat={ldlat}/P"
                kind = "load"
            else:
                kind = "store"
            if event.endswith("/"):
                event += "P"
            groups.setdefault(prefix, {})[kind] = f"{prefix}/{event}"
    if not groups:
        return []
    candidates = list(groups.values())
    candidates.sort(key=lambda group: 0 if "load" in group and "store" in group else 1)
    events = []
    for selected in candidates:
        for kind in ("load", "store"):
            event = selected.get(kind)
            if event and event not in events:
                events.append(event)
    return events


def _memory_plan(mem_period: int) -> _MemoryPlan | None:
    """Pick the memory-access backend available on this host.

    AMD exposes IBS, Intel exposes PEBS; the probes are ordered so the
    vendor-native backend wins.  On a known-Intel host the IBS probe is
    skipped entirely -- it can only fail, and a failed probe is a wasted perf
    invocation on every profile.
    """
    vendor = doctor.cpu_vendor()
    ibs_ok = probe_ibs() if vendor != doctor.VENDOR_INTEL else False
    if ibs_ok:
        return _MemoryPlan("ibs", [f"ibs_op/period={mem_period}/p"], "perf_ibs.data")
    if not probe_intel_mem():
        return None
    events = _intel_memory_events()
    return _MemoryPlan("pebs", events, "perf_mem.data") if events else None


def _frequency_event(precise_event: str, freq: int) -> str:
    event, separator, modifier = precise_event.partition(":")
    suffix = modifier if separator else ""
    return f"{event}/freq={freq}/" + suffix


def _callgraph_args(callgraph_mode: str) -> list[str]:
    if callgraph_mode == "none":
        return []
    if callgraph_mode == "fp":
        # The depth is stated explicitly: perf's own default is 127, but an
        # attached record can come back with far deeper chains (a broken
        # frame-pointer chain keeps resolving into stale stack memory), which
        # bloats perf.data, script.txt and the report for no benefit - the
        # extra frames are past the real outermost frame either way.
        return ["--call-graph", f"fp,{DEFAULT_STACK_DEPTH}"]
    return ["--call-graph", "dwarf,16384"]


def _cpu_record_args(data_path: str, precise_event: str, freq: int, callgraph_mode: str) -> list[str]:
    return [
        "record", "-F", str(freq), "-e", precise_event,
        *_callgraph_args(callgraph_mode), "-o", data_path,
    ]


def _attached_stat_args(
    stat_csv: str,
    ev_list: list[str],
    metric_list: list[str],
    interval_ms: int | None,
    pid: int,
) -> list[str]:
    args = [
        "stat", "-x,", "-o", stat_csv, "--per-thread",
        "-e", ",".join(ev_list) if ev_list else "task-clock",
    ]
    if metric_list:
        args += ["-M", ",".join(metric_list)]
    if interval_ms:
        args += ["-I", str(interval_ms)]
    args += ["-p", str(pid)]
    return args


def _attached_record_args(
    data_path: str,
    precise_event: str,
    freq: int,
    callgraph_mode: str,
    memory_plan: _MemoryPlan | None,
    wait_events: list[str],
    pid: int,
) -> list[str]:
    if memory_plan:
        args = ["record", "-q", "-d", "-W", "-o", data_path]
        args += _callgraph_args(callgraph_mode)
        args += ["-e", _frequency_event(precise_event, freq)]
        for event in memory_plan.events:
            args += ["-e", event]
    else:
        args = _cpu_record_args(data_path, precise_event, freq, callgraph_mode)
    for event in wait_events:
        args += ["-e", event]
    args += ["-p", str(pid)]
    return args


def _aggregate_thread_stats(thread_stats: ThreadStatMap) -> StatData:
    aggregate = StatData()
    interval_totals: dict[float, dict[str, float]] = {}
    for thread in thread_stats.values():
        for name, value in thread.stat.summary.items():
            aggregate.summary[name] = aggregate.summary.get(name, 0.0) + value
        for name, unit in thread.stat.units.items():
            aggregate.units.setdefault(name, unit)
        for timestamp, values in thread.stat.intervals:
            totals = interval_totals.setdefault(timestamp, {})
            for name, value in values.items():
                totals[name] = totals.get(name, 0.0) + value
    aggregate.intervals = [
        (timestamp, interval_totals[timestamp])
        for timestamp in sorted(interval_totals)
    ]
    return aggregate


def _perf_error_summary(error_lines: list[str]) -> str:
    """Pick the actionable line out of perf's stderr noise.

    perf prefixes real errors with ``Error:`` and follows them with indented
    detail; the indented detail is the useful part.
    """
    meaningful = [ln.strip() for ln in error_lines if ln.strip()]
    if not meaningful:
        return ""
    for line in meaningful:
        if not line.startswith(("Error:", "Warning:")) and "error" not in line.lower():
            return line[:160]
    return meaningful[0][:160]


def _memory_report_args(data_path: str, report_path: str, sort_name: str,
                        inline: bool, time_quantum_ms: int | None = None) -> list[str]:
    args = ["mem", "report", "-i", data_path, "--stdio", "--field-separator=\t",
            "--show-total-period"]
    if sort_name:
        args += ["--sort", sort_name]
    if time_quantum_ms:
        args += ["--time-quantum", f"{time_quantum_ms}ms"]
    if not inline:
        args.append("--no-inline")
    return args


def _start_memory_report(data_path: str, report_path: str, inline: bool,
                         time_quantum_ms: int | None = None) -> PerfProcess:
    """Start the first `perf mem report` attempt in the background.

    It reads perf.data and nothing else, so it can run at the same time as
    `perf script`; the retry loop in _memory_report still owns the result.
    """
    return run_perf(
        _memory_report_args(data_path, report_path, _MEMORY_SORT, inline,
                            time_quantum_ms),
        timeout=900, stdout_file=report_path, defer=True,
    )


def _memory_report(data_path: str, outdir: str, events: list[str],
                   backend: str, warnings: list[str],
                   inline: bool = True,
                   started: PerfProcess | None = None,
                   time_quantum_ms: int | None = None) -> str | None:
    report_path = os.path.join(outdir, "mem_report.txt")
    saw_report = False
    last_error = ""
    last_report_text = None
    # `time`/`--time-quantum` buy the per-slice split the HTML Memory tab reads;
    # if this perf rejects either, the next attempts drop them and fall back to
    # the whole-run report rather than losing memory analysis altogether.
    attempts = ((_MEMORY_SORT, time_quantum_ms), (_MEMORY_SORT, None),
                (_MEMORY_SORT_NO_TIME, None), (_MEMORY_SORT_FALLBACK, None), ("", None))
    for attempt, (sort_name, quantum) in enumerate(attempts):
        try:
            if attempt == 0 and started is not None:
                result = started.join(timeout=900)
            else:
                result = run_perf(
                    _memory_report_args(data_path, report_path, sort_name, inline, quantum),
                    timeout=900, stdout_file=report_path,
                )
        except (PerfError, subprocess.TimeoutExpired) as exc:
            # a timed-out first attempt has already been reaped; fall through to
            # the next sort key
            result = PerfResult(-1, "", str(exc))
        error_lines = (result.stderr or "").strip().splitlines()
        if not result.ok:
            last_error = error_lines[-1][:160] if error_lines else "unknown error"
            continue
        try:
            with open(report_path, encoding="utf-8", errors="replace") as f:
                report_text = f.read()
        except OSError:
            continue
        if not report_text.strip():
            # perf exits 0 but writes nothing when it rejects an argument (an
            # unknown --sort key, for instance).  Keep the reason so the
            # warning points at the cause instead of claiming zero samples.
            last_error = _perf_error_summary(error_lines) or "perf produced no report"
            continue
        profile = parse_mem_report(report_text, set(events), "\t", None)
        if profile.total_samples > 0:
            if profile.by_tid:
                return report_path
            last_report_text = report_text
        saw_report = True
    if last_report_text is not None:
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(last_report_text)
        return report_path
    if saw_report:
        warnings.append(f"{backend.upper()} memory report contained no samples.")
    elif last_error:
        warnings.append(f"{backend.upper()} memory report failed: {last_error}")
    return None

def _ncpus() -> int:
    return os.cpu_count() or 1


_PROBE_CACHE: dict[str, tuple] = {}


def _probe_capabilities() -> tuple[list[str], list[str], str]:
    """Probe once per process; cycle mode repeats collect() many times."""
    cached = _PROBE_CACHE.get("caps")
    if cached is not None:
        return list(cached[0]), list(cached[1]), cached[2]
    # On AMD, probe all events (generic + AMD-only).  On Intel, skip AMD-only
    # events so perf stat does not emit noisy <not counted> lines.
    candidates = (doctor.GENERIC_EVENTS + doctor.AMD_ONLY_EVENTS
                  if doctor.cpu_vendor() == "AuthenticAMD"
                  else doctor.GENERIC_EVENTS)
    ev_ok, _ev_bad = doctor.supported_events(candidates)
    m_ok, m_bad = doctor.supported_metrics()
    precise = None
    for ev in ("cycles:P", "cycles:pu", "cycles"):
        ok, _ = doctor.probe_record(ev)
        if ok:
            precise = ev
            break
    precise_ev = precise or "cycles"
    _PROBE_CACHE["caps"] = (tuple(ev_ok), tuple(m_ok), precise_ev)
    return ev_ok, m_ok, precise_ev


def _write_meta(outdir: str, meta: dict) -> None:
    with open(os.path.join(outdir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


_CPU_FREQ_GLOB = "/sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq"


def _read_freqs() -> dict[int, int]:
    """Read current frequency (kHz) for each online CPU from sysfs."""
    freqs: dict[int, int] = {}
    for path in glob.glob(_CPU_FREQ_GLOB):
        try:
            # path: /sys/devices/system/cpu/cpu3/cpufreq/scaling_cur_freq
            base = os.path.basename(os.path.dirname(os.path.dirname(path)))
            cpu = int(base.removeprefix("cpu"))
            with open(path, encoding="utf-8") as f:
                freqs[cpu] = int(f.read().strip())
        except (OSError, ValueError):
            continue
    return freqs


def _read_rss(pid: int) -> int | None:
    """Resident memory of one process in bytes, or None if it is not readable.

    statm field 2 is what `top` reads too, so the number matches what a user
    sees elsewhere.  The whole process is one address space: every thread reads
    the same value, so there is no per-thread footprint to read anywhere in
    /proc and the sampler records the process, not its threads.

    A zero is reported as unreadable rather than as zero bytes.  A process that
    has exited but not been reaped still has a /proc entry whose statm is all
    zeros, and a curve that dives to nothing in its last sample says the target
    shrank when it had in fact already gone.
    """
    try:
        with open(f"/proc/{pid}/statm", encoding="utf-8") as source:
            fields = source.read().split()
    except (OSError, ValueError):
        return None
    if len(fields) < 2:
        return None
    try:
        pages = int(fields[1])
    except ValueError:
        return None
    return pages * os.sysconf("SC_PAGE_SIZE") if pages > 0 else None



def _find_amdgpu_device() -> str | None:
    """Return the sysfs device directory for the first AMD GPU with busy%."""
    for p in sorted(glob.glob("/sys/class/drm/card*/device/gpu_busy_percent")):
        dev = os.path.dirname(p)
        return dev
    return None


def _read_sysfs(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return None


def _read_sysfs_int(path: str) -> int | None:
    raw = _read_sysfs(path)
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _read_amdgpu_busy(dev: str) -> int | None:
    raw = _read_sysfs(os.path.join(dev, "gpu_busy_percent"))
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _read_amdgpu_mem(dev: str) -> tuple[int | None, int | None]:
    used = _read_sysfs(os.path.join(dev, "mem_info_vram_used"))
    total = _read_sysfs(os.path.join(dev, "mem_info_vram_total"))
    try:
        used_v = int(used) if used is not None else None
    except ValueError:
        used_v = None
    try:
        total_v = int(total) if total is not None else None
    except ValueError:
        total_v = None
    return used_v, total_v


def _read_amdgpu_sclk_mhz(dev: str) -> float | None:
    raw = _read_sysfs(os.path.join(dev, "pp_dpm_sclk"))
    if not raw:
        return None
    for line in raw.splitlines():
        if "*" not in line:
            continue
        # e.g. "0: 800Mhz *" or "1: 1100Mhz"
        for token in line.replace("Mhz", " ").replace("MHz", " ").replace("mhz", " ").split():
            try:
                return float(token)
            except ValueError:
                continue
    return None


def _read_amdgpu_gtt(dev: str) -> tuple[int | None, int | None]:
    used = _read_sysfs_int(os.path.join(dev, "mem_info_gtt_used"))
    total = _read_sysfs_int(os.path.join(dev, "mem_info_gtt_total"))
    return used, total


def _find_amdgpu_hwmon(dev: str) -> str | None:
    hwmon = os.path.join(dev, "hwmon")
    try:
        names = sorted(os.listdir(hwmon))
    except OSError:
        return None
    for name in names:
        path = os.path.join(hwmon, name)
        if os.path.isdir(path):
            return path
    return None


def _read_hwmon_temp_mc(hwmon: str | None) -> int | None:
    if not hwmon:
        return None
    # millidegrees C
    for name in ("temp1_input", "temp2_input"):
        v = _read_sysfs_int(os.path.join(hwmon, name))
        if v is not None:
            return v
    return None


def _read_hwmon_power_uw(hwmon: str | None) -> int | None:
    if not hwmon:
        return None
    # microwatts (amdgpu exposes power1_average/power1_input)
    for name in ("power1_average", "power1_input"):
        v = _read_sysfs_int(os.path.join(hwmon, name))
        if v is not None:
            return v
    return None


def _read_amdgpu_sample(dev: str, hwmon: str | None = None) -> dict:
    mem_used, mem_total = _read_amdgpu_mem(dev)
    gtt_used, _gtt_total = _read_amdgpu_gtt(dev)
    return {
        "busy_pct": _read_amdgpu_busy(dev),
        "mem_used_bytes": mem_used,
        "mem_total_bytes": mem_total,
        "freq_mhz": _read_amdgpu_sclk_mhz(dev),
        "gtt_used_bytes": gtt_used,
        "temp_mc": _read_hwmon_temp_mc(hwmon),
        "power_uw": _read_hwmon_power_uw(hwmon),
    }


class _GpuSampler:
    """Background thread that samples GPU utilization/memory/frequency.

    Prototype backends (device-wide, whole GPU): AMD drm sysfs (amdgpu).
    NVIDIA (nvidia-smi) can be added behind the same sample shape later.
    """

    def __init__(self, interval: float = 0.2):
        self.interval = interval
        self.samples: list[list] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.t0: float | None = None
        self.backend: str | None = None
        self.device: str | None = None
        self._dev: str | None = None
        self._hwmon: str | None = None

    def detect(self) -> bool:
        dev = _find_amdgpu_device()
        if dev is None:
            return False
        self._dev = dev
        self._hwmon = _find_amdgpu_hwmon(dev)
        self.backend = "amdgpu-sysfs"
        # best-effort device name
        card = os.path.basename(os.path.dirname(dev))
        self.device = card
        return True

    def start(self) -> bool:
        if self._dev is None and not self.detect():
            return False
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return True

    def stop(self) -> list[list]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        return self.samples

    def _run(self) -> None:
        assert self._dev is not None
        self.t0 = _sample_clock()
        while not self._stop.is_set():
            s = _read_amdgpu_sample(self._dev, self._hwmon)
            if any(v is not None for v in s.values()):
                self.samples.append([
                    _sample_clock() - self.t0,
                    s["busy_pct"],
                    s["mem_used_bytes"],
                    s["mem_total_bytes"],
                    s["freq_mhz"],
                    s["gtt_used_bytes"],
                    s["temp_mc"],
                    s["power_uw"],
                ])
            self._stop.wait(self.interval)

class _RssSampler:
    """Background thread that samples the target's resident memory over time."""

    def __init__(self, pid: int, interval: float = 0.01):
        self.pid = pid
        self.interval = interval
        self.samples: list[tuple[float, int]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        # same clock and the same reason as the frequency sampler's - see
        # _sample_clock
        self.t0: float | None = None

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> list[tuple[float, int]]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        return self.samples

    def _run(self) -> None:
        t0 = self.t0 = _sample_clock()
        while not self._stop.is_set():
            rss = _read_rss(self.pid)
            if rss is not None:
                self.samples.append((_sample_clock() - t0, rss))
            self._stop.wait(self.interval)


def _find_cpu_temp_path() -> str | None:
    # k10temp/coretemp package temp (millidegrees C). On this AMD laptop
    # k10temp is hwmon4/temp1_input and reads ~39 C at idle; an unfiltered
    # "temp1_input" scan would pick acpitz or the battery instead.
    for name in ("k10temp", "coretemp", "zenpower"):
        for hw in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
            n = _read_sysfs(os.path.join(hw, "name"))
            if n != name:
                continue
            for f in ("temp1_input", "tctl_input", "temp2_input"):
                p = os.path.join(hw, f)
                if os.path.exists(p):
                    return p
    for hw in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        n = _read_sysfs(os.path.join(hw, "name")) or ""
        if not any(k in n.lower() for k in ("cpu", "k10", "core")):
            continue
        p = os.path.join(hw, "temp1_input")
        if os.path.exists(p):
            return p
    return None


def _find_rapl_energy_path() -> tuple[str | None, float | None]:
    # Returns (energy_uj_path, max_range_uj_or_none). CPU package power is
    # best-effort: on this host intel-rapl:0/energy_uj exists but is root-only
    # (Permission denied), so the readability probe skips it.
    for base in sorted(glob.glob("/sys/class/powercap/*")):
        name = _read_sysfs(os.path.join(base, "name"))
        if name not in {"package-0", "core"} and not os.path.basename(base).startswith("intel-rapl"):
            continue
        energy = os.path.join(base, "energy_uj")
        if not os.path.exists(energy):
            continue
        try:
            with open(energy, encoding="utf-8") as f:
                f.read()
        except OSError:
            continue
        max_range = _read_sysfs_int(os.path.join(base, "max_energy_range_uj"))
        return energy, float(max_range) if max_range else None
    return None, None


def _read_cpu_sample(temp_path: str | None, energy_path: str | None) -> dict:
    temp_mc = _read_sysfs_int(temp_path) if temp_path else None
    energy_uj = _read_sysfs_int(energy_path) if energy_path else None
    return {"temp_mc": temp_mc, "energy_uj": energy_uj}


class _CpuSensorSampler:
    """Background sampler for CPU temperature and (best-effort) package power.

    Power uses RAPL energy_uj deltas when readable; temperature uses hwmon
    (k10temp/coretemp). Either source may be missing.
    """

    def __init__(self, interval: float = 0.5):
        self.interval = interval
        self.samples: list[list] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.t0: float | None = None
        self.temp_path: str | None = None
        self.energy_path: str | None = None
        self.energy_max: float | None = None
        self.temp_source: str | None = None
        self.power_source: str | None = None

    def detect(self) -> bool:
        self.temp_path = _find_cpu_temp_path()
        self.energy_path, self.energy_max = _find_rapl_energy_path()
        if self.temp_path:
            self.temp_source = (_read_sysfs(os.path.join(os.path.dirname(self.temp_path), "name"))
                                or os.path.basename(self.temp_path))
        if self.energy_path:
            base = os.path.dirname(self.energy_path)
            self.power_source = _read_sysfs(os.path.join(base, "name")) or "rapl"
        return self.temp_path is not None or self.energy_path is not None

    def start(self) -> bool:
        if self.temp_path is None and self.energy_path is None:
            self.detect()
        if self.temp_path is None and self.energy_path is None:
            return False
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return True

    def stop(self) -> list[list]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        return self.samples

    def _run(self) -> None:
        self.t0 = _sample_clock()
        prev_energy = None
        prev_t = None
        while not self._stop.is_set():
            now = _sample_clock()
            s = _read_cpu_sample(self.temp_path, self.energy_path)
            power_w = None
            energy = s["energy_uj"]
            if energy is not None and prev_energy is not None and prev_t is not None:
                dt = now - prev_t
                de = float(energy) - float(prev_energy)
                if de < 0 and self.energy_max:
                    de += self.energy_max
                if dt > 0 and de >= 0:
                    power_w = (de / 1_000_000.0) / dt
            if energy is not None:
                prev_energy = energy
                prev_t = now
            if s["temp_mc"] is not None or power_w is not None:
                self.samples.append([now - self.t0, s["temp_mc"], power_w])
            self._stop.wait(self.interval)


class _FreqSampler:
    """Background thread that samples CPU frequencies from sysfs."""

    def __init__(self, interval: float = 0.01):
        self.interval = interval
        self.samples: list[tuple[float, dict[int, int]]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        # reading on perf's clock that the sample offsets are relative to, which
        # is what puts the frequency curve on the sample timeline - see
        # _sample_clock for why that is not simply time.monotonic()
        self.t0: float | None = None

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> list[tuple[float, dict[int, int]]]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        return self.samples

    def _run(self) -> None:
        t0 = self.t0 = _sample_clock()
        while not self._stop.is_set():
            freqs = _read_freqs()
            if freqs:
                self.samples.append((_sample_clock() - t0, freqs))
            self._stop.wait(self.interval)


# `perf stat --per-thread` counts only the threads alive when it attaches, so
# the target has to build its thread pool before the counting pass freezes it.
# clickhouse-local needs ~90 ms to get there; 0.15 s covers it with headroom.
# `--startup-grace` tunes it, 0 to attach as early as possible.
DEFAULT_STARTUP_GRACE = 0.15
_COLLECTOR_SETTLE_GRACE = 0.1
_COLLECTOR_FLUSH_GRACE = 2.0


def _settle_target(target: subprocess.Popen, grace: float) -> None:
    """Let the target reach its steady thread count before freezing it.

    Returns early once the target is gone, so a workload that finishes inside
    the grace is not held for the rest of it.
    """
    deadline = time.monotonic() + grace
    while target.poll() is None and time.monotonic() < deadline:
        time.sleep(0.002)


def _process_state(pid: int) -> str | None:
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as source:
            text = source.read()
    except OSError:
        return None
    try:
        return text.rsplit(")", 1)[1].split()[0]
    except (IndexError, ValueError):
        return None


def _target_alive(pid: int) -> bool:
    state = _process_state(pid)
    return state is not None and state != "Z"


def _signal_target(
    pid: int,
    sig: int,
    warnings: list[str],
    process_group: bool = False,
) -> bool:
    try:
        if process_group:
            os.killpg(pid, sig)
        else:
            os.kill(pid, sig)
    except ProcessLookupError:
        return False
    except OSError as exc:
        warnings.append(f"Could not signal target PID {pid}: {exc}")
        return False
    return True


def _launch_collector(args: list[str], label: str, warnings: list[str]) -> PerfProcess | None:
    try:
        return start_perf(args)
    except (OSError, PerfError) as exc:
        warnings.append(f"Could not start perf {label}: {exc}")
        return None


def _settle_collector(process: PerfProcess | None, timeout: float) -> PerfResult | None:
    if process is None:
        return None
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return process.result()
        time.sleep(0.005)
    return None


def _collector_error(result: PerfResult | None) -> str:
    stderr = result.stderr if result is not None else ""
    lines = stderr.strip().splitlines()
    return lines[-1][:200] if lines else "collector exited unsuccessfully"


def _frame_pointer_args(args: list[str]) -> list[str]:
    args = list(args)
    for index, arg in enumerate(args):
        if arg == "--call-graph":
            args[index:index + 2] = _callgraph_args("fp")
            return args
    args[1:1] = _callgraph_args("fp")
    return args


def _monitor_collectors(
    stat_process: PerfProcess | None,
    record_process: PerfProcess | None,
    target: subprocess.Popen | None,
    target_pid: int,
    duration: float | None,
) -> float:
    deadline = time.monotonic() + duration if duration is not None else None
    target_exit_time: float | None = None
    while True:
        now = time.monotonic()
        target_gone = (
            target.poll() is not None if target is not None else not _target_alive(target_pid)
        )
        if target_gone and target_exit_time is None:
            target_exit_time = now
        if deadline is not None and now >= deadline:
            return deadline
        running = any(
            process is not None and process.poll() is None
            for process in (stat_process, record_process)
        )
        if not running:
            return target_exit_time or now
        if target_exit_time is not None and now - target_exit_time >= _COLLECTOR_FLUSH_GRACE:
            return target_exit_time
        time.sleep(0.02)


# How long a collector gets to exit after being asked to, before it is escalated
# to SIGTERM.  perf's flush is proportional to perf.data, and that file is not
# small for a wide target: sampling a 359-thread clickhouse-server at 499 Hz with
# 16 KiB DWARF stacks writes ~140 MB for a one-second window, and perf needs tens
# of seconds to write it out.  With the old 2 s it was still flushing when the
# SIGTERM arrived, which killed the record, and a record judged failed takes its
# samples with it - a full perf.data discarded because of a stop that was too
# impatient.  Perf that truly hangs still gets escalated; it just gets to finish.
_COLLECTOR_STOP_GRACE = 60.0


def _write_recording_marker(outdir: str) -> None:
    """Tell a driver waiting on this profile that measurement has started.

    The wall-clock line is for a reader; the contract is the file's existence, at
    the instant before the collectors are monitored. Best effort by design: a
    driver that waits for it and does not find it falls back to its own timeout,
    and a profile is still a profile without it.
    """
    try:
        with open(os.path.join(outdir, RECORDING_MARKER), "w", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    except OSError:
        pass


def _sample_clock() -> float:
    """The clock perf prints its sample timestamps on.

    The samplers record offsets from their own origin and the report places them
    against perf's sample times, so the origin has to be on perf's axis. It is
    not always CLOCK_MONOTONIC: perf's timestamps come from the kernel's own
    clock, which a *time namespace* does not shift for the kernel while it does
    shift what userspace reads. Measured on a host whose shell sits in one:
    time.monotonic() read 13711 s where perf and /proc/uptime read 39873 s, and
    every RSS and Frequency reading landed 7 hours outside the sample window -
    so both header charts drew empty while the data sat in the file, whole.
    CLOCK_BOOTTIME is the axis perf's numbers are on there, and where no time
    namespace is in play it differs from CLOCK_MONOTONIC only by the time the
    machine spent suspended, which is what a curve of a running profile should
    cover anyway.
    """
    if hasattr(time, "CLOCK_BOOTTIME"):
        return time.clock_gettime(time.CLOCK_BOOTTIME)
    return time.monotonic()


def _finish_collector(process: PerfProcess | None) -> PerfResult | None:
    if process is None:
        return None
    try:
        return process.stop(grace=_COLLECTOR_STOP_GRACE)
    except (OSError, PerfError, subprocess.TimeoutExpired) as exc:
        return PerfResult(1, "", str(exc))


def _cleanup_run_target(target: subprocess.Popen | None, warnings: list[str]) -> int | None:
    if target is None:
        return None
    if target.poll() is not None:
        return target.wait()
    try:
        return target.wait(timeout=0.5)
    except subprocess.TimeoutExpired:
        warnings.append("Collectors ended before the target; stopping the owned target.")
    try:
        os.killpg(target.pid, signal.SIGTERM)
    except OSError:
        try:
            target.terminate()
        except OSError:
            pass
    try:
        return target.wait(timeout=2)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(target.pid, signal.SIGKILL)
        except OSError:
            try:
                target.kill()
            except OSError:
                pass
        return target.wait()


# perf prints a frame it could not symbolize as "<addr> [unknown] ([unknown])",
# and _frame() (parsers.py) rewrites that pair into the single tag [kernel] for
# an address in the kernel's space or [unresolved] for anything else - deciding
# on the `ff` prefix alone and throwing the address away.  So the whole line
# collapses from 39 bytes to 20 and the profile keeps none of the difference -
# 801,888 of them on one ClickBench query.  On a host with
# kernel.kptr_restrict=1 they are *every* kernel frame, and measured across five
# ClickBench/duckdb profiles that was 2.7M lines, a fifth of script.txt.
# Writing the tag the parser would have produced anyway makes the rewrite
# provably parse-identical rather than merely equivalent-looking.
#
# The address must be at least 4 hex digits for a second reason: a null frame
# prints a bare "0", which _FRAME_RE's `addr` group also refuses, so `sym`
# swallows the run and the report shows a frame named "0 [unknown]".  Rewriting
# that line would change what the reader sees, so this pattern leaves it alone -
# and so it leaves the symbol-unknown-but-dso-known shape (`[heap]`, `//anon`),
# whose dso the profile does keep.
_UNRESOLVED_FRAME_RE = re.compile(r"^\s+(?P<addr>[0-9a-f]{4,}) \[unknown\] \(\[unknown\]\)\s*$")


def _split_line_ending(line: str) -> tuple[str, str]:
    """A line and its own terminator, so a rewrite cannot eat the newline.

    The file is read in text mode, so a CRLF is already a `\\n` by the time it
    gets here and one suffix test covers every ending there is.  Stripping a
    cell can take the line's own `\\n` with it, and a memory report that lost the
    newline after its column header parses as header-and-first-row fused into one
    line - which took the whole report to zero samples.
    """
    if line.endswith("\n"):
        return line[:-1], "\n"
    return line, ""


def _compact_script(source, destination, markers: tuple[str, ...] = (), wait_output=None) -> bool:
    """Copy *source* to *destination*, shrinking the two kinds of line it can.

    An unresolved frame becomes the tag `_frame` derives from it.  A line
    carrying any of *markers* is the wait carve-out and goes to *wait_output*
    instead, which is what lets the two rewrites share the single pass this dump
    already costs rather than adding a second one.  Returns whether any marker
    hit, so the caller knows whether a wait half exists at all.
    """
    found = False
    for line in source:
        if markers and any(marker in line for marker in markers):
            found = True
            if wait_output is not None:
                wait_output.write(line)
            continue
        body, ending = _split_line_ending(line)
        match = _UNRESOLVED_FRAME_RE.match(body)
        if match is not None:
            tag = "[kernel]" if match.group("addr").startswith("ff") else "[unresolved]"
            body = f"\t{tag} ({tag})"
        destination.write(body + ending)
    return found


def _compact_script_file(script_path: str) -> None:
    """Rewrite a `perf script` dump in place with its unresolved frames compacted.

    A dump perf reported success on but never wrote is nothing to compact, and
    the caller has already decided what to make of it - only its absence is
    absorbed here, so a real I/O failure still surfaces rather than leaving a
    profile whose dump silently kept the weight it was meant to shed.
    """
    if not os.path.exists(script_path):
        return
    compacted_path = script_path + ".compacted"
    try:
        with open(script_path, encoding="utf-8", errors="replace") as source, \
                open(compacted_path, "w", encoding="utf-8") as destination:
            _compact_script(source, destination)
        os.replace(compacted_path, script_path)
    finally:
        try:
            os.unlink(compacted_path)
        except OSError:
            pass


def _compact_mem_report(report_path: str) -> None:
    """Strip `perf report`'s column padding out of a memory report, in place.

    We ask for `--field-separator=\t` but perf still right-pads every cell to
    the width of the column, and that width is set by the longest symbol in the
    report: a ClickHouse template instantiation runs to several hundred
    characters, so on the five profiles measured here 87% of mem_report.txt was
    spaces - 104 MB of padding around 11 MB of report, and the largest artifact
    in the directory.

    `_split_cells` (memory.py) splits on the tab and strips each cell, so the
    padding is gone the moment the file is read: re-joining stripped cells with
    the tab it already used cannot change a single parsed field.  Only
    tab-bearing lines are rewritten, leaving the `#` preamble and the "Kernel
    address can't be resolved" prose alone - they are matched by prefix and
    never split.
    """
    if not os.path.exists(report_path):
        return
    compacted_path = report_path + ".compacted"
    try:
        with open(report_path, encoding="utf-8", errors="replace") as source, \
                open(compacted_path, "w", encoding="utf-8") as destination:
            for line in source:
                body, ending = _split_line_ending(line)
                if "\t" in body:
                    body = "\t".join(cell.strip() for cell in body.split("\t"))
                destination.write(body + ending)
        os.replace(compacted_path, report_path)
    finally:
        try:
            os.unlink(compacted_path)
        except OSError:
            pass


def _wait_artifact(script_path: str, outdir: str, events: list[str]) -> str | None:
    markers = tuple(f"{event}:" for event in events)
    wait_path = os.path.join(outdir, "wait.txt")
    filtered_path = script_path + ".filtered"
    try:
        with open(script_path, encoding="utf-8", errors="replace") as source, \
                open(wait_path, "w", encoding="utf-8") as wait_output, \
                open(filtered_path, "w", encoding="utf-8") as script_output:
            found = _compact_script(source, script_output, markers, wait_output)
        os.replace(filtered_path, script_path)
    finally:
        try:
            os.unlink(filtered_path)
        except OSError:
            pass
    if found:
        return wait_path
    try:
        os.unlink(wait_path)
    except OSError:
        pass
    return None


def _fmt_size(nbytes: int) -> str:
    """A size with the unit that fits it.

    A recording is 100 MB for a wide target and 40 KB for a single-threaded one,
    and "0.0 MiB" for the second reads as a bug rather than as "it was small".
    Same unit ladder as `report_terminal._fmt_bytes`, deliberately a copy rather
    than an import - the collector has no business depending on a report renderer
    - and one decimal rather than two, because this goes in a sentence and that
    goes in an aligned column.
    """
    for div, suffix in ((1 << 30, "GiB"), (1 << 20, "MiB"), (1 << 10, "KiB")):
        if nbytes >= div:
            return f"{nbytes / div:,.1f} {suffix}"
    return f"{nbytes:,.0f} B"


def _retire_raw(outdir: str, names: list[str], keep: bool) -> dict:
    """Drop the raw perf recordings once every dump has been taken from them.

    The recording is not an input to anything vperf does again: script.txt,
    mem_report.txt and wait.txt are all it feeds, `load_profile` reads only
    those, and `vperf report` replays them without ever opening perf.data. What
    it is worth is re-deriving the dumps by hand - `perf script` with the DWARF
    inlines left in, `perf report`, `perf archive`, `perf convert` - and that is
    a per-profile decision rather than a default: a one-second window over a wide
    target writes ~100 MB (measured 94 MB for one ClickBench query against a
    359-thread clickhouse-server), so a sweep leaves tens of GB behind.

    So the recordings go, and `--keep-perf-data` keeps them. The sizes are
    recorded either way, because meta.json is what tells a later `vperf report`
    what the directory held and why the raw file is not there.

    Only the names this run recorded are considered, never a directory listing:
    `-o` reuses an existing outdir, so a perf.data left by an earlier run into
    the same directory must not be deleted by this one.
    """
    total = 0
    found: list[str] = []
    for name in names:
        try:
            total += os.path.getsize(os.path.join(outdir, name))
        except OSError:
            continue
        found.append(name)
    if not keep:
        for name in found:
            try:
                os.unlink(os.path.join(outdir, name))
            except OSError:
                pass
        if found:
            # a deliberate default, so it is a line of its own rather than a
            # warning: under a "Warnings:" header every run would carry one and
            # the header would stop meaning anything
            print(f"Removed raw recording {', '.join(found)} ({_fmt_size(total)}). "
                  "Pass --keep-perf-data to keep it for `perf script` / "
                  "`perf report` / `perf archive`.")
    return {"kept": keep, "bytes": total or None}


def _collect_combined(
    target_cmd: list[str] | None,
    pid: int | None,
    outdir: str,
    freq: int,
    interval_ms: int | None,
    duration: float | None,
    use_memory: bool,
    mem_period: int,
    use_wait: bool,
    use_freq: bool,
    use_rss: bool,
    callgraph_mode: str,
    inline: bool,
    quiet_stdout: bool,
    ev_list: list[str],
    metric_list: list[str],
    precise_ev: str,
    memory_plan: _MemoryPlan | None,
    warnings: list[str],
    startup_grace: float = DEFAULT_STARTUP_GRACE,
    mem_time_quantum: int | None = None,
    keep_perf_data: bool = False,
    use_gpu: bool = True,
) -> ProfileData:
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    stat_path = os.path.abspath(os.path.join(outdir, "stat_threads.csv"))
    data_path = os.path.join(outdir, "perf.data")
    wait_events: list[str] = []
    # which of the two absences this is: nobody asked for the pass, or the host
    # could not give it.  Recorded because the report cannot tell them apart
    # from wait.txt's absence alone, and a note that blames the capability for a
    # --no-wait profile sends the reader after a problem they do not have.
    wait_reason = "disabled" if not use_wait else None
    wait_detail: str | None = None
    if use_wait:
        if probe_wait():
            from .wait import TRACEPOINT_EVENTS
            wait_events = list(TRACEPOINT_EVENTS)
        else:
            # the denial names the real cause - tracefs is root-only and it takes
            # CAP_DAC_READ_SEARCH, not CAP_PERFMON or paranoid, to read it - and
            # prints the setcap line for this host's real perf binary
            wait_reason = "unavailable"
            wait_detail = wait_denial_reason()
            warnings.append("Wait analysis skipped: " + wait_detail)

    target: subprocess.Popen | None = None
    target_pid = int(pid) if pid is not None else 0
    target_exit_code: int | None = None
    target_paused = False
    target_ready = True
    if target_cmd is not None:
        try:
            target = subprocess.Popen(
                target_cmd,
                stdout=subprocess.DEVNULL if quiet_stdout else None,
                start_new_session=True,
            )
        except OSError as exc:
            raise PerfError(f"target failed to start: {exc}") from exc
        _settle_target(target, startup_grace)
        if target.poll() is not None:
            target_exit_code = target.wait()
            target_ready = False
            warnings.append("Target exited during collector startup grace; target was not rerun.")
        else:
            target_ready = _signal_target(
                target.pid, signal.SIGSTOP, warnings, process_group=True,
            )
            target_paused = target_ready
    else:
        state = _process_state(target_pid)
        if state is None:
            target_ready = False
            warnings.append(f"PID {target_pid} exited before collectors could attach.")
        elif state not in ("T", "t"):
            # Freezing an attached target keeps the window while the collectors
            # open on it out of the profile.  A process that is already running
            # has no startup for that to protect, so a SIGSTOP we are not
            # allowed to send - another user's server, say a systemd
            # clickhouse-server - is a warning and not a reason to profile
            # nothing: the collectors open on it either way, just without the
            # pause.  Only a freeze we did take is ever continued below.
            if _signal_target(target_pid, signal.SIGSTOP, warnings):
                target_paused = True
            else:
                warnings.append(
                    f"Could not freeze PID {target_pid} (not ours to signal); "
                    f"profiling it from the moment the collectors are up."
                )

    stat_process: PerfProcess | None = None
    record_process: PerfProcess | None = None
    # declared out here because the code after the try stops them: an interrupt
    # inside the try must leave them defined, not unbound
    freq_sampler: _FreqSampler | None = None
    rss_sampler: _RssSampler | None = None
    gpu_sampler: _GpuSampler | None = None
    cpu_sensor_sampler: _CpuSensorSampler | None = None
    active_memory_plan = memory_plan
    active_callgraph = callgraph_mode
    active_interval_ms = interval_ms
    if target_ready and target_cmd is not None:
        target_pid = target.pid
    # Everything from here to the monitor is inside one try: a collector that
    # is launched and then orphaned by an interrupt holds the PMU for the rest
    # of the machine's life, and every later profile then fails to open its
    # events ("current value: 4294967295,0"). The gap between perf record
    # starting and the monitor loop beginning is a collector-settle window plus
    # the samplers' own start, and a driver's SIGINT can land in it.
    session_start = time.monotonic()
    observation_end = session_start
    record_launch_t0 = None
    record_exit_t0 = None
    try:
        if target_ready:
            stat_args = _attached_stat_args(
                stat_path, ev_list, metric_list, interval_ms, target_pid,
            )
            stat_process = _launch_collector(stat_args, "stat", warnings)
            record_args = _attached_record_args(
                data_path, precise_ev, freq, active_callgraph,
                active_memory_plan, wait_events, target_pid,
            )
            record_process = _launch_collector(record_args, "record", warnings)
            stat_startup = _settle_collector(stat_process, _COLLECTOR_SETTLE_GRACE)
            record_startup = _settle_collector(record_process, _COLLECTOR_SETTLE_GRACE)
            if stat_startup is not None and not stat_startup.ok and active_interval_ms:
                stat_args = _attached_stat_args(
                    stat_path, ev_list, metric_list, None, target_pid,
                )
                stat_process = _launch_collector(stat_args, "stat without intervals", warnings)
                stat_startup = _settle_collector(stat_process, _COLLECTOR_SETTLE_GRACE)
                if stat_startup is not None and stat_startup.ok:
                    warnings.append(
                        "Per-thread interval collection unavailable; timeline falls back to samples."
                    )
                    active_interval_ms = None
            if record_startup is not None and not record_startup.ok:
                if active_memory_plan is not None:
                    warnings.append(
                        f"Co-joined {active_memory_plan.backend.upper()} memory sampling failed; "
                        "retrying CPU-only."
                    )
                    active_memory_plan = None
                    record_args = _attached_record_args(
                        data_path, precise_ev, freq, active_callgraph,
                        active_memory_plan, wait_events, target_pid,
                    )
                    record_process = _launch_collector(record_args, "record", warnings)
                    record_startup = _settle_collector(record_process, _COLLECTOR_SETTLE_GRACE)
                if record_startup is not None and not record_startup.ok and active_callgraph == "dwarf":
                    warnings.append("DWARF call graphs failed; retrying with frame pointers.")
                    active_callgraph = "fp"
                    record_args = _frame_pointer_args(record_args)
                    record_process = _launch_collector(record_args, "record", warnings)
                    record_startup = _settle_collector(record_process, _COLLECTOR_SETTLE_GRACE)
            if stat_startup is not None and not stat_startup.ok:
                warnings.append(f"perf stat failed: {_collector_error(stat_startup)}")

        if use_freq:
            try:
                freq_sampler = _FreqSampler(interval=0.01)
                freq_sampler.start()
            except Exception:
                freq_sampler = None
        if use_rss and target_pid > 0:
            try:
                rss_sampler = _RssSampler(target_pid, interval=0.01)
                rss_sampler.start()
            except Exception:
                rss_sampler = None
        if use_gpu:
            try:
                gpu_sampler = _GpuSampler(interval=0.2)
                if not gpu_sampler.start():
                    gpu_sampler = None
            except Exception:
                gpu_sampler = None
        try:
            cpu_sensor_sampler = _CpuSensorSampler(interval=0.2)
            if not cpu_sensor_sampler.start():
                cpu_sensor_sampler = None
        except Exception:
            cpu_sensor_sampler = None
        if record_process is not None:
            # The clock perf prints its sample timestamps on, read at the moment
            # the recording starts; its exit is stamped the same way below. What
            # userspace can read is not necessarily that clock: a time namespace
            # shifts CLOCK_MONOTONIC by its offset, and beyond that perf's own
            # clock runs ahead of CLOCK_BOOTTIME by a drift proportional to
            # uptime (measured here: 0.38 s at 2.3 h of uptime, 3.9 s at 11.8 h -
            # about 0.9 ms per minute, so it grows by roughly 1.6 s a day).
            # Neither is knowable in advance and both grow, so the two ends go
            # into meta.json and the report derives the offset from the samples it
            # already has. See report_html._sample_clock_bias.
            record_launch_t0 = _sample_clock()
        if target_paused:
            if _signal_target(target_pid, signal.SIGCONT, warnings, process_group=target is not None):
                target_paused = False

        if target_ready:
            effective_duration = None
            if target is None:
                effective_duration = 5.0 if duration is None else duration
            # Announce that the collectors are live, which is what a driver
            # ending this profile with SIGINT needs to know before it starts the
            # workload it is profiling. perf.data appearing is too early a signal
            # to race on: it exists from the moment perf record opens, and a
            # collector-settle window plus the samplers' start still have to pass
            # before the monitor loop begins - long enough for a query that
            # finishes in 50 ms to send its SIGINT into a window where nothing has
            # been sampled and there is no profile to report.
            _write_recording_marker(outdir)
            # The measured window starts here, not above: the capability probes
            # and the collector launch are setup, not part of what the profile
            # claims to have measured.
            session_start = time.monotonic()
            observation_end = _monitor_collectors(
                stat_process, record_process, target, target_pid, effective_duration,
            )
    except BaseException as exc:
            if target_paused:
                _signal_target(
                    target_pid, signal.SIGCONT, warnings,
                    process_group=target is not None,
                )
            # SIGINT is how `attach` is meant to end: it is how a driver stops
            # a profile the moment the work it was watching is over (the
            # ClickBench driver sends it when the query returns), and a person
            # pressing Ctrl-C on a long attach wants the partial profile too.
            # Falling through here is what turns that into a report - the
            # collectors are finished and the artifacts written below, exactly
            # as if the duration had elapsed. Run mode keeps unwinding: there
            # the target is ours to kill rather than to watch.
            if target is None and target_pid > 0 and isinstance(exc, KeyboardInterrupt):
                warnings.append(
                    f"Profiling ended on SIGINT after "
                    f"{time.monotonic() - session_start:.1f}s; "
                    f"the rest of the --duration window was not collected."
                )
                observation_end = time.monotonic()
            else:
                _finish_collector(record_process)
                _finish_collector(stat_process)
                _cleanup_run_target(target, warnings)
                raise
    elapsed = max(0.0, observation_end - session_start)
    quantum_ms = mem_time_quantum if mem_time_quantum else mem_time_quantum_ms(elapsed)
    if target is not None:
        if target_paused and _signal_target(
                target_pid, signal.SIGCONT, warnings, process_group=True):
            target_paused = False
        target_exit_code = _cleanup_run_target(target, warnings)
    if target_exit_code not in (None, 0):
        warnings.append(f"Target exited with status {target_exit_code}.")

    record_result = _finish_collector(record_process)
    # stamped here, not before: the recording ends when perf is done writing, and
    # the samples run to that moment. Stamping it a few ms early would make the
    # samples' span look longer than the recording they came from.
    record_exit_t0 = _sample_clock() if record_process is not None else None
    stat_result = _finish_collector(stat_process)

    # The samplers stop here, after the collectors, not when the monitor returned:
    # their curves are placed against the sample times, and perf's first sample
    # is not the moment it was launched. On a host where opening the events takes
    # seconds - a virtualised PMU, or 359 threads to attach to - stopping them
    # with the monitor leaves the curve covering a stretch of time no sample
    # falls in, and the RSS and Frequency charts then draw empty over data that
    # was collected all along. The readings they add past the last sample are
    # outside the window the charts draw and cost nothing.
    freq_timeline: list | None = None
    if freq_sampler is not None:
        freq_timeline = freq_sampler.stop()
    rss_timeline: list | None = None
    if rss_sampler is not None:
        rss_timeline = rss_sampler.stop()
    gpu_timeline: list | None = None
    if gpu_sampler is not None:
        gpu_timeline = gpu_sampler.stop()
    cpu_sensor_timeline: list | None = None
    if cpu_sensor_sampler is not None:
        cpu_sensor_timeline = cpu_sensor_sampler.stop()

    if record_result is not None and not record_result.ok:
        warnings.append(f"perf record failed: {_collector_error(record_result)}")
    if stat_result is not None and not stat_result.ok:
        warnings.append(f"perf stat failed: {_collector_error(stat_result)}")

    known = set(ev_list) | set(metric_list)
    thread_stats: ThreadStatMap | None = None
    stat_data = StatData()
    if os.path.exists(stat_path):
        try:
            with open(stat_path, encoding="utf-8", errors="replace") as source:
                parsed_threads = parse_per_thread_stat_csv(source.read(), known)
            if parsed_threads:
                thread_stats = parsed_threads
                stat_data = _aggregate_thread_stats(parsed_threads)
            else:
                warnings.append("perf stat produced no per-thread output.")
        except OSError:
            warnings.append("Could not read perf per-thread stat output.")
    if thread_stats is None:
        stat_csv = os.path.join(outdir, "stat.csv")
        if os.path.exists(stat_csv):
            with open(stat_csv, encoding="utf-8", errors="replace") as source:
                stat_data.merge(parse_stat_csv(source.read(), known))

    script_path: str | None = None
    wait_path: str | None = None
    record_ok = record_result is not None and record_result.ok
    mem_backend = active_memory_plan.backend if active_memory_plan else None
    memory_events = active_memory_plan.events if active_memory_plan else []
    want_mem_report = (record_ok and active_memory_plan is not None
                       and os.path.exists(data_path))

    # perf script and perf mem report are two independent reads of perf.data,
    # and by this point the target is gone and the collectors are stopped, so
    # nothing is being measured: start both before joining either and the phase
    # costs max() instead of sum().  Each still writes its own artifact, which
    # is what `vperf report` replays later.
    script_candidate = os.path.join(outdir, "script.txt")
    script_proc: PerfProcess | None = None
    mem_proc: PerfProcess | None = None
    if record_ok:
        script_args = ["script", "-i", data_path]
        if not inline:
            # Inline expansion reads the target's DWARF; for a stripped-debug
            # --strip-debug'd or multi-million-symbol binary it dominates the
            # dump time (tens of seconds per invocation on the same perf.data).
            script_args.append("--no-inline")
        script_proc = run_perf(script_args, timeout=600, stdout_file=script_candidate,
                               defer=True)
    if want_mem_report:
        mem_proc = _start_memory_report(data_path, os.path.join(outdir, "mem_report.txt"),
                                        inline, quantum_ms)

    if script_proc is not None:
        try:
            script_result = script_proc.join(timeout=600)
        except (OSError, PerfError) as exc:
            script_result = PerfResult(-1, "", str(exc))
        finally:
            script_proc.close()
        if script_result.ok:
            script_path = script_candidate
            if wait_events:
                wait_path = _wait_artifact(script_path, outdir, wait_events)
                if wait_path is None:
                    # the events were in the recording and none of them came back
                    # out of the dump: a third cause, neither "not asked for" nor
                    # "the host said no", and the one the reader least suspects
                    wait_reason = "empty"
                    warnings.append("Wait events recorded but script contained no wait samples.")
            else:
                # No carve-out to share a pass with - --no-wait, or a host the
                # wait probe refused - so the dump is compacted on its own.
                _compact_script_file(script_path)
        else:
            error_lines = (script_result.stderr or "").strip().splitlines()
            warnings.append(
                "Could not dump samples via perf script: "
                + (error_lines[-1][:200] if error_lines else "unknown")
            )

    mem_report_path: str | None = None
    memory_enabled = False
    memory_cojoined = False
    if want_mem_report:
        try:
            mem_report_path = _memory_report(
                data_path, outdir, memory_events, mem_backend or "memory", warnings,
                inline=inline, started=mem_proc, time_quantum_ms=quantum_ms,
            )
        finally:
            if mem_proc is not None:
                mem_proc.close()
        memory_enabled = mem_report_path is not None
        memory_cojoined = memory_enabled
    if mem_report_path is not None:
        # Past the sort-key ladder, so no attempt can still be writing it, and
        # inside the deferred window, so it overlaps the tail of the dump.
        _compact_mem_report(mem_report_path)

    # The last read of perf.data is the final `perf mem report` attempt above,
    # and both deferred children have been joined by now, so this is the earliest
    # point past it: retiring it here frees the space before the parse and the
    # HTML render rather than after them.
    raw_meta = _retire_raw(outdir, ["perf.data"], keep_perf_data)

    if freq_timeline:
        with open(os.path.join(outdir, "freq.json"), "w", encoding="utf-8") as destination:
            json.dump(freq_timeline, destination)
    if rss_timeline:
        with open(os.path.join(outdir, "rss.json"), "w", encoding="utf-8") as destination:
            json.dump(rss_timeline, destination)
    if gpu_timeline:
        with open(os.path.join(outdir, "gpu.json"), "w", encoding="utf-8") as destination:
            json.dump(gpu_timeline, destination)
    if cpu_sensor_timeline:
        with open(os.path.join(outdir, "cpu_sensors.json"), "w", encoding="utf-8") as destination:
            json.dump(cpu_sensor_timeline, destination)

    target_meta: dict = {
        "cmd": target_cmd,
        "pid": pid,
        "duration": duration,
    }
    if target_exit_code is not None:
        target_meta["exit_code"] = target_exit_code
    stat_cojoined = bool(
        thread_stats and stat_result is not None and stat_result.ok
        and record_result is not None and record_result.ok
    )
    meta = {
        "version": 1,
        "mode": "attach" if pid is not None else "run",
        "target": target_meta,
        "started": started,
        "host": socket.gethostname(),
        "cpu_vendor": doctor.cpu_vendor(),
        "kernel": platform.release(),
        "ncpus": _ncpus(),
        "freq": freq,
        "interval_ms": active_interval_ms,
        "events": ev_list,
        "metrics": metric_list,
        "precise_event": precise_ev,
        "callgraph": callgraph_mode,
        "inline": inline,
        "thread_stats": {
            "enabled": thread_stats is not None,
            "cojoined": stat_cojoined,
            "file": os.path.basename(stat_path) if os.path.exists(stat_path) else None,
        },
        "memory": _memory_meta(
            enabled=memory_enabled, backend=mem_backend, period=mem_period,
            events=memory_events,
            data_file=(os.path.basename(data_path)
                       if record_ok and active_memory_plan is not None else None),
            cojoined=memory_cojoined, time_quantum_ms=quantum_ms,
        ),
        "wait": _wait_meta(
            enabled=wait_path is not None,
            # None once the pass has produced its artifact, whatever it found
            reason=None if wait_path is not None else wait_reason,
            detail=wait_detail,
        ),
        "perf_data": raw_meta,
        "freq_t0": getattr(freq_sampler, "t0", None),
        "record_launch_t0": record_launch_t0,
        "record_exit_t0": record_exit_t0,
        "rss_t0": getattr(rss_sampler, "t0", None),
        "rss_peak": max((rss for _, rss in rss_timeline), default=None) if rss_timeline else None,
        "gpu_t0": getattr(gpu_sampler, "t0", None),
        "gpu_backend": getattr(gpu_sampler, "backend", None),
        "gpu_device": getattr(gpu_sampler, "device", None),
        "gpu_mem_peak": max((s[2] for s in gpu_timeline if len(s) > 2 and s[2] is not None), default=None) if gpu_timeline else None,
        "gpu_gtt_peak": max((s[5] for s in gpu_timeline if len(s) > 5 and s[5] is not None), default=None) if gpu_timeline else None,
        "gpu_util_peak": max((s[1] for s in gpu_timeline if len(s) > 1 and s[1] is not None), default=None) if gpu_timeline else None,
        "cpu_sensor_t0": getattr(cpu_sensor_sampler, "t0", None),
        "cpu_temp_source": getattr(cpu_sensor_sampler, "temp_source", None),
        "cpu_power_source": getattr(cpu_sensor_sampler, "power_source", None),
        "startup_grace": startup_grace if pid is None else None,
        "perf_version": perf_version(),
        "elapsed_wall": elapsed,
    }
    _write_meta(outdir, meta)
    return ProfileData(
        outdir=outdir,
        meta=meta,
        stat=stat_data,
        elapsed=elapsed,
        script_path=script_path,
        mem_report_path=mem_report_path,
        wait_path=wait_path,
        warnings=warnings,
        freq_timeline=freq_timeline,
        rss_timeline=rss_timeline,
        thread_stats=thread_stats,
        gpu_timeline=gpu_timeline,
        cpu_sensor_timeline=cpu_sensor_timeline,
    )


def collect(
    target_cmd: list[str] | None,
    pid: int | None,
    outdir: str,
    freq: int = 199,
    interval_ms: int | None = None,
    duration: float | None = None,
    use_stat: bool = True,
    use_record: bool = True,
    use_memory: bool = True,
    mem_period: int = 100003,
    mem_time_quantum: int | None = None,
    use_wait: bool = True,
    use_freq: bool = True,
    use_rss: bool = True,
    callgraph_mode: str = DEFAULT_CALLGRAPH,
    inline: bool = True,
    quiet_stdout: bool = False,
    startup_grace: float = DEFAULT_STARTUP_GRACE,
    keep_perf_data: bool = False,
    use_gpu: bool = True,
) -> ProfileData:
    """Profile either a new process (`target_cmd`) or an existing one (`pid`)."""
    if sys.platform == "darwin":
        from .backends.macos import collect_macos

        return collect_macos(
            target_cmd=target_cmd,
            pid=pid,
            outdir=outdir,
            duration=duration,
            use_rss=use_rss,
            quiet_stdout=quiet_stdout,
            startup_grace=startup_grace,
        )

    os.makedirs(outdir, exist_ok=True)
    warnings: list[str] = []

    ev_list, metric_list, precise_ev = _probe_capabilities()
    if not metric_list:
        warnings.append("No named metrics supported; deriving metrics from base counters.")

    requested_memory_plan = _memory_plan(mem_period) if use_memory else None
    memory_plan = requested_memory_plan
    fallback_memory_plan: _MemoryPlan | None = None
    memory_cojoined = False
    if use_memory and requested_memory_plan is None:
        warnings.append("Memory analysis unavailable (needs AMD IBS or Intel PEBS); skipped.")
    if use_stat and use_record:
        return _collect_combined(
            target_cmd=target_cmd,
            pid=pid,
            outdir=outdir,
            freq=freq,
            interval_ms=interval_ms,
            duration=duration,
            use_memory=use_memory,
            mem_period=mem_period,
            mem_time_quantum=mem_time_quantum,
            use_wait=use_wait,
            use_freq=use_freq,
            use_rss=use_rss,
            callgraph_mode=callgraph_mode,
            inline=inline,
            quiet_stdout=quiet_stdout,
            ev_list=ev_list,
            metric_list=metric_list,
            precise_ev=precise_ev,
            memory_plan=memory_plan,
            warnings=warnings,
            startup_grace=startup_grace,
            keep_perf_data=keep_perf_data,
            use_gpu=use_gpu,
        )

    # ---- freq sampler (background thread) -----------------------------------
    freq_sampler: _FreqSampler | None = None
    if use_freq:
        try:
            freq_sampler = _FreqSampler(interval_ms=500)
            freq_sampler.start()
        except Exception:
            freq_sampler = None
    gpu_sampler: _GpuSampler | None = None
    if use_gpu:
        try:
            gpu_sampler = _GpuSampler(interval=0.2)
            if not gpu_sampler.start():
                gpu_sampler = None
        except Exception:
            gpu_sampler = None
    try:
        cpu_sensor_sampler = _CpuSensorSampler(interval=0.2)
        if not cpu_sensor_sampler.start():
            cpu_sensor_sampler = None
    except Exception:
        cpu_sensor_sampler = None

    # ---- pass 1: perf stat --------------------------------------------------
    stat_data = StatData()
    elapsed: float | None = None
    stat_csv = os.path.abspath(os.path.join(outdir, "stat.csv"))
    if use_stat:
        args = ["stat", "-x,", "-o", stat_csv,
                "-e", ",".join(ev_list) if ev_list else "task-clock"]
        if metric_list:
            args += ["-M", ",".join(metric_list)]
        if interval_ms:
            args += ["-I", str(interval_ms)]
        if pid is not None:
            args += ["-p", str(pid)]
            placeholder = ["sleep", f"{duration}"] if duration else ["sleep", "5"]
            float(placeholder[1])
        else:
            placeholder = list(target_cmd or [])

        t0 = time.monotonic()
        r = run_perf(args + ["--", *placeholder])
        elapsed = time.monotonic() - t0
        if not r.ok:
            (r.stderr or "").strip()
            if interval_ms:
                # retry once without intervals
                args2 = [a for i, a in enumerate(args) if not (a == "-I" or (i and args[i - 1] == "-I"))]
                t0 = time.monotonic()
                r = run_perf(args2 + ["--", *placeholder])
                elapsed = time.monotonic() - t0
                if r.ok:
                    warnings.append("Interval collection unavailable; timeline falls back to samples.")
                    interval_ms = None
        if not r.ok:
            raise PerfError(
                "perf stat failed:\n" + (r.stderr or "").strip()[:2000]
                + ("\n" + doctor.PERF_ACCESS_HINTS if "paranoid" in (r.stderr or "") or "Access" in (r.stderr or "") else "")
            )
        if target_cmd and r.stdout:
            # forward target's own output; keep stdout clean in cycle mode
            (sys.stderr if quiet_stdout else sys.stdout).write(r.stdout)
        known = set(ev_list) | set(metric_list)
        try:
            with open(stat_csv, encoding="utf-8", errors="replace") as f:
                stat_data.merge(parse_stat_csv(f.read(), known))
        except OSError:
            warnings.append("perf produced no stat output.")

    # ---- pass 2: perf record -------------------------------------------------
    script_path = None
    freq_timeline: list[tuple[float, dict[int, int]]] = []
    rss_timeline: list | None = None
    # this path launches the target through `perf record`, so only an attach
    # names a pid whose memory can be read; a `run` here gets no memory curve
    rss_sampler: _RssSampler | None = None
    if use_rss and pid is not None:
        try:
            rss_sampler = _RssSampler(int(pid), interval=0.01)
        except Exception:
            rss_sampler = None
    mem_report_path = None
    memory_enabled = False
    mem_backend = requested_memory_plan.backend if requested_memory_plan else None
    memory_events = requested_memory_plan.events if requested_memory_plan else []
    memory_data_path = None
    # how long the run took decides the memory slice width; this path measured
    # it on the stat pass above, and an attach knows the window it asked for
    quantum_ms = mem_time_quantum if mem_time_quantum else mem_time_quantum_ms(
        elapsed or (duration or None))
    record_launch_t0 = None
    record_exit_t0 = None
    # the raw recordings this path creates, retired in one go once every dump
    # has read them (perf.data here, the wait pass and a standalone memory
    # recording below) - see _retire_raw
    raw_names: list[str] = []
    if use_record:
        data_path = os.path.join(outdir, "perf.data")
        raw_names.append(os.path.basename(data_path))
        if memory_plan:
            args = ["record", "-q", "-d", "-W", "-o", data_path]
            args += _callgraph_args(callgraph_mode)
            args += ["-e", _frequency_event(precise_ev, freq)]
            for event in memory_plan.events:
                args += ["-e", event]
        else:
            args = _cpu_record_args(data_path, precise_ev, freq, callgraph_mode)
        if pid is not None:
            args += ["-p", str(pid)]
            placeholder = ["sleep", f"{duration}" if duration else "5"]
        else:
            placeholder = list(target_cmd or [])
        if freq_sampler is not None:
            freq_sampler.stop()
        freq_sampler = _FreqSampler(interval=0.01)
        freq_sampler.start()
        if rss_sampler is not None:
            rss_sampler.start()
        record_launch_t0 = _sample_clock()
        r = run_perf(args + ["--", *placeholder], timeout=(duration or 0) + 3600)
        freq_timeline = freq_sampler.stop()
        rss_timeline = rss_sampler.stop() if rss_sampler is not None else None
        if not r.ok and memory_plan and callgraph_mode == "dwarf":
            warnings.append("DWARF call graphs failed; retrying with frame pointers.")
            args = _frame_pointer_args(args)
            r = run_perf(args + ["--", *placeholder], timeout=(duration or 0) + 3600)
        if not r.ok and memory_plan:
            warnings.append(
                f"Co-joined {mem_backend.upper()} memory sampling failed; retrying CPU-only."
            )
            fallback_memory_plan = memory_plan
            memory_plan = None
            args = _cpu_record_args(data_path, precise_ev, freq, callgraph_mode)
            r = run_perf(args + ["--", *placeholder], timeout=(duration or 0) + 3600)
        if not r.ok and callgraph_mode == "dwarf":
            warnings.append("DWARF call graphs failed; retrying with frame pointers.")
            args = _frame_pointer_args(args)
            r = run_perf(args + ["--", *placeholder], timeout=(duration or 0) + 3600)
        if not r.ok:
            raise PerfError("perf record failed:\n" + (r.stderr or "").strip()[:2000])
        record_exit_t0 = _sample_clock()

        # default format: explicit -F field lists suppress callchain frames
        sr = run_perf(["script", "-i", data_path],
                      timeout=600,
                      stdout_file=os.path.join(outdir, "script.txt"))
        if sr.ok:
            script_path = os.path.join(outdir, "script.txt")
            # No wait carve-out on this path to share a pass with, so the dump
            # is compacted on its own.
            _compact_script_file(script_path)
        else:
            script_error = (sr.stderr or "").strip().splitlines()
            warnings.append("Could not dump samples via perf script: "
                            + (script_error[-1][:200] if script_error else "unknown"))

        if memory_plan:
            memory_data_path = data_path
            mem_report_path = _memory_report(
                data_path, outdir, memory_events, mem_backend or "memory", warnings,
                time_quantum_ms=quantum_ms)
            memory_enabled = mem_report_path is not None
            memory_cojoined = memory_enabled
            if mem_report_path is not None:
                _compact_mem_report(mem_report_path)

    # ---- pass 3: wait/off-CPU via scheduler tracepoints ----------------------
    from .wait import TRACEPOINT_EVENTS
    wait_path = None
    wait_enabled = False
    wait_reason = "disabled" if not use_wait else None
    wait_detail: str | None = None
    if use_wait:
        w_ok = probe_wait()
        if w_ok:
            wait_data_path = os.path.join(outdir, "perf_wait.data")
            raw_names.append(os.path.basename(wait_data_path))
            args = ["record", "-q", "-o", wait_data_path,
                    "-e", ",".join(TRACEPOINT_EVENTS)]
            if pid is not None:
                args += ["-p", str(pid)]
                placeholder = ["sleep", f"{duration}" if duration else "5"]
            else:
                placeholder = list(target_cmd or [])
            r = run_perf(args + ["--", *placeholder],
                         timeout=(duration or 0) + 3600)
            if r.ok:
                wr = run_perf(["script", "-i", os.path.join(outdir, "perf_wait.data")],
                              timeout=900,
                              stdout_file=os.path.join(outdir, "wait.txt"))
                if wr.ok and os.path.getsize(os.path.join(outdir, "wait.txt")) > 0:
                    wait_path = os.path.join(outdir, "wait.txt")
                    wait_enabled = True
                else:
                    wait_reason = "empty"
                    warnings.append("Wait events recorded but script dump failed.")
            else:
                # the recording itself never happened, so there is no dump to be
                # empty: left unset, which keeps the generic wording rather than
                # claiming the tracepoints were collected and came back bare
                wait_error = (r.stderr or "").strip().splitlines()
                warnings.append("Wait pass failed: "
                                + (wait_error[-1][:160] if wait_error else "wait pass failed"))
        else:
            wait_reason = "unavailable"
            wait_detail = wait_denial_reason()
            warnings.append("Wait analysis skipped: " + wait_detail)

    memory_pass_plan = fallback_memory_plan or (requested_memory_plan if not use_record else None)
    if use_memory and memory_pass_plan:
        memory_data_path = os.path.join(outdir, memory_pass_plan.data_file)
        # the co-joined case aliases memory_data_path onto data_path above, so
        # dedupe rather than let _retire_raw count the same file twice
        if os.path.basename(memory_data_path) not in raw_names:
            raw_names.append(os.path.basename(memory_data_path))
        if memory_pass_plan.backend == "ibs":
            args = ["record", "-q", "-d", "-W", "-o", memory_data_path,
                    "-e", "ibs_op//p", "-c", str(mem_period)]
        else:
            # `perf mem record` is `perf record -W -d` plus perf's own
            # mem-loads/mem-stores selection.  Naming the discovered events
            # explicitly keeps the recorded event names identical to
            # memory_events, which is what the report parser filters on, and
            # is the only way to cover every PMU on hybrid Intel parts.
            args = ["record", "-q", "-d", "-W", "-o", memory_data_path]
            for event in memory_pass_plan.events:
                args += ["-e", event]
        args += _callgraph_args(callgraph_mode)
        if pid is not None:
            args += ["-p", str(pid)]
            placeholder = ["sleep", f"{duration}" if duration else "5"]
        else:
            placeholder = list(target_cmd or [])
        r = run_perf(args + ["--", *placeholder], timeout=(duration or 0) + 3600)
        if r.ok:
            mem_report_path = _memory_report(
                memory_data_path, outdir, memory_events, mem_backend or "memory",
                warnings, inline=inline, time_quantum_ms=quantum_ms)
            memory_enabled = mem_report_path is not None
        else:
            memory_error = (r.stderr or "").strip().splitlines()
            warnings.append(f"{mem_backend.upper()} memory pass failed: "
                            + (memory_error[-1][:160] if memory_error else "memory pass failed"))

    # last read of every raw recording above has happened by now: perf.data at the
    # `perf mem report`, perf_wait.data at its own `perf script`, the standalone
    # memory recording at its report
    raw_meta = _retire_raw(outdir, raw_names, keep_perf_data)

    # ---- stop freq/gpu sampler and save ---------------------------------
    freq_timeline: list | None = None
    if freq_sampler is not None:
        freq_sampler.stop()
        freq_timeline = freq_sampler.samples
        if freq_timeline:
            freq_path = os.path.join(outdir, "freq.json")
            with open(freq_path, "w", encoding="utf-8") as f:
                json.dump(freq_timeline, f)
    gpu_timeline: list | None = None
    if gpu_sampler is not None:
        gpu_timeline = gpu_sampler.stop()
        if gpu_timeline:
            gpu_path = os.path.join(outdir, "gpu.json")
            with open(gpu_path, "w", encoding="utf-8") as f:
                json.dump(gpu_timeline, f)
    cpu_sensor_timeline: list | None = None
    if cpu_sensor_sampler is not None:
        cpu_sensor_timeline = cpu_sensor_sampler.stop()
        if cpu_sensor_timeline:
            p = os.path.join(outdir, "cpu_sensors.json")
            with open(p, "w", encoding="utf-8") as f:
                json.dump(cpu_sensor_timeline, f)
    if rss_timeline:
        rss_path = os.path.join(outdir, "rss.json")
        with open(rss_path, "w", encoding="utf-8") as f:
            json.dump(rss_timeline, f)

    meta = {
        "version": 1,
        "mode": "attach" if pid is not None else "run",
        "target": {"cmd": target_cmd, "pid": pid, "duration": duration},
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "host": socket.gethostname(),
        "cpu_vendor": doctor.cpu_vendor(),
        "kernel": platform.release(),
        "ncpus": _ncpus(),
        "freq": freq,
        "interval_ms": interval_ms,
        "events": ev_list,
        "metrics": metric_list,
        "precise_event": precise_ev,
        "callgraph": callgraph_mode,
        "inline": inline,
        "thread_stats": {
            "enabled": False,
            "cojoined": False,
            "file": None,
        },
        "memory": _memory_meta(
            enabled=memory_enabled, backend=mem_backend, period=mem_period,
            events=memory_events,
            data_file=os.path.basename(memory_data_path) if memory_data_path else None,
            cojoined=memory_cojoined, time_quantum_ms=quantum_ms,
        ),
        "wait": _wait_meta(
            enabled=wait_enabled,
            reason=None if wait_enabled else wait_reason,
            detail=wait_detail,
        ),
        "perf_data": raw_meta,
        "freq_t0": getattr(freq_sampler, "t0", None),
        "record_launch_t0": record_launch_t0,
        "record_exit_t0": record_exit_t0,
        "rss_t0": getattr(rss_sampler, "t0", None),
        "rss_peak": max((rss for _, rss in rss_timeline), default=None) if rss_timeline else None,
        "gpu_t0": getattr(gpu_sampler, "t0", None),
        "gpu_backend": getattr(gpu_sampler, "backend", None),
        "gpu_device": getattr(gpu_sampler, "device", None),
        "gpu_mem_peak": max((s[2] for s in gpu_timeline if len(s) > 2 and s[2] is not None), default=None) if gpu_timeline else None,
        "gpu_gtt_peak": max((s[5] for s in gpu_timeline if len(s) > 5 and s[5] is not None), default=None) if gpu_timeline else None,
        "gpu_util_peak": max((s[1] for s in gpu_timeline if len(s) > 1 and s[1] is not None), default=None) if gpu_timeline else None,
        "cpu_sensor_t0": getattr(cpu_sensor_sampler, "t0", None),
        "cpu_temp_source": getattr(cpu_sensor_sampler, "temp_source", None),
        "cpu_power_source": getattr(cpu_sensor_sampler, "power_source", None),
        "perf_version": perf_version(),
        "elapsed_wall": elapsed,
    }
    _write_meta(outdir, meta)

    return ProfileData(
        outdir=outdir,
        meta=meta,
        stat=stat_data,
        elapsed=elapsed,
        script_path=script_path,
        mem_report_path=mem_report_path,
        wait_path=wait_path,
        warnings=warnings,
        freq_timeline=freq_timeline,
        rss_timeline=rss_timeline,
        gpu_timeline=gpu_timeline,
        cpu_sensor_timeline=cpu_sensor_timeline,
    )


def load_profile(
    outdir: str, include_threads: bool = False,
) -> tuple:
    """Reload previously collected artifacts (for `report`)."""
    with open(os.path.join(outdir, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    known = set(meta.get("events", [])) | set(meta.get("metrics", []))
    stat = StatData()
    thread_stats: ThreadStatMap | None = None
    stat_threads_csv = os.path.join(outdir, "stat_threads.csv")
    if os.path.exists(stat_threads_csv):
        with open(stat_threads_csv, encoding="utf-8", errors="replace") as f:
            parsed_threads = parse_per_thread_stat_csv(f.read(), known)
        if parsed_threads:
            thread_stats = parsed_threads
            stat = _aggregate_thread_stats(parsed_threads)
    if thread_stats is None:
        stat_csv = os.path.join(outdir, "stat.csv")
        if os.path.exists(stat_csv):
            with open(stat_csv, encoding="utf-8", errors="replace") as f:
                stat.merge(parse_stat_csv(f.read(), known))
    script_path = os.path.join(outdir, "script.txt")
    if not os.path.exists(script_path):
        script_path = None
    mem_report_path = os.path.join(outdir, "mem_report.txt")
    if not os.path.exists(mem_report_path):
        mem_report_path = None
    wait_path = os.path.join(outdir, "wait.txt")
    if not os.path.exists(wait_path):
        wait_path = None
    freq_path = os.path.join(outdir, "freq.json")
    freq_timeline: list | None = None
    if os.path.exists(freq_path):
        with open(freq_path, encoding="utf-8") as f:
            freq_timeline = json.load(f)
    rss_path = os.path.join(outdir, "rss.json")
    rss_timeline: list | None = None
    if os.path.exists(rss_path):
        with open(rss_path, encoding="utf-8") as f:
            rss_timeline = json.load(f)
    gpu_path = os.path.join(outdir, "gpu.json")
    gpu_timeline: list | None = None
    if os.path.exists(gpu_path):
        with open(gpu_path, encoding="utf-8") as f:
            gpu_timeline = json.load(f)
    cpu_sensors_path = os.path.join(outdir, "cpu_sensors.json")
    cpu_sensor_timeline: list | None = None
    if os.path.exists(cpu_sensors_path):
        with open(cpu_sensors_path, encoding="utf-8") as f:
            cpu_sensor_timeline = json.load(f)
    # fixed shape: thread_stats keeps index 6, memory timeline follows it, then GPU,
    # then CPU sensors. `vperf report` reads the same slots whether or not threads
    # were parsed.
    return (meta, stat, script_path, mem_report_path, wait_path, freq_timeline,
            thread_stats if include_threads else None, rss_timeline, gpu_timeline,
            cpu_sensor_timeline)
