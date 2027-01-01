"""vperf command-line interface."""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import sys
import time
from dataclasses import asdict

from . import __version__
from .collector import DEFAULT_CALLGRAPH, DEFAULT_STARTUP_GRACE, collect, load_profile
from .doctor import PERF_ACCESS_HINTS, probe_attach, probe_stat, run_doctor
from .metrics import MetricsReport, compute_metrics, compute_thread_metrics
from .parsers import StatData, parse_perf_script
from .perf import perf_available
from .report_html import build_html
from .report_terminal import render_terminal
from .stacks import StackProfile, build_profile, cap_stacks, scale_hotspot_times
from .timeline import utilization_from_samples


def _default_outdir(mode: str) -> str:
    ts = time.strftime("%Y%m%d_%H%M%S")
    return os.path.join(".vperf", f"{mode}_{ts}")


def _ensure_access() -> None:
    if sys.platform == "darwin":
        from .backends.macos import macos_available

        if not macos_available():
            print("ERROR: the `sample` command is required for macOS profiling.",
                  file=sys.stderr)
            print("Install Xcode Command Line Tools: xcode-select --install",
                  file=sys.stderr)
            raise SystemExit(2)
        return
    ok, err = probe_stat(["-e", "task-clock"])
    if not ok:
        print("ERROR: cannot access PMU counters.", file=sys.stderr)
        print(PERF_ACCESS_HINTS, file=sys.stderr)
        if err:
            print(f"\nperf said: {err}", file=sys.stderr)
        raise SystemExit(2)


def _analyze(stat_data: StatData, elapsed: float | None, script_path: str | None,
             ncpus: int, interval_ms: int | None,
             memory_events: set[str] | None = None,
             vendor: str | None = None) -> tuple[list, StackProfile, MetricsReport]:
    samples = []
    if script_path:
        # stream the dump and let the parser drop the memory samples: they are
        # reported from the separate `perf mem report` pass, and on AMD each
        # one carries a full call chain that would otherwise be parsed for
        # nothing.  See parsers.parse_perf_script.
        with open(script_path, encoding="utf-8", errors="replace") as f:
            samples = parse_perf_script(f, skip_events=memory_events)
    samples = [s for s in samples if not s.event.startswith("sched:")]
    # Keep only the leaf end of every stack: see stacks.cap_stacks.  This also
    # bounds the sample payload that build_html embeds in the report.
    cap_stacks(samples)

    # the HTML report folds the samples again per time selection, so it needs
    # each sample's user-space chain as well as its aggregate
    prof = build_profile(samples, keep_sample_chains=True)
    cpu_ms = stat_data.summary.get("task-clock")
    scale_hotspot_times(prof, cpu_ms / 1000.0 if cpu_ms else None)

    m = compute_metrics(stat_data, elapsed, ncpus, interval_ms, vendor=vendor)

    # timeline: prefer exact task-clock intervals; else derive from samples
    if not m.timeline and samples and prof.total_cycles:
        m.timeline = utilization_from_samples(
            samples, prof.total_cycles,
            cpu_ms / 1000.0 if cpu_ms else None,
        )
    return samples, prof, m


def _thread_metrics_payload(thread_stats, meta: dict, elapsed: float | None) -> dict:
    payload = {}
    vendor = meta.get("cpu_vendor")
    for tid, thread in (thread_stats or {}).items():
        report = compute_thread_metrics(
            thread, elapsed, 1, meta.get("interval_ms"), vendor=vendor,
        )
        payload[str(tid)] = {
            "tid": tid,
            "comm": thread.comm,
            "metrics": asdict(report),
        }
    return payload


def _finish(outdir: str, meta: dict, warnings: list[str], stat_data: StatData,
            elapsed: float | None, script_path: str | None,
            mem_report_path: str | None = None,
            wait_path: str | None = None,
            freq_timeline: list | None = None,
            thread_stats=None,
            rss_timeline: list | None = None,
            gpu_timeline: list | None = None,
            cpu_sensor_timeline: list | None = None) -> None:
    memory_events = set(meta.get("memory", {}).get("events", []))
    samples, prof, m = _analyze(
        stat_data, elapsed, script_path,
        meta.get("ncpus", 1), meta.get("interval_ms"), memory_events,
        meta.get("cpu_vendor"),
    )
    mem = _load_mem_profile(mem_report_path, memory_events)
    wp = _load_wait_profile(wait_path)

    print(render_terminal(meta, m, prof, mem, wp))
    if warnings:
        print("Warnings:")
        for w in warnings:
            print(f" * {w}")
        print()

    report_path = os.path.join(outdir, "report.html")
    meta["_outdir"] = os.path.abspath(outdir)
    meta["_thread_metrics"] = _thread_metrics_payload(thread_stats, meta, elapsed)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(build_html(meta, samples, m, prof, mem, wp,
                           freq_timeline=freq_timeline, rss_timeline=rss_timeline,
                           gpu_timeline=gpu_timeline,
                           cpu_sensor_timeline=cpu_sensor_timeline))
    print(f"HTML report: {report_path}")


def _load_wait_profile(wait_path: str | None):
    if not wait_path:
        return None
    from vperf.wait import parse_wait_script
    try:
        with open(wait_path, encoding="utf-8", errors="replace") as f:
            return parse_wait_script(f.read())
    except OSError:
        return None


def _load_mem_profile(mem_report_path: str | None, memory_events: set[str] | None = None):
    if not mem_report_path:
        return None
    from vperf.memory import parse_mem_report
    try:
        with open(mem_report_path, encoding="utf-8", errors="replace") as f:
            return parse_mem_report(
                f.read(), memory_events, "\t", None if memory_events else False)
    except OSError:
        return None


def cmd_run(args: argparse.Namespace) -> int:
    if not args.cmd:
        print("error: a target command is required (use -- <command ...>)", file=sys.stderr)
        return 2
    _ensure_access()
    outdir = args.outdir or _default_outdir("run")
    pd = collect(
        target_cmd=args.cmd,
        pid=None,
        outdir=outdir,
        freq=args.freq,
        interval_ms=args.interval,
        use_stat=not args.no_stat,
        use_record=True,
        callgraph_mode=args.callgraph,
        use_memory=True,
        mem_period=args.mem_period,
        mem_time_quantum=args.mem_time_quantum,
        use_wait=not args.no_wait,
        use_rss=not args.no_rss,
        use_gpu=not getattr(args, 'no_gpu', False),
        inline=not args.no_inline,
        startup_grace=args.startup_grace,
        keep_perf_data=args.keep_perf_data,
    )
    _finish(outdir, pd.meta, pd.warnings, pd.stat, pd.elapsed, pd.script_path,
            pd.mem_report_path, pd.wait_path, pd.freq_timeline, pd.thread_stats,
            pd.rss_timeline, getattr(pd, 'gpu_timeline', None),
            getattr(pd, 'cpu_sensor_timeline', None))
    exit_code = pd.meta.get("target", {}).get("exit_code")
    return exit_code if isinstance(exit_code, int) and exit_code >= 0 else (
        128 + abs(exit_code) if isinstance(exit_code, int) else 0
    )


def cmd_attach(args: argparse.Namespace) -> int:
    # An attached profile is meant to be ended from outside: a driver that runs
    # the workload it is watching sends SIGINT the moment that work is over (the
    # ClickBench driver does, per query).  Ask for the signal explicitly, because
    # it does not arrive by default in that setup - bash hands a background job
    # of a non-interactive script an *ignored* SIGINT (POSIX asks for it), a
    # shell `trap` in the child cannot undo it, and CPython leaves an inherited
    # SIG_IGN alone instead of installing its KeyboardInterrupt handler. Without
    # this the signal is dropped on the floor and the profile runs to --duration.
    try:
        signal.signal(signal.SIGINT, signal.default_int_handler)
    except (OSError, ValueError):
        pass
    try:
        os.kill(args.pid, 0)
    except ProcessLookupError:
        print(f"error: PID {args.pid}: no such process", file=sys.stderr)
        return 2
    except PermissionError:
        # The process exists; it is just not ours to signal, because it belongs
        # to another user - a systemd clickhouse-server being the case that
        # matters here. Whether we may *profile* it is a perf question (attach
        # needs CAP_PERFMON, which perf can hold through file capabilities), not
        # a signal question, and refusing here made every such process
        # unprofileable. The collector warns separately when it cannot freeze it.
        pass
    except OSError as e:
        print(f"error: PID {args.pid}: {e}", file=sys.stderr)
        return 2
    if sys.platform != "darwin":
        a_ok, a_err = probe_attach()
        if not a_ok:
            print("ERROR: this system does not allow attaching to existing processes.",
                  file=sys.stderr)
            print(f"({a_err})", file=sys.stderr)
            return 2
    _ensure_access()
    outdir = args.outdir or _default_outdir("attach")
    try:
        pd = _collect_attach(args, outdir)
    except KeyboardInterrupt:
        # An interrupt that lands before the collectors are up has nothing to
        # report - the PMU capability probes alone take about a second, and a
        # short query's SIGINT can arrive inside them. The caller that sent the
        # signal gets a line it can read rather than a traceback; an interrupt
        # once the collectors run is handled inside collect() and does produce a
        # report.
        print("vperf: interrupted before collection started; nothing to report",
              file=sys.stderr)
        return 130
    _finish(outdir, pd.meta, pd.warnings, pd.stat, pd.elapsed or args.duration,
            pd.script_path, pd.mem_report_path, pd.wait_path, pd.freq_timeline,
            pd.thread_stats, pd.rss_timeline, getattr(pd, 'gpu_timeline', None),
            getattr(pd, 'cpu_sensor_timeline', None))
    return 0


def _collect_attach(args: argparse.Namespace, outdir: str):
    """Attach-mode collection, kept apart so cmd_attach can catch the interrupt
    that arrives before anything has been collected."""
    return collect(
        target_cmd=None,
        pid=args.pid,
        outdir=outdir,
        freq=args.freq,
        interval_ms=args.interval,
        duration=args.duration,
        use_stat=not args.no_stat,
        use_record=True,
        callgraph_mode=args.callgraph,
        use_memory=True,
        mem_period=args.mem_period,
        mem_time_quantum=args.mem_time_quantum,
        use_wait=not args.no_wait,
        use_rss=not args.no_rss,
        use_gpu=not getattr(args, 'no_gpu', False),
        inline=not args.no_inline,
        startup_grace=args.startup_grace,
        keep_perf_data=args.keep_perf_data,
    )


def cmd_report(args: argparse.Namespace) -> int:
    loaded = load_profile(args.dir, include_threads=True)
    meta, stat_data = loaded[0], loaded[1]
    script_path = loaded[2] if len(loaded) > 2 else None
    mem_report_path = loaded[3] if len(loaded) > 3 else None
    wait_path = loaded[4] if len(loaded) > 4 else None
    freq_timeline = loaded[5] if len(loaded) > 5 else None
    thread_stats = loaded[6] if len(loaded) > 6 else None
    rss_timeline = loaded[7] if len(loaded) > 7 else None
    gpu_timeline = loaded[8] if len(loaded) > 8 else None
    cpu_sensor_timeline = loaded[9] if len(loaded) > 9 else None
    memory_events = set(meta.get("memory", {}).get("events", []))
    samples, prof, m = _analyze(
        stat_data, meta.get("elapsed_wall"), script_path,
        meta.get("ncpus", 1), meta.get("interval_ms"), memory_events,
        meta.get("cpu_vendor"),
    )
    mem = _load_mem_profile(mem_report_path, memory_events)
    wp = _load_wait_profile(wait_path)
    meta["_outdir"] = os.path.abspath(args.dir)
    meta["_thread_metrics"] = _thread_metrics_payload(
        thread_stats, meta, meta.get("elapsed_wall"),
    )
    print(render_terminal(meta, m, prof, mem, wp))
    report_path = os.path.join(args.dir, "report.html")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(build_html(meta, samples, m, prof, mem, wp,
                           freq_timeline=freq_timeline, rss_timeline=rss_timeline,
                           gpu_timeline=gpu_timeline,
                           cpu_sensor_timeline=cpu_sensor_timeline))
    print(f"HTML report: {report_path}")
    return 0


def cmd_cycle(args: argparse.Namespace) -> int:
    if sys.platform == "darwin":
        print("ERROR: `vperf cycle` needs hardware counters, which macOS does "
              "not expose; it is Linux-only.", file=sys.stderr)
        return 2
    import tempfile
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from vperf.cycle import (DEFAULT_METRICS, physical_core_cpus,
                             render_summary, render_tsv)
    from vperf.metrics import compute_metrics

    _ensure_access()
    metrics = ([m.strip() for m in args.metrics.split(",")]
               if args.metrics else list(DEFAULT_METRICS))

    ncpus = os.cpu_count() or 1
    jobs = args.jobs if args.jobs else max(1, ncpus // 2)

    # pin each run to its own physical core when possible: excludes SMT
    # sibling contention from the measurements
    pin_cpus: list[int] | None = None
    cores = physical_core_cpus() or []
    if not args.no_pin and shutil.which("taskset") and jobs <= len(cores):
        pin_cpus = cores

    base = tempfile.mkdtemp(prefix="vperf-cycle-")
    total_runs = args.runs + (args.warmup or 0)
    results: dict[int, tuple[object, int | None]] = {}

    def run_one(idx: int, is_warmup: bool):
        cpu = None
        cmd_args = list(args.cmd)
        if pin_cpus:
            cpu = pin_cpus[(idx - 1) % len(pin_cpus)]
            if shutil.which("taskset"):
                cmd_args = ["taskset", "-c", str(cpu), *cmd_args]
        outdir = os.path.join(base, f"run_{idx}")
        t0 = time.monotonic()
        pd = collect(target_cmd=cmd_args, pid=None, outdir=outdir,
                     use_stat=True, use_record=False,
                     use_memory=False, use_wait=False, quiet_stdout=True)
        m = compute_metrics(pd.stat, pd.elapsed,
                            pd.meta.get("ncpus", 1), pd.meta.get("interval_ms"),
                            vendor=pd.meta.get("cpu_vendor"))
        ipc_s = f"{m.ipc:.3f}" if m.ipc is not None else "na"
        tag = (f"[warmup {idx}/{args.warmup}]" if is_warmup
               else f"[{idx - (args.warmup or 0)}/{args.runs}]")
        print(f"{tag} ipc={ipc_s} elapsed={pd.elapsed:.3f}s "
              f"({time.monotonic()-t0:.2f}s wall"
              + (f", cpu={cpu}" if cpu is not None else "") + ")",
              file=sys.stderr, flush=True)
        return idx, is_warmup, m, cpu

    try:
        with ThreadPoolExecutor(max_workers=jobs) as ex:
            futs = {}
            for i in range(1, total_runs + 1):
                futs[ex.submit(run_one, i, i <= (args.warmup or 0))] = i
                if args.sleep > 0:
                    time.sleep(args.sleep)
            for fut in as_completed(futs):
                idx, is_warmup, m, cpu = fut.result()
                if not is_warmup:
                    results[idx] = (m, cpu)
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        raise SystemExit(130)

    shutil.rmtree(base, ignore_errors=True)   # per-run artifacts not needed

    ordered_idx = sorted(results)
    reports = [results[i][0] for i in ordered_idx]
    cpus = [results[i][1] for i in ordered_idx]

    tsv = render_tsv(reports, metrics, {"cpu": cpus})
    if args.tsv:
        with open(args.tsv, "w", encoding="utf-8") as f:
            f.write(tsv)
        print(f"TSV written: {args.tsv}", file=sys.stderr)
    else:
        sys.stdout.write(tsv)
    print(render_summary(reports, metrics), file=sys.stderr)


def cmd_diff(args: argparse.Namespace) -> int:
    from vperf.diff import _analyze_dir, render_diff

    base_m, base_p, base_meta = _analyze_dir(args.base)
    comp_m, comp_p, comp_meta = _analyze_dir(args.compared)
    print(render_diff(base_m, base_p, comp_m, comp_p, base_meta, comp_meta))
    return 0


def cmd_doctor(_args: argparse.Namespace) -> int:
    if sys.platform == "darwin":
        from .backends.macos import macos_doctor

        rep = macos_doctor()
        print(rep.render())
        return 0 if rep.ok else 2
    if not perf_available():
        print("FAIL: perf not found in PATH")
        return 2
    rep = run_doctor()
    print(rep.render())
    return 0 if rep.ok else 2


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="vperf",
        description="VTune-style CPU profiling on top of Linux perf.",
    )
    p.add_argument("--version", action="version", version=f"vperf {__version__}")
    sub = p.add_subparsers(dest="which", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("-o", "--outdir", help="profile output directory (default .vperf/<mode>_<ts>)")
        sp.add_argument("-f", "--freq", type=int, default=199, help="sampling frequency (default 199 Hz)")
        sp.add_argument("-I", "--interval", type=int, default=None,
                        help="stat interval in ms for a task-clock timeline "
                             "(default off: timeline is derived from samples)")
        sp.add_argument("--no-stat", action="store_true", help="skip the counting pass")
        sp.add_argument("--callgraph", choices=["dwarf", "fp", "none"], default=DEFAULT_CALLGRAPH,
                        help="call graph unwinding method (default: fp; dwarf for higher-quality stacks)")
        sp.add_argument("--no-wait", action="store_true",
                        help="skip the wait/off-CPU pass (scheduler tracepoints)")
        sp.add_argument("--no-rss", action="store_true",
                        help="skip sampling the target's resident memory, so the "
                             "report has no memory-usage curve and no peak RSS")
        sp.add_argument("--no-gpu", action="store_true",
                        help="do not sample GPU utilization/memory/frequency (removes GPU charts from the report; "
                             "auto-detects AMD sysfs; NVIDIA nvidia-smi can be added later)")
        sp.add_argument("--mem-period", type=int, default=100003,
                        help="AMD IBS sampling period in cycles (default 100003; "
                             "raise it to thin the memory samples when profiling "
                             "long-running targets)")
        sp.add_argument("--mem-time-quantum", type=int, default=None, metavar="MS",
                        help="time slice of the Memory tab in the HTML report, in ms "
                             "(default: ~100 slices over the run, 25ms-1000ms; "
                             "finer means a finer memory timeline and a bigger "
                             "mem_report.txt)")
        sp.add_argument("--no-inline", action="store_true",
                        help="dump stacks without DWARF inline expansion; hotspot "
                             "self time then lands on the enclosing function "
                             "(default: expand inlines)")
        sp.add_argument("--keep-perf-data", action="store_true",
                        help="keep the raw perf recording (perf.data) in the profile "
                             "directory; by default it is removed once every dump has "
                             "been taken from it, because it is ~100 MB per second of "
                             "a wide target. `vperf report` never needs it — pass this "
                             "to re-derive the dumps by hand (`perf script` with the "
                             "DWARF inlines left in, `perf report`, `perf archive`) or "
                             "to feed another tool")
        sp.add_argument("--startup-grace", type=float, default=DEFAULT_STARTUP_GRACE,
                        metavar="SECONDS",
                        help=f"seconds to let the target settle before the counting "
                             f"pass freezes it (default: {DEFAULT_STARTUP_GRACE:g}s). "
                             f"`perf stat --per-thread` reports only the threads "
                             f"alive when it attaches, so a runtime that builds a "
                             f"thread pool during startup needs this window to cover "
                             f"it; raise it for slow startups, lower it (0 attaches "
                             f"at once) to save wall time, at the cost of per-thread "
                             f"counters for late threads. Ignored by `attach`, whose "
                             f"threads are already running")

    prun = sub.add_parser("run", help="profile a new process")
    common(prun)
    prun.add_argument("cmd", nargs=argparse.REMAINDER, metavar="-- CMD", help="target command after --")
    prun.set_defaults(func=cmd_run)

    patt = sub.add_parser("attach", help="attach to an existing PID")
    common(patt)
    patt.add_argument("-p", "--pid", type=int, required=True)
    patt.add_argument("--duration", type=float, default=10.0, help="seconds to profile (default 10)")
    patt.set_defaults(func=cmd_attach)

    prep = sub.add_parser("report", help="regenerate reports from a profile directory")
    prep.add_argument("dir", help="profile directory containing meta.json")
    prep.set_defaults(func=cmd_report)

    pcyc = sub.add_parser("cycle", help="repeat profiling N times; TSV output for ministat")
    pcyc.add_argument("-n", "--runs", type=int, default=30,
                      help="measured runs; 30-100 gives solid ministat stats (default 30)")
    pcyc.add_argument("--warmup", type=int, default=1, help="discarded warmup runs (default 1)")
    pcyc.add_argument("--sleep", type=float, default=0.2, help="seconds between runs (default 0.2)")
    pcyc.add_argument("--tsv", help="write TSV to file instead of stdout")
    pcyc.add_argument("-j", "--jobs", type=int, default=None,
                      help="parallel runs (default: half the logical CPUs "
                           "to exclude hyper-threading effects)")
    pcyc.add_argument("--no-pin", action="store_true",
                      help="do not pin runs to distinct physical cores")
    pcyc.add_argument("--metrics", help="comma-separated metric columns (default: headline set)")
    pcyc.add_argument("cmd", nargs=argparse.REMAINDER, metavar="-- CMD", help="target command after --")
    pcyc.set_defaults(func=cmd_cycle)

    pdif = sub.add_parser("diff", help="compare two profile directories")
    pdif.add_argument("base", help="baseline profile directory")
    pdif.add_argument("compared", help="comparison profile directory")
    pdif.set_defaults(func=cmd_diff)

    pdoc = sub.add_parser("doctor", help="check environment readiness")
    pdoc.set_defaults(func=cmd_doctor)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if hasattr(args, "cmd") and args.cmd and args.cmd[0] == "--":
        args.cmd = args.cmd[1:]
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
