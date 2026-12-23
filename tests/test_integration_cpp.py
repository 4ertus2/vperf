"""Integration tests against the C++ example workloads.

Verifies that vperf detects the expected hardware signatures:

* ``simd``     -- AVX2 packed-double kernel over an L1-resident array:
                  high IPC, near-zero cache/TLB miss counts.
* ``membound`` -- dependent-load pointer chasing over 256 MiB:
                  low IPC, massive L1/L2/LLC misses, heavy dTLB (page)
                  misses, page faults from first-touch page mapping.
* ``matrix``   -- matrix multiply with naive, tiled, strided, serial,
                  transposed, f32 and f32-gemm kernels; contrasting types,
                  layouts and hardware costs.

The AMD Zen data-source events (ls_any_fills_from_sys.*) give true L2/LLC
classification; on CPUs without them those assertions skip gracefully.
"""

import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from vperf.collector import collect
from vperf.doctor import cpu_vendor, probe_ibs, probe_intel_mem, probe_stat
from vperf.memory import event_matches, parse_mem_report
from vperf.metrics import MetricsReport, compute_metrics
from vperf.parsers import parse_perf_script
from vperf.stacks import build_profile

REPO = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(
    not shutil.which("perf") or not probe_stat(["-e", "task-clock"])[0],
    reason="perf access unavailable",
)


# ------------------------------------------------------------- fixtures


@pytest.fixture(scope="module")
def binaries() -> dict[str, Path]:
    if not shutil.which("g++"):
        pytest.skip("g++ not available")
    r = subprocess.run(
        ["make", "-C", str(REPO / "examples")],
        capture_output=True, text=True, timeout=120,
    )
    assert r.returncode == 0, f"build failed:\n{r.stderr}"
    bindir = REPO / "examples" / "bin"
    out = {p.name: p for p in bindir.iterdir() if p.is_file()}
    for required in ("simd_levels_avx", "membound", "matrix"):
        assert required in out, f"{required} missing after build"
    return out


def _profile(binaries: dict[str, Path], args: list[str]) -> MetricsReport:
    """Counting pass only: fast, stable numbers for metric assertions."""
    outdir = tempfile.mkdtemp(prefix="vperf-it-")
    try:
        pd = collect(target_cmd=[str(args[0]), *args[1:]], pid=None,
                     outdir=outdir, use_record=False,
                     use_memory=False, use_wait=False)
        return compute_metrics(pd.stat, pd.elapsed,
                               pd.meta.get("ncpus", 1), pd.meta.get("interval_ms"))
    finally:
        shutil.rmtree(outdir, ignore_errors=True)


@pytest.fixture(scope="module")
def simd_m(binaries) -> MetricsReport:
    return _profile(binaries, [binaries["simd_levels_avx"], "1000000"])


@pytest.fixture(scope="module")
def membound_m(binaries) -> MetricsReport:
    return _profile(binaries, [binaries["membound"], str(256 << 20), "0.6"])


@pytest.fixture(scope="module")
def matrix_m(binaries) -> dict[str, MetricsReport]:
    # Counting only, N=2048: ~3 s naive, ~1.3 s tiled, ~5 s serial (one
    # thread), ~0.9 s transposed, ~0.6 s f32, ~0.4 s f32-gemm. Slow is
    # omitted: it takes ~100 s.
    return {kernel: _profile(binaries, [binaries["matrix"], "2048", "4", kernel])
            for kernel in ("naive", "tiled", "serial", "transposed", "f32", "f32-gemm")}


class TestMatrixKernels:
    """Memory access order, threading and precision on the same multiplication.

    Measured on an i7-6600U at N=2048: naive IPC 0.36 / LLC miss 35.4%, tiled
    IPC 0.76 / 1.3%, serial 0.73 / 43.0% on one core, transposed 0.91 / 14.9%,
    f32 1.20 / 30.1% and f32-gemm 0.58 / 19.6% with 2.2G retired instructions
    against f32's 7.5G. The slow i-j-k kernel takes 105 s, close to VTune's
    prebuilt sample. All seven print the same checksum.
    """

    def test_tiling_raises_ipc_and_cuts_llc_misses(self, matrix_m):
        naive, tiled = matrix_m["naive"], matrix_m["tiled"]
        assert naive.ipc and tiled.ipc
        assert tiled.ipc > naive.ipc * 1.4
        assert naive.llc_miss_pct and tiled.llc_miss_pct
        assert tiled.llc_miss_pct < naive.llc_miss_pct * 0.5

    def test_transposing_b_cuts_llc_misses(self, matrix_m):
        naive, transposed = matrix_m["naive"], matrix_m["transposed"]
        assert naive.ipc and transposed.ipc
        assert transposed.ipc > naive.ipc * 1.3
        assert naive.llc_miss_pct and transposed.llc_miss_pct
        assert transposed.llc_miss_pct < naive.llc_miss_pct * 0.75

    def test_serial_stays_on_one_core(self, matrix_m):
        naive, serial = matrix_m["naive"], matrix_m["serial"]
        assert naive.effective_cpu_util and serial.effective_cpu_util
        assert serial.effective_cpu_util < 1.5
        assert naive.effective_cpu_util > serial.effective_cpu_util * 1.5

    def test_f32_raises_ipc_and_cuts_cycles(self, matrix_m):
        transposed, f32 = matrix_m["transposed"], matrix_m["f32"]
        assert transposed.ipc and f32.ipc
        assert f32.ipc > transposed.ipc * 1.15
        assert transposed.cycles and f32.cycles
        assert f32.cycles < transposed.cycles * 0.8

    def test_register_gemm_cuts_instructions_and_cycles(self, matrix_m):
        f32, gemm = matrix_m["f32"], matrix_m["f32-gemm"]
        assert f32.instructions and gemm.instructions
        assert gemm.instructions < f32.instructions * 0.6
        assert f32.cycles and gemm.cycles
        assert gemm.cycles < f32.cycles * 0.8
        assert f32.elapsed and gemm.elapsed
        assert gemm.elapsed < f32.elapsed * 0.9

    def test_all_kernels_agree_at_small_n(self, binaries):
        # No profiling: just prove all seven kernels do the same multiplication.
        checksums = {}
        for kernel in ("naive", "tiled", "slow", "serial", "transposed", "f32", "f32-gemm"):
            r = subprocess.run([binaries["matrix"], "64", "4", kernel],
                               capture_output=True, text=True)
            assert r.returncode == 0
            fields = dict(field.split("=", 1) for field in r.stdout.split())
            assert fields["kernel"] == kernel
            assert fields["threads"] == ("1" if kernel == "serial" else "4")
            checksums[kernel] = fields["checksum"]
        assert len(set(checksums.values())) == 1


# -------------------------------------------------- SIMD tier ladder
#
# The same weighted dot product built at four widths (see
# examples/simd_levels.cpp). Fixed pass count => counters are directly
# comparable across tiers.
#
# Measured on Zen 4 (per pass):
#   scalar : 6169 insns / 2072 cyc / IPC 2.98
#   sse    : 3095 insns / 1038 cyc / IPC 2.98
#   avx    : 1560 insns /  542 cyc / IPC 2.88
#   avx512 :  792 insns /  565 cyc / IPC 1.40   <- Zen4 double-pump: same
#      cycles as AVX for the same data, half the instructions.

LEVELS = ["scalar", "sse", "avx", "avx512"]
LEVEL_PASSES = 4_000_000


@pytest.fixture(scope="module")
def levels_m(binaries) -> dict[str, MetricsReport]:
    out: dict[str, MetricsReport] = {}
    for tier in LEVELS:
        key = f"simd_levels_{tier}"
        if key not in binaries:
            continue
        try:
            out[tier] = _profile(binaries, [binaries[key], str(LEVEL_PASSES)])
        except Exception:
            pass  # binary may crash (e.g. AVX-512 on CPU without it)
    return out


class TestSimdTiers:
    def test_all_tiers_built(self, binaries):
        have = [t for t in LEVELS if f"simd_levels_{t}" in binaries]
        assert {"scalar", "sse", "avx"} <= set(have)

    def test_instructions_per_pass_halve_per_width(self, levels_m):
        """Each widening halves instructions for identical work."""
        prev = None
        for tier in LEVELS:
            m = levels_m.get(tier)
            if m is None or m.instructions is None:
                continue
            per_pass = m.instructions / LEVEL_PASSES
            if prev is not None:
                assert prev / per_pass > 1.8, (
                    f"{tier}: expected >=1.8x fewer instructions than previous "
                    f"tier, got {prev:.0f} -> {per_pass:.0f}"
                )
            prev = per_pass
        assert prev is not None

    def test_cycles_shrink_until_avx_then_flatten(self, levels_m):
        """Widening cuts cycles; on AMD Zen 4, AVX-512 double-pumping flattens
        them.  On Intel (no double-pump) AVX-512 continues to shrink."""
        if not {"avx", "avx512"} <= levels_m.keys():
            pytest.skip("AVX-512 tier unavailable")
        cy = {t: levels_m[t].cycles / LEVEL_PASSES
              for t in ("scalar", "sse", "avx", "avx512")
              if t in levels_m and levels_m[t].cycles}
        assert cy["scalar"] > cy["sse"] > cy["avx"]
        if cpu_vendor() == "AuthenticAMD":
            # Zen 4 double-pump: same data throughput through the same 256-bit pipes
            assert cy["avx512"] < cy["avx"] * 1.25
        else:
            # Intel: AVX-512 runs at full width, so cycles should keep dropping
            assert cy["avx512"] < cy["avx"]

    def test_ipc_values_differ_across_tiers(self, levels_m):
        """IPC is NOT constant across SIMD widths.

        On Zen 4 the AVX-512 tier executes half the instructions in roughly
        the same cycles as AVX (double-pumped 512-bit ops), so its IPC drops
        well below the 256-bit tier.  On Intel, AVX-512 runs at full width
        so IPC stays comparable to or higher than AVX.
        """
        if not {"avx", "avx512"} <= levels_m.keys():
            pytest.skip("AVX-512 tier unavailable")
        ipcs = {t: levels_m[t].ipc for t in LEVELS
                if t in levels_m and levels_m[t].ipc}
        assert len(ipcs) >= 3
        # wide spread across tiers
        assert max(ipcs.values()) - min(ipcs.values()) > 0.8
        if cpu_vendor() == "AuthenticAMD":
            # Zen 4 double-pump signature
            assert ipcs["avx512"] < ipcs["avx"] * 0.75, (
                f"expected AVX-512 IPC below AVX (double-pump), got "
                f"{ipcs['avx512']:.2f} vs {ipcs['avx']:.2f}"
            )
        else:
            # Intel: AVX-512 is full-width, IPC should be at least comparable
            assert ipcs["avx512"] > ipcs["avx"] * 0.5, (
                f"expected AVX-512 IPC at least half of AVX on Intel, got "
                f"{ipcs['avx512']:.2f} vs {ipcs['avx']:.2f}"
            )

    def test_tiers_agree_numerically(self, binaries):
        """All tiers compute the same result (reduction order aside, the
        printed checksums must match to print precision)."""
        sinks = {}
        for tier in LEVELS:
            key = f"simd_levels_{tier}"
            if key not in binaries:
                continue
            r = subprocess.run([str(binaries[key]), "10000"],
                               capture_output=True, text=True, timeout=120)
            if r.returncode != 0:
                continue
            for tok in r.stdout.split():
                if tok.startswith("sink="):
                    sinks[tier] = float(tok[5:])
        assert len(sinks) >= 3
        vals = list(sinks.values())
        ref = vals[0]
        assert all(abs(v - ref) <= abs(ref) * 1e-12 for v in vals), sinks


# ------------------------------------------------------------ IPC tests


class TestIpcSignatures:
    def test_simd_has_high_ipc(self, simd_m):
        """AVX2 throughput kernel must land well above latency-bound code.

        Measured ~2.8 whole-process IPC on Zen 4 (startup included).
        """
        assert simd_m.ipc is not None, "IPC not computed"
        assert simd_m.ipc > 2.0, f"expected high IPC for SIMD kernel, got {simd_m.ipc:.2f}"

    def test_membound_has_low_ipc(self, membound_m):
        """Dependent loads serialize on memory latency (~100 ns/hop).

        Measured ~0.14 IPC.
        """
        assert membound_m.ipc is not None
        assert membound_m.ipc < 0.35, \
            f"expected latency-bound IPC for pointer chase, got {membound_m.ipc:.2f}"

    def test_ipc_contrast(self, simd_m, membound_m):
        assert simd_m.ipc > membound_m.ipc * 5, (
            f"SIMD/membound IPC contrast too small: "
            f"{simd_m.ipc:.2f} vs {membound_m.ipc:.2f}"
        )


# --------------------------------------------------- cache miss tests


class TestCacheMissDetection:
    def test_l1_misses_detected(self, membound_m, simd_m):
        """L1 misses measured as total data-cache fills (AMD fill events)."""
        if membound_m.l1_misses is None:
            pytest.skip("fill-count events unavailable on this CPU")
        assert membound_m.l1_misses > 10_000_000
        # contrast: SIMD array fits in L1 -> orders of magnitude fewer
        if simd_m.l1_misses is not None:
            assert simd_m.l1_misses * 10 < membound_m.l1_misses

    def test_l2_misses_detected(self, membound_m, simd_m):
        """L2 misses via l2_cache_req_stat.ic_dc_miss_in_l2 (AMD core PMU)."""
        if membound_m.l2_misses is None:
            pytest.skip("l2_cache_req_stat event not available")
        assert membound_m.l2_misses > 10_000_000
        if simd_m.l2_misses is not None:
            assert simd_m.l2_misses * 10 < membound_m.l2_misses

    def test_llc_misses_detected(self, membound_m, simd_m):
        """LLC misses measured as DRAM/MMIO fills among L3 lookups."""
        if membound_m.llc_misses is None or membound_m.llc_miss_pct is None:
            pytest.skip("no LLC miss source (needs AMD fill events or LLC counters)")
        assert membound_m.llc_misses > 10_000_000
        # most of the chase misses L3 entirely and goes to DRAM
        # Intel LLC counters may report lower miss rates than AMD fill events
        min_pct = 30.0 if cpu_vendor() == "GenuineIntel" else 45.0
        assert membound_m.llc_miss_pct > min_pct, \
            f"expected DRAM-dominant L3 lookups, got {membound_m.llc_miss_pct:.1f}%"
        # SIMD stays cache-resident: tiny absolute miss count
        if simd_m.llc_misses is not None:
            assert simd_m.llc_misses * 100 < membound_m.llc_misses

    def test_llc_fraction_sane(self, membound_m):
        if membound_m.llc_hits is None or membound_m.llc_misses is None:
            pytest.skip("no LLC source")
        assert 0.0 <= membound_m.llc_miss_pct <= 100.0


# --------------------------------------------- page-miss (dTLB) tests


class TestPageMissDetection:
    def test_dtlb_page_misses_detected(self, membound_m, simd_m):
        """Random chase across ~64k pages thrashes the dTLB.

        Measured ~40M dTLB misses for membound vs ~5k for simd.
        """
        if membound_m.dtlb_misses is None:
            pytest.skip("dTLB event unavailable")
        assert membound_m.dtlb_misses > 5_000_000
        if simd_m.dtlb_misses is not None:
            assert simd_m.dtlb_misses * 100 < membound_m.dtlb_misses

    def test_dtlb_rate_contrast(self, simd_m, membound_m):
        if membound_m.dtlb_miss_rate_pct is None:
            pytest.skip("dTLB event unavailable")
        assert membound_m.dtlb_miss_rate_pct > 1.0
        if simd_m.dtlb_miss_rate_pct is not None:
            assert simd_m.dtlb_miss_rate_pct < membound_m.dtlb_miss_rate_pct

    def test_page_faults_on_first_touch(self, membound_m):
        """Mapping + first-touch of 256 MiB faults in every 4 KiB page."""
        pf = membound_m.page_faults
        assert pf is not None
        expected_pages = (256 << 20) // 4096
        # permutation init touches every page at least once
        assert pf > expected_pages * 0.5, \
            f"expected ~{expected_pages} page faults, got {pf:.0f}"


# ------------------------------------------------- backend bound sanity


class TestBoundAnalysis:
    def test_membound_backend_bound_higher_than_simd(self, simd_m, membound_m):
        if membound_m.backend_bound_pct is None or simd_m.backend_bound_pct is None:
            pytest.skip("backend bound unavailable")
        assert membound_m.backend_bound_pct > simd_m.backend_bound_pct, (
            f"memory-bound workload must show higher backend stall fraction "
            f"({membound_m.backend_bound_pct:.1f}% vs {simd_m.backend_bound_pct:.1f}%)"
        )


# -------------------------------------------------- collection plumbing


class TestCollectionPlumbing:
    def test_record_pass_produces_samples_and_hotspots(self, binaries, tmp_path):
        pd = collect(target_cmd=[str(binaries["simd_levels_avx"]), "6000000"],
                     pid=None, outdir=str(tmp_path / "rec"),
                     freq=399, use_stat=False, use_memory=False, use_wait=False)
        assert pd.script_path, "script dump missing"
        text = Path(pd.script_path).read_text(errors="replace")
        samples = parse_perf_script(text)
        # sample COUNT fluctuates with system load; sampled CYCLES track work
        assert len(samples) > 40
        prof_total = sum(s.period for s in samples)
        assert prof_total > 1e9

        prof = build_profile(samples)
        funcs = [h.name for h in prof.hotspots[:30]]
        # attribution to the process's own code or at least resolved symbols
        assert any(not f.startswith("[k") for f in funcs), funcs
        assert prof.by_thread, "thread aggregation empty"

    def test_fp_default_hotspots_without_debug_info(self, tmp_path):
        compiler = shutil.which("g++")
        if not compiler:
            pytest.skip("g++ not available")
        binary = tmp_path / "fp-hotspot"
        source = """
#include <cstdint>

volatile std::uint64_t sink;

extern "C" __attribute__((noinline)) std::uint64_t leaf(std::uint64_t value) {
    for (int i = 0; i < 64; ++i) {
        value = value * 6364136223846793005ULL + 1442695040888963407ULL;
    }
    return value;
}

extern "C" __attribute__((noinline)) std::uint64_t middle(std::uint64_t value) {
    std::uint64_t result = 0;
    for (int i = 0; i < 32; ++i) {
        result += leaf(value + i);
    }
    return result;
}

int main() {
    std::uint64_t value = 1;
    for (int i = 0; i < 200000; ++i) {
        value = middle(value);
    }
    sink = value;
    return sink == 0;
}
"""
        build = subprocess.run(
            [compiler, "-O2", "-fno-omit-frame-pointer", "-g0", "-x", "c++", "-", "-o", str(binary)],
            input=source, text=True, capture_output=True, timeout=120,
        )
        assert build.returncode == 0, build.stderr

        pd = collect(
            target_cmd=[str(binary)], pid=None, outdir=str(tmp_path / "fp"),
            freq=399, use_stat=False, use_memory=False, use_wait=False, use_freq=False,
        )
        assert pd.meta["callgraph"] == "fp"
        assert pd.script_path
        samples = parse_perf_script(Path(pd.script_path).read_text(errors="replace"))
        assert samples
        profile = build_profile(samples)
        names = {hotspot.name for hotspot in profile.hotspots}
        assert any(any(token in name for token in ("leaf", "middle", "main")) for name in names), names
        assert profile.by_thread

    def test_cojoined_memory_tids_match_cpu_samples(self, binaries, tmp_path):
        if not (probe_ibs() or probe_intel_mem()):
            pytest.skip("AMD IBS or Intel PEBS unavailable")
        if "simd_levels_all" not in binaries:
            pytest.skip("multi-thread example unavailable")
        pd = collect(target_cmd=[str(binaries["simd_levels_all"]), "1000000"],
                     pid=None, outdir=str(tmp_path / "cojoin"),
                     use_stat=False, use_record=True, use_memory=True,
                     use_wait=False, use_freq=False)
        if not pd.meta["memory"].get("cojoined") or not pd.mem_report_path:
            pytest.skip("co-joined memory sampling unavailable")
        assert pd.script_path
        memory_events = set(pd.meta["memory"].get("events", []))
        samples = parse_perf_script(Path(pd.script_path).read_text(errors="replace"))
        cpu_samples = [s for s in samples if not event_matches(s.event, memory_events)]
        memory = parse_mem_report(
            Path(pd.mem_report_path).read_text(errors="replace"), memory_events, "\t")
        cpu = build_profile(cpu_samples)
        assert set(memory.by_tid) & set(cpu.by_thread)

    def test_attach_refused_or_works(self, tmp_path):
        from vperf.cli import main
        p = subprocess.Popen(["sleep", "4"])
        try:
            rc = main(["attach", "-p", str(p.pid), "--duration", "1",
                       "-o", str(tmp_path / "att")])
        finally:
            p.kill()
        # either works (CAP_PERFMON present) or is cleanly refused (rc==2)
        assert rc in (0, 2)
