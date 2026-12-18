#!/usr/bin/env python3
r"""Compare the two Reth drivers on macOS or Linux.

From the Binary Jolt checkout used to build the synced tree, run

    ssh macpro "~/.local/bin/benchlock run paper 60 'Reth block comparison' -- \
      /opt/homebrew/bin/python3 bench/eth-blocks/bj-runner/scripts/perf/eth_blocks.py \
      --bj-commit $(git rev-parse HEAD) \
      --bj-driver bench/eth-blocks/target-runner/release/examples/floor_scorecard \
      --bj-elf bench/eth-blocks/guest-out/xkeccak/program.elf \
      --nullstar-driver bench/eth-blocks/nullstar/crates/magnetar/target/release/module_bench \
      --fixture bench/eth-blocks/nullstar/tests/fixtures/reth-mainnet \
      --output results/reth.json --table results/reth.tex"

The caller manages the lock. The paper runs use macOS time -l (RSS in bytes).
On Linux use python3 and GNU time -v (RSS in KiB) with the same runner options.
Nullstar runs the fixture's shipped ELF unless --nullstar-elf substitutes a guest with the
fixture's memory layout. Each guest is either that shipped ELF, checked against its pinned digest,
or a reth_guest/build.py output (program.elf, or program-standard.elf for Nullstar) whose digest
matches the build.json next to it. Two built guests must come from the same build.py output
directory. The report and both tables name each system's guest. The table path names either
sibling (.tex and .md).
Each JSON sample points to the original process logs next to the JSON file.
High-load samples are flagged and retained. Only warm-ups are omitted from medians.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

BLOCKS = (26439257, 26447715, 26442479, 26633558)
# tests/fixtures/reth-mainnet/program.elf at Nullstar c59748f.
FIXTURE_SHA256 = "47b4e3dfa0058729d593ab3ae0d880edecc9f57e91fcb4895edb441e63a9a6e2"
FIXTURE_GUEST = "shipped fixture (RV64IMAC, Jolt's Keccak instruction)"
SYSTEMS = ("nullstar", "bj")
MACOS = platform.system() == "Darwin"
COLUMNS = (
    ("trace_log2", "Trace"),
    ("prove_s", "Proving (s)"),
    ("e2e_s", "End to end (s)"),
    ("memory_gib", "Memory (GiB)"),
    ("verify_ms", "Verifier (ms)"),
    ("proof_kib", "Proof (KiB)"),
)


def arguments():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--bj-driver", type=Path)
    parser.add_argument("--bj-elf", type=Path)
    parser.add_argument("--nullstar-driver", type=Path)
    parser.add_argument("--nullstar-elf", type=Path)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--blocks", nargs="+", type=int, choices=BLOCKS, default=BLOCKS)
    parser.add_argument("--systems", nargs="+", choices=SYSTEMS, default=SYSTEMS)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    add_profile_flag(parser)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--table", required=True, type=Path)
    for name in SYSTEMS:
        parser.add_argument(f"--{name}-commit", help="source SHA for a tree synced without .git")
    args = parser.parse_args()
    validate_counts(parser, args)
    if len(set(args.blocks)) != len(args.blocks):
        parser.error("duplicate blocks")
    if "bj" in args.systems and not args.bj_elf:
        parser.error("bj requires --bj-elf")
    args.nullstar_elf = args.nullstar_elf or args.fixture / "program.elf"
    return args


def add_profile_flag(parser):
    parser.add_argument(
        "--bj-profile", action="store_true",
        help="keep floor_scorecard's span profiler, which adds per-stage times but samples process "
             "counters at every stage transition; timed comparisons leave it off",
    )


def bj_profile_args(args):
    return [] if args.bj_profile else ["--no-profile"]


def validate_counts(parser, args):
    """Checks shared by both runners: positive counts, distinct systems, a driver per system."""
    if args.runs < 1 or args.warmup < 0 or args.threads < 1:
        parser.error("runs and threads must be positive and warmup nonnegative")
    if len(set(args.systems)) != len(args.systems):
        parser.error("duplicate systems")
    for system in args.systems:
        if not getattr(args, f"{system}_driver"):
            parser.error(f"{system} requires --{system}-driver")


def guest_variant(elf, fixture):
    """Name the guest an ELF holds: the fixture's shipped ELF, or a checked build.py variant."""
    if elf.resolve() == (fixture / "program.elf").resolve():
        if digest(elf) != FIXTURE_SHA256:
            raise ValueError(f"{elf} is not Nullstar c59748f's shipped Reth guest")
        return FIXTURE_GUEST
    record = json.loads((elf.parent / "build.json").read_text())
    field = {"program.elf": "sha256", "program-standard.elf": "standard_sha256"}.get(elf.name)
    if field is None or record.get(field) != digest(elf):
        raise ValueError(f"{elf} does not match {elf.parent / 'build.json'}")
    return f"{record['variant']} ({record['diff']})"


def guest_variants(args):
    """Each system's guest; two built guests must share one build.py output and its build.json."""
    elfs = {system: getattr(args, f"{system}_elf") for system in args.systems}
    variants = {system: guest_variant(elf, args.fixture) for system, elf in elfs.items()}
    built = [elf.parent.resolve() for system, elf in elfs.items() if variants[system] != FIXTURE_GUEST]
    if len(set(built)) > 1:
        raise ValueError("both built guests must come from the same build.py output directory")
    return variants


def read(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


def source_commit(given, tree, flag):
    """The commit a tree was built from: `given`, or the tree's HEAD when it is a git checkout."""
    if given:
        return given
    result = subprocess.run(["git", "-C", str(tree), "rev-parse", "HEAD"], capture_output=True, text=True)
    if result.returncode:
        raise SystemExit(f"{tree} is not a git checkout; pass {flag}")
    return result.stdout.strip()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def host():
    if not MACOS:
        cores = read("lscpu", "--parse=CORE,SOCKET").splitlines()
        cpu = next((line.split(":", 1)[1].strip()
                    for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")), platform.processor() or platform.machine())
        return {
            "hostname": os.uname().nodename,
            "cpu": cpu,
            "physical_cores": len({line for line in cores if not line.startswith("#")}),
            "logical_cores": os.cpu_count(),
            "memory_bytes": os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"),
            "linux": os_release(),
            "kernel": platform.release(),
        }

    def sysctl(name):
        result = subprocess.run(["/usr/sbin/sysctl", "-n", name], capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None

    optional = {"performance_cores": "hw.perflevel0.physicalcpu",
                "efficiency_cores": "hw.perflevel1.physicalcpu"}
    return {
        "hostname": os.uname().nodename,
        "cpu": sysctl("machdep.cpu.brand_string") or platform.machine(),
        "physical_cores": int(sysctl("hw.physicalcpu")),
        "logical_cores": int(sysctl("hw.logicalcpu")),
        **{key: int(value) for key, name in optional.items() if (value := sysctl(name))},
        "memory_bytes": int(sysctl("hw.memsize")),
        "macos": read("/usr/bin/sw_vers", "-productVersion"),
    }


def os_release():
    for path in ("/etc/os-release", "/usr/lib/os-release"):
        try:
            lines = Path(path).read_text().splitlines()
        except OSError:
            continue
        for line in lines:
            if line.startswith("PRETTY_NAME="):
                return line.split("=", 1)[1].strip('"')
    return platform.platform()


def memory():
    """Memory a new process can take without compressing or swapping, and the compressor's size."""
    if not MACOS:
        info = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        return {"available_gib": int(info["MemAvailable"].split()[0]) / 2**20}
    text = read("/usr/bin/vm_stat")
    page = int(re.search(r"page size of (\d+) bytes", text).group(1))
    pages = {k.strip(): int(v.strip().rstrip(".")) for k, v in re.findall(r"^([^:\n]+):\s+(\d+)\.$", text, re.MULTILINE)}
    gib = lambda *keys: sum(pages[k] for k in keys) * page / 2**30
    return {
        "available_gib": gib("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"),
        "compressor_gib": gib("Pages occupied by compressor"),
    }


def before_run():
    order = "-r" if MACOS else "--sort=-pcpu"
    processes = read("/bin/ps", "-A", order, "-o", "pid=,pcpu=,comm=").splitlines()
    load = os.getloadavg()
    return {
        "started": datetime.now(timezone.utc).isoformat(),
        "load_average": load,
        "high_load": load[0] > 2,
        "top_cpu": processes[:10],
        "memory_before": memory(),
    }


def block_inputs(directory, number):
    data = json.loads((directory / "block.json").read_text())
    if data["block_number"] != number:
        raise ValueError(f"wrong block in {directory}")
    fields = [
        bytes.fromhex(data[k].removeprefix("0x"))
        for k in ("block_hash", "state_root", "receipts_root")
    ]
    if any(len(field) != 32 for field in fields):
        raise ValueError(f"invalid hash or root in {directory}")
    if digest(directory / "input.bin") != data["input_sha256"]:
        raise ValueError(f"input digest mismatch in {directory}")
    return data, b"".join(fields)


def invocation(args, system, guest, block_dir, expected):
    env = {"LC_ALL": "C", "RAYON_NUM_THREADS": str(args.threads)}
    if system == "nullstar":
        env.update(MAGNETAR_PCS="whir", MAGNETAR_BENCH_VERIFY_ONE="1")
        cmd = [args.nullstar_driver, guest, block_dir, "--reth"]
    else:
        cmd = [
            args.bj_driver, "--elf", args.bj_elf, "--input", block_dir / "input.bin",
            "--mem-json", args.fixture / "program.json", "--expected", expected,
            "--config", "rv64im-zicclsm-xkeccak", "--decode", "data-holes",
            "--threads", args.threads, "--admission", "release", "--verify-threads", 1,
            *bj_profile_args(args),
        ]
    return ["/usr/bin/time", "-l" if MACOS else "-v", *map(str, cmd)], env


def peak_rss_bytes(stderr):
    if MACOS:
        pattern = r"^\s*(\d+)\s+maximum resident set size\s*$"
    else:
        pattern = r"^\s*Maximum resident set size \(kbytes\):\s*(\d+)\s*$"
    rss = re.findall(pattern, stderr, re.MULTILINE)
    if len(rss) != 1 or int(rss[0]) <= 0:
        raise ValueError("missing or ambiguous /usr/bin/time RSS")
    return int(rss[0]) * (1 if MACOS else 1024)


def peak_footprint_bytes(stderr):
    """macOS only: resident plus compressed memory, which RSS undercounts under memory pressure."""
    found = re.findall(r"^\s*(\d+)\s+peak memory footprint\s*$", stderr, re.MULTILINE)
    return int(found[0]) if MACOS and len(found) == 1 else None


def driver_record(system, stdout, threads):
    """Parse and check one driver's record; the timing fields are seconds except `verify_ms`."""
    if system == "nullstar":
        line, = (line for line in stdout.splitlines() if line.startswith("backend="))
        row = dict(pair.split("=", 1) for pair in line.split())
        if row["backend"] != "BinaryWhir" or row["verified"] != "true":
            raise ValueError("expected a verified Nullstar WHIR proof")
        parts = (float(row["trace_witness_s"]),)
        record = {
            "padded": int(row["padded_rows"]), "prove_s": float(row["prove_s"]),
            "assembly_s": parts[0], "e2e_s": float(row["end_to_end_s"]),
            "verify_ms": float(row["verify_s"]) * 1000,
            "setup": {k: float(row[k]) for k in ("program_commit_s", "key_setup_s")},
            "details": {"mode": row.get("mode"), "steps": int(row["steps"]),
                        "active": int(row["active_rows"])},
        }
    else:
        rows = []
        for line in stdout.splitlines():
            if line.startswith("{"):
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        row, = (row for row in rows if isinstance(row, dict) and "verified" in row)
        if row["admission"] != "release" or row["verified"] is not True:
            raise ValueError("expected a verified release-admitted Binary Jolt proof")
        parts = (row["trace_ms"] / 1000, row["witness_ms"] / 1000)
        record = {
            "padded": row["padded_cycles"], "prove_s": row["prove_ms"] / 1000,
            "assembly_s": sum(parts), "e2e_s": row["e2e_ms"] / 1000,
            "verify_ms": row["verify_ms"], "setup": {"preprocess_s": row["preprocess_ms"] / 1000},
            "details": {"active": row["cycles"], "profiled": row.get("profiled", True)},
        }
    if int(row["threads"]) != threads or int(row["verify_threads"]) != 1:
        raise ValueError("driver reported the wrong thread count")
    padded = record["padded"]
    if padded <= 0 or padded & (padded - 1):
        raise ValueError(f"invalid padded trace length {padded}")
    if not all(math.isfinite(t) and t >= 0 for t in parts):
        raise ValueError("invalid trace or witness duration")
    if not math.isclose(record["e2e_s"], record["assembly_s"] + record["prove_s"], abs_tol=1.1e-6):
        raise ValueError("end-to-end time must equal trace + witness + proving")
    if any(not math.isfinite(t) or t < 0 for t in record["setup"].values()):
        raise ValueError("invalid preprocessing duration")
    durations = (record["prove_s"], record["assembly_s"], record["e2e_s"], record["verify_ms"])
    record["proof_bytes"] = int(row["proof_bytes"])
    if record["proof_bytes"] <= 0 or not all(math.isfinite(t) and t > 0 for t in durations):
        raise ValueError("invalid proof size or duration")
    record["outputs"] = bytes.fromhex(row["outputs"])
    return record


def sample_metrics(record, stderr):
    """The per-sample numbers that both runners take medians of."""
    footprint = peak_footprint_bytes(stderr)
    return {
        "trace_log2": record["padded"].bit_length() - 1,
        "prove_s": record["prove_s"],
        "e2e_s": record["e2e_s"],
        "memory_gib": peak_rss_bytes(stderr) / 2**30,
        "verify_ms": record["verify_ms"],
        "proof_kib": record["proof_bytes"] / 1024,
        "trace_witness_s": record["assembly_s"],
        **({"footprint_gib": footprint / 2**30} if footprint else {}),
    }


def median_metrics(rows, runs, label):
    """Medians of the timed samples' metrics; every metric that all samples report."""
    if len(rows) != runs:
        raise ValueError(f"{label}: {len(rows)} timed samples, not {runs}")
    keys = set(rows[0]).intersection(*rows)
    return {key: statistics.median(r[key] for r in rows) for key in sorted(keys)}


def metrics(system, stdout, stderr, expected, threads):
    record = driver_record(system, stdout, threads)
    if system == "nullstar":
        # Reth prints the entire 128-byte output region, including its zero padding.
        expected = expected.ljust(128, b"\0")
    if record["outputs"] != expected:
        raise ValueError(f"{system} output does not match block.json")
    return {**sample_metrics(record, stderr), **record["setup"]}


def run(args, system, guest, number, expected, iteration, logs, samples):
    path = logs / f"{number}.expected"
    cmd, env = invocation(args, system, guest, args.fixture / str(number), path)
    prefix = f"{number}-{iteration}-{system}"
    out, err = logs / f"{prefix}.stdout", logs / f"{prefix}.stderr"
    sample = {
        "system": system, "block": number, "iteration": iteration,
        "warmup": iteration < args.warmup, "command": cmd, "env": env,
        "stdout": str(out), "stderr": str(err),
    }
    samples.append(sample)
    with out.open("wb") as stdout, err.open("wb") as stderr:
        sample.update(before_run())
        result = subprocess.run(cmd, env=env, stdout=stdout, stderr=stderr)
    sample["exit_code"] = result.returncode
    sample["memory_after"] = memory()
    if result.returncode:
        raise RuntimeError(f"{prefix} exited with {result.returncode}, see {err}")
    sample["metrics"] = metrics(system, out.read_text(), err.read_text(), expected, args.threads)
    sample["verified"] = True
    sample["outputs"] = expected.hex()
    print(prefix, f"available {sample['memory_before']['available_gib']:.1f} GiB", sample["metrics"], flush=True)


def tables(path, medians, variants):
    names = {"nullstar": "Nullstar", "bj": "Binary Jolt"}
    guests = "; ".join(f"{names[system]}: {variant}" for system, variant in variants.items())
    headings = ["Workload"] + [f"{name} {s}" for _, name in COLUMNS for s in ("N", "B")]
    markdown = [f"Guests: {guests}.", "", "| " + " | ".join(headings) + " |", "|---|" + "---:|" * 12]
    text = guests.replace("_", r"\_").replace("::", ":\\allowbreak:")
    latex = [rf"\multicolumn{{{1 + 2 * len(COLUMNS)}}}{{@{{}}l}}{{Guests: {text}.}} \\"]
    for number, row in medians.items():
        cells = []
        for key, _ in COLUMNS:
            for system in SYSTEMS:
                if system not in row:
                    cells.append("--")
                else:
                    value = row[system][key]
                    cells.append(f"{value:g}" if key == "trace_log2" else f"{value:.3f}")
        label = f"{number:,}"
        markdown.append(f"| Reth†, block {label} | " + " | ".join(cells) + " |")
        latex.append(r"Reth$^\dagger$, block " + label.replace(",", "{,}") + " & "
                     + " & ".join(cells) + r" \\")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".md").write_text("\n".join(markdown) + "\n")
    path.with_suffix(".tex").write_text("\n".join(latex) + "\n")


def main():
    args = arguments()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    logs = args.output.with_suffix(".logs")
    logs.mkdir(exist_ok=True)
    samples, medians = [], {}
    source = Path(__file__).resolve().parent
    report = {
        "settings": vars(args), "cwd": os.getcwd(), "host": host(),
        "commits": {
            "bj": source_commit(args.bj_commit, source, "--bj-commit"),
            "nullstar": source_commit(args.nullstar_commit, args.fixture, "--nullstar-commit"),
        },
        "guest_sha256": {name: digest(getattr(args, f"{name}_elf")) for name in args.systems},
        "variants": guest_variants(args),
        "blocks": {}, "samples": samples, "medians": medians,
    }

    def save():
        args.output.write_text(json.dumps(report, default=str, indent=2, allow_nan=False) + "\n")

    with tempfile.TemporaryDirectory() as temp:
        guest = args.fixture
        if "nullstar" in args.systems and args.nullstar_elf != args.fixture / "program.elf":
            guest = Path(temp)
            shutil.copyfile(args.nullstar_elf, guest / "program.elf")
            shutil.copyfile(args.fixture / "program.json", guest / "program.json")
        for number in args.blocks:
            block, expected = block_inputs(args.fixture / str(number), number)
            report["blocks"][number] = block
            (logs / f"{number}.expected").write_bytes(expected)
            for i in range(args.warmup + args.runs):
                for system in args.systems if i % 2 == 0 else reversed(args.systems):
                    try:
                        run(args, system, guest, number, expected, i, logs, samples)
                    except Exception as error:
                        report["error"] = str(error)
                        raise
                    finally:
                        save()
            medians[number] = {}
            for system in args.systems:
                rows = [
                    s["metrics"] for s in samples
                    if s["block"] == number and s["system"] == system and not s["warmup"]
                ]
                medians[number][system] = median_metrics(rows, args.runs, f"{number}/{system}")
    save()
    tables(args.table, medians, report["variants"])


if __name__ == "__main__":
    main()
