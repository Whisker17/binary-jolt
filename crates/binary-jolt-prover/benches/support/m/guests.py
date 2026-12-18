"""Pinned M proof comparisons and all-core Ethereum block stress measurements.

Use `--paired` on the reference host: `build` compiles both arms outside the benchmark
lock with four build jobs; `run` alternates two single-sample arms under one
hold of the benchmark lock (`--lock-command`, run with `--wait-quiet`) per pair,
with at least seven pairs per cell. Each
sample records load and compiler activity. `--profiles` collects a separate paired
Chrome profile matrix. `report` renders median, minimum and maximum timings.

Each `--arm NAME=FULLSHA` pins a locally available 40-hex commit. Builds stage
exact archives; runs rehash binaries and guest ELFs against builds.json first.
`--same-wire A,B` requires identical proofs from those arms in paired mode
(and identical input-loop proofs in legacy mode). `--bitz-arm NAME` selects the
staged integer protocol. The input-loop control uses RV64I; M guests use RV64IM.
Without `--paired`, legacy recorded-run tooling remains available.

`stress` uses already-built benches for block windows and equal-log-T input-loop
controls on all cores by default; `--threads` selects a fixed worker count.
It runs under the benchmark lock, writes Perfetto traces, and never builds.
Python 3.9 compatible.
"""

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import statistics
import subprocess
import time

import report
from trace_check import check_trace

ROOT = Path(__file__).resolve().parents[5]
GUEST_REL = "crates/binary-jolt-prover/benches/guests/mext"
PROGRAMS = ("m-modmul256", "m-base-convert", "m-sha256-chain", "input-loop")
SIZES = (18, 20, 22, 24)
ALLOCATOR = {"MallocAggressiveMadvise": "1", "MallocLargeCache": "0"}
BUILD_COMMAND = ["cargo", "bench", "-p", "binary-jolt-prover", "--bench", "real_programs",
                 "--features", "test-utils", "--no-run", "--message-format=json"]
TIME = "/usr/bin/time"
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,31}")
FULL_SHA = re.compile(r"[0-9a-f]{40}")
HEX64 = re.compile(r"[0-9a-f]{64}")
CONTROL = "input-loop"
CONTROL_ELF = "crates/binary-jolt-prover/tests/fixtures/real/input-loop.elf"


def write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_arm(text):
    name, separator, sha = text.partition("=")
    if not separator or not NAME.fullmatch(name):
        raise argparse.ArgumentTypeError(f"expected NAME=FULLSHA, got {text!r}")
    if not FULL_SHA.fullmatch(sha):
        raise argparse.ArgumentTypeError(f"arm {name}: revision must be a full 40-hex SHA")
    return name, sha


def csv_ints(text):
    try:
        return tuple(sorted({int(part) for part in text.split(",")}))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected comma-separated integers, got {text!r}")


def csv_programs(text):
    chosen = tuple(text.split(","))
    unknown = [p for p in chosen if p not in PROGRAMS]
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown programs {unknown}; choose from {PROGRAMS}")
    return chosen


def csv_names(text):
    names = text.split(",")
    if len(names) < 2 or not all(NAME.fullmatch(n) for n in names) or len(set(names)) != len(names):
        raise argparse.ArgumentTypeError(f"expected two or more distinct arm names, got {text!r}")
    return tuple(names)


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("build", "run", "report", "stress"))
    parser.add_argument("--out", type=Path, required=True, help="external run directory")
    parser.add_argument("--repo", type=Path, default=ROOT, help="git checkout holding the revisions")
    parser.add_argument("--arm", action="append", type=parse_arm, default=[], metavar="NAME=FULLSHA",
                        help="named revision pinned by full SHA; repeat for each arm, in report order")
    parser.add_argument("--bitz-arm", action="append", default=[], metavar="NAME",
                        help="select the test-utils staged BitZ protocol for this arm (repeatable)")
    parser.add_argument("--paired", action="store_true",
                        help="alternate two single-sample arms under one lock hold per pair")
    parser.add_argument("--profiles", action="store_true",
                        help="paired mode: collect separate Chrome profiles for each sample")
    parser.add_argument("--lock-command", type=Path,
                        default=Path(os.environ["BENCHLOCK"]) if os.environ.get("BENCHLOCK") else None,
                        help="benchmark lock command that accepts `--wait-quiet -- COMMAND` and reads "
                             "BENCHLOCK_NEED_GIB (default: $BENCHLOCK)")
    parser.add_argument("--compile-wait-s", type=float, default=600.0)
    parser.add_argument("--threads", type=positive, help="prover threads (4 on the reference host)")
    parser.add_argument("--samples", type=positive, default=3, help="proofs per cell (default 3)")
    parser.add_argument("--sizes", type=csv_ints, help="log T values (default 18,20,22,24; stress: 20,22,largest)")
    parser.add_argument("--programs", type=csv_programs, default=PROGRAMS)
    parser.add_argument("--same-wire", action="append", type=csv_names, default=[], metavar="A,B",
                        help="arms whose proofs (all guests in paired mode, control otherwise) must match. "
                             "Name only arms declared to share a wire format (not UD (A) against new M)")
    parser.add_argument("--mem-cap-gib", type=float,
                        help="peak RSS budget (default: 20 GiB for comparisons, 48 for stress)")
    parser.add_argument("--binary", type=Path, help="already-built real_programs bench for stress controls")
    parser.add_argument("--block-binary", type=Path, help="already-built continuations_cpu bench")
    parser.add_argument("--elf", type=Path, help="portable block guest ELF")
    parser.add_argument("--block", action="append", type=Path, default=[],
                        help="JSON descriptor with number,input,expected,gas,txs; repeat per block")
    parser.add_argument("--block-protocol", choices=("staged", "legacy"), default="staged")
    parser.add_argument("--chunk-index", type=int, default=4, help="isolated block window (default 4)")
    parser.add_argument("--largest", type=positive, default=24, help="largest stress log T (default 24)")
    parser.add_argument("--initial-need-gib", type=float, default=8.0,
                        help="first stress cell's expected peak for the lock command")
    parser.add_argument("--rustflags", default="-C target-cpu=native")
    parser.add_argument("--lane", default="bench", help="owner tag written into the lock")
    parser.add_argument("--lock-dir", type=Path, default=Path.home() / ".bench.lock")
    parser.add_argument("--lock-poll-s", type=float, default=120.0)
    parser.add_argument("--max-start-load", type=float, default=3.0)
    parser.add_argument("--max-end-load", type=float, default=6.0)
    parser.add_argument("--load-timeout-s", type=float, default=1800.0)
    return parser


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.action not in ("report", "stress"):
        if not args.arm:
            parser.error("at least one --arm NAME=FULLSHA is required")
        names = [name for name, _ in args.arm]
        identities = [(sha, name in args.bitz_arm) for name, sha in args.arm]
        if len(set(names)) != len(names) or len(set(identities)) != len(identities):
            parser.error("arm names and (revision, protocol) pairs must be distinct")
    unknown_bitz = set(args.bitz_arm) - {name for name, _ in args.arm}
    if unknown_bitz:
        parser.error(f"--bitz-arm names unknown arms: {sorted(unknown_bitz)}")
    unknown = {n for group in args.same_wire for n in group} - {n for n, _ in args.arm}
    if unknown:
        parser.error(f"--same-wire names unknown arms: {sorted(unknown)}")
    if args.action == "run" and args.threads is None:
        parser.error("--threads is required for run")
    if args.action == "build" and args.threads is None:
        parser.error("--threads is required for build (it is recorded with the build)")
    args.mem_cap_gib = args.mem_cap_gib if args.mem_cap_gib is not None else (48.0 if args.action == "stress" else 20.0)
    if args.action == "stress":
        if any(value is None for value in (args.binary, args.block_binary, args.elf)) or not args.block:
            parser.error("stress requires --binary, --block-binary, --elf and at least one --block")
        cores = os.cpu_count() or 1
        args.threads = args.threads if args.threads is not None else cores
        if args.chunk_index < 0 or args.chunk_index >= 4096:
            parser.error("--chunk-index must be in 0..4095")
        if args.sizes is None:
            args.sizes = tuple(sorted({20, 22, args.largest}))
        if any(size > 26 for size in args.sizes):
            parser.error("stress sizes must not exceed log T 26")
        if not 0 < args.initial_need_gib <= args.mem_cap_gib or not math.isfinite(args.mem_cap_gib):
            parser.error("stress requires 0 < --initial-need-gib <= finite --mem-cap-gib")
        if args.arm or args.bitz_arm or args.same_wire:
            parser.error("stress measures one built configuration, without revision arms")
    if args.sizes is None:
        args.sizes = SIZES
    if any(size < 10 or size > 30 for size in args.sizes):
        parser.error("--sizes must lie in 10..30")
    if args.profiles and not args.paired:
        parser.error("--profiles requires --paired")
    if args.paired:
        if args.action != "report" and (len(args.arm) != 2 or args.threads != 4):
            parser.error("--paired requires exactly two arms and --threads 4")
        if args.action == "run" and args.samples < 7:
            parser.error("--paired run requires at least seven samples per arm")
        if not 0 <= args.compile_wait_s <= 600:
            parser.error("--compile-wait-s must lie in 0..600")
    args.out = args.out.resolve()
    args.repo = args.repo.resolve()
    for key in ("binary", "block_binary", "elf", "lock_command"):
        if getattr(args, key) is not None:
            setattr(args, key, getattr(args, key).resolve())
    args.block = [path.resolve() for path in args.block]
    return args


class DirectoryLock:
    """Directory lock: `mkdir` is atomic; the owner file names the holder."""

    def __init__(self, path, lane, poll_s):
        self.path, self.lane, self.poll_s = Path(path), lane, poll_s
        self.tag = None

    def __enter__(self):
        while True:
            try:
                os.mkdir(self.path)
                break
            except FileExistsError:
                time.sleep(self.poll_s)
        self.tag = f"{self.lane} {time.ctime()}"
        (self.path / "owner").write_text(self.tag + "\n")
        return self

    def __exit__(self, *exc):
        # Another holder may have broken and retaken the lock; remove it only if we own it.
        try:
            mine = (self.path / "owner").read_text().strip() == self.tag
        except OSError:
            mine = False
        if mine:
            shutil.rmtree(self.path, ignore_errors=True)


def git(repo, *command, **kwargs):
    return subprocess.check_output(["git", "-C", str(repo), *command], **kwargs)


def verify_revisions(repo, arms):
    """Fail closed: the harness checkout must be clean and every SHA a known commit."""
    if git(repo, "status", "--porcelain", "--untracked-files=no", text=True).strip():
        raise RuntimeError(f"{repo} has uncommitted changes to tracked files")
    for name, sha in arms:
        try:
            resolved = git(repo, "rev-parse", "--verify", "--quiet", sha + "^{commit}",
                           text=True, stderr=subprocess.DEVNULL).strip()
        except subprocess.CalledProcessError:
            raise RuntimeError(f"arm {name}: unknown revision {sha}")
        if resolved != sha:
            raise RuntimeError(f"arm {name}: {sha} does not resolve to itself")


def host_info():
    def sysctl(key):
        return subprocess.check_output(["sysctl", "-n", key], text=True).strip()
    return {"cpu": sysctl("machdep.cpu.brand_string"), "memsize": int(sysctl("hw.memsize")),
            "os": subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip()}


def elf_path(program):
    return CONTROL_ELF if program == CONTROL else f"{GUEST_REL}/{program[2:]}/guest-m.elf"


def guest_elfs(root, programs):
    return {elf_path(p): digest(root / elf_path(p)) for p in programs}


def source_dir(args, name):
    """Staging directory keyed by full SHA, so a different revision never reuses another's tree."""
    return args.out / "src" / dict(args.arm)[name]


def target_dir(args, sha):
    return args.out / "target" / sha


def binary_path(args, name):
    return args.out / "bin" / dict(args.arm)[name]


def stage_arm(args, name, sha):
    src = args.out / "src" / sha
    shutil.rmtree(src, ignore_errors=True)
    src.mkdir(parents=True)
    archive = subprocess.Popen(["git", "-C", str(args.repo), "archive", sha], stdout=subprocess.PIPE)
    subprocess.run(["tar", "-xf", "-", "-C", str(src)], stdin=archive.stdout, check=True)
    archive.stdout.close()
    if archive.wait():
        raise RuntimeError(f"git archive failed for {name}")
    return src


def build_arm(args, lock, name, sha):
    src = stage_arm(args, name, sha)
    toolchain = git(args.repo, "show", f"{sha}:rust-toolchain.toml", text=True)
    channel = re.search(r'^channel\s*=\s*"([^"]+)"', toolchain, re.M)
    env = dict(os.environ, CARGO_INCREMENTAL="0", RUSTFLAGS=args.rustflags,
               CARGO_TARGET_DIR=str(target_dir(args, sha)), CARGO_BUILD_JOBS="4")
    env["PATH"] = str(Path.home() / ".cargo/bin") + os.pathsep + env["PATH"]
    rustc = subprocess.check_output(["rustc", "-V"], cwd=src, env=env, text=True).strip()
    jsonl = args.out / f"build-{name}.jsonl"
    with lock, jsonl.open("w") as out, (args.out / f"build-{name}.log").open("w") as err:
        subprocess.run(BUILD_COMMAND, cwd=src, env=env, stdout=out, stderr=err, check=True)
    artifacts = [json.loads(line) for line in jsonl.read_text().splitlines() if line.startswith("{")]
    artifact = next(a for a in reversed(artifacts) if a.get("reason") == "compiler-artifact"
                    and a.get("target", {}).get("name") == "real_programs" and a.get("executable"))
    binary = args.out / "bin" / sha
    binary.parent.mkdir(exist_ok=True)
    shutil.copy2(artifact["executable"], binary)
    # `--elf` guests come from the harness checkout; the control ELF is the one this revision embeds.
    own_elfs = guest_elfs(src, args.programs)
    harness_elfs = {**own_elfs, **guest_elfs(args.repo, [p for p in args.programs if p != CONTROL])}
    return {"sha": sha, "rustc": rustc, "channel": channel[1] if channel else "unspecified",
            "profile": "bench (release)", "features": ["test-utils"], "rustflags": args.rustflags,
            "binary_sha256": digest(binary), "elfs": harness_elfs,
            "elfs_match_revision": own_elfs == harness_elfs}


def build(args):
    verify_revisions(args.repo, args.arm)
    args.out.mkdir(parents=True, exist_ok=True)
    lock = nullcontext() if args.paired else DirectoryLock(args.lock_dir, args.lane, args.lock_poll_s)
    revisions, arms = {}, {}
    for name, sha in args.arm:
        if sha not in revisions:
            revisions[sha] = build_arm(args, lock, name, sha)
        arms[name] = {**revisions[sha], "protocol": protocol(args, name)}
    binaries = [arm["binary_sha256"] for arm in revisions.values()]
    if len(set(binaries)) != len(binaries):
        raise RuntimeError("different revisions produced identical binaries; inspect build provenance")
    write(args.out / "builds.json", {"harness_head": git(args.repo, "rev-parse", "HEAD", text=True).strip(),
                                     "host": host_info(), "threads": args.threads, "arms": arms})


def cell_command(args, arm, program, iterations):
    configuration = "rv64i" if program == CONTROL else "rv64im"
    cell = f"real_programs/{program}@{configuration}"
    command = [TIME, "-l", binary_path(args, arm), cell]
    if protocol(args, arm) == "bitz":
        command += ["--bitz"]
    if program.startswith("m-"):
        command += ["--elf", args.repo / GUEST_REL / program[2:] / "guest-m.elf"]
    command += ["--iterations", iterations, "--threads", args.threads, "--samples", args.samples]
    return [str(part) for part in command]


def protocol(args, arm):
    return "bitz" if arm in getattr(args, "bitz_arm", ()) else "legacy"


def census(args, lock, program, size):
    """Iteration count whose decoded trace pads to 2^size, from the first arm's binary."""
    if program == "input-loop":
        return {"iterations": 2 ** (size - 3), "records": 0}
    binary = binary_path(args, args.arm[0][0])
    elf = args.repo / GUEST_REL / program[2:] / "guest-m.elf"

    def trace(iterations):
        with lock:
            text = subprocess.check_output([str(binary), "--m-census", program, str(elf),
                                            str(iterations), "2"], text=True)
        return json.loads(next(line for line in reversed(text.splitlines()) if line.startswith("{")))

    base = trace(8)
    iterations = max(1, int(0.55 * 2**size * 8 / base["cycles"]))
    for _ in range(8):
        found = trace(iterations)
        if found["log_T"] == size:
            return {"iterations": iterations,
                    "records": found["direct_live_records"] + found["general_live_records"]}
        iterations = max(1, int(iterations * 0.55 * 2**size / found["cycles"]))
    raise RuntimeError(f"census for {program} did not reach log T {size}")


def estimated_gib(size, records):
    """Conservative a priori peak from old-M profiles (about 0.00021 GiB per live record)."""
    return 0.5 + 0.6 * 2 ** (size - 20) + 0.00021 * records


def admit(size, records, cap_gib, previous):
    """Return a skip reason, or None. `previous` is (size, peak_rss_bytes) of the next smaller
    measured cell of this arm and program; peak memory is assumed to scale linearly with T."""
    need, basis = expected_gib(size, records, previous)
    if need > cap_gib:
        return f"estimated peak {need:.1f} GiB ({basis}) exceeds {cap_gib:g} GiB cap"
    return None


def expected_gib(size, records, previous):
    """Use a completed smaller measurement before the conservative initial model."""
    if previous is not None:
        return previous[1] / 2**30 * 2 ** (size - previous[0]), f"extrapolated from log T {previous[0]}"
    return estimated_gib(size, records), "a priori model"


HEADER = r"^sample (\S+) configuration=(\S+) threads=(\d+) iterations=(\d+) "


def parse_output(text, samples, expect):
    """Parse the bench's per-sample lines and the `time -l` footer.

    `expect` is {"context", "configuration", "threads", "iterations"} for the requested cell.
    Raises ValueError unless sample ids are exactly 0..samples-1 once each, every line names the
    requested workload, and proof digests are SHA-3 hex."""
    data = re.findall(HEADER + r".*?sample=(\d+) cycles=(\d+) log_T=(\d+) .*? "
                      r"proof_bytes=(?:Some\((\d+)\)|None) proof_sha3=(\S+) peak_requested_bytes=(\d+)",
                      text, re.M)
    phases = re.findall(HEADER + r"sample=(\d+) phase=([\w.]+) ms=([\d.]+)$", text, re.M)
    want = (expect["context"], expect["configuration"], str(expect["threads"]), str(expect["iterations"]))
    for row in data + phases:
        if tuple(row[:4]) != want:
            raise ValueError(f"sample line names {row[:4]}, requested {want}")
    expected_ids = [str(i) for i in range(samples)]
    prove = {row[4]: row[6] for row in phases if row[5] == "prove_total"}
    verify = {row[4]: row[6] for row in phases if row[5] == "verify"}
    ids = {"sample": sorted(row[4] for row in data), "prove_total": sorted(prove), "verify": sorted(verify)}
    counts = {"sample": len(data), "prove_total": sum(r[5] == "prove_total" for r in phases),
              "verify": sum(r[5] == "verify" for r in phases)}
    for kind, found in ids.items():
        if found != sorted(expected_ids) or counts[kind] != samples:
            raise ValueError(f"{kind} sample ids are not exactly 0..{samples - 1}")
    rss = re.search(r"^\s*(\d+)\s+maximum resident set size", text, re.M)
    wall = re.search(r"^\s*([\d.]+)\s+real", text, re.M)
    if not rss:
        raise ValueError("missing time -l footer")
    if len({row[5:9] for row in data}) != 1 or not data[0][7]:
        raise ValueError("samples disagree or lack proof bytes")
    if not HEX64.fullmatch(data[0][8]):
        raise ValueError(f"proof digest {data[0][8]!r} is not 64 hex digits")
    ordered = sorted(data, key=lambda row: int(row[4]))
    prove_ms = [float(prove[i]) for i in expected_ids]
    verify_ms = [float(verify[i]) for i in expected_ids]
    if not all(math.isfinite(v) and v > 0 for v in prove_ms + verify_ms):
        raise ValueError("nonpositive phase time")
    requested = [int(row[9]) for row in ordered]
    return {"iterations": int(expect["iterations"]), "cycles": int(ordered[0][5]),
            "log_T": int(ordered[0][6]), "proof_bytes": int(ordered[0][7]),
            "proof_sha3": ordered[0][8],
            "peak_requested_bytes": int(statistics.median(requested)),
            "peak_requested_bytes_max": max(requested), "peak_requested_bytes_samples": requested,
            "prove_ms": {"median": statistics.median(prove_ms), "samples": prove_ms},
            "verify_ms": {"median": statistics.median(verify_ms), "samples": verify_ms},
            "phases_ms": {phase: {"samples": [float(row[6]) for row in phases if row[5] == phase]}
                          for phase in sorted({row[5] for row in phases})},
            "peak_rss_bytes": int(rss[1]), "wall_s": float(wall[1]) if wall else None}


def measure_cell(args, lock, arm, program, size, iterations, label):
    command = cell_command(args, arm, program, iterations)
    env = dict(os.environ, RAYON_NUM_THREADS=str(args.threads), **ALLOCATOR)
    log = args.out / "runs" / f"{label}.log"
    deadline = time.monotonic() + args.load_timeout_s
    for attempt in range(2):
        while True:
            with lock:
                before = os.getloadavg()[0]
                if before < args.max_start_load:
                    with log.open("w") as handle:
                        handle.write("COMMAND " + json.dumps(command) + "\n")
                        handle.flush()
                        code = subprocess.run(command, cwd=source_dir(args, arm), env=env,
                                              stdout=handle, stderr=subprocess.STDOUT).returncode
                    after = os.getloadavg()[0]
                    break
            if time.monotonic() > deadline:
                return {"status": "failed", "reason": f"load stayed above {args.max_start_load:g}"}
            time.sleep(30)
        # One rerun at most, only for an end load that distorted the sample.
        if after <= args.max_end_load or attempt:
            break
    if code:
        return {"status": "failed", "reason": f"exit code {code}; see {log.name}", "load_before": before,
                "load_after": after}
    try:
        expect = {"context": f"real_programs/{program}",
                  "configuration": "rv64i" if program == CONTROL else "rv64im",
                  "threads": args.threads, "iterations": iterations}
        parsed = parse_output(log.read_text(), args.samples, expect)
    except ValueError as error:
        return {"status": "failed", "reason": f"{error}; see {log.name}"}
    note = "end load above cap after rerun" if after > args.max_end_load else ""
    return {"status": "ok", **parsed, "load_before": before, "load_after": after, "log": log.name,
            "note": note}


def verify_artifacts(args, builds):
    """Rehash every selected binary and ELF against builds.json before any census or timing."""
    for name, sha in args.arm:
        arm = builds["arms"].get(name)
        if arm is None or arm["sha"] != sha:
            raise RuntimeError(f"builds.json does not match --arm {name}={sha}; rebuild")
        if arm.get("protocol", "legacy") != protocol(args, name):
            raise RuntimeError(f"arm {name}: protocol differs from builds.json; rebuild")
        if digest(binary_path(args, name)) != arm["binary_sha256"]:
            raise RuntimeError(f"arm {name}: binary differs from builds.json; rebuild")
        for program in args.programs:
            path = elf_path(program)
            recorded = arm["elfs"].get(path)
            if recorded is None:
                raise RuntimeError(f"arm {name}: no recorded digest for {program}; rebuild with it")
            root = source_dir(args, name) if program == CONTROL else args.repo
            if digest(root / path) != recorded:
                raise RuntimeError(f"arm {name}: {path} differs from builds.json; rebuild")
    if CONTROL in args.programs:
        for group in args.same_wire:
            if len({builds["arms"][n]["elfs"][CONTROL_ELF] for n in group}) != 1:
                raise RuntimeError(f"--same-wire arms {group} embed different control ELFs")


def run(args):
    if args.paired:
        import pairs
        return pairs.run(args)
    builds = json.loads((args.out / "builds.json").read_text())
    verify_revisions(args.repo, args.arm)
    if builds["threads"] != args.threads:
        raise RuntimeError("builds.json was recorded with a different thread count")
    verify_artifacts(args, builds)
    (args.out / "runs").mkdir(exist_ok=True)
    lock = DirectoryLock(args.lock_dir, args.lane, args.lock_poll_s)
    cells, last = [], {}
    for program in args.programs:
        for size in args.sizes:
            work = census(args, lock, program, size)
            for arm, _ in (args.arm if size % 4 else reversed(args.arm)):
                key = (arm, program)
                head = {"arm": arm, "program": program, "size": size,
                        "iterations": work["iterations"], "records": work["records"]}
                skip = None
                if key in last and last[key]["status"] != "ok":
                    skip = f"log T {last[key]['size']} was {last[key]['status']}"
                    skip = skip if last[key]["status"] == "skipped" else skip + ": " + last[key]["reason"]
                else:
                    skip = admit(size, work["records"], args.mem_cap_gib,
                                 (last[key]["size"], last[key]["peak_rss_bytes"]) if key in last else None)
                if skip:
                    result = {"status": "skipped", "reason": skip}
                else:
                    label = f"{program}-t{size}-{arm}"
                    result = measure_cell(args, lock, arm, program, size, work["iterations"], label)
                    if result["status"] == "ok" and result["log_T"] != size:
                        result = {"status": "failed", "reason": f"proof log T {result['log_T']} != {size}"}
                cell = {**head, **result}
                cells.append(cell)
                last[key] = {"size": size, **cell}
    check_consistency(cells)
    check_same_wire(cells, args.same_wire)
    result = {"schema_version": report.SCHEMA_VERSION, "harness_head": builds["harness_head"],
              "host": builds["host"], "threads": args.threads, "samples": args.samples,
              "allocator": ALLOCATOR, "arms": builds["arms"], "cells": cells}
    errors = report.validate_result(result)
    if errors:
        raise RuntimeError("result schema: " + "; ".join(errors))
    write(args.out / "result.json", result)
    (args.out / "result.md").write_text(report.render_markdown(result))
    return 1 if any(c["status"] == "failed" for c in cells) else 0


def check_consistency(cells):
    """Arms run the same ELF and iterations, so cycles must agree; mark disagreeing cells."""
    seen = {}
    for cell in cells:
        if cell["status"] != "ok":
            continue
        first = seen.setdefault((cell["program"], cell["size"]), cell)
        if cell["cycles"] != first["cycles"]:
            cell["note"] = (cell.get("note", "") + f" cycles differ from {first['arm']}").strip()


def check_same_wire(cells, groups):
    """Arms declared to share a wire format must produce identical input-loop proofs."""
    for group in groups:
        reference = {}
        for cell in cells:
            if cell["program"] != CONTROL or cell["arm"] not in group or cell["status"] != "ok":
                continue
            first = reference.setdefault(cell["size"], cell)
            if (cell["proof_sha3"], cell["proof_bytes"]) != (first["proof_sha3"], first["proof_bytes"]):
                cell.update(status="failed", reason=f"control proof differs from {first['arm']} "
                            f"in same-wire group {','.join(group)}")


def report_action(args):
    stem = "profiles-result" if args.profiles else "result"
    result = json.loads((args.out / f"{stem}.json").read_text())
    render = report.render_stress if result.get("schema") in ("block-stress-v1", "block-stress-v2") else report.render_markdown
    (args.out / f"{stem}.md").write_text(render(result))


def stress_blocks(paths):
    blocks = []
    for path in paths:
        descriptor = path.resolve()
        value = json.loads(descriptor.read_text())
        if not all(key in value for key in ("number", "input", "expected", "gas", "txs")):
            raise ValueError(f"{descriptor}: expected number,input,expected,gas,txs")
        if any(type(value[key]) is not int or value[key] < (1 if key != "txs" else 0)
               for key in ("number", "gas", "txs")):
            raise ValueError(f"{descriptor}: invalid block metadata")
        for key in ("input", "expected"):
            value[key] = str((descriptor.parent / value[key]).resolve())
            value[key + "_sha256"] = digest(value[key])
        if Path(value["expected"]).stat().st_size != 72:
            raise ValueError(f"{descriptor}: expected output must contain 72 bytes")
        value["descriptor"] = str(descriptor)
        blocks.append(value)
    if len({block["number"] for block in blocks}) != len(blocks):
        raise ValueError("duplicate block number")
    return blocks


def parse_block_samples(text, samples, size, index, protocol, threads):
    """Accept only the requested complete set of verified isolated chunk receipts."""
    rows = [json.loads(line) for line in text.splitlines() if line.startswith("{")]
    chunks = [row for row in rows if row.get("kind") == "chunk_sample"]
    totals = [row for row in rows if row.get("kind") == "sample_total"]
    catalogues = [row for row in rows if row.get("kind") == "m_opcode_catalogue"]
    if len(catalogues) > 1:
        raise ValueError("duplicate canonical M opcode catalogue")
    classes = catalogues[0].get("classes") if catalogues else None
    if catalogues and (not isinstance(classes, list) or not classes
                       or any(type(name) is not str or not name for name in classes)
                       or len(set(classes)) != len(classes)):
        raise ValueError("invalid canonical M opcode catalogue")
    catalogue = frozenset(classes) if classes is not None else None
    if protocol == "staged" and catalogue is None:
        raise ValueError("staged receipts require the canonical M opcode catalogue")
    if len(chunks) != samples or sorted(row.get("sample", -1) for row in chunks) != list(range(samples)):
        raise ValueError("chunk sample ids are not exactly the requested samples")
    if len(totals) != 1 or totals[0].get("isolated_chunk_proofs_verified") is not True:
        raise ValueError("missing verified isolated sample total")
    if totals[0].get("join_verified") is not False:
        raise ValueError("isolated samples must not claim a verified join")
    if type(totals[0].get("samples")) is not int or totals[0]["samples"] != samples:
        raise ValueError("sample total count differs from requested proofs")
    if protocol not in ("staged", "legacy") or totals[0].get("protocol") != protocol:
        raise ValueError("sample total protocol differs from request")
    chunks.sort(key=lambda row: row["sample"])
    for row in chunks:
        if any(type(row.get(key)) is not int for key in (
                "sample", "index", "log_T", "proof_bytes", "native_proof_bytes", "integer_proof_bytes",
                "peak_rss_bytes", "threads")):
            raise ValueError("chunk dimensions, sizes and sample ids must be integers")
        if row.get("protocol") != protocol or row["threads"] != threads:
            raise ValueError("chunk protocol or worker count differs from request")
        if (row["native_proof_bytes"] <= 0 or row["integer_proof_bytes"] < 0
                or row["native_proof_bytes"] + row["integer_proof_bytes"] != row["proof_bytes"]):
            raise ValueError("chunk section lengths do not match total proof bytes")
        if protocol == "staged" and row["integer_proof_bytes"] == 0:
            raise ValueError("staged chunk lacks an integer proof section")
        if protocol == "legacy" and row["integer_proof_bytes"] != 0:
            raise ValueError("legacy chunk carries a staged integer proof section")
        if (row.get("index"), row.get("log_T"), row.get("configuration")) != (
                index, size, "rv64im_zicclsm_xkeccak"):
            raise ValueError("chunk sample names another window or configuration")
        if row.get("receipt_verified") is not True or row.get("join_verified") is not False:
            raise ValueError("chunk receipt is unverified or claims a join")
        if not HEX64.fullmatch(str(row.get("proof_sha3"))):
            raise ValueError("invalid chunk proof digest")
        for key in ("proof_s", "verify_s", "proof_bytes", "peak_rss_bytes"):
            if type(row.get(key)) not in (int, float) or not math.isfinite(row[key]) or row[key] <= 0:
                raise ValueError(f"invalid chunk {key}")
        if type(row.get("decode_s")) not in (int, float) or not math.isfinite(row["decode_s"]) or row["decode_s"] < 0:
            raise ValueError("missing or invalid separate chunk decode_s")
        for key in ("stages", "spans", "producer_spans"):
            phases = row.get(key, {})
            if (not isinstance(phases, dict)
                    or any(type(n) not in (int, float) or not math.isfinite(n) or n < 0
                           for n in phases.values())):
                raise ValueError(f"invalid chunk {key}")
        counts = row.get("m_counts")
        if counts is None:
            if protocol == "staged":
                raise ValueError("staged receipt lacks an M census")
        elif (not isinstance(counts, dict) or catalogue is None or set(counts) != catalogue
              or any(type(n) is not int or n < 0 for n in counts.values())):
            raise ValueError("M census must contain exactly the canonical classes with integer counts")
    if len({(row["proof_sha3"], row["proof_bytes"], row["native_proof_bytes"], row["integer_proof_bytes"])
            for row in chunks}) != 1:
        raise ValueError("repeated window proofs differ")
    counts = chunks[0].get("m_counts")
    if any(row.get("m_counts") != counts for row in chunks):
        raise ValueError("M record census differs between samples")
    phase_maps = {"stage": "stages", "span": "spans", "producer": "producer_spans"}
    phases = {(prefix, key) for row in chunks for prefix, field in phase_maps.items()
              for key in row.get(field, {})}
    rss = [int(row["peak_rss_bytes"]) for row in chunks]
    footer = re.search(r"^\s*(\d+)\s+maximum resident set size", text, re.M)
    if not footer:
        raise ValueError("missing time -l footer")
    rss[-1] = max(rss[-1], int(footer[1]))
    return {"prove_s": report.stats([row["proof_s"] for row in chunks]),
            "decode_s": report.stats([row["decode_s"] for row in chunks]),
            "verify_s": report.stats([row["verify_s"] for row in chunks]),
            "verification_timing": "separate-decode-v1",
            "proof_bytes": int(chunks[0]["proof_bytes"]),
            "proof_bytes_stats": report.stats([row["proof_bytes"] for row in chunks]),
            "proof_sha3": chunks[0]["proof_sha3"], "peak_rss": report.stats(rss),
            "peak_rss_bytes": max(rss), "m_counts": counts, "m_catalogue": classes,
            "records": sum(counts.values()) if counts is not None else None,
            "phase_s": {f"{prefix}.{key}": report.stats([
                row.get(phase_maps[prefix], {}).get(key, 0) for row in chunks])
                for prefix, key in sorted(phases)}, "raw_samples": chunks, "sample_total": totals[0],
            "allocation_peaks": [row for row in rows if row.get("kind") == "allocation_peak"],
            "rss_scope": "process cumulative high-water observations; proofs share preprocessing",
            "proof_scope": "isolated chunk", "join_verified": False}


def stress_environment():
    env = dict(os.environ, **ALLOCATOR)
    env.pop("RAYON_NUM_THREADS", None)
    return env


def stress_thread_policy(threads):
    return "all cores" if threads == (os.cpu_count() or 1) else "fixed threads"


def fresh_trace(path):
    if path.exists():
        raise ValueError(f"Perfetto output path already exists: {path}")


def stress_process(args, command, label, need_gib):
    """Run one built benchmark under the shared lock with a process-group RSS budget."""
    probe_started = time.monotonic()
    processes = subprocess.check_output(["ps", "-axo", "comm="], text=True)
    compiling = any(Path(line.strip()).name == "rustc" for line in processes.splitlines())
    compilation_probe_s = time.monotonic() - probe_started
    env = stress_environment()
    env["BENCHLOCK_NEED_GIB"] = str(need_gib)
    full = [str(args.lock_command), "--wait-quiet", "--", TIME, "-l", *map(str, command)]
    log = args.out / "runs" / f"{label}.log"
    before, peak, stopped = os.getloadavg()[0], 0, None
    started = time.monotonic()
    with log.open("w") as handle:
        handle.write("COMMAND " + json.dumps(full) + "\n")
        handle.flush()
        child = subprocess.Popen(full, cwd=args.repo, env=env, stdout=handle,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while child.poll() is None:
                listing = subprocess.check_output(["ps", "-axo", "pgid=,rss="], text=True)
                rss = sum(int(row[1]) for line in listing.splitlines()
                          if len(row := line.split()) == 2 and int(row[0]) == child.pid) * 1024
                peak = max(peak, rss)
                if rss > args.mem_cap_gib * 2**30:
                    stopped = f"owned process group exceeded {args.mem_cap_gib:g} GiB RSS budget"
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                    break
                time.sleep(0.5)
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
            code = child.wait()
    text = log.read_text()
    lock_lines = [line for line in text.splitlines() if line.startswith(f"{args.lock_command.name}:")]
    measurement = {"command": full, "exit_code": code, "log": str(log),
                   "thread_policy": stress_thread_policy(args.threads), "threads": args.threads,
                   "BENCHLOCK_NEED_GIB": need_gib, "rss_budget_gib": args.mem_cap_gib,
                   "monitored_group_peak_rss_bytes": peak, "elapsed_s": time.monotonic() - started,
                   "load_before": before, "load_after": os.getloadavg()[0],
                   "compilation_probe_s": compilation_probe_s, "compiling_before_lock": compiling,
                   "lock_lines": lock_lines, "resource_stop": stopped,
                   "RAYON_NUM_THREADS": env.get("RAYON_NUM_THREADS"),
                   "allocator_env": {key: value for key, value in env.items()
                                     if key.startswith(("Malloc", "MALLOC_", "JEMALLOC_"))}}
    write(log.with_suffix(".command.json"), measurement)
    if not code and not any("compiling=" in line for line in lock_lines):
        return text, {"status": "failed", "reason": "missing lock admission record", "measurement": measurement}
    if stopped or code:
        return text, {"status": "skipped" if stopped else "failed",
                      "reason": stopped or f"exit code {code}; see {log.name}",
                      "measurement": measurement}
    return text, {"status": "ok", "measurement": measurement}


def stress_control(args, size, need):
    parsed, measurements, traces = [], [], []
    iterations = 2 ** (size - 3)
    for sample in range(args.samples):
        label = f"control-t{size}-s{sample}"
        trace = args.out / "runs" / f"{label}.trace.json"
        fresh_trace(trace)
        command = [args.binary, "real_programs/input-loop@rv64i", "--iterations", iterations,
                   "--threads", args.threads, "--samples", 1, "--chrome-trace", trace]
        text, result = stress_process(args, command, label, need)
        if result["status"] != "ok":
            return result
        row = parse_output(text, 1, {"context": "real_programs/input-loop", "configuration": "rv64i",
                                    "threads": args.threads, "iterations": iterations})
        if row["log_T"] != size:
            raise ValueError("control trace size differs")
        check_trace(trace)
        decode = row["phases_ms"].get("decode", {}).get("samples", [])
        if len(decode) != 1 or not math.isfinite(decode[0]) or decode[0] < 0:
            raise ValueError("control lacks a separate decode phase")
        parsed.append(row)
        measurements.append(result["measurement"])
        traces.append(str(trace))
    if len({(r["proof_sha3"], r["proof_bytes"]) for r in parsed}) != 1:
        raise ValueError("repeated M-free control proofs differ")
    phases = sorted({key for row in parsed for key in row["phases_ms"]})
    return {"status": "ok", "prove_s": report.stats([r["prove_ms"]["median"] / 1000 for r in parsed]),
            "decode_s": report.stats([r["phases_ms"]["decode"]["samples"][0] / 1000 for r in parsed]),
            "verify_s": report.stats([r["verify_ms"]["median"] / 1000 for r in parsed]),
            "verification_timing": "separate-decode-v1",
            "proof_bytes": parsed[0]["proof_bytes"], "proof_sha3": parsed[0]["proof_sha3"],
            "proof_bytes_stats": report.stats([r["proof_bytes"] for r in parsed]),
            "peak_rss": report.stats([r["peak_rss_bytes"] for r in parsed]),
            "peak_rss_bytes": max(r["peak_rss_bytes"] for r in parsed),
            "phase_s": {key: report.stats([r["phases_ms"][key]["samples"][0] / 1000 for r in parsed])
                        for key in phases}, "measurements": measurements, "traces": traces,
            "records": 0, "proof_scope": "complete input-loop", "join_verified": False}


def require_lock_command(args):
    if args.lock_command is None:
        raise SystemExit(f"{args.action} needs --lock-command or $BENCHLOCK")


def stress(args):
    require_lock_command(args)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "runs").mkdir(exist_ok=True)
    blocks = stress_blocks(args.block)
    files = [args.binary, args.block_binary, args.elf, args.lock_command,
             *[Path(b[k]) for b in blocks for k in ("descriptor", "input", "expected")]]
    artifacts = {str(path.resolve()): digest(path) for path in files}
    result = {"schema": "block-stress-v2", "harness_head": git(args.repo, "rev-parse", "HEAD", text=True).strip(),
              "host": host_info(), "thread_policy": stress_thread_policy(args.threads), "threads": args.threads,
              "samples": args.samples, "protocol": args.block_protocol, "blocks": blocks,
              "allocator_env": {key: value for key, value in stress_environment().items()
                                if key.startswith(("Malloc", "MALLOC_", "JEMALLOC_"))},
              "artifacts": artifacts, "rss_budget_gib": args.mem_cap_gib, "cells": []}
    previous, successful = {}, {}
    for size in args.sizes:
        for block in [None, *blocks]:
            key = "control" if block is None else str(block["number"])
            head = {"program": key, "size": size, "index": None if block is None else args.chunk_index}
            last = previous.get(key)
            measured = successful.get(key)
            need = (measured["peak_rss_bytes"] / 2**30 * 2 ** (size - measured["size"])
                    if measured else args.initial_need_gib)
            if last and last["status"] != "ok":
                cell = {"status": "skipped", "reason": f"log T {last['size']} was {last['status']}"}
            elif need > args.mem_cap_gib:
                cell = {"status": "skipped", "reason": f"extrapolated peak {need:.2f} GiB exceeds {args.mem_cap_gib:g} GiB"}
            else:
                for path, sha in artifacts.items():
                    if digest(path) != sha:
                        raise RuntimeError(f"artifact changed during stress run: {path}")
                try:
                    if block is None:
                        cell = stress_control(args, size, need)
                    else:
                        label = f"block-{key}-t{size}-c{args.chunk_index}"
                        trace = args.out / "runs" / f"{label}.trace.json"
                        fresh_trace(trace)
                        command = [args.block_binary, "--stream", "--guest", "jeth", "--elf", args.elf,
                                   "--input-bin", block["input"], "--expected-output", block["expected"],
                                   "--keccak", "--configuration", "rv64im_zicclsm", "--threads", args.threads,
                                   "--family-protocol", args.block_protocol, "--prefix", "--samples", args.samples,
                                   "--sample-chunks", args.chunk_index,
                                   "--chunks", args.chunk_index + 1, "--log-t", size,
                                   "--memory-spans",
                                   "--chrome-trace", trace]
                        text, cell = stress_process(args, command, label, need)
                        if cell["status"] == "ok":
                            cell.update(parse_block_samples(text, args.samples, size, args.chunk_index,
                                                            args.block_protocol, args.threads))
                            check_trace(trace)
                            cell["traces"] = [str(trace)]
                except (ValueError, KeyError, TypeError, OSError) as error:
                    cell = {"status": "failed", "reason": str(error)}
            cell = {**head, **cell}
            result["cells"].append(cell)
            previous[key] = cell
            if cell["status"] == "ok":
                successful[key] = cell
            write(args.out / "result.json", result)
            (args.out / "result.md").write_text(report.render_stress(result))
    return 1 if any(c["status"] == "failed" for c in result["cells"]) else 0


def main(argv=None):
    args = parse_args(argv)
    action = {"build": build, "run": run, "report": report_action, "stress": stress}[args.action]
    raise SystemExit(action(args) or 0)


if __name__ == "__main__":
    main()
