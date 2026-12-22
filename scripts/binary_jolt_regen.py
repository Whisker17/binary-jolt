#!/usr/bin/env python3
"""Regenerate one Binary Jolt fixture stage from its manifest.

Generators run in a synchronized copy of the checkout (REGEN_ROOT) and must put
their final files at their repository-relative paths under REGEN_OUT.
REGEN_SOURCE names the original checkout. REGEN_INPUTS locates pinned
external inputs independently of the checkout. Without an input directory,
the CPU stage can unpack the bundled block inputs and the guest stage can
rebuild a missing SDK archive from the pinned Git commit.

Use --write cpu to regenerate the MUL schedule and continuation proof
vectors, or --check cpu to compare them with the manifest. CPU writers run
without .git, so the continuation recipe passes its capture revision explicitly.
"""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import fcntl
from fnmatch import fnmatchcase
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

if __package__:
    from .binary_jolt_format import format_epoch
else:
    from binary_jolt_format import format_epoch


MANIFEST = Path("scripts/binary-jolt-epoch-artifacts.json")
STAGES = ("cpu", "guests", "keys", "frames")
EXTERNAL = "$REGEN_INPUTS/"
SHAPE_PLAN = PurePosixPath("shape-inputs/block-26437503-plan.json")
SHAPE_GUEST = PurePosixPath("shape-inputs/jeth-guest-c040eb49.elf")
SHAPE_ARCHIVE = PurePosixPath(f"{SHAPE_GUEST}.xz")
SHAPE_GUEST_BYTES = 34_174_472


def relative_path(value):
    if not isinstance(value, str) or not value or "\\" in value or "\0" in value:
        raise ValueError(f"invalid relative path {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or ".." in path.parts or path.as_posix() != value:
        raise ValueError(f"invalid relative path {value!r}")
    return path


def digest(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"invalid SHA-256 {value!r}")
    return value


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class Artifact:
    path: PurePosixPath
    stage: str
    generator: str
    sha256: str
    unchanged: bool = False

    @classmethod
    def read(cls, row):
        path = relative_path(row.get("path"))
        stage = row.get("stage")
        generator = row.get("generator")
        unchanged = row.get("unchanged", False)
        if stage not in (*STAGES, "frozen"):
            raise ValueError(f"{path}: unknown stage {stage!r}")
        if not isinstance(generator, str) or not generator.strip():
            raise ValueError(f"{path}: missing generator")
        frozen = generator.startswith("frozen: ")
        if frozen != (stage == "frozen") or (frozen and not generator[8:].strip()):
            raise ValueError(f"{path}: frozen artifacts require a frozen reason")
        if not isinstance(unchanged, bool):
            raise ValueError(f"{path}: unchanged must be a Boolean")
        return cls(path, stage, generator, digest(row.get("sha256")), unchanged)


@dataclass(frozen=True)
class Input:
    path: PurePosixPath
    sha256: str
    stages: tuple[str, ...]
    external: bool

    @classmethod
    def read(cls, row):
        value = row.get("path")
        external = isinstance(value, str) and value.startswith(EXTERNAL)
        path = relative_path(value.removeprefix(EXTERNAL) if external else value)
        if "stage" in row and "stages" in row:
            raise ValueError(f"{path}: use either stage or stages")
        stages = [row["stage"]] if "stage" in row else row.get("stages", list(STAGES))
        if not isinstance(stages, list) or not stages or any(s not in STAGES for s in stages):
            raise ValueError(f"{path}: invalid input stages {stages!r}")
        return cls(path, digest(row.get("sha256")), tuple(stages), external)


def read_rows(document, key, parse):
    rows = document.get(key)
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"manifest {key} must be an array of objects")
    return tuple(parse(row) for row in rows)


@dataclass
class Manifest:
    document: dict
    artifacts: tuple[Artifact, ...]
    inputs: tuple[Input, ...]

    @classmethod
    def read(cls, path):
        document = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(document, dict):
            raise ValueError("manifest must be an object")
        epoch = document.get("format_epoch")
        if type(epoch) is not int or not 0 <= epoch < 2**32:
            raise ValueError("manifest format_epoch must be a u32")
        base = document.get("base")
        if not isinstance(base, str) or not re.fullmatch(r"[0-9a-f]{40}", base):
            raise ValueError("manifest base must be a full commit SHA")
        toolchains = document.get("toolchains")
        if not isinstance(toolchains, dict) or any(
            not isinstance(toolchains.get(key), str) or not toolchains[key].strip()
            for key in ("host_rustc", "guest_rustc", "objdump")
        ):
            raise ValueError("manifest needs host_rustc, guest_rustc and objdump versions")
        artifacts = read_rows(document, "artifacts", Artifact.read)
        inputs = read_rows(document, "inputs", Input.read)
        if len({artifact.path for artifact in artifacts}) != len(artifacts):
            raise ValueError("manifest contains duplicate artifact paths")
        if len({(item.path, item.external) for item in inputs}) != len(inputs):
            raise ValueError("manifest contains duplicate input paths")
        return cls(document, artifacts, inputs)

    def select(self, stage, pattern="*"):
        if stage not in STAGES:
            raise ValueError(f"unknown stage {stage!r}")
        selected = tuple(
            artifact for artifact in self.artifacts
            if artifact.stage == stage and fnmatchcase(artifact.path.as_posix(), pattern)
        )
        if not selected and (pattern != "*" or stage in ("cpu", "guests")):
            raise ValueError(f"stage {stage} has no artifacts matching {pattern!r}")
        return selected


def verify_digest(path, expected):
    actual = file_digest(path)
    if actual != expected:
        raise ValueError(f"{path}: expected SHA-256 {expected}, got {actual}")


def _escape_rsync_wildcard(value):
    return re.sub(r"([\\*?\[\]])", r"\\\1", value)


def _rsync_exclude_exact(rel_path):
    if any(ch in rel_path for ch in "*?["):
        return f"--exclude=/{_escape_rsync_wildcard(rel_path)}"
    return f"--exclude=/{rel_path}"


def _disk_name(path):
    if not os.path.lexists(path):
        return path.name
    try:
        target_stat = os.lstat(path)
        with os.scandir(path.parent) as entries:
            for entry in entries:
                if entry.name == path.name:
                    return entry.name
                try:
                    if os.path.samestat(entry.stat(follow_symlinks=False), target_stat):
                        return entry.name
                except OSError:
                    continue
    except OSError:
        pass
    return path.name


def _relative_on_fs(base, candidate):
    """Return candidate's POSIX path relative to base using on-disk names, or None."""
    base_res = base.resolve()
    cand_res = candidate.resolve()
    if not base_res.exists():
        if cand_res.is_relative_to(base_res):
            return cand_res.relative_to(base_res).as_posix()
        return None
    tail = []
    cur = cand_res
    while True:
        if cur.exists():
            try:
                if os.path.samefile(cur, base_res):
                    return PurePosixPath(*reversed(tail)).as_posix() if tail else "."
            except OSError:
                pass
        if cur.parent == cur:
            return None
        tail.append(_disk_name(cur))
        cur = cur.parent


def _signal_group(pgid, signum):
    try:
        os.killpg(pgid, signum)
    except ProcessLookupError:
        return False
    except PermissionError:
        if sys.platform != "darwin":
            raise
        # Darwin returns EPERM when the group contains only unreaped zombies.
        members = subprocess.check_output(["ps", "-axo", "pgid=,state="], text=True)
        for line in members.splitlines():
            fields = line.split()
            if len(fields) != 2:
                continue
            group, state = fields
            if group == str(pgid) and not state.startswith("Z"):
                raise
        return False
    return True


def _terminate_group(proc, grace=5.0):
    pgid = proc.pid
    prev_term = signal.signal(signal.SIGTERM, signal.SIG_IGN)
    prev_int = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        _signal_group(pgid, signal.SIGTERM)
        deadline = time.monotonic() + grace
        while True:
            if proc.returncode is None:
                proc.poll()
            if proc.returncode is not None and not _signal_group(pgid, 0):
                return
            if time.monotonic() >= deadline:
                break
            time.sleep(0.05)
        _signal_group(pgid, signal.SIGKILL)
        while True:
            if proc.returncode is None:
                proc.poll()
            if proc.returncode is not None and not _signal_group(pgid, 0):
                return
            time.sleep(0.05)
    finally:
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)


def _run_locked(argv, *, cwd=None, env=None, lock_fd=None, grace=5.0):
    pass_fds = (lock_fd,) if lock_fd is not None else ()
    caught = []

    def _defer(signum, _frame):
        caught.append(signum)

    prev_term = signal.signal(signal.SIGTERM, _defer)
    prev_int = signal.signal(signal.SIGINT, _defer)
    proc = None
    try:
        proc = subprocess.Popen(argv, cwd=cwd, env=env, start_new_session=True, pass_fds=pass_fds)
    finally:
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)
        if proc is None and caught:
            if signal.SIGINT in caught:
                raise KeyboardInterrupt
            raise SystemExit(143)
    try:
        if caught:
            if signal.SIGINT in caught:
                raise KeyboardInterrupt
            raise SystemExit(143)
        rc = proc.wait()
    finally:
        if proc.returncode is None or _signal_group(proc.pid, 0):
            _terminate_group(proc, grace=grace)
    if rc != 0:
        raise subprocess.CalledProcessError(rc, argv)


def _sync_git(root, staged, excluded):
    """Keep local edits and untracked inputs. Never link a writer to the working tree."""
    listing = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=root
    )
    files = set()
    for name in os.fsdecode(listing).split("\0"):
        if not name or (excluded and (name == excluded or name.startswith(excluded + "/"))):
            continue
        if {".git", "target", "__pycache__"}.isdisjoint(name.split("/")):
            files.add(name)
    # Remove stale files (including generator scratch) before creating any parents.
    for directory, dirs, names in os.walk(staged, topdown=False):
        for name in names + dirs:
            path = Path(directory) / name
            rel = path.relative_to(staged).as_posix()
            if path.is_symlink() or name in names:
                if rel not in files or not os.path.lexists(root / rel):
                    path.unlink()
            elif rel in files or not (root / rel).is_dir():
                shutil.rmtree(path)
    for rel in files:
        src, dst = root / rel, staged / rel
        if not os.path.lexists(src):
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_symlink():
            target = os.readlink(src)
            if not dst.is_symlink() or os.readlink(dst) != target:
                dst.unlink(missing_ok=True)
                dst.symlink_to(target)
            continue
        if dst.is_symlink():
            dst.unlink()
        # Equal sizes and timestamps can hide edits on either side within one clock tick.
        if not dst.exists() or file_digest(src) != file_digest(dst):
            shutil.copy(src, dst)
        elif src.stat().st_mode != dst.stat().st_mode:
            shutil.copymode(src, dst)


# The manifest retains standalone recipes, including the pinned capture revision,
# external input paths, independent Python checks and publication commands.
_NEXT = "cargo nextest run --locked --cargo-profile ci -p binary-jolt-"
_REST = _NEXT + "prover --features test-utils --test rest --run-ignored only --no-tests=fail "
_LIB = " --features test-utils --lib --run-ignored only "
_RUN = "cargo run --locked --profile ci -p binary-jolt-"
CPU_WRITERS = {
    _NEXT + "verifier" + _LIB + "--no-tests=fail -E 'test(=admission::descriptor::tests::write_generated_mul_schedule)'": "mul",
    _NEXT + "verifier" + _LIB + "--no-tests=fail -E 'test(=admission::descriptor::tests::write_registration_vectors)'": "registration",
    _REST + "-E 'test(=bitz::staged::continuations::budgeted::generate_budgeted_integer_continuation_vectors) "
            "| test(=bitz::staged::determinism::generate_late_integer_sha3_proof_vectors)'": "continuations",
    "python3 -I scripts/binary_jolt_bitz_planner_vectors.py --write": "bitz",
    'bash scripts/binary_jolt_family_level_inputs.sh --write "$REGEN_OUT/crates/binary-jolt-planner/data/family-level-inputs.json" "$REGEN_OUT/crates/binary-jolt-verifier/src/admission/descriptor/soundness_generated.rs"': "family",
    "python3 -B scripts/binary_jolt_transcript_policy.py --write": "transcript",
    _RUN + "prover --features test-utils --example generate_digest_fixture -- crates/binary-jolt-prover/tests/vectors": "digest",
    _NEXT + "verifier" + _LIB + "-E 'test(=public::routes::template::generate::write_lane_route_templates)'": "routes",
    "cargo nextest run --locked -p binary-jolt-isa --test golden -E 'test(=committed_elf_decode_digests)'": "decode",
    _NEXT + "prover" + _LIB + "--no-tests=fail -E 'test(=continuation::fit::tests::export_production_shape_inputs)'": "shapes",
    _RUN + "planner --features test-utils --bin gen_verifier_data -- --stage catalogue --write": "catalogue",
}


def bootstrap_cpu(manifest, root, staged, commands):
    if __package__:
        from .binary_jolt_bitz_planner_vectors import prepare_tables
    else:
        from binary_jolt_bitz_planner_vectors import prepare_tables

    # The verifier test needs session vectors. The prover test also embeds
    # the MUL schedule and digest fixtures. Run their independent recipes first.
    order = ("session_vectors.json", "generated_mul_schedule.rs", "digest_vectors.json", "wire-sha3.bin")
    # The verifier embeds these inputs even in their own writers.
    embedded = {"lane_routes.bin", "soundness_generated.rs", "block-key.bin", "registration_descriptor.json"}
    early = {}
    for artifact in manifest.select("cpu"):
        path = staged / artifact.path
        name = path.name
        if name == "tables.rs":
            prepare_tables(path)
        elif name in order and artifact.generator in commands and not path.is_file():
            early[name] = artifact.generator
        elif (name in embedded or name in order) and not path.is_file():
            # Only seed the scratch checkout. Every selected writer still runs.
            data = subprocess.check_output(["git", "show", f"HEAD:{artifact.path}"], cwd=root)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            verify_digest(path, artifact.sha256)
    standalone = dict.fromkeys(early[name] for name in order if name in early)
    for command in standalone:
        del commands[command]
    return list(standalone)


def cpu_commands(commands, env, temporary):
    setup, tasks, finish = [], [], []
    for command in commands:
        lines = command.splitlines()
        for i, line in enumerate(lines):
            assignments, _, action = line.rpartition(" cargo ")
            if assignments:
                if not re.fullmatch(r'(?:[A-Z_]+=(?:"[^"]*"|[a-z0-9]+) *)+', assignments):
                    return list(commands)
                action = "cargo " + action
            task = CPU_WRITERS.get(action)
            if task:
                tasks.append(task)
                setup.extend(lines[:i])
                if assignments:
                    setup.append("export " + assignments)
                if task == "catalogue":
                    env["REGEN_CATALOGUE"] = action
                for step in lines[i + 1:]:
                    if task == "mul" and step.startswith("cp "):
                        step = "cmp -s " + step[3:] + " || " + step
                    finish.append(step)
                break
        else:
            if "cargo " in command or "scripts/binary_jolt_family_level_inputs.sh" in command:
                return list(commands)
            finish.append(command)
    if not tasks:
        return list(commands)
    env["REGEN_CPU_TASKS"] = "\n".join(tasks)
    env["BINARY_JOLT_FAMILY_REPLAY_DIR"] = str(temporary / "replays")
    driver = _REST + "--no-fail-fast --success-output immediate -E 'test(=regen::cpu)'"
    return ["\n".join([*setup, driver, *finish])]


def copy_checkout(root, destination, cargo_target, lock_fd=None, *, git_sync=False):
    command = ["rsync", "-a", "--exclude=.git", "--exclude=target", "--exclude=__pycache__"]
    if cargo_target is not None:
        # Cargo tracks mtimes. Only content changes should refresh staged file mtimes.
        command.extend(["--checksum", "--no-times", "--delete", "--delete-excluded"])
        rel_target = _relative_on_fs(root, cargo_target)
        if rel_target == ".":
            raise ValueError(f"unsafe target directory inside checkout: {cargo_target}")
        if rel_target is not None:
            command.append(_rsync_exclude_exact(rel_target))
            command.append(f"--exclude=/{_escape_rsync_wildcard(rel_target)}/**")
    if _relative_on_fs(root, destination) is not None and (
        cargo_target is None or _relative_on_fs(cargo_target, destination) is None
    ):
        raise ValueError(f"staged checkout cannot sit inside copied tree: {destination}")
    if git_sync and cargo_target is not None and (root / ".git").exists():
        _sync_git(root, destination, rel_target)
        return
    _run_locked([*command, f"{root}/", destination], lock_fd=lock_fd)


def unpack_shape_guest(archive, destination):
    try:
        import lzma
    except ImportError as error:
        raise ValueError("bundled CPU inputs need Python with lzma support or --inputs-dir") from error

    decoder = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=128 << 20)
    remaining = SHAPE_GUEST_BYTES
    with archive.open("rb") as source, destination.open("xb") as output:
        while not decoder.eof:
            chunk = source.read(64 << 10)
            if not chunk:
                raise ValueError(f"{archive}: truncated XZ stream")
            try:
                data = decoder.decompress(chunk, max_length=remaining + 1)
            except lzma.LZMAError as error:
                raise ValueError(f"{archive}: invalid XZ stream: {error}") from error
            remaining -= len(data)
            if remaining < 0:
                raise ValueError(f"{archive}: guest exceeds {SHAPE_GUEST_BYTES} bytes")
            output.write(data)
        if decoder.unused_data or source.read(1):
            raise ValueError(f"{archive}: trailing data after XZ stream")


def default_cpu_inputs(root, required, temporary):
    if {item.path for item in required if item.external} != {SHAPE_PLAN, SHAPE_GUEST}:
        return root
    if os.path.lexists(root / "shape-inputs"):
        return root

    fixtures = root / "scripts/fixtures"
    inputs = temporary / "inputs"
    inputs.mkdir()
    (inputs / "shape-inputs").mkdir()
    shutil.copyfile(fixtures / SHAPE_PLAN, inputs / SHAPE_PLAN)
    unpack_shape_guest(fixtures / SHAPE_ARCHIVE, inputs / SHAPE_GUEST)
    return inputs


def stage_inputs(root, manifest, stage, inputs, temporary):
    required = [item for item in manifest.inputs if stage in item.stages]
    if inputs is None and stage == "cpu":
        inputs = default_cpu_inputs(root, required, temporary)
    if inputs is None and stage == "guests":
        revision = manifest.document["toolchains"].get("sdk_cli_source")
        archive = PurePosixPath(f"binary-jolt-sdk-{revision}.tar.gz")
        external = [item.path for item in required if item.external]
        if external == [archive] and not (root / archive).exists():
            if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
                raise ValueError("sdk_cli_source must be a full commit SHA")
            inputs = temporary / "inputs"
            inputs.mkdir()
            subprocess.run(
                ["git", "archive", "--format=tar.gz", "-o", inputs / archive, revision],
                cwd=root, check=True,
            )
    inputs = inputs or root
    for item in required:
        verify_digest((inputs if item.external else root) / item.path, item.sha256)
    return inputs


def run_stage(root, manifest, stage, write, pattern, inputs, directory):
    selected = manifest.select(stage, pattern)
    if format_epoch(root) != manifest.document["format_epoch"]:
        raise ValueError("manifest format_epoch differs from FORMAT_EPOCH")
    for artifact in manifest.artifacts:
        if artifact.stage == "frozen":
            verify_digest(root / artifact.path, artifact.sha256)
    if not write:
        for artifact in selected:
            verify_digest(root / artifact.path, artifact.sha256)

    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    cargo_target = Path(cargo_target).resolve() if cargo_target else None
    if stage == "cpu" and cargo_target is None:
        cargo_target = (root / "target").resolve()
    scratch = cargo_target / "scratch" if cargo_target else None
    if scratch:
        scratch.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_sigterm(_signum, _frame):
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        with ExitStack() as stack:
            temporary = stack.enter_context(
                tempfile.TemporaryDirectory(prefix=f"binary-jolt-{stage}-", dir=scratch)
            )
            temporary = Path(temporary)
            inputs = stage_inputs(root, manifest, stage, inputs, temporary)
            if not selected:
                print(f"{stage}: no artifacts in this epoch")
                return
            staged = temporary / "source"
            lock_fd = None
            if scratch is not None:
                cache = scratch / f"binary-jolt-{stage}"
                staged = cache / "source"
                if (
                    _relative_on_fs(root, cargo_target) == "."
                    or staged.resolve() != staged
                    or _relative_on_fs(staged, root) is not None
                ):
                    raise ValueError(f"unsafe staging directory: {staged}")
                cache.mkdir(parents=True, exist_ok=True)
                lock = stack.enter_context((cache / "lock").open("a"))
                fcntl.flock(lock, fcntl.LOCK_EX)
                lock_fd = lock.fileno()
                staged.mkdir(parents=True, exist_ok=True)
            else:
                staged.mkdir(parents=True, exist_ok=True)
            outputs = directory or temporary / "outputs"
            if _relative_on_fs(staged, outputs) is not None:
                raise ValueError(f"generation directory must be outside the staged checkout: {outputs}")
            outputs.mkdir(parents=True, exist_ok=True)
            if any(outputs.iterdir()):
                raise ValueError(f"generation directory must be empty: {outputs}")
            copy_checkout(root, staged, cargo_target, lock_fd=lock_fd, git_sync=stage == "cpu")
            env = dict(
                os.environ,
                REGEN_ROOT=str(staged),
                REGEN_OUT=str(outputs),
                REGEN_SOURCE=str(root),
                REGEN_INPUTS=str(inputs),
                CARGO_TARGET_DIR=str(cargo_target or temporary / "target"),
            )
            commands = dict.fromkeys(artifact.generator for artifact in selected)
            if stage == "cpu":
                env["CARGO_TARGET_DIR"] = str(cache / "target")
                standalone = bootstrap_cpu(manifest, root, staged, commands)
                commands = standalone + cpu_commands(commands, env, temporary)
                print(f"cpu: staged in {time.monotonic() - start:.2f}s", flush=True)
            for command in commands:
                print(f"$ {command}", flush=True)
                _run_locked(["bash", "-euo", "pipefail", "-c", command], cwd=staged, env=env, lock_fd=lock_fd)

            generated = {}
            for artifact in selected:
                output = outputs / artifact.path
                if not output.is_file() or output.is_symlink() or _relative_on_fs(outputs, output) is None:
                    raise ValueError(f"generator did not produce a file at {output}")
                actual = file_digest(output)
                if (not write or artifact.unchanged) and actual != artifact.sha256:
                    raise ValueError(f"{output}: expected SHA-256 {artifact.sha256}, got {actual}")
                generated[artifact.path.as_posix()] = actual
            if write:
                with (root / MANIFEST).open("r+", encoding="utf-8") as mf:
                    fcntl.flock(mf, fcntl.LOCK_EX)
                    for artifact in selected:
                        destination = root / artifact.path
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        if not destination.exists() or file_digest(destination) != generated[artifact.path.as_posix()]:
                            shutil.copyfile(outputs / artifact.path, destination)
                    original = mf.read()
                    latest = json.loads(original)
                    for row in latest["artifacts"]:
                        if row["path"] in generated:
                            row["sha256"] = generated[row["path"]]
                    encoded = json.dumps(latest, indent=2) + "\n"
                    if encoded != original:
                        mf.seek(0)
                        mf.write(encoded)
                        mf.truncate()
                        mf.flush()
                    manifest.document = latest
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
    action = "wrote" if write else "reproduced"
    print(f"{stage}: {action} {len(selected)} artifacts in {time.monotonic() - start:.1f}s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", choices=STAGES, help="publish the regenerated stage")
    action.add_argument("--check", choices=STAGES, help="compare regenerated SHA-256 digests")
    parser.add_argument("--directory", type=Path, help="keep outputs in an empty directory")
    parser.add_argument(
        "--inputs-dir", type=Path,
        help="read external inputs here, overriding REGEN_INPUTS. With neither set, CPU uses "
             "shape-inputs/ at the checkout root if present, otherwise it stages the plan and "
             "decompresses the guest from scripts/fixtures/shape-inputs/ in a temporary directory.",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    inputs = args.inputs_dir or os.environ.get("REGEN_INPUTS")
    try:
        run_stage(
            root, Manifest.read(root / MANIFEST), args.write or args.check,
            args.write is not None, os.environ.get("REGEN_GLOB", "*"),
            Path(inputs).resolve() if inputs else None,
            args.directory.resolve() if args.directory else None,
        )
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
