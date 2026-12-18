#!/usr/bin/env python3
"""Write a build record beside each executable of a finished guest build.

`build-guest.sh` pipes cargo's JSON messages for the build it just finished into
this script, from the directory cargo ran in. Each record binds the ELF's SHA-256
to every input that can change it: the guest manifest (which holds the release
profile), the build target, toolchain, Cargo and rustc environment, Cargo config
files and the files they include, the source revision with tracked and untracked
changes, and every `BINARY_JOLT_*` input, including the pinned proof and request
files the guest build script reads. The census example's manifest module
(`keccak_native_verifier_census::manifest::LocatedElf`) refuses an ELF without a record
whose hash matches.

`build-guest.sh` runs `--check` on its Cargo arguments before building. Cargo
`--config` overrides are refused: an inline value can hold a credential that the
record would copy, and a file value can change between two builds with equal
arguments.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

# Same suffix as `keccak_native_verifier_census::manifest::BUILD_RECORD_SUFFIX`.
SUFFIX = ".build.json"
INPUT_PREFIX = "BINARY_JOLT_"
# Cargo reads every `CARGO_*` variable as configuration (profile, build, target,
# unstable, wrappers); rustc and rustup read their own.
ENVIRONMENT_PREFIXES = ("CARGO_", "RUSTC", "RUSTUP_TOOLCHAIN", "RUSTFLAGS")
# Network, registry credentials and terminal output; none reach the compiler.
UNRECORDED_PREFIXES = (
    "CARGO_HTTP_",
    "CARGO_NET_",
    "CARGO_REGISTRIES_",
    "CARGO_REGISTRY_",
    "CARGO_TERM_",
)
# In Cargo's order: a directory's `config` hides its `config.toml`.
CONFIG_NAMES = ("config", "config.toml")
CONFIG_OVERRIDE = "--config"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def run(*command, cwd):
    return subprocess.run(command, cwd=cwd, check=True, capture_output=True).stdout


def file_sha256(path):
    if path.is_symlink():
        return sha256(os.readlink(path).encode())
    return sha256(path.read_bytes())


def source(repo):
    revision = run("git", "rev-parse", "HEAD", cwd=repo).decode().strip()
    diff = run("git", "diff", "HEAD", "--binary", cwd=repo)
    listed = run("git", "ls-files", "--others", "--exclude-standard", "-z", cwd=repo)
    untracked = {
        name: file_sha256(repo / name)
        for name in sorted(listed.decode().split("\0"))
        if name and ((repo / name).is_symlink() or not (repo / name).is_dir())
    }
    if not diff and not untracked:
        return {"revision": revision, "state": "clean"}
    dirty = {"diff_sha256": sha256(diff), "untracked": untracked}
    return {"revision": revision, "state": {"dirty": dirty}}


def environment(variables):
    return {
        name: variables[name]
        for name in sorted(variables)
        if name.startswith(ENVIRONMENT_PREFIXES) and not name.startswith(UNRECORDED_PREFIXES)
    }


def reject_config_overrides(cargo_args):
    """Exit before any build when the caller passes a Cargo `--config` override.

    The message names the flag only; its value may hold a credential.
    """
    for argument in cargo_args:
        if argument == CONFIG_OVERRIDE or argument.startswith(f"{CONFIG_OVERRIDE}="):
            sys.exit(
                "build-guest.sh does not accept Cargo --config overrides: the build record "
                "cannot fingerprint them and must not copy their values. Put the setting in "
                "a .cargo/config.toml file or a CARGO_* variable."
            )


def effective_config(directory):
    """The config file Cargo reads in `directory`, if any."""
    for name in CONFIG_NAMES:
        if (directory / name).is_file():
            return directory / name
    return None


def hash_config(path, loaded):
    """Hash the config Cargo loads at `path` and the files its `include` key names.

    Cargo resolves a relative include against the directory it loaded the config
    through, not a symlink's target, so `path` and `loaded`'s keys stay unresolved.
    """
    if path in loaded or not path.is_file():
        return
    data = path.read_bytes()
    loaded[path] = sha256(data)
    for entry in tomllib.loads(data.decode()).get("include", []):
        name = entry["path"] if isinstance(entry, dict) else entry
        hash_config(path.parent / name, loaded)


def cargo_config(directory, variables, repo):
    """SHA-256 of each config file Cargo reads from `directory` and `CARGO_HOME`,
    and of each file they include, keyed by canonical path."""
    home = Path.cwd() / (variables.get("CARGO_HOME") or Path.home() / ".cargo")
    roots = [ancestor / ".cargo" for ancestor in (directory, *directory.parents)] + [home]
    loaded = {}
    for root in roots:
        if config := effective_config(root):
            hash_config(config, loaded)
    recorded = {}
    for path, digest in loaded.items():
        canonical = path.resolve()
        shown = canonical.relative_to(repo) if canonical.is_relative_to(repo) else canonical
        recorded[str(shown)] = digest
    return recorded


def inputs(variables):
    recorded = {}
    for name in sorted(variables):
        if not name.startswith(INPUT_PREFIX):
            continue
        value = variables[name]
        paths = value.split(os.pathsep)
        if value and all(Path(path).is_file() for path in paths):
            recorded[name] = {"files": [sha256(Path(path).read_bytes()) for path in paths]}
        else:
            recorded[name] = {"value": value}
    return recorded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="only check the Cargo arguments")
    parser.add_argument("--guest", type=Path, help="guest package directory")
    parser.add_argument("--target-spec", type=Path)
    parser.add_argument("cargo_args", nargs=argparse.REMAINDER)
    arguments = parser.parse_args()
    cargo_args = arguments.cargo_args[1:] if arguments.cargo_args[:1] == ["--"] else arguments.cargo_args
    reject_config_overrides(cargo_args)
    if arguments.check:
        return
    if arguments.guest is None or arguments.target_spec is None:
        parser.error("recording needs --guest and --target-spec")
    guest = arguments.guest.resolve()
    repo = Path(run("git", "rev-parse", "--show-toplevel", cwd=guest).decode().strip()).resolve()
    common = {
        "producer": str((Path(__file__).resolve().parent / "build-guest.sh").relative_to(repo)),
        "manifest": str((guest / "Cargo.toml").relative_to(repo)),
        "manifest_sha256": sha256((guest / "Cargo.toml").read_bytes()),
        "profile": "release",
        "cargo_args": cargo_args,
        "target_spec_sha256": sha256(arguments.target_spec.read_bytes()),
        "lockfile_sha256": sha256((guest / "Cargo.lock").read_bytes()),
        "environment": environment(os.environ),
        "cargo_config": cargo_config(Path.cwd().resolve(), os.environ, repo),
        "toolchain": {
            "rustc": run("rustc", "-V", cwd=guest).decode().strip(),
            "cargo": run("cargo", "-V", cwd=guest).decode().strip(),
        },
        "source": source(repo),
        "inputs": inputs(os.environ),
    }
    written = 0
    for line in sys.stdin:
        message = json.loads(line)
        executable = message.get("executable")
        if message.get("reason") != "compiler-artifact" or not executable:
            continue
        elf = Path(executable)
        record = dict(
            common,
            elf_sha256=sha256(elf.read_bytes()),
            bin=message["target"]["name"],
            features=message["features"],
        )
        Path(f"{elf}{SUFFIX}").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        written += 1
    if written == 0:
        sys.exit("the guest build produced no executable to record")


if __name__ == "__main__":
    main()
