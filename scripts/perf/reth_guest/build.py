#!/usr/bin/env python3
"""Build the pinned Nullstar Reth guest and its Binary Jolt variants."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
NULLSTAR = "c59748f7ee489a53310342262fda3e296020a484"
GUEST = "tools/fixture-guests/reth-block"
FIXTURE = "tests/fixtures/reth-mainnet/program.elf"
PACKAGE = "reth-block-guest"
TARGET = "riscv64imac-unknown-none-elf"
RV64IM = ["-C", "target-feature=+m,-a,-c,-zca,-zaamo,-zalrsc,-f,-d,-zicsr"]
VARIANTS = {
    "nullstar": "Unchanged Nullstar guest, RV64IMAC",
    "xkeccak": "RV64IM, trie::hash uses Xkeccak",
    "software": "RV64IM, trie::hash uses alloy_primitives::keccak256 on all targets",
    "xkeccak-all": "As xkeccak, with Alloy native-keccak routed to trie::hash",
}


def output(*args, **kwargs):
    return subprocess.check_output(args, text=True, **kwargs).strip()


def normal_build(project, target_dir, env):
    metadata = json.loads(output("cargo", "metadata", "--locked", "--format-version", "1",
                                 "--filter-platform", TARGET, cwd=project, env=env))
    sdk = next(p for p in metadata["packages"] if p["name"] == "jolt-sdk")
    cli = Path(sdk["manifest_path"]).parents[1]
    revision = sdk["source"].split("#")[1]
    if output("git", "-C", cli, "rev-parse", "HEAD") != revision:
        raise ValueError("Jolt CLI checkout differs from the guest SDK revision")
    subprocess.run(["cargo", "build", "--locked", "--manifest-path", cli / "Cargo.toml",
                    "-p", "jolt", "--bin", "jolt"], cwd=project, env=env, check=True)
    subprocess.run([target_dir / "debug/jolt", "build", "-p", PACKAGE,
                    "--mode", "no-std", "--backtrace", "off", "--stack-size", "524288",
                    "--heap-size", "4194304", "--", "--release", "--locked", "--features", "guest"],
                   cwd=project, env=env, check=True)

    profile = target_dir / TARGET / "release"
    linker = f"link-arg=-T{profile / 'zeroos' / PACKAGE / 'linker.ld'}"
    fingerprints = (profile / ".fingerprint").glob(f"{PACKAGE}-*/bin-{PACKAGE}.json")
    candidates = {tuple(json.loads(p.read_text())["rustflags"]) for p in fingerprints}
    normal = [flags for flags in candidates
              if linker in flags and not any("target-feature" in flag for flag in flags)]
    if len(normal) != 1:
        raise ValueError(f"Expected one set of ZeroOS flags, found {normal}")
    if "-Cpasses=lower-atomic" not in normal[0]:
        raise ValueError("Expected the pinned Jolt CLI to lower guest atomics")
    return profile / PACKAGE, list(normal[0]), revision


def layout_helper(build):
    # Trace provides the ELF loader and verifier, and planner brings in serde_json.
    host = dict(os.environ, RUSTUP_TOOLCHAIN="1.99.1")
    host.setdefault("CARGO_TARGET_DIR", str(build / "host"))
    host.pop("CARGO_ENCODED_RUSTFLAGS", None)
    flags = ["-C", "target-feature=+avx2,+pclmulqdq"] if platform.machine() == "x86_64" else []
    host["RUSTFLAGS"] = " ".join(flags)
    messages = output("cargo", "build", "--locked", "--release", "--lib",
                      "-p", "binary-jolt-trace", "-p", "binary-jolt-planner",
                      "--message-format=json-render-diagnostics", cwd=ROOT, env=host)
    libraries = {}
    for line in messages.splitlines():
        artifact = json.loads(line)
        for path in artifact.get("filenames", []):
            if path.endswith(".rlib"):
                libraries[artifact["target"]["name"]] = Path(path)
    helper = build / "reth-layout"
    deps = libraries["binary_jolt_isa"].parent
    args = ["rustc", "--edition=2021", HERE / "layout.rs", "-o", helper,
            "-L", f"dependency={deps}", *flags]
    for name in ("binary_jolt_trace", "binary_jolt_verifier", "binary_jolt_isa",
                 "common", "object", "serde_json"):
        args.extend(["--extern", f"{name}={libraries[name]}"])
    subprocess.run(args, cwd=ROOT, env=host, check=True)
    return helper


def patch_guest(project, variant):
    features = "guest"
    patches = [variant]
    if variant.startswith("xkeccak"):
        upstream = Path(output(sys.executable, "-B", ROOT / "scripts/locked_jolt.py", cwd=ROOT))
        for name in ("keccak.rs", "keccak/hash.rs"):
            dest = project / "src/trie" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(upstream / "jolt-platform/src" / name, dest)
    if variant == "xkeccak-all":
        patches.insert(0, "xkeccak")
        features += ",alloy-primitives/native-keccak"
    for patch in patches:
        subprocess.run(["patch", "-p1", "-F", "0", "-i", HERE / f"{patch}.diff"],
                       cwd=project, check=True)
    return features


def link(project, features, flags, env):
    env = dict(env, CARGO_ENCODED_RUSTFLAGS="\x1f".join(flags), RUSTC_BOOTSTRAP="1",
               CARGO_UNSTABLE_TRIM_PATHS="true", CARGO_PROFILE_RELEASE_TRIM_PATHS="all")
    subprocess.run(["cargo", "build", "--release", "--locked", "-p", PACKAGE, "--features",
                    features, "--target", TARGET, "-Z", "build-std=core,alloc"],
                   cwd=project, env=env, check=True)


def rebuild(project, variant, flags, env, elf, helper, fixture):
    features = patch_guest(project, variant)
    original = elf.parent / "zeroos" / PACKAGE / "linker.ld"
    script = original.read_text()
    marker = "__stack_bottom = .;"
    if script.count(marker) != 1:
        raise ValueError(f"Expected one stack placement in {original}")
    # Any change to the flags changes crate hashes and code generation. Both
    # links therefore name one script path, and only its contents change.
    linker = original.with_name("reth-layout.ld")
    linker.write_text(script)
    flags[flags.index(f"link-arg=-T{original}")] = f"link-arg=-T{linker}"
    link(project, features, flags, env)
    standard = elf.read_bytes()
    first = json.loads(output(helper, elf, input=fixture))
    end = first["padded_stack_end"]
    linker.write_text(script.replace(marker, f". = MAX(., {end:#x});\n    {marker}"))
    (project / "src/main.rs").touch()
    link(project, features, flags, env)
    final = json.loads(output(helper, elf, input=fixture))
    for key in ("first_word", "last_word", "padded_stack_end"):
        if final[key] != first[key]:
            raise ValueError(f"{variant}: {key} changed from {first[key]:#x} to {final[key]:#x}")
    for symbol, expected in (("stack_bottom", end), ("stack_top", final["host_stack_top"]),
                             ("heap_start", final["host_stack_top"]), ("heap_end", final["host_heap_end"])):
        if final[symbol] != expected:
            raise ValueError(f"{variant}: __{symbol}={final[symbol]:#x}, expected {expected:#x}")
    return final, standard


def save(elf, dest, variant, flags, shipped, sdk, rustc, layout, standard):
    data = elf.read_bytes()
    if data[:6] != b"\x7fELF\x02\x01" or struct.unpack_from("<H", data, 18)[0] != 243:
        raise ValueError(f"{elf} is not a little-endian RISC-V ELF64")
    e_flags, = struct.unpack_from("<I", data, 48)
    if variant != "nullstar" and e_flags & 1:
        raise ValueError(f"{variant} has the RVC flag set")
    digest = hashlib.sha256(data).hexdigest()
    record = dict(variant=variant, sha256=digest, nullstar_commit=NULLSTAR, jolt_sdk=sdk,
                  rustc=rustc, rustflags=flags, e_flags=e_flags, diff=VARIANTS[variant])
    if variant == "nullstar":
        record.update(shipped_sha256=shipped, matches_shipped=digest == shipped)
    else:
        record.update(layout=layout, standard_sha256=hashlib.sha256(standard).hexdigest())
    dest.mkdir(parents=True, exist_ok=True)
    if standard is not None:
        (dest / "program-standard.elf").write_bytes(standard)
    (dest / "program.elf").write_bytes(data)
    (dest / "build.json").write_text(json.dumps(record, indent=2) + "\n")
    print(variant, digest, f"matches shipped: {digest == shipped}" if variant == "nullstar" else "",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nullstar", type=Path, required=True)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, action="append")
    args = parser.parse_args()
    build = args.build_dir.resolve()
    build.mkdir(parents=True, exist_ok=True)
    target = build / "target"
    env = dict(os.environ, RUSTUP_TOOLCHAIN="1.99.1", JOLT_FUNC_NAME="verify_block",
               CARGO_TARGET_DIR=str(target))
    for key in ("JOLT_BACKTRACE", "RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "RUSTC_BOOTSTRAP"):
        env.pop(key, None)
    rustc = output("rustc", "--version", env=env)
    git = ["git", "-C", args.nullstar]
    shipped = hashlib.sha256(subprocess.check_output([*git, "show", f"{NULLSTAR}:{FIXTURE}"])).hexdigest()
    archive = subprocess.check_output([*git, "archive", f"{NULLSTAR}:{GUEST}"])
    variants = args.variant or VARIANTS
    if any(name != "nullstar" for name in variants):
        helper = layout_helper(build)
        fixture = output(*git, "show", f"{NULLSTAR}:{Path(FIXTURE).with_suffix('.json')}")
    with tempfile.TemporaryDirectory(dir=build) as tmp:
        project = Path(tmp)
        subprocess.run(["tar", "-xf", "-"], cwd=project, input=archive, check=True)
        elf, normal, sdk = normal_build(project, target, env)
        original = (project / "src/trie.rs").read_bytes()
        for name in VARIANTS:
            if name not in variants:
                continue
            flags = normal
            layout = standard = None
            if name != "nullstar":
                (project / "src/trie.rs").write_bytes(original)
                flags = normal + RV64IM
                layout, standard = rebuild(project, name, flags, env, elf, helper, fixture)
            save(elf, args.out / name, name, flags, shipped, sdk, rustc, layout, standard)


if __name__ == "__main__":
    main()
