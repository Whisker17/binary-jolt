#!/usr/bin/env python3
"""Compile the pinned ACT4 RV64I instruction bodies with executed Jolt framing."""

import argparse
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="ACT4 source checkout (see README)")
    parser.add_argument("--clang", default="clang")
    parser.add_argument("--linker", default="ld.lld")
    parser.add_argument("--output", type=Path, help="output directory (default: fixtures)")
    args = parser.parse_args()
    fixtures = Path(__file__).resolve().parent
    sources = sorted((args.source / "tests/rv64i/I").glob("I-*.S"))
    if len(sources) != 51:
        parser.error(f"expected 51 RV64I sources, found {len(sources)}")
    output = args.output if args.output is not None else fixtures
    output.mkdir(parents=True, exist_ok=True)
    for source in sources:
        subprocess.run(
            [
                args.clang,
                "--target=riscv64-unknown-elf",
                f"-fuse-ld={args.linker}",
                "-march=rv64i_zicsr",
                "-mabi=lp64",
                "-mcmodel=medany",
                "-nostdlib",
                "-O0",
                "-Wl,--no-relax",
                "-DXLEN=64",
                "-DTEST_FLEN=0",
                "-DSIGNATURE",
                "-D_SAIL_MACROS_H",
                f"-I{fixtures}",
                f"-I{args.source / 'tests/env'}",
                f"-T{fixtures / 'link.ld'}",
                str(source),
                "-o",
                str(output / source.with_suffix(".elf").name),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
