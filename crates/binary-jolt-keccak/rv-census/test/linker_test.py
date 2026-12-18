"""Exercise the counted-node linker on small RV64 ELF inputs."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parents[1]
TARGET = HERE / "guest/rv64im-census.json"
LINK_ENV = dict(os.environ, RUSTUP_TOOLCHAIN="1.99.1", RUSTC_BOOTSTRAP="1")
ENTRY = """
.section .text.entry,"ax",@progbits
.option norvc
.option norelax
.global _start
_start:
    la gp, __global_pointer$
    la sp, __stack_top
    tail guest_main
guest_main:
    li t0, 1
    mul t1, t0, t0
    mulhu t1, t0, t0
    divu t1, t0, t0
    .insn i 0x5B, 3, x0, x0, 0
"""


def link(directory, *, entry=ENTRY, ram_end=0x80020000, input_separator="/"):
    elf = directory / "node.elf"
    rust = directory / "node.rs"
    rust.write_text(
        "#![feature(no_core, rustc_attrs)]\n"
        "#![no_core]\n#![no_main]\n"
        "#[rustc_builtin_macro]\n"
        "macro_rules! global_asm { () => {} }\n"
        f'global_asm!(r#"{entry}"#, options(raw));\n'
    )
    outcome = subprocess.run(
        ["rustc", "-Zunstable-options", "--target", TARGET, "-Ainternal_features",
         "--crate-type=bin", "-Clinker=rust-lld", "-Clink-arg=--no-relax",
         "-Clink-arg=-T" + str(HERE / "guest/link.ld"),
         "-Clink-arg=--defsym=__census_heap_bytes=65536",
         "-Clink-arg=--defsym=__census_stack_bytes=4096",
         f"-Clink-arg=--defsym=__census_ram_end={ram_end}",
         f"{directory}{input_separator}node.rs", "-o", elf],
        env=LINK_ENV, capture_output=True, text=True,
    )
    return elf, outcome


class NodeLinkTests(unittest.TestCase):
    # keep: (b) every spelling of a Node feature uses the standard guest linker
    def test_implied_node_features_select_the_guest_linker(self):
        probe = """
cargo() {
    [[ " $* " == *" build "* && " $* " != *" --emit=asm "* &&
       "$CARGO_TARGET_RV64IM_CENSUS_LINKER" == rust-lld ]] && return 73
    return 74
}
export -f cargo
exec bash "$@"
"""
        for feature in ("node-experimental", "node-row-profile"):
            for flags in (("-F", feature), (f"-F{feature}",),
                          ("--features", feature), (f"--features={feature}",)):
                with self.subTest(flags=flags):
                    outcome = subprocess.run(
                        ["bash", "-c", probe, "probe", HERE / "build-guest.sh",
                         *flags, "--bin", "node-rv-verifier-guest"],
                        capture_output=True, text=True,
                    )
                    self.assertEqual(outcome.returncode, 73, outcome.stderr)

    def test_valid_image(self):
        for separator in ("/", "//"):
            with self.subTest(separator=separator), tempfile.TemporaryDirectory() as tmp:
                elf, outcome = link(Path(tmp), input_separator=separator)
                self.assertEqual(outcome.returncode, 0, outcome.stderr)
                self.assertTrue(elf.is_file())

    def test_audit_rejects_and_removes_invalid_images(self):
        self.check_rejected("census image and stack exceed the RAM domain", ram_end=0x80000004)
        self.check_rejected("undefined symbol", entry=ENTRY.replace("tail guest_main", "tail missing"))
        self.check_rejected("symbol", entry=ENTRY + "_start: nop\n")

    def check_rejected(self, diagnostic, **kwargs):
        with tempfile.TemporaryDirectory() as tmp:
            elf, outcome = link(Path(tmp), **kwargs)
            self.assertNotEqual(outcome.returncode, 0, outcome.stderr)
            self.assertIn(diagnostic, outcome.stderr)
            self.assertFalse(elf.exists())


if __name__ == "__main__":
    if sys.argv[1:] == ["--emit-fixture"]:
        with tempfile.TemporaryDirectory() as tmp:
            elf, outcome = link(Path(tmp))
            if outcome.returncode:
                sys.exit(outcome.stderr)
            sys.stdout.buffer.write(elf.read_bytes())
    else:
        unittest.main()
