These are all 51 ACT4 RV64I `I-*` instruction bodies from riscv-arch-test
revision `a7c99303516f4e668f7488f172043392e23b9dfd`. The test proves every ELF
and asserts that the executed instruction union includes all 50 kinds supported
by the trace adapter: integer and word arithmetic, logical operations, shifts,
signed/unsigned comparisons, upper immediates, PC-relative addressing, both
jumps, all branch predicates, every load/store width, and FENCE.

The build uses ACT4's `SIGNATURE` mode, which writes observed results to the
signature region. It does **not** compare them with Sail results, and these
proof tests do not claim Sail architectural conformance. Instruction bodies and
signature stores are unchanged. `DataHoles` decoding accommodates data and
alignment embedded in executable sections.

The local model header retains the HTIF result under `act4_tohost`, avoiding the
emulator's special memory configuration for a global `tohost` symbol. It
includes `jolt_rvmodel_macros.h` and uses its halt macros directly: pass stores
`1` and terminates at `jolt.success` (`0x0000305b`); failure stores the constant
`3`, independently of `gp`, and terminates at `ebreak` (`0x00100073`). The
`ebreak` failure halt is specific to these fixtures.

All 51 ELFs were rebuilt from the pinned source with `rebuild.py`, Homebrew
Clang 23.1.3, and LLD 23.1.1 from Rust 1.99.1 on macOS arm64. The linker reports
LLVM revision `1b9c0d5ff9bbe7634aead059efe6b11a7eeba145`. The script uses
`--target=riscv64-unknown-elf`, `-march=rv64i_zicsr`, `-mabi=lp64`,
`-mcmodel=medany`, `-nostdlib`, `-O0`, and `--no-relax`, with the Jolt model
files in this directory: `link.ld`, `jolt_rvmodel_macros.h` and
`rvtest_config.h`. These are unchanged copies of the Jolt model files of the
ACT4 harness, which this repository does not contain; their comments still
refer to that harness. The linker reserves an aligned
4 KiB slot for `.text.rvmodel`.

To rebuild on that toolchain, obtain the pinned source revision and run from
the repository root:

```sh
ACT4_LINKER="$HOME/.rustup/toolchains/1.99.1-aarch64-apple-darwin/lib/rustlib/aarch64-apple-darwin/bin/gcc-ld/ld.lld"
python3 crates/binary-jolt-prover/tests/fixtures/real/act4/rebuild.py ACT4_SOURCE \
  --clang /opt/homebrew/opt/llvm/bin/clang --linker "$ACT4_LINKER"
```

Use `--output SCRATCH_DIRECTORY` to rebuild separately for byte comparison.
Inspect `.text.rvmodel` with `llvm-objdump -d --section=.text.rvmodel ELF`:
`rvmodel_halt_pass` must reach `0x0000305b` after its HTIF store, and
`rvmodel_halt_fail` must load `3`, store it, then reach `0x00100073`.
ACT4 appends an unreachable self-loop after each halt macro.

The upstream archive SHA-256 is
`d835d43f5cccff459d1f6ab25eeede1343aa4d047266ff56b09e24dbe206b603`.
`_SAIL_MACROS_H` disables the Sail-specific model-header overrides; all
instruction and signature macros still come from the pinned upstream headers.
Nextest consumes the prebuilt ELFs and needs neither Sail nor a guest toolchain.

The generated instruction sources are copyright Harvey Mudd College,
Oklahoma State University, UET Lahore and Habib University, under Apache-2.0.
The environment macros also contain BSD-3-Clause code by Jordan Carlin and
Sadhvi Narayanan. Both upstream license texts accompany these binaries.
