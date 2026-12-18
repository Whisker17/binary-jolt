# Nullstar recover-ecdsa guest

`build.py` builds Jolt's `recover-ecdsa` example the way Nullstar builds its
`tests/fixtures/jolt-guests/recover-ecdsa` fixture, once as shipped and once
for RV64IM. The guest recovers a secp256k1 public key with the C library
libsecp256k1 (the `secp256k1` crate 0.33).

Run it from the Binary Jolt root with Python 3.8+, Git, Bash, rsync and rustup.
The C code needs a RISC-V C compiler: set `CC_riscv64imac_unknown_none_elf`,
or install ZeroOS's musl toolchain under `~/.zeroos/musl`, which the Jolt CLI
does when it first builds a std guest. Nullstar's fixture used its
`riscv64-linux-musl-gcc` 9.4.0.

```sh
base=$HOME/eval
python3 -B scripts/perf/recover_ecdsa/build.py \
  --nullstar "$base/nullstar" --jolt "$CARGO_HOME/git/db/jolt-<hash>" \
  --build-dir "$base/ecdsa-build" --out "$base/guests/recover-ecdsa"
```

`--nullstar` is any Nullstar repository that contains commit `c59748f`, and
`--jolt` any Jolt repository that contains `708e6a05`, the commit Nullstar
pins. Cargo's Git database of Jolt works. The script clones both commits into
the build directory and runs Nullstar's `tools/jolt-examples/dump.sh` with
`SETS=nostd` for the one entry. The dumper builds Jolt's CLI and then the
guest with it, and it records the ELF, the memory configuration and the
postcard inputs that the example's host passes.

The script creates `nullstar/`, `jolt/`, `dump/` and `export/` in the build
directory and one folder per variant in the output directory, and marks each
with a `.recover-ecdsa-build` file. A later run replaces a marked folder and
stops at an unmarked one, and the script deletes nothing outside these
folders. It also stops when the build or output directory overlaps another
of `--nullstar`, `--jolt`, the build directory and the output directory.

| Variant | Build |
| --- | --- |
| `nullstar` | Unchanged, RV64IMAC. The script stops unless it loads the same bytes as the fixture, or `--allow-divergent-shipped` is given. |
| `rv64im` | The same build with the three variables listed below, and each `VirtualHostIO` replaced with `nop`. |

The `nullstar` ELF differs from the fixture only in symbols and debug
information, which hold build paths: every section the program loads is equal.

The RV64IM build sets three variables for the guest build only:

- `ZEROOS_GUEST_RUSTFLAGS` disables A, C, F and D for the guest crates. It
  also passes `-Ztrap-unreachable=no`. LLVM places a trap after code that never
  returns. Without C that trap is the 32-bit `unimp`, which encodes a write to
  the `cycle` CSR, and Jolt's tracer rejects it while it decodes the program.
- `CARGO_UNSTABLE_BUILD_STD=core,alloc` rebuilds `core` and `alloc` with the
  same features. Cargo reads it only where ZeroOS sets `RUSTC_BOOTSTRAP`.
- `CFLAGS_riscv64imac_unknown_none_elf` compiles libsecp256k1 with
  `-march=rv64im`. The `cc` crate places it after its own `-march=rv64imac`.

The script rejects an RV64IM ELF whose header sets the RVC flag, whose
executable sections are not whole aligned 4-byte words, or whose code holds a
compressed, atomic or custom-opcode instruction. It also checks that every
input file equals the fixture's.

Jolt's SDK emits `VirtualHostIO` (`0x0000205B`), a Jolt instruction that sends
cycle-tracking markers and prints to the host. The example's `recover` calls
`start_cycle_tracking` and `end_cycle_tracking`, and ZeroOS's stdout writer
prints with it. The instruction writes no register or memory, and Binary Jolt
does not decode it. In the RV64IM ELF the script replaces each one with `nop`.
It then rejects the ELF if any instruction in the four custom opcode spaces
remains other than `jolt.success`: Jolt decodes its inline instructions in
custom-0 and custom-1 and its other instructions in custom-2. `build.json`
records the replaced addresses and the SHA-256 of the ELF before the
replacement.

Binary Jolt runs the RV64IM ELF with `--decode data-holes`: ZeroOS's trap
handler writes machine-mode CSRs, which no Binary Jolt profile decodes, and
the program never reaches it.

Each variant directory holds `program.elf`, `program.json`, `fixture/` with
the input and advice files, `expected.bin`, `build.json` and the marker file.
Nullstar's `module_bench GUEST - --program` reads this layout. The script
computes `expected.bin` without the guest: it recovers the key from the
input's signature, checks it against the example's signing key, and writes
the 33 compressed bytes that postcard produces for `PublicKey`.
