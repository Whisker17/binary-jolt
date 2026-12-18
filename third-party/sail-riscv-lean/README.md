# sail-riscv-lean

This Lake package contains `LeanRV64D`, extracted from upstream
[`riscv/sail-riscv`](https://github.com/riscv/sail-riscv/tree/266473f8b2872ac25f5cfaf5a4293d6421a40b5d)
at a pinned commit (`266473f8`) by the Sail compiler's Lean backend, under a
[pinned configuration and module selection](sail-import/PROVENANCE.toml), with the departures
in [`PATCHES.md`](sail-import/PATCHES.md). The processor supports RV64IMAC with Zca, Zicsr and Zbc
and runs in machine mode only. `BinaryJoltQed` imports this package by path. Its Sail proofs
step with `try_step` from a supplied state because `sail_model_init` fails an assertion under
this module selection.

The import comes from LayerZero-Labs/jolt-qed at `063f99a9bee40b451403b118f18bb22da2f4f72b`.
The [handwritten support patch](sail-import/patches/sail-riscv-no-unused-axioms.patch)
removes the floating-point axioms and opaque entropy source from `RiscvExtras.lean`, so the
model declares no axiom and no opaque constant. The [Zicclsm configuration](sail-import/rv64d_jolt.json)
enables misaligned loads and stores in `PlatformConfig.lean` and selects byte-by-byte
splitting in `VmemUtils.lean`. Selecting and enabling Zbc adds the carry-less multiply
instructions `CLMUL`, `CLMULR` and `CLMULH`. All masks use this model.

## Contents

| Path | What it is |
| --- | --- |
| `LeanRV64D.lean`, `LeanRV64D/` | The generated model. Do not edit it by hand; change an input and regenerate. |
| `sail-import/PROVENANCE.toml` | The pins of the model, compiler, patches, configuration, runtime and module selection, and the digests the check compares. |
| [`sail-import/PATCHES.md`](sail-import/PATCHES.md) | Each departure from upstream, its effect, the proofs that use it and its upstream status. |
| `sail-import/rv64d_jolt.json` | The hart configuration used for generation. |
| `sail-import/rv64d_v256_e64.json` | The upstream configuration it derives from. |
| `sail-import/patches/` | Patches to the Sail compiler and sail-riscv model, plus the generated Zicclsm and Zbc diffs. |
| `scripts/regen-sail-model.sh` | Runs the Sail compiler and post-processes its output. |
| `scripts/check-sail-model.sh` | Checks the tree against the pinned inputs. |
| `LICENSE-sail-compiler` | The Sail compiler's licence, for the compiler patch and the two support files the compiler copies into the tree. |

## Checks

[CI](../../.github/workflows/binary-jolt-qed-sail.yml) checks that the pinned commit is an
ancestor of upstream `master`, builds the pinned compiler in a fresh directory and compares
the regenerated model byte for byte. The workflow runs on changes to this package, the Lean
toolchain or the workflow itself, on a nightly schedule and on manual dispatch.

`scripts/check-sail-model.sh --inputs-only` needs no toolchain. It checks:

- the Sail runtime pin in this package's `lakefile.toml`, in `BinaryJoltQed/lakefile.toml` and in
  `BinaryJoltQed/lake-manifest.json`;
- the digest of the generated tree;
- that reversing the patches in `[jolt_qed].tree_patches` recovers jolt-qed's tree digest;
- the digests of the patches and configurations;
- that the memory regions of `rv64d_jolt.json` equal `platformPma` in
  `BinaryJoltQed/BinaryJoltQed/Hart/Platform.lean`.

`scripts/check-sail-model.sh WORK_DIR` also fetches the pinned Sail compiler and sail-riscv
model, builds Sail with opam, regenerates the model and compares it byte for byte. It needs git,
python3 (3.11 or later), z3 and an opam switch that can build Sail. `SAIL_BIN` names an
already-built Sail binary (the pinned commit with the pinned patches). With it set, the check skips
the compiler steps: the fetch of the pinned Sail commit, the application of `[compiler].patches`
and the opam build. It still checks that `SAIL_BIN --version` reports the recorded version.
`SAIL_RISCV_URL` names another clone of sail-riscv to fetch the pinned commit from, such as a
local one.

Before regenerating, the check applies the model patches of `PROVENANCE.toml` to the sail-riscv
checkout in this order: `sail-riscv-lean-handwritten.patch`, `sail-riscv-jolt-hart.patch`,
`sail-riscv-no-unused-axioms.patch`. Regeneration uses `rv64d_jolt.json` directly.
Only the comparison with jolt-qed uses `lean-rv64d-zicclsm.patch` and `lean-rv64d-zbc.patch`.

## Licences

| Path | Licence |
| --- | --- |
| `LeanRV64D.lean`, `LeanRV64D/` except the two files below | BSD-2-Clause, the sail-riscv licence in `LeanRV64D/LICENSE`. Code generated from jolt-qed's hart patch is also covered by the Apache-2.0 notice below. |
| `LeanRV64D/FakeReal.lean`, `LeanRV64D/SpecializationV1.lean` | BSD-2-Clause, the Sail compiler's licence in `LICENSE-sail-compiler`. The compiler copies them from its `src/sail_lean_backend/Sail/` (rems-project/sail at `2ae2199f`), replacing `THE_MODULE_NAME` by `LeanRV64D`; a byte comparison with that checkout verified that this substitution is the only difference; the compiler's `THIRD_PARTY_FILES.md` lists no exception for them. |
| `sail-import/patches/1774-type-arithmetic.patch` | BSD-2-Clause, the Sail compiler's licence in `LICENSE-sail-compiler`: the patch reproduces and changes the compiler's `src/sail_lean_backend/pretty_print_lean.ml` (rems-project/sail#1774). |
| `LICENSE-sail-compiler` | The licence file of rems-project/sail at `2ae2199f8890180a8f9653f6ea08e54cd9790220`, unchanged. |
| `sail-import/patches/sail-riscv-lean-handwritten.patch`, `sail-import/patches/sail-riscv-jolt-hart.patch`, `sail-import/rv64d_jolt.json` | BSD-2-Clause (`LeanRV64D/LICENSE`) for the sail-riscv text they contain; Apache-2.0 for jolt-qed's changes. |
| `sail-import/rv64d_v256_e64.json` | BSD-2-Clause (`LeanRV64D/LICENSE`): sail-riscv's `config/config.json.in`, instantiated. |
| `sail-import/patches/sail-riscv-no-unused-axioms.patch`, `sail-import/patches/lean-rv64d-zicclsm.patch`, `sail-import/patches/lean-rv64d-zbc.patch` | BSD-2-Clause, like the files they change. |
| `sail-import/PROVENANCE.toml`, `scripts/` | Apache-2.0: adapted from jolt-qed; each file names its source and changes. |
| `lakefile.toml`, `README.md`, `sail-import/PATCHES.md` | MIT OR Apache-2.0, like the rest of this repository. |

The Apache-2.0 notice: parts of this package come from LayerZero-Labs/jolt-qed at
`063f99a9bee40b451403b118f18bb22da2f4f72b`, licensed under the Apache License, Version 2.0.
The licence text is `LICENSE-APACHE` at the repository root. `THIRD_PARTY_NOTICES.md` at the
repository root lists this package.
