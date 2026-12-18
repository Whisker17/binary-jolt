# Reproducing the Sail model

The proofs use [LeanRV64D](../../../third-party/sail-riscv-lean/) as their definition
of RISC-V execution. Reproduction checks the generated Lean source. The
[trust review](../trust.md#sail-and-the-start-of-execution) covers the separate
questions of instruction semantics and the starting state.

## 1. Check the local inputs

From the repository root, run
`third-party/sail-riscv-lean/scripts/check-sail-model.sh --inputs-only` with
Python 3.11 or later. Compare any mismatch with the corresponding entry in
[PROVENANCE.toml](../../../third-party/sail-riscv-lean/sail-import/PROVENANCE.toml).
The [script](../../../third-party/sail-riscv-lean/scripts/check-sail-model.sh)
checks the Lean runtime pin, recorded digests of local inputs and patches,
and the generated tree. It also reverses the tree patches (unused declarations,
Zicclsm and Zbc) on a copy to compare the result with the tree from jolt-qed.

Compare the [processor configuration](../../../third-party/sail-riscv-lean/sail-import/rv64d_jolt.json)
with [Platform.lean](../../BinaryJoltQed/Hart/Platform.lean). The script checks
the memory regions. Also inspect the rules for splitting misaligned accesses.
The [hart guide](../../BinaryJoltQed/Hart/README.md) identifies the separate
sources for the decoder and the Lean proofs about this model.

## 2. Rebuild and compare

### 2.1 Prerequisites

Use Git, Python 3.11 or later, Z3 and an initialized opam switch that can build
Sail 0.20.3. See the [Sail workflow](../../../.github/workflows/binary-jolt-qed-sail.yml)
for the build environment.

### 2.2 Compiler and model

Run these commands from the repository root. Unset `SAIL_BIN` to include the
compiler build in the check.

```sh
unset SAIL_BIN
third-party/sail-riscv-lean/scripts/check-sail-model.sh "$(mktemp -d)"
```

The script fetches the specified compiler and model revisions. Inspect the
[patches](../../../third-party/sail-riscv-lean/sail-import/PATCHES.md) before
relying on the result. In particular, the compiler patch affects how the
generated Lean code groups arithmetic expressions.

### 2.3 Output

The [generator](../../../third-party/sail-riscv-lean/scripts/regen-sail-model.sh)
uses the selected modules and configuration. The check fails if the regenerated
`LeanRV64D.lean` or the files under `LeanRV64D/` differ from the checked-in
sources. Inspect the first difference before accepting any new digest.

### 2.4 Size and layout checks for generated files

Sail emits individual definitions that exceed the local module size limit.
The [repository size check](../../../scripts/check_file_sizes.py) excludes
`third-party/`. Keeping the generated files together in a separate package lets
the script compare the compiler output byte for byte.
