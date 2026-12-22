import BinaryJoltQed.Verifier.Admit

/-!
# Public program metadata

The program fixes the initial PC independently of the first bytecode row. The image and the
packed rows determine the remaining metadata words when the verifier hashes a public program.

## Main definitions

* `ProgramMetadata`: the addresses and bytecode exponent supplied with the program.

## Main results

This module states no theorems.
-/

namespace BinaryJoltQed.Spec

-- CHECK: crates/binary-jolt-verifier/src/program.rs::describe takes the entry PC from
-- the program. crates/binary-jolt-verifier/src/key.rs::ProgramMetadata::validate_words
-- checks that it lies on the instruction grid.
/-- The addresses and bytecode exponent of a configured program.
`crates/binary-jolt-verifier/src/key.rs::ProgramMetadata` -/
structure ProgramMetadata where
  /-- `log_K_bytecode`, the bytecode row exponent $b$. -/
  logKBytecode : ℕ
  /-- `pc_base`, the PC of row 0. -/
  pcBase : UInt64
  /-- The initial PC of the program. -/
  entryPc : UInt64
  /-- `lowest_address`, the lowest RAM byte address. -/
  lowestAddress : UInt64
  /-- $1 \le b \le 28$; `Configuration::max_log_bytecode` is 28 for every configuration. -/
  dimension : 1 ≤ logKBytecode ∧ logKBytecode ≤ 28
  /-- The entry PC is a multiple of the instruction size. -/
  entryAligned : entryPc.toNat % 4 = 0

end BinaryJoltQed.Spec
