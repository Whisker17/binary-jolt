import BinaryJoltQed.Verifier.Admit
import BinaryJoltQed.Exec.FetchedOpenings

/-!
# The bytecode size bound from admission

`Admitted.bytecodeFits`: an admitted statement's widths satisfy `Exec.BytecodeFits`, the
`USize` bound that `Exec.openBytecodeClaim_eq` and `Exec.openStatic_eq` take. The program's
exponent is at most 24 (`TrustedProgram.dimension`, Rust `StaticGeometry::configured`,
`crates/binary-jolt-verifier/src/commitment.rs::configured`), and admission checks that the widths
give that exponent (`Admitted.bytecode`).
-/

namespace BinaryJoltQed.Verifier

/-- The widths of an admitted statement fit `USize` indexing of the bytecode tables. -/
theorem Admitted.bytecodeFits (adm : Admitted) : Exec.BytecodeFits adm.widths :=
  Exec.bytecodeFits_of_le (adm.bytecode ▸ adm.statement.program.dimension.2)

end BinaryJoltQed.Verifier
