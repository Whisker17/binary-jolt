import BinaryJoltQed.Verifier.Admit
import BinaryJoltQed.Run.Statements.RV64I

/-!
# Admission protects the code words

`AdmitCoversCode`: the protected word intervals that admission computes cover every byte of every
valid public row. It supplies the `code` field of `Run.ProtectionPremises` for the admitted
statement. The `rows` field is not a fact about admission: for the source program decoded from the
image, a separate proof must supply it.
-/

namespace BinaryJoltQed.Verifier

/-- **Admission protects the code words.** If admission accepts the statement `s` and header `h`
(`admit s h = .ok adm`), then every RAM word of the window at the program's lowest address that
holds a byte of a valid public row is protected by the admitted intervals
(`Run.CodeProtected adm.lowestAddress.toBitVec adm.pub adm.protectedWords`).

The statement is about a successful `admit`, not an arbitrary `Admitted`. `Admitted.protectedOf`
builds the intervals relative to the lowest address of `statement.memoryLayout`, while
`Admitted.lowestAddress` is the program's. `checkMemoryBounds` rejects unequal addresses
(`lowestAddressMismatch`), but `Admitted` does not keep that equality. Only a record that `admit`
returns is known to satisfy it. Stating the fact about `admit` leaves `Admitted` and its
constructor in `admitChecks` unchanged.

The proof uses the equality from `checkMemoryBounds`, the `codeOutsideRam` check,
`Admitted.pcRange`, the bound of the valid rows by the program's extent, `protectedOf`, and the
fact that `protectedWordsOf` returns sorted disjoint intervals, on which `Tables.protectedMask` is
their indicator. -/
def AdmitCoversCode : Prop :=
  ∀ (s : Statement) (h : Decode.Header) (adm : Admitted), admit s h = .ok adm →
    Run.CodeProtected adm.lowestAddress.toBitVec adm.pub adm.protectedWords

end BinaryJoltQed.Verifier
