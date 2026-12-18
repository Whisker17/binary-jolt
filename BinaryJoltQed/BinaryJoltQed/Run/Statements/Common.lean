import BinaryJoltQed.Protocol.Tables.Succinct
import BinaryJoltQed.Protocol.Tables.Committed
import BinaryJoltQed.Protocol.Tables.Layout

/-!
# Whole runs: the statements shared by every configuration

The definitions that the whole-run statements of every configuration use in the same form. They
mention only the committed table and the protocol's sheet, never the machine, the program or the
configuration's constraint tables.

* `columnRow`: the true evaluation of every committed column at a cycle point, the claimed row of
  the completeness statements.
-/

open scoped BigOperators

namespace BinaryJoltQed.Run

/-- The true evaluation of every committed column at the cycle point `r₆`,
$\sum_{j<T}\mathrm{eq}(r_6,j)\,\mathrm{Bits}[j,y]$: the claimed row that makes
`ColumnClaimsCorrect` hold. -/
def columnRow {F : Type} [CommRing F] {logT : ℕ} (bits : Fin (2 ^ logT) → Fin 256 → F)
    (r₆ : Fin logT → F) : Fin Protocol.Layout.width → F :=
  fun y => ∑ j : Fin (2 ^ logT), Protocol.eq r₆ (Protocol.bits j) * Protocol.Tables.column bits j y.val

end BinaryJoltQed.Run
