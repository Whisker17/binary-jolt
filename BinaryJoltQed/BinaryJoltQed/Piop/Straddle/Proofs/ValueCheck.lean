import BinaryJoltQed.Piop.Straddle.Proofs.ValueCheck.Identity
import BinaryJoltQed.Piop.Straddle.Proofs.ValueCheck.Zippel

/-!
# Soundness of the crossing value check

A false bit equation at some Boolean rank is caught in two steps. The value point catches it
except for at most $(m + 6)/|F|$ of the points for loads and $(m + 7)/|F|$ for stores. At every
other point, each accepted value vector contains a false value. That false value is either the
store increment's, which the family's reduction tests, or a registered value, which the
coefficient step `card_registered_bad_le` charges separately.

## Main results

* `card_value_check_bad_le`: the points at which some accepted value vector is entirely true.
-/

namespace BinaryJoltQed.Piop.Straddle

open scoped BigOperators
open BinaryJoltQed.Piop.VirtualOperands

variable {F : Type} [Field F] [Fintype F] [DecidableEq F]

open Classical in
/-- **The value-point step.** On a valid table whose live pointers lie in the trace, a false bit
equation leaves at most $(m + b)|F|^{m + b - 1}$ value points, $b = 6$ for loads and $b = 7$ for
stores, at which the verifier accepts some value vector whose registered values and increment
value are all true. -/
theorem card_value_check_bad_le {family : Family} (logT : ℕ) (shape : ValueShape family)
    (w : ValueWitness F) (valid : shape.Valid)
    (inside : ∀ i < shape.census.live, w.pointer i < 2 ^ logT)
    (hfalse : ∃ g < 2 ^ shape.logRecords, ∃ i < family.outputWidth, w.residual shape g i ≠ 0) :
    (Finset.univ.filter fun p : (Fin shape.logRecords → F) × (Fin family.valueBits → F) =>
      ∃ values sent, readValues family values = some sent ∧
        (∀ k, sent.discrepancy (trueFields logT shape w p.1 p.2) k = 0) ∧
        sent.delta = (trueFields logT shape w p.1 p.2).delta).card ≤
      (shape.logRecords + family.valueBits) *
        Fintype.card F ^ (shape.logRecords + family.valueBits - 1) := by
  refine le_trans (Finset.card_le_card ?_) (card_false_equation_le shape w hfalse)
  intro p hp
  obtain ⟨mem, values, sent, read, correct, delta⟩ := Finset.mem_filter.mp hp
  refine Finset.mem_filter.mpr ⟨mem, ?_⟩
  by_contra nonzero
  rcases accepted_values_false logT shape w valid inside nonzero read with ⟨k, hk⟩ | hd
  · exact hk (correct k)
  · exact hd delta

end BinaryJoltQed.Piop.Straddle
