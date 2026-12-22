import BinaryJoltQed.Piop.Straddle.KeyLink

/-!
# Pushed record weights

A record weight pushed to the cycles and summed against a cycle function is the weight summed
against the function at each live record's cycle. This turns the trace side of the key link into
a sum over ranks, and it evaluates the `LinkWeights` and `LinkCount` targets at the cycle point
$r_3$: with $f = \mathrm{eq}(r_3, \cdot)$ the pushed weight's extension is
$\sum_g w(g)\,\mathrm{eq}(r_3, \sigma(g))$.

## Main results

* `sum_pushWeight_mul`: the push moves a cycle sum to a rank sum.
* `keyCycleSum_eq`: the trace side of the key link as a rank sum.
* `countTable_extension`: the count table at a cycle point, as `LinkCount` reads it.
-/

namespace BinaryJoltQed.Piop.Straddle

open scoped BigOperators
open BinaryJoltQed.Records.PublicTiles
open BinaryJoltQed.Piop.VirtualOperands (RecordTable)

variable {F : Type} [CommRing F]

/-- **The push moves a cycle sum to a rank sum** when every live record points inside the trace. -/
theorem sum_pushWeight_mul (logT : ℕ) (T : RecordTable) (w f : ℕ → F)
    (inside : ∀ g < T.live, T.pointer g < 2 ^ logT) :
    ∑ j ∈ Finset.range (2 ^ logT), pushWeight T w j * f j =
      ∑ g ∈ Finset.range T.live, w g * f (T.pointer g) := by
  simp only [pushWeight, RecordTable.push, Finset.sum_mul, ite_mul, zero_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun g hg => ?_
  rw [Finset.sum_ite_eq, if_pos (Finset.mem_range.mpr (inside g (Finset.mem_range.mp hg)))]

/-- The trace side of the key link is the record weight times the trace key at each live
record's cycle. -/
theorem keyCycleSum_eq (logT : ℕ) (T : RecordTable) (code address : ℕ → F)
    (α : KeyCoefficients F) (u : Fin T.logRecords → F)
    (inside : ∀ g < T.live, T.pointer g < 2 ^ logT) :
    keyCycleSum logT T code address α u =
      ∑ g ∈ Finset.range T.live, cubeWeight u g * α.combine (code (T.pointer g)) (address (T.pointer g)) := by
  exact sum_pushWeight_mul logT T (cubeWeight u) (fun j => α.combine (code j) (address j)) inside

/-- **The `LinkCount` target**: the count table's extension at the cycle point $r$ is
$\sum_{g < L} \mathrm{eq}(r, \sigma(g))$.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs::PortFamily::plan_straddle` -/
theorem countTable_extension {logT : ℕ} (T : RecordTable) (r : Fin logT → F)
    (inside : ∀ g < T.live, T.pointer g < 2 ^ logT) :
    ∑ j ∈ Finset.range (2 ^ logT), countTable T j * cubeWeight r j =
      ∑ g ∈ Finset.range T.live, cubeWeight r (T.pointer g) := by
  simpa only [countTable, one_mul] using
    sum_pushWeight_mul logT T (fun _ => 1) (cubeWeight r) inside

end BinaryJoltQed.Piop.Straddle
