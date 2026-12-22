import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.LinkSums
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.PortSums
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.Decoding
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.DecodeChecks

/-!
# The certificate members of an epoch-1 crossing family

`OneHot`, `PortOneHot` and `PortBounds` have target zero. Each is a sum of a public record weight
against a per-row check, and its draws are fresh, so the three claims hold at every input and
draw exactly when every row passes its checks. With a store's inactive increments zero, which
the value check forces, `ranksDecode_iff_checks` makes this exactly when the table decodes.

## Main results

* `oneHot_zero_iff`, `portOneHot_zero_iff`, `portBounds_zero_iff`: the per-row checks.
* `crossing_records_decode_iff`: the three members vanish everywhere exactly when the table
  decodes.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Epoch1

open BinaryJoltQed.Verifier.Transcript (F128)

variable (geometry : Geometry) (family : StraddleFamily) (tables : Tables geometry)

open private select_slot certificate certificate_iff from
  BinaryJoltQed.Piop.Reduce.Ports.Proofs.DecodeChecks

/-- Test the certificates at arbitrary cycle, address and record points. -/
private def testInput (link : Fin geometry.ports.logCycles → F128)
    (address : Fin geometry.ports.logRamWords → F128)
    (point : Fin (geometry.recordBits family) → F128) : Input geometry :=
  let base (f : StraddleFamily) : FamilyInput geometry f :=
    ⟨⟨0, 0⟩, 0, 0, 0, 0, 0, 0, 0, 0, ⟨0, 0, by cases f; exact (); exact ⟨0, 0⟩⟩⟩
  ⟨⟨link, 0, 0, address, 0⟩, Function.update base family { (base family) with linkPoint := point }⟩

private theorem cycle_certificate (input : Input geometry) (params : Parameters geometry family) :
    (oneHotMember geometry family input params).sum tables =
      ∑ g, equalityWeight (input.family family).linkPoint (vertexPoint g) *
        certificate (tables family g).cycleAux (selector geometry family g)
          input.shared.link params.cycleMirror params.cyclePadding := by
  rw [oneHot_sum]
  simp only [mirrorValue, certificate, RecordRead.atLane, mul_add, Finset.sum_add_distrib,
    Finset.mul_sum, mul_assoc, add_assoc]
  rfl

private theorem base_certificate (input : Input geometry) (params : Parameters geometry family) :
    (portOneHotMember geometry family input params).sum tables =
      ∑ g, equalityWeight params.recordPoint (vertexPoint g) *
        certificate (tables family g).baseAux (selector geometry family g)
          input.shared.address params.baseMirror params.basePadding := by
  rw [portOneHot_sum]
  simp only [mirrorValue, certificate, RecordRead.atLane, mul_add, Finset.sum_add_distrib,
    Finset.mul_sum, mul_assoc, add_assoc]
  rfl

/-- **`OneHot_P` vanishes everywhere exactly when every cycle pointer passes its checks.**
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::mirror_summand` -/
theorem oneHot_zero_iff :
    (∀ (input : Input geometry) (params : Parameters geometry family),
      (oneHotMember geometry family input params).sum tables = 0) ↔
    ∀ g, CheckedPointer (bits := geometry.ports.logCycles) (tables family g).cycleAux
      (selector geometry family g) := by
  simp only [cycle_certificate]
  constructor
  · intro h g
    apply (certificate_iff _ _).mp
    intro q w b
    have hc := h (testInput geometry family q 0 (vertexPoint g)) ⟨w, b, none, 0, 0, 0, 0⟩
    simp only [testInput, Function.update_self, select_slot] at hc
    exact hc
  · intro h input params
    exact Finset.sum_eq_zero fun g _ => mul_eq_zero_of_right _
      ((certificate_iff _ _).mpr (h g) input.shared.link params.cycleMirror params.cyclePadding)

/-- **`PortOneHot_P` vanishes everywhere exactly when every base pointer passes its checks.**
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_one_hot` -/
theorem portOneHot_zero_iff :
    (∀ (input : Input geometry) (params : Parameters geometry family),
      (portOneHotMember geometry family input params).sum tables = 0) ↔
    ∀ g, CheckedPointer (bits := geometry.ports.logRamWords) (tables family g).baseAux
      (selector geometry family g) := by
  simp only [base_certificate]
  constructor
  · intro h g
    apply (certificate_iff _ _).mp
    intro q w b
    have hb := h (testInput geometry family 0 q 0) ⟨0, 0, none, vertexPoint g, 0, w, b⟩
    dsimp only at hb
    rw [select_slot] at hb
    exact hb
  · intro h input params
    exact Finset.sum_eq_zero fun g _ => mul_eq_zero_of_right _
      ((certificate_iff _ _).mpr (h g) input.shared.address params.baseMirror params.basePadding)

/-- **`PortBounds_P` vanishes everywhere exactly when no live row overflows.**
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_bounds` -/
theorem portBounds_zero_iff :
    (∀ (input : Input geometry) (params : Parameters geometry family),
      (portBoundsMember geometry family input params).sum tables = 0) ↔
    ∀ g, selector geometry family g * (tables family g).carryAt = 0 := by
  simp only [portBounds_sum, mul_assoc]
  constructor
  · intro h g
    have hb := h (testInput geometry family 0 0 0) ⟨0, 0, none, vertexPoint g, 1, 0, 0⟩
    simpa only [one_mul, select_slot] using hb
  · intro h input params
    exact Finset.sum_eq_zero fun g _ => by rw [h g, mul_zero, mul_zero]

/-- **The certificate members vanish everywhere exactly when the table decodes**, given that a
store's increment is zero off the live prefix, which the store's value check forces.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::delta_claim` -/
theorem crossing_records_decode_iff
    (increments : family = .store → ∀ g, selector geometry family g = 0 →
      (tables family g).delta = 0) :
    (∀ (input : Input geometry) (params : Parameters geometry family),
      (oneHotMember geometry family input params).sum tables = 0 ∧
        (portOneHotMember geometry family input params).sum tables = 0 ∧
        (portBoundsMember geometry family input params).sum tables = 0) ↔
    ∃ decoded, RanksDecode geometry family (tables family) decoded := by
  rw [← ranksDecode_iff_checks]
  constructor
  · intro h g
    exact ⟨(oneHot_zero_iff geometry family tables).mp (fun input params => (h input params).1) g,
      (portOneHot_zero_iff geometry family tables).mp
        (fun input params => (h input params).2.1) g,
      (portBounds_zero_iff geometry family tables).mp
        (fun input params => (h input params).2.2) g,
      fun store => increments store g⟩
  · intro h input params
    exact ⟨(oneHot_zero_iff geometry family tables).mpr (fun g => (h g).1) input params,
      (portOneHot_zero_iff geometry family tables).mpr (fun g => (h g).2.1) input params,
      (portBounds_zero_iff geometry family tables).mpr (fun g => (h g).2.2.1) input params⟩

end BinaryJoltQed.Piop.Reduce.Ports.Epoch1
