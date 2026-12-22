import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.Cubes

/-!
# The sums of the epoch-1 port members

The four members that tie a crossing family to RAM, `PortAccess`, `PortWrite`, `PortBounds` and
`PortOneHot`, as sums over the lanes and rows of the committed table. These are the member
identities for each sheet: every later statement about these members starts from them.

## Main results

* `portAccess_sum`: $f \sum_{\ell, g} \omega(\ell, g)\,s(g)\,\Phi_{r_4}(g)\,H_\ell(a)(g)$.
* `portWrite_sum`: $\sum_{\ell, g} s(g)\,\mathrm{lift}_b(\Delta_\ell(g))\,(\Phi_{r_5}(g) +
  \mu\,\Phi_{r_4}(g))\,H_\ell(a)(g)$.
* `portBounds_sum`: $\eta \sum_g \mathrm{eq}(\tau, g)\,s(g)\,\mathrm{Ovf}(g)$.
* `portOneHot_sum`: the mirror certificate of the base pointer at each row.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Epoch1

open BinaryJoltQed.Verifier.Transcript (F128)
open MvPolynomial

variable (geometry : Geometry) (family : StraddleFamily) (input : Input geometry)
  (params : Parameters geometry family) (tables : Tables geometry)

/-- **`PortAccess_P` as a sum over lanes and rows**: the fold times the pushed RAM weight, the
live selector, the cycle read at $r_4$ and the RAM head of the lane.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_access` -/
theorem portAccess_sum :
    (portAccessMember geometry family input params).sum tables =
      ∑ lane : Fin 2, ∑ g, (input.family family).memory.fold *
        pushedTable geometry family (input.family family).pushed lane g *
          selector geometry family g * (tables family g).cycleAt input.shared.read *
            (tables family g).headAt input.shared.address lane := by
  rw [portAccessMember, laneMember_sum]
  simp only [← vertexPoint_cons, map_sum, map_mul, map_prod, eval_C, publicFactor,
    eval_rename, Sum.elim_comp_inr, eval_liftRecord, eval_lane, eval_column, readVariable,
    eval_X, Sum.elim_inl, RecordRead.atLane, Row.cycleAt, Row.headAt, Fin.isLt, dite_true,
    Fin.eta, Finset.mul_sum]

/-- **`PortWrite_P` as a sum over lanes and rows**: the live selector, the lifted increment of the
lane, the cycle reads at $r_5$ plus $\mu$ times those at $r_4$, and the RAM head of the lane.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_write` -/
theorem portWrite_sum :
    (portWriteMember geometry family input params).sum tables =
      ∑ lane : Fin 2, ∑ g, selector geometry family g *
        (tables family g).deltaAt input.shared.wordBits lane *
          ((tables family g).cycleAt input.shared.value +
            params.protectionWeight.getD 0 * (tables family g).cycleAt input.shared.read) *
            (tables family g).headAt input.shared.address lane := by
  rw [portWriteMember, laneMember_sum]
  cases h : params.protectionWeight <;>
    simp only [h, Option.map, Option.getD, ← vertexPoint_cons, map_sum, map_add, map_mul,
      map_zero, map_prod, eval_C, publicFactor, eval_rename, Sum.elim_comp_inr, eval_liftRecord,
      eval_column, readVariable, eval_X, Sum.elim_inl, RecordRead.atLane, Row.cycleAt,
      Row.headAt, Fin.isLt, dite_true, Fin.eta, Finset.mul_sum, zero_mul]

/-- **`PortBounds_P` as a row sum**: $\eta$ times the record weight at $\tau_P$, the live
selector and the overflow product.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_bounds` -/
theorem portBounds_sum :
    (portBoundsMember geometry family input params).sum tables =
      ∑ g, params.boundWeight * equalityWeight params.recordPoint (vertexPoint g) *
        selector geometry family g * (tables family g).carryAt := by
  rw [portBoundsMember, recordMember_sum]
  simp only [map_mul, map_prod, eval_C, publicFactor, eval_rename, Sum.elim_comp_inr,
    eval_equality, eval_column, readVariable, eval_X, Sum.elim_inl, RecordRead.atLane,
    Row.carryAt, show 0 < (pointerReads geometry.ports family).carryProductCount from Nat.zero_lt_succ 0,
    Fin.isLt, dite_true, Fin.eta]
  rfl

/-- **`PortOneHot_P` as a row sum**: the record weight at $\tau_P$ against the mirror certificate
of the base pointer at the address point, with the live selector as its `used` value.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::mirror_summand` -/
theorem portOneHot_sum :
    (portOneHotMember geometry family input params).sum tables =
      ∑ g, equalityWeight params.recordPoint (vertexPoint g) *
        mirrorValue (certifiedChunks (geometry.shape family).baseMirrored)
          (certifiedWeight params.baseMirror)
          ((pointerReads geometry.ports family).baseMirrorTarget input.shared.address)
          (fun chunk => RecordRead.atLane input.shared params (tables family g) 0
            (.baseDirect chunk))
          (fun chunk => RecordRead.atLane input.shared params (tables family g) 0
            (.baseMirror chunk))
          (RecordRead.atLane input.shared params (tables family g) 0 .basePadding)
          (selector geometry family g) := by
  rw [portOneHotMember, recordMember_sum]
  simp only [mirrorUsed, mirrorValue, map_mul, map_add, map_sum, eval_C, readVariable,
    eval_X, Sum.elim_inl, publicFactor, eval_rename, Sum.elim_comp_inr, eval_equality,
    eval_column, mul_add, mul_one, add_assoc]

end BinaryJoltQed.Piop.Reduce.Ports.Epoch1
