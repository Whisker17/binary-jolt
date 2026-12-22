import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.Cubes

/-!
# The sums of the epoch-1 link members

The four members that tie a crossing family to the router, `LinkWeights`, `LinkCount`,
`LinkTable` and `OneHot`, as sums over the rows of the committed table. These are the member
identities for each sheet: every later statement about these members starts from them.

## Main results

* `linkWeights_sum`: $\sum_g (J(g) + \beta\,\Omega(g))\,\Phi_{r_3}(g)$.
* `linkCount_sum`: $\sum_g s(g)\,\Phi_{r_3}(g)$.
* `linkTable_sum`: $K(u) + \alpha_A \sum_g \mathrm{eq}(u, g)\,s(g)\,\mathrm{lift}_b(8A(g))$.
* `oneHot_sum`: the mirror certificate of the cycle pointer at each row.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Epoch1

open BinaryJoltQed.Verifier.Transcript (F128)
open MvPolynomial

variable (geometry : Geometry) (family : StraddleFamily) (input : Input geometry)
  (params : Parameters geometry family) (tables : Tables geometry)

/-- **`LinkWeights_P` as a row sum**: only lane zero contributes, with the joint tile weight plus
$\beta$ times the trace weight against the cycle read at $r_3$.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs::PortFamily::plan_straddle` -/
theorem linkWeights_sum :
    (linkWeightsMember geometry family input params).sum tables =
      ∑ g, (jointTable geometry family (input.family family).linkPoint g +
        (input.family family).traceScale * (input.family family).traceWeight g) *
          (tables family g).cycleAt input.shared.link := by
  rw [linkWeightsMember, laneMember_sum, Fin.sum_univ_two, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun g _ => ?_
  simp only [← vertexPoint_cons, map_mul, map_prod, readVariable, eval_X, Sum.elim_inl,
    publicFactor, eval_rename, Sum.elim_comp_inr, eval_liftRecord, map_sub, map_one,
    map_add, eval_column, eval_C, RecordRead.atLane, Row.cycleAt]
  simp [vertexPoint]

/-- **`LinkCount_P` as a row sum**: the live selector against the cycle read at $r_3$.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs::PortFamily::plan_straddle` -/
theorem linkCount_sum :
    (linkCountMember geometry family input params).sum tables =
      ∑ g, selector geometry family g * (tables family g).cycleAt input.shared.link := by
  rw [linkCountMember, recordMember_sum]
  simp only [map_mul, map_prod, publicFactor, eval_rename, Sum.elim_comp_inr,
    eval_column, readVariable, eval_X, Sum.elim_inl, RecordRead.atLane, Row.cycleAt]

/-- **`LinkTable_P` as a row sum**: the public class sum $K(u_P)$, since the record weights at
$u_P$ sum to one, plus $\alpha_A$ times the lifted base address of each live row under its weight.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs::PortFamily::plan_straddle` -/
theorem linkTable_sum :
    (linkTableMember geometry family input params).sum tables =
      Straddle.classKeySum (geometry.census family) (input.family family).key
          input.shared.wordBits (input.family family).linkPoint +
        (input.family family).key.address *
          ∑ g, equalityWeight (input.family family).linkPoint (vertexPoint g) *
            selector geometry family g * (tables family g).baseAt input.shared.wordBits := by
  rw [linkTableMember, recordMember_sum]
  simp only [map_add, map_mul, eval_C, publicFactor, eval_rename, Sum.elim_comp_inr,
    eval_equality, eval_column, readVariable, eval_X, Sum.elim_inl, RecordRead.atLane,
    Finset.sum_add_distrib, ← Finset.mul_sum, Terminal.weights_sum, mul_one, mul_assoc]

/-- **`OneHot_P` as a row sum**: the record weight at $u_P$ against the mirror certificate of the
cycle pointer at $r_3$, with the live selector as its `used` value.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::mirror_summand` -/
theorem oneHot_sum :
    (oneHotMember geometry family input params).sum tables =
      ∑ g, equalityWeight (input.family family).linkPoint (vertexPoint g) *
        mirrorValue (certifiedChunks (geometry.shape family).cycleMirrored)
          (certifiedWeight params.cycleMirror)
          ((pointerReads geometry.ports family).cycleMirrorTarget input.shared.link)
          (fun chunk => RecordRead.atLane input.shared params (tables family g) 0
            (.cycleLink chunk))
          (fun chunk => RecordRead.atLane input.shared params (tables family g) 0
            (.cycleMirror chunk))
          (RecordRead.atLane input.shared params (tables family g) 0 .cyclePadding)
          (selector geometry family g) := by
  rw [oneHotMember, recordMember_sum]
  simp only [mirrorUsed, mirrorValue, map_mul, map_add, map_sum, eval_C, readVariable,
    eval_X, Sum.elim_inl, publicFactor, eval_rename, Sum.elim_comp_inr, eval_equality,
    eval_column, mul_add, mul_one, add_assoc]

end BinaryJoltQed.Piop.Reduce.Ports.Epoch1
