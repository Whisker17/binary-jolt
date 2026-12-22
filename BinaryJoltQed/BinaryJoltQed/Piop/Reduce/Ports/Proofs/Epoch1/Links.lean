import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.LinkSums
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.Decoding
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.Tables
import BinaryJoltQed.Piop.Straddle.Proofs.KeyLink.Push

/-!
# The router links of an epoch-1 crossing family

On a decoded table, the three link members compute the router's claims about the family:
`LinkCount` the extension of the live count table at $r_3$, `LinkWeights` the extension of the
pushed record weight plus $\beta$ times the trace sum, and `LinkTable` the record side of the key
link. The scale $\beta$ is drawn after the link weight and the pushed trace value, so one
`LinkWeights` claim binds both of them except at one value of $\beta$.

## Main results

* `linkCount_eq`, `linkWeights_eq`, `linkTable_eq`: the link members on a decoded table.
* `linkTable_raw`, `linkTable_separates`: the `LinkTable` summand, and why its class sum is a
  constant.
* `traceScale_binds`, `linkWeights_binds`: $\beta$ binds the link weight and the trace value.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Epoch1

open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Records.PublicTiles (cubeWeight)

variable (geometry : Geometry) (family : StraddleFamily) (input : Input geometry)
  (params : Parameters geometry family) (tables : Tables geometry) (decoded : ℕ → Straddle.Projected)

private theorem cycle_inside (fits : geometry.Fits family)
    (decodes : RanksDecode geometry family (tables family) decoded) :
    ∀ i < (toTable geometry family decoded).records.live,
      (toTable geometry family decoded).records.pointer i < 2 ^ geometry.ports.logCycles := by
  intro i hi
  obtain ⟨_, row⟩ := RanksDecode.atRank geometry family decodes hi
    (lt_of_lt_of_le hi (geometry.live_le family fits))
  exact row.cycleBound

private theorem cycle_weight {row : Row geometry family} {p : Straddle.Projected}
    (h : RowDecodes row p) :
    row.cycleAt input.shared.link = cubeWeight input.shared.link p.cycle := by
  rw [h.cycleAt_eq, indexPoint, weight_bits]
  exact congrArg (cubeWeight input.shared.link) (Nat.mod_eq_of_lt h.cycleBound)

/-- **`LinkCount_P` on a decoded table is the count table at $r_3$.**
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs::PortFamily::plan_straddle` -/
theorem linkCount_eq (fits : geometry.Fits family)
    (decodes : RanksDecode geometry family (tables family) decoded) :
    (linkCountMember geometry family input params).sum tables =
      ∑ j ∈ Finset.range (2 ^ geometry.ports.logCycles),
        Straddle.countTable (toTable geometry family decoded).records j *
          cubeWeight input.shared.link j := by
  rw [linkCount_sum, Straddle.countTable_extension _ _
    (cycle_inside geometry family tables decoded fits decodes)]
  apply sum_live geometry family fits
  intro g live
  have h := decodes g
  rw [ite_eq_left live] at h
  exact cycle_weight geometry family input h

/-- **`LinkWeights_P` on a decoded table** is the pushed joint weight at $r_3$ plus $\beta$ times
the trace weight against the cycle reads.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs::PortFamily::plan_straddle`,
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::Straddles::bind` -/
theorem linkWeights_eq (fits : geometry.Fits family)
    (decodes : RanksDecode geometry family (tables family) decoded) :
    (linkWeightsMember geometry family input params).sum tables =
      ∑ j ∈ Finset.range (2 ^ geometry.ports.logCycles),
        Straddle.pushWeight (toTable geometry family decoded).records
            (cubeWeight (input.family family).linkPoint) j * cubeWeight input.shared.link j +
        (input.family family).traceScale *
          ∑ g, (input.family family).traceWeight g * (tables family g).cycleAt input.shared.link := by
  rw [linkWeights_sum, Straddle.sum_pushWeight_mul _ _ _ _
    (cycle_inside geometry family tables decoded fits decodes)]
  have joint := sum_live geometry family fits
    (fun g => cubeWeight (input.family family).linkPoint (vertexIndex g) *
      (tables family g).cycleAt input.shared.link)
    (fun i => cubeWeight (input.family family).linkPoint i *
      cubeWeight input.shared.link (decoded i).cycle)
    (by
      intro g live
      have h := decodes g
      rw [ite_eq_left live] at h
      rw [cycle_weight geometry family input h])
  simp only [add_mul, Finset.sum_add_distrib]
  apply congrArg₂ (· + ·)
  · refine Eq.trans ?_ joint
    exact Finset.sum_congr rfl fun _ _ => by unfold jointTable; ac_rfl
  · rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun _ _ => mul_assoc _ _ _

/-- **The `LinkTable_P` summand**: the class sum $K(u_P)$ times $\mathrm{eq}(u_P, X)$, plus
$\alpha_A\,\mathrm{eq}(u_P, X)\,s(X)$ times the base column.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs::PortFamily::plan_straddle` -/
theorem linkTable_raw :
    (linkTableMember geometry family input params).raw tables =
      MvPolynomial.C (Straddle.classKeySum (geometry.census family) (input.family family).key
          input.shared.wordBits (input.family family).linkPoint) *
        equalityPolynomial (input.family family).linkPoint +
      MvPolynomial.C (input.family family).key.address *
        (equalityPolynomial (input.family family).linkPoint *
          recordColumn (selector geometry family)) *
        recordColumn (fun g => (tables family g).baseAt input.shared.wordBits) := by
  simp only [linkTableMember, recordMember, formulaPolynomial, publicFactor, readVariable, map_add,
    map_mul, MvPolynomial.aeval_C, MvPolynomial.aeval_rename, MvPolynomial.aeval_X,
    Sum.elim_inl, Sum.elim_comp_inr, MvPolynomial.aeval_X_left_apply, RecordRead.atLane,
    MvPolynomial.algebraMap_eq]

/-- **`LinkTable_P` on a decoded table**: its summand is `linkTable_raw`, and its sum is the
`LinkTable` target of the key link.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle.rs::StraddleReads::bind` -/
theorem linkTable_eq (fits : geometry.Fits family)
    (decodes : RanksDecode geometry family (tables family) decoded) :
    (linkTableMember geometry family input params).raw tables =
        MvPolynomial.C (Straddle.classKeySum (geometry.census family) (input.family family).key
            input.shared.wordBits (input.family family).linkPoint) *
          equalityPolynomial (input.family family).linkPoint +
        MvPolynomial.C (input.family family).key.address *
          (equalityPolynomial (input.family family).linkPoint *
            recordColumn (selector geometry family)) *
          recordColumn (fun g => (tables family g).baseAt input.shared.wordBits) ∧
      (linkTableMember geometry family input params).sum tables =
        Straddle.linkTableTarget (toTable geometry family decoded) (input.family family).key
          input.shared.wordBits (input.family family).linkPoint := by
  refine ⟨linkTable_raw geometry family input params tables, ?_⟩
  have base := sum_live geometry family fits
    (fun g => cubeWeight (input.family family).linkPoint (vertexIndex g) *
      (tables family g).baseAt input.shared.wordBits)
    (fun i => cubeWeight (input.family family).linkPoint i *
      wordLift input.shared.wordBits (BitVec.ofNat 64 (8 * (decoded i).baseWord)))
    (by
      intro g live
      have h := decodes g
      rw [ite_eq_left live] at h
      rw [h.baseAt_eq])
  rw [linkTable_sum]
  unfold Straddle.linkTableTarget
  refine congrArg₂ (· + ·) rfl (congrArg₂ (· * ·) rfl (Eq.trans ?_ base))
  refine Finset.sum_congr rfl fun g _ => ?_
  rw [weight_vertex]
  ac_rfl

/-- **The class sum is a constant, not a column.** Take two ranks, one live class of key one and
$u = 0$, so the class table is $K(g) = [g = 0]$ and $K(u) = 1$. At a point $x$ off $\{0, 1\}$,
the summand $K(u)\,\mathrm{eq}(u, X) = 1 + x$ of `linkTable_raw` differs from the column form
$\mathrm{eq}(u, X)\,K(X) = (1 + x)^2$, though both sum to one on the Boolean cube. -/
theorem linkTable_separates (x : Fin 1 → F128) (notZero : x 0 ≠ 0) (notOne : x 0 ≠ 1) :
    let key : Vertex 1 → F128 := fun g => bitValue (decide (vertexIndex g < 1))
    MvPolynomial.eval x (MvPolynomial.C (∑ g, equalityWeight 0 (vertexPoint g) * key g) *
        equalityPolynomial 0) ≠
      MvPolynomial.eval x (equalityPolynomial 0 * recordColumn key) := by
  intro key
  have cube : ∀ f : Vertex 1 → F128, ∑ g, f g = f (fun _ => 0) + f (fun _ => 1) := by
    intro f
    rw [← (Equiv.funUnique (Fin 1) (Fin 2)).symm.sum_comp, Fin.sum_univ_two]
    rfl
  have weight : ∀ p v : Fin 1 → F128, equalityWeight p v = 1 + p 0 + v 0 := by
    intro p v
    simp [equalityWeight, Protocol.eq]
  have low : key (fun _ => 0) = 1 := by simp [key, vertexIndex, bitValue]
  have high : key (fun _ => 1) = 0 := by simp [key, vertexIndex, bitValue]
  simp only [map_mul, MvPolynomial.eval_C, eval_equality, recordColumn, tableExtension,
    map_sum, cube, low, high, weight, vertexPoint]
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Pi.zero_apply, mul_one, mul_zero,
    add_zero]
  intro same
  have product : (1 + x 0) * x 0 = 0 := by linear_combination (-1 : F128) * same
  rcases mul_eq_zero.mp product with sum | zero
  · exact notOne (by linear_combination -sum + CharTwo.add_self_eq_zero (x 0))
  · exact notZero zero

/-- **$\beta$ binds a pair.** If $(W, t) \ne (W', t')$, at most one $\beta$ satisfies
$W' + \beta t' = W + \beta t$. -/
theorem traceScale_binds {W t W' t' : F128} (differ : (W, t) ≠ (W', t')) :
    {β : F128 | W' + β * t' = W + β * t}.Subsingleton := by
  intro β₁ h₁ β₂ h₂
  simp only [Set.mem_ofPred_eq] at h₁ h₂
  by_contra unequal
  apply differ
  have key : (β₁ - β₂) * (t' - t) = 0 := by linear_combination h₁ - h₂
  rcases mul_eq_zero.mp key with h | h
  · exact absurd (sub_eq_zero.mp h) unequal
  · have same : t' = t := sub_eq_zero.mp h
    subst same
    have : W' = W := by linear_combination h₁
    rw [this]

/-- **`LinkWeights_P` binds the link weight and the trace value.** Unless the claimed link weight
$W_P(r_3)$ and pushed trace value $t$ are the two row sums of the member, at most one scale
$\beta$ makes the member's sum equal its target.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::Straddles::bind` -/
theorem linkWeights_binds
    (differ : ((input.family family).linkWeight, (input.family family).pushedTrace) ≠
      (∑ g, jointTable geometry family (input.family family).linkPoint g *
          (tables family g).cycleAt input.shared.link,
        ∑ g, (input.family family).traceWeight g * (tables family g).cycleAt input.shared.link)) :
    {β : F128 | (linkWeightsMember geometry family (input.withTraceScale β) params).sum tables =
      MemberKind.linkWeights.target geometry family (input.withTraceScale β) params}.Subsingleton := by
  refine Set.Subsingleton.anti (traceScale_binds differ) fun β holds => ?_
  simp only [Set.mem_ofPred_eq, linkWeights_sum, MemberKind.target, Input.withTraceScale] at holds ⊢
  rw [← holds]
  simp only [add_mul, Finset.sum_add_distrib, mul_assoc, ← Finset.mul_sum]

end BinaryJoltQed.Piop.Reduce.Ports.Epoch1
