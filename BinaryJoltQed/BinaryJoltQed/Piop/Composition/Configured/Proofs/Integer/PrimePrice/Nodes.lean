import BinaryJoltQed.Piop.Composition.Defs.Arithmetic
import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Prices
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Arithmetic.Prime

/-!
# Matching the arithmetic and exponent challenges to ledger entries

Each challenge has a phase with the same identifier and ideal error. This comparison
uses the selected layout and levels but does not require a concrete batch suffix.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured.PrimePrice

open Interactive Interaction Integer Integer.Records Integer.Bridge Ledger PFunctor FreeM
open Verifier.Transcript
open scoped ENNReal NNReal
open private node_price from BinaryJoltQed.Piop.Integer.Exponent.Proofs.Prices

variable {p q : OracleProtocolSpec} {ps : List Phase}

/-- Every node has the ideal error of its own labelled phase. -/
def Priced (phases : List Phase) {spec : OracleProtocolSpec} (labels : PhaseMap spec)
    (error : ChallengeNode oracleRoles spec → ℝ≥0∞) : Prop :=
  ∀ n, ∃ phase ∈ phases, labels n = some phase.id ∧ error n = phase.price.idealError

/-- The two subproofs of a bind provide the price of a node in their respective scripts. -/
theorem Priced.append {a : PhaseMap p} {b : PhaseMap q}
    {e : ChallengeNode oracleRoles p → ℝ≥0∞} {f : ChallengeNode oracleRoles q → ℝ≥0∞}
    (first : Priced ps a e) (last : Priced ps b f) :
    Priced ps (PhaseMap.append p q a b)
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles p (fun _ => q) e fun _ => f) := by
  intro n
  induction p with
  | pure => exact last n
  | liftBind m k ih =>
    rcases n with ⟨x | ⟨x, n⟩, h⟩
    · exact first ⟨.inl x, h⟩
    · exact ih x (a := fun c => a ⟨.inr ⟨x, c.val⟩,c.property⟩)
        (e := fun c => e ⟨.inr ⟨x, c.val⟩,c.property⟩)
        (fun c => first ⟨.inr ⟨x, c.val⟩,c.property⟩) ⟨n, h⟩

/-- The loop body supplies the price at its actual iteration index, including the
last iteration immediately before the continuation. -/
private theorem loop {body : ℕ → OracleProtocolSpec} {n : ℕ}
    {a : (i : Fin n) → PhaseMap (body i)}
    {e : (i : Fin n) → ChallengeNode oracleRoles (body i) → ℝ≥0∞}
    {b : PhaseMap q} {f : ChallengeNode oracleRoles q → ℝ≥0∞}
    (step : ∀ i, Priced ps (a i) (e i)) (last : Priced ps b f) :
    Priced ps
      (Choreo.repeatNodes (M := fun _ => Option PhaseId) (roles := oracleRoles)
        (p := body) n q a b)
      (Choreo.repeatNodes (M := fun _ => ℝ≥0∞) (roles := oracleRoles)
        (p := body) n q e f) := by
  induction n generalizing q with
  | zero => exact last
  | succ n ih =>
    exact ih (a := fun i => a i.castSucc) (e := fun i => e i.castSucc)
      (fun i => step i.castSucc) ((step (Fin.last n)).append last)

/-- A list of equal round prices contains the phase at every index below its length.
The loop index or the codec's local index gives the bound. -/
private theorem round_entry (batch : Batch) (layer : ℕ) (name : String) (price : Price)
    {i n : ℕ} (lt : i < n) :
    (⟨⟨batch, layer, .round i⟩, name, price⟩ : Phase) ∈
      roundPhases batch layer name (List.replicate n price) := by
  refine List.mem_map.mpr ⟨(price, i), List.mem_zipIdx_iff_getElem?.mpr ?_, rfl⟩
  rw [List.getElem?_eq_getElem (by simpa using lt), List.getElem_replicate]

/-- Prover messages and auxiliary commitments have no challenge. The sender test
reduces by definition at the message sites in `PhaseMap.modular`, `PhaseMap.exponent`
and `PhaseMap.multiple`. -/
theorem no_draw {m : OraclePoly.A} {a : PhaseMap (.liftBind m fun _ => .pure ())}
    {e : ChallengeNode oracleRoles (.liftBind m fun _ => .pure ()) → ℝ≥0∞}
    (sender : TwoParty.Lens.owner oracleRoles m = .sender) : Priced ps a e := by
  rintro ⟨_ | ⟨_, n⟩, h⟩
  · change TwoParty.Lens.owner oracleRoles m = .receiver at h
    rw [sender] at h
    contradiction
  · exact n.elim

/-- The layout's record and bit dimensions give the round counts. The selected branch
sets the joint draw offset and the modulus lower bound in `arithmeticPhases`.
`dimensions` identifies all three sizes via `MLayout.toIntegerSystem`.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::arithmetic_rows` -/
private theorem modular (s : IntegerSystem) (plan : Spec.BitzPlan)
    (counts : Fin Verifier.mClassCount → ℕ)
    (slots : plan.logSlots = s.logRecords) (bits : plan.logBits = s.logBits)
    (eqs : (plan.toMLayout counts).equationCount = s.equationCount) :
    Priced (arithmeticPhases counts plan)
      (PhaseMap.modular s (match plan.prime with | .fixed => false | .sampled _ => true))
      (modularFrontRoundError s (primeLowerBound plan)) := by
  have joint : s.logRecords + s.equationCount - 1 = s.jointDrawCount := by
    have := s.equationCount_pos
    unfold IntegerSystem.jointDrawCount
    omega
  simp only [arithmeticPhases, slots, bits, eqs, joint, PhaseMap.modular, modularFrontRoundError]
  refine Priced.append ?_ (loop (fun i => ?_) (Priced.append (no_draw rfl)
    (Priced.append ?_ (loop (fun i => ?_) (no_draw rfl)))))
  · intro n
    by_cases zero : s.jointDrawCount = 0
    · unfold jointDrawProtocolSpec at n
      rw [zero] at n
      exact n.val.elim
    simp only [zero, ↓reduceIte]
    refine ⟨⟨⟨.bitzArithmetic, 0, .draw _⟩, "bitz.fq.joint", .prime (primeLowerBound plan)
      (s.logRecords + if 1 < s.equationCount then 1 else 0)⟩, ?_, rfl, rfl⟩
    apply List.mem_append_left
    apply List.mem_append_left
    apply List.mem_append_left
    cases plan.prime <;> simp [drawPhases]
  · exact fun _ => ⟨_, List.mem_append_left _ (List.mem_append_left _
      (List.mem_append_right _ (round_entry _ _ _ _ i.isLt))), rfl, by
        simp [Price.idealError, primeNodeError]⟩
  · exact fun _ => ⟨⟨⟨.bitzArithmetic, 1, .draw 0⟩, "bitz.fq.lambda",
      .prime (primeLowerBound plan) 1⟩,
      List.mem_append_left _ (List.mem_append_right _ List.mem_cons_self), rfl, by
        simp [Price.idealError, primeNodeError]⟩
  · exact fun _ => ⟨_, List.mem_append_right _ (round_entry _ _ _ _ i.isLt), rfl, by
        simp [Price.idealError, primeNodeError]⟩

/-- The selected layout supplies all three dimensions used by `modular`.
`LivePlan.recovered` and `LivePlan.pinned` identify it with the committed front.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::bind_bigint_counts` -/
private theorem dimensions {plan : Spec.BitzPlan} {counts live : Fin Verifier.mClassCount → ℕ}
    {sparse : SparsePlan} (recovered : arithmeticPlan counts live plan = some sparse) :
    plan.logSlots = sparse.layout.logSlots ∧ plan.logBits = sparse.layout.logBits ∧
    plan.boundLayout counts live = sparse.layout := by
  have covered := arithmeticPlan_covered recovered
  rw [arithmeticPlan, ite_eq_left covered] at recovered
  obtain ⟨_, _, rfl⟩ := Option.map_eq_some_iff.mp recovered
  rcases plan with ⟨kind, slots, bits, chain, rank, prime, reservation, rate⟩
  cases kind <;> exact ⟨rfl, rfl, rfl⟩

variable {counts live : Fin Verifier.mClassCount → ℕ} {plan : Spec.BitzPlan} {front : CommittedFront}

/-- In the fixed branch of `LivePlan.arithmetic` the first phase is already modular.
`LivePlan.recovered` and `LivePlan.pinned` give the plan equality.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::PrimeSource::choose` -/
theorem fixed (recovered : arithmeticPlan counts live plan = some front.sparsePlan)
    (branch : plan.prime = .fixed) :
    Priced (arithmeticPhases counts plan) (PhaseMap.fixed front.stage.plan.system plan.rank)
      (bitzFrontRoundError (fixedSource plan.rank) front.stage.plan.system) := by
  obtain ⟨slots, bits, layout⟩ := dimensions recovered
  have m := modular front.stage.plan.system plan counts slots bits
    ((plan.bound_equationCount counts live).symm.trans (congrArg MLayout.equationCount layout))
  have lower : ↑(primeLowerBound plan) = fixedPrimeAt plan.rank := by
    simp [primeLowerBound, branch, Nat.toPNat'_coe, (prothPrimes_prime plan.rank).pos]
  rw [branch, lower] at m
  exact m

/-- The sampled branch of `LivePlan.arithmetic` charges the strict factor cap divided
by the published floor. `LivePlan.recovered` and `LivePlan.pinned` identify the layout.
The count premise comes from `BatchesSound`.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::projection_prime_count`,
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::bad_prime_count` -/
theorem sampled (h : PublishedPrimeCountBound) {choice : Fin 5}
    (recovered : arithmeticPlan counts live plan = some front.sparsePlan)
    (branch : plan.prime = .sampled choice) :
    Priced (arithmeticPhases counts plan)
      (PhaseMap.sampled front.stage.plan.system (idealInterval plan.rank choice))
      (idealBitzFrontRoundError (publishedInterval h plan.rank choice) front.stage.plan.system) := by
  obtain ⟨slots, bits, layout⟩ := dimensions recovered
  have m := modular front.stage.plan.system plan counts slots bits
    ((plan.bound_equationCount counts live).symm.trans (congrArg MLayout.equationCount layout))
  have pos : 0 < modulusLowAt plan.rank choice :=
    lt_of_lt_of_le (by decide : 0 < 2 ^ 64) (idealInterval plan.rank choice).low_ge
  have lower : ↑(primeLowerBound plan) = modulusLowAt plan.rank choice := by
    simp [primeLowerBound, branch, Nat.toPNat'_coe, pos]
  rw [branch, lower] at m
  unfold PhaseMap.sampled idealBitzFrontRoundError
  refine Priced.append ?_ m
  intro n
  refine ⟨⟨⟨.bitzArithmetic, 0, .draw 0⟩, "bitz.prime projection",
    .primeSample plan.rank choice (plan.toMLayout counts).logBound⟩, ?_, rfl, ?_⟩
  · simp only [arithmeticPhases, branch]
    apply List.mem_append_left
    apply List.mem_append_left
    apply List.mem_append_left
    exact List.mem_cons_self
  · rw [← plan.bound_logBound counts live, layout]
    rfl

/-- A parent round has degree four and a local index strictly below the number of
parent variables. A layer with no variables has no such node.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::PhaseTable::append_exponent_rows` -/
private theorem parent_round (k : ℕ)
    (n : ChallengeNode oracleRoles (layerCodec.sumcheckProtocolSpec k)) :
    PhaseMap.localIndex n < k ∧ layerCodec.sumcheckRbrError k n = nodeError 4 := by
  induction k with
  | zero => exact n.val.elim
  | succ k ih =>
    rcases n with ⟨_ | ⟨_, _ | ⟨⟨⟩, child⟩⟩, h⟩
    · exact nomatch h
    · refine ⟨Nat.zero_lt_succ _, ?_⟩
      change ((((4 : ℕ) : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞) = _
      rw [ENNReal.coe_div (by simp : (Fintype.card F128 : ℝ≥0) ≠ 0), ENNReal.coe_natCast,
        ENNReal.coe_natCast]
      rfl
    · obtain ⟨lt, eq⟩ := ih ⟨child, h⟩
      refine ⟨?_, eq⟩
      change 0 + (1 + _) < _
      rw [Nat.zero_add]
      exact (Nat.add_lt_add_left lt 1).trans_eq (Nat.one_add k)

/-- An optional point has a node only if its dimension is positive. -/
private theorem point_pos {k : ℕ} (n : ChallengeNode oracleRoles (pointProtocolSpec k)) :
    k ≠ 0 := by
  rintro rfl
  exact n.val.elim

/-- The schedule parsed by `arithmeticPlan` determines both optional points, all
parent rounds, the selectors and the final combination. Only a nonempty column
point shifts the slot draw. The combination always has index two.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::PhaseTable::append_exponent_rows` -/
private theorem exponent_for (plan : Spec.BitzPlan) (s : ExponentSchedule plan.logBits)
    (parsed : plan.toExponentSchedule = some s) (src : LogicalSources plan.logBits) :
    Priced (exponentPhases plan) (PhaseMap.exponent s src) (checksError s src) := by
  simp only [exponentPhases, parsed, Option.toList_some, List.flatMap_cons, List.flatMap_nil,
    List.append_nil, PhaseMap.exponent, checksError]
  refine Priced.append (no_draw rfl) (Priced.append ?_ (Priced.append ?_
    (Priced.append ?_ (loop (fun i => ?_) ?_))))
  · intro n
    refine ⟨⟨⟨.bitzExponent, 0, .draw 0⟩, "bitz.exponent column", .binary s.maxColumnLog⟩,
      List.mem_append_left _ (List.mem_append_left _ ?_), rfl, (node_price _).symm⟩
    rw [ite_eq_right (point_pos n)]
    exact List.mem_cons_self
  · unfold assertedRootsProtocolSpec
    cases s.nonterminalCount with
    | zero => exact fun n => n.val.elim
    | succ => exact no_draw rfl
  · intro n
    refine ⟨⟨⟨.bitzExponent, 0, .draw _⟩, "bitz.exponent slot", .binary s.slotLog⟩,
      List.mem_append_left _ (List.mem_append_left _ ?_), rfl, (node_price _).symm⟩
    rw [ite_eq_right (point_pos n)]
    split <;> simp [drawPhases, binaryDraw]
  · unfold PhaseMap.layer layerRoundError
    refine Priced.append ?_ ?_
    · intro n
      obtain ⟨lt, price⟩ := parent_round _ n
      exact ⟨_, List.mem_append_left _ (List.mem_append_right _
        (List.mem_flatMap.mpr ⟨i.val, List.mem_range.mpr i.isLt, List.mem_append_left _
          (round_entry _ _ _ _ lt)⟩)), rfl, price⟩
    · rintro ⟨_ | ⟨_, _ | ⟨_, n⟩⟩, h⟩
      · exact nomatch h
      · refine ⟨⟨⟨.bitzExponentLayer, i, .draw 0⟩, "bitz.exponent child", .binary 2⟩,
          List.mem_append_left _ (List.mem_append_right _
            (List.mem_flatMap.mpr ⟨i.val, List.mem_range.mpr i.isLt,
              List.mem_append_right _ List.mem_cons_self⟩)), rfl, ?_⟩
        change 2 * fieldAtom = nodeError 2
        rw [node_price, Nat.cast_ofNat]
      · exact n.elim
  · rintro ⟨_ | ⟨_, _ | ⟨_, n⟩⟩, h⟩
    · exact nomatch h
    · refine ⟨⟨⟨.bitzExponent, 0, .draw 2⟩, "bitz.exponent combination", .binary 1⟩,
        List.mem_append_right _ List.mem_cons_self, rfl, ?_⟩
      change fieldAtom = nodeError 1
      rw [node_price, Nat.cast_one, one_mul]
    · have empty (k : ℕ) (c : ChallengeNode oracleRoles
          (FreeM.append (fieldValuesProtocolSpec k) fun _ => OracleProtocolSpec.done)) :
          False := by
        cases k with
        | zero => exact c.val.elim
        | succ =>
          rcases c with ⟨_ | ⟨_, child⟩, test⟩
          · exact nomatch test
          · exact child.elim
      exact (empty (logicalSplitArity s src) ⟨n, h⟩).elim

/-- `LivePlan.recovered` identifies the schedule, including the layout's bit-count cast.
The price is independent of the logical source partition.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::PhaseTable::append_exponent_rows` -/
theorem exponent {sparse : SparsePlan} (recovered : arithmeticPlan counts live plan = some sparse)
    (src : LogicalSources sparse.layout.logBits) :
    Priced (exponentPhases plan) (PhaseMap.exponent sparse.schedule src)
      (checksError sparse.schedule src) := by
  have covered := arithmeticPlan_covered recovered
  rw [arithmeticPlan, ite_eq_left covered] at recovered
  obtain ⟨s, parsed, rfl⟩ := Option.map_eq_some_iff.mp recovered
  rcases plan with ⟨kind, slots, bits, chain, rank, prime, reservation, rate⟩
  cases kind <;> exact exponent_for _ s parsed src

end BinaryJoltQed.Piop.Composition.Configured.PrimePrice
