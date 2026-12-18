import BinaryJoltQed.Piop.Integer.Proofs.Stage.Binding
import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Security

/-!
# Security of the exponent argument on the projected payload

The configured verifier reads the live intervals of the auxiliary commitment and keeps
the original oracles. The projection recovers the honest partial tables exactly.
-/

namespace BinaryJoltQed.Piop.Integer.StageProof

open Interactive Interaction OracleComp Choreo Verifier.Transcript
open scoped ENNReal

variable {logBits : ℕ} (levels : ExponentSchedule logBits)

/-- Each interval ends at the start of the next table. -/
private theorem offset_succ (i : ℕ) :
    tableOffset levels (i + 1) = tableOffset levels i + 2 ^ levels.logBits (i + 1) := by
  simp [tableOffset, List.range_succ]

/-- Later intervals start beyond all earlier ones. -/
private theorem offset_mono : Monotone (tableOffset levels) := by
  apply monotone_nat_of_le_succ
  intro i
  rw [offset_succ]
  exact Nat.le_add_right _ _

/-- Each step at least halves the table, leaving room for another copy of the last one. -/
private theorem prefix_bound (n : ℕ) (positive : 0 < n) (live : n ≤ levels.nonterminalCount) :
    tableOffset levels n + 2 ^ levels.logBits n ≤ 2 ^ (levels.logBits 1 + 1) := by
  induction n with
  | zero => omega
  | succ i ih =>
    rw [offset_succ]
    by_cases first : i = 0
    · simp [first, tableOffset, pow_succ, Nat.mul_two]
    have smaller : levels.logBits (i + 1) + 1 ≤ levels.logBits i := by
      have bounds := levels.nonterminal_admitted i live
      unfold nonterminalRowLogMin at bounds
      simp only [ExponentSchedule.logBits, chainLogBits, partialRowLog]
      omega
    have half := Nat.pow_le_pow_right (by decide : 0 < 2) smaller
    rw [pow_succ, Nat.mul_two] at half
    have prev := ih (by omega) (by omega)
    omega

/-- A true bit in the honest payload comes from a live interval. -/
private theorem honest_bit (tables : levels.AuxiliaryTables) (pos : Fin levels.payloadSize) :
    levels.packTables tables pos = true ↔
      ∃ (level : Fin levels.nonterminalCount) (i : Fin (2 ^ levels.logBits (level.val + 1))),
        pos.val = tableOffset levels level + i.val ∧ tables level i = true := by
  simp only [ExponentSchedule.packTables, List.any_eq_true, List.mem_finRange, true_and,
    Bool.and_eq_true, decide_eq_true_eq, boundedBits]
  refine exists_congr fun level => ?_
  constructor
  · rintro ⟨start, bit⟩
    split at bit
    · rename_i bound
      exact ⟨⟨_, bound⟩, (Nat.add_sub_of_le start).symm, bit⟩
    · contradiction
  · rintro ⟨i, eq, bit⟩
    simpa [eq, i.isLt] using bit

/-- The physical payload contains the whole interval of each live table. -/
private theorem table_fits (level : Fin levels.nonterminalCount) :
    tableOffset levels level + 2 ^ levels.logBits (level.val + 1) ≤ levels.payloadSize := by
  rw [← offset_succ]
  have live := Nat.zero_lt_of_lt level.isLt
  apply (offset_mono levels level.isLt).trans
  apply le_trans (b := 2 ^ Planner.auxiliaryLog levels)
  · unfold Planner.auxiliaryLog
    split
    · exact le_trans (Nat.le_add_right _ _) (prefix_bound levels _ live le_rfl)
    · rw [show levels.nonterminalCount = 1 by omega, offset_succ]
      simp [tableOffset]
  · rw [ExponentSchedule.payloadSize, ite_eq_right live.ne']
    apply Nat.pow_le_pow_right (by decide)
    unfold ExponentSchedule.payloadVariables
    omega

/-- Projection recovers each table in the honest concatenation. -/
private theorem project (tables : levels.AuxiliaryTables) :
    levels.tablesOf (levels.packTables tables) = tables := by
  funext level i
  have bound := Nat.add_lt_add_left i.isLt (tableOffset levels level)
  simp only [ExponentSchedule.tablesOf, ExponentSchedule.payloadBit,
    dite_eq_left (bound.trans_le (table_fits levels level))]
  rw [Bool.eq_iff_iff, honest_bit]
  constructor
  · rintro ⟨other, j, eq, bit⟩
    dsimp at eq
    have same : level = other := by
      rcases lt_trichotomy level.val other.val with lt | eq | gt
      · have sep := offset_mono levels (show level.val + 1 ≤ other.val from lt)
        rw [offset_succ] at sep
        omega
      · exact Fin.ext eq
      · have sep := offset_mono levels (show other.val + 1 ≤ level.val from gt)
        rw [offset_succ] at sep
        omega
    subst other
    exact (show j = i from Fin.ext (Nat.add_left_cancel eq).symm) ▸ bit
  · exact fun bit => ⟨level, i, rfl, bit⟩

variable (stage : IntegerStage) (earlier : stage.Stage) (query : BitQuery stage.plan.system)
  (data : stage.bundle.Data) (payload : stage.levels.Payload)

/-- The route reads just the virtualized bits and the unpacked auxiliary tables. -/
private theorem route_eq :
    (stage.projection.par stage.levels.tableProjection).f (data, payload) =
      (stage.bits data, stage.levels.tablesOf payload) :=
  Prod.ext (stage.projection_eq data) rfl

/-- The configured verifier adds positivity and restores the original context. -/
theorem open_eval (tr : OracleTranscript (logicalArgumentProtocolSpec stage.levels stage.sources)) :
    (stage.openPartials (earlier, query)).eval (data, payload) tr =
      let result := (IntegerStage.bindRecordLeaves stage.plan.system stage.levels
        stage.catalogue.binding query).eval (stage.bits data, stage.levels.tablesOf payload) tr
      (⟨"positive modulus", decide (0 < query.prime)⟩ :: result.1,
        (earlier, result.2.1), (data, payload)) := by
  unfold IntegerStage.openPartials
  dsimp only
  rw [eval_check, keep_eval, eval_mapStmt, eval_mapBundle, route_eq]
  rfl

/-- The split values are the evaluations of the bound weights on the projected tables. -/
def SplitCorrect (tables : stage.levels.AuxiliaryTables) (split : stage.Split) : Prop :=
  split.values = stage.catalogue.binding.splits stage.levels split.query.point split.leaf
    split.coefficients (stage.bits data) tables

/-- Completeness on the live tables implies completeness on the honest payload. -/
theorem complete_of_binding
    (honest : ∀ (s : IntegerStage) (q : BitQuery s.plan.system) (d : s.bundle.Data),
      0 < q.prime → s.levels.AdmitsModulus q.prime → (q, s.bits d) ∈ bitQueryLanguage s.plan.system →
      let tables := s.levels.honestAuxiliaryTables q.point (s.bits d)
      ∀ o ∈ support ((IntegerStage.bindRecordLeaves s.plan.system s.levels
        s.catalogue.binding q).jointRunAux () (s.bits d, tables) true),
        o.2.2 = some o.2.1.1 ∧ SplitCorrect s d tables o.2.1.1.1) : ExponentChecksComplete := by
  rintro s ⟨⟨x, q⟩, d, payload⟩ ⟨⟩ input o possible
  change ((x, q), d) ∈ s.queryLanguage ∧ payload =
    s.levels.packTables (s.levels.honestAuxiliaryTables q.point (s.bits d)) at input
  obtain ⟨⟨carried, pos, admitted, valid⟩, rfl⟩ := input
  unfold jointRun IntegerStage.openPartials at possible
  dsimp only at possible
  rw [jointRunAux_check, keep_run, jointRunAux_mapStmt, jointRunAux_mapBundle,
    route_eq, project, _root_.support_map] at possible
  obtain ⟨_, mapped, rfl⟩ := possible
  rw [_root_.support_map] at mapped
  obtain ⟨o, run, rfl⟩ := mapped
  have positive : 0 < q.prime := pos
  simp only [positive, decide_true, Bool.and_true] at run
  obtain ⟨verdict, claims⟩ := honest s q d pos admitted valid o run
  refine ⟨?_, carried, ?_⟩
  · simp only [verdict, Option.map_some]
  · change (s.claims o.2.1.1.1).Holds (s.bits d) (s.levels.tablesOf (s.levels.packTables _))
    rw [project, IntegerStage.claims, claims_iff]
    exact claims

/-- The empty tree meets any nonnegative error budget. -/
private theorem none_bound : {p : OracleProtocolSpec} →
    (draw : QueryImpl (challengeSpec oracleRoles p) ProbComp) →
    (err : ChallengeNode oracleRoles p → ℝ≥0∞) →
    (BadEventTree.none p).Bounded draw err
  | .pure (), _, _ => trivial
  | .liftBind _ _, _, _ => by
    unfold BadEventTree.none
    split
    · exact fun _ => none_bound _ _
    · refine ⟨?_, fun _ _ => none_bound _ _⟩
      simp

/-- A valid configured transcript must pass the admission check before any layers. -/
private theorem admission (tr : OracleTranscript (logicalArgumentProtocolSpec stage.levels stage.sources))
    (h : Valid (IntegerStage.bindRecordLeaves stage.plan.system stage.levels
      stage.catalogue.binding query) (stage.bits data, stage.levels.tablesOf payload)
      (fun split => (stage.claims split).Holds (stage.bits data) (stage.levels.tablesOf payload)) tr) :
    stage.levels.AdmitsModulus query.prime := by
  obtain ⟨partials, rest⟩ := tr
  have checks := h.1
  exact of_decide_eq_true (checks _ List.mem_cons_self)

/-- The projected argument's bad events also cover the original configured oracles.
The explicit positivity check rules out the zero-modulus branch. -/
theorem sound_of_binding
    (projected : ∀ (s : IntegerStage) (q : BitQuery s.plan.system) (d : s.bundle.Data)
        (tables : s.levels.AuxiliaryTables),
      0 < q.prime → s.levels.AdmitsModulus q.prime → (q, s.bits d) ∉ bitQueryLanguage s.plan.system →
      ∃ bad : BadEventTree oracleRoles (logicalArgumentProtocolSpec s.levels s.sources),
        bad.Bounded ⟨uniformDraw (logicalArgumentProtocolSpec s.levels s.sources)⟩ s.openingError ∧
        ∀ tr, Valid (IntegerStage.bindRecordLeaves s.plan.system s.levels s.catalogue.binding q)
          (s.bits d, tables) (SplitCorrect s d tables) tr → bad.Occurs tr) :
    ExponentChecksRoundByRoundSound := by
  intro s
  have trees (x : (s.Stage × BitQuery s.plan.system) × s.extended.Data) :
      ∃ bad : BadEventTree oracleRoles (logicalArgumentProtocolSpec s.levels s.sources),
        bad.Bounded ⟨uniformDraw (logicalArgumentProtocolSpec s.levels s.sources)⟩ s.openingError ∧
        (x ∉ s.sentLanguage → ∀ tr, (∀ c ∈ ((s.openPartials x.1).eval x.2 tr).1, c.holds = true) →
          ((s.openPartials x.1).eval x.2 tr).2 ∈ s.outputLanguage → bad.Occurs tr) := by
    obtain ⟨⟨a, q⟩, d, payload⟩ := x
    by_cases outside : 0 < q.prime ∧ s.levels.AdmitsModulus q.prime ∧
        (q, s.bits d) ∉ bitQueryLanguage s.plan.system
    · obtain ⟨bad, budget, terminal⟩ := projected s q d (s.levels.tablesOf payload)
        outside.1 outside.2.1 outside.2.2
      refine ⟨bad, budget, fun _ tr checks output => ?_⟩
      dsimp only at checks output
      rw [open_eval s a q d payload tr] at checks output
      simp only [List.forall_mem_cons] at checks
      refine terminal tr ⟨checks.2, ?_⟩
      exact (claims_iff _ _ _ _ _ _ _ _).mp output.2
    · refine ⟨.none _, none_bound _ _, fun invalid tr checks output => ?_⟩
      dsimp only at checks output
      rw [open_eval s a q d payload tr] at checks output
      simp only [List.forall_mem_cons] at checks
      have pos : 0 < q.prime := of_decide_eq_true checks.1
      have admitted := admission s q d payload tr ⟨checks.2, output.2⟩
      exact (outside ⟨pos, admitted, fun valid => invalid ⟨output.1, pos, admitted, valid⟩⟩).elim
  choose bad h using trees
  refine OracleVerifier.rbrSoundnessUsing_of_badEvents _ _ _ _ _ bad (fun x _ => (h x).1) ?_
  intro x outside tr accepted
  rw [oracleVerifier_validAcceptance_iff, Prod.eta] at accepted
  exact (h x).2 outside tr accepted.1 accepted.2

end BinaryJoltQed.Piop.Integer.StageProof
