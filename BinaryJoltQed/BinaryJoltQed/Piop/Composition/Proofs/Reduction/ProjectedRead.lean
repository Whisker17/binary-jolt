import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.MemoryCarry
import BinaryJoltQed.Piop.Memory.Read.Proofs.Correction

/-!
# Projected reads on the actual occupied memory batch

The protection coefficient multiplies both the writer residual and a possible
overlap of the virtual accessors with native increments. A writer pays for
testing that overlap as a folded sum. This does not establish pointwise
separation. Without a writer the same node has only one unit of loss, so the
unconditional RAM conclusion there is a corrected opening.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.ProjectedRead

open Interactive Interaction Sumcheck Matrix Protocol Verifier Verifier.Transcript
open Protocol.EvalContext (mleAt)
open PFunctor FreeM OracleComp
open Memory.Read Memory.Read.Epoch1
open Router.Slots (Checked)
open scoped ENNReal NNReal
open private Memory.Read.overlap Memory.Read.actualSums Memory.Read.sumsMatch
  Memory.Read.actual_initial_iff Memory.Read.projected_report Memory.Read.Projects
  Memory.Read.project_bind from BinaryJoltQed.Piop.Memory.Read.Proofs.Projection
open private Memory.Read.overlap_linear Memory.Read.kept Memory.Read.det Memory.Read.test_bound
  Memory.Read.CorrectInput Memory.Read.corrected_read from
  BinaryJoltQed.Piop.Memory.Read.Proofs.Correction
open private Memory.Read.output_bound from BinaryJoltQed.Piop.Memory.Read.Proofs.OutputDraw
open private Memory.Read.keep_bound from BinaryJoltQed.Piop.Memory.Read.Proofs.Batching
open private Router.Slots.Checked.rejected from
  BinaryJoltQed.Piop.Router.Slots.Proofs.GatherSoundness

attribute [local instance] fieldComparison lawfulFieldComparison

/-- When the overlap vector is nonzero, at any fixed address at most one
field fraction of folds kills the slope. On the other folds the protection
coefficient is tested against a fixed nonconstant affine function. -/
private theorem slope_bound {n k : ℕ} (a : F128) (v e : Fin k → F128)
    (p : (Fin n → F128) → F128) (ne : e ≠ 0) :
    Pr{let z ← $ᵗ ((Fin n → F128) × F128 × (Fin k → F128))}[
      a + z.2.2 ⬝ᵥ v + z.2.1 * (p z.1 + z.2.2 ⬝ᵥ e) = 0] ≤
      (2 : ℝ≥0∞) / Fintype.card F128 := by
  apply SampleableType.prEvent_uniformSample_prod_le_of_forall_fst
  intro q
  let slope := fun w => p q + w ⬝ᵥ e
  have fold : Pr{let w ← $ᵗ (Fin k → F128)}[slope w = 0] ≤
      (Fintype.card F128 : ℝ≥0∞)⁻¹ := by
    apply prob_affine_zero slope
    · intro x y t
      simp only [slope, add_dotProduct, smul_dotProduct, smul_eq_mul, zero_dotProduct]
      ring
    · intro all
      have zero : p q = 0 := by simpa [slope] using all 0
      exact ne (funext fun i => by simpa [slope, zero, single_dotProduct] using all (Pi.single i 1))
  rw [← one_add_one_eq_two, ENNReal.add_div, one_div]
  refine (prEvent_le_prEvent_add_prEvent_and_not _ _ (fun z => slope z.2 = 0)).trans
    (add_le_add ?_ ?_)
  · exact SampleableType.prEvent_uniformSample_prod_le_of_forall_fst _ (fun _ => fold)
  apply SampleableType.prEvent_uniformSample_prod_le_of_forall_snd
  intro w
  by_cases zero : slope w = 0
  · exact (prEvent_eq_zero_of_forall_not _ _ fun _ h => h.2 zero).trans_le bot_le
  let f := fun g : F128 => a + w ⬝ᵥ v + g * slope w
  refine (prEvent_mono _ _ (fun g => f g = 0) fun _ h => h.1).trans ?_
  apply prob_affine_zero f
  · intro x y t
    rw [smul_eq_mul]
    unfold f
    ring
  · intro all
    have constant : a + w ⬝ᵥ v = 0 := by simpa [f] using all 0
    exact zero (by simpa [f, constant] using all 1)

section Batch

variable (c : ReadConfig) (O : OracleBundle) (b : O.Data → ReadBits c)
  {plan : PortPlan} (h : PortHooks c O plan) (d : O.Data)
  (r : ReadInput c) (m : Fin (memoryReads plan) → F128)

/-- Cancellation in the actual protected accessor sum at the earlier bit point. -/
def ZeroOverlap : Prop :=
  ∀ x : PortDraws c.logKRam plan, Memory.Read.overlap c h (b d) d r.p x = 0

private def Slice (out : ComparisonOutcome (portComparisons plan)) : Prop :=
  let zero := ∀ z, Memory.Read.overlap c h (b d) d r.p (out, z) = 0
  (plan.any PortFamily.writes = true → zero) ∧
    (zero → ramPremise c h (b d) d r m out) ∧
    (¬ plan.any PortFamily.writes = true →
      Memory.Read.kept c O b h d r ∧ ∀ z, Memory.Read.det c O b h d r m out z = 0)

set_option maxHeartbeats 600000 in
private theorem bad_overlap {f : PortFamily} {fs : PortPlan}
    (hooks : PortHooks c O (f :: fs)) (memory : Fin (memoryReads (f :: fs)) → F128)
    (out : ComparisonOutcome (portComparisons (f :: fs)))
    (τ : Fin c.logKRam → F128) (γ : Fin 3 → F128)
    (writer : (f :: fs).any PortFamily.writes = true)
    (bad : ¬ ∀ z, Memory.Read.overlap c hooks (b d) d r.p (out, z) = 0) :
    letI := protectionDrawSampleable c.logKRam (f :: fs)
    Pr{let z ← $ᵗ (ProtectionDraw c.logKRam (f :: fs))}[
      Memory.Read.sumsMatch c O b hooks d r memory τ γ out z] ≤ protectionError c.logKRam (f :: fs) := by
  obtain ⟨v, hv⟩ := foldGap_linear c hooks (b d) d r.p memory out
  obtain ⟨e, he⟩ := Memory.Read.overlap_linear c (b d) d r.p hooks out
  dsimp only at he
  have ne : e ≠ 0 := by
    intro eq
    apply bad
    rintro ⟨q, g, w⟩
    rw [he, eq, dotProduct_zero]
  let a := twoPartValue r.p r.r₃ (portRamRead c hooks (b d) d) - r.ramReadValue
  let p := fun q : Fin (writerBits (f :: fs) c.logKRam) → F128 =>
    mleAt (writerAddress (addressBits := c.logKRam) (f :: fs) (q, 0, 0))
      (combinedProtectionResidual c hooks (b d) d r.p r.r₃)
  refine le_trans ?_ ((slope_bound a v e p ne).trans ?_)
  · apply prEvent_mono
    rintro ⟨q, g, w⟩ ok
    have eq := congrFun ok 1
    change readSums c hooks (b d) d r.p r.r₃ τ γ (out, q, g, w) 1 +
      g * Memory.Read.overlap c hooks (b d) d r.p (out, q, g, w) =
      r.ramReadValue + portTarget (f :: fs) (out, q, g, w) memory at eq
    change a + w ⬝ᵥ v + g * (p q + w ⬝ᵥ e) = 0
    rw [← hv q g w, ← he q g w]
    simp [readSums, protectionCoefficient] at eq
    unfold a foldGap
    change _ + _ + g * (mleAt (writerAddress (addressBits := c.logKRam) (f :: fs) (q, g, w))
      (combinedProtectionResidual c hooks (b d) d r.p r.r₃) +
      Memory.Read.overlap c hooks (b d) d r.p (out, q, g, w)) = 0
    linear_combination eq
  · rw [protectionError, extraProtectionLoss, ite_eq_left writer]
    apply ENNReal.div_le_div_right
    have : 5 ≤ c.logKRam := c.ramBound
    exact_mod_cast (show 2 ≤ c.logKRam + (if foldCount (f :: fs) = 0 then 0 else 1) + 1 by omega)

/-- The alternatives are fixed before the draw. When the overlap vanishes,
the original RAM test applies, including its per-word protection equation. -/
private theorem slice_bound (present : plan ≠ [])
    (out : ComparisonOutcome (portComparisons plan))
    (τ : Fin c.logKRam → F128) (γ : Fin 3 → F128)
    (honest : ComparisonsHonest h d r.p _ out) (bad : ¬ Slice c O b h d r m out) :
    letI := protectionDrawSampleable c.logKRam plan
    Pr{let z ← $ᵗ (ProtectionDraw c.logKRam plan)}[
      Memory.Read.sumsMatch c O b h d r m τ γ out z] ≤ protectionError c.logKRam plan := by
  by_cases first : plan.any PortFamily.writes = true → ∀ z, Memory.Read.overlap c h (b d) d r.p (out, z) = 0
  · by_cases second : (∀ z, Memory.Read.overlap c h (b d) d r.p (out, z) = 0) →
        ramPremise c h (b d) d r m out
    · have fail : ¬ (¬ plan.any PortFamily.writes = true →
          Memory.Read.kept c O b h d r ∧ ∀ z, Memory.Read.det c O b h d r m out z = 0) :=
        fun last => bad ⟨first, second, last⟩
      obtain ⟨nw, invalid⟩ := not_imp.mp fail
      cases plan with
      | nil => exact (present rfl).elim
      | cons f fs => exact Memory.Read.test_bound c O b d r h m out τ γ nw honest invalid
    · obtain ⟨zero, invalid⟩ := not_imp.mp second
      refine le_trans ?_ (ramTest_bound c h (b d) d r m out invalid)
      apply prEvent_mono
      intro z ok
      have eq := congrFun ok 1
      change readSums c h (b d) d r.p r.r₃ τ γ (out, z) 1 +
        protectionCoefficient plan z * Memory.Read.overlap c h (b d) d r.p (out, z) =
        r.ramReadValue + portTarget plan (out, z) m at eq
      rw [zero, mul_zero, add_zero] at eq
      exact eq
  · obtain ⟨writer, invalid⟩ := not_imp.mp first
    cases plan with
    | nil => exact (present rfl).elim
    | cons f fs => exact bad_overlap c O b d r h m out τ γ writer invalid

variable (M : List F128 → Prop)

private def Initial : Prop :=
  (∀ out, Slice c O b h d r m out) ∧ M [] ∧
    registerValues c (b d) r = registerClaims r ∧
    ∀ k, portOutputResidual c h (b d) d r.p k = 0

/-- With no comparisons the register coefficients came from the first draw.
The unique comparison outcome still indexes the following dependent block. -/
private theorem empty_block (shapes : List ComparisonShape) (empty : shapes = [])
    (τ : OutputDraw c.logKRam shapes) (u v : Fin 3 → F128)
    (R : ComparisonOutcome shapes → Prop) (Q : Prop) :
    letI := comparisonsUniformChallenges shapes
    Certificate (comparisonsProtocol O h.target r.p shapes ()) d d
      ((∀ out, R out) ∧ M [] ∧ registerTest shapes τ u v ∧ Q)
      (fun out => R out ∧ (registerCoefficients shapes τ out ⬝ᵥ u =
        registerCoefficients shapes τ out ⬝ᵥ v ∧ Q) ∧ ComparisonsHonest h d r.p shapes out ∧ M [])
      (comparisonsError shapes) := by
  subst shapes
  refine Certificate.finish rfl ?_
  constructor
  · rintro ⟨all, side, reg, ok⟩
    refine ⟨?_, all (), ⟨reg, ok⟩, trivial, side⟩
    intro _ mem
    cases mem
  · rintro ⟨_, one, ⟨reg, ok⟩, _, side⟩
    refine ⟨?_, side, reg, ok⟩
    intro out
    cases out
    exact one

private theorem protection_step (present : plan ≠ []) (τ : Fin c.logKRam → F128) (γ : Fin 3 → F128)
    (out : ComparisonOutcome (portComparisons plan))
    {X : Type} {q : OracleProtocolSpec} [Choreo.HasUniformChallenges q]
    {k : ProtectionDraw c.logKRam plan → (Fin 3 → F128) →
      Choreo .oracle (.base O) O Unit Unit X q}
    {Q : X → Prop}
    {err : ChallengeNode oracleRoles (OracleProtocolSpec.challenge
      (ProtectionDraw c.logKRam plan) (OracleProtocolSpec.challenge (Fin 3 → F128) q)) →
      ℝ≥0∞}
    (cost : err ⟨.inl ⟨⟩, rfl⟩ = protectionError c.logKRam plan)
    (batchCost : ∀ z, errChild oracleRoles err z ⟨.inl ⟨⟩, rfl⟩ = (Fintype.card F128 : ℝ≥0∞)⁻¹)
    (next : ∀ z β, Certificate (k z β) d d
      (((β ⬝ᵥ portTargets γ r.rs1Value r.rs2Value r.rdPreValue r.ramReadValue
            (out, z) m, (β, fun _ => initialStatement c)), fun _ => d) ∈
        (readBatch c O b h r.p r.r₃ τ γ (out, z)).language ![0, 1]
          (c.logKRam + c.logT) ∧
        ComparisonsHonest h d r.p _ out ∧ M []) Q
      (errChild oracleRoles (errChild oracleRoles err z) β)) :
    letI := protectionDrawSampleable c.logKRam plan
    Memory.Read.Projects (.challenge _ fun z => .challenge _ (k z)) d
      (Slice c O b h d r m out ∧
        (γ ⬝ᵥ registerValues c (b d) r = γ ⬝ᵥ registerClaims r ∧
          mleAt τ (portOutputResidual c h (b d) d r.p) = 0) ∧
        ComparisonsHonest h d r.p _ out ∧ M []) Q err := by
  let _ := protectionDrawSampleable c.logKRam plan
  let pending := ComparisonsHonest h d r.p _ out ∧ M []
  refine ⟨.oracleChallenge (fun z => Memory.Read.sumsMatch c O b h d r m τ γ out z ∧ pending) ?_ ?_⟩
  · rw [cost]
    intro bad
    by_cases ok : Slice c O b h d r m out
    · refine (prEvent_eq_zero_of_forall_not _ _ ?_).trans_le bot_le
      rintro z ⟨matchSums, hp⟩
      apply bad
      refine ⟨ok, ⟨?_, congrFun matchSums 2⟩, hp⟩
      rw [dotProduct, dotProduct, Fin.sum_univ_three, Fin.sum_univ_three]
      exact congrFun matchSums 0
    by_cases honest : ComparisonsHonest h d r.p _ out
    · exact (prEvent_mono _ _ _ fun _ hp => hp.1).trans
        (slice_bound c O b h d r m present out τ γ honest ok)
    exact (prEvent_eq_zero_of_forall_not _ _ fun _ hp => honest hp.2.1).trans_le bot_le
  intro z
  let u := Memory.Read.actualSums c O b h d r.p r.r₃ τ γ (out, z)
  let v := portTargets γ r.rs1Value r.rs2Value r.rdPreValue r.ramReadValue (out, z) m
  refine .oracleChallenge (fun β : Fin 3 → F128 => β ⬝ᵥ u = β ⬝ᵥ v ∧ pending) ?_ ?_
  · rw [batchCost]
    exact Memory.Read.keep_bound (prob_dot_eq u v)
  intro β
  refine RBRSoundnessTree.weaken ?_ (fun _ => id) (next z β).sound.some
  exact fun bad hp => bad ⟨(Memory.Read.actual_initial_iff c O b h d r.p r.r₃ τ γ (out, z) β _).mp hp.1, hp.2⟩

set_option maxHeartbeats 800000 in
private theorem checked_port (present : plan ≠ []) (cmp : portComparisons plan = [])
    (carry : CarriesThroughRounds M) :
    Memory.Read.Projects (portProtocol c O b plan h (r, m)) d
      (Initial c O b h d r m M)
      (fun y => ProjectedOutput c b h y.1 y.2 d ∧ M (List.ofFn (Fin.append y.1.aRam y.1.r₄)))
      (configuredRoundError plan c.logKRam c.logT) := by
  let _ := outputDrawSampleable c.logKRam (portComparisons plan)
  let _ := protectionDrawSampleable c.logKRam plan
  let _ := comparisonsUniformChallenges (portComparisons plan)
  let after := fun τ : OutputDraw c.logKRam (portComparisons plan) =>
    (∀ out, Slice c O b h d r m out) ∧ M [] ∧
    registerTest (portComparisons plan) τ (registerValues c (b d) r) (registerClaims r) ∧
    mleAt (outputPoint (portComparisons plan) τ) (portOutputResidual c h (b d) d r.p) = 0
  refine ⟨.oracleChallenge after ?_ ?_⟩
  · exact Memory.Read.output_bound (le_trans (by decide : 1 ≤ 5) c.ramBound) (portComparisons plan)
      (∀ out, Slice c O b h d r m out) (M []) (registerValues c (b d) r) (registerClaims r)
      (portOutputResidual c h (b d) d r.p)
  intro τ
  suffices Memory.Read.Projects ((comparisonsProtocol O h.target r.p (portComparisons plan) ()).bind
      (fun out => .challenge (ProtectionDraw c.logKRam plan) fun z =>
        .challenge (Fin 3 → F128) fun β =>
          let x := outputPoint (portComparisons plan) τ
          let γ := registerCoefficients (portComparisons plan) τ out
          let S := readBatch c O b h r.p r.r₃ x γ (out, z)
          let s := β ⬝ᵥ portTargets γ r.rs1Value r.rs2Value r.rdPreValue r.ramReadValue (out, z) m
          ((S.sumcheckWith ![0, 1] cubicCodec (c.logKRam + c.logT) Unit
            (s, β, fun _ => initialStatement c)).mapBundle
              (c' := .base O) (OracleMap.tuple fun _ => OracleMap.id O)).bind
                (portReport c O b h r x γ (out, z) β))) d
      (after τ)
      (fun y => ProjectedOutput c b h y.1 y.2 d ∧ M (List.ofFn (Fin.append y.1.aRam y.1.r₄)))
      (errChild oracleRoles (configuredRoundError plan c.logKRam c.logT) τ) from this.some
  refine Memory.Read.project_bind (empty_block c O h d r M _ cmp τ (registerValues c (b d) r)
    (registerClaims r) (Slice c O b h d r m)
    (mleAt (outputPoint (portComparisons plan) τ) (portOutputResidual c h (b d) d r.p) = 0)) ?_
  intro out
  let x := outputPoint (portComparisons plan) τ
  let γ := registerCoefficients (portComparisons plan) τ out
  refine protection_step c O b h d r m M present x γ out rfl (fun _ => rfl) ?_
  intro z β
  let draws := (out, z)
  let s := β ⬝ᵥ portTargets γ r.rs1Value r.rs2Value r.rdPreValue r.ramReadValue draws m
  exact Certificate.bind (Certificate.mapped _
    (readRounds_certificate c O b h d r.p r.r₃ x γ draws β s
      (ComparisonsHonest h d r.p _ out) M carry))
    (fun y => Memory.Read.projected_report c O b h r x γ draws β y d M)

/-- Input equations needed by the live cycle proof, without an origin condition. -/
structure Reads : Prop where
  rs1 : r.rs1Value = twoPartValue r.p r.r₃ (Tables.rs1 c.widths (readFieldTable (b d)) c.pub)
  rs2 : r.rs2Value = twoPartValue r.p r.r₃ (Tables.rs2 c.widths (readFieldTable (b d)) c.pub)
  rdPre : r.rdPreValue = twoPartValue r.p r.r₃ (Tables.rdPre c.widths (readFieldTable (b d)) c.pub)
  ramRead : r.ramReadValue = twoPartValue r.p r.r₃ (portRamRead c h (b d) d)
  portReads : FoldedReadsHold c h (b d) d r.p m

/-- Even in a read-only reservation the public output and registers are tested.
The correction depends only on information fixed before the read challenges. -/
structure Input : Prop where
  registers : registerClaims r = registerValues c (b d) r
  outputs : ∀ k, portOutputResidual c h (b d) d r.p k = 0
  writer : plan.any PortFamily.writes = true → ZeroOverlap c O b h d r
  corrected : r.ramReadValue = twoPartValue r.p r.r₃ (portRamRead c h (b d) d) -
    correctionAt c h (b d) d r.p m * twoPartValue r.p r.r₃ (protectedResidual c (b d))
  recover : ZeroOverlap c O b h d r →
    Reads c O b h d r m ∧ ∀ k, combinedProtectionResidual c h (b d) d r.p r.r₃ k = 0

private theorem initial_input (cmp : portComparisons plan = [])
    (start : Initial c O b h d r m M) : Input c O b h d r m ∧ M [] := by
  obtain ⟨all, side, reg, outputs⟩ := start
  let out : ComparisonOutcome (portComparisons plan) :=
    cast (congrArg ComparisonOutcome cmp.symm) ()
  have writer : plan.any PortFamily.writes = true → ZeroOverlap c O b h d r :=
    fun w x => (all x.1).1 w x.2
  refine ⟨⟨reg.symm, outputs, writer, ?_, ?_⟩, side⟩
  · by_cases writes : plan.any PortFamily.writes = true
    · have ram := ((all out).2.1 (fun z => writer writes (out, z))).1
      unfold correctionAt
      rw [ite_eq_left writes, zero_mul, sub_zero]
      exact ram
    · have ok : Memory.Read.CorrectInput c O b h d r m M :=
        ⟨⟨((all out).2.2 writes).1, side⟩, fun o _ => ((all o).2.2 writes).2⟩
      exact Memory.Read.corrected_read c O b h d r m M writes ok
  · intro zero
    have holds := fun o => (all o).2.1 (fun z => zero (o, z))
    refine ⟨⟨(congrFun reg 0).symm, (congrFun reg 1).symm, (congrFun reg 2).symm,
      (holds out).1, ?_⟩, (holds out).2.2⟩
    rintro ⟨o, z⟩ _
    exact sub_eq_zero.mp ((holds o).2.1 z)

end Batch

section Epoch

variable (c : ReadConfig) (O : OracleBundle) (b : O.Data → ReadBits c)
    (rp : ReadPlan) (h : PortHooks c O rp.toPortPlan) (r : ReadInput c)
    (target : Option F128) (d : O.Data)

/-- The continuation opens exactly the seven reported values and the full
accessor-then-writer endpoint vector at the returned points. -/
def Returned (M : List F128 → Prop) (u : Memory.Read.ConfiguredOutput c rp.toPortPlan)
    (e : O.Data) : Prop :=
  let n := Memory.Read.ConfiguredOutput.native rp.toPortPlan u
  let report := Composition.MemoryClaims.portReport (config := c) rp.toPortPlan u
  e = d ∧ n.values = portTrueValues c h (b d) d r.p n.γp n.aRam n.r₄ ∧
    report.endpoints = portEndpoints c h d r.p report.draws n.aRam n.r₄ ∧
    M (List.ofFn (Fin.append n.aRam n.r₄))

set_option maxHeartbeats 800000 in
/-- A missing or unexpected target rejects even when its numerical default
would happen to pass. The read uses the original protection coefficient,
writer address and folds on the very transcript passed to the continuation.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::read_memory`,
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::draw` -/
theorem checked_occupied (present : rp ≠ []) {M : List F128 → Prop}
    (carry : CarriesThroughRounds M) :
    Checked (readProtocol c O b rp h (r, target)) d
      (targetPresent rp.toPortPlan target = true ∧
        Input c O b h d r (fun _ => target.getD 0) ∧ M [])
      (Returned c O b rp h r d M)
      (configuredRoundError rp.toPortPlan c.logKRam c.logT) := by
  by_cases valid : targetPresent rp.toPortPlan target = true
  · cases rp with
    | nil => exact (present rfl).elim
    | cons f fs =>
      let plan := ReadPlan.toPortPlan (f :: fs)
      let m : Fin (memoryReads plan) → F128 := fun _ => target.getD 0
      have cmp := portComparisons_toPortPlan (f :: fs)
      have nonempty : plan ≠ [] := by simp [plan, ReadPlan.toPortPlan]
      obtain ⟨tree⟩ := checked_port c O b h d r m M nonempty cmp carry
      refine ⟨tree.weaken (fun bad start => bad ⟨valid, initial_input c O b h d r m M cmp start⟩) ?_⟩
      intro tr pass
      refine ⟨((EpochReadChecked.read_checks c O b (f :: fs) h r target d tr).mp pass.1).2, ?_⟩
      let u : ReadOutput c × PortOutput c plan :=
        ((readProtocol c O b (f :: fs) h (r, target)).eval d tr).2.1
      have same : u = ((portProtocol c O b plan h (r, m)).eval d tr).2.1 :=
        congrArg Prod.fst (EpochReadChecked.read_eval c O b (f :: fs) h r target d tr).1
      rw [← same]
      obtain ⟨bit, _, coeff, _, honest⟩ :=
        EpochReadChecked.read_points c O b r target d f fs h tr
      have atBit : u.1.p = r.p := bit
      obtain ⟨_, values, endpoints, side⟩ := pass.2
      refine ⟨⟨?_, coeff, honest, ?_⟩, side⟩
      · rw [atBit]
        exact values
      · rw [atBit]
        exact endpoints
  · refine ⟨Router.Slots.Checked.rejected ?_⟩
    intro tr pass
    exact valid ((EpochReadChecked.read_checks c O b rp h r target d tr).mp pass.1).1

/-- A writer tests the aggregate overlap itself. No support, padding, or
honest output hypothesis enters the checked result. -/
theorem checked_writer (writer : rp.toPortPlan.any PortFamily.writes = true)
    {M : List F128 → Prop} (carry : CarriesThroughRounds M) :
    Checked (readProtocol c O b rp h (r, target)) d
      (targetPresent rp.toPortPlan target = true ∧
        Reads c O b h d r (fun _ => target.getD 0) ∧ M [])
      (Returned c O b rp h r d M)
      (configuredRoundError rp.toPortPlan c.logKRam c.logT) := by
  have present : rp ≠ [] := by
    intro empty
    subst rp
    exact Bool.false_ne_true writer
  refine Checked.weaken (checked_occupied c O b rp h r target d present carry) ?_
    (fun _ _ ok => ok)
  exact fun ⟨valid, input, side⟩ => ⟨valid, (input.recover (input.writer writer)).1, side⟩

end Epoch

end BinaryJoltQed.Piop.Composition.Epoch1.ProjectedRead

namespace BinaryJoltQed.Piop.Composition.Epoch1.ProjectedRead

open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript
open Protocol EvalContext Router.Cycles Integer.Bridge
open Reduce.Cycles (TableView CanonicalClaimsHold sheetZero pointOf)
open CrossingRegistration (LiveRanks LivePost Route)
open private CrossingRegistration.ram_history CrossingRegistration.cycle_value
  CrossingRegistration.shared_opening CrossingRegistration.native_claims from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.OccupiedWeights
open private low_bits from BinaryJoltQed.Piop.Composition.Proofs.Interfaces

variable {a : Admitted} {o : ConfiguredOracles a} {view : TableView a o.bundle}
    {p : Placement view} {f : Spec.Epoch1.PlacedHeader}
    {ht : f.logT = a.logT} {hr : f.logKRam = a.logKRam} {hw : f.widths = a.widths}

/-- Only the input equations used by the native cell and slot projections. -/
abbrev Truth (plan : Native o p) (y : CycleResult plan.host plan.source.links p)
    (d : o.bundle.Data) : Prop :=
  let g := portGeometry p.frame
  let src := (Crossings.fromRouter y.after).sources plan.source.records
  Reads (readConfig plan.program) o.bundle plan.trace (readHooks (geometry := g) plan.program src)
    d (y.reads plan.program).toInput (fun _ => (slotTarget g y.fields).getD 0)

open private CrossingRegistration.reader_mem from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.RamExit
open private Reduce.Ports.Epoch1.live_length from
  BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.Memory
open private Memory.Read.overlap from BinaryJoltQed.Piop.Memory.Read.Proofs.Projection

private theorem writer_of_store (frame : Spec.Epoch1.PlacedHeader)
    (store : frame.ranks .store ≠ 0) :
    (readPlan (portGeometry frame)).toPortPlan.any Memory.Read.PortFamily.writes = true := by
  have on : (portGeometry frame).occupied .store = true := by simp [portGeometry, store]
  simp only [readPlan, Reduce.Ports.occupiedFamilies, List.filter_cons, List.filter_nil, on]
  cases (portGeometry frame).occupied .load <;> rfl

section Reservations

open Reduce.Ports (occupiedFamilies)
open Memory.Read.Epoch1 (readTable_toPortPlan readShare readProtocol)
open Router.Slots (Checked)

variable (plan : Native o p) (y : CycleResult plan.host plan.source.links p)
    (d : o.bundle.Data)

private theorem zero_of_virtual {c : Memory.Read.ReadConfig} {O : OracleBundle}
    (rp : Memory.Read.Epoch1.ReadPlan) (b : O.Data → Memory.Read.ReadBits c)
    (h : Memory.Read.PortHooks c O rp.toPortPlan) (data : O.Data) (r : Memory.Read.ReadInput c)
    (zero : ∀ i k j, h.virtualRead i data k j = 0) :
    ZeroOverlap c O b h data r := by
  intro draws
  unfold Memory.Read.overlap
  refine Finset.sum_eq_zero fun k _ => Finset.sum_eq_zero fun j _ => ?_
  refine mul_eq_zero_of_left (Finset.sum_eq_zero fun i _ => ?_) _
  rw [readTable_toPortPlan rp, zero, mul_zero]

private theorem empty_share {records : List Ports.Epoch1.CommittedRecord}
    (empty : records = []) (weight : Memory.Read.Epoch1.RecordWeights) (k j : ℕ) :
    readShare records weight k j = 0 := by
  subst records
  simp [readShare]

private theorem empty_sources {O : OracleBundle} (g : Reduce.Ports.PortGeometry)
    (native : Memory.Bytecode.NativeConfiguration a) (src : MemorySources O)
    (b : O.Data → Memory.Read.ReadBits (readConfig native)) (data : O.Data)
    (r : Memory.Read.ReadInput (readConfig native))
    (empty : ∀ family ∈ occupiedFamilies g, src.records family data = []) :
    ZeroOverlap (readConfig native) O b (readHooks (geometry := g) native src) data r := by
  refine zero_of_virtual (c := readConfig native) (O := O) (readPlan g) b
    (readHooks (geometry := g) native src) data r ?_
  intro i k j
  let family := readerFamily g i
  exact empty_share (empty family (CrossingRegistration.reader_mem g i))
    (src.reads family data).memoryWeight k.val j.val

private theorem idle_overlap
    (idle : ∀ family ∈ occupiedFamilies (portGeometry p.frame), (p.frame.census family).live = 0) :
    let g := portGeometry p.frame
    let src := (Crossings.fromRouter y.after).sources plan.source.records
    ZeroOverlap (readConfig plan.program) o.bundle plan.trace
      (readHooks (geometry := g) plan.program src) d (y.reads plan.program).toInput := by
  intro g src
  refine empty_sources (O := o.bundle) g plan.program src plan.trace d
    (y.reads plan.program).toInput ?_
  intro family member
  change plan.source.records family d = []
  apply List.eq_nil_of_length_eq_zero
  rw [plan.source.records_eq d, Reduce.Ports.Epoch1.live_length]
  exact idle family member

set_option maxHeartbeats 800000 in
/-- On an occupied plan the target is always present. A store reservation
or an entirely idle plan gives the uncorrected reads, including for a
single rank. Live loads without a writer retain the corrected equation. -/
theorem checked_reservations (occupied : occupiedFamilies (portGeometry p.frame) ≠ [])
    {M : List F128 → Prop} (carry : Memory.Read.CarriesThroughRounds M) :
    let g := portGeometry p.frame
    let rp := readPlan g
    let c := readConfig plan.program
    let src := (Crossings.fromRouter y.after).sources plan.source.records
    let h := readHooks (geometry := g) plan.program src
    let r := (y.reads plan.program).toInput
    let target := slotTarget g y.fields
    Checked (readProtocol c o.bundle plan.trace rp h (r, target)) d
      (Memory.Read.Epoch1.targetPresent rp.toPortPlan target = true ∧
        Input c o.bundle plan.trace h d r (fun _ => target.getD 0) ∧
        ((p.frame.ranks .store ≠ 0 ∨
          ∀ family ∈ occupiedFamilies g, (p.frame.census family).live = 0) → Truth plan y d) ∧
        M [])
      (Returned c o.bundle plan.trace rp h r d M)
      (Memory.Read.configuredRoundError rp.toPortPlan a.logKRam a.logT) := by
  intro g rp c src h r target
  have present : rp ≠ [] := by
    intro empty
    change readPlan g = [] at empty
    unfold readPlan at empty
    exact occupied (List.map_eq_nil_iff.mp empty)
  refine Checked.weaken (checked_occupied c o.bundle plan.trace rp h r target d present carry)
    ?_ (fun _ _ ok => ok)
  rintro ⟨valid, input, side⟩
  refine ⟨valid, input, ?_, side⟩
  rintro (store | idle)
  · exact (input.recover (input.writer (writer_of_store p.frame store))).1
  · exact (input.recover (idle_overlap plan y d idle)).1

end Reservations

section Cells

variable (plan : Native o p) (y : CycleResult plan.host plan.source.links p)
    (d : o.bundle.Data)
    (m : MemoryClaims (geometry := portGeometry p.frame) plan.source.native view
      ((Crossings.fromRouter y.after).sources plan.source.records))

set_option maxHeartbeats 1500000 in
private theorem base_opening
    (read : Reads (readConfig plan.program) o.bundle plan.trace
      (readHooks (geometry := portGeometry p.frame) plan.program
        ((Crossings.fromRouter y.after).sources plan.source.records))
      d (y.reads plan.program).toInput (fun _ => (slotTarget (portGeometry p.frame) y.fields).getD 0))
    (bc : Memory.Bytecode.ConfiguredClaimsHold a plan.source.native (bytecodeOccupancy p.frame)
      (plan.source.bytecode y m) (plan.trace d))
    (output : Memory.Bytecode.ConfiguredOutput a plan.source.native (bytecodeOccupancy p.frame))
    (canonical : CanonicalClaimsHold (plan.source.nativeInput y m output)
      (fieldTable (plan.trace d))) :
    let out := (keyBatch plan.host plan.source.links).joinOutput y.result
    (plan.host.cells out).base =
      (plan.opening (plan.input out.linked.statement) out.point d).cells.base := by
  dsimp only
  rw [← y.same]
  have unpack {n : ℕ} (x : Fin n → F128) : pointOf (Vector.ofFn x) = x := by
    funext i
    simp [pointOf]
  unfold CanonicalClaimsHold at canonical
  simp only [CycleSource.nativeInput, unpack] at canonical
  have point : (y.reads plan.program).toInput.p = slice (plan.source.slotPoint y) 0 6 :=
    low_bits (plan.source.slotPoint y)
  have h₁ := read.rs1
  have h₂ := read.rs2
  have h₃ := read.rdPre
  have h₄ := read.ramRead
  rw [point] at h₁ h₂ h₃ h₄
  rw [CrossingRegistration.ram_history plan d
    ((Crossings.fromRouter y.after).sources plan.source.records) rfl] at h₄
  apply (Verifier.Stages.Router.Cycles.Values.mk.injEq _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _).mpr
  refine ⟨h₁.trans (CrossingRegistration.cycle_value (a := a) _ _ _),
    h₂.trans (CrossingRegistration.cycle_value (a := a) _ _ _),
    h₃.trans (CrossingRegistration.cycle_value (a := a) _ _ _), ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
    h₄.trans (CrossingRegistration.cycle_value (a := a) _ _ _),
    ?_, ?_, ?_, canonical.2.2.2.2.2.2.1⟩
  · exact congrArg (fun c => c.imm) bc.1
  · exact congrArg (fun c => c.fallThroughPC) bc.1
  · exact congrArg (fun c => c.pcPlusImm) bc.1
  · exact congrArg (fun c => c.pc) bc.1
  · exact congrArg (fun c => c.nextPC) bc.1
  · exact canonical.2.2.2.1.trans (CrossingRegistration.cycle_value (a := a) _ _ _)
  · exact congrArg (fun c => c.variant) bc.1
  · exact congrArg (fun c => c.shiftKind) bc.1
  · exact canonical.2.2.2.2.1.trans (CrossingRegistration.cycle_value (a := a) _ _ _)
  · exact canonical.2.2.2.2.2.1.trans (CrossingRegistration.cycle_value (a := a) _ _ _)
  · exact congrArg (fun c => c.accessKind) bc.1
  · exact congrArg (fun c => c.keyKind) bc.1
  · exact congrArg (fun c => c.branch) bc.1

end Cells

section Original

variable (plan : Native (Original.oracles f a ht) (Original.placement f a ht hr hw))
    (y : CycleResult plan.host plan.source.links (Original.placement f a ht hr hw))
    (d : f.Sheets)

set_option maxHeartbeats 1500000 in
/-- Both reports are attached to this same cycle return. The projected input
is needed only for the native cells. The link and count equations use the
live mask and retain the physical openings. -/
private theorem at_returns (W ports : Prop)
    (route : Route plan.source d)
    (valid : BadCycle.Valid (Original.placement f a ht hr hw) d)
    (good : ∀ address, BasePoint f ((Original.placement f a ht hr hw).bit d) address)
    (recover : Truth plan y d → ports) :
    MemoryCarry.AtReturns plan y d W
      (W ∧ (Truth plan y d → LivePost plan.source y d ∧ ports)) W := by
  unfold MemoryCarry.AtReturns
  intro g rp src hooks reads target v trRead trValue rd r values m
    _readOk _stable point _valueOk _record _same before retained prior
  refine ⟨⟨prior, fun read => ⟨?_, recover read⟩⟩, fun _ => prior⟩
  have ranks : LiveRanks plan.source d := MaskedStores.ranksDecode plan.source d valid good
  obtain ⟨native, allMembers⟩ := (CheckedPorts.before_iff plan.source y m d).mp before
  obtain ⟨columns, report, _, canonical, _⟩ := retained
  let z := report.ports.draws
  have links := plan.source.live_links y d m z ranks point (allMembers z)
  have counts := plan.live_counts y d m z ranks (allMembers z)
  have rows : (fun j => sheetZero ((Original.table f a).traceRow d j)) =
      fieldTable (plan.trace d) :=
    RecordValueChecked.same_trace plan.source y d (Original.binary f a d)
  obtain ⟨inc, shared⟩ := CrossingRegistration.shared_opening plan y d m native.2.1.1 rows
    (fun _ => none) columns
  have fields := canonical.1
  rw [rows] at fields
  have base := base_opening plan y d m read native.2.1.1 report.address fields
  let out := (keyBatch plan.host plan.source.links).joinOutput y.result
  have openings := CrossingRegistration.native_claims plan d out base counts.1 counts.2 inc
  refine ⟨⟨openings, ?_, shared, links.1, route, ranks⟩, links.2⟩
  intro _
  change (List.ofFn out.values).take 0 =
    (plan.registered.honestOutputs d (plan.host.bitPoint out) (plan.host.cyclePoint out)).take 0
  simp only [List.take_zero]

end Original

end BinaryJoltQed.Piop.Composition.Epoch1.ProjectedRead

namespace BinaryJoltQed.Piop.Composition.Epoch1.ProjectedRead

open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript
open Memory
open Memory.Bytecode.HostComposition (errors)
open Router.Slots (Checked)
open Router.Slots.Virtual (honestPortFields)
open Straddle (Family ValueFields)
open CrossingRegistration (Point Message decode StoreOpening LivePost Route)
open CrossingRegistration.FinalGather (History)
open CrossingRegistration.ActualGather (Triple Result exitOf)
open CrossingRegistration.ActualGather.NoM (outerSpec occupied statement)
open MemoryCarry (selection storePlan moves cost Protects)
open private MemoryCarry.Finish MemoryCarry.value_step MemoryCarry.store_finish from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.MemoryCarry
open private CrossingRegistration.checked_step CrossingRegistration.carry_checked from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.StagedBind
open private Memory.Read.Epoch1.charP_of_two from
  BinaryJoltQed.Piop.Memory.Read.Proofs.Epoch1.Records

variable {a : Admitted} {f : Spec.Epoch1.PlacedHeader}
    {ht : f.logT = a.logT} {hr : f.logKRam = a.logKRam} {hw : f.widths = a.widths}

section Bind

variable (plan : Native (Original.oracles f a ht) (Original.placement f a ht hr hw))
    (y : CycleResult plan.host plan.source.links (Original.placement f a ht hr hw))
    (d : f.Sheets)

set_option maxHeartbeats 1500000 in
/-- Use the earlier implication as a fixed prior of the existing value bind.
The extra implication out of the full input is unused. Only the projected
input is available when closing the read. -/
private theorem read_step {W G : Prop} (history : History f .store)
    (valid : BadCycle.Valid (Original.placement f a ht hr hw) d)
    (good : ∀ address, BasePoint f ((Original.placement f a ht hr hw).bit d) address)
    (finish : MemoryCarry.Finish plan y d W)
    (bridge : MemoryCarry.AtReturns plan y d W (W ∧ (Truth plan y d → G)) W) :
    Protects plan y d (W ∧ G) := by
  unfold Protects
  intro rest h
  let _ : Choreo.HasUniformChallenges (moves plan).spec := ⟨(moves plan).uniform⟩
  let tail := BytecodeFinish.schedule plan.source
  let _ : Choreo.HasUniformChallenges tail.spec := ⟨tail.uniform⟩
  let g := portGeometry f
  let rp := readPlan g
  let ports := rp.toPortPlan
  let c := readConfig plan.program
  let src := (Crossings.fromRouter y.after).sources plan.source.records
  let hooks := readHooks (geometry := g) plan.program src
  let reads := y.reads plan.program
  let target := slotTarget g y.fields
  let read := Read.Epoch1.readProtocol c (Original.bundle f) plan.source.trace rp hooks
    (reads.toInput, target)
  let v := valueView (geometry := g) plan.program (Original.table f a) src reads
  let attach := fun (u : Read.ConfiguredOutput c ports)
      (values : Value.ValueClaims (valueTables (geometry := g) plan.program (Original.table f a)
        src)) =>
    (⟨reads, target, slotTarget_present g y.fields, u, values⟩ :
      MemoryClaims (geometry := g) plan.program (Original.table f a) src)
  let value := fun u : Read.ConfiguredOutput c ports =>
    Batches.applyBatch (Value.recordProtocol _ v) (Read.ConfiguredOutput.native ports u)
      (PhaseMap.hosted .memoryValue 2)
      (fun z => BytecodeFinish.batches plan.source y (attach u z.2) plan.absent)
  let q := FreeM.append (Value.valueEvaluationProtocolSpec a.logT (Read.writerCount ports))
    fun _ => tail.spec
  have runs : ∀ u, (value u).Follows q := fun u =>
    ⟨tail.spec, rfl, fun z => BytecodeFinish.follows plan.source y (attach u z.2) plan.absent⟩
  have trivialCarry : Read.CarriesThroughRounds (fun _ => True) :=
    ⟨fun _ _ _ => trivial, fun _ bad => (bad trivial).elim⟩
  have first := checked_writer c (Original.bundle f) plan.source.trace rp
    hooks reads.toInput target d (writer_of_store f history.closes.1) trivialCarry
  let K := W ∧ (Truth plan y d → G)
  let later := errors (Value.valueEvaluationRoundError a.logT (Read.writerCount ports))
    (BytecodeFinish.combinedErrors plan.source)
  refine Checked.weaken (CrossingRegistration.checked_step (q := q) (schedule := (moves plan).spec)
    read (PhaseMap.hosted .memoryRead 3) value runs h d
    (err := Read.configuredRoundError ports a.logKRam a.logT) later (cost plan)
    (fun _ => rfl) (CrossingRegistration.carry_checked first K) ?_) ?_ (fun _ _ ok => ok)
  · intro tr rd passed
    have stable : rd.2.2 = d := EpochReadChecked.read_stable c (Original.bundle f)
      plan.source.trace rp hooks reads.toInput target d tr
    refine Checked.weaken (MemoryCarry.value_step plan y d valid good finish bridge tr passed
      (runs rd.2.1)) ?_ (fun _ _ ok => ok)
    rintro ⟨values, vector, fixed, _⟩
    exact ⟨⟨stable, values, vector, trivial⟩, fixed⟩
  · rintro ⟨⟨_, input, _⟩, prior, recover⟩
    exact ⟨prior, recover input⟩

end Bind

section Store

variable (base : Native (Original.oracles f a ht) (Original.placement f a ht hr hw))
    (route : Family → ℕ → ℕ) (history : History f .store)
    (d : f.Sheets) (outer : OracleTranscript (outerSpec a.logT))
    (x : Point f .store) (msg : Message .store) (sent : ValueFields F128)
    (ok : decode .store msg = some sent) (coeff : Triple)

set_option maxHeartbeats 1500000 in
/-- The checked store continuation on the actual original sheets. Both the
store-only and load-then-store histories use their reserved plan even with
no live entries. Only the scan argument still needs the hot chunks.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
theorem checked_live :
    let p := Original.placement f a ht hr hw
    let plan := storePlan base route history d outer x msg sent ok coeff
    Route plan.source d → BadCycle.Valid p d → (∀ address, BasePoint f (p.bit d) address) →
    Protocol.ChunksOneHot a.widths (Read.readFieldTable (plan.trace d)) →
    ∀ (v : Result p) (tr : OracleTranscript plan.source.checkedSpec),
      let run := (plan.source.run (statement plan (occupied history) v)).eval d tr
      let y := run.2.1
      (∀ chk ∈ run.1, chk.holds = true) →
      Protects plan y d (StoreOpening p d x sent ∧ LivePost plan.source y d ∧
        v.port = honestPortFields a.logT plan.host.registered.gathers (exitOf p)
          v.alpha v.prefixPoint d) := by
  intro p plan routeOk valid good chunks v tr run y passed
  let ports := v.port = honestPortFields a.logT plan.host.registered.gathers (exitOf p)
    v.alpha v.prefixPoint d
  have recover : Truth plan y d → ports := by
    intro read
    have : CharP F128 2 := Memory.Read.Epoch1.charP_of_two CharTwo.add_self_eq_zero
    have embed : ∀ j b, Read.readFieldTable (plan.trace d) j b =
        Protocol.Tables.ofBool (plan.trace d j b) := fun _ _ => rfl
    have allHot := Constraints.Run.hot_of_embed (plan.trace d) a.widths embed chunks
    have hot : ∀ j, ∀ c ∈ Protocol.Layout.bytecodeChunks a.widths ++ Protocol.Layout.ramChunks a.widths,
        Protocol.Tables.OneHot (plan.trace d j) c.1 c.2 :=
      fun j c hc => allHot j c (List.mem_append_left _ hc)
    have ranks := MaskedStores.ranksDecode plan.source d valid good
    exact CrossingRegistration.ActiveExit.ports_of_folded base (occupied history) route
      (selection base route history d outer x msg sent ok coeff) v d ranks hot tr passed
      (Reads.portReads read)
  exact read_step plan y d history valid good
    (MemoryCarry.store_finish base route history d outer x msg sent ok coeff y)
    (at_returns plan y d (StoreOpening p d x sent) ports routeOk valid good recover)

end Store

section Reader

open Commitment (reader)
open CrossingRegistration (Selections)
open CrossingRegistration.ResumeCycles (placement)

variable {s : Spec.Epoch1.Shape} (off : s.placement.integer = none) (i : Spec.Epoch1.Instance s)

set_option maxHeartbeats 1000000 in
/-- Specialize the registration to the pointers read from the original
sheets. The reference selection supplies the reader only. Both registrations
of the cycle plan are rebuilt using the closing history and this triple. -/
theorem checked_at_sheets (seed : Selections i.frame) (history : History i.frame .store)
    (d : i.frame.Sheets) (outer : OracleTranscript (outerSpec (reader i).admitted.logT))
    (x : Point i.frame .store) (msg : Message .store) (sent : ValueFields F128)
    (ok : decode .store msg = some sent) (coeff : Triple) :
    let route := CrossingRegistration.RunSlots.routeAt i d
    let base := CrossingRegistration.ResumeCycles.plan off i route seed
    let xs := selection base route history d outer x msg sent ok coeff
    let plan := CrossingRegistration.ResumeCycles.plan off i route xs
    let p := placement i
    BadCycle.Valid p d → (∀ address, BasePoint i.frame (p.bit d) address) →
    Protocol.ChunksOneHot (reader i).admitted.widths (Read.readFieldTable (plan.trace d)) →
    ∀ (v : Result p) (tr : OracleTranscript plan.source.checkedSpec),
      let run := (plan.source.run (statement plan (occupied history) v)).eval d tr
      let y := run.2.1
      (∀ chk ∈ run.1, chk.holds = true) →
      Protects plan y d (StoreOpening p d x sent ∧ LivePost plan.source y d ∧
        v.port = honestPortFields (reader i).admitted.logT plan.host.registered.gathers
          (exitOf p) v.alpha v.prefixPoint d) := by
  intro route base xs plan p
  have live : Route plan.source d := CrossingRegistration.RunSlots.routeAt_agrees off i xs d
  exact checked_live base route history d outer x msg sent ok coeff live

end Reader

end BinaryJoltQed.Piop.Composition.Epoch1.ProjectedRead
