import BinaryJoltQed.Piop.Memory.Read.Proofs.Projection

/-!
# The native opening when a load overlaps a store

Without writers the native protection residual is independent of the writer address.
A failed determinant test leaves a nonzero affine test on folds for every protection
coefficient. Thus even before proving disjointness, the reported RAM value opens a
fixed linear combination of the true read and the native protection residual.
-/

noncomputable section
namespace BinaryJoltQed.Piop.Memory.Read
open Interactive Interaction Sumcheck Matrix Protocol Verifier.Transcript
open Protocol.EvalContext (mleAt)
open PFunctor FreeM OracleComp
open scoped ENNReal NNReal
open private overlap actualSums sumsMatch actual_initial_iff projected_report Projects project_bind
  from BinaryJoltQed.Piop.Memory.Read.Proofs.Projection
open private LinearClosure LinearClosure.zero LinearClosure.sum LinearClosure.mul LinearClosure.scale LinearClosure.sub
  LinearClosure.add comparison_closure read_form fold_closure FoldLinear fold_at from
  BinaryJoltQed.Piop.Memory.Read.Proofs.FoldForm
open private keep_bound from BinaryJoltQed.Piop.Memory.Read.Proofs.Batching
open private port_certificate from BinaryJoltQed.Piop.Memory.Read.Proofs.Assembly
open private residual_no_writer from BinaryJoltQed.Piop.Memory.Read.Proofs.ProtectionDraw

attribute [local instance] fieldComparison lawfulFieldComparison

section
variable (c : ReadConfig) {O : OracleBundle} {plan : PortPlan} (h : PortHooks c O plan)
    (b : ReadBits c) (d : O.Data) (p : Fin 6 → F128)

private def Witness (x : PortDraws c.logKRam plan) :=
  ComparisonsHonest h d p _ x.1 ∧ overlap c h b d p x ≠ 0

def correctionAt (m : Fin (memoryReads plan) → F128) : F128 := by
  classical
  exact if plan.any PortFamily.writes then 0 else
    if ex : ∃ x, Witness c h b d p x then
      foldGap c h b d p m ex.choose.1 ex.choose.2 / overlap c h b d p ex.choose
    else 0

def correction : F128 := correctionAt c h b d p 0

theorem correction_writer (writes : plan.any PortFamily.writes = true) :
    correction c h b d p = 0 := by simp [correction, correctionAt, writes]

private theorem overlap_form (z : ProtectionDraw c.logKRam plan) :
    ComparisonForm h d p (portComparisons plan) (fun out => overlap c h b d p (out, z)) := by
  have cl := comparison_closure h d p (portComparisons plan)
  unfold overlap
  exact LinearClosure.sum cl fun k => LinearClosure.sum cl fun j => LinearClosure.mul cl _ (LinearClosure.sum cl fun i => read_form h d p z i k j)

private theorem overlap_linear {f : PortFamily} {fs : PortPlan} (hooks : PortHooks c O (f :: fs))
    (out : ComparisonOutcome (portComparisons (f :: fs))) :
    FoldLinear (a := writerBits (f :: fs) c.logKRam) (n := foldCount (f :: fs))
      (fun z => overlap c hooks b d p (out, z)) := by
  have cl := fold_closure (a := writerBits (f :: fs) c.logKRam) (n := foldCount (f :: fs))
  unfold overlap
  refine LinearClosure.sum cl fun k => LinearClosure.sum cl fun j => LinearClosure.mul cl _ (LinearClosure.sum cl fun i => ?_)
  simp only [PortHooks.readTable, protectionFolds]
  refine LinearClosure.add cl ?_ ?_
  · split
    · exact LinearClosure.mul cl _ (fold_at _)
    · exact LinearClosure.zero cl
  · split
    · exact LinearClosure.mul cl _ (fold_at _)
    · exact LinearClosure.zero cl

end

private theorem det_bound {n k : ℕ} (A P : F128) (D E : Fin k → F128)
    (bad : ¬ ((∀ w, A * (w ⬝ᵥ E) - P * (w ⬝ᵥ D) = 0) ∧
      ((∀ w, w ⬝ᵥ E = 0) → A = 0))) :
    Pr{let z ← $ᵗ ((Fin n → F128) × F128 × (Fin k → F128))}[
      A + z.2.2 ⬝ᵥ D + z.2.1 * (P + z.2.2 ⬝ᵥ E) = 0] ≤
      (Fintype.card F128 : ℝ≥0∞)⁻¹ := by
  apply SampleableType.prEvent_uniformSample_prod_le_of_forall_fst
  intro q
  by_cases exc : (∀ w, w ⬝ᵥ E = 0) ∧ P ≠ 0
  · apply SampleableType.prEvent_uniformSample_prod_le_of_forall_snd
    intro w
    apply prob_affine_zero (fun g => A + w ⬝ᵥ D + g * (P + w ⬝ᵥ E))
    · intro x y t
      rw [smul_eq_mul]
      ring
    · intro h
      have hz := h 0
      have ho := h 1
      rw [exc.1, add_zero] at hz ho
      exact exc.2 (by linear_combination ho - hz)
  apply SampleableType.prEvent_uniformSample_prod_le_of_forall_fst
  intro g
  apply prob_affine_zero (fun w => A + w ⬝ᵥ D + g * (P + w ⬝ᵥ E))
  · intro x y t
    simp only [add_dotProduct, smul_dotProduct, smul_eq_mul, zero_dotProduct]
    ring
  · intro h
    have hz : A + g * P = 0 := by simpa using h 0
    apply bad
    constructor
    · intro w
      have hw : w ⬝ᵥ D + g * (w ⬝ᵥ E) = 0 := by linear_combination h w - hz
      linear_combination (w ⬝ᵥ E) * hz - P * hw
    · intro he
      have hp : P = 0 := by by_contra hn; exact exc ⟨he, hn⟩
      simpa [hp] using hz

section Test
variable (c : ReadConfig) (O : OracleBundle) (b : O.Data → ReadBits c)
  {plan : PortPlan} (h : PortHooks c O plan) (d : O.Data)
  (r : ReadInput c) (m : Fin (memoryReads plan) → F128)
  (out : ComparisonOutcome (portComparisons plan))

private def A := twoPartValue r.p r.r₃ (portRamRead c h (b d) d) - r.ramReadValue
private def P := twoPartValue r.p r.r₃ (protectedResidual c (b d))
private def kept := (¬ ∃ x, Witness c h (b d) d r.p x) → A c O b h d r = 0
private def det (z : ProtectionDraw c.logKRam plan) :=
  A c O b h d r * overlap c h (b d) d r.p (out,z) -
    P c O b d r * foldGap c h (b d) d r.p m out z

private theorem test_bound {f : PortFamily} {fs : PortPlan}
    (hooks : PortHooks c O (f :: fs)) (memory : Fin (memoryReads (f :: fs)) → F128)
    (o : ComparisonOutcome (portComparisons (f :: fs)))
    (τ : Fin c.logKRam → F128) (γ : Fin 3 → F128)
    (nw : ¬ (f :: fs).any PortFamily.writes = true)
    (ok : ComparisonsHonest hooks d r.p _ o)
    (bad : ¬ (kept c O b hooks d r ∧ ∀ z, det c O b hooks d r memory o z = 0)) :
    letI := protectionDrawSampleable c.logKRam (f :: fs)
    Pr{let z ← $ᵗ (ProtectionDraw c.logKRam (f :: fs))}[
      sumsMatch c O b hooks d r memory τ γ o z] ≤ protectionError c.logKRam (f :: fs) := by
  obtain ⟨D, hd⟩ := foldGap_linear c hooks (b d) d r.p memory o
  obtain ⟨E, he⟩ := overlap_linear c (b d) d r.p hooks o
  dsimp only at he
  have hbad : ¬ ((∀ w, A c O b hooks d r * (w ⬝ᵥ E) - P c O b d r * (w ⬝ᵥ D) = 0) ∧
      ((∀ w, w ⬝ᵥ E = 0) → A c O b hooks d r = 0)) := by
    rintro ⟨test, zero⟩
    apply bad
    constructor
    · intro none
      exact zero fun w => by
        rw [← he 0 0 w]
        by_contra ne
        exact none ⟨(o,0,0,w), ok, ne⟩
    · rintro ⟨q,g,w⟩
      unfold det
      rw [hd, he]
      exact test w
  simp only [protectionError, extraProtectionLoss, ite_eq_right nw, zero_add, Nat.cast_one, one_div]
  refine le_trans ?_ (det_bound (n := writerBits (f :: fs) c.logKRam) _ _ _ _ hbad)
  apply prEvent_mono
  rintro ⟨q,g,w⟩ hz
  have eq := congrFun hz 1
  change readSums c hooks (b d) d r.p r.r₃ τ γ (o,q,g,w) 1 +
    g * overlap c hooks (b d) d r.p (o,q,g,w) =
    r.ramReadValue + portTarget (f :: fs) (o,q,g,w) memory at eq
  change A c O b hooks d r + w ⬝ᵥ D + g * (P c O b d r + w ⬝ᵥ E) = 0
  rw [← hd q g w, ← he q g w]
  have constant (x : Fin c.logKRam → F128) :
      mleAt x (combinedProtectionResidual c hooks (b d) d r.p r.r₃) = P c O b d r := by
    let : IsEmpty (Fin (writerCount (f :: fs))) := ⟨fun i =>
      nw (List.any_eq_true.mpr ⟨_, List.mem_filter.mp
        (List.get_mem ((f :: fs).filter PortFamily.writes) i)⟩)⟩
    rw [← residual_no_writer c hooks (b d) d r.p r.r₃ nw x 0]
    simp only [P, combinedProtectionResidual, portWriteResidual, twoPartValue, portWrites,
      Fintype.sum_empty, mul_zero, Finset.sum_const_zero, add_zero]
  simp [readSums, protectionCoefficient, constant] at eq
  unfold A foldGap
  linear_combination eq


private def CorrectInput (M : List F128 → Prop) :=
  (kept c O b h d r ∧ M []) ∧
    ∀ o, ComparisonsHonest h d r.p _ o → ∀ z, det c O b h d r m o z = 0

variable (M : List F128 → Prop)

private def afterTest (o : ComparisonOutcome (portComparisons plan)) :=
  (kept c O b h d r ∧ ∀ z, det c O b h d r m o z = 0) ∧
    ComparisonsHonest h d r.p _ o ∧ M []

private theorem corrected_read (nw : ¬ plan.any PortFamily.writes = true)
    (ok : CorrectInput c O b h d r m M) :
    r.ramReadValue = twoPartValue r.p r.r₃ (portRamRead c h (b d) d) -
      correctionAt c h (b d) d r.p m * P c O b d r := by
  suffices A c O b h d r = correctionAt c h (b d) d r.p m * P c O b d r by
    unfold A at this
    linear_combination -this
  unfold correctionAt
  rw [ite_eq_right nw]
  split
  next ex =>
    rw [div_mul_eq_mul_div, eq_div_iff ex.choose_spec.2, mul_comm _ (P c O b d r)]
    exact sub_eq_zero.mp (ok.2 ex.choose.1 ex.choose_spec.1 ex.choose.2)
  next ex => rw [zero_mul]; exact ok.1.1 ex

private theorem correct_comparisons (τ : OutputDraw c.logKRam (portComparisons plan)) :
    letI := comparisonsUniformChallenges (portComparisons plan)
    Certificate (comparisonsProtocol O h.target r.p (portComparisons plan) ())
      d d (CorrectInput c O b h d r m M) (afterTest c O b h d r m M)
      (comparisonsError (portComparisons plan)) := by
  have cl := comparison_closure h d r.p (portComparisons plan)
  let _ := comparisonsUniformChallenges (portComparisons plan)
  refine (comparison_certificate h d r.p _ τ (kept c O b h d r ∧ M []) 0 0
    (fun z o => det c O b h d r m o z) (fun z => LinearClosure.sub cl
      (LinearClosure.scale cl _ (overlap_form c h (b d) d r.p z))
      (LinearClosure.scale cl _ (foldGap_form c h (b d) d r.p m z)))).congr ?_ ?_
  · have reg (s : List ComparisonShape) (x : OutputDraw c.logKRam s) : registerTest s x 0 0 := by
      cases s <;> rfl
    exact ⟨fun x => ⟨x.1, x.2, reg _ τ⟩, fun x => ⟨x.1, x.2.1⟩⟩
  · intro o
    exact ⟨fun ⟨⟨u,w⟩, t, v, _⟩ => ⟨⟨u,v⟩,t,w⟩, fun ⟨⟨u,v⟩, t, w⟩ => ⟨⟨u,w⟩,t,v,rfl⟩⟩

private theorem correct_batch (nw : ¬ plan.any PortFamily.writes = true) (cmp : portComparisons plan ≠ []) (τ : Fin c.logKRam → F128) (γ : Fin 3 → F128)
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
    Projects (.challenge _ fun z => .challenge _ (k z)) d
      (afterTest c O b h d r m M out) Q err := by
  let _ := protectionDrawSampleable c.logKRam plan
  let pending := ComparisonsHonest h d r.p _ out ∧ M []
  refine ⟨.oracleChallenge (fun z => sumsMatch c O b h d r m τ γ out z ∧ pending) ?_ ?_⟩
  · rw [cost]
    intro bad
    by_cases ok : ComparisonsHonest h d r.p _ out ∧ M []
    · have invalid := fun x => bad ⟨x, ok⟩
      cases plan with
      | nil => exact (cmp rfl).elim
      | cons f fs =>
        exact (prEvent_mono _ _ _ fun _ hp => hp.1).trans
          (test_bound c O b d r h m out τ γ nw ok.1 invalid)
    · exact (prEvent_eq_zero_of_forall_not _ _ (fun _ ht => ok ht.2)).trans_le bot_le
  intro z
  let u := actualSums c O b h d r.p r.r₃ τ γ (out, z)
  let v := portTargets γ r.rs1Value r.rs2Value r.rdPreValue r.ramReadValue (out, z) m
  refine .oracleChallenge (fun β : Fin 3 → F128 => β ⬝ᵥ u = β ⬝ᵥ v ∧ pending) ?_ ?_
  · rw [batchCost]
    exact keep_bound (prob_dot_eq u v)
  intro β
  refine RBRSoundnessTree.weaken ?_ (fun _ => id) (next z β).sound.some
  exact fun bad hp => bad ⟨(actual_initial_iff c O b h d r.p r.r₃ τ γ (out, z) β _).mp hp.1, hp.2⟩

private theorem correct_port (nw : ¬ plan.any PortFamily.writes = true) (cmp : portComparisons plan ≠ []) (carry : CarriesThroughRounds M) :
    Projects (portProtocol c O b plan h (r, m)) d
      (CorrectInput c O b h d r m M)
      (fun y => ProjectedOutput c b h y.1 y.2 d ∧ M (List.ofFn (Fin.append y.1.aRam y.1.r₄)))
      (configuredRoundError plan c.logKRam c.logT) := by
  let _ := outputDrawSampleable c.logKRam (portComparisons plan)
  let _ := protectionDrawSampleable c.logKRam plan
  let _ := comparisonsUniformChallenges (portComparisons plan)
  refine ⟨.oracleChallenge (fun _ => CorrectInput c O b h d r m M)
    (fun bad => (prEvent_eq_zero_of_forall_not _ _ (fun _ => bad)).trans_le bot_le) ?_⟩
  intro τ
  suffices Projects ((comparisonsProtocol O h.target r.p (portComparisons plan) ()).bind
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
      (CorrectInput c O b h d r m M)
      (fun y => ProjectedOutput c b h y.1 y.2 d ∧ M (List.ofFn (Fin.append y.1.aRam y.1.r₄)))
      (errChild oracleRoles (configuredRoundError plan c.logKRam c.logT) τ) from this.some
  refine project_bind (correct_comparisons c O b h d r m M τ) ?_
  intro out
  let x := outputPoint (portComparisons plan) τ
  let γ := registerCoefficients (portComparisons plan) τ out
  refine correct_batch c O b h d r m M nw cmp x γ out rfl (fun _ => rfl) ?_
  intro z β
  let draws := (out, z)
  let s := β ⬝ᵥ portTargets γ r.rs1Value r.rs2Value r.rdPreValue r.ramReadValue draws m
  exact Certificate.bind (Certificate.mapped _
    (readRounds_certificate c O b h d r.p r.r₃ x γ draws β s
      (ComparisonsHonest h d r.p _ out) M carry))
    (fun y => projected_report c O b h r x γ draws β y d M)

end Test

theorem port_corrected_sound (c : ReadConfig) (O : OracleBundle) (b : O.Data → ReadBits c)
    (plan : PortPlan) (h : PortHooks c O plan) (cmp : portComparisons plan ≠ [])
    (nw : ¬ plan.any PortFamily.writes = true) (M : O.Data → List F128 → Prop) (carry : ∀ d, CarriesThroughRounds (M d)) :
    (Choreo.oracleVerifier (portProtocol c O b plan h)).rbrSoundnessUsing
      {x | x.1.1.ramReadValue = twoPartValue x.1.1.p x.1.1.r₃ (portRamRead c h (b x.2) x.2) -
        correctionAt c h (b x.2) x.2 x.1.1.p x.1.2 *
          twoPartValue x.1.1.p x.1.1.r₃ (protectedResidual c (b x.2))}
      {y | ProjectedOutput c b h y.1.1 y.1.2 y.2 ∧
        M y.2 (List.ofFn (Fin.append y.1.1.aRam y.1.1.r₄))}
      ⟨Choreo.uniformDraw (configuredProtocolSpec plan c.logKRam c.logT)⟩
      (configuredRoundError plan c.logKRam c.logT) := by
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨⟨r, m⟩, d⟩ bad => ?_
  refine RBRSoundnessTree.weaken (fun _ ok => bad (corrected_read c O b h d r m (M d) nw ok)) ?_
    (correct_port c O b h d r m (M d) nw cmp (carry d)).some
  intro tr
  rw [Choreo.oracleVerifier_validAcceptance_iff,
    (port_certificate c O b d r (M d) plan h m (carry d)).stable]
  exact id

end BinaryJoltQed.Piop.Memory.Read
