import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Cube

/-!
# Evaluation and degree of the record member

The record polynomial meets the degree bound in every variable and evaluates to the verifier's
terminal expression at the host point.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge

open MvPolynomial Hosted Verifier.Transcript Interactive

variable {n : ℕ}

/-- Evaluating the live mask gives exactly the mass of the live prefix. -/
private lemma eval_liveMask (p : Fin n → F128) (live : ℕ) :
    eval p (liveMask n live) = liveMass p live := by
  simp only [liveMask, map_sum, eval_cubeWeightPolynomial, liveMass]

/-- At a Boolean vertex the live mask is the live-record indicator. -/
private lemma liveMask_vertex (i : Fin (2 ^ n)) {live : ℕ} (h : live ≤ 2 ^ n) :
    eval (bitVertex i) (liveMask n live) = if i.val < live then 1 else 0 := by
  rw [eval_liveMask, liveMass_eq_sum _ h]
  have hvertex := eval_tableExtension_vertex (fun j : Fin (2 ^ n) =>
    if j.val < live then 1 else 0) i
  simpa only [eval_tableExtension, multilinearAt, mul_ite, mul_one, mul_zero] using hvertex

/-- Each basis polynomial in the live mask has individual degree one or less. -/
private lemma degreeOf_liveMask {live : ℕ} (h : live ≤ 2 ^ n) (i : Fin n) :
    (liveMask n live).degreeOf i ≤ 1 := by
  refine (degreeOf_sum_le i _ _).trans (Finset.sup_le fun j hj => ?_)
  have hindex : j < 2 ^ n := (Finset.mem_range.mp hj).trans_le h
  rw [cubeWeightPolynomial_eq (n := n) ⟨j, hindex⟩]
  exact eqPolynomial_degreeOf _ _

/-- Interpolating equality weights in the second argument gives the equality kernel. -/
private lemma eval_equality_table (x y : Fin n → F128) :
    eval y (tableExtension (fun i => cubeWeight x i)) = Records.pointEq x y := by
  rw [tableExtension_eq_MLE, Records.pointEq, ← eqTilde_eq_prod x y, eqTilde]
  apply congrArg (eval y)
  symm
  refine eq_MLE_of_degreeOf_le_one_of_eval_zeroOne_eq _ _ (eqPolynomial_degreeOf _) ?_
  intro v
  rw [Function.comp_apply, cubeWeight_eq_eval, Equiv.symm_apply_apply, eqPolynomial_symm]

/-- Evaluate a substituted polynomial by evaluating each replacement first. -/
private lemma eval_substitution {σ : Type} (p : Fin n → F128)
    (g : σ → MvPolynomial (Fin n) F128) (f : MvPolynomial σ F128) :
    eval p (aeval g f) = eval (fun i => eval p (g i)) f := by
  rw [aeval_eq_bind₁]
  exact eval₂Hom_bind₁ (RingHom.id F128) p g f

variable {O : OracleBundle} (view : BridgeView O) (certificate : PointerCertificateView view)
  (weights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
  (bits : Fin wordBits → F128) (cycles : Fin view.logT → F128)
  (draws : Fin (pointerDrawCount view certificate) → F128) (data : O.Data)

/-- Mirror coefficients affect the padding read but never a direct digit read. -/
private lemma direct_read (mirror : Fin certificate.mirrorCount → F128)
    (u : Fin certificate.digitCount) (record : Fin (2 ^ view.logRecords)) :
    certificate.readTable data cycles mirror (certificate.digit u) record =
      certificate.readTable data cycles 0 (certificate.digit u) record := by
  have hne : certificate.digit u ≠ Fin.last certificate.mirrorCount := by
    intro heq
    have h := congrArg Fin.val heq
    simp only [PointerCertificateView.digit, Fin.val_castAdd, Fin.val_last,
      PointerCertificateView.mirrorCount] at h
    omega
  simp only [PointerCertificateView.readTable, PointerCertificateView.readConstant,
    PointerCertificateView.readWeight, PointerCertificateView.valueWeight, ite_eq_right hne]

/-- On certified records only the weighted digit product contributes to the sum. -/
private lemma record_vertex (certified : PointerCertified certificate data cycles)
    (i : Fin (2 ^ view.logRecords)) :
    eval (bitVertex i) (recordSummand view certificate weights bits cycles draws data) =
      (recordWeightTable weights bits (gatherCoefficients draws) i +
        coverageCoefficient draws * (if i.val < view.live then 1 else 0)) *
        digitProduct certificate data cycles i := by
  have hres := certified (mirrorCoefficients draws) i
  unfold pointerResidual PointerCertificateView.residual at hres
  simp only [recordSummand, PointerCertificateView.residual, map_add, map_mul, map_prod,
    map_one, map_sum, aeval_X, aeval_C, algebraMap_eq, eval_C, eval_X, Option.elim,
    eval_tableExtension_vertex, liveMask_vertex _ view.live_le] at hres ⊢
  rw [hres, mul_zero, add_zero]
  unfold digitProduct
  simp only [direct_read view certificate cycles data (mirrorCoefficients draws)]

/-- The claim sent to the host is the sum over records when the pushed weights are true. -/
lemma record_sum (pushed : Fin view.sourceCount → F128)
    (hpushed : ∀ source, pushed source = ∑ i : Fin (2 ^ view.logRecords),
      weightAtBit (weights source) bits i * digitProduct certificate data cycles i)
    (certified : PointerCertified certificate data cycles) :
    recordInputClaim draws pushed (∑ i : Fin (2 ^ view.logRecords),
      if i.val < view.live then digitProduct certificate data cycles i else 0) =
      cubeSum (recordSummand view certificate weights bits cycles draws data) := by
  rw [cubeSum_eq_sum, recordInputClaim]
  simp only [record_vertex view certificate weights bits cycles draws data certified,
    recordWeightTable, add_mul, Finset.sum_add_distrib, Finset.sum_mul, hpushed,
    Finset.mul_sum, mul_assoc]
  rw [Finset.sum_comm]
  simp only [ite_mul, one_mul, zero_mul, mul_ite, mul_zero]

/-- The lifted mirror and padding residual is quadratic in each record coordinate. -/
private lemma residual_degree (mirror : Fin certificate.mirrorCount → F128)
    (g : Option (Fin certificate.readCount) → MvPolynomial (Fin view.logRecords) F128)
    (i : Fin view.logRecords) (hg : ∀ j, (g j).degreeOf i ≤ 1) :
    (aeval g (certificate.residual cycles mirror)).degreeOf i ≤ 2 := by
  simp only [PointerCertificateView.residual, map_add, map_mul, map_one, map_sum,
    aeval_C, algebraMap_eq, aeval_X]
  refine (degreeOf_add_le i _ _).trans (max_le ?_ ?_)
  · exact (degreeOf_mul_le i _ _).trans (Nat.add_le_add
      ((degreeOf_add_le i _ _).trans (max_le (by simp) (hg _))) (hg _))
  · refine (degreeOf_sum_le i _ _).trans (Finset.sup_le fun j _ => ?_)
    refine (degreeOf_C_mul_le _ _ _).trans ((degreeOf_add_le i _ _).trans (max_le ?_ ?_))
    · simp
    · exact (degreeOf_mul_le i _ _).trans (Nat.add_le_add (hg _) (hg _))

/-- The weight adds one degree to the digit product and equality adds one to the residual. -/
lemma record_degree (i : Fin view.logRecords) :
    (recordSummand view certificate weights bits cycles draws data).degreeOf i ≤
      max (certificate.digitCount + 1) 3 := by
  unfold recordSummand
  refine (degreeOf_add_le i _ _).trans (max_le_max ?_ ?_)
  · rw [Nat.add_comm]
    refine (degreeOf_mul_le i _ _).trans (Nat.add_le_add ?_ ?_)
    · exact (degreeOf_add_le i _ _).trans (max_le (degreeOf_tableExtension _ _)
        ((degreeOf_C_mul_le _ _ _).trans (degreeOf_liveMask view.live_le i)))
    · refine (degreeOf_prod_le i _ _).trans ?_
      simpa using Finset.sum_le_sum (s := Finset.univ) (fun u _ =>
        degreeOf_tableExtension (certificate.readTable data cycles (mirrorCoefficients draws)
          (certificate.digit u)) i)
  · refine (degreeOf_mul_le i _ _).trans (Nat.add_le_add (degreeOf_tableExtension _ _) (show _ ≤ 2 from ?_))
    refine residual_degree view certificate cycles _ _ i ?_
    rintro (_ | j)
    · exact degreeOf_liveMask view.live_le i
    · exact degreeOf_tableExtension _ _

/-- The cap never changes the polynomial in a record member. -/
lemma recordMember_summand :
    (recordMember view certificate weights bits cycles draws).summand data =
      recordSummand view certificate weights bits cycles draws data := by
  exact ite_eq_left (record_degree view certificate weights bits cycles draws data)

/-- Evaluating the record polynomial at the host point gives the verifier's terminal. -/
lemma record_terminal (p : Fin view.logRecords → F128) :
    let member := recordMember view certificate weights bits cycles draws
    ∀ host : HostView view.logRecords certificate.readCount,
      host.windowPoint = p → host.ownOutputs = member.outputs data p →
      member.expectedFinalClaim host = eval p (member.summand data) := by
  intro member host hp hout
  dsimp only [member] at hout ⊢
  rw [recordMember_summand]
  simp only [recordMember, hp, hout, recordSummand, map_add, map_mul, map_prod, eval_C,
    eval_equality_table, eval_liveMask, eval_substitution]
  simp only [eval_tableExtension]
  refine congrArg₂ (· + ·) rfl (congrArg₂ (· * ·) rfl ?_)
  apply congrArg (fun g => eval g (certificate.residual cycles (mirrorCoefficients draws)))
  funext j
  cases j
  · exact (eval_liveMask p view.live).symm
  · exact (eval_tableExtension p _).symm

end BinaryJoltQed.Piop.Integer.Bridge
