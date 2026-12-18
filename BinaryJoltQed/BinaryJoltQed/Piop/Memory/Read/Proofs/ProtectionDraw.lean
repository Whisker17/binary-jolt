import BinaryJoltQed.Piop.Memory.Read.Proofs.DrawBounds

/-!
# The protection challenge

For a fixed writer address, the protection coefficient and all read folds form one affine
test. Its coefficients can vanish together only if the read claims hold and the protection
residual vanishes at that address. Without a writer the residual is constant.
-/

namespace BinaryJoltQed.Piop.Memory.Read

open scoped ENNReal
open Interactive Matrix OracleComp
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Protocol.EvalContext (mleAt)

/-- The read folds and protection coefficient test all affine coefficients simultaneously. -/
private theorem prob_fold_zero {m : ℕ} (a b : F128) (v : Fin m → F128)
    (h : ¬ (a = 0 ∧ v = 0 ∧ b = 0)) :
    Pr{let d ← $ᵗ (F128 × (Fin m → F128))}[a + d.2 ⬝ᵥ v + d.1 * b = 0] ≤
      (Fintype.card F128 : ℝ≥0∞)⁻¹ := by
  apply prob_affine_zero (fun d : F128 × (Fin m → F128) => a + d.2 ⬝ᵥ v + d.1 * b)
  · intro x y t
    simp only [Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, Prod.fst_zero,
      Prod.snd_zero, smul_eq_mul, add_dotProduct, smul_dotProduct, zero_dotProduct]
    ring
  · intro hZero
    have ha : a = 0 := by simpa using hZero (0, 0)
    refine h ⟨ha, funext fun i => ?_, ?_⟩
    · simpa [ha, single_dotProduct] using hZero (0, Pi.single i 1)
    · simpa [ha] using hZero (1, 0)

/-- Split off the addresses at which the affine test vanishes identically. -/
private theorem prob_address_fold_zero {n m : ℕ} (a : F128) (v : Fin m → F128)
    (b : (Fin n → F128) → F128) (loss : ℕ)
    (hAddress : a = 0 → v = 0 →
      Pr{let x ← $ᵗ (Fin n → F128)}[b x = 0] ≤ (loss : ℝ≥0∞) / Fintype.card F128) :
    Pr{let d ← $ᵗ ((Fin n → F128) × F128 × (Fin m → F128))}[
      a + d.2.2 ⬝ᵥ v + d.2.1 * b d.1 = 0] ≤
        ((loss + 1 : ℕ) : ℝ≥0∞) / Fintype.card F128 := by
  let bad := fun x => a = 0 ∧ v = 0 ∧ b x = 0
  rw [Nat.cast_add, Nat.cast_one, ENNReal.add_div, one_div]
  refine (prEvent_le_prEvent_add_prEvent_and_not _ _ (fun d => bad d.1)).trans (add_le_add ?_ ?_)
  · rw [SampleableType.prEvent_uniformSample_fst bad]
    by_cases h : a = 0 ∧ v = 0
    · refine le_trans ?_ (hAddress h.1 h.2)
      exact prEvent_mono _ _ _ fun _ hx => hx.2.2
    · exact (prEvent_eq_zero_of_forall_not _ _ fun _ hx => h ⟨hx.1, hx.2.1⟩).trans_le bot_le
  · apply SampleableType.prEvent_uniformSample_prod_le_of_forall_fst
    intro x
    by_cases h : bad x
    · exact (prEvent_eq_zero_of_forall_not _ _ fun _ hx => hx.2 h).trans_le bot_le
    · refine le_trans ?_ (prob_fold_zero a (b x) v h)
      exact prEvent_mono _ _ _ fun _ hx => hx.1

/-- With a writer, the writer point has one coordinate per address bit. -/
private theorem prob_full_address {n m : ℕ} (hm : m = n) (r : Fin (2 ^ n) → F128)
    (h : ¬ ∀ k, r k = 0) :
    Pr{let x ← $ᵗ (Fin m → F128)}[
      mleAt (fun i : Fin n => if hi : i.val < m then x ⟨i.val, hi⟩ else 0) r = 0] ≤
        (n : ℝ≥0∞) / Fintype.card F128 := by
  subst m
  simpa only [Fin.isLt, dite_true, Fin.eta] using prob_mle_zero r h

/-- Without a port writer the native residual is constant across addresses. -/
private theorem residual_no_writer (config : ReadConfig) {oracle : OracleBundle} {plan : PortPlan}
    (hooks : PortHooks config oracle plan) (bits : ReadBits config) (data : oracle.Data)
    (p : Fin 6 → F128) (r₃ : Fin config.logT → F128) (h : ¬ plan.any PortFamily.writes = true)
    (x : Fin config.logKRam → F128) (k : Fin (2 ^ config.logKRam)) :
    combinedProtectionResidual config hooks bits data p r₃ k =
      mleAt x (combinedProtectionResidual config hooks bits data p r₃) := by
  let : IsEmpty (Fin (writerCount plan)) := ⟨fun i =>
    h (List.any_eq_true.mpr ⟨_, List.mem_filter.mp
      (List.get_mem (plan.filter PortFamily.writes) i)⟩)⟩
  have hOne := Exec.mleAt_one x
  simp only [mleAt, mul_one] at hOne
  simp only [combinedProtectionResidual, portWriteResidual, twoPartValue, portWrites,
    Fintype.sum_empty, mul_zero, Finset.sum_const_zero, add_zero, mleAt, ← Finset.sum_mul,
    hOne, one_mul]

/-- The protection draw bounds both read and protection discrepancies. -/
theorem protection_bound (config : ReadConfig) {oracle : OracleBundle} (plan : PortPlan)
    (hooks : PortHooks config oracle plan) (bits : ReadBits config) (data : oracle.Data)
    (p : Fin 6 → F128) (r₃ : Fin config.logT → F128) (a : F128) (v : Fin (foldCount plan) → F128)
    (h : ¬ (a = 0 ∧ v = 0 ∧ ∀ k, combinedProtectionResidual config hooks bits data p r₃ k = 0)) :
    letI := protectionDrawSampleable config.logKRam plan
    Pr{let d ← $ᵗ (ProtectionDraw config.logKRam plan)}[
      a + (protectionFolds plan d ⬝ᵥ v) + protectionCoefficient plan d *
        mleAt (writerAddress plan d) (combinedProtectionResidual config hooks bits data p r₃) = 0] ≤
          protectionError config.logKRam plan := by
  cases plan with
  | nil =>
    let r := combinedProtectionResidual config hooks bits data p r₃
    have hv : v = 0 := funext fun i => Fin.elim0 i
    rw [hv]
    change Pr{let x ← $ᵗ F128}[a + (0 : Fin (foldCount []) → F128) ⬝ᵥ 0 + x * mleAt 0 r = 0] ≤
      (Fintype.card F128 : ℝ≥0∞)⁻¹
    rw [zero_dotProduct, add_zero]
    apply prob_affine_zero (fun x => a + x * mleAt 0 r)
    · intro x y t
      rw [smul_eq_mul]
      ring
    · intro hZero
      have ha : a = 0 := by simpa using hZero 0
      have hr : mleAt 0 r = 0 := by simpa [ha] using hZero 1
      exact h ⟨ha, hv, fun k => (residual_no_writer config hooks bits data p r₃
        (by simp) 0 k).trans hr⟩
  | cons family rest =>
    let plan := family :: rest
    let r := combinedProtectionResidual config hooks bits data p r₃
    let address := fun (x : Fin (writerBits plan config.logKRam) → F128) (i : Fin config.logKRam) =>
      if hi : i.val < writerBits plan config.logKRam then x ⟨i.val, hi⟩ else 0
    refine prob_address_fold_zero a v (fun x => mleAt (address x) r)
      (extraProtectionLoss plan config.logKRam) ?_
    intro ha hv
    have hNonzero : ¬ ∀ k, r k = 0 := fun hr => h ⟨ha, hv, hr⟩
    by_cases hWriter : plan.any PortFamily.writes = true
    · have hBits : writerBits plan config.logKRam = config.logKRam := by
        simp [writerBits, hWriter]
      refine (prob_full_address hBits r hNonzero).trans ?_
      rw [div_eq_mul_inv, div_eq_mul_inv]
      exact mul_le_mul_of_nonneg_right (Nat.cast_le.mpr (by simp [extraProtectionLoss, hWriter]))
        bot_le
    · refine (prEvent_eq_zero_of_forall_not _ _ ?_).trans_le bot_le
      intro x hx
      exact hNonzero fun k =>
        (residual_no_writer config hooks bits data p r₃ hWriter (address x) k).trans hx

end BinaryJoltQed.Piop.Memory.Read
