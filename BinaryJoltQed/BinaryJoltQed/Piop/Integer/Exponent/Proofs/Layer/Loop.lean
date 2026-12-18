import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Layer.Parity
import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Leaf.Security
import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Value
import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Local

/-!
# Iterating the forest layers

Before the last layer the invariant includes all pointwise parity equations. At the leaves
it includes the evaluations of these equations at the new column point. If both the node
claim and parity are false, it suffices to track the node claim. Otherwise a false input
has a specific nonzero parity discrepancy before the next layer begins.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.LayerProof

open Interactive Interaction Choreo ExponentModel OracleComp
open scoped ENNReal

local notation "F" => BF128Ghash.ConcreteBF128Ghash

variable (s : LeafSources) (a : ExponentSchedule s.system.logBits) {q : ℕ}
    (p : Fin s.system.logBits → ZMod q) (v : Fin (2 ^ a.columnLog a.terminal) → Word)
    (ad : Option (AdvicePlacement s))

/-- The loop starting from the root claim, including the leaf checks and splits. -/
def loop : OracleScript (LayerState a 0) (exponentOracles s a)
    (ExponentClaims s a) (exponentOracles s a)
    (repeatProtocolSpec (layerProtocolSpec a) a.layerCount (leafProtocolSpec a s)) :=
  repeatUp (T := LayerState a) (B := fun _ => exponentOracles s a) (W := fun _ => Unit)
    (p := layerProtocolSpec a) a.layerCount
    (fun i => exponentLayer s a p i) (leafScript s a p v)

/-- The discrepancy table of one level, repeated over the shared column domain. -/
private def residual (k : ℕ) (d : (exponentOracles s a).Data) (i : Fin (2^a.maxColumnLog)) : F :=
  parity a p (entries s a ad d) v k (i.val % 2 ^ a.columnLog k)

/-- The repeated table interpolates to the parity test on the level's own columns. -/
private theorem eval_residual (k : ℕ) (hk : k ≤ a.nonterminalCount)
    (d : (exponentOracles s a).Data) {n : ℕ} (x : Fin n → F) :
    multilinearAt (pointSegment x 0 a.maxColumnLog) (residual s a p v ad k d) =
      ∑ j ∈ Finset.range (2 ^ a.columnLog k), cubeWeight (pointSegment x 0 (a.columnLog k)) j *
        parity a p (entries s a ad d) v k j := by
  let f := parity a p (entries s a ad d) v k
  unfold residual
  rw [multilinear_range _ (fun i => f (i % 2^a.columnLog k)),
    repeat_columns _ (columns_le a hk) f, prefix_segment _ _ (columns_le a hk)]

/-- At intermediate layers keep both the full parity equations and their evaluations. -/
private def invariant (l : ℕ) : Set (LayerState a l × (exponentOracles s a).Data) :=
  {x | x ∈ correct s a p (entries s a ad) l ∧
    (l < a.layerCount → Parities a p (entries s a ad x.2) v) ∧
    ∀ k ≤ a.nonterminalCount, multilinearAt (pointSegment x.1.point 0 a.maxColumnLog)
      (residual s a p v ad k x.2) = 0}

/-- All parity evaluations are automatic at the root when the pointwise tests hold. -/
private theorem invariant_root :
    invariant s a p v ad 0 =
      {x | x ∈ correct s a p (entries s a ad) 0 ∧ Parities a p (entries s a ad x.2) v} := by
  refine Set.ext fun x => ⟨fun h => ⟨h.1, h.2.1 (height a).1⟩, fun h =>
    ⟨h.1, fun _ => h.2, ?_⟩⟩
  intro k hk
  rw [eval_residual _ _ _ _ _ _ hk]
  exact Finset.sum_eq_zero fun j hj => by rw [h.2 _ hk _ (Finset.mem_range.mp hj), mul_zero]

/-- At the bottom the node interpolation and parity tests are the leaf language. -/
private theorem invariant_leaf :
    invariant s a p v ad a.layerCount = leafLanguage s a p v ad := by
  refine Set.ext fun x => ?_
  simp only [invariant, correct, leafLanguage, Set.mem_ofPred_eq, interpolate_leaves,
    lt_self_iff_false, false_implies, true_and]
  exact and_congr_right fun _ =>
    ⟨fun h k hk => (eval_residual s a p v ad k hk x.2 x.1.point).symm.trans (h k hk),
     fun h k hk => (eval_residual s a p v ad k hk x.2 x.1.point).trans (h k hk)⟩

/-- Each layer needs only one of the product and parity soundness arguments. -/
private theorem invariant_sound (l : Fin a.layerCount) :
    (oracleVerifier (exponentLayer s a p l)).rbrSoundnessUsing
      (invariant s a p v ad l) (invariant s a p v ad (l.val+1))
      ⟨uniformDraw (layerProtocolSpec a l)⟩ (layerRoundError a l) := by
  refine local_sound _ _ _ _ fun x d hx => ?_
  by_cases hc : (x,d) ∈ correct s a p (entries s a ad) l
  · have hp : ¬Parities a p (entries s a ad d) v := by
      intro hp
      refine hx ⟨hc, fun _ => hp, ?_⟩
      intro k hk
      rw [eval_residual _ _ _ _ _ _ hk]
      exact Finset.sum_eq_zero fun j hj => by rw [hp _ hk _ (Finset.mem_range.mp hj), mul_zero]
    unfold Parities at hp
    push Not at hp
    obtain ⟨k,hk,j,hj,hne⟩ := hp
    refine ⟨_,_,_,_,exponentLayer s a p l,_,_,x,d,?_,
      parity_sound s a p l (residual s a p v ad k), ?_⟩
    · intro h
      have he := h ⟨j, hj.trans_le (Nat.pow_le_pow_right (by decide) (columns_le a hk))⟩
      exact hne (by simpa only [residual, Nat.mod_eq_of_lt hj] using he)
    · intro tr ha
      rw [oracleVerifier_validAcceptance_iff] at ha ⊢
      exact ⟨ha.1, ha.2.2.2 k hk⟩
  · refine ⟨_,_,_,_,exponentLayer s a p l,_,_,x,d,hc,
      layer_sound s a p l l.isLt (entries s a ad), ?_⟩
    intro tr ha
    rw [oracleVerifier_validAcceptance_iff] at ha ⊢
    exact ⟨ha.1, ha.2.1⟩

/-- Compose all layers and the leaf opening with exactly their scheduled errors. -/
theorem loop_sound :
    (oracleVerifier (loop s a p v)).rbrSoundnessUsing
      {x | x ∈ correct s a p (entries s a ad) 0 ∧ Parities a p (entries s a ad x.2) v}
      (outputLanguage s a ad)
      ⟨uniformDraw (repeatProtocolSpec (layerProtocolSpec a) a.layerCount (leafProtocolSpec a s))⟩
      (repeatNodes (M := fun _ => ℝ≥0∞) (roles := oracleRoles) (p := layerProtocolSpec a)
        a.layerCount (leafProtocolSpec a s) (fun i => layerRoundError a i) (leafRoundError a s)) := by
  rw [← invariant_root]
  refine rbrSoundness_repeatUp (T := LayerState a) (B := fun _ => exponentOracles s a) (W := fun _ => Unit)
    (p := layerProtocolSpec a) a.layerCount (fun i => exponentLayer s a p i) (leafScript s a p v)
    (invariant s a p v ad) (fun i => layerRoundError a i) (invariant_sound s a p v ad) ?_
  rw [invariant_leaf]
  exact leaf_sound s a p v ad

/-- Honest layers preserve all pointwise parities until they imply the leaf tests. -/
theorem loop_complete :
    PerfectlyComplete (loop s a p v)
      {x | x.1 ∈ correct s a p (entries s a none) 0 ∧ Parities a p (entries s a none x.1.2) v}
      {x | x.1 ∈ exponentClaimsLanguage s a} := by
  let P := fun d => Parities a p (entries s a none d) v
  have he : ∀ (l : ℕ) (x : LayerState a l × (exponentOracles s a).Data),
      x ∈ correct s a p (entries s a none) l ↔
      x.1.claim = multilinearAt x.1.point (a.nodeTable p (frontTables s a x.2) l) := by
    intro l x
    rw [← nodeTable_bits]
    rfl
  have hi : {x : (LayerState a 0 × (exponentOracles s a).Data) × Unit |
      x.1 ∈ correct s a p (entries s a none) 0 ∧ Parities a p (entries s a none x.1.2) v} =
      honest s a p P 0 :=
    Set.ext fun x => (and_congr_left (fun _ => he _ x.1)).trans and_comm
  rw [hi]
  refine PerfectlyComplete.repeatUp (T := LayerState a) (B := fun _ => exponentOracles s a) (W := fun _ => Unit)
    (p := layerProtocolSpec a) a.layerCount (body := fun i => exponentLayer s a p i)
    (tail := leafScript s a p v) (honest s a p P) (fun i => layer_complete s a p i i.isLt P) ?_
  rintro ⟨x,d⟩ w ⟨hp,hx⟩
  apply leaf_complete s a p v (x,d) w
  have hc := (he a.layerCount (x,d)).mpr hx
  refine ⟨?_, parities_eval a p _ v hp x.point⟩
  exact hc.trans (interpolate_leaves a p (entries s a none d) x.point)

end BinaryJoltQed.Piop.Integer.LayerProof
