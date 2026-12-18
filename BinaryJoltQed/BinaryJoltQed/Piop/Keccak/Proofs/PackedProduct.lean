import BinaryJoltQed.Piop.Keccak.Proofs.Packing
import Mathlib.Algebra.BigOperators.Intervals

/-!
# The packed product of a Keccak GKR layer

Convolution evaluates to multiplication because the bit masks have bounded support. Packing
the two products of each χ gate gives one coefficient vector whose projection recovers the
claim without ι and whose evaluation starts the pack sum-check.
-/

namespace BinaryJoltQed.Piop.Keccak

variable {F : Type} [Field F] {shape : Shape}

/-- A sum of a function supported below `n` may drop terms from `n` onward. -/
private theorem trim_sum {n m : ℕ} (h : n ≤ m) (f : ℕ → F) (hf : ∀ i, n ≤ i → f i = 0) :
    ∑ i ∈ Finset.range m, f i = ∑ i ∈ Finset.range n, f i := by
  symm
  exact Finset.sum_subset (Finset.range_mono h) fun i _ hi =>
    hf i (le_of_not_gt (fun hi' => hi (Finset.mem_range.mpr hi')))

/-- A convolution of length-`n` vectors has no terms above degree `2n - 2`. -/
private theorem convolution_eval {n : ℕ} (f g : ℕ → F)
    (hf : ∀ i, n ≤ i → f i = 0) (hg : ∀ i, n ≤ i → g i = 0) :
    (∑ c ∈ Finset.range (2 * n - 1), ∑ t ∈ Finset.range (c + 1), f t * g (c - t)) =
      (∑ i ∈ Finset.range n, f i) * ∑ i ∈ Finset.range n, g i := by
  rw [Finset.sum_range_diag_flip (2 * n - 1) (fun i j => f i * g j), Finset.sum_mul]
  rw [trim_sum (n := n) (by omega)]
  · apply Finset.sum_congr rfl
    intro i hi
    rw [← Finset.mul_sum, trim_sum (n := n) _ g hg]
    simp only [Finset.mem_range] at hi
    omega
  · intro i hi
    simp [hf i hi]

/-- Low pack coordinates and high segment coordinates contribute independent factors. -/
private theorem eqAt_pair {a b : ℕ} (p : Fin (a + b) → F) (i : Fin (2 ^ a)) (j : ℕ) :
    eqAt p (i.val + 2 ^ a * j) =
      eqAt (fun k : Fin a => p (Fin.castAdd b k)) i.val *
      eqAt (fun k : Fin b => p (Fin.natAdd a k)) j := by
  unfold eqAt
  rw [Fin.prod_univ_add]
  congr 1
  · apply Finset.prod_congr rfl
    intro k _
    have h := Nat.testBit_mod_two_pow (i.val + 2 ^ a * j) a k.val
    rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt i.isLt] at h
    simp only [k.isLt, decide_true, Bool.true_and] at h
    simp only [Fin.val_castAdd, h]
  · apply Finset.prod_congr rfl
    intro k _
    have h := Nat.testBit_div_two_pow (n := a) (i.val + 2 ^ a * j) k.val
    rw [Nat.add_mul_div_left _ _ (Nat.two_pow_pos a), Nat.div_eq_of_lt i.isLt, Nat.zero_add] at h
    simp only [Fin.val_natAdd, Nat.add_comm a k.val, h]

/-- Summing out the low coordinates leaves their total mass times the high-coordinate sum. -/
private theorem sum_eqAt_pair {a b : ℕ} (p : Fin (a + b) → F) (g : ℕ → F) :
    (∑ y : Fin (2 ^ (a + b)), eqAt p y.val * g (y.val / 2 ^ a)) =
      (∑ i : Fin (2 ^ a), eqAt (fun k : Fin a => p (Fin.castAdd b k)) i.val) *
      ∑ j : Fin (2 ^ b), eqAt (fun k : Fin b => p (Fin.natAdd a k)) j.val * g j.val := by
  have size : 2 ^ (a + b) = 2 ^ b * 2 ^ a := by rw [pow_add, mul_comm]
  rw [sum_low_high size, Finset.sum_mul]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  change eqAt p (i.val + 2 ^ a * j.val) * g ((i.val + 2 ^ a * j.val) / 2 ^ a) = _
  rw [eqAt_pair, Nat.add_mul_div_left _ _ (Nat.two_pow_pos a), Nat.div_eq_of_lt i.isLt,
    Nat.zero_add, mul_assoc]

/-- Equality weights on a Boolean cube sum to one, including the zero-dimensional cube. -/
private theorem sum_eqAt_one {n : ℕ} (p : Fin n → F) :
    (∑ y : Fin (2 ^ n), eqAt p y.val) = 1 := by
  induction n with
  | zero => simp [eqAt]
  | succ n ih =>
    have h := sum_eqAt_pair (a := n) (b := 1) p (fun _ => 1)
    simp only [mul_one, ih, one_mul] at h
    rw [h]
    simp [eqAt]

/-- The round constant is independent of the pack and absent on padded segments. -/
private theorem sum_iota (step : Fin shape.depth) (claim : Claim shape F) :
    (∑ y : Fin (2 ^ shape.yVars), eqAt claim.point y.val *
      ∑ j : Fin 1600, claim.weights j * bitValue
        (if y.val / 2 ^ shape.packVars < shape.segments then
          iota (shape.roundIndex (y.val / 2 ^ shape.packVars) step.val) j else 0)) =
      iotaTerm step claim := by
  let g := fun m : ℕ => ∑ j : Fin 1600, claim.weights j * bitValue
    (if m < shape.segments then iota (shape.roundIndex m step.val) j else 0)
  rw [sum_eqAt_pair (a := shape.packVars) (b := shape.segLog) claim.point g, sum_eqAt_one, one_mul]
  change (∑ m : Fin (2 ^ shape.segLog), eqAt (segmentPoint claim.point) m.val * g m.val) = _
  unfold iotaTerm
  let h : shape.segments ≤ 2 ^ shape.segLog := Nat.le_pow_clog (by decide : 1 < 2) _
  symm
  refine Fintype.sum_of_injective (Fin.castLE h) (Fin.castLE_injective _) _ _ ?_ ?_
  · intro m hm
    have hm' : ¬m.val < shape.segments := fun lt => hm ⟨⟨_, lt⟩, rfl⟩
    simp [g, hm', bitValue]
  · intro m
    simp [g, m.isLt]

/-- Product coefficients before projection, lifted from binary coefficients to the field. -/
private def packedPair (rmfe : Rmfe) (a b : Fin 16 → ZMod 2) (c : Fin rmfe.productBits) : F :=
  bitValue (Rmfe.polyMul (rmfe.embedding a) (rmfe.embedding b) c.val)

/-- A χ gate is the sum of two products, with the linear term multiplied by the all-ones pack. -/
private def packedGate (rmfe : Rmfe) (u : ℕ → Fin 16 → ZMod 2) (c : Fin rmfe.productBits) : F :=
  packedPair rmfe (fun _ => 1) (u 0) c +
    packedPair rmfe (fun i => 1 + u 1 i) (u 2) c

/-- The three inputs to a packed gate come from adjacent columns after θ, ρ and π. -/
private def gateInputs (shape : Shape) (before : States) (y : ℕ) (j : Fin 1600)
    (shift : ℕ) (i : Fin 16) : ZMod 2 :=
  linear (before (16 * (y % 2 ^ shape.packVars) + i.val) (y / 2 ^ shape.packVars))
    (along j shift)

/-- One product vector per layer, formed before the evaluation challenge. -/
private def packedProduct (rmfe : Rmfe) (claim : Claim shape F) (before : States)
    (c : Fin rmfe.productBits) : F :=
  ∑ y : Fin (2 ^ shape.yVars), eqAt claim.point y.val *
    ∑ j : Fin 1600, claim.weights j * packedGate rmfe (gateInputs shape before y.val j) c

/-- Projection and evaluation commute with the weighted sum over gates. -/
private theorem sum_packedProduct (rmfe : Rmfe) (claim : Claim shape F) (before : States)
    (w : Fin rmfe.productBits → F) :
    ∑ c, packedProduct rmfe claim before c * w c =
      ∑ y : Fin (2 ^ shape.yVars), eqAt claim.point y.val *
        ∑ j : Fin 1600, claim.weights j *
          ∑ c, packedGate rmfe (gateInputs shape before y.val j) c * w c := by
  simp only [packedProduct, Finset.sum_mul, mul_assoc]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun y _ => ?_
  rw [← Finset.mul_sum, Finset.sum_comm]
  simp only [Finset.mul_sum]

/-- A Boolean local point selects its position weight. -/
private theorem weightsAt_position (weights : Fin 1600 → F) (j : Fin 1600) :
    weightsAt weights (boolPoint j.val) = weights j := by
  let pad := Fin.castLE (by decide : 1600 ≤ 2 ^ localVars)
  have h (k : Fin 1600) : eqAt (boolPoint (F := F) (n := localVars) j.val) k.val =
      if j = k then 1 else 0 := by
    simpa only [pad, Fin.val_castLE, (Fin.castLE_injective _).eq_iff] using
      eqAt_boolPoint (F := F) (pad j) (pad k)
  simp [weightsAt, h, ite_mul]

/-- The Boolean position sum uses the actual positions, since padding kills all packed inputs. -/
private theorem sum_boolean_poly (frame : LayerFrame shape F) (y : Fin (2 ^ shape.yVars)) :
    (∑ j : Fin (2 ^ localVars), frame.poly (boolPoint y.val) (boolPoint j.val)) =
      ∑ j : Fin 1600, frame.weights j *
        ((∑ i, instanceWeights frame.rmfe frame.productPoint i) * frame.linearTable 0 y.val j.val +
          ((∑ i, instanceWeights frame.rmfe frame.productPoint i) + frame.linearTable 1 y.val j.val) *
            frame.linearTable 2 y.val j.val) := by
  let kappa := ∑ i, instanceWeights frame.rmfe frame.productPoint i
  let f := fun j : ℕ => weightsAt frame.weights (boolPoint j) *
    (kappa * frame.linearTable 0 y.val j +
      (kappa + frame.linearTable 1 y.val j) * frame.linearTable 2 y.val j)
  have h (j : ℕ) (hj : 1600 ≤ j) : f j = 0 := by
    simp [f, LayerFrame.linearTable, not_lt.mpr hj]
  simp only [LayerFrame.poly, linearAt_boolPoint]
  rw [sum_positions f h]
  simp only [f, kappa, weightsAt_position]

variable [CharP F 2] {rmfe : Rmfe}

/-- Evaluating a binary convolution after lifting to the field multiplies the evaluations. -/
private theorem packedPair_eval (hcorrect : rmfe.Correct) (a b : Fin 16 → ZMod 2) (s : F) :
    polyEval (packedPair rmfe a b) s =
      polyEval (fun i : Fin rmfe.embedBits => bitValue (rmfe.embedding a i.val)) s *
        polyEval (fun i : Fin rmfe.embedBits => bitValue (rmfe.embedding b i.val)) s := by
  let f := fun (v : Fin 16 → ZMod 2) (i : ℕ) => bitValueHom F (rmfe.embedding v i) * s ^ i
  have support (v : Fin 16 → ZMod 2) (i : ℕ) (hi : rmfe.embedBits ≤ i) : f v i = 0 := by
    have h : rmfe.embedding v i = 0 := by
      apply Finset.sum_eq_zero
      intro j _
      exact ite_eq_right (fun h => Nat.not_lt.mpr hi (hcorrect.1 j i h))
    simp [f, h]
  unfold polyEval packedPair
  simp only [bitValue_eq]
  rw [Fin.sum_univ_eq_sum_range (f a), Fin.sum_univ_eq_sum_range (f b),
    ← convolution_eval (f a) (f b) (support a) (support b), ← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun c _ => ?_
  simp only [Rmfe.polyMul, map_sum, map_mul, Finset.sum_mul]
  rw [← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun t _ => ?_
  dsimp only [f]
  rw [mul_mul_mul_comm (bitValueHom F _) (s ^ t.val), ← pow_add,
    Nat.add_sub_of_le (Nat.le_of_lt_succ t.isLt)]

/-- Evaluating the gate gives the packed expression checked by the layer. -/
private theorem packedGate_eval (hcorrect : rmfe.Correct)
    (heval : ∀ (a : Fin 16 → ZMod 2) (s : F),
      polyEval (fun i : Fin rmfe.embedBits => bitValue (rmfe.embedding a i.val)) s =
        ∑ i, instanceWeights rmfe s i * bitValue (a i))
    (u : ℕ → Fin 16 → ZMod 2) (s : F) :
    polyEval (packedGate rmfe u) s =
      (∑ i, instanceWeights rmfe s i) * (∑ i, instanceWeights rmfe s i * bitValue (u 0 i)) +
      ((∑ i, instanceWeights rmfe s i) + (∑ i, instanceWeights rmfe s i * bitValue (u 1 i))) *
        ∑ i, instanceWeights rmfe s i * bitValue (u 2 i) := by
  have hadd (p q : Fin rmfe.productBits → F) :
      polyEval (fun c => p c + q c) s = polyEval p s + polyEval q s := by
    simp only [polyEval, add_mul, Finset.sum_add_distrib]
  unfold packedGate
  rw [hadd, packedPair_eval hcorrect, packedPair_eval hcorrect]
  simp only [heval]
  simp only [bitValue_eq, map_one, map_add, mul_add, mul_one, Finset.sum_add_distrib]

/-- Projection of a gate is the weighted sum of sixteen bitwise χ operations. -/
private theorem packedGate_project
    (hproject : ∀ (mu : Fin 16 → F) (a b : Fin 16 → ZMod 2),
      projectProduct rmfe mu (packedPair rmfe a b) = ∑ i, mu i * bitValue (a i * b i))
    (mu : Fin 16 → F) (u : ℕ → Fin 16 → ZMod 2) :
    projectProduct rmfe mu (packedGate rmfe u) =
      ∑ i, mu i * bitValue (u 0 i + (1 + u 1 i) * u 2 i) := by
  have hadd (p q : Fin rmfe.productBits → F) :
      projectProduct rmfe mu (fun c => p c + q c) =
        projectProduct rmfe mu p + projectProduct rmfe mu q := by
    simp only [projectProduct, add_mul, Finset.sum_add_distrib]
  unfold packedGate
  rw [hadd, hproject, hproject]
  simp only [one_mul, bitValue_eq, map_add, mul_add, Finset.sum_add_distrib]

/-- A shift by zero reads the original gate position. -/
private theorem along_zero_eq (j : Fin 1600) : along j 0 = j := by
  apply Fin.ext
  simp only [along]
  omega

/-- Adding the round constant bit scaled by the sum of the instance weights to the projected
χ gate gives the weighted sum of the next state bits in each pack. -/
private theorem projected_gate_with_iota
    (hproject : ∀ (mu : Fin 16 → F) (a b : Fin 16 → ZMod 2),
      projectProduct rmfe mu (packedPair rmfe a b) = ∑ i, mu i * bitValue (a i * b i))
    (step : Fin shape.depth) (before : States) (mu : Fin 16 → F) (y : ℕ) (j : Fin 1600) :
    projectProduct rmfe mu (packedGate rmfe (gateInputs shape before y j)) +
        bitValue (if y / 2 ^ shape.packVars < shape.segments then
          iota (shape.roundIndex (y / 2 ^ shape.packVars) step.val) j else 0) * (∑ i, mu i) =
      ∑ i : Fin 16, mu i * bitValue (layerStates shape step.val before
        (16 * (y % 2 ^ shape.packVars) + i.val) (y / 2 ^ shape.packVars) j) := by
  rw [packedGate_project hproject, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [mul_comm _ (mu i), ← mul_add]
  by_cases h : y / 2 ^ shape.packVars < shape.segments <;>
    simp [layerStates, h, round, roundCore, chi, gateInputs, along_zero_eq,
      bitValue_eq, map_add]

/-- For the packed product, `checkProduct` adds the weighted ι contribution to the projection
and succeeds exactly when the original claim holds. -/
private theorem packedProduct_check
    (hproject : ∀ (mu : Fin 16 → F) (a b : Fin 16 → ZMod 2),
      projectProduct rmfe mu (packedPair rmfe a b) = ∑ i, mu i * bitValue (a i * b i))
    (step : Fin shape.depth) (claim : Claim shape F) (before : States) :
    checkProduct rmfe step claim (packedProduct rmfe claim before) ↔
      claim.Holds (layerStates shape step.val before) := by
  rw [claim_packed, checkProduct, eq_comm]
  apply iff_of_eq
  apply congrArg (claim.value = ·)
  unfold projectProduct
  rw [sum_packedProduct, ← sum_iota, Finset.sum_mul, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun y _ => ?_
  rw [mul_assoc, ← mul_add, Finset.sum_mul, ← Finset.sum_add_distrib]
  apply congrArg (eqAt claim.point y.val * ·)
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [mul_assoc, ← mul_add]
  exact congrArg (claim.weights j * ·) (projected_gate_with_iota hproject step before claim.mu y j)

/-- At every product point the honest polynomial yields the initial pack relation. -/
private theorem packedProduct_eval (hcorrect : rmfe.Correct)
    (heval : ∀ (a : Fin 16 → ZMod 2) (s : F),
      polyEval (fun i : Fin rmfe.embedBits => bitValue (rmfe.embedding a i.val)) s =
        ∑ i, instanceWeights rmfe s i * bitValue (a i))
    (claim : Claim shape F) (before : States) (s : F) :
    LayerFrame.PackHolds ⟨rmfe, before, s, claim.point, claim.weights⟩ 0 0
      (polyEval (packedProduct rmfe claim before) s) := by
  let frame : LayerFrame shape F := ⟨rmfe, before, s, claim.point, claim.weights⟩
  have mix (y : ℕ) : mixPoint (F := F) (n := shape.yVars) 0 0 y = boolPoint y := by
    funext i
    simp [mixPoint, boolPoint]
  have eq (y : ℕ) : eqFrom 0 claim.point y = eqAt claim.point y := by simp [eqFrom, eqAt]
  unfold LayerFrame.PackHolds polyEval
  rw [sum_packedProduct]
  simp only [Nat.sub_zero, mix, eq]
  refine Finset.sum_congr rfl fun y _ => ?_
  rw [sum_boolean_poly frame y]
  apply congrArg (eqAt claim.point y.val * ·)
  refine Finset.sum_congr rfl fun j _ => ?_
  apply congrArg (claim.weights j * ·)
  simp only [frame, LayerFrame.linearTable, j.isLt, ↓reduceDIte]
  exact packedGate_eval hcorrect heval (gateInputs shape before y.val j) s

/-- One fixed coefficient vector starts the pack sum-check at every product point. Its
projection excludes ι. After adding `iotaTerm step claim * ∑ i, claim.mu i` to that projection,
`checkProduct` succeeds exactly when the claim holds on the states after the round. -/
theorem honest_product (params : Params F) (hcorrect : params.rmfe.Correct)
    {shape : Shape} (step : Fin shape.depth) (claim : Claim shape F) (before : States)
    (hproject : ∀ (mu : Fin 16 → F) (a b : Fin 16 → ZMod 2),
      projectProduct params.rmfe mu
        (fun c => bitValue (Rmfe.polyMul (params.rmfe.embedding a) (params.rmfe.embedding b) c.val)) =
        ∑ i, mu i * bitValue (a i * b i))
    (heval : ∀ (a : Fin 16 → ZMod 2) (s : F),
      polyEval (fun i : Fin params.rmfe.embedBits => bitValue (params.rmfe.embedding a i.val)) s =
        ∑ i, instanceWeights params.rmfe s i * bitValue (a i)) :
    ∃ product : Fin params.rmfe.productBits → F,
      (checkProduct params.rmfe step claim product ↔ claim.Holds (layerStates shape step.val before)) ∧
        ∀ s : F, LayerFrame.PackHolds ⟨params.rmfe, before, s, claim.point, claim.weights⟩ 0 0
          (polyEval product s) :=
  ⟨packedProduct params.rmfe claim before, packedProduct_check hproject step claim before,
    packedProduct_eval hcorrect heval claim before⟩

end BinaryJoltQed.Piop.Keccak
