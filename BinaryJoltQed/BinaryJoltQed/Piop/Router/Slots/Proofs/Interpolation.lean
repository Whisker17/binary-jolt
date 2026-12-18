import BinaryJoltQed.Piop.Router.Slots.Statements

/-!
# Interpolation of the configured route weights and folds

The five router sums recover the initial slot claim, and interpolation of their weights and
folds gives the terminal value.
-/

namespace BinaryJoltQed.Piop.Router.Slots

open Interactive MvPolynomial
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Protocol (Router EvalContext)

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

/-- The low-first bits of a cube index are the original vertex in the field. -/
theorem index_bits {n : ℕ} (v : Fin n → Fin 2) :
    Protocol.bits (finFunctionFinEquiv v) = cubePoint v := by
  funext i
  have h := finFunctionFinEquiv_symm_apply_val (finFunctionFinEquiv v) i
  rw [Equiv.symm_apply_apply] at h
  unfold Protocol.bits cubePoint
  rw [Nat.testBit_eq_decide_div_mod_eq, ← h]
  rcases Fin.exists_fin_two.mp ⟨v i, rfl⟩ with h0 | h1
  · simp [h0]
  · simp [h1]

/-- Reindex the equality kernel by the integer of the Boolean vertex. -/
private theorem vertex_weight {n : ℕ} (x : Fin n → F128) (v : Fin n → Fin 2) :
    eqTilde (v : Fin n → F128) x = Protocol.eq x (Protocol.bits (finFunctionFinEquiv v)) := by
  rw [index_bits, Protocol.eq_eq_eqTilde]
  exact eqPolynomial_symm _ _

/-- Interpolating a two-block Boolean table factors the equality kernel over the blocks. -/
theorem eval_two_blocks {m n : ℕ} (x : Fin m → F128) (y : Fin n → F128)
    (table : Fin (2 ^ m) → Fin (2 ^ n) → F128) :
    eval (Fin.append x y) (MLE (Protocol.BooleanTable.ofTwo m n table).eval) =
      EvalContext.mleAt x fun i => EvalContext.mleAt y (table i) := by
  have cast_append (a : Fin m → Fin 2) (b : Fin n → Fin 2) :
      ((Fin.append a b : Fin (m + n) → Fin 2) : Fin (m + n) → F128) =
        Fin.append (a : Fin m → F128) (b : Fin n → F128) := by
    funext i
    refine Fin.addCases (fun j => ?_) (fun j => ?_) i <;>
      simp only [Fin.append_left, Fin.append_right]
  simp only [Protocol.BooleanTable.ofTwo]
  rw [MLE_eval, ← (Fin.appendEquiv m n).sum_comp, Fintype.sum_prod_type, EvalContext.mleAt,
    ← Equiv.sum_comp finFunctionFinEquiv]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [EvalContext.mleAt, ← Equiv.sum_comp finFunctionFinEquiv, Finset.mul_sum]
  refine Finset.sum_congr rfl fun b _ => ?_
  have lo : Protocol.BooleanTable.low ((Fin.appendEquiv m n) (a, b)) = a := funext fun i => Fin.append_left _ _ _
  have hi : Protocol.BooleanTable.high ((Fin.appendEquiv m n) (a, b)) = b := funext fun i => Fin.append_right _ _ _
  simp only [Fin.appendEquiv_apply, cast_append, eqTilde_append, vertex_weight, lo, hi,
    Protocol.BooleanTable.index, mul_assoc]

/-- Restriction at the full outer point is row interpolation of the cycle interpolations. -/
theorem outer_factor_at {domain : TraceDomain} (input : Input domain)
    (factor : Fin 64 → Fin (2 ^ domain.logT) → F128) :
    outerFactor input.outerPoint factor = factorAt input factor := by
  have point : (Spartan.columnPoint input.outerPoint.val (Fin.elim0 : Fin 0 → F128) :
      Fin (6 + domain.logT) → F128) = Fin.append input.rowPoint input.cyclePoint := by
    funext i
    change ((List.ofFn input.rowPoint ++ List.ofFn input.cyclePoint) ++
      List.ofFn (Fin.elim0 : Fin 0 → F128)).getD i.val 0 = _
    rw [List.ofFn_zero, List.append_nil, ← List.ofFn_fin_append, List.getD_eq_getElem?_getD,
      List.getElem?_eq_getElem (by rw [List.length_ofFn]; exact i.isLt), List.getElem_ofFn]
    rfl
  rw [outerFactor, Spartan.eval_restrictTable_zero, point,
    CompPoly.CMlPolynomialEval.eval_ofFn_eq_MvPolynomial_MLE', MLE']
  simp only [Function.comp_def, Equiv.symm_apply_apply]
  exact eval_two_blocks input.rowPoint input.cyclePoint factor

/-- Interpolation of the source-selector product commutes with the weighted cycle sum. -/
theorem fold_product {m n : ℕ} {ι : Type} [Fintype ι]
    (x : Fin m → F128) (y : Fin n → F128) (weight : ι → F128)
    (source : Fin (2 ^ m) → ι → F128) (selector : Fin (2 ^ n) → ι → F128) :
    (EvalContext.mleAt x fun i => EvalContext.mleAt y fun j =>
      ∑ t, weight t * (source i t * selector j t)) =
      ∑ t, weight t * EvalContext.mleAt x (fun i => source i t) *
        EvalContext.mleAt y (fun j => selector j t) := by
  simp only [EvalContext.mleAt, Finset.mul_sum]
  simp only [Finset.sum_mul]
  conv => rhs; arg 2; ext t; rw [Finset.sum_comm]
  conv => rhs; rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun t _ => Finset.sum_congr rfl fun j _ => ?_
  ac_rfl

/-- The source and selector share no coordinates, including the extra Memory bit. -/
private theorem slots_injective (z : Bool) (r : Router) :
    Function.Injective (Fin.append (sourceSlot z r) (selectSlot r)) := by
  change ∀ i j, Fin.append (sourceSlot z r) (selectSlot r) i =
    Fin.append (sourceSlot z r) (selectSlot r) j → i = j
  cases z <;> cases r <;> decide

/-- Extend one pair of Boolean indices by zero on all unused slots. -/
private noncomputable def padded (z : Bool) (r : Router)
    (s : Fin (2 ^ sourceBits z r)) (h : Fin (2 ^ r.toLane.selectBits)) :
    Fin slotCount → Fin 2 :=
  Function.extend (Fin.append (sourceSlot z r) (selectSlot r))
    (Fin.append (finFunctionFinEquiv.symm s) (finFunctionFinEquiv.symm h)) (fun _ => 0)

/-- Splitting a product over the image of an injection leaves precisely the idle factors. -/
private theorem split_kernel {n m : ℕ} (f : Fin m → Fin n) (inj : Function.Injective f)
    (x : Fin n → F128) (b : Fin m → Fin 2) :
    Protocol.eq x (cubePoint (Function.extend f b (fun _ => 0))) =
      (∏ j : Fin n, if ∃ i, f i = j then 1 else 1 + x j) *
        Protocol.eq (x ∘ f) (cubePoint b) := by
  let used := Finset.univ.image f
  have active (j : Fin n) : (∃ i, f i = j) ↔ j ∈ used := by simp [used]
  let term := fun j => 1 + x j + cubePoint (Function.extend f b (fun _ => 0)) j
  have part : (∏ j ∈ used, term j) = Protocol.eq (x ∘ f) (cubePoint b) := by
    rw [Finset.prod_image inj.injOn]
    simp only [Protocol.eq, term, cubePoint, Function.comp_apply, inj.extend_apply]
  rw [← part, ← Finset.prod_ite_mem_eq used term, ← Finset.prod_mul_distrib]
  refine Finset.prod_congr rfl fun j _ => ?_
  by_cases hj : ∃ i, f i = j
  · rw [ite_eq_left hj, ite_eq_left ((active j).mp hj), one_mul]
  · rw [ite_eq_right hj, ite_eq_right (mt (active j).mpr hj), mul_one]
    simp [cubePoint, Function.extend_apply' _ _ _ hj]

/-- The route's idle and active weights form one equality weight at the padded index. -/
private theorem padded_weight (z : Bool) (r : Router) (x : Fin slotCount → F128)
    (s : Fin (2 ^ sourceBits z r)) (h : Fin (2 ^ r.toLane.selectBits)) :
    Protocol.eq x (cubePoint (padded z r s h)) =
      idleWeight z r x * Protocol.eq (x ∘ sourceSlot z r) (Protocol.bits s) *
        Protocol.eq (x ∘ selectSlot r) (Protocol.bits h) := by
  have used (j : Fin slotCount) :
      (∃ i, Fin.append (sourceSlot z r) (selectSlot r) i = j) ↔
        (∃ i, sourceSlot z r i = j) ∨ (∃ i, selectSlot r i = j) := by
    constructor
    · rintro ⟨i, rfl⟩
      refine Fin.addCases (fun k => ?_) (fun k => ?_) i
      · exact Or.inl ⟨k, (Fin.append_left _ _ _).symm⟩
      · exact Or.inr ⟨k, (Fin.append_right _ _ _).symm⟩
    · rintro (⟨i, rfl⟩ | ⟨i, rfl⟩)
      · exact ⟨_, Fin.append_left _ _ i⟩
      · exact ⟨_, Fin.append_right _ _ i⟩
  have bits {k : ℕ} (i : Fin (2 ^ k)) :
      cubePoint (finFunctionFinEquiv.symm i) = Protocol.bits i := by
    rw [← index_bits, Equiv.apply_symm_apply]
  rw [padded, split_kernel _ (slots_injective z r), mul_assoc]
  refine congrArg₂ (· * ·) ?_ ?_
  · unfold idleWeight
    exact Finset.prod_congr rfl fun j _ => if_congr (used j) rfl rfl
  · rw [← bits s, ← bits h]
    unfold Protocol.eq
    rw [Fin.prod_univ_add]
    simp only [Function.comp_apply, cubePoint, Fin.append_left, Fin.append_right]

/-- A router fold at a zero-padded pair reads that cell of its Boolean table. -/
private theorem fold_padded {domain : TraceDomain} {bundle : OracleBundle}
    (routing : NativeRouting domain bundle) (data : bundle.Data) (cycle : Fin domain.logT → F128)
    (r : Router) (s : Fin (2 ^ routing.sourceBits r)) (h : Fin (2 ^ r.toLane.selectBits)) :
    routing.foldValue data cycle (cubePoint (padded routing.configuration.zicclsm r s h)) r =
      routing.foldTable data cycle r s h := by
  let z := routing.configuration.zicclsm
  have active := (slots_injective z r).extend_apply
    (Fin.append (finFunctionFinEquiv.symm s) (finFunctionFinEquiv.symm h)) (fun _ => 0)
  have src : cubePoint (padded z r s h) ∘ sourceSlot z r = Protocol.bits s := by
    rw [← Equiv.apply_symm_apply finFunctionFinEquiv s, index_bits, Equiv.apply_symm_apply]
    funext i
    exact congrArg (fun v : Fin 2 => ((v : ℕ) : F128))
      (by simpa only [padded, Fin.append_left] using active (Fin.castAdd r.toLane.selectBits i))
  have sel : cubePoint (padded z r s h) ∘ selectSlot r = Protocol.bits h := by
    rw [← Equiv.apply_symm_apply finFunctionFinEquiv h, index_bits, Equiv.apply_symm_apply]
    funext i
    exact congrArg (fun v : Fin 2 => ((v : ℕ) : F128))
      (by simpa only [padded, Fin.append_right] using active (Fin.natAdd (sourceBits z r) i))
  unfold NativeRouting.foldValue
  rw [eval_two_blocks]
  change EvalContext.mleAt (cubePoint (padded z r s h) ∘ sourceSlot z r)
    (fun i => EvalContext.mleAt (cubePoint (padded z r s h) ∘ selectSlot r)
      (routing.foldTable data cycle r i)) = _
  rw [src, sel]
  simp [EvalContext.mleAt, Protocol.eq_bits, ite_mul]

/-- One equality weight on the Boolean cube selects exactly its own vertex. -/
private theorem sum_vertex (b : Fin slotCount → Fin 2) (g : (Fin slotCount → Fin 2) → F128) :
    ∑ v, Protocol.eq (cubePoint v) (cubePoint b) * g v = g b := by
  simp only [← index_bits, Protocol.eq_bits, Equiv.apply_eq_iff_eq]
  simp [ite_mul]

/-- Summing a weighted route against any function samples it at the padded route indices. -/
private theorem sum_weight {cfg : Bytecode.Configuration} (routes : Constraints.Run.ConfiguredRoutes cfg)
    (row : Fin 6 → F128) (coeff : Fin 2 → F128) (r : Router)
    (g : (Fin slotCount → Fin 2) → F128) :
    (∑ v, configuredWeight routes row coeff (cubePoint v) r * g v) =
      ∑ col, ∑ s, ∑ h, Protocol.Tables.ofBool (routes.route r.toLane col s h) *
        EvalContext.laneWeight row (coeff 0) (coeff 1) Protocol.Encoding.theta col.val *
          g (padded cfg.zicclsm r s h) := by
  simp only [configuredWeight, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun col _ => ?_
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun h _ => ?_
  conv => rhs; rw [← sum_vertex _ g, Finset.mul_sum]
  refine Finset.sum_congr rfl fun v _ => ?_
  rw [padded_weight cfg.zicclsm r (cubePoint v) s h]
  simp only [Function.comp_def]
  ac_rfl

/-- An injective renaming preserves a uniform individual degree bound, including unused slots. -/
theorem degree_rename_le {σ τ : Type} {f : σ → τ} (hf : Function.Injective f)
    (p : MvPolynomial σ F128) {d : ℕ} (hp : ∀ i, p.degreeOf i ≤ d) (j : τ) :
    (rename f p).degreeOf j ≤ d := by
  classical
  by_cases hz : (rename f p).degreeOf j = 0
  · exact hz.le.trans (Nat.zero_le _)
  obtain ⟨i, _, rfl⟩ := mem_vars_rename f p (mem_vars_iff_degreeOf_ne_zero.mpr hz)
  rw [degreeOf_rename_of_injective hf]
  exact hp i

/-- Multilinear interpolation of a scaled weight recovers its value at any slot point. -/
private theorem interpolate_weight {cfg : Bytecode.Configuration}
    (routes : Constraints.Run.ConfiguredRoutes cfg) (row : Fin 6 → F128) (coeff : Fin 2 → F128)
    (r : Router) (x : Fin slotCount → F128) (scale : F128) :
    eval x (MLE fun v => scale * configuredWeight routes row coeff (cubePoint v) r) =
      scale * configuredWeight routes row coeff x r := by
  rw [MLE_eval]
  have term (v : Fin slotCount → Fin 2) (w : F128) :
      eqTilde (v : Fin slotCount → F128) x * (scale * w) =
        scale * (w * Protocol.eq x (cubePoint v)) := by
    rw [vertex_weight, index_bits]
    ac_rfl
  simp only [term, ← Finset.mul_sum]
  rw [sum_weight]
  unfold configuredWeight
  simp only [Finset.mul_sum]
  refine Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun s _ =>
    Finset.sum_congr rfl fun h _ => ?_
  rw [padded_weight cfg.zicclsm r x s h]
  simp only [Function.comp_def]
  ac_rfl

/-- Pulling back a multilinear table along distinct slots commutes with interpolation. -/
private theorem interpolate_projection {m n : ℕ} (f : Fin m → Fin n)
    (inj : Function.Injective f) (table : (Fin m → Fin 2) → F128) (x : Fin n → F128) :
    eval x (MLE fun v => table (v ∘ f)) = eval (x ∘ f) (MLE table) := by
  rw [← eval_rename]
  have h : rename f (MLE table) = MLE (fun v => table (v ∘ f)) := by
    apply eq_MLE_of_degreeOf_le_one_of_eval_zeroOne_eq
    · exact degree_rename_le inj _ (MLE_degreeOf _)
    · intro v
      rw [eval_rename]
      exact MLE_eval_zeroOne (v ∘ f) table
  rw [h]

/-- The fold cube ignores the idle coordinates even off the Boolean cube. -/
private theorem interpolate_fold {domain : TraceDomain} {bundle : OracleBundle}
    (routing : NativeRouting domain bundle) (data : bundle.Data) (cycle : Fin domain.logT → F128)
    (r : Router) (x : Fin slotCount → F128) :
    eval x (MLE' (foldCube routing data cycle r)) = routing.foldValue data cycle x r := by
  let src := sourceSlot routing.configuration.zicclsm r
  let sel := selectSlot r
  let table : (Fin (sourceBits routing.configuration.zicclsm r + r.toLane.selectBits) → Fin 2) → F128 :=
    (Protocol.BooleanTable.ofTwo (routing.sourceBits r)
    r.toLane.selectBits (routing.foldTable data cycle r)).eval
  have point : x ∘ Fin.append src sel = Fin.append (x ∘ src) (x ∘ sel) := by
    funext i
    refine Fin.addCases (fun j => ?_) (fun j => ?_) i <;> simp
  have cube : foldCube routing data cycle r ∘ finFunctionFinEquiv =
      fun v => table (v ∘ Fin.append src sel) := by
    funext v
    simp only [Function.comp_def, foldCube, Equiv.symm_apply_apply, table,
      Protocol.BooleanTable.ofTwo, Protocol.BooleanTable.index]
    have left : Protocol.BooleanTable.low (v ∘ Fin.append src sel) = v ∘ src :=
      funext fun i => congrArg v (Fin.append_left _ _ i)
    have right : Protocol.BooleanTable.high (v ∘ Fin.append src sel) = v ∘ sel :=
      funext fun i => congrArg v (Fin.append_right _ _ i)
    exact congrArg₂ (routing.foldTable data cycle r) (congrArg finFunctionFinEquiv left.symm)
      (congrArg finFunctionFinEquiv right.symm)
  rw [MLE', cube, interpolate_projection _ (slots_injective _ _) table, point]
  rfl

/-- The last restriction is the original table extension at the recorded point. -/
private theorem eval_last {domain : TraceDomain} (st : SlotStatement domain 0)
    (table : Fin (2 ^ slotCount) → F128) :
    (Spartan.restrictTable table st.fixed 0 st.length_fixed).eval Fin.elim0 =
      eval st.point (MLE' table) := by
  rw [Spartan.eval_restrictTable_zero, CompPoly.CMlPolynomialEval.eval_ofFn_eq_MvPolynomial_MLE']
  refine congrArg (fun x => eval x (MLE' table)) ?_
  funext i
  have hi : i.val < st.fixed.length := by have := st.length_fixed; omega
  simp [Spartan.columnPoint, SlotStatement.point, hi]

/-- Evaluating both interpolants gives the configured terminal equation. -/
theorem configured_terminal {domain : TraceDomain} {oracles : MachineOracles domain}
    (tables : MachineTables oracles) (occupied : Bool) :
    (NativeRouting.configured tables occupied).FinalValueMatches := by
  intro data st
  let routing := NativeRouting.configured tables occupied
  have weights (r : Router) : eval st.point (MLE' (weightCube routing st r)) =
      st.batchingCoefficient * routing.routeWeight st.input.rowPoint st.laneCoefficients st.point r := by
    simp only [MLE', Function.comp_def, weightCube, Equiv.symm_apply_apply]
    exact interpolate_weight (canonicalRoutes tables.configuration tables.widths tables.lowestAddress
      occupied) _ _ r st.point _
  change (slotResidual routing data st).eval Fin.elim0 = _
  simp only [slotResidual, sumRouters, CPoly.CMvPolynomial.eval_add, CPoly.CMvPolynomial.eval_mul,
    eval_last, weights, interpolate_fold, mul_add, mul_assoc]
  rfl

open Protocol.Encoding (theta weight)

/-- The column weight collects the three contributions to the same lane row. -/
private theorem column_weight (row : Fin 6 → F128) (a b : F128) (c : Fin 448) :
    EvalContext.laneWeight row a b theta c.val =
      ∑ i : Fin 64, Protocol.eq row (Protocol.bits (n := 6) i) *
        (a * weight .A i c.val + b * weight .B i c.val + weight .C i c.val) := by
  unfold EvalContext.laneWeight weight
  rw [Protocol.Encoding.entry_eq_spec c]
  cases Protocol.Encoding.entrySpec c.val with
  | none => simp
  | some e =>
    obtain ⟨form, i, k⟩ := e
    have hi : (⟨i.val % 64, Nat.mod_lt _ (by decide)⟩ : Fin 64) = i :=
      Fin.ext (Nat.mod_eq_of_lt i.isLt)
    cases form <;> simp [EvalContext.eqAt, hi, mul_ite] <;> ring

/-- A single column indicator extracts its entry from the weighted witness. -/
private theorem select_column (z : Fin 448 → F128) (n : ℕ) (hn : n < 448) (a : F128) :
    (∑ c : Fin 448, a * (if c.val = n then 1 else 0) * z c) = a * z ⟨n, hn⟩ := by
  have he (c : Fin 448) : c.val = n ↔ c = ⟨n, hn⟩ := by rw [Fin.ext_iff]
  simp [he, mul_ite, ite_mul]

/-- The three encoding weights read exactly the six full blocks and the small columns. -/
private theorem weighted_row {T : ℕ} (Z : Fin 448 → Fin T → F128) (t : Fin T)
    (i : Fin 64) (a b : F128) :
    (∑ c : Fin 448, (a * weight .A i c.val + b * weight .B i c.val + weight .C i c.val) * Z c t) =
      a * Protocol.Tables.laneA Z i t + b * Protocol.Tables.laneB theta Z i t +
        Protocol.Tables.laneC theta Z i t := by
  have pick (n : ℕ) (hn : n < 448) (d : F128) := select_column (fun c => Z c t) n hn d
  have unit (n : ℕ) (hn : n < 448) :
      (∑ c : Fin 448, (if c.val = n then 1 else 0) * Z c t) = Z ⟨n, hn⟩ t := by
    simpa only [one_mul] using pick n hn 1
  simp only [Protocol.Encoding.weight_A, Protocol.Encoding.weight_B, Protocol.Encoding.weight_C,
    mul_add, add_mul, Finset.sum_add_distrib, ← mul_assoc, Protocol.Tables.laneA,
    Protocol.Tables.laneB, Protocol.Tables.laneC, Protocol.Tables.laneSmallC, Lane.rightKeyBitColumn]
  rw [pick (64 + i.val) (by omega), pick (128 + i.val) (by omega), pick 12 (by decide),
    unit (192 + i.val) (by omega), pick (256 + i.val) (by omega), pick (320 + i.val) (by omega),
    pick (384 + i.val) (by omega)]
  by_cases hi : i.val < 12
  · simp only [hi, true_and, ite_true]
    rw [pick i.val (by omega)]
  · simp [hi]

/-- Move a linear combination through an interpolation sum. -/
private theorem combine_sum {ι : Type} [Fintype ι] (w f g k : ι → F128) (a b : F128) :
    a * (∑ i, w i * f i) + b * (∑ i, w i * g i) + (∑ i, w i * k i) =
      ∑ i, w i * (a * f i + b * g i + k i) := by
  simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun _ _ => by ring

/-- Combining the factors first is equivalent to weighting the witness columns. -/
private theorem combine_factors {domain : TraceDomain} (input : Input domain)
    (Z : Fin 448 → Fin (2 ^ domain.logT) → F128) (a b : F128) :
    a * factorAt input (Protocol.Tables.laneA Z) +
      b * factorAt input (Protocol.Tables.laneB theta Z) +
      factorAt input (Protocol.Tables.laneC theta Z) =
    ∑ t, cycleWeight input.cyclePoint t *
      ∑ c, EvalContext.laneWeight input.rowPoint a b theta c.val * Z c t := by
  unfold factorAt EvalContext.mleAt
  rw [combine_sum]
  conv => lhs; arg 2; ext i; rw [combine_sum, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun t _ => ?_
  simp only [column_weight, Finset.sum_mul]
  conv => rhs; arg 2; rw [Finset.sum_comm]
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← weighted_row Z t i a b, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum]
  refine Finset.sum_congr rfl fun c _ => ?_
  unfold cycleWeight
  ac_rfl

/-- The constant table has interpolation one on every cycle domain. -/
private theorem cycle_mass {m : ℕ} (x : Fin m → F128) : ∑ t, cycleWeight x t = 1 := by
  have one : (1 : MvPolynomial (Fin m) F128) = MLE (fun _ => 1) :=
    eq_MLE_of_degreeOf_le_one_of_eval_zeroOne_eq _ _ (by simp) (by simp)
  have h := congrArg (eval x) one
  rw [map_one, MLE_eval] at h
  rw [← Equiv.sum_comp finFunctionFinEquiv]
  simpa only [vertex_weight, mul_one, cycleWeight] using h.symm

/-- The executable correction is the weight of the control constant. -/
private theorem control_weight (row : Fin 6 → F128) (a b : F128) :
    Verifier.Stages.Router.Weights.controlOne (Verifier.Stages.Router.Slots.thetaPow 4)
        (Array.ofFn row) = EvalContext.laneWeight row a b theta Lane.controlResidualColumn := by
  rw [EvalContext.laneWeight, Protocol.Encoding.entry_eq_spec ⟨Lane.controlResidualColumn, by decide⟩]
  simp only [Lane.controlResidualColumn, Protocol.Encoding.entrySpec,
    Verifier.Stages.Router.Weights.controlOne, Exec.getD_ofFn, Protocol.Routes.extend,
    EvalContext.eqAt, Protocol.eq, Protocol.bits, Fin.prod_univ_six]
  have h0 : (1 : F128) + row 0 + 1 = row 0 := by
    rw [add_comm 1, add_assoc, CharTwo.add_self_eq_zero, add_zero]
  simp (config := { decide := true }) only [↓reduceIte, ↓reduceDIte, add_zero, one_mul]
  rw [h0, show Verifier.Stages.Router.Slots.thetaPow 4 = theta ^ 4 from
    Protocol.Encoding.ofBitVec_theta_pow ⟨4, by decide⟩]
  rfl

/-- Expanding the sum of the five lane routers gives their native order. -/
private theorem sum_lanes (f : Protocol.Tables.LaneRouter → F128) :
    ∑ r, f r = sumRouters (fun r => f r.toLane) := by
  have all : (Finset.univ : Finset Protocol.Tables.LaneRouter) =
      {.variant, .shift, .memory, .compare, .branch} := rfl
  rw [all, Finset.sum_insert (by decide), Finset.sum_insert (by decide),
    Finset.sum_insert (by decide), Finset.sum_insert (by decide), Finset.sum_singleton]
  simp only [sumRouters, Protocol.Router.toLane, add_assoc]

/-- Transpose the cycle and route sums of one router. -/
private theorem transpose_routes {ι κ σ τ : Type} [Fintype ι] [Fintype κ] [Fintype σ] [Fintype τ]
    (cycles : ι → F128) (columns : κ → F128) (routes : κ → σ → τ → F128)
    (source : σ → ι → F128) (sel : τ → ι → F128) :
    (∑ t, cycles t * ∑ c, columns c * ∑ s, ∑ h, routes c s h * source s t * sel h t) =
    ∑ c, ∑ s, ∑ h, routes c s h * columns c * ∑ t, cycles t * (source s t * sel h t) := by
  simp only [Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun c _ => ?_
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun h _ => Finset.sum_congr rfl fun t _ => ?_
  ac_rfl

/-- The control correction cancels once, since the cycle weights sum to one. -/
private theorem remove_control {m : ℕ} (x : Fin m → F128) (w : Fin 448 → F128)
    (z : Fin 448 → Fin (2 ^ m) → F128) :
    (∑ t, cycleWeight x t * ∑ c, w c *
      (z c t + if c.val = Lane.controlResidualColumn then 1 else 0)) + w 1 =
      ∑ t, cycleWeight x t * ∑ c, w c * z c t := by
  have one : (∑ c : Fin 448, w c * (if c.val = Lane.controlResidualColumn then 1 else 0)) = w 1 := by
    have eq (c : Fin 448) : c.val = Lane.controlResidualColumn ↔ c = 1 := by
      rw [Fin.ext_iff]; rfl
    simp [eq, mul_ite]
  simp only [mul_add, Finset.sum_add_distrib, one, ← Finset.sum_mul, cycle_mass, one_mul,
    add_assoc, CharTwo.add_self_eq_zero, add_zero]

/-- A single router's cube sum is the cycle-weighted contribution of its tensor. -/
private theorem router_contribution {domain : TraceDomain} {oracles : MachineOracles domain}
    (tables : MachineTables oracles) (occupied : Bool) (input : Input domain)
    (data : oracles.bundle.Data) (coeff : Fin 2 → F128) (r : Router) :
    let routing := NativeRouting.configured tables occupied
    let routes := canonicalRoutes tables.configuration tables.widths tables.lowestAddress occupied
    (∑ v, routing.routeWeight input.rowPoint coeff (cubePoint v) r *
      routing.foldValue data input.cyclePoint (cubePoint v) r) =
      ∑ t, cycleWeight input.cyclePoint t * ∑ c, EvalContext.laneWeight input.rowPoint
        (coeff 0) (coeff 1) theta c.val * ∑ s, ∑ h,
          Protocol.Tables.ofBool (routes.route r.toLane c s h) *
            Constraints.Run.source tables.widths (oracles.bits data) (tables.records data) tables.pub
              tables.configuration.zicclsm occupied r.toLane s t *
            Protocol.Tables.select tables.widths (oracles.bits data) tables.pub r.toLane h t := by
  intro routing routes
  refine (sum_weight routes input.rowPoint coeff r
    (fun v => routing.foldValue data input.cyclePoint (cubePoint v) r)).trans ?_
  rw [transpose_routes]
  refine Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun s _ =>
    Finset.sum_congr rfl fun h _ => ?_
  exact congrArg (_ * ·) (fold_padded routing data input.cyclePoint r s h)

/-- Combine the column expansion with the five transposed route sums. -/
theorem configured_initial {domain : TraceDomain} {oracles : MachineOracles domain}
    (tables : MachineTables oracles) (occupied : Bool) :
    (NativeRouting.configured tables occupied).SumsToClaim := by
  intro input data coeff truth
  let Z := tables.witness occupied data
  let w := fun c : Fin 448 => EvalContext.laneWeight input.rowPoint (coeff 0) (coeff 1) theta c.val
  let routes := canonicalRoutes tables.configuration tables.widths tables.lowestAddress occupied
  let part := fun (r : Protocol.Tables.LaneRouter) (c : Fin 448) (t : Fin (2 ^ domain.logT)) =>
    ∑ s, ∑ h, Protocol.Tables.ofBool (routes.route r c s h) *
      Constraints.Run.source tables.widths (oracles.bits data) (tables.records data) tables.pub
        tables.configuration.zicclsm occupied r s t *
      Protocol.Tables.select tables.widths (oracles.bits data) tables.pub r h t
  have factors : input.valueA = factorAt input (Protocol.Tables.laneA Z) ∧
      input.valueB = factorAt input (Protocol.Tables.laneB theta Z) ∧
      input.valueC = factorAt input (Protocol.Tables.laneC theta Z) := by
    simpa only [inputLanguage, Set.mem_ofPred_eq, NativeRouting.configured, Prod.mk.injEq,
      outer_factor_at, Z] using truth
  have initial : slotClaim input coeff = ∑ t, cycleWeight input.cyclePoint t *
      ∑ c, w c * ∑ r, part r c t := by
    unfold slotClaim Verifier.Stages.Router.Slots.inputClaim
    simp only [Input.values, factors.1, factors.2.1, factors.2.2]
    rw [combine_factors, control_weight _ (coeff 0) (coeff 1)]
    exact remove_control input.cyclePoint w (fun c t => ∑ r, part r c t)
  rw [initial]
  simp only [sum_lanes, sumRouters, mul_add, Finset.sum_add_distrib]
  exact congrArg₂ (· + ·) (congrArg₂ (· + ·) (congrArg₂ (· + ·) (congrArg₂ (· + ·)
    (router_contribution tables occupied input data coeff .variant).symm
    (router_contribution tables occupied input data coeff .shift).symm)
    (router_contribution tables occupied input data coeff .memory).symm)
    (router_contribution tables occupied input data coeff .compare).symm)
    (router_contribution tables occupied input data coeff .branch).symm

end BinaryJoltQed.Piop.Router.Slots
