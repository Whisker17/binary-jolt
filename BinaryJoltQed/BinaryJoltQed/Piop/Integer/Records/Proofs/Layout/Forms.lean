import BinaryJoltQed.Piop.Integer.Records.Statements
import BinaryJoltQed.Protocol.Routes.Correct.Sources

/-!
# Evaluating class forms on logical bits

Each view occupies a consecutive interval in the packed record. Decoding those intervals
also makes sense on arbitrary bits, so the same expansion handles the residual bound and
the equations of a supplied record.
-/

namespace BinaryJoltQed.Piop.Integer.Records

/-- The width of one view, zero after the last view. -/
private def viewWidth (cls : IntegerClass) (v : ℕ) : ℕ :=
  (cls.views[v]?.map (ViewKind.bitWidth cls.width)).getD 0

/-- Each view starts where its predecessor ends. -/
private theorem offset_succ (cls : IntegerClass) (v : ℕ) :
    cls.viewOffset (v + 1) = cls.viewOffset v + viewWidth cls v := by
  unfold IntegerClass.viewOffset viewWidth
  rw [List.take_add_one, List.map_append, List.sum_append]
  cases cls.views[v]? <;> simp

/-- The end of each view lies within the logical bit vector. -/
private theorem view_end_le (cls : IntegerClass) (v : ℕ) :
    cls.viewOffset v + viewWidth cls v ≤ cls.logicalBits := by
  rw [← offset_succ]
  have h := congrArg (fun l => (l.map (ViewKind.bitWidth cls.width)).sum)
    (List.take_append_drop (v + 1) cls.views)
  simp only [List.map_append, List.sum_append] at h
  exact Nat.le.intro h

/-- Every view fits its declared width, including the high flag of the gap. -/
private theorem value_lt (w : ℕ) (hw : 0 < w) (r : MRecord) (kind : ViewKind) :
    kind.value w r < 2 ^ kind.bitWidth w := by
  cases kind with
  | word | complement | tagged => exact Nat.mod_lt _ (Nat.two_pow_pos _)
  | flag f => cases h : r.flag f <;> simp [ViewKind.value, h, ViewKind.bitWidth]
  | quotient =>
    simp only [ViewKind.value, ViewKind.bitWidth, splitPacked]
    split
    · exact Nat.two_pow_pos _
    · exact lt_of_le_of_lt (Nat.div_le_self _ _) (Nat.mod_lt _ (Nat.two_pow_pos _))
  | gapWithZero =>
    apply Nat.or_lt_two_pow
    · simp only [splitPacked, ViewKind.bitWidth]
      split
      · exact Nat.two_pow_pos _
      · exact lt_trans (Nat.mod_lt _ (Nat.two_pow_pos _)) (Nat.pow_lt_pow_right (by decide)
          (by omega))
    · simp only [ViewKind.bitWidth]
      split
      · exact Nat.pow_lt_pow_right (by decide) (by omega)
      · exact Nat.two_pow_pos _

/-- The packed prefix is bounded, and every bit below its end reads its original view. -/
private theorem packed_prefix (off value width : ℕ → ℕ)
    (step : ∀ v, off (v + 1) = off v + width v) (fits : ∀ v, value v < 2 ^ width v)
    (n : ℕ) :
    let packed := ((List.range n).map fun v => value v * 2 ^ off v).sum
    packed < 2 ^ off n ∧
      ∀ v < n, ∀ i < width v, packed.testBit (off v + i) = (value v).testBit i := by
  induction n with
  | zero => simp
  | succ n ih =>
    simp only [List.range_succ, List.map_append, List.sum_append, List.map_cons,
      List.map_nil, List.sum_cons, List.sum_nil, add_zero]
    rw [add_comm, mul_comm (value n)]
    constructor
    · rw [step, pow_add]
      have lower := Nat.mul_le_mul_left (2 ^ off n) (fits n)
      rw [Nat.mul_succ] at lower
      omega
    intro v hv i hi
    rw [Nat.testBit_two_pow_mul_add _ ih.1]
    by_cases heq : v = n
    · subst v
      simp
    have mono : Monotone off := monotone_nat_of_le_succ fun j => by rw [step]; omega
    have before := mono (show v + 1 ≤ n by omega)
    rw [step] at before
    rw [ite_eq_left (by omega)]
    exact ih.2 v (by omega) i hi

/-- Decode the bits of every view without assuming that the bits came from a record. -/
def decodedViews (op : MOpcode) (bits : ℕ → Bool) (v : ℕ) : ℕ :=
  ((List.range (viewWidth op.integerClass v)).map fun i =>
    if bits (op.integerClass.viewOffset v + i) then 2 ^ i else 0).sum

/-- A decoded view contains exactly its prescribed bits below its width. -/
private theorem decoded_bit (op : MOpcode) (bits : ℕ → Bool) (v i : ℕ) :
    (decodedViews op bits v).testBit i =
      (decide (i < viewWidth op.integerClass v) && bits (op.integerClass.viewOffset v + i)) :=
  Protocol.Routes.testBit_sum_pow (fun j => bits (op.integerClass.viewOffset v + j)) _ _

/-- Decoding a record's logical bits recovers the original view values. -/
theorem decodedViews_record (op : MOpcode) (record : MRecord) (bits : ℕ → Bool)
    (h : ∀ i < op.integerClass.logicalBits, bits i = record.logicalBit op i) :
    decodedViews op bits = op.integerClass.viewValues record := by
  let cls := op.integerClass
  have fits (v : ℕ) : cls.viewValues record v < 2 ^ viewWidth cls v := by
    unfold IntegerClass.viewValues viewWidth
    cases cls.views[v]? with
    | none => exact Nat.two_pow_pos _
    | some kind =>
      have hw : 0 < cls.width := by rcases op with op | op <;> cases op <;> decide
      exact value_lt _ hw _ kind
  have packed := packed_prefix cls.viewOffset (cls.viewValues record) (viewWidth cls)
    (offset_succ cls) fits cls.views.length
  funext v
  apply Nat.eq_of_testBit_eq
  intro i
  rw [decoded_bit]
  by_cases hi : i < viewWidth cls v
  · have hv : v < cls.views.length := by
      by_contra! hlen
      simp [viewWidth, List.getElem?_eq_none hlen] at hi
    have hb := Nat.lt_of_lt_of_le (Nat.add_lt_add_left hi (cls.viewOffset v)) (view_end_le cls v)
    rw [decide_eq_true hi, Bool.true_and, h _ hb]
    exact packed.2 v hv i hi
  · have hi' := Nat.le_of_not_lt hi
    rw [decide_eq_false hi, Bool.false_and]
    exact (Nat.testBit_lt_two_pow ((fits v).trans_le (Nat.pow_le_pow_right (by decide) hi'))).symm

/-- A slice must stay within the width of its view. -/
private def fitsView (cls : IntegerClass) (term : FormTerm) : Bool :=
  match term.operand with
  | .one => true
  | .slice v lo len => decide (lo + len ≤ viewWidth cls v)

/-- All slices in the opcode catalog fit their views. -/
private theorem catalog_fits (op : MOpcode) :
    op.integerClass.equations.all (fun eqn =>
      [eqn.left, eqn.right, eqn.output].all fun form => form.terms.all (fitsView op.integerClass)) := by
  rcases op with op | op <;> cases op <;> decide

/-- Reading a form from the catalog gives the bounds for each of its terms. -/
private theorem terms_fit (op : MOpcode) (e : ℕ) (side : FormSide)
    (eqn : RankOneEquation) (he : op.integerClass.equations[e]? = some eqn) :
    ∀ term ∈ (eqn.side side).terms, fitsView op.integerClass term = true := by
  have hall := List.all_eq_true.mp (catalog_fits op) eqn (List.mem_of_getElem? he)
  have hmem : eqn.side side ∈ [eqn.left, eqn.right, eqn.output] := by
    cases side <;> simp [RankOneEquation.side]
  exact List.all_eq_true.mp (List.all_eq_true.mp hall _ hmem)

/-- Beyond the last view all bit coefficients vanish. -/
theorem bitCoefficient_eq_zero (op : MOpcode) (e : ℕ) (side : FormSide) (bit : ℕ)
    (h : op.integerClass.logicalBits ≤ bit) :
    op.integerClass.bitCoefficient e side bit = 0 := by
  unfold IntegerClass.bitCoefficient
  cases he : op.integerClass.equations[e]? with
  | none => rfl
  | some eqn =>
    change (eqn.side side).bitCoefficient op.integerClass.viewOffset bit = 0
    unfold LinearForm.bitCoefficient
    apply List.sum_eq_zero
    intro x hx
    obtain ⟨term, ht, rfl⟩ := List.mem_map.mp hx
    have hf := terms_fit op e side eqn he term ht
    cases ho : term.operand with
    | one => rfl
    | slice v lo len =>
      simp only [fitsView, ho, decide_eq_true_eq] at hf
      have hend := view_end_le op.integerClass v
      simp only [ite_eq_right (show ¬ (op.integerClass.viewOffset v + lo ≤ bit ∧
        bit < op.integerClass.viewOffset v + lo + len) by omega)]

/-- Binary expansion of the low bits, with integer coefficients. -/
private theorem low_bits_sum (x len : ℕ) :
    (∑ j ∈ Finset.range len, (2 : ℤ) ^ j * (if x.testBit j then 1 else 0)) =
      ↑(x % 2 ^ len) := by
  induction len with
  | zero => simp
  | succ n ih =>
    rw [Finset.sum_range_succ, ih, Nat.mod_pow_succ, Nat.testBit_eq_decide_div_mod_eq]
    rcases Nat.mod_two_eq_zero_or_one (x / 2 ^ n) with h | h <;> simp [h]

/-- Restrict a sum to its supported interval and index from zero. -/
private theorem interval_sum (start len n : ℕ) (fit : start + len ≤ n) (f : ℕ → ℤ) :
    (∑ i ∈ Finset.range n, if start ≤ i ∧ i < start + len then f i else 0) =
      ∑ j ∈ Finset.range len, f (start + j) := by
  rw [show n = start + len + (n - (start + len)) by omega,
    Finset.sum_range_add, Finset.sum_range_add]
  have first : (∑ i ∈ Finset.range start,
      if start ≤ i ∧ i < start + len then f i else 0) = 0 := by
    apply Finset.sum_eq_zero
    intro i hi
    rw [Finset.mem_range] at hi
    exact ite_eq_right (by omega)
  rw [first, zero_add]
  refine (congrArg₂ (· + ·) ?_ ?_).trans (add_zero _)
  · apply Finset.sum_congr rfl
    intro j hj
    rw [Finset.mem_range] at hj
    exact ite_eq_left (by omega)
  · apply Finset.sum_eq_zero
    intro j _
    exact ite_eq_right (by omega)

/-- The bit coefficients of one slice evaluate to its scaled, shifted view value. -/
private theorem slice_eval (op : MOpcode) (bits : ℕ → Bool) (v lo len : ℕ)
    (c : ℤ) (fits : lo + len ≤ viewWidth op.integerClass v) :
    let start := op.integerClass.viewOffset v + lo
    (∑ i ∈ Finset.range op.integerClass.logicalBits,
      (if start ≤ i ∧ i < start + len then c * 2 ^ (i - start) else 0) *
        (if bits i then 1 else 0)) =
      c * ↑(decodedViews op bits v / 2 ^ lo % 2 ^ len) := by
  let start := op.integerClass.viewOffset v + lo
  have hend : start + len ≤ op.integerClass.logicalBits := by
    have := view_end_le op.integerClass v
    unfold start
    omega
  simp only [ite_mul, zero_mul]
  rw [interval_sum _ _ _ hend, ← low_bits_sum, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro j hj
  have below : j + lo < viewWidth op.integerClass v := by
    rw [Finset.mem_range] at hj
    omega
  rw [Nat.testBit_div_two_pow, decoded_bit, decide_eq_true below, Bool.true_and,
    Nat.add_sub_cancel_left, mul_assoc, show start + j = op.integerClass.viewOffset v + (j + lo)
      by unfold start; omega]

/-- Summing the singleton expansions gives the affine expansion of a whole form. -/
private theorem linear_eval (op : MOpcode) (bits : ℕ → Bool) (form : LinearForm)
    (fits : ∀ t ∈ form.terms, fitsView op.integerClass t = true) :
    form.constantTerm + (∑ i ∈ Finset.range op.integerClass.logicalBits,
      form.bitCoefficient op.integerClass.viewOffset i * (if bits i then 1 else 0)) =
        form.eval (decodedViews op bits) := by
  rcases form with ⟨terms⟩
  induction terms with
  | nil => simp [LinearForm.constantTerm, LinearForm.bitCoefficient, LinearForm.eval]
  | cons t rest ih =>
    have ht := fits t List.mem_cons_self
    have tail := ih (fun s hs => fits s (List.mem_cons_of_mem t hs))
    simp only [LinearForm.constantTerm, LinearForm.bitCoefficient, LinearForm.eval,
      List.map_cons, List.sum_cons, add_mul, Finset.sum_add_distrib] at tail ⊢
    rw [add_add_add_comm, tail]
    congr 1
    cases h : t.operand with
    | one => simp
    | slice v lo len =>
      simp only [fitsView, h, decide_eq_true_eq] at ht
      rw [zero_add]
      exact slice_eval op bits v lo len _ ht

/-- Every class form evaluates on the views decoded from the logical bits. -/
theorem class_form_eval (op : MOpcode) (e : ℕ) (side : FormSide) (bits : ℕ → Bool)
    (eqn : RankOneEquation) (he : op.integerClass.equations[e]? = some eqn) :
    op.integerClass.formConstant e side + ∑ bit ∈ Finset.range op.integerClass.logicalBits,
      op.integerClass.bitCoefficient e side bit * (if bits bit then 1 else 0) =
        (eqn.side side).eval (decodedViews op bits) := by
  simp only [IntegerClass.formConstant, IntegerClass.bitCoefficient, he]
  exact linear_eval op bits _ (terms_fit op e side eqn he)

end BinaryJoltQed.Piop.Integer.Records
