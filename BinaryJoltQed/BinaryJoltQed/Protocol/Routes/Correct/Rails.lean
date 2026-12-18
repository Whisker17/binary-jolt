import BinaryJoltQed.Protocol.Routes.Correct.Columns

/-!
# Route correctness: the rail columns

The rails of a line fill the lane blocks LaneA, LaneB and LaneC and the small-block columns
RightKeyBit and LessThan. The Variant router places the rail forms (`laneRails`), and on a
compare line the Compare router adds the compare block at the position (`compareBlock`). This
file shows that, over $\mathbb{F}_2$ and column by column, the two routers together give the
rail words that `Rv64i.laneWords` computes (`Rv64i.railWords`): `srcSum_rails_adder`,
`srcSum_rails_and` and `srcSum_rails_compare`.
-/

open scoped BigOperators

namespace BinaryJoltQed.Protocol.Routes

open BinaryJoltQed.Bytecode
open Layout (ChunkWidths)
open Tables (LaneRouter PublicRows logKRam logKBytecode ofBool)

/-! ## Wire sums by output bit -/

/-- Bit `i` of the value of form `f` at sources `s`, embedded in $\mathbb{F}_2$. -/
def formBit (s : Sources) (f : Form) (i : Nat) : ZMod 2 := ofBool ((f.eval s).getLsbD i)

/-- Wires with a condition `P` on the output bit and placed at `d + out` give, in column `c`,
the sum `G (c - d)` of the wires with output bit `c - d`. -/
theorem sum_wires_at (L : List Wire) (hL : ∀ w ∈ L, w.out < 64) (b : Wire → ZMod 2)
    (G : Nat → ZMod 2) (hG : ∀ i < 64, (L.map fun w => if w.out = i then b w else 0).sum = G i)
    (P : Nat → Prop) [DecidablePred P] (d c : Nat) :
    (L.map fun w => if P w.out ∧ d + w.out = c then b w else 0).sum =
      if d ≤ c ∧ c - d < 64 ∧ P (c - d) then G (c - d) else 0 := by
  rw [sum_wires_by_out L hL (fun o => P o ∧ d + o = c), ← sum_range_at]
  refine congrArg List.sum (List.map_congr_left fun i hi => ?_)
  rw [hG i (List.mem_range.mp hi)]

/-- Wires with output bit `p < 64`, under a condition `C`, sum to `G p` when `C` holds. -/
theorem sum_wires_eq_and (L : List Wire) (hL : ∀ w ∈ L, w.out < 64) (b : Wire → ZMod 2)
    (G : Nat → ZMod 2) (hG : ∀ i < 64, (L.map fun w => if w.out = i then b w else 0).sum = G i)
    {p : Nat} (hp : p < 64) (C : Prop) [Decidable C] :
    (L.map fun w => if w.out = p ∧ C then b w else 0).sum = if C then G p else 0 := by
  rw [sum_wires_by_out L hL (fun o => o = p ∧ C), ← sum_range_eq_and p hp C G]
  refine congrArg List.sum (List.map_congr_left fun i hi => ?_)
  rw [hG i (List.mem_range.mp hi)]

/-- The wires of a form with output bit `i < 64` sum to bit `i` of its value. -/
theorem sum_formWires_at (s : Sources) (f : Form) {i : Nat} (hi : i < 64) :
    ((formWires f).map fun w =>
        if w.out = i then (ofBool ((s w.source).getLsbD w.bit) : ZMod 2) else 0).sum =
      formBit s f i :=
  (ofBool_getLsbD_form_eval s f i hi).symm

/-- The wires of two forms with output bit `i < 64` sum to the sum of their bits. -/
theorem sum_formWires_append_at (s : Sources) (f g : Form) {i : Nat} (hi : i < 64) :
    ((formWires f ++ formWires g).map fun w =>
        if w.out = i then (ofBool ((s w.source).getLsbD w.bit) : ZMod 2) else 0).sum =
      formBit s f i + formBit s g i := by
  rw [List.map_append, List.sum_append, sum_formWires_at s f hi, sum_formWires_at s g hi]

/-! ## Bits of the rail words -/

/-- LaneA of an adder line: bits below 63 of `right ⊕ sum`. -/
theorem bitAt_carryLeft (a b sm : BitVec 64) (c : Nat) :
    bitAt 64 (Adder.carryLeft a b sm &&& (BitVec.allOnes 64 >>> 1)) c =
      if 64 ≤ c ∧ c - 64 < 64 ∧ c - 64 < 63 then
        ofBool (b.getLsbD (c - 64)) + ofBool (sm.getLsbD (c - 64)) else 0 := by
  unfold bitAt
  by_cases h : 64 ≤ c ∧ c - 64 < 63
  · rw [ite_eq_left (show 64 ≤ c ∧ c < 64 + 64 by omega), ite_eq_left ⟨h.1, by omega, h.2⟩]
    simp only [BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight, BitVec.getLsbD_allOnes,
      Adder.carryLeft, Adder.carry, BitVec.getLsbD_xor, show 1 + (c - 64) < 64 by omega,
      decide_true, Bool.and_true]
    generalize a.getLsbD (c - 64) = x
    generalize b.getLsbD (c - 64) = y
    generalize sm.getLsbD (c - 64) = z
    revert x y z
    decide
  · rw [ite_eq_right (show ¬ (64 ≤ c ∧ c - 64 < 64 ∧ c - 64 < 63) by omega)]
    by_cases h' : 64 ≤ c ∧ c < 64 + 64
    · rw [ite_eq_left h']
      simp only [BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight, BitVec.getLsbD_allOnes,
        show ¬ 1 + (c - 64) < 64 by omega, decide_false, Bool.and_false]
      rfl
    · rw [ite_eq_right h']

/-- LaneB of an adder line: `CarryRight = right + c` is `left ⊕ sum`. -/
theorem carryRight_eq (a b sm : BitVec 64) : Adder.carryRight a b sm = a ^^^ sm := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  simp only [Adder.carryRight, Adder.carry, BitVec.getLsbD_xor]
  generalize a.getLsbD i = x
  generalize b.getLsbD i = y
  generalize sm.getLsbD i = z
  revert x y z
  decide

/-- The carry bit `i` of an adder line, $a_i+b_i+s_i$ over $\mathbb{F}_2$. -/
def carryBit (a b sm : BitVec 64) (i : Nat) : ZMod 2 :=
  ofBool (a.getLsbD i) + ofBool (b.getLsbD i) + ofBool (sm.getLsbD i)

/-- LaneC of an adder line: row `i < 63` is $c_i+c_{i+1}$ and row 63 is $c_0$. -/
theorem bitAt_carryStep (a b sm : BitVec 64) (c : Nat) :
    bitAt 192 (Adder.carryStep a b sm) c =
      (if 192 ≤ c ∧ c - 192 < 64 ∧ c - 192 < 63 then carryBit a b sm (c - 192) else 0) +
        (if 191 ≤ c ∧ c - 191 < 64 ∧ 0 < c - 191 then carryBit a b sm (c - 191) else 0) +
        (if 255 = c then carryBit a b sm 0 else 0) := by
  unfold bitAt
  rcases (by omega : c < 192 ∨ (192 ≤ c ∧ c < 255) ∨ c = 255 ∨ 255 < c) with h | h | h | h
  · rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_right (by omega)]
    simp
  · obtain ⟨i, rfl⟩ : ∃ i, c = 192 + i := ⟨c - 192, by omega⟩
    rw [ite_eq_left (by omega), ite_eq_left (by omega), ite_eq_left (by omega),
      ite_eq_right (by omega), show 192 + i - 192 = i by omega,
      show 192 + i - 191 = 1 + i by omega]
    simp only [Adder.carryStep, Adder.carry, carryBit, BitVec.getLsbD_or, BitVec.getLsbD_and,
      BitVec.getLsbD_xor, BitVec.getLsbD_ushiftRight, BitVec.getLsbD_allOnes,
      BitVec.getLsbD_shiftLeft, show 1 + i < 64 by omega, show i < 64 by omega,
      show i < 63 by omega, decide_true, Bool.and_true, Bool.not_true,
      Bool.and_false, Bool.false_and, Bool.or_false, add_zero]
    generalize a.getLsbD i = x₁
    generalize b.getLsbD i = y₁
    generalize sm.getLsbD i = z₁
    generalize a.getLsbD (1 + i) = x₂
    generalize b.getLsbD (1 + i) = y₂
    generalize sm.getLsbD (1 + i) = z₂
    revert x₁ y₁ z₁ x₂ y₂ z₂
    decide
  · subst h
    rw [ite_eq_left (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_left rfl]
    simp only [Adder.carryStep, Adder.carry, carryBit, BitVec.getLsbD_or, BitVec.getLsbD_and,
      BitVec.getLsbD_xor, BitVec.getLsbD_ushiftRight, BitVec.getLsbD_allOnes,
      BitVec.getLsbD_shiftLeft, BitVec.getLsbD_one, Nat.reduceSub, Nat.reduceAdd,
      Nat.reduceLT, decide_true, decide_false, Bool.and_true, Bool.not_false, Bool.and_false,
      Bool.true_and, Bool.false_or, zero_add]
    generalize a.getLsbD 0 = x
    generalize b.getLsbD 0 = y
    generalize sm.getLsbD 0 = z
    revert x y z
    decide
  · rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_right (by omega)]
    simp

/-- LaneB of a compare line: the key difference below the position, plus the position's
monomial. -/
theorem bitAt_compareB (a b : BitVec 64) {pos : Nat} (hpos : pos < 64) (c : Nat) :
    bitAt 128 (((a ^^^ b) &&& (BitVec.allOnes 64 >>> (64 - pos))) ^^^ (1#64 <<< pos)) c =
      (if 128 ≤ c ∧ c - 128 < 64 ∧ c - 128 < pos then
        ofBool (a.getLsbD (c - 128)) + ofBool (b.getLsbD (c - 128)) else 0) +
      (if 128 + pos = c then 1 else 0) := by
  rw [bitAt_xor]
  congr 1
  · unfold bitAt
    by_cases h : 128 ≤ c ∧ c < 128 + 64
    · rw [ite_eq_left h]
      by_cases hp : c - 128 < pos
      · rw [ite_eq_left ⟨h.1, by omega, hp⟩]
        simp only [BitVec.getLsbD_and, BitVec.getLsbD_xor, BitVec.getLsbD_ushiftRight,
          BitVec.getLsbD_allOnes, show 64 - pos + (c - 128) < 64 by omega, decide_true,
          Bool.and_true, Tables.ofBool_xor]
      · rw [ite_eq_right (by omega)]
        simp only [BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight, BitVec.getLsbD_allOnes,
          show ¬ 64 - pos + (c - 128) < 64 by omega, decide_false, Bool.and_false]
        rfl
    · rw [ite_eq_right h, ite_eq_right (by omega)]
  · unfold bitAt
    by_cases h : 128 + pos = c
    · subst h
      rw [ite_eq_left (by omega), ite_eq_left rfl]
      simp only [BitVec.getLsbD_shiftLeft, BitVec.getLsbD_one, show 128 + pos - 128 = pos by omega,
        hpos, Nat.lt_irrefl, Nat.sub_self, decide_true, decide_false, Bool.not_false,
        Bool.true_and, Nat.ofNat_pos]
      rfl
    · rw [ite_eq_right h]
      by_cases h' : 128 ≤ c ∧ c < 128 + 64
      · rw [ite_eq_left h']
        simp only [BitVec.getLsbD_shiftLeft, BitVec.getLsbD_one]
        by_cases hlt : c - 128 < pos
        · simp [hlt]
        · have : ¬ c - 128 - pos = 0 := by omega
          simp [hlt, this]
      · rw [ite_eq_right h']

/-- LaneA of a compare line: every row is the `KeysDiffer` bit. -/
theorem bitAt_keysDiffer (kd : Bool) (c : Nat) :
    bitAt 64 (if kd then BitVec.allOnes 64 else 0#64) c =
      if 64 ≤ c ∧ c - 64 < 64 then ofBool kd else 0 := by
  unfold bitAt
  by_cases h : 64 ≤ c ∧ c < 64 + 64
  · have h' : 64 ≤ c ∧ c - 64 < 64 := ⟨h.1, by omega⟩
    rw [ite_eq_left h, ite_eq_left h']
    cases kd
    · simp
    · show ofBool ((BitVec.allOnes 64).getLsbD (c - 64)) = ofBool true
      rw [BitVec.getLsbD_allOnes, decide_eq_true (show c - 64 < 64 by omega)]
  · rw [ite_eq_right h, ite_eq_right (by omega)]

section Cycle

variable {T : Nat} (B : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
  (pub : PublicRows (logKRam widths) (logKBytecode widths)) (j : Fin T) (lowestAddress : BitVec 64)

section Router

variable {r : LaneRouter} {v : Variant}
  (hstore : r = .variant → Tables.store widths (boolTable B) pub j = ofBool (isStore v))

include hstore in
/-- Wires filtered by a condition `P` on the output bit and placed at column `col out`
contribute, by output bit `i`, the sum `G i` of the wires with that output bit. -/
theorem srcSum_filter_wires (L : List Wire)
    (hL : ∀ w ∈ L, w.out < 64 ∧ w.bit < 64 ∧ Routable r w.source = true)
    (P : Nat → Prop) [DecidablePred P] (col : Nat → Nat) (h : Nat) (G : Nat → ZMod 2)
    (hG : ∀ i < 64, (L.map fun w => if w.out = i then
      (ofBool ((laneSources B widths pub j lowestAddress w.source).getLsbD w.bit) : ZMod 2)
      else 0).sum =
        G i)
    (c : Nat) :
    srcSum widths (boolTable B) pub r j
        ((L.filter fun w => decide (P w.out)).flatMap fun w =>
          wire ⟨widths, lowestAddress.toNat⟩ r (col w.out) h v w) c =
      ((List.range 64).map fun i => if P i ∧ col i = c then G i else 0).sum := by
  rw [srcSum_flatMap]
  have step : ∀ w ∈ L.filter (fun w => decide (P w.out)),
      srcSum widths (boolTable B) pub r j
        (wire ⟨widths, lowestAddress.toNat⟩ r (col w.out) h v w) c =
        if col w.out = c then
          (ofBool ((laneSources B widths pub j lowestAddress w.source).getLsbD w.bit) : ZMod 2)
        else 0 := fun w hw =>
    have hw' := hL w (List.mem_filter.mp hw).1
    srcSum_wire_bit B widths pub j lowestAddress hstore (col w.out) h hw'.2.1 hw'.2.2 c
  rw [List.map_congr_left step, sum_map_filter]
  have e : (L.map fun w => if decide (P w.out) = true then
        (if col w.out = c then
          (ofBool ((laneSources B widths pub j lowestAddress w.source).getLsbD w.bit) : ZMod 2)
        else 0) else 0) =
      L.map fun w => if P w.out ∧ col w.out = c then
        (ofBool ((laneSources B widths pub j lowestAddress w.source).getLsbD w.bit) : ZMod 2)
          else 0 := by
    refine List.map_congr_left fun w _ => ?_
    by_cases h₁ : P w.out <;> by_cases h₂ : col w.out = c <;> simp [h₁, h₂]
  rw [e, sum_wires_by_out L (fun w hw => (hL w hw).1) (fun o => P o ∧ col o = c)]
  refine congrArg List.sum (List.map_congr_left fun i hi => ?_)
  rw [hG i (List.mem_range.mp hi)]

include hstore in
/-- Wires filtered by a condition `P` on the output bit and placed at `d + out` contribute, in
column `c`, the sum `G (c - d)` of the wires with output bit `c - d`, when `P (c - d)`. -/
theorem srcSum_filter_offset (L : List Wire)
    (hL : ∀ w ∈ L, w.out < 64 ∧ w.bit < 64 ∧ Routable r w.source = true)
    (P : Nat → Prop) [DecidablePred P] (d h : Nat) (G : Nat → ZMod 2)
    (hG : ∀ i < 64, (L.map fun w => if w.out = i then
      (ofBool ((laneSources B widths pub j lowestAddress w.source).getLsbD w.bit) : ZMod 2)
      else 0).sum =
        G i)
    (c : Nat) :
    srcSum widths (boolTable B) pub r j
        ((L.filter fun w => decide (P w.out)).flatMap fun w =>
          wire ⟨widths, lowestAddress.toNat⟩ r (d + w.out) h v w) c =
      if d ≤ c ∧ c - d < 64 ∧ P (c - d) then G (c - d) else 0 := by
  rw [srcSum_filter_wires B widths pub j lowestAddress hstore L hL P (fun o => d + o) h G hG c]
  exact sum_range_at P d c G

include hstore in
/-- Wires with output bit `p < 64`, all placed at column `col`, contribute `G p` to column
`col`. -/
theorem srcSum_filter_point (L : List Wire)
    (hL : ∀ w ∈ L, w.out < 64 ∧ w.bit < 64 ∧ Routable r w.source = true)
    {p : Nat} (hp : p < 64) (col h : Nat) (G : Nat → ZMod 2)
    (hG : ∀ i < 64, (L.map fun w => if w.out = i then
      (ofBool ((laneSources B widths pub j lowestAddress w.source).getLsbD w.bit) : ZMod 2)
      else 0).sum =
        G i)
    (c : Nat) :
    srcSum widths (boolTable B) pub r j
        ((L.filter fun w => decide (w.out = p)).flatMap
          (wire ⟨widths, lowestAddress.toNat⟩ r col h v)) c =
      if col = c then G p else 0 := by
  rw [srcSum_filter_wires B widths pub j lowestAddress hstore L hL (fun o => o = p) (fun _ => col) h G hG c]
  exact sum_range_eq_and p hp (col = c) G

end Router

/-! ## The rails of each kind -/

section Rails

variable {v : Variant} (hstore : Tables.store widths (boolTable B) pub j = ofBool (isStore v))
  (q : Nat)

/-- The wires of a list of well-formed forms of Variant-routable sources. -/
theorem wires_good {fs : List Form} (hwf : ∀ f ∈ fs, formWF f = true)
    (hrt : ∀ f ∈ fs, FormRoutable .variant f = true) :
    ∀ w ∈ fs.flatMap formWires, w.out < 64 ∧ w.bit < 64 ∧ Routable .variant w.source = true := by
  intro w hw
  obtain ⟨f, hf, hw⟩ := List.mem_flatMap.mp hw
  exact ⟨(formWires_lt (hwf f hf) hw).1, (formWires_lt (hwf f hf) hw).2,
    routable_of_mem_formWires (hrt f hf) hw⟩

include hstore in
/-- **And rails.** The left, right and output forms fill LaneA, LaneB and LaneC. -/
theorem srcSum_rails_and {lf rf of : Form} (hwf : ∀ f ∈ [lf, rf, of], formWF f = true)
    (hrt : ∀ f ∈ [lf, rf, of], FormRoutable .variant f = true) (c : Nat) :
    srcSum widths (boolTable B) pub .variant j
        (laneRails ⟨widths, lowestAddress.toNat⟩ q v (.and lf rf of)) c =
      bitAt 64 (lf.eval (laneSources B widths pub j lowestAddress)) c +
        bitAt 128 (rf.eval (laneSources B widths pub j lowestAddress)) c +
        bitAt 192 (of.eval (laneSources B widths pub j lowestAddress)) c := by
  simp only [laneRails, srcSum_append]
  rw [srcSum_form B widths pub j lowestAddress (fun _ => hstore) _ _ (hwf lf (by simp))
      (hrt lf (by simp)),
    srcSum_form B widths pub j lowestAddress (fun _ => hstore) _ _ (hwf rf (by simp))
      (hrt rf (by simp)),
    srcSum_form B widths pub j lowestAddress (fun _ => hstore) _ _ (hwf of (by simp))
      (hrt of (by simp))]
  rfl

include hstore in
/-- The carry-step wires of the adder forms fill LaneC: each wire at its own row below 63, at
the row below it, and row 0's wires also at row 63. -/
theorem srcSum_carryStep {lf rf sf : Form} (hwf : ∀ f ∈ [lf, rf, sf], formWF f = true)
    (hrt : ∀ f ∈ [lf, rf, sf], FormRoutable .variant f = true) (c : Nat) :
    srcSum widths (boolTable B) pub .variant j
        (carryStep ⟨widths, lowestAddress.toNat⟩ 192 q v [lf, rf, sf]) c =
      (if 192 ≤ c ∧ c - 192 < 64 ∧ c - 192 < 63 then
          carryBit (lf.eval (laneSources B widths pub j lowestAddress))
            (rf.eval (laneSources B widths pub j lowestAddress))
            (sf.eval (laneSources B widths pub j lowestAddress)) (c - 192) else 0) +
        (if 191 ≤ c ∧ c - 191 < 64 ∧ 0 < c - 191 then
          carryBit (lf.eval (laneSources B widths pub j lowestAddress))
            (rf.eval (laneSources B widths pub j lowestAddress))
            (sf.eval (laneSources B widths pub j lowestAddress)) (c - 191) else 0) +
        (if 255 = c then
          carryBit (lf.eval (laneSources B widths pub j lowestAddress))
            (rf.eval (laneSources B widths pub j lowestAddress))
            (sf.eval (laneSources B widths pub j lowestAddress)) 0 else 0) := by
  have hL := wires_good hwf hrt
  have hG : ∀ i < 64, ((([lf, rf, sf].flatMap formWires)).map fun w => if w.out = i then
      (ofBool ((laneSources B widths pub j lowestAddress w.source).getLsbD w.bit) : ZMod 2)
      else 0).sum =
        carryBit (lf.eval (laneSources B widths pub j lowestAddress))
          (rf.eval (laneSources B widths pub j lowestAddress))
          (sf.eval (laneSources B widths pub j lowestAddress)) i := by
    intro i hi
    simp only [List.flatMap_cons, List.flatMap_nil, List.append_nil, List.map_append,
      List.sum_append, sum_formWires_at _ _ hi, formBit, carryBit, add_assoc]
  unfold carryStep
  rw [srcSum_flatMap]
  have step : ∀ w ∈ [lf, rf, sf].flatMap formWires,
      srcSum widths (boolTable B) pub .variant j
          ((if w.out < 63 then wire ⟨widths, lowestAddress.toNat⟩ .variant (192 + w.out) q v w
              else []) ++
            (if 0 < w.out then wire ⟨widths, lowestAddress.toNat⟩ .variant (192 - 1 + w.out) q v w
              else []) ++
            (if w.out = 0 then wire ⟨widths, lowestAddress.toNat⟩ .variant (192 + 63) q v w
              else [])) c =
        (if w.out < 63 ∧ 192 + w.out = c then
            (ofBool ((laneSources B widths pub j lowestAddress w.source).getLsbD w.bit) : ZMod 2)
          else 0) +
          (if 0 < w.out ∧ 191 + w.out = c then
            (ofBool ((laneSources B widths pub j lowestAddress w.source).getLsbD w.bit) : ZMod 2)
          else 0) +
          (if w.out = 0 ∧ 255 = c then
            (ofBool ((laneSources B widths pub j lowestAddress w.source).getLsbD w.bit) : ZMod 2)
          else 0) := by
    intro w hw
    have hw' := hL w hw
    have hwire := fun col => srcSum_wire_bit B widths pub j lowestAddress (r := .variant) (v := v)
      (fun _ => hstore) col q hw'.2.1 hw'.2.2 c
    simp only [srcSum_append, srcSum_ite, hwire, Nat.reduceSub, Nat.reduceAdd]
    simp only [ite_and]
  rw [List.map_congr_left step, List.sum_map_add, List.sum_map_add]
  have hL' : ∀ w ∈ [lf, rf, sf].flatMap formWires, w.out < 64 := fun w hw => (hL w hw).1
  rw [sum_wires_at _ hL' _ _ hG (· < 63) 192 c, sum_wires_at _ hL' _ _ hG (0 < ·) 191 c,
    sum_wires_eq_and _ hL' _ _ hG (by decide : 0 < 64) (255 = c)]

include hstore in
/-- **Adder rails.** The adder line's rails fill LaneA, LaneB and LaneC with `CarryLeft` (bit 63
masked), `CarryRight` and `CarryStep`. -/
theorem srcSum_rails_adder {lf rf sf : Form} (hwf : ∀ f ∈ [lf, rf, sf], formWF f = true)
    (hrt : ∀ f ∈ [lf, rf, sf], FormRoutable .variant f = true) (c : Nat) :
    srcSum widths (boolTable B) pub .variant j
        (laneRails ⟨widths, lowestAddress.toNat⟩ q v (.adder lf rf sf)) c =
      bitAt 64 (Adder.carryLeft (lf.eval (laneSources B widths pub j lowestAddress))
          (rf.eval (laneSources B widths pub j lowestAddress))
          (sf.eval (laneSources B widths pub j lowestAddress)) &&& (BitVec.allOnes 64 >>> 1)) c +
        bitAt 128 (Adder.carryRight (lf.eval (laneSources B widths pub j lowestAddress))
          (rf.eval (laneSources B widths pub j lowestAddress))
          (sf.eval (laneSources B widths pub j lowestAddress))) c +
        bitAt 192 (Adder.carryStep (lf.eval (laneSources B widths pub j lowestAddress))
          (rf.eval (laneSources B widths pub j lowestAddress))
          (sf.eval (laneSources B widths pub j lowestAddress))) c := by
  have hrs : ∀ f ∈ [rf, sf], formWF f = true := fun f hf => hwf f (by simp_all)
  have hrs' : ∀ f ∈ [rf, sf], FormRoutable .variant f = true := fun f hf => hrt f (by simp_all)
  simp only [laneRails, laneA, laneB, laneC, srcSum_append]
  rw [srcSum_filter_offset B widths pub j lowestAddress (fun _ => hstore) _ (wires_good hrs hrs')
      (· < 63) 64 q
      (fun i => formBit (laneSources B widths pub j lowestAddress) rf i +
        formBit (laneSources B widths pub j lowestAddress) sf i)
      (fun i hi => by
        simp only [List.flatMap_cons, List.flatMap_nil, List.append_nil]
        exact sum_formWires_append_at _ rf sf hi) c,
    srcSum_form B widths pub j lowestAddress (fun _ => hstore) _ _ (hwf lf (by simp))
      (hrt lf (by simp)),
    srcSum_form B widths pub j lowestAddress (fun _ => hstore) _ _ (hwf sf (by simp))
      (hrt sf (by simp)),
    srcSum_carryStep B widths pub j lowestAddress hstore q hwf hrt c,
    bitAt_carryLeft, carryRight_eq, bitAt_xor, bitAt_carryStep]
  simp only [formBit]
  ring

include hstore in
/-- **Compare rails.** The compare line's Variant rails (both keys into LaneC, `KeysDiffer` into
every LaneA row, bit 0 of the less-than form into LessThan) and the Compare block at the
position fill the five rail words. -/
theorem srcSum_rails_compare {kk : KeyKind} {lt : Form}
    (hwf : ∀ f ∈ [kk.keys.1, kk.keys.2, lt], formWF f = true)
    (hrt : ∀ f ∈ [kk.keys.1, kk.keys.2, lt], FormRoutable .variant f = true)
    {pos : Nat} (hpos : pos < 64) (c : Nat) :
    srcSum widths (boolTable B) pub .variant j
        (laneRails ⟨widths, lowestAddress.toNat⟩ q v (.compare kk lt)) c +
      srcSum widths (boolTable B) pub .compare j
        (compareBlock ⟨widths, lowestAddress.toNat⟩ kk pos) c =
      (if Lane.rightKeyBitColumn = c then
          ofBool ((kk.keys.2.eval (laneSources B widths pub j lowestAddress)).getLsbD pos) else 0) +
        (if Lane.lessThanColumn = c then
          ofBool ((lt.eval (laneSources B widths pub j lowestAddress)).getLsbD 0) else 0) +
        bitAt 64 (if (laneParts B widths j).keysDiffer then BitVec.allOnes 64 else 0#64) c +
        bitAt 128 (((kk.keys.1.eval (laneSources B widths pub j lowestAddress) ^^^
            kk.keys.2.eval (laneSources B widths pub j lowestAddress)) &&&
            (BitVec.allOnes 64 >>> (64 - pos))) ^^^ (1#64 <<< pos)) c +
        bitAt 192 (kk.keys.1.eval (laneSources B widths pub j lowestAddress) ^^^
          kk.keys.2.eval (laneSources B widths pub j lowestAddress)) c := by
  have hk := keys_wf kk
  have hkr := keys_routable kk
  have hnv : LaneRouter.compare = .variant →
      Tables.store widths (boolTable B) pub j = ofBool (isStore Variant.NOOP) := by
    intro h; cases h
  have hk2 : ∀ w ∈ formWires kk.keys.2,
      w.out < 64 ∧ w.bit < 64 ∧ Routable .compare w.source = true := fun w hw =>
    ⟨(formWires_lt hk.2 hw).1, (formWires_lt hk.2 hw).2, routable_of_mem_formWires hkr.2 hw⟩
  have hk12 : ∀ w ∈ formWires kk.keys.1 ++ formWires kk.keys.2,
      w.out < 64 ∧ w.bit < 64 ∧ Routable .compare w.source = true := by
    intro w hw
    rcases List.mem_append.mp hw with h | h
    · exact ⟨(formWires_lt hk.1 h).1, (formWires_lt hk.1 h).2, routable_of_mem_formWires hkr.1 h⟩
    · exact hk2 w h
  have hlt : ∀ w ∈ formWires lt,
      w.out < 64 ∧ w.bit < 64 ∧ Routable .variant w.source = true := fun w hw =>
    ⟨(formWires_lt (hwf lt (by simp)) hw).1, (formWires_lt (hwf lt (by simp)) hw).2,
      routable_of_mem_formWires (hrt lt (by simp)) hw⟩
  have hbit : (ofBool (((laneSources B widths pub j lowestAddress) Source.KeysDiffer).getLsbD 0) :
      ZMod 2) = ofBool (laneParts B widths j).keysDiffer := by
    simp only [laneSources, Sources.fromParts]
    cases h : (laneParts B widths j).keysDiffer <;> simp
  have hkd : srcSum widths (boolTable B) pub .variant j ((List.range 64).flatMap fun row =>
      wire ⟨widths, lowestAddress.toNat⟩ .variant (64 + row) q v ⟨0, .KeysDiffer, 0⟩) c =
      if 64 ≤ c ∧ c - 64 < 64 then ofBool (laneParts B widths j).keysDiffer else 0 := by
    rw [srcSum_flatMap]
    have step : ∀ row ∈ List.range 64, srcSum widths (boolTable B) pub .variant j
        (wire ⟨widths, lowestAddress.toNat⟩ .variant (64 + row) q v ⟨0, .KeysDiffer, 0⟩) c =
          if 64 + row = c then ofBool (laneParts B widths j).keysDiffer else 0 := by
      intro row _
      rw [srcSum_wire_bit B widths pub j lowestAddress (r := .variant) (v := v) (fun _ => hstore)
        (64 + row) q (w := ⟨0, .KeysDiffer, 0⟩) (by decide) rfl c]
      exact if_congr Iff.rfl hbit rfl
    rw [List.map_congr_left step]
    exact sum_range_offset (fun _ => ofBool (laneParts B widths j).keysDiffer) 64 c 64
  have hone : srcSum widths (boolTable B) pub .compare j
      [⟨128 + pos, 64 * 3, pos + 64 * KeyKind.all.idxOf kk⟩] c =
        if 128 + pos = c then 1 else 0 := by
    simp only [srcSum, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
    split <;> simp [srcAt_compare_one]
  simp only [laneRails, compareBlock, lessThan, laneA, laneB, laneC, srcSum_append]
  rw [srcSum_form B widths pub j lowestAddress (fun _ => hstore) _ _ hk.1 (hrt _ (by simp)),
    srcSum_form B widths pub j lowestAddress (fun _ => hstore) _ _ hk.2 (hrt _ (by simp)), hkd,
    srcSum_filter_point B widths pub j lowestAddress (fun _ => hstore) _ hlt
      (by decide : 0 < 64) _ q
      (formBit (laneSources B widths pub j lowestAddress) lt)
      (fun i hi => sum_formWires_at _ lt hi) c,
    srcSum_filter_point B widths pub j lowestAddress hnv _ hk2 hpos _ _
      (formBit (laneSources B widths pub j lowestAddress) kk.keys.2)
      (fun i hi => sum_formWires_at _ _ hi) c,
    srcSum_filter_offset B widths pub j lowestAddress hnv _ hk12 (· < pos) 128 _
      (fun i => formBit (laneSources B widths pub j lowestAddress) kk.keys.1 i +
        formBit (laneSources B widths pub j lowestAddress) kk.keys.2 i)
      (fun i hi => sum_formWires_append_at _ _ _ hi) c,
    hone, bitAt_keysDiffer, bitAt_compareB _ _ hpos, bitAt_xor]
  simp only [formBit]
  ring

end Rails

end Cycle

end BinaryJoltQed.Protocol.Routes
