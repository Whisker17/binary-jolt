import BinaryJoltQed.Protocol.Routes.Correct.Selectors

/-!
# Route correctness: columns of placed words

The lane witness is seven 64-bit blocks, and the builder places forms and wires at block
starts. This file reads both sides column by column over $\mathbb{F}_2$: `bitAt base W c` is bit
`c - base` of a word `W` placed at column `base`, zero outside the word. A witness column is the
sum of the `bitAt` values of its seven blocks (`ofBool_column`). A wire placed at column `col`
contributes the bit of its source word to column `col` (`srcSum_wire_bit`), and a form placed at
`base` contributes the bits of its value (`srcSum_form`, from `ofBool_getLsbD_form_eval`).
-/

open scoped BigOperators

namespace BinaryJoltQed.Protocol.Routes

open BinaryJoltQed.Bytecode
open Layout (ChunkWidths)
open Tables (LaneRouter PublicRows logKRam logKBytecode ofBool)

/-! ## Words placed at a column -/

/-- Bit `c - base` of the word `W` placed from column `base`, and zero outside its 64 columns. -/
def bitAt (base : Nat) (W : BitVec 64) (c : Nat) : ZMod 2 :=
  if base ≤ c ∧ c < base + 64 then ofBool (W.getLsbD (c - base)) else 0

theorem bitAt_xor (base : Nat) (A B : BitVec 64) (c : Nat) :
    bitAt base (A ^^^ B) c = bitAt base A c + bitAt base B c := by
  unfold bitAt
  split
  · rw [BitVec.getLsbD_xor, Tables.ofBool_xor]
  · simp

@[simp] theorem bitAt_zero (base c : Nat) : bitAt base 0 c = 0 := by
  unfold bitAt; split <;> simp

/-- A witness column is the sum over the seven blocks of the block's bit there. -/
theorem ofBool_column (z : Lane.Witness) {c : Nat} (hc : c < 448) :
    (ofBool (z.column c) : ZMod 2) =
      bitAt 0 z.small c + bitAt 64 z.laneA c + bitAt 128 z.laneB c + bitAt 192 z.laneC c +
        bitAt 256 z.rdResidual c + bitAt 320 z.ramResidual c + bitAt 384 z.nextPCResidual c := by
  have block (index : Nat) (word : BitVec 64) :
      bitAt (64 * index) word c =
        if c / 64 = index then ofBool (word.getLsbD (c % 64)) else 0 := by
    unfold bitAt
    by_cases inside : c / 64 = index
    · rw [ite_eq_left (by omega), ite_eq_left inside, show c - 64 * index = c % 64 by omega]
    · rw [ite_eq_right (by omega), ite_eq_right inside]
  unfold Lane.Witness.column
  rw [block 0, block 1, block 2, block 3, block 4, block 5, block 6]
  have cases : c / 64 = 0 ∨ c / 64 = 1 ∨ c / 64 = 2 ∨ c / 64 = 3 ∨
      c / 64 = 4 ∨ c / 64 = 5 ∨ c / 64 = 6 := by omega
  rcases cases with h | h | h | h | h | h | h <;> simp [h, Lane.Witness.word]

/-! ## Sums over wires and output bits -/

/-- A sum over wires of a condition on the wire's output bit regroups by output bit. -/
theorem sum_wires_by_out (L : List Wire) (hL : ∀ w ∈ L, w.out < 64) (Q : Nat → Prop)
    [DecidablePred Q] (b : Wire → ZMod 2) :
    (L.map fun w => if Q w.out then b w else 0).sum =
      ((List.range 64).map fun i =>
        if Q i then (L.map fun w => if w.out = i then b w else 0).sum else 0).sum := by
  induction L with
  | nil => simp
  | cons w L ih =>
    have hw := hL w List.mem_cons_self
    rw [List.map_cons, List.sum_cons, ih (fun x hx => hL x (List.mem_cons_of_mem _ hx))]
    have key : ((List.range 64).map fun i =>
        if Q i then (if w.out = i then b w else 0) else 0).sum = if Q w.out then b w else 0 := by
      have := sum_range_indicator w.out (fun i => if Q i then b w else 0) 64
      simp only [hw, ↓reduceIte] at this
      rw [← this]
      refine congrArg List.sum (List.map_congr_left fun i _ => ?_)
      by_cases h₁ : w.out = i
      · subst h₁; simp
      · simp [h₁, Ne.symm h₁]
    rw [← key, ← List.sum_map_add]
    refine congrArg List.sum (List.map_congr_left fun i _ => ?_)
    simp only [List.map_cons, List.sum_cons]
    split <;> simp

/-- Summing `G` over the output bits `i < 64` with `P i` and `d + i = c` picks `i = c - d`. -/
theorem sum_range_at (P : Nat → Prop) [DecidablePred P] (d c : Nat) (G : Nat → ZMod 2) :
    ((List.range 64).map fun i => if P i ∧ d + i = c then G i else 0).sum =
      if d ≤ c ∧ c - d < 64 ∧ P (c - d) then G (c - d) else 0 := by
  have h := sum_range_offset (fun k => if P k then G k else 0) d c 64
  have e : ((List.range 64).map fun i => if P i ∧ d + i = c then G i else 0) =
      (List.range 64).map fun k => if d + k = c then (if P k then G k else 0) else 0 := by
    refine List.map_congr_left fun i _ => ?_
    by_cases h₁ : P i <;> by_cases h₂ : d + i = c <;> simp [h₁, h₂]
  rw [e, h]
  by_cases h₁ : d ≤ c ∧ c - d < 64 <;> by_cases h₂ : P (c - d) <;> simp [h₁, h₂]

/-- Summing `G` over the output bits `i < 64` with `i = p` and a condition `C` picks `G p`. -/
theorem sum_range_eq_and (p : Nat) (hp : p < 64) (C : Prop) [Decidable C] (G : Nat → ZMod 2) :
    ((List.range 64).map fun i => if i = p ∧ C then G i else 0).sum = if C then G p else 0 := by
  simpa only [ite_mul, one_mul, zero_mul] using sum_range_and_indicator p C G hp

/-! ## Placed wires and forms -/

section Placed

variable {T : Nat} (widths : ChunkWidths) (bits : Fin T → Fin 256 → ZMod 2)
  (pub : PublicRows (logKRam widths) (logKBytecode widths)) (r : LaneRouter) (j : Fin T)

@[simp] theorem srcSum_nil (c : Nat) : srcSum widths bits pub r j [] c = 0 := rfl

theorem srcSum_cons (e : Entry) (L : List Entry) (c : Nat) :
    srcSum widths bits pub r j (e :: L) c =
      (if e.column = c then srcAt widths bits pub r j e.source else 0) +
        srcSum widths bits pub r j L c := by
  simp [srcSum]

theorem srcSum_ite (P : Prop) [Decidable P] (L : List Entry) (c : Nat) :
    srcSum widths bits pub r j (if P then L else []) c =
      if P then srcSum widths bits pub r j L c else 0 := by
  split <;> rfl

theorem srcSum_flatMap {α : Type} (l : List α) (f : α → List Entry) (c : Nat) :
    srcSum widths bits pub r j (l.flatMap f) c =
      (l.map fun a => srcSum widths bits pub r j (f a) c).sum := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [List.flatMap_cons, srcSum_append, ih, List.map_cons, List.sum_cons]

/-- A wire placed at column `col` contributes its sources' values to column `col` only. -/
theorem srcSum_wire (ctx : Context) (col h : Nat) (v : Variant) (w : Wire) (c : Nat) :
    srcSum widths bits pub r j (wire ctx r col h v w) c =
      if col = c then ((sources ctx r v w.source w.bit).map (srcAt widths bits pub r j)).sum
      else 0 := by
  unfold srcSum wire
  rw [List.map_map]
  by_cases hc : col = c
  · simp [hc, Function.comp_def]
  · simp [hc, Function.comp_def]

end Placed

/-- The store hypothesis of `sum_sources` holds outside the Variant router: no other router
routes `RdWriteValue`. -/
theorem store_of_routable {r : LaneRouter} {src : Source} {P : Prop}
    (hr : Routable r src = true) (hP : r = .variant → P) : src = .RdWriteValue → P := by
  intro hs
  subst hs
  cases r with
  | variant => exact hP rfl
  | _ => simp [Routable, routerWord] at hr

section Cycle

variable {T : Nat} (B : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
  (pub : PublicRows (logKRam widths) (logKBytecode widths)) (j : Fin T) (lowestAddress : BitVec 64)

/-- The source words of cycle `j`: `Sources.fromParts` of the lane row, base words and source
parts that `laneWitness` reads. -/
abbrev laneSources : Sources :=
  Sources.fromParts (laneRow B widths pub j) (laneBase B widths pub j)
    (laneParts B widths j) lowestAddress

variable {r : LaneRouter} {v : Variant}
  (hstore : r = .variant → Tables.store widths (boolTable B) pub j = ofBool (isStore v))

include hstore in
/-- A wire of a routable source bit below 64, placed at column `col`, contributes that bit of
the cycle's source word to column `col`. -/
theorem srcSum_wire_bit (col h : Nat) {w : Wire} (hb : w.bit < 64)
    (hr : Routable r w.source = true) (c : Nat) :
    srcSum widths (boolTable B) pub r j (wire ⟨widths, lowestAddress.toNat⟩ r col h v w) c =
      if col = c then ofBool ((laneSources B widths pub j lowestAddress w.source).getLsbD w.bit)
      else 0 := by
  rw [srcSum_wire]
  split
  · exact sum_sources B widths pub j r lowestAddress v w.source w.bit hb hr
      (store_of_routable hr hstore)
  · rfl

include hstore in
/-- A well-formed form of routable sources, placed from column `base`, contributes the source
bits of its wires to the columns `base + out`. -/
theorem srcSum_form_wires (base h : Nat) {f : Form} (hwf : formWF f = true)
    (hrt : FormRoutable r f = true) (c : Nat) :
    srcSum widths (boolTable B) pub r j (form ⟨widths, lowestAddress.toNat⟩ r base h v f) c =
      ((formWires f).map fun w => if base + w.out = c then
        ofBool ((laneSources B widths pub j lowestAddress w.source).getLsbD w.bit) else 0).sum := by
  unfold form
  rw [srcSum_flatMap]
  refine congrArg List.sum (List.map_congr_left fun w hw => ?_)
  exact srcSum_wire_bit B widths pub j lowestAddress hstore _ h (formWires_lt hwf hw).2
    (routable_of_mem_formWires hrt hw) c

include hstore in
/-- A well-formed form of routable sources, placed from column `base`, contributes the bits of
its value: `bitAt base (f.eval s)`. -/
theorem srcSum_form (base h : Nat) {f : Form} (hwf : formWF f = true)
    (hrt : FormRoutable r f = true) (c : Nat) :
    srcSum widths (boolTable B) pub r j (form ⟨widths, lowestAddress.toNat⟩ r base h v f) c =
      bitAt base (f.eval (laneSources B widths pub j lowestAddress)) c := by
  rw [srcSum_form_wires B widths pub j lowestAddress hstore base h hwf hrt c, bitAt]
  split
  · rename_i hc
    rw [ofBool_getLsbD_form_eval _ f (c - base) (by omega)]
    refine congrArg List.sum (List.map_congr_left fun w _ => ?_)
    exact if_congr (by omega) rfl rfl
  · rename_i hc
    refine List.sum_eq_zero fun x hx => ?_
    obtain ⟨w, hw, rfl⟩ := List.mem_map.mp hx
    have := (formWires_lt hwf hw).1
    simp only [show base + w.out ≠ c by omega, ↓reduceIte]

end Cycle

end BinaryJoltQed.Protocol.Routes
