import BinaryJoltQed.Protocol.Routes.Correct.Bounds
import BinaryJoltQed.Protocol.Routes.Correct.Sources

/-!
# Route correctness: forms as XORs of wires

A form is a list of terms, and `Form.eval` (`Bytecode/Eval.lean:116`, Rust `eval`,
`crates/binary-jolt-arith/src/decode.rs::eval`) XORs the terms' values. The lane builder places a
form through its wires (`formWires`, `Protocol/Routes.lean:55`, Rust `Term::wires`): each wire
copies one source bit `w.bit` into one output bit `w.out`. This file shows that bit `i < 64` of
`Form.eval s f` is the XOR of the source bits of the wires with output `i`
(`ofBool_getLsbD_form_eval`, stated over $\mathbb{F}_2$ as a sum). The statement needs no
well-formedness of the form: a term whose output or source range leaves the word contributes exactly
the wires that land inside it, because the mask `allOnes >>> (64 - len)` and `BitVec.getLsbD` cut
off at 64 the same way.

Combined with `sum_sources`, the toggles that one form places in router `r` (`Routes.form`)
contribute to each column of the form's word the matching bit of the form evaluated at the
cycle's sources, times the selector (`toggleSum_form`). That step uses `formWF` (wire bits below
64, `formWires_lt`) and `FormRoutable`.
-/

open scoped BigOperators

namespace BinaryJoltQed.Protocol.Routes

open BinaryJoltQed.Bytecode
open Layout (ChunkWidths)
open Tables (LaneRouter PublicRows logKRam logKBytecode ofBool)

/-- Summing `g k` over the `k < n` with `d + k = i` picks `k = i - d` when it is in range. -/
theorem sum_range_offset (g : ℕ → ZMod 2) (d i : ℕ) :
    ∀ n, ((List.range n).map fun k => if d + k = i then g k else 0).sum =
      if d ≤ i ∧ i - d < n then g (i - d) else 0
  | 0 => by simp
  | n + 1 => by
    rw [List.range_succ, List.map_append, List.sum_append, sum_range_offset g d i n]
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
    by_cases h : d + n = i
    · subst h
      simp
    · have e : (d ≤ i ∧ i - d < n + 1) ↔ (d ≤ i ∧ i - d < n) := by omega
      simp only [h, ↓reduceIte, add_zero, e]

/-- Bit `i < 64` of a term's value: inside the output range `[dst, dst + len)` it is source bit
`src + (i - dst)` (or `src` for a fill), and outside it is zero. -/
theorem getLsbD_term_eval (s : Sources) (t : Term) (i : ℕ) (hi : i < 64) :
    (Term.eval s t).getLsbD i = (decide (t.dst ≤ i ∧ i - t.dst < t.len) &&
      (s t.source).getLsbD (t.src + if t.fill then 0 else i - t.dst)) := by
  have hmask : ∀ k, k < 64 →
      (BitVec.allOnes 64 >>> (64 - t.len)).getLsbD k = decide (k < t.len) := by
    intro k hk
    rw [BitVec.getLsbD_ushiftRight, BitVec.getLsbD_allOnes]
    exact decide_eq_decide.mpr (by omega)
  unfold Term.eval
  by_cases hlt : i < t.dst
  · have hn : ¬ (t.dst ≤ i ∧ i - t.dst < t.len) := by omega
    cases t.fill <;> simp only [Bool.false_eq_true, ↓reduceIte, hn, decide_false, Bool.false_and]
    · simp [BitVec.getLsbD_shiftLeft, hlt]
    · split <;> simp [BitVec.getLsbD_shiftLeft, hlt]
  · have hs : ∀ x : BitVec 64, (x <<< t.dst).getLsbD i = x.getLsbD (i - t.dst) := by
      intro x
      rw [BitVec.getLsbD_shiftLeft]
      simp [hi, hlt]
    have hd : (t.dst ≤ i ∧ i - t.dst < t.len) ↔ i - t.dst < t.len := by omega
    cases hf : t.fill
    · simp only [Bool.false_eq_true, ↓reduceIte]
      rw [hs, BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight, hmask _ (by omega), decide_eq_decide.mpr hd,
        Bool.and_comm]
    · simp only [↓reduceIte, Nat.add_zero]
      have hv : (s t.source >>> t.src).getLsbD 0 = (s t.source).getLsbD t.src := by
        rw [BitVec.getLsbD_ushiftRight, Nat.add_zero]
      rw [hv]
      cases (s t.source).getLsbD t.src
      · simp
      · simp only [↓reduceIte, Bool.and_true]
        rw [hs, hmask _ (by omega), decide_eq_decide.mpr hd]

/-- Bit `i < 64` of a term's value, embedded in $\mathbb{F}_2$, is the sum of the source bits of
the term's wires with output `i`. -/
theorem ofBool_getLsbD_term_eval (s : Sources) (t : Term) (i : ℕ) (hi : i < 64) :
    (ofBool ((Term.eval s t).getLsbD i) : ZMod 2) =
      ((termWires t).map fun w =>
        if w.out = i then (ofBool ((s w.source).getLsbD w.bit) : ZMod 2) else 0).sum := by
  rw [termWires, List.map_map]
  have hg := sum_range_offset (fun k => (ofBool ((s t.source).getLsbD
    (t.src + if t.fill then 0 else k)) : ZMod 2)) t.dst i t.len
  simp only [Function.comp_def]
  rw [hg, getLsbD_term_eval s t i hi]
  by_cases hd : t.dst ≤ i ∧ i - t.dst < t.len
  · simp only [hd, decide_true, Bool.true_and, and_self, ↓reduceIte]
  · simp only [hd, decide_false, Bool.false_and, ↓reduceIte, ofBool_false]

/-- **A form is the XOR of its wires.** Bit `i < 64` of `Form.eval s f`, embedded in
$\mathbb{F}_2$, is the sum over the wires of `f` (`formWires`) with output `i` of their source
bits. -/
theorem ofBool_getLsbD_form_eval (s : Sources) (f : Form) (i : ℕ) (hi : i < 64) :
    (ofBool ((Form.eval s f).getLsbD i) : ZMod 2) =
      ((formWires f).map fun w =>
        if w.out = i then (ofBool ((s w.source).getLsbD w.bit) : ZMod 2) else 0).sum := by
  unfold Form.eval formWires
  suffices h : ∀ (acc : BitVec 64),
      (ofBool ((f.foldl (fun acc t => acc ^^^ t.eval s) acc).getLsbD i) : ZMod 2) =
        ofBool (acc.getLsbD i) + ((f.flatMap termWires).map fun w =>
          if w.out = i then (ofBool ((s w.source).getLsbD w.bit) : ZMod 2) else 0).sum by
    rw [h, BitVec.getLsbD_zero, ofBool_false, zero_add]
  induction f with
  | nil => simp
  | cons t f ih =>
    intro acc
    rw [List.foldl_cons, ih, BitVec.getLsbD_xor, Tables.ofBool_xor,
      ofBool_getLsbD_term_eval s t i hi, List.flatMap_cons, List.map_append, List.sum_append,
      add_assoc]

/-! ## The toggles of a placed form -/

/-- The contribution of concatenated toggle lists is the sum of their contributions. -/
theorem toggleSum_flatMap {α : Type} {T : ℕ} (widths : ChunkWidths)
    (bits : Fin T → Fin 256 → ZMod 2) (pub : PublicRows (logKRam widths) (logKBytecode widths))
    (r : LaneRouter) (j : Fin T) (l : List α) (g : α → List Entry) (c : ℕ) :
    toggleSum widths bits pub r j (l.flatMap g) c =
      (l.map fun a => toggleSum widths bits pub r j (g a) c).sum := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    rw [List.flatMap_cons, List.map_cons, List.sum_cons, ← ih]
    simp only [toggleSum, List.map_append, List.sum_append]

/-- The toggles of one wire placed in column `col` contribute to column `c` the sum of the source
table over the wire's source indices times the selector, when `col = c`. -/
theorem toggleSum_wire {T : ℕ} (widths : ChunkWidths) (bits : Fin T → Fin 256 → ZMod 2)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (r : LaneRouter) (j : Fin T)
    (ctx : Context) (col h : ℕ) (v : Variant) (w : Wire) (c : ℕ) :
    toggleSum widths bits pub r j (wire ctx r col h v w) c =
      if col = c then
        ((sources ctx r v w.source w.bit).map (srcAt widths bits pub r j)).sum *
          selAt widths bits pub r j h
      else 0 := by
  unfold toggleSum wire
  rw [List.map_map]
  by_cases hc : col = c
  · simp only [Function.comp_def, hc, ↓reduceIte, List.sum_map_mul_right]
  · simp [Function.comp_def, hc]

variable {T : ℕ} (B : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
  (pub : PublicRows (logKRam widths) (logKBytecode widths)) (j : Fin T)

/-- **The toggles of a placed form.** Over $\mathbb{F}_2$ and on any Boolean table, the toggles
that router `r` places for form `f` from column `base` under selector `h` (`Routes.form`, Rust
`Builder::form`) contribute to column `c` bit `c - base` of `f` evaluated at the cycle's sources,
times the selector, inside the form's word `[base, base + 64)`, and nothing outside it. The form
must fit in one word (`formWF`) and read only sources that `r` routes (`FormRoutable`); the store
hypothesis is needed only when a term reads `RdWriteValue`. -/
theorem toggleSum_form (r : LaneRouter) (lowestAddress : BitVec 64) (v : Variant) (f : Form)
    (base h c : ℕ) (hwf : formWF f = true) (hr : FormRoutable r f = true)
    (hstore : ∀ t ∈ f, t.source = .RdWriteValue →
      Tables.store widths (boolTable B) pub j = ofBool (isStore v)) :
    toggleSum widths (boolTable B) pub r j (form ⟨widths, lowestAddress.toNat⟩ r base h v f) c =
      if base ≤ c ∧ c - base < 64 then
        ofBool ((Form.eval (Sources.fromParts (laneRow B widths pub j) (laneBase B widths pub j)
            (laneParts B widths j) lowestAddress) f).getLsbD (c - base)) *
          selAt widths (boolTable B) pub r j h
      else 0 := by
  unfold form
  rw [toggleSum_flatMap]
  simp only [toggleSum_wire]
  by_cases hc : base ≤ c ∧ c - base < 64
  · simp only [hc, and_self, ↓reduceIte]
    rw [ofBool_getLsbD_form_eval _ f _ hc.2, ← List.sum_map_mul_right]
    congr 1
    refine List.map_congr_left fun w hw => ?_
    have hlt := formWires_lt hwf hw
    have hrw := routable_of_mem_formWires hr hw
    have hs : w.source = .RdWriteValue →
        Tables.store widths (boolTable B) pub j = ofBool (isStore v) := by
      intro e
      obtain ⟨t, ht, hw⟩ := mem_formWires.mp hw
      obtain ⟨i, -, rfl⟩ := mem_termWires.mp hw
      exact hstore t ht e
    by_cases ho : w.out = c - base
    · have e : base + w.out = c := by omega
      simp only [e, ↓reduceIte,
        sum_sources B widths pub j r lowestAddress v w.source w.bit hlt.2 hrw hs]
      simp only [ho, ↓reduceIte]
    · simp only [show base + w.out ≠ c by omega, ho, ↓reduceIte, zero_mul]
  · simp only [hc, ↓reduceIte]
    refine List.sum_eq_zero fun x hx => ?_
    obtain ⟨w, hw, rfl⟩ := List.mem_map.mp hx
    have hlt := formWires_lt hwf hw
    simp only [show base + w.out ≠ c by omega, ↓reduceIte]

end BinaryJoltQed.Protocol.Routes
