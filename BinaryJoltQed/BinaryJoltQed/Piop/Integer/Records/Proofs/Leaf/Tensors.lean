import BinaryJoltQed.Piop.Integer.Records.Proofs.Leaf.Claims

/-!
# Restricting leaf weights to aligned record windows

Both admitted layouts require at most 64 tensor terms per decoder piece and two per auxiliary
level.
-/

namespace BinaryJoltQed.Piop.Integer.Records.LeafProof

open LayoutProof ExponentSchedule

variable {p : SparsePlan} (ha : p.Admitted) (t : LeafTranscript p)

/-- Every used level respects the common public row bound. -/
theorem rows_bound (h : p.Admitted) (k : ℕ) (hk : k ≤ p.schedule.nonterminalCount) :
    p.schedule.logRows k ≤ 12 :=
  (Finset.le_sup (f := p.schedule.logRows)
    (Finset.mem_range.mpr (Nat.lt_succ_of_le hk))).trans h.2.2.2.1

/-- A partial table is read by its own left tree and the previous right tree. -/
theorem auxiliary_tensors (h : p.Admitted) (l : Fin p.schedule.nonterminalCount) :
    ∃ terms : List AuxiliaryTensor, terms.length ≤ 2 ∧
      (∀ term ∈ terms, term.rowLog ≤ 12 ∧
        term.rowLog + term.columnLog = p.schedule.logBits (l.val + 1)) ∧
      ∀ index, (t.claims.normalized.auxiliary l).weight index =
        (terms.map fun term => term.weight index.val).sum := by
  let s := p.schedule
  let k := l.val + 1
  let c := pointAt t.coefficients
  let own : AuxiliaryTensor :=
    ⟨s.logRows k, fun i =>
      c (leftEquation k) * cubeWeight (s.leafRows t.leafPoint (s.logRows k)) i *
        (s.rowBase t.point k i + 1) + c (s.parityEquation k) * s.rowParity t.point k i,
      s.columnLog k, s.leafColumns t.leafPoint _⟩
  let prev : AuxiliaryTensor :=
    ⟨partialRowLog, fun i =>
      c (rightEquation l) * cubeWeight (s.leafRows t.leafPoint partialRowLog) i *
        (partialBase i + 1) + if i.val = 0 then c (s.parityEquation l) else 0,
      s.columnLog l, s.leafColumns t.leafPoint _⟩
  have hk : k ≤ s.nonterminalCount := l.isLt
  refine ⟨[own, prev], le_rfl, ?_, ?_⟩
  · simp only [List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true]
    exact ⟨⟨rows_bound h _ hk, Nat.add_sub_of_le (s.logRows_le _ hk)⟩,
      ⟨show 7 ≤ 12 by decide, Nat.add_comm _ _⟩⟩
  intro i
  change s.tableWeight t.point t.leafPoint t.coefficients (l.val + 1) i = _
  simp only [own, prev, k, c, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    add_zero, AuxiliaryTensor.weight, Fin.val_ofNat, tableWeight, Nat.succ_sub_one,
    Nat.succ_pos, show l.val < s.nonterminalCount from l.isLt, true_and, ↓reduceIte, show l.val + 1 ≤ s.nonterminalCount from hk]
  rw [mul_comm, mul_comm (cubeWeight _ _)]

/-- A decoder weight with an explicit bound on the number of window tensors. -/
def Represented (cap limit : ℕ) (f : ℕ → ℕ → SparseField) : Prop :=
  ∃ terms : List DecoderTensor, terms.length ≤ limit ∧
    (∀ term ∈ terms, term.Fits cap) ∧ ∀ i b, (terms.map fun term => term.weight i b).sum = f i b

/-- Store a word-valued table in row order. -/
def wordTensor (start lo hi : ℕ) (q : Fin hi → SparseField) (f : ℕ → ℕ → SparseField) :
    DecoderTensor :=
  ⟨start, lo, hi, q, false, (List.range (64 * 2 ^ lo)).map fun j => f (j / 64) (j % 64), 1⟩

/-- Six low record variables and six bit variables fit a table of 4096 entries. -/
theorem word_fits {cap start lo hi : ℕ} (q : Fin hi → SparseField) (f : ℕ → ℕ → SparseField)
    (small : lo ≤ 6) (align : 2 ^ (lo + hi) ∣ start)
    (fit : start + 2 ^ (lo + hi) ≤ 2 ^ cap) :
    (wordTensor start lo hi q f).Fits cap := by
  refine ⟨by simp [wordTensor, DecoderTensor.width], ?_, Nat.mod_eq_zero_of_dvd align, fit⟩
  simp only [wordTensor, List.length_map, List.length_range]
  exact Nat.mul_le_mul_left 64 (Nat.pow_le_pow_right (by decide) small)

/-- The low word-table address and high equality factors recover the specified weight. -/
theorem word_at (start lo hi : ℕ) (q : Fin hi → SparseField) (f : ℕ → ℕ → SparseField)
    (i b : ℕ) :
    (wordTensor start lo hi q f).weight i b =
      if start ≤ i ∧ i - start < 2 ^ (lo + hi) ∧ b < 64 then
        f ((i - start) % 2 ^ lo) b * cubeWeight q ((i - start) / 2 ^ lo) else 0 := by
  simp only [DecoderTensor.weight, wordTensor, DecoderTensor.width, Bool.false_eq_true, ↓reduceIte]
  split
  · next h =>
      have lt := cell_lt h.2.2 (Nat.mod_lt (i - start) (Nat.two_pow_pos lo))
      rw [List.getElem?_map, List.getElem?_eq_getElem (by simpa using lt)]
      simp [Nat.add_mul_div_left _ _ (by decide : 0 < 64), Nat.div_eq_of_lt h.2.2,
        Nat.mod_eq_of_lt h.2.2]
  · rfl

/-- A window weight is zero off its interval and outside the word. -/
def window (start height : ℕ) (f : ℕ → ℕ → SparseField) (i b : ℕ) :=
  if start ≤ i ∧ i - start < 2 ^ height ∧ b < 64 then f (i - start) b else 0

/-- A seventh low coordinate can be encoded by selecting either half with an equality bit. -/
theorem two_tables {cap start lo hi : ℕ} (align : 2 ^ (lo + hi) ∣ start)
    (fit : start + 2 ^ (lo + hi) ≤ 2 ^ cap) (small : lo ≤ 7)
    (q : Fin hi → SparseField) (f : ℕ → ℕ → SparseField) :
    Represented cap 2 (window start (lo + hi) fun i b =>
      f (i % 2 ^ lo) b * cubeWeight q (i / 2 ^ lo)) := by
  by_cases h : lo ≤ 6
  · exact ⟨[wordTensor start lo hi q f], by simp,
      by simpa using word_fits q f h align fit, fun i b => by simp [word_at, window]⟩
  have eq : lo = 7 := by omega
  subst lo
  let atBit := fun (v : SparseField) (j : Fin (1 + hi)) =>
    if j.val = 0 then v else drawAt q (j.val - 1)
  have split (v : SparseField) (n : ℕ) :
      cubeWeight (atBit v) n =
        (if n % 2 = 1 then v else 1 - v) * cubeWeight q (n / 2) := by
    have tail : subPoint (atBit v) 1 hi = q := by
      funext j
      simp [subPoint, atBit, drawAt, j.isLt]
    have fact := split_exact (atBit v) (k := 1) (m := hi) rfl
      (Nat.mod_lt n (by decide : 0 < 2 ^ 1)) (n / 2)
    rw [pow_one, Nat.mod_add_div, tail] at fact
    rw [fact]
    congr 1
    simp [cubeWeight, subPoint, atBit, Nat.testBit_eq_decide_div_mod_eq]
  let t0 := wordTensor start 6 (1 + hi) (atBit 0) f
  let t1 := wordTensor start 6 (1 + hi) (atBit 1) fun r b => f (r + 64) b
  rw [show 7 + hi = 6 + (1 + hi) by omega] at align fit
  refine ⟨[t0, t1], by simp, ?_, ?_⟩
  · simp only [List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true]
    exact ⟨word_fits _ _ le_rfl align fit, word_fits _ _ le_rfl align fit⟩
  intro i b
  simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero, t0, t1,
    word_at, window, split, show 6 + (1 + hi) = 7 + hi by omega, Nat.div_div_eq_div_mul]
  split
  · by_cases e : (i - start) / 64 % 2 = 1
    · simp [e, show (i-start) % 128 = (i-start) % 64 + 64 by omega]
    · simp [e, show (i-start) % 128 = (i-start) % 64 by omega]
  · simp

/-- Above the row table the weight is an equality polynomial on the column digits. -/
private theorem factor_high {k m : ℕ} (hk : p.schedule.logRows 0 ≤ k)
    (hm : k + m ≤ p.layout.logBits) :
    ∃ q : Fin m → SparseField, ∀ base, 2 ^ (k + m) ∣ base →
      ∀ x < 2 ^ k, ∃ a : SparseField, ∀ j < 2 ^ m,
        p.schedule.tableWeight t.point t.leafPoint t.coefficients 0
          (base + x + 2 ^ k * j) = a * cubeWeight q j := by
  let r := p.schedule.logRows 0
  let n := p.schedule.columnLog 0
  let point := p.schedule.leafColumns t.leafPoint n
  obtain ⟨u, ku⟩ := Nat.exists_eq_add_of_le hk
  change k = r + u at ku
  have hn : u + m ≤ n := by
    change u + m ≤ p.layout.logBits - r
    omega
  refine ⟨subPoint (subPoint point u (n - u)) 0 m, ?_⟩
  rintro _ ⟨z, rfl⟩ x hx
  have low : x / 2 ^ r < 2 ^ u := by
    rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _), mul_comm, ← pow_add, ← ku]
    exact hx
  let rows := fun i =>
    pointAt t.coefficients (leftEquation 0) * cubeWeight (p.schedule.leafRows t.leafPoint r) i *
      (p.schedule.rowBase t.point 0 i + 1) + pointAt t.coefficients (p.schedule.parityEquation 0) *
      p.schedule.rowParity t.point 0 i
  refine ⟨cubeWeight (subPoint point 0 u) (x / 2 ^ r) *
    cubeWeight (subPoint (subPoint point u (n-u)) m (n-u-m)) z * rows (x % 2 ^ r), ?_⟩
  intro j hj
  have eq : 2 ^ (k + m) * z + x + 2 ^ k * j =
      x + 2 ^ r * (2 ^ u * (j + 2 ^ m * z)) := by rw [ku, pow_add, pow_add]; ring
  rw [eq]
  simp only [tableWeight, Nat.zero_le, ↓reduceIte, lt_self_iff_false, false_and, add_zero]
  change cubeWeight point ((_ + 2 ^ r * _) / 2 ^ r) * rows ((_ + 2 ^ r * _) % 2 ^ r) = _
  rw [Nat.add_mul_div_left _ _ (Nat.two_pow_pos _), Nat.add_mul_mod_self_left,
    cubeWeight_split point (by omega : u ≤ n) low,
    cubeWeight_split _ (by omega : m ≤ n-u) hj]
  ring

/-- An aligned rectangle contributes at most two tensors, even at a 32-bit stride. -/
theorem window_tables (h : p.Admitted) {cap start m w base : ℕ}
    (align : 2 ^ m ∣ start) (fit : start + 2 ^ m ≤ 2 ^ cap)
    (baseAlign : 2 ^ (w + m) ∣ base) (width : 5 ≤ w) (size : w + m ≤ p.layout.logBits)
    (mask : ℕ → ℕ → Prop) [DecidableRel mask] :
    Represented cap 2 (window start m fun i b =>
      ∑ x ∈ Finset.range (2 ^ w), if mask x b then
        p.schedule.tableWeight t.point t.leafPoint t.coefficients 0
          (base + x + 2 ^ w * i) else 0) := by
  let f := fun i b => ∑ x ∈ Finset.range (2 ^ w), if mask x b then
    p.schedule.tableWeight t.point t.leafPoint t.coefficients 0 (base + x + 2 ^ w * i) else 0
  by_cases small : m ≤ 7
  · have eq : window start m f = window start (m + 0) (fun i b =>
        f (i % 2 ^ m) b * cubeWeight (0 : Fin 0 → SparseField) (i / 2 ^ m)) := by
      funext i b
      simp only [window, Nat.add_zero]
      split
      · next ht => simp [Nat.mod_eq_of_lt ht.2.1, cubeWeight]
      · rfl
    change Represented cap 2 (window start m f)
    rw [eq]
    exact two_tables align fit small _ _
  obtain ⟨d, hd⟩ := Nat.exists_eq_add_of_le (by omega : 7 ≤ m)
  subst m
  rw [← Nat.add_assoc] at size baseAlign
  obtain ⟨q, fact⟩ := factor_high t (k := w + 7) (m := d)
    ((rows_bound h 0 (Nat.zero_le _)).trans (by omega)) size
  have factors (r x : ℕ) (hr : r < 2 ^ 7) (hx : x < 2 ^ w) :
      ∃ a, ∀ j < 2 ^ d, p.schedule.tableWeight t.point t.leafPoint t.coefficients 0
        (base + x + 2 ^ w * (r + 2 ^ 7 * j)) = a * cubeWeight q j := by
    obtain ⟨a, eq⟩ := fact base baseAlign (x + 2 ^ w * r) (by rw [pow_add]; exact cell_lt hx hr)
    refine ⟨a, fun j hj => ?_⟩
    rw [← eq j hj, pow_add]
    ring_nf
  choose! a ha using factors
  let table := fun r b => ∑ x ∈ Finset.range (2 ^ w), if mask x b then a r x else 0
  have eq : window start (7 + d) f = window start (7 + d) (fun i b =>
      table (i % 2 ^ 7) b * cubeWeight q (i / 2 ^ 7)) := by
    funext i b
    unfold window
    split
    · next ht =>
        have high : (i-start) / 2 ^ 7 < 2 ^ d := by
          rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _), mul_comm, ← pow_add]
          exact ht.2.1
        dsimp only [table, f]
        rw [Finset.sum_mul]
        apply Finset.sum_congr rfl
        intro x hx
        have he := ha _ _ (Nat.mod_lt (i-start) (Nat.two_pow_pos _)) (Finset.mem_range.mp hx) _ high
        rw [Nat.mod_add_div] at he
        split <;> simp [he]
    · rfl
  change Represented cap 2 (window start (7 + d) f)
  rw [eq]
  exact two_tables align fit le_rfl _ _

/-- Tensor counts add across windows. -/
theorem combine_windows {α : Type} (xs : List α) {cap : ℕ} (f : α → ℕ → ℕ → SparseField)
    (h : ∀ x ∈ xs, Represented cap 2 (f x)) :
    Represented cap (2 * xs.length) (fun i b => (xs.map fun x => f x i b).sum) := by
  induction xs with
  | nil => exact ⟨[], le_rfl, by simp, by simp⟩
  | cons x xs ih =>
    obtain ⟨ts, lt, fit, eq⟩ := h x (by simp)
    obtain ⟨us, lu, fu, eu⟩ := ih (fun a ha => h a (List.mem_cons_of_mem _ ha))
    exact ⟨ts ++ us, by simp; omega, fun a hm => (List.mem_append.mp hm).elim (fit a) (fu a), by simp [eq, eu]⟩

/-- Restrict one logical column to the specified decoder bit. -/
def readsBit (op : MOpcode) (part : DecoderPart) (col bit : ℕ) : Prop :=
  col < op.integerClass.logicalBits ∧ (LeafSource.decoder part, bit) ∈ op.sourceReads col

instance (op : MOpcode) (part : DecoderPart) : DecidableRel (readsBit op part) :=
  fun i j => inferInstanceAs (Decidable (i < op.integerClass.logicalBits ∧
    (LeafSource.decoder part, j) ∈ op.sourceReads i))

/-- Padding a column range by zero does not alter its contribution. -/
theorem pad_reads (op : MOpcode) (part : DecoderPart) (s b n : ℕ)
    (hn : op.integerClass.logicalBits ≤ n) :
    (∑ col ∈ Finset.range op.integerClass.logicalBits,
      if (LeafSource.decoder part, b) ∈ op.sourceReads col then t.slotWeight s col else 0) =
    ∑ col ∈ Finset.range n, if readsBit op part col b then t.slotWeight s col else 0 := by
  refine Eq.trans ?_ (Finset.sum_subset (Finset.range_mono hn) ?_)
  · apply Finset.sum_congr rfl
    intro col hc
    simp [readsBit, Finset.mem_range.mp hc]
  · intro col _ hc
    simp [readsBit, mt Finset.mem_range.mpr hc]

/-- No source contributes beyond the 64 bit positions of a word. -/
theorem bit_bound (h : p.Admitted) (op : MOpcode) (part : DecoderPart) (i b : ℕ)
    (hb : ¬ b < 64) : p.originalWeight t.claims op (.decoder part) i b = 0 := by
  rw [original h]
  apply Finset.sum_eq_zero
  intro s _
  split
  · apply Finset.sum_eq_zero
    intro c hc
    exact ite_eq_right fun read => hb ((read_facts _ _ (Finset.mem_range.mp hc)).2.2 _ read).1
  · rfl

/-- Assemble the contributions of at most 32 windows. -/
theorem assemble {α : Type} (xs : List α) (len : xs.length ≤ 32) (cap : ℕ)
    (f : α → ℕ → ℕ → SparseField) (g : ℕ → ℕ → SparseField)
    (rep : ∀ x ∈ xs, Represented cap 2 (f x))
    (eq : ∀ i b, g i b = (xs.map fun x => f x i b).sum) :
    Represented cap 64 g := by
  obtain ⟨terms, ht, fit, val⟩ := combine_windows xs f rep
  exact ⟨terms, by omega, fit, fun i b => (val i b).trans (eq i b).symm⟩

/-- A sum over local offsets selects exactly one record inside the window. -/
private theorem select_record (start m i : ℕ) (f : ℕ → SparseField) :
    (∑ j ∈ Finset.range (2 ^ m), if start + j = i then f j else 0) =
      if start ≤ i ∧ i - start < 2 ^ m then f (i - start) else 0 := by
  split
  · next hi =>
      rw [Finset.sum_eq_single (i - start)]
      · simp [Nat.add_sub_of_le hi.1]
      · exact fun j _ hn => ite_eq_right (by omega)
      · simp [hi.2]
  · exact Finset.sum_eq_zero fun j hj => ite_eq_right (by have := Finset.mem_range.mp hj; omega)

/-- A P1 span reads its local rows at the corresponding ranks of its opcode.
`crates/binary-jolt-verifier/src/bitz/leaves/compile.rs::original` -/
def blockWindow (part : DecoderPart) (a : Block × ℕ) : ℕ → ℕ → SparseField :=
  window (p.layout.rankStarts.getD a.2 0) a.1.logCapacity fun j b =>
    ∑ col ∈ Finset.range a.1.opcode.integerClass.logicalBits,
      if (LeafSource.decoder part, b) ∈ a.1.opcode.sourceReads col then
        t.slotWeight (a.1.offset + j) col else 0

/-- The compiler sums the contributions of all spans of an opcode, including padding.
`crates/binary-jolt-verifier/src/bitz/leaves/compile.rs::original`,
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::rank_start` -/
theorem block_weight (h : p.Admitted) {rs : List Rectangle}
    (hp : p.layout.placement = .perClass rs) (op : MOpcode) (part : DecoderPart) (i b : ℕ) :
    p.originalWeight t.claims op (.decoder part) i b =
      ((p.layout.blocks.zipIdx.filter fun a => decide (a.1.opcode = op)).map fun a =>
        blockWindow t part a i b).sum := by
  by_cases hb : b < 64
  · let g := fun s (_ : MOpcode) => if p.layout.slotRecord s = some (op, i) then
      ∑ x ∈ Finset.range op.integerClass.logicalBits,
        if (LeafSource.decoder part, b) ∈ op.sourceReads x then t.slotWeight s x else 0
      else 0
    have eq : p.originalWeight t.claims op (.decoder part) i b = slotSum p.layout g := by
      rw [original h]
      apply Finset.sum_congr rfl
      intro s _
      unfold g
      cases p.layout.slotRecord s <;> simp
    have filter_sum (xs : List (Block × ℕ)) :
        ((xs.filter fun a => decide (a.1.opcode = op)).map fun a => blockWindow t part a i b).sum =
        (xs.map fun a => if a.1.opcode = op then blockWindow t part a i b else 0).sum := by
      induction xs with
      | nil => rfl
      | cons a xs ih => by_cases he : a.1.opcode = op <;> simp [he, ih]
    rw [eq, sum_blocks hp h.1, filter_sum]
    conv_lhs => rw [← List.zipIdx_map_fst 0 p.layout.blocks, List.map_map]
    apply congrArg List.sum
    apply List.map_congr_left
    rw [List.forall_mem_zipIdx']
    intro k hk
    have get := List.getElem?_eq_getElem hk
    simp only [Function.comp_apply]
    by_cases same : p.layout.blocks[k].opcode = op
    · rw [if_pos same]
      subst op
      simp only [blockWindow, window, hb, and_true]
      refine Eq.trans ?_ (select_record _ _ _ (fun j =>
        ∑ col ∈ Finset.range p.layout.blocks[k].opcode.integerClass.logicalBits,
          if (LeafSource.decoder part, b) ∈ p.layout.blocks[k].opcode.sourceReads col then
            t.slotWeight (p.layout.blocks[k].offset + j) col else 0))
      apply Finset.sum_congr rfl
      intro j hj
      simp only [g, slot_block hp h.1 get (Finset.mem_range.mp hj), Option.some.injEq,
        Prod.mk.injEq, true_and]
    · rw [if_neg same]
      apply Finset.sum_eq_zero
      intro j hj
      simp [g, slot_block hp h.1 get (Finset.mem_range.mp hj), same]
  · rw [bit_bound t h _ _ _ _ hb]
    simp [blockWindow, window, hb]

/-- A decoder part reads a single whole view. The quotient and gap occupy the fourth
and fifth words respectively.
`crates/binary-jolt-arith/src/integer/view.rs::ViewKind::read`,
`crates/binary-jolt-verifier/src/bitz/leaves/source.rs::LeafSource::reads` -/
private theorem decoder_columns {op : MOpcode} (hd : SparseShape.hasDecoder op)
    {part : DecoderPart} {col b : ℕ} (hr : readsBit op part col b) :
    let first := (if part = .quotient then 3 else 4) * op.width
    first ≤ col ∧ col < first + op.width := by
  obtain ⟨v, hv, view, get, j, fit, eq, reads, _⟩ := locate_column op col hr.1
  have views : op.integerClass.views =
      [.tagged .rs1, .tagged .rs2, .tagged .rd, .quotient, .gapWithZero] := by
    rcases op with a | a <;> cases a <;> first | rfl | contradiction
  have mem := hr.2
  rw [reads, ViewKind.sourceReads, if_pos fit] at mem
  rw [views] at hv get
  change v < 5 at hv
  rw [IntegerClass.viewOffset, views, class_width_eq] at eq
  have choices : v = 0 ∨ v = 1 ∨ v = 2 ∨ v = 3 ∨ v = 4 := by omega
  rcases choices with rfl | rfl | rfl | rfl | rfl <;> simp at get <;> subst view
  all_goals
    norm_num [List.take, ViewKind.bitWidth] at fit eq
    cases part <;> by_cases top : j = op.width - 1 <;> simp [top] at mem ⊢ <;> omega

/-- Each span has one rectangle covering every bit that a fixed decoder part can read.
`crates/binary-jolt-verifier/src/bitz/leaves/compile.rs::rectangle_bits`,
`crates/binary-jolt-arith/src/family/capacity/slots.rs::SlotSpans::with_widen_mask` -/
theorem decoder_rectangles {l : MLayout} (h : l.Admitted) {rs : List Rectangle}
    (hp : l.placement = .perClass rs) {idx : ℕ} {block : Block}
    (get : l.blocks[idx]? = some block) (hd : SparseShape.hasDecoder block.opcode)
    (part : DecoderPart) :
    ∃ r ∈ rs.filter (fun r => decide (r.block = idx)), 5 ≤ r.logWidth ∧
      ∀ col b, readsBit block.opcode part col b →
        r.firstBit ≤ col ∧ col < r.firstBit + 2 ^ r.logWidth := by
  obtain ⟨split, eq⟩ := local_parts hp h get
  let cover := fun (op : MOpcode) (r : ℕ × ℕ) =>
    let first := (if part = .quotient then 3 else 4) * op.width
    decide (5 ≤ r.2 ∧ r.1 ≤ first ∧ first + op.width ≤ r.1 + 2 ^ r.2)
  have check (op : MOpcode) (dec : SparseShape.hasDecoder op) :
      (classParts op.integerClass.logicalBits split).any (cover op) = true := by
    unfold cover
    rcases op with op | op <;> cases op <;> cases split <;> cases part <;> revert dec <;> decide
  have found := check _ hd
  rw [← eq] at found
  obtain ⟨pair, mem, ok⟩ := List.any_eq_true.mp found
  obtain ⟨r, hr, rfl⟩ := List.mem_map.mp mem
  obtain ⟨wide, left, right⟩ := of_decide_eq_true ok
  refine ⟨r, hr, wide, fun col b read => ?_⟩
  obtain ⟨lo, hi⟩ := decoder_columns hd read
  exact ⟨left.trans lo, hi.trans_le right⟩

/-- The preceding spans of an opcode have total height divisible by this span's height.
Every span ends within the reservation.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::packed` -/
private theorem span_bounds {l : MLayout} (ha : l.Admitted) {rs : List Rectangle}
    (hp : l.placement = .perClass rs) {i : ℕ} {b : Block} (get : l.blocks[i]? = some b) :
    2 ^ b.logCapacity ∣ l.rankStarts.getD i 0 ∧
    l.rankStarts.getD i 0 + 2 ^ b.logCapacity ≤ l.capacities b.opcode := by
  have sorted := (span_heights ha hp b.opcode).1
  let height := fun xs : List Block =>
    ((xs.filter fun a => a.opcode == b.opcode).map fun a => 2 ^ a.logCapacity).sum
  have total : height l.blocks = l.capacities b.opcode := span_total ha hp b.opcode
  have start : l.rankStarts.getD i 0 = height (l.blocks.take i) := by
    simp [MLayout.rankStarts, hp, List.getD_eq_getElem?_getD, List.getElem?_map,
      List.getElem?_zipIdx, get, height]
  rw [start, ← total]
  suffices ∀ (xs : List Block) (j : ℕ), xs.Pairwise (fun a c => c.logCapacity ≤ a.logCapacity) →
      xs[j]? = some b → 2 ^ b.logCapacity ∣ height (xs.take j) ∧
        height (xs.take j) + 2 ^ b.logCapacity ≤ height xs from this _ _ sorted get
  intro xs
  induction xs with
  | nil => simp
  | cons a xs ih =>
    rintro (_ | j) order hit
    · simp only [List.getElem?_cons_zero, Option.some.injEq] at hit
      subst a
      simp [height]
    · obtain ⟨smaller, rest⟩ := List.pairwise_cons.mp order
      have get' : xs[j]? = some b := hit
      obtain ⟨align, fit⟩ := ih j rest get'
      have dvd := pow_dvd_pow 2 (smaller b (List.mem_of_getElem? get'))
      by_cases eq : a.opcode = b.opcode
      · have step (ys : List Block) : height (a :: ys) = 2 ^ a.logCapacity + height ys := by
          simp [height, eq]
        rw [List.take_succ_cons, step, step]
        exact ⟨dvd_add dvd align, by omega⟩
      · have step (ys : List Block) : height (a :: ys) = height ys := by simp [height, eq]
        rw [List.take_succ_cons, step, step]
        exact ⟨align, fit⟩

/-- Each decoder needs at most two tensors per rank span and at most one span per set bit
of the 32-bit class capacity.
`crates/binary-jolt-verifier/src/bitz/leaves/compile.rs::Table::window_tensors`,
`crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::MAX_TERMS` -/
theorem per_class (h : p.Admitted) {rs : List Rectangle}
    (hp : p.layout.placement = .perClass rs) {block : Block} (hb : block ∈ p.layout.classBlocks)
    (hd : SparseShape.hasDecoder block.opcode) (part : DecoderPart) :
    Represented block.logCapacity 64 (p.originalWeight t.claims block.opcode (.decoder part)) := by
  let op := block.opcode
  have cap : block.logCapacity = Nat.clog 2 (p.layout.capacities op) := by
    obtain ⟨a, _, eq⟩ := List.mem_map.mp hb
    unfold op
    rw [← eq]
  let spans := p.layout.blocks.zipIdx.filter fun a => decide (a.1.opcode = op)
  have len : spans.length ≤ 32 := by
    have count := (span_heights h.1 hp op).2.length_eq
    rw [List.length_map] at count
    have count' : spans.length = (dyadicExponents (p.layout.capacities op)).length := by
      have images : spans.map Prod.fst = p.layout.blocks.filter (fun a => a.opcode == op) := by
        conv_rhs => rw [← List.zipIdx_map_fst 0 p.layout.blocks, List.filter_map]
        apply congrArg (List.map Prod.fst)
        apply List.filter_congr
        intro a _
        exact Bool.eq_iff_iff.mpr (by simp)
      rw [← count, ← images, List.length_map]
    rw [count', dyadicExponents, List.length_reverse]
    refine (List.length_filter_le ..).trans ?_
    rw [List.length_range]
    by_cases zero : p.layout.capacities op = 0
    · rw [zero]; decide
    · exact (Nat.log2_lt zero).mpr (h.1.2.1.2.1 op)
  refine assemble spans len _ (blockWindow t part) _ ?_ (block_weight t h hp op part)
  rintro ⟨a, k⟩ mem
  obtain ⟨present, test⟩ := List.mem_filter.mp mem
  have same : a.opcode = op := of_decide_eq_true test
  obtain ⟨_, hk, he⟩ := List.mem_zipIdx present
  simp only [Nat.zero_add, Nat.sub_zero] at hk he
  have get : p.layout.blocks[k]? = some a := by rw [List.getElem?_eq_getElem hk, ← he]
  have decoder : SparseShape.hasDecoder a.opcode := by rw [same]; exact hd
  obtain ⟨r, hr, wide, covers⟩ := decoder_rectangles h.1 hp get decoder part
  obtain ⟨mem, index⟩ := List.mem_filter.mp hr
  have pack := (per_geometry hp h.1).2.2.1
  have align := pack.aligned r mem
  have bound := pack.bound mem
  simp only [rectangleLogSize, of_decide_eq_true index, get, Option.map_some, Option.getD_some]
    at align bound
  have size := (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp
    ((Nat.le_add_left _ _).trans bound)
  obtain ⟨start, fit⟩ := span_bounds h.1 hp get
  have fit' : p.layout.rankStarts.getD k 0 + 2 ^ a.logCapacity ≤ 2 ^ block.logCapacity := by
    rw [cap, ← same]
    exact fit.trans (Nat.le_pow_clog (by decide) _)
  refine Eq.mp (congrArg (Represented block.logCapacity 2) ?_)
    (window_tables t h start fit' align wide size
      (fun x b => readsBit a.opcode part (r.firstBit + x) b))
  funext i b
  simp only [blockWindow, window]
  split
  · next hi =>
    let n := max a.opcode.integerClass.logicalBits (r.firstBit + 2 ^ r.logWidth)
    rw [pad_reads t _ _ _ _ n (le_max_left _ _)]
    refine Finset.sum_of_injOn (r.firstBit + ·) ?_ ?_ ?_ ?_
    · exact fun _ _ _ _ eq => Nat.add_left_cancel eq
    · intro x hx
      exact Finset.mem_range.mpr
        ((Nat.add_lt_add_left (Finset.mem_range.mp hx) _).trans_le (le_max_right _ _))
    · intro col _ out
      apply ite_eq_right
      intro hit
      obtain ⟨lo, hi⟩ := covers _ _ hit
      exact out ⟨col - r.firstBit, Finset.mem_range.mpr (by omega), Nat.add_sub_of_le lo⟩
    · intro x hx
      rw [LeafTranscript.slotWeight, rectangle_position hp h.1 get hi.2.1 hr
        (Finset.mem_range.mp hx)]
  · rfl

/-- Sorting and packing leave the local dyadic starts and distinct tile sizes intact. -/
private theorem tile_keys (counts : MOpcode → ℕ) :
    let ts := canonicalTiles counts
    (ts.map fun t => (t.opcode, t.logSize)).Nodup ∧
    ∀ t ∈ ts, 2 ^ t.logSize ∣ t.localStart := by
  let tiles := MOpcode.all.flatMap fun op => (dyadicExponents (counts op)).map fun e =>
    (⟨op, dyadicStart (counts op) e, e, 0⟩ : SharedTile)
  let key := fun t : SharedTile => (t.opcode, t.logSize)
  have place (xs : List SharedTile) (n : ℕ) :
      (placeTiles n xs).map key = xs.map key ∧
      (∀ t ∈ placeTiles n xs, 2 ^ t.logSize ∣ t.localStart) ↔
      ∀ t ∈ xs, 2 ^ t.logSize ∣ t.localStart := by
    have eq : (placeTiles n xs).map key = xs.map key := by
      induction xs generalizing n with
      | nil => rfl
      | cons t xs ih => rw [placeTiles, List.map_cons, ih, List.map_cons]
    rw [eq, and_iff_right rfl]
    clear eq
    induction xs generalizing n with
    | nil => simp [placeTiles]
    | cons t xs ih =>
      simp only [placeTiles, List.forall_mem_cons]
      exact and_congr Iff.rfl (ih _)
  have aligned : ∀ t ∈ tiles, 2 ^ t.logSize ∣ t.localStart := by
    intro t ht
    obtain ⟨op, _, h⟩ := List.mem_flatMap.mp ht
    obtain ⟨j, _, rfl⟩ := List.mem_map.mp h
    exact dvd_mul_of_dvd_right (pow_dvd_pow 2 (Nat.le_succ j)) _
  have nd : (tiles.map key).Nodup := by
    unfold tiles
    rw [List.map_flatMap]
    apply List.nodup_flatMap.mpr
    constructor
    · intro op _
      simp only [List.map_map, key, Function.comp_def]
      apply List.Nodup.map (Prod.mk_right_injective _)
      rw [dyadicExponents, List.nodup_reverse]
      exact List.nodup_range.filter _
    · apply (show MOpcode.all.Nodup by decide).imp
      intro op op' ne
      simp [key, List.disjoint_left, Ne.symm ne]
  let cmp := fun a b : SharedTile => decide (b.logSize ≤ a.logSize)
  have perm := List.mergeSort_perm tiles cmp
  obtain ⟨eq, fit⟩ := (place _ 0).mpr (fun t ht => aligned t (perm.mem_iff.mp ht))
  exact ⟨eq.symm ▸ (perm.map key).nodup_iff.mpr nd, fit⟩

/-- There is at most one window at each exponent for a fixed opcode.
`crates/binary-jolt-arith/src/family/dyadic_tiles.rs::DyadicTiledTable::rv64m` -/
private theorem tile_count {l : MLayout} {ts : List SharedTile} {w : ℕ}
    (ha : l.Admitted) (hp : l.placement = .shared w ts) (op : MOpcode) :
    (ts.filter fun t => decide (t.opcode = op)).length ≤ 32 := by
  obtain ⟨_, canon, pack, _⟩ := shared_geometry hp ha
  have bound := ha.2.2
  rw [hp] at bound
  have small : l.logSlots ≤ 31 := bound.2.2.2.2.2.1
  have nd := (tile_keys l.counts).1
  rw [← canon] at nd
  let xs := ts.filter fun t => decide (t.opcode = op)
  have unique : (xs.map SharedTile.logSize).Nodup := by
    apply List.Nodup.map_on _ ((nd.of_map _).filter _)
    intro a ha b hb eq
    obtain ⟨ma, oa⟩ := List.mem_filter.mp ha
    obtain ⟨mb, ob⟩ := List.mem_filter.mp hb
    exact List.inj_on_of_nodup_map nd ma mb
      (Prod.ext ((of_decide_eq_true oa).trans (of_decide_eq_true ob).symm) eq)
  have subset : (xs.map SharedTile.logSize).toFinset ⊆ Finset.range 32 := by
    intro n hn
    obtain ⟨a, ha, rfl⟩ := List.mem_map.mp (List.mem_toFinset.mp hn)
    have fit := pack.bound (List.mem_filter.mp ha).1
    have le := (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp
      ((Nat.le_add_left _ _).trans fit)
    exact Finset.mem_range.mpr (by omega)
  simpa [xs, List.toFinset_card_of_nodup unique] using Finset.card_le_card subset

/-- The shared layout supplies one aligned decoder window for each live tile. The class domain
uses the declared capacity even if no tile of this class is live.
`crates/binary-jolt-verifier/src/bitz/leaves/compile/shared.rs::original` -/
theorem shared (h : p.Admitted) {ts : List SharedTile} {w : ℕ}
    (hp : p.layout.placement = .shared w ts) {block : Block} (hb : block ∈ p.layout.classBlocks)
    (part : DecoderPart) :
    Represented block.logCapacity 64 (p.originalWeight t.claims block.opcode (.decoder part)) := by
  obtain ⟨live, canon, pack, hw, size⟩ := shared_geometry hp h.1
  let op := block.opcode
  have cap : block.logCapacity = Nat.clog 2 (p.layout.capacities op) := by
    obtain ⟨a, _, eq⟩ := List.mem_map.mp hb
    unfold op
    rw [← eq]
  have width := stride_le hw (List.mem_map.mpr ⟨block, live.symm ▸ hb, rfl⟩)
  have large (o : MOpcode) : 2 ^ 5 ≤ o.integerClass.logicalBits := by
    rcases o with o | o <;> cases o <;> decide
  have hw5 := (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp ((large _).trans width)
  let f := fun (a : SharedTile) => window a.localStart a.logSize fun j b =>
    ∑ x ∈ Finset.range (2 ^ w), if readsBit op part x b then
      p.schedule.tableWeight t.point t.leafPoint t.coefficients 0
        (2 ^ w * a.offset + x + 2 ^ w * j) else 0
  apply assemble _ (tile_count h.1 hp op) _ f
  · intro a ha
    obtain ⟨mem, test⟩ := List.mem_filter.mp ha
    have eq := of_decide_eq_true test
    have align := (tile_keys p.layout.counts).2 a (canon ▸ mem)
    have ht := pack.bound mem
    have hm := (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp
      ((Nat.le_add_left _ _).trans ht)
    have fit : a.localStart + 2 ^ a.logSize ≤ 2 ^ block.logCapacity := by
      have last := (tile_mem p.layout.counts op (a.localStart + (2 ^ a.logSize - 1))).mp
        ⟨a, canon ▸ mem, _, by have := Nat.two_pow_pos a.logSize; omega, eq, rfl⟩
      rw [cap]
      have := (h.1.live_le op).trans (Nat.le_pow_clog (by decide : 1 < 2) _)
      omega
    have base : 2 ^ (w + a.logSize) ∣ 2 ^ w * a.offset := by
      rw [pow_add]
      exact Nat.mul_dvd_mul_left _ (pack.aligned a mem)
    exact window_tables t h align fit base hw5 (by omega) (readsBit op part)
  intro i b
  by_cases hb64 : b < 64
  · let g := fun s (_ : MOpcode) => if p.layout.slotRecord s = some (op, i) then
      ∑ x ∈ Finset.range op.integerClass.logicalBits,
        if (LeafSource.decoder part, b) ∈ op.sourceReads x then t.slotWeight s x else 0
      else 0
    have eq : p.originalWeight t.claims op (.decoder part) i b = slotSum p.layout g := by
      rw [original h]
      apply Finset.sum_congr rfl
      intro s _
      unfold g
      cases p.layout.slotRecord s <;> simp
    rw [eq, sum_tiles hp h.1]
    have filter_sum (xs : List SharedTile) :
        ((xs.filter fun a => decide (a.opcode = op)).map fun a => f a i b).sum =
        (xs.map fun a => if a.opcode = op then f a i b else 0).sum := by
      induction xs with
      | nil => rfl
      | cons a xs ih => by_cases he : a.opcode = op <;> simp [he, ih]
    rw [filter_sum]
    apply congrArg List.sum
    apply List.map_congr_left
    intro a ha
    by_cases he : a.opcode = op
    · rw [ite_eq_left he]
      let row := fun j => ∑ x ∈ Finset.range (2 ^ w), if readsBit op part x b then
        p.schedule.tableWeight t.point t.leafPoint t.coefficients 0
          (2 ^ w * a.offset + x + 2 ^ w * j) else 0
      refine Eq.trans ?_ ((select_record a.localStart a.logSize i row).trans ?_)
      · apply Finset.sum_congr rfl
        intro j hj
        simp only [g, slot_tile hp h.1 ha (Finset.mem_range.mp hj), he, Option.some.injEq,
          Prod.mk.injEq, true_and]
        rw [pad_reads t _ _ _ _ _ width]
        congr 1
        apply Finset.sum_congr rfl
        intro x hx
        simp [LeafTranscript.slotWeight, MLayout.bitPosition, hp, Finset.mem_range.mp hx,
          op, Nat.mul_add, Nat.add_left_comm, Nat.add_comm]
      · simp only [f, window, hb64, and_true]; rfl
    · rw [ite_eq_right he]
      apply Finset.sum_eq_zero
      intro j hj
      simp [g, slot_tile hp h.1 ha (Finset.mem_range.mp hj), he]
  · rw [bit_bound t h _ _ _ _ hb64]
    simp [f, window, hb64]

/-- Both physical layouts and both adjacent leaf trees meet the implementation limits.
`crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::MAX_TERMS` -/
theorem weights_fit (h : p.Admitted) (leaves : LeafTranscript p) : leaves.WeightsFit := by
  refine ⟨?_, auxiliary_tensors leaves h⟩
  intro j
  let d := p.shape.decoderPieces[j]
  obtain ⟨hd, block, hb, he⟩ := decoder_owner h (d := d) (List.getElem_mem _)
  have rep : Represented block.logCapacity 64
      (p.originalWeight leaves.claims d.opcode (.decoder d.part)) := by
    rw [← he] at hd ⊢
    cases hp : p.layout.placement with
    | shared w ts => exact shared leaves h hp hb _
    | perClass rs => exact per_class leaves h hp hb hd _
  obtain ⟨terms, len, fit, eq⟩ := rep
  refine ⟨block, hb, he, terms, len, fit, ?_⟩
  exact congrArg (DecoderPiece.mk d.opcode d.part) (funext fun i => funext fun b => eq i b)

end BinaryJoltQed.Piop.Integer.Records.LeafProof
