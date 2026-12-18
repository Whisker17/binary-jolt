import BinaryJoltQed.Exec.Defs.RouterFolds
import BinaryJoltQed.Exec.StateOpenings
import BinaryJoltQed.Exec.Routers

/-!
# The router folds against the spec

`openRouterFold_eq` and `openRouterFolds_eq`: under `Inputs.Represents`, the opening of every router
fold at `scan inp` is `specOpening` of the table of `routerFold r`. The proof takes the definitions
of `Exec/Defs/RouterFolds.lean` against `Protocol/Tables/Lane.lean`: the source and selector tables
are the spec's (`source_eq`, `selectBit_eq`); the pass adds a cycle's weight at each set bit of a
word, or of its complement when the word is `complemented`, and once at the complement entry of a
complemented word (`bitEntries_count`, `complementEntries_count`), and in characteristic 2 a bit
entry plus its complement entry is the bit (`bit_add_complement`); the selector indices are the
spec's (`selected_eq`); the dense table is the spec's fold (`foldTable_getElem`) and the occupied
entries agree with it (`foldEntries_val`); and the sparse bind is the dense multilinear extension
(`sparseMle_ofFn`).

In detail:

- `source_variant`, `source_shift`, `source_memory`, `source_compare`, `source_branch`,
  collected in `source_eq`, and `selectBit_eq`: the spec's source and selector tables are
  `sourceBit` of the scanned reads, the next PC and the fetched row, and `selectBit` of the
  fetched row;
- `bitEntries_count`, `complementEntries_count`, `setEntries_count`: a cycle adds its weight
  once to the bit entry of each set bit of each stored word (the word or its complement) for
  each selected index, and once to the complement entry of each complemented word, and marks
  each set bit of each word once;
- `selected_eq`: the selector indices spelled from the digits are the filter of the selector
  domain by `selectBit`;
- `foldPass_tables`: the pass adds the cycle sum of those weights to each entry
  (`foldl_pair_add`), and `foldPass_unmarked`, `cycle_count`: an entry that no cycle marks is
  zero;
- `bit_add_complement`: in characteristic 2 a bit entry plus its complement entry is the bit;
- `foldTable_getElem`: entry $s + 2^{b_s}h$ of `foldTable` is the spec's
  $\mathrm{Fold}_r[s,h]$ for the `eq` weights of $r_1$;
- `foldEntries_val`: the occupied entries hold the same values as `foldTable`, and every other
  entry of `foldTable` is zero;
- `sparseRound_val`, `sparseMle_ofFn`: one sparse round binds the low variable of the dense
  table, so `sparseMle` is `mleAt` of the dense table;
- `openRouterFold_eq`, `openRouterFolds_eq`: the fold openings are `specOpening` of the table
  of `routerFold r`, for every router.
-/

namespace BinaryJoltQed.Exec

open Protocol Tables Layout
open Protocol.BooleanTable (ofTwo)

/-! ## `eq` sums over split indices -/

section Split

variable {F : Type} [Field F] [CharP F 2] [Inhabited F]

omit [CharP F 2] [Inhabited F] in
/-- `mleAt` as an `eq` sum over the integer indices. -/
theorem mleAt_eqN {n : ℕ} (x : Fin n → F) (p : ℕ → F) (o : ℕ)
    (hp : ∀ i : Fin n, p (o + i.val) = x i) (g : Fin (2 ^ n) → F) (G : ℕ → F)
    (hG : ∀ k : Fin (2 ^ n), g k = G k.val) :
    EvalContext.mleAt x g = ∑ k ∈ Finset.range (2 ^ n), eqN p o n k * G k := by
  rw [EvalContext.mleAt, ← Fin.sum_univ_eq_sum_range (fun k => eqN p o n k * G k)]
  exact Finset.sum_congr rfl fun k _ => by rw [eq_eqN x o p hp k, hG]

omit [CharP F 2] [Inhabited F] in
/-- An `eq` sum over `w + n` bits as a sum over the high `n` bits of sums over the low `w`. -/
theorem sum_eqN_split (p : ℕ → F) (o w n : ℕ) (G : ℕ → F) :
    ∑ k ∈ Finset.range (2 ^ (w + n)), eqN p o (w + n) k * G k =
      ∑ r ∈ Finset.range (2 ^ n), eqN p (o + w) n r *
        ∑ v ∈ Finset.range (2 ^ w), eqN p o w v * G (v + 2 ^ w * r) := by
  rw [pow_add, sum_range_mul]
  refine Finset.sum_congr rfl fun r _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun v hv => ?_
  rw [eqN_split p o w n (Finset.mem_range.mp hv)]
  ring

end Split

/-! ## Source and selector tables -/

section Bits

theorem bitOf_and (a b : UInt64) {v : ℕ} (hv : v < 64) :
    bitOf (a &&& b) v = (bitOf a v && bitOf b v) := by
  rw [bitOf_eq_getLsbD _ _ hv, bitOf_eq_getLsbD _ _ hv, bitOf_eq_getLsbD _ _ hv,
    UInt64.toBitVec_and, BitVec.getLsbD_and]

theorem bitOf_one {v : ℕ} (hv : v < 64) : bitOf 1 v = decide (v = 0) := by
  rw [bitOf_eq_getLsbD _ _ hv]
  simp [BitVec.getLsbD_one]

/-- Bit `v` of `columnMask stop k` is set when $64k+v<\mathrm{stop}$. -/
theorem bitOf_columnMask (stop k : ℕ) {v : ℕ} (hv : v < 64) :
    bitOf (columnMask stop k) v = decide (64 * k + v < stop) := by
  rw [bitOf_eq_getLsbD _ _ hv, columnMask, UInt64.toBitVec_ofNat', BitVec.getLsbD_ofNat,
    Nat.testBit_two_pow_sub_one]
  simp only [hv, decide_true, Bool.true_and, decide_eq_decide]
  omega

end Bits

section Tables

variable {F : Type} [Field F] [CharP F 2] [Inhabited F] {inp : Inputs F} {ctx : EvalContext F}

theorem slice_val (x l w : ℕ) : (Tables.slice x l w).val = x / 2 ^ l % 2 ^ w := rfl

/-- A source index as bit `v` of word `n`. -/
theorem exists_word_bit {N : ℕ} (s : Fin N) : ∃ v n, v < 64 ∧ s.val = v + 64 * n :=
  ⟨s.val % 64, s.val / 64, Nat.mod_lt _ (by norm_num), by omega⟩

theorem slice_low {x v n : ℕ} (hv : v < 64) (hx : x = v + 64 * n) :
    Tables.slice x 0 6 = ⟨v, by omega⟩ :=
  Fin.ext (by rw [slice_val, hx]; simp only [Nat.reducePow, Nat.div_one]; omega)

theorem slice_high {x v n w : ℕ} (hv : v < 64) (hn : n < 2 ^ w) (hx : x = v + 64 * n) :
    (Tables.slice x 6 w).val = n := by
  rw [slice_val, hx, show (2 : ℕ) ^ 6 = 64 from rfl, Nat.add_mul_div_left _ _ (by norm_num),
    Nat.div_eq_of_lt hv, zero_add, Nat.mod_eq_of_lt hn]

/-- Column `64 k + v` is bit `v` of word `k`. -/
theorem Committed.bit_word (c : Committed) (j : ℕ) {k v : ℕ} (hk : k < 4) (hv : v < 64) :
    c.bit j (64 * k + v) = bitOf (c.word j k) v := by
  rw [Committed.bit, ite_eq_left (by omega)]
  congr 2 <;> omega

omit [Inhabited F] in
/-- The source table of Shift. -/
theorem source_shift (h : inp.Represents ctx) (s : Fin (2 ^ 6)) (j : Fin (2 ^ ctx.logT))
    (stop : ℕ) (np : UInt64) :
    Tables.source ctx.widths (inp.committed.toBits ctx.logT) ctx.pub .shift s j =
      (ofBool (sourceBit stop inp.committed j (step inp (stateBefore inp j) j).1 np
        (fetchRow inp j) .shift s) : F) := by
  have hs : s.val < 64 := s.isLt
  have hn : s.val / 64 = 0 := by omega
  simp only [Tables.source, sourceBit, sourceWords, scan_rs2 h, hn]
  simp [Nat.mod_eq_of_lt hs]

omit [Inhabited F] in
/-- The source table of Memory. -/
theorem source_memory (h : inp.Represents ctx) (s : Fin (2 ^ 7)) (j : Fin (2 ^ ctx.logT))
    (stop : ℕ) (np : UInt64) :
    Tables.source ctx.widths (inp.committed.toBits ctx.logT) ctx.pub .memory s j =
      (ofBool (sourceBit stop inp.committed j (step inp (stateBefore inp j) j).1 np
        (fetchRow inp j) .memory s) : F) := by
  obtain ⟨v, n, hv, hsv⟩ := exists_word_bit s
  have hn : n < 2 := by have := s.isLt; omega
  have hd : s.val / 64 = n := by omega
  have hm : s.val % 64 = v := by omega
  simp only [Tables.source, sourceBit, sourceWords, slice_low hv hsv,
    slice_high (w := 1) hv hn hsv, hd, hm, scan_ramRead h, scan_rdPre h]
  interval_cases n <;> simp [ofBool, CharTwo.add_self_eq_zero]

omit [Inhabited F] in
/-- The source table of Branch. -/
theorem source_branch (h : inp.Represents ctx) (s : Fin (2 ^ 7)) (j : Fin (2 ^ ctx.logT))
    (stop : ℕ) (rd : Reads) (np : UInt64) :
    Tables.source ctx.widths (inp.committed.toBits ctx.logT) ctx.pub .branch s j =
      (ofBool (sourceBit stop inp.committed j rd np (fetchRow inp j) .branch s) : F) := by
  obtain ⟨v, n, hv, hsv⟩ := exists_word_bit s
  have hn : n < 2 := by have := s.isLt; omega
  have hd : s.val / 64 = n := by omega
  have hm : s.val % 64 = v := by omega
  simp only [Tables.source, sourceBit, sourceWords, slice_low hv hsv,
    slice_high (w := 1) hv hn hsv, hd, hm, fetchRow_ft h, fetchRow_pcImm h]
  interval_cases n <;> simp [ofBool, CharTwo.add_self_eq_zero]

omit [Inhabited F] in
/-- The source table of Compare. -/
theorem source_compare (h : inp.Represents ctx) (s : Fin (2 ^ 8)) (j : Fin (2 ^ ctx.logT))
    (stop : ℕ) (np : UInt64) :
    Tables.source ctx.widths (inp.committed.toBits ctx.logT) ctx.pub .compare s j =
      (ofBool (sourceBit stop inp.committed j (step inp (stateBefore inp j) j).1 np
        (fetchRow inp j) .compare s) : F) := by
  obtain ⟨v, n, hv, hsv⟩ := exists_word_bit s
  have hn : n < 4 := by have := s.isLt; omega
  have hd : s.val / 64 = n := by omega
  have hm : s.val % 64 = v := by omega
  simp only [Tables.source, sourceBit, sourceWords, slice_low hv hsv,
    slice_high (w := 2) hv hn hsv, hd, hm, Fin.sum_univ_three, compareWord]
  interval_cases n <;> simp [ofBool, bitOf_one hv, scan_rs1 h, scan_rs2 h, fetchRow_imm h]

omit [Inhabited F] in
/-- `VariantBits` at source index $v+64n$: bit `v` of committed word $n-8$ for $8\le n<12$,
below `Widths.variantEnd`, and zero otherwise. -/
theorem variantBits_word (h : inp.Represents ctx) (s : Fin (2 ^ 10)) (j : Fin (2 ^ ctx.logT))
    {v n : ℕ} (hv : v < 64) (hsv : s.val = v + 64 * n) :
    Tables.variantBits ctx.widths (inp.committed.toBits ctx.logT) s j =
      (ofBool (decide (8 ≤ n ∧ n < 12) && bitOf (inp.committed.word j (n - 8)) v &&
        decide (64 * (n - 8) + v < inp.widths.variantEnd)) : F) := by
  rw [Tables.variantBits, ← h.widths, ← Widths.variantEnd_eq]
  by_cases hn : 8 ≤ n ∧ n < 12
  · have hz : s.val - 512 = 64 * (n - 8) + v := by omega
    have h512 : 512 ≤ s.val := by omega
    rw [hz]
    by_cases hs : 64 * (n - 8) + v < inp.widths.variantEnd
    · rw [ite_eq_left ⟨h512, hs⟩, Committed.column_toBits,
        Committed.bit_word _ _ (by omega) hv]
      simp [hn, hs]
    · rw [ite_eq_right (fun hc => hs hc.2)]
      simp [ofBool, hs]
  · have hr : (decide (8 ≤ n ∧ n < 12) && bitOf (inp.committed.word j (n - 8)) v &&
        decide (64 * (n - 8) + v < inp.widths.variantEnd)) = false := by simp [hn]
    rw [hr]
    split_ifs with hc
    · rw [Committed.column_toBits, Committed.bit, ite_eq_right (by omega)]
    · rfl

omit [Inhabited F] in
/-- The source table of Variant. -/
theorem source_variant (h : inp.Represents ctx) (s : Fin (2 ^ 10)) (j : Fin (2 ^ ctx.logT)) :
    Tables.source ctx.widths (inp.committed.toBits ctx.logT) ctx.pub .variant s j =
      (ofBool (sourceBit inp.widths.variantEnd inp.committed j (step inp (stateBefore inp j) j).1
        (nextPcs inp)[j.val]! (fetchRow inp j) .variant s) : F) := by
  obtain ⟨v, n, hv, hsv⟩ := exists_word_bit s
  have hn : n < 16 := by have := s.isLt; omega
  have hd : s.val / 64 = n := by omega
  have hm : s.val % 64 = v := by omega
  have select (word : Fin 8 → F) :
      (∑ i : Fin 8, (if n = i.val then 1 else 0) * word i) =
        if hit : n < 8 then word ⟨n, hit⟩ else 0 := by
    split
    · rename_i hit
      rw [Finset.sum_eq_single (⟨n, hit⟩ : Fin 8)]
      · rw [ite_eq_left rfl, one_mul]
      · intro i _ other
        rw [ite_eq_right (fun same => other (Fin.ext same.symm)), zero_mul]
      · exact fun absent => (absent (Finset.mem_univ _)).elim
    · rename_i miss
      exact Finset.sum_eq_zero fun i _ => by rw [ite_eq_right (by omega), zero_mul]
  have unit : s.val = 768 ↔ n = 12 ∧ v = 0 := by omega
  simp only [Tables.source, sourceBit, sourceWords, slice_low hv hsv,
    slice_high (w := 4) hv hn hsv, hd, hm, variantBits_word h s j hv hsv, select, unit]
  by_cases hit : n < 8
  · interval_cases n <;>
      simp [variantWord, ofBool, scan_rs1 h, scan_rs2 h, scan_rdPre h, fetchRow_imm h,
        fetchRow_ft h, fetchRow_pcImm h, fetchRow_pc h, nextPcs_spec h]
  · rw [dite_eq_right hit]
    interval_cases n <;>
      simp [ofBool, bitOf_one hv, bitOf_zero v hv, bitOf_and _ _ hv, bitOf_columnMask _ _ hv]


omit [CharP F 2] [Inhabited F] in
theorem ofBool_mul (a b : Bool) : (ofBool a * ofBool b : F) = ofBool (a && b) := by
  cases a <;> cases b <;> simp [ofBool]

omit [Inhabited F] in
/-- The restored entry of a position digit is `posBit`. -/
theorem posTable_toBits (c : Committed) {n : ℕ} (d : Fin 2) (v : Fin (2 ^ 3)) (j : Fin (2 ^ n)) :
    Tables.posTable (c.toBits n) d v j = (ofBool (posBit c j d.val v.val) : F) :=
  restoredEntry_toBits c j (Layout.posChunkStart d) 3 v.val

omit [Inhabited F] in
/-- The selector table of router `r` is `selectBit` of the fetched row. -/
theorem selectBit_eq (h : inp.Represents ctx) (r : Router) (k : Fin (2 ^ r.toLane.selectBits))
    (j : Fin (2 ^ ctx.logT)) :
    Tables.select ctx.widths (inp.committed.toBits ctx.logT) ctx.pub r.toLane k j =
      (ofBool (selectBit inp.committed j (fetchRow inp j) r k) : F) := by
  cases r with
  | variant => exact fetchRow_variant h k j
  | shift =>
    have hk : k.val / 64 % 8 = k.val / 64 :=
      Nat.mod_eq_of_lt (by have : k.val < 512 := k.isLt; omega)
    simp only [Router.toLane, Tables.select, selectBit, posTable_toBits, fetchRow_shiftKind h,
      ofBool_mul, slice_val]
    simp [hk]
  | memory =>
    have hk : k.val / 8 % 16 = k.val / 8 :=
      Nat.mod_eq_of_lt (by have : k.val < 128 := k.isLt; omega)
    simp only [Router.toLane, Tables.select, selectBit, posTable_toBits, fetchRow_accessKind h,
      ofBool_mul, slice_val]
    simp [hk]
  | compare =>
    have hk : k.val / 64 % 8 = k.val / 64 :=
      Nat.mod_eq_of_lt (by have : k.val < 512 := k.isLt; omega)
    simp only [Router.toLane, Tables.select, selectBit, posTable_toBits, fetchRow_keyKind h,
      ofBool_mul, slice_val]
    simp [hk]
  | branch =>
    simp only [Router.toLane, Tables.select, selectBit, fetchRow_branch h, Tables.sbTable,
      Committed.column_toBits, Layout.shouldBranchColumn, ofBool_mul]

omit [Inhabited F] in
/-- The source table of every router is `sourceBit` of the scanned reads, the next PCs and the
fetched row. -/
theorem source_eq (h : inp.Represents ctx) (r : Router) (s : Fin (2 ^ r.toLane.sourceBits))
    (j : Fin (2 ^ ctx.logT)) :
    Tables.source ctx.widths (inp.committed.toBits ctx.logT) ctx.pub r.toLane s j =
      (ofBool (sourceBit inp.widths.variantEnd inp.committed j (scan inp).1[j.val]!
        (nextPcs inp)[j.val]! (fetchRow inp j) r s.val) : F) := by
  have hj : j.val < 2 ^ inp.logT := by rw [h.logT]; exact j.isLt
  rw [(scan_prefix inp).2.2 j hj]
  cases r with
  | variant => exact source_variant h s j
  | shift => exact source_shift h s j _ _
  | memory => exact source_memory h s j _ _
  | compare => exact source_compare h s j _ _
  | branch => exact source_branch h s j _ _ _

end Tables

/-! ## The entries a cycle adds its weight to -/

section Entries

variable {R : Type} [CommRing R]

/-- The sum of `F` over a filtered range, when `F` vanishes on the range away from `c`. -/
theorem sum_filter_range_single (q : ℕ → Bool) (F : ℕ → R) (c : ℕ) :
    ∀ N, (∀ x < N, x ≠ c → F x = 0) →
      (((List.range N).filter q).map F).sum = if c < N ∧ q c = true then F c else 0
  | 0, _ => by simp
  | N + 1, hF => by
    have hN : (([N].filter q).map F).sum = if q N = true then F N else 0 := by
      by_cases hq : q N = true <;> simp [List.filter, hq]
    rw [List.range_succ, List.filter_append, List.map_append, List.sum_append,
      sum_filter_range_single q F c N (fun x hx => hF x (by omega)), hN]
    rcases lt_trichotomy c N with hc | rfl | hc
    · rw [hF N (by omega) (by omega), ite_self, add_zero]
      exact if_congr ⟨fun h => ⟨by omega, h.2⟩, fun h => ⟨hc, h.2⟩⟩ rfl rfl
    · simp
    · rw [hF N (by omega) (by omega), ite_self, add_zero, ite_eq_right_iff.mpr (by omega),
        ite_eq_right_iff.mpr (by omega)]

theorem sum_map_flatMap {β : Type} (g : ℕ → R) (f : β → List ℕ) :
    ∀ l : List β, ((l.flatMap f).map g).sum = (l.map fun b => ((f b).map g).sum).sum
  | [] => by simp
  | b :: l => by
    rw [List.flatMap_cons, List.map_append, List.sum_append, sum_map_flatMap g f l,
      List.map_cons, List.sum_cons]

theorem sum_map_zero {β : Type} (l : List β) (f : β → R) (hf : ∀ b ∈ l, f b = 0) :
    (l.map f).sum = 0 := by
  rw [List.map_congr_left hf]
  simp

/-- `n + w h` with `n < w` determines `n` and `h`. -/
theorem pair_inj {w n n' h h' : ℕ} (hn : n < w) (hn' : n' < w)
    (he : n + w * h = n' + w * h') : n = n' ∧ h = h' := by
  have hw : 0 < w := by omega
  have h1 := congrArg (· % w) he
  have h2 := congrArg (· / w) he
  simp only [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hn, Nat.mod_eq_of_lt hn'] at h1
  simp only [Nat.add_mul_div_left _ _ hw, Nat.div_eq_of_lt hn, Nat.div_eq_of_lt hn',
    zero_add] at h2
  exact ⟨h1, h2⟩

theorem triple_eq (w n v h : ℕ) : 64 * n + v + 64 * w * h = v + 64 * (n + w * h) := by ring

/-- `64 n + v + 64 w h` with `n < w` and `v < 64` determines `n`, `v` and `h`. -/
theorem triple_inj {w n n' v v' h h' : ℕ} (hn : n < w) (hn' : n' < w) (hv : v < 64)
    (hv' : v' < 64) (he : 64 * n + v + 64 * w * h = 64 * n' + v' + 64 * w * h') :
    n = n' ∧ v = v' ∧ h = h' := by
  rw [triple_eq, triple_eq] at he
  have h1 := congrArg (· % 64) he
  have h2 := congrArg (· / 64) he
  simp only [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hv, Nat.mod_eq_of_lt hv'] at h1
  simp only [Nat.add_mul_div_left _ _ (by norm_num : 0 < 64), Nat.div_eq_of_lt hv,
    Nat.div_eq_of_lt hv', zero_add] at h2
  obtain ⟨hn, hh⟩ := pair_inj hn hn' h2
  exact ⟨hn, h1, hh⟩

/-- The multiplicity of the entry of `(n, v, h)` among `bitEntries`: one when `h` is selected
and bit `v` of word `n` (or of its complement) is set. -/
theorem wordEntries_count (w : ℕ) (y : UInt64 → UInt64) (ws : Array UInt64) (q : ℕ → Bool)
    (H n v h : ℕ) (hn : n < w) (hv : v < 64) :
    ((wordEntries w y ws ((List.range H).filter q)).map
        fun k => if k = 64 * n + v + 64 * w * h then (1 : R) else 0).sum =
      if h < H ∧ q h = true then (if bitOf (y (ws.getD n 0)) v = true then 1 else 0)
      else 0 := by
  simp only [wordEntries]
  rw [sum_map_flatMap]
  refine (sum_filter_range_single q _ h H ?_).trans (if_congr Iff.rfl ?_ rfl)
  · intro h' _ hne
    rw [sum_map_flatMap]
    refine sum_map_zero _ _ fun n' hn' => ?_
    rw [List.map_map]
    refine sum_map_zero _ _ fun v' hv' => ?_
    have hn' : n' < w := List.mem_range.mp hn'
    have hv' : v' < 64 := List.mem_range.mp (List.mem_filter.mp hv').1
    simp only [Function.comp_apply, ite_eq_right_iff]
    intro he
    exact absurd (triple_inj hn' hn hv' hv he).2.2 hne
  · rw [sum_map_flatMap, ← List.filter_true (List.range w),
      sum_filter_range_single _ _ n w ?_, ite_eq_left_of_eq_true _ _ (eq_true (⟨hn, rfl⟩ : n < w ∧ true = true))]
    · rw [List.map_map]
      refine (sum_filter_range_single _ _ v 64 ?_).trans ?_
      · intro v' _ hne
        simp only [Function.comp_apply, ite_eq_right_iff]
        intro he
        exact absurd (triple_inj hn hn (by omega) hv he).2.1 hne
      · simp [hv]
    · intro n' hn' hne
      rw [List.map_map]
      refine sum_map_zero _ _ fun v' hv' => ?_
      have hv' : v' < 64 := List.mem_range.mp (List.mem_filter.mp hv').1
      simp only [Function.comp_apply, ite_eq_right_iff]
      intro he
      exact absurd (triple_inj hn' hn hv' hv he).1 hne

theorem bitEntries_count (w : ℕ) (ws : Array UInt64) (q : ℕ → Bool) (H n v h : ℕ)
    (hn : n < w) (hv : v < 64) :
    ((bitEntries w ws ((List.range H).filter q)).map
        fun k => if k = 64 * n + v + 64 * w * h then (1 : R) else 0).sum =
      if h < H ∧ q h = true then
        (if bitOf (if complemented (ws.getD n 0) then ~~~ws.getD n 0 else ws.getD n 0) v = true
          then 1 else 0)
      else 0 :=
  wordEntries_count w _ ws q H n v h hn hv

theorem setEntries_count (w : ℕ) (ws : Array UInt64) (q : ℕ → Bool) (H n v h : ℕ)
    (hn : n < w) (hv : v < 64) :
    ((setEntries w ws ((List.range H).filter q)).map
        fun k => if k = 64 * n + v + 64 * w * h then (1 : R) else 0).sum =
      if h < H ∧ q h = true then (if bitOf (ws.getD n 0) v = true then 1 else 0) else 0 :=
  wordEntries_count w id ws q H n v h hn hv

/-- The multiplicity of the entry of `(n, h)` among `complementEntries`: one when `h` is
selected and word `n` is `complemented`. -/
theorem complementEntries_count (w : ℕ) (ws : Array UInt64) (q : ℕ → Bool) (H n h : ℕ)
    (hn : n < w) :
    ((complementEntries w ws ((List.range H).filter q)).map
        fun k => if k = n + w * h then (1 : R) else 0).sum =
      if h < H ∧ q h = true then (if complemented (ws.getD n 0) = true then 1 else 0)
      else 0 := by
  simp only [complementEntries]
  rw [sum_map_flatMap]
  refine (sum_filter_range_single q _ h H ?_).trans (if_congr Iff.rfl ?_ rfl)
  · intro h' _ hne
    rw [List.map_map]
    refine sum_map_zero _ _ fun n' hn' => ?_
    have hn' : n' < w := List.mem_range.mp (List.mem_filter.mp hn').1
    simp only [Function.comp_apply, ite_eq_right_iff]
    intro he
    exact absurd (pair_inj hn' hn he).2 hne
  · rw [List.map_map]
    refine (sum_filter_range_single _ _ n w ?_).trans ?_
    · intro n' hn' hne
      simp only [Function.comp_apply, ite_eq_right_iff]
      intro he
      exact absurd (pair_inj hn' hn he).1 hne
    · simp [hn]

/-- The pass of `foldTable`: two arrays, each with its own per-cycle step that adds `wf j n`,
or `wg j n`, at entry `n`. -/
theorem foldl_pair_add [Inhabited R] (f g : ℕ → Array R → Array R) (wf wg : ℕ → ℕ → R)
    (hf : ∀ j a, (f j a).size = a.size ∧ ∀ n < a.size, (f j a)[n]! = a[n]! + wf j n)
    (hg : ∀ j a, (g j a).size = a.size ∧ ∀ n < a.size, (g j a)[n]! = a[n]! + wg j n) :
    ∀ (m : ℕ) (a b : Array R),
      ((List.range m).foldl (fun p j => (f j p.1, g j p.2)) (a, b)).1.size = a.size ∧
      ((List.range m).foldl (fun p j => (f j p.1, g j p.2)) (a, b)).2.size = b.size ∧
      (∀ n < a.size, ((List.range m).foldl (fun p j => (f j p.1, g j p.2)) (a, b)).1[n]! =
        a[n]! + ∑ j ∈ Finset.range m, wf j n) ∧
      (∀ n < b.size, ((List.range m).foldl (fun p j => (f j p.1, g j p.2)) (a, b)).2[n]! =
        b[n]! + ∑ j ∈ Finset.range m, wg j n)
  | 0, a, b => by simp
  | m + 1, a, b => by
    obtain ⟨s1, s2, v1, v2⟩ := foldl_pair_add f g wf wg hf hg m a b
    rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
    obtain ⟨t1, u1⟩ := hf m ((List.range m).foldl (fun p j => (f j p.1, g j p.2)) (a, b)).1
    obtain ⟨t2, u2⟩ := hg m ((List.range m).foldl (fun p j => (f j p.1, g j p.2)) (a, b)).2
    refine ⟨t1.trans s1, t2.trans s2, fun n hn => ?_, fun n hn => ?_⟩
    · rw [u1 n (by rw [s1]; exact hn), v1 n hn, Finset.sum_range_succ, add_assoc]
    · rw [u2 n (by rw [s2]; exact hn), v2 n hn, Finset.sum_range_succ, add_assoc]

/-- A fold over a pair of independent states is the pair of the two folds. -/
theorem foldl_prod {β γ : Type} (f : β → ℕ → β) (g : γ → ℕ → γ) :
    ∀ (l : List ℕ) (a : β) (b : γ),
      l.foldl (fun p j => (f p.1 j, g p.2 j)) (a, b) = (l.foldl f a, l.foldl g b)
  | [], _, _ => rfl
  | j :: l, a, b => foldl_prod f g l (f a j) (g b j)

/-- `markAll` sets exactly the entries it lists. -/
theorem markAll_getElem : ∀ (ks : List ℕ) (m : Array Bool), (markAll ks m).size = m.size ∧
    ∀ k < m.size, (markAll ks m)[k]! = (m[k]! || decide (k ∈ ks))
  | [], m => by simp [markAll]
  | k' :: ks, m => by
    have e : markAll (k' :: ks) m = markAll ks (m.set! k' true) := rfl
    have hsz : (m.set! k' true).size = m.size := by simp
    obtain ⟨hs, hv⟩ := markAll_getElem ks (m.set! k' true)
    refine ⟨by rw [e, hs, hsz], fun k hk => ?_⟩
    rw [e, hv k (by rw [hsz]; exact hk)]
    by_cases ek : k' = k
    · subst ek
      rw [Array.getElem!_set!_self m k' true hk]
      simp
    · rw [Array.getElem!_set!_ne m k' k true ek]
      simp [Ne.symm ek]

/-- An entry left unmarked by a pass of `markAll` over the cycles is in no cycle's list. -/
theorem foldl_markAll (g : ℕ → List ℕ) : ∀ (T : ℕ) (m : Array Bool),
    ((List.range T).foldl (fun m j => markAll (g j) m) m).size = m.size ∧
    ∀ k < m.size, ((List.range T).foldl (fun m j => markAll (g j) m) m)[k]! = false →
      ∀ j < T, k ∉ g j
  | 0, _ => ⟨rfl, fun _ _ _ j hj => absurd hj (Nat.not_lt_zero j)⟩
  | T + 1, m => by
    obtain ⟨s, hv⟩ := foldl_markAll g T m
    rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
    obtain ⟨s2, hv2⟩ := markAll_getElem (g T)
      ((List.range T).foldl (fun m j => markAll (g j) m) m)
    refine ⟨s2.trans s, fun k hk hf j hj => ?_⟩
    rw [hv2 k (by rw [s]; exact hk), Bool.or_eq_false_iff] at hf
    rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | rfl
    · exact hv k hk hf.1 j hj
    · simpa using hf.2

/-- The multiplicity of an entry missing from the list is zero. -/
theorem count_eq_zero (ks : List ℕ) (k : ℕ) (hk : k ∉ ks) :
    (ks.map fun k' => if k' = k then (1 : R) else 0).sum = 0 :=
  sum_map_zero _ _ fun k' hk' => by
    rw [ite_eq_right_iff]
    intro e
    exact absurd (e ▸ hk') hk

/-- Filtering a range of `a b` indices by a condition on the low part `h % a` and the high
part `h / a` enumerates the high parts, then the low parts. -/
theorem filter_range_mul (a : ℕ) (p q : ℕ → Bool) (ha : 0 < a) : ∀ b,
    (List.range (a * b)).filter (fun h => p (h % a) && q (h / a)) =
      ((List.range b).filter q).flatMap fun m => ((List.range a).filter p).map (· + a * m)
  | 0 => by simp
  | b + 1 => by
    rw [Nat.mul_succ, List.range_add, List.filter_append, filter_range_mul a p q ha b,
      List.range_succ, List.filter_append, List.flatMap_append]
    congr 1
    rw [List.filter_map]
    have hc : ∀ x ∈ List.range a,
        ((fun h => p (h % a) && q (h / a)) ∘ (a * b + ·)) x = (p x && q b) := by
      intro x hx
      have hx : x < a := List.mem_range.mp hx
      simp only [Function.comp_apply]
      rw [show (a * b + x) % a = x by rw [Nat.mul_add_mod]; exact Nat.mod_eq_of_lt hx,
        show (a * b + x) / a = b by rw [Nat.mul_add_div ha, Nat.div_eq_of_lt hx, add_zero]]
    rw [List.filter_congr hc]
    by_cases hq : q b = true
    · simp only [hq, Bool.and_true, List.filter_cons_of_pos hq, List.filter_nil,
        List.flatMap_cons, List.flatMap_nil, List.append_nil]
      exact List.map_congr_left fun x _ => add_comm _ _
    · simp [hq]

end Entries

/-- `selected` is the filter of the selector domain by `selectBit`. -/
theorem selected_eq (c : Committed) (j : ℕ) (f : FetchedRow) (r : Router) :
    selected c j f r = (List.range (selectCount r)).filter (selectBit c j f r) := by
  have h88 : (List.range 64).filter (fun x => chunkBit c j 66 3 (x % 8) && chunkBit c j 73 3 (x / 8))
      = ((List.range 8).filter (chunkBit c j 73 3)).flatMap fun m =>
        ((List.range 8).filter (chunkBit c j 66 3)).map (· + 8 * m) :=
    filter_range_mul 8 _ _ (by norm_num) 8
  have hpos : ∀ g : ℕ → Bool, ∀ h : ℕ,
      (chunkBit c j 66 3 (h % 8) && chunkBit c j 73 3 (h / 8 % 8) && g (h / 64)) =
        ((fun x => chunkBit c j 66 3 (x % 8) && chunkBit c j 73 3 (x / 8)) (h % 64) &&
          g (h / 64)) := by
    intro g h
    have e1 : h % 64 % 8 = h % 8 := Nat.mod_mod_of_dvd h (by norm_num)
    have e2 : h % 64 / 8 = h / 8 % 8 := Nat.mod_mul_right_div_self h 8 8
    simp only [e1, e2, Bool.and_assoc]
  cases r with
  | variant => rfl
  | branch =>
    show (if (f.branch && c.bit j 64) = true then [0] else []) =
      (List.range 1).filter fun _ => f.branch && c.bit j 64
    by_cases hb : (f.branch && c.bit j 64) = true <;> simp [hb]
  | memory =>
    show _ = (List.range (8 * 16)).filter fun h =>
      chunkBit c j 66 3 (h % 8) && bitOf f.accessKind (h / 8)
    rw [filter_range_mul 8 _ _ (by norm_num) 16]
    rfl
  | shift =>
    show _ = (List.range (64 * 8)).filter fun h =>
      chunkBit c j 66 3 (h % 8) && chunkBit c j 73 3 (h / 8 % 8) && bitOf f.shiftKind (h / 64)
    rw [List.filter_congr fun h _ => hpos _ h]
    refine Eq.trans ?_ (filter_range_mul 64
      (fun x => chunkBit c j 66 3 (x % 8) && chunkBit c j 73 3 (x / 8)) _ (by norm_num) 8).symm
    rw [h88]
    rfl
  | compare =>
    show _ = (List.range (64 * 8)).filter fun h =>
      chunkBit c j 66 3 (h % 8) && chunkBit c j 73 3 (h / 8 % 8) && bitOf f.keyKind (h / 64)
    rw [List.filter_congr fun h _ => hpos _ h]
    refine Eq.trans ?_ (filter_range_mul 64
      (fun x => chunkBit c j 66 3 (x % 8) && chunkBit c j 73 3 (x / 8)) _ (by norm_num) 8).symm
    rw [h88]
    rfl

/-! ## Sparse tables -/

section Sparse

variable {R : Type} [CommRing R]

/-- The dense value at `k` of a sparse table: the sum of its values at index `k`. -/
def sparseVal (L : List (ℕ × R)) (k : ℕ) : R := (L.map fun p => if p.1 = k then p.2 else 0).sum

theorem sparseVal_cons (p : ℕ × R) (L : List (ℕ × R)) (k : ℕ) :
    sparseVal (p :: L) k = (if p.1 = k then p.2 else 0) + sparseVal L k := by
  simp [sparseVal]

theorem sparseVal_nil (k : ℕ) : sparseVal ([] : List (ℕ × R)) k = 0 := by simp [sparseVal]

/-- One entry's share of a bind. -/
theorem half_eq (c x : R) (i k : ℕ) :
    (if i / 2 = k then (if i % 2 = 0 then x + c * x else c * x) else 0) =
      (if i = 2 * k then x else 0) +
        c * ((if i = 2 * k then x else 0) + (if i = 2 * k + 1 then x else 0)) := by
  split_ifs <;> first | omega | ring

/-- A pair's share of a bind. -/
theorem pair_eq (c x y : R) (i k : ℕ) (hi : i % 2 = 0) :
    (if i / 2 = k then x + c * (x + y) else 0) =
      ((if i = 2 * k then x else 0) +
        c * ((if i = 2 * k then x else 0) + (if i = 2 * k + 1 then x else 0))) +
      ((if i + 1 = 2 * k then y else 0) +
        c * ((if i + 1 = 2 * k then y else 0) + (if i + 1 = 2 * k + 1 then y else 0))) := by
  split_ifs <;> first | omega | ring

/-- `sparseRound` binds the low variable of the dense table. -/
theorem sparseRound_val (c : R) (L : List (ℕ × R)) (k : ℕ) :
    sparseVal (sparseRound c L) k =
      sparseVal L (2 * k) + c * (sparseVal L (2 * k) + sparseVal L (2 * k + 1)) := by
  fun_induction sparseRound c L with
  | case1 => simp [sparseVal_nil]
  | case2 i x =>
    simp only [sparseVal_cons, sparseVal_nil, add_zero]
    exact half_eq c x i k
  | case3 i x j y rest hc ih =>
    obtain ⟨hi, rfl⟩ := hc
    simp only [sparseVal_cons, ih]
    linear_combination pair_eq c x y i k hi
  | case4 i x j y rest hc ih =>
    simp only [sparseVal_cons, ih]
    linear_combination half_eq c x i k

theorem sparseAt0_eq (L : List (ℕ × R)) : sparseAt0 L = sparseVal L 0 := by
  induction L with
  | nil => simp [sparseAt0, sparseVal]
  | cons p L ih =>
    rw [sparseVal_cons, ← ih]
    by_cases hp : p.1 = 0 <;> simp [sparseAt0, hp]

/-- The sparse evaluation is the multilinear extension of the dense table. -/
theorem sparseMle_ofFn [CharP R 2] : ∀ {n : ℕ} (x : Fin n → R) (L : List (ℕ × R)),
    sparseMle (List.ofFn x) L = EvalContext.mleAt x fun k => sparseVal L k.val
  | 0, x, L => by
    simp [sparseMle, sparseAt0_eq, EvalContext.mleAt, eq]
  | n + 1, x, L => by
    rw [List.ofFn_succ]
    conv_rhs => rw [← Fin.cons_self_tail x]
    rw [mleAt_cons]
    show sparseMle (List.ofFn fun i => x i.succ) (sparseRound (x 0) L) = _
    rw [sparseMle_ofFn]
    exact congrArg _ (funext fun j => sparseRound_val (x 0) L j.val)

end Sparse

/-! ## The fold table and its opening -/

section Opening

variable {F : Type} [Field F] [CharP F 2] [Inhabited F] {inp : Inputs F} {ctx : EvalContext F}

theorem sourceSlots_length (r : Router) : (sourceSlots r).length = r.toLane.sourceBits := by
  cases r <;> rfl

theorem selectSlots_length (r : Router) : (selectSlots r).length = r.toLane.selectBits := by
  cases r <;> rfl

theorem wordCount_spec (r : Router) : 64 * wordCount r = 2 ^ r.toLane.sourceBits := by
  cases r <;> rfl

theorem selectCount_spec (r : Router) : selectCount r = 2 ^ r.toLane.selectBits := by
  cases r <;> rfl

theorem bitOf_not (x : UInt64) {v : ℕ} (hv : v < 64) : bitOf (~~~x) v = !bitOf x v := by
  rw [bitOf_eq_getLsbD _ _ hv, bitOf_eq_getLsbD _ _ hv, UInt64.toBitVec_not,
    BitVec.getLsbD_not]
  simp [hv]

omit [Inhabited F] in
/-- The bit entry and the complement entry of a word add up to its bit, in characteristic 2. -/
theorem bit_add_complement (x : UInt64) {v : ℕ} (hv : v < 64) :
    ((if bitOf (if complemented x then ~~~x else x) v = true then 1 else 0) +
        (if complemented x = true then 1 else 0) : F) = ofBool (bitOf x v) := by
  by_cases hc : complemented x = true
  · simp only [hc, ↓reduceIte, bitOf_not x hv]
    cases bitOf x v <;> simp [ofBool, CharTwo.add_self_eq_zero]
  · simp only [hc, Bool.false_eq_true, ↓reduceIte, add_zero, ofBool]

omit [Field F] [CharP F 2] [Inhabited F] in
theorem nextPcOf_eq (j : ℕ) (hj : j < 2 ^ inp.logT) :
    nextPcOf (fetchRows inp) (2 ^ inp.logT) inp.pub.final j = (nextPcs inp)[j]! := by
  rw [getElem!_pos _ _ (by simp [nextPcs, hj])]
  simp only [nextPcOf, nextPcs, Array.getElem_ofFn]

omit [Field F] [CharP F 2] [Inhabited F] in
/-- The source words of a cycle are `sourceWords` of the scanned reads, the next PC and the
fetched row. -/
theorem cycleWords_eq (r : Router) (j : ℕ) (hj : j < 2 ^ inp.logT) :
    cycleWords inp (scan inp) (fetchRows inp) r j =
      sourceWords inp.widths.variantEnd inp.committed j (scan inp).1[j]! (nextPcs inp)[j]!
        (fetchRow inp j) r := by
  unfold cycleWords
  rw [fetchRows_getElem hj]
  cases r with
  | variant => exact congrArg (fun np => sourceWords _ _ _ _ np _ _) (nextPcOf_eq j hj)
  | _ => rfl

/-- The bit entries of cycle `j` in the pass of router `r`. -/
def cycleBits (inp : Inputs F) (sc : Array Reads × State) (rows : Array FetchedRow) (r : Router)
    (j : ℕ) : List ℕ :=
  bitEntries (wordCount r) (cycleWords inp sc rows r j) (selected inp.committed j rows[j]! r)

/-- The complement entries of cycle `j` in the pass of router `r`. -/
def cycleComps (inp : Inputs F) (sc : Array Reads × State) (rows : Array FetchedRow) (r : Router)
    (j : ℕ) : List ℕ :=
  complementEntries (wordCount r) (cycleWords inp sc rows r j)
    (selected inp.committed j rows[j]! r)

/-- The set-bit entries of cycle `j` in the pass of router `r`. -/
def cycleSets (inp : Inputs F) (sc : Array Reads × State) (rows : Array FetchedRow) (r : Router)
    (j : ℕ) : List ℕ :=
  setEntries (wordCount r) (cycleWords inp sc rows r j) (selected inp.committed j rows[j]! r)

omit [CharP F 2] in
/-- `foldPass` as three folds over the cycles: the two tables together, and each set of marks. -/
theorem foldPass_eq (sc : Array Reads × State) (E : Array F) (rows : Array FetchedRow)
    (r : Router) :
    foldPass inp sc E rows r =
      ((List.range (2 ^ inp.logT)).foldl (fun AC j =>
          (addAll E[j]! (cycleBits inp sc rows r j) AC.1,
            addAll E[j]! (cycleComps inp sc rows r j) AC.2))
          (Array.replicate (64 * wordCount r * selectCount r) 0,
            Array.replicate (wordCount r * selectCount r) 0),
        ((List.range (2 ^ inp.logT)).foldl (fun m j => markAll (cycleSets inp sc rows r j) m)
            (Array.replicate (64 * wordCount r * selectCount r) false),
          (List.range (2 ^ inp.logT)).foldl (fun m j => markAll (cycleComps inp sc rows r j) m)
            (Array.replicate (wordCount r * selectCount r) false))) :=
  (foldl_prod (fun AC j => (addAll E[j]! (cycleBits inp sc rows r j) AC.1,
      addAll E[j]! (cycleComps inp sc rows r j) AC.2))
    (fun M j => (markAll (cycleSets inp sc rows r j) M.1,
      markAll (cycleComps inp sc rows r j) M.2)) _ _ _).trans
    (congrArg _ (foldl_prod (fun m j => markAll (cycleSets inp sc rows r j) m)
      (fun m j => markAll (cycleComps inp sc rows r j) m) _ _ _))

omit [CharP F 2] in
/-- Entry `n` of each table of the pass is the cycle sum of the weights times the multiplicity
of `n` among that cycle's entries. -/
theorem foldPass_tables (sc : Array Reads × State) (E : Array F) (rows : Array FetchedRow)
    (r : Router) :
    (∀ n < 64 * wordCount r * selectCount r, (foldPass inp sc E rows r).1.1[n]! =
      ∑ j ∈ Finset.range (2 ^ inp.logT), E[j]! *
        ((cycleBits inp sc rows r j).map fun k => if k = n then (1 : F) else 0).sum) ∧
    (∀ n < wordCount r * selectCount r, (foldPass inp sc E rows r).1.2[n]! =
      ∑ j ∈ Finset.range (2 ^ inp.logT), E[j]! *
        ((cycleComps inp sc rows r j).map fun k => if k = n then (1 : F) else 0).sum) := by
  obtain ⟨-, -, v1, v2⟩ := foldl_pair_add (R := F)
    (fun j A => addAll E[j]! (cycleBits inp sc rows r j) A)
    (fun j C => addAll E[j]! (cycleComps inp sc rows r j) C)
    _ _ (fun j a => foldl_modify _ _ a) (fun j a => foldl_modify _ _ a) (2 ^ inp.logT)
    (Array.replicate (64 * wordCount r * selectCount r) 0)
    (Array.replicate (wordCount r * selectCount r) 0)
  rw [foldPass_eq]
  refine ⟨fun n hn => ?_, fun n hn => ?_⟩
  · erw [v1 n (by simpa using hn)]
    rw [getElem!_pos _ _ (by simpa using hn), Array.getElem_replicate, zero_add]
  · erw [v2 n (by simpa using hn)]
    rw [getElem!_pos _ _ (by simpa using hn), Array.getElem_replicate, zero_add]

omit [CharP F 2] in
/-- An unmarked complement entry of the pass is zero. -/
theorem foldPass_unmarked (sc : Array Reads × State) (E : Array F) (rows : Array FetchedRow)
    (r : Router) (n : ℕ) (hn : n < wordCount r * selectCount r)
    (hm : (foldPass inp sc E rows r).2.2[n]! = false) : (foldPass inp sc E rows r).1.2[n]! = 0 := by
  obtain ⟨-, m2⟩ := foldl_markAll (cycleComps inp sc rows r) (2 ^ inp.logT)
    (Array.replicate (wordCount r * selectCount r) false)
  rw [foldPass_eq] at hm
  have hz := m2 n (by simpa using hn) hm
  rw [(foldPass_tables (inp := inp) sc E rows r).2 n hn]
  exact Finset.sum_eq_zero fun j hj => by
    rw [count_eq_zero _ n (hz j (Finset.mem_range.mp hj)), mul_zero]

omit [Inhabited F] in
/-- A cycle's multiplicity of an entry among its bit entries plus that of the entry's word among
its complement entries is its multiplicity among the set-bit entries, in characteristic 2. -/
theorem cycle_count (sc : Array Reads × State) (rows : Array FetchedRow) (r : Router) (j k : ℕ)
    (hk : k < 64 * wordCount r * selectCount r) :
    ((cycleBits inp sc rows r j).map fun k' => if k' = k then (1 : F) else 0).sum +
        ((cycleComps inp sc rows r j).map fun k' => if k' = k / 64 then (1 : F) else 0).sum =
      ((cycleSets inp sc rows r j).map fun k' => if k' = k then (1 : F) else 0).sum := by
  have hw : 0 < wordCount r := Nat.pos_of_ne_zero fun h0 => by simp [h0] at hk
  obtain ⟨n, v, h, hn, hv, rfl⟩ : ∃ n v h, n < wordCount r ∧ v < 64 ∧
      k = 64 * n + v + 64 * wordCount r * h :=
    ⟨k / 64 % wordCount r, k % 64, k / 64 / wordCount r, Nat.mod_lt _ hw, Nat.mod_lt _ (by norm_num),
      by
        have e1 := Nat.div_add_mod k 64
        have e2 := Nat.div_add_mod (k / 64) (wordCount r)
        rw [mul_assoc]
        nth_rewrite 1 [← e1, ← e2]
        ring⟩
  have hd : (64 * n + v + 64 * wordCount r * h) / 64 = n + wordCount r * h := by
    rw [mul_assoc]; omega
  simp only [cycleBits, cycleComps, cycleSets]
  rw [selected_eq, hd, bitEntries_count _ _ _ _ _ _ _ hn hv, complementEntries_count _ _ _ _ _ _ hn,
    setEntries_count _ _ _ _ _ _ _ hn hv]
  by_cases hs : h < selectCount r ∧ selectBit inp.committed j rows[j]! r h = true
  · simp only [hs, and_self, ↓reduceIte]
    rw [bit_add_complement _ hv, ofBool]
  · simp only [hs, ↓reduceIte, add_zero]

/-- The occupied entries give the fold table: their dense value at `k` is entry `k`. -/
theorem foldEntries_val (sc : Array Reads × State) (E : Array F) (rows : Array FetchedRow)
    (r : Router) (k : ℕ) (hk : k < 64 * wordCount r * selectCount r) :
    sparseVal (foldEntries inp sc E rows r) k = (foldTable inp sc E rows r)[k]! := by
  have hk2 : k / 64 < wordCount r * selectCount r :=
    (Nat.div_lt_iff_lt_mul (by norm_num)).mpr (by linarith)
  unfold foldEntries foldTable sparseVal
  dsimp only
  rw [getElem!_pos _ _ (by simpa using hk), Array.getElem_ofFn, List.map_map]
  rw [sum_filter_range_single _
    ((fun p : ℕ × F => if p.1 = k then p.2 else 0) ∘ fun k' =>
      (k', if (foldPass inp sc E rows r).2.2[k' / 64]! = true then
        (foldPass inp sc E rows r).1.1[k']! + (foldPass inp sc E rows r).1.2[k' / 64]!
      else (foldPass inp sc E rows r).1.1[k']!)) k _
    (fun x _ hx => by simp only [Function.comp_apply, hx, ↓reduceIte])]
  simp only [Function.comp_apply, hk, true_and, ↓reduceIte]
  by_cases ha : (foldPass inp sc E rows r).2.1[k]! = true
  · simp only [ha, ↓reduceIte]
    by_cases hc : (foldPass inp sc E rows r).2.2[k / 64]! = true
    · simp only [hc, ↓reduceIte]
    · simp only [hc, Bool.false_eq_true, ↓reduceIte]
      rw [foldPass_unmarked sc E rows r _ hk2 (Bool.eq_false_iff.mpr hc), add_zero]
  · simp only [ha, Bool.false_eq_true, ↓reduceIte]
    obtain ⟨-, m1⟩ := foldl_markAll (cycleSets inp sc rows r) (2 ^ inp.logT)
      (Array.replicate (64 * wordCount r * selectCount r) false)
    have hm := Bool.eq_false_iff.mpr ha
    rw [foldPass_eq] at hm
    have hz := m1 k (by simpa using hk) hm
    obtain ⟨t1, t2⟩ := foldPass_tables (inp := inp) sc E rows r
    rw [t1 k hk, t2 _ hk2, ← Finset.sum_add_distrib]
    exact (Finset.sum_eq_zero fun j hj => by
      rw [← mul_add, cycle_count sc rows r j k hk,
        count_eq_zero _ k (hz j (Finset.mem_range.mp hj)), mul_zero]).symm

/-- Entry $s+2^{b_s}h$ of the fold table at the `eq` table of $r_1$ is the spec's
$\mathrm{Fold}_r[s,h]$. -/
theorem foldTable_getElem (h : inp.Represents ctx) (r : Router)
    (v : Fin (2 ^ r.toLane.sourceBits)) (k : Fin (2 ^ r.toLane.selectBits)) :
    (foldTable inp (scan inp) (eqTable inp.points.r₁) (fetchRows inp) r)[v.val +
        2 ^ r.toLane.sourceBits * k.val]! =
      Tables.routerFold ctx.widths (inp.committed.toBits ctx.logT) ctx.pub
        (fun j => eq ctx.r₁ (bits j)) r.toLane v k := by
  have hw := wordCount_spec r
  have hH := selectCount_spec r
  have hv : v.val < 64 * wordCount r := lt_of_lt_of_eq v.isLt hw.symm
  have hk : k.val < selectCount r := lt_of_lt_of_eq k.isLt hH.symm
  obtain ⟨n0, v0, hv0, hn0, hvv⟩ : ∃ n0 v0, v0 < 64 ∧ n0 < wordCount r ∧
      v.val = 64 * n0 + v0 :=
    ⟨v.val / 64, v.val % 64, Nat.mod_lt _ (by norm_num),
      (Nat.div_lt_iff_lt_mul (by norm_num)).mpr (by linarith), by omega⟩
  have ht : v.val + 2 ^ r.toLane.sourceBits * k.val =
      64 * n0 + v0 + 64 * wordCount r * k.val := by rw [hvv, ← hw]
  have hlt : 64 * n0 + v0 + 64 * wordCount r * k.val < 64 * wordCount r * selectCount r := by
    rw [triple_eq]
    have : n0 + wordCount r * k.val < wordCount r * selectCount r := by
      calc n0 + wordCount r * k.val < wordCount r + wordCount r * k.val := by omega
        _ = wordCount r * (k.val + 1) := by ring
        _ ≤ wordCount r * selectCount r := Nat.mul_le_mul_left _ hk
    calc v0 + 64 * (n0 + wordCount r * k.val) < 64 + 64 * (n0 + wordCount r * k.val) := by omega
      _ = 64 * (n0 + wordCount r * k.val + 1) := by ring
      _ ≤ 64 * (wordCount r * selectCount r) := Nat.mul_le_mul_left _ this
      _ = 64 * wordCount r * selectCount r := by ring
  have hdiv : (64 * n0 + v0 + 64 * wordCount r * k.val) / 64 = n0 + wordCount r * k.val := by
    rw [triple_eq, Nat.add_mul_div_left _ _ (by norm_num), Nat.div_eq_of_lt hv0, zero_add]
  have hlt2 : n0 + wordCount r * k.val < wordCount r * selectCount r := by
    rw [← hdiv]
    exact (Nat.div_lt_iff_lt_mul (by norm_num)).mpr (by linarith)
  rw [ht]
  unfold foldTable
  dsimp only
  rw [getElem!_pos _ _ (by simpa using hlt), Array.getElem_ofFn, hdiv]
  obtain ⟨t1, t2⟩ := foldPass_tables (inp := inp) (scan inp) (eqTable inp.points.r₁)
    (fetchRows inp) r
  rw [t1 _ hlt, t2 _ hlt2]
  simp only [← Finset.sum_add_distrib, ← mul_add]
  delta Tables.routerFold
  rw [h.logT, ← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun j _ => ?_
  have hj : j.val < 2 ^ inp.logT := by rw [h.logT]; exact j.isLt
  simp only [cycleBits, cycleComps]
  rw [selected_eq, cycleWords_eq r j hj, bitEntries_count _ _ _ _ _ _ _ hn0 hv0,
    complementEntries_count _ _ _ _ _ _ hn0, h.r₁, eqTable_getElem h.logT_fits, source_eq h r v j,
    selectBit_eq h r k j, fetchRows_getElem hj, hvv]
  congr 1
  by_cases hs : selectBit inp.committed j (fetchRow inp j) r k = true
  · simp only [hk, hs, and_self, ↓reduceIte]
    rw [bit_add_complement _ hv0, sourceBit, ofBool_mul, Bool.and_true,
      show (64 * n0 + v0) / 64 = n0 by omega, show (64 * n0 + v0) % 64 = v0 by omega]
  · simp [hs, ofBool]

theorem tableSize_eq (r : Router) :
    64 * wordCount r * selectCount r = 2 ^ (r.toLane.sourceBits + r.toLane.selectBits) := by
  rw [pow_add, ← wordCount_spec, ← selectCount_spec]

/-- The fold opening is the spec opening of the table of `routerFold r`, for every router. -/
theorem openRouterFold_eq (h : inp.Represents ctx) (r : Router) (u : Array F) :
    openRouterFold inp (scan inp) r u =
      specOpening (VirtualPolynomial.table ctx (inp.committed.toBits ctx.logT) (.routerFold r))
        u := by
  unfold openRouterFold
  simp only [VirtualPolynomial.table, sourceSlots_length, selectSlots_length]
  by_cases hu : u.size = r.toLane.sourceBits + r.toLane.selectBits
  · rw [ite_eq_left hu, specOpening_ofTwo u hu]
    congr 1
    have hl : u.toList = List.ofFn fun i : Fin (r.toLane.sourceBits + r.toLane.selectBits) =>
        u[i.val]'(by rw [hu]; exact i.isLt) := by
      apply List.ext_getElem <;> simp [hu]
    rw [hl, sparseMle_ofFn, mleAt_eqN _ (fun i => u[i]!) 0
      (fun i => by rw [zero_add]; exact getElem!_pos u _ _)
      _ (fun k => (foldTable inp (scan inp) (eqTable inp.points.r₁) (fetchRows inp) r)[k]!)
      (fun k => foldEntries_val _ _ _ _ k.val (by rw [tableSize_eq]; exact k.isLt)),
      sum_eqN_split, zero_add]
    symm
    calc _ = ∑ q : Fin (2 ^ r.toLane.sourceBits), ∑ k : Fin (2 ^ r.toLane.selectBits),
          eqN (fun i => u[i]!) 0 r.toLane.sourceBits q.val *
            (eqN (fun i => u[i]!) r.toLane.sourceBits r.toLane.selectBits k.val *
              (foldTable inp (scan inp) (eqTable inp.points.r₁) (fetchRows inp)
                r)[q.val + 2 ^ r.toLane.sourceBits * k.val]!) := by
          refine Finset.sum_congr rfl fun q _ => ?_
          rw [eq_eqN _ 0 _ (fun i => by rw [zero_add]; exact getElem!_pos u _ _) q,
            EvalContext.mleAt, Finset.mul_sum]
          refine Finset.sum_congr rfl fun k _ => ?_
          rw [eq_eqN _ _ _ (fun i => getElem!_pos u _ _) k, foldTable_getElem h r q k]
      _ = _ := by
          rw [Finset.sum_comm, Finset.sum_range]
          refine Finset.sum_congr rfl fun k _ => ?_
          rw [Finset.mul_sum, Finset.sum_range]
          exact Finset.sum_congr rfl fun q _ => by ring
  · rw [ite_eq_right hu, specOpening_of_size_ne _ _ hu]

/-- The batched fold openings are the spec openings of the router fold tables. -/
theorem openRouterFolds_eq (h : inp.Represents ctx) (us : List (Router × Array F)) :
    openRouterFolds inp (scan inp) us = us.map fun ru =>
      specOpening (VirtualPolynomial.table ctx (inp.committed.toBits ctx.logT)
        (.routerFold ru.1)) ru.2 := by
  show us.map (fun ru => openRouterFold inp (scan inp) ru.1 ru.2) = _
  exact List.map_congr_left fun ru _ => openRouterFold_eq h ru.1 ru.2

end Opening

end BinaryJoltQed.Exec
