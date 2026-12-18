import BinaryJoltQed.Piop.Integer.Records.Proofs.Bridge

/-!
# Membership and parity on decoded record pointers

At a decoded pointer the virtual sources read the selected row. Summing the live pointers in
characteristic two gives the parity of each cycle's count.
-/

namespace BinaryJoltQed.Piop.Integer.Records

open Interactive
open BF128Ghash (toBitVec_add toBitVec_ofBitVec toBitVec_zero)

open private tileRecords records_perm records_nodup mem_records rank_none rank_record record_rank
  from BinaryJoltQed.Piop.Integer.Records.Proofs.Bridge

/-- A sum of vectors with a zero coefficient at a given bit has zero there too. -/
private theorem sum_zero_bit {α : Type} (s : Finset α) (f : α → SparseField) (i : ℕ)
    (clear : ∀ a ∈ s, (f a).toBitVec.getLsbD i = false) :
    (∑ a ∈ s, f a).toBitVec.getLsbD i = false := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | @insert a s ha ih =>
    rw [Finset.sum_insert ha, toBitVec_add, BitVec.getLsbD_xor,
      clear a (Finset.mem_insert_self ..), ih (fun x hx => clear x (Finset.mem_insert_of_mem hx))]
    rfl

/-- Extracting coefficient i of the packed immediate recovers bit i of the word. -/
private theorem unpack_immediate (word : Rv64i.Word) (code : Fin 13)
    (packed : ∑ bit, Bridge.bitPacking bit * boolField (word.getLsbD bit.val) =
      Bridge.rawField code.val) : word.toNat = code.val := by
  have eq : word = BitVec.ofNat 64 code.val := by
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    let f := fun bit : Fin (2 ^ Bridge.wordBits) =>
      Bridge.bitPacking bit * boolField (word.getLsbD bit.val)
    let b : Fin (2 ^ Bridge.wordBits) := ⟨i, hi⟩
    have small : i < 128 := by omega
    have coeff (bit : Fin (2 ^ Bridge.wordBits)) :
        (f bit).toBitVec.getLsbD i = (decide (bit.val = i) && word.getLsbD bit.val) := by
      cases h : word.getLsbD bit.val <;>
        simp only [f, boolField, h, Bool.false_eq_true, ↓reduceIte, mul_one, mul_zero,
          Bridge.bitPacking, Bridge.rawField, toBitVec_ofBitVec, toBitVec_zero,
          BitVec.getLsbD_ofNat, Nat.testBit_two_pow] <;> simp [small]
    have clear := sum_zero_bit (Finset.univ.erase b) f i (by
      intro bit h
      have ne : bit.val ≠ i := fun he => (Finset.mem_erase.mp h).1 (Fin.ext he)
      simp [coeff, ne])
    change ∑ bit, f bit = _ at packed
    rw [← Finset.add_sum_erase _ f (Finset.mem_univ b)] at packed
    have same := congrArg (fun x : SparseField => x.toBitVec.getLsbD i) packed
    simp only [toBitVec_add, BitVec.getLsbD_xor, coeff, clear, Bridge.rawField,
      toBitVec_ofBitVec] at same
    rw [BitVec.getLsbD_ofNat] at same ⊢
    simpa [b, hi, small] using same
  rw [eq, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]

/-- Each live rank is below the count, so converting to a finite index preserves it. -/
private theorem live_rank (p : RecordPlacement) {op : MOpcode} {i : ℕ} (hi : i < p.counts op) :
    (p.recordRanks op i).1 < (MOpcode.all.map p.counts).sum := by
  rw [← not_le, ← rank_none, rank_record p op i hi]
  simp

/-- The field sum of Boolean indicators casts the length of the filtered list. -/
private theorem indicator_sum {α : Type} (xs : List α) (hit : α → Bool) :
    (xs.map (fun x => boolField (hit x))).sum = ((xs.filter hit).length : SparseField) := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    rw [List.map_cons, List.sum_cons, ih]
    cases h : hit x <;> simp [h, boolField, add_comm]

/-- Counting by local opcode indices agrees with counting on the global rank list. -/
private theorem local_counts (counts : MOpcode → ℕ) (hit : MOpcode → ℕ → Bool) :
    (((canonicalTiles counts).flatMap tileRecords).map
      (fun entry => boolField (hit entry.1 entry.2))).sum =
    ((MOpcode.all.map fun op => ((List.range (counts op)).filter (hit op)).length).sum :
      SparseField) := by
  rw [((records_perm counts).map _).sum_eq]
  induction MOpcode.all with
  | nil => simp
  | cons op ops ih =>
    rw [List.flatMap_cons, List.map_append, List.sum_append, ih, List.map_map]
    simp only [Function.comp_def, indicator_sum, List.map_cons, List.sum_cons, Nat.cast_add]

/-- Reindex the live bridge sum by opcode and local index, dropping unused ranks. -/
private theorem pointer_count (p : RecordPlacement) {n : ℕ} (live : ℕ)
    (fits : live ≤ 2 ^ n) (count : live = (MOpcode.all.map p.counts).sum)
    (f : Fin (2 ^ n) → SparseField) (hit : MOpcode → ℕ → Bool)
    (read : ∀ op i, i < p.counts op →
      f (Fin.ofNat _ (p.recordRanks op i).1) = boolField (hit op i)) :
    (∑ r, if r.val < live then f r else 0) =
      ((MOpcode.all.map fun op => ((List.range (p.counts op)).filter (hit op)).length).sum :
        SparseField) := by
  subst live
  rw [← local_counts, ← List.sum_toFinset _ (records_nodup _)]
  symm
  let rank := fun e : MOpcode × ℕ => Fin.ofNat (2 ^ n) (p.recordRanks e.1 e.2).1
  have inv (e : MOpcode × ℕ)
      (mem : e ∈ ((canonicalTiles p.counts).flatMap tileRecords).toFinset) :
      e.2 < p.counts e.1 ∧ (rank e).val = (p.recordRanks e.1 e.2).1 := by
    have hi := (mem_records p.counts e.1 e.2).mp (List.mem_toFinset.mp mem)
    exact ⟨hi, Nat.mod_eq_of_lt ((live_rank p hi).trans_le fits)⟩
  refine Finset.sum_of_injOn rank ?_ (fun _ _ => Finset.mem_univ _) ?_ ?_
  · intro x hx y hy same
    obtain ⟨ix, rx⟩ := inv x hx
    obtain ⟨iy, ry⟩ := inv y hy
    have eq := rank_record p _ _ ix
    rw [← rx, same, ry, rank_record p _ _ iy] at eq
    exact (Option.some.inj eq).symm
  · intro r _ outside
    split
    · rename_i used
      have someRank := mt (rank_none p r.val).mp (not_le.mpr used)
      obtain ⟨⟨op, i⟩, found⟩ := Option.ne_none_iff_exists'.mp someRank
      obtain ⟨hi, hr⟩ := record_rank p found
      have mem := List.mem_toFinset.mpr ((mem_records _ _ _).mpr hi)
      exact False.elim (outside ⟨(op, i), mem, Fin.ext ((inv _ mem).2.trans hr)⟩)
    · rfl
  · intro e mem
    obtain ⟨hi, hr⟩ := inv e mem
    rw [ite_eq_left (hr.trans_lt (live_rank p hi))]
    exact (read _ _ hi).symm

/-- Casting a count to a binary field retains precisely its parity. -/
private theorem parity_of_count {n : ℕ} {P : Prop} [Decidable P]
    (eq : (n : SparseField) = boolField (decide P)) : P ↔ Odd n := by
  simp only [CharTwo.natCast_eq_ite, boolField, decide_eq_true_eq] at eq
  rw [← Nat.not_even_iff_odd]
  by_cases even : Even n <;> by_cases hp : P <;> simp_all

/-- The two virtual sources read the row at the decoded pointer, and counts reduce modulo two. -/
theorem coverage_checks : BridgeHoldsOfCoverage := by
  intro p w _ digits bundle view data reads membership agrees coverage
  obtain ⟨time, count, native, ranked⟩ := reads
  have size : 2 ^ view.logT = 2 ^ p.logT := by rw [time]
  let cycle := fun j : Fin (2 ^ p.logT) => Fin.cast size.symm j
  have back (j : Fin (2 ^ p.logT)) : Fin.ofNat (2 ^ p.logT) (cycle j).val = j :=
    Fin.ext (Nat.mod_eq_of_lt j.isLt)
  refine ⟨digits, ?_, ?_⟩
  · intro op i hi
    let j := p.pointer w op i
    let rank := Fin.ofNat (2 ^ view.logRecords) (p.recordRanks op i).1
    have used : rank.val < view.live := by
      have lt := (live_rank p hi).trans_eq count.symm
      exact (Nat.mod_eq_of_lt (lt.trans_le view.live_le)).trans_lt lt
    obtain ⟨code, indicator⟩ := ranked op i hi
    have virtual (source bit) :
        view.virtualSource source data rank bit = view.sourceTable source data bit (cycle j) := by
      rw [agrees source rank bit used, Finset.sum_eq_single_of_mem (cycle j) (Finset.mem_univ _)]
      · rw [indicator, show (cycle j).val = (p.pointer w op i).val from rfl]
        simp [boolField]
      · intro t _ ne
        have diff : (p.pointer w op i).val ≠ t.val := fun eq => ne (Fin.ext eq.symm)
        rw [indicator]
        simp [diff, boolField]
    obtain ⟨selector, immediate⟩ := membership rank used
    obtain ⟨advice, _, first, bits⟩ := native (cycle j)
    change view.virtualSource view.registration.adviceSource data rank 0 = 1 at selector
    rw [virtual, first, advice, back] at selector
    constructor
    · simpa [boolField] using selector
    · apply unpack_immediate _ op.index
      change view.registration.recordCode rank = _ at code
      simp only [virtual, bits, back, code] at immediate
      exact immediate
  · intro j
    have eq := coverage (cycle j)
    obtain ⟨advice, other, _⟩ := native (cycle j)
    rw [other, add_zero, advice, back, Bridge.liveCountTable] at eq
    have reindex := pointer_count p view.live view.live_le count
      (fun r => view.pointerIndicator data r (cycle j)) (fun op i => p.pointer w op i == j)
      (by
        intro op i hi
        rw [(ranked op i hi).2]
        congr 1)
    exact parity_of_count (reindex.symm.trans eq)

end BinaryJoltQed.Piop.Integer.Records
