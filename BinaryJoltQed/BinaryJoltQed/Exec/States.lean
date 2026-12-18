import BinaryJoltQed.Exec.Defs.States
import BinaryJoltQed.Exec.Chunks

/-!
# The register and RAM scan

The scan of `Exec/Defs/States.lean` against the spec's state tables
(`Protocol/Tables/States.lean`), at any field of characteristic two, under `Inputs.Represents`,
with `B = inp.committed.toBits ctx.logT`. `scan_prefix` says that the scan's $T$ reads are those
of `step` at `stateBefore`, and that its final state is `stateBefore` at $T$. The spec's state
tables are the bits of `stateBefore` and of the scan's final RAM: `stateBefore_regVal` and
`stateBefore_ramVal` give the words before cycle $j$ as `Tables.regVal` and `Tables.ramVal`, and
`scan_ramFinal` gives the final RAM words as `Tables.ramFinal`. The read tables are the bits of
`step`'s reads: `scan_rs1`, `scan_rs2`, `scan_rdPre` and `scan_ramRead` give `Tables.rs1`,
`Tables.rs2`, `Tables.rdPre` and `Tables.ramRead`. `ramSupport_spec` says that the RAM support
of a cycle has no duplicates and that its members are exactly the addresses below $2^a$ where
`Tables.ramRa` is one, and `ramRa_eq_count` gives `Tables.ramRa` as the multiplicity of the
address in the support, the form the RAM update needs.

The state theorems are inductions on the cycle count from the prefix-sum form of `regVal` and
`ramVal` (`sum_prefix_succ`). None of them assumes that a chunk or a register mask is one-hot.
-/

namespace BinaryJoltQed.Exec

open Protocol Tables Layout

/-! ## XOR updates and indicator sums -/

section Xor

variable {R : Type} [CommRing R] [CharP R 2]

theorem size_xorInto (x : UInt64) :
    ∀ (ks : List ℕ) (a : Array UInt64), (xorInto ks x a).size = a.size
  | [], _ => rfl
  | k :: ks, a => by
    show (xorInto ks x (a.modify k (· ^^^ x))).size = a.size
    rw [size_xorInto x ks, Array.size_modify]

/-- XORing `x` into the words `ks` adds bit `i` of `x` times the multiplicity of each word. -/
theorem xorInto_spec (x : UInt64) {i : ℕ} (hi : i < 64) :
    ∀ (ks : List ℕ) (a : Array UInt64) (n : ℕ), n < a.size →
      (ofBool (bitOf (xorInto ks x a)[n]! i) : R) =
        ofBool (bitOf a[n]! i) +
          ofBool (bitOf x i) * (ks.map fun k => if k = n then (1 : R) else 0).sum
  | [], a, n, _ => by simp [xorInto]
  | k :: ks, a, n, hn => by
    show (ofBool (bitOf (xorInto ks x (a.modify k (· ^^^ x)))[n]! i) : R) = _
    rw [xorInto_spec x hi ks _ n (by rw [Array.size_modify]; exact hn), getElem!_modify _ _ _ _ hn]
    simp only [List.map_cons, List.sum_cons]
    split_ifs with hkn
    · rw [bitOf_xor _ _ hi, Tables.ofBool_xor]
      ring
    · ring

omit [CharP R 2] in
/-- On a list without duplicates the indicator sum of `n` is membership. -/
theorem sum_indicator_of_nodup :
    ∀ {l : List ℕ}, l.Nodup → ∀ n,
      (l.map fun k => if k = n then (1 : R) else 0).sum = if n ∈ l then 1 else 0
  | [], _, n => by simp
  | a :: l, hl, n => by
    rw [List.nodup_cons] at hl
    rw [List.map_cons, List.sum_cons, sum_indicator_of_nodup hl.2 n]
    by_cases han : a = n
    · subst han
      simp [hl.1]
    · by_cases hn : n ∈ l
      · simp [han, hn]
      · simp [han, hn, Ne.symm han]

theorem maskRegs_nodup (m : UInt64) : (maskRegs m).Nodup :=
  List.nodup_range.filter _

theorem mem_maskRegs (m : UInt64) (n : ℕ) : n ∈ maskRegs m ↔ n < 32 ∧ bitOf m n := by
  simp [maskRegs]

omit [CharP R 2] in
/-- A sum over the 32 registers of the mask bits times `g` is the sum of `g` over the mask. -/
theorem sum_maskRegs (m : UInt64) (g : ℕ → R) :
    ∑ k : Fin 32, ofBool (bitOf m k.val) * g k.val = ((maskRegs m).map g).sum := by
  rw [Fin.sum_univ_eq_sum_range (fun k => ofBool (bitOf m k) * g k), sum_range_ofBool_mul]
  rfl

omit [CharP R 2] in
theorem sum_indicator_maskRegs (m : UInt64) {n : ℕ} (hn : n < 32) :
    ((maskRegs m).map fun k => if k = n then (1 : R) else 0).sum = ofBool (bitOf m n) := by
  rw [sum_indicator_of_nodup (maskRegs_nodup m)]
  by_cases hb : bitOf m n <;> simp [mem_maskRegs, hb, hn, ofBool]

end Xor

/-! ## Prefix sums -/

/-- Raising the prefix bound by one adds the term at the bound, if it is a cycle. -/
theorem sum_prefix_succ {R : Type} [CommRing R] {T : ℕ} (g : Fin T → R) (n : ℕ) :
    ∑ l : Fin T, (if l.val < n + 1 then (1 : R) else 0) * g l =
      ∑ l : Fin T, (if l.val < n then (1 : R) else 0) * g l +
        if h : n < T then g ⟨n, h⟩ else 0 := by
  by_cases hn : n < T
  · have hsplit : ∀ l : Fin T, (if l.val < n + 1 then (1 : R) else 0) * g l =
        (if l.val < n then (1 : R) else 0) * g l + if l = ⟨n, hn⟩ then g l else 0 := by
      intro l
      rcases lt_trichotomy l.val n with h1 | h1 | h1
      · have hl : l ≠ ⟨n, hn⟩ := fun he => by rw [he] at h1; exact lt_irrefl _ h1
        simp [h1, Nat.lt_succ_of_lt h1, hl]
      · obtain rfl : l = ⟨n, hn⟩ := Fin.ext h1
        simp
      · have hl : l ≠ ⟨n, hn⟩ := fun he => by rw [he] at h1; exact lt_irrefl _ h1
        simp [show ¬ l.val < n + 1 by omega, show ¬ l.val < n by omega, hl]
    rw [Finset.sum_congr rfl fun l _ => hsplit l, Finset.sum_add_distrib]
    simp [Finset.sum_ite_eq', hn]
  · have hT : ∀ l : Fin T, l.val < n := fun l => by omega
    have hT' : ∀ l : Fin T, l.val < n + 1 := fun l => by have := hT l; omega
    simp [hT, hT', hn]

/-! ## The support of a cycle -/

theorem supportRows_nodup (c : Committed) (j : ℕ) :
    ∀ cs : List (ℕ × ℕ), (supportRows c j cs).Nodup
  | [] => by simp [supportRows]
  | (s, w) :: cs => by
    simp only [supportRows]
    refine List.nodup_flatMap.mpr ⟨fun r _ => ?_, ?_⟩
    · refine (List.nodup_range.filter _).map fun v v' hvv => ?_
      simpa using hvv
    · refine (supportRows_nodup c j cs).imp fun {r r'} hrr => ?_
      refine List.disjoint_left.mpr fun {x} hx hx' => hrr ?_
      simp only [List.mem_map, chunkDigits, List.mem_filter, List.mem_range] at hx hx'
      obtain ⟨v, ⟨hv, _⟩, rfl⟩ := hx
      obtain ⟨v', ⟨hv', _⟩, he⟩ := hx'
      have hp : 0 < 2 ^ w := Nat.two_pow_pos w
      have h1 := congrArg (· / 2 ^ w) he
      simp only [Nat.add_mul_div_left _ _ hp, Nat.div_eq_of_lt hv, Nat.div_eq_of_lt hv',
        zero_add] at h1
      exact h1.symm

section Support

variable {F : Type} [Field F] [CharP F 2] {inp : Inputs F} {ctx : EvalContext F}

theorem map_snd_ramChunks_sum (h : inp.Represents ctx) :
    (inp.widths.ramChunks.map Prod.snd).sum = logKRam ctx.widths := by
  rw [Widths.ramChunks_eq, map_snd_ramChunks, h.widths]
  rfl

theorem lt_of_mem_ramSupport (h : inp.Represents ctx) {j k : ℕ} (hk : k ∈ ramSupport inp j) :
    k < 2 ^ logKRam ctx.widths := by
  rw [← map_snd_ramChunks_sum h]
  exact lt_of_mem_supportRows inp.committed (logT := j) ⟨j, Nat.lt_two_pow_self⟩ _ hk

/-- `Tables.ramRa` is the multiplicity of the address in the cycle's RAM support. -/
theorem ramRa_eq_count (h : inp.Represents ctx) (k : Fin (2 ^ logKRam ctx.widths))
    (j : Fin (2 ^ ctx.logT)) :
    Tables.ramRa ctx.widths (inp.committed.toBits ctx.logT) k j =
      ((ramSupport inp j).map fun k' => if k' = k.val then (1 : F) else 0).sum := by
  have hW : 2 ^ logKRam ctx.widths =
      2 ^ ((Layout.ramChunks ctx.widths).map Prod.snd).sum := by
    rw [map_snd_ramChunks]
    rfl
  unfold ramSupport
  rw [Widths.ramChunks_eq, h.widths, ← sum_chunkProduct, ← hW]
  simp only [mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_range, k.isLt, ite_true]
  rfl

/-- The RAM support of a cycle has no duplicates, and its members are exactly the addresses
below $2^a$ where `Tables.ramRa` is one. -/
theorem ramSupport_spec (h : inp.Represents ctx) (j : Fin (2 ^ ctx.logT)) :
    (ramSupport inp j).Nodup ∧ ∀ k, k ∈ ramSupport inp j ↔
      ∃ hk : k < 2 ^ logKRam ctx.widths,
        Tables.ramRa ctx.widths (inp.committed.toBits ctx.logT) ⟨k, hk⟩ j = (1 : F) := by
  have hnd : (ramSupport inp j).Nodup := supportRows_nodup inp.committed j inp.widths.ramChunks
  refine ⟨hnd, fun k => ⟨fun hk => ⟨lt_of_mem_ramSupport h hk, ?_⟩, fun ⟨hk, h1⟩ => ?_⟩⟩
  · rw [ramRa_eq_count h, sum_indicator_of_nodup hnd]
    simp [hk]
  · rw [ramRa_eq_count h, sum_indicator_of_nodup hnd] at h1
    by_contra hn
    simp [hn] at h1

omit [CharP F 2] in
/-- Bit `i` of the increment of cycle `j` is bit `i` of word 0 of the committed row. -/
theorem incTable_toBits (c : Committed) (logT : ℕ) (i : Fin 64) (j : Fin (2 ^ logT)) :
    Tables.incTable (c.toBits logT : Fin (2 ^ logT) → Fin 256 → F) i j =
      ofBool (bitOf (c.word j 0) i.val) := by
  have hi := i.isLt
  rw [Tables.incTable, Committed.column_toBits, Committed.bit, Layout.incColumn,
    ite_eq_left (by omega : i.val < 256), Nat.div_eq_of_lt hi, Nat.mod_eq_of_lt hi]

end Support

/-! ## The states before each cycle -/

section States

variable {F : Type} [Field F] [CharP F 2] {inp : Inputs F} {ctx : EvalContext F}

/-- The scan keeps 32 registers and $2^a$ RAM words. -/
theorem stateBefore_size (h : inp.Represents ctx) : ∀ n,
    (stateBefore inp n).regs.size = 32 ∧
      (stateBefore inp n).ram.size = 2 ^ logKRam ctx.widths
  | 0 => ⟨by simp [stateBefore, initialState], h.sized.2.2.2.2.2.2.2.2.2.2.1⟩
  | n + 1 => by
    obtain ⟨h1, h2⟩ := stateBefore_size h n
    simp only [stateBefore, step]
    cases (fetchRow inp n).store <;> simp [size_xorInto, h1, h2]

/-- Bit `i` of register `k` before cycle `n` is the prefix sum of `RegVal`: the increments of
the earlier non-store cycles whose `RdWa` mask holds `k`. -/
theorem stateBefore_regs (h : inp.Represents ctx) (k : Fin 32) (i : Fin 64) :
    ∀ n ≤ 2 ^ ctx.logT,
      (ofBool (bitOf (stateBefore inp n).regs[k.val]! i.val) : F) =
        ∑ l : Fin (2 ^ ctx.logT), (if l.val < n then (1 : F) else 0) *
          (Tables.rdWa ctx.widths (inp.committed.toBits ctx.logT) ctx.pub k l *
            (1 + Tables.store ctx.widths (inp.committed.toBits ctx.logT) ctx.pub l) *
              Tables.incTable (inp.committed.toBits ctx.logT) i l)
  | 0, _ => by
    rw [getElem!_pos _ _ (by simp [stateBefore, initialState])]
    simp [stateBefore, initialState, bitOf_zero _ i.isLt, ofBool]
  | n + 1, hn => by
    have hs := (stateBefore_size h n).1
    rw [sum_prefix_succ, ← stateBefore_regs h k i n (by omega)]
    simp only [show n < 2 ^ ctx.logT by omega, dite_true]
    rw [fetchRow_store h ⟨n, by omega⟩, fetchRow_rdWa h k ⟨n, by omega⟩,
      incTable_toBits inp.committed ctx.logT i ⟨n, by omega⟩]
    simp only [stateBefore, step]
    cases hst : (fetchRow inp n).store
    · simp only [Bool.false_eq_true, ↓reduceIte]
      rw [xorInto_spec _ i.isLt _ _ _ (by rw [hs]; exact k.isLt),
        sum_indicator_maskRegs _ k.isLt]
      simp only [ofBool, Bool.false_eq_true, ↓reduceIte, add_zero, mul_one]
      ring
    · simp [ofBool, CharTwo.add_self_eq_zero]

/-- Bit `i` of RAM word `k` before cycle `n` is the prefix sum of `RamVal`: the initial word plus
the increments of the earlier store cycles whose RAM support holds `k`. -/
theorem stateBefore_ram (h : inp.Represents ctx) (k : Fin (2 ^ logKRam ctx.widths)) (i : Fin 64) :
    ∀ n ≤ 2 ^ ctx.logT,
      (ofBool (bitOf (stateBefore inp n).ram[k.val]! i.val) : F) =
        Tables.initialRam ctx.widths ctx.pub k i +
          ∑ l : Fin (2 ^ ctx.logT), (if l.val < n then (1 : F) else 0) *
            (Tables.ramRa ctx.widths (inp.committed.toBits ctx.logT) k l *
              Tables.store ctx.widths (inp.committed.toBits ctx.logT) ctx.pub l *
                Tables.incTable (inp.committed.toBits ctx.logT) i l)
  | 0, _ => by
    have hk : k.val < inp.pub.initialRam.size := by
      rw [h.sized.2.2.2.2.2.2.2.2.2.2.1]
      exact k.isLt
    rw [← h.pub, Tables.initialRam, wordBit]
    simp only [stateBefore, initialState, PublicData.toRows, Nat.not_lt_zero, ↓reduceIte,
      zero_mul, Finset.sum_const_zero, add_zero]
    rw [bitOf_eq_getLsbD _ _ i.isLt, Array.getD_eq_getD_getElem?,
      getElem!_pos inp.pub.initialRam k.val hk, Array.getElem?_eq_getElem hk]
    rfl
  | n + 1, hn => by
    have hs := (stateBefore_size h n).2
    rw [sum_prefix_succ, ← add_assoc, ← stateBefore_ram h k i n (by omega)]
    simp only [show n < 2 ^ ctx.logT by omega, dite_true]
    rw [fetchRow_store h ⟨n, by omega⟩, ramRa_eq_count h k ⟨n, by omega⟩,
      incTable_toBits inp.committed ctx.logT i ⟨n, by omega⟩]
    simp only [stateBefore, step]
    cases hst : (fetchRow inp n).store
    · simp [ofBool]
    · simp only [↓reduceIte]
      rw [xorInto_spec _ i.isLt _ _ _ (by rw [hs]; exact k.isLt)]
      simp only [ofBool, ↓reduceIte, mul_one]
      ring

/-- The register words before cycle `j` are `Tables.regVal`. -/
theorem stateBefore_regVal (h : inp.Represents ctx) (k : Fin 32) (i : Fin 64)
    (j : Fin (2 ^ ctx.logT)) :
    Tables.regVal ctx.widths (inp.committed.toBits ctx.logT) ctx.pub k i j =
      (ofBool (bitOf (stateBefore inp j).regs[k.val]! i.val) : F) := by
  rw [stateBefore_regs h k i j.val j.isLt.le, Tables.regVal]
  refine Finset.sum_congr rfl fun l _ => ?_
  simp only [Fin.lt_def]
  ring

/-- The RAM words before cycle `j` are `Tables.ramVal`. -/
theorem stateBefore_ramVal (h : inp.Represents ctx) (k : Fin (2 ^ logKRam ctx.widths)) (i : Fin 64)
    (j : Fin (2 ^ ctx.logT)) :
    Tables.ramVal ctx.widths (inp.committed.toBits ctx.logT) ctx.pub k i j =
      (ofBool (bitOf (stateBefore inp j).ram[k.val]! i.val) : F) := by
  rw [stateBefore_ram h k i j.val j.isLt.le, Tables.ramVal]
  congr 1
  refine Finset.sum_congr rfl fun l _ => ?_
  simp only [Fin.lt_def]
  ring

/-- The RAM words after the last cycle are `Tables.ramFinal`. -/
theorem stateBefore_ramFinal (h : inp.Represents ctx) (k : Fin (2 ^ logKRam ctx.widths))
    (i : Fin 64) :
    Tables.ramFinal ctx.widths (inp.committed.toBits ctx.logT) ctx.pub k i =
      (ofBool (bitOf (stateBefore inp (2 ^ ctx.logT)).ram[k.val]! i.val) : F) := by
  rw [stateBefore_ram h k i _ le_rfl, Tables.ramFinal]
  congr 1
  refine Finset.sum_congr rfl fun l _ => ?_
  simp only [l.isLt, ↓reduceIte, one_mul]

end States

/-! ## The reads -/

section Reads

variable {R : Type} [CommRing R] [CharP R 2]

theorem ofBool_bitOf_xorWords (ks : List ℕ) (g : ℕ → UInt64) {i : ℕ} (hi : i < 64) :
    (ofBool (bitOf (xorWords ks g) i) : R) = (ks.map fun k => ofBool (bitOf (g k) i)).sum := by
  rw [bitOf_xorWords _ _ hi, sum_ofBool_eq_xorBits]

omit [CharP R 2] in
/-- Summing `f` over the addresses below `N` weighted by their multiplicity in `S` is summing
`f` over `S`. -/
theorem sum_count_mul {N : ℕ} (f : ℕ → R) :
    ∀ S : List ℕ, (∀ k ∈ S, k < N) →
      ∑ k : Fin N, (S.map fun k' => if k' = k.val then (1 : R) else 0).sum * f k.val =
        (S.map f).sum
  | [], _ => by simp
  | a :: S, hS => by
    simp only [List.map_cons, List.sum_cons, add_mul, Finset.sum_add_distrib]
    rw [sum_count_mul f S (fun k hk => hS k (by simp [hk])),
      Fin.sum_univ_eq_sum_range (fun k => (if a = k then (1 : R) else 0) * f k)]
    simp [ite_mul, Finset.sum_ite_eq, hS a (by simp)]

end Reads

section ScanReads

variable {F : Type} [Field F] [CharP F 2] {inp : Inputs F} {ctx : EvalContext F}

theorem scan_rs1 (h : inp.Represents ctx) (i : Fin 64) (j : Fin (2 ^ ctx.logT)) :
    Tables.rs1 ctx.widths (inp.committed.toBits ctx.logT) ctx.pub i j =
      (ofBool (bitOf (step inp (stateBefore inp j) j).1.rs1 i.val) : F) := by
  rw [Tables.rs1, step, ofBool_bitOf_xorWords _ _ i.isLt, ← sum_maskRegs]
  exact Finset.sum_congr rfl fun k _ => by rw [fetchRow_rs1Ra h k j, stateBefore_regVal h k i j]

theorem scan_rs2 (h : inp.Represents ctx) (i : Fin 64) (j : Fin (2 ^ ctx.logT)) :
    Tables.rs2 ctx.widths (inp.committed.toBits ctx.logT) ctx.pub i j =
      (ofBool (bitOf (step inp (stateBefore inp j) j).1.rs2 i.val) : F) := by
  rw [Tables.rs2, step, ofBool_bitOf_xorWords _ _ i.isLt, ← sum_maskRegs]
  exact Finset.sum_congr rfl fun k _ => by rw [fetchRow_rs2Ra h k j, stateBefore_regVal h k i j]

theorem scan_rdPre (h : inp.Represents ctx) (i : Fin 64) (j : Fin (2 ^ ctx.logT)) :
    Tables.rdPre ctx.widths (inp.committed.toBits ctx.logT) ctx.pub i j =
      (ofBool (bitOf (step inp (stateBefore inp j) j).1.rdPre i.val) : F) := by
  rw [Tables.rdPre, step, ofBool_bitOf_xorWords _ _ i.isLt, ← sum_maskRegs]
  exact Finset.sum_congr rfl fun k _ => by rw [fetchRow_rdWa h k j, stateBefore_regVal h k i j]

theorem scan_ramRead (h : inp.Represents ctx) (i : Fin 64) (j : Fin (2 ^ ctx.logT)) :
    Tables.ramRead ctx.widths (inp.committed.toBits ctx.logT) ctx.pub i j =
      (ofBool (bitOf (step inp (stateBefore inp j) j).1.ramRead i.val) : F) := by
  rw [Tables.ramRead, step, ofBool_bitOf_xorWords _ _ i.isLt,
    ← sum_count_mul (N := 2 ^ logKRam ctx.widths) _ _ fun k hk => lt_of_mem_ramSupport h hk]
  exact Finset.sum_congr rfl fun k _ => by rw [ramRa_eq_count h k j, stateBefore_ramVal h k i j]

end ScanReads

/-! ## The scan -/

section Scan

variable {α : Type} (inp : Inputs α)

/-- `n` cycles of the scan from the state before cycle `j`, with `j` reads already in `acc`:
the state before cycle `j + n`, and the reads of every cycle below `j + n`. -/
theorem scanFrom_spec : ∀ (n j : ℕ) (acc : Array Reads), acc.size = j →
    (scanFrom inp n j acc (stateBefore inp j)).2 = stateBefore inp (j + n) ∧
      (scanFrom inp n j acc (stateBefore inp j)).1.size = j + n ∧
      ∀ m < j + n, (scanFrom inp n j acc (stateBefore inp j)).1[m]! =
        if m < j then acc[m]! else (step inp (stateBefore inp m) m).1
  | 0, j, acc, hacc => by
    refine ⟨rfl, hacc, fun m hm => ?_⟩
    simp only [Nat.add_zero] at hm
    simp [scanFrom, hm]
  | n + 1, j, acc, hacc => by
    obtain ⟨h1, h2, h3⟩ := scanFrom_spec n (j + 1) (acc.push (step inp (stateBefore inp j) j).1)
      (by simp [hacc])
    have hs : scanFrom inp (n + 1) j acc (stateBefore inp j) =
        scanFrom inp n (j + 1) (acc.push (step inp (stateBefore inp j) j).1)
          (stateBefore inp (j + 1)) := rfl
    rw [hs, show j + (n + 1) = j + 1 + n by omega]
    refine ⟨h1, h2, fun m hm => ?_⟩
    rw [h3 m hm]
    rcases Nat.lt_trichotomy m j with hmj | hmj | hmj
    · rw [ite_eq_left (by omega : m < j + 1), ite_eq_left hmj,
        getElem!_pos _ _ (by simp; omega), getElem!_pos _ _ (by omega), Array.getElem_push_lt]
    · subst hmj
      rw [ite_eq_left (by omega : m < m + 1), ite_eq_right (lt_irrefl m),
        getElem!_pos _ _ (by simp; omega)]
      subst hacc
      simp
    · rw [ite_eq_right (by omega : ¬ m < j + 1), ite_eq_right (by omega : ¬ m < j)]

/-- The scan's final state is the state after the last cycle, and its read `j` is the read of
`step` at the state before cycle `j`. -/
theorem scan_prefix :
    (scan inp).2 = stateBefore inp (2 ^ inp.logT) ∧ (scan inp).1.size = 2 ^ inp.logT ∧
      ∀ j < 2 ^ inp.logT, (scan inp).1[j]! = (step inp (stateBefore inp j) j).1 := by
  obtain ⟨h1, h2, h3⟩ := scanFrom_spec inp (2 ^ inp.logT) 0 (Array.mkEmpty (2 ^ inp.logT))
    (by simp)
  rw [zero_add] at h1 h2 h3
  exact ⟨h1, h2, fun j hj => (h3 j hj).trans (ite_eq_right (Nat.not_lt_zero j))⟩

end Scan

section ScanFinal

variable {F : Type} [Field F] [CharP F 2] {inp : Inputs F} {ctx : EvalContext F}

/-- The final RAM words of the scan are `Tables.ramFinal`. -/
theorem scan_ramFinal (h : inp.Represents ctx) (k : Fin (2 ^ logKRam ctx.widths))
    (i : Fin 64) :
    Tables.ramFinal ctx.widths (inp.committed.toBits ctx.logT) ctx.pub k i =
      (ofBool (bitOf (scan inp).2.ram[k.val]! i.val) : F) := by
  rw [stateBefore_ramFinal h k i, (scan_prefix inp).1, h.logT]

end ScanFinal

end BinaryJoltQed.Exec
