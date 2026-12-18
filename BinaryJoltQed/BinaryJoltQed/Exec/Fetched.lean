import BinaryJoltQed.Exec.Defs.Fetched
import BinaryJoltQed.Exec.Bridge
import BinaryJoltQed.Exec.Kernels
import BinaryJoltQed.Exec.Committed

/-!
# Fetched rows and the weighted bytecode table

The fetched fields and the weighted bytecode table of `Exec/Defs/Fetched.lean` are the spec's
tables, at any field of characteristic two, with `B = inp.committed.toBits ctx.logT`.
`Widths.bytecodeChunks_eq` says that the restated chunk layout is `Layout.bytecodeChunks`, and
`sum_chunkProduct` that summing the chunk product over all rows is summing over `supportRows`,
the product of the restored chunk supports. Under `Inputs.Represents`, `fetchRow_pc` and one
theorem per fetched field (`fetchRow_ft`, `fetchRow_imm`, `fetchRow_pcImm`, `fetchRow_variant`,
`fetchRow_shiftKind`, `fetchRow_accessKind`, `fetchRow_keyKind`, `fetchRow_rs1Ra`,
`fetchRow_rs2Ra`, `fetchRow_rdWa`, `fetchRow_branch` and `fetchRow_store`) say that each fetched
bit is the spec's fetched entry, `Tables.fetch` of the field (`Tables.pc` and the rest), and
`bytecodeWeighted_getElem` says that for any weights `E`, entry `k` of the weighted bytecode
table is `Tables.bytecodeWeighted ctx.widths B E k`. The openings of these tables are in
`Exec/FetchedOpenings.lean`.

No theorem assumes that a chunk is one-hot: a cycle may select any set of rows, and the fetched
fields are the XOR over that set, as the spec's sums are in characteristic two.
-/

namespace BinaryJoltQed.Exec

open Protocol Tables Layout

/-! ## Chunk layout -/

/-- The restated bytecode chunks are the spec's `Layout.bytecodeChunks`. -/
theorem Widths.bytecodeChunks_eq (w : Widths) :
    w.bytecodeChunks = Layout.bytecodeChunks w.toChunkWidths := by
  apply List.ext_getElem
  · simp [Widths.bytecodeChunks, Layout.bytecodeChunks, Widths.toChunkWidths]
  · intro n h1 h2
    simp only [Widths.bytecodeChunks, List.length_map, List.length_range] at h1
    simp [Widths.bytecodeChunks, Layout.bytecodeChunks, chunkStart, bytecodeChunk,
      placementWidths, startAtNat_eq, Widths.toChunkWidths, h1, fixedColumns]

theorem map_snd_bytecodeChunks (widths : ChunkWidths) :
    (Layout.bytecodeChunks widths).map Prod.snd = widths.bytecode := by
  apply List.ext_getElem <;> simp [Layout.bytecodeChunks]

/-! ## Boolean sums in characteristic two -/

section Bool

variable {R : Type} [CommRing R] [CharP R 2]

theorem ofBool_not (a : Bool) : (ofBool (!a) : R) = 1 + ofBool a := by
  cases a <;> simp [ofBool, CharTwo.add_self_eq_zero]

theorem sum_xorUpTo (g : ℕ → Bool) :
    ∀ n, ∑ x ∈ Finset.range n, (ofBool (g x) : R) = ofBool (xorUpTo g n)
  | 0 => by simp [xorUpTo, ofBool]
  | n + 1 => by rw [Finset.sum_range_succ, sum_xorUpTo g n, xorUpTo, Tables.ofBool_xor]

/-- A list sum of Boolean entries is the XOR of the entries. -/
theorem sum_ofBool_eq_xorBits (ks : List ℕ) (g : ℕ → Bool) :
    (ks.map fun k => (ofBool (g k) : R)).sum = ofBool (xorBits ks g) := by
  rw [xorBits, Tables.ofBool_foldl_xor]
  simp [ofBool]

omit [CharP R 2] in
/-- Summing Boolean weights times `h` over `range n` is summing `h` over the support. -/
theorem sum_range_ofBool_mul (p : ℕ → Bool) (h : ℕ → R) :
    ∀ n, ∑ v ∈ Finset.range n, ofBool (p v) * h v = (((List.range n).filter p).map h).sum
  | 0 => by simp
  | n + 1 => by
    rw [Finset.sum_range_succ, sum_range_ofBool_mul p h n, List.range_succ, List.filter_append]
    cases hp : p n <;> simp [ofBool, hp]

end Bool

/-! ## Word bits -/

theorem bitOf_xor (a b : UInt64) {i : ℕ} (hi : i < 64) :
    bitOf (a ^^^ b) i = (bitOf a i ^^ bitOf b i) := by
  rw [bitOf_eq_testBit _ _ hi, bitOf_eq_testBit _ _ hi, bitOf_eq_testBit _ _ hi, UInt64.toNat_xor,
    Nat.testBit_xor]

theorem bitOf_zero (i : ℕ) (hi : i < 64) : bitOf 0 i = false := by
  rw [bitOf_eq_testBit _ _ hi]
  simp

theorem bitOf_foldl_xor (g : ℕ → UInt64) {i : ℕ} (hi : i < 64) :
    ∀ (ks : List ℕ) (b : UInt64),
      bitOf (ks.foldl (fun a k => a ^^^ g k) b) i =
        ks.foldl (fun a k => a ^^ bitOf (g k) i) (bitOf b i)
  | [], _ => rfl
  | k :: ks, b => by
    rw [List.foldl_cons, List.foldl_cons, bitOf_foldl_xor g hi ks, bitOf_xor _ _ hi]

/-- Bit `i` of a XOR of words is the XOR of their bits. -/
theorem bitOf_xorWords (ks : List ℕ) (g : ℕ → UInt64) {i : ℕ} (hi : i < 64) :
    bitOf (xorWords ks g) i = xorBits ks fun k => bitOf (g k) i := by
  rw [xorWords, xorBits, bitOf_foldl_xor g hi, bitOf_zero i hi]

/-! ## The support of a cycle -/

section Support

variable {R : Type} [CommRing R] [CharP R 2] (c : Committed) {logT : ℕ} (j : Fin (2 ^ logT))

/-- The restored entry of the committed table is `chunkBit`. -/
theorem restoredEntry_toBits (s w v : ℕ) :
    restoredEntry (c.toBits logT : Fin (2 ^ logT) → Fin 256 → R) (fun v => s + v - 1) w v j =
      ofBool (chunkBit c j s w v) := by
  unfold restoredEntry chunkBit
  split_ifs with hv
  · rw [Finset.sum_Ico_eq_sum_range, ofBool_not, ← sum_xorUpTo]
    congr 1
    refine Finset.sum_congr rfl fun x _ => ?_
    have hx : s + (1 + x) - 1 = s + x := by omega
    simp only [Committed.column_toBits, hx]
  · rw [Committed.column_toBits]

theorem sum_flatMap {M : Type} [AddCommMonoid M] (l : List ℕ) (g : ℕ → List M) :
    (l.flatMap g).sum = (l.map fun a => (g a).sum).sum := by
  induction l with
  | nil => simp
  | cons a l ih => simp [List.flatMap_cons, List.sum_append, ih]

theorem sum_range_mul {M : Type} [AddCommMonoid M] (a : ℕ) (F : ℕ → M) :
    ∀ b, ∑ k ∈ Finset.range (a * b), F k =
      ∑ r ∈ Finset.range b, ∑ v ∈ Finset.range a, F (v + a * r)
  | 0 => by simp
  | b + 1 => by
    rw [Nat.mul_succ, Finset.sum_range_add, sum_range_mul a F b, Finset.sum_range_succ]
    congr 1
    exact Finset.sum_congr rfl fun v _ => by rw [add_comm]

/-- Summing the chunk product over all rows is summing over the support rows. -/
theorem sum_chunkProduct :
    ∀ (cs : List (ℕ × ℕ)) (f : ℕ → R),
      ∑ k ∈ Finset.range (2 ^ (cs.map Prod.snd).sum),
          chunkProduct (c.toBits logT : Fin (2 ^ logT) → Fin 256 → R) cs k j * f k =
        ((supportRows c j cs).map f).sum
  | [], f => by simp [chunkProduct, supportRows]
  | (s, w) :: cs, f => by
    have hpow : 2 ^ ((((s, w) :: cs).map Prod.snd).sum) = 2 ^ w * 2 ^ (cs.map Prod.snd).sum := by
      simp [pow_add]
    rw [hpow, sum_range_mul]
    have hterm : ∀ r v, v < 2 ^ w →
        chunkProduct (c.toBits logT : Fin (2 ^ logT) → Fin 256 → R) ((s, w) :: cs)
            (v + 2 ^ w * r) j * f (v + 2 ^ w * r) =
          chunkProduct (c.toBits logT) cs r j *
            (ofBool (chunkBit c j s w v) * f (v + 2 ^ w * r)) := by
      intro r v hv
      have hp : 0 < 2 ^ w := Nat.two_pow_pos w
      rw [chunkProduct, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hv,
        Nat.add_mul_div_left _ _ hp, Nat.div_eq_of_lt hv, zero_add, restoredEntry_toBits]
      ring
    rw [Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun v hv =>
      hterm r v (Finset.mem_range.mp hv)]
    simp_rw [← Finset.mul_sum]
    rw [sum_chunkProduct cs]
    simp only [supportRows, List.map_flatMap, sum_flatMap, List.map_map]
    congr 1
    refine List.map_congr_left fun r _ => ?_
    rw [sum_range_ofBool_mul]
    rfl

/-- Every support row lies below $2^{\sum_c w_c}$. -/
theorem lt_of_mem_supportRows :
    ∀ (cs : List (ℕ × ℕ)) {k : ℕ}, k ∈ supportRows c j cs →
      k < 2 ^ (cs.map Prod.snd).sum
  | [], k, hk => by simp_all [supportRows]
  | (s, w) :: cs, k, hk => by
    simp only [supportRows, List.mem_flatMap, List.mem_map, chunkDigits, List.mem_filter,
      List.mem_range] at hk
    obtain ⟨r, hr, v, ⟨hv, _⟩, rfl⟩ := hk
    have := lt_of_mem_supportRows cs hr
    simp only [List.map_cons, List.sum_cons, pow_add]
    calc v + 2 ^ w * r < 2 ^ w + 2 ^ w * r := by omega
      _ = 2 ^ w * (r + 1) := by ring
      _ ≤ 2 ^ w * 2 ^ (cs.map Prod.snd).sum := Nat.mul_le_mul_left _ this

end Support

/-! ## Fetched fields -/

theorem rowPc_toBitVec (d : PublicData) {a b : ℕ} (k : Fin (2 ^ b)) :
    (rowPc d k).toBitVec = (d.toRows a b).pc k := by
  simp only [rowPc, PublicRows.pc, PublicData.toRows, UInt64.toBitVec_add, Nat.toUInt64_eq]
  rfl

section Fetch

variable {F : Type} [Field F] [CharP F 2] {inp : Inputs F} {ctx : EvalContext F}

/-- `fetch` of a Boolean row function is the XOR of the function over the support rows. -/
theorem Inputs.Represents.fetch_ofBool (h : inp.Represents ctx) (g : ℕ → Bool)
    (j : Fin (2 ^ ctx.logT)) :
    Tables.fetch ctx.widths (inp.committed.toBits ctx.logT) (fun k => ofBool (g k.val)) j =
      (ofBool (xorBits (supportRows inp.committed j inp.widths.bytecodeChunks) g) : F) := by
  have hW : 2 ^ logKBytecode ctx.widths =
      2 ^ ((Layout.bytecodeChunks ctx.widths).map Prod.snd).sum := by
    rw [map_snd_bytecodeChunks]
    rfl
  rw [Tables.fetch]
  simp only [bcRa]
  rw [Fin.sum_univ_eq_sum_range (fun k => chunkProduct (inp.committed.toBits ctx.logT)
    (Layout.bytecodeChunks ctx.widths) k j * ofBool (g k)), hW, sum_chunkProduct,
    sum_ofBool_eq_xorBits, Widths.bytecodeChunks_eq, h.widths]

/-- The fetched `PC` bits. -/
theorem fetchRow_pc (h : inp.Represents ctx) (i : Fin 64) (j : Fin (2 ^ ctx.logT)) :
    Tables.pc ctx.widths (inp.committed.toBits ctx.logT) ctx.pub i j =
      (ofBool (bitOf (fetchRow inp j).pc i) : F) := by
  rw [← h.pub, Tables.pc]
  simp only [wordBit, ← rowPc_toBitVec, ← bitOf_eq_getLsbD _ _ i.isLt]
  refine (h.fetch_ofBool (fun k => bitOf (rowPc inp.pub k) i) j).trans ?_
  simp only [fetchRow, fetchRowAt, bitOf_xorWords _ _ i.isLt]

/-- The fetched `FT` bits. -/
theorem fetchRow_ft (h : inp.Represents ctx) (i : Fin 64) (j : Fin (2 ^ ctx.logT)) :
    Tables.ft ctx.widths (inp.committed.toBits ctx.logT) ctx.pub i j =
      (ofBool (bitOf (fetchRow inp j).ft i) : F) := by
  rw [← h.pub, Tables.ft]
  simp only [wordBit, PublicRows.ft, ← rowPc_toBitVec,
    show (4#64) = (4 : UInt64).toBitVec from rfl,
    ← UInt64.toBitVec_add, ← bitOf_eq_getLsbD _ _ i.isLt]
  refine (h.fetch_ofBool (fun k => bitOf (rowPc inp.pub k + 4) i) j).trans ?_
  simp only [fetchRow, fetchRowAt, bitOf_xorWords _ _ i.isLt]

/-- The fetched `Imm` bits. -/
theorem fetchRow_imm (h : inp.Represents ctx) (i : Fin 64) (j : Fin (2 ^ ctx.logT)) :
    Tables.imm ctx.widths (inp.committed.toBits ctx.logT) ctx.pub i j =
      (ofBool (bitOf (fetchRow inp j).imm i) : F) := by
  rw [← h.pub, Tables.imm]
  simp only [wordBit, PublicData.toRows, ← bitOf_eq_getLsbD _ _ i.isLt]
  refine (h.fetch_ofBool (fun k => bitOf (inp.pub.imm.getD k 0) i) j).trans ?_
  simp only [fetchRow, fetchRowAt, bitOf_xorWords _ _ i.isLt]

/-- The fetched `PCImm` bits. -/
theorem fetchRow_pcImm (h : inp.Represents ctx) (i : Fin 64) (j : Fin (2 ^ ctx.logT)) :
    Tables.pcImm ctx.widths (inp.committed.toBits ctx.logT) ctx.pub i j =
      (ofBool (bitOf (fetchRow inp j).pcImm i) : F) := by
  rw [← h.pub, Tables.pcImm]
  simp only [wordBit, PublicData.toRows, ← bitOf_eq_getLsbD _ _ i.isLt]
  refine (h.fetch_ofBool (fun k => bitOf (inp.pub.pcImm.getD k 0) i) j).trans ?_
  simp only [fetchRow, fetchRowAt, bitOf_xorWords _ _ i.isLt]

/-- The fetched `Variant` indicators. -/
theorem fetchRow_variant (h : inp.Represents ctx) (q : Fin (2 ^ 6)) (j : Fin (2 ^ ctx.logT)) :
    Tables.variant ctx.widths (inp.committed.toBits ctx.logT) ctx.pub q j =
      (ofBool (bitOf (fetchRow inp j).variant q) : F) := by
  have hq : q.val < 64 := q.isLt
  rw [← h.pub, Tables.variant]
  simp only [PublicData.variant_toRows]
  refine (h.fetch_ofBool (fun k => bitOf (inp.pub.variant.getD k 0) q) j).trans ?_
  simp only [fetchRow, fetchRowAt, bitOf_xorWords _ _ hq]

/-- The fetched `ShiftKind` indicators. -/
theorem fetchRow_shiftKind (h : inp.Represents ctx) (q : Fin (2 ^ 3)) (j : Fin (2 ^ ctx.logT)) :
    Tables.shiftKind ctx.widths (inp.committed.toBits ctx.logT) ctx.pub q j =
      (ofBool (bitOf (fetchRow inp j).shiftKind q) : F) := by
  have hq : q.val < 64 := Nat.lt_of_lt_of_le q.isLt (by decide)
  rw [← h.pub, Tables.shiftKind]
  simp only [PublicData.shiftKind_toRows]
  refine (h.fetch_ofBool (fun k => bitOf (inp.pub.shiftKind.getD k 0) q) j).trans ?_
  simp only [fetchRow, fetchRowAt, bitOf_xorWords _ _ hq]

/-- The fetched `AccessKind` indicators. -/
theorem fetchRow_accessKind (h : inp.Represents ctx) (q : Fin (2 ^ 4)) (j : Fin (2 ^ ctx.logT)) :
    Tables.accessKind ctx.widths (inp.committed.toBits ctx.logT) ctx.pub q j =
      (ofBool (bitOf (fetchRow inp j).accessKind q) : F) := by
  have hq : q.val < 64 := Nat.lt_of_lt_of_le q.isLt (by decide)
  rw [← h.pub, Tables.accessKind]
  simp only [PublicData.accessKind_toRows]
  refine (h.fetch_ofBool (fun k => bitOf (inp.pub.accessKind.getD k 0) q) j).trans ?_
  simp only [fetchRow, fetchRowAt, bitOf_xorWords _ _ hq]

/-- The fetched `KeyKind` indicators. -/
theorem fetchRow_keyKind (h : inp.Represents ctx) (q : Fin (2 ^ 3)) (j : Fin (2 ^ ctx.logT)) :
    Tables.keyKind ctx.widths (inp.committed.toBits ctx.logT) ctx.pub q j =
      (ofBool (bitOf (fetchRow inp j).keyKind q) : F) := by
  have hq : q.val < 64 := Nat.lt_of_lt_of_le q.isLt (by decide)
  rw [← h.pub, Tables.keyKind]
  simp only [PublicData.keyKind_toRows]
  refine (h.fetch_ofBool (fun k => bitOf (inp.pub.keyKind.getD k 0) q) j).trans ?_
  simp only [fetchRow, fetchRowAt, bitOf_xorWords _ _ hq]

/-- The fetched `Rs1Ra` indicators. -/
theorem fetchRow_rs1Ra (h : inp.Represents ctx) (u : Fin 32) (j : Fin (2 ^ ctx.logT)) :
    Tables.rs1Ra ctx.widths (inp.committed.toBits ctx.logT) ctx.pub u j =
      (ofBool (bitOf (fetchRow inp j).rs1Ra u) : F) := by
  have hu : u.val < 64 := Nat.lt_of_lt_of_le u.isLt (by decide)
  rw [← h.pub, Tables.rs1Ra]
  simp only [PublicData.rs1Ra_toRows]
  refine (h.fetch_ofBool (fun k => bitOf (inp.pub.rs1Ra.getD k 0) u) j).trans ?_
  simp only [fetchRow, fetchRowAt, bitOf_xorWords _ _ hu]

/-- The fetched `Rs2Ra` indicators. -/
theorem fetchRow_rs2Ra (h : inp.Represents ctx) (u : Fin 32) (j : Fin (2 ^ ctx.logT)) :
    Tables.rs2Ra ctx.widths (inp.committed.toBits ctx.logT) ctx.pub u j =
      (ofBool (bitOf (fetchRow inp j).rs2Ra u) : F) := by
  have hu : u.val < 64 := Nat.lt_of_lt_of_le u.isLt (by decide)
  rw [← h.pub, Tables.rs2Ra]
  simp only [PublicData.rs2Ra_toRows]
  refine (h.fetch_ofBool (fun k => bitOf (inp.pub.rs2Ra.getD k 0) u) j).trans ?_
  simp only [fetchRow, fetchRowAt, bitOf_xorWords _ _ hu]

/-- The fetched `RdWa` indicators. -/
theorem fetchRow_rdWa (h : inp.Represents ctx) (u : Fin 32) (j : Fin (2 ^ ctx.logT)) :
    Tables.rdWa ctx.widths (inp.committed.toBits ctx.logT) ctx.pub u j =
      (ofBool (bitOf (fetchRow inp j).rdWa u) : F) := by
  have hu : u.val < 64 := Nat.lt_of_lt_of_le u.isLt (by decide)
  rw [← h.pub, Tables.rdWa]
  simp only [PublicData.rdWa_toRows]
  refine (h.fetch_ofBool (fun k => bitOf (inp.pub.rdWa.getD k 0) u) j).trans ?_
  simp only [fetchRow, fetchRowAt, bitOf_xorWords _ _ hu]

/-- The fetched `Branch` flag. -/
theorem fetchRow_branch (h : inp.Represents ctx) (j : Fin (2 ^ ctx.logT)) :
    Tables.branch ctx.widths (inp.committed.toBits ctx.logT) ctx.pub j =
      (ofBool (fetchRow inp j).branch : F) := by
  rw [← h.pub, Tables.branch]
  simp only [PublicData.branch_toRows]
  exact h.fetch_ofBool (fun k => flagOf (inp.pub.flags.getD k 0) 0) j

/-- The fetched `Store` flag. -/
theorem fetchRow_store (h : inp.Represents ctx) (j : Fin (2 ^ ctx.logT)) :
    Tables.store ctx.widths (inp.committed.toBits ctx.logT) ctx.pub j =
      (ofBool (fetchRow inp j).store : F) := by
  rw [← h.pub, Tables.store]
  simp only [PublicData.store_toRows]
  exact h.fetch_ofBool (fun k => flagOf (inp.pub.flags.getD k 0) 1) j

end Fetch

/-! ## The weighted bytecode table -/

section Weighted

theorem getElem!_modify {R : Type} [Inhabited R] (a : Array R) (i n : ℕ) (f : R → R)
    (hn : n < a.size) :
    (a.modify i f)[n]! = if i = n then f a[n]! else a[n]! := by
  rw [getElem!_pos (a.modify i f) n (by simpa using hn), Array.getElem_modify, getElem!_pos a n hn]

variable {R : Type} [CommRing R] [Inhabited R]

/-- Adding `x` at every row of `ks` adds `x` times the multiplicity of each row. -/
theorem foldl_modify (x : R) : ∀ (ks : List ℕ) (a : Array R),
    (ks.foldl (fun a k => a.modify k (· + x)) a).size = a.size ∧
    ∀ n < a.size, (ks.foldl (fun a k => a.modify k (· + x)) a)[n]! =
      a[n]! + x * (ks.map fun k => if k = n then (1 : R) else 0).sum
  | [], a => by simp
  | k :: ks, a => by
    obtain ⟨hs, hv⟩ := foldl_modify x ks (a.modify k (· + x))
    rw [Array.size_modify] at hs
    refine ⟨by rw [List.foldl_cons, hs], fun n hn => ?_⟩
    rw [List.foldl_cons, hv n (by simpa using hn), getElem!_modify _ _ _ _ hn]
    split_ifs with hk <;> simp [hk]
    ring

/-- The cycles `0, …, m - 1` of the weighted-table loop. -/
theorem foldl_weighted (c : Committed) (chunks : List (ℕ × ℕ)) (E : Array R) (a : Array R) :
    ∀ m : ℕ,
      ((List.range m).foldl (fun R j =>
          (supportRows c j chunks).foldl (fun R k => R.modify k (· + E[j]!)) R) a).size =
        a.size ∧
      ∀ n < a.size, ((List.range m).foldl (fun R j =>
          (supportRows c j chunks).foldl (fun R k => R.modify k (· + E[j]!)) R) a)[n]! =
        a[n]! + ∑ j ∈ Finset.range m,
          E[j]! * ((supportRows c j chunks).map fun k => if k = n then (1 : R) else 0).sum
  | 0 => by simp
  | m + 1 => by
    obtain ⟨hs, hv⟩ := foldl_weighted c chunks E a m
    rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
    obtain ⟨hs', hv'⟩ := foldl_modify E[m]! (supportRows c m chunks)
      ((List.range m).foldl (fun R j =>
        (supportRows c j chunks).foldl (fun R k => R.modify k (· + E[j]!)) R) a)
    refine ⟨hs'.trans hs, fun n hn => ?_⟩
    rw [hv' n (by rw [hs]; exact hn), hv n hn, Finset.sum_range_succ, add_assoc]

variable {F : Type} [Field F] [CharP F 2] [Inhabited F] {inp : Inputs F} {ctx : EvalContext F}

/-- Entry `k` of the weighted bytecode table is the spec's $R_E[k]$, for any weights `E`. -/
theorem bytecodeWeighted_getElem (h : inp.Represents ctx) (E : Fin (2 ^ ctx.logT) → F)
    (k : Fin (2 ^ logKBytecode ctx.widths)) :
    (bytecodeWeighted inp (Array.ofFn E))[k.val]! =
      Tables.bytecodeWeighted ctx.widths (inp.committed.toBits ctx.logT) E k := by
  have hb : inp.widths.logKBytecode = logKBytecode ctx.widths := by rw [← h.widths]; rfl
  have hW : 2 ^ logKBytecode ctx.widths =
      2 ^ ((Layout.bytecodeChunks ctx.widths).map Prod.snd).sum := by
    rw [map_snd_bytecodeChunks]
    rfl
  obtain ⟨-, hv⟩ := foldl_weighted inp.committed inp.widths.bytecodeChunks (Array.ofFn E)
    (Array.replicate (2 ^ inp.widths.logKBytecode) 0) (Array.ofFn E).size
  unfold bytecodeWeighted
  rw [hv k (by simp [hb])]
  have h0 : (Array.replicate (2 ^ logKBytecode ctx.widths) (0 : F))[k.val]! = 0 := by
    rw [getElem!_pos _ _ (by simp)]
    simp
  simp only [Array.size_ofFn, hb, h0, zero_add]
  rw [← Fin.sum_univ_eq_sum_range (fun j => (Array.ofFn E)[j]! *
    ((supportRows inp.committed j inp.widths.bytecodeChunks).map
      fun k' => if k' = k.val then (1 : F) else 0).sum)]
  unfold Tables.bytecodeWeighted
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [getElem!_ofFn, Widths.bytecodeChunks_eq, h.widths, ← sum_chunkProduct, ← hW]
  simp only [mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_range, k.isLt, ite_true]
  rfl

end Weighted

end BinaryJoltQed.Exec
