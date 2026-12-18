import BinaryJoltQed.Exec.Fetched
import BinaryJoltQed.Exec.Committed

/-!
# Openings of the fetched, claim and static bytecode tables

The opening functions of `Exec/Defs/Fetched.lean` against `specOpening` of the spec's tables
(`VirtualPolynomial.table`, `StaticPolynomial.table`), under `Inputs.Represents`.
`openFetched_eq` covers the thirteen fetched ids of `fetchedIds`, and `openFetched_of_not_mem`
gives `none` for every other id. `openBytecodeClaim_eq` covers `bytecodeAddressClaim` under
`BytecodeFits`, for folds equal to `ctx.bytecodeFolds`: the folds are a parameter, and whoever
computes them supplies the hypothesis that the array is the five `EvalContext.bytecodeFolds`
values in Rust's `CycleWeight` order (`crates/binary-jolt-verifier/src/ids/relations.rs::CycleWeight`),
which `bytecodeFolds_eq` (`Exec/DerivedFolds.lean`) discharges for the runtime folds.
`openStatic_eq` covers the static bytecode columns under `BytecodeFits`, through `packedBit_eq`,
which makes each packed bit equal to `Protocol.packedSheet`. `openStaticAll_eq` says that entry
`i` of the one-pass evaluator `openStaticAll` is `openStatic` of column `i` at every point; it
needs no `Represents`, only that the bytecode table's indices fit in `USize`.
`openStaticAll_spec` gives the spec's opening under `Represents` and `BytecodeFits`. The claim and
static openings index `eq` tables of up to $2^b$ entries with `USize`, which is why they take
`BytecodeFits`; `Verifier/Fetched.lean` derives it from admission ($b\le24$). Of the supporting
lemmas, `next_testBit` gives the next weight at a Boolean cycle as the `eq` weight of the cycle
before, as `claimWeights` reads it from the router table.
`BooleanTable.extension_ofTwo_sum` is `BooleanTable.extension_ofTwo` (`Exec/Bridge.lean`) at a
point of `m + n` coordinates, as the sum `maskOpening` computes. `cycleClaim_eq` factors the `eq`
weight of a bytecode row over its chunk digits, so `openBytecodeClaim` builds `eq` tables of
$\sum_c 2^{w_c}$ entries. `cycleClaim_eq_of_fits` is the same factorization with a bound on each
chunk's table only; `Exec/Chunks.lean` uses it for the RAM chunks, whose $2^a$ need not fit a
`USize`. `split_entries` splits the `eq` weight of row $q + 2^w r$ into a low and a high table,
as `openStaticAll` weights the rows.
-/

namespace BinaryJoltQed.Exec

open Protocol Tables Layout
open Protocol.BooleanTable (ofOne ofTwo)

/-- The bytecode tables fit `USize` indexing: $2^b<$ `USize.size`. -/
def BytecodeFits (w : ChunkWidths) : Prop := 2 ^ logKBytecode w < USize.size

/-- Rust's bound $b\le24$ (`TrustedProgram.dimension`) gives `BytecodeFits`. -/
theorem bytecodeFits_of_le {w : ChunkWidths} (hb : logKBytecode w ≤ 24) : BytecodeFits w :=
  Nat.lt_of_lt_of_le
    (Nat.lt_of_le_of_lt (Nat.pow_le_pow_right (by norm_num) hb) (by norm_num)) USize.le_size

/-! ## Arrays and sums -/

section Arrays

variable {α : Type}

theorem eq_ofFn_of_size (u : Array α) {n : ℕ} (h : u.size = n) :
    u = Array.ofFn fun i : Fin n => u[i.val]'(h ▸ i.isLt) := by
  subst h
  simp

theorem extract_low_of_size (u : Array α) {m n : ℕ} (h : u.size = m + n) :
    u.extract 0 m = Array.ofFn fun a : Fin m => u[a.val]'(by rw [h]; omega) := by
  apply Array.ext
  · simp [h]
  · intro i _ _
    simp

theorem extract_high_of_size (u : Array α) {m n : ℕ} (h : u.size = m + n) :
    u.extract m u.size = Array.ofFn fun b : Fin n => u[m + b.val]'(by rw [h]; omega) := by
  apply Array.ext
  · simp [h]
  · intro i _ _
    simp

theorem map_fetchRows_getElem {β : Type} [Inhabited β] (inp : Inputs α) (f : FetchedRow → β)
    {j : ℕ} (hj : j < 2 ^ inp.logT) : ((fetchRows inp).map f)[j]! = f (fetchRow inp j) := by
  rw [getElem!_pos _ _ (by simp [fetchRows, hj])]
  simp [fetchRows]

end Arrays

/-! ## Kernels on a point -/

section Points

variable {F : Type} [Field F] [CharP F 2] [Inhabited F]

omit [Inhabited F] in
/-- `BooleanTable.extension_ofTwo` at a point of `m + n` coordinates, low part first, with the
outer `mleAt` written out as its sum. -/
theorem BooleanTable.extension_ofTwo_sum (m n : ℕ) (f : Fin (2 ^ m) → Fin (2 ^ n) → F)
    (u : Fin (m + n) → F) :
    BooleanTable.extension (ofTwo m n f) u =
      ∑ q : Fin (2 ^ m), eq (fun a => u (Fin.castAdd n a)) (bits q) *
        EvalContext.mleAt (fun b => u (Fin.natAdd m b)) (f q) := by
  conv_lhs => rw [← Fin.append_castAdd_natAdd (f := u)]
  rw [BooleanTable.extension_ofTwo]
  rfl

/-- `mleBool` of any Boolean function of the index, at a point of `n` coordinates. -/
theorem mleBool_ofFn {n : ℕ} (hn : 2 ^ n < USize.size) (u : Fin n → F) (g : ℕ → Bool) :
    mleBool (eqTable (Array.ofFn u)) g = EvalContext.mleAt u fun k => ofBool (g k.val) := by
  unfold mleBool EvalContext.mleAt
  rw [boolFrom_eq _ _ _ _ _ (by rw [eqTable_size]; simpa using hn), eqTable_size, zero_add,
    USize.toNat_zero, ← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [zero_add, eqTable_getElem hn u k]
  cases h : g k <;> simp [Tables.ofBool, h]

/-- `maskOpening` is the extension of the two-part table of mask bits. -/
theorem maskOpening_eq {m n : ℕ} (hm : 2 ^ m < USize.size) (hn : 2 ^ n < USize.size)
    (masks : Array UInt64) (u : Array F) (hu : u.size = m + n)
    (T : Fin (2 ^ m) → Fin (2 ^ n) → F)
    (hT : ∀ q j, T q j = ofBool (bitOf masks[j.val]! q.val)) :
    maskOpening m masks u =
      BooleanTable.extension (ofTwo m n T) fun i => u[i.val]'(by rw [hu]; exact i.isLt) := by
  refine Eq.trans ?_
    (BooleanTable.extension_ofTwo_sum m n T
      fun i : Fin (m + n) => u[i.val]'(by rw [hu]; exact i.isLt)).symm
  unfold maskOpening
  rw [extract_low_of_size u hu, extract_high_of_size u hu, sumRange_eq, Finset.sum_range]
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [eqTable_getElem hm, mleBool_ofFn hn]
  congr 2
  funext j
  rw [hT]

end Points

/-! ## Fetched fields -/

/-- The thirteen fetched ids that `openFetched` opens. -/
def fetchedIds : List VirtualPolynomial :=
  [.pc, .imm, .fallThroughPC, .pcPlusImm, .variant, .shiftKind, .accessKind, .keyKind, .branch,
    .store, .rs1Ra, .rs2Ra, .rdWa]

section Fetched

variable {F : Type} [Field F] [CharP F 2] [Inhabited F] {inp : Inputs F} {ctx : EvalContext F}

omit [Inhabited F] in
theorem Inputs.Represents.logT_fits (h : inp.Represents ctx) : 2 ^ ctx.logT < USize.size := by
  have := h.committed_lt
  omega

theorem masked_eq (h : inp.Represents ctx) {m : ℕ} (hm : m ≤ 6) (f : FetchedRow → UInt64)
    (T : Fin (2 ^ m) → Fin (2 ^ ctx.logT) → F)
    (hT : ∀ q j, T q j = ofBool (bitOf (f (fetchRow inp j.val)) q.val)) (u : Array F) :
    (if u.size = m + inp.logT then some (maskOpening m ((fetchRows inp).map f) u) else none) =
      specOpening (some (ofTwo m ctx.logT T)) u := by
  rw [h.logT]
  by_cases hu : u.size = m + ctx.logT
  · rw [ite_eq_left hu, specOpening,
      dite_eq_left (show u.size = (ofTwo m ctx.logT T).arity from hu)]
    congr 1
    refine maskOpening_eq (Nat.lt_of_le_of_lt (Nat.pow_le_pow_right (by norm_num) hm)
      (Nat.lt_of_lt_of_le (by norm_num) USize.le_size)) h.logT_fits _ u hu T fun q j => ?_
    rw [hT, map_fetchRows_getElem inp f (by rw [h.logT]; exact j.isLt)]
  · rw [ite_eq_right hu, specOpening_of_size_ne _ _ hu]

theorem flag_eq (h : inp.Represents ctx) (f : FetchedRow → Bool)
    (T : Fin (2 ^ ctx.logT) → F) (hT : ∀ j, T j = ofBool (f (fetchRow inp j.val)))
    (u : Array F) :
    (if u.size = inp.logT then some (mleBool (eqTable u) fun j => f (fetchRow inp j)) else none) =
      specOpening (some (ofOne ctx.logT T)) u := by
  rw [h.logT]
  by_cases hu : u.size = ctx.logT
  · rw [ite_eq_left hu, specOpening,
      dite_eq_left (show u.size = (ofOne ctx.logT T).arity from hu)]
    congr 1
    have hm := mleBool_ofFn h.logT_fits
      (fun i : Fin ctx.logT => u[i.val]'(by rw [hu]; exact i.isLt))
      fun j => f (fetchRow inp j)
    rw [← eq_ofFn_of_size u hu] at hm
    rw [hm]
    refine Eq.trans ?_
      (BooleanTable.extension_ofOne ctx.logT T
        fun i : Fin ctx.logT => u[i.val]'(by rw [hu]; exact i.isLt)).symm
    congr 1
    funext j
    rw [hT]
  · rw [ite_eq_right hu, specOpening_of_size_ne _ _ hu]

/-- The thirteen fetched openings are the spec's openings. -/
theorem openFetched_eq (h : inp.Represents ctx) {v : VirtualPolynomial} (hv : v ∈ fetchedIds)
    (u : Array F) :
    openFetched inp v u =
      specOpening (VirtualPolynomial.table ctx (inp.committed.toBits ctx.logT) v) u := by
  simp only [fetchedIds, List.mem_cons, List.not_mem_nil, or_false] at hv
  rcases hv with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    simp only [openFetched, VirtualPolynomial.table]
  · refine masked_eq h (by norm_num) _ _ ?_ u
    exact fun q j => fetchRow_pc h q j
  · refine masked_eq h (by norm_num) _ _ ?_ u
    exact fun q j => fetchRow_imm h q j
  · refine masked_eq h (by norm_num) _ _ ?_ u
    exact fun q j => fetchRow_ft h q j
  · refine masked_eq h (by norm_num) _ _ ?_ u
    exact fun q j => fetchRow_pcImm h q j
  · refine masked_eq h (by norm_num) _ _ ?_ u
    exact fun q j => fetchRow_variant h q j
  · refine masked_eq h (by norm_num) _ _ ?_ u
    exact fun q j => fetchRow_shiftKind h q j
  · refine masked_eq h (by norm_num) _ _ ?_ u
    exact fun q j => fetchRow_accessKind h q j
  · refine masked_eq h (by norm_num) _ _ ?_ u
    exact fun q j => fetchRow_keyKind h q j
  · refine flag_eq h _ _ ?_ u
    exact fun j => fetchRow_branch h j
  · refine flag_eq h _ _ ?_ u
    exact fun j => fetchRow_store h j
  · refine masked_eq h (by norm_num) _ _ ?_ u
    exact fun q j => fetchRow_rs1Ra h q j
  · refine masked_eq h (by norm_num) _ _ ?_ u
    exact fun q j => fetchRow_rs2Ra h q j
  · refine masked_eq h (by norm_num) _ _ ?_ u
    exact fun q j => fetchRow_rdWa h q j

omit [CharP F 2] in
/-- `openFetched` opens no other id. -/
theorem openFetched_of_not_mem {v : VirtualPolynomial} (hv : v ∉ fetchedIds) (u : Array F) :
    openFetched inp v u = none := by
  cases v <;> simp_all [fetchedIds, openFetched]

end Fetched

/-! ## The bytecode address claim -/

theorem sum_bytecodeGroup {M : Type} [AddCommMonoid M] (g : BytecodeGroup → M) :
    ∑ e, g e = g .router + g .read + g .value + g .entry + g .next := by
  show ∑ e ∈ {.router, .read, .value, .entry, .next}, g e = _
  simp [add_assoc]

section Claim

variable {F : Type} [Field F] [CharP F 2] [Inhabited F] {inp : Inputs F} {ctx : EvalContext F}

omit [Inhabited F] in
/-- With the second point Boolean, `next x` at `b` is `eq x` at `b - 1`, and zero at `b = 0`:
the identity behind Rust's `shifted_next_weight`. -/
theorem next_testBit : ∀ (n b : ℕ), b < 2 ^ n → ∀ x : Fin n → F,
    next x (fun i => if b.testBit i.val then 1 else 0) =
      if b = 0 then 0 else eq x (fun i => if (b - 1).testBit i.val then 1 else 0)
  | 0, b, hb, x => by
    simp only [pow_zero, Nat.lt_one_iff] at hb
    subst hb
    simp [next]
  | n + 1, b, hb, x => by
    have hsplit : ∀ a : ℕ, (fun i : Fin (n + 1) => if a.testBit i.val then (1 : F) else 0) =
        Fin.cons (if a % 2 = 1 then 1 else 0) (fun i : Fin n => if (a / 2).testBit i.val then
          (1 : F) else 0) := by
      intro a
      funext i
      refine Fin.cases ?_ (fun i => ?_) i
      · simp [Nat.testBit_zero]
      · simp [Nat.testBit_div_two]
    have hb2 : b / 2 < 2 ^ n := by rw [pow_succ] at hb; omega
    have hx : ∀ a : F, 1 + a + 1 = a := fun a => by
      rw [add_right_comm, CharTwo.add_self_eq_zero, zero_add]
    rw [← Fin.cons_self_tail x, hsplit, next_cons, next_testBit n (b / 2) hb2]
    rcases Nat.even_or_odd' b with ⟨m, rfl | rfl⟩
    · rcases Nat.eq_zero_or_pos m with rfl | hm
      · simp
      · have h1 : 2 * m - 1 = 2 * (m - 1) + 1 := by omega
        rw [hsplit, eq_cons, h1]
        simp only [Nat.mul_mod_right, Nat.mul_div_cancel_left _ two_pos,
          Nat.mul_add_mod, Nat.mul_add_div two_pos]
        simp [hm.ne', hx]
    · rw [hsplit, eq_cons]
      simp [Nat.mul_add_div two_pos, CharTwo.add_self_eq_zero]

/-- Entry `j` of the combined cycle weight is $\sum_e h_e E_e(j)$. -/
theorem claimWeights_getElem (h : inp.Represents ctx) {folds : Array F}
    (hf : folds = #[ctx.bytecodeFolds .router, ctx.bytecodeFolds .read, ctx.bytecodeFolds .value,
      ctx.bytecodeFolds .entry, ctx.bytecodeFolds .next]) (j : Fin (2 ^ ctx.logT)) :
    (claimWeights inp folds)[j.val]! =
      ∑ e, ctx.bytecodeFolds e * bytecodeCycleWeight ctx.r₃ ctx.r₄ ctx.r₅ e j := by
  have hj : j.val < 2 ^ inp.logT := by rw [h.logT]; exact j.isLt
  have hn := h.logT_fits
  have hnext := next_testBit ctx.logT j.val j.isLt ctx.r₃
  have hentry := eq_bits (R := F) (⟨0, Nat.two_pow_pos _⟩ : Fin (2 ^ ctx.logT)) j
  have hzero : (bits (⟨0, Nat.two_pow_pos _⟩ : Fin (2 ^ ctx.logT)) : Fin ctx.logT → F) =
      fun _ => 0 := by
    funext i
    simp [bits]
  rw [hzero] at hentry
  unfold claimWeights
  rw [getElem!_pos _ _ (by simpa using hj), Array.getElem_ofFn, sum_bytecodeGroup, hf]
  simp only [h.r₃, h.r₄, h.r₅, eqTable_getElem hn _ j, bytecodeCycleWeight]
  change _ = _ + _ * next ctx.r₃ (fun i => if j.val.testBit i.val then 1 else 0)
  rw [hentry, hnext]
  by_cases h0 : j.val = 0
  · simp [h0, Fin.ext_iff]
  · have hk : j.val - 1 < 2 ^ ctx.logT := by omega
    have he := eqTable_getElem hn ctx.r₃ ⟨j.val - 1, hk⟩
    simp only [h0, ite_false, Fin.ext_iff, Ne.symm h0]
    rw [he]
    simp
    exact Or.inl rfl

/-- $\mathrm{eq}$ of the coordinates `o, …, o + n - 1` of `p` against the bits of `k`. -/
def eqN (p : ℕ → F) (o n k : ℕ) : F :=
  ∏ i ∈ Finset.range n, (1 + p (o + i) + if k.testBit i then 1 else 0)

omit [CharP F 2] [Inhabited F] in
/-- The `eq` weight of `v + 2^w r` splits into its low `w` and its high `n` bits. -/
theorem eqN_split (p : ℕ → F) (o w n : ℕ) {v : ℕ} (hv : v < 2 ^ w) (r : ℕ) :
    eqN p o (w + n) (v + 2 ^ w * r) = eqN p o w v * eqN p (o + w) n r := by
  unfold eqN
  rw [Finset.prod_range_add]
  congr 1
  · refine Finset.prod_congr rfl fun i hi => ?_
    have hb : (2 ^ w * r + v).testBit i = v.testBit i := by
      rw [Nat.testBit_two_pow_mul_add _ hv]
      simp [Finset.mem_range.mp hi]
    rw [add_comm v, hb]
  · refine Finset.prod_congr rfl fun i _ => ?_
    have hb : (2 ^ w * r + v).testBit (w + i) = r.testBit i := by
      rw [Nat.testBit_two_pow_mul_add _ hv]
      simp
    rw [add_comm v, hb, ← add_assoc o w i]

omit [CharP F 2] [Inhabited F] in
/-- `eq` against the bits of `k` is `eqN` of coordinates that agree with `x` from `o` on. -/
theorem eq_eqN {n : ℕ} (x : Fin n → F) (o : ℕ) (p : ℕ → F) (hp : ∀ i : Fin n, p (o + i.val) = x i)
    (k : Fin (2 ^ n)) :
    eq x (bits k) = eqN p o n k.val := by
  unfold eq eqN bits
  rw [← Fin.prod_univ_eq_prod_range]
  exact Finset.prod_congr rfl fun i _ => by rw [hp]

omit [Field F] [CharP F 2] in
theorem extract_eq_ofFn (u : Array F) {o w : ℕ} (ho : o + w ≤ u.size) :
    u.extract o (o + w) = Array.ofFn fun i : Fin w => u[o + i.val]! := by
  apply Array.ext
  · simp; omega
  · intro i _ h2
    simp only [Array.size_ofFn] at h2
    simp only [Array.getElem_extract, Array.getElem_ofFn]
    rw [getElem!_pos u (o + i) (by omega)]

/-- Entry `v` of the `eq` table of the coordinates `o, …, o + w - 1` of `u`. -/
theorem eqTable_extract_getElem (u : Array F) {o w : ℕ} (ho : o + w ≤ u.size)
    (hw : 2 ^ w < USize.size) {v : ℕ} (hv : v < 2 ^ w) :
    (eqTable (u.extract o (o + w)))[v]! = eqN (fun i => u[i]!) o w v := by
  rw [extract_eq_ofFn u ho, eqTable_getElem hw _ ⟨v, hv⟩, eq_eqN _ o _ fun _ => rfl]

/-- `mleBool` on the `eq` table of the coordinates `o, …, o + w - 1` of `u`. -/
theorem mleBool_extract (u : Array F) {o w : ℕ} (ho : o + w ≤ u.size) (hw : 2 ^ w < USize.size)
    (g : ℕ → Bool) :
    mleBool (eqTable (u.extract o (o + w))) g =
      ∑ v ∈ Finset.range (2 ^ w), eqN (fun i => u[i]!) o w v * ofBool (g v) := by
  rw [extract_eq_ofFn u ho, mleBool_ofFn hw, EvalContext.mleAt,
    ← Fin.sum_univ_eq_sum_range (fun v => eqN (fun i => u[i]!) o w v * ofBool (g v))]
  exact Finset.sum_congr rfl fun k _ => by
    rw [eq_eqN _ o (fun i => u[i]!) (fun _ => rfl)]

/-- The chunk factorisation at cycle `j`, with a bound on each chunk's `eq` table only:
`cycleClaim` is $\sum_k \mathrm{eq}(u_{[o,o+n)},k)\prod_c e_{c,k^{(c)}}[j]$ for $n=\sum_c w_c$.
Each table has $2^{w_c}$ entries, so $2^n$ itself need not fit a `USize`. -/
theorem cycleClaim_eq_of_fits (c : Committed) {logT : ℕ} (j : Fin (2 ^ logT)) (u : Array F) :
    ∀ (cs : List (ℕ × ℕ)) (o : ℕ), o + (cs.map Prod.snd).sum ≤ u.size →
      (∀ p ∈ cs, 2 ^ p.2 < USize.size) →
      cycleClaim c j (chunkTables u cs o) =
        ∑ k ∈ Finset.range (2 ^ (cs.map Prod.snd).sum),
          eqN (fun i => u[i]!) o (cs.map Prod.snd).sum k *
            chunkProduct (c.toBits logT : Fin (2 ^ logT) → Fin 256 → F) cs k j
  | [], o, _, _ => by simp [cycleClaim, chunkTables, chunkProduct, eqN]
  | (s, w) :: cs, o, ho, hfit => by
    simp only [List.map_cons, List.sum_cons] at ho ⊢
    have hw : 2 ^ w < USize.size := hfit (s, w) (by simp)
    rw [chunkTables, cycleClaim, mleBool_extract u (by omega) hw,
      cycleClaim_eq_of_fits c j u cs (o + w) (by omega) (fun p hp => hfit p (by simp [hp])),
      pow_add, sum_range_mul, Finset.sum_mul_sum, Finset.sum_comm]
    refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun v hv => ?_
    have hv := Finset.mem_range.mp hv
    have hp : 0 < 2 ^ w := Nat.two_pow_pos w
    rw [eqN_split _ _ _ _ hv, chunkProduct, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hv,
      Nat.add_mul_div_left _ _ hp, Nat.div_eq_of_lt hv, zero_add, restoredEntry_toBits]
    ring

/-- The chunk factorisation at cycle `j`: `cycleClaim` is
$\sum_k \mathrm{eq}(u_{[o,o+b)},k)\prod_c e_{c,k^{(c)}}[j]$. -/
theorem cycleClaim_eq (c : Committed) {logT : ℕ} (j : Fin (2 ^ logT)) (u : Array F) :
    ∀ (cs : List (ℕ × ℕ)) (o : ℕ), o + (cs.map Prod.snd).sum ≤ u.size →
      2 ^ (cs.map Prod.snd).sum < USize.size →
      cycleClaim c j (chunkTables u cs o) =
        ∑ k ∈ Finset.range (2 ^ (cs.map Prod.snd).sum),
          eqN (fun i => u[i]!) o (cs.map Prod.snd).sum k *
            chunkProduct (c.toBits logT : Fin (2 ^ logT) → Fin 256 → F) cs k j :=
  fun cs o ho hfit => cycleClaim_eq_of_fits c j u cs o ho fun p hp =>
    Nat.lt_of_le_of_lt (Nat.pow_le_pow_right (by norm_num)
      (List.le_sum_of_mem (List.mem_map_of_mem hp))) hfit

/-- The opening of the bytecode address claim is the spec's, for the five public folds in
`CycleWeight` order (`crates/binary-jolt-verifier/src/ids/relations.rs::CycleWeight`). The fold producer
supplies `hf`: the array it passes is the five `EvalContext.bytecodeFolds` values, in that order. -/
theorem openBytecodeClaim_eq (h : inp.Represents ctx) (hb : BytecodeFits ctx.widths)
    {folds : Array F}
    (hf : folds = #[ctx.bytecodeFolds .router, ctx.bytecodeFolds .read, ctx.bytecodeFolds .value,
      ctx.bytecodeFolds .entry, ctx.bytecodeFolds .next]) (u : Array F) :
    openBytecodeClaim inp folds u =
      specOpening (VirtualPolynomial.table ctx (inp.committed.toBits ctx.logT)
        .bytecodeAddressClaim) u := by
  have hlog : inp.widths.logKBytecode = logKBytecode ctx.widths := by rw [← h.widths]; rfl
  have h5 : folds.size = 5 := by rw [hf]; rfl
  have hr₃ : inp.points.r₃.size = inp.logT := by rw [h.r₃, Array.size_ofFn, h.logT]
  have hr₄ : inp.points.r₄.size = inp.logT := by rw [h.r₄, Array.size_ofFn, h.logT]
  have hr₅ : inp.points.r₅.size = inp.logT := by rw [h.r₅, Array.size_ofFn, h.logT]
  have hcs : inp.widths.bytecodeChunks = Layout.bytecodeChunks ctx.widths := by
    rw [Widths.bytecodeChunks_eq, h.widths]
  have hsum : ((Layout.bytecodeChunks ctx.widths).map Prod.snd).sum = logKBytecode ctx.widths := by
    rw [map_snd_bytecodeChunks]
    rfl
  simp only [VirtualPolynomial.table]
  unfold openBytecodeClaim
  rw [hlog]
  by_cases hu : u.size = logKBytecode ctx.widths
  · rw [ite_eq_left ⟨hu, h5, hr₃, hr₄, hr₅⟩, specOpening,
      dite_eq_left (show u.size = (ofOne (logKBytecode ctx.widths) _).arity from hu)]
    congr 1
    refine Eq.trans ?_ (BooleanTable.extension_ofOne _ _
      fun i : Fin (logKBytecode ctx.widths) => u[i.val]'(by rw [hu]; exact i.isLt)).symm
    unfold claimSum EvalContext.mleAt
    rw [sumRange_eq, h.logT, Finset.sum_range]
    simp only [hcs]
    have hk : ∀ j : Fin (2 ^ ctx.logT),
        cycleClaim inp.committed j.val (chunkTables u (Layout.bytecodeChunks ctx.widths) 0) =
          ∑ k : Fin (2 ^ logKBytecode ctx.widths),
            eq (fun i : Fin (logKBytecode ctx.widths) => u[i.val]'(by rw [hu]; exact i.isLt))
              (bits k) * bcRa ctx.widths (inp.committed.toBits ctx.logT) k j := by
      intro j
      rw [cycleClaim_eq inp.committed j u _ 0 (by rw [hsum, hu]; omega) (by rw [hsum]; exact hb)]
      rw [← Fin.sum_univ_eq_sum_range (fun k => eqN (fun i => u[i]!) 0
        ((Layout.bytecodeChunks ctx.widths).map Prod.snd).sum k *
          chunkProduct (inp.committed.toBits ctx.logT : Fin (2 ^ ctx.logT) → Fin 256 → F)
            (Layout.bytecodeChunks ctx.widths) k j)]
      rw [hsum]
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [eq_eqN _ 0 (fun i => u[i]!)
        (fun i => by rw [zero_add, getElem!_pos u i.val (by rw [hu]; exact i.isLt)])]
      rfl
    simp only [hk, claimWeights_getElem h hf, Tables.bytecodeAddressClaim,
      Tables.bytecodeWeighted, Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun e _ => ?_
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  · rw [ite_eq_right fun hc => hu hc.1, specOpening_of_size_ne _ _ hu]

end Claim

/-! ## Static bytecode columns -/

theorem accessMask_testBit :
    ∀ q : Fin 64, accessMask.toNat.testBit q.val = (variantAt q.val).any hasAccess := by
  decide

theorem bne_zero_iff (V M : UInt64) :
    (V &&& M != 0) = (List.finRange 64).any fun q => V.toNat.testBit q && M.toNat.testBit q := by
  rw [Bool.eq_iff_iff]
  simp only [bne_iff_ne, ne_eq, List.any_eq_true, List.mem_finRange, true_and, Bool.and_eq_true]
  constructor
  · intro hne
    by_contra hall
    apply hne
    apply UInt64.toNat_inj.mp
    apply Nat.eq_of_testBit_eq
    intro i
    rw [UInt64.toNat_and, Nat.testBit_and, UInt64.toNat_zero, Nat.zero_testBit]
    by_cases hi : i < 64
    · by_contra hb
      exact hall ⟨⟨i, hi⟩, by simpa using hb⟩
    · rw [Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le V.toNat_lt (Nat.pow_le_pow_right (by norm_num)
        (by omega))), Bool.false_and]
  · rintro ⟨q, hV, hM⟩ h0
    have := congrArg (fun x : UInt64 => x.toNat.testBit q) h0
    simp only [UInt64.toNat_and, Nat.testBit_and, hV, hM, UInt64.toNat_zero, Nat.zero_testBit,
      Bool.and_self] at this
    exact absurd this (by decide)

theorem rowAccess_toRows (d : PublicData) {a b : ℕ} (k : Fin (2 ^ b)) :
    rowAccess (d.toRows a b) k = (d.variant.getD k.val 0 &&& accessMask != 0) := by
  rw [bne_zero_iff, rowAccess_eq]
  show (List.finRange 64).any _ = _
  congr 1
  funext q
  rw [PublicData.variant_toRows, bitOf_eq_testBit _ _ q.isLt, accessMask_testBit q]

theorem highWordOf_toBitVec (w : UInt64) : (highWordOf w).toBitVec = highWord w.toBitVec := by
  simp [highWordOf, highWord]

theorem beq_toBitVec (x y : UInt32) : (x == y) = (x.toBitVec == y.toBitVec) := by
  rw [Bool.eq_iff_iff]
  simp [UInt32.toBitVec_inj]

theorem upper_beq (imm lowestAddress : UInt64) :
    (highWordOf imm == highWordOf (0 - 2048 - lowestAddress) + 1) =
      (highWord imm.toBitVec == upperWord lowestAddress.toBitVec + 1#32) := by
  rw [beq_toBitVec, UInt32.toBitVec_add, highWordOf_toBitVec, highWordOf_toBitVec,
    UInt64.toBitVec_sub, UInt64.toBitVec_sub]
  rfl

theorem window_beq (pcImm pcBase : UInt64) (d : ℕ) :
    (highWordOf pcImm == highWordOf pcBase - 1 + d.toUInt32) =
      (highWord pcImm.toBitVec == pcWindow pcBase.toBitVec d) := by
  rw [beq_toBitVec, UInt32.toBitVec_add, UInt32.toBitVec_sub, highWordOf_toBitVec,
    highWordOf_toBitVec]
  rfl

/-- `packedBit` reads lane `y` of the packed sheet of the bridged public rows. -/
theorem packedBit_toRows (lowestAddress : UInt64) (d : PublicData) {a b : ℕ} (k : Fin (2 ^ b))
    (y : Fin 256) :
    packedBit lowestAddress d k.val y.val =
      packedSheet lowestAddress.toBitVec (d.toRows a b) k y := by
  unfold packedBit packedRow PackedRow.lane
  rw [packedSheet_eq, PublicData.valid_toRows, rowAccess_toRows]
  dsimp only
  refine congrArg (flagOf (d.flags.getD k.val 0) 2 && ·) ?_
  have hy := y.isLt
  by_cases h1 : y.val < 45
  · rw [ite_eq_left h1, dite_eq_left h1, PublicData.variant_toRows]
  by_cases h2 : y.val < 76
  · rw [ite_eq_right h1, dite_eq_right h1, ite_eq_left h2, dite_eq_left h2,
      PublicData.rs1Ra_toRows]
  rw [ite_eq_right h1, dite_eq_right h1, ite_eq_right h2, dite_eq_right h2]
  by_cases h3 : y.val < 107
  · rw [ite_eq_left h3, dite_eq_left h3, PublicData.rs2Ra_toRows]
  rw [ite_eq_right h3, dite_eq_right h3]
  by_cases h4 : y.val < 138
  · rw [ite_eq_left h4, dite_eq_left h4, PublicData.rdWa_toRows]
  rw [ite_eq_right h4, dite_eq_right h4]
  by_cases h5 : y.val < 170
  · rw [ite_eq_left h5, ite_eq_left h5]
    exact bitOf_eq_getLsbD _ _ (by omega)
  rw [ite_eq_right h5, ite_eq_right h5]
  by_cases h6 : y.val = 170
  · rw [ite_eq_left h6, ite_eq_left h6, bitOf_eq_getLsbD _ _ (by norm_num)]
    rfl
  rw [ite_eq_right h6, ite_eq_right h6]
  by_cases h7 : y.val = 171
  · rw [ite_eq_left h7, ite_eq_left h7, upper_beq]
    rfl
  rw [ite_eq_right h7, ite_eq_right h7]
  by_cases h8 : y.val < 204
  · rw [ite_eq_left h8, ite_eq_left h8]
    exact bitOf_eq_getLsbD _ _ (by omega)
  rw [ite_eq_right h8, ite_eq_right h8]
  by_cases h9 : y.val < 207
  · rw [ite_eq_left h9, ite_eq_left h9, window_beq]
    rfl
  rw [ite_eq_right h9, ite_eq_right h9]

variable {F : Type} [Field F] [CharP F 2] [Inhabited F] {inp : Inputs F} {ctx : EvalContext F}

omit [Inhabited F] in
/-- Under `Represents`, `packedBit` is the spec's packed sheet. -/
theorem packedBit_eq (h : inp.Represents ctx) (k : Fin (2 ^ logKBytecode ctx.widths))
    (y : Fin 256) :
    packedBit inp.lowestAddress inp.pub k.val y.val =
      packedSheet ctx.lowestAddress ctx.pub k y := by
  rw [← h.pub, ← h.lowestAddress]
  exact packedBit_toRows _ _ k y

/-- The static openings are the spec's: the packed bytecode columns below 256, `none` past 256
and for the image columns. -/
theorem openStatic_eq (h : inp.Represents ctx) (hb : BytecodeFits ctx.widths)
    (s : StaticPolynomial) (u : Array F) :
    openStatic inp s u = specOpening (StaticPolynomial.table ctx s) u := by
  have hlog : inp.widths.logKBytecode = logKBytecode ctx.widths := by rw [← h.widths]; rfl
  cases s with
  | imageColumn i => rfl
  | bytecodeColumn i =>
    simp only [openStatic, StaticPolynomial.table, hlog]
    by_cases hi : i < 256
    · rw [dite_eq_left hi]
      by_cases hu : u.size = logKBytecode ctx.widths
      · rw [ite_eq_left ⟨hi, hu⟩, specOpening,
          dite_eq_left (show u.size = (ofOne (logKBytecode ctx.widths) _).arity from hu)]
        congr 1
        have hm := mleBool_ofFn hb
          (fun j : Fin (logKBytecode ctx.widths) => u[j.val]'(by rw [hu]; exact j.isLt))
          fun k => packedBit inp.lowestAddress inp.pub k i
        rw [← eq_ofFn_of_size u hu] at hm
        rw [hm]
        refine Eq.trans ?_ (BooleanTable.extension_ofOne _ _
          fun j : Fin (logKBytecode ctx.widths) => u[j.val]'(by rw [hu]; exact j.isLt)).symm
        congr 1
        funext k
        rw [packedBit_eq h k ⟨i, hi⟩]
      · rw [ite_eq_right (fun h' => hu h'.2), specOpening_of_size_ne _ _ hu]
    · rw [ite_eq_right (fun h' => hi h'.1), dite_eq_right hi, specOpening_none]

/-! ## All static columns in one pass -/

section StaticAll

omit [CharP F 2] [Inhabited F] in
theorem size_addAt (a : Array F) (y : ℕ) (v : F) : (addAt a y v).size = a.size :=
  Array.size_modify

omit [CharP F 2] in
theorem addAt_getElem! (a : Array F) (y : ℕ) (v : F) {z : ℕ} (hz : z < a.size) :
    (addAt a y v)[z]! = a[z]! + if y = z then v else 0 := by
  unfold addAt
  rw [getElem!_pos (a.modify y (· + v)) z (by rw [Array.size_modify]; exact hz),
    getElem!_pos a z hz, Array.getElem_modify]
  split <;> simp

omit [CharP F 2] in
/-- A fold over `0, …, n - 1` of steps that keep the size and add `g x z` to entry `z`. -/
theorem foldl_entries (step : ℕ → Array F → Array F) (g : ℕ → ℕ → F)
    (hs : ∀ x acc, (step x acc).size = acc.size)
    (hg : ∀ x acc z, z < acc.size → (step x acc)[z]! = acc[z]! + g x z) (a : Array F) :
    ∀ n, ((List.range n).foldl (fun acc x => step x acc) a).size = a.size ∧
      ∀ z < a.size, ((List.range n).foldl (fun acc x => step x acc) a)[z]! =
        a[z]! + ∑ x ∈ Finset.range n, g x z
  | 0 => by simp
  | n + 1 => by
    obtain ⟨hsz, hz⟩ := foldl_entries step g hs hg a n
    simp only [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
    refine ⟨by rw [hs, hsz], fun z hza => ?_⟩
    rw [hg _ _ _ (by rw [hsz]; exact hza), hz z hza, Finset.sum_range_succ, add_assoc]

theorem packedBit_of_ge (lowestAddress : UInt64) (d : PublicData) (k : ℕ) {y : ℕ} (hy : 207 ≤ y) :
    packedBit lowestAddress d k y = false := by
  unfold packedBit PackedRow.lane
  simp [show ¬y < 45 by omega, show ¬y < 76 by omega, show ¬y < 107 by omega,
    show ¬y < 138 by omega, show ¬y < 170 by omega, show y ≠ 170 by omega,
    show y ≠ 171 by omega, show ¬y < 204 by omega, show ¬y < 207 by omega]

theorem packedBit_eq_lane (lowestAddress : UInt64) (d : PublicData) (k y : ℕ) :
    packedBit lowestAddress d k y =
      ((packedRow lowestAddress d k).valid && (packedRow lowestAddress d k).lane y) :=
  rfl

omit [CharP F 2] in
theorem addRow_entries (lowestAddress : UInt64) (d : PublicData) (k : ℕ) (w : F) (acc : Array F) :
    (addRow lowestAddress d k w acc).size = acc.size ∧
      ∀ z < acc.size,
        (addRow lowestAddress d k w acc)[z]! =
          acc[z]! + w * ofBool (packedBit lowestAddress d k z) := by
  unfold addRow
  dsimp only
  simp only [packedBit_eq_lane]
  cases hv : (packedRow lowestAddress d k).valid
  · simp [Tables.ofBool]
  have hge : ∀ z, 207 ≤ z → (packedRow lowestAddress d k).lane z = false := fun z hz => by
    simpa [packedBit_eq_lane, hv] using packedBit_of_ge lowestAddress d k hz
  set row := packedRow lowestAddress d k
  have h := foldl_entries (fun y acc => if row.lane y then addAt acc y w else acc)
    (fun y z => if row.lane y ∧ y = z then w else 0)
    (fun y acc => by split <;> simp [size_addAt])
    (fun y acc z hz => by
      by_cases hb : row.lane y
      · simp only [hb, ite_true, true_and]
        exact addAt_getElem! acc y w hz
      · simp [hb]) acc 207
  simp only [ite_true, Bool.true_and]
  refine ⟨h.1, fun z hz => ?_⟩
  rw [h.2 z hz]
  congr 1
  by_cases h207 : z < 207
  · rw [Finset.sum_eq_single z (fun y _ hy => by simp [hy])
      (fun hz' => absurd (Finset.mem_range.mpr h207) hz')]
    cases row.lane z <;> simp [Tables.ofBool]
  · rw [hge z (by omega), Finset.sum_eq_zero fun y hy => by
      have := Finset.mem_range.mp hy
      simp [show y ≠ z by omega]]
    simp [Tables.ofBool]

omit [CharP F 2] in
theorem lowBlock_entries (lowestAddress : UInt64) (d : PublicData) (eL : Array F) (lo r : ℕ) :
    (lowBlock lowestAddress d eL lo r).size = 256 ∧
      ∀ z < 256, (lowBlock lowestAddress d eL lo r)[z]! =
        ∑ q ∈ Finset.range (2 ^ lo), eL[q]! *
          ofBool (packedBit lowestAddress d (q + 2 ^ lo * r) z) := by
  have h := foldl_entries (fun q acc => addRow lowestAddress d (q + 2 ^ lo * r) eL[q]! acc)
    (fun q z => eL[q]! * ofBool (packedBit lowestAddress d (q + 2 ^ lo * r) z))
    (fun q acc => (addRow_entries _ _ _ _ acc).1)
    (fun q acc => (addRow_entries _ _ _ _ acc).2) (Array.replicate 256 0) (2 ^ lo)
  refine ⟨by rw [lowBlock, h.1, Array.size_replicate], fun z hz => ?_⟩
  rw [lowBlock, h.2 z (by simpa using hz),
    getElem!_pos (Array.replicate 256 (0 : F)) z (by simpa using hz), Array.getElem_replicate,
    zero_add]

omit [CharP F 2] in
theorem addLanes_entries (c : ℕ → F) (tot : Array F) :
    ((List.range 256).foldl (fun tot y => addAt tot y (c y)) tot).size = tot.size ∧
      ∀ z < tot.size, ((List.range 256).foldl (fun tot y => addAt tot y (c y)) tot)[z]! =
        tot[z]! + if z < 256 then c z else 0 := by
  have h := foldl_entries (fun y tot => addAt tot y (c y)) (fun y z => if y = z then c y else 0)
    (fun y tot => size_addAt _ _ _) (fun y tot z hz => addAt_getElem! tot y (c y) hz) tot 256
  refine ⟨h.1, fun z hz => ?_⟩
  rw [h.2 z hz, Finset.sum_ite_eq' (Finset.range 256) z c]
  simp only [Finset.mem_range]

omit [CharP F 2] in
theorem staticColumns_entries (lowestAddress : UInt64) (d : PublicData) (eL eH : Array F)
    (lo hi : ℕ) :
    (staticColumns lowestAddress d eL eH lo hi).size = 256 ∧
      ∀ z < 256, (staticColumns lowestAddress d eL eH lo hi)[z]! =
        ∑ r ∈ Finset.range (2 ^ hi), eH[r]! *
          ∑ q ∈ Finset.range (2 ^ lo), eL[q]! *
            ofBool (packedBit lowestAddress d (q + 2 ^ lo * r) z) := by
  have h := foldl_entries
    (fun r tot => (List.range 256).foldl
      (fun tot y => addAt tot y (eH[r]! * (lowBlock lowestAddress d eL lo r)[y]!)) tot)
    (fun r z => if z < 256 then eH[r]! * (lowBlock lowestAddress d eL lo r)[z]! else 0)
    (fun r tot => (addLanes_entries _ tot).1) (fun r tot => (addLanes_entries _ tot).2)
    (Array.replicate 256 0) (2 ^ hi)
  unfold staticColumns
  refine ⟨by rw [h.1, Array.size_replicate], fun z hz => ?_⟩
  rw [h.2 z (by simpa using hz), getElem!_pos (Array.replicate 256 (0 : F)) z (by simpa using hz),
    Array.getElem_replicate, zero_add]
  refine Finset.sum_congr rfl fun r _ => ?_
  rw [ite_eq_left hz, (lowBlock_entries lowestAddress d eL lo r).2 z hz]

/-- The split sum: weighting row $q + 2^w r$ by the low and high `eq` tables of `u` is weighting
row $k$ by $\mathrm{eq}(u, k)$. -/
theorem split_entries (u : Array F) {w n : ℕ} (hs : w + n = u.size)
    (hfit : 2 ^ (w + n) < USize.size) (g : ℕ → Bool) :
    ∑ r ∈ Finset.range (2 ^ n), (eqTable (u.extract w (w + n)))[r]! *
        ∑ q ∈ Finset.range (2 ^ w), (eqTable (u.extract 0 w))[q]! * ofBool (g (q + 2 ^ w * r)) =
      ∑ k ∈ Finset.range (2 ^ (w + n)), eqN (fun i => u[i]!) 0 (w + n) k * ofBool (g k) := by
  have hw : 2 ^ w < USize.size :=
    Nat.lt_of_le_of_lt (Nat.pow_le_pow_right (by norm_num) (by omega)) hfit
  have hn : 2 ^ n < USize.size :=
    Nat.lt_of_le_of_lt (Nat.pow_le_pow_right (by norm_num) (by omega)) hfit
  have hL := fun q (hq : q < 2 ^ w) =>
    eqTable_extract_getElem u (o := 0) (w := w) (by omega) hw hq
  simp only [Nat.zero_add] at hL
  rw [pow_add, sum_range_mul]
  refine Finset.sum_congr rfl fun r hr => ?_
  rw [eqTable_extract_getElem u (by omega) hn (Finset.mem_range.mp hr), Finset.mul_sum]
  refine Finset.sum_congr rfl fun q hq => ?_
  rw [hL q (Finset.mem_range.mp hq), eqN_split _ _ _ _ (Finset.mem_range.mp hq), Nat.zero_add]
  ring

/-- Entry `i` of `openStaticAll` is `openStatic` of column `i`, at every point. -/
theorem openStaticAll_eq (inp : Inputs F) (hb : 2 ^ inp.widths.logKBytecode < USize.size)
    (u : Array F) {i : ℕ} (hi : i < 256) :
    (openStaticAll inp u).map (·[i]!) = openStatic inp (.bytecodeColumn i) u := by
  unfold openStaticAll
  simp only [openStatic]
  by_cases hu : u.size = inp.widths.logKBytecode
  · rw [ite_eq_left hu, ite_eq_left ⟨hi, hu⟩]
    rw [Option.map_some]
    congr 1
    have hs : u.size / 2 + (u.size - u.size / 2) = u.size := by omega
    have hsplit := split_entries u (w := u.size / 2) (n := u.size - u.size / 2) hs
      (by rw [hs, hu]; exact hb) fun k => packedBit inp.lowestAddress inp.pub k i
    rw [hs] at hsplit
    have hfull := mleBool_extract u (o := 0) (w := u.size) (by omega) (by rw [hu]; exact hb)
      fun k => packedBit inp.lowestAddress inp.pub k i
    simp only [Nat.zero_add, Array.extract_eq_self_of_le (Nat.le_refl u.size)] at hfull
    rw [(staticColumns_entries _ _ _ _ _ _).2 i hi, hsplit, hfull]
  · rw [ite_eq_right hu, ite_eq_right fun h' : i < 256 ∧ _ => hu h'.2, Option.map_none]

omit [CharP F 2] in
/-- `openStaticAll` gives 256 values. -/
theorem openStaticAll_size (inp : Inputs F) (u : Array F) {a : Array F}
    (ha : openStaticAll inp u = some a) : a.size = 256 := by
  unfold openStaticAll at ha
  split at ha
  · cases ha
    exact (staticColumns_entries _ _ _ _ _ _).1
  · cases ha

/-- Under `Represents`, entry `i` of `openStaticAll` is the spec's opening of static column `i`. -/
theorem openStaticAll_spec (h : inp.Represents ctx)
    (hb : BytecodeFits ctx.widths) (u : Array F) (i : Fin 256) :
    (openStaticAll inp u).map (·[i.val]!) =
      specOpening (StaticPolynomial.table ctx (.bytecodeColumn i.val)) u := by
  have hlog : inp.widths.logKBytecode = logKBytecode ctx.widths := by rw [← h.widths]; rfl
  rw [openStaticAll_eq inp (by rw [hlog]; exact hb) u i.isLt, openStatic_eq h hb]

end StaticAll

end BinaryJoltQed.Exec
