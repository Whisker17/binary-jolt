import BinaryJoltQed.Exec.States
import BinaryJoltQed.Exec.SparseIo

/-!
# The state openings

The openings of `openStates` (`Exec/Defs/States.lean`) at the scan result `scan inp`, against
`specOpening` of the spec's tables, under `Inputs.Represents`. `openStates_eq` covers every id
of `stateIds`: `rs1Value`, `rs2Value`, `rdPreValue`, `ramReadValue`, `nextPC`, `registersVal`,
`ramVal` and `ramFinal`; `openStates_of_not_mem` gives `none` for every other id. The proofs
go through `BooleanTable.extension_ofThree` (a three-part table extends part by part, as
`BooleanTable.extension_ofTwo` does for two parts), `prefixDot_eq` (the prefix-sum dot product
of `prefixDot` as a sum) and `mleAt_prefix` (the extension of a three-part table whose last part
is a prefix sum over the cycles, as `prefixDot` computes it), with `specOpening_ofThree` and
`specOpening_ofTwo` (`specOpening` of a two- or three-part table at a point of the right length,
part by part) and `openRegVal_eq`, `openRamVal_eq` and `openRamFinal_eq` (the openings of
`registersVal`, `ramVal` and `ramFinal`). The folds over the $2^a$ RAM words use
`mle_eq_mleAt`, whose `USize` bound follows from $a \le 32$ (`EvalContext.ram_fits`).
-/

namespace BinaryJoltQed.Exec

open Protocol Tables Layout
open Protocol.BooleanTable (ofTwo ofThree)

/-! ## Three-part tables -/

section Three

variable {F : Type} [Field F] [CharP F 2]

/-- The extension of a three-part table at `(x, p, r)`, part by part. -/
theorem BooleanTable.extension_ofThree {m n k : ℕ}
    (f : Fin (2 ^ m) → Fin (2 ^ n) → Fin (2 ^ k) → F) (x : Fin m → F) (p : Fin n → F)
    (r : Fin k → F) :
    BooleanTable.extension (ofThree m n k f) (Fin.append (Fin.append x p) r) =
      EvalContext.mleAt x fun a => EvalContext.mleAt p fun q => EvalContext.mleAt r (f a q) := by
  have h2 := BooleanTable.extension_ofTwo (m := m + n) (n := k)
    (fun q j =>
      f (Protocol.BooleanTable.index (Protocol.BooleanTable.low (finFunctionFinEquiv.symm q)))
        (Protocol.BooleanTable.index (Protocol.BooleanTable.high (finFunctionFinEquiv.symm q))) j)
    (Fin.append x p) r
  rw [← BooleanTable.extension_ofTwo (fun a q => EvalContext.mleAt r (f a q)) x p]
  refine Eq.trans ?_ (h2.trans rfl)
  show EvalContext.mleAt (n := m + n + k) (Fin.append (Fin.append x p) r) _ =
    EvalContext.mleAt (n := m + n + k) (Fin.append (Fin.append x p) r) _
  congr 1
  funext q
  simp only [ofThree, ofTwo, Protocol.BooleanTable.index, Equiv.symm_apply_apply]
  rfl

omit [Field F] [CharP F 2] in
/-- The point of a three-part table of `A`, 6 and `logT` coordinates, read from `u`. -/
theorem append_three {A logT : ℕ} (u : Array F) (hu : u.size = A + 6 + logT) :
    (fun i : Fin (A + 6 + logT) => u[i.val]'(by rw [hu]; exact i.isLt)) =
      Fin.append (Fin.append (fun a : Fin A => u[a.val]'(by have := a.isLt; omega))
        (fun b : Fin 6 => u[A + b.val]'(by have := b.isLt; omega)))
        (fun c : Fin logT => u[A + 6 + c.val]'(by have := c.isLt; omega)) := by
  funext i
  refine Fin.addCases (fun ab => ?_) (fun c => ?_) i
  · refine Fin.addCases (fun a => ?_) (fun b => ?_) ab
    · simp only [Fin.append_left]
      rfl
    · simp only [Fin.append_left, Fin.append_right]
      rfl
  · simp only [Fin.append_right]
    rfl

theorem extract_mid {α : Type} (u : Array α) {o w : ℕ} (ho : o + w ≤ u.size) :
    u.extract o (o + w) = Array.ofFn fun i : Fin w => u[o + i.val]'(by have := i.isLt; omega) := by
  apply Array.ext
  · simp
    omega
  · intro i _ _
    simp

end Three

/-! ## Prefix sums over the cycles -/

section Prefix

variable {R : Type} [CommRing R] [Inhabited R]

/-- The prefix-sum dot product of `prefixDot`, as a sum. -/
theorem prefixDot_eq (e : Array R) (w : ℕ → R) :
    ∀ n j acc tot, prefixDot e w n j acc tot =
      tot + ∑ m ∈ Finset.range n, e[j + m]! * (acc + ∑ l ∈ Finset.range m, w (j + l))
  | 0, j, acc, tot => by simp [prefixDot]
  | n + 1, j, acc, tot => by
    rw [prefixDot, prefixDot_eq e w n (j + 1), Finset.sum_range_succ' _ n]
    simp only [add_zero, Finset.sum_range_zero]
    have hs : ∑ m ∈ Finset.range n,
        e[j + 1 + m]! * (acc + w j + ∑ l ∈ Finset.range m, w (j + 1 + l)) =
          ∑ m ∈ Finset.range n, e[j + (m + 1)]! * (acc + ∑ l ∈ Finset.range (m + 1), w (j + l)) :=
      Finset.sum_congr rfl fun m _ => by
        rw [Finset.sum_range_succ', add_zero, show j + 1 + m = j + (m + 1) by omega]
        rw [Finset.sum_congr rfl fun l _ =>
          show w (j + (l + 1)) = w (j + 1 + l) by rw [show j + (l + 1) = j + 1 + l by omega]]
        ring
    rw [hs]
    ring

/-- The dot product of `cycleDot`, as a sum. -/
theorem cycleDot_eq (e : Array R) (v : ℕ → R) :
    ∀ n j tot, cycleDot e v n j tot = tot + ∑ m ∈ Finset.range n, e[j + m]! * v (j + m)
  | 0, j, tot => by simp [cycleDot]
  | n + 1, j, tot => by
    rw [cycleDot, cycleDot_eq e v n (j + 1), Finset.sum_range_succ' _ n]
    simp only [add_zero]
    rw [Finset.sum_congr rfl fun m _ => show e[j + 1 + m]! * v (j + 1 + m) =
      e[j + (m + 1)]! * v (j + (m + 1)) by rw [show j + 1 + m = j + (m + 1) by omega]]
    ring

omit [Inhabited R] in
/-- A sum over the cycles below `j` as a range sum. -/
theorem sum_lt_eq_range {T : ℕ} (g : ℕ → R) (j : Fin T) :
    ∑ l : Fin T, (if l < j then (1 : R) else 0) * g l.val = ∑ l ∈ Finset.range j.val, g l := by
  have hl : ∀ l : Fin T, (if l < j then (1 : R) else 0) * g l.val =
      (fun n => (if n < j.val then (1 : R) else 0) * g n) l.val := fun l => rfl
  rw [Finset.sum_congr rfl fun l _ => hl l,
    Fin.sum_univ_eq_sum_range (fun n => (if n < j.val then (1 : R) else 0) * g n) T]
  simp only [ite_mul, one_mul, zero_mul]
  rw [← Finset.sum_filter]
  congr 1
  ext l
  simp only [Finset.mem_filter, Finset.mem_range]
  have := j.isLt
  omega

omit [Inhabited R] in
theorem sum_comm3 {α β γ : Type} [Fintype α] [Fintype β] [Fintype γ] (g : α → β → γ → R) :
    ∑ a, ∑ b, ∑ c, g a b c = ∑ c, ∑ a, ∑ b, g a b c :=
  calc ∑ a, ∑ b, ∑ c, g a b c = ∑ a, ∑ c, ∑ b, g a b c :=
        Finset.sum_congr rfl fun _ _ => Finset.sum_comm
    _ = ∑ c, ∑ a, ∑ b, g a b c := Finset.sum_comm

omit [Inhabited R] in
theorem sum_sum_mul {α β : Type} [Fintype α] [Fintype β] (ea : α → R) (eb : β → R) (A : α → R)
    (S : R) (B : β → R) :
    ∑ a, ∑ b, ea a * eb b * (A a * S * B b) = (∑ a, ea a * A a) * S * ∑ b, eb b * B b := by
  rw [Finset.sum_mul, Finset.sum_mul_sum]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

end Prefix

section Points

variable {F : Type} [Field F] [CharP F 2] [Inhabited F]

/-- The extension of a three-part table of `A`, 6 and `logT` coordinates whose last part is a
prefix sum over the cycles, $f(a,q,j)=c(a,q)+\sum_{\ell<j}W(a,q,\ell)$: `prefixDot` over the
`eq` table of the cycle part, from the opening `C` of `c` and the openings `w` of `W` at each
cycle. -/
theorem mleAt_prefix {A logT : ℕ} (ht : 2 ^ logT < USize.size) (x : Fin A → F) (p : Fin 6 → F)
    (r : Fin logT → F) (f : Fin (2 ^ A) → Fin (2 ^ 6) → Fin (2 ^ logT) → F)
    (c : Fin (2 ^ A) → Fin (2 ^ 6) → F) (W : Fin (2 ^ A) → Fin (2 ^ 6) → Fin (2 ^ logT) → F)
    (hf : ∀ a q j, f a q j = c a q + ∑ l, (if l < j then (1 : F) else 0) * W a q l)
    (C : F) (hC : ∑ a, ∑ q, eq x (bits a) * eq p (bits q) * c a q = C)
    (w : ℕ → F)
    (hW : ∀ l : Fin (2 ^ logT), ∑ a, ∑ q, eq x (bits a) * eq p (bits q) * W a q l = w l.val) :
    EvalContext.mleAt x (fun a => EvalContext.mleAt p fun q => EvalContext.mleAt r (f a q)) =
      prefixDot (eqTable (Array.ofFn r)) w (2 ^ logT) 0 C 0 := by
  have hV : ∀ j : Fin (2 ^ logT), ∑ a, ∑ q, eq x (bits a) * eq p (bits q) * f a q j =
      C + ∑ l ∈ Finset.range j.val, w l := by
    intro j
    rw [← sum_lt_eq_range w j, ← hC]
    simp only [hf, mul_add, Finset.sum_add_distrib, ← hW, Finset.mul_sum]
    congr 1
    refine (sum_comm3 _).trans ?_
    exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ =>
      Finset.sum_congr rfl fun _ _ => by ring
  have hL : EvalContext.mleAt x (fun a => EvalContext.mleAt p fun q =>
      EvalContext.mleAt r (f a q)) =
        ∑ j, eq r (bits j) * ∑ a, ∑ q, eq x (bits a) * eq p (bits q) * f a q j := by
    unfold EvalContext.mleAt
    simp only [Finset.mul_sum]
    refine (sum_comm3 _).trans ?_
    exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ =>
      Finset.sum_congr rfl fun _ _ => by ring
  rw [hL, prefixDot_eq, zero_add, Finset.sum_range]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [zero_add]
  rw [hV j, eqTable_getElem ht r j]

/-- The extension of a three-part table plus a product term
$\gamma\,M(a)\,S(j)\,I(q,j)$, part by part: the extension of the table plus $\gamma$ times the
extension of $M$ times the cycle sum of $S$ against the bit extension of $I$. -/
theorem mleAt_add_product {A logT : ℕ} (x : Fin A → F) (p : Fin 6 → F) (r : Fin logT → F)
    (f : Fin (2 ^ A) → Fin (2 ^ 6) → Fin (2 ^ logT) → F) (γ : F) (M : Fin (2 ^ A) → F)
    (S : Fin (2 ^ logT) → F) (I : Fin (2 ^ 6) → Fin (2 ^ logT) → F) :
    EvalContext.mleAt x (fun a => EvalContext.mleAt p fun q => EvalContext.mleAt r fun j =>
      f a q j + γ * M a * S j * I q j) =
      EvalContext.mleAt x (fun a => EvalContext.mleAt p fun q => EvalContext.mleAt r (f a q)) +
        γ * EvalContext.mleAt x M * ∑ j, eq r (bits j) * (S j * ∑ q, eq p (bits q) * I q j) := by
  unfold EvalContext.mleAt
  simp only [mul_add, Finset.sum_add_distrib]
  congr 1
  simp only [Finset.mul_sum, Finset.sum_mul]
  refine Finset.sum_comm.trans (Eq.trans ?_ (sum_comm3 _))
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ =>
    Finset.sum_congr rfl fun _ _ => by ring

/-- The `eq`-weighted bits of a word at a six-coordinate point are its lift. -/
theorem sum_eq_liftFast (p : Fin 6 → F) (U : UInt64) (I : Fin (2 ^ 6) → F)
    (hI : ∀ q : Fin (2 ^ 6), I q = ofBool (bitOf U q.val)) :
    ∑ q, eq p (bits q) * I q = liftFast (liftTables (Array.ofFn p)) U := by
  rw [liftFast_eq, lift]
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [hI, bitOf_eq_getLsbD _ _ q.isLt]
  rfl

end Points

/-! ## The state openings -/

section Openings

variable {F : Type} [Field F] [CharP F 2] [Inhabited F] {inp : Inputs F} {ctx : EvalContext F}

omit [Field F] [CharP F 2] [Inhabited F] in
theorem fetchRows_getElem {j : ℕ} (hj : j < 2 ^ inp.logT) :
    (fetchRows inp)[j]! = fetchRow inp j := by
  rw [getElem!_pos _ _ (by simp [fetchRows, hj])]
  simp [fetchRows]

omit [Inhabited F] in
/-- The $2^a$ RAM words fit a `USize` index, since $a\le32$ (`ExponentRange`). -/
theorem EvalContext.ram_fits (ctx : EvalContext F) : 2 ^ logKRam ctx.widths ≤ USize.size :=
  (Nat.pow_le_pow_right (by norm_num) ctx.dims.ram.2).trans USize.le_size

omit [Inhabited F] in
/-- `specOpening` of a three-part table at a point of the right length, part by part. -/
theorem specOpening_ofThree {A logT : ℕ} (u : Array F) (hu : u.size = A + 6 + logT)
    (f : Fin (2 ^ A) → Fin (2 ^ 6) → Fin (2 ^ logT) → F) :
    specOpening (some (ofThree A 6 logT f)) u =
      some (EvalContext.mleAt (fun a : Fin A => u[a.val]'(by have := a.isLt; omega)) fun a =>
        EvalContext.mleAt (fun b : Fin 6 => u[A + b.val]'(by have := b.isLt; omega)) fun q =>
          EvalContext.mleAt (fun c : Fin logT => u[A + 6 + c.val]'(by have := c.isLt; omega))
            (f a q)) := by
  rw [specOpening, dite_eq_left (show u.size = (ofThree A 6 logT f).arity from hu)]
  exact congrArg some ((congrArg (BooleanTable.extension (ofThree A 6 logT f))
    (append_three u hu)).trans (BooleanTable.extension_ofThree f _ _ _))

omit [Inhabited F] in
/-- `specOpening` of a two-part table at a point of the right length, as a sum over the first
part. -/
theorem specOpening_ofTwo {m n : ℕ} (u : Array F) (hu : u.size = m + n)
    (f : Fin (2 ^ m) → Fin (2 ^ n) → F) :
    specOpening (some (ofTwo m n f)) u =
      some (∑ q : Fin (2 ^ m), eq (fun a : Fin m => u[a.val]'(by have := a.isLt; omega)) (bits q) *
        EvalContext.mleAt (fun b : Fin n => u[m + b.val]'(by have := b.isLt; omega)) (f q)) := by
  rw [specOpening, dite_eq_left (show u.size = (ofTwo m n f).arity from hu)]
  exact congrArg some (BooleanTable.extension_ofTwo_sum m n f _)

/-- A word table on 6 bit and `logT` cycle coordinates opens by `maskOpening`. -/
theorem word_eq (h : inp.Represents ctx) (masks : Array UInt64)
    (T : Fin (2 ^ 6) → Fin (2 ^ ctx.logT) → F)
    (hT : ∀ q j, T q j = ofBool (bitOf masks[j.val]! q.val)) (u : Array F) :
    (if u.size = 6 + inp.logT then some (maskOpening 6 masks u) else none) =
      specOpening (some (ofTwo 6 ctx.logT T)) u := by
  rw [h.logT]
  by_cases hu : u.size = 6 + ctx.logT
  · rw [ite_eq_left hu, specOpening,
      dite_eq_left (show u.size = (ofTwo 6 ctx.logT T).arity from hu)]
    exact congrArg some (maskOpening_eq (two_pow_lt_size le_rfl) h.logT_fits masks u hu T hT)
  · rw [ite_eq_right hu, specOpening_of_size_ne _ _ hu]

omit [Field F] [CharP F 2] [Inhabited F] in
theorem scan_map_getElem {β : Type} [Inhabited β] (f : Reads → β) {j : ℕ}
    (hj : j < 2 ^ inp.logT) :
    ((scan inp).1.map f)[j]! = f (step inp (stateBefore inp j) j).1 := by
  obtain ⟨_, hs, hr⟩ := scan_prefix inp
  rw [getElem!_pos _ _ (by simp [hs, hj]), Array.getElem_map,
    ← getElem!_pos (scan inp).1 j (by rw [hs]; exact hj), hr j hj]

omit [Inhabited F] in
/-- The opening of `nextPC`'s word table. -/
theorem nextPcs_spec (h : inp.Represents ctx) (q : Fin (2 ^ 6)) (j : Fin (2 ^ ctx.logT)) :
    Tables.nextPC ctx.widths (inp.committed.toBits ctx.logT) ctx.pub q j =
      (ofBool (bitOf (nextPcs inp)[j.val]! q.val) : F) := by
  have hj : j.val < 2 ^ inp.logT := by rw [h.logT]; exact j.isLt
  rw [getElem!_pos _ _ (by simp [nextPcs, hj])]
  simp only [nextPcs, Array.getElem_ofFn, Tables.nextPC, h.logT]
  by_cases hn : j.val + 1 < 2 ^ ctx.logT
  · simp only [hn, ↓reduceDIte, ↓reduceIte]
    rw [fetchRow_pc h q ⟨j.val + 1, hn⟩, fetchRows_getElem (by rw [h.logT]; exact hn)]
  · simp only [hn, ↓reduceDIte, ↓reduceIte]
    rw [← h.pub]
    simp only [wordBit, PublicData.toRows, ← bitOf_eq_getLsbD _ _ q.isLt]

/-- The opening of `registersVal`: a prefix sum over the cycles, with no scan. -/
theorem openRegVal_eq (h : inp.Represents ctx) (u : Array F) :
    openRegVal inp u = specOpening (some (ofThree 5 6 ctx.logT
      (Tables.regVal ctx.widths (inp.committed.toBits ctx.logT) ctx.pub))) u := by
  unfold openRegVal
  rw [h.logT]
  by_cases hu : u.size = 5 + 6 + ctx.logT
  · rw [ite_eq_left hu, specOpening_ofThree u hu]
    dsimp only
    congr 1
    rw [extract_low_of_size u (m := 5) (n := 6 + ctx.logT) (by omega),
      extract_mid u (o := 5) (w := 6) (by omega),
      extract_high_of_size u (m := 11) (n := ctx.logT) (by omega)]
    symm
    refine mleAt_prefix h.logT_fits _ _ _ _ (fun _ _ => 0)
      (fun a q l => Tables.rdWa ctx.widths (inp.committed.toBits ctx.logT) ctx.pub a l *
        (1 + Tables.store ctx.widths (inp.committed.toBits ctx.logT) ctx.pub l) *
          Tables.incTable (inp.committed.toBits ctx.logT) q l)
      (fun a q j => ?_) 0 (by simp) _ (fun l => ?_)
    · rw [Tables.regVal, zero_add]
      exact Finset.sum_congr rfl fun _ _ => by ring
    · have hl : l.val < 2 ^ inp.logT := by rw [h.logT]; exact l.isLt
      simp only [fetchRows_getElem hl]
      rw [sum_sum_mul, fetchRow_store h l,
        sum_eq_liftFast _ (inp.committed.word l 0) _ fun q =>
          incTable_toBits inp.committed ctx.logT q l,
        ← sum_maskRegs]
      have hA : ∑ a : Fin (2 ^ 5), eq (fun a : Fin 5 => u[a.val]'(by have := a.isLt; omega))
          (bits a) * Tables.rdWa ctx.widths (inp.committed.toBits ctx.logT) ctx.pub a l =
            ∑ k : Fin 32, ofBool (bitOf (fetchRow inp l).rdWa k.val) *
              (eqTable (Array.ofFn fun a : Fin 5 =>
                u[a.val]'(by have := a.isLt; omega)))[k.val]! :=
        Finset.sum_congr rfl fun k _ => by
          rw [fetchRow_rdWa h k l, eqTable_getElem (two_pow_lt_size (by norm_num)) _ k, mul_comm]
      rw [hA]
      cases (fetchRow inp l).store
      · simp only [ofBool, Bool.false_eq_true, ↓reduceIte, add_zero, mul_one]
        ring
      · simp [ofBool, CharTwo.add_self_eq_zero]
  · rw [ite_eq_right hu, specOpening_of_size_ne _ _ hu]

/-- The opening of `ramVal`: the initial RAM by one fold over its $2^a$ words, a prefix sum over
the cycles with the chunk factors of `ramRa`, and the protection term
$\gamma\,C(a)\sum_j\mathrm{eq}(r,j)\,\mathrm{Store}_j\,\mathrm{lift}(\mathrm{Inc}_j,p)$ of
`Tables.protectedRamVal`. -/
theorem openRamVal_eq (h : inp.Represents ctx) (u : Array F) :
    openRamVal inp u = specOpening (some (ofThree (logKRam ctx.widths) 6 ctx.logT
      (Tables.protectedRamVal ctx.widths (inp.committed.toBits ctx.logT) ctx.pub ctx.protectedWords
        ctx.γProtect))) u := by
  have hK : inp.widths.logKRam = logKRam ctx.widths := by rw [← h.widths]; rfl
  unfold openRamVal
  rw [h.logT, hK, h.protectedWords, h.γProtect]
  by_cases hu : u.size = logKRam ctx.widths + 6 + ctx.logT
  · rw [ite_eq_left hu, specOpening_ofThree u hu]
    dsimp only
    congr 1
    rw [extract_low_of_size u (m := logKRam ctx.widths) (n := 6 + ctx.logT) (by omega),
      extract_mid u (o := logKRam ctx.widths) (w := 6) (by omega),
      extract_high_of_size u (m := logKRam ctx.widths + 6) (n := ctx.logT) (by omega),
      mle_eq_mleAt (EvalContext.ram_fits ctx), protectionMask_eq]
    unfold Tables.protectedRamVal
    rw [mleAt_add_product]
    symm
    congr 1
    · refine mleAt_prefix h.logT_fits _ _ _ _
        (fun a q => Tables.initialRam ctx.widths ctx.pub a q)
        (fun a q l => Tables.ramRa ctx.widths (inp.committed.toBits ctx.logT) a l *
          Tables.store ctx.widths (inp.committed.toBits ctx.logT) ctx.pub l *
            Tables.incTable (inp.committed.toBits ctx.logT) q l)
        (fun a q j => ?_) _ ?_ _ (fun l => ?_)
      · rw [Tables.ramVal]
        exact congrArg _ (Finset.sum_congr rfl fun _ _ => by ring)
      · unfold EvalContext.mleAt
        refine Finset.sum_congr rfl fun a _ => ?_
        simp only [mul_assoc, ← Finset.mul_sum]
        congr 1
        refine sum_eq_liftFast _ _ _ fun q => ?_
        rw [← h.pub, Tables.initialRam, wordBit]
        simp only [PublicData.toRows]
        rw [bitOf_eq_getLsbD _ _ q.isLt]
      · have hl : l.val < 2 ^ inp.logT := by rw [h.logT]; exact l.isLt
        simp only [fetchRows_getElem hl]
        rw [sum_sum_mul, fetchRow_store h l,
          sum_eq_liftFast _ (inp.committed.word l 0) _ fun q =>
            incTable_toBits inp.committed ctx.logT q l,
          sum_eq_ramRa h u (by omega) l]
        cases (fetchRow inp l).store
        · simp [ofBool]
        · simp only [ofBool, ↓reduceIte, mul_one]
          ring
    · congr 1
      rw [cycleDot_eq, zero_add, Finset.sum_range]
      refine Finset.sum_congr rfl fun j _ => ?_
      have hj : j.val < 2 ^ inp.logT := by rw [h.logT]; exact j.isLt
      rw [zero_add, eqTable_getElem h.logT_fits _ j, fetchRows_getElem hj, fetchRow_store h j,
        sum_eq_liftFast _ (inp.committed.word j 0) _ fun q =>
          incTable_toBits inp.committed ctx.logT q j]
      cases (fetchRow inp j).store
      · simp [ofBool]
      · simp [ofBool]
  · rw [ite_eq_right hu, specOpening_of_size_ne _ _ hu]

/-- The opening of `ramFinal`: one fold over the final RAM words of the scan. -/
theorem openRamFinal_eq (h : inp.Represents ctx) (u : Array F) :
    openRamFinal inp (scan inp).2 u = specOpening (some (ofTwo (logKRam ctx.widths) 6
      (fun k i => Tables.ramFinal (T := 2 ^ ctx.logT) ctx.widths
        (inp.committed.toBits ctx.logT) ctx.pub k i))) u := by
  have hK : inp.widths.logKRam = logKRam ctx.widths := by rw [← h.widths]; rfl
  unfold openRamFinal
  rw [hK]
  by_cases hu : u.size = logKRam ctx.widths + 6
  · rw [ite_eq_left hu, specOpening_ofTwo u hu]
    dsimp only
    congr 1
    rw [extract_low_of_size u hu, extract_mid u (o := logKRam ctx.widths) (w := 6) (by omega),
      mle_eq_mleAt (EvalContext.ram_fits ctx)]
    unfold EvalContext.mleAt
    refine Finset.sum_congr rfl fun k _ => ?_
    congr 1
    refine (sum_eq_liftFast _ _ _ fun q => ?_).symm
    rw [scan_ramFinal h k q]
  · rw [ite_eq_right hu, specOpening_of_size_ne _ _ hu]

/-- The eight ids `openStates` opens. -/
def stateIds : List VirtualPolynomial :=
  [.rs1Value, .rs2Value, .rdPreValue, .ramReadValue, .nextPC, .registersVal, .ramVal,
    .ramFinal]

/-- The state openings at the scan result are the spec's openings. -/
theorem openStates_eq (h : inp.Represents ctx) {v : VirtualPolynomial} (hv : v ∈ stateIds)
    (u : Array F) :
    openStates inp (scan inp) v u =
      specOpening (VirtualPolynomial.table ctx (inp.committed.toBits ctx.logT) v) u := by
  have hj : ∀ j : Fin (2 ^ ctx.logT), j.val < 2 ^ inp.logT := fun j => by
    rw [h.logT]; exact j.isLt
  simp only [stateIds, List.mem_cons, List.not_mem_nil, or_false] at hv
  rcases hv with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    simp only [openStates, VirtualPolynomial.table]
  · exact word_eq h _ _ (fun q j => by rw [scan_rs1 h q j, scan_map_getElem _ (hj j)]) u
  · exact word_eq h _ _ (fun q j => by rw [scan_rs2 h q j, scan_map_getElem _ (hj j)]) u
  · exact word_eq h _ _ (fun q j => by rw [scan_rdPre h q j, scan_map_getElem _ (hj j)]) u
  · exact word_eq h _ _ (fun q j => by rw [scan_ramRead h q j, scan_map_getElem _ (hj j)]) u
  · exact word_eq h _ _ (nextPcs_spec h) u
  · exact openRegVal_eq h u
  · exact openRamVal_eq h u
  · exact openRamFinal_eq h u

omit [CharP F 2] in
/-- `openStates` opens no other id. -/
theorem openStates_of_not_mem {v : VirtualPolynomial} (hv : v ∉ stateIds)
    (sc : Array Reads × State) (u : Array F) : openStates inp sc v u = none := by
  cases v <;> simp_all [stateIds, openStates]

end Openings

end BinaryJoltQed.Exec
