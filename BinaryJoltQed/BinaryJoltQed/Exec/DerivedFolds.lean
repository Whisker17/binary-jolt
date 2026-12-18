import BinaryJoltQed.Exec.Defs.Derived
import BinaryJoltQed.Exec.FetchedOpenings
import BinaryJoltQed.Exec.Routers

/-!
# Point weights and the bytecode folds against the spec

The point kernels and the bytecode folds of `Exec/Defs/Derived.lean` against the spec, at any
field of characteristic two. The point lemmas `slicePt_ofFn`, `eqPts_ofFn` and `eqIndex_ofFn`
say that the slice, $\mathrm{eq}(u,v)$ and $\mathrm{eq}(u,k)$ of points built from spec points
are `EvalContext.slice`, `eq` and `EvalContext.eqAt`. Under `Inputs.Represents`,
`Inputs.Represents.liftFast` says that a word lift through the byte tables of $x_{0:6}$ is `lift`
at `ctx.p`, and `Inputs.Represents.mle_bytecode` and `Inputs.Represents.mle_ram` say that the
fold `mle` over the $2^b$ bytecode rows at $a_{\rm bc}$ and over the $2^a$ RAM words at
$a_{\rm ram}$ is `mleAt`; both need only the non-strict bound $2^n\le$ `USize.size`, which
`EvalContext.dims` gives. `bytecodeFolds_eq` says that under `Inputs.Represents` the runtime
folds are the five `EvalContext.bytecodeFolds` values in `CycleWeight` order, which is the fold
hypothesis `hf` of `openBytecodeClaim_eq`, and `openBytecodeClaim_bytecodeFolds` chains the two
under `BytecodeFits`.
-/

namespace BinaryJoltQed.Exec

open Protocol Tables Layout

/-! ## Points -/

section Points

variable {R : Type} [CommRing R]

/-- The runtime slice of a spec point is `EvalContext.slice`. -/
theorem slicePt_ofFn {n : ℕ} (u : Fin n → R) (l w : ℕ) :
    slicePt (Array.ofFn u) l w = Array.ofFn (EvalContext.slice u l w) := by
  unfold slicePt
  congr 1
  funext i
  rw [getD_ofFn_coord]
  rfl

/-- `eqPts` of two spec points is `eq`. -/
theorem eqPts_ofFn {n : ℕ} (x y : Fin n → R) : eqPts (Array.ofFn x) (Array.ofFn y) = eq x y := by
  rw [eqPts, Array.toList_ofFn, Array.toList_ofFn, ltEqFast_eq]

/-- `eqIndex` of a spec point is `EvalContext.eqAt`, which reads `k` modulo $2^n$. -/
theorem eqIndex_ofFn {n : ℕ} (u : Fin n → R) (k : ℕ) :
    eqIndex (Array.ofFn u) k = EvalContext.eqAt u k := by
  have hb : (bitPoint (Array.ofFn u).size k : List R) =
      List.ofFn (bits (⟨k % 2 ^ n, Nat.mod_lt _ (Nat.two_pow_pos n)⟩ : Fin (2 ^ n))) := by
    rw [Array.size_ofFn, bitPoint]
    congr 1
    funext i
    simp only [bits, Nat.testBit_mod_two_pow, i.isLt, decide_true, Bool.true_and]
  rw [eqIndex, hb, Array.toList_ofFn, ltEqFast_eq]
  rfl

end Points

/-! ## Under `Represents` -/

section Represents

variable {F : Type} [Field F] [CharP F 2] [Inhabited F] {inp : Inputs F} {ctx : EvalContext F}

omit [Inhabited F] in
theorem Inputs.Represents.logKBytecode (h : inp.Represents ctx) :
    inp.widths.logKBytecode = Tables.logKBytecode ctx.widths := by
  rw [← h.widths]
  rfl

omit [Inhabited F] in
theorem Inputs.Represents.logKRam (h : inp.Represents ctx) :
    inp.widths.logKRam = Tables.logKRam ctx.widths := by
  rw [← h.widths]
  rfl

/-- The byte tables of $x_{0:6}$ lift a word to `lift` at the bit point `ctx.p`. -/
theorem Inputs.Represents.liftFast (h : inp.Represents ctx) (U : UInt64) :
    liftFast (liftTables (slicePt inp.points.x 0 6)) U = lift U.toBitVec ctx.p := by
  rw [h.x, slicePt_ofFn]
  exact liftFast_eq _ U

theorem two_pow_le_usize {n : ℕ} (hn : n ≤ 32) : 2 ^ n ≤ USize.size :=
  Nat.le_trans (Nat.pow_le_pow_right (by decide) hn) USize.le_size

theorem mle_cast {n m : ℕ} (hm : m = n) (hn : 2 ^ n ≤ USize.size) (u : Fin n → F)
    (f : Fin (2 ^ m) → F) (g : Fin (2 ^ n) → F) (hg : ∀ k, f (Fin.cast (by rw [hm]) k) = g k) :
    mle (Array.ofFn u) (Array.ofFn f) = EvalContext.mleAt u g := by
  subst hm
  rw [mle_eq_mleAt hn]
  congr 1
  funext k
  exact hg k

/-- The fold over the $2^b$ bytecode rows at $a_{\rm bc}$ is `mleAt`. -/
theorem Inputs.Represents.mle_bytecode (h : inp.Represents ctx)
    (f : Fin (2 ^ inp.widths.logKBytecode) → F) (g : Fin (2 ^ Tables.logKBytecode ctx.widths) → F)
    (hg : ∀ k, f (Fin.cast (by rw [h.logKBytecode]) k) = g k) :
    mle inp.points.aBc (Array.ofFn f) = EvalContext.mleAt ctx.aBc g := by
  rw [h.aBc]
  exact mle_cast h.logKBytecode (two_pow_le_usize (by have := ctx.dims.bytecode.2; omega)) _ f g hg

/-- The fold over the $2^a$ RAM words at $a_{\rm ram}$ is `mleAt`. -/
theorem Inputs.Represents.mle_ram (h : inp.Represents ctx)
    (f : Fin (2 ^ inp.widths.logKRam) → F) (g : Fin (2 ^ Tables.logKRam ctx.widths) → F)
    (hg : ∀ k, f (Fin.cast (by rw [h.logKRam]) k) = g k) :
    mle inp.points.aRam (Array.ofFn f) = EvalContext.mleAt ctx.aRam g := by
  rw [h.aRam]
  exact mle_cast h.logKRam (two_pow_le_usize ctx.dims.ram.2) _ f g hg

/-- A selector read through the `eq` table of a slice of `x` of at most 6 coordinates. -/
theorem sel_eq {n : ℕ} (hn : n ≤ 6) (u : Fin n → F) (m : UInt64) (f : Fin (2 ^ n) → Bool)
    (hf : ∀ q, f q = bitOf m q.val) :
    mleBool (eqTable (Array.ofFn u)) (bitOf m) =
      EvalContext.mleAt u fun q => Tables.ofBool (f q) := by
  rw [mleBool_ofFn (two_pow_lt_usize (by omega))]
  congr 1
  funext q
  rw [hf]

end Represents

/-! ## The bytecode folds -/

section Folds

variable {F : Type} [Field F] [CharP F 2] [Inhabited F] {inp : Inputs F} {ctx : EvalContext F}

omit [CharP F 2] [Inhabited F] in
theorem ofBool_flagOf (f : UInt8) (q : ℕ) :
    (if flagOf f q then (1 : F) else 0) = Tables.ofBool (flagOf f q) := rfl

theorem rowPc_add_four (d : PublicData) {a b : ℕ} (k : Fin (2 ^ b)) :
    (rowPc d k.val + 4).toBitVec = (d.toRows a b).ft k := by
  rw [UInt64.toBitVec_add, rowPc_toBitVec]
  rfl

/-- **The bytecode folds.** Under `Inputs.Represents`, the runtime folds are the five
`EvalContext.bytecodeFolds` values in Rust's `CycleWeight` order
(`crates/binary-jolt-verifier/src/ids/relations.rs::CycleWeight`): the hypothesis `hf` of
`openBytecodeClaim_eq`. -/
theorem bytecodeFolds_eq (h : inp.Represents ctx) :
    bytecodeFolds inp = #[ctx.bytecodeFolds .router, ctx.bytecodeFolds .read,
      ctx.bytecodeFolds .value, ctx.bytecodeFolds .entry, ctx.bytecodeFolds .next] := by
  have hp := h.liftFast
  have hS : ∀ (l w : ℕ), slicePt inp.points.x l w = Array.ofFn (EvalContext.slice ctx.x l w) :=
    fun l w => by rw [h.x, slicePt_ofFn]
  have hR : slicePt inp.points.aRam (inp.widths.logKRam - 5) 5 = Array.ofFn ctx.aReg := by
    rw [h.aRam, h.logKRam, slicePt_ofFn]
    rfl
  obtain ⟨hV, hSh, hA, hK⟩ := ctx.factorPoint_eq_slice
  have hpub := h.pub
  have hγ : ∀ c, ChallengeId.modelled (.bytecodeReadAddress c) = true →
      inp.points.γBc c = ctx.γBc c := h.γBc
  unfold bytecodeFolds
  simp only [hp]
  simp only [hS, hR]
  simp only [EvalContext.bytecodeFolds, hV, hSh, hA, hK]
  congr 1
  simp only [List.cons.injEq, and_true]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> refine h.mle_bytecode _ _ fun k => ?_ <;>
    simp only [Fin.val_cast] <;> rw [← hpub] <;>
    (try simp only [ofBool_flagOf, PublicData.branch_toRows, PublicData.store_toRows]) <;>
    simp only [hγ .imm rfl, hγ .fallThroughPC rfl, hγ .pcPlusImm rfl, hγ .pc rfl, hγ .variant rfl, hγ .shiftKind rfl, hγ .accessKind rfl, hγ .keyKind rfl, hγ .branch rfl, hγ .rs1Ra rfl, hγ .rs2Ra rfl, hγ .rdWaRead rfl, hγ .rdWaWrite rfl, hγ .store rfl, hγ .entry rfl, hγ .next rfl]
  · rw [rowPc_add_four inp.pub (a := logKRam ctx.widths) k,
      rowPc_toBitVec inp.pub (a := logKRam ctx.widths) k,
      sel_eq (by decide) _ _ _ (PublicData.variant_toRows inp.pub k),
      sel_eq (by decide) _ _ _ (PublicData.shiftKind_toRows inp.pub k),
      sel_eq (by decide) _ _ _ (PublicData.accessKind_toRows inp.pub k),
      sel_eq (by decide) _ _ _ (PublicData.keyKind_toRows inp.pub k)]
    rfl
  · rw [sel_eq (by decide) _ _ _ (PublicData.rs1Ra_toRows inp.pub k),
      sel_eq (by decide) _ _ _ (PublicData.rs2Ra_toRows inp.pub k),
      sel_eq (by decide) _ _ _ (PublicData.rdWa_toRows inp.pub k)]
  · rw [sel_eq (by decide) _ _ _ (PublicData.rdWa_toRows inp.pub k)]
  · rw [rowPc_toBitVec inp.pub (a := logKRam ctx.widths) k]
  · rw [rowPc_toBitVec inp.pub (a := logKRam ctx.widths) k]

/-- The bytecode address claim opened with the runtime folds is the spec's opening:
`openBytecodeClaim_eq` with `hf` discharged by `bytecodeFolds_eq`. -/
theorem openBytecodeClaim_bytecodeFolds (h : inp.Represents ctx) (hb : BytecodeFits ctx.widths)
    (u : Array F) :
    openBytecodeClaim inp (bytecodeFolds inp) u =
      specOpening (VirtualPolynomial.table ctx (inp.committed.toBits ctx.logT)
        .bytecodeAddressClaim) u :=
  openBytecodeClaim_eq h hb (bytecodeFolds_eq h) u

end Folds

end BinaryJoltQed.Exec
