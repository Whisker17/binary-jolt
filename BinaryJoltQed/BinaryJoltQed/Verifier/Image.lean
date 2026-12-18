import BinaryJoltQed.Verifier.Admit
import BinaryJoltQed.Exec.SparseSum
import BinaryJoltQed.Exec.Bridge

/-!
# The public image evaluation

On the public base path no member produces the opening `⟨.virtual .ramInitialImage, .imageInitEval⟩`
(`Flow.externalInputs`): Rust's `memory.value` computes it itself from the program's image, at
`final_point` $=(a_{\rm ram},r_{\rm bit})$
(`stages/memory/value/verify.rs::from_upstream_with_evaluators`, through
`public/ram_init.rs::InputEvaluation::evaluate` and `public/ram_init.rs::evaluate_words`), and
the initial claim of `RamValEvaluation` adds it to the input evaluation
(`claims/val_evaluation.rs::RamValEvaluationSymbolic::input_expression`). `imageEvalPublic` is
Rust's `evaluate_words` on the program image, as `memory.value` binds it and calls it on
`program.image()` (`stages/memory/value/verify.rs::from_upstream`,
`stages/memory/value/verify.rs::from_upstream_with_evaluators`). In Rust's order, it makes
Rust's `Dimension` checks of the address point (`public/ram_init.rs::InputEvaluation::new`) and
of the six-coordinate bit point (`points.rs::new_for_words`, `points.rs::point_weights`), then
its `Index` check (`public/ram_init.rs::InputEvaluation::evaluate`), and returns the sparse sum
over the image words. `Admitted.image_lt` says that every image index of an admitted program is
below $2^a$. `imageEvalPublic_eq` says that under `EvalContext.PublicAgrees` the spec opening of
the `ramInitialImage` table at $(a_{\rm ram},p)$ is the value `imageEvalPublic` accepts with. Paths are
under `crates/binary-jolt-verifier/src/`.

- `imageEvalPublic adm aRam rBit` is that evaluation with Rust's checks in Rust's order
  (`InputEvaluation::new` and `evaluate`, `public/ram_init.rs::InputEvaluation::new`,
  `public/ram_init.rs::InputEvaluation::evaluate`): `dimension` unless `aRam` has `log_K_ram`
  coordinates and `rBit` six (`WordLift::new_for_words`, `points.rs::new_for_words`,
  `points.rs::with_weights`, `points.rs::point_weights`), then `index` at the first image word whose
  index is at or past $2^{|a_{\rm ram}|}$, and otherwise `imageSum`, the sparse sum
  $\sum_{(k,w)}\mathrm{eq}(a_{\rm ram},k)\,\mathrm{lift}(w,r_{\rm bit})$ over the image words, with
  the word lift read through byte tables (`Exec.liftFast`). Rust sums the same terms, grouping them
  by the high address half. Rust's `Allocation` error, for an equality table it cannot allocate, has
  no counterpart.
- `Admitted.image_lt`: every image index of an admitted program is below $2^a$, from the
  `imageOutsideRam` check of admission, so at an admitted point `index` does not occur.
- `imageEvalPublic_eq`: for a context that takes its public data from `adm`
  (`EvalContext.PublicAgrees`), the spec opening of the `ramInitialImage` table at
  $(a_{\rm ram},p)$ is the value `imageEvalPublic` accepts with.
-/

namespace BinaryJoltQed.Verifier

open Protocol Tables Exec Transcript

/-! ## The sparse sum -/

/-- $\mathrm{eq}(u,k)$ for an integer `k`: the product over the coordinates of `u`, low first,
of $1+u_l+k_l$. -/
def eqAtIndex {R : Type} [CommRing R] [Inhabited R] (u : Array R) (k : Nat) : R :=
  (List.range u.size).foldl (fun acc l => acc * ((1 : R) + u[l]! + if k.testBit l then 1 else 0)) 1

/-- The sum over the words `(k, w)` of `image` with $k<2^{|a_{\rm ram}|}$ of
$\mathrm{eq}(a_{\rm ram},k)\,\mathrm{lift}(w,r_{\rm bit})$. -/
def imageSum (image : Array (UInt64 × UInt64)) (aRam rBit : Array F128) : F128 :=
  let tables := liftTables rBit
  image.foldl (fun acc e =>
    if e.1.toNat < 2 ^ aRam.size then acc + eqAtIndex aRam e.1.toNat * liftFast tables e.2
    else acc) 0

/-- The errors of the image evaluation, Rust's `PointsError::Dimension` and `PointsError::Index`
(`crates/binary-jolt-verifier/src/points.rs::PointsError`). -/
inductive ImageEvalError where
  /-- A point has `actual` coordinates, not `expected`. -/
  | dimension (expected actual : Nat)
  /-- The image index `index` is at or past $2^{\mathrm{vars}}$ (Rust's `variables`). -/
  | index (index vars : Nat)
  deriving DecidableEq, Repr

/-- Rust's `evaluate_words(checked, program.image(), a_ram, r_bit)`
(`crates/binary-jolt-verifier/src/public/ram_init.rs::evaluate_words`): the image evaluation at the
address point `aRam` and the bit point `rBit`, after the checks of `InputEvaluation::new`
(`aRam` has `log_K_ram` coordinates, `public/ram_init.rs::InputEvaluation::new`, then
`WordLift::new_for_words`: `rBit` has six,
`crates/binary-jolt-verifier/src/points.rs::new_for_words`,
`crates/binary-jolt-verifier/src/points.rs::with_weights`,
`crates/binary-jolt-verifier/src/points.rs::point_weights`) and of `evaluate` (each image index is
below $2^{|a_{\rm ram}|}$, `public/ram_init.rs::InputEvaluation::evaluate`). -/
def imageEvalPublic (adm : Admitted) (aRam rBit : Array F128) : Except ImageEvalError F128 := do
  if aRam.size ≠ adm.logKRam then throw (.dimension adm.logKRam aRam.size)
  if rBit.size ≠ 6 then throw (.dimension 6 rBit.size)
  if let some e := adm.program.image.find? (fun e => 2 ^ aRam.size ≤ e.1.toNat) then
    throw (.index e.1.toNat aRam.size)
  pure (imageSum adm.program.image aRam rBit)

/-! ## Image indices -/

theorem lt_two_pow_bitWidth (n : Nat) : n < 2 ^ bitWidth n := by
  unfold bitWidth
  split
  · subst_vars; exact Nat.one_pos
  · exact Nat.lt_log2_self

/-- Every image index of an admitted program is below $2^a$: the indices increase from
`imageStart`, and admission's `imageOutsideRam` check (`Admitted.imageInRam`) bounds the
image region. -/
theorem Admitted.image_lt (adm : Admitted) {e : UInt64 × UInt64} (he : e ∈ adm.program.image) :
    e.1.toNat < 2 ^ adm.logKRam := by
  show _ < 2 ^ Protocol.Tables.logKRam adm.widths
  have hin := adm.imageInRam
  obtain ⟨i, hi, rfl⟩ := Array.mem_iff_getElem.mp he
  have hp := List.pairwise_iff_getElem.mp adm.program.imageOk.1
  have hle : ∀ j k (hj : j < adm.program.image.size) (hk : k < adm.program.image.size), j ≤ k →
      adm.program.image[j].1.toNat ≤ adm.program.image[k].1.toNat := by
    intro j k hj hk hjk
    rcases Nat.eq_or_lt_of_le hjk with rfl | hlt
    · exact Nat.le_refl _
    · have := hp j k (by simpa using hj) (by simpa using hk) hlt
      simp only [Array.getElem_toList] at this
      exact Nat.le_of_lt (UInt64.lt_iff_toNat_lt.mp this)
  have h0 : 0 < adm.program.image.size := by omega
  have hfirst := hle 0 i h0 hi (Nat.zero_le _)
  have hlast := hle i (adm.program.image.size - 1) hi (by omega) (by omega)
  have hfl := hle 0 (adm.program.image.size - 1) h0 (by omega) (Nat.zero_le _)
  simp only [TrustedProgram.imageStart, TrustedProgram.logImageWords, imageStartOf,
    logImageWordsOf, Array.getElem?_eq_getElem h0, Array.back?_eq_getElem?,
    Array.getElem?_eq_getElem (show adm.program.image.size - 1 < adm.program.image.size by omega)]
    at hin
  have hw := lt_two_pow_bitWidth (adm.program.image[adm.program.image.size - 1].1.toNat -
    adm.program.image[0].1.toNat)
  have hmax := Nat.pow_le_pow_right (show 0 < 2 by decide)
    (Nat.le_max_left (bitWidth (adm.program.image[adm.program.image.size - 1].1.toNat -
      adm.program.image[0].1.toNat)) 2)
  simp only [Nat.add_sub_cancel] at hin
  omega

/-! ## Proof -/

section Proof

variable {R : Type} [CommRing R]

theorem foldl_mul_range (g : Nat → R) :
    ∀ (n : Nat) (acc : R),
      (List.range n).foldl (fun a l => a * g l) acc = acc * ∏ l ∈ Finset.range n, g l
  | 0, acc => by simp
  | n + 1, acc => by
    rw [List.range_succ, List.foldl_append, foldl_mul_range g n, Finset.prod_range_succ]
    simp [mul_assoc]

theorem eqAtIndex_ofFn [Inhabited R] {n : Nat} (u : Fin n → R) (k : Fin (2 ^ n)) :
    eqAtIndex (Array.ofFn u) k.val = eq u (bits k) := by
  rw [eqAtIndex, foldl_mul_range, one_mul, Array.size_ofFn, ← Exec.eqPrefix_ofFn, eqPrefix]

/-- The word of a sparse list of `(index, word)` pairs at index `k`, zero off it, as
`Admitted.imageWord` reads the image. -/
def wordOf (l : List (UInt64 × UInt64)) (k : Nat) : UInt64 :=
  match l.find? (·.1.toNat = k) with
  | some (_, v) => v
  | none => 0

/-- The dense sum over all indices of a sparse list with strictly increasing indices is the
sum of its terms, for a weight `h` with `h 0 = 0`. -/
theorem sum_wordOf {n : Nat} (w : Fin (2 ^ n) → R) (h : UInt64 → R) (h0 : h 0 = 0) :
    ∀ l : List (UInt64 × UInt64), l.Pairwise (fun x y => x.1 < y.1) →
      ∑ k : Fin (2 ^ n), w k * h (wordOf l k.val) =
        (l.map (sparseTerm (fun e => e.1.toNat) w fun e => h e.2)).sum
  | [], _ => by simp [wordOf, h0]
  | e :: l, hp => by
    rw [List.pairwise_cons] at hp
    have hnone : l.find? (·.1.toNat = e.1.toNat) = none := by
      rw [List.find?_eq_none]
      intro x hx
      have := hp.1 x hx
      simp only [decide_eq_true_eq]
      exact Nat.ne_of_gt (UInt64.lt_iff_toNat_lt.mp this)
    have hk : ∀ k : Fin (2 ^ n), w k * h (wordOf (e :: l) k.val) =
        w k * h (wordOf l k.val) + if k.val = e.1.toNat then w k * h e.2 else 0 := by
      intro k
      by_cases hc : k.val = e.1.toNat
      · have h1 : wordOf (e :: l) k.val = e.2 := by simp [wordOf, hc]
        have hz : wordOf l k.val = 0 := by simp [wordOf, hc, hnone]
        rw [h1, hz, h0]
        simp [hc]
      · have hd : decide (e.1.toNat = k.val) = false := decide_eq_false (Ne.symm hc)
        simp [wordOf, hd, hc]
    rw [Finset.sum_congr rfl fun k _ => hk k, Finset.sum_add_distrib, sum_wordOf w h h0 l hp.2,
      sum_ite_val, List.map_cons, List.sum_cons, add_comm]
    rfl

end Proof

/-- The lift of the zero word is zero. -/
theorem lift_zero {R : Type} [CommRing R] (p : Fin 6 → R) : lift (0 : BitVec 64) p = 0 := by
  simp [lift]

/-- The extension of a word's bits at the bit point is its lift. -/
theorem mleAt_wordBit {R : Type} [CommRing R] (U : BitVec 64) (p : Fin 6 → R) :
    EvalContext.mleAt p (fun i : Fin (2 ^ 6) => wordBit (R := R) U i) = lift U p := by
  simp [EvalContext.mleAt, lift, wordBit, ofBool]

/-- `imageSum` of the image at `ofFn` points is the dense sum of $\mathrm{eq}(a_{\rm ram},k)\,
\mathrm{lift}(M_k,r_{\rm bit})$ over every word index `k`. -/
theorem imageSum_ofFn (adm : Admitted) {n : Nat} (aRam : Fin n → F128)
    (rBit : Fin 6 → F128) :
    imageSum adm.program.image (Array.ofFn aRam) (Array.ofFn rBit) =
      ∑ k : Fin (2 ^ n), eq aRam (bits k) * lift (adm.imageWord k.val).toBitVec rBit := by
  have hw : ∀ k : Nat, adm.imageWord k = wordOf adm.program.image.toList k := by
    intro k
    unfold Admitted.imageWord wordOf
    rw [Array.find?_toList]
    rfl
  have hf : imageSum adm.program.image (Array.ofFn aRam) (Array.ofFn rBit) =
      adm.program.image.toList.foldl (fun a e => if he : e.1.toNat < 2 ^ n then
        a + eq aRam (bits ⟨e.1.toNat, he⟩) * lift e.2.toBitVec rBit else a) 0 := by
    rw [Array.foldl_toList]
    unfold imageSum
    simp only [Array.size_ofFn]
    refine congrArg (fun f => Array.foldl f 0 adm.program.image)
      (funext fun acc => funext fun e => ?_)
    by_cases he : e.1.toNat < 2 ^ n
    · simp only [he, ↓reduceIte, ↓reduceDIte, eqAtIndex_ofFn aRam ⟨e.1.toNat, he⟩, liftFast_eq]
    · simp only [he, ↓reduceIte, ↓reduceDIte]
  rw [hf, foldl_sparse (fun e : UInt64 × UInt64 => e.1.toNat) (fun k => eq aRam (bits k))
    (fun e => lift e.2.toBitVec rBit), zero_add,
    ← sum_wordOf (fun k => eq aRam (bits k)) (fun v => lift v.toBitVec rBit) (lift_zero rBit) _
      adm.program.imageOk.1]
  simp only [hw]

/-- At an address point of `log_K_ram` coordinates and a bit point of six, `imageEvalPublic`
accepts with `imageSum`. -/
theorem imageEvalPublic_ofFn (adm : Admitted) {n : Nat} (hn : n = adm.logKRam)
    (aRam : Fin n → F128) (rBit : Fin 6 → F128) :
    imageEvalPublic adm (Array.ofFn aRam) (Array.ofFn rBit) =
      .ok (imageSum adm.program.image (Array.ofFn aRam) (Array.ofFn rBit)) := by
  subst hn
  have hnone : adm.program.image.find? (fun e => 2 ^ adm.logKRam ≤ e.1.toNat) = none := by
    rw [Array.find?_eq_none]
    intro e he
    simpa using adm.image_lt he
  simp only [imageEvalPublic, Array.size_ofFn, ne_eq, not_true_eq_false, ↓reduceIte]
  rw [hnone]
  rfl

/-- **The image opening.** For a context that takes its public data from `adm`, the spec's
`ramInitialImage` table read at $(a_{\rm ram},p)$ is the value `imageEvalPublic` accepts with. -/
theorem imageEvalPublic_eq (adm : Admitted) (ctx : EvalContext F128)
    (hpub : ctx.PublicAgrees adm) (B : Fin (2 ^ ctx.logT) → Fin 256 → F128) :
    specOpening (VirtualPolynomial.table ctx B .ramInitialImage)
        (Array.ofFn ctx.aRam ++ Array.ofFn ctx.p) =
      (imageEvalPublic adm (Array.ofFn ctx.aRam) (Array.ofFn ctx.p)).toOption := by
  rw [imageEvalPublic_ofFn adm (by rw [hpub.widths]) ctx.aRam ctx.p, Except.toOption,
    ofFn_append_ofFn, imageSum_ofFn]
  simp only [VirtualPolynomial.table]
  refine (specOpening_ofFn (BooleanTable.ofTwo _ 6 _) (Fin.append ctx.aRam ctx.p)).trans ?_
  rw [BooleanTable.extension_ofTwo]
  refine congrArg some (Finset.sum_congr rfl fun k _ => ?_)
  simp only [mleAt_wordBit, hpub.image k]
  rfl

end BinaryJoltQed.Verifier
