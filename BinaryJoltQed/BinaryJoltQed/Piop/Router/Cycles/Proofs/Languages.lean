import BinaryJoltQed.Exec.Committed
import BinaryJoltQed.Piop.Router.Cycles.Statements

/-!
# What the languages of the router cycle Sum-check mean for the catalogue

## Main statements

* `input_language_iff_catalogue_folds`: proof of `InputLanguageIffCatalogueFolds`.
* `output_language_iff_catalogue_openings`: proof of `OutputLanguageIffCatalogueOpenings`.
-/

namespace BinaryJoltQed.Piop.Router.Cycles

open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Stages.Router.Cycles (Values)
open EvalContext (mleAt slice)

section Extensions

variable {F : Type} [Field F] [CharP F 2] {m n : ℕ}

/-- The integer index of a Boolean point concatenates its low and high indices. -/
private theorem index_concat (v : Fin (m + n) → Fin 2) :
    BooleanTable.index v = Tables.concat (BooleanTable.index (BooleanTable.low v))
      (BooleanTable.index (BooleanTable.high v)) := by
  apply Fin.ext
  simp only [BooleanTable.index, Tables.concat, finFunctionFinEquiv_apply, BooleanTable.low,
    BooleanTable.high]
  rw [Fin.sum_univ_add]
  simp only [Fin.val_castAdd, Fin.val_natAdd, pow_add, mul_left_comm _ (2 ^ m), ← Finset.mul_sum]

/-- Extension at an appended point is successive extension over the two index ranges. -/
private theorem mleAt_append (x : Fin m → F) (y : Fin n → F) (f : Fin (2 ^ (m + n)) → F) :
    mleAt (Fin.append x y) f = mleAt x fun a => mleAt y fun b => f (Tables.concat a b) := by
  rw [← Exec.BooleanTable.extension_ofOne _ f,
    ← Exec.BooleanTable.extension_ofTwo (fun a b => f (Tables.concat a b))]
  exact congrArg (fun g => mleAt (Fin.append x y) g)
    (by funext k; exact congrArg f (index_concat (finFunctionFinEquiv.symm k)))

omit [CharP F 2] in
/-- A constant left factor passes through a multilinear extension. -/
private theorem mleAt_mul_left (x : Fin m → F) (c : F) (f : Fin (2 ^ m) → F) :
    mleAt x (fun a => c * f a) = c * mleAt x f := by
  simp only [mleAt, Finset.mul_sum, mul_left_comm c]

omit [CharP F 2] in
/-- A constant right factor passes through a multilinear extension. -/
private theorem mleAt_mul_right (x : Fin m → F) (f : Fin (2 ^ m) → F) (c : F) :
    mleAt x (fun a => f a * c) = mleAt x f * c := by
  simp only [mleAt, Finset.sum_mul, mul_assoc]

omit [CharP F 2] in
/-- A multilinear extension commutes with a finite sum of tables. -/
private theorem mleAt_sum {ι : Type} [Fintype ι] (x : Fin m → F) (f : Fin (2 ^ m) → ι → F) :
    mleAt x (fun a => ∑ i, f a i) = ∑ i, mleAt x fun a => f a i := by
  simp only [mleAt, Finset.mul_sum]
  rw [Finset.sum_comm]

/-- A product on two disjoint digits extends as the product of the two extensions. -/
private theorem mleAt_two_digits (x : Fin 3 → F) (y : Fin 4 → F)
    (f : Fin 8 → F) (g : Fin 16 → F) :
    mleAt (Fin.append x y) (fun k => f (Tables.slice k 0 3) * g (Tables.slice k 3 4)) =
      mleAt x f * mleAt y g := by
  have hDigits (a : Fin (2 ^ 3)) (b : Fin (2 ^ 4)) :
      Tables.slice (Tables.concat a b) 0 3 = a ∧ Tables.slice (Tables.concat a b) 3 4 = b := by
    constructor <;> apply Fin.ext <;> simp only [Tables.slice, Tables.concat] <;> omega
  rw [mleAt_append]
  simp only [(hDigits _ _).1, (hDigits _ _).2, mleAt_mul_left, mleAt_mul_right]

/-- Three successive three-bit digits give three independent extension factors. -/
private theorem mleAt_three_digits (x y z : Fin 3 → F) (f g h : Fin 8 → F) :
    mleAt (Fin.append (Fin.append x y) z) (fun k =>
      f (Tables.slice k 0 3) * g (Tables.slice k 3 3) * h (Tables.slice k 6 3)) =
      mleAt x f * mleAt y g * mleAt z h := by
  have hDigits (a b c : Fin (2 ^ 3)) :
      let k := Tables.concat (Tables.concat a b) c
      Tables.slice k 0 3 = a ∧ Tables.slice k 3 3 = b ∧ Tables.slice k 6 3 = c := by
    dsimp only
    refine ⟨?_, ?_, ?_⟩ <;> apply Fin.ext <;> simp only [Tables.slice, Tables.concat] <;> omega
  rw [mleAt_append, mleAt_append]
  simp only [(hDigits _ _ _).1, (hDigits _ _ _).2.1, (hDigits _ _ _).2.2, mleAt_mul_left,
    mleAt_mul_right]

end Extensions

variable {admitted : Admitted}

/-- The selector at the router's slots is the product of its three padded factors. -/
private theorem selector_extension (x : Fin 17 → F128) (witness : BitTable admitted)
    (r : Tables.LaneRouter) (j : Fin (2 ^ admitted.logT)) :
    mleAt (fun i => x (r.selectSlot i))
      (fun a => Tables.select admitted.widths (fieldTable witness) admitted.pub r a j) =
      selectorFactors admitted x witness r 0 j * selectorFactors admitted x witness r 1 j *
        selectorFactors admitted x witness r 2 j := by
  cases r with
  | variant =>
    have hPoint : (fun i => x (Tables.LaneRouter.variant.selectSlot i)) = slice x 10 6 := by
      funext i; fin_cases i <;> rfl
    rw [hPoint]
    simp [selectorFactors]
    rfl
  | memory =>
    have hPoint : (fun i => x (Tables.LaneRouter.memory.selectSlot i)) =
        Fin.append (slice x 6 3) (slice x 11 4) := by funext i; fin_cases i <;> rfl
    rw [hPoint]
    simp [selectorFactors]
    exact mleAt_two_digits _ _ (fun a => Tables.posTable (fieldTable witness) 0 a j)
      (fun b => Tables.accessKind admitted.widths (fieldTable witness) admitted.pub b j)
  | shift =>
    have hPoint : (fun i => x (Tables.LaneRouter.shift.selectSlot i)) =
        Fin.append (Fin.append (slice x 6 3) (slice x 9 3)) (slice x 12 3) := by
      funext i; fin_cases i <;> rfl
    rw [hPoint]
    exact mleAt_three_digits _ _ _ (fun a => Tables.posTable (fieldTable witness) 0 a j)
      (fun b => Tables.posTable (fieldTable witness) 1 b j)
      (fun c => Tables.shiftKind admitted.widths (fieldTable witness) admitted.pub c j)
  | compare =>
    have hPoint : (fun i => x (Tables.LaneRouter.compare.selectSlot i)) =
        Fin.append (Fin.append (slice x 6 3) (slice x 9 3)) (slice x 14 3) := by
      funext i; fin_cases i <;> rfl
    rw [hPoint]
    exact mleAt_three_digits _ _ _ (fun a => Tables.posTable (fieldTable witness) 0 a j)
      (fun b => Tables.posTable (fieldTable witness) 1 b j)
      (fun c => Tables.keyKind admitted.widths (fieldTable witness) admitted.pub c j)
  | branch =>
    have hEmpty (p : Fin 0 → F128) (f : Fin (2 ^ 0) → F128) : mleAt p f = f 0 := by
      simp [mleAt, Protocol.eq]
    refine (hEmpty _ _).trans ?_
    simp [Tables.select, selectorFactors]

/-- Extending the fold in its two arguments leaves the cycle sum of the five factors. -/
private theorem fold_extension (input : Input admitted) (witness : BitTable admitted) (k : Fin 5) :
    let r := memberRouter k
    mleAt (fun i => input.slotPoint (r.sourceSlot i)) (fun s =>
      mleAt (fun i => input.slotPoint (r.selectSlot i))
        (Tables.routerFold admitted.widths (fieldTable witness) admitted.pub
          (equalityTable admitted input.outerCyclePoint) r s)) =
      memberCubeSum admitted input witness k := by
  dsimp only
  unfold Tables.routerFold
  simp only [mleAt_sum, mleAt_mul_left, selector_extension, mleAt_mul_right]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Fin.prod_univ_five]
  simp [memberFactors, sourceFactor, cycleFactor, mul_assoc]

/-- The input language holds exactly when each fold claim is the catalogue's router fold
opening. -/
theorem input_language_iff_catalogue_folds : InputLanguageIffCatalogueFolds := by
  intro admitted context hAgree input witness hSlot hCycle
  change (∀ k, input.folds k = memberCubeSum admitted input witness k) ↔ _
  apply forall_congr'
  intro k
  have hOpening : openingValue context (contextTable hAgree.logT witness)
      (foldPoint context (memberCatalogueRouter k))
      ⟨.virtual (.routerFold (memberCatalogueRouter k)), .routerShort⟩ =
      mleAt (context.sourcePoint (memberRouter k)) (fun s =>
        mleAt (context.selectPoint (memberRouter k))
          (Tables.routerFold context.widths (contextTable hAgree.logT witness) context.pub
            (fun j => Protocol.eq context.r₁ (Protocol.bits j)) (memberRouter k) s)) := by
    refine Eq.trans ?_ (Exec.BooleanTable.extension_ofTwo _ _ _)
    exact dite_eq_left rfl
  rw [hOpening, ← fold_extension]
  have hLength := hAgree.logT
  have hWidths := hAgree.widths
  have hRows := hAgree.pub
  cases context
  dsimp only at hLength hWidths hRows hSlot hCycle ⊢
  subst hLength hWidths hSlot
  cases eq_of_heq hRows
  simp only [Fin.cast_refl] at hCycle
  have hOuter := funext hCycle
  subst hOuter
  rfl

/-- A successful array opening gives the catalogue value at the same coordinates. -/
private theorem openingValue_of_specOpening {context : EvalContext F128}
    {table : Fin (2 ^ context.logT) → Fin 256 → F128} {opening : OpeningId}
    {point : Array F128} {value : F128}
    (h : Exec.specOpening (PolynomialId.table context table opening.polynomial) point =
      some value) :
    value = openingValue context table (fun i : Fin point.size => point[i]) opening := by
  unfold Exec.specOpening at h
  unfold openingValue
  cases hTable : PolynomialId.table context table opening.polynomial with
  | none => simp [hTable] at h
  | some t =>
    rw [hTable] at h
    dsimp only at h ⊢
    split at h
    · rename_i hArity
      rw [dite_eq_left hArity.symm]
      exact (Option.some.inj h).symm
    · contradiction

/-- Opening an address-by-cycle table extends first at the address, then at the cycle point. -/
private theorem specOpening_twoPart {m n : ℕ} (f : Fin (2 ^ m) → Fin (2 ^ n) → F128)
    (x : Fin m → F128) (y : Fin n → F128) :
    Exec.specOpening (some (BooleanTable.ofTwo m n f)) (Exec.twoPart x y) =
      some (mleAt y fun j => mleAt x fun a => f a j) := by
  rw [Exec.twoPart, Exec.ofFn_append_ofFn]
  refine (Exec.specOpening_ofFn (BooleanTable.ofTwo m n f) (Fin.append x y)).trans ?_
  rw [Exec.extension_ofTwo]
  simp only [Fin.append_left, Fin.append_right]

/-- A cycle-only table opens directly at the cycle point. -/
private theorem specOpening_onePart {n : ℕ} (f : Fin (2 ^ n) → F128) (y : Fin n → F128) :
    Exec.specOpening (some (BooleanTable.ofOne n f)) (Array.ofFn y) = some (mleAt y f) :=
  (Exec.specOpening_ofFn (BooleanTable.ofOne n f) y).trans
    (congrArg some (Exec.BooleanTable.extension_ofOne n f y))

/-- Each polynomial with a router cycle point reads its field of the honest message. -/
private theorem openingsAt_catalogue {context : EvalContext F128}
    (hAgree : context.PublicAgrees admitted) (output : Output admitted)
    (witness : BitTable admitted) (hSlot : context.x = output.slotPoint)
    (hCycle : ∀ j, context.r₃ j = output.cyclePoint (Fin.cast hAgree.logT j))
    (p : PolynomialId) (point : Array F128) (hPoint : Exec.routerCyclePoint context p = some point) :
    Exec.specOpening (PolynomialId.table context (contextTable hAgree.logT witness) p) point =
      some ((openingsAt admitted output.slotPoint output.cyclePoint witness).at p) := by
  obtain ⟨hVariant, hShift, hAccess, hKey⟩ := context.factorPoint_eq_slice
  have hLength := hAgree.logT
  have hWidths := hAgree.widths
  have hRows := hAgree.pub
  cases context
  dsimp only at hLength hWidths hRows hSlot hCycle
  subst hLength hWidths hSlot
  cases eq_of_heq hRows
  simp only [Fin.cast_refl] at hCycle
  have hThird := funext hCycle
  subst hThird
  cases p with
  | static => contradiction
  | committed q | virtual q =>
    cases q <;> simp only [Exec.routerCyclePoint, reduceCtorEq, Option.some.injEq] at hPoint
    all_goals
      subst point
      simp only [PolynomialId.table, CommittedPolynomial.table, VirtualPolynomial.table,
        hVariant, hShift, hAccess, hKey]
      first
      | exact specOpening_twoPart _ _ _
      | exact specOpening_onePart _ _

/-- Equality on one producing opening per field determines all 18 wire values. -/
private theorem values_eq_of_openings (context : EvalContext F128) (v w : Values)
    (h : ∀ (opening : OpeningId) (point : Array F128),
      Exec.isRouterCycleOpening context.logT opening = true →
      Exec.routerCyclePoint context opening.polynomial = some point →
      v.at opening.polynomial = w.at opening.polynomial) : v = w := by
  cases v
  cases w
  rw [Values.mk.injEq]
  exact ⟨h ⟨.virtual .rs1Value, .routerCycleVariant⟩ _ rfl rfl,
    h ⟨.virtual .rs2Value, .routerCycleVariant⟩ _ rfl rfl,
    h ⟨.virtual .rdPreValue, .routerCycleVariant⟩ _ rfl rfl,
    h ⟨.virtual .imm, .routerCycleVariant⟩ _ rfl rfl,
    h ⟨.virtual .fallThroughPC, .routerCycleVariant⟩ _ rfl rfl,
    h ⟨.virtual .pcPlusImm, .routerCycleVariant⟩ _ rfl rfl,
    h ⟨.virtual .pc, .routerCycleVariant⟩ _ rfl rfl,
    h ⟨.virtual .nextPC, .routerCycleVariant⟩ _ rfl rfl,
    h ⟨.committed .variantBits, .routerCycleVariant⟩ _ rfl rfl,
    h ⟨.virtual .variant, .routerCycleVariant⟩ _ rfl rfl,
    h ⟨.virtual .shiftKind, .routerCycleShift⟩ _ rfl rfl,
    h ⟨.committed .posRa0, .routerCycleShift⟩ _ rfl rfl,
    h ⟨.committed .posRa1, .routerCycleShift⟩ _ rfl rfl,
    h ⟨.virtual .ramReadValue, .routerCycleMemory⟩ _ rfl rfl,
    h ⟨.virtual .accessKind, .routerCycleMemory⟩ _ rfl rfl,
    h ⟨.virtual .keyKind, .routerCycleCompare⟩ _ rfl rfl,
    h ⟨.virtual .branch, .routerCycleBranch⟩ _ rfl rfl,
    h ⟨.committed .shouldBranch, .routerCycleBranch⟩ _ rfl rfl⟩

/-- The output language holds exactly when each reported value is the catalogue's router cycle
opening of its polynomial. -/
theorem output_language_iff_catalogue_openings : OutputLanguageIffCatalogueOpenings := by
  intro admitted context hAgree output witness hSlot hCycle
  change output.values = openingsAt admitted output.slotPoint output.cyclePoint witness ↔ _
  have hValue (opening : OpeningId) (point : Array F128)
      (hPoint : Exec.routerCyclePoint context opening.polynomial = some point) :
      (openingsAt admitted output.slotPoint output.cyclePoint witness).at opening.polynomial =
        openingValue context (contextTable hAgree.logT witness)
          (fun i : Fin point.size => point[i]) opening :=
    openingValue_of_specOpening
      (openingsAt_catalogue hAgree output witness hSlot hCycle _ _ hPoint)
  constructor
  · intro hValues opening point _ hPoint
    rw [hValues]
    exact hValue opening point hPoint
  · intro hOpenings
    apply values_eq_of_openings context
    intro opening point hMember hPoint
    exact (hOpenings opening point hMember hPoint).trans (hValue opening point hPoint).symm

end BinaryJoltQed.Piop.Router.Cycles
