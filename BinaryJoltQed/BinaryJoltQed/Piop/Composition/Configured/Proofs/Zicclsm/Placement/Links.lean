import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Memory

/-!
# Link identities at the slot challenge

For a decoded family every key is constant or a multilinear word lift. Fixing
a failed family and its link draws gives a separately affine difference in
the six word coordinates, hence a nonzero polynomial carried by the slot check.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured.StraddlePlacement

open Interactive Protocol Verifier.Transcript Reduce.Ports Memory MvPolynomial
open private affine_weight CubeAffine CubeAffine.add CubeAffine.const CubeAffine.scale
  CubeAffine.scaleRight CubeAffine.sum CubeAffine.interpolate from
  BinaryJoltQed.Piop.Reduce.Ports.Proofs.EndpointSums
open private word_bit_slice from BinaryJoltQed.Piop.Composition.Proofs.Honest.ReadInput
open private Router.Slots.mleAt_eq_eval from BinaryJoltQed.Piop.Router.Slots.Proofs.Relation
open private renamed_degree from BinaryJoltQed.Piop.Reduce.Ports.Proofs.ZicclsmDecode

variable {g : PortGeometry} {B : OracleBundle} {a : Verifier.Admitted}
  {v : Reduce.Cycles.TableView a B}

private theorem affine_table (f : Fin (2 ^ 6) → F128) :
    CubeAffine (fun x => EvalContext.mleAt x f) := by
  apply CubeAffine.sum
  intro i
  exact CubeAffine.scaleRight _ (affine_weight _)

private theorem affine_word (w : BitVec 64) : CubeAffine (fun x => wordLift x w) :=
  affine_table fun i => if w.getLsbD i.val then 1 else 0

private theorem affine_key {f : StraddleFamily}
    {table : Vertex (g.recordBits f) → RecordRow f (g.shape f)}
    {d : Vertex (g.recordBits f) → Option Rv64i.StraddleRecord}
    (hd : TableDecodes (pointerReads g f) table d) (i : Vertex (g.recordBits f))
    (alpha : Straddle.LinkCoefficients) : CubeAffine (fun x =>
      let key := recordKey (pointerReads g f) x (table i)
      alpha.kind * key.1 + alpha.address * key.2.1 + alpha.value * key.2.2) := by
  specialize hd i
  cases hit : d i with
  | none =>
    rw [hit] at hd
    simp only [recordKey, RecordRow.flagValue, hd.1, bitValue, Bool.false_eq_true,
      ↓reduceIte, zero_mul, ite_self, Finset.sum_const_zero]
    exact CubeAffine.const _
  | some r =>
    rw [hit] at hd
    simp only [record_key_of_decodes g f _ _ r _ hd]
    apply CubeAffine.add
    · exact CubeAffine.add (CubeAffine.const _) (CubeAffine.scale _ (affine_word _))
    · apply CubeAffine.scale
      by_cases h : f = .store
      · simp only [ite_eq_left h]
        exact affine_word _
      · simp only [ite_eq_right h]
        exact affine_word _

private theorem affine_polynomial (r : (Fin 6 → F128) → F128) (affine : CubeAffine r) :
    ∃ p : MvPolynomial (Fin 17) F128, (∀ i, p.degreeOf i ≤ 2) ∧
      ∀ slot, eval slot p = r (EvalContext.slice slot 0 6) := by
  let table := fun i : Fin (2 ^ 6) => r (indexPoint 6 i.val)
  let ix : Fin 6 → Fin 17 := Fin.castLE (by decide)
  have inj : Function.Injective ix := fun _ _ h => Fin.ext (congrArg (@Fin.val 17) h)
  refine ⟨rename ix (MLE (fun i => table (finFunctionFinEquiv i))), ?_, ?_⟩
  · intro i
    exact (renamed_degree inj _ (fun _ => 1) (MLE_degreeOf _) i).trans (by decide)
  · intro slot
    rw [eval_rename, ← Router.Slots.mleAt_eq_eval, word_bit_slice]
    simp only [Equiv.apply_symm_apply]
    exact CubeAffine.interpolate affine (slot ∘ ix) rfl

set_option maxHeartbeats 500000 in
/-- A bad link identity leaves a nonzero residual at the common slot challenge. -/
theorem failed_link_residual (native : Bytecode.NativeConfiguration a)
    (placement : PortPlacement g v) (trace : B.Data → BitTable a)
    (records : B.Data → List Rv64i.StraddleRecord) (data : B.Data)
    (decode : Configured.Decodes placement data)
    (bad : ¬ ∀ x : Router.Cycles.Input a,
      (Composition.nativeRouter (bundle := B) g native trace records placement.tables x false).familyHolds () data) :
    ∃ p : MvPolynomial (Fin 17) F128, p ≠ 0 ∧ (∀ i, p.degreeOf i ≤ 2) ∧
      ∀ x : Router.Cycles.Input a,
        (Composition.nativeRouter (bundle := B) g native trace records placement.tables x false).familyHolds () data →
        eval x.slotPoint p = 0 := by
  simp only [Composition.nativeRouter] at bad
  push Not at bad
  obtain ⟨x, f, mem, linked, ne⟩ := bad
  obtain ⟨d, hd⟩ := decode f mem
  let draws := List.ofFn linked.links.draws
  let alpha := coefficients g draws f
  let point := recordPoint g draws f
  let table := placement.tables data f
  let bits := fieldTable (trace data)
  let left := fun b : Fin 6 → F128 =>
    ∑ i, let key := recordKey (pointerReads g f) b (table i)
         equalityWeight point (vertexPoint i) *
           (alpha.kind * key.1 + alpha.address * key.2.1 + alpha.value * key.2.2)
  let right := fun b : Fin 6 → F128 =>
    ∑ j : Fin (2 ^ a.logT),
      (∑ i, equalityWeight point (vertexPoint i) * (table i).selectorSum *
        cycleProduct (pointerReads g f) (indexPoint g.logCycles j.val) (table i)) *
      Straddle.linkValue (if f = .load then .load else .store) alpha
        (Tables.fetch a.widths bits (Bytecode.straddleRowTable native) j)
        (addressValue a.widths b (trace data j))
        (EvalContext.mleAt b fun k => Tables.rdPre a.widths bits native.pub k j)
        (EvalContext.mleAt b fun k => Tables.incTable bits k j)
  have lhs : CubeAffine left := by
    apply CubeAffine.sum
    intro i
    exact CubeAffine.scale _ (affine_key hd i alpha)
  have rhs : CubeAffine right := by
    apply CubeAffine.sum
    intro j
    apply CubeAffine.scale
    unfold Straddle.linkValue
    apply CubeAffine.add
    · exact CubeAffine.add (CubeAffine.const _) (CubeAffine.scale _ (affine_word _))
    · apply CubeAffine.scale
      apply CubeAffine.add (affine_table _)
      cases (if f = .load then Straddle.Family.load else .store) with
      | load => exact affine_table _
      | store => exact CubeAffine.const _
  obtain ⟨p, degree, value⟩ := affine_polynomial _ (CubeAffine.add lhs (CubeAffine.scale (-1) rhs))
  refine ⟨p, ?_, degree, ?_⟩
  · intro zero
    have atX := value x.slotPoint
    rw [zero, map_zero, neg_one_mul, ← sub_eq_add_neg] at atX
    exact ne (sub_eq_zero.mp atX.symm)
  · intro y ok
    rw [value, neg_one_mul, ← sub_eq_add_neg]
    exact sub_eq_zero.mpr (ok f mem linked)

end BinaryJoltQed.Piop.Composition.Configured.StraddlePlacement
