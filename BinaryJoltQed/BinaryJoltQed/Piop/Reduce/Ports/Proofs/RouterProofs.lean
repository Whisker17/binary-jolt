import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Columns
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.WordProofs

/-!
# Routing decoded records and counting straddles

At an arbitrary cycle point the record weights select the corresponding weighted cycle
reads. At a Boolean cycle point the link count counts live slots naming that cycle in the field.
-/

namespace BinaryJoltQed.Piop.Reduce.Ports

open Interactive Verifier.Transcript BinaryJoltQed.Rv64i

/-- The link weights sum the selected pointer reads weighted by the record point. -/
def LinkWeightsSum : Prop :=
  ∀ {O : OracleBundle} (geometry : PortGeometry) (family : StraddleFamily)
    (reads : PointerReads geometry family) (view : O.Data → PortTables geometry)
    (input : PortInput geometry) (data : O.Data),
    Hosted.cubeSum ((linkWeightsMember geometry family reads view input).summand data) =
      ∑ slot, equalityWeight (input.family family).linkPoint (vertexPoint slot) *
        (view data family slot).selectorSum * cycleProduct reads input.shared.link (view data family slot)

/-- The multilinear extension is the weighted sum over the Boolean cycle indices. -/
private theorem table_expansion {n : ℕ} (v : Fin (2 ^ n) → F128) (p : Fin n → F128) :
    Straddle.tableValue v p = ∑ j, v j * Protocol.eq p (Protocol.bits j) := by
  rw [Straddle.tableValue, CompPoly.CMlPolynomialEval.eval_ofFn_eq_MvPolynomial_MLE',
    MvPolynomial.MLE'_eval]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [mul_comm, ← Protocol.eq_eq_eqTilde, ← vertex_cast, ← vertex_bits, Equiv.apply_symm_apply]
  simp [Protocol.eq, add_right_comm]

/-- No selector contributes in an inactive slot. -/
private theorem inactive_selector {g : PortGeometry} {f : StraddleFamily}
    (t : RecordRow f (g.shape f)) (h : ∀ flag, t.flag flag = false) :
    t.selectorSum = 0 := by
  simp [RecordRow.selectorSum, RecordRow.flagValue, bitValue, h]

/-- Both router sums refer to exactly the same decoded slots as the record members. -/
theorem deriveRouter (hp : PointerReadsOfDecodes) (hWeight : LinkWeightsSum)
    (hTable : LinkTableSumEq) : RouterSumsEq := by
  intro O g f view data input decoded reads upstream records ht
  have bound (i) (r) (he : records i = some r) : r.cycle < 2^g.logCycles := by
    have h : Decodes reads (view data f (recordVertex _ i.val)) r := by
      specialize ht (recordVertex _ i.val)
      change decoded _ = _ at he
      simpa only [he] using ht
    exact h.cycleBound
  constructor
  · rw [hWeight, table_expansion, sum_recordWeight records bound, ← Equiv.sum_comp finFunctionFinEquiv]
    refine Finset.sum_congr rfl fun s _ => ?_
    simp only [records, vertex_recovered, vertex_bits, upstream]
    specialize ht s
    cases he : decoded s with
    | none =>
      rw [he] at ht
      simp [inactive_selector _ ht.1]
    | some r =>
      rw [he] at ht
      rw [selector_live ht, (hp _ _ _ _ _ ht).1]
      simp [equalityWeight, indexPoint]
  · rw [hTable, Straddle.recordLinkSum, ← Equiv.sum_comp finFunctionFinEquiv]
    refine Finset.sum_congr rfl fun s _ => ?_
    simp only [records, vertex_recovered, vertex_bits, upstream]
    specialize ht s
    cases he : decoded s with
    | none =>
      rw [he] at ht
      simp [recordKey, RecordRow.flagValue, bitValue, ht.1]
    | some r =>
      rw [he] at ht
      rw [deriveKey hp _ _ _ _ _ _ ht, lift_address]
      cases f <;>
        simp [Straddle.recordLinkValue, Straddle.recordValueWord, StraddleFamily.store,
          kindCode, wordLift, equalityWeight]

/-- Any Boolean cycle point can be used as the link point of an input. -/
private def countInput (g : PortGeometry) (p : Fin g.logCycles → F128) : PortInput g :=
  ⟨⟨p, 0, 0, 0, 0⟩, none, fun family =>
    ⟨⟨0, 0, 0, 0, 0, by cases family; exact (); exact ⟨0, 0⟩⟩, ⟨0, 0, 0⟩, 0, 0, 0, 0⟩⟩

/-- The link count at a Boolean cycle point counts the records naming the cycle. -/
private theorem count_at_cycle (hp : PointerReadsOfDecodes) (hc : LinkCountSumEq)
    {O : OracleBundle} (g : PortGeometry) (f : StraddleFamily)
    (reads : PointerReads g f) (view : O.Data → PortTables g) (data : O.Data)
    (decoded : Vertex (g.recordBits f) → Option StraddleRecord)
    (ht : TableDecodes reads (view data f) decoded) (j : ℕ) (hj : j < 2^g.logCycles) :
    Hosted.cubeSum ((linkCountMember g f reads view
      (countInput g (indexPoint g.logCycles j))).summand data) = (decodedAt decoded j).card := by
  rw [hc, decodedAt, ← Finset.sum_boole]
  refine Finset.sum_congr rfl fun s _ => ?_
  specialize ht s
  cases he : decoded s with
  | none =>
    rw [he] at ht
    simp [inactive_selector _ ht.1]
  | some r =>
    rw [he] at ht
    rw [selector_live ht, (hp _ _ _ _ _ ht).1]
    simp [countInput, equalityWeight, indexPoint, Protocol.eq_bits, Fin.ext_iff,
      Nat.mod_eq_of_lt hj, Nat.mod_eq_of_lt ht.cycleBound, eq_comm]

/-- Boolean cycle points isolate the parity required by the router. -/
theorem deriveParity (hp : PointerReadsOfDecodes) (hCount : LinkCountSumEq) :
    StraddleCountOfLinkCount := by
  intro O g reads view data decoded count straddle ht hc hr j hj
  have hFamily (f : StraddleFamily) (hf : f ∈ occupiedFamilies g) :
      count f (indexPoint g.logCycles j) = (decodedAt (decoded f) j).card :=
    (hc f hf (countInput g (indexPoint g.logCycles j))).trans
      (count_at_cycle hp hCount g f (reads f) view data (decoded f) (ht f hf) j hj)
  have hRouter := hr (indexPoint g.logCycles j)
  rw [Finset.sum_eq_single_of_mem j (Finset.mem_range.mpr hj)] at hRouter
  · rw [List.map_congr_left hFamily] at hRouter
    simpa [equalityWeight, Protocol.eq_bits, indexPoint, Nat.cast_list_sum, Function.comp_def] using hRouter
  · intro k hk hne
    simp [equalityWeight, indexPoint, Protocol.eq_bits, Fin.ext_iff, Nat.mod_eq_of_lt hj,
      Nat.mod_eq_of_lt (Finset.mem_range.mp hk), Ne.symm hne]

end BinaryJoltQed.Piop.Reduce.Ports
