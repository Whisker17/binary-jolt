import BinaryJoltQed.Spec.Full.Proofs.Placement
import BinaryJoltQed.Spec.Full.Defs.Index

/-!
# Facts about the full index

A key family bounds the capacity of each record it admits. The opened advice table holds every
advice byte, and the static table of a valid key fits the scheduled rows. A Node shape is on the
`AdvisedSingle` route, which makes an admitted Node shape carry advice. A shared-record plan
reserves at least one M record. Under the obligations of
`Choices`, the canonical empty Node header has an admitted placement and no plan. From it, some Node
index passes every admission check.

## Main results

* `KeyFamily.capacity_le_of_admitsRecord`: the key bound on a capacity.
* `AdviceShape.byteLength_le`, `AdviceShape.logWords_le`: the advice table.
* `ValidMetadata.staticRowBits_le`: the static rows of a key.
* `JointPlan.integerReserved_pos`: the shared-record layout.
* `FullShape.IsNode.isAdvisedSingle`, `FullShape.IsNode.advice_isSome`: the Node route.
* `Choices.nodePlacement_admitted`: the placement of the canonical empty Node header.
* `exists_node_index`: an admitted Node index.
-/

namespace BinaryJoltQed.Full

open Bytecode

/-- A record that a key family admits has at most $2^{n_\max}$ slots. -/
theorem KeyFamily.capacity_le_of_admitsRecord {family : KeyFamily} {entry : RecordEntry}
    (h : family.admitsRecord entry = true) : entry.capacity ≤ 2 ^ family.nMax := by
  simp only [KeyFamily.admitsRecord, Bool.and_eq_true, decide_eq_true_eq] at h
  exact (le_two_pow_clog2 entry.capacity).trans (Nat.pow_le_pow_right (by decide) h.2)

/-- The opened advice table holds every advice byte. -/
theorem AdviceShape.byteLength_le (advice : AdviceShape) :
    advice.byteLength.toNat ≤ 8 * 2 ^ advice.logWords := by
  have words : (advice.byteLength.toNat + 7) / 8 ≤ 2 ^ advice.logWords :=
    (le_two_pow_clog2 _).trans (Nat.pow_le_pow_right (by decide) (le_max_right _ _))
  omega

/-- The opened advice table has at most `2^maxAdviceLogWords` words. -/
theorem AdviceShape.logWords_le (advice : AdviceShape) : advice.logWords ≤ maxAdviceLogWords :=
  advice.logWordsBounded

/-- The static table of a valid key has at most `maxStaticLogRows` row bits. -/
theorem ValidMetadata.staticRowBits_le {cfg : Configuration} (key : ValidMetadata cfg) :
    key.staticRowBits ≤ maxStaticLogRows := by
  have := key.staticFits
  have := key.imageRange
  simp only [ValidMetadata.staticRowBits, maxStaticLogRows, minLogImageWords,
    maxLogImageWords] at *
  omega

/-- A shared-record plan that admission accepts reserves at least one M record. -/
theorem JointPlan.integerReserved_pos {plan : JointPlan} {entries : RecordEntries} {width : ℕ}
    (hshared : plan.sharedWidth = some width) (h : plan.sharedLayoutAdmitted entries = true) :
    0 < integerReserved entries := by
  simp_all [JointPlan.sharedLayoutAdmitted, JointPlan.sharedLogRecords]

/-- A Node shape is on the `AdvisedSingle` route. -/
theorem FullShape.IsNode.isAdvisedSingle {shape : FullShape} (h : shape.IsNode) :
    shape.registration.isAdvisedSingle = true := by
  rw [h]; exact nodeFields_isAdvisedSingle

/-- A Node shape whose advice is admitted carries advice. -/
theorem FullShape.IsNode.advice_isSome {shape : FullShape} (h : shape.IsNode)
    (hadvice : shape.AdviceAdmitted) : shape.advice.isSome := by
  cases hs : shape.advice <;>
    simp_all [FullShape.AdviceAdmitted, FullShape.IsNode, nodeFields_requiresAdvice]

/-- The mirrors place the canonical empty Node header. The placement is admitted and fits the Node
row, and the planner selects no plan. The proof uses `allocateEmpty`, `placeIntegersEmpty` and
`planEmpty`. -/
theorem Choices.nodePlacement_admitted (choices : Choices) :
    ∃ placement, choices.nodePlacement = some placement ∧
      Placement.Admitted choices.toMirrors nodeLogT nodeLogKRam nodeLogKBytecode [] placement ∧
      nodeFields.geometryAdmitted nodeLogT nodeLogKRam nodeLogKBytecode [] placement = true ∧
      choices.jointPlan nodeFields.configuration nodeLogT [] placement = some none := by
  let native : NativeLayout := ⟨3, 4⟩
  let base : Placement :=
    ⟨native, native, none, native.logSheets nodeLogKBytecode nodeLogKRam,
      none, none, [], [], [], []⟩
  have layout : NativeLayout.default nodeLogKBytecode nodeLogKRam = some native := by
    decide
  have fits : nodeLogT + native.logSheets nodeLogKBytecode nodeLogKRam ≤ maxLogRows := by
    decide
  have alloc := choices.allocateEmpty nodeFields.configuration native nodeLogKBytecode
    nodeLogKRam nodeLogT fits
  have empty : choices.placeEmpty nodeFields.configuration nodeLogT nodeLogKRam nodeLogKBytecode =
      some base := by
    rw [Mirrors.placeEmpty, layout]
    simp [base, alloc, guard, fits]
  have retainedEmpty : choices.placeRetained nodeFields.configuration nodeLogT nodeLogKRam
      nodeLogKBytecode [] = some base := empty
  have integers := choices.placeIntegersEmpty _ _ _ _ _ (by decide) (by decide) empty
  have admitted := choices.placeIntegersAdmitted nodeFields.configuration nodeLogT nodeLogKRam
    nodeLogKBytecode [] base base rfl retainedEmpty integers
  refine ⟨base, ?_, admitted.1, ?_, ?_⟩
  · rw [Choices.nodePlacement, Mirrors.choosePlacement, layout]
    simp [guard, retainedEmpty, integers]
  · decide
  · rw [Mirrors.jointPlan, choices.planEmpty _ _ (by decide) (by decide)]
    rfl

/-- An empty committed program with the Node catalogue and a minimal image. -/
private def emptyNodeKey : ValidMetadata nodeFields.configuration where
  logKBytecode := nodeLogKBytecode
  pcBase := 0
  entryPc := 0
  lowestAddress := 0
  dimension := by decide
  entryAligned := rfl
  extent := 0
  imageStart := 0
  logImageWords := minLogImageWords
  families := (familyCodes nodeFields.configuration).map fun kind => ⟨kind, 0⟩
  familiesExact := rfl
  familiesBounded := by simp
  pcAligned := rfl
  extentFits := by decide
  noWrap := by decide
  staticFits := by decide
  imageRange := by decide

/-- A one-word region carrying a single byte of advice. -/
private def nodeAdvice : AdviceShape where
  startWord := 0
  capacityBytes := 8
  byteLength := 1
  nonempty := by decide
  within := by decide
  capacityPow2 := by decide
  startAligned := rfl
  logWordsBounded := by decide

/-- Some Node index passes every check the verifier makes before the proof body. The index carries
advice, and no replay is bound. -/
theorem exists_node_index (choices : Choices) :
    ∃ shape : FullShape, shape.IsNode ∧ shape.IndexAdmitted choices none ∧ shape.advice.isSome := by
  obtain ⟨placement, chosen, admitted, geometry, planned⟩ := choices.nodePlacement_admitted
  let shape : FullShape :=
    { registration := nodeFields
      logT := nodeLogT
      logKRam := UInt8.ofNat nodeLogKRam
      logKBytecode := nodeLogKBytecode
      records := []
      placement := placement
      plan := none
      program := .committed emptyNodeKey
      advice := some nodeAdvice }
  refine ⟨shape, rfl, ?_, rfl⟩
  refine
    { registration := nodeFields_valid
      dimensions := by
        change nodeFields.dimensionsAdmitted nodeLogT nodeLogKRam nodeLogKBytecode = true
        decide
      records := ⟨rfl, rfl⟩
      layout := ⟨by dsimp only [shape]; decide, rfl⟩
      capacities := by
        change nodeFields.capacitiesAdmitted nodeLogT [] = true
        decide
      placement := admitted
      geometry := geometry
      placementChosen := chosen
      plan := choices.planAdmitted nodeFields.configuration nodeLogT [] none rfl rfl
        (choices.planEmpty _ _ (by decide) (by decide))
      committedBits := by simp [shape]
      pointerChunks := by simp [shape]
      planChosen := planned
      program := by
        change ProgramIndex.Admitted nodeFields (.committed emptyNodeKey)
        rw [ProgramIndex.Admitted]
        decide
      key := ?_
      advice := ⟨rfl, nodeFields_supportsSingleAdvice, by dsimp only [shape]; decide⟩
      node := fun _ => ⟨rfl, fun _ => rfl⟩
      replay := by simp }
  intro key hk
  change ProgramIndex.committed emptyNodeKey = .committed key at hk
  injection hk with he
  subst key
  refine ⟨rfl, ?_, emptyNodeKey.extentFits, rfl, ?_, by simp [shape]⟩ <;>
    dsimp only [shape] <;> decide

end BinaryJoltQed.Full

/-! ### Epoch-1 key families -/

namespace BinaryJoltQed.Full.Epoch1

/-- The epoch-1 key check unfolds to its two parts: per entry, and per key family total. -/
theorem admitRecords_iff {families : List KeyFamily} {entries : RecordEntries} :
    admitRecords families entries = true ↔
      (∀ entry ∈ entries, ∃ family ∈ families, admitsRecord family entry = true) ∧
        ∀ family ∈ families, admitsFamilyTotal family entries = true := by
  simp [admitRecords]

/-- For a binary or crossing family, the total bound implies the per-class bound of every present
class. -/
theorem admitsRecord_of_admitsFamilyTotal {family : KeyFamily} {entries : RecordEntries}
    {entry : RecordEntry} (hentry : entry ∈ entries)
    (hcode : family.kind = entry.type.family.code)
    (hbound : entry.type.family.boundsFamilyTotal = true)
    (htotal : admitsFamilyTotal family entries = true) : admitsRecord family entry = true := by
  have decode (kind : FamilyKind) : familyOfCode kind.code = some kind := by
    cases kind <;> rfl
  have le : entry.capacity ≤ familyCapacity entries entry.type.family :=
    List.le_sum_of_mem (List.mem_map_of_mem (List.mem_filter.mpr ⟨hentry, by simp⟩))
  simp [admitsFamilyTotal, hcode, decode, hbound] at htotal
  simp only [admitsRecord, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq]
  refine ⟨hcode, le_trans ?_ htotal⟩
  change clog2 entry.capacity ≤ clog2 (familyCapacity entries entry.type.family)
  rw [clog2_eq_clog, clog2_eq_clog]
  exact Nat.clog_mono_right 2 le

/-- The per-class bounds alone do not imply the total bound: two GF classes of two records each
fit one index bit, but their table of four records does not. -/
theorem admitRecords_needs_total :
    [(⟨.gfMultiply 0, 2, some 0⟩ : RecordEntry), ⟨.gfMultiply 1, 2, some 0⟩].all
        (admitsRecord ⟨FamilyKind.gfMultiply.code, 1⟩) = true ∧
      admitRecords [⟨FamilyKind.gfMultiply.code, 1⟩]
        [⟨.gfMultiply 0, 2, some 0⟩, ⟨.gfMultiply 1, 2, some 0⟩] = false := by
  decide

end BinaryJoltQed.Full.Epoch1
