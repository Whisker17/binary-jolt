import BinaryJoltQed.Piop.Integer.Records.Defs.Selected
import BinaryJoltQed.Piop.Integer.Records.Proofs.Committed
import BinaryJoltQed.Piop.Integer.Records.Proofs.NativeProgram
import BinaryJoltQed.Piop.Integer.Records.Proofs.Prepared.Order
import BinaryJoltQed.Piop.Integer.Records.Proofs.Selected.Geometry
import BinaryJoltQed.Piop.Integer.Records.Proofs.Selected.Plan
import BinaryJoltQed.Piop.Integer.Records.Proofs.Selected.Suffix
import BinaryJoltQed.Piop.Integer.Records.Proofs.Witness.Admission

/-!
# The M placement recovered from admission

The integer descriptor and the arithmetic plan come from the same header. The
program and the sparse checks read the same sheets, including the straddle prefix.

## Main definitions

* `PhysicalLayout.front` pairs the selected placement with the sparse plan.
* `BridgeProgram` records the public inputs and source order of the bridge.

## Main results

* `selected_packing` constructs the sparse plan and proves selection of the physical layout.
* `selected_program` supplies the public program for any bundle of the original sheets.
-/

namespace BinaryJoltQed.Piop.Integer.Records

open Interactive Protocol.Tables

variable {shape : Spec.Shape} (inst : Spec.Instance shape)

/-- Successful admission retains the BitZ plan of the submitted shape. -/
private theorem acceptedPlan : inst.admitted.bitzPlan = shape.bitzPlan := by
  have ok := inst.accepted
  unfold Spec.admitHeader at ok
  have valid := inst.admitted.validRegistration
  simp only [valid.1, valid.2.1, valid, ↓reduceIte, ↓reduceDIte] at ok
  have base : Spec.admitBase inst.statement shape.logT inst.header.logKRam.toNat inst.header.finalPc =
      .ok inst.base := (Spec.acceptedFields inst).2.2
  simp only [Spec.Instance.header] at base
  simp only [base, Except.mapError, bind, Except.bind, pure, Except.pure,
    throw, throwThe, MonadExceptOf.throw] at ok
  simp only [ite_eq_iff, dite_eq_iff, reduceCtorEq, Except.ok.injEq, and_false,
    or_false, exists_false] at ok
  obtain ⟨_, _, _, _, _, _, _, _, result⟩ := ok
  first
    | exact congrArg Spec.Admitted.bitzPlan result.symm
    | exact congrArg Spec.Admitted.bitzPlan result

/-- Regrouping the address chunks preserves both dimensions of the public rows. -/
private theorem public_rows :
    ∃ rows : PublicRows (logKRam inst.admitted.widths) (logKBytecode inst.admitted.widths),
      HEq rows inst.base.pub := by
  rw [(Spec.selectedDimensions inst).1, (Spec.selectedDimensions inst).2]
  exact ⟨_, HEq.rfl⟩

/-- Every positive capacity has a domain in the registration. Admission counts
the registered types that occur in the header and checks that it counted every entry.
`crates/binary-jolt-verifier/src/admission/descriptor/capacity.rs::RegistrationDescriptor::check_capacities` -/
private theorem registered_type (t : Full.RecordType)
    (positive : inst.header.records.capacityOf t ≠ 0) : t ∈ shape.registration.recordTypes := by
  let entries := inst.header.records
  let present := shape.registration.recordTypes.filter fun k => (entries.get k).isSome
  have checked := inst.admitted.recordsValid
  rw [(Spec.acceptedFields inst).1] at checked
  simp only [Spec.recordsAdmitted, Bool.and_eq_true, beq_iff_eq] at checked
  have len : present.length = entries.length := checked.1.2
  have unique : shape.registration.recordTypes.Nodup := by
    unfold Spec.Registration.recordTypes
    cases shape.registration.configuration.zicclsm <;> cases shape.registration.configuration.m <;> decide
  have subset : present.toFinset ⊆ (entries.map Full.RecordEntry.type).toFinset := by
    intro k hk
    obtain ⟨_, found⟩ := List.mem_filter.mp (List.mem_toFinset.mp hk)
    obtain ⟨entry, get⟩ := Option.isSome_iff_exists.mp found
    have same := List.find?_some (p := fun e : Full.RecordEntry => e.type == k) get
    exact List.mem_toFinset.mpr (List.mem_map.mpr ⟨entry, List.mem_of_find?_eq_some get,
      eq_of_beq same⟩)
  have same := Finset.eq_of_subset_of_card_le subset (by
    rw [List.toFinset_card_of_nodup (unique.filter _), len]
    exact (List.toFinset_card_le _).trans_eq (List.length_map _))
  unfold Full.RecordEntries.capacityOf at positive
  cases get : inst.header.records.get t with
  | none => simp [get] at positive
  | some entry =>
    have key := List.find?_some (p := fun e : Full.RecordEntry => e.type == t) get
    have mem : t ∈ (entries.map Full.RecordEntry.type).toFinset :=
      List.mem_toFinset.mpr (List.mem_map.mpr ⟨entry, List.mem_of_find?_eq_some get,
        eq_of_beq key⟩)
    rw [← same] at mem
    exact (List.mem_filter.mp (List.mem_toFinset.mp mem)).1

/-- A reserved M class requires M even when the class has no live records.
`crates/binary-jolt-verifier/src/admission/descriptor/capacity.rs::RegistrationDescriptor::check_capacities` -/
theorem live_configuration (live : (∑ op, inst.header.integerCapacity op) ≠ 0) :
    shape.configuration.m = true ∧ shape.configuration.zbc = false ∧
      shape.configuration.xgf128 = false ∧ shape.configuration.xkeccak = false ∧
      shape.configuration.xbigint = false := by
  have scope := inst.admitted.validRegistration.1
  simp only [Bytecode.Configuration.InScope, Bool.and_eq_true, Bool.not_eq_true'] at scope
  refine ⟨?_, scope.1.1.1, scope.1.1.2, scope.1.2, scope.2⟩
  by_contra disabled
  apply live
  apply Finset.sum_eq_zero
  intro i _
  by_contra pos
  have mem := registered_type inst (.m i) pos
  unfold Spec.Shape.configuration at disabled
  cases shape.registration.configuration.zicclsm <;>
    simp [Spec.Registration.recordTypes, disabled] at mem

-- CHECK: crates/binary-jolt-verifier/src/statement/registration.rs::validate_registration_header
-- returns the checked layout and plan. `selected_parameters` and `selected_sparse` read
-- both choices back from admission. `selected_checks` separates the earlier families.
/-- A header with M capacity determines an admitted packing whose sparse plan lays out the
declared capacities. Every write that preserves cells outside the M rectangles preserves the
earlier families in particular.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected` -/
theorem selected_packing (live : (∑ op, inst.header.integerCapacity op) ≠ 0) :
    ∃ (layout : PhysicalLayout inst) (sparse : SparsePlan),
      let p := layout.placement inst
      inst.admitted.bitzPlan.bind (arithmeticPlan inst.header.integerCapacity inst.header.integerCount) = some sparse ∧
      sparse.rootCapacity = sparse.capacity ∧
      sparse.layout.counts = (fun op => inst.header.integerCount op.index) ∧
      p.Selected inst.admitted (some sparse) ∧ p.Admitted ∧
      (∀ (witness template : p.Witness) table, p.Preserves witness table template →
        p.PreservesPrefix inst.admitted witness template) ∧
      ∀ Rest carried, (layout.front inst sparse Rest carried).Admitted ↔ sparse.Admitted := by
  obtain ⟨header, placement, _⟩ := Spec.acceptedFields inst
  have reserved := Spec.capacityReserved inst live
  obtain ⟨interleave, chunks, padded, allowed, selected⟩ :=
    selected_parameters (Spec.shapeLayout inst).1 reserved
  obtain ⟨rows, sameRows⟩ := public_rows inst
  let layout : PhysicalLayout inst :=
    ⟨rows, padded, (Spec.adviceLayout shape.placement.integerCapacity interleave chunks).inWord,
      chunks⟩
  let p := layout.placement inst
  have suffix : p.UsesSuffix inst.admitted := by
    apply selected_suffix p _ header.symm (capacities := shape.placement.integerCapacity) rfl
      (fun op => Spec.capacityBound inst op.index) (Spec.capacityFits inst) reserved allowed interleave
    · rw [placement]; exact selected
    · simp only [p, PhysicalLayout.placement, layout]
    · rw [placement]; rfl
  have valid := inst.admitted.bitzPlanValid
  rw [header] at valid
  obtain ⟨plan, chosen⟩ : ∃ plan, inst.admitted.bitzPlan = some plan := by
    cases h : inst.admitted.bitzPlan with
    | some plan => exact ⟨_, rfl⟩
    | none =>
      rw [h] at valid
      simp only [Spec.bitzPlanAdmitted, List.isEmpty_iff] at valid
      apply False.elim
      apply live
      apply Finset.sum_eq_zero
      intro op _
      by_contra active
      have mem : op ∈ Spec.presentClasses inst.header.integerCapacity :=
        List.mem_filter.mpr ⟨List.mem_finRange _, decide_eq_true active⟩
      rw [valid] at mem
      exact List.not_mem_nil mem
  rw [chosen] at valid
  obtain ⟨sparse, recovered, bound, counts, capacity, uses⟩ :=
    selected_sparse valid inst.header.integerCount (Spec.headerLive _ (Spec.headerEntries inst))
  have ok : p.Selected inst.admitted (some sparse) := by
    refine ⟨?_, header.symm, rfl, (Spec.selectedDimensions inst).1,
      (Spec.selectedDimensions inst).2, sameRows, congrArg Spec.Placement.logSheets placement.symm,
      suffix, ?_, ?_⟩
    · rw [placement, acceptedPlan inst, (Spec.baseFields inst).1]
      exact inst.accepted
    · exact congrArg (fun f op => f (MOpcode.index op)) (Spec.placementCapacity inst)
    · rw [chosen]
      refine ⟨counts, ?_, uses⟩
      rw [bound, Spec.BitzPlan.bound_capacities]
      exact congrArg (fun f op => f (MOpcode.index op)) (Spec.placementCapacity inst).symm
  obtain ⟨admitted, _, preserves, _⟩ := selected_checks p inst.admitted (some sparse) ok
  refine ⟨layout, sparse, by rw [chosen, Option.bind_some]; exact recovered, capacity, counts, ok, admitted, preserves, ?_⟩
  intro Rest carried
  exact ⟨fun front => front.2 sparse rfl, fun accepted =>
    ⟨ok, fun other mem => (Option.some.inj mem) ▸ accepted⟩⟩

/-- A nonempty straddle family requires the misaligned access extension.
`crates/binary-jolt-verifier/src/admission/descriptor/capacity.rs::RegistrationDescriptor::check_capacities` -/
private theorem enabled (family : Spec.StraddleFamily)
    (active : (inst.header.familySlots family != 0) = true) : shape.configuration.zicclsm := by
  have mem := registered_type inst family.recordType (by simpa [Spec.Header.familySlots] using active)
  by_contra disabled
  unfold Spec.Shape.configuration at disabled
  unfold Spec.Registration.recordTypes at mem
  simp [disabled] at mem
  obtain ⟨i, _, eq⟩ := List.mem_map.mp mem.2
  cases family <;> cases eq

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register
-- uses the configured rows from `nativeProgram` and the source list from `prepared_order`.
-- `selected_packing` supplies the placement and `witnessOf` reads the original sheets.
/-- The prepared program reads the straddle families and the M table from a single bundle.
The header reserves the M pointer even when every live count is zero.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
theorem selected_program (live : (∑ op, inst.header.integerCapacity op) ≠ 0)
    (layout : PhysicalLayout inst) (sparse : SparsePlan)
    (selected : (layout.placement inst).Selected inst.admitted (some sparse))
    (bundle : OracleBundle) (read : bundle.Data → Spec.Instance.Sheets shape) :
    ∃ program : BridgeProgram (layout.placement inst) bundle,
      program.straddles = inst.decodeStraddle ∘ read ∧
      program.load = (inst.header.familySlots .load != 0) ∧
      program.store = (inst.header.familySlots .store != 0) := by
  obtain ⟨a, b, trace, widths, config, rows⟩ := nativeProgram inst
  have reserved : 0 < (MOpcode.all.map (layout.placement inst).capacity).sum := by
    rw [census_sum (layout.placement inst) (capacities := shape.placement.integerCapacity) rfl]
    exact Nat.pos_of_ne_zero (Spec.capacityReserved inst live)
  obtain ⟨count, order, planned, _⟩ := prepared_order (layout.placement inst).capacity reserved
  obtain ⟨m, zbc, gf, keccak, bigint⟩ := live_configuration inst live
  have configured : b.configuration = { Bytecode.Configuration.rv64i with
      m := true, zicclsm := b.configuration.zicclsm } := by
    rw [config]
    change shape.configuration = _
    conv_lhs =>
      change Bytecode.Configuration.mk shape.configuration.m shape.configuration.zicclsm
        shape.configuration.zbc shape.configuration.xgf128 shape.configuration.xkeccak
        shape.configuration.xbigint
      rw [m, zbc, gf, keccak, bigint]
    rfl
  exact ⟨⟨a, b, configured, trace, config, widths, rows.trans selected.2.2.2.2.2.1.symm, count,
    order, planned, inst.header.familySlots .load != 0, inst.header.familySlots .store != 0,
    by rw [config]; exact enabled inst .load, by rw [config]; exact enabled inst .store,
    inst.decodeStraddle ∘ read⟩, rfl, rfl, rfl⟩

end BinaryJoltQed.Piop.Integer.Records
