import BinaryJoltQed.Piop.Composition.Proofs.Selection

/-!
# The configurations in scope

Admission accepts exactly the four configurations whose extensions lie in {M, Zicclsm}.
These lemmas replace the mask-3 facts that the composed protocol used as evidence.

## Main results

* `inScope_iff_mask_le` identifies the scope with masks 0 to 3.
* `inScope_of_mask` places RV64IM_Zicclsm in scope.
* `scope_of_instance` shows that every admitted instance is in scope.
* `configured_of_scope` replaces `Composition.configured` without its Zicclsm conclusion.
* `straddle_enabled` shows that an occupied crossing family requires Zicclsm.
* `families_enabled` states the same for the port schedule as a whole.
-/

namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Integer.Bridge Reduce.Ports

variable {shape : Spec.Shape} {inst : Spec.Instance shape} {admitted : Verifier.Admitted}

-- CHECK: crates/binary-jolt-arith/src/configuration.rs::Configuration::ALL
/-- A configuration is in scope exactly when its mask is at most 3.
The masks 0 to 3 are RV64I, RV64IM, RV64I_Zicclsm and RV64IM_Zicclsm. -/
theorem inScope_iff_mask_le (configuration : Bytecode.Configuration) :
    configuration.InScope = true ↔ configuration.mask ≤ 3 := by
  obtain ⟨mul, straddle, carryless, field, keccak, bigint⟩ := configuration
  revert mul straddle carryless field keccak bigint
  decide

-- CHECK: crates/binary-jolt-arith/src/configuration.rs::Configuration::ALL
/-- RV64IM_Zicclsm is in scope. -/
theorem inScope_of_mask {configuration : Bytecode.Configuration} (mask : configuration.mask = 3) :
    configuration.InScope = true := by
  exact (inScope_iff_mask_le configuration).mpr mask.le

-- CHECK: crates/binary-jolt-verifier/src/statement/registration.rs::validate_registration_header
/-- Admission rejects every configuration outside the scope.
An admitted instance therefore fixes an in-scope configuration. -/
theorem scope_of_instance (inst : Spec.Instance shape) : shape.configuration.InScope = true := by
  exact inst.admitted.validRegistration.1

-- CHECK: crates/binary-jolt-verifier/src/hosting.rs::Hosting::with_port_schedule
/-- An in-scope configuration enables no extension beyond M and Zicclsm.
Unlike `Composition.configured`, this lemma does not conclude that Zicclsm is enabled. -/
theorem configured_of_scope {native : Memory.Bytecode.NativeConfiguration admitted}
    (rows : NativeRows inst native) (scope : shape.configuration.InScope = true) :
    native.configuration = { Bytecode.Configuration.rv64i with
      m := native.configuration.m, zicclsm := native.configuration.zicclsm } := by
  rw [rows.2.2.1]
  generalize shape.configuration = configuration at scope ⊢
  cases configuration
  simpa [Bytecode.Configuration.InScope, Bytecode.Configuration.rv64i, and_assoc] using scope

-- CHECK: crates/binary-jolt-verifier/src/statement/registration.rs::validate_registration_header
/-- The record domain admits a straddle record type only under Zicclsm, so a positive straddle
capacity implies that the configuration enables Zicclsm.
`crates/binary-jolt-verifier/src/admission/descriptor/capacity.rs::RegistrationDescriptor::check_capacities` -/
theorem straddle_enabled (inst : Spec.Instance shape) (family : StraddleFamily)
    (occupied : (PortGeometry.ofAdmitted inst.admitted).occupied family = true) :
    (nativeConfiguration inst).configuration.zicclsm = true := by
  let rs := inst.admitted.header.records
  let seen := shape.registration.recordTypes.filter fun ty => (rs.get ty).isSome
  let keys := rs.map Full.RecordEntry.type
  have distinct : seen.Nodup := by
    apply List.Nodup.filter
    unfold Spec.Registration.recordTypes
    cases shape.registration.configuration.zicclsm <;>
      cases shape.registration.configuration.m <;> decide
  have keyOf (ty) (present : (rs.get ty).isSome) : ty ∈ keys.toFinset := by
    obtain ⟨e, he⟩ := Option.isSome_iff_exists.mp present
    have hit := List.find?_some (p := fun a : Full.RecordEntry => a.type == ty) he
    exact List.mem_toFinset.mpr (List.mem_map.mpr
      ⟨e, List.mem_of_find?_eq_some he, eq_of_beq hit⟩)
  have subset : seen.toFinset ⊆ keys.toFinset :=
    fun ty h => keyOf ty (List.mem_filter.mp (List.mem_toFinset.mp h)).2
  have checked := inst.admitted.recordsValid
  simp only [Spec.recordsAdmitted, Bool.and_eq_true, beq_iff_eq] at checked
  have length : seen.length = rs.length := checked.1.2
  have same : seen.toFinset = keys.toFinset := by
    apply Finset.eq_of_subset_of_card_le subset
    rw [List.toFinset_card_of_nodup distinct, length]
    exact (List.toFinset_card_le _).trans_eq (List.length_map ..)
  let ty := family.headerFamily.recordType
  change (rs.capacityOf ty != 0) = true at occupied
  have mem : ty ∈ keys.toFinset := by
    apply keyOf
    cases h : rs.get ty with
    | none => simp [Full.RecordEntries.capacityOf, h] at occupied
    | some => rfl
  rw [← same] at mem
  have covered := (List.mem_filter.mp (List.mem_toFinset.mp mem)).1
  change shape.registration.configuration.zicclsm = true
  by_contra off
  cases family <;> cases m : shape.registration.configuration.m <;>
    simp [Spec.Registration.recordTypes, off, m, ty, StraddleFamily.headerFamily,
      Spec.StraddleFamily.recordType] at covered
  all_goals obtain ⟨_, _, eq⟩ := List.mem_map.mp covered; contradiction

-- CHECK: crates/binary-jolt-verifier/src/hosting.rs::Hosting::with_port_schedule
/-- A port schedule with an occupied family requires Zicclsm.
The ports-only host of the empty branch needs this fact in place of mask 3. -/
theorem families_enabled (inst : Spec.Instance shape)
    (occupied : (!(occupiedFamilies (PortGeometry.ofAdmitted inst.admitted)).isEmpty) = true) :
    (nativeConfiguration inst).configuration.zicclsm = true := by
  rw [Bool.not_eq_true', List.isEmpty_eq_false_iff_exists_mem] at occupied
  obtain ⟨family, member⟩ := occupied
  exact straddle_enabled inst family (List.mem_filter.mp member).2

end BinaryJoltQed.Piop.Composition.Configured
