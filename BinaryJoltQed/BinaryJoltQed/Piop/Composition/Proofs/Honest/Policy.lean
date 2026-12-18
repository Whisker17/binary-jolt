import BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.PackingRows
import BinaryJoltQed.Spec.Proofs.Statements

/-!
# Honest headers under a capacity policy

A successful policy preserves the integer census and covers every crossing. A pinned
profile can reserve slots even when their live count is zero. Admission separately
checks the total charge and selects the placement used by the honest sheets.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

namespace BinaryJoltQed.Piop.Composition.Policy

open Spec Constraints.Run
open private classRepresentative from BinaryJoltQed.Spec.Proofs.RunHeader

variable {shape : Shape} {inst : Instance shape} {n : ℕ} {policy : CapacityPolicy}
  {h : Header shape.configuration shape.logT} {pinned : Full.RecordType → ℕ}

/-- The profile's zero capacity is legal only for an empty class.
`crates/binary-jolt-prover/src/family/capacity.rs::CapacityPolicy::capacity` -/
private theorem profile_capacity (ty : Full.RecordType) (count : ℕ) :
    (CapacityPolicy.profile pinned).capacity ty count =
      if count ≤ pinned ty ∧ pinned ty < 2 ^ 32 then some (pinned ty) else none := by
  simp only [CapacityPolicy.capacity]
  split_ifs <;> first | rfl | omega | exact congrArg some (by omega)

/-- A failed capacity check anywhere in the catalogue rejects the whole block.
`crates/binary-jolt-prover/src/family/counts.rs::FamilyCallCounts::declarations` -/
private theorem profile_records (inst : Instance shape) (n : ℕ) (pinned : Full.RecordType → ℕ) :
    let count := runRecordCount inst n
    let present := fun ty => decide (pinned ty ≠ 0)
    let entry := fun ty : Full.RecordType =>
      (⟨ty, pinned ty, if ty.isInteger then some (count ty) else none⟩ : Full.RecordEntry)
    ∀ rs, honestRecords inst n (.profile pinned) = some rs ↔
      (∀ ty, count ty ≤ pinned ty ∧ pinned ty < 2 ^ 32) ∧
      rs = (Full.RecordType.all.filter present).map entry := by
  intro count present entry
  let fits := fun ty => count ty ≤ pinned ty ∧ pinned ty < 2 ^ 32
  have build : honestRecords inst n (.profile pinned) =
      if ∀ ty ∈ Full.RecordType.all, fits ty then
        some ((Full.RecordType.all.filter present).map entry) else none := by
    unfold honestRecords
    simp only [profile_capacity]
    generalize Full.RecordType.all = types
    induction types with
    | nil => simp
    | cons ty types ih =>
      rw [List.filterMapM_cons, ih]
      simp only [List.forall_mem_cons]
      by_cases ok : fits ty
      · have pass : runRecordCount inst n ty ≤ pinned ty ∧ pinned ty < 2 ^ 32 := ok
        rw [ite_eq_left pass]
        simp only [ok, true_and]
        by_cases zero : pinned ty = 0 <;> simp [zero, present, entry, count]
        split <;> rfl
      · have fail : ¬(runRecordCount inst n ty ≤ pinned ty ∧ pinned ty < 2 ^ 32) := ok
        rw [ite_eq_right fail]
        simp [ok]
  have all : (∀ ty ∈ Full.RecordType.all, fits ty) ↔ ∀ ty, fits ty :=
    ⟨fun ok ty => ok ty (by cases ty <;> simp [Full.RecordType.all]), fun ok ty _ => ok ty⟩
  intro rs
  rw [build]
  split
  · rename_i ok
    exact ⟨fun eq => ⟨all.mp ok, (Option.some.inj eq).symm⟩, fun h => congrArg some h.2.symm⟩
  · rename_i bad
    exact ⟨fun impossible => by contradiction, fun ok => (bad (all.mpr ok.1)).elim⟩

/-- A profile produces a header exactly when every count fits its 32-bit reservation.
This checks the prover's declaration before the verifier checks the total charge.
`crates/binary-jolt-prover/src/family/capacity.rs::CapacityPolicy::capacity` -/
theorem profile_iff :
    (∃ h, honestHeader inst n (.profile pinned) = some h) ↔
      ∀ ty, runRecordCount inst n ty ≤ pinned ty ∧ pinned ty < 2 ^ 32 := by
  constructor
  · rintro ⟨h, success⟩
    obtain ⟨rs, built, _⟩ := Option.map_eq_some_iff.mp success
    exact ((profile_records inst n pinned rs).mp built).1
  · intro fits
    exact ⟨_, Option.map_eq_some_iff.mpr
      ⟨_, (profile_records inst n pinned _).mpr ⟨fits, rfl⟩, rfl⟩⟩

/-- Both an undersized reservation and an omitted live type reject the header.
`crates/binary-jolt-prover/src/family/capacity.rs::CapacityPolicy::capacity` -/
theorem profile_rejects (ty : Full.RecordType) (short : pinned ty < runRecordCount inst n ty) :
    honestHeader inst n (.profile pinned) = none := by
  cases success : honestHeader inst n (.profile pinned) with
  | none => rfl
  | some h => exact absurd (profile_iff.mp ⟨h, success⟩ ty).1 (not_le.mpr short)

/-- Omitting a live type fails even when all other capacities suffice.
`crates/binary-jolt-prover/src/family/capacity.rs::CapacityPolicy::capacity` -/
theorem profile_omitted (ty : Full.RecordType) (omitted : pinned ty = 0)
    (live : 0 < runRecordCount inst n ty) :
    honestHeader inst n (.profile pinned) = none :=
  profile_rejects ty (omitted.trans_lt live)

/-- Positive reservations appear in type order, with a live word only for integer records.
`crates/binary-jolt-prover/src/family/counts.rs::FamilyCallCounts::declarations` -/
theorem profile_entries (success : honestHeader inst n (.profile pinned) = some h) :
    h.records.valid = true ∧ ∀ ty, h.records.get ty =
      if pinned ty = 0 then none else
        some ⟨ty, pinned ty, if ty.isInteger then some (runRecordCount inst n ty) else none⟩ := by
  obtain ⟨rs, built, rfl⟩ := Option.map_eq_some_iff.mp success
  obtain ⟨fits, rfl⟩ := (profile_records inst n pinned rs).mp built
  let present := fun ty => decide (pinned ty ≠ 0)
  let entry := fun ty : Full.RecordType =>
    (⟨ty, pinned ty, if ty.isInteger then some (runRecordCount inst n ty) else none⟩ :
      Full.RecordEntry)
  let records := (Full.RecordType.all.filter present).map entry
  have valid : Full.RecordEntries.valid records = true := by
    rw [Full.RecordEntries.valid, Bool.and_eq_true, List.all_eq_true, increasingIds,
      List.pairwise_map]
    constructor
    · intro e he
      obtain ⟨ty, member, rfl⟩ := List.mem_map.mp he
      have nz : pinned ty ≠ 0 := of_decide_eq_true (List.mem_filter.mp member).2
      cases eq : ty.isInteger <;>
        simp [entry, Full.RecordEntry.valid, eq, Nat.pos_of_ne_zero nz, (fits ty).1] <;>
        exact (fits ty).2
    · have sorted : Full.RecordType.all.Pairwise (fun x y => x.id < y.id) := by decide
      unfold records
      rw [List.pairwise_map]
      exact sorted.filter _
  refine ⟨valid, ?_⟩
  intro ty
  change Full.RecordEntries.get records ty = if pinned ty = 0 then none else some (entry ty)
  split
  · rename_i zero
    rw [Full.RecordEntries.get, List.find?_eq_none]
    intro e he
    obtain ⟨t, member, rfl⟩ := List.mem_map.mp he
    have nz : pinned t ≠ 0 := of_decide_eq_true (List.mem_filter.mp member).2
    exact fun hit => nz ((congrArg pinned (eq_of_beq hit : t = ty)).trans zero)
  · rename_i nz
    have member : ty ∈ Full.RecordType.all := by cases ty <;> simp [Full.RecordType.all]
    exact lookupEntry (uniqueTypes valid)
      (List.mem_map.mpr ⟨ty, List.mem_filter.mpr ⟨member, decide_eq_true nz⟩, rfl⟩ :
        entry ty ∈ records)

/-- An unused pinned M class keeps its reservation and explicitly reports zero live records.
`crates/binary-jolt-prover/src/family/counts.rs::FamilyCallCounts::declarations` -/
theorem pinned_unused (success : honestHeader inst n (.profile pinned) = some h)
    (i : Fin Verifier.mClassCount) (reserved : 0 < pinned (.m i))
    (unused : runIntegerCount inst n i = 0) :
    h.records.get (.m i) = some ⟨.m i, pinned (.m i), some 0⟩ := by
  rw [(profile_entries success).2, ite_eq_right reserved.ne']
  simp [Full.RecordType.isInteger, runRecordCount, unused]

/-- Both policies give valid entries, the exact policy capacities and the live integer census.
`crates/binary-jolt-prover/src/family/counts.rs::FamilyCallCounts::declarations` -/
theorem recordFacts (bound : n ≤ 2 ^ shape.logT) (success : honestHeader inst n policy = some h) :
    h.records.valid = true ∧ ∀ ty,
      policy.capacity ty (runRecordCount inst n ty) = some (h.records.capacityOf ty) ∧
      runRecordCount inst n ty ≤ h.records.capacityOf ty ∧
      (ty.isInteger = true → h.records.liveCount ty = runRecordCount inst n ty) := by
  cases policy with
  | ladder =>
    obtain ⟨_, built, valid, facts⟩ := honestRecordFacts inst bound
    cases Option.some.inj (success.symm.trans built)
    exact ⟨valid, facts⟩
  | profile pinned =>
    obtain ⟨valid, entries⟩ := profile_entries success
    refine ⟨valid, fun ty => ?_⟩
    have fits := profile_iff.mp ⟨h, success⟩ ty
    rw [profile_capacity, ite_eq_left fits, Full.RecordEntries.capacityOf, Full.RecordEntries.liveCount,
      entries]
    by_cases zero : pinned ty = 0
    · have empty := Nat.eq_zero_of_le_zero (fits.1.trans_eq zero)
      simp [zero, empty]
    · cases ty.isInteger <;> simp [zero, fits.1]

/-- The selected placement uses the policy capacity even for an unused opcode or crossing
family. Each M class still has exactly its own live count.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::with_live_counts`
`crates/binary-jolt-prover/src/family/counts.rs::FamilyCallCounts::declarations` -/
theorem reservations (bound : n ≤ 2 ^ shape.logT)
    (success : honestHeader inst n policy = some inst.header) :
    (∀ i, inst.header.integerCount i = runIntegerCount inst n i ∧
      policy.capacity (.m i) (runIntegerCount inst n i) =
        some (shape.placement.integerCapacity i)) ∧
    ∀ f, policy.capacity f.recordType (runStraddleCount inst n f) =
      some (inst.header.familySlots f) := by
  have facts := (recordFacts bound success).2
  rw [placementCapacity inst]
  refine ⟨fun i => ⟨(facts (.m i)).2.2 rfl, (facts (.m i)).1⟩, ?_⟩
  intro f
  cases f
  · exact (facts .straddleLoad).1
  · exact (facts .straddleStore).1

/-- The M counts agree with Sail class by class. Load and store crossings each fit
their own reservation.
`crates/binary-jolt-prover/src/family/counts.rs::FamilyWitness::straddle_counts`
`crates/binary-jolt-prover/src/integer.rs::IntegerRecords::new` -/
theorem census {states : Fin (n + 1) → SailState} (bound : n ≤ 2 ^ shape.logT)
    (run : AdmissibleRun inst n states) (success : honestHeader inst n policy = some h) :
    (∀ i, h.integerCount i = integerCount inst.source states i) ∧
    ∀ f, straddleCount inst.source states f ≤ h.familySlots f := by
  have facts := (recordFacts bound success).2
  constructor
  · intro i
    obtain ⟨op, rfl⟩ := classRepresentative i
    exact ((facts (.m _)).2.2 rfl).trans (integerCensus run bound op).2.1
  · intro f
    cases f
    · exact (crossingCensus run bound .load).2.1.symm.trans_le (facts .straddleLoad).2.1
    · exact (crossingCensus run bound .store).2.1.symm.trans_le (facts .straddleStore).2.1

/-- An admitted plan covers the total number of live M records, including when
some of its reserved classes are empty.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected` -/
theorem fitsCapacity {states : Fin (n + 1) → SailState} (bound : n ≤ 2 ^ shape.logT)
    (run : AdmissibleRun inst n states) (success : honestHeader inst n policy = some h)
    {plan : Option BitzPlan} (valid : bitzPlanAdmitted h.integerCapacity plan = true) :
    FitsCapacity h plan inst.source states := by
  obtain ⟨counts, crossings⟩ := census bound run success
  refine ⟨fun i => (counts i).symm.le, ?_, crossings⟩
  intro p mem
  have present : plan = some p := mem
  rw [present] at valid
  have selected : selectedPlan h.integerCapacity = some p := of_decide_eq_true valid
  exact (Finset.sum_le_sum fun i _ =>
    (counts i).symm.trans_le (headerLive h (recordFacts bound success).1 i)).trans
      (selectedSlots selected)

variable {sheets : Witness shape}

/-- The policy only chooses record capacities. The run fixes the halt PC, and the
admitted shape fixes the RAM and per-sheet trace exponents.
`crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness::trace_exponent` -/
theorem trace (success : honestHeader inst n policy = some inst.header) :
    haltPc inst n = inst.finalPc ∧ inst.header.logKRam = shape.logKRam ∧
      ∀ sheets : Witness shape, honestTraceExponent (cycleCount sheets) = some inst.header.logT := by
  obtain ⟨_, _, eq⟩ := Option.map_eq_some_iff.mp success
  exact ⟨congrArg Header.finalPc eq, congrArg Header.logKRam eq.symm,
    traceExponent_of_witness inst⟩

/-- Specializing to the ladder recovers the original honest input on exactly the same sheets.
`crates/binary-jolt-prover/src/family/capacity.rs::CapacityRule::round` -/
theorem default_iff :
    Nonempty (HonestProverInput inst sheets) ↔ ∃ n, SailRelation inst n ∧
      honestHeader inst n .ladder = some inst.header ∧ HonestTable inst n sheets := by
  constructor
  · rintro ⟨input⟩
    exact ⟨input.steps, input.run, input.header, input.table⟩
  · rintro ⟨n, run, success, honest⟩
    exact ⟨⟨n, run, success, (trace success).2.2 sheets, honest⟩⟩

open Rv64i Protocol

/-- At the selected widths the padded machine run has the declared live counts,
fits the crossing tables and preserves protected RAM.
`crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness::prepare_with_ram` -/
theorem padded (run : SailRelation inst n) (success : honestHeader inst n policy = some inst.header) :
    let rows := publicRows inst
    let window := machineWindow inst
    let initial := Run.initialState rows
    ValidInstance shape.configuration shape.logT inst.admitted.widths rows
      window.lowestAddress inst.source ∧
    (∀ op, mCount inst.source window initial (2 ^ shape.logT) op =
      inst.witnessGeometry.integerLive op) ∧
    (∀ family, crossingCount inst.source window initial (2 ^ shape.logT) family ≤
      inst.witnessGeometry.straddleCapacity family) ∧
    ∃ state, HonestPremises (logT := shape.logT) shape.configuration inst.admitted.widths
      rows inst.source window inst.statement.panic state ∧
      RunKeeps inst.source window (2 ^ shape.logT) initial
        (ProtectedWord inst.base.protectedWords) := by
  obtain ⟨states, execution, _⟩ := run.run
  obtain ⟨counts, capacities⟩ := census run.withinTrace execution success
  obtain ⟨integer, crossing⟩ := MachineProof.census inst execution run.withinTrace
  have valid := (MachineProof.selectedRows inst).2
  obtain ⟨low, flag⟩ := MachineProof.windowFields inst
  rw [← low] at valid
  refine ⟨valid, fun op => (integer op).trans (counts _).symm,
    fun f => (crossing f).trans_le (capacities _), ?_⟩
  have final := (trace success).1
  have selected := (MachineProof.atDimensions inst (fun window rows =>
    Run.CodeProtected window.lowestAddress rows inst.base.protectedWords ∧
    Machine.Run.AdmissibleSailRun inst.source (ramImage inst.base) window rows
      inst.statement.panic (ProtectedWord inst.base.protectedWords) n states)).mpr
    ⟨(source_rows_and_code_protected shape inst).2.2.1, machineOfPublic execution final⟩
  have windowEq : windowOf shape.configuration (Tables.logKRam inst.admitted.widths)
      (machineWindow inst).lowestAddress valid.windowAligned valid.windowFits =
      machineWindow inst := by
    unfold windowOf
    rw [← flag]
  have paddedRun := Machine.Run.honestPremises_of_sailRun shape.configuration shape.logT
    inst.admitted.widths (publicRows inst) (machineWindow inst).lowestAddress inst.source
    valid (ramImage inst.base) inst.statement.panic inst.base.protectedWords n states
  dsimp only at paddedRun
  rw [windowEq] at paddedRun
  exact paddedRun run.withinTrace selected.1 selected.2

/-- Decoding the original sheets recovers the native columns exactly and the committed
parts of both record lists up to permutation, even without an integer placement.
`crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness::prepare_with_ram` -/
theorem placement (run : SailRelation inst n) (success : honestHeader inst n policy = some inst.header)
    (honest : HonestTable inst n sheets) :
    ∃ table straddles integer,
      HonestEncoding shape.configuration Integer.encodeIntegerFields inst.admitted.widths
        (publicRows inst) inst.source (machineWindow inst) (Run.initialState (publicRows inst))
        (2 ^ shape.logT) table straddles integer ∧
      sheets = inst.placeRecords table straddles integer ∧
      inst.witnessGeometry.Fits straddles integer ∧
      inst.witnessGeometry.Projects sheets table straddles integer := by
  obtain ⟨_, counts, capacities, state, premises, _⟩ := padded run success
  obtain ⟨table, rs, ms, encoding, rfl⟩ := honest.encoding
  exact ⟨table, rs, ms, encoding, rfl, honest_witness_projects _ _ _ _ _ _ _ state _ table rs ms _
    (Integer.Records.selected_lawful inst) (witnessGeometry_lawful shape inst).1
    counts capacities premises.runs encoding⟩

open private decoded_encoding from BinaryJoltQed.Piop.Composition.Proofs.Honest.Trace

/-- The native rows and decoded crossings encode the same run on either schedule.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_records` -/
theorem projected (run : SailRelation inst n) (success : honestHeader inst n policy = some inst.header)
    (honest : HonestTable inst n sheets) :
    ∃ table integer,
      HonestEncoding shape.configuration Integer.encodeIntegerFields inst.admitted.widths
        (publicRows inst) inst.source (machineWindow inst) (Run.initialState (publicRows inst))
        (2 ^ shape.logT) table (inst.decodeStraddle sheets) integer ∧
      NativeAgree inst.admitted.widths (sheets ⟨0, Nat.two_pow_pos _⟩) table := by
  obtain ⟨table, _, integer, encoding, _, _, projection⟩ := placement run success honest
  exact ⟨table, integer, decoded_encoding encoding projection.straddle,
    fun j c used => projection.native j c (used.trans_le (witnessGeometry_lawful shape inst).1)⟩

/-- The configured arithmetic front reads the same honest sheets, including spare ranks.
`crates/binary-jolt-prover/src/bitz/placement.rs::write` -/
theorem packed_execution (live : Configured.LivePlan inst) (run : SailRelation inst n)
    (success : honestHeader inst n policy = some inst.header) (honest : HonestTable inst n sheets) :
    ∃ execution : Integer.HonestPlacement live.front.stage.plan, execution.witness = sheets := by
  obtain ⟨valid, counts, capacities, state, premises, _⟩ := padded run success
  obtain ⟨table, rs, ms, encoding, placed⟩ := honest.encoding
  exact ⟨⟨inst.source, machineWindow inst, state, table, rs, ms,
    valid, premises.windowFlag, premises.runs, encoding, live.packed_lawful,
    (witnessGeometry_lawful shape inst).1,
    fun op => (counts op).trans (congrFun live.valid.population op), capacities⟩, placed.symm⟩

/-- The mask-3 schedule uses the same packing as its configured specialization.
`crates/binary-jolt-prover/src/bitz/placement.rs::write` -/
theorem packed_execution_mask3 (live : LivePlan inst) (run : SailRelation inst n)
    (success : honestHeader inst n policy = some inst.header) (honest : HonestTable inst n sheets) :
    ∃ execution : Integer.HonestPlacement live.front.stage.plan, execution.witness = sheets :=
  packed_execution (Configured.LivePlan.ofMask live) run success honest

end BinaryJoltQed.Piop.Composition.Policy
