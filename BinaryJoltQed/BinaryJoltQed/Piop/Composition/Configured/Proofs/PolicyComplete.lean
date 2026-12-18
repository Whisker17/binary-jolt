import BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.Completion
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.Disjoint
import BinaryJoltQed.Piop.Composition.Configured.Statements
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Policy

/-!
# Completeness under a capacity policy

The admitted header determines which batches run. The Sail execution determines
the live records. In particular, an M reservation with no live records still
requires the arithmetic front, registration and pointer checks.
-/

namespace BinaryJoltQed.Piop.Composition

open Spec

/-- A single run supplies both the policy header and the committed sheets. Admission
of the instance checks the header and selects the placement. The trace exponent
follows from the header equality by `Policy.trace`.
`crates/binary-jolt-prover/src/family/counts.rs::FamilyCallCounts::declarations`
`crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness::prepare_with_ram` -/
def Policy.Input (policy : CapacityPolicy) {shape : Shape} (inst : Instance shape)
    (sheets : Witness shape) : Prop :=
  ∃ n, SailRelation inst n ∧ honestHeader inst n policy = some inst.header ∧ HonestTable inst n sheets

/-- The ladder recovers the original input relation, including its trace exponent check.
`crates/binary-jolt-prover/src/family/capacity.rs::CapacityRule::round` -/
theorem Policy.input_ladder {shape : Shape} (inst : Instance shape) (sheets : Witness shape) :
    Policy.Input .ladder inst sheets = Nonempty (HonestProverInput inst sheets) :=
  propext Policy.default_iff.symm

namespace Configured

variable {policy : CapacityPolicy}

section Native

open Interactive Protocol Verifier.Transcript Constraints.Run

variable {shape : Shape} {inst : Instance shape} {sheets : Witness shape}

/-- Every honest input satisfies the configured equations and protects the designated words. -/
private theorem policy_equations (input : Policy.Input policy inst sheets) :
    let bits := traceBits (shape := shape) sheets
    let records := inst.decodeStraddle sheets
    let widths := inst.admitted.widths
    (∀ point : Fin shape.logT → F128,
      Constraints.Run.ConstraintEquations shape.configuration widths bits records
        (publicRows inst) inst.base.lowestAddress.toBitVec (routes inst) inst.statement.panic
        point (Run.columnRow bits point)) ∧
    Constraints.Run.ProtectionHolds widths bits records (publicRows inst)
      inst.base.protectedWords := by
  obtain ⟨_, run, header, honest⟩ := input
  obtain ⟨valid, _, capacities, state, premises, keeps⟩ := Policy.padded run header
  obtain ⟨table, integer, encoding, agree⟩ := Policy.projected run header honest
  have realize : RoutesRealize shape.configuration inst.admitted.widths (publicRows inst)
      (machineWindow inst).lowestAddress (routes inst) := by
    rw [machineWindow_low]
    exact (Router.Slots.canonical_routes_realize_witness _ _ _ _
      inst.admitted.validRegistration.1 _).2
  have absent : (routes inst).straddleLoad = false →
      crossingCount inst.source (machineWindow inst) (Run.initialState (publicRows inst))
        (2 ^ shape.logT) .load = 0 := by
    intro empty
    change decide (0 < inst.header.familySlots .load) = false at empty
    exact Nat.eq_zero_of_le_zero ((capacities .load).trans (Nat.le_of_not_gt
      (of_decide_eq_false empty)))
  have normal := MachineProof.noExpansion (cfg := shape.configuration)
    inst.admitted.validRegistration.1
  let native := fun j c => (Tables.ofBool (table j c) : F128)
  have checks : ∀ point : Fin shape.logT → F128,
      ConstraintEquations shape.configuration inst.admitted.widths native
        (inst.decodeStraddle sheets) (publicRows inst) (machineWindow inst).lowestAddress
        (routes inst) inst.statement.panic point (Run.columnRow native point) := by
    cases enabled : shape.configuration.zicclsm with
    | true => exact Machine.Run.Replay.equations ⟨enabled, normal⟩ premises encoding F128 realize absent
    | false =>
      exact Machine.Run.AlignedEncoding.equations
        ⟨⟨enabled, normal⟩, valid.programAligned⟩ premises encoding F128 realize
  have protectedStores : ProtectionHolds inst.admitted.widths native
      (inst.decodeStraddle sheets) (publicRows inst) inst.base.protectedWords := by
    cases enabled : shape.configuration.zicclsm with
    | true => exact Machine.Run.Replay.protection ⟨enabled, normal⟩ premises encoding F128 _ keeps
    | false =>
      exact Machine.Run.AlignedEncoding.protection
        ⟨⟨enabled, normal⟩, valid.programAligned⟩ premises encoding F128 _ keeps
  constructor
  · intro point
    have equations := agree.equations (checks point)
    rw [machineWindow_low] at equations
    exact equations
  · obtain ⟨stores, records⟩ := protectedStores
    have reads := agree.reads F128
    refine ⟨?_, records⟩
    unfold ProtectedStoresKeep Tables.store traceBits
    rw [reads.ramEq, reads.incEq, reads.fetchEq]
    exact stores

/-- Both routers see the same native checks after reindexing the trace and public rows. -/
private theorem policy_native (input : Policy.Input policy inst sheets)
    {admitted : Verifier.Admitted}
    {native : Memory.Bytecode.NativeConfiguration admitted} (rows : NativeRows inst native)
    (table : BitTable admitted) (same : HEq table (sheets ⟨0, Nat.two_pow_pos _⟩)) :
    NativeChecks admitted.logT admitted.widths native.pub native.configuration
      admitted.lowestAddress.toBitVec admitted.protectedWords admitted.statement.panic
      ((Reduce.Ports.PortGeometry.ofAdmitted inst.admitted).occupied .load) table
      (inst.decodeStraddle sheets) := by
  obtain ⟨time, widths, cfg, pub, low, protectedWords, panic⟩ := rows
  have reindex (t : ℕ) (w : Layout.ChunkWidths)
      (p : Tables.PublicRows (Tables.logKRam w) (Tables.logKBytecode w))
      (trace : Fin (2 ^ t) → Fin 256 → Bool) (ht : t = shape.logT)
      (hw : w = inst.admitted.widths) (hp : HEq p (publicRows inst))
      (hh : HEq trace (sheets ⟨0, Nat.two_pow_pos _⟩)) :
      NativeChecks t w p shape.configuration inst.base.lowestAddress.toBitVec
        inst.base.protectedWords inst.statement.panic (decide (0 < inst.header.familySlots .load))
        trace (inst.decodeStraddle sheets) := by
    subst t w
    obtain rfl := eq_of_heq hp
    obtain rfl := eq_of_heq hh
    obtain ⟨checks, protection⟩ := policy_equations input
    have eqs := checks 0
    have lanes := (MachineProof.residualsIff eqs.routedWitness eqs.straddleRecords).mpr eqs.laneRows
    have facts : CrossingFacts inst sheets := by
      refine ⟨lanes, eqs.chunksOneHot, ?_⟩
      obtain ⟨bound, bits, embed, cycles⟩ := eqs.straddleRecords
      have same : bits = sheets ⟨0, Nat.two_pow_pos _⟩ := embedded_unique embed (fun _ _ => rfl)
      subst bits
      intro r mem
      exact ⟨⟨r.cycle, bound r mem⟩, rfl, (cycles ⟨r.cycle, bound r mem⟩).agrees r
        (List.mem_filter.mpr ⟨mem, beq_iff_eq.mpr rfl⟩)⟩
    exact ⟨lanes, checks, protection, facts.store_increment⟩
  rw [cfg, low, protectedWords, panic, load_occupied]
  exact reindex _ _ _ _ time widths (pub.trans (cast_heq _ _).symm) same

end Native

section

open Interactive Verifier.Transcript Spec Memory Reduce.Ports
open private family_geometry from BinaryJoltQed.Piop.Composition.Proofs.Honest.Segments

variable {bundle : OracleBundle} {admitted : Verifier.Admitted}
  {view : Reduce.Cycles.TableView admitted bundle} {geometry : PortGeometry}
  {native : Bytecode.NativeConfiguration admitted}
  {shape : Shape} {inst : Instance shape} {sheets : Witness shape}

open private committed_stores absent_stores from BinaryJoltQed.Piop.Composition.Proofs.Honest.Ports

/-- The port reader decodes each live slot to a record in the committed family permutation.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::write_straddle_records` -/
private theorem policy_ports (honest : Policy.Input policy inst sheets)
    (rows : NativeRows inst native)
    (trace : BitTable admitted) (same : HEq trace (sheets ⟨0, Nat.two_pow_pos _⟩))
    (placement : PortPlacement geometry view) (selected : geometry = PortGeometry.ofAdmitted inst.admitted)
    (size : view.logCommittedSheets = shape.placement.logSheets)
    (rectangles : placement.configured.placement.rects = shape.placement.rects)
    (data : bundle.Data) (reads : ∀ j z, view.cells data j z =
      if cell (shape := shape) sheets j.val z.val then 1 else 0) :
    PortRecords (placement.tables data) (inst.decodeStraddle sheets) ∧
      PortCensus (placement.tables data) (inst.decodeStraddle sheets) ∧
      ∀ k bit j, Read.portWrites (readConfig native) (readHooks native placement) data k bit j =
        Constraints.Run.recordIncrement admitted.widths (inst.decodeStraddle sheets) k bit j := by
  have checks := (policy_native honest rows trace same).equations 0
  obtain ⟨_, run, header, tableInput⟩ := honest
  obtain ⟨table, straddles, integer, _, placed, fits, projection⟩ :=
    Policy.placement run header tableInput
  rw [placed] at projection
  have present (r : Rv64i.StraddleRecord) (member : r ∈ straddles) :
      r.committed ∈ inst.decodeStraddle sheets := by
    rw [placed]
    exact projection.straddle.mem_iff.mpr (List.mem_map_of_mem member)
  have bounds (r : Rv64i.StraddleRecord) (member : r ∈ straddles) :
      r.cycle < 2 ^ geometry.logCycles ∧ r.baseWord + 1 < 2 ^ geometry.logRamWords := by
    obtain ⟨bound, agree⟩ := record_agrees native trace _ checks.straddleRecords r (present r member)
    rw [congrArg PortGeometry.logCycles placement.dimensions, placement.ram]
    exact ⟨bound, agree.inside⟩
  rw [placed] at reads
  refine ⟨?_, ?_, ?_⟩
  · intro family occupied
    have decoded := port_rows_decode inst placement data straddles integer family bounds
      (straddle_segment placement selected rows.1 size rectangles data table straddles integer fits.2
        reads family (List.mem_filter.mp occupied).2)
    refine ⟨_, decoded, fun slot r found => present r ?_⟩
    exact (List.mem_filter.mp (List.mem_iff_getElem?.mpr ⟨_, found⟩)).1
  · refine ⟨straddles, by rw [placed]; exact projection.straddle, ?_⟩
    intro family occupied
    have active := (List.mem_filter.mp occupied).2
    refine ⟨?_, port_rows_decode inst placement data straddles integer family bounds
      (straddle_segment placement selected rows.1 size rectangles data table straddles integer fits.2
        reads family active)⟩
    apply le_trans _ ((family_geometry selected family).2.2 active)
    let tag : Constraints.Run.StraddleFamily := if family = .load then .load else .store
    have equal : (fun r : Rv64i.StraddleRecord =>
        decide (Spec.headerFamily r.family = family.headerFamily)) =
        (fun r => decide (r.family = tag)) := by
      funext r
      cases family <;> cases h : r.family <;> rfl
    rw [equal]
    have capacity := fits.2 tag
    change _ ≤ inst.header.familySlots (Spec.headerFamily tag) at capacity
    have sameFamily : Spec.headerFamily tag = family.headerFamily := by cases family <;> rfl
    rw [sameFamily] at capacity
    exact capacity
  · let stores := straddles.filter fun r => r.kind.isStore
    have test : (fun r : Rv64i.StraddleRecord => decide (r.family = .store)) =
        (fun r => r.kind.isStore) := by
      funext r
      unfold Rv64i.StraddleRecord.family
      cases r.kind.isStore <;> rfl
    have selectedStore : (fun r : Rv64i.StraddleRecord =>
        decide (Spec.headerFamily r.family = Reduce.Ports.StraddleFamily.store.headerFamily)) =
        (fun r => r.kind.isStore) := by
      funext r
      unfold Rv64i.StraddleRecord.family
      cases r.kind.isStore <;> rfl
    have capacity : stores.length ≤ inst.header.familySlots .store := by
      have bound := fits.2 .store
      rw [test] at bound
      exact bound
    apply port_writes_eq native placement data _ stores
    · rw [placed]
      have order := projection.straddle.filter (fun r => r.kind.isStore)
      rw [committed_stores] at order
      exact order.symm
    · intro absent
      rw [absent_stores selected absent] at capacity
      exact List.length_eq_zero_iff.mp (Nat.eq_zero_of_le_zero capacity)
    · intro occupied
      have count := (family_geometry selected .store).2.2 occupied
      have decoded := port_rows_decode inst placement data straddles integer .store bounds
        (straddle_segment placement selected rows.1 size rectangles data table straddles integer fits.2
          reads .store occupied)
      rw [selectedStore] at decoded
      exact ⟨capacity.trans count, decoded⟩

end

section

open Interactive Protocol Verifier.Transcript Memory Integer.Bridge Reduce.Ports Constraints.Run

variable {shape : Spec.Shape} {inst : Spec.Instance shape} {sheets : Witness shape}
  {bundle : OracleBundle} {admitted : Verifier.Admitted} {geometry : PortGeometry}
  {view : Reduce.Cycles.TableView admitted bundle}

open private adviceAt from BinaryJoltQed.Piop.Composition.Configured.Proofs.Integer

/-- With no M reservation the decoded list is empty. Advice parity rules out every active M row. -/
private theorem policy_no_advice (honest : Policy.Input policy inst sheets)
    (empty : shape.bitzPlan = none)
    (j : Fin (2 ^ shape.logT)) :
    (Constraints.Run.laneRow shape.configuration (sheets ⟨0, Nat.two_pow_pos _⟩)
      inst.admitted.widths (publicRows inst) j).variant ≠ some .ADVICE := by
  have integer := absence inst empty
  obtain ⟨_, run, header, honest⟩ := honest
  obtain ⟨_, _, _, _, premises, _⟩ := Policy.padded run header
  obtain ⟨table, _, ms, encoding, _, _, projection⟩ := Policy.placement run header honest
  have agree : NativeAgree inst.admitted.widths (sheets ⟨0, Nat.two_pow_pos _⟩)
      table := fun j c hc => projection.native j c (hc.trans_le (witnessGeometry_lawful shape inst).1)
  have length : (inst.decodeInteger sheets).length = ms.length := by
    have perm : ((inst.decodeInteger sheets).map MRecord.committed).Perm
        (ms.map MRecord.committed) := projection.integer
    simpa only [List.length_map] using perm.length_eq
  have absent : ms = [] := by
    apply List.length_eq_zero_iff.mp
    rw [← length]
    simp [Instance.decodeInteger, integer]
  rw [agree.row (publicRows inst) shape.configuration]
  have parity := (adviceAt j premises encoding).2
  intro active
  simp [Constraints.Run.mRecordsAt, absent, active] at parity

/-- Without a reservation the bytecode verifier can use zero for the advice selector. -/
private theorem policy_empty_advice (honest : Policy.Input policy inst sheets)
    (empty : shape.bitzPlan = none)
    {native : Bytecode.NativeConfiguration admitted} (rows : NativeRows inst native)
    (trace : BitTable admitted) (same : HEq trace (sheets ⟨0, Nat.two_pow_pos _⟩))
    (selected : BytecodeRowSelected admitted.widths (fieldTable trace))
    (j : Fin (2 ^ admitted.logT)) :
    Tables.fetch admitted.widths (fieldTable trace) (Bytecode.adviceRowTable native) j = 0 := by
  have noAdvice (t : ℕ) (w : Layout.ChunkWidths)
      (p : Tables.PublicRows (Tables.logKRam w) (Tables.logKBytecode w))
      (table : Fin (2 ^ t) → Fin 256 → Bool)
      (ht : t = shape.logT) (hw : w = inst.admitted.widths)
      (hp : HEq p (publicRows inst)) (hh : HEq table (sheets ⟨0, Nat.two_pow_pos _⟩)) :
      ∀ i, (Constraints.Run.laneRow shape.configuration table w p i).variant ≠ some .ADVICE := by
    subst t w
    obtain rfl := eq_of_heq hp
    obtain rfl := eq_of_heq hh
    exact policy_no_advice honest empty
  obtain ⟨time, widths, cfg, pub, _⟩ := rows
  have inactive := noAdvice _ _ _ _ time widths (pub.trans (cast_heq _ _).symm) same j
  refine (variant_fetch native trace selected j
    (fun variant => Tables.ofBool (decide (variant = some .ADVICE)))).trans ?_
  simp [cfg, inactive, Tables.ofBool]

end

section Packing

open Interactive Integer Integer.Records Integer.Bridge Verifier.Transcript
open private HonestPlacement.entry_eq HonestPlacement.selected HonestPlacement.liveChecks from
  BinaryJoltQed.Piop.Integer.Proofs.Placement
open private rank_lookup rank_none from BinaryJoltQed.Piop.Integer.Records.Proofs.Bridge
open private Admission.shared_tiles from BinaryJoltQed.Piop.Integer.Records.Proofs.Admission.Plan
open private outside_pointer from BinaryJoltQed.Piop.Composition.Proofs.Honest.Bridge
open private LivePlan.placed_bridge LivePlan.reads_digits from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.Packing

variable {shape : Spec.Shape} {inst : Instance shape} (live : LivePlan inst)
  {bundle : OracleBundle} {read : bundle.Data → Witness shape} {view : BridgeView bundle}
  (matched : live.Matches read view) (data : bundle.Data)

/-- The arithmetic stage accepts these sheets and the live classes pass their sparse checks. -/
private theorem LivePlan.policy_arithmetic {sheets : Witness shape}
    (input : Policy.Input policy inst sheets) :
    ((), sheets) ∈ live.front.stage.inputLanguage ∧
    ∀ op i, i < live.front.stage.plan.layout.counts op →
      SparseChecksHold op (live.front.stage.plan.recordsOf sheets op i) := by
  obtain ⟨_, run, header, honest⟩ := input
  obtain ⟨execution, placed⟩ := Policy.packed_execution live run header honest
  refine ⟨(honestPlacement_stage live.front.stage execution () sheets placed.symm trivial).2, ?_⟩
  rw [← placed]
  exact fun op i active => (HonestPlacement.liveChecks execution op i active).2

include matched in
/-- The packed sheets satisfy the bridge and select the bytecode rows. -/
private theorem LivePlan.policy_bridge (input : Policy.Input policy inst (read data)) :
    live.front.stage.plan.BridgeHolds (read data) view data ∧ BytecodeSelected view data := by
  obtain ⟨_, run, header, honest⟩ := input
  obtain ⟨execution, placed⟩ := Policy.packed_execution live run header honest
  have original := LivePlan.placed_bridge live matched data execution placed
  have holds := honestPlacement_bridge _ execution bundle view data original
  rw [placed] at holds
  exact ⟨holds, HonestPlacement.selected execution F128 _ _ _ original.1 original.2.1
    original.2.2.2.2.1⟩

include matched in
/-- Unused slots read zero both in the rounded rectangle and outside the allocation. -/
private theorem LivePlan.policy_unused (input : Policy.Input policy inst (read data))
    (rank : ℕ) (unused : view.live ≤ rank) :
    live.front.packing.placement.PointsTo (read data) rank ⟨0, Nat.two_pow_pos _⟩ := by
  let p := live.front.packing.placement
  rw [view.live_eq, matched.commitment.counts] at unused
  have absent : inst.integerRanks[rank]? = none := by
    have miss := (rank_none p rank).mpr unused
    rw [rank_lookup] at miss
    rw [Spec.Instance.integerRanks, Admission.shared_tiles]
    exact miss
  obtain ⟨_, _, _, honest⟩ := input
  obtain ⟨table, straddles, integer, _, placed⟩ := honest.encoding
  intro digit value lo hi
  rw [placed]
  have zero : p.pointerBit (inst.placeRecords table straddles integer) rank digit value = false := by
    by_cases allocated : rank < p.ranks
    · rw [live.pointer_bit table straddles integer rank allocated digit value lo hi]
      simp [Spec.Instance.recordBit, absent]
    · exact outside_pointer p _ rank allocated digit value
  rw [zero]
  simp [show 0 ≠ value by omega]

include matched in
/-- Restoring digit zero gives one-hot pointers, including every unused rank of the cube. -/
private theorem LivePlan.policy_hot (input : Policy.Input policy inst (read data)) :
    view.pointer.OneHot view.live data := by
  have unused := live.policy_unused matched data input
  obtain ⟨_, run, header, honest⟩ := input
  obtain ⟨execution, placed⟩ := Policy.packed_execution live run header honest
  have original := LivePlan.placed_bridge live matched data execution placed
  have count : view.live = live.front.stage.plan.liveRecords := by
    rw [view.live_eq, original.2.2.2.2.2.1]
    rfl
  intro rank digit
  by_cases active : rank.val < view.live
  · have inside := active.trans_eq count
    obtain ⟨_, _, _, cycle, _, _, _, target, _⟩ :=
      (honestPlacement_projects _ execution).2.2.2.2.2 rank inside
    have stored := original.2.2.2.2.2.2.2.2 rank cycle inside target digit
    let value : Fin (2 ^ view.pointer.width digit) :=
      ⟨cycle.val / 2 ^ view.pointer.start digit % 2 ^ view.pointer.width digit,
        Nat.mod_lt _ (Nat.two_pow_pos _)⟩
    exact ⟨value, fun h => False.elim (not_le.mpr active h),
      fun y => HonestPlacement.entry_eq _ value y stored⟩
  · have stored := LivePlan.reads_digits live matched data rank _
      (unused rank (not_lt.mp active)) digit
    exact ⟨⟨0, Nat.two_pow_pos _⟩, fun _ => rfl,
      fun y => HonestPlacement.entry_eq _ ⟨0, Nat.two_pow_pos _⟩ y (by
        intro i
        rw [stored]
        simp)⟩

include matched in
/-- With no other advice families, the active pointer count gives parity coverage. -/
private theorem LivePlan.policy_parity (input : Policy.Input policy inst (read data)) :
    ParityCoverage view data := by
  intro cycle
  simp only [BridgeView.otherCountTable, add_zero]
  exact (live.policy_bridge matched data input).1.coverage cycle

end Packing

section Empty

open Interactive Interaction Reduce.Cycles Openings Verifier.Transcript Memory Reduce.Ports
open Router Integer.Bridge Hosted
open private empty_prefix empty_preparation from BinaryJoltQed.Piop.Composition.Proofs.Honest.Empty
open private empty_bytecode_complete from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.Completion

variable {shape : Shape} {inst : Instance shape} {sheets : Witness shape}

set_option maxHeartbeats 2300000 in
/-- With no M reservation, the memory checks still include every reserved crossing family.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
private theorem policy_empty (honest : Policy.Input policy inst sheets)
    (scope : shape.configuration.InScope = true) (empty : shape.bitzPlan = none) :
    (emptyBatches inst scope).CompleteAt sheets := by
  unfold emptyBatches
  extract_lets admitted native rows view geometry placement trace tables load routing
  have same := original_trace rows.1 sheets
  have checked := policy_native honest rows (trace sheets) same
  obtain ⟨ports, census, writes⟩ := policy_ports honest rows (trace sheets) same placement rfl rfl
    (port_rectangles rows rfl rfl) sheets (fun _ _ => rfl)
  refine empty_prefix tables load sheets _ checked.lanes fun slots reported => ?_
  let input : Cycles.Input admitted := ⟨slots.input.cyclePoint, slots.claims.slotPoint,
    fun index => slots.claims.folds (Cycles.memberCatalogueRouter index)⟩
  have equations := checked.equations 0
  have families := honest_links (bundle := original shape) native geometry
    (congrArg PortGeometry.logCycles placement.dimensions) trace inst.decodeStraddle
    placement.tables input false sheets equations.bytecodeRow equations.straddleRecords ports
  have valid := withoutGather_input native trace inst.decodeStraddle placement slots sheets
    reported families
  refine Batches.complete_step fun o ho => ?_
  obtain ⟨accepted, kept, linked, point, result, pending⟩ :=
    withoutGather_complete native trace scope rows id input placement sheets valid o ho
  refine ⟨accepted, ?_⟩
  rw [kept, result]
  let batch := withoutGather native trace inst.decodeStraddle placement input
  let values := batch.batch.openingAt linked point sheets
  let router := routerClaims geometry input point values.1 linked values.2
  have sameTrace := native_sheet placement rows sheets (trace sheets) same rfl (fun _ _ => rfl)
  have active := honest_disjoint native placement (trace sheets) _ sheets ports checked.disjoint
  have compared := honest_comparisons native placement (trace sheets) _ sheets ports
    equations.straddleRecords writes
  have read := memory_input native placement trace router sheets (inst.decodeStraddle sheets)
    rfl writes active compared equations.outputs checked.protection
  refine empty_preparation (bundle := original shape) sheets router rfl _ ?_
  refine memory_complete trace router _ sheets sameTrace read ?_
  intro claims reported bits reads memoryValues
  rw [← reported] at bits memoryValues
  let occupancy : Bytecode.Occupancy := ⟨false, (schedule placement).occupied⟩
  obtain ⟨mirrors, advice, straddle⟩ :=
    bytecode_selectors native trace inst.decodeStraddle placement claims sheets input point linked
      false occupancy reported rfl rfl equations.chunksOneHot
      (fun _ => policy_empty_advice honest empty rows (trace sheets) same equations.bytecodeRow)
  have nativeValuesEq : claims.router.values = nativeValues native (inst.decodeStraddle sheets)
      claims.router.slot claims.router.cycle (trace sheets) := by
    rw [reported]
    rfl
  have address := memory_bytecode_input native trace inst.decodeStraddle placement claims
    occupancy sheets sameTrace nativeValuesEq reads memoryValues equations.entryPc
    equations.finalRow mirrors advice straddle
  have portInput := honest_port_input native placement trace inst.decodeStraddle claims sheets
    input point linked false reported pending bits ports census reads memoryValues
  have binary : placement.Binary sheets := by
    intro j z
    change (if cell (shape := shape) sheets j.val z.val then (1 : F128) else 0) = 0 ∨
      (if cell (shape := shape) sheets j.val z.val then (1 : F128) else 0) = 1
    split <;> simp
  refine empty_bytecode_complete scope rows trace placement (families_enabled inst)
    _ claims sheets binary address portInput
    fun output tensors points checked valid => ?_
  have canonical := native_openings native trace inst.decodeStraddle placement claims output
    sheets sameTrace bits points nativeValuesEq reads memoryValues checked
  have first : (fun j => sheetZero (view.traceRow sheets j)) = fieldTable (trace sheets) :=
    sameTrace
  refine claims.complete_reduction output none [] tensors _ sheets rfl ?_ ?_ ?_ ?_ ?_
  · rw [first]
    exact canonical
  · rw [first]
    exact equations.chunksOneHot
  · rw [reported]
    have columns := reported_columns (bundle := original shape) geometry native trace
      inst.decodeStraddle placement.tables input sheets point values.1 linked values.2 none
      rfl rfl (by simp)
    intro c present
    have value := columns c present
    rw [← first] at value
    exact value
  · intro c member
    exact (valid c member).symm
  · exact original_agrees native rows

end Empty

section Coverage

open Interactive Integer Integer.Records Integer.Bridge Hosted Verifier.Transcript
open private MachineProofs.source_eq from BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Machine
open private MachineProofs.nativeRecord MachineProofs.native_record MachineProofs.native_record_eq
  from BinaryJoltQed.Piop.Integer.Bridge.Proofs.CommittedFront

variable {shape : Spec.Shape} {inst : Spec.Instance shape} (live : LivePlan inst)
  {bundle : OracleBundle} {view : BridgeView bundle} {read : bundle.Data → Witness shape}

open private bridge_tiles from BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.Completion

/-- The arithmetic record at a live rank uses the same operands and flags as its virtual reads. -/
private theorem policy_record (matched : live.Matches read view) (data : bundle.Data)
    (input : Policy.Input policy inst (read data)) (split : live.front.stage.Split)
    (rank : Fin (2 ^ view.logRecords)) (active : rank.val < view.live)
    (op : MOpcode) (i : ℕ) (found : live.front.stage.plan.rankRecord rank.val = some (op, i))
    (source : SourceId) (allowed : MachineProofs.native source) (bit : Fin 64) :
    view.recordBit source data rank bit =
      MachineProofs.sourceBit (live.front.stage.plan.recordsOf (read data) op i) source bit := by
  let plan := live.front.stage.plan
  let witness : ArithmeticWitness view :=
    ⟨plan.layout, plan.admitted, (funext fun op => (live.front.packing.live op).symm).trans
      matched.commitment.counts.symm,
      live.front.stage.sparseShape split, rfl,
      fun d code index => (plan.recordsOf (read d) code index).advice, fun _ _ => 0⟩
  have lookup : view.registration.placement.recordAt rank = some (op, i) := by
    rw [Bridge.RecordPlacement.recordAt, bridge_tiles live matched]
    exact found
  obtain ⟨bridge, selected⟩ := live.policy_bridge matched data input
  have hot := live.policy_hot matched data input
  have positions := ((policy_native input matched.native (view.trace data)
    (matched.commitment.trace data)).equations 0).position
  obtain ⟨code, index, record, placed, _, decoded, _, bound, points⟩ := bridge.pointers rank active
  obtain ⟨sameOp, sameIndex⟩ := Prod.mk.inj (Option.some.inj (placed.symm.trans found))
  subst code index
  let cycle : Fin (2 ^ plan.logT) := ⟨record.cycle, bound⟩
  let time := Fin.cast (congrArg (2 ^ ·) bridge.traceLength.symm) cycle
  have target : PointsTo view data rank time := by
    intro j
    rw [points]
    simp only [Fin.ext_iff, time, cycle, Fin.val_cast]
  have reads := MachineProofs.native_record witness lookup active target positions selected
    bridge.membership
  have same := MachineProofs.native_record_eq matched.commitment.traceLength
    matched.commitment.widths (matched.commitment.trace data) matched.commitment.publicRows
    time cycle rfl (witness.advice data op i)
  have recordEq : witness.live data op i = plan.recordsOf (read data) op i := by
    refine reads.trans (same.trans ?_)
    change MachineProofs.nativeRecord _ _ _ _ (plan.recordsOf (read data) op i).advice =
      plan.recordsOf (read data) op i
    change (plan.decoded (read data) op)[i]? = some record at decoded
    change record.cycle < 2 ^ plan.logT at bound
    simp only [ConfiguredLayout.recordsOf, decoded, dite_eq_left bound]
    rfl
  rw [MachineProofs.source_eq witness hot positions lookup source allowed bit, recordEq]

/-- Every native endpoint is true on the registered virtual source, and membership holds. -/
private theorem LivePlan.policy_coverage (matched : live.Matches read view) (data : bundle.Data)
    (input : Policy.Input policy inst (read data)) (split : live.front.stage.Split)
    (sparse : SparseShape) (draws : Fin sparse.drawCount → F128)
    (batch : SparseBatch live.front.stage.extended) {nativeShape : NativeShape}
    (output : HostOutput nativeShape batch.shapes) (plan : CyclePlan view) :
    let stage := live.front.stage
    let claims := stage.endpoints (nativeShape := nativeShape) split sparse draws batch output
    ∀ order : EndpointOrder plan claims,
      claims.Holds stage.plan (stage.plan.recordsOf (read data)) →
      (order.registeredView.registration.endpointValues, data) ∈
        coverageInputLanguage order.registeredView := by
  intro stage claims order reported
  have registered := live.registered_matches matched order
  have bridge := (live.policy_bridge registered data input).1
  refine (coverage_input_of_endpoints view plan stage.plan claims order data
    (stage.plan.recordsOf (read data)) (bridge_tiles live matched) bridge.live ?_).mpr
    ⟨bridge.membership, fun claim mem => reported _ (List.mem_append_left _ mem)⟩
  intro endpoint rank active claim i found bit used
  obtain ⟨allowed, same⟩ := endpoint_source stage split sparse draws batch
    (nativeShape := nativeShape) output claim (claims.native.get_mem endpoint)
    (plan.source (order.index endpoint)) (order.source endpoint)
    (stage.plan.recordsOf (read data) claim.opcode i) i bit used
  exact (policy_record live registered data input split rank active claim.opcode i found _
    allowed bit).trans same

end Coverage

section

open Interactive Interaction Spec Ledger Verifier.Transcript Memory Reduce.Ports Reduce.Cycles
open Router Integer Integer.Bridge Hosted

variable {shape : Shape} {inst : Instance shape} {bundle : OracleBundle}

-- The memory and bytecode reports share dependent projections of the registered cycle host.
set_option maxHeartbeats 3200000 in
/-- A registered gather with true endpoints reaches the original and any auxiliary opening. -/
private theorem LivePlan.policy_registered (live : LivePlan inst) {read : bundle.Data → Witness shape}
    (view : BridgeView bundle) (matched : live.Matches read view)
    (placement : PortPlacement (portGeometry inst view.straddleLoad view.straddleStore)
      (committedTable view))
    (rectangles : placement.configured.placement.rects = shape.placement.rects)
    (certificate : PointerCertificateView view) (reads : List BridgeRead) (endpoints : MEndpoints)
    (input : Slots.Input ⟨view.logT⟩) (opening : LastOpening (committedTable view))
    (data : bundle.Data) (honest : Policy.Input policy inst (read data))
    (ordered : ReadPlanMatches view reads.get)
    (truth : (view.registration.endpointValues, data) ∈ coverageInputLanguage view)
    (slotTruth : (input, data) ∈ Slots.inputLanguage (Slots.NativeRouting.configured
      (machineTables (bundle := bundle) view.bytecode view.trace view.straddles) view.straddleLoad))
    (advice : PortClaimsHold (committedTable view) data
      (endpoints.advice.map (live.physical.adviceClaim (committedTable view))))
    (openingValid : opening.Holds data) :
    (live.registered view placement certificate reads endpoints input opening).CompleteAt data := by
  have same := matched.commitment.trace data
  have cells : ∀ j z, (committedTable view).cells data j z =
      if cell (shape := shape) (read data) j.val z.val then 1 else 0 := by
    intro j z
    exact congrArg Records.boolField (matched.cells data j z)
  have sameTrace := native_sheet placement matched.native data (view.trace data) same rfl cells
  have checked := policy_native honest matched.native (view.trace data) same
  obtain ⟨ports, census, writes⟩ := policy_ports honest matched.native (view.trace data)
    same placement (live.geometry_eq matched) matched.sheets rectangles data cells
  have decoded : view.straddles data = inst.decodeStraddle (read data) := by
    rw [matched.records]
    rfl
  rw [← decoded] at checked ports census writes
  have equations := checked.equations 0
  have active := honest_disjoint view.bytecode placement (view.trace data) _ data ports
    checked.disjoint
  have compared := honest_comparisons view.bytecode placement (view.trace data) _ data ports
    equations.straddleRecords writes
  unfold LivePlan.registered
  extract_lets geometry tables routing
  refine Batches.complete_step fun registration hr => ?_
  obtain ⟨accepted, kept, registered, _⟩ := gather_coverage_complete view data truth registration hr
  refine ⟨accepted, ?_⟩
  rw [kept]
  let coverage := registration.2.1.1.1
  refine Batches.complete_step fun prefixRun hp => ?_
  obtain ⟨accepted, kept, pending, slots, _, reported, projected⟩ :=
    gather_slots_complete view routing coverage input data
      (Slots.configured_initial tables view.straddleLoad)
      (Slots.configured_terminal tables view.straddleLoad) slotTruth registered prefixRun hp
  refine ⟨accepted, ?_⟩
  rw [kept]
  let record := prefixRun.2.1.1.1
  let host := gatherHost inst view placement coverage record reads
  have families := honest_links (bundle := bundle) view.bytecode geometry
    (congrArg PortGeometry.logCycles placement.dimensions) view.trace view.straddles
    placement.tables record.projectInput true data equations.bytecodeRow
    equations.straddleRecords ports
  refine Batches.complete_step fun cycleRun hc => ?_
  obtain ⟨accepted, kept, valid, linked, point, values, built, pending⟩ :=
    gather_cycles_complete view placement coverage record reads data live matched live.scope ordered
      slots reported projected pending families cycleRun hc
  refine ⟨accepted, ?_⟩
  rw [kept, built]
  rw [built] at valid
  have agree := gather_openings live view matched placement coverage record reads ordered
  refine Batches.complete_step fun preparation hd => ?_
  obtain ⟨accepted, kept, ready⟩ :=
    prepare_shared_honest host certificate () _ data agree valid (live.policy_hot matched data honest)
      (live.policy_parity matched data honest) preparation hd
  refine ⟨accepted, ?_⟩
  rw [kept]
  let prepared := preparation.2.1.1.1
  let router := routerClaims geometry record.projectInput point
    (host.native.batch.openingAt linked point data) linked
    (host.straddles.openingAt linked point data)
  change (prepared, data) ∈ recordPreparationOutputLanguage view certificate host.weights
    (prefixHead wordBits router.slot) router.cycle reads.get at ready
  have initial := memory_input view.bytecode placement view.trace router data (view.straddles data)
    rfl writes active compared equations.outputs checked.protection
  refine memory_complete view.trace router _ data sameTrace initial ?_
  intro claims reported bits readOutput memoryValues
  rw [← reported] at bits memoryValues ready
  let occupancy : Bytecode.Occupancy := ⟨true, (schedule placement).occupied⟩
  obtain ⟨mirrors, selector, straddle⟩ := bytecode_selectors view.bytecode view.trace
    view.straddles placement claims data record.projectInput point linked true occupancy
    reported rfl rfl equations.chunksOneHot (by simp)
  have native : claims.router.values = nativeValues view.bytecode (view.straddles data)
      claims.router.slot claims.router.cycle (view.trace data) := by
    rw [reported]
    rfl
  have address := memory_bytecode_input view.bytecode view.trace view.straddles placement claims
    occupancy data sameTrace native readOutput memoryValues equations.entryPc equations.finalRow
    mirrors selector straddle
  have portInput := honest_port_input view.bytecode placement view.trace view.straddles claims
    data record.projectInput point linked true reported pending bits ports census readOutput
    memoryValues
  refine live_bytecode_complete view placement rfl rfl certificate host.weights reads.get
    prepared claims data opening (endpoints.advice.map (live.physical.adviceClaim
      (committedTable view))) ordered ready address portInput ?_
  intro output pointers tensors points checkedAddress pointerReports portReports extra
  have canonical := native_openings view.bytecode view.trace view.straddles placement claims
    output data sameTrace bits points native readOutput memoryValues checkedAddress
  have first : (fun j => sheetZero ((committedTable view).traceRow data j)) =
      fieldTable (view.trace data) := sameTrace
  refine claims.complete_reduction output _ _ tensors opening data rfl ?_ ?_ ?_ ?_ openingValid
  · rw [first]
    exact canonical
  · rw [first]
    exact equations.chunksOneHot
  · rw [reported] at extra ⊢
    have columns := reported_columns (bundle := bundle) geometry view.bytecode view.trace
      view.straddles placement.tables record.projectInput data point
      (host.native.batch.openingAt linked point data) linked
      (host.straddles.openingAt linked point data) _ rfl rfl
      (fun c member => by rw [← first]; exact extra c member)
    intro c present
    have value := columns c present
    rw [← first] at value
    exact value
  · intro c member
    rcases List.mem_append.mp member with integer | port
    · rcases List.mem_append.mp integer with pointer | endpoint
      · exact (pointerReports c pointer).symm
      · exact (advice c endpoint).symm
    · exact (portReports c port).symm

end

namespace LivePlan

open Interactive Integer Integer.Bridge Integer.Records Hosted Reduce.Cycles Verifier.Transcript

variable {shape : Spec.Shape} {inst : Spec.Instance shape} {bundle : OracleBundle}
  (live : LivePlan inst)

open private LivePlan.original_table from BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.Completion

-- The registered view and the sparse host use dependent types indexed by the same report.
set_option maxHeartbeats 1000000 in
/-- Register the native endpoints in the prepared order and open advice on the original sheets. -/
private theorem policy_outer {read : bundle.Data → Witness shape} (view : BridgeView bundle)
    (matched : live.Matches read view) (certificate : PointerCertificateView view)
    (extend : bundle.Data → live.front.stage.extended.Data) (split : live.front.stage.Split)
    (prologue : SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    (opening : ∀ view : BridgeView bundle,
      HostOutput (outerShape view.logT) (live.members split prologue).shapes →
        LastOpening (committedTable view))
    (data : bundle.Data) (honest : Policy.Input policy inst (read data))
    (unchanged : (extend data).1 = read data)
    (valid : (((), split), extend data) ∈ live.front.stage.outputLanguage)
    (opens : ∀ result, (∀ pending, live.front.stage.pendingOpening
        (nativeShape := outerShape view.logT) split (live.members split prologue) result =
          some pending → pending.Holds (extend data).2) →
      (opening view result).Holds data) :
    (live.outerWithBridge view matched certificate extend split prologue opening).CompleteAt data := by
  unfold outerWithBridge
  extract_lets placement batch tables
  have native := policy_native honest matched.native (view.trace data)
    (matched.commitment.trace data)
  have lanes : ∀ row cycle, Protocol.Tables.laneResidual Protocol.Encoding.theta
      (tables.witness view.straddleLoad data) row cycle = 0 := by
    unfold tables
    rw [matched.records, matched.load]
    exact native.lanes
  refine live.outer_complete tables view.straddleLoad data extend split prologue lanes valid ?_ ?_
  · rw [unchanged]
    exact (live.policy_arithmetic honest).2
  intro stage members draws result slots endpoints pending
  rw [unchanged] at endpoints
  let existsOrder := live.order_exists matched split prologue result
  let order := Classical.choice existsOrder.choose_spec.2.2
  have coverage := live.policy_coverage matched data honest split (stage.sparseShape split)
    draws batch (nativeShape := outerShape view.logT) result existsOrder.choose order endpoints
  have advice := live.advice_tensors matched data split (stage.sparseShape split)
    draws batch (nativeShape := outerShape view.logT) result endpoints
  have rectangles := port_rectangles (view := committedTable view) matched.native matched.sheets
    (live.geometry_eq matched)
  let claims := stage.endpoints (nativeShape := outerShape view.logT) split
    (stage.sparseShape split) draws batch result
  let input := slotInput (domain := ⟨view.logT⟩) (shapes := batch.shapes) result
  exact live.policy_registered order.registeredView (live.registered_matches matched order)
    placement rectangles ⟨certificate.ranks, certificate.ranks_eq, certificate.placed⟩
    existsOrder.choose.reads claims input (opening view result) data honest
    (Composition.LivePlan.registered_reads order) coverage slots advice (opens result pending)

/-- The prologue prepares the same bridge on the original projection of either bundle. -/
private theorem policy_after_prologue (read : bundle.Data → Witness shape)
    (extend : bundle.Data → live.front.stage.extended.Data) (split : live.front.stage.Split)
    (prologue : SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    (opening : ∀ view : BridgeView bundle,
      HostOutput (outerShape view.logT) (live.members split prologue).shapes →
        LastOpening (committedTable view))
    (data : bundle.Data) (honest : Policy.Input policy inst (read data))
    (unchanged : (extend data).1 = read data)
    (valid : (((), split), extend data) ∈ live.front.stage.outputLanguage)
    (opens : ∀ view : BridgeView bundle, live.Matches read view → ∀ result,
      (∀ pending, live.front.stage.pendingOpening (nativeShape := outerShape view.logT) split
        (live.members split prologue) result = some pending → pending.Holds (extend data).2) →
      (opening view result).Holds data) :
    (live.afterPrologue read extend split prologue opening).CompleteAt data :=
  live.policy_outer (live.bridge read) (live.bridge_matches read)
    ⟨_, rfl, live.certificate_placed read⟩ extend split prologue opening data honest unchanged valid
    (opens _ (live.bridge_matches read))

-- The two arithmetic continuations specialize the same bridge at different oracle bundles.
set_option maxHeartbeats 800000 in
/-- Both exponent schedules finish with the openings authenticated by their outer report. -/
private theorem policy_complete {sheets : Witness shape} (honest : Policy.Input policy inst sheets) :
    live.batches.CompleteAt sheets := by
  have input := (live.policy_arithmetic honest).1
  unfold batches
  dsimp only
  refine live.arithmetic_complete _ _ sheets input ?_ ?_
  · intro _ split prologue valid
    refine live.policy_after_prologue (bundle := original shape) id
      (fun data => (data, fun _ => false)) split prologue _ sheets honest rfl valid ?_
    intro view matched _ _
    change (originalAccess (committedTable view)).Agrees
    have same := LivePlan.original_table (shape := shape) (committedTable view) rfl matched.sheets
      (fun data j z => congrArg boolField (matched.cells data j z))
    rw [same]
    exact original_agrees view.bytecode matched.native
  · intro multiple split prologue payload valid
    refine live.policy_after_prologue (bundle := live.front.stage.extended) Prod.fst id
      split prologue _ (sheets, payload) honest rfl valid ?_
    intro view matched result pending
    have present := live.auxiliary_present multiple split prologue
      (nativeShape := outerShape view.logT) result
    have report := pending _ (Option.some_get (Option.isSome_iff_exists.mpr present)).symm
    exact ⟨extended_agrees live view matched, partial_answers report⟩

end LivePlan

open Interactive Interaction PFunctor.FreeM

/-- The admitted plan selects the batches even if all reserved classes have zero live records.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected` -/
theorem afterCommit_complete_of_policy {shape : Shape} {inst : Instance shape}
    {sheets : Witness shape} (scope : shape.configuration.InScope = true)
    (honest : Policy.Input policy inst sheets) :
    (afterCommit inst scope).CompleteAt sheets := by
  unfold afterCommit
  split
  · exact policy_empty honest scope ‹shape.bitzPlan = none›
  · exact LivePlan.policy_complete _ honest

/-- Pinning an unused M class selects the registered schedule with a zero live count.
A positive crossing reservation keeps that family's port checks in the same run.
`crates/binary-jolt-prover/src/family/counts.rs::FamilyCallCounts::declarations`
`crates/binary-jolt-verifier/src/statement/straddle.rs::straddle_geometry` -/
theorem pinned_unused_complete {shape : Shape} {inst : Instance shape} {sheets : Witness shape}
    {n : ℕ} {pinned : Full.RecordType → ℕ} (scope : shape.configuration.InScope = true)
    (run : SailRelation inst n) (header : honestHeader inst n (.profile pinned) = some inst.header)
    (table : HonestTable inst n sheets) (i : Fin Verifier.mClassCount)
    (reserved : 0 < pinned (.m i)) (unused : runIntegerCount inst n i = 0)
    (family : Reduce.Ports.StraddleFamily) (ports : 0 < pinned family.headerFamily.recordType) :
    inst.header.integerCount i = 0 ∧ shape.bitzPlan ≠ none ∧
      (Reduce.Ports.PortGeometry.ofAdmitted inst.admitted).occupied family = true ∧
      (afterCommit inst scope).CompleteAt sheets := by
  have entry := Policy.pinned_unused header i reserved unused
  refine ⟨?_, ?_, ?_, afterCommit_complete_of_policy (policy := .profile pinned) scope
    ⟨n, run, header, table⟩⟩
  · rw [Header.integerCount, Full.RecordEntries.liveCount, entry]
    rfl
  · intro empty
    have capacity : shape.placement.integerCapacity i = pinned (.m i) := by
      rw [placementCapacity inst, Header.integerCapacity, Full.RecordEntries.capacityOf, entry]
      rfl
    exact reserved.ne' (capacity.symm.trans (by simp [Placement.integerCapacity, absence inst empty]))
  · rw [Reduce.Ports.PortGeometry.ofAdmitted, (acceptedFields inst).1]
    change (inst.header.familySlots family.headerFamily != 0) = true
    rw [Header.familySlots, Full.RecordEntries.capacityOf, (Policy.profile_entries header).2,
      ite_eq_right ports.ne']
    exact bne_iff_ne.mpr ports.ne'

/-- The header selects the empty or registered schedule before the first challenge.
Every supported run succeeds on the sheets that the prover sends.
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` -/
theorem perfectlyComplete_of_policy (policy : CapacityPolicy) (shape : Shape)
    (scope : shape.configuration.InScope = true) :
    Choreo.PerfectlyComplete (binaryJolt shape scope)
      {input | Policy.Input policy input.1.1 input.2} Set.univ := by
  refine Choreo.PerfectlyComplete.bind
    (s₁ := Choreo.attachWitness (StmtIn := Instance shape) (In := .empty)
      (witnessInterface shape)) (s₂ := remaining shape scope)
    (relMid := {input | Policy.Input policy input.1.1 input.1.2.2}) ?_ ?_
  · exact Choreo.attachWitness_perfectlyComplete
      (rel := fun input sheets => Policy.Input policy input.1 sheets)
      (L := {input | Policy.Input policy input.1 input.2.2})
      (fun _ _ _ honest => honest)
  rintro ⟨statement, data⟩ ⟨⟩ honest outcome supported
  have branch := afterCommit_complete_of_policy scope (inst := statement) (sheets := data.2) honest
  simp only [Choreo.jointRun, remaining, Choreo.jointRunAux_mapBundle] at supported
  exact ⟨branch _ (afterCommit_follows statement scope) outcome supported, Set.mem_univ _⟩

/-- For every configuration in scope and stateful challenge oracle, the ideal prover
has zero error on any honest sheets with a matching policy header. A profile may
reserve unused M classes and crossing families.
`crates/binary-jolt-prover/src/family/capacity.rs::CapacityPolicy::capacity`
`crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness::prepare_with_ram` -/
theorem binaryJolt_complete_of_policy (policy : CapacityPolicy) (shape : Shape)
    (scope : shape.configuration.InScope = true)
    (oracle : StatefulOracle unifSpec (challengeSpec oracleRoles (binaryJoltSpec shape scope))) :
    (binaryJoltReduction shape scope).completeness oracle
      {input | Policy.Input policy input.1.1 input.2} Set.univ 0 :=
  (perfectlyComplete_of_policy policy shape scope).completeness oracle

/-- The ladder specialization proves the original configured completeness statement.
`crates/binary-jolt-prover/src/family/capacity.rs::CapacityRule::round` -/
theorem binaryJolt_complete_ladder : BinaryJoltComplete := by
  intro shape scope oracle
  simpa only [Policy.input_ladder] using binaryJolt_complete_of_policy .ladder shape scope oracle

end Configured

end BinaryJoltQed.Piop.Composition
