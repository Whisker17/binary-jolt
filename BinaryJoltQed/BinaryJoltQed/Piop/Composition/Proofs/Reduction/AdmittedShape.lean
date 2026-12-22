import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CrossingRegistration
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.FusedPrices
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.IntegerSchedule
import BinaryJoltQed.Piop.Integer.Records.Proofs.Prepared.Order
import BinaryJoltQed.Piop.Integer.Records.Proofs.Selected.Plan
import BinaryJoltQed.Piop.Ledger.Proofs.Epoch1.Prices
import BinaryJoltQed.Spec.Proofs.Instance.Admission

/-!
# Slot replay at the admitted public index

Reservation determines the tables. The selected placement supplies the padded M
ranks and pointer chunks, while the header supplies the class domains and live
prefixes. Only the sampler run and auxiliary WHIR schedule come from outside
the public index. The slot projection is independent of both.

The case analysis concerns the successful schedule and the message-dependent
crossing specifications. It does not move a draw across a verifier check.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open scoped ENNReal
open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript Router.Cycles
open Integer.Bridge Ledger Ledger.Epoch1
open Integer.Records (MOpcode)
open Reduce.Ports.Epoch1 (crossingClaims crossingClaimCount CrossingClaim)
open Spec.Epoch1 (PlacedHeader)
open Reduce.Ports.StraddleFamily (headerFamily)
open private nodeError_one from BinaryJoltQed.Piop.Ledger.Proofs.Statements
open private IntegerHost.planned IntegerHost.registered_plan from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.IntegerSchedule

open private squeeze_rows linear_rows cycleRows_append from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.Prices

namespace AdmittedShape

variable {s : Spec.Epoch1.Shape} (i : Spec.Epoch1.Instance s)

/-- External data of the auxiliary front. No claim of sampler acceptance is implicit. -/
structure Auxiliary where
  sampler : SamplerRun
  commitSamples : ℕ
  opening : List WhirDraw

variable (a : Auxiliary)

/-- Binding the live ranks keeps the reservation even for an idle table. -/
def windows (p : Spec.IntegerPlacement) (b : Spec.BitzPlan) : RecordWindows :=
  IntegerHost.planned i.frame p (b.boundLayout s.integerCapacity i.header.integerCount)

def bridgeOf (w : RecordWindows) : BridgePlan :=
  ⟨w.logRecords, w.widths, w.endpoints, w.sources, w.reads⟩

def frontOf (s : Spec.Epoch1.Shape) (a : Auxiliary) (b : Spec.BitzPlan) : FrontShape :=
  ⟨b, s.integerCapacity, a.sampler, a.commitSamples, a.opening⟩

private def selected : Option (RecordWindows × Spec.BitzPlan) := do
  let p ← s.placement.integer
  let b ← s.bitzPlan
  return (windows i p b, b)

private def table : MTable :=
  match selected i with
  | none => if s.configuration.m then .empty else .absent
  | some (w, b) => .reserved (bridgeOf w) (frontOf s a b)

/-- The stream keeps only the store increment as an ordinary tensor.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::prepare_ports_stream`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/claims.rs::PortClaims::take_straddles` -/
def deferredFields (frame : PlacedHeader) : ℕ :=
  let g := Reduce.Ports.Epoch1.Geometry.ofPlaced frame
  ((Reduce.Ports.occupiedFamilies g.ports).flatMap fun family =>
    List.ofFn (CrossingClaim.field (geometry := g) family)).length

def dimension (frame : PlacedHeader) (f : Straddle.Family) : Option ℕ :=
  if (portGeometry frame).occupied f then some (frame.logRecords f) else none

/-- The public, single-execution replay. Initial layout widths may differ from these. -/
def replay : ReplayShape where
  logT := s.logT
  logKRam := s.logKRam.toNat
  logKBytecode := s.logKBytecode
  widths := s.widths
  xgf128 := s.configuration.xgf128
  zbc := s.configuration.zbc
  zicclsm := s.configuration.zicclsm
  m := table i a
  gf := none
  cl := none
  load := dimension i.frame .load
  store := dimension i.frame .store
  logImageWords := i.statement.program.logImageWords
  committed := false
  logSheets := s.placement.nativeLogSheets s.logKBytecode s.logKRam.toNat
  logCommittedSheets := s.placement.logSheets
  families :=
    { integer := match selected i with
        | none => 0
        | some (w, _) => w.mirrors + 1 + w.advice
      straddleEndpoints := 0
      straddleDeferred := deferredFields i.frame }

include i in
private theorem disabled (k : Full.FamilyKind) (off : k.enabled s.configuration = false) :
    Full.Epoch1.familyCapacity s.records k = 0 := by
  have enabled := Full.Epoch1.enabled_of_admitted i.domain.capacities
  have empty : s.records.filter (·.type.family == k) = [] := by
    apply List.eq_nil_iff_forall_not_mem.mpr
    intro e h
    obtain ⟨mem, same⟩ := List.mem_filter.mp h
    have yes : e.type.family.enabled s.configuration = true :=
      List.all_eq_true.mp enabled e mem
    rw [eq_of_beq same, off] at yes
    contradiction
  simp [Full.Epoch1.familyCapacity, empty]

/-- The absent products follow from scope and record admission. The crossing flag
is retained even for an execution that reserves neither family. -/
theorem public_fields :
    let r := replay i a
    s.registration.programMode = .publicProgram ∧ r.committed = false ∧
    r.logImageWords = i.statement.program.logImageWords ∧
    r.logT = i.frame.logT ∧ r.logKRam = i.frame.logKRam ∧
    r.logKBytecode = i.frame.logKBytecode ∧ r.widths = i.frame.widths ∧
    LayoutFacts i.base.logKBytecode i.base.logKRam r.widths ∧
    r.logSheets = s.placement.nativeLogSheets r.logKBytecode r.logKRam ∧
    r.logCommittedSheets = i.dimensions.logCommittedSheets ∧
    r.zicclsm = s.configuration.zicclsm ∧ r.xgf128 = false ∧ r.zbc = false ∧
    Full.Epoch1.familyCapacity s.records .gfMultiply = 0 ∧
    Full.Epoch1.familyCapacity s.records .carrylessMultiply = 0 ∧ r.products = [] := by
  have scope := i.scope
  simp only [Bytecode.Configuration.InScope, Bool.and_eq_true, Bool.not_eq_true'] at scope
  have gf := scope.1.1.2
  have cl := scope.1.1.1
  exact ⟨i.domain.mode, rfl, rfl, rfl, rfl, rfl, rfl, i.selectedLayout, rfl, rfl, rfl,
    gf, cl, disabled i .gfMultiply gf, disabled i .carrylessMultiply cl, rfl⟩

theorem crossing_capacity (f : Straddle.Family) :
    let n := Full.Epoch1.familyCapacity s.records (Spec.Epoch1.familyKind f)
    i.frame.ranks f = n ∧ i.frame.logRecords f = Nat.clog 2 n ∧
    (i.frame.census f).live ≤ n ∧ n ≤ 2 ^ s.logT ∧
    (s.configuration.zicclsm = false → n = 0) ∧
    dimension i.frame f = (if n = 0 then none else some (Nat.clog 2 n)) := by
  intro n
  refine ⟨rfl, rfl, i.frame.census_live_le_ranks f,
    (Full.Epoch1.familyCapacity_le_of_admitted i.records i.domain.capacities _).2, ?_, ?_⟩
  · intro off
    apply disabled i
    cases f <;> exact off
  · change dimension i.frame f = if i.frame.ranks f = 0 then none else some (i.frame.logRecords f)
    by_cases h : i.frame.ranks f = 0 <;> simp [dimension, portGeometry, h]

theorem family_count :
    let r := replay i a
    r.store.isSome.toNat + r.families.straddleEndpoints + r.families.straddleDeferred =
      crossingClaimCount (.ofPlaced i.frame) := by
  intro r
  rw [crossingClaimCount, crossingClaims, List.length_append]
  change (dimension i.frame .store).isSome.toNat + 0 + deferredFields i.frame =
    (if (portGeometry i.frame).occupied .store then
      [CrossingClaim.delta (geometry := .ofPlaced i.frame)] else []).length + deferredFields i.frame
  unfold dimension
  cases (portGeometry i.frame).occupied .store <;> rfl

private theorem selected_some {p : Spec.IntegerPlacement} {b : Spec.BitzPlan}
    (hp : s.placement.integer = some p) (hb : s.bitzPlan = some b) :
    selected i = some (windows i p b, b) := by
  simp [selected, hp, hb]

private theorem missing (zero : Full.Epoch1.familyCapacity s.records .integerM = 0) :
    selected i = none := by
  simp [selected, i.placed.integer_none_iff.mpr zero]

/-- Disabled and enabled-but-empty M have distinct front checks. Neither has a pointer. -/
theorem unreserved (zero : Full.Epoch1.familyCapacity s.records .integerM = 0) :
    let r := replay i a
    s.placement.integer = none ∧ s.bitzPlan = none ∧
    (∀ j, s.integerCapacity j = 0 ∧ i.header.integerCount j = 0) ∧
    r.m = (if s.configuration.m then .empty else .absent) ∧
    r.reserved = none ∧ r.front = none ∧ r.families.integer = 0 := by
  refine ⟨i.placed.integer_none_iff.mpr zero, i.placed.plan_none_iff.mpr zero,
    i.placed.unreserved zero, ?_⟩
  simp only [replay, table, missing i zero, ReplayShape.reserved, ReplayShape.front]
  cases s.configuration.m <;> exact ⟨trivial, rfl, rfl, trivial⟩

theorem disabled_m (off : s.configuration.m = false) :
    Full.Epoch1.familyCapacity s.records .integerM = 0 ∧ (replay i a).m = .absent := by
  have zero := disabled i .integerM off
  exact ⟨zero, by simp only [(unreserved i a zero).2.2.2.1, off]; rfl⟩

include i in
private theorem choices (pos : 0 < Full.Epoch1.familyCapacity s.records .integerM) :
    s.configuration.m = true ∧ ∃ p b, s.placement.integer = some p ∧ s.bitzPlan = some b := by
  have nz := Nat.ne_of_gt pos
  have on : s.configuration.m = true := by
    cases h : s.configuration.m
    · exact (nz (disabled i .integerM h)).elim
    · rfl
  refine ⟨on, ?_⟩
  cases hp : s.placement.integer with
  | none => exact (nz (i.placed.integer_none_iff.mp hp)).elim
  | some p =>
    cases hb : s.bitzPlan with
    | none => exact (nz (i.placed.plan_none_iff.mp hb)).elim
    | some b => exact ⟨p, b, rfl, rfl⟩

/-- Occupancy agrees with the selected pointer, including the reserved-idle case. -/
theorem occupancy :
    let r := replay i a
    r.mConfigured = s.configuration.m ∧
    r.reserved.isSome = s.placement.integer.isSome ∧
    r.reserved.isSome = decide (0 < Full.Epoch1.familyCapacity s.records .integerM) := by
  intro r
  rcases Nat.eq_zero_or_pos (Full.Epoch1.familyCapacity s.records .integerM) with zero | pos
  · obtain ⟨hp, _, _, hm, hr, _⟩ := unreserved i a zero
    change r.mConfigured = _ ∧ (replay i a).reserved.isSome = _ ∧
      (replay i a).reserved.isSome = _
    rw [hp, hr, zero]
    change (replay i a).mConfigured = _ ∧ _
    rw [ReplayShape.mConfigured, hm]
    cases s.configuration.m <;> exact ⟨rfl, rfl, rfl⟩
  · obtain ⟨on, p, b, hp, hb⟩ := choices i pos
    have hm : r.m = .reserved (bridgeOf (windows i p b)) (frontOf s a b) := by
      simp only [r, replay, table, selected_some i hp hb]
    rw [ReplayShape.mConfigured, ReplayShape.reserved, hm, on, hp, decide_eq_true pos]
    exact ⟨rfl, rfl, rfl⟩

private theorem positive_sources (p : Spec.IntegerPlacement) (b : Spec.BitzPlan)
    (pos : 0 < Full.Epoch1.familyCapacity s.records .integerM) :
    0 < (windows i p b).sources := by
  let l := b.boundLayout s.integerCapacity i.header.integerCount
  have caps : l.capacities = fun op => s.integerCapacity op.index := by
    exact b.bound_capacities _ _
  let index : MOpcode → Fin mClassCount := MOpcode.index
  have indices : MOpcode.all.map index = List.finRange mClassCount := by decide
  have reserved : 0 < (MOpcode.all.map l.capacities).sum := by
    rw [caps, show MOpcode.all.map (fun op => s.integerCapacity op.index) =
        (MOpcode.all.map index).map s.integerCapacity by rw [List.map_map]; rfl,
      indices, ← List.sum_toFinset _ (List.nodup_finRange _), List.toFinset_finRange,
      ← i.placed.reservation]
    exact pos
  have advice := (Integer.Records.prepared_mem l.capacities .advice reserved).mpr (.inl rfl)
  unfold windows IntegerHost.planned
  generalize Integer.Records.preparedComposition l.capacities = sources at advice ⊢
  exact List.length_pos_of_mem advice

include i in
private theorem positive_mirrors {p : Spec.IntegerPlacement}
    (hp : s.placement.integer = some p) :
    0 < mirrorDraws (Protocol.Layout.balancedWidths s.logT p.pointerChunks) := by
  have chosen := Spec.Epoch1.selectedIntegerLayout i.placement.1
  rw [hp] at chosen
  have chunks : 0 < p.pointerChunks := by
    obtain ⟨_, _, positive, ok⟩ := chosen.2
    rw [ok.pointer]
    exact positive
  have size : 0 < (Protocol.Layout.balancedWidths s.logT p.pointerChunks).length := by
    simpa [Protocol.Layout.balancedWidths] using chunks
  unfold mirrorDraws Reduce.Ports.mirrorDrawCount
  apply Finset.sum_pos
  · intro j _
    exact Nat.add_pos_left Nat.one_pos _
  · exact ⟨⟨0, size⟩, Finset.mem_univ _⟩

/-- Every reservation selects both layouts, including when the total live count is zero.
The physical pointer can be taller than the sum of the class capacities. -/
theorem reserved (pos : 0 < Full.Epoch1.familyCapacity s.records .integerM) :
    let r := replay i a
    s.configuration.m = true ∧ ∃ p b,
      s.placement.integer = some p ∧ s.bitzPlan = some b ∧
      s.placement.integerCapacity = s.integerCapacity ∧
      Full.Epoch1.familyCapacity s.records .integerM ≤ p.ranks ∧
      (∃ sparse, Integer.Records.arithmeticPlan s.integerCapacity i.header.integerCount b =
        some sparse ∧ sparse.UsesPlan b s.integerCapacity i.header.integerCount) ∧
      r.m = .reserved (bridgeOf (windows i p b)) (frontOf s a b) ∧
      r.reserved = some (bridgeOf (windows i p b)) ∧
      r.families.integer = (windows i p b).mirrors + 1 + (windows i p b).advice ∧
      (windows i p b).logRecords = Nat.clog 2 p.ranks ∧
      (windows i p b).widths = Protocol.Layout.balancedWidths s.logT p.pointerChunks ∧
      0 < (windows i p b).sources ∧ 0 < mirrorDraws (windows i p b).widths := by
  obtain ⟨on, p, b, hp, hb⟩ := choices i pos
  have valid := i.placed.plan_admitted
  rw [hb] at valid
  have covered : ∀ j, i.header.integerCount j ≤ s.integerCapacity j :=
    fun j => Full.Epoch1.RecordEntries.liveCount_le_capacityOf i.records (.m j)
  obtain ⟨sparse, picked, _, _, _, uses⟩ :=
    Integer.Records.selected_sparse valid i.header.integerCount covered
  have ranks := Spec.Epoch1.selectedRanks i.placement.1 hp
  refine ⟨on, p, b, hp, hb, i.placed.capacities, i.placed.reservation.trans_le ranks,
    ⟨sparse, picked, uses⟩, ?_⟩
  simp only [replay, table, ReplayShape.reserved, selected_some i hp hb]
  exact ⟨trivial, trivial, trivial, rfl, rfl, positive_sources i p b pos, positive_mirrors i hp⟩

/-- Idle is a property of the counts. It never cancels the front or the membership
sources selected by a positive reservation. -/
theorem idle_front (idle : Full.Epoch1.familyLive s.records .integerM = 0) :
    let r := replay i a
    (∀ j, i.header.integerCount j = 0) ∧
    (s.configuration.m = false → r.frontEvents = []) ∧
    (s.configuration.m = true → Full.Epoch1.familyCapacity s.records .integerM = 0 →
      r.frontEvents = [.check .noPointer]) ∧
    (0 < Full.Epoch1.familyCapacity s.records .integerM →
      ∃ p b, s.placement.integer = some p ∧ s.bitzPlan = some b ∧
        r.frontEvents = (frontOf s a b).events ∧
        r.reserved = some (bridgeOf (windows i p b)) ∧ 0 < (windows i p b).sources) := by
  intro r
  refine ⟨?_, ?_, ?_, ?_⟩
  · have classes : Full.Epoch1.familyTypes .integerM =
        (List.finRange 13).map Full.Epoch1.RecordType.m :=
      Full.Epoch1.familyTypes_eq .integerM
    rw [Full.Epoch1.familyLive_eq_sum i.records, classes, List.map_map] at idle
    change ((List.finRange mClassCount).map i.header.integerCount).sum = 0 at idle
    rw [← List.sum_toFinset _ (List.nodup_finRange _), List.toFinset_finRange] at idle
    exact fun j => (Finset.sum_eq_zero_iff.mp idle) j (Finset.mem_univ _)
  · intro off
    simp only [r, ReplayShape.frontEvents, (disabled_m i a off).2]
  · intro on zero
    simp [r, ReplayShape.frontEvents, (unreserved i a zero).2.2.2.1, on]
  · intro pos
    obtain ⟨_, p, b, hp, hb, _, _, _, hm, hr, _, _, _, sources, _⟩ := reserved i a pos
    exact ⟨p, b, hp, hb, by simp only [r, ReplayShape.frontEvents, hm], hr, sources⟩

theorem pointer_price (pos : 0 < Full.Epoch1.familyCapacity s.records .integerM) :
    let r := replay i a
    ∃ bridge, r.reserved = some bridge ∧ ∃ d, r.squeezeAt .pointerCertificate = some d ∧
      d.loss = bridge.logRecords + 3 ∧
      d.coordinates = bridge.sourceCount + 1 + bridge.logRecords +
        mirrorDraws bridge.widths + bridge.readCount := by
  obtain ⟨_, p, b, _, _, _, _, _, _, hr, _, _, _, sources, mirrors⟩ := reserved i a pos
  refine ⟨bridgeOf (windows i p b), hr, ?_⟩
  generalize windows i p b = w at hr sources mirrors ⊢
  exact (replay i a).pointerCertificate_price hr sources mirrors

/-- The coverage input is indexed by the actual registered claims. The compatibility
condition identifies the physical front with the selected class layout. -/
theorem registered_coverage {bundle : OracleBundle} {v : BridgeView bundle}
    {placed : Placement (committedTable v)} (front : IntegerLayout placed)
    (data : bundle.Data) (frame : placed.frame = i.frame)
    {b : Spec.BitzPlan} (hb : s.bitzPlan = some b)
    (layout : front.front.stage.plan.layout = b.boundLayout s.integerCapacity i.header.integerCount)
    (pointer : ℕ → ℕ) (cov : Coverage v) :
    let w := registeredWindows v (Integer.Bridge.readPlan v) front.front.endpoints
    let first := fromM front pointer cov
    (replay i a).reserved = some (bridgeOf w) ∧
    (replay i a).families.integer = w.mirrors + 1 + w.advice ∧
    coverageProtocolSpec (bridgeOf w).logRecords (bridgeOf w).endpointCount =
      coverageProtocolSpec v.logRecords v.registration.endpointCount ∧
    (first.provider.toList.flatMap Join.Provider.gathers).length = (bridgeOf w).sourceCount ∧
    0 < (bridgeOf w).sourceCount := by
  intro w first
  have hp := front.selected
  rw [frame] at hp
  have same : w = windows i front.reservation b := by
    have plan := IntegerHost.registered_plan front data
    rw [frame, layout] at plan
    exact plan
  have sel := selected_some i hp hb
  rw [← same] at sel
  refine ⟨?_, ?_, rfl, ?_, Nat.lt_of_le_of_lt (Nat.zero_le _)
    v.registration.adviceSource.isLt⟩
  · simp only [replay, ReplayShape.reserved, table, sel]
  · simp only [replay, sel]
  · change ((fromM front pointer cov).provider.toList.flatMap Join.Provider.gathers).length =
      v.sourceCount
    simp [fromM, mProvider, mGathers]

/-- Changing the auxiliary trace cannot move a slot draw or a cycle charge. -/
theorem independent (other : Auxiliary) :
    let r := replay i a
    let t := replay i other
    r.reserved = t.reserved ∧ r.crossings = t.crossings ∧ r.finalCrossing = t.finalCrossing ∧
    r.families = t.families ∧ r.slotInputEvents = t.slotInputEvents ∧
    r.slotEvents = t.slotEvents ∧ r.cycleEvents = t.cycleEvents := by
  intro r t
  have same : r.reserved = t.reserved := by
    simp only [r, t, ReplayShape.reserved, replay, table]
    cases selected i with
    | none => cases s.configuration.m <;> rfl
    | some pair => cases pair; rfl
  have inputs : r.slotInputEvents = t.slotInputEvents := by
    simp only [ReplayShape.slotInputEvents, same]; rfl
  refine ⟨same, rfl, rfl, rfl, inputs, ?_, ?_⟩
  · simp only [ReplayShape.slotEvents, inputs, ReplayShape.pending, same]; rfl
  · simp only [ReplayShape.cycleEvents, ReplayShape.cycleMembers, ReplayShape.pending, same]; rfl

/-- The membership draw disappears at one physical rank. The two membership
coefficients remain alongside the actual native endpoints. -/
def coverageInputs (r : ReplayShape) : List Event :=
  r.reserved.toList.flatMap fun bridge =>
    draw .membership (.phase 1) [group (.point bridge.logRecords) 0] ++
      plainLinear .gather (bridge.endpointCount + 2)

def exchange (f : Spec.StraddleFamily) (n : ℕ) (closing : Bool) : List Event :=
  draw (.straddleValue f) (.phase 1) [group (.point (straddleValueWidth f n)) 0] ++
    [.check (.valueIdentity f), .absorb (.straddleTerms f)] ++
    draw (.straddleGather f) (.phase 1) (gatherParts [] 3 closing)

private theorem inputs (r : ReplayShape) (products : r.products = []) :
    r.slotInputEvents = coverageInputs r ++
      r.crossings.flatMap (fun (f, n) => exchange f n (r.finalCrossing = some f)) ++
      (if r.crossings.isEmpty then
        plainLinear .slotLanes 2 ++ plainLinear .slotMix (1 + r.reserved.isSome.toNat)
       else []) := by
  simp only [ReplayShape.slotInputEvents, coverageInputs, exchange, products, List.flatMap_nil,
    List.append_nil, ReplayShape.gathered]
  cases r.crossings.isEmpty <;> rfl

/-- The four branches are indexed by reserved ranks. Both the scheduled events
and the adaptive protocol use the same load-before-store order.
`crates/binary-jolt-verifier/src/grinding.rs::PhaseTable::from_statement_schedule`,
`crates/binary-jolt-verifier/src/grinding/phase.rs::PhaseGroups::straddle_gather` -/
theorem both_occupied (load : i.frame.ranks .load ≠ 0) (store : i.frame.ranks .store ≠ 0)
    (tail : OracleProtocolSpec) :
    let r := replay i a
    let l := i.frame.logRecords .load
    let t := i.frame.logRecords .store
    r.crossings = [(.load, l), (.store, t)] ∧ r.finalCrossing = some .store ∧
    r.slotInputEvents = coverageInputs r ++
      (exchange .load l false ++ exchange .store t true) ∧
    bothSpec i.frame tail = oneSpec i.frame .load (oneSpec i.frame .store tail) := by
  intro r l t
  have h : r.crossings = [(.load, l), (.store, t)] := by
    simp [r, replay, ReplayShape.crossings, dimension, portGeometry, load, store, l, t]
  have last : r.finalCrossing = some .store := by simp only [ReplayShape.finalCrossing, h]; rfl
  refine ⟨h, last, ?_, ?_⟩
  · rw [inputs r rfl, h, last]
    simp
  · rw [bothSpec, reserved_positive load, reserved_positive store]

theorem load_only (load : i.frame.ranks .load ≠ 0) (store : i.frame.ranks .store = 0)
    (tail : OracleProtocolSpec) :
    let r := replay i a
    let l := i.frame.logRecords .load
    r.crossings = [(.load, l)] ∧ r.finalCrossing = some .load ∧
    r.slotInputEvents = coverageInputs r ++ exchange .load l true ∧
    bothSpec i.frame tail = oneSpec i.frame .load tail := by
  intro r l
  have h : r.crossings = [(.load, l)] := by
    simp [r, replay, ReplayShape.crossings, dimension, portGeometry, load, store, l]
  have last : r.finalCrossing = some .load := by simp only [ReplayShape.finalCrossing, h]; rfl
  refine ⟨h, last, ?_, ?_⟩
  · rw [inputs r rfl, h, last]
    simp
  · rw [bothSpec, reserved_positive load, absent store]

theorem store_only (load : i.frame.ranks .load = 0) (store : i.frame.ranks .store ≠ 0)
    (tail : OracleProtocolSpec) :
    let r := replay i a
    let t := i.frame.logRecords .store
    r.crossings = [(.store, t)] ∧ r.finalCrossing = some .store ∧
    r.slotInputEvents = coverageInputs r ++ exchange .store t true ∧
    bothSpec i.frame tail = oneSpec i.frame .store tail := by
  intro r t
  have h : r.crossings = [(.store, t)] := by
    simp [r, replay, ReplayShape.crossings, dimension, portGeometry, load, store, t]
  have last : r.finalCrossing = some .store := by simp only [ReplayShape.finalCrossing, h]; rfl
  refine ⟨h, last, ?_, ?_⟩
  · rw [inputs r rfl, h, last]
    simp
  · rw [bothSpec, absent load, reserved_positive store]

theorem neither (load : i.frame.ranks .load = 0) (store : i.frame.ranks .store = 0)
    (tail : OracleProtocolSpec) :
    let r := replay i a
    r.crossings = [] ∧ r.finalCrossing = none ∧ r.gathered = false ∧
    r.pending = s.placement.integer.isSome ∧ bothSpec i.frame tail = tail ∧
    r.slotInputEvents = coverageInputs r ++
      (plainLinear .slotLanes 2 ++ plainLinear .slotMix (1 + r.reserved.isSome.toNat)) := by
  intro r
  have h : r.crossings = [] := by
    simp [r, replay, ReplayShape.crossings, dimension, portGeometry, load, store]
  have hg : r.gathered = false := by simp only [ReplayShape.gathered, h]; rfl
  refine ⟨h, ?_, hg, ?_, ?_, ?_⟩
  · simp only [ReplayShape.finalCrossing, h]; rfl
  · rw [ReplayShape.pending, hg, Bool.or_false]
    exact (occupancy i a).2.1
  · rw [bothSpec, absent load, absent store]
  · rw [inputs r rfl, h]
    simp

/-- Store has priority at the closing position, independently of the live counts. -/
def closes (frame : PlacedHeader) (f : Straddle.Family) : Prop :=
  frame.ranks f ≠ 0 ∧ (f = .load → frame.ranks .store = 0)

theorem closing_iff (f : Straddle.Family) :
    (replay i a).finalCrossing = some (headerFamily f) ↔ closes i.frame f := by
  let tail := OracleProtocolSpec.done
  by_cases load : i.frame.ranks .load = 0
  · by_cases store : i.frame.ranks .store = 0
    · rw [(neither i a load store tail).2.1]
      cases f <;> simp [closes, load, store]
    · rw [(store_only i a load store tail).2.1]
      cases f <;> simp [closes, headerFamily, load, store]
  · by_cases store : i.frame.ranks .store = 0
    · rw [(load_only i a load store tail).2.1]
      cases f <;> simp [closes, headerFamily, load, store]
    · rw [(both_occupied i a load store tail).2.1]
      cases f <;> simp [closes, headerFamily, load, store]

/-- With neither crossing the mix is still separate. The native-only batch has
one coefficient. An M-only batch has two and a native exit, with no RAM field. -/
theorem separate_inputs (load : i.frame.ranks .load = 0) (store : i.frame.ranks .store = 0) :
    let r := replay i a
    (Full.Epoch1.familyCapacity s.records .integerM = 0 →
      r.pending = false ∧ r.slotInputEvents = plainLinear .slotLanes 2 ++ plainLinear .slotMix 1) ∧
    (0 < Full.Epoch1.familyCapacity s.records .integerM →
      r.pending = true ∧ ∃ bridge, r.reserved = some bridge ∧
        r.slotInputEvents =
          (draw .membership (.phase 1) [group (.point bridge.logRecords) 0] ++
            plainLinear .gather (bridge.endpointCount + 2)) ++
          (plainLinear .slotLanes 2 ++ plainLinear .slotMix 2)) := by
  intro r
  obtain ⟨_, _, _, pending, _, slots⟩ := neither i a load store OracleProtocolSpec.done
  constructor
  · intro zero
    obtain ⟨hp, _, _, _, hr, _⟩ := unreserved i a zero
    rw [pending, hp, slots, coverageInputs, hr]
    exact ⟨rfl, rfl⟩
  · intro pos
    obtain ⟨_, p, b, hp, _, _, _, _, _, hr, _⟩ := reserved i a pos
    have pendingM : r.pending = true := pending.trans (congrArg Option.isSome hp)
    refine ⟨pendingM, _, hr, ?_⟩
    rw [slots, coverageInputs, hr]
    simp

/-- The actual registration retains each family's dimension and both products,
in addition to any earlier M products. -/
theorem registration {bundle : OracleBundle} {t : ℕ}
    (earlier : Earlier i.frame bundle t) (sources : Sources bundle)
    (samples : Selections i.frame) :
    let r := replay i a
    let reg := register earlier sources samples
    reg.crossings.map (fun c => (headerFamily c.family, c.table.logRecords)) = r.crossings ∧
    reg.gathers = earlier.provider.toList.flatMap Join.Provider.gathers ++
      reg.crossings.flatMap (fun c => [c.gather, c.ram]) ∧
    reg.gathers.length = (earlier.provider.toList.flatMap Join.Provider.gathers).length +
      2 * r.crossings.length := by
  intro r reg
  have same : reg.crossings.map (fun c => (headerFamily c.family, c.table.logRecords)) =
      r.crossings := by
    have registered := layout earlier sources samples
    have map : reg.crossings.map (fun c => (headerFamily c.family, c.table.logRecords)) =
        (reg.crossings.map (·.family)).map (fun f => (headerFamily f, i.frame.logRecords f)) := by
      rw [List.map_map]
      apply List.map_congr_left
      intro c hc
      exact congrArg (Prod.mk (headerFamily c.family)) (registered.2 c hc).2.2
    rw [map, registered.1]
    change (Reduce.Ports.occupiedFamilies (portGeometry i.frame)).map _ =
      ((dimension i.frame .load).map (Spec.StraddleFamily.load, ·)).toList ++
        ((dimension i.frame .store).map (Spec.StraddleFamily.store, ·)).toList
    unfold Reduce.Ports.occupiedFamilies dimension
    cases hl : (portGeometry i.frame).occupied .load <;>
      cases hs : (portGeometry i.frame).occupied .store <;>
      simp [hl, hs, headerFamily]
  have count : r.crossings.length = reg.crossings.length := by rw [← same, List.length_map]
  have pairs : (reg.crossings.flatMap fun c => [c.gather, c.ram]).length =
      2 * reg.crossings.length := by
    generalize reg.crossings = xs
    induction xs with
    | nil => rfl
    | cons c xs ih => simp only [List.flatMap_cons, List.length_append, List.length_cons,
        List.length_nil, ih, Nat.mul_succ]; omega
  refine ⟨same, gather_order sources earlier samples, ?_⟩
  rw [gather_order sources earlier samples, List.length_append, pairs, count]

/-- The native configuration still has to supply its five routers. All other
cycle price indices are fixed by the public frame. -/
theorem cycle_dimensions {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {view : Reduce.Cycles.TableView admitted oracles.bundle} (placed : Placement view)
    (frame : placed.frame = i.frame)
    (first : Earlier placed.frame oracles.bundle admitted.logT) (sources : Sources oracles.bundle)
    (samples : Selections placed.frame)
    (parts : CycleParts oracles placed.frame (register first sources samples).gathers)
    (native : parts.native.batch.count = 5) :
    CycleDimensions (cycleHost (oracles := oracles) first sources samples parts) (replay i a) := by
  refine ⟨native, placed.trace.symm.trans (congrArg (·.logT) frame), ?_, ?_, ?_, rfl, rfl⟩
  · exact congrArg (fun f => (families f).load) frame
  · exact congrArg (fun f => (families f).store) frame
  · exact (congrArg (fun f => f.placement.integer.isSome) frame).trans (occupancy i a).2.1.symm

/-- The registered exit is the memory reader's exit. M contributes no post-state
increment, and even two crossings contribute just one joint RAM field. -/
theorem exit_alignment :
    let r := replay i a
    let e := (families i.frame).exitShape
    e = memoryExitShape (portGeometry i.frame) ∧ e = .slots 0 (!r.crossings.isEmpty) ∧
    e.memory = r.gathered ∧ e.increments = 0 ∧ e.fieldCount = r.gathered.toNat ∧
    r.pending = (s.placement.integer.isSome || e.memory) := by
  intro r e
  have hm : e = memoryExitShape (portGeometry i.frame) :=
    cycleFamilies_exit (portGeometry i.frame) i.frame.placement.integer.isSome
  have gather : r.gathered = !r.crossings.isEmpty := rfl
  have shape : e = .slots 0 (!r.crossings.isEmpty) := by
    rw [hm]
    change memoryExitShape (portGeometry i.frame) =
      .slots 0 (!(((dimension i.frame .load).map (Spec.StraddleFamily.load, ·)).toList ++
        ((dimension i.frame .store).map (Spec.StraddleFamily.store, ·)).toList).isEmpty)
    unfold memoryExitShape dimension
    cases (portGeometry i.frame).occupied .load <;>
      cases (portGeometry i.frame).occupied .store <;> rfl
  have mem : e.memory = r.gathered := by simp only [shape, gather]; rfl
  refine ⟨hm, shape, mem, by simp only [shape]; rfl, ?_, ?_⟩
  · rw [shape, gather]
    cases r.crossings.isEmpty <;> rfl
  · rw [ReplayShape.pending, mem, (occupancy i a).2.1]

/-- Recover the exact window, including the no-provider branch where there is
no cut after six rounds. The exit list is determined by the wire field count. -/
theorem slot_window :
    let r := replay i a
    let e := (families i.frame).exitShape
    ∃ w, r.windowAt .slots = some w ∧
      r.slotEvents = r.slotInputEvents ++ [.rounds w] ++ r.exit .slots ∧
      w.field = .binary ∧ w.degrees = List.replicate 6 2 ++ List.replicate 11 2 ∧
      w.prefixDegrees = (if r.pending then List.replicate 6 2 else []) ∧
      w.exits = (if r.pending then [(6, .slotExit :: List.replicate e.fieldCount .slotMemory)]
        else []) := by
  intro r e
  let exits : List Absorb := .slotExit :: if r.crossings.isEmpty then [] else [.slotMemory]
  let w : Window := ⟨.slots, .binary, 17, 2, [], if r.pending then List.replicate 6 2 else [],
    if r.pending then [(6, exits)] else []⟩
  have rounds : sumcheck w = [.rounds w] := rfl
  have events : r.slotEvents = r.slotInputEvents ++ [.rounds w] ++ r.exit .slots := by
    change r.slotInputEvents ++ sumcheck w ++ r.exit .slots = _
    rw [rounds]
  have member : Event.rounds w ∈ r.schedule := by
    simp only [ReplayShape.schedule, events, List.mem_append]
    iterate 8 apply Or.inl
    exact Or.inr (Or.inl (Or.inr (List.mem_singleton.mpr rfl)))
  refine ⟨w, r.windowAt_of_mem member, events, rfl, ?_, rfl, ?_⟩
  · have degrees : hostedDegrees 17 2 [] = List.replicate 17 2 := by
      simp [hostedDegrees, Hosted.paddedDegree]
    simp only [Window.degrees, w, degrees]
    cases r.pending <;> rfl
  · have count : e.fieldCount = (!r.crossings.isEmpty).toNat := (exit_alignment i a).2.2.2.2.1
    rw [count]
    unfold w exits
    cases r.crossings.isEmpty <;> rfl

open Router.Slots.Virtual (batchProtocolSpec nilProtocolSpec exitAdmitted)

/-- A generic earlier provider might have no products. Require nonemptiness
only for a present provider. The coverage construction below supplies it. -/
theorem configured {bundle : OracleBundle} {t : ℕ} {f : PlacedHeader} (frame : f = i.frame)
    (earlier : Earlier f bundle t) (sources : Sources bundle) (samples : Selections f)
    (active : ∀ p ∈ earlier.provider, p.gathers ≠ []) :
    let r := replay i a
    let gs := (register earlier sources samples).gathers
    let e := (families f).exitShape
    (!gs.isEmpty) = r.pending ∧ exitAdmitted gs e = true ∧
      Router.Slots.Virtual.configuredProtocolSpec e gs =
        if r.pending then batchProtocolSpec e else nilProtocolSpec := by
  subst f
  intro r gs e
  have count := (registration i a earlier sources samples).2.2
  have first : (earlier.provider.toList.flatMap Join.Provider.gathers).length = 0 ↔
      r.reserved.isSome = false := by
    rw [(occupancy i a).2.1]
    change _ ↔ i.frame.placement.integer.isSome = false
    rw [← earlier.present]
    cases h : earlier.provider with
    | none => simp
    | some p =>
      have nonempty := active p (Option.mem_def.mpr h)
      simp [nonempty]
  have empty : gs = [] ↔ r.pending = false := by
    have g : r.gathered = !r.crossings.isEmpty := rfl
    rw [← List.length_eq_zero_iff, count, Nat.add_eq_zero_iff, first, ReplayShape.pending, g,
      Bool.or_eq_false_iff]
    simp [r]
  have present : (!gs.isEmpty) = r.pending := by
    cases hp : r.pending with
    | false =>
      have h := empty.mpr hp
      simp only [h]; rfl
    | true =>
      have h : gs ≠ [] := fun eq => Bool.false_ne_true ((empty.mp eq).symm.trans hp)
      cases hgs : gs with
      | nil => exact (h hgs).elim
      | cons _ _ => rfl
  refine ⟨present, ?_, ?_⟩
  · have mem : e.memory = r.gathered := (exit_alignment i a).2.2.1
    unfold exitAdmitted
    rw [mem]
    cases hg : gs.isEmpty
    · rfl
    · have p : r.pending = false := empty.mp (List.isEmpty_iff.mp hg)
      have g : r.gathered = false := (Bool.or_eq_false_iff.mp (show
        (r.reserved.isSome || r.gathered) = false from p)).2
      simp only [g]
      rfl
  · rw [← present]
    cases gs <;> rfl

theorem coverage_active {bundle : OracleBundle} {v : BridgeView bundle}
    {placed : Placement (committedTable v)} (front : IntegerLayout placed)
    (pointer : ℕ → ℕ) (cov : Coverage v) :
    ∀ p ∈ (fromM front pointer cov).provider, p.gathers ≠ [] := by
  intro p h
  obtain rfl := Option.some.inj (Option.mem_def.mp h)
  apply List.ne_nil_of_length_pos
  simp only [mProvider, mGathers, List.length_ofFn]
  exact Nat.lt_of_le_of_lt (Nat.zero_le _) v.registration.adviceSource.isLt

private theorem last_singleton {α : Type*} (xs : List α) (x : α) :
    (xs ++ [x]).getLast? = some x := by
  induction xs with
  | nil => rfl
  | cons y ys ih =>
    cases ys with
    | nil => rfl
    | cons z zs => exact ih

/-- The final pair in the actual registered list belongs to the family whose
ledger draw closes the inputs. No permutation of the preceding gathers is needed. -/
theorem closing_pair {bundle : OracleBundle} {t : ℕ}
    (earlier : Earlier i.frame bundle t) (sources : Sources bundle)
    (samples : Selections i.frame) {f : Straddle.Family} (closing : closes i.frame f) :
    let reg := register earlier sources samples
    (replay i a).finalCrossing = some (headerFamily f) ∧
    ∃ (pre : List (Join.CrossingGather bundle)) (c : Join.CrossingGather bundle),
      reg.crossings = pre ++ [c] ∧ c.family = f ∧
      reg.gathers = (earlier.provider.toList.flatMap Join.Provider.gathers ++
        pre.flatMap (fun x => [x.gather, x.ram])) ++ [c.gather, c.ram] := by
  intro reg
  have last := (closing_iff i a f).mpr closing
  refine ⟨last, ?_⟩
  dsimp only [reg]
  obtain ⟨dims, order, _⟩ := registration i a earlier sources samples
  rw [ReplayShape.finalCrossing, ← dims] at last
  rw [order]
  generalize (register earlier sources samples).crossings = xs at last ⊢
  induction xs using List.reverseRecOn with
  | nil => simp at last
  | append_singleton xs c _ =>
    simp only [List.map_append, List.map_cons, List.map_nil, last_singleton, Option.map_some] at last
    have eq : headerFamily c.family = headerFamily f := Option.some.inj last
    have family : c.family = f := by
      revert eq
      cases c.family <;> cases f <;> simp [headerFamily]
    exact ⟨xs, c, rfl, family, by simp [List.flatMap_append]⟩

/-- The same two challenges as coverage registration, with the zero-dimensional
membership challenge costing zero and occupying no ledger row. -/
theorem coverage_price {p : Spec.IntegerPlacement} {b : Spec.BitzPlan}
    (hp : s.placement.integer = some p) (hb : s.bitzPlan = some b)
    (path : Path (coverageProtocolSpec (windows i p b).logRecords (windows i p b).endpoints)) :
    let bridge := bridgeOf (windows i p b)
    let events := coverageInputs (replay i a)
    let rows := cycleRows events
    (∃ rest, (replay i a).slotInputEvents = events ++ rest) ∧
    rows = (if bridge.logRecords = 0 then [] else
      [(bridge.logRecords, ⟨.draw .membership 0, .binary bridge.logRecords⟩)]) ++
        [(bridge.endpointCount + 2, ⟨.draw .gather 0, .binary 1⟩)] ∧
    (∑ c ∈ challengeNodesOn oracleRoles _ path,
      coverageRbrError bridge.logRecords bridge.endpointCount c) =
      ((events.flatMap Event.nodes).map fun node => node.price.error).sum := by
  intro bridge events rows
  have hr : (replay i a).reserved = some bridge := by
    simp only [bridge, ReplayShape.reserved, replay, table, selected_some i hp hb]
  have row : rows = (if bridge.logRecords = 0 then [] else
      [(bridge.logRecords, ⟨.draw .membership 0, .binary bridge.logRecords⟩)]) ++
        [(bridge.endpointCount + 2, ⟨.draw .gather 0, .binary 1⟩)] := by
    simp only [rows, events, coverageInputs, hr, Option.toList_some,
      List.flatMap_cons, List.flatMap_nil, List.append_nil, cycleRows_append]
    rw [linear_rows .gather (by omega : 0 < bridge.endpointCount + 2)]
    by_cases zero : bridge.logRecords = 0
    · simp only [zero]; rfl
    · rw [squeeze_rows .membership (.phase 1) (group (.point bridge.logRecords) 0) rfl
        (group_coordinates (.point bridge.logRecords) 0) (Nat.pos_of_ne_zero zero)]
      simp [group, GroupKind.len, zero, phaseLoss, GroupKind.loss, relationBit]
  refine ⟨?_, row, ?_⟩
  · rw [inputs (replay i a) rfl, List.append_assoc]
    exact ⟨_, rfl⟩
  · obtain ⟨_, _, ⟨⟩⟩ := path
    erw [sum_challengeNodesOn_receiver (h := rfl), sum_challengeNodesOn_receiver (h := rfl),
      challengeNodesOn_pure, Finset.sum_empty, add_zero]
    change nodeError bridge.logRecords + (Fintype.card F128 : ℝ≥0∞)⁻¹ = _
    rw [← cycleRows_nodes events]
    change _ = ((rows.map Prod.snd).map fun node => node.price.error).sum
    rw [row]
    rw [← nodeError_one]
    by_cases zero : bridge.logRecords = 0 <;>
      simp [zero, Price.error, Price.idealError, nodeError]

theorem separate_prices (load : i.frame.ranks .load = 0) (store : i.frame.ranks .store = 0) :
    let r := replay i a
    r.squeezeAt .link = none ∧
    cycleRows r.slotInputEvents = cycleRows (coverageInputs r) ++
      [(2, ⟨.draw .slotLanes 0, .binary 1⟩),
       (1 + r.reserved.isSome.toNat, ⟨.draw .slotMix 0, .binary 1⟩)] := by
  intro r
  obtain ⟨hc, _, _, _, _, hs⟩ := neither i a load store OracleProtocolSpec.done
  refine ⟨r.link_absent hc, ?_⟩
  dsimp only [r]
  rw [hs, cycleRows_append]
  cases (replay i a).reserved.isSome <;> rfl

/-- The point is consumed even on rejection. Only a successful decode reaches
the coefficient triple. The physical ledger keeps the check before absorption. -/
theorem crossing_prices (f : Straddle.Family) (occupied : i.frame.ranks f ≠ 0)
    (msg : Message f) (tail : OracleProtocolSpec) :
    let r := replay i a
    let k := headerFamily f
    let n := i.frame.logRecords f + f.valueBits
    (k, i.frame.logRecords f) ∈ r.crossings ∧
    ([.draw (.straddleValue k), .check (.valueIdentity k), .absorb (.straddleTerms k),
      .draw (.straddleGather k)] : List Step) <:+: r.steps ∧
    (∃ d, r.squeezeAt (.straddleValue k) = some d ∧ d.loss = n ∧ d.coordinates = n) ∧
    (decode f msg = none → afterSpec tail (decode f msg) = OracleProtocolSpec.done) ∧
    (∀ sent, decode f msg = some sent → afterSpec tail (decode f msg) =
      OracleProtocolSpec.challenge (Fin 3 → F128) tail) := by
  intro r k n
  have mem : (k, i.frame.logRecords f) ∈ r.crossings := by
    cases f <;> simp [k, r, replay, ReplayShape.crossings, dimension, portGeometry,
      headerFamily, occupied]
  have width : straddleValueWidth k (i.frame.logRecords f) = n := by cases f <;> rfl
  refine ⟨mem, r.straddle_boundary mem, ?_, ?_, ?_⟩
  · rw [← width]
    exact r.straddleValue_price mem
  · intro bad
    simp only [bad, afterSpec]
  · intro sent ok
    simp only [ok, afterSpec]

/-- A successful nonclosing load continues with the store point, before lanes
or mix. The load gather has exactly one three-coordinate part. -/
theorem nonclosing_load (load : i.frame.ranks .load ≠ 0) (store : i.frame.ranks .store ≠ 0)
    (tail : OracleProtocolSpec) (msg : Message .load) {sent : Straddle.ValueFields F128}
    (ok : decode .load msg = some sent) :
    let r := replay i a
    (∃ d, r.squeezeAt (.straddleGather .load) = some d ∧ d.loss = 1 ∧ d.coordinates = 3) ∧
    afterSpec (reservedSpec i.frame .store tail) (decode .load msg) =
      OracleProtocolSpec.challenge (Fin 3 → F128) (oneSpec i.frame .store tail) := by
  obtain ⟨hc, last, _⟩ := both_occupied i a load store tail
  have mem : (Spec.StraddleFamily.load, i.frame.logRecords .load) ∈ (replay i a).crossings := by
    rw [hc]
    exact List.mem_cons_self
  constructor
  · have price := (replay i a).straddleGather_price mem
    rw [last] at price
    exact price
  · simp only [reserved_positive store, ok, afterSpec]

/-- Read the two adjacent rows off the last occupied draw of this very replay.
The split continuation describes the existing protocol only. No error bound
for the split follows from these grouped rows. -/
theorem closing_prices (f : Straddle.Family)
    (chosen : closes i.frame f)
    (msg : Message f) {sent : Straddle.ValueFields F128} (ok : decode f msg = some sent) :
    let r := replay i a
    let e := (families i.frame).exitShape
    let site := Site.straddleGather (headerFamily f)
    let d : Squeeze := ⟨site, .binary, .phase 1, gatherParts [] 3 true, []⟩
    e.fieldCount = 1 ∧ r.pending = true ∧
    (∃ pre, r.slotInputEvents = pre ++ [.squeeze d]) ∧
    d.loss = 2 ∧ (d.parts.map coordinates).zip d.nodes =
      [(5, ⟨.draw site 0, .binary 1⟩), (2, ⟨.draw site 1, .binary 1⟩)] ∧
    (∃ pre post : List Ledger.Epoch1.Node, r.nodes = pre ++ d.nodes ++ post ∧
      List.Disjoint (d.nodes.map (·.id)) ((pre ++ post).map (·.id))) ∧
    (∃ rest : OracleProtocolSpec, afterSpec (batchProtocolSpec e) (decode f msg) =
      FreeM.append (OracleProtocolSpec.challenge (Fin 3 → F128)
        (OracleProtocolSpec.challenge (Fin 2 → F128)
          (OracleProtocolSpec.challenge (Fin 2 → F128) OracleProtocolSpec.done))) fun _ => rest) := by
  intro r e site d
  let k := headerFamily f
  have last := (closing_iff i a f).mpr chosen
  obtain ⟨_, loss, _, _, rows, separate, split, _⟩ := fused_prices r k last
  have cut : ∃ (pre : List (Spec.StraddleFamily × ℕ)) (n : ℕ),
      r.crossings = pre ++ [(k, n)] := by
    have h : r.crossings.getLast?.map Prod.fst = some k := last
    generalize r.crossings = xs at h ⊢
    induction xs using List.reverseRecOn with
    | nil => simp at h
    | append_singleton xs pair _ =>
      rw [last_singleton] at h
      have eq : pair.1 = k := Option.some.inj h
      exact ⟨xs, pair.2, by rw [← eq]⟩
  obtain ⟨pre, n, cut⟩ := cut
  have gathered : r.gathered = true := by simp [ReplayShape.gathered, cut]
  refine ⟨?_, ?_, ?_, loss, rows, separate, ?_⟩
  · exact (exit_alignment i a).2.2.2.2.1.trans (congrArg Bool.toNat gathered)
  · simp [ReplayShape.pending, gathered]
  · have closing : decide (r.finalCrossing = some k) = true := decide_eq_true last
    rw [ReplayShape.slotInputEvents, ite_eq_left gathered, List.append_nil, cut]
    simp only [List.flatMap_append, List.flatMap_cons, List.flatMap_nil, List.append_nil,
      closing, ← List.append_assoc]
    exact ⟨_, rfl⟩
  · rw [ok]
    exact split e sent

/-- All slot inputs and rounds form one contiguous segment of the same ledger.
This compares ledger entries only, independently of any choice of local errors. -/
theorem slot_segment :
    let r := replay i a
    let pre := (r.frontEvents ++ r.outerEvents).flatMap Event.nodes
    let slots := r.slotEvents.flatMap Event.nodes
    ∃ post, r.nodes = pre ++ slots ++ post ∧
      (slots.map (·.id)).Nodup ∧
      List.Disjoint (slots.map (·.id)) ((pre ++ post).map (·.id)) ∧
      (slots.map fun node => node.price.error).sum ≤ r.ledgerError := by
  intro r pre slots
  let post := (r.cycleEvents ++ r.readEvents ++ r.imageEvents ++ r.valueEvents ++
    r.bytecodeEvents ++ r.reductionEvents ++ r.openingEvents ++
    (r.front.map FrontShape.openingEvents).getD []).flatMap Event.nodes
  have split : r.nodes = pre ++ slots ++ post := by
    simp only [ReplayShape.nodes, ReplayShape.schedule, pre, slots, post, List.flatMap_append,
      List.append_assoc]
  have unique := r.node_ids_nodup
  rw [split, List.map_append, List.map_append, List.nodup_append', List.nodup_append'] at unique
  refine ⟨post, split, unique.1.2.1, ?_, ?_⟩
  · rw [List.map_append]
    intro id hit elsewhere
    rcases List.mem_append.mp elsewhere with left | right
    · exact unique.1.2.2 left hit
    · exact unique.2.2 (List.mem_append.mpr (.inr hit)) right
  · rw [ReplayShape.ledgerError, split, List.map_append, List.map_append,
      List.sum_append, List.sum_append]
    exact le_trans le_add_self le_self_add

end AdmittedShape

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
