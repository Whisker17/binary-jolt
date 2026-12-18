import BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.Completion
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.Extraction
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.Encoding
import BinaryJoltQed.Piop.Composition.Configured.Defs.Families
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Placement.Transfer
import BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Configured
import BinaryJoltQed.Piop.Memory.Read.Proofs.Meaning
import BinaryJoltQed.Piop.Composition.Proofs.Position
import BinaryJoltQed.Piop.Composition.Proofs.RecordWindows
import BinaryJoltQed.Spec.Proofs.Machine

/-!
# Obligations of the base family

The base family covers native lanes, register and RAM history, protection, the halt and the
Sail simulation. Its mask-3 counterparts are `Composition.honestTable_of_run`,
`Composition.replay_of_identities`, `Composition.remaining_complete` and
`Composition.phase_correspondence`.

## Main results

* `base_encodes` and `base_extracts` relate runs and sheets.
* `base_placed` keeps the native columns in sheet zero.
* `baseIdentities_of_residuals` transfers the native, bytecode and RAM checks to the sheets.
* `batches_complete` proves completeness of the shared batches.
* `base_ledger` matches the schedule to the ledger.
-/

namespace BinaryJoltQed.Piop.Composition.Configured

-- CHECK: crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness::prepare_with_ram
/-- An admitted run with a matching header has an honest table. Every honest table of the run
satisfies the lane, one-hot, entry, output, protection and halt claims. -/
theorem base_encodes : FamilyEncodes .base := by
  exact baseEncoding

-- CHECK: crates/binary-jolt-verifier/src/verifier.rs::verify_body
/-- The base and crossing claims make every base cycle a machine step. Under the base claims, a
trace that steps at every cycle has Sail states up to its replayed halt. That halt lies within
the trace and ends at the final PC. -/
theorem base_extracts : FamilyExtracts .base := by
  exact baseExtraction

open private native_sheets from BinaryJoltQed.Piop.Composition.Proofs.Position.Ledger

-- CHECK: crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::place_native_prefix
/-- The native columns use one sheet, and admission leaves room in sheet zero for each of them. -/
theorem base_placed : FamilyPlaced .base := by
  intro shape inst
  exact ⟨native_sheets inst, (Spec.witnessGeometry_lawful shape inst).1⟩

open Interactive Interaction PFunctor.FreeM

-- CHECK: crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream
/-- The honest batches after the commitment succeed for every configuration in scope when the
sheets satisfy every identity. -/
theorem batches_complete : BatchesComplete := by
  intro shape scope
  rintro ⟨statement, data⟩ ⟨⟩ ⟨⟨honest⟩, _⟩ outcome supported
  have branch : (afterCommit statement scope).CompleteAt data.2 := by
    unfold afterCommit
    split
    · exact empty_complete honest scope ‹shape.bitzPlan = none›
    · exact LivePlan.complete _ honest
  simp only [Choreo.jointRun, remaining, Choreo.jointRunAux_mapBundle] at supported
  exact ⟨branch _ (afterCommit_follows statement scope) outcome supported, Set.mem_univ _⟩

section Residuals

open Protocol Verifier.Transcript Reduce.Ports Memory
open private Read.twoPart_empty Read.twoPart_add_scaled from
  BinaryJoltQed.Piop.Memory.Read.Proofs.Meaning
open private StraddlePlacement.agreement StraddlePlacement.writes_eq StraddlePlacement.lift_decode from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Placement.Agreement
open private StraddlePlacement.placed_list from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Placement.Transfer

variable {shape : Spec.Shape} {a : Verifier.Admitted} {B : OracleBundle}
  {g : PortGeometry} {v : Reduce.Cycles.TableView a B}

/-- All records linked to one cycle name the same two adjacent words. A third word
therefore has zero record increment, even when the commitment repeats a record. -/
private theorem untouched_word (a : Verifier.Admitted) (rs : List Rv64i.StraddleRecord)
    (j : Fin (2 ^ a.logT)) (base : ℕ)
    (linked : ∀ r ∈ rs, r.cycle = j.val → r.baseWord = base) :
    ∃ k : Fin (2 ^ a.logKRam), ∀ i : Fin 64,
      Constraints.Run.recordIncrement (R := F128) a.widths rs k i j = 0 := by
  have room : 2 < 2 ^ a.logKRam :=
    lt_of_lt_of_le (by decide : 2 < 2 ^ 5) (Nat.pow_le_pow_right (by decide) a.dims.ram.1)
  let k : Fin (2 ^ a.logKRam) := if base = 0 then ⟨2, room⟩ else ⟨0, Nat.two_pow_pos _⟩
  have outside : k.val ≠ base ∧ k.val ≠ base + 1 := by
    unfold k
    split <;> simp only <;> omega
  refine ⟨k, fun i => ?_⟩
  unfold Constraints.Run.recordIncrement
  apply List.sum_eq_zero
  intro value member
  obtain ⟨r, hr, rfl⟩ := List.mem_map.mp member
  obtain ⟨mem, cycle⟩ := List.mem_filter.mp hr
  simp [Rv64i.StraddleRecord.delta, Rv64i.StraddleRecord.applyIncrements,
    linked r mem (beq_iff_eq.mp cycle), outside.1, outside.2, Tables.ofBool]

/-- At a word untouched by the records the combined residual is just the native
contribution. Subtracting it at every word gives protection for the record writes. -/
private theorem memory_of_residuals (n : Bytecode.NativeConfiguration a)
    (p : PortPlacement g v) (bits : BitTable a) (rs : List Rv64i.StraddleRecord) (d : B.Data)
    (writes : ∀ k bit j, Read.portWrites (readConfig n) (readHooks n p) d k bit j =
      Constraints.Run.recordIncrement a.widths rs k bit j)
    (linked : ∀ j : Fin (2 ^ a.logT), ∃ base, ∀ r ∈ rs, r.cycle = j.val → r.baseWord = base)
    (protect : Read.ConfiguredProtectionVanishesAfter (readConfig n) (readHooks n p) bits d
      (Fin.elim0 : Fin 0 → F128) (Fin.elim0 : Fin 0 → F128))
    (outputs : Read.ConfiguredOutputsVanishAfter (readConfig n) (readHooks n p) bits d
      (Fin.elim0 : Fin 0 → F128)) :
    Constraints.Run.OutputsAgree a.widths (fieldTable bits) rs n.pub ∧
    Constraints.Run.ProtectionHolds a.widths (fieldTable bits) rs n.pub a.protectedWords := by
  simp only [Read.ConfiguredProtectionVanishesAfter, Read.combinedProtectionResidual,
    Read.portWriteResidual, Read.twoPart_add_scaled, Read.twoPart_empty] at protect
  have native (i : Fin 64) (j : Fin (2 ^ a.logT)) :
      Read.protectedResidual (readConfig n) bits i j = 0 := by
    obtain ⟨base, points⟩ := linked j
    obtain ⟨k, empty⟩ := untouched_word a rs j base points
    have zero := (writes k i j).trans (empty i)
    have eq := protect k i j
    rw [zero, mul_zero, add_zero] at eq
    exact eq
  have agree := (Read.configuredOutputs_vanish_initially_iff _ B _ _ _ _).mp outputs
  refine ⟨?_, native, ?_⟩
  · intro k i
    have out := agree k i
    have history : Read.portRamFinal (readConfig n) (readHooks n p) bits d k i =
        Constraints.Run.ramFinal a.widths (fieldTable bits) rs n.pub k i :=
      congrArg (fun z => Tables.ramFinal a.widths (fieldTable bits) n.pub k i + z)
        (Finset.sum_congr rfl fun j _ => writes k i j)
    rw [history] at out
    exact out
  · intro k i j
    have eq := protect k i j
    rw [native i j, zero_add] at eq
    exact (congrArg (Tables.protectedMask a.protectedWords k * ·)
      (writes k i j).symm).trans eq

/-- Transfer the native and memory checks from either census branch to the original
commitment. The placement fixes which store increments contribute to each output word. -/
theorem baseIdentities_of_residuals (inst : Spec.Instance shape) (w : Witness shape)
    (n : Bytecode.NativeConfiguration a) (p : PortPlacement g v)
    (trace : B.Data → BitTable a) (records : B.Data → List Rv64i.StraddleRecord) (d : B.Data)
    (rows : NativeRows inst n) (same : HEq (trace d) (w ⟨0, Nat.two_pow_pos _⟩))
    (recordsEq : records d = inst.decodeStraddle w)
    (dimensions : g = PortGeometry.ofAdmitted inst.admitted)
    (size : v.logCommittedSheets = shape.placement.logSheets)
    (rectangles : p.configured.placement.rects = shape.placement.rects)
    (reads : ∀ j z, v.cells d j z = if cell (shape := shape) w j.val z.val then 1 else 0)
    (decode : ∀ f ∈ occupiedFamilies g, ∃ x, TableDecodes (pointerReads g f) (p.tables d f) x)
    (hot : ChunksOneHot a.widths (fieldTable (trace d)))
    (lanes : ∀ i j, Tables.laneResidual Encoding.theta
      ((machineTables (bundle := B) n trace records).witness (g.occupied .load) d) i j = 0)
    (halt : Bytecode.configuredHaltCheck a n = true)
    (entry : ∀ i : Fin (2 ^ 6), Bytecode.entryResidualAt a (trace d) (Protocol.bits i) = 0)
    (links : ∀ x : Router.Cycles.Input a,
      (Composition.nativeRouter (bundle := B) g n trace records p.tables x false).familyHolds () d)
    (compared : Read.ComparisonsAgree (readConfig n) (readHooks n p) (trace d) d)
    (protect : Read.ConfiguredProtectionVanishesAfter (readConfig n) (readHooks n p) (trace d) d
      (Fin.elim0 : Fin 0 → F128) (Fin.elim0 : Fin 0 → F128))
    (outputs : Read.ConfiguredOutputsVanishAfter (readConfig n) (readHooks n p) (trace d) d
      (Fin.elim0 : Fin 0 → F128)) : BaseIdentities inst w := by
  obtain ⟨one, zero⟩ := StraddlePlacement.native_projection inst w n trace records d _ rows same
    recordsEq (congrArg (fun geo => geo.occupied .load) dimensions) hot lanes
  obtain ⟨slots, decoded⟩ := StraddlePlacement.lift_decode (p.tables d) decode
  have order := StraddlePlacement.placed_list inst w n p records d rows recordsEq dimensions size
    rectangles reads slots decoded
  have writes := StraddlePlacement.writes_eq n p records d slots decoded order
  have selected : BytecodeRowSelected a.widths (fieldTable (trace d)) := by
    intro j
    have h := Constraints.Run.hot_of_embed (trace d) _ (fun _ _ => rfl) hot
    obtain ⟨k, fetch⟩ := bytecodeRowSelected_bytecodeIndex (R := F128) a.widths (trace d) j
      (fun c hc => h j c (by simp [Layout.constraintChunks, hc]))
    exact ⟨⟨_, k⟩, fetch⟩
  have agreement := StraddlePlacement.agreement n p trace records d slots decoded order
    selected links compared
  have linked (j : Fin (2 ^ a.logT)) :
      ∃ base, ∀ r ∈ records d, r.cycle = j.val → r.baseWord = base := by
    refine ⟨(laneParts (trace d) a.widths j).ramIndex.toNat, ?_⟩
    intro r hr time
    obtain ⟨k, hit, valid⟩ := agreement r hr
    cases (show k = j from Fin.ext (hit.symm.trans time))
    exact valid.baseWord
  obtain ⟨out, keep⟩ := memory_of_residuals n p (trace d) (records d) d writes linked protect outputs
  obtain ⟨pc, final⟩ := Bytecode.configured_entries_of_residuals a n (trace d) halt entry
  obtain ⟨time, widths, cfg, pub, _, protectedWords, panic⟩ := rows
  rw [recordsEq] at out keep
  rw [protectedWords] at keep
  rw [cfg, panic] at final
  refine ⟨zero, one, ?_⟩
  let claims := fun (t : ℕ) (u : Layout.ChunkWidths)
      (r : Tables.PublicRows (Tables.logKRam u) (Tables.logKBytecode u))
      (b : Fin (2 ^ t) → Fin 256 → Bool) =>
    let bits := fun j c => (Tables.ofBool (b j c) : F128)
    EntryPc u bits r ∧ Constraints.Run.OutputsAgree u bits (inst.decodeStraddle w) r ∧
      Constraints.Run.ProtectionHolds u bits (inst.decodeStraddle w) r inst.base.protectedWords ∧
      Constraints.Run.FinalRowHalts shape.configuration u r inst.statement.panic
  have transfer (t : ℕ) (u : Layout.ChunkWidths)
      (r : Tables.PublicRows (Tables.logKRam u) (Tables.logKBytecode u))
      (b : Fin (2 ^ t) → Fin 256 → Bool) (ht : t = shape.logT) (hu : u = inst.admitted.widths)
      (hr : HEq r (publicRows inst)) (hb : HEq b (w ⟨0, Nat.two_pow_pos _⟩)) :
      claims t u r b → claims shape.logT inst.admitted.widths (publicRows inst)
        (w ⟨0, Nat.two_pow_pos _⟩) := by
    subst t u
    obtain rfl := eq_of_heq hr
    obtain rfl := eq_of_heq hb
    exact id
  exact transfer _ _ _ _ time widths (pub.trans (cast_heq _ _).symm) same ⟨pc, out, keep, final⟩

end Residuals

section

open Interactive Integer Integer.Records Integer.Bridge Hosted Verifier.Transcript
open private enough_reports leaf_kinds sparse_kinds endpoint_sizes from
  BinaryJoltQed.Piop.Composition.Proofs.EndpointCounts
open private plan_reads from BinaryJoltQed.Piop.Composition.Proofs.RecordWindows

namespace LivePlan

variable {shape : Spec.Shape} {inst : Spec.Instance shape} (live : LivePlan inst)

/-- The configured front uses the capacity computed from the selected level chain. -/
private theorem pinned : live.front.Pinned live.sparse := by
  have capacity := (admitted_sparse inst _ live.admitted_plan).2.2.2.2.1
  exact ⟨congrArg (fun root => (⟨live.sparse.layout, live.sparse.schedule, root⟩ : SparsePlan))
    capacity.symm, rfl⟩

/-- The split supplies weights and values at the decoder indices of the header. -/
private theorem split_shape (split : live.front.stage.Split) :
    live.front.stage.sparseShape split = live.sparse.shape :=
  pinned_shape live.pinned split

/-- No split or sparse draw changes the windows of the joint outer batch. -/
private theorem member_windows (split : live.front.stage.Split)
    (prologue : SparseOutput Unit (live.front.stage.sparseShape split).drawCount) :
    (live.members split prologue).shapes = sparseWindows live.sparse.shape := by
  let stage := live.front.stage
  have represents := (sparseBatch_exists stage.extended (stage.sparseShape split)
    (stage.sparseInput split) (stage.sourcesForSparse (stage.sparseShape split))
    (stage.prologueOutput split prologue).2 (configured_routing stage split).1.valid).choose_spec
  exact (represented_windows _ represents ⟨fun _ _ _ => false, fun _ => false⟩).trans
    (congrArg sparseWindows (live.split_shape split))

end LivePlan

/-- Every split and outer report gives the native and advice counts computed
from the header. No assumption about the reported values is needed. -/
private theorem LivePlan.endpoint_counts {shape : Spec.Shape} {inst : Spec.Instance shape}
    (live : LivePlan inst) (split : live.front.stage.Split)
    (prologue : SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    {nativeShape : NativeShape}
    (result : HostOutput nativeShape (live.members split prologue).shapes) :
    let stage := live.front.stage
    let endpoints := stage.endpoints (nativeShape := nativeShape) split (stage.sparseShape split)
      (stage.prologueOutput split prologue).2 (live.members split prologue) result
    let windows := recordWindows shape live.integer live.sparse
    endpoints.native.length = windows.endpoints ∧ endpoints.advice.length = windows.advice := by
  intro stage endpoints windows
  let reports := List.ofFn fun index => List.ofFn (result.2.2.2.1 index)
  have enough : (sparseBlocks (stage.sparseShape split)).length ≤ reports.length := by
    unfold reports
    rw [List.length_ofFn, live.member_windows, live.split_shape]
    exact enough_reports _
  obtain ⟨leaves, front, listed⟩ := leaf_kinds stage (stage.originalWeight split) split.values.1
  have members := sparse_kinds result.1 (stage.sparseShape split)
    (stage.prologueOutput split prologue).2 reports enough
  have same := congrArg₂ List.append listed
    (members.trans (congrArg sparseKinds (live.split_shape split)))
  unfold endpoints IntegerStage.endpoints
  rw [front]
  exact endpoint_sizes _ _ _ same

variable {shape : Spec.Shape} {inst : Spec.Instance shape} {bundle : OracleBundle}

namespace LivePlan

variable (live : LivePlan inst)

/-- Rounding the reservation up to a power of two preserves its record exponent.
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::ranks` -/
private theorem height_eq :
    Nat.clog 2 live.front.packing.placement.ranks = Nat.clog 2 live.integer.ranks := by
  let placed := live.front.packing.placement
  have total := census_sum placed (capacities := shape.placement.integerCapacity) rfl
  obtain ⟨interleave, chunks, padded, _, selected⟩ :=
    selected_parameters (Spec.shapeLayout inst).1
      (Spec.capacityReserved inst (recovered_reserved inst _ live.admitted_plan))
  have integer := Option.some.inj (live.placed.symm.trans selected)
  change Nat.clog 2 placed.ranks = _
  rw [Records.RecordPlacement.ranks, total, integer]
  simp only [reservedLayout, Spec.adviceLayout]
  split_ifs <;> simp only [Nat.clog_pow 2 _ (by decide)]

/-- Registration updates the values of the claims. The prepared read order,
coverage size, pointer widths and advice count fit every such update.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
private theorem record_windows {read : bundle.Data → Witness shape} {view : BridgeView bundle}
    (matched : live.Matches read view) (split : live.front.stage.Split)
    (prologue : SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    (result : HostOutput (outerShape view.logT) (live.members split prologue).shapes) :
    let stage := live.front.stage
    let endpoints := stage.endpoints (nativeShape := outerShape view.logT) split
      (stage.sparseShape split) (stage.prologueOutput split prologue).2
      (live.members split prologue) result
    ∀ plan : CyclePlan view, List.ofFn plan.source = endpoints.sources →
      ∀ order : EndpointOrder plan endpoints,
        registeredWindows order.registeredView plan.reads endpoints =
          recordWindows shape live.integer live.sparse := by
  intro stage endpoints plan same order
  have represents := (sparseBatch_exists stage.extended (stage.sparseShape split)
    (stage.sparseInput split) (stage.sourcesForSparse (stage.sparseShape split))
    (stage.prologueOutput split prologue).2 (configured_routing stage split).1.valid).choose_spec
  have sources : endpoints.sources.map CycleSource.sourceId =
      preparedComposition live.sparse.layout.capacities :=
    stage.prepared_sources ⟨fun _ _ _ => false, fun _ => false⟩ split _ _ _ _
      (outerShape view.logT) result rfl represents
  have reads := plan_reads plan
  rw [same, sources] at reads
  have count := congrArg List.length (same ▸ sources :
    (List.ofFn plan.source).map CycleSource.sourceId = preparedComposition live.sparse.layout.capacities)
  rw [List.length_map, List.length_ofFn] at count
  have height := view.registration.placement.height
  rw [matched.commitment.ranks, live.height_eq] at height
  obtain ⟨native, advice⟩ := live.endpoint_counts split prologue
    (nativeShape := outerShape view.logT) result
  unfold registeredWindows recordWindows
  rw [RecordWindows.mk.injEq]
  exact ⟨height, count, congrArg List.length reads, native, advice, matched.digits⟩

end LivePlan

end

section

open Interactive Interaction PFunctor FreeM Integer Integer.Records Ledger
open private acceptedPlan from BinaryJoltQed.Piop.Integer.Records.Proofs.Selected.Packing
open private sparseDraws_zero ideal_nontrivial round_ids modular_ids exponent_ledger exponent_spells
  from BinaryJoltQed.Piop.Composition.Proofs.Position.Front

namespace LivePlan

variable {shape : Spec.Shape} {inst : Spec.Instance shape} (live : LivePlan inst)

/-- The selected sparse layout and level chain are exactly those of the header.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::bind_bigint_counts` -/
private theorem layout_plan :
    live.sparse.UsesPlan live.plan inst.header.integerCapacity inst.header.integerCount := by
  have valid := inst.admitted.bitzPlanValid
  rw [(Spec.acceptedFields inst).1, acceptedPlan inst, live.selected] at valid
  obtain ⟨sparse, recovered, _, _, _, uses⟩ :=
    selected_sparse valid inst.header.integerCount (Spec.headerLive _ (Spec.headerEntries inst))
  obtain rfl := Option.some.inj (live.recovered.symm.trans recovered)
  exact uses

/-- The ledger and sparse script scan the same blocks in the same order.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::bind_bigint_counts` -/
private theorem layout_eq :
    live.sparse.layout = live.plan.boundLayout inst.header.integerCapacity inst.header.integerCount :=
  live.layout_plan.1

/-- The second level fixes the payload size, with another bit for any later tables. -/
private theorem auxiliary_variables :
    auxiliaryVariables live.plan = live.sparse.shape.auxiliary.map AuxiliaryGeometry.variableCount := by
  unfold auxiliaryVariables
  rw [live.layout_plan.2.2.2.2]
  simp only [SparsePlan.shape, SparsePlan.variableCount, SparsePlan.capacity,
    ExponentSchedule.levelCount]
  cases live.sparse.schedule.nonterminalCount with
  | zero => rfl
  | succ n =>
    cases n <;> simp only [List.range_succ_eq_map, List.map_cons, List.map_nil,
      List.range_zero, List.isEmpty_cons, List.isEmpty_nil, Bool.false_eq_true, Nat.succ_ne_zero,
      show Nat.succ 0 = 1 from rfl,
      Nat.succ.injEq, ↓reduceIte, Option.map_some, Option.getD_some, Option.some.injEq] <;>
      omega

end LivePlan

namespace LivePlan

variable {shape : Spec.Shape} {inst : Spec.Instance shape} (live : LivePlan inst)

/-- At least one equation slot is allocated, so both joint vector formulas agree. -/
private theorem joint_count :
    live.sparse.layout.logSlots + live.sparse.layout.equationCount - 1 =
      live.front.stage.plan.system.jointDrawCount := by
  change _ = live.sparse.layout.logSlots + (live.sparse.layout.equationCount - 1)
  have pos := live.sparse.layout.equationCount_pos
  omega

/-- The arithmetic identifiers before the exponent argument for a fixed modulus.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::equation_slots` -/
private theorem fixed_ids (prime : live.plan.prime = .fixed) :
    Spells (PhaseMap.fixed live.front.stage.plan.system live.plan.rank)
      ((arithmeticPhases inst.header.integerCapacity live.plan).map Phase.id) := by
  have initial : Spells (spec := primeProtocolSpec (fixedSource live.plan.rank))
      (fun _ => none) [] := .done _
  have modular := initial.append (modular_ids live.front.stage.plan.system false)
  have equations := (congrArg MLayout.equationCount live.layout_eq).trans
    (live.plan.bound_equationCount _ _)
  simp only [arithmeticPhases, prime, ← equations, List.map_append, round_ids,
    List.length_replicate, List.append_assoc, live.layout_plan.2.2.1, live.layout_plan.2.2.2.1,
    live.joint_count, List.nil_append]
  by_cases empty : live.front.stage.plan.system.jointDrawCount = 0 <;>
    simp only [empty, ↓reduceIte] at modular ⊢ <;> exact modular

/-- The ideal prime draw precedes the joint modular draw and all record rounds.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::equation_slots` -/
private theorem sampled_ids {choice : Fin 5} (prime : live.plan.prime = .sampled choice) :
    Spells (PhaseMap.sampled live.front.stage.plan.system (idealInterval live.plan.rank choice))
      ((arithmeticPhases inst.header.integerCapacity live.plan).map Phase.id) := by
  have := ideal_nontrivial live.plan.rank choice
  have initial : Spells (spec := idealPrimeProtocolSpec (idealInterval live.plan.rank choice))
      (fun _ => some ⟨.bitzArithmetic, 0, .draw 0⟩) [⟨.bitzArithmetic, 0, .draw 0⟩] :=
    .challenge rfl (.done _)
  have modular := initial.append (modular_ids live.front.stage.plan.system true)
  have equations := (congrArg MLayout.equationCount live.layout_eq).trans
    (live.plan.bound_equationCount _ _)
  simp only [arithmeticPhases, prime, ← equations, List.map_append, round_ids,
    List.length_replicate, List.append_assoc, live.layout_plan.2.2.1, live.layout_plan.2.2.2.1,
    live.joint_count]
  by_cases empty : live.front.stage.plan.system.jointDrawCount = 0 <;>
    simp only [empty, ↓reduceIte] at modular ⊢ <;> exact modular

/-- The selected level chain fixes the exponent phase labels for every split.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::PhaseTable::append_exponent_rows` -/
private theorem exponent :
    Spells (PhaseMap.exponent live.front.stage.levels live.front.stage.sources)
      ((exponentPhases live.plan).map Phase.id) := by
  rw [exponent_ledger _ _ _ _ live.recovered]
  exact exponent_spells _ _

/-- A single level with a fixed modulus starts directly at the modular argument. -/
private theorem spells_single_fixed (prime : live.plan.prime = .fixed) :
    Spells (PhaseMap.single live.front.stage (PhaseMap.fixed live.front.stage.plan.system
      live.plan.rank))
      ((arithmeticPhases inst.header.integerCapacity live.plan ++ exponentPhases live.plan).map
        Phase.id) := by
  rw [List.map_append]
  exact (live.fixed_ids prime).append live.exponent

/-- A single level with a sampled modulus starts with the ideal prime draw. -/
private theorem spells_single_sampled {choice : Fin 5} (prime : live.plan.prime = .sampled choice) :
    Spells (PhaseMap.single live.front.stage (PhaseMap.sampled live.front.stage.plan.system
      (idealInterval live.plan.rank choice)))
      ((arithmeticPhases inst.header.integerCapacity live.plan ++ exponentPhases live.plan).map
        Phase.id) := by
  rw [List.map_append]
  exact (live.sampled_ids prime).append live.exponent

/-- The auxiliary commitment leaves the exponent labels unchanged. -/
private theorem payload :
    Spells (spec := configuredPayloadProtocolSpec live.front.stage.levels live.front.stage.sources)
      (PhaseMap.append
        (auxiliaryProtocolSpec live.front.stage.levels.Payload live.front.stage.levels.payloadInterface)
        (logicalArgumentProtocolSpec live.front.stage.levels live.front.stage.sources)
        (fun _ => none) (PhaseMap.exponent live.front.stage.levels live.front.stage.sources))
      ((exponentPhases live.plan).map Phase.id) := by
  have initial : Spells (spec := auxiliaryProtocolSpec live.front.stage.levels.Payload
      live.front.stage.levels.payloadInterface) (fun _ => none) [] := .oracle (.done _)
  exact initial.append live.exponent

/-- A multilevel plan with a fixed modulus places the payload after the modular rounds. -/
private theorem spells_multiple_fixed (prime : live.plan.prime = .fixed) :
    Spells (PhaseMap.multiple live.front.stage (PhaseMap.fixed live.front.stage.plan.system
      live.plan.rank))
      ((arithmeticPhases inst.header.integerCapacity live.plan ++ exponentPhases live.plan).map
        Phase.id) := by
  rw [List.map_append]
  exact (live.fixed_ids prime).append live.payload

/-- A multilevel plan with a sampled modulus preserves the draw at index zero. -/
private theorem spells_multiple_sampled {choice : Fin 5} (prime : live.plan.prime = .sampled choice) :
    Spells (PhaseMap.multiple live.front.stage (PhaseMap.sampled live.front.stage.plan.system
      (idealInterval live.plan.rank choice)))
      ((arithmeticPhases inst.header.integerCapacity live.plan ++ exponentPhases live.plan).map
        Phase.id) := by
  rw [List.map_append]
  exact (live.sampled_ids prime).append live.payload

/-- Exactly a nonempty sparse draw contributes a prologue phase.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparseGeometry::prologue_draws` -/
private theorem spells_sparse (split : live.front.stage.Split) :
    Spells (spec := sparseDrawProtocolSpec (live.front.stage.sparseShape split).drawCount)
      (fun _ => some (bridgeId .sparsePrologue))
      ((sparseProloguePhases (ScheduleInputs.ofShape shape)).map Phase.id) := by
  have absent : (ScheduleInputs.ofShape shape).sparsePrologueLoss = 0 ↔
      live.sparse.shape.drawCount = 0 := by
    have layout : live.sparse.layout =
        live.plan.boundLayout (shape.header 0).integerCapacity (shape.header 0).integerCount :=
      live.layout_eq
    simp only [ScheduleInputs.ofShape, live.selected, Option.map_some, Option.getD_some,
      Option.bind_some, live.auxiliary_variables, ← layout]
    exact (sparseDraws_zero live.sparse (admitted_sparse inst _ live.admitted_plan)).symm
  rw [live.split_shape]
  unfold sparseProloguePhases
  simp only [absent]
  cases live.sparse.shape.drawCount with
  | zero => exact .done _
  | succ n => exact .challenge rfl (.done _)

end LivePlan

end

section

open Interactive Hosted Integer.Records Reduce.Ports Protocol Ledger
open private sparse_lengths memory_ids outer_ids router_ids from
  BinaryJoltQed.Piop.Composition.Proofs.Position.Ledger

variable {shape : Spec.Shape} {inst : Spec.Instance shape}

/-- The selected arithmetic front precedes the joint outer argument. -/
private noncomputable def LivePlan.ids (live : LivePlan inst) : List PhaseId :=
  let w := headerWindows shape ⟨inst⟩
  (arithmeticPhases inst.header.integerCapacity live.plan ++ exponentPhases live.plan).map Phase.id ++
    ((sparseProloguePhases (ScheduleInputs.ofShape shape)).map Phase.id ++
    (hostedIds .spartanOuter 2 (hostRounds (outerShape w.cycles) (sparseWindows live.sparse.shape)) ++
    w.registeredIds (recordWindows shape live.integer live.sparse)))

/-- The front and both hosted windows agree with the live plan of the admitted header.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::m_blocks` -/
private theorem LivePlan.ledger_ids (live : LivePlan inst)
    (layout : live.sparse.layout = live.plan.boundLayout inst.header.integerCapacity inst.header.integerCount)
    (aux : auxiliaryVariables live.plan =
      live.sparse.shape.auxiliary.map AuxiliaryGeometry.variableCount) :
    (ledger shape (ScheduleInputs.ofShape shape)).map Phase.id = live.ids := by
  let schedule := ScheduleInputs.ofShape shape
  let records := recordWindows shape live.integer live.sparse
  let bridge := bridgePlan shape.logT live.integer live.sparse.layout.classBlocks
  have blocks : live.sparse.shape.blocks =
      (live.plan.boundLayout (shape.header 0).integerCapacity (shape.header 0).integerCount).classBlocks :=
    congrArg MLayout.classBlocks layout
  have placed : schedule.bridge = some bridge := by
    simp only [schedule, ScheduleInputs.ofShape, live.placed, live.selected, Option.map_some,
      Option.getD_some, ← blocks]
    rfl
  have outer : (schedule.hosted .spartanOuter).map List.length =
      (sparseWindows live.sparse.shape).map MemberShape.windowLength := by
    simp only [schedule, ScheduleInputs.ofShape, live.selected, Option.map_some,
      Option.getD_some, Option.bind_some, ← blocks, aux]
    exact sparse_lengths _
  have covered : (schedule.bridge.toList.flatMap coveragePhases).map Phase.id =
      coverageIds records.logRecords := by
    rw [placed]
    change (coveragePhases bridge ++ []).map Phase.id = coverageIds bridge.logRecords
    rw [List.append_nil, coveragePhases, coverageIds]
    split <;> rfl
  have pointer : (schedule.bridge.toList.flatMap pointerCertificatePhases).map Phase.id =
      [bridgeId .pointerCertificate] := by rw [placed]; rfl
  have windows : (schedule.bridge.toList.map BridgePlan.degrees).map List.length =
      [records.member].map MemberShape.windowLength := by
    rw [placed]
    simp only [Option.toList_some, List.map_cons, List.map_nil, BridgePlan.degrees,
      List.length_replicate]
    rfl
  have memory := memory_ids inst [records.member] (records.mirrors + 1 + records.advice)
    windows (by intro; omega)
  dsimp only [schedule] at covered pointer
  unfold ledger LivePlan.ids NativeWindows.registeredIds
  simp only [List.map_append, List.append_assoc, live.selected, Option.map_some, Option.getD_some,
    outer_ids shape _ outer, covered, pointer, memory]
  rw [← List.append_assoc ((routerSlotsPhases _).map Phase.id) _ _, router_ids inst]
  rfl

end

section

open private memory_names MemoryClaims.reduction_names from
  BinaryJoltQed.Piop.Composition.Proofs.Position.Windows
open Interactive Interaction Hosted Integer.Bridge Router Reduce.Ports Reduce.Cycles
open Verifier.Transcript Protocol Ledger

variable {shape : Spec.Shape} {inst : Spec.Instance shape}
  {admitted : Verifier.Admitted} {bundle : OracleBundle}
  {view : TableView admitted bundle} {geometry : PortGeometry}
  {placement : PortPlacement geometry view} {native : Memory.Bytecode.NativeConfiguration admitted}

/-- Changing the port tables leaves the bytecode challenge count unchanged. -/
private theorem empty_bytecode_names (scope : shape.configuration.InScope = true)
    (native : Memory.Bytecode.NativeConfiguration admitted) (rows : NativeRows inst native)
    (trace : bundle.Data → BitTable admitted) (placement : PortPlacement geometry view)
    (occupied : (schedule placement).occupied = true → native.configuration.zicclsm = true)
    (access : Openings.ColumnAccess view) (claims : MemoryClaims native placement) :
    let w := tableWindows native view geometry
    (emptyBytecode scope native rows trace placement occupied (.original access) claims).Names
      (hostedIds .memoryBytecode (2 + (!(occupiedFamilies w.ports).isEmpty).toNat)
        (w.byteRounds []) ++ w.finalIds (0 + w.portCount)) := by
  intro w
  unfold emptyBytecode
  extract_lets host input
  have same : host.batch.protocolSpec = (w.bytecode []).spec := by
    unfold NativeWindows.bytecode
    dsimp only [w, tableWindows, Moves.batch]
    rw [← port_windows_eq placement]
    rfl
  have count := w.count_bytecode []
  rw [← same] at count
  refine .step (count.hosted .memoryBytecode) fun output => ?_
  extract_lets tensors
  refine MemoryClaims.reduction_names claims _ none [] tensors (.original access) ?_
  exact port_count placement claims.ports output.2.2.1.2 0
    (shape := host.batch.shape) (shapes := host.batch.shapes) output.2.2.2

/-- The empty front, coverage and record preparation introduce no challenge. -/
private theorem empty_names (inst : Spec.Instance shape) (scope : shape.configuration.InScope = true)
    (ram : 0 < Tables.logKRam (headerWidths shape)) :
    (emptyBatches inst scope).Names (headerWindows shape ⟨inst⟩).emptyIds := by
  have same := table_windows_eq (native_rows inst) (traceView shape (nativeContext inst))
    rfl rfl rfl ⟨inst⟩
  rw [← header_widths inst] at ram
  let w := tableWindows (nativeConfiguration inst) (traceView shape (nativeContext inst))
    (PortGeometry.ofAdmitted inst.admitted)
  unfold headerWindows
  rw [← same]
  unfold emptyBatches NativeWindows.emptyIds NativeWindows.routerIds
  rw [List.append_assoc]
  extract_lets
  refine .step (xs := []) (.done _) fun _ =>
    .step ((w.count_outer []).hosted .spartanOuter) fun result =>
    .step (xs := []) (.done _) fun _ => .step (count_slots.hosted .routerSlots) fun slots => ?_
  extract_lets
  refine .step (w.count_cyclesOnly.hosted _) fun output => ?_
  extract_lets
  refine .step (xs := []) (.done _) fun _ => memory_names _ _ _ [] 0 ram ?_
  exact fun claims => empty_bytecode_names scope _ (native_rows inst) _ _ (families_enabled inst) _ claims

/-- The gather and the shared record draw occur exactly once, on opposite sides of routing. -/
private theorem LivePlan.registered_names (live : LivePlan inst) (view : BridgeView bundle)
    (placement : PortPlacement (portGeometry inst view.straddleLoad view.straddleStore)
      (committedTable view))
    (certificate : PointerCertificateView view) (reads : List BridgeRead) (endpoints : Integer.MEndpoints)
    (input : Slots.Input ⟨view.logT⟩) (opening : LastOpening (committedTable view))
    (ram : 0 < Tables.logKRam view.admitted.widths) :
    let w := tableWindows view.bytecode (committedTable view)
      (portGeometry inst view.straddleLoad view.straddleStore)
    (live.registered view placement certificate reads endpoints input opening).Names
      (w.registeredIds (registeredWindows view reads endpoints)) := by
  intro w
  let records := registeredWindows view reads endpoints
  unfold registered NativeWindows.registeredIds NativeWindows.routerIds
  rw [List.append_assoc]
  extract_lets geometry tables routing
  refine .step (coverage_spells _ _) fun coverage =>
    .step ((count_prefixed (gatherShapes view.sourceCount)).hosted _) fun record => ?_
  extract_lets host
  refine .step ((w.count_cyclesWithGather records).hosted _) fun result => ?_
  extract_lets router
  have preparation : Count (sharedRecordProtocolSpec view certificate reads.length) 1 := by
    rw [preparation_eq view certificate reads endpoints]
    exact records.count_preparation
  refine .step (preparation.single (bridgeId .pointerCertificate)) fun prepared =>
    memory_names _ _ _ [records.member] (records.mirrors + 1 + records.advice) ram ?_
  intro claims
  extract_lets bytecode projected
  have same : bytecode.batch.protocolSpec = (w.bytecode [records.member]).spec := by
    dsimp only [NativeWindows.bytecode, Moves.batch, w, tableWindows, records]
    rw [← port_windows_eq placement, ← record_window view certificate reads endpoints]
    rfl
  have count := w.count_bytecode [records.member]
  rw [← same] at count
  refine .step (count.hosted .memoryBytecode) fun output => ?_
  extract_lets tensors integer
  have size : integer.length = records.mirrors + 1 + records.advice := by
    simp only [integer, List.length_append, List.length_ofFn, List.length_map]
    change certificate.mirrorCount + 1 + endpoints.advice.length = _
    rw [mirror_count view certificate reads endpoints]
    rfl
  rw [← size]
  refine MemoryClaims.reduction_names claims _ projected.2 integer tensors opening ?_
  exact port_count placement claims.ports output.2.2.1.2 1
    (shape := bytecode.batch.shape) (shapes := bytecode.batch.shapes) output.2.2.2

end

section

open Interactive Interaction Integer Integer.Bridge Integer.Records Hosted Ledger Protocol

variable {shape : Spec.Shape} {inst : Spec.Instance shape} {bundle : OracleBundle}

namespace LivePlan

variable (live : LivePlan inst)

/-- Registration uses the public windows for every outer report and either opening. -/
private theorem outer_names {read : bundle.Data → Witness shape} (view : BridgeView bundle)
    (matched : live.Matches read view) (certificate : PointerCertificateView view)
    (extend : bundle.Data → live.front.stage.extended.Data) (split : live.front.stage.Split)
    (prologue : SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    (opening : ∀ view : BridgeView bundle,
      HostOutput (outerShape view.logT) (live.members split prologue).shapes →
        LastOpening (committedTable view)) :
    let w := headerWindows shape ⟨inst⟩
    (live.outerWithBridge view matched certificate extend split prologue opening).Names
      (hostedIds .spartanOuter 2 (hostRounds (outerShape w.cycles) (sparseWindows live.sparse.shape)) ++
        w.registeredIds (recordWindows shape live.integer live.sparse)) := by
  intro w
  let native := tableWindows view.bytecode (committedTable view)
    (portGeometry inst view.straddleLoad view.straddleStore)
  have same : native = w := table_windows_eq matched.native (committedTable view) rfl matched.sheets
    (live.geometry_eq matched) ⟨inst⟩
  have ram : 0 < Tables.logKRam native.widths := by
    rw [same]
    exact header_ram_pos inst
  rw [← same, ← live.member_windows split prologue]
  unfold outerWithBridge
  extract_lets placement batch tables stage
  refine .step ((native.count_outer batch.shapes).hosted .spartanOuter) fun result => ?_
  extract_lets claims orderExists order endpoints
  have records := live.record_windows matched split prologue result orderExists.choose
    orderExists.choose_spec.1 order
  rw [← records]
  exact live.registered_names order.registeredView placement _
    orderExists.choose.reads endpoints _ (opening view result) ram

/-- The original sheets determine the bridge in both commitment branches. -/
private theorem after_prologue_names (read : bundle.Data → Witness shape)
    (extend : bundle.Data → live.front.stage.extended.Data) (split : live.front.stage.Split)
    (prologue : SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    (opening : ∀ view : BridgeView bundle,
      HostOutput (outerShape view.logT) (live.members split prologue).shapes →
        LastOpening (committedTable view)) :
    let w := headerWindows shape ⟨inst⟩
    (live.afterPrologue read extend split prologue opening).Names
      (hostedIds .spartanOuter 2 (hostRounds (outerShape w.cycles) (sparseWindows live.sparse.shape)) ++
        w.registeredIds (recordWindows shape live.integer live.sparse)) :=
  live.outer_names (live.bridge read) (live.bridge_matches read)
    ⟨_, rfl, live.certificate_placed read⟩ extend split prologue opening

/-- All four choices of prime and commitment order lead to the same public suffix. -/
private theorem batches_names : live.batches.Names live.ids := by
  unfold batches arithmetic ids
  dsimp only
  split
  · cases prime : live.plan.prime with
    | fixed =>
      exact .step (live.spells_single_fixed prime) fun result =>
        .step (live.spells_sparse result.2) fun prologue => live.after_prologue_names _ _ _ _ _
    | sampled choice =>
      exact .step (live.spells_single_sampled prime) fun result =>
        .step (live.spells_sparse result.2) fun prologue => live.after_prologue_names _ _ _ _ _
  · cases prime : live.plan.prime with
    | fixed =>
      exact .step (live.spells_multiple_fixed prime) fun result =>
        .step (live.spells_sparse result.2) fun prologue => live.after_prologue_names _ _ _ _ _
    | sampled choice =>
      exact .step (live.spells_multiple_sampled prime) fun result =>
        .step (live.spells_sparse result.2) fun prologue => live.after_prologue_names _ _ _ _ _

end LivePlan

/-- Each instance gives the same list, namely the identifiers of the header ledger.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic` -/
private theorem afterCommit_names (inst : Spec.Instance shape) (scope : shape.configuration.InScope = true) :
    (afterCommit inst scope).Names ((ledger shape (ScheduleInputs.ofShape shape)).map Phase.id) := by
  unfold afterCommit
  split
  · rename_i absent
    rw [empty_ledger_ids inst absent]
    exact empty_names inst scope (header_ram_pos inst)
  · rename_i plan selected
    let recovered := plan_recovered inst plan selected
    let integer := shape.placement.integer.get (Option.isSome_iff_exists.mpr recovered.1)
    let sparse := (arithmeticPlan inst.header.integerCapacity inst.header.integerCount plan).get
      (Option.isSome_iff_exists.mpr recovered.2)
    let live : LivePlan inst :=
      ⟨scope, plan, integer, sparse, selected, (Option.some_get _).symm, (Option.some_get _).symm⟩
    rw [live.ledger_ids live.layout_eq live.auxiliary_variables]
    exact live.batches_names

end

open Interactive Interaction Ledger

/-- Restricting the labels past the commitment recovers the labels of every instance. -/
private theorem labelled_tail (shape : Spec.Shape) (scope : shape.configuration.InScope = true)
    (possible : Nonempty (Spec.Instance shape)) :
    ∃ labels : PhaseMap (remainingSpec shape scope),
      Spells labels ((ledger shape (ScheduleInputs.ofShape shape)).map Phase.id) ∧
      ∀ inst : Spec.Instance shape, (afterCommit inst scope).Labels
        (afterCommit_follows inst scope) labels := by
  let data : (original shape).Data := fun _ _ _ => false
  have labelled := fun inst : Spec.Instance shape =>
    (afterCommit_names inst scope).labels data (afterCommit_follows inst scope)
  obtain ⟨inst⟩ := possible
  obtain ⟨labels, _, spells⟩ := labelled inst
  refine ⟨labels, spells, fun other => ?_⟩
  obtain ⟨names, agrees, same⟩ := labelled other
  exact (same.unique spells) ▸ agrees

/-- The unique preimage of each position gives the required equivalence on a path. -/
private theorem ordered_positions {shape : Spec.Shape} {scope : shape.configuration.InScope = true}
    {phases : PhaseMap (binaryJoltSpec shape scope)}
    (h : Spells phases ((ledger shape (ScheduleInputs.ofShape shape)).map Phase.id))
    (path : PFunctor.FreeM.Path (binaryJoltSpec shape scope)) :
    ∃ position : ChargedOn shape scope path ≃ Fin (ledger shape (ScheduleInputs.ofShape shape)).length,
      ∀ node, (position node).val = phasePosition (binaryJoltUniform shape scope).uniform node.val ∧
        phases node.val = some ((ledger shape (ScheduleInputs.ofShape shape)).get (position node)).id := by
  let entries := ledger shape (ScheduleInputs.ofShape shape)
  have bound (node : ChargedOn shape scope path) : before node.val < entries.length := by
    by_contra! outside
    have missing := (h.lookup node.val).2 node.property.2
    rw [List.getElem?_eq_none (by rw [List.length_map]; exact outside)] at missing
    exact node.property.2 ((h.lookup node.val).1.mp missing)
  let index (node : ChargedOn shape scope path) : Fin entries.length :=
    ⟨before node.val, bound node⟩
  have bijective : Function.Bijective index := by
    constructor
    · intro a b equal
      obtain ⟨_, _, unique⟩ := h.ordered path (before a.val) (by
        rw [List.length_map]; exact bound a)
      have same : before b.val = before a.val := congrArg Fin.val equal.symm
      exact Subtype.ext ((unique _ ⟨a.property.1, a.property.2, rfl⟩).trans
        (unique _ ⟨b.property.1, b.property.2, same⟩).symm)
    · intro i
      obtain ⟨c, ⟨mem, charged, atIndex⟩, _⟩ := h.ordered path i.val (by
        rw [List.length_map]; exact i.isLt)
      exact ⟨⟨c, mem, charged⟩, Fin.ext atIndex⟩
  refine ⟨Equiv.ofBijective index bijective, fun node =>
    ⟨before_eq (binaryJoltUniform shape scope).uniform node.val, ?_⟩⟩
  rw [(h.lookup node.val).2 node.property.2, List.getElem?_map,
    List.getElem?_eq_getElem (bound node)]
  rfl

-- CHECK: crates/binary-jolt-verifier/src/grinding/coverage.rs::PhaseTable::for_checked
/-- The charged challenges of every configured path match the ledger rows in order. -/
theorem base_ledger : FamilyLedger .base := by
  intro shape scope
  by_cases possible : Nonempty (Spec.Instance shape)
  · obtain ⟨labels, tail, batches⟩ := labelled_tail shape scope possible
    let phases : PhaseMap (binaryJoltSpec shape scope) := fun
      | ⟨.inl _, impossible⟩ => nomatch impossible
      | ⟨.inr ⟨⟨⟩, node⟩, challenge⟩ => labels ⟨node, challenge⟩
    have full : Spells phases ((ledger shape (ScheduleInputs.ofShape shape)).map Phase.id) :=
      .oracle tail
    exact ⟨phases, batches, fun node => (full.lookup node).1,
      fun node _ => ⟨possible, full.reachable node⟩, fun _ => ordered_positions full⟩
  · have empty : remainingSpec shape scope = OracleProtocolSpec.done := by
      unfold remainingSpec headerMoves
      rw [dite_eq_right possible]
      rfl
    have noNode (node : ChallengeNode oracleRoles (binaryJoltSpec shape scope)) : False := by
      unfold binaryJoltSpec at node
      rw [empty] at node
      rcases node with ⟨_ | ⟨⟨⟩, child⟩, challenge⟩
      · exact nomatch challenge
      · exact child.elim
    exact ⟨fun _ => none, fun inst => (possible ⟨inst⟩).elim,
      fun node => (noNode node).elim, fun node => (noNode node).elim,
      fun inhabited => (possible inhabited).elim⟩

end BinaryJoltQed.Piop.Composition.Configured
