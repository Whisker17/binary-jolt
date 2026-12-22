import BinaryJoltQed.Piop.Composition.Proofs.Reduction.OuterRegistration
import BinaryJoltQed.Piop.Composition.Proofs.Windows

/-!
# A common schedule after crossing registration without M

The placement fixes the two slot and cycle branches, including the type of
the opening message. The epoch-1 RAM plan uses virtual reads. Its writers,
the joint bytecode members and the final column and tensor counts depend on
reservations, including idle ones. Sheet growth determines whether the
family terminal is deferred to column rounds.

The builder is the witness of `outer_registration`. Every output of each
batch must fit the next window, even on a transcript with a failed check.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript
open Integer.Bridge Hosted Router.Cycles
open Reduce.Cycles (TableView)
open Reduce.Ports.Epoch1 (crossingClaimCount portProtocolSpec)
open Spec.Epoch1 (PlacedHeader)

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {view : TableView admitted oracles.bundle} {placed : Placement view}

private def pending (fs : Join.Families) : Bool :=
  fs.load.isSome || fs.store.isSome

private def slotMoves (fs : Join.Families) : Moves :=
  if pending fs then Moves.batch (Router.Slots.Virtual.batchProtocolSpec fs.exitShape)
  else Moves.batch Router.Slots.Virtual.nilProtocolSpec

/-- With any crossings the scalar provider joins once and reports one value
per occupied family. A store alone also uses this branch. -/
private theorem crossing_sizes {bundle : OracleBundle} (logT : ℕ)
    (lo st : Option (Join.CrossingGather bundle))
    (hl : ∀ c ∈ lo, c.family = .load) (hs : ∀ c ∈ st, c.family = .store) :
    let fs := Join.Families.crossingOnly lo st
    let reg := Join.Registered.crossingOnly (logT := logT) lo st hl hs
    Router.Slots.Virtual.configuredProtocolSpec fs.exitShape reg.gathers = (slotMoves fs).spec ∧
      reg.joins = pending fs ∧ reg.outputCount = fs.crossingCount := by
  cases lo <;> cases st <;> exact ⟨rfl, rfl, rfl⟩

/-- The fifth native router is followed by the optional joint claim and then
the key members. The joint output vector is inside the opening message.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` -/
private def coreMoves (logT : ℕ) (fs : Join.Families) (joined : Bool) (outputs : ℕ) : Moves :=
  let load := fs.load.isSome
  let store := fs.store.isSome
  let native := NativeCells fs.advice load store fs.exit
  let ports := PortLinkCells (portFlagsOf fs.phase) (flavoursOf fs) (portClassesOf fs.phase)
    (incOwnedOf load fs.phase)
  let batch := fun (count : ℕ) (cells : Type) =>
    (Moves.batch (Router.Cycles.configuredProtocolSpec logT fs.phase
      (count + (straddleFamilies load store).length)
      (cells × StraddleOpening load store))).followedBy .done
  if joined then batch 6 (native × ports × (Fin outputs → F128))
  else batch 5 (native × ports)

private def postMoves (fs : Join.Families) : Moves :=
  let weights : Moves :=
    ⟨drawSpec fs.crossingCount, (drawUniformChallenges fs.crossingCount).uniform⟩
  weights.followedBy (Moves.done.followedBy (Moves.done.followedBy .done))

private def cycleMoves (logT : ℕ) (fs : Join.Families) : Moves :=
  (coreMoves logT fs (pending fs) fs.crossingCount).followedBy
    ((postMoves fs).followedBy .done)

private theorem core_spec (p : Native oracles placed) :
    p.host.runSpec (keyBatch p.host p.source.links).toBatch =
      (coreMoves admitted.logT p.host.families p.host.registered.joins
        p.host.registered.outputCount).spec := by
  unfold keyBatch
  cases p.host.registered.joins <;> rfl

private theorem router_specs (p : Native oracles placed) :
    Router.Slots.Virtual.configuredProtocolSpec p.host.exit p.host.registered.gathers =
        (slotMoves (families placed.frame)).spec ∧
      p.source.checkedSpec = (cycleMoves admitted.logT (families placed.frame)).spec := by
  have sizes :
      Router.Slots.Virtual.configuredProtocolSpec p.host.exit p.host.registered.gathers =
          (slotMoves p.host.families).spec ∧
        p.host.registered.joins = pending p.host.families ∧
        p.host.registered.outputCount = p.host.families.crossingCount :=
    crossing_sizes admitted.logT p.load p.store p.loadKind p.storeKind
  have index : p.host.families = families placed.frame := p.families
  have post : p.host.afterBatchSpec = (postMoves p.host.families).spec := rfl
  rw [← index]
  refine ⟨sizes.1, ?_⟩
  have core := core_spec p
  rw [sizes.2.1, sizes.2.2] at core
  exact congrArg₂ (fun batch after : OracleProtocolSpec =>
    FreeM.append batch fun _ => FreeM.append after fun _ => OracleProtocolSpec.done) core post

private def columnCount (frame : PlacedHeader) : ℕ :=
  (if (portGeometry frame).occupied .load then 1 else 0) +
    (if (bytecodeOccupancy frame).straddle then 1 else 0)

private def lastMoves (windows : NativeWindows) (columns tensors : ℕ) : Moves :=
  (windows.reduction columns tensors).followedBy
    ((windows.opening tensors false).followedBy .done)

private def finishMoves (program : Memory.Bytecode.NativeConfiguration admitted)
    (placed : Placement view) : Moves :=
  lastMoves (tableWindows program view (portGeometry placed.frame)) (columnCount placed.frame)
    (crossingClaimCount (.ofPlaced placed.frame))

/-- No integer member precedes the epoch-1 port members. The late parameter
phase is part of the actual port protocol, even when its move list is empty. -/
private def bytecodeMoves (program : Memory.Bytecode.NativeConfiguration admitted)
    (frame : PlacedHeader) : Moves :=
  let coefficients := Fin (17 + Memory.Bytecode.addedDraws program (bytecodeOccupancy frame)) → F128
  Moves.batch (OracleProtocolSpec.challenge coefficients
    (FreeM.append (portProtocolSpec (.ofPlaced frame) (addressShape admitted) [])
      fun _ => OracleProtocolSpec.done))

/-- The epoch-1 virtual read plan fixes both the protection draw and the number
of store writers before any RAM output is known.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
private def memoryMoves (program : Memory.Bytecode.NativeConfiguration admitted)
    (placed : Placement view) : Moves :=
  let plan := (Epoch1.readPlan (portGeometry placed.frame)).toPortPlan
  (Moves.batch (Memory.Read.configuredProtocolSpec plan admitted.logKRam admitted.logT)).followedBy <|
    (Moves.batch (Memory.Value.valueEvaluationProtocolSpec admitted.logT
      (Memory.Read.writerCount plan))).followedBy <|
    (bytecodeMoves program placed.frame).followedBy (finishMoves program placed)

section Suffix

variable {host : JoinHost admitted oracles} (source : CycleSource host placed)
    (absent : placed.frame.placement.integer.isSome = false)
    (access : Openings.ColumnAccess view)
    (cycle : CycleResult host source.links placed)

include absent in
private theorem column_count (integer : placed.frame.placement.integer.isSome = true →
    IntegerClaims view) :
    (source.addedColumns cycle (fun h => (integer h).bridge)).length = columnCount placed.frame := by
  have off : ¬ placed.frame.placement.integer.isSome = true := Bool.eq_false_iff.mp absent
  simp only [CycleSource.addedColumns, List.length_append, dite_eq_right off, columnCount]
  split_ifs <;> rfl

include absent in
private theorem finish_follows
    (claims : MemoryClaims (geometry := portGeometry placed.frame) source.native view
      ((Crossings.fromRouter cycle.after).sources source.records))
    (output : source.BytecodeResult [])
    (integer : placed.frame.placement.integer.isSome = true → IntegerClaims view) :
    (source.finish cycle claims output.address integer output.ports.draws output.ports.point
      output.ports.fields (.original access)).Follows (finishMoves source.native placed).spec := by
  let packet := source.packet cycle claims output.ports.draws output.ports.point output.ports.fields
  let first := if h : placed.frame.placement.integer.isSome then (integer h).tensors else []
  have count : (first ++ packet.tensors placed).length =
      crossingClaimCount (.ofPlaced placed.frame) := by
    have off : ¬ placed.frame.placement.integer.isSome = true := Bool.eq_false_iff.mp absent
    simp only [first, dite_eq_right off, List.nil_append, Packet.tensors_length]
  unfold finishMoves
  rw [← column_count (source := source) (absent := absent) (cycle := cycle) integer, ← count]
  unfold lastMoves
  refine Batches.follows_step rfl ?_
  exact fun result => LastOpening.follows source.native (portGeometry placed.frame)
    (source.addedColumns cycle (fun h => (integer h).bridge)).length
    (first ++ packet.tensors placed).length result (.original access)

private theorem memory_follows_all :
    (withoutInteger source absent access cycle).Follows (memoryMoves source.native placed).spec := by
  unfold withoutInteger memoryMoves
  refine Batches.follows_step rfl fun _ => Batches.follows_step rfl fun _ =>
    Batches.follows_step rfl fun output => ?_
  exact finish_follows (source := source) (absent := absent) (access := access)
    (cycle := cycle) _ output
    (fun present => False.elim (Bool.false_ne_true (absent.symm.trans present)))

end Suffix

private def tailMoves (program : Memory.Bytecode.NativeConfiguration admitted)
    (placed : Placement view) : Moves :=
  (slotMoves (families placed.frame)).followedBy <|
    (cycleMoves admitted.logT (families placed.frame)).followedBy (memoryMoves program placed)

private theorem native_follows (p : Native oracles placed)
    (access : Openings.ColumnAccess view) (input : Router.Slots.Input ⟨admitted.logT⟩) :
    (p.source.withSlots p.binding input (p.source.noIntegerScript p.absent access)).Follows
      (tailMoves p.program placed).spec := by
  have specs := router_specs p
  unfold tailMoves
  refine Batches.follows_step specs.1 fun _ => Batches.follows_step specs.2 fun cycle => ?_
  exact memory_follows_all p.source p.absent access cycle

/-- One schedule for the exact builder chosen in `outer_registration`. It is
fixed before the column access, selections and slot input, and covers all
intermediate reports through the original opening without any acceptance premise.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
theorem uniform_schedule (placed : Placement view)
    (program : Memory.Bytecode.NativeConfiguration admitted)
    (configuration : program.configuration = placed.frame.registration.configuration)
    (scope : program.configuration.InScope = true)
    (noInteger : placed.frame.placement.integer.isSome = false)
    (pointer : Straddle.Family → ℕ → ℕ) :
    let src := Placed.fixed placed program pointer
    let build := (outer_registration (oracles := oracles) placed program configuration scope
      noInteger pointer).choose
    ∃ tail : Moves, ∀ (access : Openings.ColumnAccess view) (samples : Selections placed.frame)
      (input : Router.Slots.Input ⟨admitted.logT⟩),
      (withoutM placed noInteger program configuration access src samples (build samples) input).Follows
        tail.spec := by
  intro src build
  refine ⟨tailMoves program placed, ?_⟩
  intro access samples input
  let p : Native oracles placed :=
    { program := program
      configuration := configuration
      scope := scope
      absent := noInteger
      load := samples.load.entry src
      store := samples.store.entry src
      loadKind := samples.load.kind src
      storeKind := samples.store.kind src
      layout := layout (noM (oracles := oracles) placed noInteger) src samples }
  have same : withoutM placed noInteger program configuration access src samples (build samples)
      input = p.source.withSlots p.binding input (p.source.noIntegerScript noInteger access) :=
    ((outer_registration (oracles := oracles) placed program configuration scope
      noInteger pointer).choose_spec.1 samples).2 access input
  rw [same]
  exact native_follows p access input

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
