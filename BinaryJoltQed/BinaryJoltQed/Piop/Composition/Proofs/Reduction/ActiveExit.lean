import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Constraints.Run.Proofs.Scan
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.GatherApplication
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.MaskedStores
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.OccupiedWeights

/-!
# The occupied RAM exit before store padding is known

The masked table supplies bounds for live records. The strict scan, old words,
router fields and registered products all use the original datum. The RAM products
retain the slot alpha even after the cycle batch samples its trace coefficients.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction Verifier Verifier.Transcript Router.Cycles
open Integer.Bridge (JoinHost)
open Router.Slots.Virtual
open Reduce.Cycles (TableView)
open Reduce.Ports (occupiedFamilies)
open Reduce.Ports.Epoch1 (RanksDecode liveRecords_bounds placedRows)
open Memory.Read (VirtualReadsHold FoldedReadsHold readFieldTable twoPartValue)
open Memory.Read.Epoch1
open Constraints.Run.Epoch1 (scanWord scanRead)
open ActualGather (Result exitOf)
open ActualGather.NoM (selected)
open private reader_mem scan_matches ram_sum slot_projection slot_alpha occupied_exit exit_fields from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.RamExit
open private field_at from BinaryJoltQed.Piop.Composition.Proofs.Reduction.TransportedMemory
open private Placed.entry_sample from BinaryJoltQed.Piop.Composition.Proofs.Reduction.PlacedRoutes
open private virtual_type virtual_projection bound_projection from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.EvaluatedSlot
open private occupied_gathers from BinaryJoltQed.Piop.Composition.Proofs.Reduction.OccupiedBind
open private cycle_wire read_input from BinaryJoltQed.Piop.Composition.Proofs.Reduction.OccupiedWeights
open private Memory.Read.Epoch1.charP_of_two from
  BinaryJoltQed.Piop.Memory.Read.Proofs.Epoch1.Records

namespace ActiveExit

variable {a : Admitted} {o : ConfiguredOracles a} {view : TableView a o.bundle}
    {p : Placement view}

section Target

variable (plan : Native o p) (y : CycleResult plan.host plan.source.links p)
    (d : o.bundle.Data)

/-- The native read claim evaluates the original pre-cycle words. This step
does not use the pointer tests or any condition on the inactive increments.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::output_expression` -/
theorem ram_read
    (hot : ∀ j, ∀ c ∈ Protocol.Layout.bytecodeChunks a.widths ++ Protocol.Layout.ramChunks a.widths,
      Protocol.Tables.OneHot (plan.trace d j) c.1 c.2) :
    let r := (y.reads plan.program).toInput
    let s := (Crossings.fromRouter y.after).sources plan.source.records
    let hooks := readHooks (geometry := portGeometry p.frame) plan.program s
    r.ramReadValue = twoPartValue r.p r.r₃
      (Memory.Read.portRamRead (readConfig plan.program) hooks (plan.trace d) d) →
    r.ramReadValue = twoPartValue r.p r.r₃ (fun z j =>
      Straddle.wordBits (scanRead (plan.trace d) a.widths (plan.rows d) plan.program.pub j) z.val) := by
  intro r s hooks read
  exact read.trans (congrArg (twoPartValue r.p r.r₃)
    (funext fun z => funext fun j => slot_ram_read plan y d hot z j))

-- Only the live bounds use the modified table. The hooks still range over
-- the records decoded from the placement itself.
private theorem target_of_virtual
    (hot : ∀ j, ∀ c ∈ Protocol.Layout.bytecodeChunks a.widths ++ Protocol.Layout.ramChunks a.widths,
      Protocol.Tables.OneHot (plan.trace d j) c.1 c.2)
    (ranks : ∀ f ∈ occupiedFamilies (portGeometry p.frame),
      RanksDecode (.ofPlaced p.frame) f (MaskedStores.mask (placedRows p.frame (p.bit d)) f)
        (plan.source.tables d f).table.row)
    (x : Fin 6 → F128)
    (index : Fin (Memory.Read.memoryReads (readPlan (portGeometry p.frame)).toPortPlan)) :
    let g := portGeometry p.frame
    let s := (Crossings.fromRouter y.after).sources plan.source.records
    let ram := scanWord (plan.trace d) a.widths (plan.rows d) plan.program.pub
    let hooks := readHooks (geometry := g) plan.program s
    ∀ memory, VirtualReadsHold (readConfig plan.program) hooks (plan.trace d) d x memory →
      memory index = virtualTarget ram x (List.ofFn fun i => s.reads (readerFamily g i) d) := by
  intro g s ram hooks memory virt
  let reads := fun i (data : o.bundle.Data) => s.reads (readerFamily g i) data
  let writes := fun (_ : Fin (Memory.Read.writerCount (readPlan g).toPortPlan))
    (data : o.bundle.Data) => s.records .store data
  have bounds : ∀ i, ∀ r ∈ (reads i d).records,
      r.cycle < 2 ^ a.logT ∧ r.InRam (2 ^ a.logKRam) := by
    intro i
    let f := readerFamily g i
    have fm : f ∈ occupiedFamilies g := reader_mem g i
    have occ : g.occupied f = true := (List.mem_filter.mp fm).2
    change ∀ r ∈ plan.source.records f d, r.cycle < 2 ^ a.logT ∧ r.InRam (2 ^ a.logKRam)
    rw [plan.source.records_eq, ← p.trace, ← p.ram]
    exact liveRecords_bounds (.ofPlaced p.frame) f
      (MaskedStores.mask (placedRows p.frame (p.bit d))) (plan.source.tables d f).table.row
      (y.fits f occ) (ranks f fm)
  let value := virtualTarget ram x (List.ofFn fun i => reads i d)
  have correct := virtualReadsHold_recordHooks (config := readConfig plan.program)
    (oracle := o.bundle) (readPlan g) reads writes (plan.trace d) d ram x
    (scan_matches plan d s rfl hot)
    (fun i r hr => (bounds i r hr).1) (fun i r hr => (bounds i r hr).2)
    (fun _ => value) (fun _ => rfl)
  exact (virt index).trans (correct index).symm

private theorem ports_at_split
    (registered : ∀ c ∈ plan.host.registered.crossings, c.ramSources = Placed.ram p plan.program)
    (occ : occupiedFamilies (portGeometry p.frame) ≠ [])
    (ranks : ∀ f ∈ occupiedFamilies (portGeometry p.frame),
      RanksDecode (.ofPlaced p.frame) f (MaskedStores.mask (placedRows p.frame (p.bit d)) f)
        (plan.source.tables d f).table.row)
    (hot : ∀ j, ∀ c ∈ Protocol.Layout.bytecodeChunks a.widths ++ Protocol.Layout.ramChunks a.widths,
      Protocol.Tables.OneHot (plan.trace d j) c.1 c.2)
    (exit : VirtualOperands.ExitShape) (same : plan.host.exit = exit)
    (pack : VirtualOutput ⟨a.logT⟩ exit = plan.Statement)
    (v : VirtualOutput ⟨a.logT⟩ exit) :
    let stmt := plan.binding.statement (cast pack v)
    let g := portGeometry p.frame
    let s := (Crossings.fromRouter y.after).sources plan.source.records
    y.after.output.linked.statement = stmt →
    plan.registered.split v.pending v.portExit = some (plan.host.joined stmt) →
    FoldedReadsHold (readConfig plan.program) (readHooks (geometry := g) plan.program s)
      (plan.trace d) d (y.reads plan.program).toInput.p (fun _ => (slotTarget g y.fields).getD 0) →
    v.port = honestPortFields a.logT plan.host.registered.gathers exit v.alpha v.prefixPoint d := by
  intro stmt g s wire split folded
  subst exit
  have pre : Join.prefixOf plan.host.registered.gathers
      (plan.host.slots y.after.output.linked.statement) = some v := by
    rw [wire]
    exact (virtual_projection plan.registered.gathers (occupied_gathers plan occ) pack v).2
  have projection := (slot_projection _ _ _ pre).2
  have present : plan.host.registered.crossings ≠ [] := by
    have order : plan.host.registered.crossings.map (·.family) = occupiedFamilies g := plan.layout.1
    intro empty
    apply occ
    rw [empty, List.map_nil] at order
    exact order.symm
  have actual : plan.host.registered.split v.pending v.portExit =
      some (plan.host.joined y.after.output.linked.statement) := by
    rw [wire]
    exact split
  have virt := (foldedReadsHold_iff_virtualReadsHold (readPlan g)
    (readHooks (geometry := g) plan.program s) (plan.trace d) d (y.reads plan.program).toInput.p
    (fun _ => (slotTarget g y.fields).getD 0)).mp folded
  obtain ⟨positive, single⟩ := occupied_exit _ occ
  have slots : plan.host.native.batch.outputSlotPoint (plan.host.nativeOut y.after.output) =
      v.claims.slotPoint :=
    congrArg (fun s : Router.Slots.Output ⟨a.logT⟩ => s.claims.slotPoint) projection
  have point : plan.host.bitPoint y.after.output = v.prefixPoint := by
    rw [JoinHost.bitPoint, slots]
    funext b
    exact dite_eq_left (show b.val < 17 from lt_trans b.isLt (by decide : 6 < 17))
  have bit : (y.reads plan.program).toInput.p = v.prefixPoint :=
    congrArg (fun r : Fin 17 → F128 => fun b : Fin 6 => r (Router.Slots.bitSlot b)) slots
  rw [bit] at virt
  have scale := slot_alpha plan _ v present actual
  have shape : plan.host.exit = memoryExitShape (portGeometry p.frame) :=
    (congrArg Join.Families.exitShape y.families).trans (cycleFamilies_exit _ _)
  refine exit_fields _ single shape y.fields v.port ?_
    (gatherParts a.logT plan.host.registered.gathers v.alpha v.prefixPoint d) ?_
  · intro i
    dsimp only [CycleResult.fields, Function.comp_apply]
    rewrite [field_at, pre]
    rfl
  · rw [ram_sum plan y d registered _ _ point scale]
    exact target_of_virtual plan y d hot ranks v.prefixPoint ⟨0, positive⟩ _ virt

end Target

variable (base : Native o p) (occ : occupiedFamilies (portGeometry p.frame) ≠ [])
    (route : Straddle.Family → ℕ → ℕ) (xs : Selections p.frame)
    (v : Result p) (d : o.bundle.Data)

set_option maxHeartbeats 1000000 in
/-- The actual cycle checks recover the pending split. The folded identity is
universal in the port draws, so no particular fold needs to be nonzero.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::read_memory`,
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::Straddles::prefix` -/
theorem ports_of_folded :
    let plan := selected base route xs
    let g := portGeometry p.frame
    let stmt := ActualGather.NoM.statement plan occ v
    (∀ f ∈ occupiedFamilies g,
      RanksDecode (.ofPlaced p.frame) f (MaskedStores.mask (placedRows p.frame (p.bit d)) f)
        (plan.source.tables d f).table.row) →
    (∀ j, ∀ c ∈ Protocol.Layout.bytecodeChunks a.widths ++ Protocol.Layout.ramChunks a.widths,
      Protocol.Tables.OneHot (plan.trace d j) c.1 c.2) →
    ∀ tr : OracleTranscript plan.source.checkedSpec,
      let r := (plan.source.run stmt).eval d tr
      let y := r.2.1
      let s := (Crossings.fromRouter y.after).sources plan.source.records
      (∀ chk ∈ r.1, chk.holds = true) →
      FoldedReadsHold (readConfig plan.program) (readHooks (geometry := g) plan.program s)
        (plan.trace d) d (y.reads plan.program).toInput.p (fun _ => (slotTarget g y.fields).getD 0) →
      v.port = honestPortFields a.logT plan.host.registered.gathers (exitOf p)
        v.alpha v.prefixPoint d := by
  intro plan g stmt ranks hot tr r y s passed folded
  let src := Placed.fixed p base.program route
  have registered : ∀ c ∈ plan.host.registered.crossings, c.ramSources = Placed.ram p plan.program := by
    intro c mem
    change c ∈ (xs.load.entry src).toList ++ (xs.store.entry src).toList at mem
    rcases List.mem_append.mp mem with mem | mem
    · obtain ⟨_, _, rfl⟩ := Placed.entry_sample xs.load src mem
      rfl
    · obtain ⟨_, _, rfl⟩ := Placed.entry_sample xs.store src mem
      rfl
  have same : plan.host.exit = exitOf p := congrArg Join.Families.exitShape plan.families
  have present := occupied_gathers plan occ
  let pack := virtual_type (domain := ⟨a.logT⟩) same present
  obtain ⟨wire, pass⟩ := cycle_wire plan.source stmt d tr passed
  obtain ⟨_, split, parts⟩ := bound_projection plan.binding same present pack v
  have existsSplit : (plan.host.registered.ofOutput v).isSome := split.symm.trans pass
  obtain ⟨pairs, hx⟩ := Option.isSome_iff_exists.mp existsSplit
  have joined : plan.host.joined stmt = pairs := parts.trans (by rw [hx]; rfl)
  have actual : plan.registered.split v.pending v.portExit = some (plan.host.joined stmt) := by
    rw [joined]
    exact hx
  exact ports_at_split plan y d registered occ ranks hot _ same pack v wire actual folded

set_option maxHeartbeats 1000000 in
/-- Project the RAM read and the complete port vector at the selected cycle
return. The input language is used only for its RAM and folded read equations.
The cycle and base tests concern the original bits, including idle reservations.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::Pending::split`,
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::from_upstream` -/
theorem ram_and_ports (cycles : BadCycle.Valid p d)
    (bases : ∀ address, BasePoint p.frame (p.bit d) address) :
    let plan := selected base route xs
    let g := portGeometry p.frame
    let rp := (readPlan g).toPortPlan
    let stmt := ActualGather.NoM.statement plan occ v
    Protocol.ChunksOneHot a.widths (readFieldTable (plan.trace d)) →
    ∀ tr : OracleTranscript plan.source.checkedSpec,
      let r := (plan.source.run stmt).eval d tr
      let y := r.2.1
      let s := (Crossings.fromRouter y.after).sources plan.source.records
      let hooks := readHooks (geometry := g) plan.program s
      let input := (y.reads plan.program).toInput
      let target := slotTarget g y.fields
      (∀ chk ∈ r.1, chk.holds = true) →
      (EpochReadChecked.configuredClaims (readConfig plan.program) input target rp, d) ∈
        Memory.Read.configuredInputLanguage (readConfig plan.program) o.bundle plan.source.trace
          rp hooks →
      input.ramReadValue = twoPartValue input.p input.r₃ (fun z j =>
        Straddle.wordBits (scanRead (plan.trace d) a.widths (plan.rows d) plan.program.pub j) z.val) ∧
      v.port = honestPortFields a.logT plan.host.registered.gathers (exitOf p)
        v.alpha v.prefixPoint d := by
  intro plan g rp stmt chunks tr r y s hooks input target passed truth
  have : CharP F128 2 := Memory.Read.Epoch1.charP_of_two CharTwo.add_self_eq_zero
  have embed : ∀ j b, readFieldTable (plan.trace d) j b = Protocol.Tables.ofBool (plan.trace d j b) :=
    fun _ _ => rfl
  have allHot := Constraints.Run.hot_of_embed (plan.trace d) a.widths embed chunks
  have hot : ∀ j, ∀ c ∈ Protocol.Layout.bytecodeChunks a.widths ++ Protocol.Layout.ramChunks a.widths,
      Protocol.Tables.OneHot (plan.trace d j) c.1 c.2 :=
    fun j c hc => allHot j c (List.mem_append_left _ hc)
  have read := read_input (readConfig plan.program) o.bundle plan.source.trace input target rp
    hooks d truth
  have ranks := MaskedStores.ranksDecode plan.source d cycles bases
  exact ⟨ram_read plan y d hot read.ramRead,
    ports_of_folded base occ route xs v d ranks hot tr passed read.portReads⟩

end ActiveExit

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
