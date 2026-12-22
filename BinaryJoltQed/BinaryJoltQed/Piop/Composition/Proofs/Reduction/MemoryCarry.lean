import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ActiveExit
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ActiveWeights
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.MaskedEndpoints
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.MemoryBudget
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ReadSeparation
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.RetainedOpenings
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.RunSlots

/-!
# Carrying the selected store opening through memory

The read protects its own input. Its continuation protects an earlier obligation
and an implication out of that input. The value batch also keeps the read
endpoints fixed. Both obligations are recovered from the same bytecode finish
on the original sheets, with masking used only for the Boolean rank sums.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.MemoryCarry

open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript
open Memory
open Memory.Bytecode.HostComposition (errors)
open Router.Slots (Checked Errors)
open Router.Slots.Virtual (honestPortFields)
open Reduce.Ports (occupiedFamilies)
open Straddle (Family ValueFields)
open CrossingRegistration (Point Message decode StoreOpening LivePost Route)
open CrossingRegistration.FinalGather (History)
open CrossingRegistration.ActualGather (Triple Result exitOf)
open CrossingRegistration.ActualGather.NoM (outerSpec decoded selected occupied statement)
open private CrossingRegistration.occupied_read from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.ReadSeparation
open private CrossingRegistration.checked_step CrossingRegistration.carry_checked from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.StagedBind
open private CrossingRegistration.memoryMoves CrossingRegistration.memory_follows_all from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule

variable {a : Admitted} {f : Spec.Epoch1.PlacedHeader}
    {ht : f.logT = a.logT} {hr : f.logKRam = a.logKRam} {hw : f.widths = a.widths}

section Bind

variable (plan : Native (Original.oracles f a ht) (Original.placement f a ht hr hw))
    (y : CycleResult plan.host plan.source.links (Original.placement f a ht hr hw))
    (d : f.Sheets)

/-- Support of the hooks on the original trace, independent of the read draws. -/
def Separated : Prop :=
  let src := (Crossings.fromRouter y.after).sources plan.source.records
  Read.PortReadsDisjoint (readConfig plan.program)
    (readHooks (geometry := portGeometry f) plan.program src) (plan.source.trace d) d

def ReadTruth : Prop :=
  let g := portGeometry f
  let ports := (readPlan g).toPortPlan
  let src := (Crossings.fromRouter y.after).sources plan.source.records
  let hooks := readHooks (geometry := g) plan.program src
  let c := readConfig plan.program
  (EpochReadChecked.configuredClaims c (y.reads plan.program).toInput (slotTarget g y.fields)
    ports, d) ∈ Read.configuredInputLanguage c (Original.bundle f) plan.source.trace ports hooks

/-- W is supplied at the bytecode root. O and the implication are fixed before
the read. The bridge may use only the attached returns of this passing history.
In particular it cannot choose a fresh address or a different value transcript. -/
def AtReturns (W O G : Prop) : Prop :=
  let g := portGeometry f
  let ports := (readPlan g).toPortPlan
  let src := (Crossings.fromRouter y.after).sources plan.source.records
  let hooks := readHooks (geometry := g) plan.program src
  let reads := y.reads plan.program
  let target := slotTarget g y.fields
  let v := valueView (geometry := g) plan.program (Original.table f a) src reads
  ∀ (trRead : OracleTranscript (Read.configuredProtocolSpec ports a.logKRam a.logT))
    (trValue : OracleTranscript (Value.valueEvaluationProtocolSpec a.logT (Read.writerCount ports))),
    let rd := (Read.Epoch1.readProtocol (readConfig plan.program) (Original.bundle f)
      plan.source.trace (readPlan g) hooks (reads.toInput, target)).eval d trRead
    let r := Read.ConfiguredOutput.native ports rd.2.1
    let values := (Value.recordProtocol _ v r).eval rd.2.2 trValue
    let m : MemoryClaims (geometry := g) plan.program (Original.table f a) src :=
      ⟨reads, target, slotTarget_present g y.fields, rd.2.1, values.2.1.2⟩
    (∀ chk ∈ rd.1, chk.holds = true) → rd.2.2 = d → r.p = reads.toInput.p →
    (∀ chk ∈ values.1, chk.holds = true) → values.2.1.1 = r → values.2.2 = rd.2.2 →
    CheckedPorts.BeforeCoefficients plan.source y m d →
    BytecodeFinish.Retained plan.source y m d → W → O ∧ (ReadTruth plan y d → G)

private def Finish (W : Prop) : Prop :=
  ∀ m : MemoryClaims (geometry := portGeometry f) plan.program (Original.table f a)
      ((Crossings.fromRouter y.after).sources plan.source.records),
    let tail := BytecodeFinish.schedule plan.source
    @Checked (Original.bundle f) .empty Unit tail.spec ⟨tail.uniform⟩
      ((BytecodeFinish.batches plan.source y m plan.absent).run tail.spec
        (BytecodeFinish.follows plan.source y m plan.absent)) d
      ((CheckedPorts.BeforeCoefficients plan.source y m d ∧ BytecodeFinish.Retained plan.source y m d)
        ∧ W) (fun _ _ => True) (BytecodeFinish.combinedErrors plan.source)

/-- Reuse the canonical address and all member equations of one retained
return. The writer and the protected read vector use the same table. -/
private theorem reports
    (m : MemoryClaims (geometry := portGeometry f) plan.program (Original.table f a)
      ((Crossings.fromRouter y.after).sources plan.source.records))
    (valid : BadCycle.Valid (Original.placement f a ht hr hw) d)
    (good : ∀ address, BasePoint f ((Original.placement f a ht hr hw).bit d) address)
    (before : CheckedPorts.BeforeCoefficients plan.source y m d)
    (kept : BytecodeFinish.Retained plan.source y m d) :
    let g := portGeometry f
    let ports := (readPlan g).toPortPlan
    let src := (Crossings.fromRouter y.after).sources plan.source.records
    let r := Read.ConfiguredOutput.native ports m.read
    let report := Composition.MemoryClaims.portReport (config := readConfig plan.program) ports m.read
    RecordValueChecked.Reports plan.source y d m ∧
      report.endpoints = Read.portEndpoints (readConfig plan.program)
        (readHooks (geometry := g) plan.program src) d r.p report.draws r.aRam r.r₄ := by
  intro g ports src r report
  have parts := (CheckedPorts.before_iff plan.source y m d).mp before
  have endpoints := MaskedEndpoints.endpoints_of_members plan.source y d m valid good parts.2
  exact ⟨⟨parts.1.2.1.1, BytecodeFinish.retained_canonical plan.source y m d kept,
    endpoints.1⟩, endpoints.2.1⟩

set_option maxHeartbeats 1000000 in
private theorem value_step {W O G : Prop}
    (valid : BadCycle.Valid (Original.placement f a ht hr hw) d)
    (good : ∀ address, BasePoint f ((Original.placement f a ht hr hw).bit d) address)
    (finish : Finish plan y d W) (bridge : AtReturns plan y d W O G)
    (trRead : OracleTranscript (Read.configuredProtocolSpec
      (readPlan (portGeometry f)).toPortPlan a.logKRam a.logT)) :
    let g := portGeometry f
    let ports := (readPlan g).toPortPlan
    let src := (Crossings.fromRouter y.after).sources plan.source.records
    let c := readConfig plan.program
    let hooks := readHooks (geometry := g) plan.program src
    let reads := y.reads plan.program
    let target := slotTarget g y.fields
    let rd := (Read.Epoch1.readProtocol c (Original.bundle f) plan.source.trace (readPlan g)
      hooks (reads.toInput, target)).eval d trRead
    let r := Read.ConfiguredOutput.native ports rd.2.1
    let report := Composition.MemoryClaims.portReport (config := c) ports rd.2.1
    let v := valueView (geometry := g) plan.program (Original.table f a) src reads
    let attach := fun values => (⟨reads, target, slotTarget_present g y.fields, rd.2.1, values⟩ :
      MemoryClaims (geometry := g) plan.program (Original.table f a) src)
    let batch := Batches.applyBatch (Value.recordProtocol _ v) r (PhaseMap.hosted .memoryValue 2)
      (fun z => BytecodeFinish.batches plan.source y (attach z.2) plan.absent)
    let tail := BytecodeFinish.schedule plan.source
    let schedule := FreeM.append (Value.valueEvaluationProtocolSpec a.logT (Read.writerCount ports))
      fun _ => tail.spec
    (∀ chk ∈ rd.1, chk.holds = true) →
    ∀ h : batch.Follows schedule,
    letI : Choreo.HasUniformChallenges tail.spec := ⟨tail.uniform⟩
    Checked (batch.run schedule h) rd.2.2
      (r.values = Read.portTrueValues c hooks (plan.source.trace d) d reads.toInput.p
          r.γp r.aRam r.r₄ ∧
        report.endpoints = Read.portEndpoints c hooks d reads.toInput.p report.draws r.aRam r.r₄ ∧
        O ∧ (ReadTruth plan y d → G))
      (fun _ _ => True)
      (errors (Value.valueEvaluationRoundError a.logT (Read.writerCount ports))
        (BytecodeFinish.combinedErrors plan.source)) := by
  intro g ports src c hooks reads target rd r report v attach batch tail schedule readOk h
  let _ : Choreo.HasUniformChallenges tail.spec := ⟨tail.uniform⟩
  have stable : rd.2.2 = d := EpochReadChecked.read_stable c (Original.bundle f) plan.source.trace
    (readPlan g) hooks reads.toInput target d trRead
  have point : r.p = reads.toInput.p := readProtocol_point c (Original.bundle f) plan.source.trace
    (readPlan g) hooks (reads.toInput, target) d trRead
  let endpoints := report.endpoints = Read.portEndpoints c hooks d r.p report.draws r.aRam r.r₄
  let K := O ∧ (ReadTruth plan y d → G)
  refine Checked.weaken (RecordValueChecked.checked_return_bind plan.source y d trRead
    (q := tail.spec) (endpoints ∧ K) (fun m => BytecodeFinish.batches plan.source y m plan.absent)
    (fun m => BytecodeFinish.follows plan.source y m plan.absent)
    (BytecodeFinish.combinedErrors plan.source) (Original.binary f a rd.2.2) ?_ h)
    ?_ (fun _ _ ok => ok)
  · intro trValue values m valueOk record same
    have data : values.2.2 = d := same.trans stable
    rw [data]
    refine Checked.weaken (finish m) ?_ (fun _ _ ok => ok)
    rintro ⟨⟨before, kept⟩, witness⟩
    obtain ⟨native, vector⟩ := reports plan y d m valid good before kept
    have returned : RecordValueChecked.Reports plan.source y rd.2.2 m := by
      rw [stable]
      exact native
    exact ⟨returned, vector, bridge trRead trValue readOk stable point valueOk record same
      before kept witness⟩
  · rintro ⟨values, vector, fixed⟩
    unfold endpoints at vector
    change r.values = Read.portTrueValues c hooks (plan.source.trace rd.2.2) rd.2.2
      r.p r.γp r.aRam r.r₄ at values
    rw [stable, point] at values
    rw [point] at vector
    exact ⟨values, vector, fixed⟩

abbrev moves := CrossingRegistration.memoryMoves (oracles := Original.oracles f a ht)
  plan.program (Original.placement f a ht hr hw)

def cost : Errors (moves plan).spec :=
  let ports := (readPlan (portGeometry f)).toPortPlan
  errors (Read.configuredRoundError ports a.logKRam a.logT)
    (errors (Value.valueEvaluationRoundError a.logT (Read.writerCount ports))
      (BytecodeFinish.combinedErrors plan.source))

theorem follows :
    (withoutInteger plan.source plan.absent (Original.access f a) y).Follows (moves plan).spec :=
  CrossingRegistration.memory_follows_all plan.source plan.absent (Original.access f a) y

/-- This includes the schedule proof supplied by the staged cycle bind. -/
def Protects (state : Prop) : Prop :=
  let rest := withoutInteger plan.source plan.absent (Original.access f a) y
  ∀ h : rest.Follows (moves plan).spec,
    @Checked (Original.bundle f) .empty Unit (moves plan).spec ⟨(moves plan).uniform⟩
      (rest.run (moves plan).spec h) d state (fun _ _ => True) (cost plan)

set_option maxHeartbeats 1200000 in
private theorem read_step {W O G : Prop}
    (occ : occupiedFamilies (portGeometry f) ≠ []) (separated : Separated plan y d)
    (valid : BadCycle.Valid (Original.placement f a ht hr hw) d)
    (good : ∀ address, BasePoint f ((Original.placement f a ht hr hw).bit d) address)
    (finish : Finish plan y d W) (bridge : AtReturns plan y d W O G) :
    Protects plan y d (O ∧ G) := by
  unfold Protects
  intro rest h
  let _ : Choreo.HasUniformChallenges (moves plan).spec := ⟨(moves plan).uniform⟩
  let tail := BytecodeFinish.schedule plan.source
  let _ : Choreo.HasUniformChallenges tail.spec := ⟨tail.uniform⟩
  let g := portGeometry f
  let rp := readPlan g
  let ports := rp.toPortPlan
  let c := readConfig plan.program
  let src := (Crossings.fromRouter y.after).sources plan.source.records
  let hooks := readHooks (geometry := g) plan.program src
  let reads := y.reads plan.program
  let target := slotTarget g y.fields
  let read := Read.Epoch1.readProtocol c (Original.bundle f) plan.source.trace rp hooks
    (reads.toInput, target)
  let v := valueView (geometry := g) plan.program (Original.table f a) src reads
  let attach := fun (u : Read.ConfiguredOutput c ports)
      (values : Value.ValueClaims (valueTables (geometry := g) plan.program (Original.table f a)
        src)) =>
    (⟨reads, target, slotTarget_present g y.fields, u, values⟩ :
      MemoryClaims (geometry := g) plan.program (Original.table f a) src)
  let value := fun u : Read.ConfiguredOutput c ports =>
    Batches.applyBatch (Value.recordProtocol _ v) (Read.ConfiguredOutput.native ports u)
      (PhaseMap.hosted .memoryValue 2)
      (fun z => BytecodeFinish.batches plan.source y (attach u z.2) plan.absent)
  let q := FreeM.append (Value.valueEvaluationProtocolSpec a.logT (Read.writerCount ports))
    fun _ => tail.spec
  have runs : ∀ u, (value u).Follows q := fun u =>
    ⟨tail.spec, rfl, fun z => BytecodeFinish.follows plan.source y (attach u z.2) plan.absent⟩
  have present : rp ≠ [] := by
    intro empty
    change readPlan g = [] at empty
    unfold readPlan at empty
    exact occ (List.map_eq_nil_iff.mp empty)
  have trivialCarry : Read.CarriesThroughRounds (fun _ => True) :=
    ⟨fun _ _ _ => trivial, fun _ bad => (bad trivial).elim⟩
  have first := CrossingRegistration.occupied_read c (Original.bundle f) plan.source.trace rp
    hooks reads.toInput target d trivialCarry present separated
  let K := O ∧ (ReadTruth plan y d → G)
  let later := errors (Value.valueEvaluationRoundError a.logT (Read.writerCount ports))
    (BytecodeFinish.combinedErrors plan.source)
  refine Checked.weaken (CrossingRegistration.checked_step (q := q) (schedule := (moves plan).spec)
    read (PhaseMap.hosted .memoryRead 3) value runs h d
    (err := Read.configuredRoundError ports a.logKRam a.logT) later (cost plan)
    (fun _ => rfl) (CrossingRegistration.carry_checked first K) ?_) ?_ (fun _ _ ok => ok)
  · intro tr rd passed
    have stable : rd.2.2 = d := EpochReadChecked.read_stable c (Original.bundle f)
      plan.source.trace rp hooks reads.toInput target d tr
    refine Checked.weaken (value_step plan y d valid good finish bridge tr passed (runs rd.2.1))
      ?_ (fun _ _ ok => ok)
    rintro ⟨values, vector, fixed⟩
    exact ⟨⟨stable, values, vector, trivial⟩, fixed⟩
  · rintro ⟨⟨input, _⟩, prior, recover⟩
    exact ⟨prior, recover input⟩

end Bind

section Store

variable (base : Native (Original.oracles f a ht) (Original.placement f a ht hr hw))
    (route : Family → ℕ → ℕ) (history : History f .store)
    (d : f.Sheets) (outer : OracleTranscript (outerSpec a.logT))
    (x : Point f .store) (msg : Message .store) (sent : ValueFields F128)
    (ok : decode .store msg = some sent) (coeff : Triple)

abbrev selection :=
  (decoded base route history d outer x msg sent ok).selections coeff

abbrev storePlan :=
  selected base route (selection base route history d outer x msg sent ok coeff)

set_option maxHeartbeats 800000 in
private theorem store_finish :
    let p := Original.placement f a ht hr hw
    let plan := storePlan base route history d outer x msg sent ok coeff
    ∀ y : CycleResult plan.host plan.source.links p,
      Finish plan y d (StoreOpening p d x sent) := by
  intro p plan y m
  let tail := BytecodeFinish.schedule plan.source
  let _ : Choreo.HasUniformChallenges tail.spec := ⟨tail.uniform⟩
  exact Checked.weaken (BytecodeFinish.checked_selected_store_reports
    base route history d outer x msg sent ok coeff y m)
    (fun root => ⟨root.1, root.2.2.2⟩) (fun _ _ h => h)

set_option maxHeartbeats 800000 in
/-- Carry any fixed prior through the checked read and value. For the selected
store the deterministic continuation receives the original fourth field
along with the retained witness, on exactly the two passing returns.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
theorem checked_store (O G : Prop) :
    let p := Original.placement f a ht hr hw
    let plan := storePlan base route history d outer x msg sent ok coeff
    ∀ y : CycleResult plan.host plan.source.links p,
      BadCycle.Valid p d → (∀ address, BasePoint f (p.bit d) address) →
      Separated plan y d → AtReturns plan y d (StoreOpening p d x sent) O G →
      Protects plan y d (O ∧ G) := by
  intro p plan y valid good separated bridge
  exact read_step plan y d (occupied history) separated valid good
    (store_finish base route history d outer x msg sent ok coeff y) bridge

set_option maxHeartbeats 800000 in
/-- The two projections use the same configured input. In particular the
port equation is not used to establish that input. -/
private theorem live_bridge
    (plan : Native (Original.oracles f a ht) (Original.placement f a ht hr hw))
    (y : CycleResult plan.host plan.source.links (Original.placement f a ht hr hw))
    (sheets : f.Sheets) (O ports : Prop)
    (routeOk : Route plan.source sheets)
    (valid : BadCycle.Valid (Original.placement f a ht hr hw) sheets)
    (good : ∀ address, BasePoint f ((Original.placement f a ht hr hw).bit sheets) address)
    (recover : ReadTruth plan y sheets → ports) :
    AtReturns plan y sheets O O (LivePost plan.source y sheets ∧ ports) := by
  unfold AtReturns
  intro g rp src hooks reads target v trRead trValue rd r values m
    _readOk _stable _point _valueOk _record _same before kept prior
  have post : ReadTruth plan y sheets → LivePost plan.source y sheets :=
    CrossingRegistration.live_post_of_returns plan y sheets trRead trValue
      routeOk valid good before kept
  exact ⟨prior, fun input => ⟨post input, recover input⟩⟩

set_option maxHeartbeats 1000000 in
/-- The memory continuation of an evaluated selected cycle. A store may
follow the load registration or stand alone. Both cases retain the original
delta at the registered point and the complete slot port vector.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::read_memory`,
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::verify_stream` -/
theorem checked_live :
    let p := Original.placement f a ht hr hw
    let plan := storePlan base route history d outer x msg sent ok coeff
    Route plan.source d → BadCycle.Valid p d → (∀ address, BasePoint f (p.bit d) address) →
    Protocol.ChunksOneHot a.widths (Read.readFieldTable (plan.trace d)) →
    ∀ (v : Result p) (tr : OracleTranscript plan.source.checkedSpec),
      let run := (plan.source.run (statement plan (occupied history) v)).eval d tr
      let y := run.2.1
      (∀ chk ∈ run.1, chk.holds = true) → Separated plan y d →
      Protects plan y d (StoreOpening p d x sent ∧ LivePost plan.source y d ∧
        v.port = honestPortFields a.logT plan.host.registered.gathers (exitOf p)
          v.alpha v.prefixPoint d) := by
  intro p plan routeOk valid good chunks v tr run y passed separated
  let ports := v.port = honestPortFields a.logT plan.host.registered.gathers (exitOf p)
    v.alpha v.prefixPoint d
  have recover : ReadTruth plan y d → ports := by
    intro input
    exact (CrossingRegistration.ActiveExit.ram_and_ports base (occupied history) route
      (selection base route history d outer x msg sent ok coeff) v d valid good chunks tr
      passed input).2
  exact checked_store base route history d outer x msg sent ok coeff
    (StoreOpening p d x sent) (LivePost plan.source y d ∧ ports) y valid good separated
    (live_bridge plan y d (StoreOpening p d x sent) ports routeOk valid good recover)

end Store

open Constraints.Run (ListsProgram laneRow)
open Constraints.Run.Epoch1 (laneBase LaneRowsHold)
open Straddle (TableKeyLinkAt linkCycleOf)

/-- Discharge the read support premise from the live key identities. There
is no key obligation on an idle reservation. The one-hot facts are returned
on the trace used by the port projection. -/
theorem support_of_keys
    (plan : Native (Original.oracles f a ht) (Original.placement f a ht hr hw))
    (d : f.Sheets) {prog : Rv64i.Program}
    (listed : ListsProgram plan.program.configuration prog a.lowestAddress.toBitVec plan.program.pub)
    (occ : occupiedFamilies (portGeometry f) ≠ []) :
    let B := (Original.oracles f a ht).trace d
    let tables := f.decodeTable d
    let rows := (tables .load).live ++ (tables .store).live
    let cfg := plan.program.configuration
    let keys := fun i : ℕ =>
      let j : Fin (2 ^ a.logT) := Fin.ofNat _ i
      (linkCycleOf cfg (laneRow cfg B a.widths plan.program.pub j)
        (laneBase rows B a.widths plan.program.pub j) (Protocol.laneParts B a.widths j)).key
    Protocol.ChunksOneHot a.widths (Read.readFieldTable B) →
    LaneRowsHold cfg a.widths (Read.readFieldTable B) rows plan.program.pub a.lowestAddress.toBitVec →
    (∀ family ∈ occupiedFamilies (portGeometry f), 0 < (tables family).census.live →
      ∀ α b u, TableKeyLinkAt a.logT (tables family) keys α b u) →
    Protocol.ChunksOneHot a.widths (Read.readFieldTable (plan.trace d)) ∧
      ∀ y : CycleResult plan.host plan.source.links (Original.placement f a ht hr hw),
        Separated plan y d := by
  intro B tables rows cfg keys chunks lanes origin
  have carry : Read.CarriesThroughRounds (fun _ => True) :=
    ⟨fun _ _ _ => trivial, fun _ bad => (bad trivial).elim⟩
  have trace : plan.trace d = B := Original.trace_eq f a ht hr hw plan.source d
  refine ⟨?_, fun y => (CrossingRegistration.checked_original_read plan y d listed occ carry
    chunks lanes origin).1⟩
  rw [trace]
  exact chunks

section Reader

open Commitment (reader)
open CrossingRegistration (Selections)
open CrossingRegistration.ResumeCycles (placement)
open CrossingRegistration.AdmittedShape (Auxiliary)
open PublicRows (Row)
local notation "replay" => CrossingRegistration.AdmittedShape.replay
local notation "rows" => PublicRows.rows
open BinaryDraws (price)
open MemoryBudget (readSpec valueSpec ram time)

variable {s : Spec.Epoch1.Shape} (off : s.placement.integer = none) (i : Spec.Epoch1.Instance s)

set_option maxHeartbeats 1000000 in
/-- Specialize the registration to the pointers read from the original
sheets. The reference selection supplies the reader only. Both registrations
of the cycle plan are rebuilt using the closing history and this triple. -/
theorem checked_at_sheets (seed : Selections i.frame) (history : History i.frame .store)
    (d : i.frame.Sheets) (outer : OracleTranscript (outerSpec (reader i).admitted.logT))
    (x : Point i.frame .store) (msg : Message .store) (sent : ValueFields F128)
    (ok : decode .store msg = some sent) (coeff : Triple) :
    let route := CrossingRegistration.RunSlots.routeAt i d
    let base := CrossingRegistration.ResumeCycles.plan off i route seed
    let xs := selection base route history d outer x msg sent ok coeff
    let plan := CrossingRegistration.ResumeCycles.plan off i route xs
    let p := placement i
    BadCycle.Valid p d → (∀ address, BasePoint i.frame (p.bit d) address) →
    Protocol.ChunksOneHot (reader i).admitted.widths (Read.readFieldTable (plan.trace d)) →
    ∀ (v : Result p) (tr : OracleTranscript plan.source.checkedSpec),
      let run := (plan.source.run (statement plan (occupied history) v)).eval d tr
      let y := run.2.1
      (∀ chk ∈ run.1, chk.holds = true) → Separated plan y d →
      Protects plan y d (StoreOpening p d x sent ∧ LivePost plan.source y d ∧
        v.port = honestPortFields (reader i).admitted.logT plan.host.registered.gathers
          (exitOf p) v.alpha v.prefixPoint d) := by
  intro route base xs plan p
  have live : Route plan.source d := CrossingRegistration.RunSlots.routeAt_agrees off i xs d
  exact checked_live base route history d outer x msg sent ok coeff live

/-- On the admitted row list, the only remaining price comparison starts
at bytecode. This cut does not identify raw and joint reduction rows. -/
theorem price_cut (aux : Auxiliary) (route : Family → ℕ → ℕ) (xs : Selections i.frame)
    (later : List Row) :
    let plan := CrossingRegistration.ResumeCycles.plan off i route xs
    let r := replay i aux
    let ports := MemoryBudget.plan i
    price (s := (moves plan).spec) (rows r.readEvents ++ (rows r.valueEvents ++ later)) =
      errors (Read.configuredRoundError ports (ram i) (time i))
        (errors (Value.valueEvaluationRoundError (time i) (Read.writerCount ports))
          (price (s := (BytecodeFinish.schedule plan.source).spec) later)) := by
  intro plan r ports
  let rs := rows r.readEvents ++ (rows r.valueEvents ++ later)
  let ys := rs.drop (3 + (ram i + time i))
  have parts := MemoryBudget.memory_prices i aux later
  have first : price (s := readSpec i) rs =
      Read.configuredRoundError ports (ram i) (time i) := parts.1
  have second : price (s := valueSpec i) ys =
      Value.valueEvaluationRoundError (time i) (Read.writerCount ports) := parts.2.2.1
  have cut : ys.drop (2 + time i) = later := parts.2.2.2
  refine (BadCycle.memory_price plan.source rs).trans ?_
  change errors (price (s := readSpec i) rs)
    (errors (price (s := valueSpec i) ys)
      (price (s := (BytecodeFinish.schedule plan.source).spec) (ys.drop (2 + time i)))) = _
  rw [first, second, cut]

end Reader

end BinaryJoltQed.Piop.Composition.Epoch1.MemoryCarry
