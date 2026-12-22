import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.BaseRestriction
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ReadSeparation
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.StagedBind
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.WriterLink

/-!
# Original-sheet base tests through the memory read

The read restricts the address coordinates before the cycle coordinates.
The value continuation receives that restriction on the same placed bits,
together with the actual read record and its protected endpoint vector.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.ReadBase

open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript
open Memory
open Memory.Read (readFieldTable)
open Memory.Bytecode.HostComposition (errors)
open Router.Slots (Checked Errors)
open Constraints.Run (ListsProgram laneRow)
open Constraints.Run.Epoch1 (laneBase LaneRowsHold)
open Protocol (laneParts)
open Straddle (TableKeyLinkAt linkCycleOf)
open Rv64i (Program)
open Spec.Epoch1 (PlacedHeader)
open Reduce.Ports (occupiedFamilies)
open private CrossingRegistration.checked_step from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.StagedBind

variable {a : Admitted} {frame : PlacedHeader} {time : frame.logT = a.logT}
    {ram : frame.logKRam = a.logKRam} {widths : frame.widths = a.widths}
    (plan : Native (Original.oracles frame a time) (Original.placement frame a time ram widths))
    (y : CycleResult plan.host plan.source.links (Original.placement frame a time ram widths))
    (d : frame.Sheets) {q : OracleProtocolSpec} [Choreo.HasUniformChallenges q]
    (rest : MemoryClaims (geometry := portGeometry frame) plan.program (Original.table frame a)
      ((Crossings.fromRouter y.after).sources plan.source.records) → Batches (Original.bundle frame))
    (later : Errors q)

/-- The conclusion required of `WriterLink.checked_value_bind` for each passing read.
Its fixed proposition is the restriction at this read's address and cycle point.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
def AtValue : Prop :=
  let p := Original.placement frame a time ram widths
  let g := portGeometry frame
  let rp := readPlan g
  let ports := rp.toPortPlan
  let c := readConfig plan.program
  let src := (Crossings.fromRouter y.after).sources plan.source.records
  let hooks := readHooks (geometry := g) plan.program src
  let reads := y.reads plan.program
  let target := slotTarget g y.fields
  ∀ trRead : OracleTranscript (Read.configuredProtocolSpec ports a.logKRam a.logT),
    let rd := (Read.Epoch1.readProtocol c (Original.bundle frame) plan.source.trace rp hooks
      (reads.toInput, target)).eval d trRead
    let r := Read.ConfiguredOutput.native ports rd.2.1
    let report := Composition.MemoryClaims.portReport (config := c) ports rd.2.1
    let v := valueView (geometry := g) plan.program (Original.table frame a) src reads
    let attach := fun values => (⟨reads, target, slotTarget_present g y.fields, rd.2.1, values⟩ :
      MemoryClaims (geometry := g) plan.program (Original.table frame a) src)
    let batch := Batches.applyBatch (Value.recordProtocol _ v) r (PhaseMap.hosted .memoryValue 2)
      (fun u => rest (attach u.2))
    let spec := Value.valueEvaluationProtocolSpec a.logT (Read.writerCount ports)
    let schedule := FreeM.append spec fun _ => q
    (∀ chk ∈ rd.1, chk.holds = true) → rd.2.2 = d → r.p = reads.toInput.p →
    ∀ h : batch.Follows schedule, Checked (batch.run schedule h) rd.2.2
      (r.values = Read.portTrueValues c hooks (plan.source.trace d) d
          reads.toInput.p r.γp r.aRam r.r₄ ∧
        report.endpoints = Read.portEndpoints c hooks d reads.toInput.p report.draws r.aRam r.r₄ ∧
        BaseRestriction frame (p.bit d) (List.ofFn (Fin.append r.aRam r.r₄)))
      (fun _ _ => True)
      (errors (Value.valueEvaluationRoundError a.logT (Read.writerCount ports)) later)

set_option maxHeartbeats 1000000 in
/-- Bind the occupied read to its dependent value continuation on original sheets.
The empty prefix at the root protects every address at the read's existing price.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::draw`,
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
theorem checked_read_bind (runs : ∀ m, (rest m).Follows q) {prog : Program}
    (listed : ListsProgram plan.program.configuration prog a.lowestAddress.toBitVec plan.program.pub)
    (occupied : occupiedFamilies (portGeometry frame) ≠ []) :
    let B := (Original.oracles frame a time).trace d
    let tables := frame.decodeTable d
    let rows := (tables .load).live ++ (tables .store).live
    let cfg := plan.program.configuration
    let keys := fun i : ℕ =>
      let j : Fin (2 ^ a.logT) := Fin.ofNat _ i
      (linkCycleOf cfg (laneRow cfg B a.widths plan.program.pub j)
        (laneBase rows B a.widths plan.program.pub j) (laneParts B a.widths j)).key
    let p := Original.placement frame a time ram widths
    let g := portGeometry frame
    let rp := readPlan g
    let ports := rp.toPortPlan
    let c := readConfig plan.program
    let src := (Crossings.fromRouter y.after).sources plan.source.records
    let hooks := readHooks (geometry := g) plan.program src
    let reads := y.reads plan.program
    let target := slotTarget g y.fields
    let tail := FreeM.append (Value.valueEvaluationProtocolSpec a.logT (Read.writerCount ports))
      fun _ => q
    let schedule := FreeM.append (Read.configuredProtocolSpec ports a.logKRam a.logT) fun _ => tail
    let batches := memory plan.program (Original.table frame a) src p plan.source.trace
      reads y.fields rest
    Protocol.ChunksOneHot a.widths (readFieldTable B) →
    LaneRowsHold cfg a.widths (readFieldTable B) rows plan.program.pub a.lowestAddress.toBitVec →
    (∀ f ∈ occupiedFamilies g, 0 < (tables f).census.live →
      ∀ α b u, TableKeyLinkAt a.logT (tables f) keys α b u) →
    AtValue plan y d rest later →
    batches.Follows schedule ∧
    ∀ h : batches.Follows schedule, Checked (batches.run schedule h) d
      (((EpochReadChecked.configuredClaims c reads.toInput target ports, d) ∈
        Read.configuredInputLanguage c (Original.bundle frame) plan.source.trace ports hooks) ∧
        ∀ x, BasePoint frame (p.bit d) x)
      (fun _ _ => True)
      (errors (Read.configuredRoundError ports a.logKRam a.logT)
        (errors (Value.valueEvaluationRoundError a.logT (Read.writerCount ports)) later)) := by
  intro B tables rows cfg keys p g rp ports c src hooks reads target tail schedule batches
    chunks lanes origin next
  have first := (CrossingRegistration.checked_original_read plan y d listed occupied
    (BaseRestriction.carries frame (p.bit d)) chunks lanes origin).2
  let read := Read.Epoch1.readProtocol c (Original.bundle frame) plan.source.trace rp hooks
    (reads.toInput, target)
  let v := valueView (geometry := g) plan.program (Original.table frame a) src reads
  let attach := fun (u : Read.ConfiguredOutput c ports)
      (values : Value.ValueClaims (valueTables (geometry := g) plan.program (Original.table frame a)
        src)) =>
    (⟨reads, target, slotTarget_present g y.fields, u, values⟩ :
      MemoryClaims (geometry := g) plan.program (Original.table frame a) src)
  let value := fun u : Read.ConfiguredOutput c ports =>
    Batches.applyBatch (Value.recordProtocol _ v) (Read.ConfiguredOutput.native ports u)
      (PhaseMap.hosted .memoryValue 2) (fun z => rest (attach u z.2))
  have valueRuns : ∀ u, (value u).Follows tail :=
    fun u => ⟨q, rfl, fun z => runs (attach u z.2)⟩
  let readCost := Read.configuredRoundError ports a.logKRam a.logT
  let valueCost := errors (Value.valueEvaluationRoundError a.logT (Read.writerCount ports)) later
  refine ⟨⟨tail, rfl, valueRuns⟩, ?_⟩
  intro h
  refine Checked.weaken (CrossingRegistration.checked_step (q := tail) (schedule := schedule)
    read (PhaseMap.hosted .memoryRead 3) value valueRuns h d
    (err := readCost) valueCost (errors readCost valueCost) (fun _ => rfl) first ?_)
    ?_ (fun _ _ ok => ok)
  · intro tr rd passed
    have stable : rd.2.2 = d :=
      EpochReadChecked.read_stable c (Original.bundle frame) plan.source.trace rp hooks
        reads.toInput target d tr
    have point : (Read.ConfiguredOutput.native ports rd.2.1).p = reads.toInput.p :=
      readProtocol_point c (Original.bundle frame) plan.source.trace rp hooks
        (reads.toInput, target) d tr
    exact (next tr passed stable point (valueRuns rd.2.1)).weaken
      (fun values => ⟨stable, values⟩) (fun _ _ ok => ok)
  · exact fun initial => ⟨initial.1, BaseRestriction.initial.mp initial.2⟩

end BinaryJoltQed.Piop.Composition.Epoch1.ReadBase
