import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Position.Native
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.BatchResult
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CycleCharges
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CycleSlice
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.VectorPrice
import BinaryJoltQed.Piop.Memory.Read.Proofs.Assembly
import BinaryJoltQed.Piop.Memory.Read.Proofs.Epoch1.Plan
import BinaryJoltQed.Piop.Memory.Value.Proofs.Record

/-!
# Failed cycle pointers through the checked memory returns

A failing raw cycle indicator selects the residual tree before the link draw.
The crossing, read and value batches can then carry a fixed obligation. Their
actual returns supply the witnesses for that tree when the bytecode continuation
protects all late equations at the returned points.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open scoped ENNReal
open Interactive Interaction OracleComp PFunctor FreeM Verifier Verifier.Transcript
open Integer.Bridge Router.Cycles Ledger Ledger.Epoch1
open Router.Slots (Checked Errors)
open Reduce.Cycles (TableView)
open Reduce.Ports (CheckedPointer occupiedFamilies)
open Reduce.Ports.Epoch1 (placedRows selector)
open Memory.Bytecode.HostComposition (errors)
open CrossingRegistration (Script cycleWeightError)
open BinaryDraws (price)

variable {a : Admitted} {o : ConfiguredOracles a} {v : TableView a o.bundle}
    {p : Placement v} {host : JoinHost a o}

namespace BadCycle

/-- The extension still owed after the crossing weights. It uses the returned
cycle result, including the original router output and the sampled scales. -/
def LateFor (s : CycleSource host p) (y : CycleResult host s.links p) (d : o.bundle.Data) : Prop :=
  ∃ claims : MemoryClaims (geometry := portGeometry p.frame) s.native v
      ((Crossings.fromRouter y.after).sources s.records),
    CycleSlice.AllLate (y.ports s.records claims) (placedRows p.frame (p.bit d))

/-- Check only the cycle indicators of occupied tables, on the original bits. -/
def Valid {B : OracleBundle} {view : TableView a B} (p : Placement view) (d : B.Data) : Prop :=
  ∀ f ∈ occupiedFamilies (portGeometry p.frame), ∀ g,
    CheckedPointer (bits := p.frame.logT) (placedRows p.frame (p.bit d) f g).cycleAux
      (selector (.ofPlaced p.frame) f g)

private theorem carry {B : OracleBundle} {X : Type} {spec : OracleProtocolSpec}
    [Choreo.HasUniformChallenges spec] (s : Script B B X spec) (d : B.Data)
    (pending : Prop) (cost : Errors spec) :
    Checked s d pending (fun _ _ => pending) cost :=
  ⟨HostProofs.staticTree fun _ accepted => accepted.2⟩

end BadCycle

open BadCycle (LateFor)

set_option maxHeartbeats 1000000 in
/-- Use the failure tree in place of the semantic cycle tree. The post-batch
draw retains its ordinary price, even when the reservation is idle.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
theorem Native.bad_cycle_run (plan : Native o p) (stmt : plan.host.Statement)
    (d : o.bundle.Data) (bad : ¬ BadCycle.Valid p d) :
    Checked (plan.source.run stmt) d False (LateFor plan.source)
      (cycleWeightError plan.source (nodeError (phaseLoss plan.cycleProjection.linkGroups))) := by
  let s := plan.source
  let h := plan.host
  have batch := plan.checked_cycle_failure plan.cycle_dimensions stmt d bad
  unfold CycleSource.run
  refine Router.Slots.Checked.bind_evaluated
    (q := FreeM.append h.afterBatchSpec fun _ => OracleProtocolSpec.done)
    (cost := errors (q := OracleProtocolSpec.done) (CrossingWeight.after_error h) (fun _ => 0))
    batch ?_
  intro tr _
  let result := ((h.runWith s.checkedBatch stmt).eval d tr).2
  let out := (keyBatch h s.links).toBatch.result result.1
  have kept : result.2 = d := (s.runWith_shape stmt d tr).1
  let pending := ∃ y : CycleResult h s.links p, y.result = result.1 ∧ LateFor s y d
  refine Router.Slots.Checked.bind_evaluated (q := OracleProtocolSpec.done)
    (cost := fun _ => 0)
    (BadCycle.carry (h.afterBatch out) result.2 pending (CrossingWeight.after_error h)) ?_
  intro u passed
  let post := ((h.afterBatch out).eval result.2 u).2
  have datum : post.2 = d := (CrossingWeight.after_facts out result.2 u passed).2.1.trans kept
  have witness (y : CycleResult h s.links p) (late : LateFor s y post.2)
      (same : y.result = result.1) : pending :=
    ⟨y, same, (congrArg (LateFor s y) datum).mp late⟩
  exact ⟨.done fun failed accepted => failed (witness _ accepted.2 rfl)⟩

namespace BadCycle

section Read

open Protocol Sumcheck Memory.Read Memory.Read.Epoch1

-- Compare only the returned oracle data. In particular the presence check
-- and the epoch-1 terminal check remain part of the script being certified.
private theorem same_bind {I J O : OracleBundle} {X Y : Type} {s t : OracleProtocolSpec}
    {first : Script I J X s} {left right : X → Script J O Y t}
    {d : I.Data} {tr : OracleTranscript (FreeM.append s fun _ => t)}
    (same : ∀ x data u, ((left x).eval data u).2.2 = ((right x).eval data u).2.2) :
    ((first.bind left).eval d tr).2.2 = ((first.bind right).eval d tr).2.2 := by
  rw [← Generic.Transcript.append_split s (fun _ => t) tr, Choreo.eval_bind, Choreo.eval_bind]
  exact same _ _ _

open private Memory.Read.mapped_rounds Memory.Read.native_certificate from
  BinaryJoltQed.Piop.Memory.Read.Proofs.Assembly
open private Memory.Read.sendValues_certificate from
  BinaryJoltQed.Piop.Memory.Read.Proofs.Report

private theorem stable_bind {I J O : OracleBundle} {X Y : Type} {s t : OracleProtocolSpec}
    {first : Script I J X s} {next : X → Script J O Y t}
    {d : I.Data} {mid : J.Data} {out : O.Data}
    {tr : OracleTranscript (FreeM.append s fun _ => t)}
    (kept : ∀ u, (first.eval d u).2.2 = mid)
    (later : ∀ x u, ((next x).eval mid u).2.2 = out) :
    ((first.bind next).eval d tr).2.2 = out := by
  rw [← Generic.Transcript.append_split s (fun _ => t) tr, Choreo.eval_bind]
  simp only [kept, later]

private theorem trivialCarry : CarriesThroughRounds (fun _ => True) :=
  ⟨fun _ _ _ => trivial, fun _ h => (h trivial).elim⟩

set_option maxHeartbeats 800000 in
private theorem nonempty_read (c : ReadConfig) (B : OracleBundle) (bits : B.Data → ReadBits c)
    (family : PortFamily) (rest : PortPlan) (hooks : PortHooks c B (family :: rest))
    (input : ReadInput c × Option F128) (d : B.Data)
    (tr : OracleTranscript (Memory.Read.configuredProtocolSpec (family :: rest) c.logKRam c.logT)) :
    ((checkedPortProtocol c B bits family rest hooks input).eval d tr).2.2 = d := by
  let plan := family :: rest
  let _ := comparisonsUniformChallenges (portComparisons plan)
  let _ := messagesUniformChallenges (endpointCount plan)
  let memory : Fin (memoryReads plan) → F128 := fun _ => input.2.getD 0
  obtain ⟨τ, tail⟩ := tr
  unfold checkedPortProtocol
  erw [Choreo.eval.eq_6]
  refine stable_bind (I := B) (J := B) (O := B) (d := d) (mid := d) (tr := tail)
    (X := ComparisonOutcome (portComparisons plan)) (s := comparisonsProtocolSpec (portComparisons plan))
    (t := afterComparisonsProtocolSpec plan c.logKRam c.logT)
    (comparisons_step c hooks bits d input.1 memory (fun _ => True) τ).stable ?_
  rintro outcome ⟨protection, β, body⟩
  erw [Choreo.eval.eq_6, Choreo.eval_check, Choreo.eval.eq_6]
  let x := outputPoint (portComparisons plan) τ
  let γ := registerCoefficients (portComparisons plan) τ outcome
  let draws : PortDraws c.logKRam plan := (outcome, protection)
  refine stable_bind (I := B) (J := MemberTables B) (O := B) (d := d)
    (mid := fun _ => d) (tr := body)
    (X := F128 × (Fin 3 → F128) × RoundPoints c)
    (s := cubicCodec.sumcheckProtocolSpec (c.logKRam + c.logT))
    (t := readValuesProtocolSpec plan) ?_ ?_
  · exact (Memory.Read.mapped_rounds c B bits d input.1 (fun _ => True) hooks x γ
      draws β _ trivialCarry).stable
  rintro ⟨s, weights, fixed⟩ ⟨a, b, e, f, g, h, i, endpoints⟩
  iterate 7 erw [Choreo.eval.eq_3]
  refine stable_bind (I := MemberTables B) (J := B) (O := B) (d := fun _ => d)
    (mid := d) (tr := endpoints) (X := Fin (endpointCount plan) → F128)
    (s := messagesProtocolSpec (endpointCount plan)) (t := OracleProtocolSpec.done) ?_ ?_
  · intro u
    erw [Choreo.eval_mapBundle]
    exact (Memory.Read.sendValues_certificate B d (endpointCount plan) _ True).stable u
  rintro _ ⟨⟩
  rfl

set_option maxHeartbeats 600000 in
/-- The checked read preserves the commitment on every transcript. -/
theorem read_data (c : ReadConfig) (B : OracleBundle) (bits : B.Data → ReadBits c)
    (plan : ReadPlan) (hooks : PortHooks c B plan.toPortPlan)
    (input : ReadInput c × Option F128) (d : B.Data)
    (tr : OracleTranscript (Memory.Read.configuredProtocolSpec plan.toPortPlan c.logKRam c.logT)) :
    ((readProtocol c B bits plan hooks input).eval d tr).2.2 = d := by
  cases plan with
  | nil =>
    refine Eq.trans (b := ((Memory.Read.nativeProtocol c B bits input.1).eval d tr).2.2) ?_
      ((Memory.Read.native_certificate c B bits d input.1 (fun _ => True) hooks trivialCarry).stable tr)
    obtain ⟨τγ, γp, β, body⟩ := tr
    rw [readProtocol]
    unfold Memory.Read.nativeProtocol
    erw [Choreo.eval.eq_6, Choreo.eval.eq_6, Choreo.eval_check, Choreo.eval.eq_6,
      Choreo.eval.eq_6, Choreo.eval.eq_6, Choreo.eval.eq_6]
    refine same_bind (I := B) (J := MemberTables B) (O := B) (d := d) (tr := body)
      (X := F128 × (Fin 3 → F128) × RoundPoints c)
      (s := cubicCodec.sumcheckProtocolSpec (c.logKRam + c.logT))
      (t := Memory.Read.valuesProtocolSpec) ?_
    rintro _ _ ⟨_, _, _, _, _, _, _, ⟨⟩⟩
    rfl
  | cons family rest =>
    exact nonempty_read c B bits family.toPort (ReadPlan.toPortPlan rest) hooks input d tr

end Read

open private CrossingRegistration.bytecodeMoves CrossingRegistration.finishMoves
  CrossingRegistration.finish_follows CrossingRegistration.memoryMoves from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule
open private CrossingRegistration.checked_step from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.StagedBind

/-- The schedule that remains after the read and value batches. -/
def remaining (s : CycleSource host p) : Moves :=
  (CrossingRegistration.bytecodeMoves s.native p.frame).followedBy
    (CrossingRegistration.finishMoves s.native p)

variable (s : CycleSource host p) (absent : p.frame.placement.integer.isSome = false)
    (access : Openings.ColumnAccess v) (y : CycleResult host s.links p)

/-- The continuation of `withoutInteger` on the original sheets. -/
def afterMemory (claims : MemoryClaims (geometry := portGeometry p.frame) s.native v
    ((Crossings.fromRouter y.after).sources s.records)) : Batches o.bundle :=
  s.withBytecode y claims [] fun output =>
    s.finish y claims output.address
      (fun present => False.elim (Bool.false_ne_true (absent.symm.trans present)))
      output.ports.draws output.ports.point output.ports.fields (.original access)

private theorem after_follows (claims : MemoryClaims (geometry := portGeometry p.frame) s.native v
    ((Crossings.fromRouter y.after).sources s.records)) :
    (afterMemory s absent access y claims).Follows (remaining s).spec := by
  unfold afterMemory remaining
  refine Batches.follows_step rfl fun output => ?_
  exact CrossingRegistration.finish_follows (source := s) (absent := absent) (access := access)
    (cycle := y) claims output
    (fun present => False.elim (Bool.false_ne_true (absent.symm.trans present)))

/-- The suffix must protect all late choices for these particular earlier
points. Both guard lists and both data equalities are available to its proof.
The value transcript is evaluated on the actual read return. -/
def AtMemory (d : o.bundle.Data) (cost : Errors (remaining s).spec) : Prop :=
  let g := portGeometry p.frame
  let plan := (readPlan g).toPortPlan
  let sources := (Crossings.fromRouter y.after).sources s.records
  let reads := y.reads s.native
  let target := slotTarget g y.fields
  ∀ (trRead : OracleTranscript (Memory.Read.configuredProtocolSpec plan a.logKRam a.logT))
    (trValue : OracleTranscript (Memory.Value.valueEvaluationProtocolSpec a.logT
      (Memory.Read.writerCount plan))),
    let rd := (Memory.Read.Epoch1.readProtocol (readConfig s.native) o.bundle s.trace
      (readPlan g) (readHooks (geometry := g) s.native sources) (reads.toInput, target)).eval
        d trRead
    let values := (Memory.Value.recordProtocol _
      (valueView (geometry := g) s.native v sources reads)
      (Memory.Read.ConfiguredOutput.native plan rd.2.1)).eval rd.2.2 trValue
    let claims : MemoryClaims (geometry := g) s.native v sources :=
      ⟨reads, target, slotTarget_present g y.fields, rd.2.1, values.2.1.2⟩
    (∀ chk ∈ rd.1, chk.holds = true) → rd.2.2 = d →
    (∀ chk ∈ values.1, chk.holds = true) → values.2.2 = d →
    letI : Choreo.HasUniformChallenges (remaining s).spec := ⟨(remaining s).uniform⟩
    Checked ((afterMemory s absent access y claims).run (remaining s).spec
      (after_follows s absent access y claims)) d
      (CycleSlice.AllLate (y.ports s.records claims) (placedRows p.frame (p.bit d)))
      (fun _ _ => True) cost

set_option maxHeartbeats 1200000 in
/-- Transport the failure obligation through the two memory batches. Their
guards gate the continuation even though their semantic trees are unnecessary
on this branch.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
theorem memory_checked (d : o.bundle.Data)
    (readCost : Errors (Memory.Read.configuredProtocolSpec
      (readPlan (portGeometry p.frame)).toPortPlan a.logKRam a.logT))
    (valueCost : Errors (Memory.Value.valueEvaluationProtocolSpec a.logT
      (Memory.Read.writerCount (readPlan (portGeometry p.frame)).toPortPlan)))
    (cost : Errors (remaining s).spec)
    (next : AtMemory s absent access y d cost) :
    let suffix := CrossingRegistration.memoryMoves s.native p
    ∀ h : (withoutInteger s absent access y).Follows suffix.spec,
    letI : Choreo.HasUniformChallenges suffix.spec := ⟨suffix.uniform⟩
    Checked ((withoutInteger s absent access y).run suffix.spec h) d
      (LateFor s y d) (fun _ _ => True) (errors readCost (errors valueCost cost)) := by
  intro suffix h
  let _ : Choreo.HasUniformChallenges suffix.spec := ⟨suffix.uniform⟩
  let tail := remaining s
  let _ : Choreo.HasUniformChallenges tail.spec := ⟨tail.uniform⟩
  let g := portGeometry p.frame
  let plan := (readPlan g).toPortPlan
  let sources := (Crossings.fromRouter y.after).sources s.records
  let reads := y.reads s.native
  let target := slotTarget g y.fields
  let hooks := readHooks (geometry := g) s.native sources
  let read := Memory.Read.Epoch1.readProtocol (readConfig s.native) o.bundle s.trace
    (readPlan g) hooks (reads.toInput, target)
  let view := valueView (geometry := g) s.native v sources reads
  let value := fun r : Memory.Read.ConfiguredOutput (readConfig s.native) plan =>
    Memory.Value.recordProtocol _ view (Memory.Read.ConfiguredOutput.native plan r)
  let claim := fun (r : Memory.Read.ConfiguredOutput (readConfig s.native) plan)
      (z : Memory.Read.ReadOutput (readConfig s.native) ×
        Memory.Value.ValueClaims (valueTables (geometry := g) s.native v sources)) =>
    (⟨reads, target, slotTarget_present g y.fields, r, z.2⟩ :
      MemoryClaims (geometry := g) s.native v sources)
  let rest := fun r => Batches.step (value r) (PhaseMap.hosted .memoryValue 2)
    (fun z => afterMemory s absent access y (claim r z))
  let q := FreeM.append (Memory.Value.valueEvaluationProtocolSpec a.logT
    (Memory.Read.writerCount plan)) fun _ => tail.spec
  have runs : ∀ r, (rest r).Follows q := fun r =>
    ⟨tail.spec, rfl, fun z => after_follows s absent access y (claim r z)⟩
  refine CrossingRegistration.checked_step (q := q) (schedule := suffix.spec)
    read (PhaseMap.hosted .memoryRead 3) rest runs h d
    (err := readCost) (errors valueCost cost) (errors readCost (errors valueCost cost))
    (fun _ => rfl) (carry read d (LateFor s y d) readCost) ?_
  intro trRead rd readOk
  have kept : rd.2.2 = d := read_data (readConfig s.native) o.bundle s.trace
    (readPlan g) hooks (reads.toInput, target) d trRead
  refine CrossingRegistration.checked_step (q := tail.spec) (schedule := q)
    (value rd.2.1) (PhaseMap.hosted .memoryValue 2)
    (fun z => afterMemory s absent access y (claim rd.2.1 z))
    (fun z => after_follows s absent access y (claim rd.2.1 z))
    (runs rd.2.1) rd.2.2 (err := valueCost) cost (errors valueCost cost)
    (fun _ => rfl) (carry (value rd.2.1) rd.2.2 (LateFor s y d) valueCost) ?_
  intro trValue values valueOk
  have same : values.2.2 = d := (Memory.Value.record_evaluation_keeps_record _ _ view
    (Memory.Read.ConfiguredOutput.native plan rd.2.1) rd.2.2 trValue).2.2.1.trans kept
  rw [same]
  exact (next trRead trValue readOk kept valueOk same).weaken
    (fun all => ⟨claim rd.2.1 values.2.1, all⟩) (fun _ _ h => h)

section Prices

open BinaryDraws (indexed prefixPrice)
open private BinaryDraws.charge from BinaryJoltQed.Piop.Composition.Proofs.Reduction.Prices
open private countReadTail countVector from
  BinaryJoltQed.Piop.Composition.Proofs.Position.Native

-- The read draws are products. Their position depends only on the number
-- of challenges, so no conversion to a field vector is needed.
private theorem indexed_count {first : OracleProtocolSpec} {n : ℕ}
    (count : Count first n) (t : OracleProtocolSpec) (f : ℕ → ℝ≥0∞) :
    indexed (first.append fun _ => t) f =
      errors (indexed first f) (indexed t (fun i => f (n + i))) := by
  induction count generalizing f with
  | done =>
    exact congrArg (indexed t (A := ℝ≥0∞)) (funext fun i => congrArg f (Nat.zero_add i).symm)
  | @message X _ rest k _ ih =>
    funext c
    rcases c with ⟨_ | ⟨x, child⟩, h⟩
    · exact nomatch h
    · have step := congrFun (ih x (fun i => f (0 + i))) ⟨child, h⟩
      have shift : (fun i => f (0 + (k + i))) = (fun i => f (k + i)) :=
        funext fun i => congrArg f (Nat.zero_add _)
      exact step.trans (congrArg (fun g =>
        errors (indexed (rest x) (fun i => f (0 + i))) (indexed t g) ⟨child, h⟩) shift)
  | @oracle X _ I rest k _ ih =>
    funext c
    rcases c with ⟨_ | ⟨⟨⟩, child⟩, h⟩
    · exact nomatch h
    · have step := congrFun (ih (fun i => f (0 + i))) ⟨child, h⟩
      have shift : (fun i => f (0 + (k + i))) = (fun i => f (k + i)) :=
        funext fun i => congrArg f (Nat.zero_add _)
      exact step.trans (congrArg (fun g =>
        errors (indexed rest (fun i => f (0 + i))) (indexed t g) ⟨child, h⟩) shift)
  | @challenge X _ rest k _ ih =>
    funext c
    rcases c with ⟨⟨⟩ | ⟨⟨⟩, child⟩, h⟩
    · rfl
    · have step := congrFun (ih (fun i => f (1 + i))) ⟨child, h⟩
      have shift : (fun i => f (1 + (k + i))) = (fun i => f (1 + k + i)) :=
        funext fun i => congrArg f (Nat.add_assoc 1 k i).symm
      exact step.trans (congrArg (fun g =>
        errors (indexed rest (fun i => f (1 + i))) (indexed t g) ⟨child, h⟩) shift)

private theorem split_price {first : OracleProtocolSpec} {n : ℕ}
    (count : Count first n) (t : OracleProtocolSpec) (rows : List (ℕ × Ledger.Epoch1.Node)) :
    price (s := first.append fun _ => t) rows =
      errors (price (s := first) rows) (price (s := t) (rows.drop n)) := by
  have eq := indexed_count count t (BinaryDraws.charge rows rows.length)
  have shift : indexed t (fun i => BinaryDraws.charge rows rows.length (n + i)) =
      price (s := t) (rows.drop n) := by
    funext c
    simp only [indexed, price, prefixPrice, BinaryDraws.charge, List.take_length,
      List.getElem?_drop]
  rw [shift] at eq
  exact eq

private theorem read_count (plan : Memory.Read.Epoch1.ReadPlan) (ram cycles : ℕ) :
    Count (Memory.Read.configuredProtocolSpec plan.toPortPlan ram cycles)
      (3 + (ram + cycles)) := by
  unfold Memory.Read.configuredProtocolSpec
  rw [Memory.Read.Epoch1.portComparisons_toPortPlan, Memory.Read.OutputDraw]
  rw [show 3 = 1 + (1 + 1) by rfl, Nat.add_assoc, Nat.add_assoc]
  exact Count.challenge (countReadTail plan.toPortPlan ram cycles)

private theorem value_count (cycles writers : ℕ) :
    Count (Memory.Value.valueEvaluationProtocolSpec cycles writers) (2 + cycles) := by
  have values : Count (Memory.Value.valuesProtocolSpec writers) 0 := by
    iterate 5 refine Count.message fun _ => ?_
    exact Count.done
  rw [show 2 = 1 + 1 by rfl, Nat.add_assoc]
  exact countVector (by decide : 0 < 2) (countVector (by decide : 0 < 2)
    ((Count.sumcheck Memory.Value.quarticCodec cycles).append values))

/-- The two read-side offsets are independent of occupancy. The store
reservation changes the writer message, which consumes no challenge row. -/
theorem memory_price (rows : List (ℕ × Ledger.Epoch1.Node)) :
    let plan := readPlan (portGeometry p.frame)
    let rd := Memory.Read.configuredProtocolSpec plan.toPortPlan a.logKRam a.logT
    let val := Memory.Value.valueEvaluationProtocolSpec a.logT
      (Memory.Read.writerCount plan.toPortPlan)
    let later := rows.drop (3 + (a.logKRam + a.logT))
    price (s := (CrossingRegistration.memoryMoves s.native p).spec) rows =
      errors (price (s := rd) rows) (errors (price (s := val) later)
        (price (s := (remaining s).spec) (later.drop (2 + a.logT)))) := by
  intro plan rd val later
  have first := split_price (read_count plan a.logKRam a.logT)
    (val.append fun _ => (remaining s).spec) rows
  have second := split_price (value_count a.logT (Memory.Read.writerCount plan.toPortPlan))
    (remaining s).spec later
  exact first.trans (congrArg (fun f => errors (price (s := rd) rows) f) second)

end Prices

end BadCycle

namespace CrossingRegistration

open private cycleMoves memoryMoves from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule
open private checked_step cycle_coverage from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.StagedBind
open private cycle_data from BinaryJoltQed.Piop.Composition.Proofs.Reduction.CheckedOuter

set_option maxHeartbeats 1200000 in
/-- Alternative to the ordinary staged tree when the original cycle indicators
fail. The choice depends only on the committed datum. The same single cycle
price includes the link, rounds and crossing vector. The bytecode tree starts
at the first unread row after both memory batches.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`,
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
theorem bad_cycle_staged (plan : Native o p) (stmt : plan.host.Statement)
    (access : Openings.ColumnAccess v) (d : o.bundle.Data) (bad : ¬ BadCycle.Valid p d)
    (rows : List (ℕ × Ledger.Epoch1.Node)) :
    let later := rows.drop (3 + (a.logKRam + a.logT))
    let cost := price (s := (BadCycle.remaining plan.source).spec) (later.drop (2 + a.logT))
    let rest := withoutInteger plan.source plan.absent access
    let suffix := memoryMoves plan.program p
    let tail := (cycleMoves a.logT (families p.frame)).followedBy suffix
    let prices := native_staged_prices plan rows plan rfl access
    (∀ tr : OracleTranscript plan.source.checkedSpec,
      let r := (plan.source.run stmt).eval d tr
      let y := r.2.1
      (∀ chk ∈ r.1, chk.holds = true) → r.2.2 = d →
      plan.host.otherCounts y.after.output y.after.outcome = plan.host.advice y.after.output →
      (plan.host.crossingPrefix y.after).map (fun entry => (entry.ram, entry.alpha)) =
        plan.host.registered.ram.map
          (fun g => (g, plan.host.scalarAlpha y.after.output.linked.statement)) →
      BadCycle.AtMemory plan.source plan.absent access y d cost) →
    letI : Choreo.HasUniformChallenges tail.spec := ⟨tail.uniform⟩
    Checked ((plan.source.staged stmt rest).run tail.spec (prices.2.1 stmt)) d False
      (fun _ _ => True) (price (cycleRows (checkedCycleEvents plan.cycleProjection) ++ rows)) := by
  intro later cost rest suffix tail prices next
  let _ : Choreo.HasUniformChallenges suffix.spec := ⟨suffix.uniform⟩
  let _ : Choreo.HasUniformChallenges tail.spec := ⟨tail.uniform⟩
  refine checked_step (q := suffix.spec) (schedule := tail.spec)
    (plan.source.run stmt) plan.source.checkedPhases rest prices.1 (prices.2.1 stmt) d
    (mid := LateFor plan.source)
    (err := cycleWeightError plan.source (nodeError (phaseLoss plan.cycleProjection.linkGroups)))
    (price rows) (price (cycleRows (checkedCycleEvents plan.cycleProjection) ++ rows))
    prices.2.2.2 (plan.bad_cycle_run stmt d bad) ?_
  intro tr r ok
  have kept : r.2.2 = d := cycle_data plan.source stmt d tr
  have continuation := next tr ok kept (cycle_coverage plan.source stmt d tr ok rfl)
    (plan.host.crossingPrefix_ram r.2.1.after)
  have split : price (s := suffix.spec) rows =
      errors (price (s := Memory.Read.configuredProtocolSpec
        (readPlan (portGeometry p.frame)).toPortPlan a.logKRam a.logT) rows)
        (errors (price (s := Memory.Value.valueEvaluationProtocolSpec a.logT
          (Memory.Read.writerCount (readPlan (portGeometry p.frame)).toPortPlan)) later) cost) :=
    BadCycle.memory_price plan.source rows
  rw [kept]
  refine (congrArg (fun err : Errors suffix.spec =>
    Checked ((rest r.2.1).run suffix.spec (prices.1 r.2.1)) d
      (LateFor plan.source r.2.1 d) (fun _ _ => True) err) split).mpr ?_
  exact BadCycle.memory_checked plan.source plan.absent access r.2.1 d
    (price rows) (price later) cost continuation (prices.1 r.2.1)

end CrossingRegistration

end BinaryJoltQed.Piop.Composition.Epoch1
