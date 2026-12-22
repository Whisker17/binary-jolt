import BinaryJoltQed.Piop.Composition.Proofs.Reduction.BytecodeFinish
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.MaskedStores
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.OccupiedWeights

/-!
# Crossing weights before store padding is known

Only the rank interpretation uses the mask. The two cycle sums, the combined
claim and the retained opening witnesses all refer to the original commitment.
The read return supplies the word-bit point for the pending table targets.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript
open Integer.Bridge Router.Cycles
open Reduce.Cycles (TableView CanonicalClaimsHold sheetZero AddedColumnClaim)
open Reduce.Ports (StraddleFamily occupiedFamilies vertexIndex)
open Reduce.Ports.Epoch1 (Geometry RanksDecode Draws placedRows parameters kinds selector
  linkTableMember linkTable_eq linkCount_eq)

variable {a : Admitted} {o : ConfiguredOracles a} {host : JoinHost a o}
    {view : TableView a o.bundle} {p : Placement view}

namespace CrossingRegistration

variable (source : CycleSource host p)

/-- Interpret both pointer arrays against the actual decoder, with no constraint
on the inactive store increments of the physical table. -/
def LiveRanks (data : o.bundle.Data) : Prop :=
  ∀ f ∈ occupiedFamilies (portGeometry p.frame),
    RanksDecode (.ofPlaced p.frame) f (MaskedStores.mask (placedRows p.frame (p.bit data)) f)
      (source.tables data f).table.row

/-- The state retained across the crossing draw. The earlier providers occupy
the same prefix, and the pending targets use the same linked statement. -/
def LiveKeep (r : (keyBatch host source.links).batch.Out) (data : o.bundle.Data) : Prop :=
  let k := keyBatch host source.links
  let out := k.joinOutput r
  let reg := host.registered
  let off := ((reg.integer.toList ++ reg.products ++ reg.bigint.toList).map
    Join.Provider.outputCount).sum
  let slot := host.native.batch.outputSlotPoint (host.nativeOut out)
  (out, data) ∈ host.openingClaims ∧
    (reg.joins = true → (List.ofFn out.values).take off =
      (reg.honestOutputs data (host.bitPoint out) (host.cyclePoint out)).take off) ∧
    (k.crossing r).cells = (source.links.openingAt out.linked out.point data).cells ∧
    source.pending slot out.linked.links data ∧ Route source data ∧ LiveRanks source data

/-- Only the combined equation survives at the sampled scales. -/
def LivePost (y : CycleResult host source.links p) (data : o.bundle.Data) : Prop :=
  LiveKeep source y.result data ∧ CrossingWeight.Combined source y.result data y.after.betas

end CrossingRegistration

namespace CrossingWeight

open JoinHost (CrossingInput)
open CrossingRegistration (LiveRanks)
open BinaryJoltQed.Records.PublicTiles (cubeWeight)
open private routed_sum atBit_push key_sum key_count family_at cast_weights lists_iff from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.PhysicalWeights

variable (source : CycleSource host p) (r : (keyBatch host source.links).batch.Out)
    (d : o.bundle.Data)

private theorem live_trace_weight_row (route : Route source d) (ranks : LiveRanks source d)
    (c : CrossingInput o.bundle) (mem : c.crossing ∈ host.registered.crossings)
    (bit : c.bitPoint = host.bitPoint ((keyBatch host source.links).joinOutput r)) :
    let out := (keyBatch host source.links).joinOutput r
    (rowSums source r d c.crossing.family c).2 =
      Integer.multilinearAt (host.cyclePoint out) (Join.atBit a.logT (host.bitPoint out)
        (c.crossing.table.push c.crossing.weight)) := by
  intro out
  obtain ⟨size, fits⟩ := registered_size source c.crossing mem
  have occupied : c.crossing.family ∈ occupiedFamilies (Geometry.ofPlaced p.frame).ports := by
    rw [← source.layout.1]
    exact List.mem_map.mpr ⟨_, mem, rfl⟩
  have push := routed_sum fits (ranks _ occupied) c.crossing.table size
    (route _ mem) c.traceWeight p.trace (host.cyclePoint out)
  refine Eq.trans ?_ (Eq.trans push ?_)
  · dsimp only [rowSums]
    refine Finset.sum_congr rfl fun g _ => ?_
    by_cases live : vertexIndex g < c.crossing.table.live
    · have inside := live.trans_eq size
      have sel : selector (.ofPlaced p.frame) c.crossing.family g = 1 := by
        simp [selector, Reduce.Ports.bitValue, inside]
      rewrite [sel, one_mul]
      rfl
    · simp only [CrossingInput.traceWeight, ite_eq_right live, zero_mul, mul_zero]
  · change c.bitPoint = host.bitPoint out at bit
    rw [← bit]
    unfold Integer.multilinearAt
    exact Finset.sum_congr rfl fun j _ =>
      congrArg (fun y => cubeWeight (host.cyclePoint out) j.val * y) (atBit_push c a.logT j).symm

private theorem live_key_weight_row (ranks : LiveRanks source d)
    (c : CrossingInput o.bundle) (mem : c.crossing ∈ host.registered.crossings)
    (i : Fin (straddleFamilies host.load host.store).length)
    (family : (occupiedFamilies (portGeometry p.frame)).getD i.val .load = c.crossing.family) :
    let out := (keyBatch host source.links).joinOutput r
    (rowSums source r d c.crossing.family c).1 =
      (source.links.openingAt out.linked out.point d).weights i := by
  intro out
  let keys := keyOutput host (geometry := .ofPlaced p.frame)
    (matchesGeometry_of_families host source.families) source.links r
  let draws := List.ofFn keys.links.draws
  have occupied : c.crossing.family ∈ occupiedFamilies (Geometry.ofPlaced p.frame).ports := by
    rw [← source.layout.1]
    exact List.mem_map.mpr ⟨_, mem, rfl⟩
  have push := key_sum (registered_size source _ mem).2 (ranks _ occupied)
    (keyPoint (portGeometry p.frame) draws c.crossing.family) p.trace (host.cyclePoint out)
  refine push.trans ?_
  rw [(source.output_points out).2.1]
  let table := fun f => source.tables d f
  change _ = Straddle.tableValue (fun j : Fin (2 ^ a.logT) =>
    let t := table ((occupiedFamilies (portGeometry p.frame)).getD i.val .load)
    Straddle.pushWeight t.table.records (cubeWeight (t.point draws)) j.val) out.point
  rw [family]
  rfl

private theorem live_selected_pair (route : Route source d) (ranks : LiveRanks source d)
    (i : ℕ) (hi : i < host.registered.crossings.length) :
    let batch := keyBatch host source.links
    let out := batch.joinOutput r
    let z := batch.crossing r
    let want := source.links.openingAt out.linked out.point d
    let g := host.registered.crossings[i]
    let weights := host.registered.crossingWeights (List.ofFn out.values)
    let honest := host.registered.crossingWeights
      (host.registered.honestOutputs d (host.bitPoint out) (host.cyclePoint out))
    let c : CrossingInput o.bundle :=
      ⟨g, 0, weights.getD i 0, host.scalarAlpha out.linked.statement, host.bitPoint out⟩
    reported source r g.family c = rowSums source r d g.family c ↔
      (List.ofFn z.weights).getD i 0 = (List.ofFn want.weights).getD i 0 ∧
      weights.getD i 0 = honest.getD i 0 := by
  intro batch out z want g weights honest c
  have mem : c.crossing ∈ host.registered.crossings := List.getElem_mem hi
  obtain ⟨_, index, family⟩ := family_at source i hi
  let j : Fin (straddleFamilies host.load host.store).length :=
    ⟨i, hi.trans_eq (key_count source).symm⟩
  have key : (rowSums source r d g.family c).1 = (List.ofFn want.weights).getD i 0 := by
    have bound : i < (List.ofFn want.weights).length := by rw [List.length_ofFn]; exact j.isLt
    rw [List.getD_eq_getElem _ _ bound, List.getElem_ofFn]
    exact live_key_weight_row source r d ranks c mem j family
  have trace : (rowSums source r d g.family c).2 = honest.getD i 0 := by
    unfold honest
    rw [Join.Registered.crossingWeights_honest, List.getD_eq_getElem _ _ (by
      rw [List.length_map]; exact hi), List.getElem_map]
    exact live_trace_weight_row source r d route ranks c mem rfl
  have report : (reported source r g.family c).1 = (List.ofFn z.weights).getD i 0 := by
    change (occupiedFamilies (portGeometry p.frame)).idxOf g.family = i at index
    let fit := matchesGeometry_of_families host (geometry := .ofPlaced p.frame) source.families
    change (List.ofFn (cast (congrArg₂ StraddleOpening fit.load fit.store) z).weights).getD
      ((occupiedFamilies (portGeometry p.frame)).idxOf g.family) 0 = _
    rw [cast_weights fit.load fit.store z, index]
  rw [Prod.ext_iff, key, trace, report]
  rfl

/-- In registration order, the separate claims recover exactly the key weights
and the unscaled crossing suffix. No condition on the earlier providers is needed.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::Straddles::bind` -/
theorem live_separate_iff (route : Route source d) (ranks : LiveRanks source d) :
    let batch := keyBatch host source.links
    let out := batch.joinOutput r
    (Separate source r d ↔
      (batch.crossing r).weights = (source.links.openingAt out.linked out.point d).weights ∧
      host.registered.crossingWeights (List.ofFn out.values) =
        host.registered.crossingWeights
          (host.registered.honestOutputs d (host.bitPoint out) (host.cyclePoint out))) := by
  intro batch out
  let n := host.registered.crossings.length
  have keys (z : StraddleOpening host.load host.store) :
      (List.ofFn z.weights).length = n := List.length_ofFn.trans (key_count source)
  have suffix : (host.registered.crossingWeights
      (host.registered.honestOutputs d (host.bitPoint out) (host.cyclePoint out))).length = n := by
    rw [Join.Registered.crossingWeights_honest, List.length_map]
  let z := batch.crossing r
  let want := source.links.openingAt out.linked out.point d
  have fields : z.weights = want.weights ↔
      List.ofFn z.weights = List.ofFn want.weights := List.ofFn_injective.eq_iff.symm
  rw [fields, lists_iff (keys z) (keys want),
    lists_iff (host.registered.crossingWeights_length out.values) suffix]
  constructor
  · intro separate
    have both (i : ℕ) (hi : i < n) :=
      (live_selected_pair source r d route ranks i hi).mp
        (separate _ (List.mem_filter.mp (family_at source i hi).1).2 _
          (selected_index source out i hi))
    exact ⟨fun i hi => (both i hi).1, fun i hi => (both i hi).2⟩
  · rintro ⟨weights, traces⟩
    dsimp only [Separate]
    intro f active c selected
    have occupied : f ∈ occupiedFamilies (Geometry.ofPlaced p.frame).ports :=
      List.mem_filter.mpr ⟨by cases f <;> simp, active⟩
    rw [← source.layout.1] at occupied
    obtain ⟨g, mem, rfl⟩ := List.mem_map.mp occupied
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp mem
    have found := selected_index source out i hi
    have same := Option.some.inj (selected.symm.trans found)
    subst c
    exact (live_selected_pair source r d route ranks i hi).mpr ⟨weights i hi, traces i hi⟩

end CrossingWeight

namespace CrossingRegistration

/-- Recover the configured output on the evaluated batch before sampling beta.
This implication needs neither passing checks nor claims about a later return. -/
theorem live_recovers_configured (source : CycleSource host p) (stmt : host.Statement)
    (data : o.bundle.Data) (tr : OracleTranscript (host.runSpec source.checkedBatch)) :
    let result := ((host.runWith source.checkedBatch stmt).eval data tr).2
    let r := (keyBatch host source.links).batch.nativeOut a none result.1
    LiveKeep source r result.2 ∧ CrossingWeight.Separate source r result.2 →
      result ∈ configuredOutputLanguage source.checkedBatch.toNativeConfiguration none := by
  intro result r claims
  obtain ⟨⟨base, prior, cells, pending, route, ranks⟩, separate⟩ := claims
  let out := (keyBatch host source.links).joinOutput r
  obtain ⟨weights, suffix⟩ :=
    (CrossingWeight.live_separate_iff source r result.2 route ranks).mp separate
  have joined := (CrossingWeight.joined_values_iff out result.2).mpr ⟨prior, suffix⟩
  exact (source.runWith_output_iff stmt data tr).mpr ⟨base, joined, cells, weights, pending⟩

end CrossingRegistration

namespace CycleSource

open CrossingRegistration (LiveRanks)
open private cycle_slice link_fields from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.PendingMembers

variable (s : CycleSource host p) (y : CycleResult host s.links p) (d : o.bundle.Data)
    (m : MemoryClaims (geometry := portGeometry p.frame) s.native view
      ((Crossings.fromRouter y.after).sources s.records))

private theorem live_pending (z : Draws (.ofPlaced p.frame)) (ranks : LiveRanks s d)
    (point : (Memory.Read.ConfiguredOutput.native (readPlan (portGeometry p.frame)).toPortPlan
      m.read).p = (y.reads s.native).toInput.p)
    (members : EqAt (y.ports s.records m) (MaskedStores.mask (placedRows p.frame (p.bit d))) z) :
    let out := (keyBatch host s.links).joinOutput y.result
    s.pending (host.native.batch.outputSlotPoint (host.nativeOut out)) out.linked.links d := by
  intro out
  let slot := host.native.batch.outputSlotPoint (host.nativeOut out)
  let g := portGeometry p.frame
  change ∀ f ∈ occupiedFamilies g,
    (linkTargets out.linked.links).getD ((occupiedFamilies g).idxOf f) 0 =
      keyTarget g (Protocol.EvalContext.slice slot 0 6) (s.tables d)
        (List.ofFn out.linked.links.draws) f
  intro f mem
  let G := Geometry.ofPlaced p.frame
  let input := y.ports s.records m
  let U := MaskedStores.mask (placedRows p.frame (p.bit d))
  let q := parameters G z f
  have on : (portGeometry p.frame).occupied f = true := (List.mem_filter.mp mem).2
  obtain ⟨key, link, target⟩ := link_fields s y m f on
  have sum := (linkTable_eq G f input q U (s.tables d f).table.row
    (y.fits f on) (ranks f mem)).2
  have checked : (linkTableMember G f input q).sum U = (input.family f).linkValue :=
    members f mem .linkTable (by cases f <;> simp [kinds])
  have bits : input.shared.wordBits = Protocol.EvalContext.slice slot 0 6 :=
    point.trans (cycle_slice s y)
  rewrite [sum, target, key, link, bits] at checked
  unfold keyTarget ReservedTable.point
  exact checked.symm

/-- The table link uses the mask, while the weight link uses the committed
rows directly. Neither projection needs truth of the memory reads.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::PortBatchInputs::new` -/
theorem live_links (z : Draws (.ofPlaced p.frame)) (ranks : LiveRanks s d)
    (point : (Memory.Read.ConfiguredOutput.native (readPlan (portGeometry p.frame)).toPortPlan
      m.read).p = (y.reads s.native).toInput.p)
    (members : EqAt (y.ports s.records m) (placedRows p.frame (p.bit d)) z) :
    let out := (keyBatch host s.links).joinOutput y.result
    s.pending (host.native.batch.outputSlotPoint (host.nativeOut out)) out.linked.links d ∧
      CrossingWeight.Combined s y.result d y.after.betas := by
  intro out
  refine ⟨s.live_pending y d m z ranks point (MaskedStores.eqAt members), ?_⟩
  apply (CrossingWeight.combined_iff_members s y d m
    (fun f _ => parameters (.ofPlaced p.frame) z f)).mpr
  intro f on
  exact members f (List.mem_filter.mpr ⟨by cases f <;> simp, on⟩)
    .linkWeights (by cases f <;> simp [kinds])

end CycleSource

namespace Native

open Constraints.Run.Epoch1 (familyCount)
open Protocol.EvalContext (mleAt)
open private cast_counts count_target from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.PlacedCount

/-- The count fields at the actual cycle point, including an idle reservation. -/
theorem live_counts (plan : Native o p) (y : CycleResult plan.host plan.source.links p)
    (d : o.bundle.Data)
    (claims : MemoryClaims (geometry := portGeometry p.frame) plan.source.native view
      ((Crossings.fromRouter y.after).sources plan.source.records))
    (z : Draws (.ofPlaced p.frame)) (ranks : CrossingRegistration.LiveRanks plan.source d)
    (members : EqAt (y.ports plan.source.records claims) (placedRows p.frame (p.bit d)) z) :
    plan.CountsAtNativePoint y d := by
  let out := (keyBatch plan.host plan.source.links).joinOutput y.result
  let fit := matchesGeometry_of_families plan.host (geometry := .ofPlaced p.frame) y.families
  let keys := keyOutput plan.host fit plan.source.links y.result
  have masked := MaskedStores.eqAt members
  have counted (f : StraddleFamily) (occupied : (portGeometry p.frame).occupied f = true) :
      keys.count f = mleAt out.point (familyCount (plan.rows d) (f == .store)) := by
    have mem : f ∈ occupiedFamilies (portGeometry p.frame) :=
      List.mem_filter.mpr ⟨by cases f <;> simp, occupied⟩
    have sum := linkCount_eq (.ofPlaced p.frame) f (y.ports plan.source.records claims)
      (parameters (.ofPlaced p.frame) z f) (MaskedStores.mask (placedRows p.frame (p.bit d)))
      (plan.source.tables d f).table.row (y.fits f occupied) (ranks f mem)
    have count := masked f mem .linkCount (by cases f <;> simp [kinds])
    exact (count_target plan y claims f occupied).symm.trans
      (count.symm.trans (sum.trans (plan.countTable_eq_familyCount y d f)))
  refine cast_counts fit.load fit.store (plan.host.cells out)
    (mleAt out.point (familyCount (plan.rows d) false))
    (mleAt out.point (familyCount (plan.rows d) true)) ?_ ?_
  · intro h
    have lo := counted .load h
    rw [KeyOutput.count, dite_eq_left h] at lo
    exact lo
  · intro h
    have st := counted .store h
    rw [KeyOutput.count, dite_eq_left h] at st
    exact st

end Native

namespace CrossingRegistration

open private base_opening shared_opening native_claims read_input from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.OccupiedWeights

set_option maxHeartbeats 1000000 in
/-- Attach the original native and added openings to one set of memory claims.
A single vector of member equations suffices. The read obligation concerns
the earlier cycle fields, independently of the later reports. -/
theorem live_post_of_claims (plan : Native o p)
    (y : CycleResult plan.host plan.source.links p) (d : o.bundle.Data)
    (m : MemoryClaims (geometry := portGeometry p.frame) plan.source.native view
      ((Crossings.fromRouter y.after).sources plan.source.records))
    (z : Draws (.ofPlaced p.frame))
    (binary : ∀ i j, view.cells d i j = 0 ∨ view.cells d i j = 1)
    (route : Route plan.source d) (ranks : LiveRanks plan.source d)
    (point : (Memory.Read.ConfiguredOutput.native (readPlan (portGeometry p.frame)).toPortPlan
      m.read).p = (y.reads plan.source.native).toInput.p)
    (bc : Memory.Bytecode.ConfiguredClaimsHold a plan.source.native (bytecodeOccupancy p.frame)
      (plan.source.bytecode y m) (plan.trace d))
    (members : EqAt (y.ports plan.source.records m) (placedRows p.frame (p.bit d)) z)
    (output : Memory.Bytecode.ConfiguredOutput a plan.source.native (bytecodeOccupancy p.frame))
    (canonical : CanonicalClaimsHold (plan.source.nativeInput y m output)
      (fieldTable (plan.trace d)))
    (bridge : p.frame.placement.integer.isSome = true → Option (AddedColumnClaim 256))
    (added : PacketClaims.Added view (plan.source.addedColumns y bridge) d
      (plan.host.cyclePoint y.after.output)) :
    Memory.Read.ConfiguredReadsHold (readConfig plan.program) plan.trace
      (readHooks (geometry := portGeometry p.frame) plan.program
        ((Crossings.fromRouter y.after).sources plan.source.records))
      (y.reads plan.program).toInput
      (fun _ => (slotTarget (portGeometry p.frame) y.fields).getD 0) d →
    LivePost plan.source y d := by
  have links := plan.source.live_links y d m z ranks point members
  have counts := plan.live_counts y d m z ranks members
  have rows : (fun j => sheetZero (view.traceRow d j)) = fieldTable (plan.trace d) :=
    RecordValueChecked.same_trace plan.source y d binary
  obtain ⟨inc, shared⟩ := shared_opening plan y d m bc rows bridge added
  intro read
  have base := base_opening plan y d m read bc output canonical
  let out := (keyBatch plan.host plan.source.links).joinOutput y.result
  have openings := native_claims plan d out base counts.1 counts.2 inc
  refine ⟨⟨openings, ?_, shared, links.1, route, ranks⟩, links.2⟩
  intro _
  change (List.ofFn out.values).take 0 =
    (plan.registered.honestOutputs d (plan.host.bitPoint out) (plan.host.cyclePoint out)).take 0
  simp only [List.take_zero]

variable {f : Spec.Epoch1.PlacedHeader}
    {ht : f.logT = a.logT} {hr : f.logKRam = a.logKRam} {hw : f.widths = a.widths}

set_option maxHeartbeats 1000000 in
/-- On the original sheets the retained address and columns suffice, without
using the packet's delta equation. The read point is forced by evaluation.
The configured read input remains an antecedent for the read bind to discharge.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
theorem live_post_of_returns
    (plan : Native (Original.oracles f a ht) (Original.placement f a ht hr hw))
    (y : CycleResult plan.host plan.source.links (Original.placement f a ht hr hw))
    (d : f.Sheets)
    (trRead : OracleTranscript (Memory.Read.configuredProtocolSpec
      (readPlan (portGeometry f)).toPortPlan a.logKRam a.logT))
    (trValue : OracleTranscript (Memory.Value.valueEvaluationProtocolSpec a.logT
      (Memory.Read.writerCount (readPlan (portGeometry f)).toPortPlan)))
    (route : Route plan.source d)
    (cycles : BadCycle.Valid (Original.placement f a ht hr hw) d)
    (bases : ∀ address, BasePoint f ((Original.placement f a ht hr hw).bit d) address) :
    let s := plan.source
    let g := portGeometry f
    let rp := (readPlan g).toPortPlan
    let sources := (Crossings.fromRouter y.after).sources s.records
    let reads := y.reads s.native
    let target := slotTarget g y.fields
    let hooks := readHooks (geometry := g) s.native sources
    let rd := (Memory.Read.Epoch1.readProtocol (readConfig s.native) (Original.bundle f)
      s.trace (readPlan g) hooks (reads.toInput, target)).eval d trRead
    let values := (Memory.Value.recordProtocol _
      (valueView (geometry := g) s.native (Original.table f a) sources reads)
      (Memory.Read.ConfiguredOutput.native rp rd.2.1)).eval rd.2.2 trValue
    let m : MemoryClaims (geometry := g) s.native (Original.table f a) sources :=
      ⟨reads, target, slotTarget_present g y.fields, rd.2.1, values.2.1.2⟩
    CheckedPorts.BeforeCoefficients s y m d →
    BytecodeFinish.Retained s y m d →
    (EpochReadChecked.configuredClaims (readConfig s.native) reads.toInput target rp, d) ∈
      Memory.Read.configuredInputLanguage (readConfig s.native) (Original.bundle f)
        s.trace rp hooks →
    LivePost s y d := by
  intro s g rp sources reads target hooks rd values m before retained
  have ranks : LiveRanks s d := MaskedStores.ranksDecode s d cycles bases
  have point : (Memory.Read.ConfiguredOutput.native rp m.read).p = reads.toInput.p :=
    readProtocol_point (readConfig s.native) (Original.bundle f) s.trace (readPlan g)
      hooks (reads.toInput, target) d trRead
  obtain ⟨native, allMembers⟩ := (CheckedPorts.before_iff s y m d).mp before
  obtain ⟨columns, out, _, canonical, _⟩ := retained
  have rows : (fun j => sheetZero ((Original.table f a).traceRow d j)) =
      fieldTable (plan.trace d) :=
    RecordValueChecked.same_trace s y d (Original.binary f a d)
  have base := canonical.1
  rw [rows] at base
  intro input
  refine live_post_of_claims plan y d m out.ports.draws (Original.binary f a d)
    route ranks point native.2.1.1 (allMembers out.ports.draws) out.address base
    (fun _ => none) columns ?_
  exact (read_input (readConfig s.native) (Original.bundle f) s.trace reads.toInput target
    rp hooks d input).toConfiguredReadsHold

end CrossingRegistration

end BinaryJoltQed.Piop.Composition.Epoch1
