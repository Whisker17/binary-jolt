import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.CycleReturns
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.ExchangeSupport
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.HostFinish
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PlacedCount
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.StoreEndpoints

/-!
# Honest port members for idle reservations

Capacity selects the blocks and the late draws. An empty census removes only
the live pointer comparisons. The physical indicator and increment cells of
each booked rank are read from the original commitment, and the claims come
from the same cycle, read and value returns.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.IdleMembers

open Interactive Interaction Verifier Verifier.Transcript Router.Cycles Integer.Bridge
open Reduce.Cycles (TableView)
open Reduce.Ports (StraddleFamily Vertex pointerWidth vertexIndex occupiedFamilies
  cell_cover encoded_cell digitVal StoreWriteClaims portWriteTarget)
open Reduce.Ports.Epoch1 (Geometry PlacedBits placedIndicator placedIndicator_bit placedSheets
  placedRows placedRows_unused PlacedCertificates placedRows_decode_iff Parameters parameters
  linkCount_eq portAccessMember portWriteMember MemberKind kinds selector)
open Memory.Read (accessorCount writerCount twoPartValue)
open Memory.Read.Epoch1 (memoryFold readShare)
open Protocol.EvalContext (mleAt)
open Constraints.Run.Epoch1 (familyCount)
open Spec.Epoch1 (Shape Instance PlacedHeader)
open CrossingRegistration
open Commitment (Bundle Committed reader)
open private CrossingWeight.find_scale from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.WeightBinding
open private Native.count_target from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.PlacedCount
open private CycleSource.link_member CycleSource.cycle_slice from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.PendingMembers
open private CycleSource.reader_count CycleSource.endpoint_at CycleSource.cast_access
  CycleSource.access_table_at from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.StoreEndpoints

section Placement

private theorem digit_mem (n : ℕ) (i : Fin (pointerWidth n)) :
    placedIndicator n i ∈ (Spec.pointerIndicators (Spec.straddleWidths n)).flatten := by
  unfold placedIndicator
  exact List.get_mem _ _

private theorem digit_zero (n : ℕ) (i : Fin (pointerWidth n)) :
    (placedIndicator n i).bit 0 = false := by
  rw [placedIndicator_bit]
  obtain ⟨j, k, rfl⟩ := cell_cover i
  simp [encoded_cell, digitVal]

/-- Stored padding uses the placement of the blank record. Beyond capacity
there are no cells. Both cases apply also to the one-vertex record cube.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::write_straddle_records` -/
theorem inactive (frame : PlacedHeader) (bits : PlacedBits frame)
    (tab : Fin (2 ^ frame.logT) → Fin 256 → Bool) (rs : List Rv64i.StraddleRecord)
    (ms : List Constraints.Run.MRecord)
    (packed : placedSheets frame bits = frame.placeRecords tab rs ms)
    (f : StraddleFamily)
    (counts : Straddle.CountsMatch f (frame.census f) (Straddle.familyRecords f rs))
    (g : Vertex ((Geometry.ofPlaced frame).recordBits f))
    (high : (frame.census f).live ≤ vertexIndex g) :
    (placedRows frame bits f g).Unused := by
  by_cases stored : vertexIndex g < frame.ranks f
  · have blank : frame.honestRow f rs (vertexIndex g) = Straddle.Projected.blank f :=
      Straddle.honestRow_of_live_le counts high
    refine ⟨?_, ?_, ?_⟩
    · intro i
      change frame.readRecord (placedSheets frame bits)
        (.crossing (.cycle f (vertexIndex g) (placedIndicator frame.logT i))) = false
      rw [packed, frame.readPlaced tab rs ms _ (frame.mem_cycle stored (digit_mem frame.logT i))]
      change (placedIndicator frame.logT i).bit (frame.honestRow f rs (vertexIndex g)).cycle = false
      rw [blank]
      exact digit_zero frame.logT i
    · intro i
      change frame.readRecord (placedSheets frame bits)
        (.crossing (.base f (vertexIndex g) (placedIndicator frame.logKRam i))) = false
      rw [packed, frame.readPlaced tab rs ms _ (frame.mem_base stored (digit_mem frame.logKRam i))]
      change (placedIndicator frame.logKRam i).bit
        (frame.honestRow f rs (vertexIndex g)).baseWord = false
      rw [blank]
      exact digit_zero frame.logKRam i
    · intro store
      subst f
      apply BitVec.eq_of_getLsbD_eq
      intro i hi
      simp only [placedRows, BitVec.getLsbD_ofFnLE, dite_eq_left hi, ite_true, packed]
      refine (frame.readPlaced tab rs ms _ (frame.mem_delta stored hi)).trans ?_
      simp [Spec.Epoch1.PlacedHeader.recordBit, blank, Straddle.Projected.blank]
  · exact placedRows_unused frame bits f g (Nat.le_of_not_lt stored)

end Placement

section Reports

variable {a : Admitted} {o : ConfiguredOracles a} {v : TableView a o.bundle} {p : Placement v}
    (plan : Native o p) (y : CycleResult plan.host plan.source.links p) (d : o.bundle.Data)
    (m : MemoryClaims (geometry := portGeometry p.frame) plan.source.native v
      ((Crossings.fromRouter y.after).sources plan.source.records))

private theorem combine (separate : CrossingWeight.Separate plan.source y.result d) :
    CrossingWeight.Combined plan.source y.result d y.after.betas := by
  let out := (keyBatch plan.host plan.source.links).joinOutput y.result
  dsimp only [CrossingWeight.Combined]
  intro f active c selected
  have occupied : f ∈ occupiedFamilies (Geometry.ofPlaced p.frame).ports :=
    List.mem_filter.mpr ⟨by cases f <;> simp, active⟩
  rw [← plan.source.layout.1] at occupied
  obtain ⟨g, mem, rfl⟩ := List.mem_map.mp occupied
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp mem
  have found := CrossingWeight.selected_index plan.source out i hi
  have pair := separate _ active _ found
  obtain ⟨j, selects⟩ := CrossingWeight.find_scale (plan.host.registered.crossings[i]).family
    (plan.host.scalarAlpha out.linked.statement) (plan.host.bitPoint out) _
    plan.host.registered.crossings
    (plan.host.registered.crossingWeights (List.ofFn out.values))
    plan.host.families.crossingCount found
  have same := Option.some.inj (selected.symm.trans (selects y.after.betas))
  subst c
  exact congrArg (fun t : F128 × F128 => t.1 + y.after.betas j * t.2) pair.symm

private theorem transport_counts {adv l s l' s' : Bool} (hl : l = l') (hs : s = s')
    (cells : CycleValues adv l s) (load store : F128)
    (lo : cells.loadCount = fun _ => load) (st : cells.storeCount = fun _ => store) :
    let placed := cast (congrArg₂ (CycleValues adv) hl hs) cells
    placed.loadCount = (fun _ => load) ∧ placed.storeCount = (fun _ => store) := by
  subst l'
  subst s'
  exact ⟨lo, st⟩

private theorem count_claim
    (native :
      let out := (keyBatch plan.host plan.source.links).joinOutput y.result
      out.nativeOpening = plan.host.native.batch.openingAt out.linked out.point d)
    (f : StraddleFamily) (active : (portGeometry p.frame).occupied f = true) :
    let out := (keyBatch plan.host plan.source.links).joinOutput y.result
    ((y.ports plan.source.records m).family f).linkCount =
      mleAt out.point (familyCount (plan.rows d) (f == .store)) := by
  intro out
  have counts : plan.CountsAtNativePoint y d :=
    ⟨congrArg (fun u => (plan.host.values u).loadCount) native,
      congrArg (fun u => (plan.host.values u).storeCount) native⟩
  let fit := matchesGeometry_of_families plan.host (geometry := .ofPlaced p.frame) y.families
  have casted := transport_counts fit.load fit.store (plan.host.cells out)
    (mleAt out.point (familyCount (plan.rows d) false))
    (mleAt out.point (familyCount (plan.rows d) true)) counts.1 counts.2
  refine (Native.count_target plan y m f active).trans ?_
  change (Geometry.ofPlaced p.frame).ports.occupied f = true at active
  cases f with
  | load =>
    rw [KeyOutput.count, dite_eq_left active]
    exact congrFun casted.1 active
  | store =>
    rw [KeyOutput.count, dite_eq_left active]
    exact congrFun casted.2 active

private theorem access_claim (memory : ValueSupport.Reports plan.source y d m)
    (dec : CrossingWeight.Decode plan.source d) (f : StraddleFamily)
    (mem : f ∈ occupiedFamilies (portGeometry p.frame))
    (q : Parameters (.ofPlaced p.frame) f) :
    let I := y.ports plan.source.records m
    (portAccessMember (.ofPlaced p.frame) f I q).sum (placedRows p.frame (p.bit d)) =
      (I.family f).memory.accessClaim := by
  intro I
  let g := portGeometry p.frame
  let ports := (readPlan g).toPortPlan
  let sources := (Crossings.fromRouter y.after).sources plan.source.records
  let rd := Memory.Read.ConfiguredOutput.native ports m.read
  let report := Composition.MemoryClaims.portReport (config := readConfig plan.source.native)
    ports m.read
  obtain ⟨j, hj, lookup⟩ := List.mem_iff_getElem.mp mem
  let i : Fin (accessorCount ports) := ⟨j, hj.trans_eq (CycleSource.reader_count g).symm⟩
  let index := Fin.castAdd (writerCount ports) i
  have family : readerFamily g i = f := by
    refine Eq.trans ?_ lookup
    exact List.getD_eq_getElem _ _ hj
  have unique : (occupiedFamilies g).Nodup :=
    List.Nodup.filter _ (by decide : [StraddleFamily.load, StraddleFamily.store].Nodup)
  have pos : (occupiedFamilies g).idxOf f = i.val := by
    rw [← lookup]
    exact unique.idxOf_getElem _ hj
  have active : (portGeometry p.frame).occupied f = true := (List.mem_filter.mp mem).2
  obtain ⟨entry, found⟩ := y.has_crossing f active
  have fields : (I.family f).memory.accessClaim =
        (List.ofFn report.endpoints).getD i.val 0 ∧
      (I.family f).memory.fold = memoryFold (readPlan g) report.draws.2 := by
    simp only [I, CycleResult.ports, found, MemoryClaims.familyMemory, active, ↓reduceIte,
      KeyOutput.familyInput]
    exact ⟨congrArg (fun k => (List.ofFn report.endpoints).getD k 0) pos, rfl⟩
  let reads := sources.reads f d
  have table := CycleSource.access_table_at g plan.source.native sources d rd report i
  dsimp only at table
  rw [family] at table
  refine (plan.source.access_eq y m d f active (placedRows p.frame (p.bit d)) q
    (dec f mem)).trans ?_
  change (I.family f).memory.fold * twoPartValue I.shared.address I.shared.read
    (fun k j => readShare reads.records reads.memoryWeight k.val j.val) =
      (I.family f).memory.accessClaim
  rw [fields.1, fields.2]
  refine Eq.trans ?_ ((CycleSource.endpoint_at report.endpoints index).trans
    (congrFun memory.endpoints index)).symm
  refine Eq.trans ?_ table
  exact congrArg (memoryFold (readPlan g) report.draws.2 * ·)
    (CycleSource.cast_access p.ram p.trace rd.aRam rd.r₄
      (readShare reads.records reads.memoryWeight))

private theorem protect (sent : StoreWriteClaims) (weight : Option F128) :
    sent.written + weight.getD 0 * sent.protectedShare = portWriteTarget sent weight := by
  cases weight with
  | none => simp [portWriteTarget]
  | some _ => rfl

private theorem write_claim (memory : ValueSupport.Reports plan.source y d m)
    (dec : CrossingWeight.Decode plan.source d)
    (mem : StraddleFamily.store ∈ occupiedFamilies (portGeometry p.frame))
    (q : Parameters (.ofPlaced p.frame) .store) :
    let I := y.ports plan.source.records m
    (portWriteMember (.ofPlaced p.frame) .store I q).sum (placedRows p.frame (p.bit d)) =
      portWriteTarget (I.family .store).memory.writeClaims q.protectionWeight := by
  intro I
  have active : (portGeometry p.frame).occupied .store = true := (List.mem_filter.mp mem).2
  obtain ⟨protectedEq, writtenEq⟩ := memory.store active
  refine (plan.source.write_eq y m d active (placedRows p.frame (p.bit d)) q
    (dec .store mem)).trans ?_
  refine Eq.trans ?_ (protect (I.family .store).memory.writeClaims q.protectionWeight)
  exact congrArg₂ (· + ·) writtenEq.symm (congrArg (q.protectionWeight.getD 0 * ·) protectedEq.symm)

private theorem certificates (dec : CrossingWeight.Decode plan.source d) (f : StraddleFamily)
    (mem : f ∈ occupiedFamilies (portGeometry p.frame)) :
    PlacedCertificates p.frame (p.bit d) f := by
  refine (placedRows_decode_iff p.frame (p.bit d) f ?_).mpr (dec f mem)
  intro store g zero
  have h := dec f mem g
  by_cases live : vertexIndex g < (Geometry.ofPlaced p.frame).live f
  · simp [selector, Reduce.Ports.bitValue, live] at zero
  rw [ite_eq_right live] at h
  exact h.2.2 store

set_option maxHeartbeats 800000 in
/-- The same cycle report supplies the two separate weights, native counts
and pending table targets. The read and value reports supply the RAM endpoints.
The late vector remains arbitrary, including a zero protection coefficient.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::prepare_ports`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs::PortFamily::plan_straddle` -/
theorem of_reports (route : CrossingWeight.Route plan.source d)
    (dec : CrossingWeight.Decode plan.source d)
    {stmt : plan.host.Statement} {tr : OracleTranscript plan.source.checkedSpec}
    (returned : CycleReturns.Returned plan stmt d tr y)
    (memory : ValueSupport.Reports plan.source y d m) :
    JointHostSupport.Members plan.source y m d := by
  obtain ⟨_, _, _, _, _, fields, _⟩ := returned
  obtain ⟨link, _, _, _, _, _, _, native, joined, keys, pending, _⟩ := fields
  have separate := ((CrossingWeight.physical_openings_iff plan.source y.result d route dec).mp
    ⟨joined, keys⟩).2.2
  have combined := combine plan y d separate
  let out := (keyBatch plan.host plan.source.links).joinOutput y.result
  let I := y.ports plan.source.records m
  have bits : (y.ports plan.source.records m).shared.wordBits =
      Protocol.EvalContext.slice (plan.host.native.view stmt).slotPoint 0 6 := by
    have slot := (plan.source.output_points out).1.trans
      (congrArg (fun x => (plan.host.native.view x).slotPoint) link)
    exact memory.point.trans ((CycleSource.cycle_slice plan.source y).trans
      (congrArg (fun x => Protocol.EvalContext.slice x 0 6) slot))
  intro z f mem k listed
  have active : (portGeometry p.frame).occupied f = true := (List.mem_filter.mp mem).2
  let G := Geometry.ofPlaced p.frame
  let q := parameters G z f
  have cert := certificates plan d dec f mem I q
  cases k with
  | linkWeights =>
    exact (CrossingWeight.combined_iff_members plan.source y d m
      (fun family _ => parameters G z family)).mp combined f active
  | linkCount =>
    have sum := linkCount_eq G f I q (placedRows p.frame (p.bit d))
      (plan.source.tables d f).table.row (y.fits f active) (dec f mem)
    exact (sum.trans (plan.countTable_eq_familyCount y d f)).trans
      (count_claim plan y d m native.1 f active).symm
  | linkTable =>
    refine (CycleSource.link_member plan.source y m d f active q (dec f mem)).mpr ?_
    rw [bits]
    exact pending f mem
  | oneHot => exact cert.1
  | portAccess => exact access_claim plan y d m memory dec f mem q
  | portWrite =>
    cases f with
    | load => exact False.elim ((show MemberKind.portWrite ∉ kinds .load by decide) listed)
    | store => exact write_claim plan y d m memory dec mem (parameters G z .store)
  | portBounds => exact cert.2.2
  | portOneHot => exact cert.2.1

end Reports

section Committed

variable {s : Shape} (off : s.placement.integer = none) (i : Instance s)
    (route : Straddle.Family → ℕ → ℕ) (xs : Selections i.frame)
    (d : (Bundle s).Data)

/-- Actual empty live lists characterize an empty census. This leaves
the reservation and its number of record coordinates unchanged. -/
theorem empty_iff (f : StraddleFamily) :
    (((ResumeCycles.plan off i route xs).source.tables d.2 f).table.live = []) ↔
      (i.frame.census f).live = 0 := by
  let t := ((ResumeCycles.plan off i route xs).source.tables d.2 f).table
  change t.live = [] ↔ t.census.live = 0
  constructor
  · intro empty
    by_contra nonzero
    have live := (t.census.unrank_isSome_iff 0).mpr (Nat.pos_of_ne_zero nonzero)
    obtain ⟨⟨h, j⟩, hit⟩ := Option.isSome_iff_exists.mp live
    have mem : (f.pair h, t.row 0) ∈ t.live := by
      unfold Straddle.Table.live
      refine List.mem_filterMap.mpr ⟨0, List.mem_range.mpr (Nat.pos_of_ne_zero nonzero), ?_⟩
      simp [hit]
    rw [empty] at mem
    exact List.not_mem_nil mem
  · intro zero
    simp [Straddle.Table.live, zero]

/-- With no live rank the route is arbitrary. The indicators and every
store bit still require the actual placement equation from the commitment. -/
theorem physical (committed : Committed i d) (idle : ∀ f, (i.frame.census f).live = 0) :
    let source := (ResumeCycles.plan off i route xs).source
    CrossingWeight.Route source d.2 ∧ CrossingWeight.Decode source d.2 := by
  intro source
  constructor
  · intro c mem j low
    have bound : j < (i.frame.census c.family).live :=
      low.trans_eq (CrossingWeight.registered_size source c mem).1
    rw [idle] at bound
    exact (Nat.not_lt_zero _ bound).elim
  · obtain ⟨tab, rs, ms, _, packed, fits, _⟩ := committed.encoding
    let p := ResumeCycles.placement i
    let r := reader i
    have placed : placedSheets i.frame (p.bit d.2) = i.frame.placeRecords tab rs ms :=
      (Original.witness_eq i.frame r.admitted r.time r.ram r.widths d.2).trans packed
    intro f _ g
    have high : (i.frame.census f).live ≤ vertexIndex g := by
      rw [idle]
      exact Nat.zero_le _
    have notLive : ¬vertexIndex g < (Geometry.ofPlaced p.frame).live f := Nat.not_lt.mpr high
    rw [ite_eq_right notLive]
    exact inactive i.frame (p.bit d.2) tab rs ms placed f (fits.2 f) g high

variable (y : CycleResult (ResumeCycles.plan off i route xs).host
      (ResumeCycles.plan off i route xs).source.links (ResumeCycles.placement i))
    {stmt : (ResumeCycles.plan off i route xs).host.Statement}
    {tr : OracleTranscript (ResumeCycles.plan off i route xs).source.checkedSpec}

/-- Both occupied families owe their full ordered blocks on every draw.
With zero capacity the corresponding block is absent.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::prepare_ports_stream` -/
theorem of_committed (committed : Committed i d) (idle : ∀ f, (i.frame.census f).live = 0)
    (returned : CycleReturns.Returned (ResumeCycles.plan off i route xs) stmt d.2 tr y) :
    let source := (ResumeCycles.plan off i route xs).source
    ∀ m, ValueSupport.Reports source y d.2 m → JointHostSupport.Members source y m d.2 := by
  intro source m memory
  obtain ⟨routing, decoded⟩ := physical off i route xs d committed idle
  exact of_reports (ResumeCycles.plan off i route xs) y d.2 m routing decoded returned memory

/-- The earlier store reply supplies its separate tensor. All remaining
fields of the joint host and finish refer to the same memory report. -/
theorem from_reports (committed : Committed i d) (idle : ∀ f, (i.frame.census f).live = 0)
    (returned : CycleReturns.Returned (ResumeCycles.plan off i route xs) stmt d.2 tr y)
    (replies : ExchangeSupport.Replies (ResumeCycles.placement i) (reader i).program d.2 xs) :
    CycleReturns.FromReports off i route xs d.2 y := by
  have members := of_committed off i route xs d y committed idle returned
  obtain ⟨_, _, _, _, _, fields, _⟩ := returned
  obtain ⟨_, _, _, _, _, _, _, claims, _, keys, _⟩ := fields
  refine HostFinish.complete off i route xs y d committed ?_ ?_ ?_ members
  · rw [y.same]
    exact claims.1
  · exact congrArg (fun z => z.cells) keys
  · intro x selected
    exact (replies.2.1 x (by rw [selected]; exact List.mem_singleton_self _)).1

open OracleComp PFunctor

variable (out : ResumeCycles.Result off i route xs)

/-- On every supported cycle return it suffices to know that the occupied
tables have empty live lists. Admission handles each unbooked family. -/
theorem supported (committed : Committed i d)
    (empty : ∀ f ∈ occupiedFamilies (portGeometry i.frame),
      ((ResumeCycles.plan off i route xs).source.tables d.2 f).table.live = [])
    (ready : CycleReturns.Ready off i route xs out d.2) :
    let plan := ResumeCycles.plan off i route xs
    let statement := ResumeCycles.statement off i route xs out
    ∀ obs ∈ support ((plan.source.run statement).jointRunAux () d.2 true),
      let cycle := obs.2.1.1.1
      ∀ m, ValueSupport.Reports plan.source cycle d.2 m →
        JointHostSupport.Members plan.source cycle m d.2 := by
  have idle (f : StraddleFamily) : (i.frame.census f).live = 0 := by
    by_cases absent : i.frame.ranks f = 0
    · exact Nat.eq_zero_of_le_zero ((i.frame.census_live_le_ranks f).trans_eq absent)
    apply (empty_iff off i route xs d f).mp
    apply empty f
    exact List.mem_filter.mpr ⟨by cases f <;> simp, by
      change (i.frame.ranks f != 0) = true
      simp [absent]⟩
  intro plan statement obs possible cycle
  obtain ⟨_, _, _, _, result⟩ :=
    (CycleReturns.run_support off i route xs out d.2 ready).2 obs possible
  exact of_committed off i route xs d cycle committed idle result

/-- After the selected replies and the slot handoff, the remaining input
obligation concerns the configured reads on these same supported returns.
The memory and host reports are produced inside the continuation. -/
theorem batches (committed : Committed i d) (idle : ∀ f, (i.frame.census f).live = 0)
    (replies : ExchangeSupport.Replies (ResumeCycles.placement i) (reader i).program d.2 xs)
    (ready : CycleReturns.Ready off i route xs out d.2)
    (reads :
      let plan := ResumeCycles.plan off i route xs
      let statement := ResumeCycles.statement off i route xs out
      ∀ obs ∈ support ((plan.source.run statement).jointRunAux () d.2 true),
        let cycle := obs.2.1.1.1
        CycleReturns.Returned plan statement d.2 obs.1 cycle →
        MachineTail.FourOpenings plan cycle d.2 → MachineTail.InputAt plan cycle d.2) :
    (ResumeCycles.batches off i route xs out).CompleteAt d.2 := by
  refine CycleReturns.complete_from_input off i route xs out d.2 ready ?_
  intro plan statement obs possible cycle result four
  exact ⟨reads obs possible result four,
    from_reports off i route xs d cycle committed idle result replies⟩

end Committed

end BinaryJoltQed.Piop.Composition.Epoch1.IdleMembers
