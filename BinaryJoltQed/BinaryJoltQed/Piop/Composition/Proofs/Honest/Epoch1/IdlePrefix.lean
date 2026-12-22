import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.SlotPrefix

/-!
# Honest slots with no live crossings

The census determines the two live lists in the outer witness. Capacity still
selects the canonical routes, the registration wire and the slot exit. The
same committed sheets pass through the pending split to the supported tail.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.IdlePrefix

open Interactive Interaction OracleComp PFunctor Verifier.Transcript
open Spec.Epoch1 (Shape Instance)
open Commitment (Bundle Committed reader)
open CrossingRegistration
open UnreservedVerifier (Route Live)
open Constraints.Run (ConstraintEquations NativeAgree honest_record_counts)
open Constraints.Run.Epoch1 (HonestEncoding selectedRowsOfFrame)
open Protocol.Layout (ChunkWidths)
open Protocol.Tables (PublicRows logKRam logKBytecode ofBool)
open private Configured.adviceAt from BinaryJoltQed.Piop.Composition.Configured.Proofs.Integer
open private MachineRows.NativeRows MachineRows.transfer from
  BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.MachineRows

/-- The live history accounts for every record of the encoding, even when
both physical tables have allocated rows. -/
theorem idle_records {a : Verifier.Admitted} {B : OracleBundle}
    {v : Reduce.Cycles.TableView a B} {p : Placement v}
    {n : Memory.Bytecode.NativeConfiguration a} {data : B.Data} {rs : List Rv64i.StraddleRecord}
    (reads : Commitment.LiveReads p n data rs) (idle : ∀ f, (p.frame.census f).live = 0) :
    rs = [] ∧ Placed.rows p data = [] := by
  have scan : Placed.rows p data = [] := by
    rw [Placed.rows, (reads.idle .load (idle .load)).1, (reads.idle .store (idle .store)).1,
      List.nil_append]
  refine ⟨List.eq_nil_of_length_eq_zero ?_, scan⟩
  simpa [scan] using reads.history.length_eq.symm

variable {s : Shape} (i : Instance s) (d : (Bundle s).Data)

/-- Both record lists of the committed encoding are empty. The placed table
still agrees with its native columns on the original sheets.
`crates/binary-jolt-prover/src/family/counts.rs::FamilyCallCounts::declarations` -/
theorem empty_encoding (off : s.placement.integer = none)
    (idle : ∀ f, (i.frame.census f).live = 0) (h : Committed i d) :
    MachineRows.history i d = [] ∧
    ∃ tab, HonestEncoding s.configuration Integer.encodeIntegerFields i.frame.widths
        (rows i) i.source (window i) (Run.initialState (rows i)) (2 ^ s.logT) tab [] [] ∧
      d.2 = i.frame.placeRecords tab [] [] ∧
      NativeAgree i.frame.widths (d.2 ⟨0, Nat.two_pow_pos _⟩) tab := by
  obtain ⟨tab, rs, ms, enc, placed, fits, _, proj, bundle, _⟩ := h.encoding
  obtain ⟨empty, scan⟩ := idle_records bundle.2 idle
  have noM : ms = [] := by
    cases ms with
    | nil => rfl
    | cons x xs =>
      have zero := (fits.1 x.op).trans
        (((IndexedOuter.unreserved off i).2.2.2 (Integer.Records.MOpcode.index x.op)).2)
      simp at zero
  subst rs ms
  exact ⟨(MachineRows.paired i d).2.symm.trans scan, tab, enc, placed, proj.native⟩

/-- With no executed crossing loads, replay works for either load routing
choice. In particular the missing-load implication needs no capacity test.
`crates/binary-jolt-prover/src/stages/spartan/lane.rs::lane_split` -/
private theorem replay (off : s.placement.integer = none)
    (idle : ∀ f, (i.frame.census f).live = 0) (h : Committed i d) (load : Bool) :
    MachineRows.history i d = [] ∧
    MachineRows.NativeRows s.logT s.configuration i.frame.widths (rows i) (window i).lowestAddress
      i.base.protectedWords i.statement.panic load (d.2 ⟨0, Nat.two_pow_pos _⟩) := by
  obtain ⟨empty, tab, enc, _, agree⟩ := empty_encoding i d off idle h
  refine ⟨empty, ?_⟩
  obtain ⟨σ, prem⟩ := h.execution.finalState
  have counts := honest_record_counts s.configuration Integer.encodeIntegerFields
    i.frame.widths (rows i) i.source (window i) (Run.initialState (rows i)) σ
    (2 ^ s.logT) tab [] [] prem.runs enc.toHonestEncoding
  let rt := Router.Slots.canonicalRoutes s.configuration i.frame.widths (window i).lowestAddress load
  have realize : Constraints.Run.RoutesRealize s.configuration i.frame.widths (rows i)
      (window i).lowestAddress rt :=
    (Router.Slots.canonical_routes_realize_witness _ _ _ _ i.scope load).2
  have normal := MachineProof.noExpansion (cfg := s.configuration) i.scope
  let native := fun j c => (ofBool (tab j c) : F128)
  have checks :
      (∀ point : Fin s.logT → F128, ConstraintEquations s.configuration i.frame.widths native []
        (rows i) (window i).lowestAddress rt i.statement.panic point (Run.columnRow native point)) ∧
      Constraints.Run.ProtectionHolds i.frame.widths native [] (rows i) i.base.protectedWords := by
    cases enabled : s.configuration.zicclsm with
    | true =>
      exact ⟨Machine.Run.Replay.equations ⟨enabled, normal⟩ prem enc.toHonestEncoding F128
          realize (fun _ => (counts.2.1 .load).symm),
        Machine.Run.Replay.protection ⟨enabled, normal⟩ prem enc.toHonestEncoding
          F128 _ h.execution.keeps⟩
    | false =>
      exact ⟨Machine.Run.AlignedEncoding.equations
          ⟨⟨enabled, normal⟩, h.execution.valid.programAligned⟩ prem enc.toHonestEncoding
          F128 realize,
        Machine.Run.AlignedEncoding.protection
          ⟨⟨enabled, normal⟩, h.execution.valid.programAligned⟩ prem enc.toHonestEncoding
          F128 _ h.execution.keeps⟩
  refine ⟨fun point => agree.equations (checks.1 point), ?_, ?_⟩
  · obtain ⟨stores, updates⟩ := checks.2
    have reads := agree.reads F128
    refine ⟨?_, updates⟩
    unfold Protocol.ProtectedStoresKeep Protocol.Tables.store
    rw [reads.ramEq, reads.incEq, reads.fetchEq]
    exact stores
  · intro j
    rw [agree.row (rows i) s.configuration]
    have parity := (Configured.adviceAt j prem enc.toHonestEncoding).2
    intro active
    simp [Constraints.Run.mRecordsAt, active] at parity

/-- Replay at the actual load occupancy and transfer to the admitted reader.
This gives all the machine equations, including the routed column identities
and lane residuals of the outer witness on this very message.
`crates/binary-jolt-verifier/src/stages/router/slots/verify.rs::from_upstream` -/
theorem of_committed (off : s.placement.integer = none)
    (idle : ∀ f, (i.frame.census f).live = 0) (h : Committed i d) : MachineRows.Facts i d := by
  let r := reader i
  obtain ⟨empty, selected⟩ := replay i d off idle h ((portGeometry i.frame).occupied .load)
  obtain ⟨pub, low, _⟩ := selectedRowsOfFrame i.frame i.base i.source i.sourceProgram
    rfl i.baseChecks.2.2.1 i.selectedLayout i.baseChecks.2.1
  have address : (window i).lowestAddress = i.base.lowestAddress.toBitVec := low
  rw [address] at selected
  have move (t : ℕ) (w : ChunkWidths) (p : PublicRows (logKRam w) (logKBytecode w))
      (ht : t = s.logT) (hw : w = i.frame.widths) (hp : HEq p (rows i)) :
      MachineRows.NativeRows t s.configuration w p i.base.lowestAddress.toBitVec
        i.base.protectedWords i.statement.panic ((portGeometry i.frame).occupied .load)
        (fun j => d.2 ⟨0, Nat.two_pow_pos _⟩ (Fin.cast (congrArg (2 ^ ·) ht) j)) := by
    subst t w
    obtain rfl := eq_of_heq hp
    exact selected
  have trace : MachineRows.nativeTrace i d =
      (Original.oracles i.frame r.admitted r.time).trace d.2 :=
    (r.physical d.2).2.2.2.1
  have native : MachineRows.NativeRows r.admitted.logT r.program.configuration r.admitted.widths
      r.program.pub r.admitted.lowestAddress.toBitVec r.admitted.protectedWords
      r.admitted.statement.panic ((portGeometry i.frame).occupied .load)
      (MachineRows.nativeTrace i d) := by
    rw [r.config, r.low, r.protection, r.panic, trace]
    exact move _ _ r.program.pub r.time.symm r.widths.symm (r.pub.trans pub.symm)
  exact MachineRows.transfer (MachineRows.history i d) (IndexedOuter.witness i d) native
    empty (MachineRows.witness_eq i d)

/-- No fixed pointer is consulted on a live rank. This makes no assertion
about the values of the pointer function on padding. -/
theorem live (w : s.Sheets) (route : Route) (idle : ∀ f, (i.frame.census f).live = 0) :
    Live i w route := by
  intro f g hg
  exact (Nat.not_lt_zero g (lt_of_lt_of_eq hg (idle f))).elim

section Prefix

variable (off : s.placement.integer = none) (inst : Instance s) (route : Route)
    (data : (Bundle s).Data)

/-- Every supported play reaches the checked cycle input with the original
sheets, selections and slot output. The empty live ranges discharge the key
comparisons, while the slot verdict and pending split follow from the play.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
theorem noLive (idle : ∀ f, (inst.frame.census f).live = 0) (committed : Committed inst data) :
    ∀ obs ∈ support ((RunSlots.run off inst route).jointRunAux () data true),
      SlotPrefix.ThroughSlots off inst route data obs.1 obs.2 := by
  have facts := of_committed inst data off idle committed
  exact SlotPrefix.supported off inst route data committed facts.lanes
    (live inst data.2 route idle) (.inl idle)

open private CrossingRegistration.Placed.registered_route from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.LiveRouting
open private CrossingRegistration.zero_block from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.HonestSelections

/-- The host retains the reserved dimensions and the chosen pointer function.
Each occupied family contributes trace then RAM, including at zero live count.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
theorem registrations (idle : ∀ f, (inst.frame.census f).live = 0) (xs : Selections inst.frame) :
    let plan := ResumeCycles.plan off inst route xs
    plan.host.registered.crossings.map (·.family) =
        Reduce.Ports.occupiedFamilies (portGeometry inst.frame) ∧
      (∀ c ∈ plan.host.registered.crossings, c.shape.ranks = inst.frame.ranks c.family ∧
        c.table.live = 0 ∧ c.table.pointer = route c.family) ∧
      plan.host.registered.gathers = plan.host.registered.crossings.flatMap
        (fun c => [c.gather, c.ram]) := by
  intro plan
  let first := ResumeCycles.first off inst
  let sources := ResumeCycles.sources inst route
  refine ⟨plan.source.layout.1, ?_, ?_⟩
  · intro c hc
    obtain ⟨size, pointer⟩ :=
      CrossingRegistration.Placed.registered_route first sources xs (c := c) hc
    exact ⟨(plan.source.layout.2 c hc).2.1, size.trans (idle c.family), pointer⟩
  · exact (ResumeCycles.gathers_eq off inst route xs).trans (gather_order sources first xs)

/-- The two residuals of each actual reservation vanish separately on the
supported branch. The idle store retains its unscaled fourth field. -/
theorem residuals (idle : ∀ f, (inst.frame.census f).live = 0)
    {tr : OracleTranscript (RunSlots.localWire inst)} {xs : Selections inst.frame}
    {out : ResumeCycles.Result off inst route xs}
    {rest : OracleTranscript (ResumeCycles.localTail inst).spec} {result : SlotPrefix.Result}
    (reached : SlotPrefix.Reached off inst route data tr xs out rest result) :
    let plan := ResumeCycles.plan off inst route xs
    (plan.host.registered.gathers.map fun g => g.residual (reader inst).admitted.logT data.2) =
        (if inst.frame.ranks .load != 0 then [(0 : F128), 0] else []) ++
        (if inst.frame.ranks .store != 0 then [(0 : F128), 0] else []) ∧
      ∀ x ∈ xs.store.sample.toList, x.message ⟨3, by decide⟩ = 0 := by
  intro plan
  obtain ⟨_, _, _, _, _, exchange⟩ := reached
  obtain ⟨_, _, _, _, replies, _⟩ := exchange
  have shares := SlotHandoff.gathered_shares off inst route xs data.2
    (live inst data.2 route idle)
    (fun x hx => (replies.1 x hx).1) (fun x hx => (replies.2.1 x hx).1)
  have entries : plan.host.registered.gathers = ResumeCycles.gathers off inst route xs :=
    ResumeCycles.gathers_eq off inst route xs
  refine ⟨?_, fun x hx => replies.2.2 x hx (idle .store)⟩
  rw [CrossingRegistration.zero_block xs.load, CrossingRegistration.zero_block xs.store] at shares
  rw [entries]
  exact shares

open private PublicTransfer.attachment from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.DecisionTransfer

/-- Include the initial sheet send and the public wire cast for any fixed
route. The local transcript is pulled back with the complete outcome intact. -/
theorem run_prefix (idle : ∀ f, (inst.frame.census f).live = 0)
    (committed : Committed inst data) :
    ∀ obs ∈ support ((UnreservedVerifier.run off route inst).jointRunAux data.2 data.1 true),
      obs.1.1 = data.2 ∧
      SlotPrefix.ThroughSlots off inst route data (WireShape.pull inst obs.1.2) obs.2 := by
  intro obs h
  obtain ⟨mid, hm, last, hl, eq⟩ :=
    (Choreo.mem_support_jointRunAux_bindPath_iff (p₂ := fun _ => WireShape.spec s)
      (Choreo.attachWitness (In := .empty) (SheetExtraction.sheetInterface s) inst)
      (fun _ => UnreservedVerifier.remaining off route) data.2 data.1 true obs).mp h
  obtain ⟨sent, claim, ok⟩ := PublicTransfer.attachment inst data.1 data.2 mid hm
  have unit : mid.2.1.2 = () := Subsingleton.elim _ _
  rw [ok, Option.isSome_some, claim, unit] at hl
  have localRun := (UnreservedVerifier.remaining_support off route inst data true last).mp hl
  rw [eq]
  exact ⟨sent, noLive off inst route data idle committed _ localRun⟩

end Prefix

end BinaryJoltQed.Piop.Composition.Epoch1.IdlePrefix
