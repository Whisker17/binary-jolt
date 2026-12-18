import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Suffix

/-!
# Last reports at the memory router

Both bytecode continuations prove the input claims for each memory report at the
given router. The read and value batches preserve a witness at the router's bit
point, including the reduction that checks the pending opening.
-/

noncomputable section
namespace BinaryJoltQed.Piop.Composition.Configured.Shared

open Interactive Interaction Protocol Reduce.Ports Reduce.Cycles Memory Verifier.Transcript
open Hosted Integer Integer.Bridge Ledger Openings
open private projected_read_point from BinaryJoltQed.Piop.Composition.Proofs.Honest.Memory
open private carry_fixed from BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Tail

variable {s : Spec.Shape} {inst : Spec.Instance s} {B : OracleBundle} {a : Verifier.Admitted}
  {v : TableView a B} {g : PortGeometry} {n : Bytecode.NativeConfiguration a}
  {p : PortPlacement g v} {b : B.Data → BitTable a} {r : RouterClaims a g}
  {o : Bytecode.Occupancy} {d : B.Data} {records : List Rv64i.StraddleRecord}
  {rest : MemoryClaims n p → Batches B} {extra : MemoryClaims n p → Prop}

/-- The bytecode continuation proves the reports before the read check uses them.
The host determines the additional claims at the same memory report.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
structure TailReports (s : Spec.Shape) (n : Bytecode.NativeConfiguration a)
    (p : PortPlacement g v) (b : B.Data → BitTable a) (r : RouterClaims a g)
    (o : Bytecode.Occupancy) (d : B.Data) (records : List Rv64i.StraddleRecord)
    (rest : MemoryClaims n p → Batches B) (extra : MemoryClaims n p → Prop) : Prop where
  rows : (fun j => sheetZero (v.traceRow d j)) = fieldTable (b d)
  missing : o.advice = false → r.advice = 0
  occupied : r.cells.isSome = o.straddle
  cycles : a.logT = s.logT
  ram : (readConfig n).logKRam = s.logKRam.toNat
  geometry : g = headerPorts s
  history : History n p (b d) records d
  reports : ∀ m : MemoryClaims n p, m.router = r →
    (rest m).Proves s d (LastReports o m d (b d) ∧ extra m)

namespace TailReports

variable (h : TailReports s n p b r o d records rest extra)

include h

/-- The input to the full read check keeps the actual router for every continuation. -/
theorem last (m : MemoryClaims n p) (hr : m.router = r) :
    (rest m).Proves s d (LastReports o m d (b d)) :=
  (h.reports m hr).mono And.left

set_option maxHeartbeats 800000 in
/-- Read and value evaluation leave the data unchanged. The read output fixes the
six low slot coordinates of the report that supplies the last opening.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
theorem at_router :
    (memory n p b r rest).Proves s d
      (∃ m : MemoryClaims n p, m.router = r ∧ m.reads.p = (readSource n r).toInput.p ∧
        LastReports o m d (b d) ∧ extra m) := by
  let P := ∃ m : MemoryClaims n p, m.router = r ∧ m.reads.p = (readSource n r).toInput.p ∧
    LastReports o m d (b d) ∧ extra m
  unfold memory
  refine Batches.proves_step (M := fun _ => P) (.direct fun _ ok => ok.2) ?_
  intro tr
  have stable := (Read.configured_certificate (readConfig n) B b d (fun _ => True)
    (memoryPlan g) (readHooks n p) (r.readInput n) (carry_fixed True)).stable tr
  have point := projected_read_point (bundle := B) (readConfig n) b d (memoryPlan g)
    (readHooks n p) (readSource n r) tr
  dsimp only
  erw [stable]
  refine Batches.proves_step (M := fun _ => P) (.direct fun _ ok => ok.2) ?_
  intro val
  let y := ((Read.configuredProtocol (readConfig n) B b (memoryPlan g) (readHooks n p)
    (r.readInput n)).eval d tr).2.1
  let u := Read.ConfiguredOutput.native (memoryPlan g) y
  have same := (Value.record_evaluation_keeps_record _ _ (valueView n p r) u d val).2.2.1
  dsimp only
  erw [same]
  let m : MemoryClaims n p := ⟨r, y, ((Value.recordProtocol _ (valueView n p r) u).eval d val).2.1.2⟩
  exact (h.reports m rfl).mono fun reports => ⟨m, rfl, point, reports⟩

/-- The projected read check also supplies the mirrors and rules out an address
failure. It needs no disjointness premise. -/
theorem checked :
    (memory n p b r rest).Proves s d
      (MemoryFacts n p (b d) records d r ∧ RouterMirrors (b d) r.slot r.cycle ∧
        (∃ m : MemoryClaims n p, m.router = r ∧ m.reads.p = (readSource n r).toInput.p ∧
          LastReports o m d (b d) ∧ extra m) ∧ ¬ LinkProof.AddressFailure n p d) := by
  have facts := checked_memory n p b r o d True rest h.rows h.rows h.missing h.occupied
    (fun m hr => (h.last m hr).mono fun reports => ⟨reports, trivial⟩)
    h.cycles h.ram h.geometry h.history
  exact (facts.and h.at_router).mono fun ⟨⟨mem, mirrors, _, valid⟩, reports⟩ =>
    ⟨mem, mirrors, reports, valid⟩

end TailReports

/-- Without an integer reservation the reduction omits integer and bridge claims.
It preserves the bytecode input points and checks native claims, mirrors and port tensors.
The verifier opens the original commitment at the point derived from the reduction rounds.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream`,
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
theorem empty_reports (inst : Spec.Instance s) (scope : s.configuration.InScope = true)
    (empty : s.placement.integer = none) (d : Witness s)
    (r : RouterClaims (nativeContext inst) (PortGeometry.ofAdmitted inst.admitted)) (off : r.advice = 0)
    (cells : r.cells.isSome = !(occupiedFamilies (PortGeometry.ofAdmitted inst.admitted)).isEmpty) :
    let n := nativeConfiguration inst
    let v := traceView s (nativeContext inst)
    let p := portPlacement (native_rows inst) v rfl (PortGeometry.ofAdmitted inst.admitted) rfl
    let b : (original s).Data → BitTable (nativeContext inst) := fun data cycle =>
      data ⟨0, Nat.two_pow_pos _⟩ (Fin.cast (congrArg (2 ^ ·) (native_rows inst).1) cycle)
    let o : Bytecode.Occupancy := ⟨false, (schedule p).occupied⟩
    let op : LastOpening v := .original (originalAccess v)
    TailReports s n p b r o d (inst.decodeStraddle d)
      (emptyBytecode scope n (native_rows inst) b p (families_enabled inst) op)
      (fun m => ∃ (out : Bytecode.ConfiguredOutput _ n o), ∃ tensors,
        out.points = (m.bytecode o).base.points ∧ Reduced m out none [] tensors op d) := by
  intro n v p b o op
  let rows := native_rows inst
  have get : ∀ j z, v.cells d j z = if cell (shape := s) d j.val z.val then 1 else 0 :=
    fun _ _ => rfl
  have binary : p.Binary d := by
    intro j z
    rw [get]
    split <;> simp
  have same := native_sheet p rows d (b d) (original_trace rows.1 d) rfl get
  have geom : FinalGeometry s v := final_geometry inst rows rfl rfl
  have hist := StraddlePlacement.history_of_rows inst d n p (b d) inst.decodeStraddle d rows
    rfl rfl rfl (port_rectangles (view := v) rows rfl rfl) get
  refine ⟨same, fun _ => off, cells, geom.cycles, ram_size inst rows, header_ports inst, hist, ?_⟩
  intro m _
  let saved := ∃ (out : Bytecode.ConfiguredOutput _ n o), ∃ tensors,
    out.points = (m.bytecode o).base.points ∧ Reduced m out none [] tensors op d
  refine (empty_bytecode_suffix (P := saved) scope n rows b p (families_enabled inst)
    op m d geom (original_agrees n rows) binary same (header_ports inst) empty
    (fun out tensors points red => ⟨out, tensors, points, red⟩)).mono ?_
  rintro ⟨bc, params, saved⟩
  obtain ⟨out, tensors, points, red⟩ := saved
  exact ⟨⟨bc, params, out, none, [], tensors, op, red⟩, out, tensors, points, red⟩

/-- Forget the extra reports to recover the original memory and address checks. -/
theorem empty_memory (inst : Spec.Instance s) (scope : s.configuration.InScope = true)
    (empty : s.placement.integer = none) (d : Witness s)
    (r : RouterClaims (nativeContext inst) (PortGeometry.ofAdmitted inst.admitted)) (off : r.advice = 0)
    (cells : r.cells.isSome = !(occupiedFamilies (PortGeometry.ofAdmitted inst.admitted)).isEmpty) :
    let n := nativeConfiguration inst
    let v := traceView s (nativeContext inst)
    let p := portPlacement (native_rows inst) v rfl (PortGeometry.ofAdmitted inst.admitted) rfl
    let b : (original s).Data → BitTable (nativeContext inst) := fun data cycle =>
      data ⟨0, Nat.two_pow_pos _⟩ (Fin.cast (congrArg (2 ^ ·) (native_rows inst).1) cycle)
    (memory n p b r (emptyBytecode scope n (native_rows inst) b p (families_enabled inst)
      (.original (originalAccess v)))).Proves s d
      (MemoryFacts n p (b d) (inst.decodeStraddle d) d r ∧ RouterMirrors (b d) r.slot r.cycle ∧
        True ∧ ¬ LinkProof.AddressFailure n p d) := by
  exact (empty_reports inst scope empty d r off cells).checked.mono
    fun ⟨mem, mirrors, _, valid⟩ => ⟨mem, mirrors, trivial, valid⟩

set_option maxRecDepth 4096 in
set_option maxHeartbeats 800000 in
/-- The live host checks the prepared bridge column and the pointer tensors followed
by the original advice. The reduction uses the opening supplied by the outer batch.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
theorem live_reports (live : LivePlan inst) {read : B.Data → Witness s}
    (view : BridgeView B) (matched : live.Matches read view)
    (p : PortPlacement (portGeometry inst view.straddleLoad view.straddleStore)
      (committedTable view))
    (rectangles : p.configured.placement.rects = s.placement.rects)
    (certificate : PointerCertificateView view) (reads : List BridgeRead) (endpoints : MEndpoints)
    (opening : LastOpening (committedTable view)) (d : B.Data)
    (ordered : ReadPlanMatches view reads.get) (ok : AccessCorrect opening) :
    ∀ (weights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
      (router : RouterClaims view.admitted (portGeometry inst view.straddleLoad view.straddleStore))
      (prepared : RecordPreparationInput view.sourceCount reads.length ×
        RecordPreparation view certificate reads.length),
    let host : BytecodeHost B :=
      ⟨view, view.admitted.dims.bytecode.1, certificate, weights, prepared.2.pointerDraws,
        schedule p, congrArg PortGeometry.logCycles p.dimensions, p.ram, rfl, rfl⟩
    let advice := endpoints.advice.map (live.physical.adviceClaim (committedTable view))
    let post := fun (m : MemoryClaims view.bytecode p) =>
      let projected := host.projectInput (m.bytecode host.occupancy) m.ports reads.get prepared
      Batches.applyBatch host.batch.run projected.1
          (PhaseMap.hosted .memoryBytecode (2 + host.schedule.occupied.toNat)) fun out =>
        let tensors := portTensors p m.ports out.2.2.1.2 1
          (shape := host.batch.shape) (shapes := host.batch.shapes) out.2.2.2
        let integer := List.ofFn (host.finish out) ++ advice
        m.reduction (host.batch.addressOutput out) projected.2 integer tensors opening
    router.cells.isSome =
      !(occupiedFamilies (portGeometry inst view.straddleLoad view.straddleStore)).isEmpty →
    TailReports s view.bytecode p view.trace router host.occupancy d (view.straddles d) post
      (fun m =>
        let projected := host.projectInput (m.bytecode host.occupancy) m.ports reads.get prepared
        (prepared, d) ∈ recordPreparationOutputLanguage view certificate weights
          (prefixHead wordBits router.slot) router.cycle reads.get ∧
        ∃ (out : Bytecode.ConfiguredOutput view.admitted view.bytecode host.occupancy),
          ∃ pointers tensors, out.points = (m.bytecode host.occupancy).base.points ∧
          Reduced m out projected.2 (pointers ++ advice) tensors opening d) := by
  intro weights router prepared host advice post cells
  let table := committedTable view
  have get : ∀ j z, table.cells d j z =
      if cell (shape := s) (read d) j.val z.val then 1 else 0 :=
    fun j z => congrArg Records.boolField (matched.cells d j z)
  have same := native_sheet p matched.native d (view.trace d) (matched.commitment.trace d) rfl get
  have geom : FinalGeometry s table := final_geometry inst matched.native rfl matched.sheets
  have geometry := (live.geometry_eq matched).trans (header_ports inst)
  have hist := StraddlePlacement.history_of_rows inst (read d) view.bytecode p (view.trace d)
    view.straddles d matched.native (congrFun matched.records d) (live.geometry_eq matched)
    matched.sheets rectangles get
  refine ⟨same, by simp [BytecodeHost.occupancy], cells, geom.cycles, ram_size inst matched.native,
    geometry, hist, ?_⟩
  intro m hr
  let projected := host.projectInput (m.bytecode host.occupancy) m.ports reads.get prepared
  let saved := ∃ (out : Bytecode.ConfiguredOutput view.admitted view.bytecode host.occupancy),
    ∃ pointers tensors, out.points = (m.bytecode host.occupancy).base.points ∧
    Reduced m out projected.2 (pointers ++ advice) tensors opening d
  refine (live_bytecode_suffix (P := saved) inst view p rfl rfl certificate weights reads.get
    prepared m d opening advice geom ok same geometry ordered (live.bridge_degrees matched certificate)
    (fun out pointers tensors points red => ⟨out, pointers, tensors, points, red⟩)).mono ?_
  rintro ⟨bc, params, prep, saved⟩
  rw [hr] at prep
  refine ⟨⟨bc, params, ?_⟩, prep, saved⟩
  obtain ⟨out, pointers, tensors, _, red⟩ := saved
  exact ⟨out, _, _, _, _, red⟩

set_option maxRecDepth 4096 in
set_option maxHeartbeats 800000 in
/-- Recover the live memory continuation, including rejection after a failed address check. -/
theorem live_tail (live : LivePlan inst) {read : B.Data → Witness s}
    (view : BridgeView B) (matched : live.Matches read view)
    (p : PortPlacement (portGeometry inst view.straddleLoad view.straddleStore)
      (committedTable view))
    (rectangles : p.configured.placement.rects = s.placement.rects)
    (certificate : PointerCertificateView view) (reads : List BridgeRead) (endpoints : MEndpoints)
    (opening : LastOpening (committedTable view)) (d : B.Data)
    (ordered : ReadPlanMatches view reads.get) (ok : AccessCorrect opening) :
    live.tailSound view p certificate reads endpoints opening d
      (LinkProof.AddressFailure view.bytecode p d) := by
  intro weights router prepared host advice rest cells
  have h := (live_reports live view matched p rectangles certificate reads endpoints opening d
    ordered ok weights router prepared cells).checked
  constructor
  · intro P recover
    refine h.mono ?_
    rintro ⟨mem, mirrors, ⟨m, hr, _, _, prep, out, pointers, tensors, points, red⟩, _⟩
    exact ⟨prep, mem, mirrors, recover m out pointers tensors hr points red⟩
  · exact fun bad => h.mono fun reports => reports.2.2.2 bad

end BinaryJoltQed.Piop.Composition.Configured.Shared
