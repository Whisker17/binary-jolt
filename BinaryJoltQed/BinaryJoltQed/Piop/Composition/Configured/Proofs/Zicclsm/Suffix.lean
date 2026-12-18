import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Tail
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Bridge.Tail
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Bytecode

/-!
# Applying the memory proof to each host

For each registered table the native rows, sheet count and port rectangles have
the dimensions prescribed by the header. The bytecode step supplies the last
reports and any consequence of the reduction, including the pointer preparation
when the integer host is occupied.
-/

noncomputable section
namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Protocol Reduce.Ports Reduce.Cycles Memory Verifier.Transcript
open Hosted Integer Integer.Bridge Ledger Openings
open private native_sheets from BinaryJoltQed.Piop.Composition.Proofs.Position.Ledger

variable {s : Spec.Shape} {inst : Spec.Instance s} {B : OracleBundle} {a : Verifier.Admitted}
  {v : TableView a B} {g : PortGeometry} {n : Bytecode.NativeConfiguration a}

theorem final_geometry (inst : Spec.Instance s) (rows : NativeRows inst n)
    (single : v.logTraceSheets = 0) (sheets : v.logCommittedSheets = s.placement.logSheets) :
    FinalGeometry s v := by
  refine ⟨rows.1, rows.2.1.trans (header_widths inst), single, ?_⟩
  intro grows
  rw [TableView.grows, single, sheets, decide_eq_true_eq] at grows
  simp only [ScheduleInputs.ofShape, native_sheets inst, ite_eq_left grows, columnRounds, sheets]

theorem ram_size (inst : Spec.Instance s) (rows : NativeRows inst n) :
    (readConfig n).logKRam = s.logKRam.toNat :=
  (congrArg Tables.logKRam (rows.2.1.trans (header_widths inst))).trans
    (Spec.shapeLayout inst).2.1.2.2.1

set_option maxRecDepth 4096 in
set_option maxHeartbeats 800000 in
theorem LivePlan.prove_tail (live : LivePlan inst) {read : B.Data → Witness s}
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
  let table := committedTable view
  let geo := portGeometry inst view.straddleLoad view.straddleStore
  have get : ∀ j z, table.cells d j z =
      if cell (shape := s) (read d) j.val z.val then 1 else 0 :=
    fun j z => congrArg Records.boolField (matched.cells d j z)
  have same := native_sheet p matched.native d (view.trace d) (matched.commitment.trace d) rfl get
  have geom : FinalGeometry s table := final_geometry inst matched.native rfl matched.sheets
  have geometry := (live.geometry_eq matched).trans (header_ports inst)
  have hist := StraddlePlacement.history_of_rows inst (read d) view.bytecode p (view.trace d)
    view.straddles d matched.native (congrFun matched.records d) (live.geometry_eq matched)
    matched.sheets rectangles get
  let post := fun (m : MemoryClaims view.bytecode p) =>
    let projected := host.projectInput (m.bytecode host.occupancy) m.ports reads.get prepared
    Batches.applyBatch host.batch.run projected.1
        (PhaseMap.hosted .memoryBytecode (2 + host.schedule.occupied.toNat)) fun out =>
      let tensors := portTensors p m.ports out.2.2.1.2 1
        (shape := host.batch.shape) (shapes := host.batch.shapes) out.2.2.2
      let integer := List.ofFn (host.finish out) ++ advice
      m.reduction (host.batch.addressOutput out) projected.2 integer tensors opening
  let prep := (prepared,d) ∈ recordPreparationOutputLanguage view certificate weights
    (prefixHead wordBits router.slot) router.cycle reads.get
  have applyTail (P : Prop)
      (recover : ∀ (m : MemoryClaims view.bytecode p)
        (out : Bytecode.ConfiguredOutput view.admitted view.bytecode host.occupancy)
        (pointers tensors : List (TensorClaim table)),
        let projected := host.projectInput (m.bytecode host.occupancy) m.ports reads.get prepared
        m.router = router → out.points = (m.bytecode host.occupancy).base.points →
        Reduced m out projected.2 (pointers ++ advice) tensors opening d → P) :
      rest.Proves s d (MemoryFacts view.bytecode p (view.trace d) (view.straddles d) d router ∧
        RouterMirrors (view.trace d) router.slot router.cycle ∧
        (prep ∧ P) ∧ ¬ LinkProof.AddressFailure view.bytecode p d) := by
    refine checked_memory view.bytecode p view.trace router host.occupancy d (prep ∧ P) post
      same same (by simp [BytecodeHost.occupancy]) cells ?_ geom.cycles
      (ram_size inst matched.native) geometry hist
    intro m hr
    let saved := ∃ (out : Bytecode.ConfiguredOutput view.admitted view.bytecode host.occupancy),
      ∃ bridge integer ports op, Reduced m out bridge integer ports op d
    refine (live_bytecode_suffix (P := saved ∧ P) inst view p rfl rfl certificate weights reads.get
      prepared m d opening advice geom ok same geometry ordered
      (live.bridge_degrees matched certificate) ?_).mono ?_
    · intro out pointers tensors points red
      exact ⟨⟨out,_,_,_,_,red⟩, recover m out pointers tensors hr points red⟩
    · rintro ⟨bc, params, claim, red, extra⟩
      rw [hr] at claim
      exact ⟨⟨bc,params,red⟩,claim,extra⟩
  constructor
  · intro P recover
    exact (applyTail P recover).mono fun h => ⟨h.2.2.1.1,h.1,h.2.1,h.2.2.1.2⟩
  · intro bad
    exact (applyTail True (by intros; trivial)).mono fun h => h.2.2.2 bad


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
  intro n v p b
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
  let o : Bytecode.Occupancy := ⟨false,(schedule p).occupied⟩
  let op : LastOpening v := .original (originalAccess v)
  refine checked_memory n p b r o d True (emptyBytecode scope n rows b p (families_enabled inst) op)
    same same (fun _ => off) cells ?_ geom.cycles (ram_size inst rows) (header_ports inst) hist
  intro m _
  let saved := ∃ (out : Bytecode.ConfiguredOutput (nativeContext inst) n o),
    ∃ bridge integer ports opening, Reduced m out bridge integer ports opening d
  refine (empty_bytecode_suffix (P := saved) scope n rows b p (families_enabled inst)
    op m d geom (original_agrees n rows) binary same (header_ports inst) empty ?_).mono
    fun h => ⟨h, trivial⟩
  exact fun out tensors _ red => ⟨out,_,_,_,_,red⟩

end BinaryJoltQed.Piop.Composition.Configured
