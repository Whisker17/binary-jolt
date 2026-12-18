import BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.Disjoint
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.Residuals
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Shared.Tail

/-!
# Base memory checks at the router point

The two bytecode continuations authenticate the same six low slot coordinates
and cycle point as the read batch. Decoded crossings rule out overlap between
the native RAM increment and each port read, including reads by stores.
-/

namespace BinaryJoltQed.Piop.Composition.Configured.BaseResiduals

open Interactive Interaction Protocol Memory Reduce.Ports Router Verifier.Transcript
open Integer Integer.Bridge Openings

variable {s : Spec.Shape} {inst : Spec.Instance s} {B : OracleBundle}

private theorem of_reports {a : Verifier.Admitted} {g : PortGeometry}
    {v : Reduce.Cycles.TableView a B} {n : Bytecode.NativeConfiguration a}
    {p : PortPlacement g v} {b : B.Data → BitTable a} {r : RouterClaims a g}
    {o : Bytecode.Occupancy} {d : B.Data} {records : List Rv64i.StraddleRecord}
    {rest : MemoryClaims n p → Batches B} {extra : MemoryClaims n p → Prop}
    (reports : Shared.TailReports s n p b r o d records rest extra)
    (disjoint : Read.PortReadsDisjoint (readConfig n) (readHooks n p) (b d) d) :
    (memory n p b r rest).Proves s d
      (AtPoint n (readHooks n p) (b d) d (r.slot ∘ Slots.bitSlot) r.cycle) :=
  checked n p b r o d rest reports.rows reports.missing reports.occupied reports.cycles
    reports.ram reports.geometry (fun _ => disjoint) reports.last

/-- Without a reservation the original opening authenticates the bytecode and
port reports. The native router supplies zero advice and the occupied cells.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
theorem native_point (inst : Spec.Instance s) (scope : s.configuration.InScope = true)
    (empty : s.placement.integer = none) (d : Witness s) (facts : CrossingFacts inst d)
    (r : RouterClaims (nativeContext inst) (PortGeometry.ofAdmitted inst.admitted))
    (off : r.advice = 0)
    (cells : r.cells.isSome = !(occupiedFamilies (PortGeometry.ofAdmitted inst.admitted)).isEmpty) :
    let n := nativeConfiguration inst
    let rows := native_rows inst
    let v := traceView s (nativeContext inst)
    let p := portPlacement rows v rfl (PortGeometry.ofAdmitted inst.admitted) rfl
    let b : (original s).Data → BitTable (nativeContext inst) := fun data cycle =>
      data ⟨0, Nat.two_pow_pos _⟩ (Fin.cast (congrArg (2 ^ ·) rows.1) cycle)
    Decodes p d →
    (memory n p b r (emptyBytecode scope n rows b p (families_enabled inst)
      (.original (originalAccess v)))).Proves s d
      (AtPoint n (readHooks n p) (b d) d (r.slot ∘ Slots.bitSlot) r.cycle) := by
  intro n rows v p b decoded
  exact of_reports (Shared.empty_reports inst scope empty d r off cells)
    (StraddlePlacement.disjoint_of_crossing inst d n p inst.decodeStraddle d rows rfl rfl rfl
      (port_rectangles rows rfl rfl) (fun _ _ => rfl) decoded (b d) (original_trace rows.1 d) facts)

set_option maxRecDepth 4096 in
set_option maxHeartbeats 800000 in
/-- Record preparation preserves the gather point. The reduction combines the bytecode
host's pointer claims with the outer report's advice claims for the opening check.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`,
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify`,
`crates/binary-jolt-verifier/src/verifier/reduce.rs::family_claims`,
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
theorem gather_point (live : LivePlan inst) {read : B.Data → Witness s}
    (v : BridgeView B) (matched : live.Matches read v)
    (p : PortPlacement (portGeometry inst v.straddleLoad v.straddleStore) (committedTable v))
    (rects : p.configured.placement.rects = s.placement.rects)
    (cert : PointerCertificateView v) (reads : List BridgeRead) (endpoints : MEndpoints)
    (opening : LastOpening (committedTable v)) (d : B.Data)
    (ordered : ReadPlanMatches v reads.get) (ok : AccessCorrect opening)
    (facts : CrossingFacts inst (read d)) (decoded : Decodes p d)
    (cov : CoverageOutput v.logRecords v.sourceCount v.registration.endpointCount)
    (record : SlotRecord v) :
    let host := gatherHost inst v p cov record reads
    ∀ l y o, let out := host.batch.output l y o
      (live.afterCycles v p cert reads endpoints opening cov record out).Proves s d
        (AtPoint v.bytecode (readHooks v.bytecode p) (v.trace d) d
          (record.result.1 ∘ Slots.bitSlot) y) := by
  intro host l y o out
  let router := routerClaims (portGeometry inst v.straddleLoad v.straddleStore)
    record.projectInput y o.1.1 l o.2
  have disjoint := StraddlePlacement.disjoint_of_crossing inst (read d) v.bytecode p v.straddles d
    matched.native (congrFun matched.records d) (live.geometry_eq matched) matched.sheets rects
    (fun j z => congrArg Records.boolField (matched.cells d j z)) decoded (v.trace d)
    (matched.commitment.trace d) facts
  unfold LivePlan.afterCycles
  refine Batches.proves_step (M := fun _ => AtPoint v.bytecode (readHooks v.bytecode p)
    (v.trace d) d (record.result.1 ∘ Slots.bitSlot) y) (.direct fun _ h => h.2) ?_
  intro tr
  exact of_reports (Shared.live_reports live v matched p rects cert reads endpoints opening d
    ordered ok host.weights router _ (by apply router_shared)) disjoint

end BinaryJoltQed.Piop.Composition.Configured.BaseResiduals
