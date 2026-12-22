import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Bridge.Gather
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.Commitment
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CoveredCycles
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.HostRegistration
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.IntegerHost

/-!
# The selected public reader on the reserved M front

The level count determines which projection carries the original sheets.
Registration needs a constructor for every gather list before any crossing
response exists. The grouped slot continuation builds its own registration
from the actual responses. Both use the same placed native router.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.FrontPacking

open Interactive Verifier Verifier.Transcript Integer Integer.Bridge Router.Cycles
open Spec.Epoch1 (Shape Instance PlacedHeader)
open Router.Slots.Virtual (RoutedGather ConfiguredOutput)
open Commitment (reader)
open CrossingRegistration
open private CrossingRegistration.decode_encode from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.CrossingRegistration
open private CrossingRegistration.IntegerHost.configurationAt CrossingRegistration.IntegerHost.keys from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.IntegerHost
open private CrossingRegistration.IntegerHost.CoverageJoin.shape from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.CoverageJoin
open private Configured.LivePlan.prepared_no_ram Configured.LivePlan.unchanged from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Bridge.Gather

variable {B : OracleBundle} {s : Shape}

-- Only the inhabitation of a registration schema is used here. This sample
-- never enters the grouped exchange or the evaluation of a slot transcript.
private theorem sample_exists (frame : PlacedHeader) (f : Straddle.Family) :
    Nonempty (Sample frame f) := by
  let fields : Straddle.ValueFields F128 :=
    ⟨0, 0, 0, if f = .store then some 0 else none⟩
  refine ⟨⟨fun _ => 0, CrossingRegistration.encode fields f, fields, ?_, fun _ => 0⟩⟩
  apply CrossingRegistration.decode_encode
  · cases f <;> rfl
  · dsimp only [fields]
    cases f <;> simp [Straddle.ValueFields.total]

/-- The compatibility field in the front requires only the census, reserved
rank count and record dimension. They come from the same placed frame. -/
theorem registrationFor (b : BridgeView B) (p : Placement (committedTable b))
    (route : Straddle.Family → ℕ → ℕ) :
    ∀ f, (portGeometry p.frame).occupied f → ∃ c : Join.CrossingGather B,
      c.family = f ∧ c.shape.census = p.frame.census c.family ∧
      c.shape.ranks = p.frame.ranks c.family ∧ c.table.logRecords = p.frame.logRecords c.family := by
  intro f _
  obtain ⟨sample⟩ := sample_exists p.frame f
  exact ⟨sample.gather (Placed.fixed p b.bytecode route), rfl, rfl, rfl, rfl⟩

/-- The five native routers take the whole slot return for any gather list.
The raw key links are available before conversion to the hosted interface. -/
theorem configurationFor (b : BridgeView B) (p : Placement (committedTable b))
    (present : p.frame.placement.integer.isSome = true) :
    let f := cycleFamilies (portGeometry p.frame) true
    ∀ gs : List (RoutedGather B),
      let S := ConfiguredOutput ⟨b.logT⟩ f.exitShape gs
      ∃ native : NativeConfiguration b.admitted (cycleOracles b) S f.phase,
        native.OutputContract ∧
        (∀ x, native.view x = Join.cycleInput b.admitted
          (Join.slotOutput (exit := f.exitShape) gs x)) ∧
        native.batch.Opening = NativeCells f.advice f.load.isSome f.store.isSome f.exit ∧
        Nonempty (KeyLinks b.admitted B (LinkedStatement S f.phase)
          f.load.isSome f.store.isSome) := by
  intro f
  have eq : f = families p.frame :=
    congrArg (cycleFamilies (portGeometry p.frame)) present.symm
  rw [eq]
  intro gs S
  exact ⟨CrossingRegistration.IntegerHost.configurationAt b p gs, fun _ _ _ => ⟨rfl, rfl, rfl⟩,
    fun _ => rfl, rfl, ⟨CrossingRegistration.IntegerHost.keys b p gs⟩⟩

/-- The bridge on the selected bundle retains the column order of the
original message. The registered M pointer is fixed for every endpoint
order and coverage result, including an idle reservation. -/
structure Selected {u : FrontPacking} {v : u.ReaderValid} {a : u.Arithmetic}
    {queries : FrontOracles B (u.front v a).stage} (i : Instance s) (pointer : ℕ → ℕ)
    (host : u.Host v a queries) : Prop where
  admitted : host.bridge.admitted = (reader i).admitted
  bytecode : HEq host.bridge.bytecode (reader i).program
  frame : host.placed.frame = i.frame
  shape : BridgeShape host.setup.placed
  flat : ∀ data cycle column, host.bridge.pointer.cell data cycle column =
    queries.original.f data (Fin.ofNat _ (column.val / 256)) (Fin.ofNat _ cycle.val)
      (Fin.ofNat 256 column.val)
  registered : ∀ claims plan order listed inc coverage,
    (host.register claims plan order listed inc coverage).join.pointer = pointer

/-- Construct the host on the actual arithmetic branch. The reader is
fixed before the first commitment and only the extended branch has an
auxiliary projection.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream`,
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer` -/
theorem selectedHost (u : FrontPacking) (v : u.ReaderValid) (a : u.Arithmetic)
    (i : Instance s) (frame : u.frame = i.frame)
    (pub : HEq u.layout.pub (reader i).program.pub)
    (queries : FrontOracles B (u.front v a).stage)
    (branch :
      let stage := (u.front v a).stage
      (B = stage.bundle ∧ ∃ one, HEq queries (FrontOracles.single stage one)) ∨
      (a.levels.nonterminalCount ≠ 0 ∧ B = stage.extended ∧
        HEq queries (FrontOracles.multiple stage)))
    (pointer : ℕ → ℕ) :
    ∃ host : u.Host v a queries, Selected i pointer host := by
  let r := reader i
  have time : u.frame.logT = r.admitted.logT := by rw [frame]; exact r.time
  have ram : u.frame.logKRam = r.admitted.logKRam := by rw [frame]; exact r.ram
  have widths : u.frame.widths = r.admitted.widths := by rw [frame]; exact r.widths
  have cfg : r.program.configuration = u.layout.configuration := by
    rw [u.configuration, frame]
    exact r.config
  obtain ⟨b, admitted, bytecode, _, _, sheets, flat, _, build⟩ :=
    u.hostRegistration v a queries r.program time widths cfg pub.symm
  let p : Placement (committedTable b) :=
    ⟨u.frame, time.trans (congrArg Admitted.logT admitted.symm),
      ram.trans (congrArg Admitted.logKRam admitted.symm),
      widths.trans (congrArg Admitted.widths admitted.symm), sheets⟩
  have present : p.frame.placement.integer.isSome = true := congrArg Option.isSome u.selected
  obtain ⟨host, bridge, same, registered⟩ := build (branch.imp_right fun h => h.2) pointer
    (registrationFor b p (fun _ => id)) (configurationFor b p present)
  subst b
  have config : host.setup.bridge.bytecode.configuration =
      host.setup.placed.frame.registration.configuration := by
    change host.bridge.bytecode.configuration = host.placed.frame.registration.configuration
    rw [same]
    exact host.commitment.configuration.trans u.configuration
  exact ⟨host, admitted, bytecode, same.trans frame,
    CrossingRegistration.IntegerHost.CoverageJoin.shape host.setup config, flat, registered⟩

/-- Choose only the projection used by the selected terminal schedule. -/
theorem hostAtLevels (u : FrontPacking) (v : u.ReaderValid) (a : u.Arithmetic)
    (i : Instance s) (frame : u.frame = i.frame)
    (pub : HEq u.layout.pub (reader i).program.pub) (pointer : ℕ → ℕ) :
    let stage := (u.front v a).stage
    if one : a.levels.nonterminalCount = 0 then
      ∃ host : u.Host v a (FrontOracles.single stage one), Selected i pointer host
    else
      ∃ host : u.Host v a (FrontOracles.multiple stage), Selected i pointer host := by
  intro stage
  split
  · rename_i one
    exact u.selectedHost v a i frame pub (FrontOracles.single stage one)
      (.inl ⟨rfl, one, HEq.rfl⟩) pointer
  · rename_i many
    exact u.selectedHost v a i frame pub (FrontOracles.multiple stage)
      (.inr ⟨many, rfl, HEq.rfl⟩) pointer

section Original

variable {u : FrontPacking} {v : u.ReaderValid} {a : u.Arithmetic}
    {queries : FrontOracles B (u.front v a).stage}

/-- Read the original projection at the public indices. The auxiliary
payload has no coordinates in this table. -/
def originalSheets (i : Instance s) (frame : u.frame = i.frame)
    (q : FrontOracles B (u.front v a).stage) (d : B.Data) : i.frame.Sheets :=
  let sheets := u.sheets.trans (congrArg (fun f : PlacedHeader => f.placement.logSheets) frame)
  let time := u.time.trans (congrArg PlacedHeader.logT frame)
  fun x y => q.original.f d (Fin.cast (congrArg (2 ^ ·) sheets.symm) x)
    (Fin.cast (congrArg (2 ^ ·) time.symm) y)

private theorem cells_eq {l t m n : ℕ}
    (x : Fin (2 ^ l) → Fin (2 ^ t) → Fin 256 → Bool)
    (y : Fin (2 ^ m) → Fin (2 ^ n) → Fin 256 → Bool)
    (sheets : l = m) (time : t = n)
    (cells : ∀ i j k, x i j k = y (Fin.cast (congrArg (2 ^ ·) sheets) i)
        (Fin.cast (congrArg (2 ^ ·) time) j) k) : HEq x y := by
  subst m n
  exact heq_of_eq (funext fun i => funext fun j => funext fun k => cells i j k)

private theorem sheet_zero {l t m n k : ℕ}
    (x : Fin (2 ^ l) → Fin (2 ^ t) → Fin 256 → Bool)
    (y : Fin (2 ^ m) → Fin (2 ^ n) → Fin 256 → Bool)
    (sheets : l = m) (time : t = n) (height : n = k) (same : HEq x y) :
    HEq (x ⟨0, Nat.two_pow_pos _⟩)
      (fun j : Fin (2 ^ k) => y ⟨0, Nat.two_pow_pos _⟩
        (Fin.cast (congrArg (2 ^ ·) height.symm) j)) := by
  subst m n k
  obtain rfl := eq_of_heq same
  rfl

private theorem placed_cells (host : u.Host v a queries) (d : B.Data) :
    HEq (queries.original.f d) (host.placed.witness d) :=
  cells_eq (queries.original.f d) (host.placed.witness d) host.setup.sheets
    (host.placed.trace.trans host.commitment.traceLength).symm (host.cells d)

/-- The native member of the joint batch is the routed witness used by
the grouped slots. Its history is decoded from the placed cells. -/
theorem Host.joint_outer (host : u.Host v a queries) (d : B.Data) :
    host.bridge.trace d = Placed.trace host.placed d ∧
    jointWitness host.placed d =
      outerWitness (oracles := cycleOracles host.bridge) host.placed host.bridge.bytecode d := by
  have trace : host.bridge.trace d = Placed.trace host.placed d :=
    eq_of_heq ((host.commitment.trace d).trans
      (sheet_zero (queries.original.f d) (host.placed.witness d) host.setup.sheets
        (host.placed.trace.trans host.commitment.traceLength).symm host.placed.trace
        (placed_cells host d)))
  refine ⟨trace, ?_⟩
  unfold jointWitness
  rewrite [trace]
  rfl

private theorem joint_transport {b : BridgeView B} (p : Placement (committedTable b))
    (d : B.Data) {f : PlacedHeader} {adm : Admitted}
    (program : Memory.Bytecode.NativeConfiguration adm) (bits : f.Sheets) (tab : BitTable adm)
    (context : b.admitted = adm) (bytecode : HEq b.bytecode program)
    (frame : p.frame = f) (cells : HEq (p.witness d) bits) (trace : HEq (b.trace d) tab) :
    let rows := (f.decodeTable bits .load).live ++ (f.decodeTable bits .store).live
    let routes := Router.Slots.canonicalRoutes program.configuration adm.widths
      adm.lowestAddress.toBitVec ((portGeometry f).occupied .load)
    Placed.rows p d = rows ∧
      HEq (jointWitness p d) (Constraints.Run.Epoch1.routedWitness adm.widths
        (fieldTable (admitted := adm) tab) rows program.pub routes) := by
  subst adm f
  obtain rfl := eq_of_heq bytecode
  obtain rfl := eq_of_heq cells
  obtain rfl := eq_of_heq trace
  exact ⟨rfl, HEq.rfl⟩

/-- Every original cell, the sheet-zero trace, and both live lists at
the chosen reader give the very native witness used for the joint claim.
The bridge's separate straddle decoder is not used in this equality.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_batch` -/
theorem Selected.joint {i : Instance s} {pointer : ℕ → ℕ} {host : u.Host v a queries}
    (matchReader : Selected i pointer host) (d : B.Data) :
    let r := reader i
    let bits := originalSheets (u := u) (v := v) (a := a) i
      (host.same.symm.trans matchReader.frame) queries d
    let tab : BitTable r.admitted := fun j =>
      bits ⟨0, Nat.two_pow_pos _⟩ (Fin.cast (congrArg (2 ^ ·) r.time.symm) j)
    let rows := (i.frame.decodeTable bits .load).live ++ (i.frame.decodeTable bits .store).live
    let routes := Router.Slots.canonicalRoutes r.program.configuration r.admitted.widths
      r.admitted.lowestAddress.toBitVec ((portGeometry i.frame).occupied .load)
    HEq (host.placed.witness d) bits ∧ HEq (host.bridge.trace d) tab ∧
      Placed.rows host.placed d = rows ∧
      HEq (jointWitness host.placed d) (Constraints.Run.Epoch1.routedWitness r.admitted.widths
        (fieldTable (admitted := r.admitted) tab) rows r.program.pub routes) := by
  intro r bits tab rows routes
  have frame := host.same.symm.trans matchReader.frame
  have sheets := u.sheets.trans (congrArg (fun f : PlacedHeader => f.placement.logSheets) frame)
  have time := u.time.trans (congrArg PlacedHeader.logT frame)
  have original : HEq (queries.original.f d) bits :=
    cells_eq (queries.original.f d) bits sheets time (fun _ _ _ => rfl)
  have cells := (placed_cells host d).symm.trans original
  have trace : HEq (host.bridge.trace d) tab :=
    (host.commitment.trace d).trans (sheet_zero (queries.original.f d) bits sheets time r.time original)
  exact ⟨cells, trace, joint_transport host.placed d r.program bits tab
    matchReader.admitted matchReader.bytecode matchReader.frame cells trace⟩

end Original

section Sources

variable {b : BridgeView B} {p : Placement (committedTable b)}

private theorem independent (view : BridgeView B) (source : SourceId)
    (pre : source ≠ .ramPre) (post : source ≠ .ramPost)
    (rows : B.Data → List Rv64i.StraddleRecord) :
    ({ view with straddles := rows } : BridgeView B).nativeSource source =
      view.nativeSource source := by
  cases source with
  | ramPre => exact (pre rfl).elim
  | ramPost => exact (post rfl).elim
  | _ => rfl

/-- Only the two RAM sources inspect the bridge's own straddle list.
Neither is requested by M, even after the native endpoints are rebound.
The same exclusion holds at the terminal on arbitrary opened values.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic`,
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::native_claim` -/
theorem preparedSource (view : BridgeView B) {counts : Integer.Records.MOpcode → ℕ}
    (prepared : view.composition = Integer.Records.preparedComposition counts)
    (index : Fin view.sourceCount) :
    let source := view.registration.source index
    source ≠ .ramPre ∧ source ≠ .ramPost ∧
    (∀ rows : B.Data → List Rv64i.StraddleRecord,
      ({ view with straddles := rows } : BridgeView B).sourceTable index = view.sourceTable index) ∧
    ∀ (op : CycleValues true view.straddleLoad view.straddleStore) (ram : F128)
      (read : ℕ → F128) (x : Fin wordBits → F128),
      source.nativeClaim ({op with base := {op.base with ramRead := ram}} :
        CycleValues true view.straddleLoad view.straddleStore).sources read x =
        source.nativeClaim op.sources read x := by
  intro source
  have mem : source ∈ view.composition := List.mem_ofFn.mpr ⟨index, rfl⟩
  rw [prepared] at mem
  obtain ⟨pre, post⟩ := Configured.LivePlan.prepared_no_ram counts source mem
  exact ⟨pre, post, independent view source pre post,
    fun op ram read x => Configured.LivePlan.unchanged op ram source read x pre post⟩

/-- At the actual coverage return, use the selected point, values and
coefficients of each crossing. The native RAM opening includes the live
store history even though M's own sources are independent of that word.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body`,
`crates/binary-jolt-verifier/src/proof/router_cycle/stream.rs::CycleInputs::read_native` -/
theorem sampledHost (front : IntegerLayout p) (fit : BridgeShape p) (pointer : ℕ → ℕ)
    (route : Straddle.Family → ℕ → ℕ) (cov : Coverage b) (xs : Selections p.frame) :
    let m := IntegerHost.CoveredCycles.joined front fit pointer route cov xs
    let host := m.toJoinHost
    let src := Placed.fixed p b.bytecode route
    let weights := gatherWeight b.registration b.live cov.membershipPoint cov.coefficients
    m.pointer = pointer ∧ m.coverage = cov ∧
      host.registered.load = xs.load.entry src ∧ host.registered.store = xs.store.entry src ∧
      host.registered.gathers ≠ [] ∧
      host.registered.gathers = mGathers b weights cov.gatherValues pointer ++
        ((xs.load.entry src).toList ++ (xs.store.entry src).toList).flatMap
          (fun c => [c.gather, c.ram]) ∧
      (∀ d : B.Data, jointWitness p d =
        (IntegerHost.CoveredCycles.integer front fit pointer route cov xs).checked.routed d) ∧
      ∀ (linked : LinkedStatement host.Statement host.phase)
        (point : Fin b.logT → F128) (d : B.Data),
        let slot := host.native.view linked.statement
        let ram := Constraints.Run.Epoch1.ramRead b.admitted.widths (fieldTable (b.trace d))
          (Placed.rows p d) b.bytecode.pub
        (host.values (host.native.batch.openingAt linked point d)).base.ramRead =
          tableAt b.admitted ram (Protocol.EvalContext.slice slot.slotPoint 0 6) point := by
  intro m host src weights
  obtain ⟨nonempty, order⟩ := IntegerHost.CoveredCycles.registration front pointer route cov xs
  exact ⟨rfl, rfl, rfl, rfl, nonempty, order,
    jointWitness_eq (bridge := b) p (IntegerHost.CoveredCycles.integer front fit pointer route cov xs),
    fun _ _ _ => rfl⟩

end Sources

end BinaryJoltQed.Piop.Composition.Epoch1.FrontPacking
