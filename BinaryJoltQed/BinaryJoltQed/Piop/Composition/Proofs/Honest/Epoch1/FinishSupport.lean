import BinaryJoltQed.Piop.Composition.Proofs.Honest.Columns
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.LiveReply
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PacketClaims
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.RecordValueChecked
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ResumeCycles

/-!
# Completing the final reduction on the original epoch-1 sheets

The native and added columns read sheet zero at their reported points. The
ordered packet uses the full placement, including the store increment at the
earlier value point. The same sheet datum reaches the final opening in either
closure branch.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.FinishSupport

open Interactive Interaction Verifier Verifier.Transcript Router.Cycles Integer.Bridge
open Reduce.Cycles Reduce.Ports.Epoch1
open Reduce.Ports (PortClaimsHold)
open PacketClaims (Canonical Added Blocks Delta reductionInput columnAt)
open CrossingRegistration
open private cycleUpstream column_sum reduction_complete from
  BinaryJoltQed.Piop.Composition.Proofs.Honest.Reduction
open private increment_columns from BinaryJoltQed.Piop.Composition.Proofs.Honest.Columns

variable {a : Admitted} {B : OracleBundle}

/-- Reindex the two actual lists, including the empty family case. The mirror
indices range precisely over the certified chunks. -/
theorem list_holds (v : TableView a B) (base : StageInput a)
    (added : List (AddedColumnClaim 256)) (families : List (TensorClaim v)) (d : B.Data)
    (single : v.logTraceSheets = 0) (native : Canonical v base d)
    (columns : Added v added d (pointOf base.r₃)) (tensors : PortClaimsHold v d families) :
    InputClaimsHold v (reductionShape a added.length families.length)
      (reductionInput v base added families) d := by
  let shape := reductionShape a added.length families.length
  let input := reductionInput v base added families
  refine (reduceCycles_input_claims_iff v shape cycleUpstream input d).mpr
    ⟨native.1, ?_, ?_, ?_⟩
  · intro i
    have width : v.traceColumns = 256 := by simp [TableView.traceColumns, single]
    refine (columns (added.get i) (added.get_mem i)).trans ?_
    unfold columnAt
    refine Finset.sum_congr rfl fun j _ => congrArg (_ * ·) ?_
    exact (column_sum width (added.get i) (v.traceRow d j)).symm
  · intro i
    have count : familySize shape = families.length := by
      simp only [shape, reductionShape, familySize]
      split <;> simp_all only [Option.getD_none, Option.getD_some]
    exact (tensors _ (families.get_mem (Fin.cast count i))).symm
  · intro k
    let M := certifiedMirrorSet a.widths
    have mem : mirrorIndex M k ∈ M.chunks := by
      have indexed : mirrorIndex M k ∈ Set.range (mirrorIndex M) := ⟨k, rfl⟩
      rw [mirrorIndex, Finset.range_orderEmbOfFin] at indexed
      exact indexed
    exact native.2 (mirrorIndex M k) (Finset.mem_filter.mp mem).2

/-- The optional fourth field precedes the blocks from the occupied endpoints.
List membership preserves every claim, including repeated targets.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/claims.rs::PortClaims::take_straddles` -/
theorem packet_holds {v : TableView a B} (p : Placement v)
    (packet : Packet (.ofPlaced p.frame)) (d : B.Data)
    (binary : ∀ i j, v.cells d i j = 0 ∨ v.cells d i j = 1)
    (blocks : Blocks packet (placedRows p.frame (p.bit d)))
    (delta : Delta packet (placedRows p.frame (p.bit d))) :
    PortClaimsHold v d (packet.tensors p) := by
  intro claim member
  unfold Packet.tensors at member
  obtain ⟨cell, ordered, rfl⟩ := List.mem_map.mp member
  refine (tensor_eval p cell d binary).trans ?_
  change cell.eval (placedRows p.frame (p.bit d)) = cell.target
  unfold Packet.ordered at ordered
  rcases List.mem_append.mp ordered with head | rest
  · obtain ⟨inc, present, rfl⟩ := List.mem_map.mp head
    exact (delta inc (Option.mem_def.mp (Option.mem_toList.mp present))).symm
  · obtain ⟨family, occupied, block⟩ := List.mem_flatMap.mp rest
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp block
    exact (packet.field_eval family i _).trans
      (congrFun (blocks family (List.mem_filter.mp occupied).2) i).symm

section OriginalSheets

variable {f : Spec.Epoch1.PlacedHeader} {ht : f.logT = a.logT} {hr : f.logKRam = a.logKRam}
    {hw : f.widths = a.widths} {host : JoinHost a (Original.oracles f a ht)}
    (s : CycleSource host (Original.placement f a ht hr hw))
    (y : CycleResult host s.links (Original.placement f a ht hr hw))
    (claims : MemoryClaims (geometry := portGeometry f) s.native (Original.table f a)
      ((Crossings.fromRouter y.after).sources s.records))

/-- The optional load increment and the single relative address use the same
six slot coordinates and the router cycle point. -/
def RouterColumns (d : f.Sheets) : Prop :=
  let bit := Protocol.EvalContext.slice (s.slotPoint y) 0 6
  let cycle := host.cyclePoint y.after.output
  (∀ load, (s.keyOpenings y).values.increment load =
    Router.Cycles.tableAt a (Protocol.Tables.incTable (fieldTable (s.trace d))) bit cycle) ∧
  (∀ on, ((s.keyOpenings y).cells.cells on).address =
    Protocol.EvalContext.mleAt cycle (fun j => addressValue a.widths bit (s.trace d j)))

/-- Convert the router reports to the exact ordered added list. No integer
column is available on this branch, even when the configuration enables M.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::from_upstream` -/
theorem added_of_router (off : f.placement.integer.isSome = false)
    (bridge : f.placement.integer.isSome = true → Option (AddedColumnClaim 256))
    (d : f.Sheets) (reported : RouterColumns s y d) :
    Added (Original.table f a) (s.addedColumns y bridge) d (host.cyclePoint y.after.output) := by
  have rows : (fun j => sheetZero ((Original.table f a).traceRow d j)) =
      fieldTable (s.trace d) :=
    RecordValueChecked.same_trace s y d (Original.binary f a d)
  have row (j : Fin (2 ^ a.logT)) :
      sheetZero ((Original.table f a).traceRow d j) = fieldTable (s.trace d) j :=
    congrFun rows j
  let bit := Protocol.EvalContext.slice (s.slotPoint y) 0 6
  intro col mem
  dsimp only [CycleSource.addedColumns] at mem
  change col.value = ∑ j, Protocol.eq (host.cyclePoint y.after.output) (Protocol.bits j) *
    ∑ k, col.columnWeight k * sheetZero ((Original.table f a).traceRow d j) k
  rcases List.mem_append.mp mem with earlier | address
  · rcases List.mem_append.mp earlier with load | integer
    · split at load
      next present =>
        obtain rfl := List.mem_singleton.mp load
        refine (reported.1 present).trans ?_
        rw [Router.Cycles.tableAt, Protocol.EvalContext.mleAt]
        refine Finset.sum_congr rfl fun j _ => congrArg (_ * ·) ?_
        rw [row j]
        exact increment_columns (fieldTable (s.trace d)) j bit
      next => contradiction
    · split at integer
      next present => exact (Bool.false_ne_true (off.symm.trans present)).elim
      next => contradiction
  · split at address
    next present =>
      obtain rfl := List.mem_singleton.mp address
      refine (reported.2 present).trans ?_
      unfold Protocol.EvalContext.mleAt
      refine Finset.sum_congr rfl fun j _ => congrArg (_ * ·) ?_
      rw [row j]
      change addressValue a.widths bit (s.trace d j) =
        ∑ k, addressValue f.widths bit (fun i => i == k) * fieldTable (s.trace d) j k
      rw [hw]
      exact address_linear a.widths bit (s.trace d j)
    next => contradiction

open BinaryJoltQed.Records.PublicTiles (cubeWeight)

/-- Recover the earlier increment from the checked store message. The
registration can use any fixed pointer source. Only the message is evaluated
on the sheets, and its tensor covers every allocated rank.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
theorem delta_of_reply (out : s.BytecodeResult []) (d : f.Sheets)
    (sel : Selection f .store) (src : Sources (Original.bundle f))
    (registered : host.registered.store = sel.entry src)
    (reply : ∀ x, sel.sample = some x →
      x.message = Commitment.liveMessage (Original.placement f a ht hr hw) s.native .store x.point d) :
    Delta (s.packet y claims out.ports.draws out.ports.point out.ports.fields)
      (placedRows f ((Original.placement f a ht hr hw).bit d)) := by
  intro inc sent
  change increment (Crossings.fromRouter y.after) = some inc at sent
  cases found : Crossings.fromRouter y.after .store with
  | none => simp [increment, found] at sent
  | some entry =>
    obtain ⟨mem, kind⟩ := registered_of_selected (host := host) (after := y.after) found
    change entry.crossing ∈ host.registered.load.toList ++ host.registered.store.toList at mem
    have store : entry.crossing ∈ (sel.entry src).toList := by
      rcases List.mem_append.mp mem with load | store
      · have wrong := (host.registered.load_kind _ (Option.mem_toList.mp load)).symm.trans kind
        cases wrong
      · rw [registered] at store
        exact store
    have hit : sel.entry src = some entry.crossing := Option.mem_def.mp (Option.mem_toList.mp store)
    unfold Selection.entry at hit
    obtain ⟨x, picked, same⟩ := Option.map_eq_some_iff.mp hit
    let p := Original.placement f a ht hr hw
    have info := reported_increment p s.native d x (Original.binary f a d)
    obtain ⟨target, fourth⟩ : ∃ t, x.sent.delta = some t :=
      ⟨x.sent.delta.getD 0, info.1⟩
    let actual : Increment := ⟨cubeWeight (records x.point), theta x.point, target⟩
    have selected : increment (Crossings.fromRouter y.after) = some actual := by
      have identified : entry = { entry with crossing := x.gather src } :=
        congrArg (fun g => { entry with crossing := g }) same.symm
      rw [identified] at found
      simp [increment, found, Sample.gather, fourth, actual]
      rfl
    have equal := Option.some.inj (sent.symm.trans selected)
    subst inc
    have evaluated := sub_eq_zero.mp (info.2.2.1 (reply x picked))
    have target_eq : target = x.sent.delta.getD 0 := by rw [fourth, Option.getD_some]
    refine Eq.trans ?_ (tensor_eval p (Packet.deltaClaim (.ofPlaced f) actual) d
      (Original.binary f a d))
    exact target_eq.trans evaluated.symm

/-- Build the literal configured input of the unreserved finish. Only the
integer prefix disappears. The list of crossing tensors is left intact. -/
theorem finish_input (out : s.BytecodeResult []) (off : f.placement.integer.isSome = false)
    (d : f.Sheets)
    (native : Canonical (Original.table f a) (s.nativeInput y claims out.address) d)
    (columns : RouterColumns s y d)
    (blocks : Blocks (s.packet y claims out.ports.draws out.ports.point out.ports.fields)
      (placedRows f ((Original.placement f a ht hr hw).bit d)))
    (delta : Delta (s.packet y claims out.ports.draws out.ports.point out.ports.fields)
      (placedRows f ((Original.placement f a ht hr hw).bit d))) :
    let v := Original.table f a
    let p := Original.placement f a ht hr hw
    let integer : f.placement.integer.isSome = true → IntegerClaims v :=
      fun present => False.elim (Bool.false_ne_true (off.symm.trans present))
    let packet := s.packet y claims out.ports.draws out.ports.point out.ports.fields
    let added := s.addedColumns y (fun i => (integer i).bridge)
    let first := if i : f.placement.integer.isSome then (integer i).tensors else []
    let families := first ++ packet.tensors p
    let base := s.nativeInput y claims out.address
    InputClaimsHold v (reductionShape a added.length families.length)
      (reductionInput v base added families) d := by
  intro v p integer packet added first families base
  refine list_holds v base added families d rfl native ?_ ?_
  · have cycle : pointOf base.r₃ = host.cyclePoint y.after.output := by
      funext j
      change (Vector.ofFn (host.cyclePoint y.after.output))[j] = _
      simp
    rw [cycle]
    exact added_of_router s y off (fun i => (integer i).bridge) d columns
  · have absent : ¬ f.placement.integer.isSome = true := Bool.eq_false_iff.mp off
    have nil : first = [] := by simp only [first, dite_eq_right absent]
    change PortClaimsHold v d (first ++ packet.tensors p)
    rw [nil, List.nil_append]
    exact packet_holds p packet d (Original.binary f a d) blocks delta

/-- Both direct and deferred closures use the reduction's own return and
the original oracle access, with no extra assumption on the final query.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
theorem finish_complete (out : s.BytecodeResult []) (off : f.placement.integer.isSome = false)
    (d : f.Sheets)
    (native : Canonical (Original.table f a) (s.nativeInput y claims out.address) d)
    (columns : RouterColumns s y d)
    (blocks : Blocks (s.packet y claims out.ports.draws out.ports.point out.ports.fields)
      (placedRows f ((Original.placement f a ht hr hw).bit d)))
    (delta : Delta (s.packet y claims out.ports.draws out.ports.point out.ports.fields)
      (placedRows f ((Original.placement f a ht hr hw).bit d))) :
    (s.finish y claims out.address
      (fun present => False.elim (Bool.false_ne_true (off.symm.trans present)))
      out.ports.draws out.ports.point out.ports.fields
      (.original (Original.access f a))).CompleteAt d := by
  unfold CycleSource.finish
  extract_lets packet added first families shape input
  exact reduction_complete input (.original (Original.access f a)) d
    (finish_input s y claims out off d native columns blocks delta) (Original.agrees f a ht)

end OriginalSheets

open Spec.Epoch1 (Shape Instance)
open Commitment (reader)

/-- The resumed plan registers the store selection itself. A truthful message
for that selection supplies the independent delta even at zero live count.
The remaining reports refer to the same cycle, memory and bytecode returns.
`crates/binary-jolt-verifier/src/verifier/reduce.rs::verify_stream` -/
theorem resume_complete {shape : Shape} (off : shape.placement.integer = none)
    (i : Instance shape) (route : Straddle.Family → ℕ → ℕ) (xs : Selections i.frame)
    (d : i.frame.Sheets)
    (reply : ∀ x, xs.store.sample = some x →
      x.message = Commitment.liveMessage (ResumeCycles.placement i) (reader i).program
        .store x.point d) :
    let plan := ResumeCycles.plan off i route xs
    let p := ResumeCycles.placement i
    let s := plan.source
    let v := Original.table i.frame (reader i).admitted
    ∀ (y : CycleResult plan.host s.links p)
      (claims : MemoryClaims (geometry := portGeometry i.frame) s.native v
        ((Crossings.fromRouter y.after).sources s.records)) (out : s.BytecodeResult []),
      Canonical v (s.nativeInput y claims out.address) d →
      RouterColumns s y d →
      Blocks (s.packet y claims out.ports.draws out.ports.point out.ports.fields)
        (placedRows i.frame (p.bit d)) →
      (s.finish y claims out.address
        (fun present => False.elim (Bool.false_ne_true (plan.absent.symm.trans present)))
        out.ports.draws out.ports.point out.ports.fields
        (.original (Original.access i.frame (reader i).admitted))).CompleteAt d := by
  intro plan p s v y claims out native columns blocks
  refine finish_complete s y claims out plan.absent d native columns blocks ?_
  exact delta_of_reply s y claims out d xs.store (ResumeCycles.sources i route) rfl reply

end BinaryJoltQed.Piop.Composition.Epoch1.FinishSupport
