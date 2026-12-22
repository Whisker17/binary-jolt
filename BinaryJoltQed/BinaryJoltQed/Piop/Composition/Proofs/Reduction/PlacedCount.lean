import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.Native
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PhysicalWeights
import BinaryJoltQed.Piop.Ports.Proofs.Run.ExtractAgreement

/-!
# Native counts from the placed LinkCount members

The public class tags split the Variant source back into the two live tables.
Each rank contributes once, even when several ranks name the same cycle. The
record member uses the cycle point of the native opening, with the same low
coordinate first. A reserved family with an empty live prefix still opens zero.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.Native

open Verifier Verifier.Transcript
open Router.Cycles (ConfiguredOracles)
open Integer.Bridge (CycleValues)
open Reduce.Cycles (TableView)
open Reduce.Ports (StraddleFamily occupiedFamilies)
open Reduce.Ports.Epoch1 (Draws parameters placedRows linkCountMember
  linkCount_eq MemberKind weight_bits)
open Constraints.Run.Epoch1 (familyCount)
open Protocol.EvalContext (mleAt)
open BinaryJoltQed.Records.PublicTiles (cubeWeight)
open private Constraints.Run.Epoch1.live_count from
  BinaryJoltQed.Piop.Ports.Proofs.Run.ExtractAgreement

private theorem tagged_count {f : Straddle.Family} (t : Straddle.Table f)
    (wanted : Straddle.Family) (j : ℕ) :
    ((t.live.filter fun r => r.2.cycle == j && r.1.kind.isStore == (wanted == .store)).length :
      F128) = if f = wanted then Straddle.countTable t.records j else 0 := by
  have tags : ∀ q ∈ f.pairs, (q.kind.isStore == (wanted == .store)) = decide (f = wanted) := by
    cases f <;> cases wanted <;> decide
  have selected :
      (t.live.filter fun r => r.2.cycle == j && r.1.kind.isStore == (wanted == .store)) =
      (t.live.filter fun r => r.2.cycle == j && decide (f = wanted)) := by
    apply List.filter_congr
    intro r hr
    unfold Straddle.Table.live at hr
    obtain ⟨i, _, entry⟩ := List.mem_filterMap.mp hr
    obtain ⟨⟨flag, _⟩, _, rfl⟩ := Option.map_eq_some_iff.mp entry
    exact congrArg (fun b => ((t.row i).cycle == j) && b)
      (tags (f.pair flag) (List.get_mem _ _))
  rw [selected]
  by_cases same : f = wanted
  · simp only [decide_eq_true same, Bool.and_true, ite_eq_left same,
      Constraints.Run.Epoch1.live_count, Straddle.coverCount, Straddle.countTable,
      Straddle.pushWeight, VirtualOperands.RecordTable.push, Finset.sum_boole]
  · have empty : (t.live.filter fun r => r.2.cycle == j && decide (f = wanted)) = [] :=
      List.filter_eq_nil_iff.mpr fun _ _ => by simp [same]
    rw [empty, List.length_nil, Nat.cast_zero, ite_eq_right same]

variable {a : Admitted} {o : ConfiguredOracles a} {v : TableView a o.bundle}
    {p : Placement v} (plan : Native o p)

/-- Counting by the public store tag on the concatenated live rows counts precisely
the ranks of the selected family. No injectivity of cycle pointers is needed.
`crates/binary-jolt-prover/src/family/counts.rs::count_records` -/
theorem familyCount_eq_countTable (d : o.bundle.Data) (f : StraddleFamily) {T : ℕ} (j : Fin T) :
    familyCount (plan.rows d) (f == .store) j =
      (Straddle.countTable (plan.tables d f).table.records j.val : F128) := by
  unfold familyCount rows
  rw [List.filter_append, List.length_append, Nat.cast_add,
    tagged_count (plan.tables d .load).table f j.val,
    tagged_count (plan.tables d .store).table f j.val]
  cases f <;> simp

private theorem interpolate_count {m n : ℕ} (width : m = n) (x : Fin n → F128)
    (count : ℕ → F128) (values : Fin (2 ^ n) → F128) (same : ∀ j, values j = count j.val) :
    (∑ j ∈ Finset.range (2 ^ m), count j * cubeWeight (x ∘ Fin.cast width) j) =
      mleAt x values := by
  subst m
  rw [← Fin.sum_univ_eq_sum_range, mleAt]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [same j, mul_comm]
  exact congrArg (fun w => w * count j.val) (weight_bits x j).symm

variable (y : CycleResult plan.host plan.source.links p) (d : o.bundle.Data)

/-- The cycle sum in `linkCount_eq` interpolates the Variant count at the native
batch's own point. Only the trace width is transported between the two domains.
`crates/binary-jolt-prover/src/optimized/routers.rs::StraddleCounts::at`,
`crates/binary-jolt-verifier/src/points.rs::eq_index` -/
theorem countTable_eq_familyCount (f : StraddleFamily) :
    let out := (keyBatch plan.host plan.source.links).joinOutput y.result
    let r₃ := plan.host.cyclePoint y.after.output ∘ Fin.cast p.trace
    (∑ j ∈ Finset.range (2 ^ p.frame.logT),
      Straddle.countTable (plan.tables d f).table.records j * cubeWeight r₃ j) =
        mleAt out.point (familyCount (plan.rows d) (f == .store)) := by
  intro out r₃
  have point : plan.host.cyclePoint y.after.output = out.point :=
    congrArg plan.host.cyclePoint y.same
  unfold r₃
  rw [point]
  exact interpolate_count p.trace out.point (Straddle.countTable (plan.tables d f).table.records)
    (familyCount (plan.rows d) (f == .store)) (plan.familyCount_eq_countTable d f)

/-- Both count fields of the reported native opening, in load then store order.
A missing field has empty domain.
`crates/binary-jolt-verifier/src/proof/router_cycle/stream.rs::CycleInputs::read_native` -/
def CountsAtNativePoint : Prop :=
  let out := (keyBatch plan.host plan.source.links).joinOutput y.result
  let cells := plan.host.cells out
  cells.loadCount = (fun _ => mleAt out.point (familyCount (plan.rows d) false)) ∧
    cells.storeCount = (fun _ => mleAt out.point (familyCount (plan.rows d) true))

private theorem cast_counts {advice l s l' s' : Bool} (hl : l = l') (hs : s = s')
    (cells : CycleValues advice l s) (load store : F128) :
    let placed := cast (congrArg₂ (CycleValues advice) hl hs) cells
    (∀ h, placed.loadCount h = load) → (∀ h, placed.storeCount h = store) →
      cells.loadCount = (fun _ => load) ∧ cells.storeCount = (fun _ => store) := by
  subst l'
  subst s'
  intro placed lo st
  exact ⟨funext lo, funext st⟩

variable (claims : MemoryClaims (geometry := portGeometry p.frame) plan.source.native v
    ((Crossings.fromRouter y.after).sources plan.source.records))

private theorem count_target (f : StraddleFamily) (occupied : (portGeometry p.frame).occupied f = true) :
    ((y.ports plan.source.records claims).family f).linkCount =
      (keyOutput plan.host (geometry := .ofPlaced p.frame)
        (matchesGeometry_of_families plan.host y.families) plan.source.links y.result).count f := by
  obtain ⟨c, hc⟩ := y.has_crossing f occupied
  simp only [CycleResult.ports, hc, MemoryClaims.familyMemory, occupied, ↓reduceIte,
    KeyOutput.familyInput]

/-- One late draw suffices for the count claims. The member equations use the
actual memory claims and the placed rows of the same datum. The registration
supplies fit even when the reservation is entirely idle.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs::PortFamily::plan_straddle`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs::member_target` -/
theorem counts_of_members (z : Draws (.ofPlaced p.frame))
    (dec : CrossingWeight.Decode plan.source d)
    (members : ∀ f, (portGeometry p.frame).occupied f = true →
      let input := y.ports plan.source.records claims
      let params := parameters (.ofPlaced p.frame) z f
      (linkCountMember (.ofPlaced p.frame) f input params).sum (placedRows p.frame (p.bit d)) =
        MemberKind.linkCount.target (.ofPlaced p.frame) f input params) :
    plan.CountsAtNativePoint y d := by
  let out := (keyBatch plan.host plan.source.links).joinOutput y.result
  let fit := matchesGeometry_of_families plan.host (geometry := .ofPlaced p.frame) y.families
  let keys := keyOutput plan.host fit plan.source.links y.result
  have counted (f : StraddleFamily) (occupied : (portGeometry p.frame).occupied f = true) :
      keys.count f = mleAt out.point (familyCount (plan.rows d) (f == .store)) := by
    have mem : f ∈ occupiedFamilies (portGeometry p.frame) :=
      List.mem_filter.mpr ⟨by cases f <;> simp, occupied⟩
    have sum := linkCount_eq (.ofPlaced p.frame) f (y.ports plan.source.records claims)
      (parameters (.ofPlaced p.frame) z f) (placedRows p.frame (p.bit d))
      (plan.source.tables d f).table.row (y.fits f occupied) (dec f mem)
    exact (plan.count_target y claims f occupied).symm.trans
      ((members f occupied).symm.trans (sum.trans (plan.countTable_eq_familyCount y d f)))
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

end BinaryJoltQed.Piop.Composition.Epoch1.Native
