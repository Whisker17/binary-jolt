import BinaryJoltQed.Piop.Composition.Proofs.Reduction.BadCycle
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.BasePoint

/-!
# Crossing ranks before the inactive store increments are checked

A logical table can clear the inactive increments while keeping the two pointer
arrays. The port identities use this table only through Boolean sums. The
committed rows still supply every opening and every off-cube evaluation.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.MaskedStores

open Reduce.Ports (StraddleFamily Vertex vertexIndex occupiedFamilies bitValue)
open Reduce.Ports.Epoch1

variable {G : Geometry}

/-- Clear only the store increment outside the live prefix. -/
def mask (T : Tables G) : Tables G := fun f g =>
  let row := T f g
  { row with
    delta :=
      if f = .store then
        if vertexIndex g < G.live f then row.delta else 0
      else row.delta }

/-- A live row, including the whole store word pair, is unchanged. -/
theorem mask_live (T : Tables G) (f : StraddleFamily) (g : Vertex (G.recordBits f))
    (live : vertexIndex g < G.live f) :
    mask T f g = T f g := by
  simp [mask, live]

private theorem mask_inactive (T : Tables G) (f : StraddleFamily) (g : Vertex (G.recordBits f))
    (store : f = .store) (off : selector G f g = 0) :
    (mask T f g).delta = 0 := by
  subst f
  by_cases live : vertexIndex g < G.live .store
  · simp [selector, bitValue, live] at off
  · simp [mask, live]

section Placed

open Verifier Router.Cycles
open Integer.Bridge (JoinHost)
open Reduce.Cycles (TableView)

variable {a : Admitted} {o : ConfiguredOracles a} {host : JoinHost a o}
    {v : TableView a o.bundle} {p : Placement v}

/-- The logical ranks decode to the original placed records wherever live.
Even a completely idle reservation must pass both pointer checks. Its unused
ranks impose no condition on the increments in the original sheets. -/
theorem ranksDecode (source : CycleSource host p) (d : o.bundle.Data)
    (cycles : BadCycle.Valid p d) (base : ∀ address, BasePoint p.frame (p.bit d) address) :
    ∀ f ∈ occupiedFamilies (portGeometry p.frame),
      RanksDecode (.ofPlaced p.frame) f (mask (placedRows p.frame (p.bit d)) f)
        (source.tables d f).table.row := by
  intro f mem
  let G := Geometry.ofPlaced p.frame
  let T := placedRows p.frame (p.bit d)
  have checked : ∃ decoded, RanksDecode G f (mask T f) decoded := by
    apply (ranksDecode_iff_checks G f (mask T f)).mp
    intro g
    exact ⟨cycles f mem g, BasePoint.checked base mem g, (base 0 f mem g).1,
      mask_inactive T f g⟩
  obtain ⟨_, ranks⟩ := checked
  change RanksDecode G f (mask T f) (p.frame.decodeTable (placedSheets p.frame (p.bit d)) f).row
  intro g
  have row := ranks g
  by_cases live : vertexIndex g < G.live f
  · rw [ite_eq_left live, mask_live T f g live] at row ⊢
    rw [RowDecodes.placed_eq p.frame (p.bit d) f (g := g) row]
    exact row
  · rw [ite_eq_right live] at row ⊢
    exact row

end Placed

/-- The live selector multiplies the entire write summand, including the
protected read term, before summing over either lane.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_write` -/
theorem write_sum (T : Tables G) (f : StraddleFamily) (I : Input G) (q : Parameters G f) :
    (portWriteMember G f I q).sum (mask T) = (portWriteMember G f I q).sum T := by
  rw [portWrite_sum, portWrite_sum]
  refine Finset.sum_congr rfl fun lane _ => Finset.sum_congr rfl fun g _ => ?_
  by_cases live : vertexIndex g < G.live f
  · rw [mask_live T f g live]
  · have off : selector G f g = 0 := by simp [selector, bitValue, live]
    simp only [off, zero_mul]

/-- Only the write sum reads an increment. All other Boolean sums use the
unchanged pointers, including the mirror and padding tests on inactive rows. -/
theorem member_sum (T : Tables G) (f : StraddleFamily) (I : Input G)
    (q : Parameters G f) (k : MemberKind) :
    (k.member G f I q).sum (mask T) = (k.member G f I q).sum T := by
  cases k with
  | linkWeights =>
    exact (linkWeights_sum G f I q (mask T)).trans (linkWeights_sum G f I q T).symm
  | linkCount =>
    exact (linkCount_sum G f I q (mask T)).trans (linkCount_sum G f I q T).symm
  | linkTable =>
    exact (linkTable_sum G f I q (mask T)).trans (linkTable_sum G f I q T).symm
  | oneHot =>
    exact (oneHot_sum G f I q (mask T)).trans (oneHot_sum G f I q T).symm
  | portAccess =>
    exact (portAccess_sum G f I q (mask T)).trans (portAccess_sum G f I q T).symm
  | portWrite => exact write_sum T f I q
  | portBounds =>
    exact (portBounds_sum G f I q (mask T)).trans (portBounds_sum G f I q T).symm
  | portOneHot =>
    exact (portOneHot_sum G f I q (mask T)).trans (portOneHot_sum G f I q T).symm

/-- Transfer the equations at the very same earlier input and late draws. -/
theorem eqAt {I : Input G} {T : Tables G} {z : Draws G} (h : EqAt I T z) :
    EqAt I (mask T) z := by
  intro f mem k hk
  exact (member_sum T f I (parameters G z f) k).trans (h f mem k hk)

end BinaryJoltQed.Piop.Composition.Epoch1.MaskedStores
