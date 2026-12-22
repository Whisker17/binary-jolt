import BinaryJoltQed.Piop.Reduce.Ports.Defs.Epoch1.Members
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.DegreeBounds

/-!
# The degree windows of the epoch-1 record members

Each read is a multilinear column, and each public factor has degree at most one in every
coordinate. A member's degree in a round is then at most the number of its factors that depend on
that round, which is the degree table of `MemberKind.degrees`. Only the lane-zero mask
$1 - \ell$ of `LinkWeights`, the pushed RAM weight, the increment and the low RAM digit's head
factor depend on the lane.

## Main results

* `linkMembers_degrees`, `portMembers_degrees`, `member_degrees`: every summand fits its window.
* `kinds_load_length`, `kinds_store_length`, `crossingMembers_shapes`: the member list and its
  degree table.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Epoch1

open BinaryJoltQed.Verifier.Transcript (F128)

/-- A load family has seven members. -/
theorem kinds_load_length : (kinds .load).length = 7 := rfl

/-- A store family has eight members. -/
theorem kinds_store_length : (kinds .store).length = 8 := rfl

/-- **The degree table lists the shapes of the crossing members**, in their order. -/
theorem crossingMembers_shapes (geometry : Geometry) (input : Input geometry)
    (draws : Draws geometry) :
    (crossingMembers geometry input draws).map
        (fun member => member.kind.shape geometry member.family) =
      crossingShapes geometry := by
  simp only [crossingMembers, crossingShapes, List.map_flatMap, List.map_map, Function.comp_def]

variable (geometry : Geometry) (family : StraddleFamily) (input : Input geometry)
  (params : Parameters geometry family) (tables : Tables geometry)

open MvPolynomial
open private dMul dSum dAdd dOne dZero dC dEq dRow dLane dFixed from
  BinaryJoltQed.Piop.Reduce.Ports.Proofs.DegreeBounds

local macro "expandCrossing" : tactic => `(tactic|
  simp only [MemberKind.member, MemberKind.degrees, MemberKind.hasLane, MemberKind.degreeAt,
    linkWeightsMember, linkCountMember, linkTableMember, oneHotMember, portOneHotMember,
    portAccessMember, portWriteMember, portBoundsMember, mirrorUsed, recordMember, laneMember,
    formulaPolynomial, map_sum, map_prod, map_mul, map_add, public_subst, read_subst,
    aeval_C, algebraMap_eq, RecordRead.atLane, Fin.isLt, dite_true, Fin.eta])

/-- Only the first factor of a head term can read the lane coordinate. -/
private theorem head_lane (t : Fin (pointerReads geometry.ports family).headTermCount) :
    degreeOf 0 (∏ k, laneColumn fun lane g =>
      ((pointerReads geometry.ports family).headFactor input.shared.address t k lane).apply
        (tables family g).baseAux) ≤ 1 := by
  refine (degreeOf_prod_le _ _ _).trans ?_
  let low : Fin ((pointerReads geometry.ports family).headFactorCount t) :=
    ⟨0, Nat.zero_lt_of_lt t.isLt⟩
  rw [Finset.sum_eq_single_of_mem low (Finset.mem_univ _)]
  · exact dLane
  · intro k _ ne
    have hk : k.val ≠ 0 := fun h => ne (Fin.ext h)
    simp only [PointerReads.headFactor, PointerReads.headUsesLane, beq_iff_eq, hk, ↓reduceIte]
    exact Nat.eq_zero_of_le_zero dFixed

local macro "boundMirror" : tactic => `(tactic|
  (refine dMul (k := 2) dEq ?_
   refine dAdd (dAdd (dAdd ?_ ?_) ?_) ?_
   · exact dSum fun _ _ => dMul (dMul dC dRow) dRow
   · exact dSum fun _ _ => (dMul dC dC).trans (Nat.zero_le _)
   · exact dRow.trans (show 1 ≤ 2 by decide)
   · exact dMul dRow dRow))

/-- **The link members fit their windows**: `LinkWeights`, `LinkCount`, `LinkTable` and `OneHot`.
`crates/binary-jolt-verifier/src/stages/link/record.rs::RecordCheck::scoped_degrees` -/
theorem linkMembers_degrees (kind : MemberKind)
    (link : kind = .linkWeights ∨ kind = .linkCount ∨ kind = .linkTable ∨ kind = .oneHot)
    (round : Fin (kind.window geometry family)) :
    ((kind.member geometry family input params).raw tables).degreeOf round ≤
      kind.degrees geometry family round := by
  rcases link with rfl | rfl | rfl | rfl
  · change Fin (geometry.recordBits family + 1) at round
    cases round using Fin.cases with
    | zero =>
      expandCrossing
      refine dMul (k := 0) (dMul (m := 1) ?_ (rename_lane _).le) (dZero fun _ => dFixed)
      exact (degreeOf_sub_le _ _ _).trans (max_le (by simp) (degreeOf_X_le _ _))
    | succ j =>
      expandCrossing
      change _ ≤ geometry.cycleChunks family + 1
      rw [Nat.add_comm (geometry.cycleChunks family) 1]
      refine dMul (m := 1) (dMul (m := 0) (k := 1) ?_ ?_) (dOne fun _ => dLane)
      · exact (degreeOf_sub_le _ _ _).trans (by simp [degreeOf_X_of_ne (Fin.succ_ne_zero j)])
      · rw [liftRecord, degreeOf_rename_of_injective (Fin.succ_injective _)]
        exact dAdd dRow (dMul dC dRow)
  · expandCrossing
    change _ ≤ geometry.cycleChunks family + 1
    rw [Nat.add_comm (geometry.cycleChunks family) 1]
    exact dMul dRow (dOne fun _ => dRow)
  · expandCrossing
    exact dAdd ((dMul dC dEq).trans (by decide)) (dMul (dMul dC (dMul dEq dRow)) dRow)
  · expandCrossing
    boundMirror

/-- **The port members fit their windows**: `PortAccess`, `PortWrite`, `PortBounds` and
`PortOneHot`.
`crates/binary-jolt-verifier/src/stages/link/record.rs::RecordCheck::scoped_degrees` -/
theorem portMembers_degrees (kind : MemberKind)
    (port : kind = .portAccess ∨ kind = .portWrite ∨ kind = .portBounds ∨ kind = .portOneHot)
    (round : Fin (kind.window geometry family)) :
    ((kind.member geometry family input params).raw tables).degreeOf round ≤
      kind.degrees geometry family round := by
  rcases port with rfl | rfl | rfl | rfl
  · change Fin (geometry.recordBits family + 1) at round
    cases round using Fin.cases with
    | zero =>
      expandCrossing
      exact dSum fun t _ => dMul (dMul (dMul (dMul dC dLane) (rename_lane _).le)
        (dZero fun _ => dFixed)) (head_lane geometry family input tables t)
    | succ j =>
      expandCrossing
      refine dSum fun _ _ => dMul (dMul (dMul (dMul dC dLane) (k := 1) ?_)
        (dOne fun _ => dLane)) (dOne fun _ => dLane)
      rw [liftRecord, degreeOf_rename_of_injective (Fin.succ_injective _)]
      exact dRow
  · change Fin (geometry.recordBits family + 1) at round
    cases round using Fin.cases with
    | zero =>
      expandCrossing
      cases params.protectionWeight <;>
        simp only [Option.map, Option.getD, map_zero, map_mul, map_prod, read_subst, aeval_C,
          algebraMap_eq]
      all_goals
        refine dSum fun t _ => dMul (dMul (dMul (rename_lane _).le dLane)
          (dAdd (m := 0) (dZero fun _ => dFixed) ?_)) (head_lane geometry family input tables t)
      · simp
      · exact dMul dC (dZero fun _ => dFixed)
    | succ j =>
      expandCrossing
      cases params.protectionWeight <;>
        simp only [Option.map, Option.getD, map_zero, map_mul, map_prod, read_subst, aeval_C,
          algebraMap_eq]
      all_goals
        refine dSum fun _ _ => dMul (dMul (dMul (m := 1) ?_ dLane)
          (dAdd (m := geometry.cycleChunks family) (dOne fun _ => dLane) ?_))
          (dOne fun _ => dLane)
        · rw [liftRecord, degreeOf_rename_of_injective (Fin.succ_injective _)]
          exact dRow
      · exact (degreeOf_zero _).le.trans (Nat.zero_le _)
      · exact (dMul dC (dOne fun _ => dLane)).trans (Nat.zero_add _).le
  · expandCrossing
    exact dMul (dMul (dMul dC dEq) dRow) (dOne fun _ => dRow)
  · expandCrossing
    boundMirror

/-- **Every member's summand fits its degree window.** -/
theorem member_degrees (kind : MemberKind) (round : Fin (kind.window geometry family)) :
    ((kind.member geometry family input params).raw tables).degreeOf round ≤
      kind.degrees geometry family round := by
  cases kind
  · exact linkMembers_degrees geometry family input params tables _ (by simp) round
  · exact linkMembers_degrees geometry family input params tables _ (by simp) round
  · exact linkMembers_degrees geometry family input params tables _ (by simp) round
  · exact linkMembers_degrees geometry family input params tables _ (by simp) round
  · exact portMembers_degrees geometry family input params tables _ (by simp) round
  · exact portMembers_degrees geometry family input params tables _ (by simp) round
  · exact portMembers_degrees geometry family input params tables _ (by simp) round
  · exact portMembers_degrees geometry family input params tables _ (by simp) round

end BinaryJoltQed.Piop.Reduce.Ports.Epoch1
