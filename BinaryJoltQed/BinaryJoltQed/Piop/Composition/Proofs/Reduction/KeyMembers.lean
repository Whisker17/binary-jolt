import BinaryJoltQed.Piop.Composition.Defs.Reduction.Checked
import BinaryJoltQed.Piop.Straddle.Proofs.Link

/-!
# The initial claims of the crossing key members

The link phase reports one target per occupied family. The pending relation identifies the
reported scalar with the record sum at the statement's slot point. The key identity then
identifies it with the sum of the cycle member, whose value coefficient is zero.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CycleSource

open Interactive Protocol Verifier Verifier.Transcript Router.Cycles Integer.Bridge Reduce.Ports
open Reduce.Cycles (TableView)
open BinaryJoltQed.Records.PublicTiles (cubeWeight)
open private Straddle.initial_link_claim from BinaryJoltQed.Piop.Straddle.Proofs.Link

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

private theorem key_member_of_sum {admitted : Admitted} {bundle : OracleBundle}
    {S : Type} {load store : Bool} (links : KeyLinks admitted bundle S load store)
    (linked : S) (data : bundle.Data) (i : Fin (straddleFamilies load store).length)
    (identity : (∑ j, links.weight linked data i j *
      (links.coefficients linked i).combine (links.shared linked data .code j)
        (links.shared linked data .address j)) = links.claim linked i) :
    ((links.claim linked i, FixedCycleCoordinates.initial admitted), data) ∈
      (links.member linked i).toSummand.language ![0, 1] admitted.logT := by
  refine (Straddle.initial_link_claim admitted.logT ((straddleFamilies load store).get i)
    (links.coefficients linked i).toLink (links.toStraddleLinks.tables linked i data)
    (links.claim linked i)).mpr ?_
  simpa only [Straddle.linkTermTable, Straddle.linkValue, Straddle.KeyCoefficients.toLink,
    zero_mul, add_zero, StraddleLinks.tables, KeyLinks.toStraddleLinks,
    Straddle.KeyCoefficients.combine] using identity

private theorem cast_draws {a b : Option LinkPhase} (h : a = b) (d : LinkData a) :
    List.ofFn (cast (congrArg LinkData h) d).draws = List.ofFn d.draws := by
  subst b
  rfl

private theorem cast_targets {a b : Option LinkPhase} (h : a = b) (d : LinkData a) :
    linkTargets (cast (congrArg LinkData h) d) = linkTargets d := by
  subst b
  rfl

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {host : JoinHost admitted oracles}
    {view : TableView admitted oracles.bundle} {placement : Placement view}
    (source : CycleSource host placement)

/-- Every appended key member starts with its reported target, in occupied-family order.
This includes the case where the store is the only occupied family. -/
theorem key_members_input (statement : host.Statement) (data : oracles.bundle.Data)
    (sums : source.keySums statement data)
    (linked : LinkedStatement host.Statement host.phase) (same : linked.statement = statement)
    (pending : source.pending (host.native.view statement).slotPoint linked.links data)
    (i : Fin (straddleFamilies host.load host.store).length) :
    ((source.links.claim linked i, FixedCycleCoordinates.initial admitted), data) ∈
      (source.links.member linked i).toSummand.language ![0, 1] admitted.logT := by
  apply key_member_of_sum
  let g := portGeometry placement.frame
  have fit := matchesGeometry_of_families host (geometry := .ofPlaced placement.frame)
    source.families
  have order : straddleFamilies host.load host.store = occupiedFamilies g := by
    rw [fit.load, fit.store]
    change straddleFamilies (g.occupied .load) (g.occupied .store) = _
    simp only [straddleFamilies, occupiedFamilies, List.filter_cons, List.filter_nil]
    cases g.occupied .load <;> cases g.occupied .store <;> rfl
  have bound : i.val < (occupiedFamilies g).length := lt_of_lt_of_eq i.isLt (congrArg List.length order)
  let family := (occupiedFamilies g).getD i.val .load
  have selected : family = (occupiedFamilies g)[i.val] := by
    simp only [family, List.getD, List.getElem?_eq_getElem bound, Option.getD_some]
  have mem : family ∈ occupiedFamilies g := selected.symm ▸ List.getElem_mem bound
  have unique : (occupiedFamilies g).Nodup :=
    List.Nodup.filter _ (by decide : [StraddleFamily.load, StraddleFamily.store].Nodup)
  have index : (occupiedFamilies g).idxOf family = i.val := by
    rw [selected]
    exact unique.idxOf_getElem _ bound
  have target := pending family mem
  rw [index] at target
  let draw := cast (congrArg LinkData fit.phase) linked.links
  let reserved := source.tables data family
  change (∑ cycle : Fin (2 ^ admitted.logT),
    Straddle.pushWeight reserved.table.records (cubeWeight (reserved.point (List.ofFn draw.draws)))
        cycle.val *
      (keyCoefficients g (List.ofFn draw.draws) family).combine
        (source.links.shared linked data .code cycle)
        (source.links.shared linked data .address cycle)) =
    (linkTargets draw).getD i.val 0
  unfold draw
  rw [cast_draws fit.phase, cast_targets fit.phase, target]
  exact (sums family mem linked same).symm

end BinaryJoltQed.Piop.Composition.Epoch1.CycleSource
