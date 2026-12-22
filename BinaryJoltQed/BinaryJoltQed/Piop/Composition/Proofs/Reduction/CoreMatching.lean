import BinaryJoltQed.Piop.Composition.Proofs.Reduction.Native

/-!
# Deterministic input conditions for the crossing key phase

The native members and optional joined member are fixed before the link draw.
Pending identifies the reported targets with the record sums. At a single draw
this gives only the corresponding weighted equalities. The configured input
requires them for every draw, with the same statement and datum throughout.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Interactive Protocol Verifier Verifier.Transcript Router.Cycles Integer.Bridge Reduce.Ports
open Reduce.Cycles (TableView)
open BinaryJoltQed.Records.PublicTiles (cubeWeight)
open Integer.Bridge.AdapterProofs
open private forall_append from BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Adapter

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {view : TableView admitted oracles.bundle} {placement : Placement view}

namespace CycleSource

open private Straddle.initial_link_claim from BinaryJoltQed.Piop.Straddle.Proofs.Link
open private key_member_of_sum cast_draws cast_targets from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.KeyMembers

private theorem key_member_iff {bundle : OracleBundle} {S : Type} {load store : Bool}
    (links : KeyLinks admitted bundle S load store) (linked : S) (data : bundle.Data)
    (i : Fin (straddleFamilies load store).length) :
    ((links.claim linked i, FixedCycleCoordinates.initial admitted), data) ∈
      (links.member linked i).toSummand.language ![0, 1] admitted.logT ↔
    (∑ j, links.weight linked data i j *
      (links.coefficients linked i).combine (links.shared linked data .code j)
        (links.shared linked data .address j)) = links.claim linked i := by
  refine ⟨fun member => ?_, key_member_of_sum links linked data i⟩
  have identity := (Straddle.initial_link_claim admitted.logT
    ((straddleFamilies load store).get i) (links.coefficients linked i).toLink
    (links.toStraddleLinks.tables linked i data) (links.claim linked i)).mp member
  simpa only [Straddle.linkTermTable, Straddle.linkValue, Straddle.KeyCoefficients.toLink,
    zero_mul, add_zero, StraddleLinks.tables, KeyLinks.toStraddleLinks,
    Straddle.KeyCoefficients.combine] using identity

variable {host : JoinHost admitted oracles} (source : CycleSource host placement)

/-- A family's record and trace sums at the two key coefficients and following
record point. Both sides use the same decoded pointers and the earlier slot point. -/
def KeyMatchAt (statement : host.Statement) (data : oracles.bundle.Data)
    (draws : Fin (linkDrawCount host.phase) → F128) (family : StraddleFamily) : Prop :=
  let g := portGeometry placement.frame
  let b := EvalContext.slice (host.native.view statement).slotPoint 0 6
  let vector := List.ofFn draws
  let reserved := source.tables data family
  keyTarget g b (source.tables data) vector family =
    ∑ cycle : Fin (2 ^ admitted.logT),
      Straddle.pushWeight reserved.table.records (cubeWeight (reserved.point vector)) cycle.val *
        (keyCoefficients g vector family).combine
          (Tables.fetch admitted.widths (fieldTable (source.trace data))
            (Memory.Bytecode.straddleRowTable source.native) cycle)
          (addressValue admitted.widths b (source.trace data cycle))

/-- Matching depends on the draw but has no target argument. -/
def KeyMatching (statement : host.Statement) (data : oracles.bundle.Data)
    (draws : Fin (linkDrawCount host.phase) → F128) : Prop :=
  ∀ family ∈ occupiedFamilies (portGeometry placement.frame),
    source.KeyMatchAt statement data draws family

private theorem member_at (linked : LinkedStatement host.Statement host.phase)
    (data : oracles.bundle.Data)
    (pending : source.pending (host.native.view linked.statement).slotPoint linked.links data)
    (i : Fin (straddleFamilies host.load host.store).length)
    (family : StraddleFamily) (mem : family ∈ occupiedFamilies (portGeometry placement.frame))
    (selected : (occupiedFamilies (portGeometry placement.frame)).getD i.val .load = family)
    (index : (occupiedFamilies (portGeometry placement.frame)).idxOf family = i.val) :
    ((source.links.claim linked i, FixedCycleCoordinates.initial admitted), data) ∈
      (source.links.member linked i).toSummand.language ![0, 1] admitted.logT ↔
    source.KeyMatchAt linked.statement data linked.links.draws family := by
  rw [key_member_iff]
  let g := portGeometry placement.frame
  have fit := matchesGeometry_of_families host (geometry := .ofPlaced placement.frame)
    source.families
  let draw := cast (congrArg LinkData fit.phase) linked.links
  have target := pending family mem
  rw [index] at target
  change (∑ cycle : Fin (2 ^ admitted.logT),
    let f := (occupiedFamilies (portGeometry placement.frame)).getD i.val .load
    let reserved := source.tables data f
    Straddle.pushWeight reserved.table.records (cubeWeight (reserved.point (List.ofFn draw.draws)))
        cycle.val *
      (keyCoefficients g (List.ofFn draw.draws) f).combine
        (source.links.shared linked data .code cycle)
        (source.links.shared linked data .address cycle)) =
    (linkTargets draw).getD i.val 0 ↔ _
  unfold draw
  rw [selected, cast_draws fit.phase, cast_targets fit.phase, target]
  exact eq_comm

private theorem members_iff (linked : LinkedStatement host.Statement host.phase)
    (data : oracles.bundle.Data)
    (pending : source.pending (host.native.view linked.statement).slotPoint linked.links data) :
    (∀ i, ((source.links.claim linked i, FixedCycleCoordinates.initial admitted), data) ∈
      (source.links.member linked i).toSummand.language ![0, 1] admitted.logT) ↔
    source.KeyMatching linked.statement data linked.links.draws := by
  let g := portGeometry placement.frame
  have fit := matchesGeometry_of_families host (geometry := .ofPlaced placement.frame)
    source.families
  have order : straddleFamilies host.load host.store = occupiedFamilies g := by
    rw [fit.load, fit.store]
    change straddleFamilies (g.occupied .load) (g.occupied .store) = _
    simp only [straddleFamilies, occupiedFamilies, List.filter_cons, List.filter_nil]
    cases g.occupied .load <;> cases g.occupied .store <;> rfl
  have size := congrArg List.length order
  constructor
  · intro members family mem
    have bound : (occupiedFamilies g).idxOf family < (occupiedFamilies g).length :=
      List.idxOf_lt_length_of_mem mem
    let i : Fin (straddleFamilies host.load host.store).length :=
      ⟨(occupiedFamilies g).idxOf family, lt_of_lt_of_eq bound size.symm⟩
    have selected : (occupiedFamilies g).getD ((occupiedFamilies g).idxOf family) .load =
        family := by
      simp only [List.getD, List.getElem?_eq_getElem bound, List.getElem_idxOf, Option.getD_some]
    exact (source.member_at linked data pending i family mem selected rfl).mp (members i)
  · intro matchesDraw i
    have bound : i.val < (occupiedFamilies g).length := lt_of_lt_of_eq i.isLt size
    let family := (occupiedFamilies g)[i.val]
    have mem : family ∈ occupiedFamilies g := List.getElem_mem bound
    have selected : (occupiedFamilies g).getD i.val .load = family := by
      simp only [family, List.getD, List.getElem?_eq_getElem bound, Option.getD_some]
    have unique : (occupiedFamilies g).Nodup :=
      List.Nodup.filter _ (by decide : [StraddleFamily.load, StraddleFamily.store].Nodup)
    exact (source.member_at linked data pending i family mem selected
      (unique.idxOf_getElem _ bound)).mpr (matchesDraw family mem)

private theorem batch_iff (linked : LinkedStatement host.Statement host.phase)
    (data : oracles.bundle.Data)
    (pending : source.pending (host.native.view linked.statement).slotPoint linked.links data) :
    (linked, data) ∈ (source.checkedBatch.batch.withHosted admitted none).inputLanguage ↔
      ((linked, data) ∈ host.portPair.inputLanguage ∧
        (host.registered.joins = true →
          Join.claimValue (host.joined linked.statement) =
            Hosted.cubeSum (Join.joinSummand admitted.logT (host.joined linked.statement) data))) ∧
      source.KeyMatching linked.statement data linked.links.draws := by
  let P (a : F128) (m : CycleMember admitted oracles.bundle) :=
    ((a, FixedCycleCoordinates.initial admitted), data) ∈ m.toSummand.language ![0, 1] admitted.logT
  have extend (batch : NativeBatch admitted oracles host.Statement host.phase) :
      (linked, data) ∈ (attachKeyLinks batch source.links).inputLanguage ↔
        (linked, data) ∈ batch.inputLanguage ∧
          source.KeyMatching linked.statement data linked.links.draws := by
    exact (forall_append P (batch.claim linked) (source.links.claim linked)
      (batch.member linked) (source.links.member linked)).trans
        (and_congr Iff.rfl (source.members_iff linked data pending))
  change (linked, data) ∈ (keyBatch host source.links).batch.inputLanguage ↔ _
  unfold keyBatch
  split
  · rename_i present
    refine (extend host.gatherBatch).trans (and_congr ?_ Iff.rfl)
    refine (host.gatherBatch_inputLanguage_iff linked data).trans (and_congr Iff.rfl ?_)
    exact ⟨fun h _ => h, fun h => h present⟩
  · rename_i absent
    refine (extend host.portBatch).trans (and_congr ?_ Iff.rfl)
    refine (host.portBatch_inputLanguage_iff linked data).trans ?_
    exact ⟨fun pair => ⟨pair, fun h => (absent h).elim⟩, fun h => h.1⟩

/-- The trace columns use only the earlier statement. Thus matching for all draws
gives the shared-column identities even when the linked targets are arbitrary. -/
theorem keySums_of_matching (statement : host.Statement) (data : oracles.bundle.Data)
    (allDraws : ∀ draws, source.KeyMatching statement data draws) :
    source.keySums statement data := by
  intro family mem linked same
  subst statement
  exact allDraws linked.links.draws family mem

end CycleSource

namespace Native

variable (plan : Native oracles placement)

/-- Exactly the five router members and the registered join, fixed before the draw. -/
def KeyFixed (statement : plan.Statement) (data : oracles.bundle.Data) : Prop :=
  (∀ i : Fin 5, (((plan.input statement).folds i, FixedCycleCoordinates.initial admitted), data) ∈
    (plan.member (plan.input statement) i).toSummand.language ![0, 1] admitted.logT) ∧
  (plan.host.registered.joins = true →
    Join.claimValue (plan.host.joined statement) =
      Hosted.cubeSum (Join.joinSummand admitted.logT (plan.host.joined statement) data))

private theorem pair_iff (linked : LinkedStatement plan.host.Statement plan.host.phase)
    (data : oracles.bundle.Data) :
    (linked, data) ∈ plan.host.portPair.inputLanguage ↔
      (linked, data) ∈ plan.routers.toMemberBatch.inputLanguage := by
  let P (a : F128) (m : CycleMember admitted oracles.bundle) :=
    ((a, FixedCycleCoordinates.initial admitted), data) ∈ m.toSummand.language ![0, 1] admitted.logT
  refine (forall_append P (plan.routers.claim linked) (plan.host.portLinks.claim linked)
    (plan.routers.member linked) (plan.host.portLinks.member linked)).trans ?_
  exact ⟨fun h => h.1, fun routers => ⟨routers, fun i => Fin.elim0 i⟩⟩

/-- At the actual reported targets the core checks both pending and the equality at
this draw. Only pending still mentions the targets. -/
theorem key_core_iff (linked : LinkedStatement plan.host.Statement plan.host.phase)
    (data : oracles.bundle.Data) :
    (linked, data) ∈ configuredCoreInputLanguage plan.source.checkedBatch.toNativeConfiguration
      none ↔
    plan.KeyFixed linked.statement data ∧
      plan.source.pending (plan.input linked.statement).slotPoint linked.links data ∧
      plan.source.KeyMatching linked.statement data linked.links.draws := by
  constructor
  · rintro ⟨members, pending⟩
    obtain ⟨⟨pair, joint⟩, matching⟩ := (plan.source.batch_iff linked data pending).mp members
    exact ⟨⟨(plan.pair_iff linked data).mp pair, joint⟩, pending, matching⟩
  · rintro ⟨⟨routers, joint⟩, pending, matching⟩
    exact ⟨(plan.source.batch_iff linked data pending).mpr
      ⟨⟨(plan.pair_iff linked data).mpr routers, joint⟩, matching⟩, pending⟩

/-- All draws suffice for the actual configured input. The batch is reconstructed
only at targets satisfying pending, including the unique empty link datum. -/
theorem checked_input_of_matching (statement : plan.Statement) (data : oracles.bundle.Data)
    (fixed : plan.KeyFixed statement data)
    (allDraws : ∀ draws, plan.source.KeyMatching statement data draws) :
    (statement, data) ∈ configuredInputLanguage plan.host.phase
      plan.source.checkedBatch.toNativeConfiguration none := by
  apply plan.source.checked_input statement data (fun family _ => plan.valid data family)
    (plan.source.keySums_of_matching statement data allDraws)
  intro linked same pending
  subst statement
  exact ((plan.key_core_iff linked data).mpr ⟨fixed, pending, allDraws linked.links.draws⟩).1

private theorem core_at_draw {S : Type} {phase : Option LinkPhase}
    (native : NativeConfiguration admitted oracles S phase) (statement : S)
    (data : oracles.bundle.Data)
    (input : (statement, data) ∈ configuredInputLanguage phase native none)
    (draws : Fin (linkDrawCount phase) → F128) :
    ∃ linked : LinkedStatement S phase, linked.statement = statement ∧
      linked.links.draws = draws ∧
      (linked, data) ∈ configuredCoreInputLanguage native none := by
  cases phase with
  | none => exact ⟨statement, rfl, funext fun i => Fin.elim0 i, input⟩
  | some phase =>
    exact ⟨LinkedInput.mk statement draws (native.linkClaimsAt statement draws data),
      rfl, rfl, input.2 draws⟩

/-- The configured input is equivalent to the fixed conditions and matching for
every draw. The forward direction uses only the cores at the honest targets. -/
theorem key_input_iff (statement : plan.Statement) (data : oracles.bundle.Data) :
    (statement, data) ∈ configuredInputLanguage plan.host.phase
      plan.source.checkedBatch.toNativeConfiguration none ↔
    plan.KeyFixed statement data ∧ ∀ draws, plan.source.KeyMatching statement data draws := by
  refine ⟨fun input => ?_, fun h => plan.checked_input_of_matching statement data h.1 h.2⟩
  have atDraw (draws : Fin (linkDrawCount plan.host.phase) → F128) :
      plan.KeyFixed statement data ∧ plan.source.KeyMatching statement data draws := by
    obtain ⟨linked, same, drawn, core⟩ := core_at_draw
      plan.source.checkedBatch.toNativeConfiguration statement data input draws
    obtain ⟨fixed, _, matching⟩ := (plan.key_core_iff linked data).mp core
    rw [← same, ← drawn]
    exact ⟨fixed, matching⟩
  exact ⟨(atDraw (fun _ => 0)).1, fun draws => (atDraw draws).2⟩

end Native

end BinaryJoltQed.Piop.Composition.Epoch1
