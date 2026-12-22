import BinaryJoltQed.Piop.Composition.Proofs.Reduction.KeyMembers
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Adapter
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.KeySums

/-!
# Honest targets of the checked cycle batch

Each reserved family gets exactly one target. The empty phase has no targets,
and a store-only phase takes its target at index zero. The remaining input
obligations are the native family identities and the cycle member sums.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CycleSource

open Interactive Protocol Verifier Verifier.Transcript Router.Cycles Integer.Bridge Reduce.Ports
open Reduce.Cycles (TableView)
open Reduce.Ports.Epoch1 (Geometry)

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {host : JoinHost admitted oracles}
    {view : TableView admitted oracles.bundle} {placement : Placement view}
    (source : CycleSource host placement)

include source in
/-- Every occupied family has exactly one target, even with a zero-bit record point. -/
theorem targetCount :
    (host.phase.map LinkPhase.targetCount).getD 0 =
      (occupiedFamilies (portGeometry placement.frame)).length := by
  rw [(matchesGeometry_of_families host (geometry := .ofPlaced placement.frame)
    source.families).phase]
  change ((keyPhase (portGeometry placement.frame)).map LinkPhase.targetCount).getD 0 = _
  simp only [keyPhase, crossingLinks, occupiedFamilies, List.filter_cons, List.filter_nil]
  cases (portGeometry placement.frame).occupied .load <;>
    cases (portGeometry placement.frame).occupied .store <;> rfl

/-- The pending sums are computed from the decoded records at this statement's slot point. -/
def targetsAt (statement : host.Statement) (data : oracles.bundle.Data)
    (phase : Option LinkPhase) (links : LinkData phase) : Prop :=
  let geometry := portGeometry placement.frame
  let slot := (host.native.view statement).slotPoint
  ∀ family ∈ occupiedFamilies geometry,
    (linkTargets links).getD ((occupiedFamilies geometry).idxOf family) 0 =
      keyTarget geometry (EvalContext.slice slot 0 6) (source.tables data)
        (List.ofFn links.draws) family

private theorem input_of_targets (statement : host.Statement) (data : oracles.bundle.Data)
    {phase : Option LinkPhase} (native : NativeConfiguration admitted oracles host.Statement phase)
    (size : (phase.map LinkPhase.targetCount).getD 0 =
      (occupiedFamilies (portGeometry placement.frame)).length)
    (targets : native.linkClaimsAt = source.honestClaims phase)
    (families : native.familyHolds statement data)
    (core : ∀ linked : LinkedStatement host.Statement phase, linked.statement = statement →
      source.targetsAt statement data phase linked.links →
      (linked, data) ∈ configuredCoreInputLanguage native none) :
    (statement, data) ∈ configuredInputLanguage phase native none := by
  cases phase with
  | none =>
    refine core statement rfl ?_
    intro family mem
    exact (Nat.not_lt_zero _ (lt_of_lt_of_eq (List.idxOf_lt_length_of_mem mem) size.symm)).elim
  | some phase =>
    refine ⟨families, fun draws => core
      (LinkedInput.mk statement draws (native.linkClaimsAt statement draws data)) rfl ?_⟩
    intro family mem
    let g := portGeometry placement.frame
    have index : (occupiedFamilies g).idxOf family < (occupiedFamilies g).length :=
      List.idxOf_lt_length_of_mem mem
    have bound : (occupiedFamilies g).idxOf family < phase.targetCount :=
      lt_of_lt_of_eq index size.symm
    have selected : (occupiedFamilies g).getD ((occupiedFamilies g).idxOf family) .load =
        family := by
      simp only [List.getD, List.getElem?_eq_getElem index, List.getElem_idxOf, Option.getD_some]
    rw [targets]
    let point := EvalContext.slice (host.native.view statement).slotPoint 0 6
    change (List.ofFn (fun j : Fin phase.targetCount =>
      keyTarget g point (source.tables data) (List.ofFn draws)
        ((occupiedFamilies g).getD j.val .load))).getD ((occupiedFamilies g).idxOf family) 0 =
      keyTarget g point (source.tables data) (List.ofFn draws) family
    simp only [List.getD, List.getElem?_ofFn, bound, ↓reduceDIte, Option.getD_some] at selected ⊢
    rw [selected]

/-- The verifier's input relation follows from the native conditions, the trace-side
key identities, and the batch member sums at the honest targets. -/
theorem checked_input (statement : host.Statement) (data : oracles.bundle.Data)
    (families : host.native.familyHolds statement data)
    (sums : source.keySums statement data)
    (members : ∀ linked : LinkedStatement host.Statement host.phase,
      linked.statement = statement →
      source.pending (host.native.view statement).slotPoint linked.links data →
      (linked, data) ∈ (source.checkedBatch.batch.withHosted admitted none).inputLanguage) :
    (statement, data) ∈ configuredInputLanguage host.phase
      source.checkedBatch.toNativeConfiguration none := by
  refine source.input_of_targets statement data source.checkedBatch.toNativeConfiguration
    source.targetCount rfl ⟨families, sums⟩ ?_
  intro linked eq claims
  refine ⟨members linked eq claims, ?_⟩
  change source.pending (host.native.view linked.statement).slotPoint linked.links data
  rw [eq]
  exact claims

open Integer.Bridge.AdapterProofs
open private forall_append from BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Adapter
attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

/-- Reduce the complete cycle input to the native members and, only if registered,
the joint gather sum. The live records supply the claims of all appended key members. -/
theorem input_of_native (statement : host.Statement) (data : oracles.bundle.Data)
    (families : host.native.familyHolds statement data)
    (valid : ∀ family ∈ occupiedFamilies (portGeometry placement.frame),
      (source.tables data family).table.Valid)
    (inside : ∀ family ∈ occupiedFamilies (portGeometry placement.frame),
      let table := (source.tables data family).table
      ∀ i < table.census.live, (table.row i).cycle < 2 ^ admitted.logT)
    (agrees : ∀ family (hf : family ∈ occupiedFamilies (portGeometry placement.frame)),
      let table := (source.tables data family).table
      let b := EvalContext.slice (host.native.view statement).slotPoint 0 6
      ∀ i (hi : i < table.census.live),
        let j : Fin (2 ^ admitted.logT) := ⟨(table.row i).cycle, inside family hf i hi⟩
        Tables.fetch admitted.widths (fieldTable (source.trace data))
          (Memory.Bytecode.straddleRowTable source.native) j = table.recordCode i ∧
        addressValue admitted.widths b (source.trace data j) = table.recordAddress b i)
    (native : ∀ linked : LinkedStatement host.Statement host.phase,
      linked.statement = statement →
      source.pending (host.native.view statement).slotPoint linked.links data →
      (linked, data) ∈ host.portPair.inputLanguage)
    (joint : host.registered.joins = true →
      Join.claimValue (host.joined statement) =
        Hosted.cubeSum (Join.joinSummand admitted.logT (host.joined statement) data)) :
    (statement, data) ∈ configuredInputLanguage host.phase
      source.checkedBatch.toNativeConfiguration none := by
  have sums := source.keySums_of_records statement data valid inside agrees
  apply source.checked_input statement data families sums
  intro linked same pending
  have keys := source.key_members_input statement data sums linked same pending
  have pair := native linked same pending
  let P (a : F128) (m : CycleMember admitted oracles.bundle) :=
    ((a, FixedCycleCoordinates.initial admitted), data) ∈ m.toSummand.language ![0, 1] admitted.logT
  have extend (batch : NativeBatch admitted oracles host.Statement host.phase)
      (base : (linked, data) ∈ batch.inputLanguage) :
      (linked, data) ∈ (attachKeyLinks batch source.links).inputLanguage := by
    exact (forall_append P (batch.claim linked) (source.links.claim linked)
      (batch.member linked) (source.links.member linked)).mpr ⟨base, keys⟩
  change (linked, data) ∈ (keyBatch host source.links).batch.inputLanguage
  unfold keyBatch
  split
  · rename_i present
    apply extend host.gatherBatch
    apply (host.gatherBatch_inputLanguage_iff linked data).mpr
    exact ⟨pair, by rw [same]; exact joint present⟩
  · exact extend host.portBatch ((host.portBatch_inputLanguage_iff linked data).mpr pair)

end BinaryJoltQed.Piop.Composition.Epoch1.CycleSource
