import ArkLib.Interactive.Choreo.Knowledge
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Ledger
import BinaryJoltQed.Piop.Composition.Proofs.Composition
import BinaryJoltQed.Piop.Router.Slots.Proofs.Certificates

/-!
# The family obligations imply the headline statements

The proofs follow `Composition/Proofs/Composition.lean` and `Composition/Proofs/Statements.lean`.
The family obligations replace the two mask-3 inputs `remaining_complete` and `remaining_sound`,
the machine proofs behind `replay_of_identities` and `Composition.honestTable_of_run`.

## Main results

* `identitiesRelation_iff` splits `identitiesRelation` into the claims of the three families.
* `honestTable_of_run` builds the honest table of a run for every configuration in scope.
* `remaining_sound_of_families` combines the soundness of the three families' claims.
* `replay_of_identities` combines the families' steps and lifts into a halting Sail run.
* `error_by_family` splits the ledger error into the rows of the three families.
* `binaryJolt_perfectlyComplete` includes the first witness message.
* `extract_run` maps the extracted table to the number of steps.
* `composition` gives all three headline statements for every configuration in scope.
-/

namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Interaction PFunctor.FreeM Spec Ledger

/-- The identities on the sheets hold exactly when each family's claims hold. -/
theorem identitiesRelation_iff {shape : Shape} (inst : Instance shape) (sheets : Witness shape) :
    identitiesRelation inst sheets ↔ ∀ family, FamilyIdentities inst sheets family := by
  constructor
  · rintro ⟨lane, hot, integer, straddle, entry, outputs, protect, final⟩ family
    cases family
    exacts [⟨lane, hot, entry, outputs, protect, final⟩, integer, straddle]
  · intro holds
    obtain ⟨lane, hot, entry, outputs, protect, final⟩ := holds .base
    exact ⟨lane, hot, holds .m, holds .zicclsm, entry, outputs, protect, final⟩

/-- Every family encodes every honest table of a run. -/
theorem runEncodes_of (encodes : ∀ family, FamilyEncodes family) : ∀ family, RunEncodes family
  | .base => (encodes .base).2
  | .m => encodes .m
  | .zicclsm => encodes .zicclsm

-- CHECK: crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness::prepare_with_ram
/-- An admitted run with a matching header has an honest table, and that table satisfies every
identity. This is `Composition.honestTable_of_run` for every configuration in scope. -/
theorem honestTable_of_run (encodes : ∀ family, FamilyEncodes family) {shape : Shape}
    (inst : Instance shape) (steps : ℕ) (run : SailRelation inst steps)
    (header : honestHeader inst steps = some inst.header) :
    HonestTable inst steps (honestTable inst steps) ∧
      identitiesRelation inst (honestTable inst steps) := by
  have table := (encodes .base).1 shape inst steps run header
  exact ⟨table, (identitiesRelation_iff inst _).mpr fun family =>
    runEncodes_of encodes family shape inst steps _ run header table⟩

/-- Every honest prover input satisfies every identity. -/
theorem identities_of_honest (encodes : ∀ family, FamilyEncodes family) {shape : Shape}
    {inst : Instance shape} {sheets : Witness shape} (honest : Nonempty (HonestProverInput inst sheets)) :
    identitiesRelation inst sheets := by
  obtain ⟨input⟩ := honest
  exact (identitiesRelation_iff inst sheets).mpr fun family =>
    runEncodes_of encodes family shape inst input.steps sheets input.run input.header input.table

/-- The base, crossing and family claims make the trace step at that family's cycles. The
base family lifts the trace to Sail states, and the extensions bound their counts on those
states. -/
theorem replay_of_identities (extracts : ∀ family, FamilyExtracts family)
    {shape : Shape} (inst : Instance shape) (sheets : Witness shape)
    (identities : identitiesRelation inst sheets) :
    HaltingSailRun inst (replay inst sheets) := by
  have claims := (identitiesRelation_iff inst sheets).mp identities
  have family := fun family => extracts family shape inst sheets
  have steps : ∀ cycle, StepsAt inst sheets cycle := fun cycle =>
    (family (cycleFamily inst sheets cycle)).1 (claims .base) (claims .zicclsm)
      (claims (cycleFamily inst sheets cycle)) cycle rfl
  obtain ⟨within, halt, states, replayed, admissible⟩ :=
    (family .base).2 (claims .base) (claims .base) steps
  obtain ⟨integer, slots⟩ := (family .m).2 (claims .base) (claims .m) steps states replayed
  exact ⟨⟨within, states, admissible, integer, slots,
    (family .zicclsm).2 (claims .base) (claims .zicclsm) steps states replayed⟩, halt⟩

/-- The error of a list of rows is the sum of the errors of each family's rows. -/
theorem pathError_split (phases : List Phase) :
    pathError phases =
      pathError (phases.filter fun phase => phaseFamily phase = .base) +
        pathError (phases.filter fun phase => phaseFamily phase = .m) +
          pathError (phases.filter fun phase => phaseFamily phase = .zicclsm) := by
  induction phases with
  | nil => simp [pathError]
  | cons phase phases ih =>
    simp only [pathError, List.filter_cons, List.map_cons, List.sum_cons] at ih ⊢
    rw [ih]
    cases phaseFamily phase <;> simp <;> ring

-- CHECK: crates/binary-jolt-verifier/src/grinding/coverage.rs::PhaseTable::for_checked
/-- The soundness error of every shape splits into the shared rows, the M rows and the crossing
rows. A disabled extension contributes zero. -/
theorem error_by_family (ledgers : ∀ family, FamilyLedger family) (shape : Shape) :
    binaryJoltError shape = pathError (familyRows shape .base) +
      pathError (integerPhases shape) + pathError (crossingPhases shape) := by
  rw [← (ledgers .m).1 shape, ← (ledgers .zicclsm).1 shape]
  exact pathError_split _

variable (shape : Shape) (scope : shape.configuration.InScope = true)

-- CHECK: crates/binary-jolt-verifier/src/verifier.rs::verify_body
/-- The batches check all of `identitiesRelation` when they check each family's part.
A state function for the intersection follows the first family whose claims fail. -/
theorem remaining_sound_of_families (sound : ∀ family, BatchesSound family)
    (primeCount : Integer.PublishedPrimeCountBound) :
    (Choreo.oracleVerifier (remaining shape scope)).rbrSoundness
      {input | identitiesRelation input.1 input.2.2} Set.univ
      (remainingError shape scope) := by
  refine Router.Slots.sound_forall (s := remaining shape scope)
    (fun family : Family => {input | FamilyIdentities input.1 input.2.2 family})
    (fun _ => Set.univ) ?_ (fun _ _ _ => Set.mem_univ _)
    (fun family => sound family shape scope primeCount)
  intro input invalid
  have failed := mt (identitiesRelation_iff input.1 input.2.2).mpr invalid
  exact not_forall.mp failed

-- CHECK: crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness::prepare_with_ram
/-- Sending the witness preserves every field of the honest input, and the encodings give the
identities on the sent sheets. The remaining batches therefore succeed for every supported draw
of the script. -/
theorem binaryJolt_perfectlyComplete (encodes : ∀ family, FamilyEncodes family)
    (complete : BatchesComplete) :
    Choreo.PerfectlyComplete (binaryJolt shape scope)
      {input | Nonempty (HonestProverInput input.1.1 input.2)} Set.univ := by
  refine Choreo.PerfectlyComplete.bind
    (s₁ := Choreo.attachWitness (StmtIn := Instance shape) (In := .empty)
      (witnessInterface shape)) ?_ (complete shape scope)
  exact Choreo.attachWitness_perfectlyComplete
    (rel := fun input sheets => Nonempty (HonestProverInput input.1 sheets))
    (L := {input | Nonempty (HonestProverInput input.1 input.2.2) ∧
      identitiesRelation input.1 input.2.2})
    (fun _ _ _ honest => ⟨honest, identities_of_honest encodes honest⟩)

-- CHECK: crates/binary-jolt-verifier/src/verifier/commitments.rs::commitment_geometry
/-- The first message is the entire extracted witness. Sending it adds no error. -/
theorem extract_witness (sound : ∀ family, BatchesSound family)
    (primeCount : Integer.PublishedPrimeCountBound) :
    ∃ state : (Choreo.oracleVerifier (binaryJolt shape scope)).KnowledgeStateFunction
        (fun input sheets => identitiesRelation input.1 sheets) (fun _ _ _ (_ : Unit) => True),
      state.LocallyBounded ⟨Choreo.uniformDraw (binaryJoltSpec shape scope)⟩
        (binaryJoltNodeError shape scope) ∧
      ∀ input transcript, state.extractAlong input transcript () = some transcript.1 := by
  let first := OracleProtocolSpec.oracle (Witness shape) (witnessInterface shape)
    OracleProtocolSpec.done
  let tail := fun _ : Path first => remainingSpec shape scope
  have draw : Choreo.uniformDraw (binaryJoltSpec shape scope) =
      combineDraw oracleRoles first tail (Choreo.uniformDraw first)
        (fun _ => Choreo.uniformDraw (remainingSpec shape scope)) :=
    Choreo.uniformDraw_append first tail
  have error : binaryJoltNodeError shape scope =
      combineDraw (m := fun _ => ENNReal) oracleRoles first tail 0
        (fun _ => remainingError shape scope) := by
    funext node
    rcases node with ⟨(_ | ⟨⟨⟩, node⟩), challenge⟩
    · exact nomatch challenge
    · rfl
  rw [draw, error]
  exact Choreo.attachWitness_bind_extractAlong (In := .empty) (I := witnessInterface shape)
    (remaining shape scope) (fun _ _ _ identities => identities) _
    (remaining_sound_of_families shape scope sound primeCount)

-- CHECK: crates/binary-jolt-verifier/src/proof/execution_header.rs::RegisteredHeaderLayout::read
/-- The extractor returns the first halt of the original commitment. Replay preserves every
local bound. -/
theorem extract_run (sound : ∀ family, BatchesSound family)
    (extracts : ∀ family, FamilyExtracts family)
    (primeCount : Integer.PublishedPrimeCountBound) :
    ∃ state : (Choreo.oracleVerifier (binaryJolt shape scope)).KnowledgeStateFunction
        (fun input steps => HaltingSailRun input.1 steps) (fun _ _ _ (_ : Unit) => True),
      state.LocallyBounded ⟨Choreo.uniformDraw (binaryJoltSpec shape scope)⟩
        (binaryJoltNodeError shape scope) ∧
      ∀ input transcript,
        state.extractAlong input transcript () = some (replay input.1 transcript.1) := by
  obtain ⟨state, bounded, extracted⟩ := extract_witness shape scope sound primeCount
  have halts : ∀ (input : Instance shape × OracleBundle.empty.Data) steps,
      (∃ sheets, identitiesRelation input.1 sheets ∧ replay input.1 sheets = steps) →
        HaltingSailRun input.1 steps := by
    rintro input _ ⟨sheets, identities, rfl⟩
    exact replay_of_identities extracts input.1 sheets identities
  let decode := fun (input : Instance shape × OracleBundle.empty.Data) => replay input.1
  let accepts := fun input transcript (_ : Unit) =>
    (Choreo.oracleVerifier (binaryJolt shape scope)).validAcceptance input transcript {_out | True}
  let mapped := state.comap id (WitIn' := fun _ => ℕ) decode (fun _ _ w => w)
    (W' := fun _ _ => Unit) (validOutput' := accepts) (fun _ _ _ accepted => accepted)
  refine ⟨mapped.weakenInput halts,
    fun input => (bounded input).comap.weakenInput, fun input transcript => ?_⟩
  refine (mapped.extractAlong_weakenInput halts input transcript ()).trans ?_
  refine (state.extractAlong_comap (f := id) (WitIn' := fun _ => ℕ) (inputMap := decode)
    (W' := fun _ _ => Unit) (outputMap := fun _ _ w => w) (validOutput' := accepts)
    (fun _ _ _ accepted => accepted) input transcript ()).trans ?_
  exact congrArg (Option.map (decode input)) (extracted input transcript)

/-- Every family's encoding gives the identities on an honest input. The base family's
completeness of the batches under those identities then gives perfect completeness. -/
theorem complete_of_families (obligations : ∀ family, FamilyObligations family) :
    BinaryJoltComplete := by
  intro shape scope oracle
  exact (binaryJolt_perfectlyComplete shape scope (fun family => (obligations family).encode)
    (obligations .base).hosted.1).completeness oracle

/-- The hosted soundness and extraction obligations of all three families give knowledge
soundness for every configuration in scope. -/
theorem rbrKnowledgeSound_of_families (obligations : ∀ family, FamilyObligations family)
    (primeCount : Integer.PublishedPrimeCountBound) : BinaryJoltRbrKnowledgeSound := by
  intro shape scope
  have sound : ∀ family, BatchesSound family := fun
    | .base => (obligations .base).hosted.2
    | .m => (obligations .m).hosted
    | .zicclsm => (obligations .zicclsm).hosted
  obtain ⟨state, bounded, _⟩ :=
    extract_run shape scope sound (fun family => (obligations family).extract) primeCount
  unfold BinaryJoltRbrKnowledgeSoundAt
  rw [Choreo.rbrKnowledgeSoundness_iff_uniformDraw,
    OracleVerifier.rbrKnowledgeSoundnessUsing_iff_exists_locallyBounded]
  exact ⟨state, bounded⟩

/-- The obligations of the three families imply the three headline statements for every
configuration in scope. Knowledge soundness also assumes the published prime count. The
error of every shape splits into the rows of the three families. -/
theorem composition (obligations : ∀ family, FamilyObligations family)
    (primeCount : Integer.PublishedPrimeCountBound) :
    BinaryJoltComplete ∧ BinaryJoltRbrKnowledgeSound ∧ BinaryJoltPathErrorLe ∧
      ∀ shape, binaryJoltError shape = pathError (familyRows shape .base) +
        pathError (integerPhases shape) + pathError (crossingPhases shape) :=
  ⟨complete_of_families obligations, rbrKnowledgeSound_of_families obligations primeCount,
    pathErrorLe_of_ledger (obligations .base).ledger,
    error_by_family fun family => (obligations family).ledger⟩

end BinaryJoltQed.Piop.Composition.Configured
