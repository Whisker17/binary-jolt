import BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.Sound
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Integer.Sound
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Empty
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Live
import BinaryJoltQed.Piop.Composition.Proofs.Machine
import BinaryJoltQed.Piop.Composition.Proofs.Position
import BinaryJoltQed.Piop.Composition.Statements
import BinaryJoltQed.Piop.Openings.Proofs.Security
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Refinement
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Security

/-!
# The two proofs through the first oracle message

The extractor reads the witness and replays it to the first halt.

## Main definitions

`binaryJolt` binds the witness message to `remaining`.

## Main results

* `remaining_complete` and `remaining_sound` compose the batches after commitment.
* `binaryJolt_perfectlyComplete` includes the first witness message.
* `extract_witness` reads the original message, including the record sheets.
* `extract_run` maps the extracted table to the number of steps.
* `phaseAt_id` recovers the batch identifier from the ledger entry.
* `phaseAt_injective` separates the charged challenges on one path.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction PFunctor.FreeM Spec Ledger

section Batches

variable {shape : Shape}

/-- The admitted header selects the branch before any verifier challenge is drawn. -/
private theorem complete_of_live (mask : shape.configuration.mask = 3)
    (complete : ∀ {statement : Instance shape} (live : LivePlan statement)
      {witness : Witness shape}, HonestProverInput statement witness →
        live.batches.CompleteAt witness) :
    Choreo.PerfectlyComplete (remaining shape mask)
      {input | Nonempty (HonestProverInput input.1.1 input.1.2.2)} Set.univ := by
  rintro ⟨statement, data⟩ ⟨⟩ ⟨honest⟩ outcome supported
  have branch : (afterCommit statement mask).CompleteAt data.2 := by
    unfold afterCommit
    split
    · exact empty_complete honest mask ‹shape.bitzPlan = none›
    · exact complete _ honest
  simp only [Choreo.jointRun, remaining, Choreo.jointRunAux_mapBundle] at supported
  exact ⟨branch _ (afterCommit_follows statement mask) outcome supported, Set.mem_univ _⟩

end Batches

variable (shape : Shape) (mask : shape.configuration.mask = 3)

-- CHECK: crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream
/-- After the first commitment the honest mask-3 batches succeed for every supported
challenge. The honest header matches the counts, and the encoding places the records
of the same execution on the committed sheets. -/
theorem remaining_complete :
    Choreo.PerfectlyComplete (remaining shape mask)
      {input | Nonempty (HonestProverInput input.1.1 input.1.2.2)} Set.univ := by
  exact complete_of_live mask (fun {_} live {_} honest => live.complete honest)

-- CHECK: crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness::prepare_with_ram
/-- Sending the witness preserves every field of the honest input. The remaining
mask-3 batches therefore succeed for every supported draw of the script. -/
theorem binaryJolt_perfectlyComplete :
    Choreo.PerfectlyComplete (binaryJolt shape mask)
      {input | Nonempty (HonestProverInput input.1.1 input.2)} Set.univ := by
  refine Choreo.PerfectlyComplete.bind
    (s₁ := Choreo.attachWitness (StmtIn := Instance shape) (In := .empty)
      (witnessInterface shape)) ?_ (remaining_complete shape mask)
  exact Choreo.attachWitness_perfectlyComplete
    (rel := fun input sheets => Nonempty (HonestProverInput input.1 sheets))
    (L := {input | Nonempty (HonestProverInput input.1 input.2.2)})
    (fun _ _ _ honest => honest)

/-- Mask 3 enables the two-bit Memory router with and without an M reservation.
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` -/
private theorem remaining_eq_configured :
    remaining shape mask = Configured.remaining shape (Configured.inScope_of_mask mask) := by
  obtain ⟨⟨⟨m, z, c, f, k, b⟩, modes, sizes, counts, ports, native, caps, limits, scope⟩,
    t, a, u, records, placement, plan⟩ := shape
  have enabled : z = true := by
    have hz : ∀ cfg : Bytecode.Configuration, cfg.mask = 3 → cfg.zicclsm = true := by
      rintro ⟨m, z, c, f, k, b⟩
      revert m z c f k b
      decide
    exact hz ⟨m, z, c, f, k, b⟩ mask
  subst z
  rfl

/-- At mask 3 an invalid table fails at least one of the three configured languages. -/
private theorem failed_family (inst : Instance shape) (w : Witness shape)
    (invalid : ¬ identitiesRelation inst w) :
    ∃ family, ¬ Configured.FamilyIdentities inst w family := by
  by_contra! valid
  obtain ⟨lane, hot, entry, outputs, protect, final⟩ := valid .base
  exact invalid ⟨lane, hot, valid .m, valid .zicclsm, entry, outputs, protect, final⟩

-- CHECK: crates/binary-jolt-verifier/src/verifier.rs::verify_body
/-- The mask-3 batches reduce the identities on the original commitment to acceptance.
The published prime-count bound prices the first draw of the sampled branch. -/
theorem remaining_sound (primeCount : Integer.PublishedPrimeCountBound) :
    (Choreo.oracleVerifier (remaining shape mask)).rbrSoundness
      {input | identitiesRelation input.1 input.2.2} Set.univ
      (remainingError shape mask) := by
  have samePhase : phaseAt shape mask = Configured.phaseAt shape (Configured.inScope_of_mask mask) :=
    rfl
  have sameError : binaryJoltNodeError shape mask =
      Configured.binaryJoltNodeError shape (Configured.inScope_of_mask mask) := by
    funext node
    unfold binaryJoltNodeError Configured.binaryJoltNodeError
    rw [samePhase]
    cases Configured.phaseAt shape (Configured.inScope_of_mask mask) node <;> rfl
  rw [remaining_eq_configured shape mask]
  unfold remainingError
  simp only [sameError]
  have sound : ∀ family, Configured.BatchesSound family
    | .base => Configured.base_batches_sound
    | .m => Configured.m_batches_sound
    | .zicclsm => Configured.zicclsm_batches_sound
  exact Router.Slots.sound_forall
    (s := Configured.remaining shape (Configured.inScope_of_mask mask))
    (fun family => {input | Configured.FamilyIdentities input.1 input.2.2 family})
    (fun _ => Set.univ) (fun input => failed_family shape input.1 input.2.2)
    (fun _ _ _ => Set.mem_univ _)
    (fun family => sound family shape (Configured.inScope_of_mask mask) primeCount)

-- CHECK: crates/binary-jolt-verifier/src/verifier/commitments.rs::commitment_geometry
/-- The first message is the entire extracted witness. Sending it adds no error.
The prime-count hypothesis enters through the soundness of the remaining batches. -/
theorem extract_witness (primeCount : Integer.PublishedPrimeCountBound) :
    ∃ state : (Choreo.oracleVerifier (binaryJolt shape mask)).KnowledgeStateFunction
        (fun input sheets => identitiesRelation input.1 sheets) (fun _ _ _ (_ : Unit) => True),
      state.LocallyBounded ⟨Choreo.uniformDraw (binaryJoltSpec shape mask)⟩
        (binaryJoltNodeError shape mask) ∧
      ∀ input transcript, state.extractAlong input transcript () = some transcript.1 := by
  let first := OracleProtocolSpec.oracle (Witness shape) (witnessInterface shape)
    OracleProtocolSpec.done
  let tail := fun _ : Path first => remainingSpec shape mask
  have draw : Choreo.uniformDraw (binaryJoltSpec shape mask) =
      combineDraw oracleRoles first tail (Choreo.uniformDraw first)
        (fun _ => Choreo.uniformDraw (remainingSpec shape mask)) :=
    Choreo.uniformDraw_append first tail
  have error : binaryJoltNodeError shape mask =
      combineDraw (m := fun _ => ENNReal) oracleRoles first tail 0
        (fun _ => remainingError shape mask) := by
    funext node
    rcases node with ⟨(_ | ⟨⟨⟩, node⟩), challenge⟩
    · exact nomatch challenge
    · rfl
  rw [draw, error]
  exact Choreo.attachWitness_bind_extractAlong (In := .empty) (I := witnessInterface shape)
    (remaining shape mask) (fun _ _ _ identities => identities) _
    (remaining_sound shape mask primeCount)

-- CHECK: crates/binary-jolt-verifier/src/proof/execution_header.rs::RegisteredHeaderLayout::read
/-- The mask-3 extractor returns the first halt of the original commitment. The
published count bounds the prime projection. Replay preserves every local bound. -/
theorem extract_run (primeCount : Integer.PublishedPrimeCountBound) :
    ∃ state : (Choreo.oracleVerifier (binaryJolt shape mask)).KnowledgeStateFunction
        (fun input steps => HaltingSailRun input.1 steps) (fun _ _ _ (_ : Unit) => True),
      state.LocallyBounded ⟨Choreo.uniformDraw (binaryJoltSpec shape mask)⟩
        (binaryJoltNodeError shape mask) ∧
      ∀ input transcript,
        state.extractAlong input transcript () = some (replay input.1 transcript.1) := by
  obtain ⟨state, bounded, extracts⟩ := extract_witness shape mask primeCount
  have halts : ∀ (input : Instance shape × OracleBundle.empty.Data) steps,
      (∃ sheets, identitiesRelation input.1 sheets ∧ replay input.1 sheets = steps) →
        HaltingSailRun input.1 steps := by
    rintro input _ ⟨sheets, identities, rfl⟩
    exact replay_of_identities input.1 mask sheets identities
  let decode := fun (input : Instance shape × OracleBundle.empty.Data) => replay input.1
  let accepts := fun input transcript (_ : Unit) =>
    (Choreo.oracleVerifier (binaryJolt shape mask)).validAcceptance input transcript {_out | True}
  let mapped := state.comap id (WitIn' := fun _ => ℕ) decode (fun _ _ w => w)
    (W' := fun _ _ => Unit) (validOutput' := accepts) (fun _ _ _ accepted => accepted)
  refine ⟨mapped.weakenInput halts,
    fun input => (bounded input).comap.weakenInput, fun input transcript => ?_⟩
  refine (mapped.extractAlong_weakenInput halts input transcript ()).trans ?_
  refine (state.extractAlong_comap (f := id) (WitIn' := fun _ => ℕ) (inputMap := decode)
    (W' := fun _ _ => Unit) (outputMap := fun _ _ w => w) (validOutput' := accepts)
    (fun _ _ _ accepted => accepted) input transcript ()).trans ?_
  exact congrArg (Option.map (decode input)) (extracts input transcript)

-- CHECK: crates/binary-jolt-verifier/src/grinding/coverage.rs::PhaseTable::for_checked
/-- The ledger entry selected by `phaseAt` has the identifier supplied by the
batch that drew the challenge. The uncharged branch has no identifier. -/
theorem phaseAt_id {phases : PhaseMap (binaryJoltSpec shape mask)}
    (correspondence : PhaseCorrespondence shape mask phases)
    (node : ChallengeNode oracleRoles (binaryJoltSpec shape mask)) :
    phases node = match phaseAt shape mask node with
      | .inl index => ((ledger shape (ScheduleInputs.ofShape shape))[index]?).map (·.id)
      | .inr _ => none := by
  unfold phaseAt
  by_cases charged : Subsingleton ((challengeSpec oracleRoles (binaryJoltSpec shape mask)).Range node)
  · rw [dite_eq_left charged]
    exact (correspondence.omitted node).mpr charged
  · rw [dite_eq_right charged]
    obtain ⟨inhabited, path, onPath⟩ := correspondence.reachable node charged
    obtain ⟨position, agrees⟩ := correspondence.ordered inhabited path
    let challenge : ChargedOn shape mask path := ⟨node, onPath, charged⟩
    rw [← (agrees challenge).1]
    simp only [List.getElem?_eq_getElem (position challenge).isLt]
    exact (agrees challenge).2

-- CHECK: crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::rows
/-- Within a path of a mask-3 protocol, two challenges with the same ledger position
are the same node. This includes the shared vector after the cycle router. -/
theorem phaseAt_injective (path : Path (binaryJoltSpec shape mask))
    (left right : ChallengeNode oracleRoles (binaryJoltSpec shape mask))
    (onLeft : left ∈ challengeNodesOn oracleRoles (binaryJoltSpec shape mask) path)
    (onRight : right ∈ challengeNodesOn oracleRoles (binaryJoltSpec shape mask) path)
    (position : ℕ)
    (leftAt : phaseAt shape mask left = .inl position)
    (rightAt : phaseAt shape mask right = .inl position) : left = right := by
  unfold phaseAt at leftAt rightAt
  split at leftAt
  · contradiction
  rename_i leftCharged
  split at rightAt
  · contradiction
  rename_i rightCharged
  obtain ⟨_, correspondence⟩ := phase_correspondence shape mask
  obtain ⟨index, agrees⟩ := correspondence.ordered
    (correspondence.reachable left leftCharged).1 path
  let first : ChargedOn shape mask path := ⟨left, onLeft, leftCharged⟩
  let second : ChargedOn shape mask path := ⟨right, onRight, rightCharged⟩
  have same : index first = index second := by
    apply Fin.ext
    rw [(agrees first).1, (agrees second).1]
    exact (Sum.inl.inj leftAt).trans (Sum.inl.inj rightAt).symm
  exact congrArg Subtype.val (index.injective same)

end BinaryJoltQed.Piop.Composition
