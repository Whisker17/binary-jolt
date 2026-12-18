import BinaryJoltQed.Piop.Memory.Read.Proofs.Assembly
import BinaryJoltQed.Piop.Memory.Read.Proofs.Interface
import BinaryJoltQed.Piop.Memory.Read.Proofs.Mirrors

/-!
# Completeness and soundness of the memory read batch

## Main statements

* `memoryRead_complete`: proof of `MemoryReadComplete`.
* `memoryRead_round_by_round_sound`: proof of `MemoryReadRoundByRoundSound`.
* `memoryRead_knowledge_sound`: proof of `MemoryReadKnowledgeSound`, from round-by-round
  soundness.
* `memoryRead_mirror_round_by_round_sound`: proof of `MemoryReadMirrorRoundByRoundSound`.
* `configured_complete`, `configured_round_by_round_sound`, `configured_knowledge_sound`,
  `configured_mirror_round_by_round_sound`: the same for a port plan.
-/

namespace BinaryJoltQed.Piop.Memory.Read

open Interactive BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

/-- With no mirror claims, the extra predicate holds at every prefix. -/
private theorem noMirrors : CarriesThroughRounds (fun _ => True) :=
  ⟨fun _ _ _ => trivial, fun _ h => (h trivial).elim⟩

/-- A tree for each false input gives soundness when the script preserves the data. -/
private theorem sound_of_certificates {I : OracleBundle} {X Y : Type} {p : OracleProtocolSpec}
    [Choreo.HasUniformChallenges p] {s : Choreo.OracleScript X I Y I p Unit Unit}
    {A : Set (X × I.Data)} {B : Set (Y × I.Data)} {err}
    (cert : ∀ x d, Certificate (s x) d d ((x, d) ∈ A) (fun y => (y, d) ∈ B) err) :
    (Choreo.oracleVerifier s).rbrSoundnessUsing A B ⟨Choreo.uniformDraw p⟩ err := by
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨x, d⟩ bad => ?_
  refine RBRSoundnessTree.weaken (fun _ => bad) ?_ (cert x d).sound.some
  intro tr
  rw [Choreo.oracleVerifier_validAcceptance_iff, (cert x d).stable]
  exact id

/-- The first coordinates of a reconstructed round point are its address. -/
private theorem reported_address {config : ReadConfig} (y : ReadOutput config) :
    pointAddress (config := config) ⟨List.ofFn (Fin.append y.aRam y.r₄), by simp⟩ = y.aRam := by
  funext i
  have hi : i.val < (List.ofFn (Fin.append y.aRam y.r₄)).length := by simp; omega
  unfold pointAddress
  rw [List.getD_eq_getElem _ _ hi, List.getElem_ofFn]
  exact Fin.append_left _ _ i

/-- The batch for a port plan is complete with error zero. -/
theorem configured_complete : ConfiguredComplete := by
  intro config oracle bitsOf plan hooks challenges _
  apply Choreo.PerfectlyComplete.completeness
  rintro ⟨input, data⟩ ⟨⟩ valid obs hobs
  have cert := configured_certificate config oracle bitsOf data (fun _ => True)
    plan hooks input noMirrors
  obtain ⟨ok, same, out, _⟩ := cert.honest ⟨valid, trivial⟩ obs hobs
  refine ⟨ok, ?_⟩
  change obs.2.1.1 ∈ configuredOutputLanguage config oracle bitsOf plan hooks
  rw [← same] at out
  exact out

/-- The batch for a port plan is round-by-round sound, with the error of each challenge given by
`configuredRoundError`. -/
theorem configured_round_by_round_sound : ConfiguredRoundByRoundSound := by
  intro config oracle bitsOf plan hooks _
  apply sound_of_certificates
  intro input data
  exact (configured_certificate config oracle bitsOf data (fun _ => True)
    plan hooks input noMirrors).congr (by simp) (fun _ => by simp)

/-- The batch for a port plan is round-by-round knowledge sound with an empty auxiliary
witness. -/
theorem configured_knowledge_sound : ConfiguredKnowledgeSound :=
  fun admitted oracle bitsOf plan hooks occupied =>
    Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
      (configured_round_by_round_sound admitted oracle bitsOf plan hooks occupied)

/-- The address rounds carry the mirror residuals of the native RAM chunks at $r_3$
and the base chunks of every occupied straddle family. -/
theorem configured_mirror_round_by_round_sound : ConfiguredMirrorRoundByRoundSound := by
  intro config oracle bitsOf plan hooks selected bases r₃ _ covers ram
  apply sound_of_certificates
  intro input data
  let M := mirrorHolds selected bases r₃ (bitsOf data) data
  have carry : CarriesThroughRounds M :=
    ⟨mirrorHolds_append selected bases r₃ (bitsOf data) data, fun l bad =>
      (mirrorHolds_card_le selected bases r₃ (bitsOf data) data l bad).trans (by decide)⟩
  refine (configured_certificate config oracle bitsOf data M plan hooks input carry).congr
    (and_congr_right' (mirrorHolds_initial selected bases r₃ (bitsOf data) data).symm) ?_
  intro output
  let y := ConfiguredOutput.native plan output
  let point : FixedChallenges (config.logKRam + config.logT) 0 :=
    ⟨List.ofFn (Fin.append y.aRam y.r₄), by simp⟩
  have final := mirrorHolds_final selected bases r₃ (bitsOf data) data covers ram point
  rw [show pointAddress (config := config) point = y.aRam from reported_address y] at final
  exact and_congr_right' final

/-- The memory read batch is complete with error zero. -/
theorem memoryRead_complete : MemoryReadComplete := by
  intro admitted challenges
  have complete := configured_complete (ReadConfig.native admitted) (bitsOracle admitted)
    id [] (emptyHooks _ _) challenges (by simp [PlanOccupied])
  rw [(configured_languages_native admitted).1, (configured_languages_native admitted).2] at complete
  exact complete

/-- The memory read batch is round-by-round sound, with the error of each challenge given by
`memoryReadRoundError`. -/
theorem memoryRead_round_by_round_sound : MemoryReadRoundByRoundSound := by
  intro admitted
  have sound := configured_round_by_round_sound (ReadConfig.native admitted) (bitsOracle admitted)
    id [] (emptyHooks _ _) (by simp [PlanOccupied])
  rw [(configured_languages_native admitted).1, (configured_languages_native admitted).2] at sound
  exact sound

/-- The memory read batch is round-by-round knowledge sound with an empty auxiliary witness. -/
theorem memoryRead_knowledge_sound : MemoryReadKnowledgeSound :=
  fun admitted =>
    Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing (memoryRead_round_by_round_sound admitted)

/-- The memory read batch carries the mirror residuals of the RAM chunks from $r_3$ to the
address point, round-by-round soundly with the errors of `memoryReadRoundError`. -/
theorem memoryRead_mirror_round_by_round_sound : MemoryReadMirrorRoundByRoundSound := by
  intro admitted selected r₃ covers ram
  have sound := configured_mirror_round_by_round_sound (ReadConfig.native admitted)
    (bitsOracle admitted) id [] (emptyHooks _ _) selected Fin.elim0 r₃
    (by simp [PlanOccupied]) covers ram
  rw [(configured_languages_native admitted).1, (configured_languages_native admitted).2] at sound
  simp only [List.length_nil, Fin.forall_fin_zero, and_true] at sound
  exact sound

end BinaryJoltQed.Piop.Memory.Read
