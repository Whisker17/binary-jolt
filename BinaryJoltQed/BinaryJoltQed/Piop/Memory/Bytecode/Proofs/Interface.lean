import BinaryJoltQed.Piop.Memory.Bytecode.Statements

/-!
# Proofs about the interface record around the bytecode read-address batch

## Main statements

* `updateOutput_keeps_record`: proof of `UpdateOutputKeepsRecord`.
* `protocol_keeps_points`: proof of `ProtocolKeepsPoints`.
* `updateOutput_language`: proof of `UpdateOutputLanguage`.
-/

namespace BinaryJoltQed.Piop.Memory.Bytecode

open Interactive Interaction

/-- The update keeps the record before the batch. -/
theorem updateOutput_keeps_record : UpdateOutputKeepsRecord :=
  fun _ _ _ _ => rfl

/-- The protocol passes the input's points to its output. -/
theorem protocol_keeps_points : ProtocolKeepsPoints := by
  intro admitted record bits transcript
  obtain ⟨γ, β, tail⟩ := transcript
  let rounds := quadraticCodec.sumcheckProtocolSpec admitted.logKBytecode
  obtain ⟨roundTranscript, ⟨claim, ⟨⟩⟩, rfl⟩ : ∃ t : OracleTranscript rounds,
      ∃ last : OracleTranscript addressClaimProtocolSpec,
        tail = Generic.Transcript.append rounds (fun _ => addressClaimProtocolSpec) t last :=
    ⟨_, _, (Generic.Transcript.append_split rounds (fun _ => addressClaimProtocolSpec) tail).symm⟩
  dsimp only [protocol, Choreo.eval_check, Choreo.eval]
  erw [Choreo.eval_bind]
  rfl

/-- The output language read on the updated record is the protocol's. -/
theorem updateOutput_language : UpdateOutputLanguage := by
  intro admitted Record view record output bits hPoints
  have hOutput : outputOfRecord view (updateOutput record output) = output := by
    simp only [outputOfRecord, updateOutput, ← hPoints]
  change (output, bits) ∈ outputLanguage admitted ↔
    (outputOfRecord view (updateOutput record output), bits) ∈ outputLanguage admitted
  rw [hOutput]

end BinaryJoltQed.Piop.Memory.Bytecode
