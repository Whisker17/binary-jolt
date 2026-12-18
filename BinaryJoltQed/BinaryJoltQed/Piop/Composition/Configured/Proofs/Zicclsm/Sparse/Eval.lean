import BinaryJoltQed.Piop.Integer.Bridge.Proofs.SlotTransfer

/-!
# Verifier evaluation with a different hosted polynomial

At a fixed transcript the verifier checks only the encoded round messages,
the challenge sequence and the public terminal functions. A proof can therefore
replace the hosted polynomials at fixed data while keeping those functions.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured.PhysicalSparse

open Interactive Interaction Hosted Verifier.Transcript PFunctor Sumcheck
open private Integer.Bridge.SlotProofs.scheduled from
  BinaryJoltQed.Piop.Integer.Bridge.Proofs.SlotTransfer

variable {B : OracleBundle} {shape : NativeShape} {shapes : List MemberShape}

/-- Replacing hosted members with identical terminal functions leaves verification unchanged. -/
theorem host_eval_eq (native : NativePart B shape) (m m' : HostedMembers B shapes)
    (same : ∀ i, (m i).expectedFinalClaim = (m' i).expectedFinalClaim)
    (claims : Fin (shape.claimCount + shapes.length) → F128) (data : B.Data)
    (tr : OracleTranscript (hostProtocolSpec shape shapes)) :
    (hostProtocol native m claims).eval data tr = (hostProtocol native m' claims).eval data tr := by
  let batch := Batching.combineClaimsProtocolSpec (Fin (shape.claimCount + shapes.length) → F128)
  let rounds := hostRoundsProtocolSpec shape shapes
  let terminal := hostTerminalProtocolSpec shape shapes
  let rest := FreeM.append rounds fun _ => terminal
  rw [← Generic.Transcript.append_split batch (fun _ => rest) tr]
  generalize Generic.Transcript.split _ _ tr = parts
  rcases parts with ⟨⟨w, ⟨⟩⟩, restTr⟩
  rw [← Generic.Transcript.append_split rounds (fun _ => terminal) restTr]
  generalize Generic.Transcript.split _ _ restTr = parts
  rcases parts with ⟨body, values, outputs, ⟨⟩⟩
  obtain ⟨checks, final, draws, run⟩ :=
    Integer.Bridge.SlotProofs.scheduled (w ⬝ᵥ claims) [] body
  obtain ⟨_, first⟩ := run B data (hostInitialStatement native m w).1
  obtain ⟨_, second⟩ := run B data (hostInitialStatement native m' w).1
  unfold hostProtocol
  conv_lhs => erw [Choreo.eval_bind, Batching.eval_combineClaims]
  conv_rhs => erw [Choreo.eval_bind, Batching.eval_combineClaims]
  dsimp only [CoreDefinitions.independentGenerator]
  conv_lhs => erw [Choreo.eval_bind, first]
  conv_rhs => erw [Choreo.eval_bind, second]
  have eqn : expectedFinalValue native m = expectedFinalValue native m' := by
    funext w p a b
    simp only [expectedFinalValue, same]
  simp only [Choreo.eval, eqn]

end BinaryJoltQed.Piop.Composition.Configured.PhysicalSparse
