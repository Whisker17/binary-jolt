import BinaryJoltQed.Piop.Router.Cycles.Proofs.Configured

/-!
# Verifier invariance for the cycle batch

Fixing the transcript fixes all the claims checked during Sum-check and all
the challenge coordinates of the terminal. Changing the polynomials and
honest opening algorithm preserves the verifier evaluation when the public
terminal formula and the input and output functions stay fixed.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured.LinkProof

open Interactive Interaction Router.Cycles Verifier.Transcript PFunctor Sumcheck

variable {B : OracleBundle} {a : Verifier.Admitted} {S : Type}

private abbrev combined {k : ℕ} (members : Fin k → CycleMember a B) :=
  Summand.sumOf fun i => (members i).toSummand

private theorem same_rounds {k : ℕ} (fresh orig : Fin k → CycleMember a B) (n : ℕ)
    (claim : F128) (w : Fin k → F128) (s : Fin k → FixedCycleCoordinates a n)
    (d : Fin k → B.Data) (tr : OracleTranscript (quinticCodec.sumcheckProtocolSpec n)) :
    ((combined fresh).sumcheckWith ![0,1] quinticCodec n Unit (claim,w,s)).eval d tr =
    ((combined orig).sumcheckWith ![0,1] quinticCodec n Unit (claim,w,s)).eval d tr := by
  induction n generalizing claim w with
  | zero =>
    obtain ⟨⟩ := tr
    exact Eq.trans (b := ([], (claim, w, s), d)) rfl rfl
  | succ n ih =>
    obtain ⟨msg, r, rest⟩ := tr
    have step (m : Fin k → CycleMember a B) :=
      Choreo.eval_bind ((combined m).roundWith ![0,1] quinticCodec n Unit (claim,w,s))
        ((combined m).sumcheckWith ![0,1] quinticCodec n Unit) d ⟨msg, r, ⟨⟩⟩ rest
    conv_lhs => erw [step fresh, Summand.eval_roundWith, Summand.eval_round]
    conv_rhs => erw [step orig, Summand.eval_roundWith, Summand.eval_round]
    dsimp only
    let p := quinticCodec.decode (Rule.grid ![(0 : F128),1]) claim msg
    have tail := ih (Sumcheck.Impl.Representation.evaluate F128 5 p r) w
      (fun i => (fresh i).toSummand.fixStmt r (s i)) rest
    exact congrArg (fun result =>
      ([⟨"sum", decide ((∑ i : Fin 2,
          Sumcheck.Impl.Representation.evaluate F128 5 p (![0,1] i)) = claim)⟩] ++ result.1,
       result.2)) tail

private theorem core_eval_eq (batch : MemberBatch a B S) (lead : Fin batch.count)
    (other : S → Fin batch.count → CycleMember a B) (claims : Set (batch.Out × B.Data))
    (opening : S → (Fin a.logT → F128) → B.Data → batch.Opening) (stmt : S) (d : B.Data)
    (tr : OracleTranscript (configuredCoreSpec a.logT batch.count batch.Opening)) :
    let changed := {batch with member := other, outputClaims := claims, openingAt := opening}
    (configuredCore a changed lead stmt).eval d tr =
      (configuredCore a batch lead stmt).eval d tr := by
  let batching := Batching.combineClaimsProtocolSpec (Fin batch.count → F128)
  let rounds := quinticCodec.sumcheckProtocolSpec a.logT
  let terminal := OracleProtocolSpec.message batch.Opening fun _ => OracleProtocolSpec.done
  let rest := FreeM.append rounds fun _ => terminal
  rw [← Generic.Transcript.append_split batching (fun _ => rest) tr]
  generalize Generic.Transcript.split _ _ tr = parts
  rcases parts with ⟨⟨w, ⟨⟩⟩, restTr⟩
  rw [← Generic.Transcript.append_split rounds (fun _ => terminal) restTr]
  generalize Generic.Transcript.split _ _ restTr = parts
  rcases parts with ⟨body, values, ⟨⟩⟩
  have run := same_rounds (other stmt) (batch.member stmt) a.logT (w ⬝ᵥ batch.claim stmt)
    w (fun _ => FixedCycleCoordinates.initial a) (fun _ => d) body
  dsimp only
  unfold configuredCore
  conv_lhs => erw [Choreo.eval_bind, Batching.eval_combineClaims]
  conv_rhs => erw [Choreo.eval_bind, Batching.eval_combineClaims]
  dsimp only [CoreDefinitions.independentGenerator]
  conv_lhs => erw [Choreo.eval_bind, Choreo.eval_mapBundle, run]
  conv_rhs => erw [Choreo.eval_bind, Choreo.eval_mapBundle]
  rfl

set_option maxRecDepth 4096
variable {oracles : ConfiguredOracles a} {phase : Option LinkPhase}
  (batch : NativeConfiguration a oracles Unit phase)
  (other : LinkedStatement Unit phase → Fin batch.batch.count → CycleMember a oracles.bundle)
  (claims : Set (batch.batch.Out × oracles.bundle.Data))

/-- The verifier ignores both the prover polynomial and the prescribed honest openings. -/
theorem configured_eval_eq_opening (opening : LinkedStatement Unit phase →
    (Fin a.logT → F128) → oracles.bundle.Data → batch.batch.Opening)
    (d : oracles.bundle.Data) (tr : OracleTranscript
      (configuredProtocolSpec a.logT phase batch.batch.count batch.batch.Opening)) :
    let changed : NativeConfiguration a oracles Unit phase := {batch with batch := {batch.batch with
      member := other, outputClaims := claims, openingAt := opening}}
    (configuredProtocol a phase changed none ()).eval d tr =
      (configuredProtocol a phase batch none ()).eval d tr := by
  cases phase with
  | none =>
    exact core_eval_eq batch.batch.toMemberBatch (batch.batch.firstRouter a none) other claims
      opening () d tr
  | some phase =>
    rw [← Generic.Transcript.append_split (linkPhaseSpec phase) (fun _ =>
      configuredCoreSpec a.logT batch.batch.count batch.batch.Opening) tr]
    generalize Generic.Transcript.split _ _ tr = parts
    rcases parts with ⟨⟨draws, targets, ⟨⟩⟩, rest⟩
    have run := core_eval_eq batch.batch.toMemberBatch (batch.batch.firstRouter a none) other claims
      opening (LinkedInput.mk () draws targets) d rest
    dsimp only [configuredProtocol]
    conv_lhs => erw [Choreo.eval_bind]
    conv_rhs => erw [Choreo.eval_bind]
    dsimp only [linkPhase, Choreo.eval, Choreo.withInputOracles]
    exact run

/-- The same result when the opening algorithm stays fixed. -/
theorem configured_eval_eq (d : oracles.bundle.Data) (tr : OracleTranscript
    (configuredProtocolSpec a.logT phase batch.batch.count batch.batch.Opening)) :
    let changed : NativeConfiguration a oracles Unit phase :=
      {batch with batch := {batch.batch with member := other, outputClaims := claims}}
    (configuredProtocol a phase changed none ()).eval d tr =
      (configuredProtocol a phase batch none ()).eval d tr :=
  configured_eval_eq_opening batch other claims batch.batch.openingAt d tr

end BinaryJoltQed.Piop.Composition.Configured.LinkProof
