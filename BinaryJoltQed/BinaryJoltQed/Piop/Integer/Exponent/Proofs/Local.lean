import BinaryJoltQed.Piop.Integer.Exponent.Statements

/-!
# Round-by-round soundness with a different reduction for each input

For a false input, project its reduction's state function to a single input. These functions
combine into one state function because the challenge bound is pointwise in the input.
-/

namespace BinaryJoltQed.Piop.Integer.ExponentModel

open Interactive Interaction Choreo OracleComp
open scoped ENNReal

variable {X Y : Type} {B C : OracleBundle} {p : OracleProtocolSpec} [HasUniformChallenges p]

/-- It suffices to reduce each false input to a false input with the same per-node costs. -/
theorem local_sound (S : OracleScript X B Y C p) (L : Set (X × B.Data))
    (M : Set (Y × C.Data)) (err : ChallengeNode oracleRoles p → ℝ≥0∞)
    (h : ∀ x d, (x,d) ∉ L →
      ∃ (X' : Type) (B' : OracleBundle) (Y' : Type) (C' : OracleBundle)
        (T : OracleScript X' B' Y' C' p) (L' : Set (X' × B'.Data)) (M' : Set (Y' × C'.Data))
        (x' : X') (d' : B'.Data), (x',d') ∉ L' ∧
        (oracleVerifier T).rbrSoundnessUsing L' M' ⟨uniformDraw p⟩ err ∧
        ∀ tr, (oracleVerifier S).validAcceptance (x,d) tr M →
          (oracleVerifier T).validAcceptance (x',d') tr M') :
    (oracleVerifier S).rbrSoundnessUsing L M ⟨uniformDraw p⟩ err := by
  have pointwise (u : X × B.Data) :
      Interactive.rbrSoundnessUsing oracleRoles p { _v : Unit | u ∈ L }
        (fun _ tr => (oracleVerifier S).validAcceptance u tr M) ⟨uniformDraw p⟩ err := by
    by_cases hu : u ∈ L
    · exact ⟨{ toFun := fun _ _ _ => True
               emptyTranscript := fun _ _ => hu
               proverMove := fun _ _ _ _ hn => (hn trivial).elim
               fullTranscript := fun _ _ _ hn => (hn trivial).elim },
        fun _ hn => (hn hu).elim⟩
    obtain ⟨X', B', Y', C', T, L', M', x', d', hf, hs, ha⟩ := h u.1 u.2 hu
    rw [OracleVerifier.rbrSoundnessUsing_iff] at hs
    obtain ⟨F, hF⟩ := hs
    exact ⟨{ toFun := fun path history _ => F.toFun path history (x', d')
             emptyTranscript := fun _ ht => (hf (F.emptyTranscript _ ht)).elim
             proverMove := fun path history _ => F.proverMove path history (x', d')
             fullTranscript := fun path history _ hn hac =>
               F.fullTranscript path history (x', d') hn (ha _ hac) },
      fun _ _ => hF _ hf⟩
  unfold Interactive.rbrSoundnessUsing at pointwise
  choose F hF using pointwise
  rw [OracleVerifier.rbrSoundnessUsing_iff]
  exact ⟨{ toFun := fun path history u => (F u).toFun path history ()
           emptyTranscript := fun u => (F u).emptyTranscript ()
           proverMove := fun path history u => (F u).proverMove path history ()
           fullTranscript := fun path history u => (F u).fullTranscript path history () },
    fun u hu => hF u () hu⟩

end BinaryJoltQed.Piop.Integer.ExponentModel
