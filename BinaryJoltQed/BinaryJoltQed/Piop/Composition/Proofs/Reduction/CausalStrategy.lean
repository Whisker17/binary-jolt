import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ClosingRound
import VCVio.OracleComp.EvalDist.Measure

/-!
# Private computation between the final gather and the slot lanes

The prover can compute a new state after seeing the gather coefficients. There is no
message before the fresh lane draw. Only that independent draw moves across the state
update. The slot multipliers and all later messages belong to the continuation.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction OracleComp Verifier Verifier.Transcript

private theorem ordered_draw :
    (($ᵗ (Fin 3 → F128)) >>= fun c => (fun lanes => (c, lanes)) <$> ($ᵗ (Fin 2 → F128))) =ᵈ
      ((fun z : Fin 5 → F128 => (![z 0, z 1, z 2], ![z 3, z 4])) <$> ($ᵗ (Fin 5 → F128))) := by
  intro event
  have law := (closing_round.2.2.2.1 event).symm
  simp only [closing_round.1] at law
  simp only [_root_.map_bind, Functor.map_map]
  exact law

/-- Grouping the final gather and the two slot lanes preserves every event of a
probabilistic observation. The state type and its sampling law may depend on the trace,
low and high coefficients. Only the observation receives lane A and lane B.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register`,
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_inputs` -/
theorem closing_interleave {G : (Fin 3 → F128) → Type} {Ω : Type}
    (K : ∀ c, ProbComp (G c)) (observe : ∀ c, G c → (Fin 2 → F128) → ProbComp Ω)
    (E : Ω → Prop) :
    Pr{let c ← $ᵗ (Fin 3 → F128); let g ← K c; let lanes ← $ᵗ (Fin 2 → F128)
       let y ← observe c g lanes}[E y] =
    Pr{let z ← $ᵗ (Fin 5 → F128); let g ← K ![z 0, z 1, z 2]
       let y ← observe ![z 0, z 1, z 2] g ![z 3, z 4]}[E y] := by
  let finish := fun w : (Fin 3 → F128) × (Fin 2 → F128) =>
    K w.1 >>= fun g => observe w.1 g w.2
  have swap :
      (($ᵗ (Fin 3 → F128)) >>= fun c =>
        K c >>= fun g => ($ᵗ (Fin 2 → F128)) >>= observe c g) =ᵈ
      (($ᵗ (Fin 3 → F128)) >>= fun c =>
        ($ᵗ (Fin 2 → F128)) >>= fun lanes => finish (c, lanes)) := by
    refine _root_.EvalDistEq.bind_right _ fun c => ?_
    exact OracleComp.EvalDistEq.bind_bind_swap (K c) ($ᵗ (Fin 2 → F128)) (observe c)
  have grouped := ordered_draw.bind_left finish
  simp only [bind_assoc, bind_map_left] at grouped
  have law := (swap.trans grouped).prEvent_eq E
  simp only [finish, _root_.map_bind] at law
  exact law

/-- The suffix may be sampled using both the private state and the lanes. An event can
inspect that state, the entire suffix, the ordered checks (including failed checks),
the result and the returned oracle data. The verifier continuation is fixed independently
of the private state. -/
theorem closing_interleave_eval {B D : OracleBundle} {X : Type} {tail : OracleProtocolSpec}
    {G : (Fin 3 → F128) → Type} (K : ∀ c, ProbComp (G c))
    (respond : ∀ c, G c → (Fin 2 → F128) → ProbComp (OracleTranscript tail))
    (next : (Fin 3 → F128) → (Fin 2 → F128) → Script B D X tail) (data : B.Data)
    (E : ∀ c, G c → (Fin 2 → F128) → OracleTranscript tail →
      List Choreo.VerifierCheck × X × D.Data → Prop) :
    let two := Choreo.challenge (Fin 3 → F128) fun c =>
      Choreo.challenge (Fin 2 → F128) (next c)
    let oneDraw := Choreo.challenge (Fin 5 → F128) fun z =>
      next ![z 0, z 1, z 2] ![z 3, z 4]
    Pr{let c ← $ᵗ (Fin 3 → F128); let g ← K c; let lanes ← $ᵗ (Fin 2 → F128)
       let tr ← respond c g lanes}[E c g lanes tr (two.eval data ⟨c, lanes, tr⟩)] =
    Pr{let z ← $ᵗ (Fin 5 → F128); let g ← K ![z 0, z 1, z 2]
       let tr ← respond ![z 0, z 1, z 2] g ![z 3, z 4]}[
         E ![z 0, z 1, z 2] g ![z 3, z 4] tr (oneDraw.eval data ⟨z, tr⟩)] := by
  intro two oneDraw
  let observe := fun c (g : G c) lanes =>
    (fun tr => E c g lanes tr ((next c lanes).eval data tr)) <$> respond c g lanes
  have law := closing_interleave K observe id
  simp only [LawfulFunctor.id_map] at law
  exact law

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
