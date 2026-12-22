import ArkLib.Data.Probability.Instances
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CrossingRegistration

/-!
# The final crossing coefficients and the two slot lanes

After the last successful crossing response the verifier draws the trace, low and high
coefficients, then lane A and lane B. The slot mix belongs to the remaining transcript.
The equivalence below concerns uniform samples and typed evaluation at the block boundaries.
It supplies neither a round-by-round soundness bound at the intermediate node nor a transport
of adaptive strategies, extractors or byte streams.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction OracleComp PFunctor Verifier Verifier.Transcript
open Spec.Epoch1 (PlacedHeader)
open Straddle (Family ValueFields)
open Router.Slots (TraceDomain NativeRouting slotsNative)
open Router.Slots.Virtual (RoutedGather VirtualOutput batchProtocol configuredProtocol
  prefixProtocolSpec prefixProtocol prefixClaims virtualOutput)
open VirtualOperands (ExitShape)

private theorem uniform_split (split : (Fin 5 → F128) ≃ ((Fin 3 → F128) × (Fin 2 → F128)))
    (event : (Fin 3 → F128) × (Fin 2 → F128) → Prop) :
    Pr{let z ← $ᵗ (Fin 5 → F128)}[event (split z)] =
      Pr{let c ← $ᵗ (Fin 3 → F128); let lanes ← $ᵗ (Fin 2 → F128)}[event (c, lanes)] := by
  rw [SampleableType.prEvent_uniformSample_equiv split event]
  exact (SampleableType.prEvent_uniformSample_pair_of_bijective
    (g := fun (c : Fin 3 → F128) (lanes : Fin 2 → F128) => (c, lanes))
    (Equiv.refl ((Fin 3 → F128) × (Fin 2 → F128))).bijective event).symm

/-- The ordered split and its inverse couple one uniform vector to two independent draws.
For every continuation, both scripts enter it with exactly the same oracle data and suffix,
so the entire evaluation agrees, including ordered failures and returned data.

The last clause identifies the two consecutive challenges in the successful branch of
`afterMessage` when the next call is virtual slots. The preceding gathers are arbitrary.
The final trace and RAM pair forces the nonempty branch of `configuredProtocol`.
`crates/binary-jolt-verifier/src/grinding/phase.rs::PhaseGroups::straddle_gather`,
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register`,
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_inputs` -/
theorem closing_round :
    let split : (Fin 5 → F128) ≃ ((Fin 3 → F128) × (Fin 2 → F128)) :=
      (Fin.appendEquiv (α := F128) 3 2).symm
    (∀ z, split z = (![z 0, z 1, z 2], ![z 3, z 4])) ∧
    (∀ z, Fin.append (split z).1 (split z).2 = z) ∧
    (∀ (c : Fin 3 → F128) (lanes : Fin 2 → F128), split (Fin.append c lanes) = (c, lanes)) ∧
    (∀ event : (Fin 3 → F128) × (Fin 2 → F128) → Prop,
      Pr{let z ← $ᵗ (Fin 5 → F128)}[event (split z)] =
      Pr{let c ← $ᵗ (Fin 3 → F128); let lanes ← $ᵗ (Fin 2 → F128)}[event (c, lanes)]) ∧
    (∀ {B D : OracleBundle} {X : Type} {tail : OracleProtocolSpec}
        (next : (Fin 3 → F128) → (Fin 2 → F128) → Script B D X tail)
        (z : Fin 5 → F128) (data : B.Data) (tr : OracleTranscript tail),
      let pair := split z
      let two := Choreo.challenge (Fin 3 → F128) fun c =>
        Choreo.challenge (Fin 2 → F128) (next c)
      let oneDraw := Choreo.challenge (Fin 5 → F128) fun w => next (split w).1 (split w).2
      two.eval data ⟨pair.1, pair.2, tr⟩ = oneDraw.eval data ⟨z, tr⟩ ∧
        oneDraw.eval data ⟨z, tr⟩ = (next pair.1 pair.2).eval data tr) ∧
    ∀ {B : OracleBundle} {frame : PlacedHeader} {family : Family} {domain : TraceDomain}
        (sources : Sources B) (pre : List (RoutedGather B)) (routing : NativeRouting domain B)
        (exit : ExitShape) (input : Router.Slots.Input domain)
        (stop : Script B B (VirtualOutput domain exit) OracleProtocolSpec.done)
        (x : Point frame family) (msg : Message family) (sent : ValueFields F128)
        (ok : decode family msg = some sent),
      let gathers := fun sample : Sample frame family =>
        let g := sample.gather sources
        pre ++ [g.gather, g.ram]
      let slots := fun sample => batchProtocol domain routing (gathers sample) exit input
      let next : (Fin 3 → F128) → (Fin 2 → F128) →
          Script B B (VirtualOutput domain exit)
            (FreeM.append (prefixProtocolSpec exit) fun _ => OracleProtocolSpec.done) :=
        fun c lanes =>
          let gs := gathers ⟨x, msg, sent, ok, c⟩
          (prefixProtocol (slotsNative routing input lanes) domain.logT gs exit
            (prefixClaims input lanes gs)).bind fun result =>
              Choreo.done (virtualOutput input lanes gs result) (OracleMap.id B)
      (∀ sample, HEq (configuredProtocol domain routing exit (gathers sample) input)
        (slots sample)) ∧
      afterMessage stop slots x msg (some sent) ok =
        Choreo.challenge (Fin 3 → F128) fun c => Choreo.challenge (Fin 2 → F128) (next c) := by
  intro split
  refine ⟨?_, fun z => split.symm_apply_apply z, fun c lanes => split.apply_symm_apply (c, lanes),
    uniform_split split, ?_, ?_⟩
  · intro z
    apply Prod.ext
    · funext i
      fin_cases i <;> rfl
    · funext i
      fin_cases i <;> rfl
  · intros
    exact ⟨rfl, rfl⟩
  · intro B frame family domain sources pre routing exit input stop x msg sent ok gathers slots next
    refine ⟨?_, rfl⟩
    intro sample
    cases pre <;> rfl

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
