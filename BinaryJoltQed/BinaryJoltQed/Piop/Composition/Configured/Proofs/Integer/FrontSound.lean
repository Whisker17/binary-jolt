import BinaryJoltQed.Piop.Composition.Configured.Proofs.Integer.PrimePrice
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Front
import BinaryJoltQed.Piop.Integer.Proofs.Payload

/-!
# Soundness of the configured integer front

If the suffix proves the normalized native and advice claims and the sparse claims for
each split, the front proves the integer equations and sparse checks at every live record.
A single level uses the original sheets. With more levels the prover also commits the
auxiliary oracle before the exponent checks.
-/

namespace BinaryJoltQed.Piop.Composition.Configured.LivePlan

open Interactive Interaction Integer Integer.Records Integer.Bridge Ledger
open private single_run multiple_run retained retained_ideal from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Front
open private configured_test from BinaryJoltQed.Piop.Integer.Proofs.Payload

variable {shape : Spec.Shape} {inst : Spec.Instance shape} (live : LivePlan inst)

/-- Pull the sparse test back along the actual oracle extension. With zero coordinates
the same test has no challenge node and the suffix still receives the split.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::verify` -/
private theorem sparse_sound {B : OracleBundle} (extend : B.Data → live.front.stage.extended.Data)
    (split : live.front.stage.Split)
    (rest : SparseOutput Unit (live.front.stage.sparseShape split).drawCount → Batches B)
    (tail : ∀ out d, (rest out).Proves shape d
      ((live.front.stage.prologueOutput split out, extend d) ∈ live.front.stage.afterPrologue split))
    (earlier : Unit) (d : B.Data) :
    (Batches.applyBatch (sparseDraw Unit B (live.front.stage.sparseShape split).drawCount)
      earlier (fun _ => some (bridgeId .sparsePrologue)) rest).Proves shape d
      ((earlier, extend d) ∈ live.front.stage.beforePrologue split) := by
  let s := live.front.stage
  have sound := DrawProof.sound (Stage := Unit) (bundle := B)
    (n := (s.sparseShape split).drawCount) (d := (s.sparseShape split).prologueLoss)
    (L := {x | (x.1, extend x.2) ∈ s.beforePrologue split})
    (K := {x | (s.prologueOutput split x.1, extend x.2) ∈ s.afterPrologue split})
    (fun u x => configured_test s split u (extend x))
  exact Batches.proves_apply sound (fun n => (PrimePrice.sparse live split n).le)
    (fun _ => tail _ _)

private theorem priced_apply {B D : OracleBundle} {X Y : Type} {p : OracleProtocolSpec}
    [Choreo.HasUniformChallenges p] {batch : Choreo.OracleScript X B Y D p}
    {phases : PhaseMap p} {L : Set (X × B.Data)} {K : Set (Y × D.Data)}
    {x : X} {d : B.Data} {rest : Y → Batches D}
    (sound : (Choreo.oracleVerifier batch).rbrSoundness L K (bridgeCharge shape ∘ phases))
    (tail : ∀ y data, (rest y).Proves shape data ((y, data) ∈ K)) :
    (Batches.applyBatch batch x phases rest).Proves shape d ((x, d) ∈ L) :=
  Batches.proves_apply sound (fun _ => le_rfl) (fun _ => tail _ _)

private theorem combine (s : IntegerStage) (x : s.Stage) (d : s.bundle.Data)
    {b : Batches s.bundle}
    (dense : b.Proves shape d ((x, d) ∈ s.inputLanguage))
    (sparse : b.Proves shape d ((x, d) ∈ s.withSparse.carried)) :
    b.Proves shape d ((x, d) ∈ s.withSparse.inputLanguage) :=
  (dense.and sparse).mono fun h => ⟨h.2, h.1.2⟩

set_option maxHeartbeats 1200000 in
/-- Each prime source uses the phase map of the selected plan. The sparse checks
pass through the arithmetic argument as carried identities. At one level the empty
payload only interprets the sparse claims and introduces no oracle message.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream`,
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::verify` -/
theorem arithmetic_sound (count : PublishedPrimeCountBound)
    (single : live.front.levels.nonterminalCount = 0 → (split : live.front.stage.Split) →
      SparseOutput Unit (live.front.stage.sparseShape split).drawCount → Batches (original shape))
    (multiple : live.front.levels.nonterminalCount ≠ 0 → (split : live.front.stage.Split) →
      SparseOutput Unit (live.front.stage.sparseShape split).drawCount →
        Batches live.front.stage.extended)
    (one : ∀ h split out d, (single h split out).Proves shape d
      ((live.front.stage.prologueOutput split out, d, fun _ => false) ∈
        live.front.stage.afterPrologue split))
    (many : ∀ h split out d, (multiple h split out).Proves shape d
      ((live.front.stage.prologueOutput split out, d) ∈ live.front.stage.afterPrologue split))
    (sheets : Witness shape) :
    (live.arithmetic single multiple).Proves shape sheets
      (((), sheets) ∈ live.front.stage.withSparse.inputLanguage) := by
  let s := live.front.stage
  obtain ⟨recovered, schedule⟩ := PrimePrice.agreement live ⟨0, 0⟩
  obtain ⟨_, agree⟩ := schedule.mpr ⟨Nat.zero_le _, Nat.zero_le _⟩
  have fixed := retained s () sheets (fixedSource live.plan.rank)
  have sampled := fun choice => retained_ideal s () sheets (idealInterval live.plan.rank choice)
  unfold arithmetic
  dsimp only
  split
  · rename_i terminal
    have tail := fun (y : Unit × s.Split) (d : s.bundle.Data) =>
      live.sparse_sound (B := original shape) (fun w => (w, fun _ => false))
        y.2 (single terminal y.2) (one terminal y.2) y.1 d
    have dense := fun y d => (tail y d).mono fun h =>
      (single_language_exact s terminal y d (fun _ => false)).mp ⟨h.1.1, h.2⟩
    have sparse := fun y => (tail y sheets).mono fun h => h.1
    cases branch : live.plan.prime with
    | fixed =>
      refine combine s () sheets ?_ ?_
      · have sound := PrimePrice.single_fixed (front := live.front) count live.selected
            recovered agree branch terminal
        exact priced_apply sound dense
      · exact single_run s () sheets _ fixed terminal _ _ sparse
    | sampled choice =>
      refine combine s () sheets ?_ ?_
      · have sound := PrimePrice.single_sampled (front := live.front) count live.selected
            recovered branch terminal
        exact priced_apply sound dense
      · exact single_run s () sheets _ (sampled choice) terminal _ _ sparse
  · rename_i nonterminal
    have tail := fun (y : Unit × s.Split) =>
      live.sparse_sound (B := s.extended) id y.2 (multiple nonterminal y.2)
        (many nonterminal y.2) y.1
    have dense := fun y d => (tail y d).mono fun h =>
      show (y, d) ∈ s.outputLanguage from ⟨h.1.1, h.2⟩
    have sparse := fun y payload => (tail y (sheets, payload)).mono fun h => h.1
    cases branch : live.plan.prime with
    | fixed =>
      refine combine s () sheets ?_ ?_
      · have sound := PrimePrice.multiple_fixed (front := live.front) count live.selected
            recovered agree branch
        exact priced_apply sound dense
      · exact multiple_run s () sheets _ fixed _ _ sparse
    | sampled choice =>
      refine combine s () sheets ?_ ?_
      · have sound := PrimePrice.multiple_sampled (front := live.front) count live.selected
            recovered branch
        exact priced_apply sound dense
      · exact multiple_run s () sheets _ (sampled choice) _ _ sparse

end BinaryJoltQed.Piop.Composition.Configured.LivePlan
