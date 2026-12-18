import BinaryJoltQed.Piop.Integer.Proofs.Stage.Transport
import BinaryJoltQed.Piop.Integer.Proofs.Stage.Replay
import BinaryJoltQed.Verifier.Stages.Batch

/-!
# Replaying exponent layers and their field draws

A successful replay consumes each layer's parent and selector challenges in order.
The logical layer checks pass before the verifier runs the continuation at the leaf.
-/

namespace BinaryJoltQed.Piop.Integer.StageProof

open Interactive Interaction Verifier.Transcript
open Verifier.Stages (runReplay_bind_ok)

open private replay_layers from BinaryJoltQed.Piop.Integer.Proofs.Stage.Replay

/-- Optional absorption does not change a replay on a fixed challenge stream. -/
theorem optional_absorb {α : Type} {b : Prop} [Decidable b] {msg : Msg}
    {p : FS ReplayFailure α} {x : α} {xs ys : List F128}
    (run : (if b then do absorbMsg msg; p else p).runReplay xs = .ok (x, ys)) :
    p.runReplay xs = .ok (x, ys) := by
  split at run <;> exact run

/-- A successful field squeeze removes exactly the returned vector. -/
theorem draw_fields {n : ℕ} {v : Vector F128 n} {cs rest : List F128}
    (run : (drawF (ε := ReplayFailure) n).runReplay cs = .ok (v, rest)) :
    cs = List.ofFn (fun i : Fin n => v[i]) ++ rest := by
  simp only [drawF, FS.runReplay] at run
  split at run
  · split at run
    · cases run
      rw [ofFn_getElem_eq_toList]
      simp
    · contradiction
  · contradiction

/-- Vector points consume no draws at dimension zero. -/
theorem draw_vector {n : ℕ} {v : Fin n → F128} {cs rest : List F128}
    (run : (drawVectorPoint n).runReplay cs = .ok (v, rest)) :
    cs = List.ofFn v ++ rest := by
  cases n with
  | zero => cases run; rfl
  | succ n =>
    rw [drawVectorPoint] at run
    obtain ⟨_, _, draw, returned⟩ := runReplay_bind_ok run
    cases returned
    exact draw_fields draw

variable {sys : IntegerSystem} {s : ExponentSchedule sys.logBits}
  {p : ℕ} (point : Fin sys.logBits → ZMod p) (d : (logicalOracles sys s).Data)

/-- The layer tape concatenates the parent challenges and selector of each layer. -/
def layerTape {n : ℕ} {k : ℕ} {levels : ExponentSchedule k}
    (draws : (i : Fin n) → LayerDraws levels i) : List F128 :=
  (List.finRange n).flatMap fun i => List.ofFn (draws i).rounds ++ List.ofFn (draws i).selector

/-- Successful evaluation with a specified output and unchanged oracles. -/
def Returns {B : OracleBundle} {O : Type} {spec : OracleProtocolSpec}
    (script : Script B O spec) (data : B.Data) (tr : OracleTranscript spec) (out : O) :=
  (∀ c ∈ (script.eval data tr).1, c.holds = true) ∧ (script.eval data tr).2 = (out, data)

/-- Replay and the layer loop agree for every continuation at the leaf. -/
theorem layers {n : ℕ} {initial : LayerState s 0}
    {m : (i : Fin n) → LayerMessages s i} {v : (i : Fin n) → LayerDraws s i}
    {final : LayerState s n} {cs rest : List F128}
    (run : (replayLayers s initial n m).runReplay cs = .ok ((v, final), rest)) :
    cs = layerTape v ++ rest ∧
    ∀ {O : Type} {q : OracleProtocolSpec}
      (tail : LayerState s n → Script (logicalOracles sys s) O q)
      (tr : OracleTranscript q) (out : O), Returns (tail final) d tr out →
      Returns (Choreo.repeatUp (T := LayerState s) (B := fun _ => logicalOracles sys s)
        (W := fun _ => Unit) (p := layerProtocolSpec s) n
        (fun i => IntegerStage.logicalLayer sys s point i) tail initial) d
        (repeatTranscript (layerProtocolSpec s) n (fun i => layerTranscript s i (m i) (v i)) tr)
        out := by
  obtain ⟨tape, checks, valid, evaluated⟩ := replay_layers (system := sys) point d run
  refine ⟨tape, ?_⟩
  intro O q tail tr out accepted
  unfold Returns
  rw [evaluated tail tr]
  exact ⟨List.forall_mem_append.mpr ⟨valid, accepted.1⟩, accepted.2⟩

end BinaryJoltQed.Piop.Integer.StageProof
