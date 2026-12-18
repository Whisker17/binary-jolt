import BinaryJoltQed.Piop.Integer.Proofs.Stage.Layers
import BinaryJoltQed.Piop.Integer.Proofs.Stage.Exponent
import BinaryJoltQed.Piop.Integer.Proofs.Stage.Prefix

/-!
# Refinement of the configured replay

The replay of the planned front consumes the modular and exponent draws in order.
The interactive verifier returns the same split and pending claims.
-/

namespace BinaryJoltQed.Piop.Integer.StageProof

open Interactive Interaction Verifier.Transcript Verifier.Stages.Arithmetic
open Verifier.Stages (runReplay_bind_ok)

variable (s : IntegerStage) (m : ArithmeticMessages s.plan.system s.levels s.sources)
  (r : ArithmeticReplay s.plan.system s.levels s.sources)

/-- A successful exponent replay consumes its tape and returns the actual configured split. -/
private theorem exponent_replay (bits : s.plan.system.Bits) (tables : s.levels.AuxiliaryTables)
    {modular : FrontReplay s.plan.system} {bytes : List (Fin 256)} {cs rest : List F128}
    (run : (runExponent s.plan.system s.levels s.sources s.catalogue.binding m modular bytes).runReplay
      cs = .ok (r, rest)) :
    r.modular = modular ∧ r.unusedBytes = bytes ∧ cs = r.exponent.toList ++ rest ∧
    Returns (IntegerStage.bindRecordLeaves s.plan.system s.levels s.catalogue.binding modular.output)
      (bits, tables)
      (exponentTranscript s.plan.system s.levels s.sources m r.exponent r.splits tables).2
      (s.splitOf r) ∧ s.claims (s.splitOf r) = r.output := by
  obtain ⟨modEq, bytesEq, tape, _, checks, split, preserved, claims⟩ :=
    replay_bound_exponent s.catalogue.binding m modular bytes bits tables run
  subst modular
  exact ⟨rfl, bytesEq, tape, ⟨checks, Prod.ext split preserved⟩, claims⟩

/-- The configured front runs the prefix, retains the commitment and then opens the split.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream` -/
private theorem front_eval (source : PrimeSource) (earlier : s.Stage) (data : s.bundle.Data)
    (padding : RawDraws) (payload : s.levels.Payload)
    (front : ReservedFront (Records.MOpcode.all.map s.plan.layout.capacities).sum)
    {bytes : List (Fin 256)} {cs rest : List F128}
    (run : (runBoundFront s.plan.system s.levels s.sources s.catalogue.binding source
      front m bytes).runReplay cs = .ok (r, rest)) :
    bytes = encodeRawDraws r.modular.primeDraws ++ encodeWideDraws r.modular.draws.toList ++
      r.unusedBytes ∧ cs = r.exponent.toList ++ rest ∧
    let evaluation := (s.bitzFront source earlier).eval data
      (s.configuredTranscript source m r padding payload)
    (∀ c ∈ evaluation.1, c.holds = true) ∧
      evaluation.2 = ((earlier, s.splitOf r), (data, payload)) ∧
      s.claims (s.splitOf r) = r.output := by
  dsimp only [runBoundFront] at run
  split at run
  case h_2 => cases run
  split at run
  case isFalse => cases run
  split at run
  · cases run
  · rename_i result replay
    obtain ⟨modular, unused⟩ := result
    obtain ⟨modEq, bytesEq, tape, exponent, claims⟩ := exponent_replay s m r (s.bits data)
      (s.levels.tablesOf payload) (modular := modular) (bytes := unused) run
    subst modular unused
    obtain ⟨stream, passed, output, _⟩ := bitzFront_replay_refines s.plan.system source
      m.modular bytes r.unusedBytes r.modular padding (s.bits data) replay
    let tr := bitzFrontTranscript s.plan.system source (padRawDraws r.modular.primeDraws padding)
      m.modular r.modular.draws
    obtain ⟨eq, pos⟩ := prefix_eval s data source earlier tr
    rw [eq, output] at pos
    have positive : 0 < r.modular.output.prime := (pos passed).1
    refine ⟨stream, tape, ?_⟩
    dsimp only [IntegerStage.bitzFront, IntegerStage.configuredTranscript]
    erw [Choreo.eval_bind, eq, output]
    dsimp only [IntegerStage.finishFront, IntegerStage.sendPartials, auxiliarySend,
      Choreo.withInputOracles, Choreo.bind, Choreo.bindPath, Choreo.eval]
    simp only [Choreo.VerifierComp.eval_monadPure, List.nil_append]
    erw [Choreo.eval_mapBundle, open_eval s earlier r.modular.output data payload]
    simp only [List.forall_mem_append, List.forall_mem_cons, decide_eq_true_eq]
    exact ⟨⟨passed, positive, exponent.1⟩, by rw [exponent.2], claims⟩

/-- The plan identifies the prime source and the pre-sampling guard must have succeeded. -/
theorem planned : PlannedReplayRefines := by
  intro stage schedule sameSystem hProth hCount front messages bytes challenges unused result
    earlier data padding payload
  obtain ⟨system, rank, choice, reservation, bound, entry⟩ := schedule
  change system = stage.plan.system at sameSystem
  subst system
  dsimp only [PrimeSchedule.runFront]
  intro run
  split at run
  · cases run
  · rename_i ready
    exact ⟨Bool.eq_false_iff.mpr ready, front_eval stage messages result _ earlier data padding
      payload front run⟩

end BinaryJoltQed.Piop.Integer.StageProof
