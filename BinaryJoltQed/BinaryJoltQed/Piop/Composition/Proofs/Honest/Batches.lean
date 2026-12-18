import BinaryJoltQed.Piop.Composition.Defs.Flow
import BinaryJoltQed.Piop.Composition.Proofs.Carry

/-!
# Completeness at one committed input

The continuation may use both the output of the batch and the oracle data on that path.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction PFunctor.FreeM OracleComp

variable {bundle next : OracleBundle} {Output : Type} {spec : OracleProtocolSpec}

/-- A single honest input suffices when the continuation can depend on the whole earlier run. -/
def Batches.CompleteAt (batches : Batches bundle) (data : bundle.Data) : Prop :=
  ∀ schedule (follows : batches.Follows schedule),
    ∀ outcome ∈ support ((batches.run schedule follows).jointRunAux () data true),
      outcome.2.2 = some outcome.2.1.1

/-- Identifying the schedule transports acceptance along with the dependent script. -/
private theorem accepts_cast {schedule : OracleProtocolSpec} (same : schedule = spec)
    (script : Choreo .oracle (.base bundle) .empty Unit Unit Unit spec) (data : bundle.Data)
    (accepts : ∀ o ∈ support (script.jointRunAux () data true), o.2.2 = some o.2.1.1) :
    ∀ o ∈ support ((show Choreo .oracle (.base bundle) .empty Unit Unit Unit schedule from
      same.symm ▸ script).jointRunAux () data true), o.2.2 = some o.2.1.1 := by
  subst schedule
  exact accepts

/-- Carry the actual output and its oracle data to the rest of the batches on each path. -/
theorem Batches.complete_step
    {batch : Choreo .oracle (.base bundle) next Unit Unit Output spec}
    {phases : PhaseMap spec} {rest : Output → Batches next} {data : bundle.Data}
    (step : ∀ o ∈ support (batch.jointRunAux () data true),
      o.2.2 = some o.2.1.1 ∧ (rest o.2.1.1.1).CompleteAt o.2.1.1.2) :
    (Batches.step batch phases rest).CompleteAt data := by
  intro schedule follows
  rw [Batches.run]
  refine accepts_cast follows.choose_spec.1 _ data ?_
  intro outcome supported
  obtain ⟨first, hf, last, hl, he⟩ := Choreo.support_jointRunAux_bindPath
    (p₂ := fun _ => follows.choose) batch
    (fun _ output => (rest output).run _ (follows.choose_spec.2 output))
    () data true outcome supported
  obtain ⟨accepts, complete⟩ := step first hf
  rw [accepts, Option.isSome_some] at hl
  rw [he]
  exact complete _ (follows.choose_spec.2 _) last hl

/-- Discarding the handles after the last check accepts every input. -/
theorem Batches.complete_finish (data : bundle.Data) :
    Batches.finish.CompleteAt (bundle := bundle) data := by
  intro schedule follows
  change schedule = OracleProtocolSpec.done at follows
  subst schedule
  intro outcome supported
  simp only [Batches.run, Batches.discard, Choreo.jointRunAux_finish,
    mem_support_pure_iff] at supported
  subst outcome
  rfl

end BinaryJoltQed.Piop.Composition
