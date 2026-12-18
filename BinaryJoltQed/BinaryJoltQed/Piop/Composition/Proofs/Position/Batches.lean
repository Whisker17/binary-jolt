import BinaryJoltQed.Piop.Composition.Proofs.Position.Path

/-!
# Labelling the continuation after each batch output

`Batches.Names` requires the same list of phase identifiers for every possible sequence
of batch outputs.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction PFunctor FreeM Ledger

variable {bundle next : OracleBundle} {Output : Type} {s : OracleProtocolSpec}
  {p : PhaseMap s} {xs ys : List PhaseId}

/-- The local indices start at zero again at the first round. -/
theorem Count.hosted {draws rounds : ℕ} (h : Count s (draws + rounds)) (batch : Batch) :
    Spells (PhaseMap.hosted (spec := s) batch draws) (hostedIds batch draws rounds) := by
  let id : ℕ → PhaseId := fun i =>
    ⟨batch, 0, if i < draws then .draw i else .round (i - draws)⟩
  have names : (List.range (draws + rounds)).map id = hostedIds batch draws rounds := by
    rw [List.range_add, List.map_append, List.map_map]
    unfold hostedIds
    congr 1
    · apply List.map_congr_left
      intro i hi
      simp [id, List.mem_range.mp hi]
    · apply List.map_congr_left
      intro i _
      simp [id]
  rw [← names]
  exact h.spells (some ∘ id) id fun _ _ => rfl

/-- The empty membership point is the sole omitted node of coverage. -/
theorem coverage_spells (bits endpoints : ℕ) :
    Spells (coveragePhaseId bits endpoints) (coverageIds bits) := by
  cases bits with
  | zero => exact .skip rfl (.challenge rfl (.done _))
  | succ n => exact .challenge rfl (.challenge rfl (.done _))

namespace Batches

/-- A list of phase names for a chain of batches must work for every continuation. -/
inductive Names : {bundle : OracleBundle} → Batches bundle → List PhaseId → Prop where
  | finish {bundle : OracleBundle} : Names (.finish (bundle := bundle)) []
  | step {bundle next : OracleBundle} {Output : Type} {s : OracleProtocolSpec}
      {batch : Choreo .oracle (.base bundle) next Unit Unit Output s}
      {p : PhaseMap s} {rest : Output → Batches next} {xs ys : List PhaseId}
      (first : Spells p xs) (later : ∀ output, Names (rest output) ys) :
      Names (.step batch p rest) (xs ++ ys)

end Batches

/-- The equality supplied by the schedule transports the labels with their tree. -/
private theorem transport_spells {t : OracleProtocolSpec} (same : s = t)
    (a : Spells p xs) : Spells (spec := t) (same ▸ p) xs := by
  cases same
  exact a

/-- Evaluating one transcript supplies a possible batch output and the next oracle data.
Uniqueness of the pointwise labels then covers every output. -/
theorem Batches.Names.labels {b : Batches bundle} (h : b.Names xs)
    (data : bundle.Data) (follows : b.Follows s) :
    ∃ phases, b.Labels follows phases ∧ Spells phases xs := by
  induction h generalizing s with
  | finish =>
    change s = OracleProtocolSpec.done at follows
    subst s
    exact ⟨fun _ => none, trivial, .done _⟩
  | @step bundle next Output spec batch phases rest firstIds laterIds first later ih =>
    let tail := follows.choose
    have same : s = spec.append (fun _ => tail) := follows.choose_spec.1
    obtain ⟨tr⟩ := first.transcript
    let result := (batch.eval data tr).2
    have continuations := fun out => ih out result.2 (follows.choose_spec.2 out)
    obtain ⟨after, _, names⟩ := continuations result.1
    refine ⟨_, ?_, transport_spells same.symm (first.append names)⟩
    refine ⟨⟨result.1⟩, after, rfl, fun out => ?_⟩
    obtain ⟨other, labels, spells⟩ := continuations out
    exact (spells.unique names) ▸ labels

end BinaryJoltQed.Piop.Composition
