import BinaryJoltQed.Spec.Defs.Relation

/-!
# The conditions on a halting Sail run

The named fields are equivalent to the conjunctions used to check a run and its counts.

## Main definitions

The run and capacity predicates are in `Spec/Defs/Relation.lean`.

## Main results

* `admissibleRun_iff` groups the four checks at each step.
* `fitsCapacity_iff` separates the three bounds on record counts.
* `sailRelation_iff` and `haltingSailRun_iff` expose the common state sequence.
-/

namespace BinaryJoltQed.Spec

open Bytecode Rv64i

variable {shape : Shape} (inst : Instance shape) (n : ℕ)

-- CHECK: crates/binary-jolt-verifier/src/verifier.rs::verify_stream
/-- Checking each condition along the run is equivalent to checking all four at
each step between the specified initial and terminal states. -/
theorem admissibleRun_iff (states : Fin (n + 1) → SailState) :
    AdmissibleRun inst n states ↔
      states 0 = sailInit inst ∧
        (∀ step : Fin n, FetchesListed inst (states step.castSucc) ∧
          Retires (states step.castSucc) (states step.succ) ∧
          WithinWindow inst (states step.castSucc) ∧
          KeepsProtected inst.base (states step.castSucc) (states step.succ)) ∧
        HaltsAs inst (states (Fin.last n)) ∧ OutputsAre inst.base (states (Fin.last n)) := by
  constructor
  · intro run
    exact ⟨run.initial, fun step => ⟨run.fetches step, run.retires step, run.withinWindow step,
      run.keepsProtected step⟩, run.halts, run.outputs⟩
  · rintro ⟨initial, steps, halt, outputs⟩
    exact ⟨initial, fun step => (steps step).1, fun step => (steps step).2.1,
      fun step => (steps step).2.2.1, fun step => (steps step).2.2.2, halt, outputs⟩

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/records.rs::RecordRelation
/-- Capacity bounds the active instructions of each class, their combined count
when a plan is present, and the crossings of each family. -/
theorem fitsCapacity_iff {configuration : Configuration} {logT : ℕ}
    (header : Header configuration logT) (bitzPlan : Option BitzPlan) (source : Program)
    (states : Fin (n + 1) → SailState) :
    FitsCapacity header bitzPlan source states ↔
      (∀ mClass, integerCount source states mClass ≤ header.integerCount mClass) ∧
      (∀ plan ∈ bitzPlan, ∑ mClass, integerCount source states mClass ≤ 2 ^ plan.logSlots) ∧
      ∀ family, straddleCount source states family ≤ header.familySlots family :=
  ⟨fun fits => ⟨fits.integer, fits.slots, fits.straddle⟩,
    fun ⟨integer, slots, straddle⟩ => ⟨integer, slots, straddle⟩⟩

-- CHECK: crates/binary-jolt-verifier/src/proof.rs::read_trace_exponent
/-- A bounded run witnesses the relation exactly when its own states fit the header. -/
theorem sailRelation_iff :
    SailRelation inst n ↔ n ≤ 2 ^ inst.header.logT ∧
      ∃ states, AdmissibleRun inst n states ∧
        FitsCapacity inst.admitted.header inst.admitted.bitzPlan inst.source states :=
  ⟨fun relation => ⟨relation.withinTrace, relation.run⟩, fun ⟨bound, run⟩ => ⟨bound, run⟩⟩

-- CHECK: crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::Header::final_pc
/-- Soundness adds exactly the public final PC equality to the bounded Sail run. -/
theorem haltingSailRun_iff :
    HaltingSailRun inst n ↔ SailRelation inst n ∧ haltPc inst n = inst.finalPc :=
  ⟨fun relation => ⟨relation.toSailRelation, relation.haltsAtFinalPc⟩,
    fun ⟨run, finalPc⟩ => ⟨run, finalPc⟩⟩

end BinaryJoltQed.Spec
