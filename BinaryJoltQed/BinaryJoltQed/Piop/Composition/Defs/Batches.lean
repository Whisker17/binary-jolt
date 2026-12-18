import BinaryJoltQed.Piop.Composition.Proofs.Auxiliary

/-!
# The schedule after the first commitment

The declared M capacities select the arithmetic plan. Only a multilevel plan
requires a second commitment. Either commitment schedule allows sheet growth.

## Main definitions

* `LivePlan.batches` keeps the auxiliary handle precisely for multilevel plans.
* `afterCommit` selects the batches from the admitted mask-3 header.

## Main results

`schedule_exists` identifies the common protocol specification for each shape.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction Integer Integer.Bridge Openings Verifier.Transcript

variable {shape : Spec.Shape} {inst : Spec.Instance shape}

/-- The partials are a view of the second oracle message.
`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::AuxCommitted::into_pending` -/
def partialMap {logBits : ℕ} (levels : ExponentSchedule logBits) :
    OracleMap (OracleBundle.of levels.Payload levels.payloadInterface) (partialSlot levels).bundle :=
  ⟨partialTable levels, partialQuery levels, partialQuery_eq levels⟩

/-- A single level ends at the original opening. Otherwise the outer report fixes
the pending auxiliary claim before the verifier draws the routing challenges.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream`,
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
def LivePlan.batches (live : LivePlan inst) : Batches (original shape) :=
  let stage := live.front.stage
  live.arithmetic
    (fun _ split prologue =>
      live.afterPrologue (bundle := original shape) id (fun sheets => (sheets, fun _ => false))
        split prologue fun view _ => .original (originalAccess (committedTable view)))
    (fun multiple split prologue =>
      live.afterPrologue (bundle := stage.extended) Prod.fst id split prologue fun view result =>
        let present := live.auxiliary_present multiple split prologue
          (nativeShape := outerShape view.logT) result
        let pending := (stage.pendingOpening (nativeShape := outerShape view.logT) split
          (live.members split prologue) result).get (Option.isSome_iff_exists.mpr present)
        let coordinates := List.ofFn pending.columns ++ List.ofFn pending.rows
        let projection := OracleMap.snd stage.bundle
          (OracleBundle.of stage.levels.Payload stage.levels.payloadInterface)
        .both (highBits := stage.levels.payloadVariables - 7) (extendedAccess live view)
          ⟨fun index => coordinates.getD (7 + index.val) 0, pending.partials⟩
          ((partialMap stage.levels).comp projection))

/-- For mask 3 (RV64IM_Zicclsm), the verifier uses `emptyBatches` exactly when
the header reserves no M ranks. A reservation with zero live records still selects a plan.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::prepare`,
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_prepared_stream` -/
def afterCommit (inst : Spec.Instance shape) (mask : shape.configuration.mask = 3) :
    Batches (original shape) :=
  match selected : shape.bitzPlan with
  | none => emptyBatches inst mask
  | some plan =>
    let recovered := plan_recovered inst plan selected
    let integer := shape.placement.integer.get (Option.isSome_iff_exists.mpr recovered.1)
    let sparse := (Records.arithmeticPlan inst.header.integerCapacity inst.header.integerCount plan).get
      (Option.isSome_iff_exists.mpr recovered.2)
    let live : LivePlan inst :=
      ⟨mask, plan, integer, sparse, selected, (Option.some_get _).symm, (Option.some_get _).symm⟩
    live.batches

end BinaryJoltQed.Piop.Composition
