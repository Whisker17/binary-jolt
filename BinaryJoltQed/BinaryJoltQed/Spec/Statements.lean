import BinaryJoltQed.Spec.Defs.HonestHeader

/-!
# Statements about the relation, canonical rows and the honest header

Under either full public RV64IM_Zicclsm domain, a run in `SailRelation` has an admitted
honest header at the same trace exponent exactly when its ladder-rounded capacities fit the
trace. The run then satisfies `HaltingSailRun` at the new shape. Completeness at the original
header remains open.

## Main definitions

* `CanonicalAllowAbsent`: every record table of the canonical row may be empty.
* `CanonicalPresentInterval`: the record exponent masks of the canonical row are closed downward.
* `CanonicalGeometry`: under the canonical row, admission accepts every valid header whose
  capacities are at most those of an admitted one, with a new placement and BitZ plan.
* `SailRelationCongr`: the run conditions read the statement, source, configuration, trace and
  RAM exponents, and nothing else of the instance.
* `LadderFits` checks the trace and M budgets after rounding the run's counts.
* `HonestHeaderAdmits` characterizes admission of the default honest header.
* `FitsCapacityHonestHeader`: every admissible run fits its honest header.
* `HonestHeaderAdmitted`: a run in the relation is in the relation for an instance whose header
  is the honest header.

## Main results

The proofs are in `Spec/Proofs/Statements.lean`.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

noncomputable section

namespace BinaryJoltQed.Spec

open Bytecode Verifier Rv64i Run

/-- Every record table of the canonical RV64IM_Zicclsm row accepts an empty table: each M class
and each crossing family has `allowAbsent`.
`crates/binary-jolt-verifier/src/admission/descriptor/versions.rs::Component::record_domain` -/
def CanonicalAllowAbsent : Prop :=
  ∀ registration : Registration, CanonicalMask3 registration →
    (∀ mClass, (registration.integerDomain mClass).allowAbsent = true) ∧
      ∀ family, (registration.straddleDomain family).allowAbsent = true

/-- The record exponent masks of the canonical RV64IM_Zicclsm row are closed downward: a smaller
exponent is in the mask whenever a larger one is. Capacity admission does not read these masks.
`crates/binary-jolt-verifier/src/admission/descriptor/capacity.rs::RegistrationDescriptor::check_capacities` -/
def CanonicalPresentInterval : Prop :=
  ∀ registration : Registration, CanonicalMask3 registration →
    (∀ mClass logRows logRows', logRows ≤ logRows' →
      (registration.integerDomain mClass).presentLogRows logRows' = true →
        (registration.integerDomain mClass).presentLogRows logRows = true) ∧
      ∀ family logRows logRows', logRows ≤ logRows' →
        (registration.straddleDomain family).presentLogRows logRows' = true →
          (registration.straddleDomain family).presentLogRows logRows = true

/-- Under the canonical RV64IM_Zicclsm row, admission accepts a header `header'` with the same
RAM exponent and final PC as an admitted header `header`, valid record entries, and each
capacity at most `header`'s. The live counts of `header'` are arbitrary within its capacities.
The verifier recomputes the BitZ plan and the placement from the capacities of `header'`. The
resulting resources pass the caps and the statement checks give the same result.
`crates/binary-jolt-verifier/src/admission/descriptor/capacity.rs::RegistrationDescriptor::check_capacities`,
`crates/binary-jolt-verifier/src/admission/descriptor/domain.rs::RegistrationDescriptor::check_compiled_geometry` -/
def CanonicalGeometry : Prop :=
  ∀ (registration : Registration) (logT : ℕ)
    (statement : ConfiguredStatement registration.configuration)
    (header header' : Header registration.configuration logT) (placement : Placement)
    (bitzPlan : Option BitzPlan) (admitted : Admitted registration logT),
    CanonicalMask3 registration →
    admitHeader registration statement header placement bitzPlan = .ok admitted →
    header'.logKRam = header.logKRam → header'.finalPc = header.finalPc →
    header'.records.valid = true →
    (∀ type, header'.records.capacityOf type ≤ header.records.capacityOf type) →
    ∃ (placement' : Placement) (admitted' : Admitted registration logT),
      selectedPlacement header' statement.program.logKBytecode = some placement' ∧
      admitHeader registration statement header' placement'
          (selectedPlan header'.integerCapacity) = .ok admitted' ∧
        admitted'.base = admitted.base

/-- The run conditions of the relation depend on the instance only through its statement, its
source program, its configuration, its trace exponent and its RAM exponent: two instances that
agree on these have the same admissible runs, whatever their final PCs, record entries and
placements. The statements have types indexed by the configurations, so they are compared with
`HEq`. -/
def SailRelationCongr : Prop :=
  ∀ (shape shape' : Shape) (inst : Instance shape) (inst' : Instance shape'),
    shape.configuration = shape'.configuration → HEq inst.statement inst'.statement →
    inst.source = inst'.source → shape.logT = shape'.logT → shape.logKRam = shape'.logKRam →
    ∀ n states, AdmissibleRun inst n states ↔ AdmissibleRun inst' n states

/-- The prover can declare the default capacities within both the trace and M budgets. Rounding
several counts separately can exceed the trace even if the unrounded counts fit.
`crates/binary-jolt-prover/src/family/capacity.rs::CapacityRule::round`,
`crates/binary-jolt-arith/src/family/capacity.rs::capacity_charge` -/
def LadderFits {shape : Shape} (inst : Instance shape) (n : ℕ) : Prop :=
  ∃ header, honestHeader inst n = some header ∧
    Full.capacityCharge header.records ≤ 2 ^ shape.logT ∧ Full.mCapacity header.records ≤ 2 ^ 27

-- CHECK: crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness::trace_exponent
-- computes the header exponent from the padded witness used by the prover.
/-- Under a canonical RV64IM_Zicclsm registration, the verifier accepts the default honest
header of a run in the relation exactly when the rounded capacities fit the trace and the M budget.
The verifier recomputes the placement and BitZ plan from these capacities.
`crates/binary-jolt-verifier/src/admission/descriptor/capacity.rs::RegistrationDescriptor::check_capacities`,
`crates/binary-jolt-prover/src/family/capacity.rs::CapacityPolicy::capacity` -/
def HonestHeaderAdmits : Prop :=
  ∀ (shape : Shape) (inst : Instance shape) (n : ℕ), CanonicalMask3 shape.registration →
    SailRelation inst n →
      (LadderFits inst n ↔ ∃ header, honestHeader inst n = some header ∧
        honestTraceExponent (2 ^ shape.logT) = some header.logT ∧
        ∃ (placement : Placement) (admitted : Admitted shape.registration shape.logT),
          selectedPlacement header shape.logKBytecode = some placement ∧
          admitHeader shape.registration inst.statement header placement
            (selectedPlan header.integerCapacity) = .ok admitted)

/-- Every admissible run within the trace fits the record tables of its honest header and every
BitZ plan that admission accepts for that header. The live M counts and crossing capacities
cover the run, and the M records fit the plan's slots. The separate theorem `exactInteger`
proves equality for the live M counts.
`crates/binary-jolt-prover/src/family/counts.rs::FamilyCallCounts::declarations` -/
def FitsCapacityHonestHeader : Prop :=
  ∀ (shape : Shape) (inst : Instance shape) (n : ℕ) (states : Fin (n + 1) → SailState)
    (header : Header shape.configuration shape.logT) (bitzPlan : Option BitzPlan),
    n ≤ 2 ^ shape.logT → AdmissibleRun inst n states → honestHeader inst n = some header →
      bitzPlanAdmitted header.integerCapacity bitzPlan = true →
      FitsCapacity header bitzPlan inst.source states

-- CHECK: crates/binary-jolt-prover/src/prover/batches.rs::prove_from_outer writes the
-- exponent checked against the packed witness by prover/admission.rs::validate_witness.
/-- Under a canonical RV64IM_Zicclsm registration, a run in `SailRelation` has an instance
with its default honest header exactly when the rounded capacities fit the trace and the M budget.
The new shape keeps the registration, the trace, RAM and program-table exponents, and takes the honest header's record entries and the recomputed placement and BitZ plan. The new
instance keeps the statement and the source program, and its header is the honest header, whose
final PC is `haltPc inst n`.
`crates/binary-jolt-arith/src/family/capacity.rs::capacity_charge` -/
def HonestHeaderAdmitted : Prop :=
  ∀ (shape : Shape) (inst : Instance shape) (n : ℕ), CanonicalMask3 shape.registration →
    SailRelation inst n →
      (LadderFits inst n ↔ ∃ header, honestHeader inst n = some header ∧
        honestTraceExponent (2 ^ shape.logT) = some header.logT ∧
        ∃ (placement : Placement) (bitzPlan : Option BitzPlan),
        let shape' : Shape :=
          { shape with
            records := header.records
            placement := placement
            bitzPlan := bitzPlan }
        ∃ inst' : Instance shape', inst'.statement = inst.statement ∧
          inst'.source = inst.source ∧ inst'.header = header ∧ HaltingSailRun inst' n)

end BinaryJoltQed.Spec
