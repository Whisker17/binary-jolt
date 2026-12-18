import BinaryJoltQed.Spec.Defs.Relation

/-!
# The header for completeness

The prover computes the honest header from the run.
The final PC and the live counts of M records must be exact.
A capacity policy declares each record type's capacity from its count: the default ladder rule
omits a type with no record, and a pinned profile may reserve a type with no record.

## Main definitions

* `runIntegerCount` counts active instructions of one M class.
* `runStraddleCount` counts accesses in one crossing family.
* `CapacityPolicy` rounds a count to a capacity by the ladder rule or a pinned profile.
* `honestRecords` declares the record entries of the run.
* `honestTraceExponent` checks the number of cycles per sheet from `cycleCount`.
* `honestHeader` combines the record entries with the RAM exponent and final PC.

## Main results

`Spec/Statements.lean` specifies when the verifier accepts the honest header.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

noncomputable section

namespace BinaryJoltQed.Spec

open Bytecode Verifier Rv64i Run

/-- This is the number of M records for one M class in the first `n` steps.
The prover counts instructions with a destination other than `x0`.
Step `k` uses the state after `k` calls to `try_step` from `sailInit inst`.
`crates/binary-jolt-prover/src/integer.rs::IntegerRecords::new` -/
def runIntegerCount {shape : Shape} (inst : Instance shape) (n : ℕ)
    (mClass : Fin mClassCount) : ℕ :=
  let instructionAt := fun step => (runState inst step).bind (fetchedInstruction inst.source)
  let classAt := fun step => (instructionAt step).bind Instr.mClass
  ((Finset.range n).filter fun step => classAt step = some mClass).card

/-- This is the number of crossing accesses in one crossing family in the first `n` steps.
The prover uses the address before each step to count loads and stores separately.
`crates/binary-jolt-prover/src/family/counts.rs::FamilyWitness::straddle_counts` -/
def runStraddleCount {shape : Shape} (inst : Instance shape) (n : ℕ)
    (family : StraddleFamily) : ℕ :=
  let familyAt := fun step => (runState inst step).bind (straddleFamilyOf inst.source)
  ((Finset.range n).filter fun step => familyAt step = some family).card

/-- The prover's rule for turning a record count into a declared capacity. The default rule
`ladder` rounds each count with `ladder_k(2, ·)`. A pinned profile fixes the capacity of each
record type, with zero for a type the profile omits.
`crates/binary-jolt-prover/src/family/capacity.rs::CapacityPolicy`,
`crates/binary-jolt-prover/src/family/capacity.rs::CapacityRule` -/
inductive CapacityPolicy
  /-- The default rule `CapacityRule::Ladder`. -/
  | ladder
  /-- A pinned profile: the capacity of each record type, zero when the profile omits it.
  `crates/binary-jolt-prover/src/family/capacity.rs::CapacityProfile` -/
  | profile (capacity : Full.RecordType → ℕ)

/-- The declared capacity of a type with `count` records, zero to omit the type, and `none` when
the policy rejects the count. The ladder rounds the count, so zero records omit the type. A
profile keeps its pinned capacity when the count fits it, so a profiled type with no record stays
present. A type outside the profile must have no record.
Both the count and the capacity must fit in 32 bits.
`crates/binary-jolt-prover/src/family/capacity.rs::CapacityPolicy::capacity`,
`crates/binary-jolt-prover/src/family/capacity.rs::CapacityRule::round`,
`crates/binary-jolt-arith/src/family/capacity.rs::check_capacity` -/
def CapacityPolicy.capacity : CapacityPolicy → Full.RecordType → ℕ → Option ℕ
  | .ladder, _, count => Full.ladderK 2 count
  | .profile pinned, type, count =>
    if 2 ^ 32 ≤ count ∨ 2 ^ 32 ≤ pinned type then none
    else if pinned type = 0 then (if count = 0 then some 0 else none)
    else if count ≤ pinned type then some (pinned type) else none

/-- The number of records of each type in the first `n` steps. The model executes only RV64IM
instructions, so every type other than the Zicclsm families and the M classes has no record.
`crates/binary-jolt-prover/src/family/counts.rs::FamilyCallCounts::declarations` -/
def runRecordCount {shape : Shape} (inst : Instance shape) (n : ℕ) : Full.RecordType → ℕ
  | .straddleLoad => runStraddleCount inst n .load
  | .straddleStore => runStraddleCount inst n .store
  | .m mClass => runIntegerCount inst n mClass
  | _ => 0

/-- The record entries the prover declares for the first `n` steps: for each record type in ID
order, the policy's capacity of its record count, with the count for an M or Xbigint type. A
zero capacity omits the type. The result is `none` when the policy rejects a count.
`crates/binary-jolt-prover/src/family/counts.rs::FamilyCallCounts::declarations` -/
def honestRecords {shape : Shape} (inst : Instance shape) (n : ℕ) (policy : CapacityPolicy) :
    Option Full.RecordEntries :=
  Full.RecordType.all.filterMapM fun type => do
    let count := runRecordCount inst n type
    let capacity ← policy.capacity type count
    pure (if capacity = 0 then none
      else some ⟨type, capacity, if type.isInteger then some count else none⟩)

/-- This is the number of cycles in one sheet.
The indices select a sheet, a cycle and a column in that order. All sheets have the same
number of cycles.
`crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness::cycle_count` -/
def cycleCount {sheets cycles : ℕ} (_witness : Fin sheets → Fin cycles → Fin 256 → Bool) : ℕ :=
  cycles

-- CHECK: crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness::prepare_with_ram
-- requires a power of two. BinaryJoltWitness::trace_exponent takes its base-two logarithm.
/-- The prover writes the base-two logarithm of the padded cycle count per sheet.
The count must be a power of two. The verifier accepts an exponent from one through
`Decode.logTMax` only if the registration's trace mask contains it. This function checks only the
range, and `admitHeader` checks the mask.
An invalid count gives `none`. Additional sheets do not increase the cycle count.
`crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness::trace_exponent`
`crates/binary-jolt-verifier/src/proof.rs::check_trace_exponent` -/
def honestTraceExponent (cycles : ℕ) : Option ℕ :=
  let t := Nat.log 2 cycles
  if 1 ≤ t ∧ t ≤ Decode.logTMax ∧ cycles = 2 ^ t then some t else none

/-- The honest header describes the run of `n` steps at the RAM exponent of the shape.
The prover combines the final PC of the witness with the record entries that `policy` declares,
by default the ladder rule. In this model the final PC is the PC after `n` steps. The result is
`none` when the policy rejects a record count. Admission checks the capacities against the cycles.
`crates/binary-jolt-prover/src/prover/admission.rs::admit_typed_with_records`,
`crates/binary-jolt-prover/src/family/capacity.rs::CapacityPolicy::capacity` -/
def honestHeader {shape : Shape} (inst : Instance shape) (n : ℕ)
    (policy : CapacityPolicy := .ladder) : Option (Header shape.configuration shape.logT) :=
  (honestRecords inst n policy).map fun records =>
    { logKRam := shape.logKRam
      finalPc := haltPc inst n
      records := records }

end BinaryJoltQed.Spec
