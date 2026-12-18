import BinaryJoltQed.Piop.Composition.Configured.Defs.Correspondence
import BinaryJoltQed.Piop.Composition.Configured.Defs.Phases
import BinaryJoltQed.Piop.Composition.Statements

/-!
# The three families of a configuration in scope

A configuration in scope enables the base family and optionally M and Zicclsm.
Each family states six obligations about the records, cycles and ledger rows it adds. Together
they imply the headline statements of `Configured/Statements.lean` for every configuration in
scope. Completeness and soundness of the batches after the commitment stay whole-protocol
obligations, because every shared batch checks claims of all three families at once.

* The base family covers native lanes, register and RAM history, protection, the halt and the
  Sail simulation.
* The M family covers lowering, the census, BitZ arithmetic, pointer coverage, advice parity
  and virtual operands.
* The Zicclsm family covers the alignment policy, crossing parity, the load and store links,
  two-word reads and protection of crossing writes.

## Main definitions

* `Family` names the three families and `Family.Enabled` says which ones a configuration uses.
* `FamilyIdentities` splits `identitiesRelation` into the claims of each family.
* `StepsAt` says that the extracted trace takes one machine step at a cycle.
* `cycleFamily` assigns each cycle to the family of its fetched instruction.
* `ReplayedBy` says that Sail states represent the extracted trace up to the halt.
* `phaseFamily` assigns each ledger row to a family.
* `FamilyObligations` collects the six obligations of one family.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Interaction Spec Rv64i Protocol Verifier.Transcript Ledger Reduce.Ports

/-- The three families of the configurations in scope. -/
inductive Family
  /-- RV64I execution without crossing accesses. -/
  | base
  /-- The M extension: multiplication and division. -/
  | m
  /-- The Zicclsm extension: misaligned loads and stores. -/
  | zicclsm
  deriving DecidableEq

/-- The base family is part of every configuration. The other two follow the configuration bits.
`crates/binary-jolt-arith/src/configuration.rs::Configuration` -/
def Family.Enabled (configuration : Bytecode.Configuration) : Family → Prop
  | .base => True
  | .m => configuration.m = true
  | .zicclsm => configuration.zicclsm = true

/-- A multiplication or division belongs to M. Any other load or store belongs to Zicclsm,
which also sets the alignment policy. Every other instruction belongs to the base family. -/
def Family.ofInstr (instruction : Instr) : Family :=
  if instruction.inM then .m else if instruction.isAccess then .zicclsm else .base

section Identities

variable {shape : Shape} (inst : Instance shape) (sheets : Witness shape)

/-- These are the claims of `identitiesRelation` that every configuration checks.
They are the lane equations, one-hot digits, the entry PC, the outputs, protection and the
final halt.
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` -/
def BaseIdentities : Prop :=
  let widths := inst.admitted.widths
  let rows := publicRows inst
  let bits := traceBits sheets
  let straddles := inst.decodeStraddle sheets
  let routed := Constraints.Run.routedWitness widths bits straddles rows (routes inst)
  (∀ row cycle, Tables.laneResidual Encoding.theta routed row cycle = 0) ∧
    ChunksOneHot widths bits ∧ EntryPc widths bits rows ∧
    Constraints.Run.OutputsAgree widths bits straddles rows ∧
    Constraints.Run.ProtectionHolds widths bits straddles rows inst.base.protectedWords ∧
    Constraints.Run.FinalRowHalts shape.configuration widths rows inst.statement.panic

/-- The records of crossing accesses must agree with the native rows at their cycles.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_records` -/
def StraddleIdentities : Prop :=
  Constraints.Run.StraddleRecordsHold shape.configuration inst.admitted.widths (traceBits sheets)
    (inst.decodeStraddle sheets) (publicRows inst)

/-- Each family checks one part of `identitiesRelation`. M checks `IntegerIdentities`. -/
def FamilyIdentities : Family → Prop
  | .base => BaseIdentities inst sheets
  | .m => IntegerIdentities inst sheets
  | .zicclsm => StraddleIdentities inst sheets

/-- No row that the trace fetches is an `ADVICE` row. Without M records the parity check of
`IntegerIdentities` says exactly this.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage` -/
def NoAdviceRows : Prop :=
  let fetched := Constraints.Run.laneRow shape.configuration (sheets ⟨0, Nat.two_pow_pos _⟩)
    inst.admitted.widths (publicRows inst)
  ∀ cycle, (fetched cycle).variant ≠ some .ADVICE

/-- The extracted trace takes one machine step from this cycle to the next.
The step uses the RAM window of the configuration, which sets the alignment policy.
This is a Lean semantic obligation on the machine step `Rv64i.step` (`Machine.lean`). The Rust
verifier takes no machine step: `crates/binary-jolt-verifier/src/verifier.rs::verify_body` only
verifies the proof whose identities imply it. -/
def StepsAt (cycle : Fin (2 ^ shape.logT)) : Prop :=
  step inst.source (machineWindow inst) (extractedTrace inst sheets cycle.castSucc) =
    some (extractedTrace inst sheets cycle.succ)

/-- A cycle belongs to the family of the instruction it fetches. A cycle that fetches nothing
belongs to the base family. -/
def cycleFamily (cycle : Fin (2 ^ shape.logT)) : Family :=
  ((inst.source (extractedTrace inst sheets cycle.castSucc).pc).map Family.ofInstr).getD .base

/-- Sail states represent the extracted trace at every state up to the replayed halt.
This is a Lean semantic obligation on the representation relation `Rv64i.Represents`
(`Refinement/Relation.lean`). The Rust verifier constructs no Sail state. -/
def ReplayedBy (states : Fin (replay inst sheets + 1) → SailState) : Prop :=
  ∀ (index : Fin (replay inst sheets + 1)) (within : index.val < 2 ^ shape.logT + 1),
    Represents inst.source (ramImage inst.base) (machineWindow inst)
      (extractedTrace inst sheets ⟨index.val, within⟩) (states index)

/-- Each family turns a trace that steps at every cycle into its part of `HaltingSailRun`.
* The base family gives Sail states for the replayed run, the trace bound and the final PC.
* M bounds the active instructions of each M class by the header count and the BitZ slots.
* Zicclsm bounds the crossing accesses of each crossing family by the header slots.

These are Lean semantic obligations: Rust constructs no Sail replay and proves no bound on an
extracted run. The corresponding admission step,
`crates/binary-jolt-verifier/src/statement/registration.rs::check_header_records`, checks the
header's record declarations and budgets, which these bounds use. -/
def FamilyLifts : Family → Prop
  | .base => (∀ cycle, StepsAt inst sheets cycle) →
      replay inst sheets ≤ 2 ^ inst.header.logT ∧
      haltPc inst (replay inst sheets) = inst.finalPc ∧
      ∃ states, ReplayedBy inst sheets states ∧ AdmissibleRun inst (replay inst sheets) states
  | .m => (∀ cycle, StepsAt inst sheets cycle) → ∀ states, ReplayedBy inst sheets states →
      (∀ mClass, integerCount inst.source states mClass ≤
        inst.admitted.header.integerCount mClass) ∧
      ∀ plan ∈ inst.admitted.bitzPlan,
        ∑ mClass, integerCount inst.source states mClass ≤ 2 ^ plan.logSlots
  | .zicclsm => (∀ cycle, StepsAt inst sheets cycle) → ∀ states, ReplayedBy inst sheets states →
      ∀ family, straddleCount inst.source states family ≤ inst.admitted.header.familySlots family

end Identities

/-- The honest sheets of an admitted run with a matching header satisfy the family's claims.
The sheets may be any honest table of the run.
`crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness::prepare_with_ram` -/
def RunEncodes (family : Family) : Prop :=
  ∀ (shape : Shape) (inst : Instance shape) (steps : ℕ) (sheets : Witness shape),
    SailRelation inst steps → honestHeader inst steps = some inst.header →
      HonestTable inst steps sheets → FamilyIdentities inst sheets family

/-- Every family encodes the honest tables of a run. The base family also builds one:
`honestTable` of an admitted run with a matching header is an honest table.
`crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness::prepare_with_ram` -/
def FamilyEncodes : Family → Prop
  | .base => (∀ (shape : Shape) (inst : Instance shape) (steps : ℕ), SailRelation inst steps →
        honestHeader inst steps = some inst.header →
          HonestTable inst steps (honestTable inst steps)) ∧
      RunEncodes .base
  | .m => RunEncodes .m
  | .zicclsm => RunEncodes .zicclsm

/-- The family's claims make the extracted trace step at each of its cycles, and give its part
of the halting Sail run.
* The step clause also assumes the base and crossing claims. The extractor applies every
  decoded crossing-store increment to RAM at the cycle the record names. Only the crossing
  claims tie each record to an access at that cycle. Without them, two cancelling records
  could change RAM at any cycle.
* The lift clause assumes only the base claims and the family's claims. M and Zicclsm do not
  assume each other's claims there.

`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::LinkDraws::terms`,
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` -/
def FamilyExtracts (family : Family) : Prop :=
  ∀ (shape : Shape) (inst : Instance shape) (sheets : Witness shape),
    (BaseIdentities inst sheets → StraddleIdentities inst sheets →
      FamilyIdentities inst sheets family →
        ∀ cycle, cycleFamily inst sheets cycle = family → StepsAt inst sheets cycle) ∧
    (BaseIdentities inst sheets → FamilyIdentities inst sheets family →
      FamilyLifts inst sheets family)

/-- A disabled family has no records, adds no moves and leaves no claims to check.
The base family is never disabled. Without M the header selects no BitZ plan, which selects
the empty batches, and the M identities reduce to the absence of `ADVICE` rows. Without
Zicclsm no crossing family has slots, which removes the port batches.
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::place_native_prefix` -/
def FamilyDisabled : Family → Prop
  | .base => True
  | .m => ∀ (shape : Shape) (inst : Instance shape), shape.configuration.m = false →
      shape.bitzPlan = none ∧ shape.placement.integer = none ∧
      ∀ sheets : Witness shape, inst.decodeInteger sheets = [] ∧
        (IntegerIdentities inst sheets ↔ NoAdviceRows inst sheets)
  | .zicclsm => ∀ (shape : Shape) (inst : Instance shape), shape.configuration.zicclsm = false →
      occupiedStraddles shape = [] ∧ (∀ family, inst.header.familySlots family = 0) ∧
      (occupiedFamilies (PortGeometry.ofAdmitted inst.admitted)).isEmpty = true ∧
      ∀ sheets : Witness shape, inst.decodeStraddle sheets = []

/-- The honest records of the family fit the rectangles that admission placed.
For the base family the native columns use one sheet and fit sheet zero.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::RetainedChoices::choose`,
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::place_native_prefix` -/
def FamilyPlaced : Family → Prop
  | .base => ∀ (shape : Shape) (inst : Instance shape),
      shape.placement.nativeLogSheets shape.logKBytecode shape.logKRam.toNat = 0 ∧
        Layout.usedColumns inst.admitted.widths ≤ inst.witnessGeometry.nativeColumns
  | .m => ∀ (shape : Shape) (inst : Instance shape) (steps : ℕ), SailRelation inst steps →
      honestHeader inst steps = some inst.header → ∀ opcode,
        ((honestIntegerRecords inst steps).filter fun record => record.op = opcode).length =
          inst.witnessGeometry.integerLive opcode
  | .zicclsm => ∀ (shape : Shape) (inst : Instance shape) (steps : ℕ), SailRelation inst steps →
      honestHeader inst steps = some inst.header → ∀ family,
        ((honestStraddleRecords inst steps).filter fun record => record.family = family).length ≤
          inst.witnessGeometry.straddleCapacity family

/-- The batches after the commitment check the family's identities.
The published bound on the number of primes prices the prime draw.
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` -/
def BatchesSound (family : Family) : Prop :=
  ∀ (shape : Shape) (scope : shape.configuration.InScope = true),
    Integer.PublishedPrimeCountBound →
    (Choreo.oracleVerifier (remaining shape scope)).rbrSoundness
      {input | FamilyIdentities input.1 input.2.2 family} Set.univ
      (remainingError shape scope)

/-- The honest batches after the commitment succeed for every supported challenge when the
sheets satisfy every identity. This is a whole-protocol obligation: each shared batch checks
claims of all three families in one Sum-check.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream` -/
def BatchesComplete : Prop :=
  ∀ (shape : Shape) (scope : shape.configuration.InScope = true),
    Choreo.PerfectlyComplete (remaining shape scope)
      {input | Nonempty (HonestProverInput input.1.1 input.1.2.2) ∧
        identitiesRelation input.1.1 input.1.2.2} Set.univ

/-- The shared batches host the family's claims soundly. Every batch checks native claims.
The base family therefore also states completeness of the batches.
Soundness is stated per family over all batches. M's BitZ front outputs claims that the
shared batches check. The front therefore has no separate soundness statement. -/
def FamilyHosted : Family → Prop
  | .base => BatchesComplete ∧ BatchesSound .base
  | .m => BatchesSound .m
  | .zicclsm => BatchesSound .zicclsm

/-- Each ledger row belongs to one family. Rows of an M batch belong to M. Crossing draws of
a shared batch belong to Zicclsm. Every other row belongs to the base family. -/
def phaseFamily (phase : Phase) : Family :=
  if phase.id.batch ∈ integerBatches then .m
  else if phase.name ∈ crossingDrawNames then .zicclsm else .base

/-- The rows of the shape's ledger that belong to the family, in ledger order. -/
def familyRows (shape : Shape) (family : Family) : List Phase :=
  (ledger shape (ScheduleInputs.ofShape shape)).filter fun phase => phaseFamily phase = family

/-- Each family states the ledger rows it adds.
* The base family matches every charged challenge of the configured path to its ledger row.
  This is a whole-path obligation, because the order of the rows interleaves all families.
* The M rows are `integerPhases`. Without M there is no M row, every batch hosts the members
  of `hostedWithoutInteger`, and the whole ledger equals `phasesWithoutInteger`.
* The crossing rows are `crossingPhases`. Without Zicclsm there is no crossing row, every batch
  hosts the members of `hostedWithoutCrossing`, and the whole ledger equals
  `phasesWithoutCrossing`.

The member lists are compared directly, because a round takes the largest member degree and
an extra low-degree member leaves every row and price unchanged.

`crates/binary-jolt-verifier/src/grinding/coverage.rs::PhaseTable::for_checked` -/
def FamilyLedger : Family → Prop
  | .base => ∀ (shape : Shape) (scope : shape.configuration.InScope = true),
      ∃ phases, PhaseCorrespondence shape scope phases
  | .m => (∀ shape : Shape, familyRows shape .m = integerPhases shape) ∧
      ∀ (shape : Shape) (_ : Instance shape), shape.configuration.m = false →
        familyRows shape .m = [] ∧
          (ScheduleInputs.ofShape shape).hosted = hostedWithoutInteger shape ∧
          ledger shape (ScheduleInputs.ofShape shape) = phasesWithoutInteger shape
  | .zicclsm => (∀ shape : Shape, familyRows shape .zicclsm = crossingPhases shape) ∧
      ∀ (shape : Shape) (_ : Instance shape), shape.configuration.zicclsm = false →
        familyRows shape .zicclsm = [] ∧
          (ScheduleInputs.ofShape shape).hosted = hostedWithoutCrossing shape ∧
          ledger shape (ScheduleInputs.ofShape shape) = phasesWithoutCrossing shape

/-- These six obligations make one family's contribution to the headline statements.
`Proofs/Composition.lean` combines the obligations of all three families. -/
structure FamilyObligations (family : Family) : Prop where
  /-- The honest sheets of a run satisfy the family's identities. -/
  encode : FamilyEncodes family
  /-- The family's identities make the trace step at its cycles and give its part of the run. -/
  extract : FamilyExtracts family
  /-- A disabled family has no records, moves or claims. -/
  disabled : FamilyDisabled family
  /-- The honest records fit the admitted rectangles. -/
  placed : FamilyPlaced family
  /-- The shared batches check the family's identities. -/
  hosted : FamilyHosted family
  /-- The family's ledger rows are the expected ones. -/
  ledger : FamilyLedger family

end BinaryJoltQed.Piop.Composition.Configured
