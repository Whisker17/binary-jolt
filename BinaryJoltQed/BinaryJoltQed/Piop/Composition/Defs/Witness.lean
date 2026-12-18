import BinaryJoltQed.Piop.Integer.Defs.Configured
import BinaryJoltQed.Piop.Router.Slots.Defs.Machine
import BinaryJoltQed.Spec.Proofs.Machine
import BinaryJoltQed.Run.Sail.Trace

/-!
# The sheets that the prover commits

The prover places the records beside the native columns of the padded trace.
The extractor reads the same sheets to recover the number of steps before the first halt.

## Main definitions

* `honestCycle` gives the native row and the records for one cycle.
* `honestIntegerRecords` lists the M records in cycle order.
* `honestStraddleRecords` lists the records for crossing accesses in cycle order.
* `honestTable` places the rows and records in the sheets.
* `identitiesRelation` states the checks on the sheets before the first challenge.
* `replay` gives a step count for any sheets.

## Main results

`Proofs/Machine.lean` relates runs to sheets in both directions.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open Spec Rv64i Protocol Verifier.Transcript

/-- The witness consists of all the sheets that the prover commits in the first oracle message.
The prover sends the auxiliary partial sums later because they depend on the prime.
`crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness` -/
abbrev Witness := Instance.Sheets

variable {shape : Shape} (inst : Instance shape)

/-- These are the public tables at the chunk widths of the admitted placement.
The change of indices preserves the rows because admission checks both table sizes.
`crates/binary-jolt-verifier/src/statement/registration.rs::validate_registration_header` -/
def publicRows : Tables.PublicRows (Tables.logKRam inst.admitted.widths)
    (Tables.logKBytecode inst.admitted.widths) :=
  cast (congrArg₂ Tables.PublicRows (selectedDimensions inst).1.symm
    (selectedDimensions inst).2.symm) inst.base.pub

/-- This is the RAM window at the chunk widths of the admitted placement.
The number of RAM words stays the same when the machine uses these indices.
`crates/binary-jolt-verifier/src/statement/registration.rs::validate_registration_header` -/
def machineWindow : Window (2 ^ Tables.logKRam inst.admitted.widths) :=
  cast (congrArg (fun bits => Window (2 ^ bits)) (selectedDimensions inst).1.symm)
    (ramWindow shape.configuration inst.base)

-- CHECK: crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness::prepare_with_ram
/-- The sheets must encode every cycle of the padded run.
In `HonestProverInput`, `steps` identifies the run. The Sail relation already implies that the
machine reaches the selected halt.
The verifier checks the entire trace, including the cycles after the halt.
`crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness::prepare_with_ram` -/
structure HonestTable (steps : ℕ) (sheets : Witness shape) : Prop where
  /-- The machine must produce the native rows and both kinds of records from the initial state.
  The prover must place those exact bits in the sheets of the first oracle message.
  This equality connects the run to the commitment.
  `crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness::prepare_with_ram` -/
  encoding : ∃ table straddles integer,
    Constraints.Run.HonestEncoding shape.configuration Integer.encodeIntegerFields
      inst.admitted.widths (publicRows inst) inst.source (machineWindow inst)
      (Run.initialState (publicRows inst)) (2 ^ shape.logT) table straddles integer ∧
    sheets = inst.placeRecords table straddles integer

open Bytecode (BaseWords BytecodeRow SourceParts)
open Constraints.Run (MRecord activeMOp)

/-- These are the words and source fields of a cycle before the prover writes the M flags.
For a load, the next state gives the destination value even for a crossing access.
For a store with a crossing access, the native increment is zero. The prover records both
writes in the RAM ports.
`crates/binary-jolt-arith/src/cycle.rs::sheet_row_with_parts` -/
def cycleWords {memorySize : ℕ} (nonempty : 0 < memorySize) (window : Window memorySize)
    (state successor : State memorySize) (instruction : Instr) (row : BytecodeRow) :
    Option (BaseWords × SourceParts) := do
  match instruction with
  | .load operation destination address immediate =>
    let (index, offset) ← window.locate (state.read address + sext immediate) operation.width
    let base := accessBase state row (successor.read destination) index
    return (base, accessParts (base.rdPreValue ^^^ base.rdWriteValue) index.val offset)
  | .store operation source address immediate =>
    let (index, offset) ← window.locate (state.read address + sext immediate) operation.width
    let increment := if offset + operation.width ≤ 8 then
        state.ram index ^^^ successor.ram index else 0
    return (accessBase state row (state.read source) index, accessParts increment index.val offset)
  | _ =>
    let base := honestBase state successor row nonempty
    match shiftRoute instruction with
    | some (kind, amountRegister, _, destination, immediate) =>
      let amount := kind.amount (state.read amountRegister ^^^ immediate)
      return (base, shiftParts base (shiftPosition destination amount))
    | none => return (base, honestParts window.lowestAddress instruction state row base)

/-- A crossing access has one record for both RAM ports.
The record contains both words before the step, with the lower address first.
Only a store includes the previous value of the destination slot as its source word.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_records` -/
def straddleAt {memorySize : ℕ} (configuration : Bytecode.Configuration) (cycle : ℕ)
    (state : State memorySize) (row : BytecodeRow) (base : BaseWords) (parts : SourceParts) :
    Option {record : StraddleRecord // record.cycle = cycle} := do
  let kind ← row.accessKind configuration
  let offset := parts.pos.toNat % 8
  let index := parts.ramIndex.toNat
  if crossing : Bytecode.straddles kind.width offset = true then
    if inside : index + 1 < memorySize then
      let low := state.ram ⟨index, Nat.lt_of_succ_lt inside⟩
      let high := state.ram ⟨index + 1, inside⟩
      let source := if kind.isStore then base.rdPreValue else 0
      return ⟨⟨cycle, kind, offset, crossing, index, low, high, source⟩, rfl⟩
    else none
  else none

/-- A cycle has one native row and optional records that specify its cycle number.
`crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness` -/
structure CycleWitness (cycle : ℕ) where
  /-- The native row contains the 256 bits of this cycle before the prover places the records.
  `crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness` -/
  native : Fin 256 → Bool
  /-- An M instruction produces one M record unless its destination is `x0`.
  `crates/binary-jolt-prover/src/integer.rs::IntegerRecords::new` -/
  integer : Option {record : MRecord // record.cycle = cycle}
  /-- A crossing access produces one record for the pair of RAM ports.
  `crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_records` -/
  straddle : Option {record : StraddleRecord // record.cycle = cycle}

/-- An active M instruction produces an M record from the operands and result of this cycle.
The prover uses the same record for the advice word and for the position and flags in the
native row.
`crates/binary-jolt-arith/src/integer/rv64m.rs::Record::write_trace_fields` -/
def integerAt (cycle : ℕ) (instruction : Instr) (base : BaseWords) :
    Option {record : MRecord // record.cycle = cycle} :=
  (activeMOp instruction).map fun opcode =>
    let fields := Integer.encodeIntegerFields opcode base.rs1Value base.rs2Value
    ⟨⟨cycle, opcode, base.rs1Value, base.rs2Value, base.rdWriteValue, fields⟩, rfl⟩

/-- The prover computes the row and records for one cycle of the padded run.
After `steps` steps, the prover repeats the halt state with a distinct cycle number for each
row.
If execution fails, the result is `none`.
The Rust adapter pads the trace with the stall cycle at the final PC.
`crates/binary-jolt-arith/src/cycle.rs::CycleFacts::stall` -/
def honestCycle (steps cycle : ℕ) : Option (CycleWitness cycle) := do
  let window := machineWindow inst
  let rows := publicRows inst
  let state ← run inst.source window (min cycle steps) (Run.initialState rows)
  let instruction ← inst.source state.pc
  let successor ← step inst.source window state
  let row ← Configured.lower shape.configuration window.lowestAddress state.pc instruction
  let (base, parts) ← cycleWords (Nat.two_pow_pos _) window state successor instruction row
  let integer := integerAt cycle instruction base
  let native := match integer with
    | some record => record.val.fields.writeTo parts
    | none => parts
  let index := (state.pc - rows.pcBase).toNat / 4
  return {
    native := Run.committedRow inst.admitted.widths index native
    integer := integer
    straddle := straddleAt shape.configuration cycle state row base native }

/-- The prover collects M records in order of increasing cycle number.
When `Instance.recordBit` selects the records for one opcode, their order stays the same.
`crates/binary-jolt-prover/src/integer.rs::IntegerRecords::new` -/
def honestIntegerRecords (steps : ℕ) : List MRecord :=
  (List.range (2 ^ shape.logT)).filterMap fun cycle =>
    ((honestCycle inst steps cycle).bind CycleWitness.integer).map Subtype.val

/-- The prover collects the records for crossing accesses in order of increasing cycle number.
Each record contains the pair of words for one cycle.
`Instance.recordBit` assigns consecutive slots within each crossing family.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_records` -/
def honestStraddleRecords (steps : ℕ) : List StraddleRecord :=
  (List.range (2 ^ shape.logT)).filterMap fun cycle =>
    ((honestCycle inst steps cycle).bind CycleWitness.straddle).map Subtype.val

/-- The prover places the native columns and both lists of records in the rectangles that
admission specifies.
In this model, a missing row contributes zero bits and no records.
`crates/binary-jolt-prover/src/family.rs::FamilyWitness::write_committed_rows` -/
def honestTable (steps : ℕ) : Witness shape :=
  let table := fun cycle : Fin (2 ^ shape.logT) =>
    ((honestCycle inst steps cycle.val).map CycleWitness.native).getD (fun _ => false)
  inst.placeRecords table (honestStraddleRecords inst steps) (honestIntegerRecords inst steps)

/-- The router reads the increment for a load with a crossing access only if the header allocates
slots for such loads.
Store records affect RAM history in either case.
`crates/binary-jolt-verifier/src/public/routes.rs::RouteTensors::lane` -/
def routes :=
  Router.Slots.canonicalRoutes shape.configuration inst.admitted.widths
    inst.base.lowestAddress.toBitVec (decide (0 < inst.header.familySlots .load))

/-- Sheet zero contains the native columns of the trace.
Each bit becomes zero or one in the binary field for the verifier's polynomial checks.
`crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness` -/
def traceBits (sheets : Witness shape) : Fin (2 ^ shape.logT) → Fin 256 → F128 :=
  fun cycle column => Tables.ofBool (sheets ⟨0, Nat.two_pow_pos _⟩ cycle column)

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage
-- checks a parity in the binary field. Membership binds each live rank to its opcode.
/-- Each M record must pass the checks for its opcode on the operands of its cycle.
An odd number of M records must refer to each `ADVICE` cycle. The count must be even for every
other cycle.
The verifier checks parity in the binary field. Duplicate records in pairs preserve parity.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage` -/
def IntegerIdentities (sheets : Witness shape) : Prop :=
  let table := sheets ⟨0, Nat.two_pow_pos _⟩
  let records := inst.decodeInteger sheets
  let fetched := Constraints.Run.laneRow shape.configuration table inst.admitted.widths
    (publicRows inst)
  (∀ record ∈ records, ∃ within : record.cycle < 2 ^ shape.logT,
    let row := fetched ⟨record.cycle, within⟩
    row.variant = some .ADVICE ∧ row.imm.toNat = (Integer.Records.MOpcode.index record.op).val ∧
    Integer.recordChecks (record.committed.virtualize table inst.admitted.widths
      (publicRows inst) within)) ∧
  ∀ cycle, (Constraints.Run.mRecordsAt records cycle.val).length % 2 =
    (decide ((fetched cycle).variant = some .ADVICE)).toNat

-- CHECK: crates/binary-jolt-verifier/src/verifier.rs::verify_body
-- checks the lane, record, memory and final-row identities on the original commitment.
/-- These are the conditions on the committed sheets that suffice for replay under mask 3.

* Each lane equation must hold.
* Each index digit must have exactly one set bit for the mirror checks on Boolean cells.
* The M records must pass the opcode and parity checks.
* The ports must agree with both prior RAM words and the cycle of each crossing access.
* The trace must start at the entry PC and satisfy the output and protection checks.
* The program row at the final PC must contain the halt that the public panic flag selects.

`crates/binary-jolt-verifier/src/verifier.rs::verify_body` -/
def identitiesRelation (sheets : Witness shape) : Prop :=
  let widths := inst.admitted.widths
  let rows := publicRows inst
  let bits := traceBits sheets
  let straddles := inst.decodeStraddle sheets
  let routed := Constraints.Run.routedWitness widths bits straddles rows (routes inst)
  (∀ row cycle, Tables.laneResidual Encoding.theta routed row cycle = 0) ∧
    ChunksOneHot widths bits ∧ IntegerIdentities inst sheets ∧
    Constraints.Run.StraddleRecordsHold shape.configuration widths bits straddles rows ∧
    EntryPc widths bits rows ∧ Constraints.Run.OutputsAgree widths bits straddles rows ∧
    Constraints.Run.ProtectionHolds widths bits straddles rows inst.base.protectedWords ∧
    Constraints.Run.FinalRowHalts shape.configuration widths rows inst.statement.panic

/-- The extractor reconstructs the trace from the native columns and the store increments in the
records for crossing accesses.
It uses the public tables of the admitted instance. -/
def extractedTrace (sheets : Witness shape) :=
  Constraints.Run.extract shape.configuration inst.admitted.widths (traceBits sheets)
    (inst.decodeStraddle sheets) (publicRows inst)

open Classical in
/-- The extractor returns the number of steps before the first halt.
The search includes the state after the last cycle.
If no state is a halt, the result is the trace bound. This convention defines replay even for
invalid sheets. -/
def replay (sheets : Witness shape) : ℕ :=
  if found : ∃ index : ℕ, ∃ within : index < 2 ^ shape.logT + 1,
      Halted inst.source (extractedTrace inst sheets ⟨index, within⟩) then
    Nat.find found
  else 2 ^ shape.logT

end BinaryJoltQed.Piop.Composition
