import BinaryJoltQed.Spec.Defs.Instance
import BinaryJoltQed.Hart.Run

/-!
# A run of the public program in Sail

The extractor returns the number of steps before the halt.
The initial state and Sail's deterministic `try_step` determine the state sequence.
The model uses the RISC-V implementation in `LeanRV64D`.

## Main definitions

* `initialMemory` and `sailInit` specify the initial state.
* `AdmissibleRun` specifies the checks on the initial state, each step and the final state.
* `FitsCapacity` compares instruction counts with the capacities in the header and the BitZ plan.
* `SailRelation` requires an admissible run within the trace and record limits.
* `haltPc` gives the PC after the specified number of steps.
* `HaltingSailRun` also requires that PC to equal the final PC in the header.

## Main results

`Spec/Proofs/Relation.lean` gives equivalent conditions for each run predicate.
`Spec/Proofs/InitialState.lean` proves that Sail memory agrees with `ramImage` at every address.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

noncomputable section

namespace BinaryJoltQed.Spec

open Bytecode Verifier Rv64i Run

/-!
### The initial state
-/

/-- Sail starts with exactly the bytes of the initial RAM image.
Address `lowestAddress + 8 * word + byte` holds byte `byte` of word `word`, least significant
byte first.
No address outside the RAM window has a byte. -/
def initialMemory {configuration : Configuration} (admitted : BaseAdmitted configuration) :
    Std.ExtHashMap ℕ (BitVec 8) :=
  Std.ExtHashMap.ofList <|
    (List.finRange (2 ^ admitted.logKRam)).flatMap fun word =>
      (List.range 8).map fun byte =>
        (ramByteAddress admitted word.val byte, wordByte (admitted.initialRam word) byte)

/-- This device has the panic flag clear and a zero layout.
`System.systemProject` discards the device before Sail executes. The layout cannot affect the run.
`common/src/jolt_device.rs::JoltDevice` -/
def initialDevice : JoltDevice :=
  ⟨false, ⟨0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩⟩

-- CHECK: crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::entry_pc starts
-- execution at the entry PC bound by the program digest.
/-- Sail starts at the program's entry PC with all general-purpose integer registers at zero.
The initial RAM contains the program image and public inputs.
`WholeRun.sailRegs` sets the platform memory regions and the instruction set register `misa`.
The host interface (HTIF) is disabled.
`crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::entry_pc` -/
def sailInit {shape : Shape} (inst : Instance shape) : SailState :=
  let entry : Word := inst.statement.program.entryPc.toBitVec
  let joltState := init_state entry #[] initialDevice ⟨#[], 0⟩
  let registers := Step.setReg (WholeRun.sailRegs joltState entry 0 false)
    Register.htif_tohost_base none
  { registers with mem := initialMemory inst.base }

/-!
### The PC, registers and RAM accesses
-/

/-- This is the program counter (PC) in a Sail state. A missing PC gives `none`. -/
def sailPc (state : SailState) : Option Word := state.regs.get? Register.PC

/-- This is the value of a general-purpose integer register.
Register `x0` always reads as zero. The model also returns zero if Sail fails to read a
register. -/
def sailRegister (state : SailState) (register : Reg) : Word :=
  if register = 0 then 0
  else
    match rX_bits (.Regidx register) state with
    | .ok value _ => value
    | .error _ _ => 0

/-- The source program specifies the instruction at the current PC.
The result is `none` if the PC is absent or the program has no instruction there. -/
def fetchedInstruction (source : Program) (state : SailState) : Option Instr :=
  (sailPc state).bind source

/-- A RAM access describes one load or store.
Its address and width determine which words the instruction reads or writes.
`crates/binary-jolt-tracer/src/source_trace/memory.rs::RamAccessBounds` -/
structure Access where
  /-- This flag is true for a store and false for a load. -/
  store : Bool
  /-- The address identifies the first byte of the access. -/
  address : Word
  /-- The width is the number of bytes in the access. -/
  width : ℕ

/-- This is the RAM access for the instruction in the current state.
For a load or store, add the sign-extended immediate to the base register.
Other instructions have no RAM access. -/
def accessOf (state : SailState) : Instr → Option Access
  | .load op _ base offset => some ⟨false, sailRegister state base + sext offset, op.width⟩
  | .store op _ base offset => some ⟨true, sailRegister state base + sext offset, op.width⟩
  | _ => none

/-- The M class is the index of the opcode in Rust's `MOpcode` order.
Only multiplication, division and remainder instructions with a destination other than `x0`
require an M record.
`Configured.lower` rejects every M instruction when the configuration lacks M. With M, it converts
an M instruction with destination `x0` to a no-op.
`crates/binary-jolt-arith/src/bytecode/lower.rs::Bytecode::family_row` -/
def Instr.mClass : Instr → Option (Fin mClassCount)
  | .mulDiv op destination _ _ =>
    if destination = 0 then none
    else if h : op.code.toNat < mClassCount then some ⟨_, h⟩ else none
  | .mulDivW op destination _ _ =>
    if destination = 0 then none
    else if h : op.code.toNat < mClassCount then some ⟨_, h⟩ else none
  | _ => none

/-- A crossing access belongs to the load family or the store family.
The access crosses a word boundary when its byte offset plus its width exceeds eight.
The RAM window starts on a word boundary. The offset therefore equals the address modulo
eight.
Loads to `x0` also count, including the `LOAD*_X0` variants in `LOAD_KINDS`.
`crates/binary-jolt-arith/src/straddle.rs::Family`
`crates/binary-jolt-arith/src/straddle.rs::LOAD_KINDS` -/
def straddleFamilyOf (source : Program) (state : SailState) : Option StraddleFamily := do
  let instruction ← fetchedInstruction source state
  let access ← accessOf state instruction
  if 8 < access.address.toNat % 8 + access.width then
    some (if access.store then .store else .load)
  else none

/-!
### The conditions on each step
-/

/-- Sail decides whether to increment the retired instruction counter for this step.
The decision depends on the current privilege level.
`third-party/sail-riscv-lean/LeanRV64D/Step.lean::try_step` -/
def prepareRetirement : SailM Unit := do
  let privilege ← LeanRV64D.readReg Register.cur_privilege
  LeanRV64D.writeReg Register.minstret_increment (← should_inc_minstret privilege)

/-- The active hart must retire the instruction without a trap and reach the next state.
After Sail sets the counter increment flag, `run_hart_active` must report `Retire_Success`.
The Boolean from `try_step` alone cannot establish success. Sail also returns `false` after a
trap or an illegal instruction.
`third-party/sail-riscv-lean/LeanRV64D/Step.lean::try_step` -/
def Retires (state next : SailState) : Prop :=
  state.regs.get? Register.hart_state =
      some (HartState.HART_ACTIVE () : RegisterType Register.hart_state) ∧
    (∃ (prepared : SailState) (instructionBits : BitVec 32) (retired : SailState),
      prepareRetirement state = .ok () prepared ∧
      run_hart_active 0 prepared =
        .ok (.Step_Execute (.Retire_Success (), instructionBits)) retired) ∧
    try_step 0 false state = .ok false next

/-- The PC must be a multiple of four and point to a listed instruction that the configuration
supports.
The verifier checks ordinary steps against the program table. These steps exclude `ECALL` and
both halt instructions.
`crates/binary-jolt-arith/src/bytecode/lower.rs::Bytecode::source_row` -/
def FetchesListed {shape : Shape} (inst : Instance shape) (state : SailState) : Prop :=
  ∃ pc instruction, sailPc state = some pc ∧ pc.toNat % 4 = 0 ∧
    inst.source pc = some instruction ∧ instruction ≠ .ecall ∧ instruction.isHalt = false ∧
    (instruction.inM = true → shape.configuration.m = true)

/-- The RAM window contains `2^logKRam` words from the lowest RAM address.
Without Zicclsm, the address must be a multiple of the access width.
With Zicclsm, an access can start at any byte and cross into the next word if both words lie in
the window.
`crates/binary-jolt-tracer/src/source_trace/memory.rs::SourceProgram::memory_access_with_second_word` -/
def ramWindow (configuration : Configuration) (admitted : BaseAdmitted configuration) :
    Window (2 ^ admitted.logKRam) :=
  { admitted.window with zicclsm := configuration.zicclsm }

/-- Each load or store must fit in the RAM window and satisfy its alignment rule.
The verifier can check a crossing access only if both words lie in the window.
`crates/binary-jolt-tracer/src/source_trace/memory.rs::SourceProgram::memory_access_with_second_word` -/
def WithinWindow {shape : Shape} (inst : Instance shape) (state : SailState) : Prop :=
  ∀ instruction access, fetchedInstruction inst.source state = some instruction →
    accessOf state instruction = some access →
    ((ramWindow shape.configuration inst.base).locate access.address access.width).isSome

/-- A step must preserve every byte of each protected word.
The protected intervals specify word indices from the lowest RAM address.
They cover code, the stack canary, public inputs and advice regions.
The verifier permits a store of the existing value.
For a crossing access, the rule applies separately to each word that the store writes.
`common/src/protected_words.rs::ProtectedWords::new` -/
def KeepsProtected {configuration : Configuration} (admitted : BaseAdmitted configuration)
    (state next : SailState) : Prop :=
  ∀ interval ∈ admitted.protectedWords, ∀ word, interval.1 ≤ word → word < interval.2 →
    ∀ byte < 8,
      next.mem.get? (ramByteAddress admitted word byte) =
        state.mem.get? (ramByteAddress admitted word byte)

/-- The final PC must be a multiple of four and point to the halt that the public panic flag
selects.
The verifier expects `EBREAK` for a panic and `jolt.success` otherwise.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt` -/
def HaltsAs {shape : Shape} (inst : Instance shape) (state : SailState) : Prop :=
  ∃ pc, sailPc state = some pc ∧ pc.toNat % 4 = 0 ∧
    inst.source pc = some (haltInstr inst.statement.panic)

/-- Every word under the I/O mask must contain its public value.
The verifier checks the input and output words with zero padding.
The mask extends through the entire output capacity. All other words under the mask must
contain zero.
`crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::pack_io` -/
def OutputsAre {configuration : Configuration} (admitted : BaseAdmitted configuration)
    (state : SailState) : Prop :=
  ∀ word : Fin (2 ^ admitted.logKRam), admitted.ioMask word = true → ∀ byte < 8,
    state.mem.get? (ramByteAddress admitted word.val byte) =
      some (wordByte (admitted.valIo word) byte)

/-!
### Counts and bounds for a run
-/

/-- This count includes each step that executes an instruction of the specified M class with
destination other than `x0`.
The count uses the state before each step and excludes the final state.
`crates/binary-jolt-prover/src/integer.rs::IntegerRecords::new` -/
def integerCount {n : ℕ} (source : Program) (states : Fin (n + 1) → SailState)
    (mClass : Fin mClassCount) : ℕ :=
  let classAt := fun step : Fin n =>
    (fetchedInstruction source (states step.castSucc)).bind Instr.mClass
  (Finset.univ.filter fun step => classAt step = some mClass).card

/-- This count includes each step with a crossing access in the specified crossing family.
The address comes from the state before each step.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_counts` -/
def straddleCount {n : ℕ} (source : Program) (states : Fin (n + 1) → SailState)
    (family : StraddleFamily) : ℕ :=
  let familyAt := fun step : Fin n => straddleFamilyOf source (states step.castSucc)
  (Finset.univ.filter fun step => familyAt step = some family).card

/-- The run must fit the record tables that the verifier accepts for this header and BitZ plan.
Admission checks the record entries against the registration and selects the plan from the M
capacities. The M records must fit the live counts, and the straddle accesses the capacities.
The verifier checks coverage by parity. Duplicate records can cancel in pairs.
An extracted run can therefore require fewer records than the header declares, but never more.
`crates/binary-jolt-verifier/src/bitz/bridge/records.rs::RecordRelation` -/
structure FitsCapacity {n : ℕ} {configuration : Configuration} {logT : ℕ}
    (header : Header configuration logT) (bitzPlan : Option BitzPlan) (source : Program)
    (states : Fin (n + 1) → SailState) : Prop where
  /-- Each M class must have enough live records for all its active instructions.
  Parity coverage requires an odd number of records per active instruction and permits
  duplicate pairs.
  `crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage` -/
  integer : ∀ mClass, integerCount source states mClass ≤ header.integerCount mClass
  /-- All M classes share the capacity of the selected BitZ plan.
  When a plan is present, the combined count must fit its `2^logSlots` slots.
  `crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::from_shared` -/
  slots : ∀ plan ∈ bitzPlan, ∑ mClass, integerCount source states mClass ≤ 2 ^ plan.logSlots
  /-- Each crossing family must have at least one slot per crossing access.
  The verifier checks loads and stores separately. Either table can have unused slots.
  `crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_records` -/
  straddle : ∀ family, straddleCount source states family ≤ header.familySlots family

-- CHECK: crates/binary-jolt-verifier/src/verifier.rs::verify_body
/-- Sail must execute the public program from its initial state to the selected halt.
A run of `n` steps has `n + 1` states. Step `i` starts in state `i` and ends in state `i + 1`.
The verifier requires the public outputs in the last state.
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` -/
structure AdmissibleRun {shape : Shape} (inst : Instance shape) (n : ℕ)
    (states : Fin (n + 1) → SailState) : Prop where
  /-- The first state must equal `sailInit inst` to fix the start of replay.
  The outer public program digest binds the entry PC through the metadata words.
  All general-purpose integer registers start at zero. Sail sets the PC and platform registers
  separately.
  RAM contains exactly the program image and public inputs.
  `crates/binary-jolt-verifier/src/program.rs::PublicProgram::new`
  `crates/binary-jolt-verifier/src/key.rs::ProgramMetadata::words` -/
  initial : states 0 = sailInit inst
  /-- Before each step the aligned PC must name a permitted instruction in the listing.
  Excluding `ECALL` and both halts makes the terminal marker the first halt. -/
  fetches : ∀ step : Fin n, FetchesListed inst (states step.castSucc)
  /-- Sail must retire each instruction successfully. The verifier requires normal execution.
  The retirement result distinguishes success from traps and illegal instructions when
  `try_step` returns `false`. -/
  retires : ∀ step : Fin n, Retires (states step.castSucc) (states step.succ)
  /-- All accesses must satisfy the configuration's alignment rule and fit in the RAM window.
  The verifier checks only that window, including both words of each crossing access. -/
  withinWindow : ∀ step : Fin n, WithinWindow inst (states step.castSucc)
  /-- Each step must preserve protected words.
  Later fetches require intact code. The final I/O check requires unchanged public inputs. -/
  keepsProtected : ∀ step : Fin n,
    KeepsProtected inst.base (states step.castSucc) (states step.succ)
  /-- The aligned final PC must point to the selected halt in the source listing.
  The verifier checks that success or `EBREAK` agrees with the public panic flag.
  `crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt` -/
  halts : HaltsAs inst (states (Fin.last n))
  /-- Final RAM must agree with the public inputs and outputs.
  The verifier checks every byte under the I/O mask, including zero padding.
  `crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::pack_io` -/
  outputs : OutputsAre inst.base (states (Fin.last n))

-- CHECK: crates/binary-jolt-verifier/src/proof.rs::read_trace_exponent
/-- A Sail run must fit in the trace and in the record tables.
Completeness uses this condition before the prover computes the final PC for the honest
header.
`crates/binary-jolt-verifier/src/proof.rs::read_trace_exponent` -/
structure SailRelation {shape : Shape} (inst : Instance shape) (n : ℕ) : Prop where
  /-- The run must end within the trace. The verifier reads `log_T` before the first challenge.
  The only step limit is `2^logT`. The halt can occur exactly at that limit.
  `crates/binary-jolt-verifier/src/proof.rs::read_trace_exponent` -/
  withinTrace : n ≤ 2 ^ inst.header.logT
  /-- One state sequence must satisfy both the execution checks and the capacity bounds.
  This ensures that the verifier's bounds apply to the instructions of the same run. -/
  run : ∃ states : Fin (n + 1) → SailState,
    AdmissibleRun inst n states ∧
      FitsCapacity inst.admitted.header inst.admitted.bitzPlan inst.source states

/-- This is the Sail state after `steps` calls to `try_step` from `sailInit inst`.
The result is `none` if Sail reports an error. -/
def runState {shape : Shape} (inst : Instance shape) (steps : ℕ) : Option SailState :=
  match WholeRun.sailRun steps (sailInit inst) with
  | .ok () state => some state
  | .error _ _ => none

/-- This is the PC after `n` Sail steps from the initial state.
Under `SailRelation` it is the PC of the selected halt.
The function returns zero on failure or if the PC is absent. -/
def haltPc {shape : Shape} (inst : Instance shape) (n : ℕ) : UInt64 :=
  UInt64.ofBitVec (((runState inst n).bind sailPc).getD 0)

-- CHECK: crates/binary-jolt-verifier/src/verifier/entry.rs::verify
/-- The soundness relation ties the extracted run to the execution header.
The extractor returns a step count `n` for a Sail run within the trace and record limits.
The run must end at the final PC in the header.
`crates/binary-jolt-verifier/src/verifier/entry.rs::verify` -/
structure HaltingSailRun {shape : Shape} (inst : Instance shape) (n : ℕ) : Prop
    extends SailRelation inst n where
  /-- The verifier checks the final PC in the proof header.
  The extracted run must reach that halt after exactly `n` steps to justify the reported PC.
  `crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::check_finish` -/
  haltsAtFinalPc : haltPc inst n = inst.finalPc

end BinaryJoltQed.Spec
