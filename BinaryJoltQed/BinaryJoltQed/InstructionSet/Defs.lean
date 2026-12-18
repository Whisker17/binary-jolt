import BinaryJoltQed.Refinement.Fetch
import BinaryJoltQed.Spec.Defs.Relation

/-!
# Instruction sets

An extension supplies an `InstructionSet`. The program layer is written once over this interface:
programs, the machine step, the code image, and the relation to Sail. `InstructionSet.union` forms
the disjoint union of a family of sets.

`Machine.lean` and `Refinement/Relation.lean` have the same definitions for the closed type
`Rv64i.Instr`.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions
open BinaryJoltQed.Rv64i BinaryJoltQed.Spec
open BinaryJoltQed.Bytecode (Configuration BytecodeRow)

noncomputable section

namespace BinaryJoltQed.Full

variable {K : ℕ}

/-- How a run treats an instruction. An ordinary instruction retires. A run never retires an `ECALL`
or a halt. -/
inductive Role
  | ordinary
  | ecall
  | halt

/-- What one instruction set supplies. The program layer reads instructions only through these
fields. -/
structure InstructionSet where
  Instr : Type
  /-- The word encodes the instruction. This relation does not read the configuration. -/
  Decodes : BitVec 32 → Instr → Prop
  /-- The configuration has the extension of the instruction. -/
  Enabled : Configuration → Instr → Prop
  /-- Source admission accepts the operands. Only the base set rejects any: odd branch and `JAL`
  offsets. -/
  OperandsOk : Instr → Prop
  role : Instr → Role
  /-- The data accesses of the instruction lie in the window, read from the Sail state.
  `Machine/Run/Defs.lean::AccessInWindow` is this condition for `Rv64i.Instr`. -/
  AccessesInWindow : {K : ℕ} → Window K → SailState → Instr → Prop
  /-- One machine instruction, without the successor check. -/
  exec : {K : ℕ} → Window K → Instr → State K → Option (State K)
  /-- The bytecode row at a lowest address and a PC, or `none` on a disabled instruction. -/
  lower : Configuration → Word → Word → Instr → Option BytecodeRow
  /-- The opcode byte of the program digest, given the lowered variant. An ordinary instruction
  takes the byte of the lowered variant: `ADD x0` hashes as `NOOP`. A family instruction keeps
  its source opcode when its destination is `x0`. -/
  digestOpcode : Instr → Bytecode.Variant → UInt8
  /-- The execute clause of an instruction that Sail does not decode, and `none` for an instruction
  that Sail's own `try_step` runs. -/
  sail : Instr → Option (SailM ExecutionResult)

/-- The disjoint union of a family of instruction sets. -/
abbrev InstructionSet.union {Id : Type} (sets : Id → InstructionSet) : InstructionSet where
  Instr := Σ id, (sets id).Instr
  Decodes bits i := (sets i.1).Decodes bits i.2
  Enabled cfg i := (sets i.1).Enabled cfg i.2
  OperandsOk i := (sets i.1).OperandsOk i.2
  AccessesInWindow w s i := (sets i.1).AccessesInWindow w s i.2
  role i := (sets i.1).role i.2
  exec w i := (sets i.1).exec w i.2
  lower cfg lowestAddress pc i := (sets i.1).lower cfg lowestAddress pc i.2
  digestOpcode i := (sets i.1).digestOpcode i.2
  sail i := (sets i.1).sail i.2

/-- An image: the byte at each address that has one. -/
abbrev Bytes := ℕ → Option (BitVec 8)

namespace InstructionSet

variable (I : InstructionSet)

/-- A program lists at most one instruction at each address. -/
abbrev Program := Word → Option I.Instr

variable {I}

/-- Admission, as a condition separate from decoding. -/
def Program.Admits (cfg : Configuration) (prog : I.Program) : Prop :=
  ∀ pc i, prog pc = some i → I.Enabled cfg i

/-- One machine step. It requires that the PC and its successor are aligned and listed, as
`Machine.lean::step` does. -/
def step (prog : I.Program) (w : Window K) (σ : State K) : Option (State K) :=
  if σ.pc.toNat % 4 = 0 then do
    let i ← prog σ.pc
    let σ' ← I.exec w i σ
    if σ'.pc.toNat % 4 = 0 ∧ (prog σ'.pc).isSome then some σ' else none
  else none

/-- The image holds an uncompressed word at `pc` that encodes the instruction, inside RAM.
`Refinement/Relation.lean::CodeAt` is the same condition for `Rv64i.Instr`. -/
def CodeAt (image : Bytes) (pc : Word) (i : I.Instr) : Prop :=
  ∃ b0 b1 b2 b3 : BitVec 8,
    image pc.toNat = some b0 ∧ image (pc.toNat + 1) = some b1 ∧
    image (pc.toNat + 2) = some b2 ∧ image (pc.toNat + 3) = some b3 ∧
    (b1 ++ b0 : BitVec 16).extractLsb 1 0 = 0b11#2 ∧
    I.Decodes (b3 ++ b2 ++ (b1 ++ b0)) i ∧
    JoltISA.RAM_START_ADDRESS ≤ pc.toNat ∧ pc.toNat + 4 ≤ 2 ^ 64

/-- Sail memory still holds the image bytes at every listed PC. -/
def CodeIntact (prog : I.Program) (image : Bytes) (s : SailState) : Prop :=
  ∀ pc i, prog pc = some i → ∀ b < 4, ∀ v,
    image (pc.toNat + b) = some v → s.mem.get? (pc.toNat + b) = some v

/-- The machine state, the program and its code image agree with a Sail state. The conditions on the
state do not mention instructions. -/
structure Represents (prog : I.Program) (image : Bytes) (w : Window K) (σ : State K)
    (s : SailState) : Prop where
  state : StateAgrees w σ s
  code : ∀ pc i, prog pc = some i → CodeAt image pc i
  intact : CodeIntact prog image s

/-- The writes before the execute clause: `try_step` sets the retirement flag, and
`run_hart_active` sets the next PC. -/
def prepare : SailM Unit := do
  Spec.prepareRetirement
  writeReg Register.nextPC (BitVec.addInt (← readReg Register.PC) 4)

/-- The hart retires a word on one of two paths. The path `none` is Sail's own step. On the path
`some execute`, the hart prepares, executes the clause, and finishes the step as Sail does.
`stepFinish` copies the next PC into the PC and increments `minstret` if the retirement flag is set.
`StateAgrees` excludes interrupts, landing-pad checks and waiting through `Step.StepInvariant`.
The periodic increments of `mcycle` and `mtime` happen in Sail's outer loop, outside `try_step`. -/
def RetiresBy (bits : BitVec 32) (state next : SailState) :
    Option (SailM ExecutionResult) → Prop
  | none => Spec.Retires state next
  | some execute =>
    state.regs.get? Register.hart_state =
        some (HartState.HART_ACTIVE () : RegisterType Register.hart_state) ∧
      ∃ prepared done, prepare state = .ok () prepared ∧
        execute prepared = .ok (.Retire_Success ()) done ∧
        Step.stepFinish (.Step_Execute (.Retire_Success (), bits)) done = .ok false next

/-- The hart retires the instruction that it fetches. A word that no instruction of the set decodes
takes Sail's own path. -/
def Retires (I : InstructionSet) (state next : SailState) : Prop :=
  ∃ pc bits, FetchesWord state pc bits ∧
    ((∃ i, I.Decodes bits i ∧ RetiresBy bits state next (I.sail i)) ∨
      (∀ i, ¬ I.Decodes bits i) ∧ RetiresBy bits state next none)

/-- A program of one member, as a program of the union. -/
def Program.lift {Id : Type} {sets : Id → InstructionSet} (id : Id) (prog : (sets id).Program) :
    (InstructionSet.union sets).Program := fun pc => (prog pc).map (Sigma.mk id)

/-- Every byte of every listed instruction lies in a protected word of the window. -/
def CodeProtected (prog : I.Program) (w : Window K) (keep : Fin K → Prop) : Prop :=
  ∀ pc i, prog pc = some i → ∀ b < 4, ∃ k, keep k ∧
    w.lowestAddress.toNat + 8 * k.val ≤ pc.toNat + b ∧
    pc.toNat + b < w.lowestAddress.toNat + 8 * k.val + 8

end InstructionSet

end BinaryJoltQed.Full
