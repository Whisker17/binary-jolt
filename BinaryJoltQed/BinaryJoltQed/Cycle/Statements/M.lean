import BinaryJoltQed.Cycle.Obligations
import BinaryJoltQed.Bytecode.Flags

/-!
# One cycle is one machine step for RV64IM: the statements

This file states, for a configured proof system, that one constraint cycle matches one machine
step for every RV64IM instruction: the base RV64I instructions and the thirteen instructions of
the RISC-V M extension (integer multiplication, division and remainder). `Cycle/M.lean` proves
the statements.

A cycle consists of the bytecode row of the instruction at the current program counter, the
register and memory words the cycle reads and writes (`BaseWords`), and auxiliary words such as
the shift position (`SourceParts`). Three checks constrain it:

* the state obligations (`Obligations`) say that the words read equal the machine state, as
  memory checking authenticates them;
* the lane relation (`Lane.CycleRelation`) checks the local equations of the row on these words;
* the integer record (`Configured.IntegerRecord`) checks the result of an M instruction. The
  prover supplies that result as advice and the lane relation leaves it free.

The row of an instruction is the row `Configured.lower` produces in the configuration, which
rejects an M instruction when the configuration lacks M. Throughout, `memorySize` is the number
of 64-bit words in the RAM window.

## Main definitions

* `ExecOfCycleM`: a checked cycle of an M instruction gives the result of executing it.
* `CycleOfExecM`: every execution of an M instruction has a checked cycle.
* `CycleSoundRv64im`: a checked cycle of any RV64IM instruction gives the machine step.
* `CycleCompleteRv64im`: every machine step of an admitted RV64IM instruction has a checked
  cycle, in a window that requires aligned data accesses.

## Main results

`Cycle/M.lean` proves the four statements as `exec_of_cycle_m`, `cycle_of_exec_m`,
`cycle_sound_rv64im` and `cycle_complete_rv64im`. The last two reuse `Configured.cycle_sound_all`
and `Configured.cycle_complete_all` for the RV64I instructions.
-/

namespace BinaryJoltQed.Rv64i.Configured

open BinaryJoltQed.Bytecode

/-- A checked cycle of an M instruction yields the state that executing the instruction
produces: if the configuration lowers the M instruction `instr` at the current program counter
to `row`, and the cycle's words satisfy the state obligations, the lane relation and the integer
record, then `exec` returns the state `post` that the cycle writes.

Successful lowering identifies the operation and the registers, and requires M in the
configuration. The state obligations supply the two operands and bound the RAM index that `post`
needs. The lane relation fixes the next program counter to the fall-through address. The integer
record fixes the result when the destination is not `x0`. This holds in every configuration,
because the lines of the `ADVICE` and `NOOP` rows that M instructions lower to do not depend on
the configuration. -/
def ExecOfCycleM : Prop :=
  ∀ {memorySize : Nat} (config : Configuration) (program : Program)
    (window : Window memorySize) (state : State memorySize) (instr : Instr), instr.inM = true →
    ∀ (row : BytecodeRow), lower config window.lowestAddress state.pc instr = some row →
    ∀ (base : BaseWords) (parts : SourceParts)
      (authenticated : Obligations program window state row base parts),
      Lane.CycleRelation (laneWords config window.lowestAddress row base parts) →
      IntegerRecord row base →
      exec window instr state = some (post state row base parts authenticated.ramIndex)

/-- Every execution of an M instruction has a checked cycle: if the configuration has M and
executing the M instruction `instr` gives `successor`, whose program counter the program lists,
then the lowered row has words that satisfy the state obligations, the lane relation and the
integer record, and the state `post` they write is `successor`.

M in the configuration lets `instr` lower, including when its destination is `x0`. The RAM window
must be nonempty because every cycle reads one RAM word, even when it does not access memory.
The program must list the successor's program counter because the state obligations require it. -/
def CycleOfExecM : Prop :=
  ∀ {memorySize : Nat} (config : Configuration), config.m = true →
    ∀ (program : Program) (window : Window memorySize), 0 < memorySize →
    ∀ (state successor : State memorySize) (instr : Instr), instr.inM = true →
      exec window instr state = some successor → (program successor.pc).isSome →
      ∃ row base parts, lower config window.lowestAddress state.pc instr = some row ∧
        ∃ authenticated : Obligations program window state row base parts,
          Lane.CycleRelation (laneWords config window.lowestAddress row base parts) ∧
          IntegerRecord row base ∧
          post state row base parts authenticated.ramIndex = successor

/-- Soundness of one cycle for every RV64IM instruction: if `program` lists `instr` at the
current program counter, the configuration lowers `instr` to `row`, and the cycle's words satisfy
the state obligations, the lane relation and the integer record, then the machine takes one step
to the state `post` that the cycle writes.

The configuration must have the base lines (`Configuration.BaseLines`: no misaligned memory
accesses under Zicclsm and no expansion rows for port calls), because only for those
configurations are the RV64I cycle equations proved. The program must be aligned
(`Program.Aligned`: every listed program counter is a multiple of four and every branch and jump
offset is even), because `step` fails at a program counter that is not a multiple of four and the
RV64I cycle equations assume even offsets. M needs no separate premise: lowering fails on an M instruction when the
configuration lacks M. The integer record holds trivially on every row other than an M row with
a destination other than `x0`, so it constrains only the result that the lane relation leaves
free. -/
def CycleSoundRv64im : Prop :=
  ∀ {memorySize : Nat} (config : Configuration), config.BaseLines →
    ∀ (program : Program), program.Aligned →
    ∀ (window : Window memorySize) (state : State memorySize) (instr : Instr),
      program state.pc = some instr →
    ∀ (row : BytecodeRow), lower config window.lowestAddress state.pc instr = some row →
    ∀ (base : BaseWords) (parts : SourceParts)
      (authenticated : Obligations program window state row base parts),
      Lane.CycleRelation (laneWords config window.lowestAddress row base parts) →
      IntegerRecord row base →
      step program window state = some (post state row base parts authenticated.ramIndex)

/-- Completeness of one cycle for every RV64IM instruction in a window that requires aligned
data accesses: if `program` lists `instr` at the current program counter, the configuration
admits `instr`, and the machine steps to `successor`, then the configuration lowers `instr` to a
row with words that satisfy the state obligations, the lane relation and the integer record, and
the state `post` they write is `successor`.

The configuration must have the base lines (`Configuration.BaseLines`), as in
`CycleSoundRv64im`. The window must require alignment (`Window.zicclsm` is false): a window with
the flag set lets a load or store use an address that is not a multiple of its width, possibly
spanning two RAM words, and the base access lines reject such an access. This statement does not
cover misaligned accesses under Zicclsm. The RAM window must be nonempty because every
cycle reads one RAM word. The admission premise says that an M instruction occurs only in a
configuration with M, even when its destination is `x0`; `Program.AdmittedBy` gives it for every
listed instruction. -/
def CycleCompleteRv64im : Prop :=
  ∀ {memorySize : Nat} (config : Configuration), config.BaseLines →
    ∀ (program : Program) (window : Window memorySize), window.zicclsm = false →
      0 < memorySize →
    ∀ (state successor : State memorySize) (instr : Instr),
      program state.pc = some instr → (instr.inM = true → config.m = true) →
      step program window state = some successor →
      ∃ row base parts, lower config window.lowestAddress state.pc instr = some row ∧
        ∃ authenticated : Obligations program window state row base parts,
          Lane.CycleRelation (laneWords config window.lowestAddress row base parts) ∧
          IntegerRecord row base ∧
          post state row base parts authenticated.ramIndex = successor

end BinaryJoltQed.Rv64i.Configured
