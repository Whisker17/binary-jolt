import BinaryJoltQed.Cycle.Straddle

/-!
# One cycle is one machine step under Zicclsm: the statements

A checked RV64IM cycle can implement a load or store spanning two consecutive RAM words. The
instruction row reads the first word and a separate record supplies both old words. Here
soundness covers windows allowing misalignment, with either base or Zicclsm rows. Completeness
covers Zicclsm rows in either window. In `Cycle/Statements/M.lean`, soundness already covers
either window with base rows, while completeness requires alignment.

A cycle consists of the bytecode row that `Configured.lower` gives the instruction at the current
program counter, the words the cycle reads and writes (`BaseWords`, `SourceParts`), and the
records that name the cycle. Four checks constrain it:

* The state obligations (`Obligations`) authenticate the register and RAM reads, bound the RAM
  index and shift position, relate the destination write to the increment and require a listed
  successor.
* The lane relation (`Lane.CycleRelation`) checks the row's arithmetic, addresses and control flow.
* The integer record (`Configured.IntegerRecord`) fixes the result of multiplication, division
  or remainder when the destination is not the zero register `x0`.
* The straddle obligations (`StraddleObligations`) equate the parity of the record count to the
  configured crossing bit and require every record naming this cycle to agree with it.

The native row is the instruction row before any straddle record is applied.
`Configured.postWithRecord` applies the increments of the first record naming the cycle, if
there is one, to the state written by the native row.
Throughout, `memorySize` is the number of 64-bit words in the RAM window.

## Main definitions

* `ExecOfStraddleLoad` gives the ordinary load result from two RAM words, ignoring writes to `x0`.
* `ExecOfStraddleStore` applies the record's two XOR increments to consecutive RAM words.
* `CycleSoundZicclsm` says a checked cycle gives the machine step in a window allowing
  misaligned accesses.
* `CycleCompleteZicclsm` gives a checked cycle for every successful step of an admitted
  instruction with nonempty RAM and Zicclsm rows.

## Main results

The four statements await proofs.

## References

* `docs/book/src/04-families.md`: the straddle records, their equations and parity
  coverage.
-/

namespace BinaryJoltQed.Rv64i.Configured

open BinaryJoltQed.Bytecode
open BinaryJoltQed.Rv64i.StraddleRecord (recordsAt)

/-- A straddling load writes its record's result: if `Window.locate` places the load of
`operation` at word `first` and byte `offset`, and `record` names the load's kind and offset and
holds RAM words `first` and `first + 1` as its old words, then `exec` writes the record's result
`StraddleRecord.loadResult` to the destination and continues at the next instruction.

The record's kind and offset straddle by construction, so the load spans the two words. The
second old word is `State.nextWord`, which is RAM word `first + 1` here because `Window.locate`
keeps a straddling access inside RAM. This calculation uses the ordinary load kind even for
`x0`. It does not require the record's base index because the two old values are given directly.
For an actual discard record, cycle soundness uses the ignored write to `x0` and agreement with
a zero result. -/
def ExecOfStraddleLoad : Prop :=
  ∀ {memorySize : Nat} (window : Window memorySize) (state : State memorySize)
    (operation : LoadOp) (destination base : Reg) (immediate : BitVec 12)
    (first : Fin memorySize) (offset : Nat),
    window.locate (state.read base + sext immediate) operation.width = some (first, offset) →
    ∀ record : StraddleRecord, record.kind = operation.accessKind → record.offset = offset →
      record.oldLow = state.ram first → record.oldHigh = state.nextWord first →
      exec window (.load operation destination base immediate) state =
        some (state.next destination record.loadResult)

/-- A straddling store writes the two words its record's increments give: if `Window.locate`
places the store of `operation` at word `first` and byte `offset`, and `record` names the store's
kind, offset and first word, holds RAM words `first` and `first + 1` as its old words and the
source register's value as its source, then `exec` XORs the record's two increments into words
`first` and `first + 1` (`StraddleRecord.applyIncrements`), leaves every other word and every
register unchanged, and continues at the next instruction.

The record's kind and offset straddle by construction, so `exec` takes its two-word branch,
which writes the halves of `storePair`. The base index selects the two words to update.
Applying this calculation to a cycle also requires the native increment to vanish and the row
to advance the program counter by four. -/
def ExecOfStraddleStore : Prop :=
  ∀ {memorySize : Nat} (window : Window memorySize) (state : State memorySize)
    (operation : StoreOp) (source base : Reg) (immediate : BitVec 12)
    (first : Fin memorySize) (offset : Nat),
    window.locate (state.read base + sext immediate) operation.width = some (first, offset) →
    ∀ record : StraddleRecord, record.kind = operation.accessKind → record.offset = offset →
      record.baseWord = first.val → record.oldLow = state.ram first →
      record.oldHigh = state.nextWord first → record.source = state.read source →
      exec window (.store operation source base immediate) state =
        some { state with pc := state.pc + 4, ram := record.applyIncrements state.ram }

/-- Soundness of one cycle with its straddle records: if `program` lists `instr` at the current
program counter, the configuration lowers `instr` to `row`, the cycle's words satisfy the state
obligations, the lane relation and the integer record, and the records naming cycle `cycle`
satisfy the straddle obligations, then the machine takes one step to the state
`Configured.postWithRecord` writes with the first of those records. When the access straddles,
parity coverage gives at least one record, and every such record agrees with the cycle, so any
of them gives the same state. Otherwise there is none.

The window must allow misaligned accesses (`Window.zicclsm`), because the Zicclsm lines do not
check alignment, and a window that requires it rejects an access they accept.
We restrict the statement to configurations without expansion rows (`ap = false`), which use the
ordinary indirect-jump checks. Base rows enforce alignment, so they also suffice in this window.
Successful lowering checks that M is enabled for an M instruction. `Program.Aligned` supplies
four-byte alignment at the fetched and listed successor addresses, as `step` requires, and even
branch and direct-jump offsets for the row equations. The integer record fixes the result left
free for multiplication, division or remainder with a nonzero destination. A write to `x0` is
discarded. This statement makes no protection claim. -/
def CycleSoundZicclsm : Prop :=
  ∀ {memorySize : Nat} (config : Configuration), config.ap = false →
    ∀ (program : Program), program.Aligned →
    ∀ (window : Window memorySize), window.zicclsm = true →
    ∀ (state : State memorySize) (instr : Instr), program state.pc = some instr →
    ∀ (row : BytecodeRow), lower config window.lowestAddress state.pc instr = some row →
    ∀ (base : BaseWords) (parts : SourceParts)
      (authenticated : Obligations program window state row base parts),
      Lane.CycleRelation (laneWords config window.lowestAddress row base parts) →
      IntegerRecord row base →
    ∀ (records : List StraddleRecord) (cycle : Nat),
      StraddleObligations config state row base parts records cycle →
      step program window state =
        some (postWithRecord state row base parts authenticated.ramIndex
          (recordsAt records cycle).head?)

/-- Completeness of one cycle with its straddle records: if `program` lists `instr` at the
current program counter, the configuration admits `instr`, and the machine steps to `successor`,
then for every cycle index `cycle` the configuration lowers `instr` to a row with words and a
list of records whose entries naming `cycle`, together with the row and words, satisfy the state
obligations, the lane relation, the integer record and the straddle obligations. The update
`Configured.postWithRecord` gives `successor`. For every protected set that the step leaves
unchanged, the same witnesses give zero increments at the protected words for every record
naming `cycle` (`StraddleRecord.KeepsProtected`).

The statement covers every access the machine admits: contained or straddling, aligned or not.
The configuration must have the Zicclsm lines (`Configuration.ZicclsmLines`), because the base
lines reject a misaligned access that the machine may accept, and we restrict the statement
to ordinary jump rules without expansion rows.
The window may require alignment or not: the Zicclsm lines accept every access either window
admits. The RAM window must be nonempty because every cycle reads one RAM word. The admission
premise says that an M instruction occurs only in a configuration with M, as in
`CycleCompleteRv64im`. The protection clause is what the run-level protection argument needs
from an honest straddling store. For any other access it holds trivially. -/
def CycleCompleteZicclsm : Prop :=
  ∀ {memorySize : Nat} (config : Configuration), config.ZicclsmLines →
    ∀ (program : Program) (window : Window memorySize), 0 < memorySize →
    ∀ (state successor : State memorySize) (instr : Instr),
      program state.pc = some instr → (instr.inM = true → config.m = true) →
      step program window state = some successor →
    ∀ cycle : Nat,
      ∃ row base parts records, lower config window.lowestAddress state.pc instr = some row ∧
        ∃ authenticated : Obligations program window state row base parts,
          Lane.CycleRelation (laneWords config window.lowestAddress row base parts) ∧
          IntegerRecord row base ∧
          StraddleObligations config state row base parts records cycle ∧
          (∀ isProtected : Fin memorySize → Prop,
            (∀ index, isProtected index → successor.ram index = state.ram index) →
            ∀ record ∈ recordsAt records cycle, record.KeepsProtected isProtected) ∧
          postWithRecord state row base parts authenticated.ramIndex
            (recordsAt records cycle).head? = successor

end BinaryJoltQed.Rv64i.Configured
