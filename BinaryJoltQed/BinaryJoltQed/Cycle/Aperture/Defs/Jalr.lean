import BinaryJoltQed.Cycle.Obligations

/-!
# Statements relating a checked `JALR` cycle to a machine step when rows beyond the program have odd PCs

Under a configuration with `ap`, Rust adds the control check
`crates/binary-jolt-arith/src/decode.rs::JALR_CONTROL` to the lines of `JALR` and `JALR_X0`.
`Variant.lineFor` has this line in both flag classes with `ap`: with and without `zicclsm`. Every
other variant has the same line with and without `ap` (`Cycle/Aperture/Proofs/Lines.lean`).

The cycle theorems of `Cycle/AllInstructions.lean`, `Cycle/Configured.lean` and
`Cycle/Statements/` cover the configurations without `ap`. The statements here cover `JALR` in
the configurations with `ap`.

A cycle consists of the bytecode row that `Configured.lower` gives the instruction and the words
the cycle reads and writes (`BaseWords`, `SourceParts`). The state obligations (`Obligations`)
and the lane relation (`Lane.CycleRelation`) constrain it. A `JALR` row has no mode. Its integer
record (`Configured.IntegerRecord`) therefore holds trivially, and the statements omit it.

## Main definitions

* `CycleSoundAp`: under `ap`, a checked `JALR` cycle gives the machine step.
* `CycleCompleteAp`: under `ap`, every successful `JALR` step has a checked cycle.
-/

namespace BinaryJoltQed.Full

open BinaryJoltQed.Bytecode
open BinaryJoltQed.Rv64i

/-- Soundness of one `JALR` cycle under `ap`. Suppose `program` lists `jalr destination source
offset` at the current PC and the configuration lowers it to `row`. If the cycle's words satisfy
the state obligations and the lane relation, the machine steps to the state that `post` writes.
Rust checks the cycle with the line of `crates/binary-jolt-arith/src/decode.rs::line` and the
words of `crates/binary-jolt-arith/src/words.rs::Words::compute`.

The current PC and the next PC must be multiples of four, because `step` checks both. A run
supplies both facts: every state before its halt fetches at an aligned PC. `Program.Aligned`
also gives them, from the fetch premise and from `Obligations.succ`. The configuration may have
`zicclsm` or not, since `JALR` has no data access. -/
def CycleSoundAp : Prop :=
  ∀ {memorySize : Nat} (config : Configuration), config.ap = true →
    ∀ (program : Rv64i.Program) (window : Window memorySize) (state : State memorySize)
      (destination source : Reg) (offset : BitVec 12),
      program state.pc = some (.jalr destination source offset) →
      state.pc.toNat % 4 = 0 →
    ∀ (row : BytecodeRow),
      Configured.lower config window.lowestAddress state.pc (.jalr destination source offset) =
        some row →
    ∀ (base : BaseWords) (parts : SourceParts)
      (authenticated : Obligations program window state row base parts),
      base.nextPc.toNat % 4 = 0 →
      Lane.CycleRelation (Configured.laneWords config window.lowestAddress row base parts) →
      step program window state = some (post state row base parts authenticated.ramIndex)

/-- Completeness of one `JALR` cycle under `ap`. Suppose `program` lists `jalr destination source
offset` at the current PC and the machine steps to `successor`. Then the configuration lowers the
instruction to a row with words that satisfy the state obligations and the lane relation. The
state that `post` writes from them is `successor`. Rust computes the honest words with
`crates/binary-jolt-arith/src/words.rs::Words::compute`.

The control check `crates/binary-jolt-arith/src/decode.rs::JALR_CONTROL` holds because `step`
requires a successor PC that is a multiple of four. The RAM window must be nonempty because every
cycle reads one RAM word. The window may allow misaligned accesses or not, since `JALR` has no
data access. -/
def CycleCompleteAp : Prop :=
  ∀ {memorySize : Nat} (config : Configuration), config.ap = true →
    ∀ (program : Rv64i.Program) (window : Window memorySize), 0 < memorySize →
    ∀ (state successor : State memorySize) (destination source : Reg) (offset : BitVec 12),
      program state.pc = some (.jalr destination source offset) →
      step program window state = some successor →
      ∃ row base parts,
        Configured.lower config window.lowestAddress state.pc (.jalr destination source offset) =
          some row ∧
        ∃ authenticated : Obligations program window state row base parts,
          Lane.CycleRelation (Configured.laneWords config window.lowestAddress row base parts) ∧
          post state row base parts authenticated.ramIndex = successor

end BinaryJoltQed.Full
