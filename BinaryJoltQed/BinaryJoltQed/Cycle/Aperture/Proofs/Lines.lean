import BinaryJoltQed.Cycle.Aperture.Defs.Lines
import BinaryJoltQed.Bytecode.Flags
import BinaryJoltQed.Bytecode.Row
import BinaryJoltQed.Cycle.Obligations

/-!
# Properties of the check that keeps indirect jumps off bytecode rows with odd PCs

This module compares the lines and lane words of a configuration with `ap` with those of
`withoutAp`. Rust changes only the lines of `JALR` and `JALR_X0` under `ap`
(`crates/binary-jolt-arith/src/decode.rs::line`).

## Main results

* `lineFor_of_isJalr`: under `ap`, the line of `JALR` and `JALR_X0` is the base line with the
  control form `jalrControl`.
* `lineFor_of_not_isJalr`: every other variant has the same line in `cfg` and in `withoutAp cfg`.
* `lower_withoutAp`: lowering is the same in `cfg` and in `withoutAp cfg`.
* `laneWords_of_not_isJalr`: a row without `Exit` whose variant is not `JALR` has the same lane
  words in `cfg` and in `withoutAp cfg`.
* `decodedRelation_of_isJalr`: under `ap`, a `JALR` row satisfies the decoded equations exactly
  when it satisfies the RV64I equations and its next PC is even.
* `nextPc_even_of_isJalr`: under `ap`, the lane relation of a `JALR` row forces an even next PC.
-/

namespace BinaryJoltQed.Full

open BinaryJoltQed.Bytecode
open BinaryJoltQed.Rv64i

/-- The representative `withoutAp cfg` has no `ap`. Rust:
`crates/binary-jolt-arith/src/configuration/port.rs::Configuration::ap` is false without Xgf128,
Xkeccak and Xbigint. -/
theorem withoutAp_ap (cfg : Configuration) : (withoutAp cfg).ap = false := by
  obtain ⟨m, z, c, _, _, _⟩ := cfg
  cases m <;> cases z <;> cases c <;> rfl

/-- The representative `withoutAp cfg` keeps the `zicclsm` flag of `cfg`. Rust:
`crates/binary-jolt-arith/src/decode.rs::line` reads `zicclsm` for the access forms. -/
theorem withoutAp_zicclsm (cfg : Configuration) : (withoutAp cfg).zicclsm = cfg.zicclsm :=
  rfl

/-- Lowering an RV64IM instruction is the same in `cfg` and in `withoutAp cfg`, because it reads
only `m`. Rust: `crates/binary-jolt-arith/src/bytecode/lower.rs::Bytecode::source_row` admits an
M instruction only under M. -/
theorem lower_withoutAp (cfg : Configuration) (lowestAddress programCounter : Word)
    (instr : Instr) :
    Configured.lower (withoutAp cfg) lowestAddress programCounter instr =
      Configured.lower cfg lowestAddress programCounter instr :=
  rfl

/-- Under `ap`, the line of `JALR` and of `JALR_X0` is the base line `Variant.line` with the
control form `jalrControl`, with or without `zicclsm`. Rust:
`crates/binary-jolt-arith/src/decode.rs::line`. -/
theorem lineFor_of_isJalr {cfg : Configuration} (ha : cfg.ap = true) {v : Variant}
    (hv : isJalr v = true) : v.lineFor cfg = { v.line with control := jalrControl } := by
  rw [Variant.lineFor_eq_withFlags, ha]
  cases cfg.zicclsm <;> cases v <;> first | rfl | simp [isJalr] at hv

/-- A variant other than `JALR` and `JALR_X0` has the same line in `cfg` and in `withoutAp cfg`.
Rust: `crates/binary-jolt-arith/src/decode.rs::line` reads `ap` only for these two variants. -/
theorem lineFor_of_not_isJalr (cfg : Configuration) {v : Variant} (hv : isJalr v = false) :
    v.lineFor cfg = v.lineFor (withoutAp cfg) := by
  rw [Variant.lineFor_eq_withFlags cfg, Variant.lineFor_eq_withFlags (withoutAp cfg),
    withoutAp_ap, withoutAp_zicclsm]
  cases cfg.zicclsm <;> cases cfg.ap <;> cases v <;> first | rfl | simp [isJalr] at hv

/-- Consider a row without `Exit` whose variant is not `JALR` or `JALR_X0`. Its lane words in
`cfg` equal those in `withoutAp cfg`. Rust: `crates/binary-jolt-arith/src/words.rs::Words::compute`
reads `ap` only through the line and through `Exit`.

This lemma transfers the lane words only. `lower_withoutAp` transfers lowering, and the state
obligations and the integer record do not read the configuration. Other premises that read the
configuration, such as the straddle obligations, need a separate transfer. -/
theorem laneWords_of_not_isJalr (cfg : Configuration) (lowestAddress : Word)
    (row : BytecodeRow) (hexit : row.exit = false)
    (hv : ∀ v, row.variant = some v → isJalr v = false) (base : BaseWords)
    (parts : SourceParts) :
    Configured.laneWords cfg lowestAddress row base parts =
      Configured.laneWords (withoutAp cfg) lowestAddress row base parts := by
  cases hrow : row.variant with
  | none => simp only [Configured.laneWords, hrow]
  | some v =>
    have hline := lineFor_of_not_isJalr cfg (hv v hrow)
    have hz := withoutAp_zicclsm cfg
    simp only [Configured.laneWords, hrow, BytecodeRow.outputs, shiftOutput, loadOutput,
      storeInc, branchOutput, exitOutput, hexit, Bool.and_false, straddleOutput_eq_zero,
      hline, loadFormForTable_congr hz, storeFormForTable_congr hz]

/-- The low eleven bits of the aperture control word vanish exactly when the next PC is even. -/
private theorem jalrControl_zero_iff (s : Sources) :
    (jalrControl.eval s).setWidth 11 = 0 ↔ (s .NextPC).getLsbD 0 = false := by
  simp [jalrControl, Form.eval, Term.eval, low_bit_word]
  cases (s .NextPC)[0] <;> decide

/-- Consider a row without `Exit` whose variant is `JALR` or `JALR_X0`, under `ap`. It satisfies
the decoded equations exactly when it satisfies the RV64I decoded equations and its next PC is
even. The extra conjunct is the control check
`crates/binary-jolt-arith/src/decode.rs::JALR_CONTROL`.
Rust applies `Exit` to the expected next PC in
`crates/binary-jolt-arith/src/words.rs::Words::compute`, which is why the row must have none. -/
theorem decodedRelation_of_isJalr {cfg : Configuration} (ha : cfg.ap = true)
    (lowestAddress : Word) (row : BytecodeRow) (hexit : row.exit = false) {v : Variant}
    (hrow : row.variant = some v) (hv : isJalr v = true) (base : BaseWords)
    (parts : SourceParts) :
    Configured.DecodedRelation cfg lowestAddress row base parts ↔
      Rv64i.DecodedRelation lowestAddress row base parts ∧ base.nextPc.getLsbD 0 = false := by
  have hfields : v.line.access = none ∧ v.line.control = [] := by
    cases v <;> first | exact ⟨rfl, rfl⟩ | simp [isJalr] at hv
  have hcontrol (s : Sources) : (v.line.control.eval s).setWidth 11 = 0 := by
    rw [hfields.2]
    rfl
  simp only [Rv64i.DecodedRelation, Configured.DecodedRelation, hrow, BytecodeRow.outputs,
    shiftOutput, loadOutput, storeInc, branchOutput, straddleOutput_eq_zero, exitOutput,
    hexit, Bool.and_false, lineFor_of_isJalr ha hv,
    Variant.lineFor_of_baseLines Configuration.rv64i_baseLines, hfields.1, Option.bind_none,
    Option.map_none, Option.getD_none, hcontrol, and_true, jalrControl_zero_iff, and_assoc]
  rfl

/-- Under `ap`, the lane relation of a `JALR` or `JALR_X0` row forces an even next PC. This holds
whatever the program lists, the `Exit` bit and the shift position are. Rust:
`crates/binary-jolt-arith/src/words.rs::Words::compute` takes the control residual from the line's
control form alone, which is `crates/binary-jolt-arith/src/decode.rs::JALR_CONTROL`. Together with
`pcAt_ne_of_getLsbD_zero`, this keeps an indirect jump off the odd-PC rows of the table. -/
theorem nextPc_even_of_isJalr {cfg : Configuration} (ha : cfg.ap = true) (lowestAddress : Word)
    (row : BytecodeRow) {v : Variant} (hrow : row.variant = some v) (hv : isJalr v = true)
    (base : BaseWords) (parts : SourceParts)
    (hrel : Lane.CycleRelation (Configured.laneWords cfg lowestAddress row base parts)) :
    base.nextPc.getLsbD 0 = false := by
  have h := congrArg (·.getLsbD 2) hrel.2.2.2.2.1
  simpa [Configured.laneWords, hrow, BytecodeRow.outputs, lineFor_of_isJalr ha hv, jalrControl,
    Form.eval, Term.eval, Sources.fromParts] using h

end BinaryJoltQed.Full
