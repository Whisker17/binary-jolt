import BinaryJoltQed.Cycle.AllInstructions
import BinaryJoltQed.Bytecode.Flags

/-!
# One cycle is one step, in every configuration with the base lines

The cycle theorems of `Cycle/AllInstructions.lean` are stated for `Configuration.rv64i`. The lane
words of a cycle read the configuration only through the lines of `Variant.lineFor` and the outputs
of `BytecodeRow.outputs`, and both read only `zicclsm` and `ap` (`Variant.lineFor_congr`,
`BytecodeRow.outputs_eq_of_flags`). So two configurations with the same two flags give every cycle
the same lane words and decoded equations (`Configured.laneWords_congr`,
`Configured.decodedRelation_congr`), and the RV64I theorems hold in every configuration whose
`zicclsm` and `ap` are false (`Configuration.BaseLines`), which are exactly masks 0, 1, 4 and 5
(`Configuration.baseLines_iff`).

The rows are the rows `rowOf` lowers an RV64I instruction to. A configuration with `zicclsm` or `ap`
changes the lines of these rows (the Zicclsm alignment rule, the odd-PC expansion), so its cycle
theorems need their own proofs.
-/

namespace BinaryJoltQed.Rv64i

open BinaryJoltQed.Bytecode

namespace Configured

/-- Two configurations with the same `zicclsm` and `ap` give every cycle the same lane words. -/
theorem laneWords_congr {c d : Configuration} (hz : c.zicclsm = d.zicclsm) (ha : c.ap = d.ap)
    (lowestAddress : Word) (row : BytecodeRow) (base : BaseWords) (parts : SourceParts) :
    laneWords c lowestAddress row base parts = laneWords d lowestAddress row base parts := by
  unfold laneWords
  simp only [BytecodeRow.outputs_eq_of_flags hz ha, Variant.lineFor_congr hz ha]

/-- Two configurations with the same `zicclsm` and `ap` give every cycle the same decoded
equations. -/
theorem decodedRelation_congr {c d : Configuration} (hz : c.zicclsm = d.zicclsm)
    (ha : c.ap = d.ap) (lowestAddress : Word) (row : BytecodeRow) (base : BaseWords)
    (parts : SourceParts) :
    DecodedRelation c lowestAddress row base parts ↔
      DecodedRelation d lowestAddress row base parts := by
  unfold DecodedRelation
  simp only [BytecodeRow.outputs_eq_of_flags hz ha, Variant.lineFor_congr hz ha]

/-- In a configuration with the base lines, the lane words are those of RV64I. -/
theorem laneWords_of_baseLines {cfg : Configuration} (h : cfg.BaseLines) (lowestAddress : Word)
    (row : BytecodeRow) (base : BaseWords) (parts : SourceParts) :
    laneWords cfg lowestAddress row base parts = Rv64i.laneWords lowestAddress row base parts :=
  laneWords_congr h.1 h.2 lowestAddress row base parts

/-- In a configuration with the base lines, the decoded equations are those of RV64I. -/
theorem decodedRelation_of_baseLines {cfg : Configuration} (h : cfg.BaseLines)
    (lowestAddress : Word) (row : BytecodeRow) (base : BaseWords) (parts : SourceParts) :
    DecodedRelation cfg lowestAddress row base parts ↔
      Rv64i.DecodedRelation lowestAddress row base parts :=
  decodedRelation_congr h.1 h.2 lowestAddress row base parts

/-- Each shift variant has the line `shiftLine` in every configuration: neither the Zicclsm rule
nor the odd-PC expansion changes a shift line. -/
theorem lineFor_shift (cfg : Configuration) (k : ShiftKind) :
    k.variant.lineFor cfg = shiftLine k := by
  rw [Variant.lineFor_eq_withFlags]
  cases cfg.zicclsm <;> cases cfg.ap <;> cases k <;> rfl

/-- The `NOOP` line, the fall-through successor only, in every configuration. -/
theorem lineFor_noop (cfg : Configuration) :
    Variant.NOOP.lineFor cfg = Variant.NOOP.lineFor .rv64i := by
  rw [Variant.lineFor_eq_withFlags]
  cases cfg.zicclsm <;> cases cfg.ap <;> rfl

variable {K : Nat}

/-- `cycle_sound_all` in a configuration with the base lines: every authenticated lane cycle of
`cfg` is one machine step, for every RV64I instruction of an aligned program. The M instructions
are excluded even when `cfg` has M, as in `Rv64i.cycle_sound_all`. -/
theorem cycle_sound_all (cfg : Configuration) (hcfg : cfg.BaseLines) (prog : Program)
    (hprog : prog.Aligned) (w : Window K) (σ : State K) (i : Instr) (hfetch : prog σ.pc = some i)
    (hm : i.inM = false) (base : BaseWords) (parts : SourceParts)
    (hob : Obligations prog w σ (rowOf w.lowestAddress σ.pc i) base parts)
    (hrel : Lane.CycleRelation
      (laneWords cfg w.lowestAddress (rowOf w.lowestAddress σ.pc i) base parts)) :
    step prog w σ = some (post σ (rowOf w.lowestAddress σ.pc i) base parts hob.ramIndex) := by
  rw [laneWords_of_baseLines hcfg] at hrel
  exact Rv64i.cycle_sound_all prog hprog w σ i hfetch hm base parts hob hrel

/-- `cycle_complete_all` in a configuration with the base lines: every successful machine step
of an RV64I instruction has lane words of `cfg` that satisfy the obligations and the lane
relation.
The window must require alignment (`w.zicclsm = false`): the RV64I access lines check that the
address is a multiple of the width, so they reject a misaligned access, which a window with
`zicclsm` true allows. -/
theorem cycle_complete_all (cfg : Configuration) (hcfg : cfg.BaseLines) (prog : Program)
    (w : Window K) (hRequiresAlignment : w.zicclsm = false) (hK : 0 < K) (σ σ' : State K)
    (i : Instr) (hfetch : prog σ.pc = some i)
    (hm : i.inM = false) (hstep : step prog w σ = some σ') :
    ∃ base parts, ∃ hob : Obligations prog w σ (rowOf w.lowestAddress σ.pc i) base parts,
      Lane.CycleRelation
        (laneWords cfg w.lowestAddress (rowOf w.lowestAddress σ.pc i) base parts) ∧
      post σ (rowOf w.lowestAddress σ.pc i) base parts hob.ramIndex = σ' := by
  simp only [laneWords_of_baseLines hcfg]
  exact Rv64i.cycle_complete_all prog w hRequiresAlignment hK σ σ' i hfetch hm hstep

end Configured

end BinaryJoltQed.Rv64i
