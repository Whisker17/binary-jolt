import BinaryJoltQed.Cycle.Sound
import BinaryJoltQed.Cycle.Complete
import BinaryJoltQed.Cycle.Shift.Sound
import BinaryJoltQed.Cycle.Shift.Complete
import BinaryJoltQed.Cycle.Access.Sound
import BinaryJoltQed.Cycle.Access.Complete

/-!
# One cycle is one step, for every instruction

`cycle_sound_all` and `cycle_complete_all` give soundness and completeness of one cycle
for the RV64I base instructions and `jolt.success` (`Instr.inM i = false`).
They exclude the M instructions because the lane
relation does not constrain the result of their `ADVICE` row. They combine the three instruction
classes. `cycle_sound` and `cycle_complete` cover
`Instr.inS1` (every instruction that neither shifts nor accesses memory), `cycle_sound_shift` and
`cycle_complete_shift` cover the twelve shifts (`Instr.inS2`), and `cycle_sound_access` and
`cycle_complete_access` cover the loads and stores (`Instr.isAccess`). The three classes cover
the RV64I instructions (`Instr.inS1_or_inS2_or_isAccess`, `Machine.lean`).
-/

namespace BinaryJoltQed.Rv64i

open BinaryJoltQed.Bytecode

variable {K : Nat}

/-- Every authenticated lane cycle is one machine step, for every RV64I instruction of an
aligned program (`Program.Aligned`): if the cycle's reads satisfy the obligations and its lane words
satisfy the lane relation, the authenticated update `post` is the machine's next state. -/
theorem cycle_sound_all (prog : Program) (hprog : prog.Aligned) (w : Window K) (σ : State K)
    (i : Instr) (hfetch : prog σ.pc = some i) (hm : i.inM = false)
    (base : BaseWords) (parts : SourceParts)
    (hob : Obligations prog w σ (rowOf w.lowestAddress σ.pc i) base parts)
    (hrel : Lane.CycleRelation
      (laneWords w.lowestAddress (rowOf w.lowestAddress σ.pc i) base parts)) :
    step prog w σ = some (post σ (rowOf w.lowestAddress σ.pc i) base parts hob.ramIndex) := by
  rcases Instr.inS1_or_inS2_or_isAccess i hm with hi | hi | hi
  · exact cycle_sound prog hprog w σ i hi hfetch base parts hob hrel
  · exact cycle_sound_shift prog hprog w σ i hi hfetch base parts hob hrel
  · exact cycle_sound_access prog hprog w σ i hi hfetch base parts hob hrel

/-- Every successful machine step has an authenticated lane witness, for every RV64I
instruction, when the RAM window is nonempty (`0 < K`, which `Obligations.ramIndex` needs even for an
instruction without a data access): words that satisfy the obligations and the lane relation
and whose update `post` is the step's result.
The window must require alignment (`w.zicclsm = false`): the RV64I access lines check that the
address is a multiple of the width, so they reject a misaligned access, which a window with
`zicclsm` true allows. -/
theorem cycle_complete_all (prog : Program) (w : Window K)
    (hRequiresAlignment : w.zicclsm = false) (hK : 0 < K) (σ σ' : State K)
    (i : Instr) (hfetch : prog σ.pc = some i) (hm : i.inM = false)
    (hstep : step prog w σ = some σ') :
    ∃ base parts, ∃ hob : Obligations prog w σ (rowOf w.lowestAddress σ.pc i) base parts,
      Lane.CycleRelation (laneWords w.lowestAddress (rowOf w.lowestAddress σ.pc i) base parts) ∧
      post σ (rowOf w.lowestAddress σ.pc i) base parts hob.ramIndex = σ' := by
  rcases Instr.inS1_or_inS2_or_isAccess i hm with hi | hi | hi
  · exact cycle_complete prog w hK σ σ' i hi hfetch hstep
  · exact cycle_complete_shift prog w hK σ σ' i hi hfetch hstep
  · exact cycle_complete_access prog w hRequiresAlignment hK σ σ' i hi hfetch hstep

end BinaryJoltQed.Rv64i
