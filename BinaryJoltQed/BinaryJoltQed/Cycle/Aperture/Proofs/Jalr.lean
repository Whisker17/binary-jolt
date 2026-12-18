import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Cycle.Aperture.Defs.Jalr
import BinaryJoltQed.Cycle.Aperture.Proofs.Lines
import BinaryJoltQed.Cycle.Complete
import BinaryJoltQed.Cycle.Sound

/-!
# Proofs relating a checked `JALR` cycle to a machine step when rows beyond the program have odd PCs

This module states `cycle_sound_ap` and `cycle_complete_ap`, the two statements of
`Cycle/Aperture/Defs/Jalr.lean`. `Cycle/Aperture/Proofs/Lines.lean` gives the lemmas that connect
them to the cycle theorems without `ap`, in particular `decodedRelation_of_isJalr`.
-/

namespace BinaryJoltQed.Full

open BinaryJoltQed.Bytecode
open BinaryJoltQed.Rv64i
open private cycle_exec aligned_even from BinaryJoltQed.Cycle.Sound

/-- Both `JALR` variants impose the RV64I equations and an even next PC under `ap`. -/
private theorem jalr_lane_iff {cfg : Configuration} (ha : cfg.ap = true)
    (low pc : Word) (rd rs : Reg) (imm : BitVec 12) (base : BaseWords) (parts : SourceParts)
    (hpos : parts.pos.toNat < 64) :
    let row := rowOf low pc (.jalr rd rs imm)
    Lane.CycleRelation (Configured.laneWords cfg low row base parts) ↔
      DecodedRelation low row base parts ∧ base.nextPc.getLsbD 0 = false := by
  intro row
  have hv : isJalr (if rd = 0 then .JALR_X0 else .JALR) = true := by
    split <;> rfl
  rw [Configured.laneWords_relation _ _ _ _ _ hpos]
  exact decodedRelation_of_isJalr ha low row rfl rfl hv base parts

/-- Under `ap`, a checked `JALR` cycle gives the machine step; see `CycleSoundAp`. Rust checks the
cycle with the line of `crates/binary-jolt-arith/src/decode.rs::line`. -/
theorem cycle_sound_ap : CycleSoundAp := by
  intro K cfg ha prog w σ rd rs imm hfetch hpc row hlower base parts hob hnext hlane
  change some (rowOf w.lowestAddress σ.pc (.jalr rd rs imm)) = some row at hlower
  cases hlower
  obtain ⟨hdecoded, heven⟩ :=
    (jalr_lane_iff ha w.lowestAddress σ.pc rd rs imm base parts hob.pos).mp hlane
  have hexec := cycle_exec prog w σ (.jalr rd rs imm) rfl base parts hob heven hdecoded
  apply (step_eq_some_iff prog w σ _).mpr
  refine ⟨hpc, _, hfetch, hexec, ?_⟩
  rw [post_s1 _ _ _ rfl]
  exact ⟨hnext, hob.succ⟩

/-- Under `ap`, every successful `JALR` step has a checked cycle; see `CycleCompleteAp`. Rust
computes the honest words with `crates/binary-jolt-arith/src/words.rs::Words::compute`. -/
theorem cycle_complete_ap : CycleCompleteAp := by
  intro K cfg ha prog w hK σ τ rd rs imm hfetch hstep
  obtain ⟨hob, hlane, hpost⟩ :=
    cycle_complete_honest prog w hK σ τ (.jalr rd rs imm) rfl hfetch hstep
  have hdecoded := (laneWords_relation _ _ _ _ hob.pos).mp hlane
  obtain ⟨_, _, _, _, hnext, _⟩ := (step_eq_some_iff prog w σ τ).mp hstep
  refine ⟨rowOf w.lowestAddress σ.pc (.jalr rd rs imm), _, _, rfl, hob, ?_, hpost⟩
  exact (jalr_lane_iff ha w.lowestAddress σ.pc rd rs imm _ _ hob.pos).mpr
    ⟨hdecoded, aligned_even τ.pc hnext⟩

end BinaryJoltQed.Full
