import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Empty
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Live

/-!
# Crossing parity from the two native checks

One-hot chunks and the first control equation identify the fetched program row.
The fourth bit of the packed equation then checks the parity of the record count.
Agreement supplies a cycle for each record and its access obligations at that cycle.
-/

namespace BinaryJoltQed.Piop.Composition.Configured

open Spec Protocol Verifier.Transcript MachineProof Constraints.Run Machine.Run
open BinaryJoltQed.Rv64i hiding ofBool
open BinaryJoltQed.Protocol.Tables (ofBool)
open private validSelection from BinaryJoltQed.Piop.Composition.Proofs.Machine.Entries

variable {shape : Shape} {inst : Instance shape} {sheets : Witness shape}

/-- The fixed input facts needed for parity and for agreement in both census branches. -/
theorem crossing_facts (inst : Instance shape) (scope : shape.configuration.InScope = true)
    (w : Witness shape) : (afterCommit inst scope).Proves shape w (CrossingFacts inst w) := by
  unfold afterCommit
  split
  · exact prove_empty inst scope ‹shape.bitzPlan = none› w
  · refine LivePlan.prove_batches _ ?_ w
    intro O read view p reads matched ordered d input coverage
    exact LinkProof.live_run view p coverage reads _ matched scope ordered d input

namespace AccessProof

/-- The one-hot chunks and the first control equation select a stored program row. -/
theorem selectedByLanes
    (lanes : ∀ row cycle, Tables.laneResidual Encoding.theta
      (routedWitness inst.admitted.widths (traceBits sheets) (inst.decodeStraddle sheets)
        (publicRows inst) (routes inst)) row cycle = 0)
    (one : ChunksOneHot inst.admitted.widths (traceBits sheets)) :
    let B := sheets ⟨0, Nat.two_pow_pos _⟩
    let w := inst.admitted.widths
    Selected shape.configuration inst.base.lowestAddress.toBitVec w B (publicRows inst) := by
  intro B w j
  have hot : Machine.Run.Hot w B := hot_of_embed B w (fun _ _ => rfl) one
  obtain ⟨bound, read⟩ := bytecodeRowSelected_bytecodeIndex (R := F128) w B j
    (fun c hc => hot j c (by simp [Layout.constraintChunks, hc]))
  have hv := validSelection (selectedRows inst).2.encoded B (inst.decodeStraddle sheets) (routes inst)
    j ⟨_, bound⟩ read (lanes 1 j)
  obtain ⟨i, bc, _, lower, stored⟩ := (selectedRows inst).2.lists _ hv
  exact ⟨_, i, bc, rfl, lower, stored⟩

/-- Bit four of the packed lane equation is the crossing control column. -/
theorem packedCrossing {T : ℕ} (Z : Fin 448 → Fin T → F128) (j : Fin T)
    (bits : ∀ c, Tables.IsBit (Z c j))
    (zero : Tables.laneResidual Encoding.theta Z 4 j = 0) :
    Z ⟨crossingColumn, by decide⟩ j = 0 := by
  let fourth := fun x : F128 => x.toBitVec.getLsbD 4
  have low (x : F128) (hx : Tables.IsBit x) : fourth x = false := by
    rcases hx with rfl | rfl <;> decide
  have coeff (k : Fin 5) (x : F128) (hx : Tables.IsBit x) :
      fourth (Encoding.theta ^ k.val * x) = (decide (k.val = 4) && decide (x = 1)) := by
    rw [← Encoding.ofBitVec_theta_pow]
    rcases hx with rfl | rfl
    · simp [low 0 (Or.inl rfl)]
    · rw [mul_one]
      fin_cases k <;> decide
  have prod : Tables.IsBit (Z 68 j * Z 132 j) := by
    rcases bits 68 with h | h <;> simp [h, Tables.IsBit]
    exact bits 132
  change Z 68 j * (Z 132 j + Encoding.theta ^ 4 * 0 * Z 12 j) +
    (Z 196 j + Encoding.theta * Z 260 j + Encoding.theta ^ 2 * Z 324 j +
      Encoding.theta ^ 3 * Z 388 j + Encoding.theta ^ 4 * Z 4 j) = 0 at zero
  rw [mul_zero, zero_mul, add_zero] at zero
  have component := congrArg fourth zero
  have add (x y : F128) : fourth (x + y) = (fourth x ^^ fourth y) := by
    simp [fourth, BF128Ghash.toBitVec_add]
  have weighted (k : ℕ) (hk : k < 5) (c : Fin 448) :
      fourth (Encoding.theta ^ k * Z c j) = (decide (k = 4) && decide (Z c j = 1)) :=
    coeff ⟨k, hk⟩ _ (bits c)
  have linear := weighted 1 (by decide) 260
  rw [pow_one] at linear
  rcases bits 4 with h | h
  · exact h
  · simp only [add, low _ prod, low _ (bits 196), linear, low 0 (Or.inl rfl)] at component
    rw [weighted 2 (by decide), weighted 3 (by decide), weighted 4 (by decide)] at component
    simp [h] at component

/-- The base residuals give parity independently of record agreement or load occupancy. -/
theorem checksOfCrossing (facts : CrossingFacts inst sheets)
    (on : shape.configuration.zicclsm = true) :
    StraddleIdentities inst sheets := by
  obtain ⟨lanes, one, linked⟩ := facts
  let B := sheets ⟨0, Nat.two_pow_pos _⟩
  let w := inst.admitted.widths
  let rs := inst.decodeStraddle sheets
  let pub := publicRows inst
  refine ⟨fun r hr => ?_, B, fun _ _ => rfl, fun j => ⟨?_, ?_⟩⟩
  · obtain ⟨j, atCycle, _⟩ := linked r hr
    exact atCycle.trans_lt j.isLt
  · have hot : Machine.Run.Hot w B := hot_of_embed B w (fun _ _ => rfl) one
    obtain ⟨k, _, bc, addr, _, stored⟩ := selectedByLanes lanes one j
    have eqRoutes : routes inst = laneRoute shape.configuration w inst.base.lowestAddress.toBitVec
        (routes inst).straddleLoad := by
      unfold routes Router.Slots.canonicalRoutes laneRoute
      congr 1
      funext router column source selector
      cases router <;> cases occ : decide (0 < inst.header.familySlots .load) <;> rfl
    have control := canonical_crossing_control _ ((inScope_iff_mask_le _).mp
      inst.admitted.validRegistration.1) on F128 w pub inst.base.lowestAddress.toBitVec
        (routes inst).straddleLoad _ B rs j (hot j) ⟨k, bc, addr, stored⟩
    rw [← eqRoutes] at control
    have bit (c : Fin 448) : Tables.IsBit
        (routedWitness w (traceBits sheets) rs pub (routes inst) c j) := by
      unfold traceBits
      rw [Tables.embed_eq_mapTable, Router.Slots.Routing.witness_map]
      exact Tables.isBit_bitHom _
    have zero := control.symm.trans (packedCrossing _ j bit (lanes 4 j))
    rw [crossingCorrection, ite_eq_left on, add_assoc, familyCount_sum, CharP.cast_eq_mod F128 2] at zero
    change (StraddleRecord.recordsAt rs j.val).length % 2 = (crossingBit shape.configuration B w pub j).toNat
    generalize (StraddleRecord.recordsAt rs j.val).length = n at *
    rcases Nat.mod_two_eq_zero_or_one n with h | h <;>
      cases cross : crossingBit shape.configuration B w pub j <;> simp [cross, h, ofBool] at zero ⊢
  · intro r hr
    obtain ⟨mem, atCycle⟩ := List.mem_filter.mp hr
    obtain ⟨k, pointer, agree⟩ := linked r mem
    cases (show k = j from Fin.ext (pointer.symm.trans (beq_iff_eq.mp atCycle)))
    exact agree

end AccessProof
end BinaryJoltQed.Piop.Composition.Configured
