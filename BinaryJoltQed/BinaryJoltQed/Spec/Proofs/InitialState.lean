import BinaryJoltQed.Spec.Proofs.PublicRows

/-!
# Initial RAM and the Sail platform

The canonical layout puts the entire RAM window above the start of the platform's I/O
region. The memory map enumerates precisely the bytes of the public image in that window.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

noncomputable section

namespace BinaryJoltQed.Spec

open Rv64i Run Verifier

variable {shape : Shape}

/-- A checked sum is exact and fits a platform word. -/
private theorem sumChecked {xs : List ℕ} {v : ℕ} (h : checkedSum xs = .ok v) :
    v = xs.sum ∧ v < 2 ^ 64 := by
  unfold checkedSum at h
  split at h <;> cases h
  exact ⟨rfl, by assumption⟩

/-- The power-of-two I/O region is strictly smaller than RAM_START, hence at most half. -/
private theorem ioSizeBound {size bytes : ℕ} (hs : checkedSum [8 * nextPow2 size] = .ok bytes)
    (hb : ¬ramStart ≤ bytes) : bytes ≤ 2 ^ 30 := by
  obtain ⟨rfl, _⟩ := sumChecked hs
  simp only [List.sum_singleton, ramStart, nextPow2] at hb ⊢
  split
  · decide
  · rename_i h
    rw [ite_eq_right h] at hb
    by_cases he : Nat.log2 (size - 1) + 1 ≤ 27
    · have := Nat.pow_le_pow_right (by decide : 0 < 2) he
      omega
    · have := Nat.pow_le_pow_right (by decide : 0 < 2)
        (by omega : 28 ≤ Nat.log2 (size - 1) + 1)
      omega

/-- In either order of the two advice segments their minimum start is in the I/O region. -/
private theorem canonicalFloor {m layout : Transcript.MemoryLayout}
    (hc : m.canonical = .ok layout) : 2 ^ 30 ≤ layout.lowestAddress := by
  unfold Transcript.MemoryLayout.canonical at hc
  simp only [bind, Except.bind, pure, Except.pure, throw, throwThe, MonadExceptOf.throw] at hc
  repeat' split at hc
  all_goals cases hc
  all_goals
    simp only [Transcript.MemoryLayout.lowestAddress, Nat.toUInt64, UInt64.toNat_ofNat',
      ramStart]
    rename_i hsize hlt _ _ _ hsum _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
    have bound := ioSizeBound hsize hlt
    have add := sumChecked hsum
    simp only [List.sum_cons, List.sum_nil, ramStart] at add
    omega

/-- The checked memory-layout words preserve both advice starts. -/
private theorem windowFloor (inst : Instance shape) :
    WholeRun.ioRegion.base.toNat ≤ inst.base.lowestAddress.toNat := by
  obtain ⟨origin, layout, hc, hw⟩ := memoryChecked inst
  have h := canonicalFloor hc
  simp only [Transcript.MemoryLayout.words, List.cons.injEq] at hw
  rw [origin]
  change 2 ^ 30 ≤ _
  unfold Transcript.MemoryLayout.lowestAddress at *
  rw [hw.2.2.1, hw.2.2.2.2.2.1] at h
  exact h

/-- The initial memory map agrees with the RAM image at every address.
In particular, Sail has no byte outside the RAM window. -/
theorem initialMemory_get? {configuration : Bytecode.Configuration}
    (base : BaseAdmitted configuration) (address : ℕ) :
    (initialMemory base).get? address = ramImage base address := by
  rw [Std.ExtHashMap.get?_eq_getElem?]
  unfold initialMemory ramImage
  dsimp only [ramByteAddress, Nat.mul_zero, Nat.add_zero]
  split
  · rename_i inside
    apply Std.ExtHashMap.getElem?_ofList_of_mem (BEq.rfl : _ == _)
    · apply List.pairwise_flatMap.mpr
      constructor
      · intro word _
        apply List.pairwise_map.mpr
        apply List.pairwise_lt_range.imp
        intro first second earlier
        simp only [beq_eq_false_iff_ne]
        omega
      · apply (List.pairwise_lt_finRange _).imp
        intro first second earlier low lowMem high highMem
        obtain ⟨firstByte, firstBound, rfl⟩ := List.mem_map.mp lowMem
        obtain ⟨secondByte, _, rfl⟩ := List.mem_map.mp highMem
        simp only [beq_eq_false_iff_ne]
        have := List.mem_range.mp firstBound
        omega
    · let offset := address - base.lowestAddress.toNat
      let word : Fin (2 ^ base.logKRam) := ⟨offset / 8, inside.2⟩
      apply List.mem_flatMap.mpr
      refine ⟨word, List.mem_finRange _, List.mem_map.mpr
        ⟨offset % 8, List.mem_range.mpr (Nat.mod_lt _ (by decide)), ?_⟩⟩
      exact Prod.ext (by dsimp [word, offset]; omega) rfl
  · rename_i outside
    apply Std.ExtHashMap.getElem?_ofList_of_contains_eq_false
    apply Bool.eq_false_iff.mpr
    intro present
    obtain ⟨entry, inImage, atAddress⟩ := List.mem_map.mp (List.contains_iff_mem.mp present)
    obtain ⟨word, _, inWord⟩ := List.mem_flatMap.mp inImage
    obtain ⟨byte, inRange, rfl⟩ := List.mem_map.mp inWord
    have byteBound := List.mem_range.mp inRange
    dsimp only at atAddress
    apply outside
    omega

/-- Each byte in the RAM image has the same value in the Sail state. -/
private theorem initialByte {cfg : Bytecode.Configuration} (base : BaseAdmitted cfg)
    (address : ℕ) (value : BitVec 8) (present : ramImage base address = some value) :
    (initialMemory base).get? address = some value :=
  (initialMemory_get? base address).trans present

/-- The platform setup leaves architectural integer registers at their reset values. -/
private theorem initialLookup (inst : Instance shape) (r : Register)
    (h : ¬Step.Overlaid r ∧ Register.htif_tohost_base ≠ r ∧ Register.misa ≠ r ∧
      Register.pma_regions ≠ r ∧ Register.minstret_increment ≠ r ∧ Register.minstret ≠ r ∧
      Register.PC ≠ r) :
    (sailInit inst).regs.get? r = some (initialRegisterValue inst.statement.program.entryPc.toBitVec 0 r) := by
  obtain ⟨ho, h₁, h₂, h₃, h₄, h₅, h₆⟩ := h
  simp only [sailInit, WholeRun.sailRegs, Step.setReg_get?_ne _ _ h₁,
    Step.setReg_get?_ne _ _ h₂, Step.setReg_get?_ne _ _ h₃, Step.setReg_get?_ne _ _ h₄,
    Step.setReg_get?_ne _ _ h₅, Step.setReg_get?_ne _ _ h₆,
    Step.systemProject_get?_of_not_overlaid _ ho, init_state_register]
  rfl

-- Sail implements x1 through x31 by separate register reads.
set_option maxHeartbeats 800000 in
/-- All integer-register reads return zero in the initial state. -/
private theorem initialRegisters (inst : Instance shape) (r : Reg) :
    rX_bits (.Regidx r) (sailInit inst) = .ok 0 (sailInit inst) := by
  simp only [rX_bits, rX, regval_from_reg]
  split <;> simp only [bind, EStateM.bind, pure, EStateM.pure]
  · rfl
  all_goals
    rw [readReg_eq_of_get? _ (sailInit inst) _ (initialLookup inst _
      (by unfold Step.Overlaid; decide))]
    rfl

/-- Installing the image preserves all platform facts from the initial register file. -/
theorem initialRepresentation (inst : Instance shape) :
    Represents inst.source (ramImage inst.base) (ramWindow shape.configuration inst.base)
      (initialState inst.base.pub) (sailInit inst) := by
  let entry := inst.statement.program.entryPc.toBitVec
  let mem := initialMemory inst.base
  let device := initialDevice
  let tape : JoltAdviceTape := ⟨#[], 0⟩
  let jt := init_state entry #[] device tape
  let t := WholeRun.sailRegs jt entry 0 false
  let u := Step.setReg t Register.htif_tohost_base none
  let s : SailState := { u with mem := mem }
  have ht : Step.StepInvariant t :=
    WholeRun.stepInvariant_sailRegs jt (WholeRun.stepInvariant_init_state _ _ _ _) _ _ _
  have hs : Step.StepInvariant s := WholeRun.stepInvariant_withMem
    (ht.setReg Register.htif_tohost_base none (by simp [Step.invariantReg])) _
  refine
    { pc := ?_
      regs := ?_
      ram := ?_
      code := inst.sourceProgram.decodes
      intact := fun _ _ _ _ _ _ hv => initialByte _ _ _ hv
      inv := hs
      misa := ?_
      htif := Std.ExtDHashMap.get?_insert_self
      pma := ?_
      window := windowFloor inst
      mprv := ?_ }
  · change u.regs.get? Register.PC = _
    simp only [u, t, WholeRun.sailRegs, Step.setReg_get?_ne _ _
      (show Register.htif_tohost_base ≠ Register.PC by decide), Step.setReg_get?_ne _ _
      (show Register.misa ≠ Register.PC by decide), Step.setReg_get?_ne _ _
      (show Register.pma_regions ≠ Register.PC by decide), Step.setReg_get?_ne _ _
      (show Register.minstret_increment ≠ Register.PC by decide), Step.setReg_get?_ne _ _
      (show Register.minstret ≠ Register.PC by decide)]
    change _ = some inst.base.statement.program.entryPc.toBitVec
    rw [(baseFields inst).1]
    exact Std.ExtDHashMap.get?_insert_self
  · intro r hr
    simpa only [State.read, ite_eq_right hr, initialState] using initialRegisters inst r
  · intro k b hb
    apply initialByte
    change ramImage inst.base (inst.base.lowestAddress.toNat + 8 * k.val + b) =
      some ((inst.base.initialRam k >>> (8 * b)).setWidth 8)
    have hk := k.isLt
    simp only [ramImage, ramByteAddress, wordByte, Nat.mul_zero, Nat.add_zero, Nat.add_assoc,
      Nat.add_sub_cancel_left, Nat.le_add_right,
      show (8 * k.val + b) / 8 = k.val by omega, show (8 * k.val + b) % 8 = b by omega,
      hk, and_self, ↓reduceDIte]
  · change u.regs.get? Register.misa = _
    rw [Step.setReg_get?_ne _ _ (by decide : Register.htif_tohost_base ≠ Register.misa)]
    exact Std.ExtDHashMap.get?_insert_self
  · change u.regs.get? Register.pma_regions = _
    rw [Step.setReg_get?_ne _ _ (by decide : Register.htif_tohost_base ≠ Register.pma_regions)]
    change (WholeRun.sailRegs jt entry 0 false).regs.get? Register.pma_regions = _
    unfold WholeRun.sailRegs
    rw [Step.setReg_get?_ne _ _ (by decide : Register.misa ≠ Register.pma_regions)]
    exact Std.ExtDHashMap.get?_insert_self
  · refine ⟨0x1800#64, ?_, by decide⟩
    change u.regs.get? Register.mstatus = _
    rw [Step.setReg_get?_ne _ _ (by decide : Register.htif_tohost_base ≠ Register.mstatus)]
    change (WholeRun.sailRegs jt entry 0 false).regs.get? Register.mstatus = _
    unfold WholeRun.sailRegs
    rw [Step.setReg_get?_ne _ _ (by decide : Register.misa ≠ Register.mstatus),
      Step.setReg_get?_ne _ _ (by decide : Register.pma_regions ≠ Register.mstatus),
      Step.setReg_get?_ne _ _ (by decide : Register.minstret_increment ≠ Register.mstatus),
      Step.setReg_get?_ne _ _ (by decide : Register.minstret ≠ Register.mstatus),
      Step.setReg_get?_ne _ _ (by decide : Register.PC ≠ Register.mstatus)]
    unfold System.systemProject
    rw [System.extDHashMap_get?_insert_of_ne (written := Register.reservation_width)
        (read := Register.mstatus) _ _ (by decide),
      System.extDHashMap_get?_insert_of_ne (written := Register.reservation_addr)
        (read := Register.mstatus) _ _ (by decide),
      System.extDHashMap_get?_insert_of_ne (written := Register.reservation_valid)
        (read := Register.mstatus) _ _ (by decide), Std.ExtDHashMap.get?_insert_self]
    simp only [jt, init_state]
    decide

end BinaryJoltQed.Spec
