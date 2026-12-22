import BinaryJoltQed.Spec.Proofs.InitialState

/-!
# Sail initialization and code protection at the checked base

The source check ties the listing to both the public rows and the initial RAM
bytes. The memory check identifies the origin used by the program with the
origin used to clip the protected word intervals.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

namespace BinaryJoltQed.Constraints.Run.Epoch1

open BinaryJoltQed.Protocol (ProtectedWord)
open BinaryJoltQed.Protocol.Tables (PublicRows)
open BinaryJoltQed.Run (initialState pc_of_rowIndex)
open BinaryJoltQed.Rv64i (CodeWord Program Reg Represents State Word)
open BinaryJoltQed.Spec (initialDevice initialMemory ramByteAddress ramImage ramWindow wordByte)
open private canonicalFloor from BinaryJoltQed.Spec.Proofs.InitialState
open private valid_before_extent code_interval from BinaryJoltQed.Verifier.CodeCoverage.Proof

variable {cfg : Bytecode.Configuration}

/-- Start the single execution at the program entry with the public RAM image,
empty advice and HTIF disabled.
`crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::entry_pc` -/
private noncomputable def baseSailInit (base : Spec.BaseAdmitted cfg) : SailState :=
  let entry : Word := base.statement.program.entryPc.toBitVec
  let joltState := init_state entry #[] initialDevice ⟨#[], 0⟩
  let registers := Step.setReg (WholeRun.sailRegs joltState entry 0 false)
    Register.htif_tohost_base none
  { registers with mem := initialMemory base }

/-- The canonical advice starts determine the lower bound for the whole window.
`crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::check_public_memory_bounds` -/
private theorem checkedWindow (base : Spec.BaseAdmitted cfg)
    (memory : Spec.checkMemoryBounds base.statement base.logKRam = .ok ()) :
    base.lowestAddress.toNat = base.statement.memoryLayout.lowestAddress ∧
      WholeRun.ioRegion.base.toNat ≤ base.lowestAddress.toNat := by
  have checked : base.lowestAddress.toNat = base.statement.memoryLayout.lowestAddress ∧
      ∃ layout, base.statement.memoryLayout.canonical = .ok layout ∧
        layout.words = base.statement.memoryLayout.words := by
    unfold Spec.checkMemoryBounds at memory
    cases hc : base.statement.memoryLayout.canonical <;>
      simp only [hc, Except.mapError, bind, Except.bind, throw, throwThe,
        MonadExceptOf.throw] at memory
    · cases memory
    split at memory
    · cases memory
    split at memory
    · cases memory
    exact ⟨not_not.mp (by assumption), _, rfl, not_not.mp (by assumption)⟩
  obtain ⟨origin, layout, hc, words⟩ := checked
  have h := canonicalFloor hc
  simp only [Verifier.Transcript.MemoryLayout.words, List.cons.injEq] at words
  refine ⟨origin, ?_⟩
  rw [origin]
  change 2 ^ 30 ≤ _
  unfold Verifier.Transcript.MemoryLayout.lowestAddress at h ⊢
  rw [words.2.2.1, words.2.2.2.2.2.1] at h
  exact h

/-- The platform setup leaves architectural integer registers at their reset values. -/
private theorem resetLookup (base : Spec.BaseAdmitted cfg) (r : Register)
    (h : ¬Step.Overlaid r ∧ Register.htif_tohost_base ≠ r ∧ Register.misa ≠ r ∧
      Register.pma_regions ≠ r ∧ Register.minstret_increment ≠ r ∧ Register.minstret ≠ r ∧
      Register.PC ≠ r) :
    (baseSailInit base).regs.get? r =
      some (initialRegisterValue base.statement.program.entryPc.toBitVec 0 r) := by
  obtain ⟨ho, h₁, h₂, h₃, h₄, h₅, h₆⟩ := h
  simp only [baseSailInit, WholeRun.sailRegs, Step.setReg_get?_ne _ _ h₁,
    Step.setReg_get?_ne _ _ h₂, Step.setReg_get?_ne _ _ h₃, Step.setReg_get?_ne _ _ h₄,
    Step.setReg_get?_ne _ _ h₅, Step.setReg_get?_ne _ _ h₆,
    Step.systemProject_get?_of_not_overlaid _ ho, init_state_register]
  rfl

-- Sail implements x1 through x31 by separate register reads.
set_option maxHeartbeats 800000 in
/-- All integer-register reads return zero in the initial state. -/
private theorem resetRegisters (base : Spec.BaseAdmitted cfg) (r : Reg) :
    rX_bits (.Regidx r) (baseSailInit base) = .ok 0 (baseSailInit base) := by
  simp only [rX_bits, rX, regval_from_reg]
  split <;> simp only [bind, EStateM.bind, pure, EStateM.pure]
  · rfl
  all_goals
    rw [readReg_eq_of_get? _ (baseSailInit base) _ (resetLookup base _
      (by unfold Step.Overlaid; decide))]
    rfl

private theorem representsBase (base : Spec.BaseAdmitted cfg) (src : Program)
    (listed : Spec.SourceProgram cfg base src)
    (floor : WholeRun.ioRegion.base.toNat ≤ base.lowestAddress.toNat) :
    Represents src (ramImage base) (ramWindow cfg base)
      (initialState base.pub) (baseSailInit base) := by
  let entry := base.statement.program.entryPc.toBitVec
  let mem := initialMemory base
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
      code := listed.decodes
      intact := fun _ _ _ _ _ _ hv => (Spec.initialMemory_get? base _).trans hv
      inv := hs
      misa := ?_
      htif := Std.ExtDHashMap.get?_insert_self
      pma := ?_
      window := floor
      mprv := ?_ }
  · change u.regs.get? Register.PC = _
    simp only [u, t, WholeRun.sailRegs, Step.setReg_get?_ne _ _
      (show Register.htif_tohost_base ≠ Register.PC by decide), Step.setReg_get?_ne _ _
      (show Register.misa ≠ Register.PC by decide), Step.setReg_get?_ne _ _
      (show Register.pma_regions ≠ Register.PC by decide), Step.setReg_get?_ne _ _
      (show Register.minstret_increment ≠ Register.PC by decide), Step.setReg_get?_ne _ _
      (show Register.minstret ≠ Register.PC by decide)]
    change _ = some base.statement.program.entryPc.toBitVec
    exact Std.ExtDHashMap.get?_insert_self
  · intro r hr
    simpa only [State.read, ite_eq_right hr, initialState] using resetRegisters base r
  · intro k b hb
    change (initialMemory base).get? (base.lowestAddress.toNat + 8 * k.val + b) =
      some ((base.initialRam k >>> (8 * b)).setWidth 8)
    rw [Spec.initialMemory_get?]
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

/-- The checked listing supplies the bytes at reset and a valid row below the
code extent for every listed instruction. Protection covers each word holding
any of its four bytes.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::draw`,
`crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::check_finish` -/
theorem startAndCodeOfBase (b : Spec.BaseAdmitted cfg) (src : Program)
    (listed : Spec.SourceProgram cfg b src)
    (memory : Spec.checkMemoryBounds b.statement b.logKRam = .ok ()) :
    Represents src (Spec.ramImage b) (Spec.ramWindow cfg b)
      (Run.initialState b.pub) (baseSailInit b) ∧
    ∀ k, CodeWord src (Spec.ramWindow cfg b) k → ProtectedWord b.protectedWords k := by
  obtain ⟨origin, floor⟩ := checkedWindow b memory
  refine ⟨representsBase b src listed floor, ?_⟩
  rintro word ⟨pc, i, hi, byte, hb, hw⟩
  obtain ⟨k, _, hk, _, stored⟩ := listed.lowers pc i hi
  let program := b.statement.program
  have size : program.rows.flags.size = 2 ^ b.logKBytecode :=
    program.sized.2.2.2.2.2.2.2.2.2
  have he := valid_before_extent program.rows k.val (by rw [size]; exact k.isLt) stored.valid
  have aperture : b.pub.PcRangeFits := ⟨program.pcRange.aligned, program.pcRange.fits⟩
  have hfit := aperture.fits
  have hpc : pc.toNat = program.pcBase.toNat + 4 * k.val := by
    rw [← pc_of_rowIndex aperture hk, PublicRows.pc, BitVec.toNat_add, BitVec.toNat_ofNat,
      Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega)]
    rfl
  refine code_interval _ _ _ _ b.protectedOf word (pc.toNat + byte) ?_ ?_ ?_
  · change program.pcBase.toNat ≤ _
    omega
  · change _ < program.pcBase.toNat + 4 * program.rows.extent
    omega
  · rw [← origin]
    exact hw

end BinaryJoltQed.Constraints.Run.Epoch1
