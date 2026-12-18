import BinaryJoltQed.Refinement.Store.Sail
import BinaryJoltQed.Refinement.Store
import BinaryJoltQed.Refinement.Load.Execute

/-!
`execute_simulates_store` relates Sail's byte writes to the machine's update of one or two
doublewords. A listed instruction byte is either outside the window, where no write
occurs, or inside a word that the protection hypothesis keeps unchanged.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

noncomputable section

namespace BinaryJoltQed.Rv64i

open private read_transfer from BinaryJoltQed.Refinement.Preservation
open private physical_store execute_of_virtual_write from BinaryJoltQed.Refinement.Store.Sail
open private aligned_access_2 aligned_access_4 aligned_access_8 from BinaryJoltQed.Refinement.Load.Execute

/-- Reading after a store returns the indexed operand byte inside the write and the old
byte everywhere else. -/
private theorem storeMem_get {m : Nat} (s : SailState) (a : Nat) (v : BitVec m) (n p : Nat) :
    (storeMem s a v n).get? p = if a ≤ p ∧ p < a + n then
      some (v.extractLsb' (8 * (p - a)) 8) else s.mem.get? p := by
  induction n with
  | zero => simp [storeMem]
  | succ n ih =>
    rw [storeMem, Std.ExtHashMap.get?_eq_getElem?, Std.ExtHashMap.getElem?_insert,
      ← Std.ExtHashMap.get?_eq_getElem?, ih]
    by_cases h : p = a + n
    · subst p
      simp
    · simp [Ne.symm h, show (a ≤ p ∧ p < a + (n + 1)) ↔ (a ≤ p ∧ p < a + n) by omega]

/-- A byte of the updated word comes from the truncated operand exactly within the store. -/
private theorem store_byte (old v : Word) (off n b : Nat) (hfit : off + n ≤ 8) (hb : b < 8) :
    (storeBytes old v n off >>> (8 * b)).setWidth 8 =
      if off ≤ b ∧ b < off + n then (v.setWidth (8 * n)).extractLsb' (8 * (b - off)) 8
      else (old >>> (8 * b)).setWidth 8 := by
  simpa only [storeBytes, BitVec.setWidth_eq] using
    masked_store_byte old v off n b (by omega) (by omega)

/-- Each byte of the updated pair comes from the source register inside the store
and from the old pair elsewhere. The width bound keeps the source within 64 bits,
and the byte index selects a position in the 128-bit pair. -/
private theorem store_pair_byte (oldPair : BitVec 128) (source : Word)
    (offset width position : Nat) (hWidth : width ≤ 8) (hPosition : position < 16) :
    (storePair oldPair source width offset >>> (8 * position)).setWidth 8 =
      if offset ≤ position ∧ position < offset + width then
        (source.setWidth (8 * width)).extractLsb' (8 * (position - offset)) 8
      else (oldPair >>> (8 * position)).setWidth 8 := by
  exact masked_store_byte oldPair source offset width position (by omega) (by omega)

variable {K : Nat} {prog : Program} {image : Nat → Option (BitVec 8)}
  {w : Window K} {σ τ : State K} {s : SailState}

/-- The machine and Sail agree after a store. The location and execution hypotheses
identify the changed words and place all writes inside the window. Each listed byte in
the window belongs to a preserved code word. Bytes outside it retain their old values. -/
private theorem represents_store (hRep : Represents prog image w σ s)
    (operation : StoreOp) (source base : Reg) (immediate : BitVec 12)
    (first : Fin K) (offset : Nat)
    (hLocation : w.locate (σ.read base + sext immediate) operation.width = some (first, offset))
    (hExecute : exec w (.store operation source base immediate) σ = some τ)
    (hKeep : KeepsWords (CodeWord prog w) σ τ) :
    Represents prog image w { τ with pc := σ.pc }
      { s with
        mem := storeMem s (σ.read base + sext immediate).toNat
          ((σ.read source).setWidth (8 * operation.width)) operation.width } := by
  let address := σ.read base + sext immediate
  let value := σ.read source
  have hWidth : operation.width = 1 ∨ operation.width = 2 ∨ operation.width = 4 ∨
      operation.width = 8 := by cases operation <;> simp [StoreOp.width]
  obtain ⟨hAddress, hOffset, hBound, _⟩ :=
    (locate_spec w address operation.width first offset hWidth).mp hLocation
  have hFrame := store_frame w σ τ operation source base immediate first offset hLocation hExecute
  simp only [exec, hLocation, Option.bind_eq_bind, Option.bind_some] at hExecute
  have hRegisters : τ.regs = σ.regs := by split at hExecute <;> cases hExecute <;> rfl
  have byteAt (position absolute : Nat) (old : BitVec 8)
      (location : w.lowestAddress.toNat + 8 * first.val + position = absolute) :
      (if address.toNat ≤ absolute ∧ absolute < address.toNat + operation.width then
        some ((value.setWidth (8 * operation.width)).extractLsb' (8 * (absolute - address.toNat)) 8)
      else some old) = some (if offset ≤ position ∧ position < offset + operation.width then
        (value.setWidth (8 * operation.width)).extractLsb' (8 * (position - offset)) 8 else old) := by
    simp only [show absolute - address.toNat = position - offset by omega,
      show (address.toNat ≤ absolute ∧ absolute < address.toNat + operation.width) ↔
        (offset ≤ position ∧ position < offset + operation.width) by omega]
    split <;> rfl
  have ram (index : Fin K) (byte : Nat) (hByte : byte < 8) :
      (storeMem s address.toNat (value.setWidth (8 * operation.width)) operation.width).get?
          (w.lowestAddress.toNat + 8 * index.val + byte) =
        some ((τ.ram index >>> (8 * byte)).setWidth 8) := by
    rw [storeMem_get, hRep.ram index byte hByte]
    by_cases hTouched : storeWords first offset operation.width index
    case neg =>
      rw [hFrame index hTouched, ite_eq_right (by unfold storeWords at hTouched; omega)]
    split at hExecute
    · rename_i hContained
      have hFirst : index = first := hTouched.resolve_right (by omega)
      subst index
      cases hExecute
      simp only [ite_true, store_byte _ _ _ _ _ hContained hByte]
      exact byteAt byte _ _ rfl
    · rename_i hCrosses
      cases hExecute
      let updated := storePair (σ.pairAt first) value operation.width offset
      rcases hTouched with hFirst | ⟨_, hNext⟩
      · subst index
        simp only [ite_true]
        change _ = some ((updated.setWidth 64 >>> (8 * byte)).setWidth 8)
        rw [(pair_half_byte updated byte hByte).1]
        unfold updated
        rw [store_pair_byte _ _ _ _ _ (by omega) (by omega), σ.pairAt_low_byte first byte hByte]
        exact byteAt byte _ _ rfl
      · simp only [ite_eq_right (show index ≠ first by omega), ite_eq_left hNext]
        change _ = some ((updated.extractLsb' 64 64 >>> (8 * byte)).setWidth 8)
        rw [(pair_half_byte updated byte hByte).2]
        unfold updated
        rw [store_pair_byte _ _ _ _ _ (by omega) (by omega),
          σ.pairAt_high_byte first index hNext byte hByte]
        exact byteAt (8 + byte) _ _ (by omega)
  refine { pc := hRep.pc, regs := ?_, ram := ram, code := hRep.code, intact := ?_,
           inv := WholeRun.stepInvariant_withMem hRep.inv _, misa := hRep.misa, htif := hRep.htif,
           pma := hRep.pma, window := hRep.window, mprv := ⟨hRep.mprv.value⟩ }
  · intro register hNonzero
    have hRead : State.read { τ with pc := σ.pc } register = σ.read register := by
      simp [State.read, hRegisters]
    rw [hRead]
    exact read_transfer _ _ s _ (fun _ _ => rfl) (hRep.regs register hNonzero)
  · intro pc instr hFetch byte hByte expected hImage
    have hOld := hRep.intact pc instr hFetch byte hByte expected hImage
    change (storeMem s address.toNat (value.setWidth (8 * operation.width)) operation.width).get?
      (pc.toNat + byte) = _
    by_cases hInside : w.lowestAddress.toNat ≤ pc.toNat + byte ∧
        pc.toNat + byte < w.lowestAddress.toNat + 8 * K
    · let relative := pc.toNat + byte - w.lowestAddress.toNat
      let index : Fin K := ⟨relative / 8, by unfold relative; omega⟩
      have hPosition : pc.toNat + byte = w.lowestAddress.toNat + 8 * index.val + relative % 8 :=
        by dsimp [index, relative]; omega
      have hPreserved := hKeep index ⟨pc, instr, hFetch, byte, hByte, by unfold wordHolds; omega⟩
      have hOffsetBound : relative % 8 < 8 := by omega
      rw [hPosition, ram index _ hOffsetBound, hPreserved, ← hRep.ram index _ hOffsetBound,
        ← hPosition, hOld]
    · rw [storeMem_get, ite_eq_right (by omega), hOld]

/-- Sail writes the low bytes of the source register at the effective address. The
instruction match fixes the store width and operands. The bounds and representation
supply physical access permissions. Aligned stores stay within one region because
the widths divide the region boundary. Misaligned stores check each byte separately. -/
private theorem execute_store_run (hRep : Represents prog image w σ s) (operation : StoreOp)
    (rs2 rs1 : Reg) (immediate : BitVec 12) (instructionTree : instruction)
    (hMatch : Matches (.store operation rs2 rs1 immediate) instructionTree)
    (hWidth : operation.width = 1 ∨ operation.width = 2 ∨ operation.width = 4 ∨ operation.width = 8)
    (hLowerBound : w.lowestAddress.toNat ≤ (σ.read rs1 + sext immediate).toNat)
    (hUpperBound : (σ.read rs1 + sext immediate).toNat + operation.width ≤ 2 ^ 64) :
    execute instructionTree s = .ok RETIRE_SUCCESS { s with
      mem := storeMem s (σ.read rs1 + sext immediate).toNat ((σ.read rs2).setWidth (8 * operation.width)) operation.width } := by
  let address := σ.read rs1 + sext immediate
  have hInputBase : 0x40000000 ≤ address.toNat := le_trans hRep.window hLowerBound
  have hInstruction : instructionTree = .STORE (immediate, .Regidx rs2, .Regidx rs1, operation.width) := by
    cases operation <;> simpa [Matches, toRiscv, RiscvInstruction.Matches, StoreOp.width] using hMatch
  subst instructionTree
  by_cases hAligned : (σ.read rs1 + sext immediate).toNat % operation.width = 0
  case neg =>
    have hSplit : operation.width = 2 ∨ operation.width = 4 ∨ operation.width = 8 := by
      rcases hWidth with hByte | hOther
      · simp only [hByte, Nat.mod_one, not_true_eq_false] at hAligned
      · exact hOther
    let value := (σ.read rs2).setWidth (8 * operation.width)
    have hVirtual := vmem_write_of_bytes immediate (.Regidx rs1) operation.width s (σ.read rs1) value
      hSplit ⟨hRep.inv.machine⟩ hRep.mprv (hRep.read rs1) hAligned
    have hResult := hVirtual (by
      intro index
      let location := address + BitVec.ofNat 64 index.val
      let current := { s with mem := storeMem s address.toNat value index.val }
      have hLocation : location.toNat = address.toNat + index.val :=
        toNat_add_small_of_no_ovf address index.val (by unfold address; omega)
      have hLower : 0x40000000 ≤ location.toNat := by omega
      have hWrite := physical_store current location 1 (by simp)
        (value.extractLsb' (8 * index.val) 8) ⟨hRep.inv.machine⟩ ⟨hRep.mprv.value⟩
        (WholeRun.PlatformMemory.byte_permissions current location hRep.pma hLower).2
        (WholeRun.PlatformMemory.not_mmio_io current location 1 hLower hRep.htif).2
      rw [show storeMem current location.toNat (value.extractLsb' (8 * index.val) 8) 1 =
        storeMem s address.toNat value (index.val + 1) by simp [storeMem, current, hLocation]] at hWrite
      exact hWrite)
    simpa only [execute, Int.toNat_natCast] using!
      execute_of_virtual_write s _ rs2 rs1 immediate operation.width _ hWidth (hRep.read rs2) hResult
  have hPermissions : Assumptions.StorePmpOk address operation.width s := by
    by_cases hRegion : address.toNat + operation.width ≤ JoltISA.RAM_START_ADDRESS
    · exact (WholeRun.PlatformMemory.io_checks s address _ hRep.pma hInputBase (by omega) (by omega) hRegion hAligned).2
    · have hRam : JoltISA.RAM_START_ADDRESS ≤ address.toNat := by
        simp only [JoltISA.RAM_START_ADDRESS] at hRegion ⊢
        change address.toNat % operation.width = 0 at hAligned
        rcases hWidth with hSize | hSize | hSize | hSize <;> rw [hSize] at hAligned hRegion <;> omega
      exact (WholeRun.ram_checks s address _ hRep.pma hRam (by omega) (by omega) hUpperBound .AMOSWAP rfl).2.1
  have hAccess : AlignedAccess address operation.width := by
    rcases hWidth with hSize | hSize | hSize | hSize <;> rw [hSize] at hAligned ⊢
    · exact aligned_access_1 _
    · exact aligned_access_2 _ hAligned
    · exact aligned_access_4 _ hAligned
    · exact aligned_access_8 _ hAligned
  have hStore := execute_plain_store s rs2 rs1 immediate operation.width _ _ hWidth (hRep.read rs2) (hRep.read rs1)
    ⟨hRep.inv.machine⟩ hRep.mprv hAccess hPermissions (WholeRun.PlatformMemory.not_mmio_io s address _ hInputBase hRep.htif).2
  simpa only [execute, Int.toNat_natCast] using hStore

/-- Executing any of the four stores simulates the machine update when code words keep
their old values. -/
theorem execute_simulates_store (op : StoreOp) (rs2 rs1 : Reg) (imm : BitVec 12)
    (he : exec w (.store op rs2 rs1 imm) σ = some τ)
    (hk : KeepsWords (CodeWord prog w) σ τ) :
    ExecuteSimulates prog image w σ τ (.store op rs2 rs1 imm) := by
  intro ast s h hm hn
  simp only [exec, Option.bind_eq_bind] at he
  cases hl : w.locate (σ.read rs1 + sext imm) op.width with
  | none => simp [hl] at he
  | some p =>
    obtain ⟨idx, off⟩ := p
    have hw : op.width = 1 ∨ op.width = 2 ∨ op.width = 4 ∨ op.width = 8 := by
      cases op <;> simp [StoreOp.width]
    obtain ⟨ha, hOffset, hBound, _⟩ := (locate_spec w _ _ idx off hw).mp hl
    have := w.fits
    have hPc : τ.pc = σ.pc + 4 := by
      simp only [hl, Option.bind_some] at he
      split at he <;> cases he <;> rfl
    exact ⟨_, execute_store_run h op rs2 rs1 imm ast hm hw (by omega) (by omega),
      represents_store h op rs2 rs1 imm idx off hl he hk, by rw [hPc]; exact hn⟩

end BinaryJoltQed.Rv64i
