import BinaryJoltQed.Hart.MisalignedStore
import BinaryJoltQed.Machine

/-!
Sail's plain stores in machine mode. With MPRV clear, a permitted aligned store outside
MMIO writes consecutive bytes in little-endian order and leaves the registers unchanged.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions
open virtaddr MemoryAccessType mem_payload

noncomputable section

namespace BinaryJoltQed.Rv64i

open private translate_store from BinaryJoltQed.Hart.MisalignedStore

/-- Sail's physical RAM write inserts one byte at a time for each RV64I width. -/
private theorem plain_ram (s : SailState) (a : Word) (n : Nat)
    (hw : n = 1 ∨ n = 2 ∨ n = 4 ∨ n = 8) (x : BitVec (8 * n)) :
    LeanRV64D.Functions.write_ram .Write_plain (.Physaddr a) n x default_meta s =
      .ok true { s with mem := storeMem s a.toNat x n } := by
  rcases hw with rfl | rfl | rfl | rfl <;> rfl

/-- A permitted physical store outside MMIO takes the plain RAM path. -/
private theorem physical_store (s : SailState) (a : Word) (n : Nat)
    (hw : n = 1 ∨ n = 2 ∨ n = 4 ∨ n = 8) (x : BitVec (8 * n))
    (hp : Assumptions.CurPrivilegeMachine s) (hm : Assumptions.MstatusMprvZero s)
    (hok : Assumptions.StorePmpOk a n s)
    (hio : within_mmio_writable (.Physaddr a) n s = .ok false s) :
    mem_write_value (.Physaddr a) n x (Store Data) false false false s =
      .ok (Ok true) { s with mem := storeMem s a.toNat x n } := by
  obtain ⟨m, hr, hz⟩ := hm.value
  have hms := readReg_eq Register.mstatus s m hr
  have hpriv := readReg_eq Register.cur_privilege s Privilege.Machine hp.value
  unfold mem_write_value mem_write_value_meta
  simp only [bind, EStateM.bind, hms, hpriv]
  unfold effectivePrivilege
  simp (config := { decide := true }) only [hz, bne, BEq.beq]
  unfold mem_write_value_priv_meta checked_mem_write
  simp only [Bool.false_or, Bool.false_and, Bool.false_eq_true, ite_false, bind, EStateM.bind,
    pure, EStateM.pure, hok, hio, write_kind_of_flags, plain_ram s a n hw x]

/-- An aligned plain virtual store translates once and writes the entire operand. -/
private theorem virtual_store (s : SailState) (a : Word) (n : Nat)
    (hn : 0 < n) (x : BitVec (8 * n)) (t : SailState)
    (hp : Assumptions.CurPrivilegeMachine s) (hm : Assumptions.MstatusMprvZero s)
    (ha : AlignedAccess a n)
    (hw : mem_write_value (.Physaddr a) n x (Store Data) false false false s =
      .ok (Ok true) t) :
    vmem_write_addr (Virtaddr a) n x (Store Data) false false false s = .ok (Ok true) t := by
  have hea : mem_write_ea (.Physaddr a) n false false false s = .ok (Ok ()) s := by rfl
  have hdata : BitVec.setWidth (8 * n)
      (Sail.BitVec.extractLsb x (8 * (n : Int) - 1).toNat (0 * (n : Int)).toNat) = x := by
    unfold Sail.BitVec.extractLsb BitVec.extractLsb
    rw [show (8 * (n : Int) - 1).toNat - (0 * (n : Int)).toNat + 1 = 8 * n by omega]
    simp
  unfold vmem_write_addr
  simp only [ha.misalign, Bool.false_eq_true, ite_false]
  unfold SailME.run Sail.ConcurrencyInterfaceV1.PreSail.PreSailME.run
  simp [bind, EStateM.bind, pure, EStateM.pure, EStateM.map,
    ExceptT.run, ExceptT.mk, ExceptT.bind, ExceptT.bindCont, ExceptT.pure, ExceptT.lift,
    MonadLift.monadLift, liftM, monadLift, Functor.map, andM, toBool,
    misaligned_order, sys_misaligned_order_decreasing, bits_of_virtaddr,
    LeanRV64D.sail_assert, Sail.ConcurrencyInterfaceV1.PreSail.sail_assert,
    untilFuelM, untilFuelM.go, BitVec.addInt, ha.split, translate_store a s hp hm,
    is_store_conditional, hea, hdata, hw]

/-- A successful virtual write retires the store. The width bound makes the source
register large enough, and the register read supplies the operand to truncate. -/
private theorem execute_of_virtual_write (state successor : SailState) (source base : Reg)
    (immediate : BitVec 12) (width : Nat) (value : Word)
    (hWidth : width = 1 ∨ width = 2 ∨ width = 4 ∨ width = 8)
    (hSource : rX_bits (.Regidx source) state = .ok value state)
    (hWrite : vmem_write (.Regidx base) (sext immediate) width (value.setWidth (8 * width))
      (Store Data) false false false state = .ok (Ok true) successor) :
    execute_STORE immediate (.Regidx source) (.Regidx base) width state =
      .ok RETIRE_SUCCESS successor := by
  have hle : (width ≤b LeanRV64D.Functions.xlen_bytes) = true := by
    apply decide_eq_true
    unfold LeanRV64D.Functions.xlen_bytes
    omega
  have hdata : BitVec.setWidth (8 * width)
      (Sail.BitVec.extractLsb value ((width : Int) * 8 - 1).toNat 0) = value.setWidth (8 * width) := by
    unfold Sail.BitVec.extractLsb BitVec.extractLsb
    rw [show ((width : Int) * 8 - 1).toNat - 0 + 1 = 8 * width by omega]
    simp [← BitVec.setWidth_eq_extractLsb' (show 8 * width ≤ 64 by omega)]
  unfold execute_STORE
  simp only [bind, EStateM.bind, pure, EStateM.pure, LeanRV64D.sail_assert,
    Sail.ConcurrencyInterfaceV1.PreSail.sail_assert, hle, ite_true, hSource]
  change (EStateM.bind (vmem_write (.Regidx base) (sext immediate) width _ (Store Data)
    false false false) _) state = _
  simp only [EStateM.bind, hdata, hWrite, EStateM.pure]

/-- The two register reads supply the base address and the low `n` bytes of the stored value. -/
theorem execute_plain_store (s : SailState) (rs2 rs1 : Reg) (imm : BitVec 12) (n : Nat)
    (v base : Word) (hw : n = 1 ∨ n = 2 ∨ n = 4 ∨ n = 8)
    (hv : rX_bits (.Regidx rs2) s = .ok v s)
    (hb : rX_bits (.Regidx rs1) s = .ok base s)
    (hp : Assumptions.CurPrivilegeMachine s) (hm : Assumptions.MstatusMprvZero s)
    (ha : AlignedAccess (base + sext imm) n)
    (hok : Assumptions.StorePmpOk (base + sext imm) n s)
    (hio : within_mmio_writable (.Physaddr (base + sext imm)) n s = .ok false s) :
    execute_STORE imm (.Regidx rs2) (.Regidx rs1) n s =
      .ok RETIRE_SUCCESS { s with
        mem := storeMem s (base + sext imm).toNat (v.setWidth (8 * n)) n } := by
  have haddr := virtual_store s _ n (by omega) _ _ hp hm ha
    (physical_store s _ n hw (v.setWidth (8 * n)) hp hm hok hio)
  have hmem : vmem_write (.Regidx rs1) (sext imm) n (v.setWidth (8 * n)) (Store Data)
      false false false s = .ok (Ok true) { s with
        mem := storeMem s (base + sext imm).toNat (v.setWidth (8 * n)) n } := by
    unfold vmem_write SailME.run Sail.ConcurrencyInterfaceV1.PreSail.PreSailME.run
    simp [bind, EStateM.bind, pure, EStateM.pure, EStateM.map,
      ExceptT.run, ExceptT.mk, ExceptT.bind, ExceptT.bindCont, ExceptT.pure, ExceptT.lift,
      MonadLift.monadLift, liftM, monadLift, Functor.map, ext_data_get_addr, hb, haddr]
  exact execute_of_virtual_write s _ rs2 rs1 imm n v hw hv hmem

end BinaryJoltQed.Rv64i
