import BinaryJoltQed.Hart.Misaligned

/-!
# Misaligned stores in Sail

The pinned Sail model performs a misaligned store as a sequence of one-byte physical writes
at increasing addresses, each starting from the state the previous write left. This file
proves what that means for a store of 2, 4 or 8 bytes: if each one-byte write succeeds and
changes only that byte of memory, the store writes the operand's bytes least significant byte
first. The bytes may lie in different memory regions, for example on both sides of the start
of RAM.

## Main definitions

* `storeMem`: Sail's memory after writing the low bytes of an operand at consecutive addresses.
* `VmemWriteOfBytes`: a misaligned store performs its one-byte writes in increasing address
  order.

## Main results

* `vmem_write_of_bytes`: Sail satisfies `VmemWriteOfBytes`.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions
open virtaddr MemoryAccessType mem_payload

noncomputable section

namespace BinaryJoltQed.Rv64i

open private split_of_misaligned no_alignment_exception from BinaryJoltQed.Hart.Misaligned

/-- `storeMem state address data count` is Sail's byte memory `state.mem` after writing the low
`count` bytes of `data` at addresses `address`, `address + 1`, and so on, in that order: byte
$j$ of `data` goes to address $\mathrm{address} + j$ for $j < \mathrm{count}$. -/
def storeMem {bitCount : Nat} (state : SailState) (address : Nat) (data : BitVec bitCount) :
    Nat → Std.ExtHashMap Nat (BitVec 8)
  | 0 => state.mem
  | index + 1 => (storeMem state address data index).insert (address + index) (data.extractLsb' (8 * index) 8)

/-- A store uses its virtual address as its physical address in machine mode.
Clearing the privilege override prevents translation at a lower privilege level. -/
private theorem translate_store
    (address : BitVec 64) (state : SailState)
    (hMachine : Assumptions.CurPrivilegeMachine state)
    (hOverride : Assumptions.MstatusMprvZero state) :
    translateAddr (Virtaddr address) (Store Data) state =
      .ok (Ok (physaddr.Physaddr address, init_ext_ptw)) state := by
  obtain ⟨status, hStatus, hClear⟩ := hOverride.value
  have hStatusRead := readReg_eq_of_get? Register.mstatus state status hStatus
  have hPrivilegeRead := readReg_eq_of_get? Register.cur_privilege state Privilege.Machine
    hMachine.value
  unfold translateAddr SailME.run Sail.ConcurrencyInterfaceV1.PreSail.PreSailME.run
  simp (config := { decide := true }) [bind, EStateM.bind, pure, EStateM.pure, EStateM.map,
        ExceptT.run, ExceptT.mk, ExceptT.bind, ExceptT.bindCont,
        ExceptT.pure, ExceptT.lift,
        MonadLift.monadLift, liftM, monadLift, Functor.map,
        effectivePrivilege, translationMode, is_shadow_stack_access,
        hStatusRead, hPrivilegeRead, hClear,
        bits_of_virtaddr, BEq.beq]
  rfl

/-- **A misaligned store writes its bytes one at a time, in increasing address order.** Let a
store of the `width`-byte value `value` use base register `baseRegister`, which holds `base`, and
offset `immediate`, so that its address is $\mathrm{base} + \mathrm{immediate}$. Suppose the
address is not a multiple of `width` and, for each $i <$ `width`, the one-byte physical write of
byte $i$ of `value` at the address plus $i$, from the memory with bytes $0, \ldots, i - 1$
already written, succeeds and adds exactly byte $i$ (`storeMem`). Then Sail's virtual write
(`vmem_write`) succeeds and leaves the memory with all `width` bytes written.

The premises are needed as follows. A width of 2, 4 or 8 is a store width that can be
misaligned. Machine privilege with `mstatus.MPRV` clear makes address translation the
identity. The base register read fixes the address. Misalignment makes Sail split the store
into bytes. Each byte write is a separate premise, taken in the state its predecessors left,
because the bytes may lie in different memory regions and Sail performs them in order. -/
def VmemWriteOfBytes : Prop :=
  ∀ (immediate : BitVec 12) (baseRegister : regidx) (width : Nat) (state : SailState)
    (base : BitVec 64) (value : BitVec (8 * width)),
    (width = 2 ∨ width = 4 ∨ width = 8) → Assumptions.CurPrivilegeMachine state →
    Assumptions.MstatusMprvZero state → rX_bits baseRegister state = .ok base state →
    let address := base + sign_extend (m := 64) immediate
    address.toNat % width ≠ 0 →
    (∀ index : Fin width, mem_write_value
      (.Physaddr (address + BitVec.ofNat 64 index.val)) 1 (value.extractLsb' (8 * index.val) 8)
      (Store Data) false false false { state with mem := storeMem state address.toNat value index.val } =
      .ok (Ok true) { state with mem := storeMem state address.toNat value (index.val + 1) }) →
    vmem_write baseRegister (sign_extend (m := 64) immediate) width value (Store Data)
      false false false state = .ok (Ok true) { state with mem := storeMem state address.toNat value width }

/-- Sail performs a misaligned store of 2, 4 or 8 bytes as one-byte writes in increasing
address order. -/
theorem vmem_write_of_bytes : VmemWriteOfBytes := by
  intro immediate baseRegister width state base value hWidth hMachine hOverride hBase
    address hMisaligned hWrite
  have hSplit := split_of_misaligned address width hWidth hMisaligned
  have hTranslate (location : BitVec 64) (memory : Std.ExtHashMap Nat (BitVec 8)) :=
    translate_store location { state with mem := memory } ⟨hMachine.value⟩ ⟨hOverride.value⟩
  have hInitial (location : BitVec 64) := translate_store location state hMachine hOverride
  have hEffective (location : BitVec 64) (current : SailState) :
      mem_write_ea (.Physaddr location) 1 false false false current = .ok (Ok ()) current := by rfl
  have hResult : vmem_write_addr (Virtaddr address) width value (Store Data) false false false state =
      .ok (Ok true) { state with mem := storeMem state address.toNat value width } := by
    unfold vmem_write_addr
    simp only [no_alignment_exception, Bool.false_eq_true, ite_false, hSplit]
    unfold SailME.run Sail.ConcurrencyInterfaceV1.PreSail.PreSailME.run
    rcases hWidth with rfl | rfl | rfl
    all_goals
      simp [Fin.forall_fin_succ, storeMem] at hWrite
      simp [bind, EStateM.bind, pure, EStateM.pure, EStateM.map,
        ExceptT.run, ExceptT.mk, ExceptT.bind, ExceptT.bindCont, ExceptT.pure, ExceptT.lift,
        MonadLift.monadLift, liftM, monadLift, Functor.map, misaligned_order,
        sys_misaligned_order_decreasing, bits_of_virtaddr, LeanRV64D.sail_assert,
        Sail.ConcurrencyInterfaceV1.PreSail.sail_assert, untilFuelM, untilFuelM.go,
        BitVec.addInt, andM, toBool, is_store_conditional,
        Sail.BitVec.extractLsb, BitVec.extractLsb, storeMem, hEffective, hInitial, hTranslate, hWrite]
  unfold address at hResult ⊢
  unfold vmem_write SailME.run Sail.ConcurrencyInterfaceV1.PreSail.PreSailME.run
  simp [bind, EStateM.bind, pure, EStateM.pure, EStateM.map,
    ExceptT.run, ExceptT.mk, ExceptT.bind, ExceptT.bindCont, ExceptT.pure, ExceptT.lift,
    MonadLift.monadLift, liftM, monadLift, Functor.map, ext_data_get_addr, hBase, hResult]

end BinaryJoltQed.Rv64i
