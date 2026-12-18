import BinaryJoltQed.Hart.Platform

/-!
# Misaligned loads in Sail

The pinned Sail model allows misaligned loads and stores and performs each one as a sequence
of one-byte physical accesses at increasing addresses. This file proves what that means for a
load of 2, 4 or 8 bytes: if each one-byte read succeeds, the load returns the bytes assembled
least significant byte first. The bytes may lie in different memory regions, for example on
both sides of the start of RAM.

## Main definitions

* `leBytes`: the little-endian value of a sequence of bytes.
* `VmemReadOfBytes`: a misaligned load returns the little-endian value of its one-byte reads.

## Main results

* `vmem_read_of_bytes`: Sail satisfies `VmemReadOfBytes`.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions
open virtaddr MemoryAccessType mem_payload

noncomputable section

namespace WholeRun.PlatformMemory

/-- Assemble the first `count` bytes in increasing order of significance. The bound
ensures that every index refers to an input byte. Unfilled bits remain zero. -/
private def assemblePrefix {width : Nat} (bytes : Fin width → BitVec 8) :
    (count : Nat) → count ≤ width → BitVec (8 * width)
  | 0, _ => 0
  | count + 1, hBound => Sail.BitVec.updateSubrange' (assemblePrefix bytes count (by omega))
      (8 * count) 8 (bytes ⟨count, hBound⟩)

/-- The little-endian value of `width` bytes: byte $i$ of the result (bits $8i$ to $8i + 7$)
is `bytes i`. -/
def leBytes {width : Nat} (bytes : Fin width → BitVec 8) : BitVec (8 * width) :=
  assemblePrefix bytes width le_rfl

/-- Assembling the low bytes of a 64-bit operand recovers its truncation to the
requested width. The prefix invariant only concerns bits already filled. -/
private theorem assemble_load_bytes (value : BitVec 64) (width : Nat) :
    leBytes (fun index : Fin width => (value >>> (8 * index.val)).setWidth 8) =
      value.setWidth (8 * width) := by
  let bytes := fun index : Fin width => (value >>> (8 * index.val)).setWidth 8
  have hPrefix (count : Nat) (hBound : count ≤ width) (bit : Nat) (hBit : bit < 8 * count) :
      (assemblePrefix bytes count hBound).getLsbD bit = value.getLsbD bit := by
    induction count with
    | zero => omega
    | succ count inductionHypothesis =>
      rw [assemblePrefix]
      simp only [Sail.BitVec.updateSubrange', BitVec.zeroExtend, BitVec.getLsbD_or,
        BitVec.getLsbD_and, BitVec.getLsbD_not, BitVec.getLsbD_shiftLeft,
        BitVec.getLsbD_setWidth, BitVec.getLsbD_allOnes, bytes, BitVec.getLsbD_ushiftRight]
      by_cases hEarlier : bit < 8 * count
      · simp [hEarlier, show bit < 8 * width by omega]
        exact inductionHypothesis (by omega) hEarlier
      · simp [hEarlier, show bit < 8 * width by omega, show bit - 8 * count < 8 by omega,
          show bit - 8 * count < 8 * width by omega, show 8 * count + (bit - 8 * count) = bit by omega]
  apply BitVec.eq_of_getLsbD_eq
  intro bit hBit
  rw [BitVec.getLsbD_setWidth, decide_eq_true hBit, Bool.true_and]
  exact hPrefix width le_rfl bit hBit

/-- **A misaligned load reads its bytes one at a time.** Let a load of `width` bytes use base
register `baseRegister`, which holds `base`, and offset `immediate`, so that its address is
$\mathrm{base} + \mathrm{immediate}$. If the address is not a multiple of `width` and the
one-byte physical read at the address plus $i$ returns `bytes i` without changing the state,
for each $i <$ `width`, then Sail's virtual read (`vmem_read`) returns `leBytes bytes` without
changing the state.

The premises are needed as follows. A width of 2, 4 or 8 is a load width that can be
misaligned; it also excludes the empty load, for which the misalignment premise
($x \bmod 0 = x$) would hold and the byte premise would say nothing. Machine privilege with
`mstatus.MPRV` clear makes address translation the identity, so each virtual byte address is
the physical one. The base register read fixes the address. Misalignment makes Sail split the
load into bytes; an aligned load is one physical read (`vmem_read_of_mem_read`). Each byte read
is a separate premise because the bytes may lie in different memory regions. -/
def VmemReadOfBytes : Prop :=
  ∀ (immediate : BitVec 12) (baseRegister : regidx) (width : Nat) (state : SailState)
    (base : BitVec 64) (bytes : Fin width → BitVec 8),
    (width = 2 ∨ width = 4 ∨ width = 8) → Assumptions.CurPrivilegeMachine state →
    Assumptions.MstatusMprvZero state → rX_bits baseRegister state = .ok base state →
    (base + sign_extend (m := 64) immediate).toNat % width ≠ 0 →
    (∀ index : Fin width, mem_read (Load Data)
      (.Physaddr (base + sign_extend (m := 64) immediate + BitVec.ofNat 64 index.val)) 1
      false false false state = .ok (Ok (bytes index)) state) →
    vmem_read baseRegister (sign_extend (m := 64) immediate) width (Load Data) false false false state =
      .ok (Ok (leBytes bytes)) state

/-- Sail splits a misaligned scalar access into bytes. The supported widths exceed one,
the largest span that the platform can access at once without natural alignment. -/
private theorem split_of_misaligned (address : BitVec 64) (width : Nat)
    (hWidth : width = 2 ∨ width = 4 ∨ width = 8) (hMisaligned : address.toNat % width ≠ 0) :
    split_misaligned (Virtaddr address) width = (pure (width, 1) : SailM (Int × Int)) := by
  rcases hWidth with rfl | rfl | rfl <;>
    simp [split_misaligned, is_aligned_vaddr, Sail.BitVec.toNatInt, Int.tmod,
      allowed_misaligned, sys_misaligned_allowed_within_exp, sys_misaligned_byte_by_byte] <;>
    intro hAligned <;> omega

/-- The platform enables misaligned data accesses. Plain loads and stores do not
request the stricter alignment check for atomic operations. -/
private theorem no_alignment_exception (address : BitVec 64) (width : Nat) :
    access_causes_misaligned_exception (Virtaddr address) width false = false := by
  simp [access_causes_misaligned_exception, plat_enable_misaligned_access, LeanRV64D.Functions.not]

/-- Sail performs a misaligned load of 2, 4 or 8 bytes as one-byte reads and returns their
little-endian value. -/
theorem vmem_read_of_bytes : VmemReadOfBytes := by
  intro immediate baseRegister width state base bytes hWidth hMachine hOverride hBase
    hMisaligned hRead
  let address := base + sign_extend (m := 64) immediate
  have hSplit := split_of_misaligned address width hWidth hMisaligned
  have hTranslate (location : BitVec 64) :=
    translateAddr_load_data_of_machine_mprv_zero location state hMachine hOverride
  have hResult : vmem_read_addr (Virtaddr address) (sign_extend (m := 64) immediate) width
      (Load Data) false false false state = .ok (Ok (leBytes bytes)) state := by
    unfold vmem_read_addr
    simp only [no_alignment_exception, Bool.false_eq_true, ite_false, hSplit]
    unfold SailME.run Sail.ConcurrencyInterfaceV1.PreSail.PreSailME.run
    change ∀ index : Fin width, mem_read (Load Data) (.Physaddr (address + BitVec.ofNat 64 index.val))
      1 false false false state = .ok (Ok (bytes index)) state at hRead
    rcases hWidth with rfl | rfl | rfl
    all_goals
      simp [Fin.forall_fin_succ] at hRead
      simp [bind, EStateM.bind, pure, EStateM.pure, EStateM.map,
        ExceptT.run, ExceptT.mk, ExceptT.bind, ExceptT.bindCont, ExceptT.pure, ExceptT.lift,
        MonadLift.monadLift, liftM, monadLift, Functor.map, misaligned_order,
        sys_misaligned_order_decreasing, bits_of_virtaddr, LeanRV64D.sail_assert,
        Sail.ConcurrencyInterfaceV1.PreSail.sail_assert, untilFuelM, untilFuelM.go,
        zeros, BitVec.zero, BitVec.addInt, hTranslate, hRead]
      rfl
  unfold address at hResult
  unfold vmem_read SailME.run Sail.ConcurrencyInterfaceV1.PreSail.PreSailME.run
  simp [bind, EStateM.bind, pure, EStateM.pure, EStateM.map,
    ExceptT.run, ExceptT.mk, ExceptT.bind, ExceptT.bindCont, ExceptT.pure, ExceptT.lift,
    MonadLift.monadLift, liftM, monadLift, Functor.map, ext_data_get_addr, hBase, hResult]

end WholeRun.PlatformMemory
