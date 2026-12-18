import BinaryJoltQed.Refinement.Instructions
import BinaryJoltQed.Hart.Init

/-!
`CodeAt`, `CodeIntact`, `Represents`, `StaysInside`, `Represents.read` and
`represents_satisfiable`.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

noncomputable section

namespace BinaryJoltQed.Rv64i

variable {K : Nat}

def CodeAt (image : Nat → Option (BitVec 8)) (pc : Word) (i : Instr) : Prop :=
  ∃ b0 b1 b2 b3 : BitVec 8,
    image pc.toNat = some b0 ∧ image (pc.toNat + 1) = some b1 ∧
    image (pc.toNat + 2) = some b2 ∧ image (pc.toNat + 3) = some b3 ∧
    (b1 ++ b0 : BitVec 16).extractLsb 1 0 = 0b11#2 ∧
    SourceDecodes (b3 ++ b2 ++ (b1 ++ b0)) i ∧
    JoltISA.RAM_START_ADDRESS ≤ pc.toNat ∧ pc.toNat + 4 ≤ 2 ^ 64

def CodeIntact (prog : Program) (image : Nat → Option (BitVec 8)) (s : SailState) : Prop :=
  ∀ pc i, prog pc = some i → ∀ b < 4, ∀ v,
    image (pc.toNat + b) = some v → s.mem.get? (pc.toNat + b) = some v

/-- No field requires `prog σ.pc` to be `some` or `σ.pc` to be aligned: `code` and `intact`
constrain only listed instructions. `Run.SailExtractSound` assumes
`Represents` of its initial Sail state `s₀`, which makes each field, `mprv` included, a premise
about `s₀`. -/
structure Represents (prog : Program) (image : Nat → Option (BitVec 8))
    (w : Window K) (σ : State K) (s : SailState) : Prop where
  /-- The architectural PC is the machine PC. -/
  pc : s.regs.get? Register.PC = some σ.pc
  /-- Nonzero integer-register reads agree. -/
  regs : ∀ r : Reg, r ≠ 0 → rX_bits (.Regidx r) s = .ok (σ.read r) s
  /-- Every byte of the machine window is present and agrees. -/
  ram : ∀ k : Fin K, ∀ b : Nat, b < 8 →
    s.mem.get? (w.lowestAddress.toNat + 8 * k.val + b) =
      some (((σ.ram k) >>> (8 * b)).setWidth 8)
  /-- The source image encodes every listed instruction. -/
  code : ∀ pc i, prog pc = some i → CodeAt image pc i
  /-- Sail retains the image bytes at the listed instructions. -/
  intact : CodeIntact prog image s
  inv : Step.StepInvariant s
  misa : s.regs.get? Register.misa = some Decode.resetMisa
  htif : s.regs.get? Register.htif_tohost_base = some none
  pma : s.regs.get? Register.pma_regions = some WholeRun.platformPma
  window : WholeRun.ioRegion.base.toNat ≤ w.lowestAddress.toNat
  /-- With MPRV set, `effectivePrivilege` takes the privilege of a data access from MPP, and
  `privLevel_bits_forwards` reaches `internal_error` for the reserved MPP value `0b10`. The field is
  a premise of `Run.SailExtractSound` about the initial state. `System.systemProject` sets `mstatus`
  to v39 OR `0x1800`, which keeps v39's MPRV bit: for v39 = `0x20000` MPRV is set. The state of
  `represents_satisfiable` has all virtual registers zero and `mstatus = 0x1800`. The lemmas in
  `Refinement/Preservation.lean` carry the field to the successor state with
  `mstatusMprvZero_of_get?`. -/
  mprv : Assumptions.MstatusMprvZero s

def StaysInside (prog : Program) (w : Window K) (σ : State K) (i : Instr) : Prop :=
  ∃ τ, exec w i σ = some τ ∧ (prog τ.pc).isSome

/-- `rX_bits (.Regidx r) s = .ok (σ.read r) s` for every `r`, including 0. -/
theorem Represents.read {prog : Program} {image : Nat → Option (BitVec 8)}
    {w : Window K} {σ : State K} {s : SailState}
    (h : Represents prog image w σ s) (r : Reg) : rX_bits (.Regidx r) s = .ok (σ.read r) s := by
  by_cases hr : r = 0
  · subst r
    simpa only [read_zero, show (0#64) = (0 : Word) from by decide] using
      rX_bits_regidx_zero s
  · exact h.regs r hr

/-- Sail's low-word extraction is core truncation to 32 bits. -/
theorem sail_low_word (a : Word) : Sail.BitVec.extractLsb a 31 0 = a.setWidth 32 :=
  (BitVec.setWidth_eq_extractLsb' (by decide)).symm

/-- The two instruction words in the witness's ELF image, in memory order. -/
private def exampleImage : List (Nat × BitVec 8) :=
  [(0x80000000, 0x93), (0x80000001, 0), (0x80000002, 0x10), (0x80000003, 0),
    (0x80000004, 0x5B), (0x80000005, 0x30), (0x80000006, 0), (0x80000007, 0)]

/-- For `prog` with ADDI x1, x0, 1 at `0x80000000` and `jolt.success` at `0x80000004`:
`MemoryLayout.new config = some layout`, `layout.max_ram_k? = some K`, and a window `w` at
`layout.get_lowest_address = 0x7FFFFFF8` has `image`, `σ` with `σ.pc = 0x80000000` and `s` with
`Represents prog image w σ s`. The proof takes `s` to be `WholeRun.sailRegs` of `init_state` with
empty RAM, with `htif_tohost_base` set to `none` and its memory replaced by a map that holds every
byte of the window's words. -/
theorem represents_satisfiable :
    let config : MemoryConfig := ⟨0, 0, 0, 0, 0, 0, some 8⟩
    let prog : Program := fun pc =>
      if pc = 0x80000000 then some (.opImm .addi 1 0 1)
      else if pc = 0x80000004 then some .success else none
    ∃ layout, MemoryLayout.new config = some layout ∧
      ∃ K, layout.max_ram_k? = some K ∧
        ∃ w : Window K, w.lowestAddress = layout.get_lowest_address ∧ w.lowestAddress = 0x7FFFFFF8 ∧
          ∃ image σ s, σ.pc = 0x80000000 ∧ Represents prog image w σ s := by
  intro config prog
  let layout := (MemoryLayout.new config).get (by decide +kernel)
  have built : MemoryLayout.new config = some layout := by decide +kernel
  let hasSize : layout.max_ram_k?.isSome := by decide +kernel
  let K := layout.max_ram_k?.get hasSize
  have sized : layout.max_ram_k? = some K := (Option.some_get hasSize).symm
  let w : Window K := ⟨layout.get_lowest_address, by decide +kernel, by decide +kernel, false⟩
  have hlow : w.lowestAddress = 0x7FFFFFF8 := by decide +kernel
  let word (k : Nat) : Word := if k = 1 then 0x0000305B00100093 else 0
  let byte (j : Nat) : BitVec 8 := (word (j / 8) >>> (8 * (j % 8))).setWidth 8
  let backing := (List.range (8 * K)).map (fun j => (w.lowestAddress.toNat + j, byte j))
  let mem := (∅ : Std.ExtHashMap Nat (BitVec 8)).insertMany backing
  have byteAt (j : Nat) (hj : j < 8 * K) :
      mem.get? (w.lowestAddress.toNat + j) = some (byte j) := by
    rw [Std.ExtHashMap.get?_eq_getElem?]
    apply Std.ExtHashMap.getElem?_insertMany_list_of_mem (BEq.rfl : _ == _)
    · apply List.pairwise_map.mpr
      refine List.pairwise_lt_range.imp ?_
      intro a b hab
      simp only [beq_eq_false_iff_ne]
      omega
    · exact List.mem_map.mpr ⟨j, List.mem_range.mpr hj, rfl⟩
  let device : JoltDevice := ⟨false, layout⟩
  let tape : JoltAdviceTape := ⟨#[], 0⟩
  let jt := init_state 0x80000000 #[] device tape
  let t := WholeRun.sailRegs jt 0x80000000 0 false
  let u := Step.setReg t Register.htif_tohost_base none
  let s : SailState := { u with mem := mem }
  have ht : Step.StepInvariant t :=
    WholeRun.stepInvariant_sailRegs jt (WholeRun.stepInvariant_init_state _ _ _ _) _ _ _
  have hs : Step.StepInvariant s := WholeRun.stepInvariant_withMem
    (ht.setReg Register.htif_tohost_base none (by simp [Step.invariantReg])) _
  have hread (r : Reg) : ∃ v, rX_bits (.Regidx r) s = .ok v s :=
    (readable_of_present s
      (fun R => Option.isSome_iff_exists.mpr (hs.present R).exists_value) (.Regidx r)).exists_value
  let image : Nat → Option (BitVec 8) := fun a =>
    exampleImage.findSomeRev? (fun (address, byte) => if address == a then some byte else none)
  let σ : State K := ⟨0x80000000, fun r => Classical.choose (hread r), fun k => word k.val⟩
  have listed (pc : Word) (i : Instr) (hi : prog pc = some i) :
      (pc = 0x80000000 ∧ i = .opImm .addi 1 0 1) ∨
        (pc = 0x80000004 ∧ i = .success) := by
    dsimp only [prog] at hi
    split at hi
    · cases hi
      exact Or.inl ⟨by assumption, rfl⟩
    · split at hi
      · cases hi
        exact Or.inr ⟨by assumption, rfl⟩
      · cases hi
  refine ⟨layout, built, K, sized, w, rfl, hlow, image, σ, s, rfl, ?_⟩
  refine
    { pc := ?_
      regs := ?_
      ram := ?_
      code := ?_
      intact := ?_
      inv := hs
      misa := ?_
      htif := Std.ExtDHashMap.get?_insert_self
      pma := ?_
      window := new_lowest_address_ge_half_ram config layout built
      mprv := ?_ }
  · change u.regs.get? Register.PC = _
    simp only [u, t, WholeRun.sailRegs, Step.setReg_get?_ne _ _
      (show Register.htif_tohost_base ≠ Register.PC by decide), Step.setReg_get?_ne _ _
      (show Register.misa ≠ Register.PC by decide), Step.setReg_get?_ne _ _
      (show Register.pma_regions ≠ Register.PC by decide), Step.setReg_get?_ne _ _
      (show Register.minstret_increment ≠ Register.PC by decide), Step.setReg_get?_ne _ _
      (show Register.minstret ≠ Register.PC by decide)]
    exact Std.ExtDHashMap.get?_insert_self
  · intro r hr
    simpa only [σ, State.read, ite_eq_right hr] using Classical.choose_spec (hread r)
  · intro k b hb
    have hk := k.isLt
    simpa only [Nat.add_assoc, byte,
      show (8 * k.val + b) / 8 = k.val by omega,
      show (8 * k.val + b) % 8 = b by omega] using byteAt (8 * k.val + b) (by omega)
  · intro pc i hi
    rcases listed pc i hi with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · exact ⟨0x93, 0, 0x10, 0, rfl, rfl, rfl, rfl, rfl,
        ⟨.ADDI (.Regidx 1) (.Regidx 0) 1, rfl, rfl⟩, by decide, by decide⟩
    · exact ⟨0x5B, 0x30, 0, 0, rfl, rfl, rfl, rfl, rfl, rfl, by decide, by decide⟩
  · intro pc i hi b hb v hv
    change mem.get? (pc.toNat + b) = some v
    have hK : K = 32 := by decide +kernel
    have hprefix : 16 ≤ 8 * K := by rw [hK]; decide
    rcases listed pc i hi with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · have addr : (0x80000000 : Word).toNat = w.lowestAddress.toNat + 8 := by
        rw [hlow]
        decide +kernel
      have hbyte : image ((0x80000000 : Word).toNat + b) = some (byte (8 + b)) := by
        interval_cases b <;> decide +kernel
      rw [addr, Nat.add_assoc, byteAt (8 + b) (by omega)]
      exact hbyte.symm.trans hv
    · have addr : (0x80000004 : Word).toNat = w.lowestAddress.toNat + 12 := by
        rw [hlow]
        decide +kernel
      have hbyte : image ((0x80000004 : Word).toNat + b) = some (byte (12 + b)) := by
        interval_cases b <;> decide +kernel
      rw [addr, Nat.add_assoc, byteAt (12 + b) (by omega)]
      exact hbyte.symm.trans hv
  · change u.regs.get? Register.misa = _
    rw [Step.setReg_get?_ne _ _ (by decide : Register.htif_tohost_base ≠ Register.misa)]
    exact Std.ExtDHashMap.get?_insert_self
  · change u.regs.get? Register.pma_regions = _
    rw [Step.setReg_get?_ne _ _ (by decide : Register.htif_tohost_base ≠ Register.pma_regions)]
    change (WholeRun.sailRegs jt 0x80000000 0 false).regs.get? Register.pma_regions = _
    unfold WholeRun.sailRegs
    rw [Step.setReg_get?_ne _ _ (by decide : Register.misa ≠ Register.pma_regions)]
    exact Std.ExtDHashMap.get?_insert_self
  · refine ⟨0x1800#64, ?_, by decide⟩
    change u.regs.get? Register.mstatus = _
    rw [Step.setReg_get?_ne _ _ (by decide : Register.htif_tohost_base ≠ Register.mstatus)]
    change (WholeRun.sailRegs jt 0x80000000 0 false).regs.get? Register.mstatus = _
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

end BinaryJoltQed.Rv64i
