import BinaryJoltQed.Refinement.Simulation
import BinaryJoltQed.Hart.Misaligned

/-!
`execute_load_run` and `execute_simulates_load`, for the loads LB, LH, LW, LD, LBU, LHU and LWU
(`Instr.load`). An aligned load is one physical read in Sail. A misaligned load is one read
per byte (`Hart/Misaligned.lean`), and its bytes may span two doublewords and lie on both sides
of the start of RAM.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

noncomputable section

namespace BinaryJoltQed.Rv64i

variable {K : Nat} {prog : Program} {image : Nat → Option (BitVec 8)}
  {w : Window K} {σ τ : State K} {s : SailState}

/-! ### Alignment masks -/

/-- An address divisible by `2 ^ k` has its low `k` bits clear. -/
private theorem and_mask_of_mod (a : Word) (k : Nat) (hk : k < 64) (h : a.toNat % 2 ^ k = 0) :
    a &&& BitVec.ofNat 64 (2 ^ k - 1) = 0 := by
  apply BitVec.eq_of_toNat_eq
  have hlt : 2 ^ k < 2 ^ 64 := Nat.pow_lt_pow_right (by norm_num) hk
  rw [BitVec.toNat_and, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega),
    Nat.and_two_pow_sub_one_eq_mod, h]
  rfl

private theorem aligned_access_2 (a : Word) (h : a.toNat % 2 = 0) : AlignedAccess a 2 := by
  have hm : a &&& 1 = 0 := by simpa using and_mask_of_mod a 1 (by norm_num) (by simpa using h)
  exact ⟨access_misaligned_2_aligned_false a hm, split_misaligned_aligned_2 a hm⟩

private theorem aligned_access_4 (a : Word) (h : a.toNat % 4 = 0) : AlignedAccess a 4 := by
  have hm : a &&& 3 = 0 := by simpa using and_mask_of_mod a 2 (by norm_num) (by simpa using h)
  exact ⟨access_misaligned_4_aligned_false a hm, split_misaligned_aligned_4 a hm⟩

private theorem aligned_access_8 (a : Word) (h : a.toNat % 8 = 0) : AlignedAccess a 8 := by
  have hm : a &&& 7 = 0 := by simpa using and_mask_of_mod a 3 (by norm_num) (by simpa using h)
  exact (aligned_dword_access_of_align a hm).toAlignedAccess

/-! ### Little-endian byte assembly -/

/-- The two low bytes of `x`, high byte first, form the low halfword of `x`. -/
private theorem bytes_2 (x : Word) :
    ((x >>> 8).setWidth 8 ++ x.setWidth 8 : BitVec 16) = x.setWidth 16 := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [BitVec.getLsbD_append, BitVec.getLsbD_setWidth, BitVec.getLsbD_ushiftRight]
  split_ifs <;> congr 1 <;>
    first | (congr 1; omega) | (apply Bool.eq_iff_iff.mpr; simp; omega)

/-- The four low bytes of `x`, high byte first, form the low word of `x`. -/
private theorem bytes_4 (x : Word) :
    ((x >>> 24).setWidth 8 ++ (x >>> 16).setWidth 8 ++ (x >>> 8).setWidth 8 ++ x.setWidth 8 :
      BitVec 32) = x.setWidth 32 := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [BitVec.getLsbD_append, BitVec.getLsbD_setWidth, BitVec.getLsbD_ushiftRight]
  split_ifs <;> congr 1 <;>
    first | (congr 1; omega) | (apply Bool.eq_iff_iff.mpr; simp; omega)

/-- The eight bytes of `x`, high byte first, form `x`. -/
private theorem bytes_8 (x : Word) :
    ((x >>> 56).setWidth 8 ++ (x >>> 48).setWidth 8 ++ (x >>> 40).setWidth 8 ++
      (x >>> 32).setWidth 8 ++ (x >>> 24).setWidth 8 ++ (x >>> 16).setWidth 8 ++
      (x >>> 8).setWidth 8 ++ x.setWidth 8 : BitVec 64) = x := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [BitVec.getLsbD_append, BitVec.getLsbD_setWidth, BitVec.getLsbD_ushiftRight]
  split_ifs <;> rw [← Bool.true_and (BitVec.getLsbD x i)] <;> congr 1 <;>
    first | (congr 1; omega) | (apply Bool.eq_iff_iff.mpr; simp; omega)

/-! ### Reading the represented bytes -/

/-- `loaded_byte_at` is the byte in Sail's memory map at the address. -/
private theorem loaded_byte_eq (a : Word) (b : BitVec 8) (hb : s.mem.get? a.toNat = some b)
    (p : MemBytePresentAt s a.toNat) : loaded_byte_at s a p = b := by
  unfold loaded_byte_at loaded_byte_at_nat
  simp only [hb, Option.get_some]

/-- The bytes of `x` lie in Sail's memory from address `a` on, low byte first. -/
private abbrev BytesAt (s : SailState) (a x : Word) (n : Nat) : Prop :=
  ∀ j < n, s.mem.get? (a.toNat + j) = some ((x >>> (8 * j)).setWidth 8)

/-- A byte read returns the low byte of `x`. -/
private theorem read_ram_byte (a x : Word) (hx : BytesAt s a x 1) :
    read_ram .Read_plain (.Physaddr a) 1 false s = .ok (x.setWidth 8, default_meta) s := by
  have h0 : s.mem.get? a.toNat = some (x.setWidth 8) := by simpa using hx 0 (by omega)
  rw [read_ram_1_eq_loaded_byte a s (fun k hk => ⟨_, hx k hk⟩), loaded_byte_eq a _ h0]

/-- A halfword read returns the low halfword of `x`. -/
private theorem read_ram_half (a x : Word) (hno : a.toNat + 2 ≤ 2 ^ 64) (hx : BytesAt s a x 2) :
    read_ram .Read_plain (.Physaddr a) 2 false s = .ok (x.setWidth 16, default_meta) s := by
  have hb (j : Nat) (hj : j < 2) : s.mem.get? (a + BitVec.ofNat 64 j).toNat =
      some ((x >>> (8 * j)).setWidth 8) := by
    rw [toNat_add_small_of_no_ovf a j (by omega)]
    exact hx j hj
  rw [read_ram_2_eq_loaded_halfword a s (fun k hk => ⟨_, hx k hk⟩) (by omega)]
  unfold loaded_halfword_at
  rw [loaded_byte_eq (a + 1) _ (hb 1 (by omega)), loaded_byte_eq a _ (by simpa using hb 0 (by omega))]
  exact congrArg (fun v => EStateM.Result.ok (v, default_meta) s) (bytes_2 x)

/-- A word read returns the low word of `x`. -/
private theorem read_ram_word (a x : Word) (hno : a.toNat + 4 ≤ 2 ^ 64) (hx : BytesAt s a x 4) :
    read_ram .Read_plain (.Physaddr a) 4 false s = .ok (x.setWidth 32, default_meta) s := by
  have hb (j : Nat) (hj : j < 4) : s.mem.get? (a + BitVec.ofNat 64 j).toNat =
      some ((x >>> (8 * j)).setWidth 8) := by
    rw [toNat_add_small_of_no_ovf a j (by omega)]
    exact hx j hj
  rw [read_ram_4_eq_loaded_word a s (fun k hk => ⟨_, hx k hk⟩) (by omega)]
  unfold loaded_word_at
  rw [loaded_byte_eq (a + 3) _ (hb 3 (by omega)), loaded_byte_eq (a + 2) _ (hb 2 (by omega)),
    loaded_byte_eq (a + 1) _ (hb 1 (by omega)), loaded_byte_eq a _ (by simpa using hb 0 (by omega))]
  exact congrArg (fun v => EStateM.Result.ok (v, default_meta) s) (bytes_4 x)

/-- A doubleword read returns `x`. -/
private theorem read_ram_dword (a x : Word) (hno : a.toNat + 8 ≤ 2 ^ 64) (hx : BytesAt s a x 8) :
    read_ram .Read_plain (.Physaddr a) 8 false s = .ok (x, default_meta) s := by
  have hb (j : Nat) (hj : j < 8) : s.mem.get? (a + BitVec.ofNat 64 j).toNat =
      some ((x >>> (8 * j)).setWidth 8) := by
    rw [toNat_add_small_of_no_ovf a j (by omega)]
    exact hx j hj
  rw [read_ram_eq_loaded_dword a s (fun k hk => ⟨_, hx k hk⟩) (by omega)]
  unfold loaded_dword_at
  rw [loaded_byte_eq (a + 7) _ (hb 7 (by omega)), loaded_byte_eq (a + 6) _ (hb 6 (by omega)),
    loaded_byte_eq (a + 5) _ (hb 5 (by omega)), loaded_byte_eq (a + 4) _ (hb 4 (by omega)),
    loaded_byte_eq (a + 3) _ (hb 3 (by omega)), loaded_byte_eq (a + 2) _ (hb 2 (by omega)),
    loaded_byte_eq (a + 1) _ (hb 1 (by omega)), loaded_byte_eq a _ (by simpa using hb 0 (by omega))]
  exact congrArg (fun v => EStateM.Result.ok (v, default_meta) s) (bytes_8 x)

/-! ### Sail's load -/

/-- The proof splits on whether the access ends at or below `JoltISA.RAM_START_ADDRESS` (I/O
region) or not (RAM region). Every width in `hn` divides `0x80000000`, which keeps an aligned
access from straddling that boundary. The HTIF premise of `not_mmio_io` comes from
`Represents.htif`. For `rd = 0`, `stateAfterWrite` leaves the registers unchanged. -/
private theorem load_run (h : Represents prog image w σ s) (rs1 rd : Reg) (imm : BitVec 12)
    (u : Bool) (n : Nat) (hn : n = 1 ∨ n = 2 ∨ n = 4 ∨ n = 8)
    (ha : AlignedAccess (σ.read rs1 + sext imm) n)
    (hal : (σ.read rs1 + sext imm).toNat % n = 0)
    (hlo : w.lowestAddress.toNat ≤ (σ.read rs1 + sext imm).toNat)
    (hhi : (σ.read rs1 + sext imm).toNat + n ≤ 2 ^ 64) (value : BitVec (8 * n))
    (hram : read_ram .Read_plain (.Physaddr (σ.read rs1 + sext imm)) n false s =
      .ok (value, default_meta) s) :
    execute (.LOAD (imm, .Regidx rs1, .Regidx rd, u, n)) s =
      .ok RETIRE_SUCCESS (stateAfterWrite s (.Regidx rd) (extend_value u value)) := by
  have hpriv : Assumptions.CurPrivilegeMachine s := ⟨h.inv.machine⟩
  have hio : 0x40000000 ≤ (σ.read rs1 + sext imm).toNat := le_trans h.window hlo
  have hpmp : Assumptions.LoadPmpOk (σ.read rs1 + sext imm) n s := by
    by_cases hr : (σ.read rs1 + sext imm).toNat + n ≤ JoltISA.RAM_START_ADDRESS
    · exact (WholeRun.PlatformMemory.io_checks s _ n h.pma hio (by omega) (by omega) hr hal).1
    · have hram : JoltISA.RAM_START_ADDRESS ≤ (σ.read rs1 + sext imm).toNat := by
        simp only [JoltISA.RAM_START_ADDRESS] at hr ⊢
        rcases hn with rfl | rfl | rfl | rfl <;> omega
      exact (WholeRun.ram_checks s _ n h.pma hram (by omega) (by omega) hhi .AMOSWAP rfl).1
  have hmmio := (WholeRun.PlatformMemory.not_mmio_io s _ n hio h.htif).1
  have hmem := WholeRun.PlatformMemory.mem_read_of_plain _ s hpriv h.mprv value hpmp hmmio hram
  have hrun := WholeRun.PlatformMemory.execute_LOAD_of_mem_read imm (.Regidx rs1) (.Regidx rd) u
    n (by omega) (by omega) s hpriv h.mprv (σ.read rs1) (h.read rs1) ha value hmem
  simpa only [execute, EStateM.run, Int.toNat_natCast] using hrun

open private assemble_load_bytes from BinaryJoltQed.Hart.Misaligned

/-- Sail holds the low bytes of the machine load operand at consecutive addresses.
The representation supplies each word. The starting offset and width bound the access
to two words, and the window bound guarantees that the second exists when needed. -/
private theorem load_bytes (hRep : Represents prog image w σ s) (address : Word)
    (index : Fin K) (offset width : Nat)
    (hAddress : w.lowestAddress.toNat + 8 * index.val + offset = address.toNat)
    (hOffset : offset < 8) (hWidth : width ≤ 8)
    (hBound : 8 * index.val + offset + width ≤ 8 * K) :
    BytesAt s address (σ.loadAt index offset width) width := by
  intro position hPosition
  rw [σ.loadAt_byte index offset width position hWidth hPosition]
  by_cases hFirst : offset + position < 8
  · rw [σ.pairAt_low_byte index _ hFirst,
      show address.toNat + position = w.lowestAddress.toNat + 8 * index.val +
        (offset + position) by omega]
    exact hRep.ram index _ hFirst
  · let next : Fin K := ⟨index.val + 1, by omega⟩
    let byte := offset + position - 8
    have hByte : byte < 8 := by unfold byte; omega
    rw [show offset + position = 8 + byte by unfold byte; omega,
      σ.pairAt_high_byte index next rfl byte hByte,
      show address.toNat + position = w.lowestAddress.toNat + 8 * next.val + byte by
        dsimp [next, byte]; omega]
    exact hRep.ram next byte hByte

/-- A misaligned load writes the extended operand to the destination register.
The representation supplies privilege and region checks. The address bounds keep
each physical read in range, and the byte equalities determine the loaded value. -/
private theorem misaligned_load (hRep : Represents prog image w σ s)
    (baseRegister destination : Reg) (immediate : BitVec 12) (unsigned : Bool)
    (width : Nat) (hWidth : width = 2 ∨ width = 4 ∨ width = 8)
    (hMisaligned : (σ.read baseRegister + sext immediate).toNat % width ≠ 0)
    (hLower : w.lowestAddress.toNat ≤ (σ.read baseRegister + sext immediate).toNat)
    (hUpper : (σ.read baseRegister + sext immediate).toNat + width ≤ 2 ^ 64)
    (value : Word) (hBytes : BytesAt s (σ.read baseRegister + sext immediate) value width) :
    execute (.LOAD (immediate, .Regidx baseRegister, .Regidx destination, unsigned, width)) s =
      .ok RETIRE_SUCCESS (stateAfterWrite s (.Regidx destination)
        (extend_value unsigned (value.setWidth (8 * width)))) := by
  let address := σ.read baseRegister + sext immediate
  have hMachine : Assumptions.CurPrivilegeMachine s := ⟨hRep.inv.machine⟩
  have hRead := WholeRun.PlatformMemory.vmem_read_of_bytes immediate (.Regidx baseRegister)
    width s (σ.read baseRegister) (fun index => (value >>> (8 * index.val)).setWidth 8)
    hWidth hMachine hRep.mprv (hRep.read baseRegister) hMisaligned
  have hResult := hRead (by
    intro index
    let location := address + BitVec.ofNat 64 index.val
    have hLocation : location.toNat = address.toNat + index.val :=
      toNat_add_small_of_no_ovf address index.val (by unfold address; omega)
    have hStart : 0x40000000 ≤ address.toNat := le_trans hRep.window hLower
    have hIo : 0x40000000 ≤ location.toNat := by omega
    apply WholeRun.PlatformMemory.mem_read_of_plain location s hMachine hRep.mprv _
      (WholeRun.PlatformMemory.byte_permissions s location hRep.pma hIo).1
      (WholeRun.PlatformMemory.not_mmio_io s location 1 hIo hRep.htif).1
    apply read_ram_byte location (value >>> (8 * index.val))
    intro offset hOffset
    obtain rfl : offset = 0 := by omega
    simpa [hLocation] using (show s.mem.get? (address.toNat + index.val) = _ from
      hBytes index.val index.isLt))
  rw [assemble_load_bytes] at hResult
  simpa only [execute, EStateM.run, Int.toNat_natCast] using
    WholeRun.PlatformMemory.execute_of_virtual_read immediate (.Regidx baseRegister)
      (.Regidx destination) unsigned width (by omega) s _ hResult

/-- **Sail executes a located load.** If `Window.locate` places the load at doubleword `idx` and
byte offset `off`, Sail's `execute` of the matching instruction `ast` retires and writes to `rd`
the sign- or zero-extended value of the `op.width` bytes starting there (`State.loadAt`). A write
to `x0` changes nothing. This holds for aligned and misaligned loads, including a load that
spans two doublewords. `Represents` supplies Sail's copy of each window byte, the registers and
the privilege and memory-region facts. The location puts every byte inside the window, and
`Matches` says that `ast` is Sail's form of the load. -/
theorem execute_load_run (hRep : Represents prog image w σ s) (op : LoadOp) (rd rs1 : Reg)
    (imm : BitVec 12) (idx : Fin K) (off : Nat)
    (hLocated : w.locate (σ.read rs1 + sext imm) op.width = some (idx, off))
    (ast : instruction) (hMatch : Matches (.load op rd rs1 imm) ast) :
    execute ast s = .ok RETIRE_SUCCESS
      (stateAfterWrite s (.Regidx rd) (op.extend (σ.loadAt idx off op.width))) := by
  have hw : op.width = 1 ∨ op.width = 2 ∨ op.width = 4 ∨ op.width = 8 := by
    cases op <;> simp [LoadOp.width]
  obtain ⟨hpos, hOffset, hBound, _⟩ := (locate_spec w _ _ idx off hw).mp hLocated
  have hidx := idx.isLt
  have hfits := w.fits
  have hlo : w.lowestAddress.toNat ≤ (σ.read rs1 + sext imm).toNat := by omega
  have hhi : (σ.read rs1 + sext imm).toNat + op.width ≤ 2 ^ 64 := by omega
  have hx := load_bytes hRep _ idx off op.width hpos hOffset (by omega) hBound
  by_cases hal : (σ.read rs1 + sext imm).toNat % op.width = 0
  case neg =>
    have hSplit : op.width = 2 ∨ op.width = 4 ∨ op.width = 8 := by
      rcases hw with hByte | hOther
      · simp only [hByte, Nat.mod_one, not_true_eq_false] at hal
      · exact hOther
    have hRun (unsigned : Bool) := misaligned_load hRep rs1 rd imm unsigned op.width
      hSplit hal hlo hhi _ hx
    cases op <;> simp only [Matches, toRiscv, RiscvInstruction.Matches] at hMatch <;> subst ast
    case lb | lh | lw => exact hRun false
    case lbu | lhu | lwu => exact hRun true
    case ld =>
      simpa [extend_value, sign_extend, Sail.BitVec.signExtend, LoadOp.extend, LoadOp.width]
        using hRun false
  cases op with
  | lb =>
    simp only [Matches, toRiscv, RiscvInstruction.Matches] at hMatch
    subst ast
    exact load_run hRep rs1 rd imm false 1 (by simp) (aligned_access_1 _) hal hlo hhi _
      (read_ram_byte _ _ hx)
  | lh =>
    simp only [Matches, toRiscv, RiscvInstruction.Matches] at hMatch
    subst ast
    exact load_run hRep rs1 rd imm false 2 (by simp) (aligned_access_2 _ hal) hal hlo hhi _
      (read_ram_half _ _ hhi hx)
  | lw =>
    simp only [Matches, toRiscv, RiscvInstruction.Matches] at hMatch
    subst ast
    exact load_run hRep rs1 rd imm false 4 (by simp) (aligned_access_4 _ hal) hal hlo hhi _
      (read_ram_word _ _ hhi hx)
  | ld =>
    simp only [Matches, toRiscv, RiscvInstruction.Matches] at hMatch
    subst ast
    refine (load_run hRep rs1 rd imm false 8 (by simp) (aligned_access_8 _ hal) hal hlo hhi _
      (read_ram_dword _ _ hhi hx)).trans ?_
    simp [extend_value, sign_extend, Sail.BitVec.signExtend, LoadOp.extend]
  | lbu =>
    simp only [Matches, toRiscv, RiscvInstruction.Matches] at hMatch
    subst ast
    exact load_run hRep rs1 rd imm true 1 (by simp) (aligned_access_1 _) hal hlo hhi _
      (read_ram_byte _ _ hx)
  | lhu =>
    simp only [Matches, toRiscv, RiscvInstruction.Matches] at hMatch
    subst ast
    exact load_run hRep rs1 rd imm true 2 (by simp) (aligned_access_2 _ hal) hal hlo hhi _
      (read_ram_half _ _ hhi hx)
  | lwu =>
    simp only [Matches, toRiscv, RiscvInstruction.Matches] at hMatch
    subst ast
    exact load_run hRep rs1 rd imm true 4 (by simp) (aligned_access_4 _ hal) hal hlo hhi _
      (read_ram_word _ _ hhi hx)

theorem execute_simulates_load (op : LoadOp) (rd rs1 : Reg) (imm : BitVec 12)
    (he : exec w (.load op rd rs1 imm) σ = some τ) :
    ExecuteSimulates prog image w σ τ (.load op rd rs1 imm) := by
  intro ast s h ha hn
  simp only [exec, Option.bind_eq_bind] at he
  cases hl : w.locate (σ.read rs1 + sext imm) op.width with
  | none => simp [hl] at he
  | some p =>
    obtain ⟨idx, off⟩ := p
    simp only [hl, Option.bind_some, Option.some.injEq] at he
    subst he
    exact ⟨_, execute_load_run h op rd rs1 imm idx off hl ast ha,
      writeback_simulates h rd _ hn⟩

end BinaryJoltQed.Rv64i
