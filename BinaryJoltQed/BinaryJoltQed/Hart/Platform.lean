/-
Adapted from LayerZero-Labs/jolt-qed (revision in THIRD_PARTY_NOTICES.md):
  JoltConstraints/theorems/WholeRun/Relation.lean
  JoltConstraints/theorems/WholeRun/PlatformMemory.lean
  JoltConstraints/theorems/WholeRun/Bundles.lean
Licensed under the Apache License, Version 2.0 (LICENSE-APACHE at the repository root).
Changes: only the declarations BinaryJoltQed uses are kept; the files are merged in dependency
order, each in its own section; `WholeRun.matching_platform_ram` is public; `WholeRun.ram_checks` is
public; an unused `open private` of a module not ported is removed; the docstrings of executable
definitions state a cost bound; an empty heading, the section comments and the headings are removed;
the module comment names the declarations; the docstrings describe the access checks and loads.
-/
import BinaryJoltQed.Hart.Decode
import BinaryJoltQed.Hart.Step
import BinaryJoltQed.Hart.Memory

/-!
# Memory regions and access checks for the Sail processor

`WholeRun.ioRegion`, `WholeRun.ramRegion`, `WholeRun.platformPma`, `WholeRun.resetMisa_c`,
`WholeRun.sailRegs`, the lemmas `range_subset_nat`, `aligned_paddr`, `io_matching`, `io_checks`,
`not_mmio_io`, `mem_read_of_plain`, `vmem_read_addr_of_mem_read`, `vmem_read_of_mem_read` and
`execute_LOAD_of_mem_read` in `WholeRun.PlatformMemory`, and `WholeRun.matching_platform_ram` and
`WholeRun.ram_checks`.

The sections below keep the names, statements and proofs of jolt-qed.
-/

-- From jolt-qed, `JoltConstraints/theorems/WholeRun/Relation.lean`.

section

open Sail Sail.ConcurrencyInterfaceV1 Sail.ConcurrencyInterfaceV1.PreSail LeanRV64D
  LeanRV64D.Functions

set_option autoImplicit false

noncomputable section

namespace WholeRun

open JoltISA

/-- The I/O window, `memory.regions[0]` of `sail-import/rv64d_jolt.json`.
Cost: O(1), a literal record. -/
def ioRegion : PMA_Region :=
  { base := 0x40000000#64
    size := 0x40000000#64
    attributes :=
      { cacheable := false
        coherent := true
        executable := false
        readable := true
        writable := true
        read_idempotent := true
        write_idempotent := true
        misaligned_fault := .AlignmentFault
        atomic_support := .AMOArithmetic
        reservability := .RsrvNone
        supports_cbo_zero := false
        supports_pte_read := false
        supports_pte_write := false }
    include_in_device_tree := false }

/-- RAM, `memory.regions[1]` of `sail-import/rv64d_jolt.json`.
Cost: O(1), a literal record. -/
def ramRegion : PMA_Region :=
  { base := 0x80000000#64
    size := 0xFFFFFFFF80000000#64
    attributes :=
      { cacheable := true
        coherent := true
        executable := true
        readable := true
        writable := true
        read_idempotent := true
        write_idempotent := true
        misaligned_fault := .NoFault
        atomic_support := .AMOArithmetic
        reservability := .RsrvEventual
        supports_cbo_zero := false
        supports_pte_read := false
        supports_pte_write := false }
    include_in_device_tree := true }

/-- Sail's memory regions, in the order of the configuration file.
Cost: O(1), a two-element literal list. -/
def platformPma : List PMA_Region := [ioRegion, ramRegion]

/-- The reset value of `misa` has the compressed-instruction bit set. -/
theorem resetMisa_c : _get_Misa_C Decode.resetMisa = 1#1 := by decide

/-- The registers of `System.systemProject jt` with `PC` set to `pc`, `minstret` to `m`,
`minstret_increment` to `inc`, `pma_regions` to `platformPma` and `misa` to `Decode.resetMisa`.
Cost: that of `System.systemProject` (nine hash-map inserts, ten calls of `jt.vregs` and O(1)
64-bit operations) plus five hash-map inserts. -/
def sailRegs (jt : SailJoltState) (pc m : BitVec 64) (inc : Bool) : SailState :=
  Step.setReg (Step.setReg (Step.setReg (Step.setReg (Step.setReg (System.systemProject jt)
    Register.PC pc) Register.minstret m) Register.minstret_increment inc)
    Register.pma_regions platformPma) Register.misa Decode.resetMisa

end WholeRun

end

end

-- From jolt-qed, `JoltConstraints/theorems/WholeRun/PlatformMemory.lean`.

section

open Sail Sail.ConcurrencyInterfaceV1 Sail.ConcurrencyInterfaceV1.PreSail
  LeanRV64D LeanRV64D.Functions JoltISA

set_option autoImplicit false
noncomputable section

namespace WholeRun.PlatformMemory

attribute [local instance] Classical.propDecidable

/-- Without wraparound, containment above the base reduces to a bound on offset plus length. -/
theorem range_subset_nat (addr base size : BitVec 64) (n : Nat)
    (hbase : base.toNat ≤ addr.toNat) (hn : n < 2 ^ 64)
    (hsum : addr.toNat - base.toNat + n < 2 ^ 64) :
    range_subset addr (BitVec.ofNat 64 n) base size =
      decide (addr.toNat - base.toNat + n ≤ size.toNat) := by
  have hsub : (addr - base).toNat = addr.toNat - base.toNat := BitVec.toNat_sub_of_le (by simpa [BitVec.le_def] using hbase)
  have hadd : addr + BitVec.ofNat 64 n - base =
      (addr - base) + BitVec.ofNat 64 n := by
    simp only [BitVec.sub_eq_add_neg, BitVec.add_assoc, BitVec.add_comm (BitVec.ofNat 64 n)]
  have hsize : base + size - base = size := by
    rw [BitVec.add_comm]; exact BitVec.add_sub_cancel _ _
  have hnat : (BitVec.ofNat 64 n).toNat = n := by
    rw [BitVec.toNat_ofNat]; exact Nat.mod_eq_of_lt hn
  have hsum' : (addr - base).toNat + (BitVec.ofNat 64 n).toNat < 2 ^ 64 := by
    simpa only [hsub, hnat] using hsum
  simp only [range_subset, hadd, hsize, zopz0zIzJ_u, Sail.BitVec.toNatInt,
    BitVec.toNat_add_of_lt hsum', hsub, hnat]
  simp only [Int.ofNat_eq_natCast, Int.ofNat_le]
  by_cases h : addr.toNat - base.toNat + n ≤ size.toNat
  · simp [h, show addr.toNat - base.toNat ≤ size.toNat by omega]
  · simp [h]

/-- An address divisible by the access width passes Sail's physical alignment check. -/
theorem aligned_paddr (addr : BitVec 64) (n : Nat) (h : addr.toNat % n = 0) :
    is_aligned_paddr (.Physaddr addr) n = true := by
  unfold is_aligned_paddr Sail.BitVec.toNatInt
  simp only [Int.tmod]
  change ((Int.ofNat (addr.toNat % n)) == (0 : Int)) = true
  rw [h]
  rfl

/-- An access of one to eight bytes wholly in the I/O interval matches the I/O region. -/
theorem io_matching (addr : BitVec 64) (n : Nat)
    (hlo : 0x40000000 ≤ addr.toNat) (hn : 0 < n) (hwidth : n ≤ 8)
    (hhi : addr.toNat + n ≤ JoltISA.RAM_START_ADDRESS) :
    matching_pma platformPma (.Physaddr addr) n = some ioRegion := by
  have haddr := addr.isLt
  simp only [JoltISA.RAM_START_ADDRESS] at hhi
  have hio := range_subset_nat addr 0x40000000 0x40000000 n
    (by simpa using hlo) (by omega) (by change addr.toNat - 0x40000000 + n < 2 ^ 64; omega)
  have hyes : addr.toNat - 0x40000000 + n ≤ 0x40000000 := by omega
  simp only [show (0x40000000 : BitVec 64).toNat = 0x40000000 by rfl, hyes,
    decide_true] at hio
  change range_subset addr (BitVec.ofNat 64 n) 0x40000000#64 0x40000000#64 = true at hio
  have hzero : zero_extend (m := 64) addr = addr := by
    simpa only [zero_extend, Sail.BitVec.zeroExtend, BitVec.zeroExtend_eq_setWidth]
      using BitVec.setWidth_eq addr
  have hbits : to_bits (l := 64) n = BitVec.ofNat 64 n := by
    change (BitVec.ofInt 65 (n : Int)).extractLsb' 0 64 = _
    rw [← BitVec.setWidth_eq_extractLsb' (by decide)]
    simp
  simp only [platformPma, matching_pma, matching_pma_bits_range, bits_of_physaddr,
    hzero, hbits, ioRegion, ramRegion]
  rw [hio]
  rfl

/-- Aligned accesses of one to eight bytes in the I/O region pass load and store checks. -/
theorem io_checks (s : SailState) (addr : BitVec 64) (n : Nat)
    (hpma : s.regs.get? Register.pma_regions = some platformPma)
    (hlo : 0x40000000 ≤ addr.toNat) (hn : 0 < n) (hwidth : n ≤ 8)
    (hhi : addr.toNat + n ≤ JoltISA.RAM_START_ADDRESS)
    (halign : addr.toNat % n = 0) :
    Assumptions.LoadPmpOk addr n s ∧ Assumptions.StorePmpOk addr n s := by
  have hread := readReg_eq_of_get? Register.pma_regions s _ hpma
  have hmatch := io_matching addr n hlo hn hwidth hhi
  have hal := aligned_paddr addr n halign
  simp [Assumptions.LoadPmpOk, Assumptions.StorePmpOk,
    phys_access_check, HartConfig.pmpCheck_run, pmaCheck, hread, hmatch, ioRegion, hal,
    LeanRV64D.sail_assert, Sail.ConcurrencyInterfaceV1.PreSail.sail_assert,
    LeanRV64D.Functions.not, bind, EStateM.bind, pure, EStateM.pure]

/-- With HTIF disabled, addresses from `0x40000000` upward bypass Sail's MMIO handlers. -/
theorem not_mmio_io (s : SailState) (addr : BitVec 64) (n : Nat)
    (hio : 0x40000000 ≤ addr.toNat)
    (hhtif : s.regs.get? Register.htif_tohost_base = some none) :
    within_mmio_readable (.Physaddr addr) n s = .ok false s ∧
      within_mmio_writable (.Physaddr addr) n s = .ok false s := by
  have hread := readReg_eq_of_get? Register.htif_tohost_base s _ hhtif
  have hclint : within_clint (.Physaddr addr) n s = .ok false s := by
    have hb : plat_clint_base = (0x2000000 : BitVec 64) := by rfl
    have hs : plat_clint_size = (0xc0000 : BitVec 64) := by rfl
    simp [within_clint, hb, hs, Sail.BitVec.toNatInt, pure, EStateM.pure]
    omega
  simp [within_mmio_readable, within_mmio_writable, get_config_rvfi, hclint,
    within_htif_readable, within_htif_writable, hread, orM, toBool,
    bind, EStateM.bind, pure, EStateM.pure]

open virtaddr MemoryAccessType mem_payload in
/-- A permitted, non-MMIO machine-mode load with MPRV clear returns the plain RAM value. -/
theorem mem_read_of_plain {n : Nat} (addr : BitVec 64) (s : SailState)
    (hpriv : Assumptions.CurPrivilegeMachine s) (hmprv : Assumptions.MstatusMprvZero s)
    (value : BitVec (8 * n)) (hpmp : Assumptions.LoadPmpOk addr n s)
    (hmmio : within_mmio_readable (physaddr.Physaddr addr) n s = .ok false s)
    (hram : read_ram read_kind.Read_plain (physaddr.Physaddr addr) n false s =
      .ok (value, default_meta) s) :
    mem_read (Load Data) (physaddr.Physaddr addr) n false false false s =
      .ok (Ok value) s := by
  have hchecked : checked_mem_read (Load Data) Privilege.Machine (physaddr.Physaddr addr) n
      false false false false s = .ok (Ok (value, default_meta)) s := by
    unfold checked_mem_read
    simp only [bind, EStateM.bind, pure, EStateM.pure, hpmp, hmmio,
      Bool.false_eq_true, ite_false]
    unfold read_kind_of_flags
    simp only [pure, EStateM.pure]
    rw [hram]
  obtain ⟨mval, h_ms_regs, h_mprv⟩ := hmprv.value
  have h_ms_read := readReg_eq Register.mstatus s mval h_ms_regs
  have h_priv := readReg_eq Register.cur_privilege s Privilege.Machine hpriv.value
  unfold mem_read mem_read_priv
  simp only [bind, EStateM.bind, pure, EStateM.pure, h_ms_read, h_priv]
  unfold effectivePrivilege
  simp only [h_mprv, bne, BEq.beq]
  unfold mem_read_priv_meta
  simp only [bind, EStateM.bind, pure, EStateM.pure,
    Bool.false_or, Bool.false_and, Bool.false_eq_true, ite_false]
  simp (config := { decide := true }) only [ite_false, EStateM.pure, MemoryOpResult_drop_meta]
  rw [hchecked]

open virtaddr MemoryAccessType mem_payload in
/-- With MPRV clear in machine mode, an aligned virtual read returns the physical value. -/
theorem vmem_read_addr_of_mem_read (addr offset : BitVec 64) (n : Nat) (s : SailState)
    (hn : 0 < n)
    (hpriv : Assumptions.CurPrivilegeMachine s) (hmprv : Assumptions.MstatusMprvZero s)
    (ha : AlignedAccess addr n) (value : BitVec (8 * n))
    (h_mem : mem_read (Load Data) (physaddr.Physaddr addr) n false false false s =
      .ok (Ok value) s) :
    vmem_read_addr (Virtaddr addr) offset n (Load Data) false false false s =
      .ok (Ok value) s := by
  have h1 : (8 * (n : Int)).toNat = 8 * n := by omega
  have h2 : ((8 * (n : Int) - 1).toNat - (0 * (n : Int)).toNat + 1) = 8 * n := by omega
  unfold vmem_read_addr
  simp only [ha.misalign, Bool.false_eq_true, ite_false]
  unfold SailME.run Sail.ConcurrencyInterfaceV1.PreSail.PreSailME.run
  have htranslate :=
    translateAddr_load_data_of_machine_mprv_zero addr s hpriv hmprv
  simp [bind, EStateM.bind, pure, EStateM.pure, EStateM.map,
        ExceptT.run, ExceptT.mk, ExceptT.bind, ExceptT.bindCont,
        ExceptT.pure, ExceptT.lift,
        MonadLift.monadLift, SailME.throw, Sail.ConcurrencyInterfaceV1.PreSail.PreSailME.throw,
        MonadExceptOf.throw,
        misaligned_order, sys_misaligned_order_decreasing,
        bits_of_virtaddr, LeanRV64D.sail_assert, Sail.ConcurrencyInterfaceV1.PreSail.sail_assert,
        untilFuelM, untilFuelM.go, zeros, BitVec.zero, BitVec.addInt,
        Sail.BitVec.updateSubrange, Sail.BitVec.updateSubrange',
        liftM, monadLift, Functor.map,
        ha.split, htranslate, h_mem, h1]
  rw [h2]
  simp

open virtaddr MemoryAccessType mem_payload in
/-- An aligned load reads at the base register plus the sign-extended immediate in machine
mode with MPRV clear. -/
theorem vmem_read_of_mem_read (imm : BitVec 12) (rs1 : regidx) (n : Nat)
    (s : SailState) (hn : 0 < n)
    (hpriv : Assumptions.CurPrivilegeMachine s) (hmprv : Assumptions.MstatusMprvZero s)
    (v : BitVec 64) (hrx : rX_bits rs1 s = .ok v s)
    (ha : AlignedAccess (v + sign_extend (m := 64) imm) n) (value : BitVec (8 * n))
    (h_mem : mem_read (Load Data) (physaddr.Physaddr (v + sign_extend (m := 64) imm)) n
      false false false s = .ok (Ok value) s) :
    vmem_read rs1 (sign_extend (m := 64) imm) n (Load Data) false false false s =
      .ok (Ok value) s := by
  unfold vmem_read
  unfold SailME.run Sail.ConcurrencyInterfaceV1.PreSail.PreSailME.run
  simp [bind, EStateM.bind, pure, EStateM.pure, EStateM.map,
    ExceptT.run, ExceptT.mk, ExceptT.bind, ExceptT.bindCont,
    ExceptT.pure, ExceptT.lift,
    MonadLift.monadLift, liftM, monadLift, Functor.map,
    ext_data_get_addr, hrx,
    vmem_read_addr_of_mem_read _ _ n s hn hpriv hmprv ha value h_mem]

open MemoryAccessType mem_payload in
/-- Once the virtual read succeeds, a load retires with the extended value in its
destination register. Writing to register zero leaves the state unchanged. -/
theorem execute_of_virtual_read (imm : BitVec 12) (rs1 rd : regidx) (u : Bool)
    (n : Nat) (hn8 : n ≤ 8) (s : SailState) (value : BitVec (8 * n))
    (hRead : vmem_read rs1 (sign_extend (m := 64) imm) n (Load Data) false false false s =
      .ok (Ok value) s) :
    (execute_LOAD imm rs1 rd u n).run s =
      .ok RETIRE_SUCCESS (stateAfterWrite s rd (extend_value u value)) := by
  have hle : (n ≤b LeanRV64D.Functions.xlen_bytes) = true := by
    apply decide_eq_true
    unfold LeanRV64D.Functions.xlen_bytes
    omega
  unfold execute_LOAD
  simp only [bind, pure]
  unfold LeanRV64D.sail_assert
  simp only [hle, Sail.ConcurrencyInterfaceV1.PreSail.sail_assert, EStateM.bind, pure,
    EStateM.pure, EStateM.run, ite_true]
  rw [hRead]
  simp only [EStateM.bind, EStateM.pure]
  obtain ⟨s', hw⟩ := wX_shape rd (extend_value u value) s
  rw [hw]
  simp only [RETIRE_SUCCESS]
  congr 1
  exact wX_bits_eq_stateAfterWrite rd _ s s' hw

open virtaddr MemoryAccessType mem_payload in
/-- A successful aligned machine-mode read with MPRV clear lets LOAD retire with the extended
value written to `rd`. -/
theorem execute_LOAD_of_mem_read (imm : BitVec 12) (rs1 rd : regidx) (u : Bool)
    (n : Nat) (hn : 0 < n) (hn8 : n ≤ 8) (s : SailState)
    (hpriv : Assumptions.CurPrivilegeMachine s) (hmprv : Assumptions.MstatusMprvZero s)
    (v : BitVec 64) (hrx : rX_bits rs1 s = .ok v s)
    (ha : AlignedAccess (v + sign_extend (m := 64) imm) n) (value : BitVec (8 * n))
    (h_mem : mem_read (Load Data) (physaddr.Physaddr (v + sign_extend (m := 64) imm)) n
      false false false s = .ok (Ok value) s) :
    (execute_LOAD imm rs1 rd u n).run s =
      .ok RETIRE_SUCCESS (stateAfterWrite s rd (extend_value u value)) := by
  exact execute_of_virtual_read imm rs1 rd u n hn8 s value
    (vmem_read_of_mem_read imm rs1 n s hn hpriv hmprv v hrx ha value h_mem)

end WholeRun.PlatformMemory

end

end

-- From jolt-qed, `JoltConstraints/theorems/WholeRun/Bundles.lean`.

section

open Sail Sail.ConcurrencyInterfaceV1 Sail.ConcurrencyInterfaceV1.PreSail
  LeanRV64D LeanRV64D.Functions

set_option autoImplicit false

noncomputable section

namespace RiscvInstruction

end RiscvInstruction

namespace WholeRun

open PlatformMemory

open MemoryAccessType mem_payload

/-- A nonwrapping access of one to eight bytes starting in RAM matches the RAM region. -/
theorem matching_platform_ram (addr : BitVec 64) (n : Nat)
    (hlo : JoltISA.RAM_START_ADDRESS ≤ addr.toNat)
    (hn : 0 < n) (hwidth : n ≤ 8) (hhi : addr.toNat + n ≤ 2 ^ 64) :
    matching_pma platformPma (.Physaddr addr) n = some ramRegion := by
  have haddr := addr.isLt
  simp only [JoltISA.RAM_START_ADDRESS] at hlo
  have hio := range_subset_nat addr 0x40000000 0x40000000 n (by simpa using (show 0x40000000 ≤ addr.toNat by omega))
    (by omega) (by change addr.toNat - 0x40000000 + n < 2 ^ 64; omega)
  have hram := range_subset_nat addr 0x80000000 0xFFFFFFFF80000000 n
    (by simpa using hlo) (by omega) (by change addr.toNat - 0x80000000 + n < 2 ^ 64; omega)
  have hno : ¬ (addr.toNat - 0x40000000 + n ≤ 0x40000000) := by omega
  have hyes : addr.toNat - 0x80000000 + n ≤ 0xFFFFFFFF80000000 := by omega
  simp only [show (0x40000000 : BitVec 64).toNat = 0x40000000 by rfl,
    show (0x80000000 : BitVec 64).toNat = 0x80000000 by rfl,
    show (0xFFFFFFFF80000000 : BitVec 64).toNat = 0xFFFFFFFF80000000 by rfl,
    hno, hyes, decide_false, decide_true] at hio hram
  change range_subset addr (BitVec.ofNat 64 n) 0x40000000#64 0x40000000#64 = false at hio
  change range_subset addr (BitVec.ofNat 64 n) 0x80000000#64 0xFFFFFFFF80000000#64 = true at hram
  have hzero : zero_extend (m := 64) addr = addr := by
    simpa only [zero_extend, Sail.BitVec.zeroExtend, BitVec.zeroExtend_eq_setWidth]
      using BitVec.setWidth_eq addr
  have hbits : to_bits (l := 64) n = BitVec.ofNat 64 n := by
    change (BitVec.ofInt 65 (n : Int)).extractLsb' 0 64 = _
    rw [← BitVec.setWidth_eq_extractLsb' (by decide)]
    simp
  simp only [platformPma, matching_pma, matching_pma_bits_range, bits_of_physaddr,
    hzero, hbits, ioRegion, ramRegion]
  rw [hio]
  simp only [Bool.false_eq_true, ↓reduceIte]
  rw [hram]
  rfl

/-- In RAM, accesses of one to eight bytes pass the load, store and non-AMOCAS atomic checks. -/
theorem ram_checks (s : SailState) (addr : BitVec 64) (n : Nat)
    (hpma : s.regs.get? Register.pma_regions = some platformPma)
    (hlo : JoltISA.RAM_START_ADDRESS ≤ addr.toNat)
    (hn : 0 < n) (hwidth : n ≤ 8) (hhi : addr.toNat + n ≤ 2 ^ 64)
    (op : amoop) (hop : (op == .AMOCAS) = false) :
    Assumptions.LoadPmpOk addr n s ∧ Assumptions.StorePmpOk addr n s ∧
      Assumptions.AtomicPmpOk op addr n s := by
  have hread := readReg_eq_of_get? Register.pma_regions s _ hpma
  have hmatch := matching_platform_ram addr n hlo hn hwidth hhi
  simp [Assumptions.LoadPmpOk, Assumptions.StorePmpOk, Assumptions.AtomicPmpOk,
    phys_access_check, HartConfig.pmpCheck_run, pmaCheck, hread, hmatch, ramRegion,
    pma_allows_atomic_op, bne, hop, LeanRV64D.sail_assert, Sail.ConcurrencyInterfaceV1.PreSail.sail_assert, LeanRV64D.Functions.not,
    bind, EStateM.bind, pure, EStateM.pure]

/-- Every byte at or above the platform's input region permits ordinary loads and
stores. The configured memory attributes select the input or RAM region at that byte. -/
theorem PlatformMemory.byte_permissions (state : SailState) (address : BitVec 64)
    (hRegions : state.regs.get? Register.pma_regions = some platformPma)
    (hLower : 0x40000000 ≤ address.toNat) :
    Assumptions.LoadPmpOk address 1 state ∧ Assumptions.StorePmpOk address 1 state := by
  by_cases hRam : JoltISA.RAM_START_ADDRESS ≤ address.toNat
  · have hBound := address.isLt
    have hChecks := ram_checks state address 1 hRegions hRam (by decide) (by decide)
      (by omega) .AMOSWAP rfl
    exact ⟨hChecks.1, hChecks.2.1⟩
  · exact io_checks state address 1 hRegions hLower (by decide) (by decide) (by omega) (by omega)

end WholeRun

end

end
