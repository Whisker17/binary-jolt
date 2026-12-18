/-
Adapted from LayerZero-Labs/jolt-qed (revision in THIRD_PARTY_NOTICES.md):
  JoltConstraints/theorems/WholeRun/Basic.lean
  JoltConstraints/theorems/WholeRun/Fetch.lean
  JoltConstraints/theorems/WholeRun/Decoded.lean
Licensed under the Apache License, Version 2.0 (LICENSE-APACHE at the repository root).
Changes: only the declarations BinaryJoltQed uses are kept; the files are merged in dependency
order, each in its own section; the open of the `JoltConstraints` namespace, which no longer exists,
is removed; the unused macro `bundlesHelper%` is removed; the docstrings of executable definitions
state a cost bound; the docstring of `WholeRun.sailRun` says how it differs from Sail's emulator
loop; the section comments and headings are removed and the module comment names the declarations
kept; the docstrings describe instruction fetch and address translation.
-/
import BinaryJoltQed.Hart.Step

/-!
# Runs of the Sail model

`WholeRun.sailRun`, `WholeRun.memByte`, `WholeRun.memParcel`, `WholeRun.fetchedAt`, and the lemmas
`WholeRun.translateAddr_fetch_of_machine`, `WholeRun.fetch_regions`, `WholeRun.exists_should_inc`
and `WholeRun.memParcel_eq_of_bytes`.

The sections below keep the names, statements and proofs of jolt-qed.
-/

-- From jolt-qed, `JoltConstraints/theorems/WholeRun/Basic.lean`.

section

open Sail Sail.ConcurrencyInterfaceV1 Sail.ConcurrencyInterfaceV1.PreSail LeanRV64D LeanRV64D.Functions

set_option autoImplicit false

noncomputable section

namespace WholeRun

/-- Up to `k` calls of Sail's `try_step 0 false`, stopping at the first error.
It is not Sail's emulator loop (`loop` in `LeanRV64D/Step.lean`), which also checks HTIF, passes
`exit_wait := true` and updates the cycle count and the clock.
Cost: at most `k` calls of Sail's `try_step`. -/
def sailRun : Nat → SailState → EStateM.Result (Error exception) SailState Unit
  | 0, s => .ok () s
  | k + 1, s =>
    match try_step 0 false s with
    | .ok _ s' => sailRun k s'
    | .error e s' => .error e s'

end WholeRun

end

end

-- From jolt-qed, `JoltConstraints/theorems/WholeRun/Fetch.lean`.

section

open Sail Sail.ConcurrencyInterfaceV1 Sail.ConcurrencyInterfaceV1.PreSail
  LeanRV64D LeanRV64D.Functions

set_option autoImplicit false

noncomputable section

namespace WholeRun

/-- The byte at `a` in Sail's memory, or zero when absent.
For example, two absent bytes give a zero parcel in `memParcel`. Cost: one hash-map lookup. -/
def memByte (s : SailState) (a : Nat) : BitVec 8 := (s.mem.get? a).getD 0

/-- The 16-bit parcel at `a`, with the low byte first in memory.
For example, bytes `0x13` and `0x01` give `0x0113`.
Cost: two hash-map lookups and one addition on the natural number `a`, linear in its bit length. -/
def memParcel (s : SailState) (a : Nat) : BitVec 16 := memByte s (a + 1) ++ memByte s a

/-- The compressed parcel or base word beginning at `a`.
For example, a low parcel ending in binary `11` selects a 32-bit base word.
Cost: at most four hash-map lookups and three additions on the natural number `a`, each linear in
its bit length. -/
def fetchedAt (s : SailState) (a : Nat) : FetchResult :=
  let lo := memParcel s a
  if lo.extractLsb 1 0 = 0b11#2 then .F_Base (memParcel s (a + 2) ++ lo) else .F_RVC lo

/-- In machine mode with readable `mstatus`, instruction fetch translates addresses identically. -/
theorem translateAddr_fetch_of_machine (addr : BitVec 64) (s : SailState)
    (hmachine : s.regs.get? Register.cur_privilege = some Privilege.Machine)
    (hmstatus : Assumptions.SailRegReadable Register.mstatus s) :
    translateAddr (.Virtaddr addr) (.InstructionFetch ()) s =
      .ok (.Ok (.Physaddr addr, init_ext_ptw)) s := by
  obtain ⟨ms, hms⟩ := Step.readReg_present Register.mstatus s hmstatus
  have hpriv := readReg_eq_of_get? Register.cur_privilege s _ hmachine
  unfold translateAddr SailME.run Sail.ConcurrencyInterfaceV1.PreSail.PreSailME.run
  simp (config := { decide := true }) [bind, EStateM.bind, pure, EStateM.pure, EStateM.map,
    ExceptT.run, ExceptT.mk, ExceptT.bind, ExceptT.bindCont,
    ExceptT.pure, ExceptT.lift, MonadLift.monadLift, liftM, monadLift, Functor.map,
    effectivePrivilege, translationMode, is_shadow_stack_access,
    hms, hpriv, bits_of_virtaddr, BEq.beq]
  rfl

private theorem read_ram_parcel (s : SailState) (a : BitVec 64)
    (hbytes : ∀ i < 2, ∃ b, s.mem.get? (a.toNat + i) = some b) :
    read_ram .Read_plain (.Physaddr a) 2 false s = .ok (memParcel s a.toNat, default_meta) s := by
  obtain ⟨b0, hb0⟩ := hbytes 0 (by omega)
  obtain ⟨b1, hb1⟩ := hbytes 1 (by omega)
  simp only [Nat.add_zero] at hb0
  dsimp [LeanRV64D.Functions.read_ram, LeanRV64D.ConcurrencyInterfaceV1.sail_mem_read,
    Sail.ConcurrencyInterfaceV1.PreSail.sail_mem_read, default_meta]
  simp only [bind, EStateM.bind, pure, EStateM.pure,
    readBytes, readByte, MonadStateOf.get, EStateM.get, getThe, get, hb0, hb1,
    memParcel, memByte, Option.getD_some]
  rfl

private theorem not_mmio_ram (s : SailState) (addr : BitVec 64)
    (hram : JoltISA.RAM_START_ADDRESS ≤ addr.toNat)
    (hhtif : s.regs.get? Register.htif_tohost_base = some none) :
    within_mmio_readable (.Physaddr addr) 2 s = .ok false s := by
  have hread := readReg_eq_of_get? Register.htif_tohost_base s _ hhtif
  have hclint : within_clint (.Physaddr addr) 2 s = .ok false s := by
    have hb : plat_clint_base = (0x2000000 : BitVec 64) := by rfl
    have hs : plat_clint_size = (0xc0000 : BitVec 64) := by rfl
    simp [within_clint, hb, hs, Sail.BitVec.toNatInt, pure, EStateM.pure]
    simp only [JoltISA.RAM_START_ADDRESS] at hram
    omega
  simp [within_mmio_readable, get_config_rvfi, hclint, within_htif_readable,
    within_htif_writable, hread, orM, toBool, bind, EStateM.bind, pure, EStateM.pure]

private theorem mem_read_fetch_parcel (s : SailState)
    (hmachine : s.regs.get? Register.cur_privilege = some Privilege.Machine)
    (hmstatus : Assumptions.SailRegReadable Register.mstatus s)
    (addr : BitVec 64) (regions : List PMA_Region) (ram : PMA_Region)
    (hpma : s.regs.get? Register.pma_regions = some regions)
    (hmatch : matching_pma regions (.Physaddr addr) 2 = some ram)
    (hexec : ram.attributes.executable = true)
    (hfault : ram.attributes.misaligned_fault = .NoFault)
    (hlo : JoltISA.RAM_START_ADDRESS ≤ addr.toNat)
    (hhtif : s.regs.get? Register.htif_tohost_base = some none)
    (hbytes : ∀ i < 2, ∃ b, s.mem.get? (addr.toNat + i) = some b) :
    mem_read (.InstructionFetch ()) (.Physaddr addr) 2 false false false s =
      .ok (.Ok (memParcel s addr.toNat)) s := by
  obtain ⟨ms, hms⟩ := Step.readReg_present Register.mstatus s hmstatus
  have hpriv := readReg_eq_of_get? Register.cur_privilege s _ hmachine
  have hpma_read := readReg_eq_of_get? Register.pma_regions s _ hpma
  have hpma_check : pmaCheck (.Physaddr addr) 2 (.InstructionFetch ()) false s = .ok none s := by
    simp [pmaCheck, hpma_read, hmatch, hexec, hfault,
      bind, EStateM.bind, pure, EStateM.pure]
  have hphys : phys_access_check (.InstructionFetch ()) .Machine (.Physaddr addr) 2 false s =
      .ok none s := by
    simp [phys_access_check, HartConfig.pmpCheck_run, hpma_check,
      bind, EStateM.bind, pure, EStateM.pure]
  have heff : effectivePrivilege (.InstructionFetch ()) ms .Machine s = .ok .Machine s := by
    rfl
  simp [mem_read, heff, hms, hpriv, mem_read_priv, mem_read_priv_meta,
    checked_mem_read, hphys, not_mmio_ram s addr hlo hhtif, read_kind_of_flags,
    read_ram_parcel s addr hbytes, MemoryOpResult_drop_meta,
    bind, EStateM.bind, pure, EStateM.pure]

/-- Sail fetches the instruction at the aligned PC when its required parcels are present in
executable RAM and HTIF is disabled. -/
theorem fetch_regions (s : SailState) (hinv : Step.StepInvariant s)
    (pc : BitVec 64) (hpc : s.regs.get? Register.PC = some pc)
    (halign : pc.getLsbD 0 = false)
    (regions : List PMA_Region) (ram : PMA_Region)
    (hpma : s.regs.get? Register.pma_regions = some regions)
    (hexec : ram.attributes.executable = true)
    (hfault : ram.attributes.misaligned_fault = .NoFault)
    (hlo : JoltISA.RAM_START_ADDRESS ≤ pc.toNat) (hhi : pc.toNat + 2 < 2 ^ 64)
    (hmatch : matching_pma regions (.Physaddr pc) 2 = some ram)
    (hhtif : s.regs.get? Register.htif_tohost_base = some none)
    (hparcel : ∀ i < 2, ∃ b, s.mem.get? (pc.toNat + i) = some b)
    (hbase : (memParcel s pc.toNat).extractLsb 1 0 = 0b11#2 →
      matching_pma regions (.Physaddr (pc + 2#64)) 2 = some ram ∧
      pc.toNat + 4 ≤ 2 ^ 64 ∧ ∀ i < 2, ∃ b, s.mem.get? (pc.toNat + 2 + i) = some b) :
    fetch () s = .ok (fetchedAt s pc.toNat) s := by
  have hpc_read := readReg_eq_of_get? Register.PC s _ hpc
  have hhi_nat : (pc + 2#64).toNat = pc.toNat + 2 := by
    apply BitVec.toNat_add_of_lt
    change pc.toNat + 2 < 2 ^ 64
    omega
  have hlo_read := mem_read_fetch_parcel s hinv.machine (hinv.present _) pc regions ram hpma
    hmatch hexec hfault hlo hhtif hparcel
  have hhi_read : (memParcel s pc.toNat).extractLsb 1 0 = 0b11#2 →
      mem_read (.InstructionFetch ()) (.Physaddr (pc + 2#64)) 2 false false false s =
        .ok (.Ok (memParcel s (pc.toNat + 2))) s := by
    intro hbits
    obtain ⟨hm, h4, hb⟩ := hbase hbits
    have := mem_read_fetch_parcel s hinv.machine (hinv.present _) (pc + 2#64) regions ram hpma
      hm hexec hfault (by omega) hhtif (by
        intro i hi
        simpa only [hhi_nat, Nat.add_assoc] using hb i hi)
    simpa only [hhi_nat] using this
  unfold fetch SailME.run Sail.ConcurrencyInterfaceV1.PreSail.PreSailME.run
  by_cases hbits : (memParcel s pc.toNat).extractLsb 1 0 = 0b11#2 <;>
    cases hbit : pc.getLsbD 1 <;>
    simp [hbits, hbit, get_config_rvfi, hpc_read, ext_fetch_check_pc, Step.currentlyEnabled_Zca_run s hinv,
    BitVec.access, ← BitVec.getLsbD_eq_getElem, halign, translateAddr_fetch_of_machine _ s hinv.machine (hinv.present _),
    hlo_read, hhi_read, BitVec.addInt, isRVC, fetchedAt,
    Sail.BitVec.extractLsb, bind, EStateM.bind, pure, EStateM.pure, EStateM.map,
    ExceptT.run, ExceptT.mk, ExceptT.bind, ExceptT.bindCont, ExceptT.pure, ExceptT.lift,
    MonadLift.monadLift, liftM, monadLift, Functor.map, orM, andM, toBool, bne, BEq.beq, LeanRV64D.Functions.not]

end WholeRun

end

end

-- From jolt-qed, `JoltConstraints/theorems/WholeRun/Decoded.lean`.

section

open Sail Sail.ConcurrencyInterfaceV1 Sail.ConcurrencyInterfaceV1.PreSail
  LeanRV64D LeanRV64D.Functions

set_option autoImplicit false

noncomputable section


namespace WholeRun

/-- Under the step invariant, Sail determines whether to increment `minstret` without changing
the state. -/
theorem exists_should_inc (s : SailState) (hinv : Step.StepInvariant s) :
    ∃ inc : Bool, should_inc_minstret .Machine s = .ok inc s := by
  obtain ⟨a, ha⟩ := Step.readReg_present Register.mcountinhibit s (hinv.present _)
  obtain ⟨c, hc⟩ := Step.readReg_present Register.minstretcfg s (hinv.present _)
  unfold should_inc_minstret
  simp only [andM, bind, EStateM.bind, pure, EStateM.pure, ha]
  cases toBool (_get_Counterin_IR a == 0#1)
  · exact ⟨_, rfl⟩
  · simp only [EStateM.bind, hc, EStateM.pure]
    exact ⟨_, rfl⟩

/-- Two consecutive memory bytes form a little-endian instruction parcel. -/
theorem memParcel_eq_of_bytes (t : SailState) (a : Nat) (lo hi : BitVec 8)
    (h0 : t.mem.get? a = some lo) (h1 : t.mem.get? (a + 1) = some hi) :
    memParcel t a = hi ++ lo := by
  simp only [memParcel, memByte, h0, h1, Option.getD_some]

end WholeRun

end

end
