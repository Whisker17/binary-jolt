/-
Adapted from LayerZero-Labs/jolt-qed (revision in THIRD_PARTY_NOTICES.md):
  JoltBytecode/InstructionEquivalence/ProofSupport/Memory/Alignment.lean
  JoltBytecode/InstructionEquivalence/ProofSupport/Memory/Basic.lean
  JoltBytecode/InstructionEquivalence/ProofSupport/Memory/Read.lean
Licensed under the Apache License, Version 2.0 (LICENSE-APACHE at the repository root).
Changes: only the declarations BinaryJoltQed uses are kept; the files are merged in dependency
order, each in its own section; em-dashes in comments are colons; the docstrings of executable
definitions state a cost bound, and those that had no docstring now have one; comments on
declarations that were not ported, an empty heading, the section banners and comments, and comments
that summarized the lemmas are removed; the module comment names the declarations; the docstrings explain
alignment, byte presence and the results of reads.
-/
import BinaryJoltQed.Hart.State

/-!
# Memory reads in the Sail model

`AlignedAccess`, `AlignedDwordAccess`, the lemmas `access_misaligned_*` and `split_misaligned_*`,
`aligned_dword_access_of_align`, the byte assemblies `loaded_byte_at`, `loaded_halfword_at`,
`loaded_word_at` and `loaded_dword_at`, and the lemmas `readBytes_*` and `read_ram_*`.

The sections below keep the names, statements and proofs of jolt-qed.
-/

-- From jolt-qed, `JoltBytecode/InstructionEquivalence/ProofSupport/Memory/Alignment.lean`.

section

open LeanRV64D

set_option linter.unusedVariables false
set_option linter.unusedSimpArgs false

open Sail Sail.ConcurrencyInterfaceV1 Sail.ConcurrencyInterfaceV1.PreSail LeanRV64D LeanRV64D.Functions
open Std.Do
open virtaddr MemoryAccessType mem_payload

set_option autoImplicit true

noncomputable section

/-- Sail raises no alignment exception and performs the access in one piece. -/
structure AlignedAccess (addr : BitVec 64) (width : Nat) : Prop where
  misalign : access_causes_misaligned_exception (Virtaddr addr) width false = false
  split : split_misaligned (Virtaddr addr) width = (pure (1, width) : SailM (Int × Int))

/-- An aligned, unsplit doubleword access whose final byte lies in the address space. -/
structure AlignedDwordAccess (addr : BitVec 64) : Prop extends AlignedAccess addr 8 where
  align : addr &&& 7 = 0
  no_ovf : addr.toNat + 7 < 2 ^ 64

/-- A byte access cannot raise an alignment exception. -/
theorem access_misaligned_1_false (addr : BitVec 64) :
    access_causes_misaligned_exception (Virtaddr addr) 1 false = false := by
  unfold access_causes_misaligned_exception is_aligned_vaddr Sail.BitVec.toNatInt
  simp [Int.tmod, LeanRV64D.Functions.not]

/-- Sail handles a byte access in a single transfer. -/
theorem split_misaligned_1 (addr : BitVec 64) :
    split_misaligned (Virtaddr addr) 1 = (pure (1, 1) : SailM (Int × Int)) := by
  funext s
  unfold split_misaligned is_aligned_vaddr Sail.BitVec.toNatInt
  simp [Int.tmod, pure, EStateM.pure]

/-- A byte access meets both alignment conditions at every address. -/
theorem aligned_access_1 (addr : BitVec 64) : AlignedAccess addr 1 := by
  exact
    { misalign := access_misaligned_1_false addr
      split := split_misaligned_1 addr }

/-- An aligned doubleword access raises no alignment exception. -/
theorem access_misaligned_8_aligned_false (addr : BitVec 64)
    (halign : addr &&& 7 = 0) :
    access_causes_misaligned_exception (Virtaddr addr) 8 false = false := by
  unfold access_causes_misaligned_exception is_aligned_vaddr Sail.BitVec.toNatInt
  have h_mod : addr.toNat % 8 = 0 := by
    have h := congrArg BitVec.toNat halign
    rw [BitVec.toNat_and] at h
    have h7 : (7 : BitVec 64).toNat = 7 := by decide
    have h0 : (0 : BitVec 64).toNat = 0 := by decide
    rw [h7, h0,
        show (7 : Nat) = 2^3 - 1 from by norm_num,
        Nat.and_two_pow_sub_one_eq_mod] at h
    exact h
  simp [Int.tmod, h_mod, LeanRV64D.Functions.not]

/-- Sail transfers an aligned doubleword in one piece. -/
theorem split_misaligned_aligned_8 (addr : BitVec 64)
    (halign : addr &&& 7 = 0) :
    split_misaligned (Virtaddr addr) 8 = (pure (1, 8) : SailM (Int × Int)) := by
  funext s
  unfold split_misaligned is_aligned_vaddr Sail.BitVec.toNatInt
  have h_mod : addr.toNat % 8 = 0 := by
    have h := congrArg BitVec.toNat halign
    rw [BitVec.toNat_and] at h
    have h7 : (7 : BitVec 64).toNat = 7 := by decide
    have h0 : (0 : BitVec 64).toNat = 0 := by decide
    rw [h7, h0,
        show (7 : Nat) = 2^3 - 1 from by norm_num,
        Nat.and_two_pow_sub_one_eq_mod] at h
    exact h
  simp [Int.tmod, h_mod, pure, EStateM.pure]

/-- An aligned word access raises no alignment exception. -/
theorem access_misaligned_4_aligned_false (addr : BitVec 64)
    (halign : addr &&& 3 = 0) :
    access_causes_misaligned_exception (Virtaddr addr) 4 false = false := by
  unfold access_causes_misaligned_exception is_aligned_vaddr Sail.BitVec.toNatInt
  have h_mod : addr.toNat % 4 = 0 := by
    have h := congrArg BitVec.toNat halign
    rw [BitVec.toNat_and] at h
    have h3 : (3 : BitVec 64).toNat = 3 := by decide
    have h0 : (0 : BitVec 64).toNat = 0 := by decide
    rw [h3, h0,
        show (3 : Nat) = 2^2 - 1 from by norm_num,
        Nat.and_two_pow_sub_one_eq_mod] at h
    exact h
  simp [Int.tmod, h_mod, LeanRV64D.Functions.not]

/-- Sail transfers an aligned word in one piece. -/
theorem split_misaligned_aligned_4 (addr : BitVec 64)
    (halign : addr &&& 3 = 0) :
    split_misaligned (Virtaddr addr) 4 = (pure (1, 4) : SailM (Int × Int)) := by
  funext s
  unfold split_misaligned is_aligned_vaddr Sail.BitVec.toNatInt
  have h_mod : addr.toNat % 4 = 0 := by
    have h := congrArg BitVec.toNat halign
    rw [BitVec.toNat_and] at h
    have h3 : (3 : BitVec 64).toNat = 3 := by decide
    have h0 : (0 : BitVec 64).toNat = 0 := by decide
    rw [h3, h0,
        show (3 : Nat) = 2^2 - 1 from by norm_num,
        Nat.and_two_pow_sub_one_eq_mod] at h
    exact h
  simp [Int.tmod, h_mod, pure, EStateM.pure]

/-- An aligned halfword access raises no alignment exception. -/
theorem access_misaligned_2_aligned_false (addr : BitVec 64)
    (halign : addr &&& 1 = 0) :
    access_causes_misaligned_exception (Virtaddr addr) 2 false = false := by
  unfold access_causes_misaligned_exception is_aligned_vaddr Sail.BitVec.toNatInt
  have h_mod : addr.toNat % 2 = 0 := by
    have h := congrArg BitVec.toNat halign
    rw [BitVec.toNat_and] at h
    have h1 : (1 : BitVec 64).toNat = 1 := by decide
    have h0 : (0 : BitVec 64).toNat = 0 := by decide
    rw [h1, h0,
        show (1 : Nat) = 2^1 - 1 from by norm_num,
        Nat.and_two_pow_sub_one_eq_mod] at h
    exact h
  simp [Int.tmod, h_mod, LeanRV64D.Functions.not]

/-- Sail transfers an aligned halfword in one piece. -/
theorem split_misaligned_aligned_2 (addr : BitVec 64)
    (halign : addr &&& 1 = 0) :
    split_misaligned (Virtaddr addr) 2 = (pure (1, 2) : SailM (Int × Int)) := by
  funext s
  unfold split_misaligned is_aligned_vaddr Sail.BitVec.toNatInt
  have h_mod : addr.toNat % 2 = 0 := by
    have h := congrArg BitVec.toNat halign
    rw [BitVec.toNat_and] at h
    have h1 : (1 : BitVec 64).toNat = 1 := by decide
    have h0 : (0 : BitVec 64).toNat = 0 := by decide
    rw [h1, h0,
        show (1 : Nat) = 2^1 - 1 from by norm_num,
        Nat.and_two_pow_sub_one_eq_mod] at h
    exact h
  simp [Int.tmod, h_mod, pure, EStateM.pure]

/-- The final byte of an aligned doubleword fits in the 64-bit address space. -/
theorem aligned_addr_no_ovf_of_align (addr : BitVec 64)
    (halign : addr &&& 7 = 0) :
    addr.toNat + 7 < 2 ^ 64 := by
  have h_mod : addr.toNat % 8 = 0 := by
    have h := congrArg BitVec.toNat halign
    rw [BitVec.toNat_and] at h
    have h7 : BitVec.toNat (7 : BitVec 64) = 7 := by decide
    have h0 : BitVec.toNat (0 : BitVec 64) = 0 := by decide
    rw [h7, h0] at h
    rw [show (7 : Nat) = 2^3 - 1 by norm_num, Nat.and_two_pow_sub_one_eq_mod] at h
    exact h
  have hlt : addr.toNat < 2 ^ 64 := addr.isLt
  omega

/-- Three zero low bits suffice for an aligned doubleword access without wraparound. -/
theorem aligned_dword_access_of_align (addr : BitVec 64) (h : addr &&& 7 = 0) :
    AlignedDwordAccess addr :=
  { misalign := access_misaligned_8_aligned_false addr h
    split := split_misaligned_aligned_8 addr h
    align := h
    no_ovf := aligned_addr_no_ovf_of_align addr h }

end

end

-- From jolt-qed, `JoltBytecode/InstructionEquivalence/ProofSupport/Memory/Basic.lean`.

section

open LeanRV64D

set_option linter.unusedVariables false
set_option linter.unusedSimpArgs false

open Sail Sail.ConcurrencyInterfaceV1 Sail.ConcurrencyInterfaceV1.PreSail LeanRV64D LeanRV64D.Functions
open Std.Do
open virtaddr MemoryAccessType mem_payload

set_option autoImplicit true

noncomputable section

/-- The Sail memory map contains a byte at `addr`. -/
abbrev MemBytePresentAt (s : SailState) (addr : Nat) : Prop :=
  ∃ b : BitVec 8, s.mem.get? addr = some b

/-- The Sail memory map contains all `width` bytes starting at `addr`. -/
abbrev MemBytesPresentAt (s : SailState) (addr : BitVec 64) (width : Nat) : Prop :=
  ∀ k : Nat, k < width → MemBytePresentAt s (addr.toNat + k)

/-- The optional lookup for a present byte succeeds. -/
theorem memBytePresent_isSome {s : SailState} {addr : Nat}
    (hpresent : MemBytePresentAt s addr) :
    (s.mem.get? addr).isSome = true := by
  rcases hpresent with ⟨b, hb⟩
  rw [hb]
  rfl

/-- Converting a natural number below 2^64 to a 64-bit vector and back preserves it. -/
theorem ofNat64_toNat_lt_pow64 (k : Nat) (hk : k < 2 ^ 64) :
    (BitVec.ofNat 64 k).toNat = k := by
  rw [BitVec.toNat_ofNat]
  exact Nat.mod_eq_of_lt hk

/-- Without overflow, adding a byte offset agrees with natural number addition. -/
theorem toNat_add_small_of_no_ovf (base : BitVec 64) (k : Nat)
    (h_no_ovf : base.toNat + k < 2 ^ 64) :
    (base + BitVec.ofNat 64 k).toNat = base.toNat + k := by
  have hk64 : k < 2 ^ 64 := by omega
  have hk_toNat := ofNat64_toNat_lt_pow64 k hk64
  have hadd := BitVec.toNat_add_of_lt
    (x := base) (y := BitVec.ofNat 64 k) (by simpa [hk_toNat] using h_no_ovf)
  simpa [hk_toNat] using hadd

/-- Each in-range offset gives a present byte at the corresponding nonwrapping address. -/
theorem MemBytesPresentAt.byte_addr
    {s : SailState} {base : BitVec 64} {width k : Nat}
    (hbytes : MemBytesPresentAt s base width)
    (hk : k < width)
    (h_no_ovf : base.toNat + k < 2 ^ 64) :
    MemBytePresentAt s (base + BitVec.ofNat 64 k).toNat := by
  simpa [toNat_add_small_of_no_ovf base k h_no_ovf] using hbytes k hk

namespace Assumptions.DwordPresent

end Assumptions.DwordPresent

/-- The byte at `addr` in Sail's memory, which `hpresent` shows is present.
Cost: one hash-map lookup. -/
def loaded_byte_at_nat (s : SailState) (addr : Nat)
    (hpresent : MemBytePresentAt s addr) : BitVec 8 :=
  (s.mem.get? addr).get (memBytePresent_isSome hpresent)

/-- The byte at `vaddr` in Sail's memory. Cost: one hash-map lookup. -/
def loaded_byte_at (s : SailState) (vaddr : BitVec 64)
    (hpresent : MemBytePresentAt s vaddr.toNat) : BitVec 8 :=
  loaded_byte_at_nat s vaddr.toNat hpresent

/-- The little-endian halfword at `vaddr`.
Cost: two hash-map lookups, one 64-bit addition and one concatenation. -/
def loaded_halfword_at (s : SailState) (vaddr : BitVec 64)
    (hbytes : MemBytesPresentAt s vaddr 2)
    (h_no_ovf : vaddr.toNat + 1 < 2 ^ 64) : BitVec 16 :=
  loaded_byte_at s (vaddr + 1)
      (hbytes.byte_addr (k := 1) (by omega) h_no_ovf) ++
  loaded_byte_at s vaddr
      (by simpa using hbytes 0 (by omega))

/-- The little-endian word at `vaddr`.
Cost: four hash-map lookups, three 64-bit additions and three concatenations. -/
def loaded_word_at (s : SailState) (vaddr : BitVec 64)
    (hbytes : MemBytesPresentAt s vaddr 4)
    (h_no_ovf : vaddr.toNat + 3 < 2 ^ 64) : BitVec 32 :=
  loaded_byte_at s (vaddr + 3)
      (hbytes.byte_addr (k := 3) (by omega) (by omega)) ++
  loaded_byte_at s (vaddr + 2)
      (hbytes.byte_addr (k := 2) (by omega) (by omega)) ++
  loaded_byte_at s (vaddr + 1)
      (hbytes.byte_addr (k := 1) (by omega) (by omega)) ++
  loaded_byte_at s vaddr
      (by simpa using hbytes 0 (by omega))

/-- The little-endian doubleword at `vaddr`.
Cost: eight hash-map lookups, seven 64-bit additions and seven concatenations. -/
def loaded_dword_at (s : SailState) (vaddr : BitVec 64)
    (hbytes : MemBytesPresentAt s vaddr 8)
    (h_no_ovf : vaddr.toNat + 7 < 2 ^ 64) : BitVec 64 :=
  loaded_byte_at s (vaddr + 7)
      (hbytes.byte_addr (k := 7) (by omega) (by omega)) ++
  loaded_byte_at s (vaddr + 6)
      (hbytes.byte_addr (k := 6) (by omega) (by omega)) ++
  loaded_byte_at s (vaddr + 5)
      (hbytes.byte_addr (k := 5) (by omega) (by omega)) ++
  loaded_byte_at s (vaddr + 4)
      (hbytes.byte_addr (k := 4) (by omega) (by omega)) ++
  loaded_byte_at s (vaddr + 3)
      (hbytes.byte_addr (k := 3) (by omega) (by omega)) ++
  loaded_byte_at s (vaddr + 2)
      (hbytes.byte_addr (k := 2) (by omega) (by omega)) ++
  loaded_byte_at s (vaddr + 1)
      (hbytes.byte_addr (k := 1) (by omega) (by omega)) ++
  loaded_byte_at s vaddr
      (by simpa using hbytes 0 (by omega))

/-- Sail reads the value in the register map without changing the state. -/
theorem readReg_eq (r : Register) (s : SailState) (v : RegisterType r)
    (h : s.regs.get? r = some v) :
    (LeanRV64D.readReg r : SailM (RegisterType r)) s = .ok v s := by
  unfold LeanRV64D.readReg Sail.ConcurrencyInterfaceV1.PreSail.readReg
  simp only [bind, EStateM.bind, pure, EStateM.pure,
             MonadStateOf.get, EStateM.get, getThe, get, h]

end

end

-- From jolt-qed, `JoltBytecode/InstructionEquivalence/ProofSupport/Memory/Read.lean`.

section

open LeanRV64D

set_option linter.unusedVariables false
set_option linter.unusedSimpArgs false

open Sail Sail.ConcurrencyInterfaceV1 Sail.ConcurrencyInterfaceV1.PreSail LeanRV64D LeanRV64D.Functions
open Std.Do
open virtaddr MemoryAccessType mem_payload

set_option autoImplicit true

noncomputable section

/-- For a present, nonwrapping doubleword, `readBytes` returns the stored value with no metadata. -/
theorem readBytes_8_eq_loaded_dword (addr : BitVec 64) (s : SailState)
    (hbytes : MemBytesPresentAt s addr 8)
    (h_no_ovf : addr.toNat + 7 < 2 ^ 64) :
    (Sail.ConcurrencyInterfaceV1.PreSail.readBytes 8 addr.toNat : SailM _) s =
    .ok (loaded_dword_at s addr hbytes h_no_ovf, none) s := by
  obtain ⟨b0, hb0'⟩ := hbytes 0 (by omega)
  obtain ⟨b1, hb1⟩ := hbytes 1 (by omega)
  obtain ⟨b2, hb2⟩ := hbytes 2 (by omega)
  obtain ⟨b3, hb3⟩ := hbytes 3 (by omega)
  obtain ⟨b4, hb4⟩ := hbytes 4 (by omega)
  obtain ⟨b5, hb5⟩ := hbytes 5 (by omega)
  obtain ⟨b6, hb6⟩ := hbytes 6 (by omega)
  obtain ⟨b7, hb7⟩ := hbytes 7 (by omega)
  have hb0 : s.mem.get? addr.toNat = some b0 := by simpa using hb0'
  simp only [Sail.ConcurrencyInterfaceV1.PreSail.readBytes, Sail.ConcurrencyInterfaceV1.PreSail.readByte,
             bind, EStateM.bind, pure, EStateM.pure,
             MonadStateOf.get, EStateM.get, getThe, get,
             hb0, hb1, hb2, hb3, hb4, hb5, hb6, hb7]
  unfold loaded_dword_at loaded_byte_at loaded_byte_at_nat
  simp only [hb0, hb1, hb2, hb3, hb4, hb5, hb6, hb7,
             show (addr + 1).toNat = addr.toNat + 1 from by apply BitVec.toNat_add_of_lt; simp; omega,
             show (addr + 2).toNat = addr.toNat + 2 from by apply BitVec.toNat_add_of_lt; simp; omega,
             show (addr + 3).toNat = addr.toNat + 3 from by apply BitVec.toNat_add_of_lt; simp; omega,
             show (addr + 4).toNat = addr.toNat + 4 from by apply BitVec.toNat_add_of_lt; simp; omega,
             show (addr + 5).toNat = addr.toNat + 5 from by apply BitVec.toNat_add_of_lt; simp; omega,
             show (addr + 6).toNat = addr.toNat + 6 from by apply BitVec.toNat_add_of_lt; simp; omega,
             show (addr + 7).toNat = addr.toNat + 7 from by apply BitVec.toNat_add_of_lt; simp; omega,
             Option.getD]
  rfl

/-- For a present byte, `readBytes` returns the stored value with no metadata. -/
theorem readBytes_1_eq_loaded_byte (addr : BitVec 64) (s : SailState)
    (hbytes : MemBytesPresentAt s addr 1) :
    (Sail.ConcurrencyInterfaceV1.PreSail.readBytes 1 addr.toNat : SailM _) s =
    .ok (loaded_byte_at s addr (by simpa using hbytes 0 (by omega)), none) s := by
  obtain ⟨b0, hb0'⟩ := hbytes 0 (by omega)
  have hb0 : s.mem.get? addr.toNat = some b0 := by simpa using hb0'
  simp only [Sail.ConcurrencyInterfaceV1.PreSail.readBytes, Sail.ConcurrencyInterfaceV1.PreSail.readByte,
             bind, EStateM.bind, pure, EStateM.pure,
             MonadStateOf.get, EStateM.get, getThe, get,
             hb0]
  unfold loaded_byte_at loaded_byte_at_nat
  simp only [hb0, Option.get_some]

/-- For a present, nonwrapping halfword, `readBytes` returns the stored value with no metadata. -/
theorem readBytes_2_eq_loaded_halfword (addr : BitVec 64) (s : SailState)
    (hbytes : MemBytesPresentAt s addr 2)
    (h_no_ovf : addr.toNat + 1 < 2 ^ 64) :
    (Sail.ConcurrencyInterfaceV1.PreSail.readBytes 2 addr.toNat : SailM _) s =
    .ok (loaded_halfword_at s addr hbytes h_no_ovf, none) s := by
  obtain ⟨b0, hb0'⟩ := hbytes 0 (by omega)
  obtain ⟨b1, hb1⟩ := hbytes 1 (by omega)
  have hb0 : s.mem.get? addr.toNat = some b0 := by simpa using hb0'
  simp only [Sail.ConcurrencyInterfaceV1.PreSail.readBytes, Sail.ConcurrencyInterfaceV1.PreSail.readByte,
             bind, EStateM.bind, pure, EStateM.pure,
             MonadStateOf.get, EStateM.get, getThe, get,
             hb0, hb1]
  unfold loaded_halfword_at loaded_byte_at loaded_byte_at_nat
  simp only [hb0, hb1,
             show (addr + 1).toNat = addr.toNat + 1 from by apply BitVec.toNat_add_of_lt; simp; omega,
             Option.get_some]
  rfl

/-- For a present, nonwrapping word, `readBytes` returns the stored value with no metadata. -/
theorem readBytes_4_eq_loaded_word (addr : BitVec 64) (s : SailState)
    (hbytes : MemBytesPresentAt s addr 4)
    (h_no_ovf : addr.toNat + 3 < 2 ^ 64) :
    (Sail.ConcurrencyInterfaceV1.PreSail.readBytes 4 addr.toNat : SailM _) s =
    .ok (loaded_word_at s addr hbytes h_no_ovf, none) s := by
  obtain ⟨b0, hb0'⟩ := hbytes 0 (by omega)
  obtain ⟨b1, hb1⟩ := hbytes 1 (by omega)
  obtain ⟨b2, hb2⟩ := hbytes 2 (by omega)
  obtain ⟨b3, hb3⟩ := hbytes 3 (by omega)
  have hb0 : s.mem.get? addr.toNat = some b0 := by simpa using hb0'
  simp only [Sail.ConcurrencyInterfaceV1.PreSail.readBytes, Sail.ConcurrencyInterfaceV1.PreSail.readByte,
             bind, EStateM.bind, pure, EStateM.pure,
             MonadStateOf.get, EStateM.get, getThe, get,
             hb0, hb1, hb2, hb3]
  unfold loaded_word_at loaded_byte_at loaded_byte_at_nat
  simp only [hb0, hb1, hb2, hb3,
             show (addr + 1).toNat = addr.toNat + 1 from by apply BitVec.toNat_add_of_lt; simp; omega,
             show (addr + 2).toNat = addr.toNat + 2 from by apply BitVec.toNat_add_of_lt; simp; omega,
             show (addr + 3).toNat = addr.toNat + 3 from by apply BitVec.toNat_add_of_lt; simp; omega,
             Option.get_some]
  rfl

/-- A plain RAM read of a present byte returns its value and the default metadata. -/
theorem read_ram_1_eq_loaded_byte (addr : BitVec 64) (s : SailState)
    (hbytes : MemBytesPresentAt s addr 1) :
    LeanRV64D.Functions.read_ram read_kind.Read_plain (physaddr.Physaddr addr) 1 false s =
    .ok (loaded_byte_at s addr (by simpa using hbytes 0 (by omega)), default_meta) s := by
  dsimp [LeanRV64D.Functions.read_ram,
         LeanRV64D.ConcurrencyInterfaceV1.sail_mem_read,
         Sail.ConcurrencyInterfaceV1.PreSail.sail_mem_read,
         default_meta]
  simp only [bind, EStateM.bind, pure, EStateM.pure]
  rw [readBytes_1_eq_loaded_byte addr s hbytes]
  simp [EStateM.pure]

/-- A plain RAM read of a present, nonwrapping halfword returns its value and the default metadata. -/
theorem read_ram_2_eq_loaded_halfword (addr : BitVec 64) (s : SailState)
    (hbytes : MemBytesPresentAt s addr 2)
    (h_no_ovf : addr.toNat + 1 < 2 ^ 64) :
    LeanRV64D.Functions.read_ram read_kind.Read_plain (physaddr.Physaddr addr) 2 false s =
    .ok (loaded_halfword_at s addr hbytes h_no_ovf, default_meta) s := by
  dsimp [LeanRV64D.Functions.read_ram,
         LeanRV64D.ConcurrencyInterfaceV1.sail_mem_read,
         Sail.ConcurrencyInterfaceV1.PreSail.sail_mem_read,
         default_meta]
  simp only [bind, EStateM.bind, pure, EStateM.pure]
  rw [readBytes_2_eq_loaded_halfword addr s hbytes h_no_ovf]
  simp [EStateM.pure]

/-- A plain RAM read of a present, nonwrapping word returns its value and the default metadata. -/
theorem read_ram_4_eq_loaded_word (addr : BitVec 64) (s : SailState)
    (hbytes : MemBytesPresentAt s addr 4)
    (h_no_ovf : addr.toNat + 3 < 2 ^ 64) :
    LeanRV64D.Functions.read_ram read_kind.Read_plain (physaddr.Physaddr addr) 4 false s =
    .ok (loaded_word_at s addr hbytes h_no_ovf, default_meta) s := by
  dsimp [LeanRV64D.Functions.read_ram,
         LeanRV64D.ConcurrencyInterfaceV1.sail_mem_read,
         Sail.ConcurrencyInterfaceV1.PreSail.sail_mem_read,
         default_meta]
  simp only [bind, EStateM.bind, pure, EStateM.pure]
  rw [readBytes_4_eq_loaded_word addr s hbytes h_no_ovf]
  simp [EStateM.pure]

/-- A plain RAM read of a present, nonwrapping doubleword returns its value and the default metadata. -/
theorem read_ram_eq_loaded_dword (addr : BitVec 64) (s : SailState)
    (hbytes : MemBytesPresentAt s addr 8)
    (h_no_ovf : addr.toNat + 7 < 2 ^ 64) :
    LeanRV64D.Functions.read_ram read_kind.Read_plain (physaddr.Physaddr addr) 8 false s =
    .ok (loaded_dword_at s addr hbytes h_no_ovf, default_meta) s := by
  dsimp [LeanRV64D.Functions.read_ram,
         LeanRV64D.ConcurrencyInterfaceV1.sail_mem_read,
         Sail.ConcurrencyInterfaceV1.PreSail.sail_mem_read,
         default_meta]
  simp only [bind, EStateM.bind, pure, EStateM.pure]
  rw [readBytes_8_eq_loaded_dword addr s hbytes h_no_ovf]
  simp [EStateM.pure]

namespace JoltISA

end JoltISA

end

end
