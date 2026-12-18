/-
Adapted from LayerZero-Labs/jolt-qed (revision in THIRD_PARTY_NOTICES.md):
  JoltConstraints/translation/program.lean
  JoltConstraints/theorems/layout_facts.lean
  JoltConstraints/theorems/execution_facts.lean
  JoltConstraints/theorems/WholeRun/Init.lean
Licensed under the Apache License, Version 2.0 (LICENSE-APACHE at the repository root).
Changes: only the declarations BinaryJoltQed uses are kept; the comment on `Register` gives its
constructor count, 177, separately from the proof bound 181; `init_state` has a docstring; the files
are merged in dependency order, each in its own section; the open of the `JoltConstraints`
namespace, which no longer exists, is removed; Rust citations name items at the pinned upstream revision
(see `Hart/README.md`) instead of line ranges; the docstrings of executable definitions state a cost
bound, and those that had no docstring now have one; the notes on `program.lean` definitions that were
not ported are removed; the macro `registers_kept_auto`, which applied jolt-qed's `RegistersKept` rules
(not ported) and had no uses, is removed; comments about Rust that were not checked at that revision now
describe the Lean definitions or cite the checked Rust items, or are removed; comments on declarations
that were not ported and the TODO notes are removed; the section comments are removed and the module
comment names the declarations; the comment on the memory map of `init_state` no longer describes
jolt-qed's `JoltISA.initialState`; the layout and step lemmas document their guarantees.
-/
import BinaryJoltQed.Hart.Platform

/-!
# Initial register values and memory for the Sail processor

`ramPmaRegion`, `initialRegisterValue`, `init_state`, the layout lemma
`new_lowest_address_ge_half_ram`, the register lemmas `init_state_registers_present`,
`readable_of_present` and `init_state_register`, and the lemmas `WholeRun.stepInvariant_init_state`,
`WholeRun.stepInvariant_systemProject`, `WholeRun.stepInvariant_setMisa`,
`WholeRun.stepInvariant_sailRegs` and `WholeRun.stepInvariant_withMem`.

The sections below keep the names, statements and proofs of jolt-qed.
-/

-- From jolt-qed, `JoltConstraints/translation/program.lean`.

section

open LeanRV64D

set_option autoImplicit false

/-- The `Fintype` instance uses 181 as an upper bound for the 177 constructors of
Sail's `Register` enumeration in `LeanRV64D/Defs.lean`. -/
theorem LeanRV64D.Register.ctorIdx_lt (r : Register) : r.ctorIdx < 181 := by
  cases r <;> decide

/-- A constructor index determines a unique Sail register. -/
theorem LeanRV64D.Register.ctorIdx_injective : Function.Injective Register.ctorIdx := fun a b h =>
  (Register.ofNat_ctorIdx a).symm.trans ((congrArg Register.ofNat h).trans (Register.ofNat_ctorIdx b))

noncomputable instance : Fintype Register :=
  haveI : Finite Register :=
    Finite.of_injective (β := Fin 181) (fun r => ⟨r.ctorIdx, r.ctorIdx_lt⟩)
      (fun _ _ h => Register.ctorIdx_injective (congrArg Fin.val h))
  Fintype.ofFinite Register

/-- The memory region of a RAM of `ramSize` bytes starting at `RAM_START_ADDRESS`.
Cost: one record and two `BitVec.ofNat` conversions, the one of `ramSize` linear in its bit
length. -/
def ramPmaRegion (ramSize : Nat) : PMA_Region :=
  { base := BitVec.ofNat 64 JoltISA.RAM_START_ADDRESS
    size := BitVec.ofNat 64 ramSize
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
    include_in_device_tree := false }

/-- The initial value of `register` in Jolt's initial Sail state.
`tracer/src/emulator/cpu.rs::Cpu::new` starts in Machine mode with every integer and virtual
register and every CSR at zero, then writes 0x800000008014312f to misa;
`tracer/src/emulator/mod.rs::Emulator::setup_program` sets the PC to the ELF entry. `hart_state`
and `pma_regions` are Sail registers; every register not listed takes its type's `default`.
Cost: one match on the register; for `pma_regions`, that of `ramPmaRegion ramSize`. -/
def initialRegisterValue (entryAddress : BitVec 64) (ramSize : Nat)
    (register : Register) : RegisterType register :=
  match register with
  | .PC | .nextPC => entryAddress
  | .misa => 0x800000008014312f
  | .cur_privilege => .Machine
  | .hart_state => .HART_ACTIVE ()
  | .pma_regions => [ramPmaRegion ramSize]
  | register => by cases register <;> exact default

/-- Jolt's initial state: every Sail register at `initialRegisterValue entryAddress ram.size`, the
bytes of `ram` from `RAM_START_ADDRESS` on, zero virtual registers, the panic flag cleared and the
advice tape rewound.
Cost: one fold over the 177 registers, each one `initialRegisterValue` call and one hash-map
insert, and one fold over the bytes of `ram`, each one addition and one hash-map insert; the
additions are linear in the bit length of the address. It is noncomputable, since
`Finset.univ.toList` and `Fintype.ofFinite` use choice. -/
noncomputable def init_state
    (entryAddress : BitVec 64)
    (ram : Array (BitVec 8))
    (io : JoltDevice)
    (adviceTape : JoltAdviceTape)
    (hostIO : JoltHostIOConfig := {}) :
    SailJoltState :=

  -- In the Lean model the 32 integer registers are in Sail's register map, not in `vregs`,
  -- so every Sail register gets its `initialRegisterValue` here.
  let registers : Std.ExtDHashMap Register RegisterType :=
    (Finset.univ.toList : List Register).foldl
      (fun regs r => regs.insert r (initialRegisterValue entryAddress ram.size r))
      {}

  -- The bytes of `ram`, from `RAM_START_ADDRESS` on.
  let memory : Std.ExtHashMap Nat (BitVec 8) :=
    ram.toList.zipIdx.foldl
      (fun mem (byte, offset) => mem.insert (JoltISA.RAM_START_ADDRESS + offset) byte)
      {}

  let sail : SailState :=
    { regs := registers
      mem := memory
      choiceState := ()
      tags := ()
      cycleCount := 0
      sailOutput := #[] }

  { sail := sail
    vregs := fun _ => 0 -- `Cpu::new` sets every entry of `x`, virtual registers included, to zero.
    jolt_device := { io with panic := false }
    adviceTape := { adviceTape with readPosition := 0 }
    hostIO := hostIO
  }

end

-- From jolt-qed, `JoltConstraints/theorems/layout_facts.lean`.

section

open LeanRV64D

set_option autoImplicit false

/-- An Option step succeeds exactly when its first part does and the rest succeeds from
that result. Rewriting with it walks a do-block one line at a time. -/
theorem bind_some_iff {Value Result : Type} (first : Option Value)
    (next : Value → Option Result) (result : Result) :
    (first >>= next) = some result ↔ ∃ value, first = some value ∧ next value = some result :=
  Option.bind_eq_some_iff

/-- A checked addition that succeeds gives the sum, and the sum fits in 64 bits. -/
theorem checkedAdd_some {first second total : Nat}
    (added : MemoryLayout.checkedAdd first second = some total) :
    total = first + second ∧ first + second < 2 ^ 64 := by
  unfold MemoryLayout.checkedAdd at added
  split at added
  · rename_i fits
    cases added
    exact ⟨rfl, fits⟩
  · cases added

/-- A checked subtraction that succeeds gives the difference, without going below 0. -/
theorem checkedSub_some {first second total : Nat}
    (subtracted : MemoryLayout.checkedSub first second = some total) :
    total = first - second ∧ second ≤ first := by
  unfold MemoryLayout.checkedSub at subtracted
  split at subtracted
  · rename_i fits
    cases subtracted
    exact ⟨rfl, fits⟩
  · cases subtracted

/-- A checked multiplication that succeeds gives the product. -/
theorem checkedMul_some {first second total : Nat}
    (multiplied : MemoryLayout.checkedMul first second = some total) :
    total = first * second := by
  unfold MemoryLayout.checkedMul at multiplied
  split at multiplied
  · cases multiplied
    rfl
  · cases multiplied

/-- The advice regions have the requested sizes and are adjacent. The first starts
`ioBytes` below RAM and both end below 2^64.
See `common/src/jolt_device.rs::MemoryLayout::try_new` at the pinned upstream revision. -/
theorem adviceRegions_some {trustedSize untrustedSize ioBytes : Nat}
    {trustedStart trustedEnd untrustedStart untrustedEnd : Nat}
    (placed : MemoryLayout.adviceRegions trustedSize untrustedSize ioBytes =
      some (trustedStart, trustedEnd, untrustedStart, untrustedEnd)) :
    trustedEnd = trustedStart + trustedSize ∧
    untrustedEnd = untrustedStart + untrustedSize ∧
    (untrustedStart = trustedEnd ∨ trustedStart = untrustedEnd) ∧
    (trustedStart = JoltISA.RAM_START_ADDRESS - ioBytes ∨
      untrustedStart = JoltISA.RAM_START_ADDRESS - ioBytes) ∧
    trustedEnd < 2 ^ 64 ∧ untrustedEnd < 2 ^ 64 := by
  unfold MemoryLayout.adviceRegions at placed
  rw [bind_some_iff] at placed
  obtain ⟨start, subtracted, placed⟩ := placed
  split at placed
  · cases placed
  obtain ⟨startIs, _⟩ := checkedSub_some subtracted
  split at placed
  · -- trusted goes first, untrusted starts where it ends
    rw [bind_some_iff] at placed
    obtain ⟨trustedTop, trustedAdded, placed⟩ := placed
    rw [bind_some_iff] at placed
    obtain ⟨untrustedTop, untrustedAdded, placed⟩ := placed
    cases placed
    obtain ⟨trustedTopIs, trustedTopFits⟩ := checkedAdd_some trustedAdded
    obtain ⟨untrustedTopIs, untrustedTopFits⟩ := checkedAdd_some untrustedAdded
    omega
  · -- untrusted goes first, trusted starts where it ends
    rw [bind_some_iff] at placed
    obtain ⟨untrustedTop, untrustedAdded, placed⟩ := placed
    rw [bind_some_iff] at placed
    obtain ⟨trustedTop, trustedAdded, placed⟩ := placed
    cases placed
    obtain ⟨trustedTopIs, trustedTopFits⟩ := checkedAdd_some trustedAdded
    obtain ⟨untrustedTopIs, untrustedTopFits⟩ := checkedAdd_some untrustedAdded
    omega

/-- The checked padded start excludes zero in either advice ordering. -/
theorem adviceRegions_starts_pos {trustedSize untrustedSize ioBytes : Nat}
    {trustedStart trustedEnd untrustedStart untrustedEnd : Nat}
    (placed : MemoryLayout.adviceRegions trustedSize untrustedSize ioBytes =
      some (trustedStart, trustedEnd, untrustedStart, untrustedEnd)) :
    0 < trustedStart ∧ 0 < untrustedStart := by
  unfold MemoryLayout.adviceRegions at placed
  rw [bind_some_iff] at placed
  obtain ⟨start, _, placed⟩ := placed
  split at placed
  · cases placed
  rename_i nonzero
  split at placed <;>
    rw [bind_some_iff] at placed <;>
    obtain ⟨firstEnd, firstAdded, placed⟩ := placed <;>
    rw [bind_some_iff] at placed <;>
    obtain ⟨_, _, placed⟩ := placed <;>
    cases placed <;>
    obtain ⟨_, _⟩ := checkedAdd_some firstAdded <;>
    omega

/-- The smaller advice start is exactly the checked allocation start.
For example, swapping advice capacities changes their order but not this minimum. -/
private theorem adviceRegions_min_start {trusted untrusted bytes ts te us ue : Nat}
    (placed : MemoryLayout.adviceRegions trusted untrusted bytes = some (ts, te, us, ue)) :
    min ts us = JoltISA.RAM_START_ADDRESS - bytes := by
  unfold MemoryLayout.adviceRegions at placed
  rw [bind_some_iff] at placed
  obtain ⟨start, subtracted, placed⟩ := placed
  have startIs := (checkedSub_some subtracted).1
  split at placed
  · cases placed
  split at placed <;>
    rw [bind_some_iff] at placed <;>
    obtain ⟨middle, added, placed⟩ := placed <;>
    rw [bind_some_iff] at placed <;>
    obtain ⟨_, _, placed⟩ := placed <;>
    cases placed <;>
    obtain ⟨_, _⟩ := checkedAdd_some added <;>
    omega

private theorem adviceRegions_power_lower_bound (trusted untrusted total bytes : Nat)
    (ts te us ue : Nat)
    (multiplied : MemoryLayout.checkedMul (total / 8).nextPowerOfTwo 8 = some bytes)
    (placed : MemoryLayout.adviceRegions trusted untrusted bytes = some (ts, te, us, ue)) :
    0x40000000 ≤ ts ∧ 0x40000000 ≤ us := by
  obtain ⟨teIs, ueIs, adjacent, starts, _, _⟩ := adviceRegions_some placed
  obtain ⟨tsPositive, usPositive⟩ := adviceRegions_starts_pos placed
  have bytesIs := checkedMul_some multiplied
  obtain ⟨n, power⟩ := Nat.isPowerOfTwo_nextPowerOfTwo (total / 8)
  have bytesPower : bytes = 2 ^ (n + 3) := by
    rw [bytesIs, power, Nat.pow_add]
  have bytesSmall : bytes < 2 ^ 31 := by
    rcases starts with start | start <;> simp only [JoltISA.RAM_START_ADDRESS] at start <;> omega
  have exponent : n + 3 < 31 := by
    rw [bytesPower] at bytesSmall
    exact (Nat.pow_lt_pow_iff_right (by decide : 1 < 2)).mp bytesSmall
  have half : bytes ≤ 2 ^ 30 := by
    rw [bytesPower]
    exact Nat.pow_le_pow_right (by decide) (by omega)
  have minimum := adviceRegions_min_start placed
  simp only [JoltISA.RAM_START_ADDRESS] at minimum
  omega

/-- A valid layout starts at or above `0x40000000`, half the RAM base address. -/
theorem new_lowest_address_ge_half_ram (config : MemoryConfig) (layout : MemoryLayout)
    (built : MemoryLayout.new config = some layout) :
    0x40000000 ≤ layout.get_lowest_address.toNat := by
  unfold MemoryLayout.new at built
  repeat' (rw [bind_some_iff] at built; obtain ⟨_, _, built⟩ := built)
  cases built
  have bounds := adviceRegions_power_lower_bound _ _ _ _ _ _ _ _
    (by assumption) (by assumption)
  obtain ⟨_, _, _, _, _, _⟩ := adviceRegions_some (by assumption)
  unfold MemoryLayout.get_lowest_address
  split <;> simp only [BitVec.toNat_ofNat] <;> omega

end

-- From jolt-qed, `JoltConstraints/theorems/execution_facts.lean`.

section

open LeanRV64D

set_option autoImplicit false

open Sail Sail.ConcurrencyInterfaceV1 Sail.ConcurrencyInterfaceV1.PreSail LeanRV64D LeanRV64D.Functions

/-- Every Sail register has a value in the register map. -/
def AllRegistersPresent (sail : SailState) : Prop :=
  ∀ register : Register, (sail.regs.get? register).isSome

/-- Inserting a value for every register in a list leaves each of them in the map,
along with whatever was there before. -/
theorem fold_insert_contains (value : (register : Register) → RegisterType register) :
    ∀ (registers : List Register) (start : Std.ExtDHashMap Register RegisterType)
      (register : Register),
      register ∈ registers ∨ start.contains register = true →
      (registers.foldl (fun map next => map.insert next (value next)) start).contains
        register = true := by
  intro registers
  induction registers with
  | nil =>
    intro start register present
    rcases present with member | inStart
    · exact absurd member List.not_mem_nil
    · exact inStart
  | cons head tail ih =>
    intro start register present
    rw [List.foldl_cons]
    apply ih
    rcases present with member | inStart
    · rcases List.mem_cons.mp member with isHead | inTail
      · right
        rw [isHead]
        exact Std.ExtDHashMap.contains_insert_self
      · left
        exact inTail
    · right
      rw [Std.ExtDHashMap.contains_insert, inStart, Bool.or_true]

/-- The initial state puts every register in the map. -/
theorem init_state_registers_present (entryAddress : BitVec 64) (ram : Array (BitVec 8))
    (device : JoltDevice) (adviceTape : JoltAdviceTape) (hostIO : JoltHostIOConfig) :
    AllRegistersPresent (init_state entryAddress ram device adviceTape hostIO).sail := by
  intro register
  unfold init_state
  rw [Std.ExtDHashMap.isSome_get?_eq_contains]
  exact fold_insert_contains _ _ _ register
    (Or.inl (Finset.mem_toList.mpr (Finset.mem_univ register)))

namespace SailStateUnchanged

end SailStateUnchanged

namespace RegistersKept

end RegistersKept

/-- Every integer register can be read when every Sail register is present. -/
theorem readable_of_present (sail : SailState) (present : AllRegistersPresent sail)
    (register : regidx) : Assumptions.XRegReadable register sail := by
  refine ⟨?_⟩
  obtain ⟨index⟩ := register
  simp only [rX_bits, rX, regval_from_reg]
  split <;> simp only [bind, EStateM.bind, pure, EStateM.pure]
  · -- x0 is read as zero without looking it up
    exact ⟨_, rfl⟩
  all_goals
    rw [readReg_eq_of_get? _ sail _ (Option.isSome_iff_exists.mp (present _)).choose_spec]
    exact ⟨_, rfl⟩

/-- After inserting a value for every register in a list, a listed register holds its
value and any other register keeps what it had. -/
theorem fold_insert_get (value : (register : Register) → RegisterType register) :
    ∀ (registers : List Register) (start : Std.ExtDHashMap Register RegisterType)
      (register : Register),
      (registers.foldl (fun map next => map.insert next (value next)) start).get? register =
        if register ∈ registers then some (value register) else start.get? register := by
  intro registers
  induction registers with
  | nil =>
    intro start register
    rw [ite_eq_right List.not_mem_nil]
    rfl
  | cons head tail ih =>
    intro start register
    rw [List.foldl_cons, ih]
    by_cases inTail : register ∈ tail
    · rw [ite_eq_left inTail, ite_eq_left (List.mem_cons_of_mem _ inTail)]
    · rw [ite_eq_right inTail]
      by_cases isHead : head = register
      · subst isHead
        rw [Std.ExtDHashMap.get?_insert_self, ite_eq_left List.mem_cons_self]
      · rw [Std.ExtDHashMap.get?_insert, dite_eq_right (by rw [beq_iff_eq]; exact isHead)]
        rw [ite_eq_right (fun member => by
          rcases List.mem_cons.mp member with same | later
          · exact isHead same.symm
          · exact inTail later)]

/-- The initial state holds each register's initial value. -/
theorem init_state_register (entryAddress : BitVec 64) (ram : Array (BitVec 8))
    (device : JoltDevice) (adviceTape : JoltAdviceTape) (hostIO : JoltHostIOConfig)
    (register : Register) :
    (init_state entryAddress ram device adviceTape hostIO).sail.regs.get? register =
      some (initialRegisterValue entryAddress ram.size register) := by
  unfold init_state
  dsimp only
  rw [fold_insert_get, ite_eq_left (Finset.mem_toList.mpr (Finset.mem_univ register))]

namespace JoltISA.Mmu

end JoltISA.Mmu

end

-- From jolt-qed, `JoltConstraints/theorems/WholeRun/Init.lean`.

section

open Sail Sail.ConcurrencyInterfaceV1 Sail.ConcurrencyInterfaceV1.PreSail LeanRV64D
  LeanRV64D.Functions

set_option autoImplicit false

noncomputable section

namespace WholeRun

open JoltISA

/-- The initial Sail state satisfies the register conditions for a step. -/
theorem stepInvariant_init_state (entry : BitVec 64) (ram : Array (BitVec 8))
    (device : JoltDevice) (tape : JoltAdviceTape) :
    Step.StepInvariant (init_state entry ram device tape).sail where
  present r := ⟨Option.isSome_iff_exists.mp (init_state_registers_present entry ram device tape {} r)⟩
  active := by rw [init_state_register]; rfl
  machine := by rw [init_state_register]; rfl
  mie_zero := by rw [init_state_register]; rfl
  mideleg_zero := by rw [init_state_register]; rfl
  misa_c := ⟨_, init_state_register .., by
    show _get_Misa_C (0x800000008014312f : BitVec 64) = 1#1
    decide⟩
  elp_none := by rw [init_state_register]; rfl

/-- Projecting the system registers preserves the step invariant. -/
theorem stepInvariant_systemProject (js : SailJoltState) (hinv : Step.StepInvariant js.sail) :
    Step.StepInvariant (System.systemProject js) := by
  refine hinv.of_agree (fun r hr => ?_) (fun r => ?_)
  · exact Step.systemProject_get?_of_not_overlaid js (Step.not_overlaid_of_invariantReg hr)
  · by_cases ho : Step.Overlaid r
    · exact Step.systemProject_overlaid_present js ho
    · obtain ⟨v, hv⟩ := (hinv.present r).exists_value
      exact ⟨v, by rw [Step.systemProject_get?_of_not_overlaid js ho]; exact hv⟩

/-- Writing `misa` preserves the step invariant if the C bit stays set. -/
theorem stepInvariant_setMisa {s : SailState} (hinv : Step.StepInvariant s)
    (v : RegisterType Register.misa) (hv : _get_Misa_C v = 1#1) :
    Step.StepInvariant (Step.setReg s Register.misa v) where
  present := Step.setReg_present s _ v hinv.present
  active := by rw [Step.setReg_get?_ne s v (by decide)]; exact hinv.active
  machine := by rw [Step.setReg_get?_ne s v (by decide)]; exact hinv.machine
  mie_zero := by rw [Step.setReg_get?_ne s v (by decide)]; exact hinv.mie_zero
  mideleg_zero := by rw [Step.setReg_get?_ne s v (by decide)]; exact hinv.mideleg_zero
  misa_c := ⟨v, Std.ExtDHashMap.get?_insert_self, hv⟩
  elp_none := by rw [Step.setReg_get?_ne s v (by decide)]; exact hinv.elp_none

/-- Installing the program counter, counters and platform registers preserves the step invariant. -/
theorem stepInvariant_sailRegs (jt : SailJoltState) (hinv : Step.StepInvariant jt.sail)
    (pc m : BitVec 64) (inc : Bool) : Step.StepInvariant (sailRegs jt pc m inc) :=
  stepInvariant_setMisa
    (((((stepInvariant_systemProject jt hinv).setReg _ _ (by simp [Step.invariantReg])).setReg _ _
      (by simp [Step.invariantReg])).setReg _ _ (by simp [Step.invariantReg])).setReg _ _
      (by simp [Step.invariantReg]))
    _ resetMisa_c

/-- Replacing the memory map preserves the step invariant. -/
theorem stepInvariant_withMem {s : SailState} (hinv : Step.StepInvariant s)
    (mem : Std.ExtHashMap Nat (BitVec 8)) : Step.StepInvariant { s with mem := mem } :=
  hinv.of_agree (fun _ _ => rfl) (fun r => ⟨(hinv.present r).exists_value⟩)

end WholeRun

end

end
