/-
Adapted from LayerZero-Labs/jolt-qed (revision in THIRD_PARTY_NOTICES.md):
  JoltBytecode/JoltISA/JoltDevice.lean
  JoltBytecode/JoltISA/Core.lean
  JoltBytecode/JoltISA/VirtualRegisters.lean
  JoltBytecode/JoltISA/SystemCSR.lean
  JoltBytecode/JoltISA/SystemProjection.lean
  JoltBytecode/Assumptions.lean
  JoltBytecode/HartConfig.lean
Copyright (c) 2026 Ari. All rights reserved.
Licensed under the Apache License, Version 2.0 (LICENSE-APACHE at the repository root).
Changes: only the declarations BinaryJoltQed uses are kept; the files are merged in dependency
order, each in its own section; em-dashes in comments are colons; Rust citations name items at the
pinned upstream revision (see `Hart/README.md`) instead of line ranges, and the docstrings of
`LoadPmpOk`, `StorePmpOk` and `AtomicPmpOk` state the corresponding Sail checks.
The docstrings of executable definitions give cost bounds. Three headings over definitions
that were not ported are removed; comments about Rust that were not checked at that revision now describe the Lean
definitions or cite the checked Rust items, or are removed; the docstring of `alignUp8` covers aligned
inputs of any size; an empty heading, the TODO notes and comments on declarations that were not ported
are removed; section banners and the comments on the fields `codeRegion` and `halted` are removed; the
section comments are removed and the module comment names the declarations; the docstrings describe
the register assumptions and PMP check. The docstring of `System.systemProject` gives the
`mstatus` value. The docstring of `SystemCSR` names the expander functions that return
`ExpansionError::UnsupportedCsr`.
-/
import LeanRV64D
import Batteries.Tactic.OpenPrivate
import Mathlib.Algebra.Group.Nat.Defs
import Mathlib.Algebra.Order.Ring.Star
import Mathlib.Algebra.Order.Star.Int
import Mathlib.Data.Nat.Log
import Mathlib.Tactic.DeriveFintype
import Mathlib.Tactic.IntervalCases
import Std.Data.ExtHashMap
import Mathlib.Data.BitVec
import Mathlib.Data.Nat.Basic
import Mathlib.Order.Basic

/-!
# Jolt's hart state

`MemoryConfig`, `MemoryLayout`, `MemoryLayout.new`, `JoltDevice`, `SailState`, `SailJoltState`,
the virtual-register constants `JoltISA.reservationWReg` through `JoltISA.mstatusVReg`,
`JoltISA.SystemCSR`, `System.systemProject`, the predicates in `Assumptions` and the lemmas in
`HartConfig`.

The sections below keep the names, statements and proofs of jolt-qed.
-/

-- From jolt-qed, `JoltBytecode/JoltISA/JoltDevice.lean`.

section

set_option autoImplicit false

namespace JoltISA

-- Rust: jolt/common/src/constants.rs::RAM_START_ADDRESS
/-- The first RAM address. Cost: O(1), a literal. -/
def RAM_START_ADDRESS : Nat := 0x80000000

-- Rust: jolt/common/src/constants.rs::STACK_CANARY_SIZE
/-- The bytes reserved between the program and the stack. Cost: O(1), a literal. -/
def STACK_CANARY_SIZE : Nat := 128

end JoltISA

-- Rust: jolt/common/src/jolt_device.rs::MemoryConfig at the pinned upstream revision
/-- Size limits for Jolt's I/O, advice, stack and heap, with an optional program size. -/
structure MemoryConfig where
  max_input_size : BitVec 64
  max_trusted_advice_size : BitVec 64
  max_untrusted_advice_size : BitVec 64
  max_output_size : BitVec 64
  stack_size : BitVec 64
  heap_size : BitVec 64
  program_size : Option (BitVec 64)

-- Rust: jolt/common/src/jolt_device.rs::MemoryLayout
/-- Addresses and sizes of the regions in Jolt's memory map. -/
structure MemoryLayout where
  program_size : BitVec 64
  max_trusted_advice_size : BitVec 64
  trusted_advice_start : BitVec 64
  trusted_advice_end : BitVec 64
  max_untrusted_advice_size : BitVec 64
  untrusted_advice_start : BitVec 64
  untrusted_advice_end : BitVec 64
  max_input_size : BitVec 64
  max_output_size : BitVec 64
  input_start : BitVec 64
  input_end : BitVec 64
  output_start : BitVec 64
  output_end : BitVec 64
  stack_size : BitVec 64
  stack_end : BitVec 64
  heap_size : BitVec 64
  heap_end : BitVec 64
  io_end : BitVec 64
  deriving DecidableEq

namespace MemoryLayout

-- Arithmetic is on Nat. `new` models `common/src/jolt_device.rs::MemoryLayout::try_new` at the
-- pinned upstream revision, erasing error variants: `Ok layout` becomes `some layout`, and every
-- `Err` becomes `none`. There `MemoryLayout::new` calls `try_new` and panics on an `Err`.

/-- `a + b` if it is below 2^64.
Cost: on success two additions and one comparison with 2^64, otherwise one addition and the
comparison; each is linear in the bit lengths of `a` and `b`. -/
def checkedAdd (a b : Nat) : Option Nat :=
  if a + b < 2 ^ 64 then some (a + b) else none

/-- `a - b` if `b ≤ a`. Cost: one comparison and, on success, one subtraction of natural numbers,
each linear in the bit lengths of `a` and `b`. -/
def checkedSub (a b : Nat) : Option Nat :=
  if b ≤ a then some (a - b) else none

/-- `a * b` if it is below 2^64.
Cost: on success two multiplications and one comparison with 2^64, otherwise one multiplication
and the comparison; each multiplication is at most quadratic in the bit lengths of `a` and `b`. -/
def checkedMul (a b : Nat) : Option Nat :=
  if a * b < 2 ^ 64 then some (a * b) else none

-- Rust: align_up(val, region), local to `jolt_device.rs::MemoryLayout::try_new`
/-- `some val` if `val` is a multiple of 8, of any size. Otherwise `val` rounded up to the next
multiple of 8 if that is below 2^64, and `none` if it is not.
Cost: O(1) natural-number operations, each linear in the bit length of `val`. -/
def alignUp8 (val : Nat) : Option Nat :=
  if val % 8 = 0 then some val else checkedAdd val (8 - val % 8)

/-- An admitted advice capacity is zero or a power of two.
For example, 0 and 16 pass, while 24 fails.
Cost: O(log n) doublings in `Nat.nextPowerOfTwo`, each linear in the bit length of `n`. -/
def powerOfTwoOrZero (n : Nat) : Bool :=
  n == 0 || n.nextPowerOfTwo == n

-- The larger advice region (trusted on a tie) starts io_bytes below RAM; the other
-- starts where it ends. Gives (trusted start, trusted end, untrusted start, untrusted end).
-- Rust: jolt/common/src/jolt_device.rs::MemoryLayout::try_new
/-- The four advice-region bounds, or `none` on overflow.
Cost: O(1) checked natural-number operations, each linear in the bit lengths of the arguments. -/
def adviceRegions (trusted_size untrusted_size io_bytes : Nat) : Option (Nat × Nat × Nat × Nat) := do
  let io_start ← checkedSub JoltISA.RAM_START_ADDRESS io_bytes
  -- Zero is the no-access sentinel, so the padded region must start above it.
  if io_start = 0 then none else
  if untrusted_size ≤ trusted_size then do
    let trusted_start := io_start
    let trusted_end ← checkedAdd trusted_start trusted_size
    let untrusted_end ← checkedAdd trusted_end untrusted_size
    pure (trusted_start, trusted_end, trusted_end, untrusted_end)
  else do
    let untrusted_start := io_start
    let untrusted_end ← checkedAdd untrusted_start untrusted_size
    let trusted_end ← checkedAdd untrusted_end trusted_size
    pure (untrusted_end, trusted_end, untrusted_start, untrusted_end)

/-- Lowest mapped byte, the smaller advice start (`get_lowest_address`).
For example, zero I/O capacities place it eight bytes below RAM. Cost: O(1), one comparison. -/
def get_lowest_address (layout : MemoryLayout) : BitVec 64 :=
  if layout.trusted_advice_start.toNat ≤ layout.untrusted_advice_start.toNat
  then layout.trusted_advice_start else layout.untrusted_advice_start

/-- Admission of the contiguous aligned I/O segments (`validate_io_segments`).
For example, outputs begin exactly where inputs end.
Cost: O(1): a loop over four segments and two `powerOfTwoOrZero` calls on 64-bit sizes. -/
def io_segments_ok (l : MemoryLayout) : Bool := Id.run do
  let t := (l.trusted_advice_start.toNat, l.trusted_advice_end.toNat,
    l.max_trusted_advice_size.toNat)
  let u := (l.untrusted_advice_start.toNat, l.untrusted_advice_end.toNat,
    l.max_untrusted_advice_size.toNat)
  let advice := if t.1 < u.1 || (t.1 == u.1 && t.2.1 ≤ u.2.1) then [t, u] else [u, t]
  let mut previous := l.get_lowest_address.toNat
  for (start, stop, size) in advice ++
      [(l.input_start.toNat, l.input_end.toNat, l.max_input_size.toNat),
       (l.output_start.toNat, l.output_end.toNat, l.max_output_size.toNat)] do
    if start != previous || start % 8 != 0 || size % 8 != 0 || stop != start + size then
      return false
    previous := stop
  return powerOfTwoOrZero t.2.2 && powerOfTwoOrZero u.2.2 &&
    l.io_end.toNat == previous && l.io_end.toNat ≤ JoltISA.RAM_START_ADDRESS &&
    (t.2.2 == 0 || (t.1 - l.get_lowest_address.toNat) % t.2.2 == 0) &&
    (u.2.2 == 0 || (u.1 - l.get_lowest_address.toNat) % u.2.2 == 0)

/-- Maximum padded RAM word count, including admission checks (`max_ram_k`).
For example, 19 words before padding require a domain of 32 words.
Cost: O(1): `io_segments_ok` and one `Nat.nextPowerOfTwo` of a value below 2^61. -/
def max_ram_k? (layout : MemoryLayout) : Option Nat := do
  guard (layout.heap_end.toNat ≤ 2^64 - 8 && layout.heap_end.toNat % 8 == 0)
  guard layout.io_segments_ok
  let total ← checkedSub layout.heap_end.toNat layout.get_lowest_address.toNat
  let words := (total / 8).nextPowerOfTwo
  guard (words < 2^64 && layout.get_lowest_address.toNat + 8 * words ≤ 2^64)
  pure words

/-- Checked layout construction (`jolt_device.rs::MemoryLayout::try_new`).
For example, with no I/O it reserves an eight-byte I/O gap below RAM.
Cost: O(1): the inputs are 64-bit, so each `Nat.nextPowerOfTwo` takes at most 64 doublings. -/
def new (config : MemoryConfig) : Option MemoryLayout := do
  let program_size ← config.program_size
  let max_trusted_advice_size ← alignUp8 config.max_trusted_advice_size.toNat
  let max_untrusted_advice_size ← alignUp8 config.max_untrusted_advice_size.toNat
  let max_input_size ← alignUp8 config.max_input_size.toNat
  let max_output_size ← alignUp8 config.max_output_size.toNat
  let stack_size ← alignUp8 config.stack_size.toNat
  let heap_size ← alignUp8 config.heap_size.toNat
  guard (powerOfTwoOrZero max_trusted_advice_size)
  guard (powerOfTwoOrZero max_untrusted_advice_size)

  -- Reserve one doubleword after outputs before power-of-two padding.
  let io_region_bytes ← (checkedAdd max_input_size max_trusted_advice_size)
    >>= (checkedAdd · max_untrusted_advice_size)
    >>= (checkedAdd · max_output_size)
    >>= (checkedAdd · 8)
  -- The checked sum is below 2^64, so its quotient by eight is below 2^61.
  -- Its next power of two is at most 2^61 and cannot overflow Rust's u64.
  -- Multiplication by eight can still overflow; checkedMul rejects that case.
  let io_region_words := (io_region_bytes / 8).nextPowerOfTwo
  let io_bytes ← checkedMul io_region_words 8

  let (trusted_advice_start, trusted_advice_end, untrusted_advice_start, untrusted_advice_end) ←
    adviceRegions max_trusted_advice_size max_untrusted_advice_size io_bytes

  let input_start := max untrusted_advice_end trusted_advice_end
  let input_end ← checkedAdd input_start max_input_size
  let output_start := input_end
  let output_end ← checkedAdd output_start max_output_size
  let io_end := output_end

  let stack_end ← checkedAdd JoltISA.RAM_START_ADDRESS program_size.toNat
  let stack_start ← (checkedAdd stack_end JoltISA.STACK_CANARY_SIZE) >>= (checkedAdd · stack_size)
  let heap_end ← checkedAdd stack_start heap_size >>= alignUp8

  let layout : MemoryLayout :=
    { program_size := program_size
      max_trusted_advice_size := BitVec.ofNat 64 max_trusted_advice_size
      trusted_advice_start := BitVec.ofNat 64 trusted_advice_start
      trusted_advice_end := BitVec.ofNat 64 trusted_advice_end
      max_untrusted_advice_size := BitVec.ofNat 64 max_untrusted_advice_size
      untrusted_advice_start := BitVec.ofNat 64 untrusted_advice_start
      untrusted_advice_end := BitVec.ofNat 64 untrusted_advice_end
      max_input_size := BitVec.ofNat 64 max_input_size
      max_output_size := BitVec.ofNat 64 max_output_size
      input_start := BitVec.ofNat 64 input_start
      input_end := BitVec.ofNat 64 input_end
      output_start := BitVec.ofNat 64 output_start
      output_end := BitVec.ofNat 64 output_end
      stack_size := BitVec.ofNat 64 stack_size
      stack_end := BitVec.ofNat 64 stack_end
      heap_size := BitVec.ofNat 64 heap_size
      heap_end := BitVec.ofNat 64 heap_end
      io_end := BitVec.ofNat 64 io_end }

  let _ ← layout.max_ram_k?
  pure layout

end MemoryLayout

/-- The Lean model's device record: the memory layout and the panic flag.
Rust's `common/src/jolt_device.rs::JoltDevice` at the pinned upstream revision also holds the input,
advice and output byte vectors, which this record does not have. -/
structure JoltDevice where
  panic : Bool
  memory_layout : MemoryLayout

namespace JoltDevice

end JoltDevice

end

-- From jolt-qed, `JoltBytecode/JoltISA/Core.lean`.

section

open LeanRV64D

set_option linter.unusedVariables false
set_option match.ignoreUnusedAlts true

open Sail Sail.ConcurrencyInterfaceV1 Sail.ConcurrencyInterfaceV1.PreSail LeanRV64D LeanRV64D.Functions

set_option autoImplicit true

noncomputable section

/-- The sequential Sail state with the trivial choice source. -/
abbrev SailState := SequentialState RegisterType trivialChoiceSource

/-- Advice bytes and the position of the next read. -/
structure JoltAdviceTape where
  bytes : Array (BitVec 8)
  readPosition : Nat

/-- The two values of `tracer/src/emulator/cpu.rs::HostIo` at the pinned upstream revision. There,
`Cpu::handle_jolt_print` and `Cpu::handle_jolt_cycle_marker` return immediately under `Replay`,
and the doc comment of `HostIo` says advice-tape reads and appends happen in both modes. -/
inductive JoltHostIOMode where
  | live
  | replay
  deriving DecidableEq, Repr

/-- The host I/O mode, `.live` by default. `tracer/src/emulator/cpu.rs::Cpu::new` at the pinned
upstream revision also starts in `HostIo::Live`. -/
structure JoltHostIOConfig where
  mode : JoltHostIOMode := .live

/-- The two values of `tracer/src/emulator/cpu.rs::HaltKind` at the pinned upstream revision, whose
doc comment says a run ends at `jolt.success` or at the failure halt (EBREAK). -/
inductive JoltHaltKind where
  | success
  | panic
  deriving DecidableEq, Repr

/-- The Sail state together with Jolt's virtual registers, device, advice and execution metadata. -/
structure SailJoltState where
  sail : SailState
  vregs : BitVec 7 → BitVec 64 := fun _ => 0
  -- Rust: jolt/tracer/src/emulator/mmu.rs::Mmu (field jolt_device)
  jolt_device : JoltDevice
  adviceTape : JoltAdviceTape
  hostIO : JoltHostIOConfig := {}
  codeRegion : Nat × Nat := (0, 0)
  halted : Option JoltHaltKind := none

namespace JoltISA

end JoltISA

end

end

-- From jolt-qed, `JoltBytecode/JoltISA/VirtualRegisters.lean`.

section

open LeanRV64D

namespace JoltISA

/-- A Jolt virtual register address: Jolt uses a 7-bit (2⁷ = 128) register
address space. -/
abbrev VReg := BitVec 7

/-- Number of architectural RISC-V integer registers; virtual registers start
immediately after this base. Cost: O(1), a literal.

Rust name/source: `common/src/constants.rs::RISCV_REGISTER_COUNT`.
-/
def riscvRegisterCount : Nat := 32

/-- First Jolt virtual register. Cost: O(1), a literal.

Rust name/source: `tracer/src/utils/virtual_registers.rs::RISCV_REGISTER_BASE`,
`crates/jolt-program/src/expand/allocator.rs::RISCV_REGISTER_BASE`.
-/
def riscvRegisterBase : Nat := riscvRegisterCount

/-- Rust allocator's word-reservation virtual register, register 32.
Cost: O(1), one 7-bit conversion of a literal.

Rust names/source: `tracer/src/utils/virtual_registers.rs::RESERVATION_W_REGISTER`,
`virtual_registers.rs::VirtualRegisterAllocator::reservation_w_register`,
`crates/jolt-program/src/expand/allocator.rs::RESERVATION_W_REGISTER`,
`allocator.rs::reservation_w_register`.
-/
def reservationWReg : VReg := BitVec.ofNat 7 (riscvRegisterBase + 0)

/-- Rust allocator's dword-reservation virtual register, register 33.
Cost: O(1), one 7-bit conversion of a literal.

Rust names/source: `tracer/src/utils/virtual_registers.rs::RESERVATION_D_REGISTER`,
`virtual_registers.rs::VirtualRegisterAllocator::reservation_d_register`,
`crates/jolt-program/src/expand/allocator.rs::RESERVATION_D_REGISTER`,
`allocator.rs::reservation_d_register`.
-/
def reservationDReg : VReg := BitVec.ofNat 7 (riscvRegisterBase + 1)

/-- Rust allocator's trap-handler/`mtvec` virtual register, register 34.
Cost: O(1), one 7-bit conversion of a literal.

Rust names/source: `tracer/src/utils/virtual_registers.rs::TRAP_HANDLER_REGISTER`,
`virtual_registers.rs::VirtualRegisterAllocator::trap_handler_register`,
`crates/jolt-program/src/expand/allocator.rs::TRAP_HANDLER_REGISTER`,
`allocator.rs::trap_handler_register`.
-/
def trapHandlerVReg : VReg := BitVec.ofNat 7 (riscvRegisterBase + 2)

/-- Rust allocator's `mscratch` virtual register, register 35.
Cost: O(1), one 7-bit conversion of a literal.

Rust names/source: `tracer/src/utils/virtual_registers.rs::MSCRATCH_REGISTER`,
`virtual_registers.rs::VirtualRegisterAllocator::mscratch_register`,
`crates/jolt-program/src/expand/allocator.rs::MSCRATCH_REGISTER`,
`allocator.rs::mscratch_register`.
-/
def mscratchVReg : VReg := BitVec.ofNat 7 (riscvRegisterBase + 3)

/-- Rust allocator's `mepc` virtual register, register 36.
Cost: O(1), one 7-bit conversion of a literal.

Rust names/source: `tracer/src/utils/virtual_registers.rs::MEPC_REGISTER`,
`virtual_registers.rs::VirtualRegisterAllocator::mepc_register`,
`crates/jolt-program/src/expand/allocator.rs::MEPC_REGISTER`,
`allocator.rs::mepc_register`.
-/
def mepcVReg : VReg := BitVec.ofNat 7 (riscvRegisterBase + 4)

/-- Rust allocator's `mcause` virtual register, register 37.
Cost: O(1), one 7-bit conversion of a literal.

Rust names/source: `tracer/src/utils/virtual_registers.rs::MCAUSE_REGISTER`,
`virtual_registers.rs::VirtualRegisterAllocator::mcause_register`,
`crates/jolt-program/src/expand/allocator.rs::MCAUSE_REGISTER`,
`allocator.rs::mcause_register`.
-/
def mcauseVReg : VReg := BitVec.ofNat 7 (riscvRegisterBase + 5)

/-- Rust allocator's `mtval` virtual register, register 38.
Cost: O(1), one 7-bit conversion of a literal.

Rust names/source: `tracer/src/utils/virtual_registers.rs::MTVAL_REGISTER`,
`virtual_registers.rs::VirtualRegisterAllocator::mtval_register`,
`crates/jolt-program/src/expand/allocator.rs::MTVAL_REGISTER`,
`allocator.rs::mtval_register`.
-/
def mtvalVReg : VReg := BitVec.ofNat 7 (riscvRegisterBase + 6)

/-- Rust allocator's `mstatus` virtual register, register 39.
Cost: O(1), one 7-bit conversion of a literal.

Rust names/source: `tracer/src/utils/virtual_registers.rs::MSTATUS_REGISTER`,
`virtual_registers.rs::VirtualRegisterAllocator::mstatus_register`,
`crates/jolt-program/src/expand/allocator.rs::MSTATUS_REGISTER`,
`allocator.rs::mstatus_register`.
-/
def mstatusVReg : VReg := BitVec.ofNat 7 (riscvRegisterBase + 7)

end JoltISA

end

-- From jolt-qed, `JoltBytecode/JoltISA/SystemCSR.lean`.

section

open LeanRV64D

namespace JoltISA

/-- The six machine-mode CSRs of Jolt's CSR whitelists.

The Rust components treat other CSR addresses differently at the pinned upstream revision:
* the image decoder, `crates/jolt-program/src/image/decode.rs::decode_system`, accepts a Zicsr
  instruction for every CSR address;
* the expander's map, `crates/jolt-program/src/expand/allocator.rs::virtual_register_for_csr`,
  covers exactly these six; for any other address `ExpansionError::UnsupportedCsr` is returned by
  `expand/control_flow/csrrw.rs::expand_csrrw`, `control_flow/csrrs.rs::expand_csrrs`,
  `control_flow/csrrc.rs::expand_csrrc`, `control_flow/csr_immediate.rs::expand_csrrwi` and
  `control_flow/csr_immediate.rs::expand_bit_update`, which `expand_csrrsi` and `expand_csrrci`
  call;
* the tracer's `tracer/src/instruction/mod.rs::Instruction::decode` rejects each of the six Zicsr
  instructions on a CSR outside `tracer/src/utils/virtual_registers.rs::is_supported_csr`,
  which is exactly these six;
* `tracer/src/utils/virtual_registers.rs::VirtualRegisterAllocator::csr_to_virtual_register`
  maps exactly these six to persistent virtual registers.
-/
inductive SystemCSR where
  | mstatus
  | mtvec
  | mscratch
  | mepc
  | mcause
  | mtval
  deriving Repr, DecidableEq

namespace SystemCSR

/-- Rust CSR address used by the decoded SYSTEM instruction. Cost: O(1), one match. -/
def address : SystemCSR → BitVec 12
  | .mstatus => 0x300
  | .mtvec => 0x305
  | .mscratch => 0x340
  | .mepc => 0x341
  | .mcause => 0x342
  | .mtval => 0x343

end SystemCSR

end JoltISA

end

-- From jolt-qed, `JoltBytecode/JoltISA/SystemProjection.lean`.

section

open LeanRV64D

open Sail Sail.ConcurrencyInterfaceV1 Sail.ConcurrencyInterfaceV1.PreSail LeanRV64D LeanRV64D.Functions

set_option autoImplicit true

noncomputable section

namespace System

/-- The reservation width Sail holds for Jolt's reservation registers: none,
a word, or a doubleword.
For example, equal nonzero word and doubleword addresses give width 8.
Cost: O(1), two 64-bit comparisons. -/
def reservationWidth (w d : BitVec 64) : Int :=
  if w = 0#64 then 0 else if d = w then 8 else 4

/-- The Sail state represented by Jolt's persistent system virtual registers.
The six CSRs come from v34 through v39, with `mstatus` set to v39 OR `0x1800`.
The reservation comes from v32 and v33; for example, two zero values project
to an invalid reservation with address and width zero.
Cost: nine hash-map inserts, ten calls of `js.vregs` and O(1) 64-bit operations. -/
def systemProject (js : SailJoltState) : SailState :=
  { js.sail with
    regs :=
      js.sail.regs
        |>.insert Register.mtvec (js.vregs JoltISA.trapHandlerVReg)
        |>.insert Register.mscratch (js.vregs JoltISA.mscratchVReg)
        |>.insert Register.mepc (js.vregs JoltISA.mepcVReg)
        |>.insert Register.mcause (js.vregs JoltISA.mcauseVReg)
        |>.insert Register.mtval (js.vregs JoltISA.mtvalVReg)
        |>.insert Register.mstatus (js.vregs JoltISA.mstatusVReg ||| 0x1800#64)
        |>.insert Register.reservation_valid (js.vregs JoltISA.reservationWReg != 0#64)
        |>.insert Register.reservation_addr (js.vregs JoltISA.reservationWReg)
        |>.insert Register.reservation_width
          (reservationWidth (js.vregs JoltISA.reservationWReg) (js.vregs JoltISA.reservationDReg)) }

end System

end

end

-- From jolt-qed, `JoltBytecode/Assumptions.lean`.

section

open LeanRV64D

set_option linter.unusedVariables false

open Sail Sail.ConcurrencyInterfaceV1 Sail.ConcurrencyInterfaceV1.PreSail LeanRV64D LeanRV64D.Functions
open virtaddr MemoryAccessType mem_payload

set_option autoImplicit true

noncomputable section

namespace Assumptions

/-- The register map contains a value of the register's type. -/
structure SailRegReadable (r : Register) (s : SailState) : Prop where
  exists_value : ∃ value : RegisterType r, s.regs.get? r = some value

/-- Reading the integer register succeeds without changing the Sail state. -/
structure XRegReadable (r : regidx) (s : SailState) : Prop where
  exists_value : ∃ value : BitVec 64, rX_bits r s = .ok value s

/-- Sail's `phys_access_check` returns no exception for a Machine-mode data load of `width` bytes
at physical address `addr`. That function runs both `pmpCheck` and `pmaCheck`. A load that passes
it can still go to MMIO: `checked_mem_read` tests `within_mmio_readable` afterwards. -/
abbrev LoadPmpOk (addr : BitVec 64) (width : Nat) (s : SailState) : Prop :=
  phys_access_check (Load Data) Privilege.Machine
    (physaddr.Physaddr addr) width false s = .ok none s

/-- Sail's `phys_access_check` returns no exception for a Machine-mode data store of `width`
bytes at physical address `addr`. That function runs both `pmpCheck` and `pmaCheck`. -/
abbrev StorePmpOk (addr : BitVec 64) (width : Nat) (s : SailState) : Prop :=
  phys_access_check (Store Data) Privilege.Machine
    (physaddr.Physaddr addr) width false s = .ok none s

/-- Sail's `phys_access_check` returns no exception for a Machine-mode atomic access `op` of
`width` bytes at physical address `addr`, with `res_or_con` true. That function runs both
`pmpCheck` and `pmaCheck`. -/
abbrev AtomicPmpOk
    (op : amoop) (addr : BitVec 64) (width : Nat) (s : SailState) : Prop :=
  phys_access_check (Atomic (op, Data, Data)) Privilege.Machine
    (physaddr.Physaddr addr) width true s = .ok none s

/-- The current generated-Sail privilege register is Machine mode.

Jolt source: `jolt/tracer/src/emulator/cpu.rs::Cpu::new` at the pinned upstream revision
```rust
privilege_mode: PrivilegeMode::Machine,
```
-/
structure CurPrivilegeMachine (s : SailState) : Prop where
  value : s.regs.get? Register.cur_privilege =
    some (Privilege.Machine : RegisterType Register.cur_privilege)

/-- The register map contains `mstatus` with MPRV clear. -/
structure MstatusMprvZero (s : SailState) : Prop where
  value : ∃ mval : RegisterType Register.mstatus,
    s.regs.get? Register.mstatus = some mval ∧
    _get_Mstatus_MPRV mval = 0#1

/-- Sail's PC alignment operation leaves the supplied value and state unchanged. -/
structure MepcReadAligned (value : BitVec 64) (s : SailState) : Prop where
  value_eq : align_pc value s = .ok value s

end Assumptions

export Assumptions (
  CurPrivilegeMachine
  MstatusMprvZero
  XRegReadable
  SailRegReadable
  LoadPmpOk
  StorePmpOk
  AtomicPmpOk
)

end

end

-- From jolt-qed, `JoltBytecode/HartConfig.lean`.

section

open Sail Sail.ConcurrencyInterfaceV1 Sail.ConcurrencyInterfaceV1.PreSail LeanRV64D LeanRV64D.Functions

namespace HartConfig

/-- The hart has no S-mode. -/
theorem hartSupports_S : hartSupports extension.Ext_S = false := by
  simp [hartSupports]

/-- The hart has no Zicfilp. -/
theorem hartSupports_Zicfilp : hartSupports extension.Ext_Zicfilp = false := by
  simp [hartSupports]

/-- The hart has Zicsr. -/
theorem hartSupports_Zicsr : hartSupports extension.Ext_Zicsr = true := by
  simp [hartSupports]

/-- Zicsr is always enabled. -/
theorem currentlyEnabled_Zicsr_run (s : SailState) :
    currentlyEnabled extension.Ext_Zicsr s = .ok true s := by
  unfold currentlyEnabled
  simp only [hartSupports_Zicsr, pure, EStateM.pure]

/-- S-mode is never enabled, whatever `misa` holds. -/
theorem currentlyEnabled_S_run (s : SailState) :
    currentlyEnabled extension.Ext_S s = .ok false s := by
  unfold currentlyEnabled
  simp only [hartSupports_S, andM, toBool, bind, EStateM.bind, pure, EStateM.pure]

/-- The Zicfilp landing-pad extension is never enabled. -/
theorem currentlyEnabled_Zicfilp_run (s : SailState) :
    currentlyEnabled extension.Ext_Zicfilp s = .ok false s := by
  unfold currentlyEnabled
  simp only [hartSupports_Zicfilp, currentlyEnabled_Zicsr_run, andM, toBool, bind, EStateM.bind,
    pure, EStateM.pure]

/-- The hart's PMP check raises no exception for any access or privilege level. -/
theorem pmpCheck_run (addr : physaddr) (width : Nat)
    (access : MemoryAccessType mem_payload) (priv : Privilege) (s : SailState) :
    pmpCheck addr width access priv s = .ok none s := by
  unfold pmpCheck
  rfl

end HartConfig

end
