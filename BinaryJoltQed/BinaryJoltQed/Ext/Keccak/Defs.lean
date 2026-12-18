import BinaryJoltQed.Ext.Memory
import VCVio.Algorithms.Keccak

/-!
# The Xkeccak instructions

Each of the four Xkeccak instructions applies Keccak-f[1600] once to words in memory.
The addresses come from `x10`, `x11` and `x12`, and the instruction changes no register.
The book describes the instructions and the memory ports of each flavour in
`docs/book/src/04-families.md`, sections "Port calls" and "Xkeccak".

A *slot* is an index into the 25 lanes of the Keccak state. Lane `(x, y)` is in slot `x + 5 * y`.
-/

namespace BinaryJoltQed.Ext.Keccak

open Rv64i (Reg Word)

/-- The four instructions (`crates/binary-jolt-isa/src/keccak.rs::KeccakCall`). -/
inductive Call
  /-- `KECCAKF`: permutes the state at `x10` in place. -/
  | keccakF
  /-- `KECCAKF_XOR`: adds the 17 message words at `x11` to the state at `x10`, then permutes the
  state in place. -/
  | keccakFXor
  /-- `SHA3_256_64`: writes to `x12` the SHA3-256 digest of a 64-byte message. The two halves of
  the message are at `x10` and `x11`. -/
  | sha3_256_64
  /-- `KECCAK256_64`: the same as `SHA3_256_64` with the original Keccak-256 padding. -/
  | keccak256_64
  deriving DecidableEq, Repr

/-- The instruction word. `funct7` is `0x61`, `funct3` selects the instruction, and the three
register fields are zero. -/
def Call.word : Call → BitVec 32
  | .keccakF => 0xc200000b
  | .keccakFXor => 0xc200100b
  | .sha3_256_64 => 0xc200200b
  | .keccak256_64 => 0xc200300b

/-- The Xkeccak instruction that a word encodes
(`crates/binary-jolt-isa/src/keccak.rs::KeccakCall::from_word`). -/
def decode (w : BitVec 32) : Option Call :=
  [.keccakF, .keccakFXor, .sha3_256_64, .keccak256_64].find? fun c => c.word == w

/-! ## Ports -/

/-- The ports in the order of `rs1`, `rs2` and `rd`, which are `x10`, `x11` and `x12`. This is the
order of `crates/binary-jolt-isa/src/ports.rs::PortCall::ports`. The slots of a port are the
state lanes that its words belong to. -/
def Call.ports : Call → List Port
  | .keccakF => [⟨10, 0, 25, .readWrite⟩]
  | .keccakFXor => [⟨10, 0, 25, .readWrite⟩, ⟨11, 0, 17, .read⟩]
  | .sha3_256_64 | .keccak256_64 => [⟨10, 0, 4, .read⟩, ⟨11, 4, 4, .read⟩, ⟨12, 0, 4, .write⟩]

/-- The names that `crates/binary-jolt-arith/src/keccak.rs::KeccakPort` gives to the ports. -/
inductive SymbolicPort
  | a
  | b
  | c
  deriving DecidableEq, Repr

/-- The ports by symbolic name, as in
`crates/binary-jolt-arith/src/keccak.rs::KeccakCallExt::port`. For `KECCAKF_XOR`, port `a` is the
message at `x11` and port `b` is the state at `x10`. -/
def Call.symbolicPort : Call → SymbolicPort → Option Port
  | .keccakF, .a => some ⟨10, 0, 25, .readWrite⟩
  | .keccakFXor, .a => some ⟨11, 0, 17, .read⟩
  | .keccakFXor, .b => some ⟨10, 0, 25, .readWrite⟩
  | .sha3_256_64, .a | .keccak256_64, .a => some ⟨10, 0, 4, .read⟩
  | .sha3_256_64, .b | .keccak256_64, .b => some ⟨11, 4, 4, .read⟩
  | .sha3_256_64, .c | .keccak256_64, .c => some ⟨12, 0, 4, .write⟩
  | .keccakF, .b | .keccakF, .c | .keccakFXor, .c => none

/-- The position in `Call.ports` of a symbolic port. `KECCAKF_XOR` exchanges `a` and `b`. -/
def Call.position : Call → SymbolicPort → Nat
  | .keccakFXor, .a => 1
  | .keccakFXor, .b => 0
  | _, .a => 0
  | _, .b => 1
  | _, .c => 2

/-! ## The permutation -/

/-- The 25 lanes of the Keccak state, by slot. -/
abbrev State := Vector Word 25

/-- The lanes as the array that VCVio's permutation uses. -/
def State.toLanes (s : State) : Array UInt64 := s.toArray.map UInt64.ofBitVec

/-- The first 25 entries of an array of lanes. Missing entries are zero. -/
def State.ofLanes (lanes : Array UInt64) : State := .ofFn fun i => (lanes[i.val]?.getD 0).toBitVec

/-- The round of Keccak-f[1600] with index `r`, for `r < 24`. -/
def round (lanes : Array UInt64) (r : Nat) : Array UInt64 :=
  VCVio.Algorithms.Keccak.round lanes VCVio.Algorithms.Keccak.roundConstants[r]!

/-- Rounds 0 to 11. -/
def firstHalf (lanes : Array UInt64) : Array UInt64 := (List.range' 0 12).foldl round lanes

/-- Rounds 12 to 23. -/
def secondHalf (lanes : Array UInt64) : Array UInt64 := (List.range' 12 12).foldl round lanes

/-- Keccak-f[1600] on 64-bit words. -/
def permute (s : State) : State := .ofLanes (VCVio.Algorithms.Keccak.f1600 s.toLanes)

/-! ## The step -/

/-- The constant that an instruction adds to a slot before the permutation
(`crates/binary-jolt-arith/src/keccak.rs::KeccakCallExt::initialization_constant`). The two hash
instructions pad a 64-byte message to the 136-byte rate. Slot 8 contains the domain separator and
the first padding bit. Slot 16 contains the last padding bit. -/
def Call.initConstant : Call → (slot : Nat) → Word
  | .sha3_256_64, 8 => 0x06
  | .keccak256_64, 8 => 0x01
  | .sha3_256_64, 16 | .keccak256_64, 16 => 0x8000000000000000
  | _, _ => 0

/-- The state that enters the permutation. `KECCAKF_XOR` adds message word `i` to lane `i` for
`i < 17`. The hash instructions put the message in slots 0 to 7 and the constants elsewhere. -/
def Call.input (c : Call) (regs : Reg → Word) (mem : Mem) : State :=
  match c with
  | .keccakF => readWords mem (regs 10) 25
  | .keccakFXor =>
    let state := readWords mem (regs 10) 25
    let message := readWords mem (regs 11) 17
    .ofFn fun i => if h : i.val < 17 then state[i] ^^^ message[i] else state[i]
  | .sha3_256_64 | .keccak256_64 =>
    let left := readWords mem (regs 10) 4
    let right := readWords mem (regs 11) 4
    .ofFn fun i =>
      if h : i.val < 4 then left[i]
      else if h : i.val < 8 then right[i.val - 4]
      else c.initConstant i

/-- The memory after the result is written. `KECCAKF` and `KECCAKF_XOR` write all 25 lanes to
`x10`. The hash instructions write the first 4 lanes to `x12`. -/
def Call.writeOutput (c : Call) (regs : Reg → Word) (mem : Mem) (output : State) : Mem :=
  match c with
  | .keccakF | .keccakFXor => writeWords mem (regs 10) output
  | .sha3_256_64 | .keccak256_64 => writeWords mem (regs 12) (.ofFn fun i : Fin 4 => output[i])

/-- The memory after the instruction. There is no step if a port is not `Port.Addressable`.
The instruction reads every input word before it writes, and the ports may overlap. -/
def step (c : Call) (regs : Reg → Word) (mem : Mem) : Option Mem :=
  if ∀ p ∈ c.ports, p.Addressable regs then
    some (c.writeOutput regs mem (permute (c.input regs mem)))
  else none

end BinaryJoltQed.Ext.Keccak
