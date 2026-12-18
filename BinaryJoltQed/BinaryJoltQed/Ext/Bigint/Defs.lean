import BinaryJoltQed.Ext.Memory
import Mathlib.Data.ZMod.Basic

/-!
# The Xbigint instructions

Xbigint multiplies and inverts 256-bit integers modulo one of five fixed moduli. The operands
and the result are in memory, at the addresses in `x10`, `x11` and `x12`. The book describes the
instructions in `docs/book/src/04-families.md`, sections "Port calls" and "Xbigint", and their integer classes in `docs/book/src/protocol/bitz.md`.

These definitions do not assume that a modulus is prime.
-/

namespace BinaryJoltQed.Ext.Bigint

open Rv64i (Reg Word)

/-- The five moduli, in the order of `crates/binary-jolt-xbigint/src/lib.rs::MODULI`. -/
inductive Modulus
  /-- The characteristic of the base field of secp256k1. -/
  | secp256k1Base
  /-- The order of the group secp256k1. -/
  | secp256k1Scalar
  /-- The characteristic of the base field of P-256. -/
  | p256Base
  /-- The order of the group P-256. -/
  | p256Scalar
  /-- The characteristic of the base field of BN254. -/
  | bn254Base
  deriving DecidableEq, Repr

/-- The value of a modulus, as its curve standard gives it. -/
def Modulus.value : Modulus → ℕ
  | .secp256k1Base => 2 ^ 256 - 2 ^ 32 - 977
  | .secp256k1Scalar => 0xfffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd0364141
  | .p256Base => 2 ^ 256 - 2 ^ 224 + 2 ^ 192 + 2 ^ 96 - 1
  | .p256Scalar => 0xffffffff00000000ffffffffffffffffbce6faada7179e84f3b9cac2fc632551
  | .bn254Base =>
    21888242871839275222246405745257275088696311157297823662689037894645226208583

/-- The four words of a modulus in `crates/binary-jolt-xbigint/src/lib.rs::MODULI`, least
significant word first. -/
def Modulus.words : Modulus → Vector Word 4
  | .secp256k1Base =>
    #v[0xfffffffefffffc2f, 0xffffffffffffffff, 0xffffffffffffffff, 0xffffffffffffffff]
  | .secp256k1Scalar =>
    #v[0xbfd25e8cd0364141, 0xbaaedce6af48a03b, 0xfffffffffffffffe, 0xffffffffffffffff]
  | .p256Base =>
    #v[0xffffffffffffffff, 0x00000000ffffffff, 0x0000000000000000, 0xffffffff00000001]
  | .p256Scalar =>
    #v[0xf3b9cac2fc632551, 0xbce6faada7179e84, 0xffffffffffffffff, 0xffffffff00000000]
  | .bn254Base =>
    #v[0x3c208c16d87cfd47, 0x97816a916871ca8d, 0xb85045b68181585d, 0x30644e72e131a029]

/-- The ten instructions (`crates/binary-jolt-xbigint/src/lib.rs::BigintFlavour`). -/
inductive Call
  /-- `MULMOD`: the product of the integers at `x10` and `x11`, written to `x12`. -/
  | mulmod (m : Modulus)
  /-- `INVMOD`: the inverse of the integer at `x10`, written to `x11`. -/
  | invmod (m : Modulus)
  deriving DecidableEq, Repr

/-- The instruction word. The three register fields are zero. `funct7` and `funct3` select the
instruction. -/
def Call.word : Call → BitVec 32
  | .mulmod .secp256k1Base => 0xc400000b
  | .invmod .secp256k1Base => 0xc400100b
  | .mulmod .secp256k1Scalar => 0xc400200b
  | .invmod .secp256k1Scalar => 0xc400300b
  | .mulmod .p256Base => 0xc400400b
  | .invmod .p256Base => 0xc400500b
  | .mulmod .p256Scalar => 0xc400600b
  | .invmod .p256Scalar => 0xc400700b
  | .mulmod .bn254Base => 0xc600000b
  | .invmod .bn254Base => 0xc600100b

/-- The moduli in the order of their slots. -/
def Modulus.all : List Modulus :=
  [.secp256k1Base, .secp256k1Scalar, .p256Base, .p256Scalar, .bn254Base]

/-- The Xbigint instruction that a word encodes. -/
def decode (w : BitVec 32) : Option Call :=
  (Modulus.all.flatMap fun m => [.mulmod m, .invmod m]).find? fun c => c.word == w

/-- The ports in the order of `x10`, `x11` and `x12`
(`crates/binary-jolt-isa/src/ports.rs::PortCall::ports`). Every port is one 256-bit integer of
four words, least significant word first. -/
def Call.ports : Call → List Port
  | .mulmod _ => [⟨10, 0, 4, .read⟩, ⟨11, 0, 4, .read⟩, ⟨12, 0, 4, .write⟩]
  | .invmod _ => [⟨10, 0, 4, .read⟩, ⟨11, 0, 4, .write⟩]

/-- The integer with the given words, least significant word first. -/
def toNat (v : Vector Word 4) : ℕ :=
  v[0].toNat + 2 ^ 64 * v[1].toNat + 2 ^ 128 * v[2].toNat + 2 ^ 192 * v[3].toNat

/-- The four words of an integer below `2^256`, least significant word first. -/
def ofNat (n : ℕ) : Vector Word 4 := .ofFn fun i => BitVec.ofNat 64 (n / 2 ^ (64 * i.val))

/-- The product of two integers modulo `p`. It is below `p` if `p` is positive. The operands may be
larger than `p`. -/
def mulmod (p a b : ℕ) : ℕ := a * b % p

/-- The inverse of `b` modulo `p`, for `p > 1`, as an integer below `p`. There is none if `b` and `p`
have a common factor. The operand may be larger than `p`. Every `Modulus.value` is larger than 1. -/
def invmod (p b : ℕ) : Option ℕ :=
  if b.Coprime p then some ((b : ZMod p)⁻¹).val else none

/-- The modulus of an instruction. -/
def Call.modulus : Call → Modulus
  | .mulmod m | .invmod m => m

/-- The 256-bit integer at the address in register `r`. -/
def operand (regs : Reg → Word) (mem : Mem) (r : Reg) : ℕ := toNat (readWords mem (regs r) 4)

/-- The integer that the instruction writes. `INVMOD` has no result if its operand has no inverse
(`crates/binary-jolt-arith/src/integer/bigint.rs::invert`). -/
def Call.result (c : Call) (regs : Reg → Word) (mem : Mem) : Option ℕ :=
  match c with
  | .mulmod m => some (Bigint.mulmod m.value (operand regs mem 10) (operand regs mem 11))
  | .invmod m => Bigint.invmod m.value (operand regs mem 10)

/-- The register that contains the address of the result. -/
def Call.outputBase : Call → Reg
  | .mulmod _ => 12
  | .invmod _ => 11

/-- The memory after the instruction. There is no step if a port is not `Port.Addressable`, or if
the operand of `INVMOD` has no inverse. The instruction reads every operand before it writes, and
the ports may overlap. -/
def step (c : Call) (regs : Reg → Word) (mem : Mem) : Option Mem :=
  if ∀ p ∈ c.ports, p.Addressable regs then
    (c.result regs mem).map fun n => writeWords mem (regs c.outputBase) (ofNat n)
  else none

end BinaryJoltQed.Ext.Bigint
