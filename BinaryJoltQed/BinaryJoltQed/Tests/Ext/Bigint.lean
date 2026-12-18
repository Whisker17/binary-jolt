import BinaryJoltQed.Ext.Bigint.Defs

/-!
# Xbigint known-answer tests

`#guard` tests of the Xbigint decoder, ports and step. The tests are of two kinds: known answers,
whose expected values come from outside Lean, and algebraic checks.

The known answers are literals from these sources:

- Words: `docs/book/src/guide/guests.md`, section "Precompile calls", and the word formula in
  `crates/binary-jolt-xbigint/src/lib.rs::BigintFlavour`.
- Ports: `crates/binary-jolt-isa/src/ports.rs::PortCall::ports`, which the Rust test
  `crates/binary-jolt-isa/src/ports.rs::call_ports_bind_registers_and_record_slices` pins.
- `Vectors`: the operands, buffer offsets and results of
  `crates/binary-jolt-tracer/src/source_trace/port_tests/bigint_vectors.rs::aliased_ports_use_pre_call_operands`.
- P-256 order: the key, nonce, hash and signature of RFC 6979, appendix A.2.5, for SHA-256 and the
  message "sample". ECDSA requires `k * s = h + x * r` modulo the order.
- Curve points: the base points of secp256k1 (SEC 2, section 2.4.1) and P-256 (NIST SP 800-186,
  section 3.2.1.3). Each satisfies its curve equation.
- Residues: Python integer arithmetic gave the products for the last two items. The same script
  confirmed the ECDSA and curve equations.

The algebraic checks compute their expected values from `Modulus.value` by the laws of arithmetic:

- Boundaries: the operands of
  `crates/binary-jolt-tracer/src/source_trace/port_tests/bigint_vectors.rs::arithmetic_boundaries_match_source_and_class_outputs`.
  Their results are 0, 1, the operand itself, `p - 1` and `(p + 1) / 2`. These hold for every odd
  modulus `p` above the operand.
- Equations: the known residues satisfy the ECDSA equation and the two curve equations.
-/

namespace BinaryJoltQed.Tests.Ext.Bigint

open BinaryJoltQed.Ext BinaryJoltQed.Ext.Bigint
open Rv64i (Reg Word)

-- keep: (d) the ten literal words decode, in the order of `funct7` and `funct3`
#guard [0xc400000b, 0xc400100b, 0xc400200b, 0xc400300b, 0xc400400b, 0xc400500b, 0xc400600b,
    0xc400700b, 0xc600000b, 0xc600100b].map decode
  = [some (.mulmod .secp256k1Base), some (.invmod .secp256k1Base),
     some (.mulmod .secp256k1Scalar), some (.invmod .secp256k1Scalar),
     some (.mulmod .p256Base), some (.invmod .p256Base),
     some (.mulmod .p256Scalar), some (.invmod .p256Scalar),
     some (.mulmod .bn254Base), some (.invmod .bn254Base)]

-- keep: (e) the next `funct3`, the next `funct7`, a nonzero register field and another opcode are
-- not instructions
#guard [0xc600200b, 0xc800000b, 0xc400008b, 0xc400800b, 0xc410000b, 0xc400002b].map decode
  = [none, none, none, none, none, none]

-- keep: (d) the base register, first slot, width and direction of every port, in register order.
-- Operand A of MULMOD is the first port
#guard Modulus.all.all fun m => (Call.mulmod m).ports
  = [⟨10, 0, 4, .read⟩, ⟨11, 0, 4, .read⟩, ⟨12, 0, 4, .write⟩]
#guard Modulus.all.all fun m => (Call.invmod m).ports = [⟨10, 0, 4, .read⟩, ⟨11, 0, 4, .write⟩]

/-- The address of word 0 of the test memory, a multiple of 8. -/
def start : Word := 0x80000000

/-- A memory with three integers of four words each from `start` upwards and zero elsewhere. -/
def memory (first second third : ℕ) : Mem := fun a =>
  ((ofNat first).toList ++ (ofNat second).toList ++ (ofNat third).toList).getD
    ((a - start).toNat / 8) 0

/-- Registers that point `x10`, `x11` and `x12` at the given words of the test memory. -/
def registers (x10 x11 x12 : ℕ) : Reg → Word := fun r =>
  if r = 10 then wordAddress start x10
  else if r = 11 then wordAddress start x11
  else if r = 12 then wordAddress start x12
  else 0

/-- The integer at word `i` of the test memory. -/
def integerAt (i : ℕ) (mem : Mem) : ℕ := toNat (readWords mem (wordAddress start i) 4)

/-- The result of `MULMOD` on separate buffers. -/
def product (m : Modulus) (a b : ℕ) : Option ℕ :=
  (step (.mulmod m) (registers 0 4 8) (memory a b 0)).map (integerAt 8)

/-- The result of `INVMOD` on separate buffers. -/
def inverse (m : Modulus) (b : ℕ) : Option ℕ :=
  (step (.invmod m) (registers 0 4 0) (memory b 0 0)).map (integerAt 4)

namespace Vectors

/-- The operand of the Rust tests. -/
def operand : ℕ :=
  toNat #v[0x0102030405060708, 0x0910111213141516, 17, 18]

/-- The old content of the third buffer. -/
def oldOutput : ℕ := toNat #v[19, 20, 21, 22]

-- keep: (c) the output replaces operand A, both operands share a buffer, and the output overlaps
-- parts of both operands
#guard (step (.mulmod .secp256k1Base) (registers 0 4 0) (memory operand 2 oldOutput)).map
    (integerAt 0) = some 0x2400000000000000221220222426282a2c020406080a0c0e10
#guard (step (.mulmod .secp256k1Base) (registers 0 0 8) (memory operand 2 oldOutput)).map
    (integerAt 8) = some 0x58bcd32ca640fdd9ac228c324daed8e084ffef0f7ddf48c04acff429d7b6c59a
#guard (step (.mulmod .secp256k1Base) (registers 0 4 2)
    (memory (toNat #v[3, 1, 0, 0]) (toNat #v[5, 2, 0, 0]) oldOutput)).map
    (fun mem => (readWords mem start 12).toList)
  = some [3, 1, 15, 11, 2, 0, 0, 0, 19, 20, 21, 22]

-- keep: (c) INVMOD reads its operand before it writes over all of it or over three of its words
#guard [0, 1].map (fun output =>
    (step (.invmod .secp256k1Base) (registers 0 output 8) (memory 2 oldOutput 0)).map
      (integerAt output))
  = [some (2 ^ 255 - 2 ^ 31 - 488), some (2 ^ 255 - 2 ^ 31 - 488)]

end Vectors

-- keep: (c) MULMOD accepts operands above the modulus and returns the canonical residue
#guard Modulus.all.all fun m => product m (m.value + 1) Vectors.operand = some Vectors.operand
#guard Modulus.all.all fun m => product m m.value 1 = some 0
#guard Modulus.all.all fun m => product m (m.value - 1) (m.value - 1) = some 1

-- keep: (c) INVMOD accepts an operand above the modulus, and 2 has the inverse (p + 1) / 2
#guard Modulus.all.all fun m => inverse m (m.value + 1) = some 1
#guard Modulus.all.all fun m => inverse m 2 = some ((m.value + 1) / 2)
#guard Modulus.all.all fun m => inverse m (m.value - 1) = some (m.value - 1)

-- keep: (e) INVMOD refuses every multiple of the modulus below 2^256
#guard Modulus.all.all fun m =>
  (List.range ((2 ^ 256 - 1) / m.value + 1)).all fun k => inverse m (k * m.value) = none

-- keep: (e) a used port that is not aligned or that wraps around 2^64 has no step
#guard (step (.mulmod .bn254Base) (fun _ => start + 4) (memory 1 1 1)).isNone
#guard (step (.mulmod .bn254Base) (fun _ => BitVec.ofNat 64 (2 ^ 64 - 8 * 3)) (memory 1 1 1)).isNone
#guard (step (.mulmod .bn254Base) (fun _ => BitVec.ofNat 64 (2 ^ 64 - 8 * 4)) (memory 1 1 1)).isSome

namespace Rfc6979

/-- The private key. -/
def x : ℕ := 0xC9AFA9D845BA75166B5C215767B1D6934E50C3DB36E89B127B8A622B120F6721
/-- The nonce. -/
def k : ℕ := 0xA6E3C57DD01ABE90086538398355DD4C3B17AA873382B0F24D6129493D8AAD60
/-- The first half of the signature. -/
def r : ℕ := 0xEFD48B2AACB6A8FD1140DD9CD45E81D69D2C877B56AAF991C34D0EA84EAF3716
/-- The second half of the signature. -/
def s : ℕ := 0xF7CB1C942D657C41D436C7A1B6E29F65F3E900DBB9AFF4064DC4AB2F843ACDA8
/-- SHA-256 of "sample". -/
def h : ℕ := 0xAF2BDBE1AA9B6EC1E2ADE1D694F41FC71A831D0268E9891562113D8A62ADD1BF

/-- The residue of `x * r`. -/
def xr : ℕ := 0xF711CFE9B732655BD13C0960278063A7FEF4EC0E86D6083B22D813FBFB70F6D9
/-- The residue of `k * s`. -/
def ks : ℕ := 0xA63DABCC61CDD41CB3E9EB36BC74836F5C910E6348A7F2CB912F86C361BBA347

-- keep: (c) products of a published signature, and the signature from the inverse of the nonce
#guard product .p256Scalar x r = some xr
#guard product .p256Scalar k s = some ks
#guard ((inverse .p256Scalar k).bind fun i => product .p256Scalar i ks) = some s

-- keep: (c) the residues satisfy the ECDSA equation modulo the P-256 order
#guard (h + xr) % Modulus.p256Scalar.value = ks

end Rfc6979

namespace Curves

/-- The base point of secp256k1. -/
def secp256k1 : ℕ × ℕ :=
  (0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798,
   0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8)

/-- The base point of P-256. -/
def p256 : ℕ × ℕ :=
  (0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296,
   0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5)

/-- The constant `b` of P-256. -/
def p256B : ℕ := 0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B

/-- The cube of `x` by two `MULMOD` steps. -/
def cube (m : Modulus) (x : ℕ) : Option ℕ := (product m x x).bind fun square => product m square x

/-- The residues of `y^2` and `x^3` for the base point of secp256k1. -/
def secp256k1Powers : ℕ × ℕ :=
  (0x4866D6A5AB41AB2C6BCC57CCD3735DA5F16F80A548E5E20A44E4E9B8118C26F2,
   0x4866D6A5AB41AB2C6BCC57CCD3735DA5F16F80A548E5E20A44E4E9B8118C26EB)

/-- The residues of `y^2` and `x^3` for the base point of P-256. -/
def p256Powers : ℕ × ℕ :=
  (0x55DF5D5850F47BAD82149139979369FE498A9022A412B5E0BEDD2CFC21C3ED91,
   0x3C609D594A3EAE9CB85F88944BE7A619497801F461809FCD60F29C8F83BBD509)

-- keep: (c) squares and cubes of the coordinates of the published base points
#guard product .secp256k1Base secp256k1.2 secp256k1.2 = some secp256k1Powers.1
#guard cube .secp256k1Base secp256k1.1 = some secp256k1Powers.2
#guard product .p256Base p256.2 p256.2 = some p256Powers.1
#guard cube .p256Base p256.1 = some p256Powers.2

-- keep: (c) the residues satisfy `y^2 = x^3 + 7` and `y^2 + 3 * x = x^3 + b`
#guard (secp256k1Powers.2 + 7) % Modulus.secp256k1Base.value = secp256k1Powers.1
#guard (p256Powers.1 + 3 * p256.1) % Modulus.p256Base.value
  = (p256Powers.2 + p256B) % Modulus.p256Base.value

end Curves

end BinaryJoltQed.Tests.Ext.Bigint
