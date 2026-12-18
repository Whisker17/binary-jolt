import BinaryJoltQed.Ext.Keccak.Defs

/-!
# Xkeccak known-answer tests

`#guard` tests of the Xkeccak decoder, ports and step. Every expected value is a literal that was
computed outside Lean. The sources are:

- Words: `crates/binary-jolt-isa/src/keccak.rs::KeccakCall::from_word` and the table in
  `docs/book/src/guide/guests.md`, section "Precompile calls".
- Ports: `crates/binary-jolt-isa/src/ports.rs::PortCall::ports`, which the Rust test
  `crates/binary-jolt-isa/src/ports.rs::call_ports_bind_registers_and_record_slices` pins. The symbolic
  names come from `crates/binary-jolt-arith/src/keccak.rs::KeccakCallExt::port`.
- Permutation: `zeroOnce` and `zeroTwice` are Keccak-f[1600] of the zero state, applied once and
  twice. They come from XKCP's `tests/TestVectors/KeccakF-1600-IntermediateValues.txt`, which
  VCVio quotes in `VCVioTest/Algorithms/Hash.lean`. A Python implementation of FIPS 202 confirmed
  that Keccak-f[1600] maps zero to `zeroOnce` and `zeroOnce` to `zeroTwice`.
- Digests: the four digests of 64-byte messages come from
  `crates/binary-jolt-keccak/tests/vectors.rs::native_permutation_matches_both_fixed_hash_domains_and_messages`.
  One message is zero and the other is the bytes `00 01 .. 3f`.
-/

namespace BinaryJoltQed.Tests.Ext.Keccak

open BinaryJoltQed.Ext BinaryJoltQed.Ext.Keccak
open Rv64i (Reg Word)

-- keep: (d) the four literal words decode, in the order of `funct3`
#guard [0xc200000b, 0xc200100b, 0xc200200b, 0xc200300b].map decode
  = [some .keccakF, some .keccakFXor, some .sha3_256_64, some .keccak256_64]

-- keep: (e) the next `funct3`, a nonzero register field and another opcode are not instructions
#guard [0xc200400b, 0xc200008b, 0xc200800b, 0xc210000b, 0xc200002b].map decode
  = [none, none, none, none, none]

-- keep: (d) the base register, first slot, width and direction of every port, in register order
#guard Call.keccakF.ports = [⟨10, 0, 25, .readWrite⟩]
#guard Call.keccakFXor.ports = [⟨10, 0, 25, .readWrite⟩, ⟨11, 0, 17, .read⟩]
#guard [Call.sha3_256_64, .keccak256_64].all fun c =>
  c.ports = [⟨10, 0, 4, .read⟩, ⟨11, 4, 4, .read⟩, ⟨12, 0, 4, .write⟩]

-- keep: (d) Rust's symbolic ports A, B and C. For KECCAKF_XOR, A is the message and B is the state
#guard [.a, .b, .c].map Call.keccakF.symbolicPort = [some ⟨10, 0, 25, .readWrite⟩, none, none]
#guard [.a, .b, .c].map Call.keccakFXor.symbolicPort
  = [some ⟨11, 0, 17, .read⟩, some ⟨10, 0, 25, .readWrite⟩, none]
#guard [Call.sha3_256_64, .keccak256_64].all fun c => [.a, .b, .c].map c.symbolicPort
  = [some ⟨10, 0, 4, .read⟩, some ⟨11, 4, 4, .read⟩, some ⟨12, 0, 4, .write⟩]
#guard [.a, .b].map Call.keccakFXor.position = [1, 0]

/-- The address of word 0 of the test memory, a multiple of 8. -/
def start : Word := 0x80000000

/-- A memory with the given words from `start` upwards and zero elsewhere. -/
def memory (words : List Word) : Mem := fun a => words.getD ((a - start).toNat / 8) 0

/-- Registers that point `x10`, `x11` and `x12` at the given words of the test memory. -/
def registers (x10 x11 x12 : Nat) : Reg → Word := fun r =>
  if r = 10 then wordAddress start x10
  else if r = 11 then wordAddress start x11
  else if r = 12 then wordAddress start x12
  else 0

/-- The first `n` words of the test memory. -/
def contents (n : Nat) (mem : Mem) : List Word := (readWords mem start n).toList

/-- Keccak-f[1600] of the zero state. -/
def zeroOnce : List Word :=
  [0xF1258F7940E1DDE7, 0x84D5CCF933C0478A, 0xD598261EA65AA9EE, 0xBD1547306F80494D,
   0x8B284E056253D057, 0xFF97A42D7F8E6FD4, 0x90FEE5A0A44647C4, 0x8C5BDA0CD6192E76,
   0xAD30A6F71B19059C, 0x30935AB7D08FFC64, 0xEB5AA93F2317D635, 0xA9A6E6260D712103,
   0x81A57C16DBCF555F, 0x43B831CD0347C826, 0x01F22F1A11A5569F, 0x05E5635A21D9AE61,
   0x64BEFEF28CC970F2, 0x613670957BC46611, 0xB87C5A554FD00ECB, 0x8C3EE88A1CCF32C8,
   0x940C7922AE3A2614, 0x1841F924A2C509E4, 0x16F53526E70465C2, 0x75F644E97F30A13B,
   0xEAF1FF7B5CECA249]

/-- Keccak-f[1600] applied twice to the zero state. -/
def zeroTwice : List Word :=
  [0x2D5C954DF96ECB3C, 0x6A332CD07057B56D, 0x093D8D1270D76B6C, 0x8A20D9B25569D094,
   0x4F9C4F99E5E7F156, 0xF957B9A2DA65FB38, 0x85773DAE1275AF0D, 0xFAF4F247C3D810F7,
   0x1F1B9EE6F79A8759, 0xE4FECC0FEE98B425, 0x68CE61B6B9CE68A1, 0xDEEA66C4BA8F974F,
   0x33C43D836EAFB1F5, 0xE00654042719DBD9, 0x7CF8A9F009831265, 0xFD5449A6BF174743,
   0x97DDAD33D8994B40, 0x48EAD5FC5D0BE774, 0xE3B8C8EE55B7B03C, 0x91A0226E649E42E9,
   0x900E3129E7BADD7B, 0x202A9EC5FAA3CCE8, 0x5B3402464E1C3DB6, 0x609F4E62A44C1059,
   0x20D06CD26A8FBF5C]

-- keep: (c) KECCAKF permutes 25 words in place, once and twice, and writes nothing after them
#guard (step .keccakF (registers 0 0 0) (memory [])).map (contents 26) = some (zeroOnce ++ [0])
#guard ((step .keccakF (registers 0 0 0) (memory [])).bind
  (step .keccakF (registers 0 0 0))).map (contents 26) = some (zeroTwice ++ [0])

-- keep: (c) KECCAKF_XOR cancels a message that is equal to the first 17 words of the state
#guard (step .keccakFXor (registers 0 25 0)
    (memory (List.replicate 17 0x0123456789abcdef ++ List.replicate 8 0
      ++ List.replicate 17 0x0123456789abcdef))).map (contents 25) = some zeroOnce

/-- Twenty words with period 3, then zeros. Word `i + 3` is equal to word `i` for `i < 17`. -/
def periodic : List Word := (List.range 20).map fun i => BitVec.ofNat 64 (0x1111 * (i % 3 + 1))

-- keep: (c) the message at word 0 overlaps the state at word 3, and their sum is the zero state
#guard (step .keccakFXor (registers 3 0 0) (memory periodic)).map (contents 29)
  = some ([0x1111, 0x2222, 0x3333] ++ zeroOnce ++ [0])

/-- A message at word 0 that overlaps a state at word 3. The sum of the two is `zeroOnce`: word
`i + 3` is word `i` plus lane `i` of `zeroOnce` for `i < 17`, and lane `i` alone after that. The 17
message words are distinct, and the 8 state words past the message are nonzero. -/
def overlapping : List Word :=
  (List.range 25).foldl (init := [0x1111, 0x2222, 0x3333]) fun words i =>
    words ++ [if i < 17 then words.getD i 0 ^^^ zeroOnce.getD i 0 else zeroOnce.getD i 0]

-- keep: (c) KECCAKF_XOR uses every message and state word at its own lane, and reads each one before
-- it writes. The message words before the state and the two words after it stay unchanged
#guard (overlapping.take 17).Nodup ∧ (overlapping.drop 20).all (· ≠ 0)
#guard (step .keccakFXor (registers 3 0 0) (memory (overlapping ++ [0x4444, 0x5555]))).map
    (contents 30)
  = some ([0x1111, 0x2222, 0x3333] ++ zeroTwice ++ [0x4444, 0x5555])

/-- The bytes `00 01 .. 3f` as eight little-endian words. -/
def ramp : List Word := (List.range 8).map fun i =>
  (List.range 8).foldl (fun w j => w ||| BitVec.ofNat 64 ((8 * i + j) * 2 ^ (8 * j))) 0

/-- The 32 digest bytes at word `i`, read as one big-endian number. This is the number that the
hexadecimal digest shows. -/
def digest (i : Nat) (mem : Mem) : Nat :=
  (readWords mem (wordAddress start i) 4).toList.foldl (init := 0) fun n w =>
    (List.range 8).foldl (init := n) fun n j => n * 256 + w.toNat / 2 ^ (8 * j) % 256

#guard (ramp.headD 0) = 0x0706050403020100

-- keep: (c) SHA3-256 and Keccak-256 of 64 bytes, with the output apart from the message
#guard (step .sha3_256_64 (registers 0 4 8) (memory [])).map (digest 8)
  = some 0x070fa1ab6fcc557ed14d42941f1967693048551eb9042a8d0a057afbd75e81e0
#guard (step .keccak256_64 (registers 0 4 8) (memory [])).map (digest 8)
  = some 0xad3228b676f7d3cd4284a5443f17f1962b36e491b30a40b2405849e597ba5fb5
#guard (step .sha3_256_64 (registers 0 4 8) (memory ramp)).map (digest 8)
  = some 0xc8ad478f4e1dd9d47dfc3b985708d92db1f8db48fe9cddd459e63c321f490402
#guard (step .keccak256_64 (registers 0 4 8) (memory ramp)).map (digest 8)
  = some 0x002030bde3d4cf89919649775cd71875c4d0ab1708a380e03fefc3a28aa24831

-- keep: (c) the same digests when the output covers words 2 to 5 of the message
#guard (step .sha3_256_64 (registers 0 4 2) (memory ramp)).map (digest 2)
  = some 0xc8ad478f4e1dd9d47dfc3b985708d92db1f8db48fe9cddd459e63c321f490402
#guard (step .keccak256_64 (registers 0 4 2) (memory ramp)).map (digest 2)
  = some 0x002030bde3d4cf89919649775cd71875c4d0ab1708a380e03fefc3a28aa24831

-- keep: (e) a used port that is not aligned or that wraps around 2^64 has no step
#guard (step .keccakF (fun _ => start + 4) (memory [])).isNone
#guard (step .keccakF (fun _ => BitVec.ofNat 64 (2 ^ 64 - 8 * 24)) (memory [])).isNone
#guard (step .keccakF (fun _ => BitVec.ofNat 64 (2 ^ 64 - 8 * 25)) (memory [])).isSome
#guard (step .keccakF (fun r => if r = 10 then start else 1) (memory [])).isSome

end BinaryJoltQed.Tests.Ext.Keccak
