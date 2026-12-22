import BinaryJoltQed.Spec.Defs.Instance
import Mathlib.Tactic.MkIffOfInductiveProp

/-!
# Checking a finite source program

The table check takes raw fields, before a caller can construct a configured statement.
After header admission the byte check reads the initial RAM, including the public input.
The digest check compares the supplied bytes with the result of the two SHA3-256 hashes.

The Boolean checks characterize acceptance only. They do not reproduce Rust's rejection
order or error variants. For example, with duplicate PCs and a zero image word,
`crates/binary-jolt-arith/src/bytecode/lower.rs::Bytecode::place` rejects the duplicate
before `crates/binary-jolt-verifier/src/program.rs::PublicProgram::lower` checks the image.
Here `checkTable` checks the image first and returns `false` for either defect.
-/

namespace BinaryJoltQed.Spec.ProgramCheck

open Bytecode Verifier Protocol Tables Rv64i Run
open VCVio.Algorithms.Keccak

/-- A finite source listing. Repeated PCs are invalid, including identical duplicates.
`crates/binary-jolt-arith/src/bytecode/lower.rs::Bytecode::place` -/
abbrev Listing := List (Word × Instr)

/-- The instruction at a PC, or no instruction in a gap. -/
def source (text : Listing) : Program := fun pc => text.lookup pc

/-- The public columns and sorted nonzero image words after ELF decoding, before
the checker constructs any evidence. The table exponent is the supplied size.
`crates/binary-jolt-trace/src/preprocess.rs::preprocess_with_configuration`,
`crates/binary-jolt-arith/src/bytecode/image.rs::Bytecode::preprocess_image`,
`crates/binary-jolt-verifier/src/program.rs::describe` -/
structure Raw where
  /-- Exponent of the padded bytecode table. -/
  logKBytecode : ℕ
  /-- First text address. -/
  pcBase : UInt64
  /-- Initial PC. -/
  entryPc : UInt64
  /-- Byte address of RAM word zero. -/
  lowestAddress : UInt64
  /-- Packed columns, including padding. -/
  rows : BytecodeRows
  /-- Nonzero RAM words indexed from the lowest address. -/
  image : Array (UInt64 × UInt64)

/-- Public columns without the runtime I/O fields. -/
abbrev Raw.pub (r : Raw) := r.rows.toRows r.pcBase r.logKBytecode

/-- Forget all evidence, including the proof that the arrays have the declared size. -/
def raw {cfg : Configuration} (p : ConfiguredProgram cfg) : Raw :=
  ⟨p.logKBytecode, p.pcBase, p.entryPc, p.lowestAddress, p.rows, p.image⟩

-- Read witnesses from the corresponding option, even for types with large domains.
local instance {α : Type} (o : Option α) (P : α → Prop) [∀ x, Decidable (P x)] :
    Decidable (∃ x, o = some x ∧ P x) := by
  cases o with
  | none => exact isFalse (by simp)
  | some x => exact decidable_of_iff (P x) (by simp)

mk_iff_of_inductive_prop BinaryJoltQed.Constraints.Run.StoresRow BinaryJoltQed.Spec.ProgramCheck.stores_iff
mk_iff_of_inductive_prop BinaryJoltQed.Protocol.Configured.RowsEncoded BinaryJoltQed.Spec.ProgramCheck.encoded_iff
mk_iff_of_inductive_prop BinaryJoltQed.Protocol.Tables.PublicRows.PcRangeFits BinaryJoltQed.Spec.ProgramCheck.range_iff

variable {a b : ℕ} (cfg : Configuration) (pub : PublicRows a b)

local instance (k : Fin (2 ^ b)) (row : BytecodeRow) :
    Decidable (Constraints.Run.StoresRow cfg pub k row) :=
  decidable_of_iff _ (stores_iff cfg pub k row).symm

-- Check three independent register indicators without enumerating register triples.
local instance (f g h : Fin (2 ^ 5) → Bool) :
    Decidable (∃ x y z, (∀ u, f u = decide (u = x)) ∧
      (∀ u, g u = decide (u = y)) ∧ (∀ u, h u = decide (u = z))) :=
  decidable_of_iff (OneHot f ∧ OneHot g ∧ OneHot h) (by
    constructor
    · rintro ⟨⟨x, -, hx⟩, ⟨y, -, hy⟩, ⟨z, -, hz⟩⟩
      exact ⟨x, y, z, hx, hy, hz⟩
    · rintro ⟨x, y, z, hx, hy, hz⟩
      exact ⟨⟨x, by simp [hx], hx⟩, ⟨y, by simp [hy], hy⟩, ⟨z, by simp [hz], hz⟩⟩)

set_option synthInstance.maxSize 512 in
local instance (la : Word) : Decidable (Protocol.Configured.RowsEncoded cfg la pub) :=
  decidable_of_iff _ (encoded_iff cfg la pub).symm

local instance : Decidable pub.PcRangeFits := decidable_of_iff _ (range_iff pub).symm

/-- Exactly the metadata, image and encoding fields of `ConfiguredProgram` apart from
the source witnesses, which we recover from the listing.
`crates/binary-jolt-verifier/src/program.rs::image_bounds`,
`crates/binary-jolt-arith/src/codec.rs::Codec::encode` -/
def Fields (r : Raw) : Prop :=
  (1 ≤ r.logKBytecode ∧ r.logKBytecode ≤ 28) ∧ r.entryPc.toNat % 4 = 0 ∧
  r.rows.Sized r.logKBytecode ∧ ImageOk r.lowestAddress r.image ∧ r.pub.PcRangeFits ∧
  Protocol.Configured.RowsEncoded cfg r.lowestAddress.toBitVec r.pub ∧
  r.pub.valid ⟨0, Nat.two_pow_pos _⟩ = true

local instance (r : Raw) : Decidable (Fields cfg r) := by unfold Fields; infer_instance

/-- Locate a source instruction on the PC grid, lower it and compare every stored field.
`crates/binary-jolt-arith/src/bytecode/lower.rs::Bytecode::source_row` -/
def Lowered (la pc : Word) (i : Instr) : Prop :=
  ∃ k, rowIndex pub pc = some k ∧ ∃ row, Rv64i.Configured.lower cfg la pc i = some row ∧
    Constraints.Run.StoresRow cfg pub k row

local instance (la pc : Word) (i : Instr) : Decidable (Lowered cfg pub la pc i) := by
  unfold Lowered
  infer_instance

/-- Check both directions of coverage. The offset check lets us construct the program
before header admission determines the RAM window.
`crates/binary-jolt-arith/src/bytecode/lower.rs::Bytecode::lower` -/
def checkTable (r : Raw) (text : Listing) : Bool :=
  decide (Fields cfg r) && decide (text.map Prod.fst).Nodup &&
    (text.all fun e => evenOffset e.2 &&
      decide (Lowered cfg r.pub r.lowestAddress.toBitVec e.1 e.2)) &&
    decide (∀ k, r.pub.valid k = true → (source text (r.pub.pc k)).isSome = true)

open LeanRV64D (regidx)
deriving instance DecidableEq for regidx, RiscvInstruction

local instance (bits : BitVec 32) (i : Instr) : Decidable (SourceDecodes bits i) := by
  unfold SourceDecodes
  split <;> infer_instance

attribute [- instance] instDecidableEqRegidx_binaryJoltQed instDecidableEqRiscvInstruction

/-- A partial byte map, as in `ramImage`. -/
abbrev Bytes := ℕ → Option (BitVec 8)

/-- Fetch four bytes without wrapping, check the width bits and decode the word.
The private success marker has its own encoding. -/
def fetch (ram : Bytes) (pc : Word) (i : Instr) : Bool :=
  (ram pc.toNat).any fun b0 => (ram (pc.toNat + 1)).any fun b1 =>
    (ram (pc.toNat + 2)).any fun b2 => (ram (pc.toNat + 3)).any fun b3 =>
      decide ((b1 ++ b0 : BitVec 16).extractLsb 1 0 = 0b11#2 ∧
        SourceDecodes (b3 ++ b2 ++ (b1 ++ b0)) i ∧
        JoltISA.RAM_START_ADDRESS ≤ pc.toNat ∧ pc.toNat + 4 ≤ 2 ^ 64)

/-- Check the table, sparse image and instruction bytes of the initial RAM. -/
def check (r : Raw) (text : Listing) (ram : Bytes) : Bool :=
  checkTable cfg r text && text.all fun e => fetch ram e.1 e.2

/-- Compare the statement digest with SHA3-256 of the model's public preimage.
`crates/binary-jolt-verifier/src/program.rs::PublicProgram::new` -/
def checkDigest {c : Configuration} (p : ConfiguredProgram c) (text : Listing) : Bool :=
  decide (p.digest.toArray = (sha3Digest256 (p.publicPreimage (source text))).data)

/-- The epoch-1 inner preimage for the four masks in scope. The configured domain
differs from the one in the current `ConfiguredProgram.programPreimage`.
`crates/binary-jolt-verifier/src/program.rs::program_digest` -/
def epochOneInner {c : Configuration} (p : ConfiguredProgram c) (text : Listing) : ByteArray :=
  let rows := (List.range p.extent).filterMap (p.digestRow (source text))
  let domain := if c = Configuration.rv64i then "binary-jolt-program-v1"
    else if c.xgf128 then "binary-jolt-program-v1-pair" else "binary-jolt-program-v1-configured"
  let code := rows.foldl (· ++ ·) (domain.toUTF8 ++ Transcript.le64 rows.length.toUInt64)
  p.image.foldl (fun bytes entry =>
    bytes ++ Transcript.le64 (p.lowestAddress + 8 * entry.1) ++ Transcript.le64 entry.2)
    (code ++ Transcript.le64 p.image.size.toUInt64)

/-- Bind the epoch-1 text and image to the metadata and enabled families for masks 0–3.
`crates/binary-jolt-verifier/src/program.rs::PublicProgram::new` -/
def epochOnePublic {c : Configuration} (p : ConfiguredProgram c) (text : Listing) : ByteArray :=
  ProgramDigest.publicPreimage c (epochOneInner p text) p.pcBase p.logKBytecode p.extent
    p.lowestAddress p.imageStart p.logImageWords p.entryPc

/-- Compare the digest on the epoch-1 wire with the recomputed digest. -/
def checkEpochOneDigest {c : Configuration} (p : ConfiguredProgram c) (text : Listing) : Bool :=
  decide (p.digest.toArray = (sha3Digest256 (epochOnePublic p text)).data)

/-- Check the declared table size, source, initial RAM and epoch-1 digest together.
`crates/binary-jolt-verifier/src/program.rs::PublicProgram::new` -/
def checkEpochOne {c : Configuration} (logKBytecode : ℕ) (p : ConfiguredProgram c)
    (text : Listing) (ram : Bytes) : Bool :=
  decide (p.logKBytecode = logKBytecode) && check c (raw p) text ram && checkEpochOneDigest p text

/-- Neither of the two pairs of SHA3-256 inputs under comparison collides.
This local hypothesis concerns just these programs. It makes no global injectivity claim. -/
def NoSha3Collision (outer₁ outer₂ inner₁ inner₂ : ByteArray) : Prop :=
  (sha3Digest256 outer₁ = sha3Digest256 outer₂ → outer₁ = outer₂) ∧
  (sha3Digest256 inner₁ = sha3Digest256 inner₂ → inner₁ = inner₂)

private def fence : Raw :=
  { logKBytecode := 1, pcBase := 0x80000000, entryPc := 0x80000000, lowestAddress := 0x80000000
    rows := { imm := #[0, 0], pcImm := #[0x80000000, 0], variant := #[2^35, 0]
              shiftKind := #[0, 0], accessKind := #[0, 0], keyKind := #[0, 0]
              rs1Ra := #[1, 0], rs2Ra := #[1, 0], rdWa := #[1, 0], flags := #[4, 0] }
    image := #[(0, 0x0f)] }

private def fenceBytes (addr : ℕ) : Option (BitVec 8) :=
  if 0x80000000 ≤ addr ∧ addr < 0x80000008 then
    some (wordByte 0x0f (addr - 0x80000000))
  else none

-- keep: (c) FENCE and LUI x0, 0 lower to the same row. Only FENCE matches these bytes.
set_option maxHeartbeats 4000000 in
example : check .rv64i fence [(0x80000000, .fence)] fenceBytes = true ∧
    check .rv64i fence [(0x80000000, .lui 0 0)] fenceBytes = false := by decide +kernel

-- keep: (e) A missing instruction, repeated PC or zero image word violates preprocessing.
set_option maxHeartbeats 4000000 in
example : checkTable .rv64i fence [] = false ∧
    checkTable .rv64i fence [(0x80000000, .fence), (0x80000000, .fence)] = false ∧
    checkTable .rv64i { fence with image := #[(0, 0)] } [(0x80000000, .fence)] = false := by
  decide +kernel

end BinaryJoltQed.Spec.ProgramCheck
