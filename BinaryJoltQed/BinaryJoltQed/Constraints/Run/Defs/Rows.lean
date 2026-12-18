import BinaryJoltQed.Run.Extract

/-!
# Configured whole runs: the bytecode rows of a configuration

The public rows of a configuration `cfg` store the rows that `Rv64i.Configured.lower` gives the
instructions of the program, with the variant selectors, kind digits and flags of `cfg`
(`crates/binary-jolt-arith/src/codec.rs::Codec::for_configuration`). This file defines what it
means for a public row to store such a row, the two directions that tie a program to its public
rows, and the row that a cycle of a committed table fetches.

They differ from the RV64I definitions of `Protocol/Constraints/RowEncoding.lean` and
`Run/State.lean` in two ways. The variant selector is the position of the variant in
`cfg.variants`, which under mask 3 puts `ADVICE` before `SUCCESS`. And an active M instruction
lowers to an `ADVICE` row whose immediate is the operation code (`Rv64i.MulDivOp.code`,
`Rv64i.MulDivWOp.code`), so the fetched row recovers the operation that the integer record checks.

## Main definitions

* `StoresRow`: public row `k` stores a given bytecode row under `cfg`.
* `ListsProgram`, `ProgramRows`: every valid row is the lowered row of a listed instruction, and
  every listed instruction has its lowered row.
* `modeOfCode`: the M operation of an `ADVICE` row's immediate.
* `laneRow`: the bytecode row that cycle `j` of a Boolean table fetches under `cfg`.

## Main statements

None. `Constraints/Run/Statements.lean` states that `laneRow` reads back a stored lowered row
(`LaneRowOfStoresRow`).
-/

namespace BinaryJoltQed.Constraints.Run

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Bytecode (BytecodeRow Configuration Mode Variant)
open BinaryJoltQed.Protocol (boolTable registerName selected wordOf)
open BinaryJoltQed.Protocol.Configured (accessDigit isBranch isStore keyDigit shiftDigit variantAt)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)

section Stored

variable {a b : ℕ}

/-- Public row `k` stores the bytecode row `row` under configuration `cfg`: the fields of
`Protocol.StoresRow`, with the variant selector, the kind digits, `Branch` and `Store` of `cfg`
(`Protocol.Configured.variantAt`, `shiftDigit`, `accessDigit`, `keyDigit`, `isBranch`,
`isStore`). `Codec::encode` writes the variant lane, the lanes of the nonzero register names,
`Imm` and `PCImm` (`crates/binary-jolt-arith/src/codec.rs::Codec::encode`), and the verifier
derives the kind, `Branch` and `Store` fields from the variant lane of the configured catalogue
(`crates/binary-jolt-verifier/src/public/bytecode.rs::BytecodeReadPoints::configured`). At
`Configuration.rv64i` the fields are those of `Protocol.StoresRow`. -/
structure StoresRow (cfg : Configuration) (pub : PublicRows a b) (k : Fin (2 ^ b))
    (row : BytecodeRow) : Prop where
  /-- The row is valid. -/
  valid : pub.valid k = true
  /-- The row's variant `v` sits at position `q` of `cfg.variants`, and the variant selector is
  one-hot at `q`. -/
  variant : ∃ (q : Fin (2 ^ 6)) (v : Variant), variantAt cfg q.val = some v ∧
    row.variant = some v ∧ ∀ q', pub.variant k q' = decide (q' = q)
  /-- The shift kind indicator is that of the variant's shift digit under `cfg`. -/
  shiftKind : ∀ s : Fin (2 ^ 3),
    pub.shiftKind k s = decide (row.variant.bind (shiftDigit cfg) = some s.val)
  /-- The access kind indicator is that of the variant's access digit under `cfg`. -/
  accessKind : ∀ s : Fin (2 ^ 4),
    pub.accessKind k s = decide (row.variant.bind (accessDigit cfg) = some s.val)
  /-- The key kind indicator is that of the variant's key digit under `cfg`. -/
  keyKind : ∀ s : Fin (2 ^ 3),
    pub.keyKind k s = decide (row.variant.bind (keyDigit cfg) = some s.val)
  /-- `Branch` is whether the variant is a conditional branch under `cfg`. -/
  branch : pub.branch k = row.variant.any (isBranch cfg)
  /-- `Store` is whether the variant is a store under `cfg`. -/
  store : pub.store k = row.variant.any (isStore cfg)
  /-- The register name `rs1` is below 32. -/
  rs1_lt : row.rs1.toNat < 32
  /-- The register name `rs2` is below 32. -/
  rs2_lt : row.rs2.toNat < 32
  /-- The register name `rd` is below 32. -/
  rd_lt : row.rd.toNat < 32
  /-- `Rs1Ra` is the indicator of the row's `rs1`. -/
  rs1 : ∀ u : Fin (2 ^ 5), pub.rs1Ra k u = decide (u.val = row.rs1.toNat)
  /-- `Rs2Ra` is the indicator of the row's `rs2`. -/
  rs2 : ∀ u : Fin (2 ^ 5), pub.rs2Ra k u = decide (u.val = row.rs2.toNat)
  /-- `RdWa` is the indicator of the row's `rd`. -/
  rd : ∀ u : Fin (2 ^ 5), pub.rdWa k u = decide (u.val = row.rd.toNat)
  /-- `Imm` is the row's immediate. -/
  imm : pub.imm k = row.imm
  /-- `PCImm` is the row's `pcPlusImm`. -/
  pcImm : pub.pcImm k = row.pcPlusImm

/-- Every valid public row stores the lowered row of an instruction that `prog` lists at its PC:
for each valid row `k` there are an instruction `i` with `prog (pub.pc k) = some i` and a row
`row` with `Configured.lower cfg lowestAddress (pub.pc k) i = some row` that row `k` stores
(`StoresRow`). Rust computes the public rows of a public program by lowering it
(`crates/binary-jolt-verifier/src/program.rs::PublicProgram::lower`, which calls
`crates/binary-jolt-arith/src/bytecode/lower.rs::Bytecode::lower`). Soundness needs this
direction: the row a cycle fetches must be the lowered row of a listed instruction. -/
def ListsProgram (cfg : Configuration) (prog : Program) (lowestAddress : Word)
    (pub : PublicRows a b) : Prop :=
  ∀ k, pub.valid k = true → ∃ i row, prog (pub.pc k) = some i ∧
    Configured.lower cfg lowestAddress (pub.pc k) i = some row ∧ StoresRow cfg pub k row

/-- Every instruction that `prog` lists has a public row that stores its lowered row: for each
`prog pc = some i` there are a row index `k` with PC `pc` and a row `row` with
`Configured.lower cfg lowestAddress pc i = some row` that row `k` stores. This is the converse of
`ListsProgram`. Completeness needs it, since every PC an honest run fetches must have a row for
the bytecode chunks to select. It fails when `cfg` rejects a listed instruction, as lowering then
returns `none`, which is right: Rust's lowering rejects such a program
(`crates/binary-jolt-arith/src/bytecode/lower.rs::Bytecode::family_row`). -/
def ProgramRows (cfg : Configuration) (prog : Program) (lowestAddress : Word)
    (pub : PublicRows a b) : Prop :=
  ∀ pc i, prog pc = some i → ∃ k row, pub.pc k = pc ∧
    Configured.lower cfg lowestAddress pc i = some row ∧ StoresRow cfg pub k row

end Stored

/-- The M operation whose code is `code`: the inverse of `Rv64i.MulDivOp.code` on 0 to 7 and of
`Rv64i.MulDivWOp.code` on 8 to 12, and `none` for every other code. An active M instruction
lowers to an `ADVICE` row whose immediate is this code
(`crates/binary-jolt-arith/src/bytecode/mode.rs::Mode::code`,
`crates/binary-jolt-arith/src/integer/rv64m.rs::MOpcode`). -/
def modeOfCode (code : Word) : Option Mode :=
  match code.toNat with
  | 0 => some (.mul (.inl .mul))
  | 1 => some (.mul (.inl .mulh))
  | 2 => some (.mul (.inl .mulhsu))
  | 3 => some (.mul (.inl .mulhu))
  | 4 => some (.mul (.inl .div))
  | 5 => some (.mul (.inl .divu))
  | 6 => some (.mul (.inl .rem))
  | 7 => some (.mul (.inl .remu))
  | 8 => some (.mul (.inr .mulw))
  | 9 => some (.mul (.inr .divw))
  | 10 => some (.mul (.inr .divuw))
  | 11 => some (.mul (.inr .remw))
  | 12 => some (.mul (.inr .remuw))
  | _ => none

variable {T : ℕ}

/-- The bytecode row that cycle `j` of the Boolean table `boolBits` fetches under configuration
`cfg`: `Protocol.laneRow` with the variant taken from `cfg.variants` at the fetched selector, and
with the mode of an `ADVICE` row read from its immediate (`modeOfCode`). `exit` and `tag` are
`false` and `none`, as for every row that `Configured.lower` gives an RV64IM instruction.

`Configured.laneWords` does not read the mode. Only `Configured.IntegerRecord` reads it, which
fixes the destination value of an active M instruction. -/
def laneRow (cfg : Configuration) (boolBits : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (j : Fin T) : BytecodeRow :=
  let table := boolTable boolBits
  let variant := (selected fun q => Protocol.Tables.variant widths table pub q j).bind
    fun q => cfg.variants[q.val]?
  let imm := wordOf fun i => Protocol.Tables.imm widths table pub i j
  { exit := false
    mode := if variant = some .ADVICE then modeOfCode imm else none
    tag := none
    variant := variant
    pc := wordOf fun i => Protocol.Tables.pc widths table pub i j
    imm := imm
    fallThroughPc := wordOf fun i => Protocol.Tables.ft widths table pub i j
    pcPlusImm := wordOf fun i => Protocol.Tables.pcImm widths table pub i j
    rs1 := registerName fun u => Protocol.Tables.rs1Ra widths table pub u j
    rs2 := registerName fun u => Protocol.Tables.rs2Ra widths table pub u j
    rd := registerName fun u => Protocol.Tables.rdWa widths table pub u j }

end BinaryJoltQed.Constraints.Run
