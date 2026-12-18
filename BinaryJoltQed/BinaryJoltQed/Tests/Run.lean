/- Hand-written; not produced by `binary-jolt-lean-gen`. -/

import BinaryJoltQed.Run.Extract

/-! # Whole-run tests: the extractor recovers a run from its honest table

A program of eight instructions (two `ADDI`s, then a loop of `SD`, `LD`, `SLLI`, `ADDI` and a
taken-then-untaken `BNE`, then `jolt.success`) runs for $T=2^4$ cycles at the layout with one 5-bit
RAM chunk and one 3-bit bytecode chunk. The public rows are built from the program the way Rust
lowers a public program (`rowOf`, then the fields of `Protocol.StoresRow`). Its 14 `#guard` tests
check that `programOf` decodes every row back to its instruction, that on 423 sample instructions of
every form `decodeRow` returns an instruction with an even offset whose `rowOf` is the same row (one
preimage: `FENCE` decodes to `LUI x0, 0`, which shares its row), that the run halts with the
expected outputs, that `extract` applied to `honestBits` of the run returns the run's state after
every cycle, and that flipping one table entry changes the extracted state. These are tests on
concrete data, not proofs.
-/

namespace BinaryJoltQed.Tests.Run

open BinaryJoltQed BinaryJoltQed.Rv64i BinaryJoltQed.Run
open BinaryJoltQed.Protocol (variantAt shiftDigit accessDigit keyDigit isBranch isStore)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)

/-- One RAM chunk of 5 bits ($K=32$ doublewords) and one bytecode chunk of 3 bits (8 rows). -/
def widths : Protocol.Layout.ChunkWidths := ⟨[5], [3]⟩

/-- The PC of bytecode row 0. -/
def pcBase : Word := 0x1000#64

/-- The lowest RAM byte address. -/
def lowestAddress : Word := 0x100#64

/-- The program, one instruction per bytecode row. -/
def instrs : List Instr :=
  [ .opImm .addi 1 0 0x100#12,      -- x1 := lowestAddress
    .opImm .addi 2 0 2#12,          -- x2 := 2
    .store .sd 2 1 8#12,            -- RAM word 1 := x2
    .load .ld 3 1 8#12,             -- x3 := RAM word 1
    .shiftImm .slli 4 3 2#6,        -- x4 := x3 << 2
    .opImm .addi 2 2 (-1 : BitVec 12), -- x2 := x2 - 1
    .branch .bne 2 0 (-16 : BitVec 13), -- back to the store while x2 ≠ 0
    .success ]

/-- The program as a map from PCs: instruction `k` at $\mathrm{pc}_{\rm base}+4k$. -/
def prog : Program := fun pc =>
  (List.range instrs.length).findSome? fun k =>
    if pc = pcBase + BitVec.ofNat 64 (4 * k) then instrs[k]? else none

/-- The RAM window. -/
def window : Window (2 ^ logKRam widths) := windowOf _ lowestAddress (by decide) (by decide)

/-- The initial RAM: an image word at word 0, zero elsewhere. -/
def initialRam (k : Fin (2 ^ logKRam widths)) : Word := if k.val = 0 then 0xdeadbeef#64 else 0

/-- The row that instruction `k` lowers to, if `k` is a program row. -/
def rowAt (k : ℕ) : Option Bytecode.BytecodeRow :=
  instrs[k]?.map (rowOf lowestAddress (pcBase + BitVec.ofNat 64 (4 * k)))

/-- The public rows of the program, filled as Rust's codec fills them: valid program rows with
the selector, kind digits, flags, register indicators and immediates of their `rowOf` row, zero
rows past the program. The final PC is that of the `jolt.success` row, the I/O mask selects
RAM word 1 and its expected value is the last value stored there. -/
def pub : PublicRows (logKRam widths) (logKBytecode widths) where
  pcBase := pcBase
  imm k := ((rowAt k.val).map (·.imm)).getD 0
  pcImm k := ((rowAt k.val).map (·.pcPlusImm)).getD 0
  variant k q := ((rowAt k.val).bind (·.variant)).any fun v => variantAt q.val == some v
  shiftKind k s := ((rowAt k.val).bind (·.variant)).bind shiftDigit == some s.val
  accessKind k s := ((rowAt k.val).bind (·.variant)).bind accessDigit == some s.val
  keyKind k s := ((rowAt k.val).bind (·.variant)).bind keyDigit == some s.val
  branch k := ((rowAt k.val).bind (·.variant)).any isBranch
  store k := ((rowAt k.val).bind (·.variant)).any isStore
  rs1Ra k u := (rowAt k.val).any fun r => u.val == r.rs1.toNat
  rs2Ra k u := (rowAt k.val).any fun r => u.val == r.rs2.toNat
  rdWa k u := (rowAt k.val).any fun r => u.val == r.rd.toNat
  valid k := (rowAt k.val).isSome
  initialRam := initialRam
  ioMask k := k.val == 1
  valIo k := if k.val = 1 then 1 else 0
  entry := pcBase
  final := pcBase + 28

/-- The initial state the public data fixes. -/
def σ₀ : State (2 ^ logKRam widths) := initialState pub

/-- Whether two states agree in PC, every register and every RAM word. -/
def sameState (σ τ : State (2 ^ logKRam widths)) : Bool :=
  σ.pc == τ.pc && (List.finRange 32).all (fun r => σ.regs (BitVec.ofFin r) == τ.regs (BitVec.ofFin r)) &&
    (List.finRange (2 ^ logKRam widths)).all fun k => σ.ram k == τ.ram k

/-! ## `programOf` decodes the rows -/

#guard (List.range 8).all fun k =>
  programOf pub lowestAddress (pcBase + BitVec.ofNat 64 (4 * k)) == instrs[k]?

-- Past the program, misaligned and below the base, `programOf` lists nothing.
#guard programOf pub lowestAddress (pcBase + 32) == none
#guard programOf pub lowestAddress (pcBase + 2) == none
#guard programOf pub lowestAddress (pcBase - 4) == none

/-- Sample instructions of every form: three register triples (destination zero, a general
one, and source `x0`), immediates at zero, one, the extremes and negative values, and every
shift amount bound. -/
def samples : List Instr :=
  let imm12 : List (BitVec 12) := [0, 1, 0x7ff, -1, -2048]
  [((0 : Reg), (7 : Reg), (31 : Reg)), (5, 7, 31), (31, 0, 1)].flatMap fun (d, r₁, r₂) =>
    [.lui d 0xabcde, .auipc d 0x80000, .jal d 0xffffe, .jal d (-4), .jalr d r₁ 0x7ff,
      .jalr d r₁ (-1), .addiw d r₁ (-2048), .fence, .ecall, .ebreak, .success] ++
    ([BranchOp.beq, .bne, .blt, .bge, .bltu, .bgeu].flatMap fun op =>
      [.branch op r₁ r₂ (-4096), .branch op r₁ r₂ 0xffe]) ++
    ([LoadOp.lb, .lh, .lw, .ld, .lbu, .lhu, .lwu].flatMap fun op => imm12.map (.load op d r₁ ·)) ++
    ([StoreOp.sb, .sh, .sw, .sd].flatMap fun op => imm12.map (.store op r₂ r₁ ·)) ++
    ([ImmOp.addi, .slti, .sltiu, .xori, .ori, .andi].flatMap fun op =>
      imm12.map (.opImm op d r₁ ·)) ++
    ([ShiftImmOp.slli, .srli, .srai].flatMap fun op => [0, 1, 63].map (.shiftImm op d r₁ ·)) ++
    ([ShiftImmWOp.slliw, .srliw, .sraiw].flatMap fun op =>
      [0, 1, 31].map (.shiftImmW op d r₁ ·)) ++
    ([RegOp.add, .sub, .sll, .slt, .sltu, .xor, .srl, .sra, .or, .and].map (.op · d r₁ r₂)) ++
    ([RegWOp.addw, .subw, .sllw, .srlw, .sraw].map (.opW · d r₁ r₂))

-- The round trip of `rowOf` through `decodeRow` (`DecodeRowComplete` with `DecodeRowSound`):
-- every sample decodes to an instruction with an even offset and the same row.
#guard samples.all fun i =>
  let row := rowOf lowestAddress pcBase i
  match decodeRow lowestAddress pcBase row with
  | some j => evenOffset j && decide (rowOf lowestAddress pcBase j = row)
  | none => false

-- `decodeRow` returns one preimage: `FENCE` and `LUI x0, 0` share a row, and it returns the latter.
#guard decodeRow lowestAddress pcBase (rowOf lowestAddress pcBase .fence) == some (.lui 0 0)

/-! ## The run -/

/-- The state after the 16 cycles. -/
def σT : Option (State (2 ^ logKRam widths)) := run prog window 16 σ₀

#guard σT.isSome
#guard σT.any fun σ => σ.pc == pub.final && prog σ.pc == some (haltInstr false)
#guard σT.any fun σ => σ.regs 3 == 1 && σ.regs 4 == 4 && σ.ram 1 == 1 && σ.ram 0 == 0xdeadbeef#64
#guard σT.any fun σ => decide (OutputsMatch pub σ)

/-! ## `extract` recovers the run from `honestBits` -/

/-- The honest rows of the run, evaluated once. -/
def rows : Array (Array Bool) := honestRows widths pcBase prog window σ₀ (2 ^ 4)

/-- The honest table of the run over $\mathbb{F}_2$, read from `rows`. -/
def bits (j : Fin (2 ^ 4)) (c : Fin 256) : ZMod 2 := Protocol.Tables.ofBool (readRows rows j.val c.val)

/-- `bits` is `honestBits` of the run. -/
example : bits = honestBits (ZMod 2) widths pcBase prog window σ₀ := rfl

-- Every cycle sets a column: the table is not all zero.
#guard (List.finRange 16).all fun j => (List.finRange 256).any fun c => bits j c == 1

-- `extract` returns the run's state after every number of cycles, 0 to 16.
#guard (List.finRange 17).all fun j =>
  (run prog window j.val σ₀).any (sameState (extract widths bits pub j))

/-- `bits` with column 0 of cycle 1 (bit 0 of `Inc`, which `ADDI x2, x0, 2` leaves clear)
flipped. -/
def flipped (j : Fin (2 ^ 4)) (c : Fin 256) : ZMod 2 :=
  if j.val = 1 ∧ c.val = 0 then 1 - bits j c else bits j c

-- The extracted state depends on the table: after the flip, `x2` after cycle 1 is 3, not 2.
#guard (extract widths flipped pub 2).regs 2 == 3
#guard !(run prog window 2 σ₀).any (sameState (extract widths flipped pub 2))

end BinaryJoltQed.Tests.Run
