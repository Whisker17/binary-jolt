import BinaryJoltQed.Protocol.Constraints.RowEncoding

/-!
# Whole runs: the bridge from public data to the machine

The machine objects that the public rows fix, all computable. `haltInstr` is the halt instruction
that the public panic bit selects (`EBREAK` or `jolt.success`), and `windowOf` is the RAM window of
a layout's lowest address. `initialState` is the machine state before cycle zero: PC `pub.entry`,
every register zero and RAM `PublicRows.initialRam`. `OutputsMatch` says that the final RAM agrees
with the public I/O words on the I/O mask. The program-row relations `ListsProgram` and
`ProgramRows` say that a program and its public rows agree, one direction each, and `SourceRows`
says that every valid public row is the row of a source instruction with an even offset.
`storedRow`, `decodeRow` and `programOf` decode the valid public rows back to a `Program`. When the
PC range fits (`PcRangeFits`) and every valid row is a source row (`SourceRows`), that program and
the rows agree in both directions (`ListsProgram` and `ProgramRows`), which `ProgramOfEncodes`
states. Its instruction at a row can differ from the source's when two instructions share a row:
`decodeRow` returns `LUI x0, 0` for the row of `FENCE`.

The statements about these objects are in `Run/Statements.lean`, and `Run/Bridge/` proves the
bridge statements about `storedRow`, `decodeRow` and `programOf`.
-/

namespace BinaryJoltQed.Run

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Bytecode (BytecodeRow Variant)
open BinaryJoltQed.Protocol (StoresRow variantAt)
open BinaryJoltQed.Protocol.Tables (PublicRows)

variable {a b : ℕ}

/-! ## The halt, the window and the initial state -/

/-- The halt instruction that the public panic bit selects: `EBREAK` for panic, `jolt.success`
otherwise. Its row has the variant `Protocol.haltVariant panic` (`EBREAK` or `SUCCESS`), which
Rust's halt check requires at the final row: `HaltSuccessor::matches_encoded`
(`crates/binary-jolt-verifier/src/public/bytecode/halt.rs::matches_encoded`), called by
`check_public_halt`
(`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt`). -/
def haltInstr (panic : Bool) : Instr := if panic then .ebreak else .success

/-- The RAM window of $2^a$ doublewords at `lowestAddress`. The two hypotheses are the checks of
`Layout::check_domain`, which `Layout::new` calls
(`crates/binary-jolt-arith/src/layout.rs::check_domain`): `LowestAddressNotAligned` rejects a base
that is not a multiple of 8, and `RamRangeOverflow` rejects a range whose end passes $2^{64}$.
The window requires aligned data accesses (`zicclsm` is `false`), as the RV64I access lines do. -/
def windowOf (a : ℕ) (lowestAddress : Word) (aligned : lowestAddress.toNat % 8 = 0)
    (fits : lowestAddress.toNat + 8 * 2 ^ a ≤ 2 ^ 64) : Window (2 ^ a) :=
  ⟨lowestAddress, aligned, fits, false⟩

/-- The machine state before cycle zero: PC `pub.entry`, every register zero and RAM
$M_0$ = `pub.initialRam`. Rust fixes the three parts as follows.

* The PC fetched at cycle zero is the entry PC (the entry term of `BytecodeReadAddress`,
  `crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeReadAddressSymbolic::input_expression`;
  `Protocol.EntryPc`).
* The register genesis term is zero: without a continuation `registers_initial` is zero
  (`crates/binary-jolt-verifier/src/stages/memory/value/mod.rs::from_points`), and
  `derive_input_term` returns it
  (`crates/binary-jolt-verifier/src/stages/memory/value/val_evaluation.rs::RegistersValEvaluation::derive_input_term`;
  `Protocol.InitialMemory`).
* The RAM genesis term is the input evaluation plus the image evaluation
  (`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::input_expression`):
  the public inputs (`crates/binary-jolt-verifier/src/public/ram_init.rs::evaluate`) and, for a
  public program, its image
  (`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::from_upstream_with_evaluators`).
  Lean's `pub.initialRam` is that sum, $M_0$, whose image part is `pub.initialRam ^^^ inputRam`
  (`Protocol.EvalContext.inputRam`). The machine starts from all of $M_0$, inputs included, so this
  state takes no input argument. -/
def initialState (pub : PublicRows a b) : State (2 ^ a) where
  pc := pub.entry
  regs _ := 0
  ram := pub.initialRam

/-- The RAM `σ` agrees with the public I/O words on the I/O mask: $\sigma.\mathrm{ram}[k] =
\mathrm{ValIo}[k]$ wherever $\mathrm{IoMask}[k]$ is set. This is the pointwise relation that
Rust's RAM output check (`RamOutputCheck`,
`crates/binary-jolt-verifier/src/claims/ram/output_check.rs::input_expression`,
`crates/binary-jolt-verifier/src/claims/ram/output_check.rs::output_expression`) is meant to
establish through the protocol's soundness argument. Rust itself checks one sampled, batched
sum-check endpoint, not every address
(`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::verify_stream`).
The relation is stated as `Protocol.OutputsAgree` on the tables. -/
def OutputsMatch (pub : PublicRows a b) (σ : State (2 ^ a)) : Prop :=
  ∀ k, pub.ioMask k = true → σ.ram k = pub.valIo k

instance (pub : PublicRows a b) (σ : State (2 ^ a)) : Decidable (OutputsMatch pub σ) :=
  inferInstanceAs (Decidable (∀ _, _))

/-! ## A program and its public rows -/

/-- Every valid public row is the row of an instruction that `prog` lists at the row's PC: for
each valid row `k` there is an `i` with `prog (pub.pc k) = some i`, and row `k` stores
`rowOf lowestAddress (pub.pc k) i` (`Protocol.StoresRow`, the fields of Rust's `Codec::encode`,
`crates/binary-jolt-arith/src/codec.rs::encode`). Rust computes the public rows of a public
program by lowering it (`PublicProgram::lower`, `crates/binary-jolt-verifier/src/program.rs::lower`,
which calls `BytecodeRow::from_source`, `crates/binary-jolt-arith/src/bytecode/row.rs::from_source`,
modelled by `rowOf`). Soundness needs this direction: a fetched valid row must be an
instruction of the program. -/
def ListsProgram (prog : Program) (lowestAddress : Word) (pub : PublicRows a b) : Prop :=
  ∀ k, pub.valid k = true →
    ∃ i, prog (pub.pc k) = some i ∧ StoresRow pub k (rowOf lowestAddress (pub.pc k) i)

/-- Every instruction that `prog` lists has a public row: for each `prog pc = some i` there is a
row `k` with PC `pc` that stores `rowOf lowestAddress pc i`. This is the converse of
`ListsProgram`, and completeness needs it: every PC an honest run fetches must have a row for
the bytecode chunks to select. Rust's lowering (`PublicProgram::lower`,
`crates/binary-jolt-verifier/src/program.rs::lower`) emits rows only for supported, admitted
RV64I instructions: a compressed or unsupported source instruction becomes an invalid row
(`crates/binary-jolt-arith/src/bytecode/row.rs::BytecodeRow::from_source`), which the lowering
skips (`crates/binary-jolt-arith/src/bytecode/lower.rs::Bytecode::lower`). -/
def ProgramRows (prog : Program) (lowestAddress : Word) (pub : PublicRows a b) : Prop :=
  ∀ pc i, prog pc = some i → ∃ k, pub.pc k = pc ∧ StoresRow pub k (rowOf lowestAddress pc i)

/-- The offset encoding check of `Program.Aligned` on one instruction: a branch or `JAL` offset
is even. Rust's program admission rejects odd PC-relative offsets, the check that
`Program.Aligned` models. -/
def evenOffset : Instr → Bool
  | .branch _ _ _ imm => !imm.getLsbD 0
  | .jal _ imm => !imm.getLsbD 0
  | _ => true

/-- Every valid public row is the row of some RV64I source instruction with an even offset:
`StoresRow pub k (rowOf lowestAddress (pub.pc k) i)` for some `i` with `Instr.inM i = false` and
`evenOffset i`. This is a property of the public rows alone, which Rust gets by computing them
from the public program (`PublicProgram::lower`,
`crates/binary-jolt-verifier/src/program.rs::lower`). It is what `programOf` needs to list every
valid row (`ProgramOfEncodes`). The witness has no M instruction because `decodeRow` returns
none (`decodeRow_inM`). -/
def SourceRows (lowestAddress : Word) (pub : PublicRows a b) : Prop :=
  ∀ k, pub.valid k = true →
    ∃ i, i.inM = false ∧ evenOffset i = true ∧
      StoresRow pub k (rowOf lowestAddress (pub.pc k) i)

/-! ## Decoding the public rows -/

/-- The register name that a public register indicator selects: the first set index, zero
when none is set. On the indicator of one register it is that register, as `StoresRow`
requires of a valid row. This is `Protocol.registerName` on public data. -/
def indicatorName (f : Fin (2 ^ 5) → Bool) : BitVec 8 :=
  match (List.finRange (2 ^ 5)).find? f with
  | some u => BitVec.ofNat 8 u.val
  | none => 0#8

/-- The bytecode row that public row `k` stores, read back from the public fields: the dense
`rv64i` variant at the first set `Variant` selector (`Protocol.variantAt`), the register names
of the three indicators (`indicatorName`), `Imm` and `PCImm`, and the geometric PC and
fall-through PC (`PublicRows.pc`, `PublicRows.ft`). The metadata `exit`, `mode` and `tag` are
`false`, `none` and `none`, as on every row of `rowOf`. It is `Protocol.laneRow` with the public
fields of row `k` in place of the fetched ones; Rust's codec writes the same fields
(`Codec::encode`, `crates/binary-jolt-arith/src/codec.rs::encode`). -/
def storedRow (pub : PublicRows a b) (k : Fin (2 ^ b)) : BytecodeRow where
  exit := false
  mode := none
  tag := none
  variant := ((List.finRange (2 ^ 6)).find? (pub.variant k)).bind fun q => variantAt q.val
  pc := pub.pc k
  imm := pub.imm k
  fallThroughPc := pub.ft k
  pcPlusImm := pub.pcImm k
  rs1 := indicatorName (pub.rs1Ra k)
  rs2 := indicatorName (pub.rs2Ra k)
  rd := indicatorName (pub.rdWa k)

/-- One candidate for each RV64I instruction form and the private halt `jolt.success`.
Each candidate reads its operands from the fields where `rowOf` puts them. Register routing
follows `BytecodeRow::from_source` (`crates/binary-jolt-arith/src/bytecode/row.rs::from_source`).
A load or JALR reads its base from `rs2`, a store its value from `rd`, and an immediate shift
its source from `rs2`. A register shift swaps `rs1` and `rs2`. Immediates
are the low bits of `Imm`, with `lowestAddress` added back for loads and stores and bits 12–31
for `LUI` and `AUIPC`. -/
def candidates (lowestAddress : Word) (row : BytecodeRow) : List Instr :=
  let r₁ : Reg := row.rs1.setWidth 5
  let r₂ : Reg := row.rs2.setWidth 5
  let d : Reg := row.rd.setWidth 5
  let imm := row.imm
  let mem := imm + lowestAddress
  [Instr.lui d (imm.extractLsb' 12 20), .auipc d (imm.extractLsb' 12 20), .jal d (imm.setWidth 21),
    .jalr d r₂ (imm.setWidth 12), .addiw d r₁ (imm.setWidth 12), .fence, .ecall, .ebreak,
    .success] ++
  [BranchOp.beq, .bne, .blt, .bge, .bltu, .bgeu].map
    (fun op => Instr.branch op r₁ r₂ (imm.setWidth 13)) ++
  [LoadOp.lb, .lh, .lw, .ld, .lbu, .lhu, .lwu].map (fun op => Instr.load op d r₂ (mem.setWidth 12)) ++
  [StoreOp.sb, .sh, .sw, .sd].map (fun op => Instr.store op d r₂ (mem.setWidth 12)) ++
  [ImmOp.addi, .slti, .sltiu, .xori, .ori, .andi].map
    (fun op => Instr.opImm op d r₁ (imm.setWidth 12)) ++
  [ShiftImmOp.slli, .srli, .srai].map (fun op => Instr.shiftImm op d r₂ (imm.setWidth 6)) ++
  [ShiftImmWOp.slliw, .srliw, .sraiw].map (fun op => Instr.shiftImmW op d r₂ (imm.setWidth 5)) ++
  [RegOp.add, .sub, .slt, .sltu, .xor, .or, .and].map (fun op => Instr.op op d r₁ r₂) ++
  [RegOp.sll, .srl, .sra].map (fun op => Instr.op op d r₂ r₁) ++
  [RegWOp.addw, .subw].map (fun op => Instr.opW op d r₁ r₂) ++
  [RegWOp.sllw, .srlw, .sraw].map (fun op => Instr.opW op d r₂ r₁)

/-- The instruction that row `row` at PC `pc` stores: the first candidate `i` (`candidates`)
with an even offset (`evenOffset`) and `rowOf lowestAddress pc i = row`, or `none`. Because
`rowOf` is not injective (every destination-zero ALU instruction becomes `NOOP`, for example),
the result is one preimage, not necessarily the instruction that was lowered. The statements
about it in `Run/Statements.lean` (`DecodeRowSound`, `DecodeRowComplete`, `ProgramOfEncodes`)
use the result only through its row `rowOf lowestAddress pc i`. -/
def decodeRow (lowestAddress pc : Word) (row : BytecodeRow) : Option Instr :=
  (candidates lowestAddress row).find? fun i => evenOffset i && decide (rowOf lowestAddress pc i = row)

/-- The public row whose PC is `pc`: $k=(\mathrm{pc}-\mathrm{pc}_{\rm base})/4$ when `pc` is
4-aligned, at or above $\mathrm{pc}_{\rm base}$ and $k<2^b$, and `none` otherwise. This is the
index computation of `PublicRows.finalRow` (Rust `check_final_pc`,
`crates/binary-jolt-verifier/src/statement.rs::check_final_pc`) at an arbitrary PC. -/
def rowIndex (pub : PublicRows a b) (pc : Word) : Option (Fin (2 ^ b)) :=
  if h : pc.toNat % 4 = 0 ∧ pub.pcBase.toNat ≤ pc.toNat ∧
      (pc.toNat - pub.pcBase.toNat) / 4 < 2 ^ b then
    some ⟨(pc.toNat - pub.pcBase.toNat) / 4, h.2.2⟩
  else none

/-- The program that the public rows list: at `pc`, the instruction that the valid row at
`pc` stores (`rowIndex`, `storedRow`, `decodeRow`), and `none` where no valid row sits or the
row decodes to no source instruction. Rust's `verify`
(`crates/binary-jolt-verifier/src/verifier/entry.rs::verify`) takes `VerifierPreprocessing`,
whose program `PublicProgram::lower` (`crates/binary-jolt-verifier/src/program.rs::lower`)
builds from the source instructions before verification; `programOf` inverts that lowering on
the rows. Every PC it lists is 4-aligned and every branch and `JAL`
offset it lists is even, by construction (`ProgramOfAligned`).

Two conditions apply to its use.

* The geometric reading needs `PublicRows.PcRangeFits`. `rowIndex` divides by 4 without
  checking that `pcBase` is 4-aligned: with $\mathrm{pc}_{\rm base}=2$, a query at PC 4 reads
  row 0, whose geometric PC is 2. `ProgramOfEncodes` assumes `PcRangeFits` for this reason.
* For the Sail lift, supply the original source program rather than `programOf`. `decodeRow`
  returns one preimage of the row, and `FENCE` and `LUI x0, 0` lower to the same row, of which
  it returns `LUI x0, 0`. `Represents.code` requires the instruction decoded from the actual
  code bytes, so `SailExtractSound` takes the program as a parameter. -/
def programOf (pub : PublicRows a b) (lowestAddress : Word) : Program := fun pc =>
  (rowIndex pub pc).bind fun k =>
    if pub.valid k then decodeRow lowestAddress (pub.pc k) (storedRow pub k) else none

/-- No candidate is an M instruction. -/
theorem candidates_inM (lowestAddress : Word) (row : BytecodeRow) :
    ∀ i ∈ candidates lowestAddress row, i.inM = false := by
  have h : (candidates lowestAddress row).all (fun i => !i.inM) = true := by
    simp [candidates, Instr.inM]
  intro i hi
  simpa using List.all_eq_true.mp h i hi

/-- `decodeRow` returns no M instruction. -/
theorem decodeRow_inM {lowestAddress pc : Word} {row : BytecodeRow} {i : Instr}
    (h : decodeRow lowestAddress pc row = some i) : i.inM = false :=
  candidates_inM lowestAddress row i (List.mem_of_find?_eq_some h)

/-- `programOf` lists no M instruction: it is a program of a configuration without M. -/
theorem programOf_admits (pub : PublicRows a b) (lowestAddress : Word) :
    (programOf pub lowestAddress).Admits false := by
  intro pc i h hm
  simp only [programOf, Option.bind_eq_some_iff] at h
  obtain ⟨k, -, hk⟩ := h
  split at hk
  · rw [decodeRow_inM hk] at hm
    exact absurd hm Bool.false_ne_true
  · cases hk

end BinaryJoltQed.Run
