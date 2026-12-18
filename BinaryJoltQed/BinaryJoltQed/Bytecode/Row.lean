import BinaryJoltQed.Bytecode.Eval
import BinaryJoltQed.Machine

/-!
# Bytecode rows of RV64IM instructions

`rowOf` applies the source operand routing and the destination-zero variants of
`BytecodeRow::from_source` on decoded instructions, whose branch and jump offsets are even.
The total function also assigns rows to odd offsets in the Lean AST. Unread `PCPlusImm` values use the codec's canonical form.

On an M instruction `rowOf` gives the public fields of Rust's `family_row`: an `ADVICE` row whose
`Imm` is the opcode's code, or a `NOOP` row with `Imm` zero for destination `x0`. `Configured.lower`
checks admission and adds the operation to an active row. The RV64I statements
apply `rowOf` only to instructions with `Instr.inM = false`. `Program.AdmittedBy` is the
configuration form of `Program.Admits`.
-/

namespace BinaryJoltQed.Bytecode

/-- `Variant::is_store` on an RV64I row. A constant-time match on the optional variant. -/
def stores (row : BytecodeRow) : Bool :=
  match row.variant with
  | some .SB | some .SH | some .SW | some .SD => true
  | _ => false

end BinaryJoltQed.Bytecode

namespace BinaryJoltQed.Rv64i

open BinaryJoltQed.Bytecode

/-- The destination-zero variants of `Variant::with_rd_x0`. -/
def withRdX0 : Variant → Variant
  | .JAL => .JAL_X0
  | .JALR => .JALR_X0
  | .LB | .LBU => .LOAD1_X0
  | .LH | .LHU => .LOAD2_X0
  | .LW | .LWU => .LOAD4_X0
  | .LD => .LOAD8_X0
  | .ADD | .SUB | .ADDW | .SUBW | .AND | .OR | .XOR | .SLT | .SLTU
  | .SLL | .SRL | .SRA | .SLLW | .SRLW | .SRAW | .AUIPC | .NOOP | .ADVICE => .NOOP
  | v => v

/-- A routed source row, with the codec's canonical value for unread targets. -/
def sourceRow (pc imm : Word) (v : Variant) (rs1 rs2 rd : Reg) : BytecodeRow :=
  let v := if rd = 0 then withRdX0 v else v
  let readsTarget := match v with
    | .JAL | .JAL_X0 | .AUIPC | .BEQ | .BNE | .BLT | .BGE | .BLTU | .BGEU => true
    | _ => false
  { exit := false, mode := none, tag := none, variant := some v
    pc := pc, imm := imm, fallThroughPc := pc + 4
    pcPlusImm := if readsTarget then pc + imm else pc
    rs1 := rs1.setWidth 8, rs2 := rs2.setWidth 8, rd := rd.setWidth 8 }

/-- The code of an M opcode, its index in Rust's `MOpcode`, which `Mode::code` stores in the
`Imm` of an `ADVICE` row (`crates/binary-jolt-arith/src/bytecode/mode.rs::Mode::code`,
`crates/binary-jolt-arith/src/integer/rv64m.rs::MOpcode`). -/
def MulDivOp.code : MulDivOp → Word
  | .mul => 0 | .mulh => 1 | .mulhsu => 2 | .mulhu => 3
  | .div => 4 | .divu => 5 | .rem => 6 | .remu => 7

/-- The code of a W-form M opcode, continuing `MulDivOp.code` in `MOpcode` order. -/
def MulDivWOp.code : MulDivWOp → Word
  | .mulw => 8 | .divw => 9 | .divuw => 10 | .remw => 11 | .remuw => 12

/-- `BytecodeRow::from_source` with routed operands and destination-zero variants. -/
def rowOf (lowestAddress : Word) (pc : Word) : Instr → BytecodeRow
  | .lui rd imm => sourceRow pc (upper imm) .ADD 0 0 rd
  | .auipc rd imm => sourceRow pc (upper imm) .AUIPC 0 0 rd
  | .jal rd imm => sourceRow pc (sext imm) .JAL 0 0 rd
  | .jalr rd rs1 imm => sourceRow pc (sext imm) .JALR 0 rs1 rd
  | .branch op rs1 rs2 imm => sourceRow pc (sext imm)
      (match op with
       | .beq => .BEQ | .bne => .BNE | .blt => .BLT
       | .bge => .BGE | .bltu => .BLTU | .bgeu => .BGEU) rs1 rs2 0
  | .load op rd rs1 imm => sourceRow pc (sext imm - lowestAddress)
      (match op with
       | .lb => .LB | .lh => .LH | .lw => .LW | .ld => .LD
       | .lbu => .LBU | .lhu => .LHU | .lwu => .LWU) 0 rs1 rd
  | .store op rs2 rs1 imm => sourceRow pc (sext imm - lowestAddress)
      (match op with | .sb => .SB | .sh => .SH | .sw => .SW | .sd => .SD) 0 rs1 rs2
  | .opImm op rd rs1 imm => sourceRow pc (sext imm)
      (match op with
       | .addi => .ADD | .slti => .SLT | .sltiu => .SLTU
       | .xori => .XOR | .ori => .OR | .andi => .AND) rs1 0 rd
  | .shiftImm op rd rs1 shamt => sourceRow pc (shamt.setWidth 64)
      (match op with | .slli => .SLL | .srli => .SRL | .srai => .SRA) 0 rs1 rd
  | .addiw rd rs1 imm => sourceRow pc (sext imm) .ADDW rs1 0 rd
  | .shiftImmW op rd rs1 shamt => sourceRow pc (shamt.setWidth 64)
      (match op with | .slliw => .SLLW | .srliw => .SRLW | .sraiw => .SRAW) 0 rs1 rd
  | .op op rd rs1 rs2 =>
      match op with
      | .sll => sourceRow pc 0 .SLL rs2 rs1 rd
      | .srl => sourceRow pc 0 .SRL rs2 rs1 rd
      | .sra => sourceRow pc 0 .SRA rs2 rs1 rd
      | .add => sourceRow pc 0 .ADD rs1 rs2 rd
      | .sub => sourceRow pc 0 .SUB rs1 rs2 rd
      | .slt => sourceRow pc 0 .SLT rs1 rs2 rd
      | .sltu => sourceRow pc 0 .SLTU rs1 rs2 rd
      | .xor => sourceRow pc 0 .XOR rs1 rs2 rd
      | .or => sourceRow pc 0 .OR rs1 rs2 rd
      | .and => sourceRow pc 0 .AND rs1 rs2 rd
  | .opW op rd rs1 rs2 =>
      match op with
      | .addw => sourceRow pc 0 .ADDW rs1 rs2 rd
      | .subw => sourceRow pc 0 .SUBW rs1 rs2 rd
      | .sllw => sourceRow pc 0 .SLLW rs2 rs1 rd
      | .srlw => sourceRow pc 0 .SRLW rs2 rs1 rd
      | .sraw => sourceRow pc 0 .SRAW rs2 rs1 rd
  | .fence => sourceRow pc 0 .NOOP 0 0 0
  | .ecall => sourceRow pc 0 .ECALL 0 0 0
  | .ebreak => sourceRow pc 0 .EBREAK 0 0 0
  | .success => sourceRow pc 0 .SUCCESS 0 0 0
  | .mulDiv op rd rs1 rs2 => sourceRow pc (if rd = 0 then 0 else op.code) .ADVICE rs1 rs2 rd
  | .mulDivW op rd rs1 rs2 => sourceRow pc (if rd = 0 then 0 else op.code) .ADVICE rs1 rs2 rd

/-- The program is admitted under configuration `cfg`: it lists an M instruction only when
`cfg` has M (`Program.Admits` at `cfg.m`). Rust checks this for every source instruction,
reachable or not and whatever its destination, before it lowers the row
(`crates/binary-jolt-arith/src/bytecode/lower.rs::family_row`). -/
def Program.AdmittedBy (prog : Program) (cfg : Configuration) : Prop :=
  prog.Admits cfg.m

/-- The bytecode row of an instruction in a configuration, or `none` when the configuration
rejects it. An RV64I instruction gets its row `rowOf`. An M instruction (multiplication,
division or remainder) is rejected unless the configuration has M. An admitted M instruction
with destination `x0` gets a `NOOP` row with zero immediate and no mode, so it owes no integer
record (`Configured.IntegerRecord`). Any other admitted M instruction gets an `ADVICE` row: the
prover supplies its result, the immediate is the operation's code, and the mode names the
operation that the integer record checks.

The order of checks follows Rust: admission comes before the destination test, so an M
instruction with destination `x0` is still rejected without M. Rust then checks that each
register index is below 32, which the five-bit Lean `Reg` already guarantees.
`crates/binary-jolt-arith/src/bytecode/lower.rs::Bytecode::source_row` chooses between the RV64I
row and the M row, and `crates/binary-jolt-arith/src/bytecode/lower.rs::Bytecode::family_row`
builds the M row. -/
def Configured.lower (config : Configuration) (lowestAddress programCounter : Word)
    (instr : Instr) : Option BytecodeRow :=
  if instr.inM && !config.m then none
  else
    let row := rowOf lowestAddress programCounter instr
    some (match instr with
      | .mulDiv operation destination .. =>
        { row with mode := if destination = 0 then none else some (.mul (.inl operation)) }
      | .mulDivW operation destination .. =>
        { row with mode := if destination = 0 then none else some (.mul (.inr operation)) }
      | _ => row)

-- keep: (a) MULHU x5, x1, x2 has code 3 and retains its two sources.
example : Configured.lower { Configuration.rv64i with m := true } 0 16 (.mulDiv .mulhu 5 1 2) =
    some { exit := false, mode := some (.mul (.inl .mulhu)), tag := none, variant := some .ADVICE,
           pc := 16, imm := 3, fallThroughPc := 20, pcPlusImm := 16, rs1 := 1, rs2 := 2, rd := 5 } :=
  rfl

-- keep: (a) Discarding a word quotient preserves the sources and removes the integer record.
example : Configured.lower { Configuration.rv64i with m := true } 0 16 (.mulDivW .divw 0 1 2) =
    some { exit := false, mode := none, tag := none, variant := some .NOOP,
           pc := 16, imm := 0, fallThroughPc := 20, pcPlusImm := 16, rs1 := 1, rs2 := 2, rd := 0 } :=
  rfl

-- keep: (e) A discarded result cannot bypass admission when M is disabled.
example : Configured.lower .rv64i 0 16 (.mulDivW .divw 0 1 2) = none := rfl

end BinaryJoltQed.Rv64i
