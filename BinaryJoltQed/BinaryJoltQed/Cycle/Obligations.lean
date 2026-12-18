import BinaryJoltQed.Lane.Words
import Mathlib.Logic.Function.Basic

/-!
# The cycle obligations

One constraint cycle reads registers and RAM and updates them. `Obligations` lists what the
rest of the proof system authenticates about those reads against one machine state `σ`, and
`post` is the state those authenticated updates produce. `Cycle/Sound.lean` and
`Cycle/Complete.lean` relate one cycle to one RV64I step under these obligations.
-/

namespace BinaryJoltQed.Rv64i

open BinaryJoltQed.Bytecode

variable {K : Nat}

/-! Word identities the decoded equations need in simp normal form. -/

/-- Masking a word with 64 ones preserves it. -/
@[simp] theorem and_allOnes64 (x : BitVec 64) : x &&& 0xFFFFFFFFFFFFFFFF#64 = x :=
  BitVec.and_allOnes

/-- XOR with the same word twice cancels both copies. -/
@[simp] theorem xor_cancel_left (x y : BitVec 64) : x ^^^ (x ^^^ y) = y := by
  rw [← BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor]

/-- The outer copies of a word cancel across the middle XOR operand. -/
@[simp] theorem xor_cancel_right (x y : BitVec 64) : x ^^^ (y ^^^ x) = y := by
  rw [BitVec.xor_comm y x, xor_cancel_left]

/-- The state obligations of one cycle against the machine state `σ`: the read words equal the
register and RAM values of `σ`, the destination write is the old value XOR the increment unless
the row stores, the RAM index is below `K`, the successor PC names a program row, and the
shift position is below 64. The position bound comes from the mirror test on the position
chunks (`OneHotMirror.mirror_iff`). These are the state obligations that the lane relation leaves
to the surrounding protocol (`docs/book/src/protocol/piop.md`). -/
structure Obligations (prog : Program) (w : Window K) (σ : State K)
    (row : BytecodeRow) (base : BaseWords) (parts : SourceParts) : Prop where
  rs1 : base.rs1Value = σ.read (row.rs1.setWidth 5)
  rs2 : base.rs2Value = σ.read (row.rs2.setWidth 5)
  rdPre : base.rdPreValue = σ.read (row.rd.setWidth 5)
  rdWrite : base.rdWriteValue = base.rdPreValue ^^^ (if stores row then 0 else parts.inc)
  ramIndex : parts.ramIndex.toNat < K
  ramRead : base.ramReadValue = σ.ram ⟨parts.ramIndex.toNat, ramIndex⟩
  succ : (prog base.nextPc).isSome
  /-- The position they encode is below 64. The mirror test (`OneHotMirror.mirror_iff`) shows
  that the position digits are one-hot, which gives this bound. -/
  pos : parts.pos.toNat < 64

/-- The integer record of a cycle: on a row whose mode names an M operation (multiplication,
division or remainder), the destination value equals that operation applied to the two source
values, as `MulDivOp.eval` and `MulDivWOp.eval` define it. This includes RISC-V's results for
division by zero and signed overflow, and the sign extension of the 32-bit word operations. On
every other row it holds trivially.

`Configured.lower` gives a row this mode only for an M instruction whose destination is not
`x0`. The prover supplies the result of such a row as advice, and the lane relation does not
constrain it, so the cycle theorems take this record as a premise. An M instruction with
destination `x0` lowers to a `NOOP` row, which owes nothing because the machine discards the
result. The proof system's integer-arithmetic argument (BitZ, `docs/book/src/protocol/bitz.md`)
must establish this equality; this package assumes it. -/
def Configured.IntegerRecord (row : BytecodeRow) (base : BaseWords) : Prop :=
  match row.mode with
  | some (.mul (.inl operation)) =>
    base.rdWriteValue = operation.eval base.rs1Value base.rs2Value
  | some (.mul (.inr operation)) =>
    base.rdWriteValue = operation.eval base.rs1Value base.rs2Value
  | _ => True

/-- The register and RAM updates authenticated by the obligations. -/
def post (σ : State K) (row : BytecodeRow) (base : BaseWords) (parts : SourceParts)
    (h : parts.ramIndex.toNat < K) : State K :=
  let σ₁ := ({ σ with pc := base.nextPc } : State K).write (row.rd.setWidth 5) base.rdWriteValue
  if stores row then
    { σ₁ with ram := Function.update σ₁.ram ⟨parts.ramIndex.toNat, h⟩
                      (base.ramReadValue ^^^ parts.inc) }
  else σ₁

/-- Updating PC commutes with a register write. -/
theorem write_set_pc (σ : State K) (pc : Word) (r : Reg) (v : Word) :
    ({ σ with pc := pc } : State K).write r v = { σ.write r v with pc := pc } := by
  unfold State.write
  split <;> rfl

/-- Destination-zero variants preserve the store selector. -/
theorem stores_sourceRow (pc imm : Word) (v : Variant) (rs1 rs2 rd : Reg) :
    stores (sourceRow pc imm v rs1 rs2 rd) =
      match v with
      | .SB | .SH | .SW | .SD => true
      | _ => false := by
  by_cases hd : rd = 0#5 <;> cases v <;> simp [sourceRow, stores, withRdX0, hd]

/-- Rows of instructions in `Instr.inS1` do not select a store. -/
theorem stores_s1 (lowestAddress pc : Word) (i : Instr) (hi : i.inS1 = true) :
    stores (rowOf lowestAddress pc i) = false := by
  cases i with
  | branch op => cases op <;> rfl
  | op op => cases op <;> simp [rowOf, stores_sourceRow]
  | opW op => cases op <;> simp [rowOf, stores_sourceRow]
  | load => simp [Instr.inS1] at hi
  | store => simp [Instr.inS1] at hi
  | shiftImm => simp [Instr.inS1] at hi
  | shiftImmW => simp [Instr.inS1] at hi
  | opImm op => cases op <;> simp [rowOf, stores_sourceRow]
  | _ => simp [rowOf, stores_sourceRow]

/-- For an instruction in `Instr.inS1`, the post-state writes only the selected destination and
PC. -/
theorem post_s1 (lowestAddress : Word) (σ : State K) (i : Instr) (hi : i.inS1 = true)
    (base : BaseWords) (parts : SourceParts) (h : parts.ramIndex.toNat < K) :
    post σ (rowOf lowestAddress σ.pc i) base parts h =
      { σ.write ((rowOf lowestAddress σ.pc i).rd.setWidth 5) base.rdWriteValue with pc := base.nextPc } := by
  simp only [post, stores_s1 lowestAddress σ.pc i hi, Bool.false_eq_true, ↓reduceIte, write_set_pc]

/-- The literal register index for x0 reads zero. -/
@[simp] theorem read_zero_literal (σ : State K) : σ.read 0#5 = 0#64 := read_zero σ

/-- The literal register index for x0 ignores writes. -/
@[simp] theorem write_zero_literal (σ : State K) (v : Word) : σ.write 0#5 v = σ :=
  write_zero σ v

/-- A masked low bit is the corresponding architectural Boolean word. -/
theorem low_bit_word (x : Word) : x &&& 1#64 = ofBool (x.getLsbD 0) := by
  apply BitVec.eq_of_getLsbD_eq
  intro j hj
  simp only [BitVec.getLsbD_and, BitVec.getLsbD_one]
  by_cases hz : j = 0
  · subst j; cases hb : x.getLsbD 0 <;> simp only [hb, ofBool, ↓reduceIte,
      BitVec.getLsbD_zero, BitVec.getLsbD_one, Nat.reduceLT, Bool.false_eq_true, decide_true, Bool.and_true, Bool.false_and]
  · cases hb : x.getLsbD 0 <;> simp only [hb, ofBool, ↓reduceIte,
      BitVec.getLsbD_zero, BitVec.getLsbD_one, hz, Bool.false_eq_true, decide_false, Bool.and_false]

/-- Flipping the sign bit turns unsigned comparison into signed comparison. -/
theorem signed_ult (a b : Word) :
    (Compare.signedKey a).ult (Compare.signedKey b) = a.slt b := by
  rw [← Compare.zopz0zI_s_eq_ult_signedKey]
  rfl

end BinaryJoltQed.Rv64i
