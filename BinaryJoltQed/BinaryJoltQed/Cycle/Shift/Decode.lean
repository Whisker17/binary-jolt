import BinaryJoltQed.Cycle.Obligations

/-!
# The decoded equations of a shift

The six shift variants `SLL`, `SRL`, `SRA`, `SLLW`, `SRLW` and `SRAW` have no rails. Their
destination residual compares `RdWriteValue` with the positional shift form at `Pos`, and their
control residual forces `Pos` to equal the low six bits of `Rs1Value ⊕ Imm` (the low five bits for
the word shifts). This file proves what those forms compute (`shiftForm_eval`) and states the
decoded relation of a shift row in architectural terms (`decoded_shift_iff`). It also records how
`rowOf` routes the operands of the twelve shift instructions (`shiftRoute`).
-/

namespace BinaryJoltQed.Rv64i

open BinaryJoltQed.Bytecode

variable {K : Nat}

/-! ## Bits of a decode term -/

/-- Bit `j` of the mask `allOnes >>> (64 - len)` is set exactly when `j` is below both `len`
and 64. -/
private theorem mask_bit (len j : Nat) :
    (BitVec.allOnes 64 >>> (64 - len)).getLsbD j = decide (j < 64 ∧ j < len) := by
  rw [BitVec.getLsbD_ushiftRight, BitVec.getLsbD_allOnes]
  by_cases h1 : j < 64 <;> by_cases h2 : j < len <;> simp [h1, h2] <;> omega

/-- Bit `i` of a term's value: a copy places bit `src + (i - dst)` of its source at bit `i`
of the window `[dst, dst + len)`, and a fill repeats bit `src` over that window. -/
theorem term_eval_bit (s : Sources) (t : Term) (i : Nat) (hi : i < 64) :
    (t.eval s).getLsbD i =
      (decide (t.dst ≤ i) && decide (i - t.dst < t.len) &&
        (if t.fill then (s t.source).getLsbD t.src
         else (s t.source).getLsbD (t.src + (i - t.dst)))) := by
  unfold Term.eval
  cases hf : t.fill
  · simp only [Bool.false_eq_true, ↓reduceIte, BitVec.getLsbD_shiftLeft, BitVec.getLsbD_and,
      BitVec.getLsbD_ushiftRight, BitVec.getLsbD_allOnes]
    cases (s t.source).getLsbD (t.src + (i - t.dst)) <;>
    by_cases h1 : t.dst ≤ i <;> by_cases h2 : i - t.dst < t.len <;> simp [h1, h2, hi] <;> omega
  · simp only [↓reduceIte, BitVec.getLsbD_ushiftRight, Nat.add_zero]
    cases hb : (s t.source).getLsbD t.src
    · simp
    · simp only [↓reduceIte, BitVec.getLsbD_shiftLeft, mask_bit]
      by_cases h1 : t.dst ≤ i <;> by_cases h2 : i - t.dst < t.len <;>
        simp [h1, h2, hi, show i - t.dst < 64 by omega, show i < t.dst ↔ ¬ t.dst ≤ i by omega]

/-! ## The positional shift forms -/

/-- `shift_form(kind, pos)` of `crates/binary-jolt-arith/src/decode.rs::shift_form` at positions
`p < 64`. Rust rejects positions at or above 64, and `shiftFormTable_eq` checks the
correspondence only below 64; the value at larger `p` has no Rust counterpart. A copy term
moves bits of `Rs2Value`, the shifted operand, and a fill term repeats its sign bit. At
positions 32 through 63 the word shifts give zero (`SLLW`, `SRLW`) or repeat bit 31 (`SRAW`),
as Rust's word forms do. -/
def shiftForm : ShiftKind → Nat → Form
  | .SLL, p => [⟨.Rs2Value, 0, p, 64 - p, false⟩]
  | .SRL, p => [⟨.Rs2Value, p, 0, 64 - p, false⟩]
  | .SRA, p =>
      if p = 0 then [⟨.Rs2Value, 0, 0, 64, false⟩]
      else [⟨.Rs2Value, p, 0, 64 - p, false⟩, ⟨.Rs2Value, 63, 64 - p, p, true⟩]
  | .SLLW, p =>
      if p < 32 then [⟨.Rs2Value, 0, p, 32 - p, false⟩, ⟨.Rs2Value, 31 - p, 32, 32, true⟩]
      else []
  | .SRLW, p =>
      if p = 0 then [⟨.Rs2Value, 0, 0, 32, false⟩, ⟨.Rs2Value, 31, 32, 32, true⟩]
      else if p < 32 then [⟨.Rs2Value, p, 0, 32 - p, false⟩] else []
  | .SRAW, p =>
      if p < 32 then [⟨.Rs2Value, p, 0, 32 - p, false⟩, ⟨.Rs2Value, 31, 32 - p, 32 + p, true⟩]
      else [⟨.Rs2Value, 31, 0, 64, true⟩]

/-- The generated table `shiftFormTable` lists `shiftForm` at the positions 0 to 63. -/
theorem shiftFormTable_eq (k : ShiftKind) :
    shiftFormTable k = List.ofFn fun p : Fin 64 => shiftForm k p.val := by
  cases k <;> decide

end BinaryJoltQed.Rv64i

/-! ## Shift kinds in architectural terms -/

namespace BinaryJoltQed.Bytecode.ShiftKind

open BinaryJoltQed.Rv64i

/-- The number of shift-amount bits: six for the 64-bit shifts, five for the word shifts. -/
def width : ShiftKind → Nat
  | .SLL | .SRL | .SRA => 6
  | .SLLW | .SRLW | .SRAW => 5

/-- The shift amount that a word encodes: its low `k.width` bits. -/
def amount (k : ShiftKind) (x : Word) : Nat :=
  x.toNat % 2 ^ k.width

/-- The architectural shift of `x` by `p`, as `RegOp.eval` and `RegWOp.eval` define it. The
word shifts act on the low 32 bits and sign-extend the 32-bit result. -/
def eval : ShiftKind → Word → Nat → Word
  | .SLL, x, p => x <<< p
  | .SRL, x, p => x >>> p
  | .SRA, x, p => x.sshiftRight p
  | .SLLW, x, p => ((x.setWidth 32) <<< p).signExtend 64
  | .SRLW, x, p => ((x.setWidth 32) >>> p).signExtend 64
  | .SRAW, x, p => ((x.setWidth 32).sshiftRight p).signExtend 64

/-- An encoded shift amount is below `2 ^ k.width`. -/
theorem amount_lt (k : ShiftKind) (x : Word) : k.amount x < 2 ^ k.width :=
  Nat.mod_lt _ (Nat.two_pow_pos _)

/-- An encoded shift amount is below 64. -/
theorem amount_lt_64 (k : ShiftKind) (x : Word) : k.amount x < 64 := by
  have h := k.amount_lt x
  cases k <;> simp only [ShiftKind.width] at h <;> omega

/-- The variant that executes a shift kind. -/
def variant : ShiftKind → Variant
  | .SLL => .SLL
  | .SRL => .SRL
  | .SRA => .SRA
  | .SLLW => .SLLW
  | .SRLW => .SRLW
  | .SRAW => .SRAW

end BinaryJoltQed.Bytecode.ShiftKind

namespace BinaryJoltQed.Rv64i

open BinaryJoltQed.Bytecode

variable {K : Nat}

attribute [local simp] BitVec.msb_eq_getLsbD_last BitVec.getLsbD_setWidth
  BitVec.getLsbD_shiftLeft BitVec.getLsbD_ushiftRight BitVec.getLsbD_sshiftRight
  BitVec.getElem_sshiftRight BitVec.getElem_setWidth BitVec.getElem_shiftLeft
  BitVec.getElem_ushiftRight BitVec.getElem_signExtend

/-- The `SLL` form at a position below 64 is the left shift of `Rs2Value`. -/
private theorem eval_sll (s : Sources) (p : Nat) (hp : p < 64) :
    Form.eval s (shiftForm .SLL p) = s .Rs2Value <<< p := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [Form.eval, shiftForm, List.foldl, BitVec.getLsbD_xor, term_eval_bit _ _ _ hi,
    BitVec.getLsbD_zero, Bool.false_xor, Bool.false_eq_true, ↓reduceIte]
  by_cases h : p ≤ i
  · simp [h, hi, eq_true (show i - p < 64 - p by omega), show ¬ i < p by omega,
      BitVec.getLsbD_eq_getElem (show i - p < 64 by omega)]
  · simp [h, show i < p by omega]

/-- The `SRL` form at a position below 64 is the logical right shift of `Rs2Value`. -/
private theorem eval_srl (s : Sources) (p : Nat) (hp : p < 64) :
    Form.eval s (shiftForm .SRL p) = s .Rs2Value >>> p := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [Form.eval, shiftForm, List.foldl, BitVec.getLsbD_xor, term_eval_bit _ _ _ hi,
    BitVec.getLsbD_zero, Bool.false_xor, Bool.false_eq_true, ↓reduceIte]
  by_cases h : i < 64 - p
  · simp [h]
  · simp [h, BitVec.getLsbD_of_ge (s .Rs2Value) (p + i) (by omega)]

/-- The `SRA` form at a position below 64 is the arithmetic right shift of `Rs2Value`. -/
private theorem eval_sra (s : Sources) (p : Nat) (hp : p < 64) :
    Form.eval s (shiftForm .SRA p) = (s .Rs2Value).sshiftRight p := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  by_cases h0 : p = 0
  · subst h0; simp [Form.eval, shiftForm, Term.eval, hi]
  simp only [Form.eval, shiftForm, h0, ↓reduceIte, List.foldl, BitVec.getLsbD_xor,
    term_eval_bit _ _ _ hi, BitVec.getLsbD_zero, Bool.false_xor, Bool.false_eq_true]
  by_cases h : i < 64 - p
  · simp [h, hi, show ¬ 64 - p ≤ i by omega, show p + i < 64 by omega]
  · simp [h, hi, show 64 - p ≤ i by omega, show i - (64 - p) < p by omega,
      show ¬ p + i < 64 by omega, BitVec.getLsbD_of_ge (s .Rs2Value) (p + i) (by omega)]

/-- The `SLLW` form at a position below 32 is `SLLW` of `Rs2Value`. -/
private theorem eval_sllw (s : Sources) (p : Nat) (hp : p < 32) :
    Form.eval s (shiftForm .SLLW p) = (((s .Rs2Value).setWidth 32) <<< p).signExtend 64 := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [Form.eval, shiftForm, hp, ↓reduceIte, List.foldl, BitVec.getLsbD_xor,
    term_eval_bit _ _ _ hi, BitVec.getLsbD_zero, Bool.false_xor, BitVec.getLsbD_signExtend,
    Bool.false_eq_true]
  by_cases h : i < p
  · simp [h, hi, show ¬ p ≤ i by omega, show i < 32 by omega, show ¬ 32 ≤ i by omega]
  by_cases h' : i < 32
  · simp [h', hi, show p ≤ i by omega, show ¬ 32 ≤ i by omega,
      eq_true (show i - p < 32 - p by omega)]
  · simp [h', hi, show 32 ≤ i by omega, show ¬ i - p < 32 - p by omega,
      show i - 32 < 32 by omega, show ¬ 31 < p by omega]

/-- The `SRLW` form at a position below 32 is `SRLW` of `Rs2Value`. -/
private theorem eval_srlw (s : Sources) (p : Nat) (hp : p < 32) :
    Form.eval s (shiftForm .SRLW p) = (((s .Rs2Value).setWidth 32) >>> p).signExtend 64 := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  by_cases h0 : p = 0
  · subst h0
    simp only [Form.eval, shiftForm, ↓reduceIte, List.foldl, BitVec.getLsbD_xor,
      term_eval_bit _ _ _ hi, BitVec.getLsbD_zero, Bool.false_xor, BitVec.getLsbD_signExtend,
      Bool.false_eq_true]
    by_cases h' : i < 32
    · simp [h', hi, show ¬ 32 ≤ i by omega]
    · simp [h', hi, show 32 ≤ i by omega, show i - 32 < 32 by omega]
  simp only [Form.eval, shiftForm, hp, h0, ↓reduceIte, List.foldl, BitVec.getLsbD_xor,
    term_eval_bit _ _ _ hi, BitVec.getLsbD_zero, Bool.false_xor, BitVec.getLsbD_signExtend,
    Bool.false_eq_true]
  by_cases h : i < 32 - p
  · simp [h, hi, show i < 32 by omega, show p + i < 32 by omega]
  by_cases h' : i < 32
  · simp [h, h', hi, show ¬ p + i < 32 by omega]
  · simp [h, h', hi, show ¬ p + 31 < 32 by omega]

/-- The `SRAW` form at a position below 32 is `SRAW` of `Rs2Value`. -/
private theorem eval_sraw (s : Sources) (p : Nat) (hp : p < 32) :
    Form.eval s (shiftForm .SRAW p) =
      (((s .Rs2Value).setWidth 32).sshiftRight p).signExtend 64 := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [Form.eval, shiftForm, hp, ↓reduceIte, List.foldl, BitVec.getLsbD_xor,
    term_eval_bit _ _ _ hi, BitVec.getLsbD_zero, Bool.false_xor, BitVec.getLsbD_signExtend,
    Bool.false_eq_true]
  by_cases h : i < 32 - p
  · simp [h, hi, show i < 32 by omega, show p + i < 32 by omega, show ¬ 32 - p ≤ i by omega]
  by_cases h' : i < 32
  · simp [h, h', hi, show ¬ p + i < 32 by omega, show 32 - p ≤ i by omega,
      show i - (32 - p) < 32 + p by omega]
  · simp [h, h', hi, show 32 - p ≤ i by omega, show i - (32 - p) < 32 + p by omega]
    intro h''
    obtain rfl : p = 0 := by omega
    simp [BitVec.getLsbD_eq_getElem]

/-- At an amount the control residual admits, the shift form computes the architectural
shift of `Rs2Value`. -/
theorem shiftForm_eval (s : Sources) (k : ShiftKind) (p : Nat) (hp : p < 2 ^ k.width) :
    Form.eval s (shiftForm k p) = k.eval (s .Rs2Value) p := by
  cases k <;> simp only [ShiftKind.width] at hp
  · exact eval_sll s p hp
  · exact eval_srl s p hp
  · exact eval_sra s p hp
  · exact eval_sllw s p hp
  · exact eval_srlw s p hp
  · exact eval_sraw s p hp

/-! ## The shift lines -/

/-- `SHIFT_RS2` and `SHIFT_RS2_W` of `crates/binary-jolt-arith/src/decode.rs::SHIFT_RS2`: the
control form that vanishes when `Pos` equals the low six (or five) bits of `Rs1Value ⊕ Imm`. -/
def shiftControl (k : ShiftKind) : Form :=
  [⟨.Pos, 0, 5, 6, false⟩, ⟨.Rs1Value, 0, 5, k.width, false⟩, ⟨.Imm, 0, 5, k.width, false⟩]

/-- `shift(kind)` of `crates/binary-jolt-arith/src/decode.rs::shift`: no rails, no expected
destination term, the fall-through successor, the shift control and the positional shift
over the amount `Rs1Value ⊕ Imm`. -/
def shiftLine (k : ShiftKind) : Line :=
  { rails := .none
    rdExpected := []
    nextPcExpected := [⟨.FallThroughPC, 0, 0, 64, false⟩]
    control := shiftControl k
    shift := some ⟨k, [⟨.Rs1Value, 0, 0, 64, false⟩, ⟨.Imm, 0, 0, 64, false⟩]⟩
    access := none
    branch := none }

/-- Under the default configuration each shift variant has the line `shiftLine`. -/
theorem lineFor_shift (k : ShiftKind) :
    k.variant.lineFor Configuration.rv64i = shiftLine k := by
  cases k <;> rfl

/-- The `NOOP` line under the default configuration: the fall-through successor only. -/
theorem lineFor_noop :
    Variant.NOOP.lineFor Configuration.rv64i =
      { rails := .none, rdExpected := [], nextPcExpected := [⟨.FallThroughPC, 0, 0, 64, false⟩]
        control := [], shift := none, access := none, branch := none } := rfl

/-- The default configuration has neither misaligned accesses, nor odd-PC rows, nor hidden
registers. -/
private theorem rv64i_flags : Configuration.rv64i.zicclsm = false ∧ Configuration.rv64i.ap = false ∧
    Configuration.rv64i.hid = false :=
  ⟨rfl, rfl, rfl⟩

/-- The empty form is zero. -/
private theorem form_nil (s : Sources) : Form.eval s [] = 0#64 := rfl

/-- A one-term copy of a whole source word is that word. -/
private theorem copy_word (s : Sources) (src : Source) :
    Form.eval s [⟨src, 0, 0, 64, false⟩] = s src := by
  simp [Form.eval, Term.eval]

/-- The shift control vanishes exactly when the low six bits of `Pos` are the encoded amount
of `Rs1Value ⊕ Imm`. -/
theorem shiftControl_zero_iff (s : Sources) (k : ShiftKind) :
    (Form.eval s (shiftControl k)).setWidth 11 = 0 ↔
      (s .Pos).toNat % 64 = k.amount (s .Rs1Value ^^^ s .Imm) := by
  have hw : k.width ≤ 6 := by cases k <;> decide
  have bit (j : Nat) (hj : j < 6) :
      (Form.eval s (shiftControl k)).getLsbD (j + 5) =
        ((s .Pos).getLsbD j ^^ (decide (j < k.width) && (s .Rs1Value ^^^ s .Imm).getLsbD j)) := by
    simp only [Form.eval, shiftControl, List.foldl, BitVec.getLsbD_xor, BitVec.getLsbD_zero,
      Bool.false_xor, term_eval_bit _ _ _ (show j + 5 < 64 by omega), Bool.false_eq_true,
      ↓reduceIte, show 5 ≤ j + 5 by omega, decide_true, Bool.true_and,
      show j + 5 - 5 = j by omega, Nat.zero_add, show j < 6 from hj]
    cases decide (j < k.width) <;> simp
  have low (i : Nat) (hi : i < 5) : (Form.eval s (shiftControl k)).getLsbD i = false := by
    simp [Form.eval, shiftControl, term_eval_bit _ _ _ (show i < 64 by omega),
      show ¬ 5 ≤ i by omega]
  rw [ShiftKind.amount, show (s .Pos).toNat % 64 = (s .Pos).toNat % 2 ^ 6 from rfl]
  constructor
  · intro h
    apply Nat.eq_of_testBit_eq
    intro j
    simp only [Nat.testBit_mod_two_pow, BitVec.testBit_toNat]
    by_cases hj : j < 6
    · have hb := congrArg (fun x : BitVec 11 => x.getLsbD (j + 5)) h
      simp only [BitVec.getLsbD_setWidth, show j + 5 < 11 by omega, decide_true,
        Bool.true_and, bit j hj] at hb
      simp only [hj, decide_true, Bool.true_and]
      cases hp : (s .Pos).getLsbD j <;> cases hq : decide (j < k.width) <;>
        cases hr : (s .Rs1Value ^^^ s .Imm).getLsbD j <;> simp_all
    · simp [hj, show ¬ j < k.width by omega]
  · intro h
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    simp only [BitVec.getLsbD_setWidth, hi, decide_true, Bool.true_and]
    by_cases h5 : i < 5
    · simpa using low i h5
    · obtain ⟨j, rfl⟩ : ∃ j, i = j + 5 := ⟨i - 5, by omega⟩
      rw [bit j (by omega)]
      have hb := congrArg (fun n => n.testBit j) h
      simp only [Nat.testBit_mod_two_pow, BitVec.testBit_toNat, show j < 6 by omega,
        decide_true, Bool.true_and] at hb
      rw [hb]
      cases decide (j < k.width) <;> simp

/-- `Pos` is the zero extension of the position byte. -/
private theorem pos_toNat (row : BytecodeRow) (base : BaseWords) (parts : SourceParts)
    (lowestAddress : Word) : (Sources.fromParts row base parts lowestAddress .Pos).toNat =
      parts.pos.toNat := by
  simp only [Sources.fromParts, BitVec.zeroExtend_eq_setWidth, BitVec.toNat_setWidth]
  exact Nat.mod_eq_of_lt (by have := parts.pos.isLt; omega)

/-- The decoded relation of a shift row: the position is the encoded amount of
`Rs1Value ⊕ Imm`, the destination receives the shift of `Rs2Value` by that position, and the
successor is the fall-through PC. -/
theorem decoded_shift_iff (lowestAddress : Word) (row : BytecodeRow) (base : BaseWords)
    (parts : SourceParts) (k : ShiftKind) (hv : row.variant = some k.variant)
    (hp : parts.pos.toNat < 64) :
    DecodedRelation lowestAddress row base parts ↔
      parts.pos.toNat = k.amount (base.rs1Value ^^^ row.imm) ∧
      base.rdWriteValue = k.eval base.rs2Value parts.pos.toNat ∧
      base.nextPc = row.fallThroughPc := by
  have hst : stores row = false := by
    unfold stores; rw [hv]; cases k <;> rfl
  have hpos := pos_toNat row base parts lowestAddress
  have hsh :
    shiftOutput Configuration.rv64i k.variant (Sources.fromParts row base parts lowestAddress) =
      Form.eval (Sources.fromParts row base parts lowestAddress) (shiftForm k parts.pos.toNat) := by
    simp only [shiftOutput, lineFor_shift, shiftLine, Option.map_some, Option.getD_some,
      shiftFormTable_eq, hpos, List.getD_eq_getElem?_getD, List.getElem?_ofFn, hp,
      dite_true]
  simp only [DecodedRelation, Configured.DecodedRelation, hv, BytecodeRow.outputs, lineFor_shift, shiftLine, RailRelation,
    hst, Bool.false_and, Bool.false_eq_true, ↓reduceIte, loadOutput, storeInc, branchOutput,
    straddleOutput, exitOutput, rv64i_flags, Option.bind_none, Option.map_none,
    Option.getD_none, Option.isSome_none, hsh, true_and, form_nil, copy_word,
    BitVec.zero_xor, BitVec.xor_zero]
  rw [shiftControl_zero_iff, hpos, Nat.mod_eq_of_lt hp]
  simp only [Sources.fromParts]
  constructor
  · rintro ⟨hrd, hn, hc⟩
    exact ⟨hc, hrd.trans (shiftForm_eval (Sources.fromParts row base parts lowestAddress) k _
      (hc ▸ k.amount_lt _)), hn⟩
  · rintro ⟨hc, hrd, hn⟩
    exact ⟨hrd.trans (shiftForm_eval (Sources.fromParts row base parts lowestAddress) k _
      (hc ▸ k.amount_lt _)).symm, hn, hc⟩

/-- The decoded relation of a `NOOP` row: the destination word is zero and the successor is
the fall-through PC. -/
theorem decoded_noop_iff (lowestAddress : Word) (row : BytecodeRow) (base : BaseWords)
    (parts : SourceParts) (hv : row.variant = some .NOOP) :
    DecodedRelation lowestAddress row base parts ↔
      base.rdWriteValue = 0 ∧ base.nextPc = row.fallThroughPc := by
  have hst : stores row = false := by unfold stores; rw [hv]
  simp only [DecodedRelation, Configured.DecodedRelation, hv, BytecodeRow.outputs, lineFor_noop, RailRelation, hst,
    Bool.false_and, Bool.false_eq_true, ↓reduceIte, shiftOutput, loadOutput, storeInc,
    branchOutput, straddleOutput, exitOutput, rv64i_flags, Option.bind_none, Option.map_none,
    Option.getD_none, Option.isSome_none, true_and, form_nil, copy_word,
    BitVec.xor_zero, BitVec.setWidth_zero]
  simp [Sources.fromParts]

/-! ## Operand routing of the shift instructions -/

/-- How `rowOf` routes a shift instruction: its kind, the register the row reads as `rs1`
(the amount register, `x0` for an immediate shift), the register it reads as `rs2` (the
shifted operand), the destination, and the row immediate (the shift amount of an immediate
shift, zero for a register shift). This is the `Shape::Shift` and `Shape::Register` routing
of `BytecodeRow::from_source` (`crates/binary-jolt-arith/src/bytecode/row.rs::from_source`) for the
twelve shifts. -/
def shiftRoute : Instr → Option (ShiftKind × Reg × Reg × Reg × Word)
  | .shiftImm .slli rd rs1 shamt => some (.SLL, 0, rs1, rd, shamt.setWidth 64)
  | .shiftImm .srli rd rs1 shamt => some (.SRL, 0, rs1, rd, shamt.setWidth 64)
  | .shiftImm .srai rd rs1 shamt => some (.SRA, 0, rs1, rd, shamt.setWidth 64)
  | .shiftImmW .slliw rd rs1 shamt => some (.SLLW, 0, rs1, rd, shamt.setWidth 64)
  | .shiftImmW .srliw rd rs1 shamt => some (.SRLW, 0, rs1, rd, shamt.setWidth 64)
  | .shiftImmW .sraiw rd rs1 shamt => some (.SRAW, 0, rs1, rd, shamt.setWidth 64)
  | .op .sll rd rs1 rs2 => some (.SLL, rs2, rs1, rd, 0)
  | .op .srl rd rs1 rs2 => some (.SRL, rs2, rs1, rd, 0)
  | .op .sra rd rs1 rs2 => some (.SRA, rs2, rs1, rd, 0)
  | .opW .sllw rd rs1 rs2 => some (.SLLW, rs2, rs1, rd, 0)
  | .opW .srlw rd rs1 rs2 => some (.SRLW, rs2, rs1, rd, 0)
  | .opW .sraw rd rs1 rs2 => some (.SRAW, rs2, rs1, rd, 0)
  | _ => none

/-- Every shift instruction has a route. -/
theorem shiftRoute_of_inS2 (i : Instr) (hi : i.inS2 = true) :
    ∃ k a b rd imm, shiftRoute i = some (k, a, b, rd, imm) := by
  cases i with
  | shiftImm op => cases op <;> exact ⟨_, _, _, _, _, rfl⟩
  | shiftImmW op => cases op <;> exact ⟨_, _, _, _, _, rfl⟩
  | op op => cases op <;> first | exact ⟨_, _, _, _, _, rfl⟩ | simp [Instr.inS2] at hi
  | opW op => cases op <;> first | exact ⟨_, _, _, _, _, rfl⟩ | simp [Instr.inS2] at hi
  | _ => simp [Instr.inS2] at hi

/-- The row of a routed shift is the source row of its route. -/
theorem rowOf_shiftRoute {i : Instr} {k : ShiftKind} {a b rd : Reg} {imm : Word}
    (h : shiftRoute i = some (k, a, b, rd, imm)) (lowestAddress pc : Word) :
    rowOf lowestAddress pc i = sourceRow pc imm k.variant a b rd := by
  cases i with
  | shiftImm op => cases op <;> simp only [shiftRoute, Option.some.injEq, Prod.mk.injEq] at h <;>
      obtain ⟨rfl, rfl, rfl, rfl, rfl⟩ := h <;> rfl
  | shiftImmW op => cases op <;> simp only [shiftRoute, Option.some.injEq, Prod.mk.injEq] at h <;>
      obtain ⟨rfl, rfl, rfl, rfl, rfl⟩ := h <;> rfl
  | op op => cases op <;> simp only [shiftRoute, Option.some.injEq, Prod.mk.injEq,
      reduceCtorEq] at h <;> obtain ⟨rfl, rfl, rfl, rfl, rfl⟩ := h <;> rfl
  | opW op => cases op <;> simp only [shiftRoute, Option.some.injEq, Prod.mk.injEq,
      reduceCtorEq] at h <;> obtain ⟨rfl, rfl, rfl, rfl, rfl⟩ := h <;> rfl
  | _ => simp [shiftRoute] at h

/-- A routed shift writes the shift of its `rs2` register by the encoded amount of its `rs1`
register XOR its immediate, and falls through. -/
theorem exec_shiftRoute {i : Instr} {k : ShiftKind} {a b rd : Reg} {imm : Word}
    (h : shiftRoute i = some (k, a, b, rd, imm)) (w : Window K) (σ : State K) :
    exec w i σ = some (σ.next rd (k.eval (σ.read b) (k.amount (σ.read a ^^^ imm)))) := by
  have h6 (x : Word) : (x.setWidth 6).toNat = x.toNat % 2 ^ 6 := BitVec.toNat_setWidth ..
  have h5 (x : Word) : (x.setWidth 5).toNat = x.toNat % 2 ^ 5 := BitVec.toNat_setWidth ..
  have s6 (x : BitVec 6) : x.toNat % 64 = x.toNat := Nat.mod_eq_of_lt x.isLt
  have s5 (x : BitVec 5) : x.toNat % 32 = x.toNat := Nat.mod_eq_of_lt x.isLt
  cases i with
  | shiftImm op => cases op <;> simp only [shiftRoute, Option.some.injEq, Prod.mk.injEq] at h <;>
      obtain ⟨rfl, rfl, rfl, rfl, rfl⟩ := h <;>
      simp [exec, ShiftImmOp.eval, ShiftKind.eval, ShiftKind.amount, ShiftKind.width, s6]
  | shiftImmW op => cases op <;> simp only [shiftRoute, Option.some.injEq, Prod.mk.injEq] at h <;>
      obtain ⟨rfl, rfl, rfl, rfl, rfl⟩ := h <;>
      simp [exec, ShiftImmWOp.eval, ShiftKind.eval, ShiftKind.amount, ShiftKind.width, s5]
  | op op => cases op <;> simp only [shiftRoute, Option.some.injEq, Prod.mk.injEq,
      reduceCtorEq] at h <;> obtain ⟨rfl, rfl, rfl, rfl, rfl⟩ := h <;>
      simp [exec, RegOp.eval, ShiftKind.eval, ShiftKind.amount, ShiftKind.width, h6]
  | opW op => cases op <;> simp only [shiftRoute, Option.some.injEq, Prod.mk.injEq,
      reduceCtorEq] at h <;> obtain ⟨rfl, rfl, rfl, rfl, rfl⟩ := h <;>
      simp [exec, RegWOp.eval, ShiftKind.eval, ShiftKind.amount, ShiftKind.width, h5]
  | _ => simp [shiftRoute] at h

/-- A shift row with a nonzero destination selects the shift variant. -/
theorem sourceRow_shift_variant (pc imm : Word) (k : ShiftKind) (a b rd : Reg) (hd : rd ≠ 0) :
    (sourceRow pc imm k.variant a b rd).variant = some k.variant := by
  simp only [sourceRow, hd, ↓reduceIte]

/-- A shift row whose destination is `x0` selects `NOOP`. -/
theorem sourceRow_shift_zero (pc imm : Word) (k : ShiftKind) (a b : Reg) :
    (sourceRow pc imm k.variant a b 0).variant = some .NOOP := by
  cases k <;> rfl

/-- Shift rows do not store. -/
theorem stores_shift (pc imm : Word) (k : ShiftKind) (a b rd : Reg) :
    stores (sourceRow pc imm k.variant a b rd) = false := by
  rw [stores_sourceRow]; cases k <;> rfl

/-- The register fields of a source row name its registers. -/
@[simp] theorem sourceRow_reg (r : Reg) : (r.setWidth 8).setWidth 5 = r := by
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.toNat_setWidth]
  have := r.isLt
  omega

/-- The `rs1` field of a source row names its `rs1` register. -/
@[simp] theorem sourceRow_rs1 (pc imm : Word) (v : Variant) (a b rd : Reg) :
    (sourceRow pc imm v a b rd).rs1.setWidth 5 = a := sourceRow_reg a

/-- The `rs2` field of a source row names its `rs2` register. -/
@[simp] theorem sourceRow_rs2 (pc imm : Word) (v : Variant) (a b rd : Reg) :
    (sourceRow pc imm v a b rd).rs2.setWidth 5 = b := sourceRow_reg b

/-- The `rd` field of a source row names its destination. -/
@[simp] theorem sourceRow_rd (pc imm : Word) (v : Variant) (a b rd : Reg) :
    (sourceRow pc imm v a b rd).rd.setWidth 5 = rd := sourceRow_reg rd

/-- The immediate of a source row is the routed immediate. -/
@[simp] theorem sourceRow_imm (pc imm : Word) (v : Variant) (a b rd : Reg) :
    (sourceRow pc imm v a b rd).imm = imm := rfl

/-- The fall-through PC of a source row is its PC plus four. -/
@[simp] theorem sourceRow_fallThroughPc (pc imm : Word) (v : Variant) (a b rd : Reg) :
    (sourceRow pc imm v a b rd).fallThroughPc = pc + 4 := rfl

/-- A row that does not store writes only the destination and the PC. -/
theorem post_of_not_stores (σ : State K) (row : BytecodeRow) (base : BaseWords)
    (parts : SourceParts) (h : parts.ramIndex.toNat < K) (hs : stores row = false) :
    post σ row base parts h =
      { σ.write (row.rd.setWidth 5) base.rdWriteValue with pc := base.nextPc } := by
  simp only [post, hs, Bool.false_eq_true, ↓reduceIte, write_set_pc]

end BinaryJoltQed.Rv64i
