import BinaryJoltQed.Cycle.Obligations

/-!
# Decoded equations of loads and stores

Every load and store line of the `rv64i` configuration has the same rail, successor and
alignment control. `load_decoded` and `store_decoded` reduce the decoded equations of an access
row to address, destination, RAM-word and alignment equations. `access_locate` turns the decoded
address and alignment into `Window.locate`. `Cycle/Access/Sound.lean` and
`Cycle/Access/Complete.lean` use these in both directions.
-/

namespace BinaryJoltQed.Rv64i

open BinaryJoltQed.Bytecode

variable {K : Nat}

/-- The alignment control form of an access of `width` bytes: the low `log2 width` bits of
`Pos`, placed at control bits 2 and up (`ALIGN_2`, `ALIGN_4`, `ALIGN_8` at
`crates/binary-jolt-arith/src/decode.rs::ALIGN_2`). A byte access has no alignment control. -/
private def alignControl : Nat → Form
  | 2 => [⟨.Pos, 0, 2, 1, false⟩]
  | 4 => [⟨.Pos, 0, 2, 2, false⟩]
  | 8 => [⟨.Pos, 0, 2, 3, false⟩]
  | _ => []

/-- The shape every load and store line takes under the `rv64i` configuration: the adder rail
`Rs2Value + Imm = RamAddress`, the given destination form, fall-through successor, the
alignment control of the width, and the access of that width and kind. -/
private def accessLine (width : Nat) (kind : Option AccessKind) (rd : Form) : Line :=
  { rails := .adder [⟨.Rs2Value, 0, 0, 64, false⟩] [⟨.Imm, 0, 0, 64, false⟩]
      [⟨.RamAddress, 0, 0, 64, false⟩]
    rdExpected := rd
    nextPcExpected := [⟨.FallThroughPC, 0, 0, 64, false⟩]
    control := alignControl width
    shift := none
    access := some ⟨width, kind⟩
    branch := none }

/-- The decode variant `rowOf` assigns to a load with a nonzero destination. -/
private def loadVariant : LoadOp → Variant
  | .lb => .LB | .lh => .LH | .lw => .LW | .ld => .LD
  | .lbu => .LBU | .lhu => .LHU | .lwu => .LWU

/-- The access kind of a load variant. -/
private def loadKind : LoadOp → AccessKind
  | .lb => .LB | .lh => .LH | .lw => .LW | .ld => .LD
  | .lbu => .LBU | .lhu => .LHU | .lwu => .LWU

/-- The decode variant `rowOf` assigns to a store. -/
private def storeVariant : StoreOp → Variant
  | .sb => .SB | .sh => .SH | .sw => .SW | .sd => .SD

/-- The access kind of a store variant. -/
private def storeKind : StoreOp → AccessKind
  | .sb => .SB | .sh => .SH | .sw => .SW | .sd => .SD

/-- Every load line with a nonzero destination has the access shape with an empty
destination form; the load output supplies the destination. -/
private theorem loadVariant_line (op : LoadOp) :
    (loadVariant op).lineFor Configuration.rv64i = accessLine op.width (some (loadKind op)) [] := by
  cases op <;> rfl

/-- A load to x0 keeps its width and alignment but has no output kind. -/
private theorem loadVariant_x0_line (op : LoadOp) :
    (withRdX0 (loadVariant op)).lineFor Configuration.rv64i = accessLine op.width none [] := by
  cases op <;> rfl

/-- Every store line has the access shape and copies `RdPreValue` (the store data) to the
destination, which `rowOf` sets to `rs2`. -/
private theorem storeVariant_line (op : StoreOp) :
    (storeVariant op).lineFor Configuration.rv64i =
      accessLine op.width (some (storeKind op)) [⟨.RdPreValue, 0, 0, 64, false⟩] := by
  cases op <;> rfl

/-- The destination-zero rule leaves store variants unchanged. -/
private theorem withRdX0_store (op : StoreOp) : withRdX0 (storeVariant op) = storeVariant op := by
  cases op <;> rfl

/-- `rowOf` routes a load's base register to `rs2` and stores `sext imm - lowestAddress`. -/
private theorem rowOf_load (lowestAddress pc : Word) (op : LoadOp) (rd rs1 : Reg)
    (imm : BitVec 12) :
    rowOf lowestAddress pc (.load op rd rs1 imm) = sourceRow pc (sext imm - lowestAddress) (loadVariant op) 0 rs1 rd := by
  cases op <;> rfl

/-- `rowOf` routes a store's base register to `rs2`, its data register to `rd`, and stores
`sext imm - lowestAddress`. -/
private theorem rowOf_store (lowestAddress pc : Word) (op : StoreOp) (rs2 rs1 : Reg)
    (imm : BitVec 12) :
    rowOf lowestAddress pc (.store op rs2 rs1 imm) = sourceRow pc (sext imm - lowestAddress) (storeVariant op) 0 rs1 rs2 := by
  cases op <;> rfl

/-- A two-term signed load form copies `w` bits from bit `b` and fills the rest with bit
`b + w - 1`: it sign-extends the subword (`load_form` at
`crates/binary-jolt-arith/src/decode.rs::load_form`). -/
private theorem signed_form (s : Sources) (b w : Nat) (hw : 0 < w) (hb : b + w ≤ 64) :
    Form.eval s [⟨.RamReadValue, b, 0, w, false⟩, ⟨.RamReadValue, b + w - 1, w, 64 - w, true⟩] =
      ((s .RamReadValue >>> b).setWidth w).signExtend 64 := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [Form.eval, List.foldl, Term.eval, BitVec.zero_xor, Bool.false_eq_true, ↓reduceIte,
    BitVec.shiftLeft_zero]
  simp only [BitVec.getLsbD_xor, BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight,
    BitVec.getLsbD_allOnes, BitVec.getLsbD_signExtend, BitVec.getLsbD_setWidth,
    BitVec.msb_eq_getLsbD_last]
  by_cases hiw : i < w
  · split <;> simp [hi, hiw] <;> omega
  · have h1 : decide (64 - w + i < 64) = false := by simp; omega
    have h2 : b + (w - 1) = b + w - 1 := by omega
    have h3 : decide (64 - (64 - w) + (i - w) < 64) = true := by simp; omega
    have h4 : decide (w - 1 < w) = true := by simp; omega
    split <;> simp only [BitVec.getLsbD_shiftLeft, BitVec.getLsbD_ushiftRight,
      BitVec.getLsbD_allOnes, BitVec.getLsbD_zero, h1, h2, h3, h4, hiw, hi, decide_true,
      decide_false, Bool.and_false, Bool.false_xor, Bool.not_false, Bool.true_and, Bool.and_true]
      <;> simp_all

/-- XOR with a store form replaces `w` bits at bit `b` of the RAM word with the low `w` bits
of `RdPreValue` (`store_form` at `crates/binary-jolt-arith/src/decode.rs::store_form`). -/
private theorem store_form (s : Sources) (b w : Nat) (hb : b + w ≤ 64) :
    s .RamReadValue ^^^ Form.eval s [⟨.RamReadValue, b, b, w, false⟩, ⟨.RdPreValue, 0, b, w, false⟩] =
      (s .RamReadValue &&& ~~~((BitVec.allOnes 64 >>> (64 - w)) <<< b)) |||
        ((s .RdPreValue &&& (BitVec.allOnes 64 >>> (64 - w))) <<< b) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [Form.eval, List.foldl, Term.eval, BitVec.zero_xor, Bool.false_eq_true, ↓reduceIte,
    BitVec.ushiftRight_zero]
  simp only [BitVec.getLsbD_xor, BitVec.getLsbD_and, BitVec.getLsbD_or, BitVec.getLsbD_not,
    BitVec.getLsbD_shiftLeft, BitVec.getLsbD_ushiftRight, BitVec.getLsbD_allOnes, hi, decide_true,
    Bool.true_and]
  by_cases h1 : i < b
  · simp [h1]
  · by_cases h2 : i - b < w
    · have e : b + (i - b) = i := by omega
      have h3 : decide (64 - w + (i - b) < 64) = true := by simp; omega
      simp only [h1, e, h3, decide_false, Bool.not_false, Bool.true_and, Bool.and_true]
      cases (s .RamReadValue).getLsbD i <;> simp
    · have h3 : decide (64 - w + (i - b) < 64) = false := by simp; omega
      simp [h1, h3]
/-- A one-term load form copies `w` bits from bit `b`: it zero-extends the subword. -/
private theorem unsigned_form (s : Sources) (b w : Nat) (hb : b + w ≤ 64) :
    Form.eval s [⟨.RamReadValue, b, 0, w, false⟩] =
      ((s .RamReadValue >>> b).setWidth w).setWidth 64 := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [Form.eval, List.foldl, Term.eval, BitVec.zero_xor, Bool.false_eq_true, ↓reduceIte,
    BitVec.shiftLeft_zero]
  simp only [BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight,
    BitVec.getLsbD_allOnes, BitVec.getLsbD_setWidth]
  by_cases hiw : i < w <;> simp [hi, hiw] <;> omega

/-- At an aligned byte offset, the load output of a load variant is `LoadOp.extend` of the RAM
word shifted so the access starts at bit 0, as in `exec`. -/
private theorem loadOutput_eq (op : LoadOp) (s : Sources) (h : (s .Pos).toNat % 8 % op.width = 0) :
    loadOutput Configuration.rv64i (loadVariant op) s =
      op.extend (s .RamReadValue >>> (8 * ((s .Pos).toNat % 8))) := by
  unfold loadOutput
  have hp : (s .Pos).toNat % 8 < 8 := Nat.mod_lt _ (by decide)
  generalize (s .Pos).toNat % 8 = p at h hp ⊢
  cases op <;> simp only [LoadOp.width] at h
  case lb =>
    obtain rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl : p = 0 ∨ p = 1 ∨ p = 2 ∨ p = 3 ∨ p = 4 ∨ p = 5 ∨ p = 6 ∨ p = 7 := by omega
    all_goals exact signed_form s _ 8 (by decide) (by decide)
  case lh =>
    obtain rfl | rfl | rfl | rfl : p = 0 ∨ p = 2 ∨ p = 4 ∨ p = 6 := by omega
    all_goals exact signed_form s _ 16 (by decide) (by decide)
  case lw =>
    obtain rfl | rfl : p = 0 ∨ p = 4 := by omega
    all_goals exact signed_form s _ 32 (by decide) (by decide)
  case ld =>
    obtain rfl : p = 0 := by omega
    exact (unsigned_form s 0 64 (by decide)).trans (by simp [LoadOp.extend])
  case lbu =>
    obtain rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl : p = 0 ∨ p = 1 ∨ p = 2 ∨ p = 3 ∨ p = 4 ∨ p = 5 ∨ p = 6 ∨ p = 7 := by omega
    all_goals exact unsigned_form s _ 8 (by decide)
  case lhu =>
    obtain rfl | rfl | rfl | rfl : p = 0 ∨ p = 2 ∨ p = 4 ∨ p = 6 := by omega
    all_goals exact unsigned_form s _ 16 (by decide)
  case lwu =>
    obtain rfl | rfl : p = 0 ∨ p = 4 := by omega
    all_goals exact unsigned_form s _ 32 (by decide)

/-- At an aligned byte offset, XOR with the store increment of a store variant performs
`storeBytes` of the store data into the RAM word, as in `exec`. -/
private theorem storeInc_eq (op : StoreOp) (s : Sources) (h : (s .Pos).toNat % 8 % op.width = 0) :
    s .RamReadValue ^^^ storeInc Configuration.rv64i (storeVariant op) s =
      storeBytes (s .RamReadValue) (s .RdPreValue) op.width ((s .Pos).toNat % 8) := by
  unfold storeInc
  have hp : (s .Pos).toNat % 8 < 8 := Nat.mod_lt _ (by decide)
  generalize (s .Pos).toNat % 8 = p at h hp ⊢
  cases op <;> simp only [StoreOp.width] at h
  case sb =>
    obtain rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl : p = 0 ∨ p = 1 ∨ p = 2 ∨ p = 3 ∨ p = 4 ∨ p = 5 ∨ p = 6 ∨ p = 7 := by omega
    all_goals exact store_form s _ 8 (by decide)
  case sh =>
    obtain rfl | rfl | rfl | rfl : p = 0 ∨ p = 2 ∨ p = 4 ∨ p = 6 := by omega
    all_goals exact store_form s _ 16 (by decide)
  case sw =>
    obtain rfl | rfl : p = 0 ∨ p = 4 := by omega
    all_goals exact store_form s _ 32 (by decide)
  case sd =>
    obtain rfl : p = 0 := by omega
    exact store_form s 0 64 (by decide)

/-- Loads have no store increment. -/
private theorem storeInc_load (op : LoadOp) (s : Sources) :
    storeInc Configuration.rv64i (loadVariant op) s = 0 := by
  unfold storeInc
  have hp : (s .Pos).toNat % 8 < 8 := Nat.mod_lt _ (by decide)
  generalize (s .Pos).toNat % 8 = p at hp ⊢
  rw [loadVariant_line]
  obtain rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl : p = 0 ∨ p = 1 ∨ p = 2 ∨ p = 3 ∨ p = 4 ∨ p = 5 ∨ p = 6 ∨ p = 7 := by omega
  all_goals cases op <;> rfl

/-- Loads to x0 have no store increment. -/
private theorem storeInc_load_x0 (op : LoadOp) (s : Sources) :
    storeInc Configuration.rv64i (withRdX0 (loadVariant op)) s = 0 := by
  simp [storeInc, loadVariant_x0_line, accessLine]

/-- Loads to x0 have no load output. -/
private theorem loadOutput_load_x0 (op : LoadOp) (s : Sources) :
    loadOutput Configuration.rv64i (withRdX0 (loadVariant op)) s = 0 := by
  simp [loadOutput, loadVariant_x0_line, accessLine]

/-- The alignment control of a supported width vanishes exactly when the byte offset
`Pos mod 8` is a multiple of the width. -/
private theorem alignControl_zero (w : Nat) (hw : w = 1 ∨ w = 2 ∨ w = 4 ∨ w = 8) (s : Sources) :
    (Form.eval s (alignControl w)).setWidth 11 = 0 ↔ (s .Pos).toNat % 8 % w = 0 := by
  rcases hw with rfl | rfl | rfl | rfl
  · simp [alignControl, Form.eval, Nat.mod_one]
  all_goals
    have h1 : ∀ x : Nat, x &&& 1 = x % 2 := fun x => Nat.and_two_pow_sub_one_eq_mod x 1
    have h3 : ∀ x : Nat, x &&& 3 = x % 4 := fun x => Nat.and_two_pow_sub_one_eq_mod x 2
    have h7 : ∀ x : Nat, x &&& 7 = x % 8 := fun x => Nat.and_two_pow_sub_one_eq_mod x 3
    simp only [alignControl, Form.eval, List.foldl, Term.eval, BitVec.zero_xor, Bool.false_eq_true, ↓reduceIte, BitVec.ushiftRight_zero]
    rw [← BitVec.toNat_inj]
    simp [BitVec.toNat_shiftLeft, BitVec.toNat_setWidth, BitVec.toNat_and, Nat.shiftLeft_eq, h1, h3, h7]
    omega

/-- For a RAM index below `2^61` the decoded address offset, the `RamAddress` source
`(ramIndex << 3) ^ (Pos & 7)` of `Sources.fromParts` (`ram_address` at
`crates/binary-jolt-arith/src/recipe.rs::ram_address`), is `8 * ramIndex + Pos mod 8`. It is the
address relative to the lowest RAM address. -/
theorem ramAddress_toNat (row : BytecodeRow) (base : BaseWords) (parts : SourceParts)
    (lowestAddress : Word) (h : parts.ramIndex.toNat < 2 ^ 61) :
    (Sources.fromParts row base parts lowestAddress .RamAddress).toNat =
      8 * parts.ramIndex.toNat + parts.pos.toNat % 8 := by
  have hx : Sources.fromParts row base parts lowestAddress .RamAddress =
      (parts.ramIndex <<< 3) ||| ((parts.pos.zeroExtend 64) &&& 7#64) := by
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    simp only [Sources.fromParts, BitVec.getLsbD_xor, BitVec.getLsbD_or, BitVec.getLsbD_shiftLeft,
      BitVec.getLsbD_and]
    by_cases h3 : i < 3
    · have : (7#64).getLsbD i = true := by interval_cases i <;> rfl
      simp [h3]
    · have : (7#64).getLsbD i = false := by
        simp only [BitVec.getLsbD, BitVec.toNat_ofNat]
        apply Nat.testBit_lt_two_pow
        calc 7 % 2 ^ 64 < 2 ^ 3 := by decide
          _ ≤ 2 ^ i := Nat.pow_le_pow_right (by decide) (by omega)
      simp [h3, this]
  have h7 : ∀ x : Nat, x &&& 7 = x % 8 := fun x => Nat.and_two_pow_sub_one_eq_mod x 3
  rw [hx, BitVec.toNat_or, BitVec.toNat_and, BitVec.toNat_shiftLeft]
  simp only [BitVec.toNat_setWidth, BitVec.toNat_ofNat, Nat.reducePow, Nat.reduceMod, h7]
  have hp : parts.pos.toNat < 256 := parts.pos.isLt
  rw [Nat.mod_eq_of_lt (a := parts.pos.toNat) (by omega)]
  rw [Nat.mod_eq_of_lt (a := parts.ramIndex.toNat <<< 3) (by rw [Nat.shiftLeft_eq]; omega)]
  rw [← Nat.shiftLeft_add_eq_or_of_lt (by omega), Nat.shiftLeft_eq]
  omega

/-- A single full-word copy evaluates to its source. -/
private theorem form_word (s : Sources) (src : Source) : Form.eval s [⟨src, 0, 0, 64, false⟩] = s src := by
  simp [Form.eval, Term.eval]

/-- The empty form evaluates to zero. -/
private theorem form_nil (s : Sources) : Form.eval s [] = 0 := rfl

/-- The `rv64i` configuration has no misaligned-access extension. -/
private theorem rv64i_zicclsm : Configuration.rv64i.zicclsm = false := rfl
/-- The `rv64i` configuration has no expansion rows. -/
private theorem rv64i_ap : Configuration.rv64i.ap = false := rfl
/-- The `rv64i` configuration has no hidden registers. -/
private theorem rv64i_hid : Configuration.rv64i.hid = false := rfl

/-- The decoded equations of a load row hold exactly when the decoded address offset is the base
register plus `sext imm - lowestAddress`, the destination write is the extended loaded subword (zero
for x0), the successor is the fall-through PC, and the byte offset is aligned to the width. -/
theorem load_decoded (lowestAddress pc : Word) (op : LoadOp) (rd rs1 : Reg) (imm : BitVec 12)
    (base : BaseWords) (parts : SourceParts) :
    DecodedRelation lowestAddress (rowOf lowestAddress pc (.load op rd rs1 imm)) base parts ↔
      Sources.fromParts
        (rowOf lowestAddress pc (.load op rd rs1 imm)) base parts lowestAddress .RamAddress =
          base.rs2Value + (sext imm - lowestAddress) ∧
      base.rdWriteValue =
        (if rd = 0 then 0 else op.extend (base.ramReadValue >>> (8 * (parts.pos.toNat % 8)))) ∧
      base.nextPc = pc + 4 ∧ parts.pos.toNat % 8 % op.width = 0 := by
  have hw : op.width = 1 ∨ op.width = 2 ∨ op.width = 4 ∨ op.width = 8 := by
    cases op <;> simp [LoadOp.width]
  rw [rowOf_load]
  generalize hrow : sourceRow pc (sext imm - lowestAddress) (loadVariant op) 0 rs1 rd = row
  have hpos : (Sources.fromParts row base parts lowestAddress .Pos).toNat % 8 =
    parts.pos.toNat % 8 := by
    simp [Sources.fromParts]
  have hctrl := alignControl_zero op.width hw (Sources.fromParts row base parts lowestAddress)
  rw [hpos] at hctrl
  have hstores : stores row = false := by
    subst hrow; rw [stores_sourceRow]; cases op <;> rfl
  have hft : row.fallThroughPc = pc + 4 := by subst hrow; rfl
  have himm : row.imm = sext imm - lowestAddress := by subst hrow; rfl
  have hrs2 : row.rs2 = rs1.setWidth 8 := by subst hrow; rfl
  by_cases hd : rd = 0
  · have hv : row.variant = some (withRdX0 (loadVariant op)) := by subst hrow; simp [sourceRow, hd]
    simp only [DecodedRelation, Configured.DecodedRelation, hv, BytecodeRow.outputs, loadOutput_load_x0, storeInc_load_x0,
      shiftOutput, branchOutput, straddleOutput, exitOutput, rv64i_zicclsm, rv64i_ap, rv64i_hid,
      loadVariant_x0_line, accessLine, RailRelation, form_word, form_nil, hstores, hd]
    rw [hctrl]
    simp [Adder.rows_iff, Sources.fromParts, hft, himm]
  · have hv : row.variant = some (loadVariant op) := by
      subst hrow; simp only [sourceRow]; rw [ite_eq_right hd]
    by_cases hal : parts.pos.toNat % 8 % op.width = 0
    · have hl := loadOutput_eq op (Sources.fromParts row base parts lowestAddress) (by rw [hpos]; exact hal)
      rw [hpos] at hl
      simp only [DecodedRelation, Configured.DecodedRelation, hv, BytecodeRow.outputs, hl, storeInc_load,
        shiftOutput, branchOutput, straddleOutput, exitOutput, rv64i_zicclsm, rv64i_ap, rv64i_hid,
        loadVariant_line, accessLine, RailRelation, form_word, form_nil, hstores, hd]
      rw [hctrl]
      simp [Adder.rows_iff, Sources.fromParts, hft, himm, hal]
    · simp only [DecodedRelation, Configured.DecodedRelation, hv, BytecodeRow.outputs, loadVariant_line, accessLine]
      rw [hctrl]
      simp [hal]

/-- Stores have no load output. -/
private theorem loadOutput_store (op : StoreOp) (s : Sources) :
    loadOutput Configuration.rv64i (storeVariant op) s = 0 := by
  unfold loadOutput
  have hp : (s .Pos).toNat % 8 < 8 := Nat.mod_lt _ (by decide)
  generalize (s .Pos).toNat % 8 = p at hp ⊢
  rw [storeVariant_line]
  obtain rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl : p = 0 ∨ p = 1 ∨ p = 2 ∨ p = 3 ∨ p = 4 ∨ p = 5 ∨ p = 6 ∨ p = 7 := by omega
  all_goals cases op <;> rfl

/-- XOR with a fixed word is injective. -/
private theorem xor_left_iff (a x y : Word) : a ^^^ x = a ^^^ y ↔ x = y := by
  constructor
  · intro h
    have h' := congrArg (a ^^^ ·) h
    simpa only [xor_cancel_left] using h'
  · intro h; rw [h]

/-- The decoded equations of a store row hold exactly when the decoded address offset is the
base register plus `sext imm - lowestAddress`, the destination (the data register) keeps its value,
XOR with the increment performs `storeBytes` of the data into the RAM word, the successor is
the fall-through PC, and the byte offset is aligned to the width. -/
theorem store_decoded (lowestAddress pc : Word) (op : StoreOp) (rs2 rs1 : Reg) (imm : BitVec 12)
    (base : BaseWords) (parts : SourceParts) :
    DecodedRelation lowestAddress (rowOf lowestAddress pc (.store op rs2 rs1 imm)) base parts ↔
      Sources.fromParts
        (rowOf lowestAddress pc (.store op rs2 rs1 imm)) base parts lowestAddress .RamAddress =
          base.rs2Value + (sext imm - lowestAddress) ∧
      base.rdWriteValue = base.rdPreValue ∧
      base.ramReadValue ^^^ parts.inc =
        storeBytes base.ramReadValue base.rdPreValue op.width (parts.pos.toNat % 8) ∧
      base.nextPc = pc + 4 ∧ parts.pos.toNat % 8 % op.width = 0 := by
  have hw : op.width = 1 ∨ op.width = 2 ∨ op.width = 4 ∨ op.width = 8 := by
    cases op <;> simp [StoreOp.width]
  rw [rowOf_store]
  generalize hrow : sourceRow pc (sext imm - lowestAddress) (storeVariant op) 0 rs1 rs2 = row
  have hpos : (Sources.fromParts row base parts lowestAddress .Pos).toNat % 8 =
    parts.pos.toNat % 8 := by
    simp [Sources.fromParts]
  have hctrl := alignControl_zero op.width hw (Sources.fromParts row base parts lowestAddress)
  rw [hpos] at hctrl
  have hstores : stores row = true := by
    subst hrow; rw [stores_sourceRow]; cases op <;> rfl
  have hft : row.fallThroughPc = pc + 4 := by subst hrow; rfl
  have himm : row.imm = sext imm - lowestAddress := by subst hrow; rfl
  have hv : row.variant = some (storeVariant op) := by
    subst hrow; simp only [sourceRow, withRdX0_store, ite_self]
  by_cases hal : parts.pos.toNat % 8 % op.width = 0
  · have hl := storeInc_eq op (Sources.fromParts row base parts lowestAddress)
      (by rw [hpos]; exact hal)
    rw [hpos] at hl
    simp only [Sources.fromParts] at hl
    rw [← hl, xor_left_iff]
    simp only [DecodedRelation, Configured.DecodedRelation, hv, BytecodeRow.outputs, hstores,
      shiftOutput, branchOutput, straddleOutput, exitOutput, rv64i_zicclsm, rv64i_ap, rv64i_hid,
      storeVariant_line, accessLine, RailRelation, form_word, loadOutput_store]
    rw [hctrl]
    simp [Adder.rows_iff, Sources.fromParts, hft, himm, hal]
  · simp only [DecodedRelation, Configured.DecodedRelation, hv, BytecodeRow.outputs, storeVariant_line, accessLine]
    rw [hctrl]
    simp [hal]

/-- The decoded address offset and alignment of an access locate its word and byte offset:
the RAM index is the doubleword and `Pos mod 8` is the byte offset. -/
theorem access_locate (w : Window K) (a : Word) (width : Nat)
    (hw : width = 1 ∨ width = 2 ∨ width = 4 ∨ width = 8) (row : BytecodeRow) (base : BaseWords)
    (parts : SourceParts) (hidx : parts.ramIndex.toNat < K)
    (haddr : Sources.fromParts row base parts w.lowestAddress .RamAddress = a - w.lowestAddress)
    (hal : parts.pos.toNat % 8 % width = 0) :
    w.locate a width = some (⟨parts.ramIndex.toNat, hidx⟩, parts.pos.toNat % 8) := by
  have hfit := w.fits
  have hlow := w.aligned
  have hoff := ramAddress_toNat row base parts w.lowestAddress (by omega)
  rw [haddr, BitVec.toNat_sub] at hoff
  have ha := a.isLt
  have hl := w.lowestAddress.isLt
  apply (locate_spec w a width _ _ hw).mpr
  have hOffsetLtEight : parts.pos.toNat % 8 < 8 := Nat.mod_lt _ (by decide)
  have hContained := aligned_access_contained hOffsetLtEight hw hal
  simp only [Nat.reducePow] at *
  refine ⟨by omega, hOffsetLtEight, by omega, Or.inr ?_⟩
  rcases hw with rfl | rfl | rfl | rfl <;> omega

/-- The base register plus `sext imm - lowestAddress` is the effective address minus
`lowestAddress`. -/
theorem add_sub_lowestAddress (x y z : Word) : x + (y - z) = x + y - z := by
  rw [BitVec.sub_eq_add_neg, BitVec.sub_eq_add_neg, BitVec.add_assoc]

end BinaryJoltQed.Rv64i
