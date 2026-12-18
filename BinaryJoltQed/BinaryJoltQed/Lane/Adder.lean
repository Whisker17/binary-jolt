import LeanRV64D.Prelude

/-!
# The adder rail

On an adder variant, the one-lane relation (`docs/book/src/protocol/piop.md`)
carries `LaneA = CarryLeft` with bit 63 masked, `LaneB = CarryRight` and `LaneC = CarryStep`, and
its rail condition `LaneA · LaneB = LaneC` on all 64 rows proves `sum = left + right` mod `2^64` for
the rail triple the variant selects: `rows_iff` states `Rows left right sum ↔ sum = left + right`,
and `sub_result`, `addw_result`, `subw_result`, `addw_complete` and `subw_complete` are its
corollaries for `SUB`, `ADDW` and `SUBW`. The carry vector `c = left ⊕ right ⊕ sum` is never
committed: the three lane words (`rail_lanes`, `crates/binary-jolt-arith/src/words.rs::rail_lanes`)
are linear in the triple, and the rail forces `c` to be the carry chain of the sum. That the lanes
are those linear forms of the bank words is the router relation, owed by the PIOP layer and assumed
here by stating `Rows` on the forms.

The `W` variants place the low halves of their operands in bits 32–63 (`RS1_W`, `RS2_W`,
`COMBINED_W`, `RD_W`, `crates/binary-jolt-arith/src/decode.rs::COMBINED_W`,
`crates/binary-jolt-arith/src/decode.rs::RS1_W`, `crates/binary-jolt-arith/src/decode.rs::RS2_W`,
`crates/binary-jolt-arith/src/decode.rs::RD_W`), so the dropped carry out of bit 63 makes the rows
prove addition mod `2^32`, and the rd residual `RD_SEXT` (`decode.rs::RD_SEXT`, the residual of
`ADDW` and `SUBW` at `decode.rs::decode`) forces the sign extension.
-/

namespace BinaryJoltQed.Adder

open LeanRV64D.Functions

/-- The carry-in vector of `left + right = sum`; bit `i` is the carry into bit `i`. -/
def carry (left right sum : BitVec 64) : BitVec 64 := left ^^^ right ^^^ sum

/-- `CarryLeft = left + c`, which `crates/binary-jolt-arith/src/words.rs` computes as
`right + sum` through `recipe::STEPS`
(`crates/binary-jolt-arith/src/recipe.rs::STEPS`). -/
def carryLeft (left right sum : BitVec 64) : BitVec 64 := left ^^^ carry left right sum

/-- `CarryRight = right + c`, which `crates/binary-jolt-arith/src/words.rs` computes as
`left + sum` through `recipe::STEPS`
(`crates/binary-jolt-arith/src/recipe.rs::STEPS`). -/
def carryRight (left right sum : BitVec 64) : BitVec 64 := right ^^^ carry left right sum

/-- `CarryStep[i] = c_i + c_{i+1}` below bit 63, and `CarryStep[63] = c_0`. -/
def carryStep (left right sum : BitVec 64) : BitVec 64 :=
  let c := carry left right sum
  ((c ^^^ (c >>> 1)) &&& (BitVec.allOnes 64 >>> 1)) ||| ((c &&& 1#64) <<< 63)

/-- The adder rail: row `i < 63` is `CarryLeft[i] · CarryRight[i] = CarryStep[i]`, and row
63, whose left word is masked to zero, is `0 = CarryStep[63]`. -/
def Rows (left right sum : BitVec 64) : Prop :=
  carryLeft left right sum &&& carryRight left right sum &&& (BitVec.allOnes 64 >>> 1) =
    carryStep left right sum

private theorem carry_step_bool : ∀ a b c d : Bool,
    ((a ^^ c) && (b ^^ c)) = (c ^^ d) ↔ d = Bool.atLeastTwo a b c := by decide

private theorem carry_xor_bool : ∀ a b c d : Bool,
    ((a ^^ b) ^^ c) = d ↔ c = (a ^^ (b ^^ d)) := by decide

private theorem carry_xor_add_bool : ∀ a b c : Bool,
    ((a ^^ b) ^^ (a ^^ (b ^^ c))) = c := by decide

private theorem rows_bits (left right sum : BitVec 64) :
    Rows left right sum ↔
      (carry left right sum).getLsbD 0 = false ∧
      ∀ i < 63,
        ((left.getLsbD i ^^ (carry left right sum).getLsbD i) &&
          (right.getLsbD i ^^ (carry left right sum).getLsbD i)) =
          ((carry left right sum).getLsbD i ^^ (carry left right sum).getLsbD (i + 1)) := by
  rw [Rows, BitVec.eq_of_getLsbD_eq_iff]
  simp only [carryLeft, carryRight, carryStep, BitVec.getLsbD_and, BitVec.getLsbD_xor,
    BitVec.getLsbD_or, BitVec.getLsbD_ushiftRight, BitVec.getLsbD_shiftLeft,
    BitVec.getLsbD_allOnes, BitVec.getLsbD_one]

  constructor
  · intro h
    constructor
    · have h63 := h 63 (by decide)
      simpa using h63.symm
    · intro i hi
      have hi64 : i < 64 := by omega
      simpa [hi64, hi, show 1 + i < 64 by omega, show i + 1 < 64 by omega, Nat.add_comm] using h i hi64
  · rintro ⟨h0, hnext⟩ i hi
    by_cases hilast : i = 63
    · subst i
      simpa using h0.symm
    · have hi63 : i < 63 := by omega
      simpa [hi, hi63, show 1 + i < 64 by omega, show i + 1 < 64 by omega, Nat.add_comm] using hnext i hi63

/-- The rows hold exactly when `sum` is the 64-bit sum. -/
theorem rows_iff (left right sum : BitVec 64) : Rows left right sum ↔ sum = left + right := by
  rw [rows_bits]
  constructor
  · rintro ⟨h0, hn⟩
    have hc : ∀ i < 64, (carry left right sum).getLsbD i =
        BitVec.carry i left right false := by
      intro i hi
      induction i with
      | zero => simpa using h0
      | succ i ih =>
        have hi63 : i < 63 := by omega
        have ih := ih (by omega)
        have h := hn i hi63
        rw [BitVec.carry_succ]
        simp only [ih] at h
        exact (carry_step_bool _ _ _ _).mp h
    apply BitVec.eq_of_getLsbD_eq_iff.mpr
    intro i hi
    have h := hc i hi
    rw [BitVec.getLsbD_add hi]
    simp only [carry, BitVec.getLsbD_xor] at h
    exact (carry_xor_bool _ _ _ _).mp h
  · rintro rfl
    have hc : ∀ i < 64, (carry left right (left + right)).getLsbD i =
        BitVec.carry i left right false := by
      intro i hi
      simp only [carry, BitVec.getLsbD_xor, BitVec.getLsbD_add hi]
      exact carry_xor_add_bool _ _ _
    constructor
    · simpa using hc 0 (by decide)
    · intro i hi
      rw [hc i (by omega), hc (i + 1) (by omega), BitVec.carry_succ]
      exact (carry_step_bool _ _ _ _).mpr rfl

/-- A low word placed in bits 32–63, as `Term::constant(source, 0, 32, 32, false)`. -/
def wordHigh (x : BitVec 64) : BitVec 64 := (x &&& 0xFFFFFFFF#64) <<< 32

/-- `RD_SEXT`: the low word of `rd` and bit 31 filled into bits 32–63. -/
def rdSext (rd : BitVec 64) : BitVec 64 :=
  (rd &&& 0xFFFFFFFF#64) ^^^ (if rd.getLsbD 31 then 0xFFFFFFFF#64 <<< 32 else 0#64)

private theorem lowMask_bit (i : Nat) : (0xFFFFFFFF#64).getLsbD i = decide (i < 32) := by
  change Nat.testBit (2 ^ 32 - 1) i = decide (i < 32)
  exact Nat.testBit_two_pow_sub_one 32 i

private theorem highMask_bit (i : Nat) :
    (0xFFFFFFFF#64 <<< 32).getLsbD i = (decide (i < 64) && !decide (i < 32)) := by
  rw [BitVec.getLsbD_shiftLeft, lowMask_bit]
  by_cases hi : i < 64 <;> by_cases hlo : i < 32 <;>
    simp [hi, hlo, show i < 64 → ¬i < 32 → i - 32 < 32 by omega]

/-- Placing the low word in the upper half equals a 32-bit shift. -/
private theorem wordHigh_eq_shift (x : BitVec 64) : wordHigh x = x <<< 32 := by
  apply BitVec.eq_of_getLsbD_eq_iff.mpr
  intro i hi
  by_cases hlo : i < 32
  · simp only [wordHigh, BitVec.getLsbD_shiftLeft, hi, hlo, decide_true, Bool.not_true, Bool.and_false, Bool.false_and]
  · simp only [wordHigh, BitVec.getLsbD_shiftLeft, BitVec.getLsbD_and, lowMask_bit]
    simp [hi, hlo, show i - 32 < 32 by omega]

/-- Upper-half placement identifies exactly the low 32 bits. -/
private theorem wordHigh_eq_iff (x y : BitVec 64) :
    wordHigh x = wordHigh y ↔ x.setWidth 32 = y.setWidth 32 := by
  constructor
  · intro h
    apply BitVec.eq_of_getLsbD_eq_iff.mpr
    intro i hi
    have hbit := congrArg (fun v : BitVec 64 => v.getLsbD (i + 32)) h
    simpa [wordHigh_eq_shift, BitVec.getLsbD_shiftLeft, show i + 32 < 64 by omega,
      show ¬i + 32 < 32 by omega, BitVec.getLsbD_setWidth, hi,
      BitVec.getLsbD_eq_getElem (w := 64) (show i < 64 by omega)] using hbit
  · intro h
    rw [wordHigh_eq_shift, wordHigh_eq_shift]
    apply BitVec.eq_of_getLsbD_eq_iff.mpr
    intro i hi
    by_cases hlo : i < 32
    · simp [hi, hlo]
    · have hsub : i - 32 < 32 := by omega
      have hbit := congrArg (fun v : BitVec 32 => v.getLsbD (i - 32)) h
      simpa [BitVec.getLsbD_shiftLeft, hi, hlo, BitVec.getLsbD_setWidth, hsub,
        BitVec.getLsbD_eq_getElem (w := 64) (show i - 32 < 64 by omega)] using hbit

/-- The destination form is the sign extension of the low word. -/
private theorem rdSext_eq (x : BitVec 64) : rdSext x = (x.setWidth 32).signExtend 64 := by
  apply BitVec.eq_of_getLsbD_eq_iff.mpr
  intro i hi
  unfold rdSext
  rw [BitVec.getLsbD_xor, BitVec.getLsbD_and, lowMask_bit,
    BitVec.getLsbD_signExtend, BitVec.msb_eq_getLsbD_last]
  simp only [BitVec.getLsbD_setWidth, Nat.reduceSub]
  cases hx : x.getLsbD 31 <;>
    simp only [Bool.false_eq_true, ↓reduceIte, highMask_bit, BitVec.getLsbD_zero]
  all_goals by_cases hlo : i < 32 <;> simp [hi, hlo]

/-- `SUB` (rails `RS2, RD, RS1`) gives Sail's `rX rs1 - rX rs2`. -/
theorem sub_result {rs1 rs2 rd : BitVec 64} (h : Rows rs2 rd rs1) : rd = rs1 - rs2 := by
  apply BitVec.eq_sub_iff_add_eq.mpr
  rw [(rows_iff _ _ _).mp h, BitVec.add_comm]

/-- `ADDW` (rails `RS1_W, RS2_W, RD_W`, rd residual `RD_SEXT`) gives Sail's
`sign_extend (extractLsb rs1 31 0 + extractLsb rs2 31 0)` (`execute_RTYPEW`). -/
theorem addw_result {rs1 rs2 rd : BitVec 64}
    (h : Rows (wordHigh rs1) (wordHigh rs2) (wordHigh rd)) (residual : rd = rdSext rd) :
    rd = sign_extend (m := 64)
      (Sail.BitVec.extractLsb rs1 31 0 + Sail.BitVec.extractLsb rs2 31 0) := by
  have hlow : rd.setWidth 32 = (rs1 + rs2).setWidth 32 :=
    (wordHigh_eq_iff _ _).mp (by
      simpa only [wordHigh_eq_shift, BitVec.shiftLeft_add_distrib] using
        (rows_iff _ _ _).mp h)
  rw [BitVec.setWidth_add rs1 rs2 (by decide)] at hlow
  rw [residual, rdSext_eq, hlow]
  rfl

/-- `SUBW` (rails `RS2_W, RD_W, RS1_W`, rd residual `RD_SEXT`) gives Sail's
`sign_extend (extractLsb rs1 31 0 - extractLsb rs2 31 0)`. -/
theorem subw_result {rs1 rs2 rd : BitVec 64}
    (h : Rows (wordHigh rs2) (wordHigh rd) (wordHigh rs1)) (residual : rd = rdSext rd) :
    rd = sign_extend (m := 64)
      (Sail.BitVec.extractLsb rs1 31 0 - Sail.BitVec.extractLsb rs2 31 0) := by
  have hlowSum : rs1.setWidth 32 = rs2.setWidth 32 + rd.setWidth 32 := by
    rw [← BitVec.setWidth_add rs2 rd (by decide)]
    apply (wordHigh_eq_iff _ _).mp
    simpa only [wordHigh_eq_shift, BitVec.shiftLeft_add_distrib] using
      (rows_iff _ _ _).mp h
  have hlow : rd.setWidth 32 = rs1.setWidth 32 - rs2.setWidth 32 :=
    BitVec.eq_sub_iff_add_eq.mpr (by rw [BitVec.add_comm]; exact hlowSum.symm)
  rw [residual, rdSext_eq, hlow]
  rfl

/-- Sign-extending a 32-bit value preserves its low 32 bits. -/
private theorem low_sign_extend (x : BitVec 32) : (x.signExtend 64).setWidth 32 = x := by
  apply BitVec.eq_of_getLsbD_eq
  intro j hj
  simp only [BitVec.getLsbD_setWidth, BitVec.getLsbD_signExtend]
  simp [hj, show j < 64 by omega]

/-- The honest sign-extended sum satisfies both W output checks. -/
theorem addw_complete (a b : BitVec 64) :
    Rows (wordHigh a) (wordHigh b) (wordHigh (((a + b).setWidth 32).signExtend 64)) ∧
    ((a + b).setWidth 32).signExtend 64 = rdSext (((a + b).setWidth 32).signExtend 64) := by
  have hw : wordHigh (((a + b).setWidth 32).signExtend 64) = wordHigh (a + b) :=
    (wordHigh_eq_iff _ _).mpr (low_sign_extend _)
  constructor
  · rw [rows_iff, hw, wordHigh_eq_shift, wordHigh_eq_shift, wordHigh_eq_shift,
      BitVec.shiftLeft_add_distrib]
  · rw [rdSext_eq, low_sign_extend]

/-- The honest sign-extended difference satisfies both W output checks. -/
theorem subw_complete (a b : BitVec 64) :
    Rows (wordHigh b) (wordHigh (((a - b).setWidth 32).signExtend 64)) (wordHigh a) ∧
    ((a - b).setWidth 32).signExtend 64 = rdSext (((a - b).setWidth 32).signExtend 64) := by
  have hw : wordHigh (((a - b).setWidth 32).signExtend 64) = wordHigh (a - b) :=
    (wordHigh_eq_iff _ _).mpr (low_sign_extend _)
  constructor
  · rw [rows_iff, hw, wordHigh_eq_shift, wordHigh_eq_shift, wordHigh_eq_shift,
      ← BitVec.shiftLeft_add_distrib, BitVec.add_comm b (a - b), BitVec.sub_add_cancel]
  · rw [rdSext_eq, low_sign_extend]

end BinaryJoltQed.Adder
