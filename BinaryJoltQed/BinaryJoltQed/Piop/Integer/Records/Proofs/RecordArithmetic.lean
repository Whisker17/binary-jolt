import BinaryJoltQed.Piop.Integer.Records.Defs.Class
import Mathlib.Data.LawfulXor.Basic
import Mathlib.Data.Nat.Log

/-!
# Arithmetic of the record witnesses

Work at the operand width throughout. The comparison position witnesses the leading bit of
the XOR. For signed remainder the position instead separates the quotient from the gap.
-/

namespace BinaryJoltQed.Piop.Integer.Records.Arithmetic

variable {w : ℕ}

/-- The two branches of a comparison on decoded keys. -/
def KeyCheck (l r : ℕ) (p : Fin 64) (different target : Bool) : Prop :=
  if different then (l ^^^ r) / 2 ^ p.val = 1 ∧ r.testBit p.val = target
  else l ^^^ r = 0 ∧ target = false

/-- Above the highest differing bit the quotients agree, so parity decides the order. -/
private theorem order_at_bit {l r p : ℕ} (h : (l ^^^ r) / 2 ^ p = 1) :
    r.testBit p = decide (l < r) := by
  rw [Nat.xor_div_two_pow] at h
  have above := congrArg (· / 2) h
  rw [Nat.xor_div_two, show 1 / 2 = (0 : ℕ) by rfl, xor_eq_zero_iff] at above
  have parity := congrArg (fun n : ℕ => n.testBit 0) h
  rw [Nat.testBit_xor] at parity
  have diff : l / 2 ^ p % 2 ≠ r / 2 ^ p % 2 := by
    intro he
    simp [Nat.testBit_zero, he] at parity
  have order : l < r ↔ l / 2 ^ p < r / 2 ^ p := by
    constructor
    · intro hlt
      have : l / 2 ^ p ≤ r / 2 ^ p := Nat.div_le_div_right hlt.le
      omega
    · exact fun hlt => lt_of_not_ge fun hge => (not_le_of_gt hlt) (Nat.div_le_div_right hge)
  rw [Nat.testBit_eq_decide_div_mod_eq]
  apply Bool.eq_iff_iff.mpr
  simp only [decide_eq_true_eq, order]
  omega

/-- A position exists exactly when both claimed Boolean results are correct. -/
private theorem key_iff {l r : ℕ} (hl : l < 2 ^ 64) (hr : r < 2 ^ 64) (k t : Bool) :
    (∃ p, KeyCheck l r p k t) ↔ (k = true ↔ l ≠ r) ∧ (t = true ↔ l < r) := by
  cases k
  · simp [KeyCheck]
    grind
  · simp only [KeyCheck, ite_true, true_iff]
    constructor
    · rintro ⟨p, h, rfl⟩
      refine ⟨?_, by rw [order_at_bit h, decide_eq_true_eq]⟩
      rintro rfl
      simp at h
    · rintro ⟨hne, ht⟩
      have hx : l ^^^ r ≠ 0 := mt xor_eq_zero_iff.mp hne
      have bound := (Nat.log2_lt hx).mpr (Nat.xor_lt_two_pow hl hr)
      have top : (l ^^^ r) / 2 ^ (l ^^^ r).log2 = 1 := by
        apply Nat.div_eq_of_lt_le
        · simpa using Nat.log2_self_le hx
        · simpa [pow_succ, Nat.mul_comm] using Nat.lt_log2_self (n := l ^^^ r)
      exact ⟨⟨_, bound⟩, top, (order_at_bit top).trans (Bool.eq_iff_iff.mpr
        (by simpa using ht.symm))⟩

/-- A width-limited key fits the position field's comparison domain. -/
private theorem fits (hw : w ≤ 64) (x : BitVec w) : x.toNat < 2 ^ 64 :=
  lt_of_lt_of_le x.isLt (Nat.pow_le_pow_right (by decide) hw)

/-- The quotient and remainder equations, including the zero-divisor quotient. -/
def Unsigned (x y q r : BitVec w) (p : Fin 64) (z k : Bool) : Prop :=
  r.toNat + y.toNat * q.toNat = x.toNat ∧
  (z = true → q = BitVec.allOnes w) ∧ KeyCheck r.toNat y.toNat p k (!z)

/-- The strict comparison forces ordinary division, or all ones when the divisor vanishes. -/
private theorem unsigned_iff (hw : w ≤ 64) (x y q r : BitVec w) :
    (∃ p z k, Unsigned x y q r p z k) ↔
      q = (if y = 0 then BitVec.allOnes w else x / y) ∧ r = x % y := by
  have keys := key_iff (fits hw r) (fits hw y)
  by_cases hy : y = 0
  · subst y
    rw [ite_eq_left rfl, show x % (0 : BitVec w) = x from BitVec.umod_zero]
    constructor
    · rintro ⟨p, z, k, eq, flag, key⟩
      have ht := ((keys k (!z)).mp ⟨p, key⟩).2
      simp at ht eq
      exact ⟨flag ht, BitVec.eq_of_toNat_eq eq⟩
    · rintro ⟨rfl, rfl⟩
      obtain ⟨p, hp⟩ := (keys (decide (r.toNat ≠ (0#w).toNat)) false).mpr (by simp)
      exact ⟨p, true, _, by simp, fun _ => rfl, hp⟩
  have pos : 0 < y.toNat := Nat.pos_of_ne_zero fun h => hy (BitVec.eq_of_toNat_eq h)
  rw [ite_eq_right hy, ← BitVec.toNat_inj, ← BitVec.toNat_inj (x := r),
    BitVec.toNat_udiv, BitVec.toNat_umod, eq_comm, eq_comm (a := r.toNat),
    Nat.div_mod_unique pos]
  constructor
  · rintro ⟨p, z, k, eq, flag, key⟩
    have ht := ((keys k (!z)).mp ⟨p, key⟩).2
    refine ⟨eq, ht.mp ?_⟩
    cases z
    · rfl
    · rw [flag rfl, BitVec.toNat_allOnes] at eq
      have lower := Nat.mul_le_mul_right (2 ^ w - 1) pos
      simp at lower
      have := x.isLt
      simp at ht
      omega
  · rintro ⟨eq, lt⟩
    obtain ⟨p, hp⟩ := (keys true true).mpr (by simp [lt.ne, lt])
    exact ⟨p, false, true, eq, by simp, hp⟩

/-- Restore the sign of the dividend to a remainder magnitude. -/
def restore (x : BitVec w) (r : ℕ) : ℤ :=
  if x.msb then -(r : ℤ) else r

/-- The signed comparison uses the one's complement of a negative divisor. -/
def divisorKey (y : BitVec w) : ℕ :=
  if y.msb then 2 ^ w - 1 - y.toNat else y.toNat

/-- The equality case on a complemented key accounts for the missing unit of magnitude. -/
private theorem signed_key_iff (hw : w ≤ 64) (y r : BitVec w) (z : Bool)
    (hz : z = true → y = 0) :
    (∃ p k, KeyCheck r.toNat (divisorKey y) p k (!z && (!y.msb || k))) ↔
      (y ≠ 0 → r.toNat < y.toInt.natAbs) ∧ (y = 0 → z = true) := by
  have bound : divisorKey y < 2 ^ 64 := by
    have wordBound := fits hw y
    have modulusBound := Nat.pow_le_pow_right (n := 2) (by decide) hw
    unfold divisorKey
    split <;> omega
  rw [exists_comm]
  simp only [key_iff (fits hw r) bound]
  have hy := y.isLt
  have hzero : y = 0 ↔ y.toNat = 0 := by rw [← BitVec.toNat_inj]; rfl
  rw [hzero] at hz
  rw [BitVec.toInt_eq_msb_cond]
  cases hs : y.msb
  · simp [divisorKey, hs]
    cases z <;> simp <;> grind
  · have lower := BitVec.toNat_ge_of_msb_true hs
    have pos := Nat.two_pow_pos (w - 1)
    simp [divisorKey, hs]
    cases z <;> simp <;> grind

/-- A bounded nonnegative remainder determines the quotient for either divisor sign. -/
private theorem ediv_unique {a b q : ℤ} {r : ℕ}
    (eq : (r : ℤ) + b * q = a) (lt : r < b.natAbs) : a / b = q := by
  rcases lt_or_ge b 0 with h | h
  · exact ((Int.ediv_emod_unique' h).mpr ⟨eq, by omega, by omega⟩).1
  · exact ((Int.ediv_emod_unique (show 0 < b by omega)).mpr ⟨eq, by omega, by omega⟩).1

/-- A remainder with the dividend's sign determines the quotient rounded toward zero. -/
private theorem tdiv_unique {x : BitVec w} {b q : ℤ} {r : ℕ}
    (eq : b * q = x.toInt - restore x r) (lt : r < b.natAbs) :
    x.toInt.tdiv b = q := by
  unfold restore at eq
  split at eq
  · rename_i hs
    have neg := BitVec.toInt_neg_of_msb_true hs
    have div : (-x.toInt).tdiv b = -q := by
      rw [Int.tdiv_eq_ediv_of_nonneg (by omega)]
      exact ediv_unique (by rw [mul_neg]; omega) lt
    rwa [Int.neg_tdiv, neg_inj] at div
  · rename_i hs
    rw [Int.tdiv_eq_ediv_of_nonneg (BitVec.toInt_nonneg_of_msb_false (by simpa using hs))]
    exact ediv_unique (by omega) lt

/-- The signed remainder has the dividend's sign, including when the divisor is zero. -/
private theorem restore_mod (x : BitVec w) (b : ℤ) :
    restore x (x.toInt.natAbs % b.natAbs) = x.toInt.tmod b := by
  rw [← Int.natAbs_tmod]
  unfold restore
  cases hs : x.msb
  · have := Int.tmod_nonneg b (BitVec.toInt_nonneg_of_msb_false hs)
    simp only [Bool.false_eq_true, ↓reduceIte]
    omega
  · have neg := BitVec.toInt_neg_of_msb_true hs
    have h := Int.tmod_nonneg b (show 0 ≤ -x.toInt by omega)
    rw [Int.neg_tmod] at h
    simp only [↓reduceIte]
    omega

/-- Absolute values of signed operands fit in the lower half including its endpoint. -/
private theorem magnitude_bound (x : BitVec w) : x.toInt.natAbs ≤ 2 ^ (w - 1) := by
  have lo := x.le_toInt
  have hi := BitVec.toInt_lt (x := x)
  norm_cast at lo hi
  omega

/-- The signed product equation and the three flag constraints. -/
def Signed (x y q r : BitVec w) (p : Fin 64) (z v k : Bool) : Prop :=
  y.toInt * q.toInt = x.toInt - restore x r.toNat + (if v then 2 ^ w else 0) ∧
  (z = true → y = 0) ∧ (z = true → q = BitVec.allOnes w) ∧
  (v = true → y.toInt = -1) ∧
  KeyCheck r.toNat (divisorKey y) p k (!z && (!y.msb || k))

/-- The wrapped quotient differs from the mathematical one only at minimum divided by −1. -/
private theorem overflow_witness (hw : 0 < w) (x y : BitVec w) :
    ∃ v : Bool, (v = true → y.toInt = -1) ∧
      y.toInt * (x.sdiv y).toInt =
        y.toInt * (x.toInt.tdiv y.toInt) + (if v then 2 ^ w else 0) := by
  by_cases h : x = BitVec.intMin w ∧ y = -1#w
  · obtain ⟨rfl, rfl⟩ := h
    refine ⟨true, ?_, ?_⟩
    · simp [BitVec.neg_one_eq_allOnes, hw]
    rw [BitVec.intMin_sdiv_neg_one, BitVec.toInt_intMin_of_pos hw,
      BitVec.neg_one_eq_allOnes, BitVec.toInt_allOnes, ite_eq_left hw]
    have pow : (2 : ℤ) ^ w = 2 ^ (w - 1) * 2 := by rw [← pow_succ, Nat.sub_add_cancel hw]
    simp [Int.tdiv_neg, pow]
    ring
  · exact ⟨false, by simp, by rw [BitVec.toInt_sdiv_of_ne_or_ne x y (by tauto)]; simp⟩

/-- The overflow flag corrects the integer quotient without changing its low bits. -/
private theorem signed_iff (hw : 0 < w) (hle : w ≤ 64) (x y q : BitVec w) :
    (∃ r p z v k, Signed x y q r p z v k) ↔
      q = (if y = 0 then BitVec.allOnes w else x.sdiv y) := by
  constructor
  · rintro ⟨r, p, z, v, k, eq, zero, ones, overflow, key⟩
    obtain ⟨lt, flag⟩ := (signed_key_iff hle y r z zero).mp ⟨p, k, key⟩
    split
    · exact ones (flag ‹y = 0›)
    · rename_i hy
      have corrected : y.toInt * (q.toInt + (if v then (2 ^ w : ℕ) else 0 : ℤ)) =
          x.toInt - restore x r.toNat := by
        rw [mul_add, eq]
        cases v
        · simp
        · rw [overflow rfl]
          simp
      have div := tdiv_unique corrected (lt hy)
      apply BitVec.eq_of_toInt_eq
      rw [BitVec.toInt_sdiv, div]
      cases v <;> simp only [Bool.false_eq_true, ↓reduceIte, add_zero, Int.add_bmod_right] <;>
        rw [← BitVec.toInt_ofInt, BitVec.ofInt_toInt]
  · intro hq
    let m := x.toInt.natAbs % y.toInt.natAbs
    have hm : m < 2 ^ w := lt_of_le_of_lt
      ((Nat.mod_le _ _).trans (magnitude_bound x)) (Nat.pow_lt_pow_right (by decide) (by omega))
    let r := BitVec.ofNat w m
    have hr : r.toNat = m := Nat.mod_eq_of_lt hm
    have hz : decide (y = 0) = true → y = 0 := of_decide_eq_true
    obtain ⟨p, k, key⟩ := (signed_key_iff hle y r _ hz).mpr (by
      refine ⟨fun hy => ?_, fun h => decide_eq_true h⟩
      rw [hr]
      exact Nat.mod_lt _ (Int.natAbs_pos.mpr (fun h => hy (BitVec.eq_of_toInt_eq (by simpa using h)))))
    obtain ⟨v, overflow, prod⟩ := overflow_witness hw x y
    refine ⟨r, p, _, v, k, ?_, hz, fun h => hq.trans (ite_eq_left (hz h)), overflow, key⟩
    rw [hr, restore_mod, hq]
    have balance := Int.tmod_add_mul_tdiv x.toInt y.toInt
    split
    · rename_i hy
      rw [hy] at prod ⊢
      simp at prod ⊢
      exact prod
    · omega

/-- Splitting the low word at the position recovers a quotient and a gap. -/
def parts (t : BitVec w) (p : Fin 64) : ℕ × ℕ :=
  if w ≤ p.val then (0, 0) else (t.toNat / 2 ^ p.val, t.toNat % 2 ^ p.val)

/-- The ceiling logarithm leaves enough space for both parts of the division witness. -/
private theorem pack (hw : 0 < w) (hle : w ≤ 64) {u v : ℕ}
    (hu : u ≤ 2 ^ (w - 1)) (hv : v ≤ 2 ^ (w - 1)) (pos : 0 < v) :
    ∃ (t : BitVec w) (p : Fin 64), parts t p = (u / v, v - u % v - 1) := by
  let n := Nat.clog 2 v
  let q := u / v
  let g := v - u % v - 1
  have hn : n ≤ w - 1 := Nat.clog_le_of_le_pow hv
  have gap : g < 2 ^ n := lt_of_lt_of_le (by unfold g; omega) (Nat.le_pow_clog (by decide) v)
  have bound : 2 ^ n * q < 2 ^ w := by
    have double : 2 ^ w = 2 ^ (w - 1) * 2 := by rw [← pow_succ, Nat.sub_add_cancel hw]
    by_cases hq : q = 0
    · rw [hq, mul_zero]
      exact Nat.two_pow_pos _
    have small : 2 ^ n < v * 2 := by
      by_cases hn0 : n = 0
      · rw [hn0, pow_zero]; omega
      have h : 2 ^ (n - 1) < v := Nat.pow_lt_of_lt_clog (show n - 1 < n by omega)
      rw [show 2 ^ n = 2 ^ (n - 1) * 2 by rw [← pow_succ, Nat.sub_add_cancel (by omega)]]
      omega
    calc
      _ < v * 2 * q := Nat.mul_lt_mul_of_pos_right small (Nat.pos_of_ne_zero hq)
      _ = v * q * 2 := by ring
      _ ≤ u * 2 := Nat.mul_le_mul_right _ (Nat.mul_div_le _ _)
      _ ≤ 2 ^ w := by omega
  have pow : 2 ^ w = 2 ^ n * 2 ^ (w - n) := by rw [← pow_add, Nat.add_sub_of_le (by omega)]
  rw [pow] at bound
  have fitsQ := Nat.lt_of_mul_lt_mul_left bound
  have fitsWord : g + 2 ^ n * q < 2 ^ w := by
    have h := Nat.mul_le_mul_left (2 ^ n) (Nat.succ_le_of_lt fitsQ)
    rw [Nat.mul_succ] at h
    omega
  refine ⟨BitVec.ofNat w (g + 2 ^ n * q), ⟨n, by omega⟩, ?_⟩
  simp only [parts, ite_eq_right (show ¬w ≤ n by omega), BitVec.toNat_ofNat,
    Nat.mod_eq_of_lt fitsWord, Prod.mk.injEq]
  exact (Nat.div_mod_unique (Nat.two_pow_pos n)).mpr ⟨rfl, gap⟩

/-- The four magnitude equations on the split advice and the destination sign. -/
def Remainder (x y d t : BitVec w) (p : Fin 64) (z : Bool) : Prop :=
  let u := x.toInt.natAbs
  let v := y.toInt.natAbs
  let r := d.toInt.natAbs
  r + v * (parts t p).1 = u ∧
    (if z then (parts t p).2 = 0 else (parts t p).2 + r + 1 = v) ∧
    (z = true → v = 0) ∧ (r ≠ 0 → d.msb = x.msb)

/-- Restoring the dividend sign is equivalent to the nonzero remainder sign constraint. -/
private theorem sign_iff (x d : BitVec w) (m : ℕ) :
    d.toInt = restore x m ↔ d.toInt.natAbs = m ∧ (d.toInt.natAbs ≠ 0 → d.msb = x.msb) := by
  cases hs : d.msb
  · have := BitVec.toInt_nonneg_of_msb_false hs
    cases hx : x.msb <;> simp [restore, hx] <;> omega
  · have := BitVec.toInt_neg_of_msb_true hs
    cases hx : x.msb <;> simp [restore, hx] <;> omega

/-- The gap certifies a strict remainder bound, except when the dividend is returned. -/
private theorem remainder_iff (hw : 0 < w) (hle : w ≤ 64) (x y d : BitVec w) :
    (∃ t p z, Remainder x y d t p z) ↔ d = x.srem y := by
  rw [← BitVec.toInt_inj, BitVec.toInt_srem, ← restore_mod, sign_iff]
  constructor
  · rintro ⟨t, p, z, eq, gap, zero, sign⟩
    refine ⟨?_, sign⟩
    by_cases h : y.toInt.natAbs = 0
    · simpa [h] using eq
    have hz : z = false := Bool.eq_false_iff.mpr (mt zero h)
    simp [hz] at gap
    exact ((Nat.div_mod_unique (Nat.pos_of_ne_zero h)).mpr ⟨eq, by omega⟩).2.symm
  · rintro ⟨mag, sign⟩
    by_cases h : y.toInt.natAbs = 0
    · exact ⟨0, 0, true, by simp [h, mag], by simp [parts], fun _ => h, sign⟩
    obtain ⟨t, p, splitEq⟩ := pack hw hle (magnitude_bound x) (magnitude_bound y)
      (Nat.pos_of_ne_zero h)
    refine ⟨t, p, false, ?_, ?_, by simp, sign⟩
    · rw [splitEq, mag]
      exact Nat.mod_add_div _ _
    · simp only [Bool.false_eq_true, ↓reduceIte, splitEq, mag]
      have := Nat.mod_lt x.toInt.natAbs (Nat.pos_of_ne_zero h)
      omega

/-- The equations after decoding slices, before extending the result to the register width. -/
def Equations (s : Shape) (x y d t : BitVec w) (p : Fin 64) (z v k : Bool) : Prop :=
  match s with
  | .mul => x.toNat * y.toNat = d.toNat + 2 ^ w * t.toNat
  | .mulhu => x.toNat * y.toNat = t.toNat + 2 ^ w * d.toNat
  | .mulh => x.toInt * y.toInt = t.toNat + (2 : ℤ) ^ w * d.toInt
  | .mulhsu => x.toInt * y.toNat = t.toNat + (2 : ℤ) ^ w * d.toInt
  | .divu => Unsigned x y d t p z k
  | .remu => Unsigned x y t d p z k
  | .div => Signed x y d t p z v k
  | .rem => Remainder x y d t p z

/-- Width-local ISA results, with the high product written as a Euclidean quotient. -/
def result (s : Shape) (x y : BitVec w) : BitVec w :=
  match s with
  | .mul => x * y
  | .mulhu => BitVec.ofNat w (x.toNat * y.toNat / 2 ^ w)
  | .mulh => BitVec.ofInt w (x.toInt * y.toInt / 2 ^ w)
  | .mulhsu => BitVec.ofInt w (x.toInt * y.toNat / 2 ^ w)
  | .divu => if y = 0 then BitVec.allOnes w else x / y
  | .remu => x % y
  | .div => if y = 0 then BitVec.allOnes w else x.sdiv y
  | .rem => x.srem y

/-- The two unsigned product halves are uniquely determined and both fit. -/
private theorem product_iff (x y lo hi : BitVec w) :
    x.toNat * y.toNat = lo.toNat + 2 ^ w * hi.toNat ↔
      hi = BitVec.ofNat w (x.toNat * y.toNat / 2 ^ w) ∧ lo = x * y := by
  have bound : x.toNat * y.toNat / 2 ^ w < 2 ^ w := by
    rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _)]
    exact Nat.mul_lt_mul_of_lt_of_lt x.isLt y.isLt
  rw [← BitVec.toNat_inj (x := hi), ← BitVec.toNat_inj (x := lo), BitVec.toNat_ofNat,
    Nat.mod_eq_of_lt bound, BitVec.toNat_mul, eq_comm (a := hi.toNat), eq_comm (a := lo.toNat),
    Nat.div_mod_unique (Nat.two_pow_pos _), and_iff_left lo.isLt, eq_comm]

/-- A signed high half fits even when the second factor is unsigned. -/
private theorem high_iff (hw : 0 < w) (x d : BitVec w) (b : ℤ)
    (lower : -(2 : ℤ) ^ w < b) (upper : b < 2 ^ w) :
    (∃ t : BitVec w, x.toInt * b = t.toNat + (2 : ℤ) ^ w * d.toInt) ↔
      d = BitVec.ofInt w (x.toInt * b / 2 ^ w) := by
  have pos : (0 : ℤ) < 2 ^ w := by positivity
  have lo := x.le_toInt
  have hi := BitVec.toInt_lt (x := x)
  have lim : 0 < (2 : ℤ) ^ (w - 1) := by positivity
  have range : |x.toInt * b| < 2 ^ (w - 1) * (2 : ℤ) ^ w := by
    rw [abs_mul]
    exact mul_lt_mul_of_le_of_lt_of_nonneg_of_pos (abs_le.mpr ⟨lo, hi.le⟩)
      (abs_lt.mpr ⟨lower, upper⟩) (abs_nonneg _) lim
  obtain ⟨hlo, hhi⟩ := abs_lt.mp range
  have fitsHigh := BitVec.toInt_ofInt_eq_self hw
    ((Int.le_ediv_iff_mul_le pos).mpr (by rw [neg_mul]; exact hlo.le))
    ((Int.ediv_lt_iff_lt_mul pos).mpr hhi)
  rw [← BitVec.toInt_inj, fitsHigh]
  constructor
  · rintro ⟨t, eq⟩
    exact ((Int.ediv_emod_unique pos).mpr ⟨eq.symm, by omega, by exact_mod_cast t.isLt⟩).1.symm
  · intro h
    let r := x.toInt * b % 2 ^ w
    have hr : 0 ≤ r := Int.emod_nonneg _ pos.ne'
    have lt : r < 2 ^ w := Int.emod_lt_of_pos _ pos
    have fitsLow : r.toNat < 2 ^ w := by exact_mod_cast (show (r.toNat : ℤ) < 2 ^ w by omega)
    refine ⟨BitVec.ofNat w r.toNat, ?_⟩
    rw [h, BitVec.toNat_ofNat, Nat.mod_eq_of_lt fitsLow, Int.toNat_of_nonneg hr]
    exact (Int.emod_add_mul_ediv _ _).symm

/-- Eliminating advice and flags leaves precisely the width-local result. -/
theorem equations_iff (hw : 0 < w) (hle : w ≤ 64) (s : Shape) (x y d : BitVec w) :
    (∃ t p z v k, Equations s x y d t p z v k) ↔ d = result s x y := by
  cases s <;> simp only [Equations, result, exists_const]
  case mul => simp [product_iff]
  case mulhu => simp [product_iff]
  case mulh =>
    have lt : (2 : ℤ) ^ (w - 1) < 2 ^ w := by
      exact pow_lt_pow_right₀ (by decide) (by omega)
    exact high_iff hw x d _ (by have := y.le_toInt; omega)
      (lt_trans (BitVec.toInt_lt (x := y)) lt)
  case mulhsu =>
    have pos : (0 : ℤ) < 2 ^ w := by positivity
    exact high_iff hw x d _ (by omega) (by exact_mod_cast y.isLt)
  case divu | remu =>
    simp only [unsigned_iff hle]
    simp
  case div => exact signed_iff hw hle x y d
  case rem => exact remainder_iff hw hle x y d

end BinaryJoltQed.Piop.Integer.Records.Arithmetic
