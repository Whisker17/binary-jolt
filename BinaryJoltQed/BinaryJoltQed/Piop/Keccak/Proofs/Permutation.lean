import BinaryJoltQed.Piop.Keccak.Defs.Permutation
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.FinCases

/-!
# The bit-level round agrees with the VCVio permutation

The GKR states one round of Keccak-f[1600] on 1600 bits. These statements connect it to the
word-level `VCVio.Algorithms.Keccak.round` and `VCVio.Algorithms.Keccak.f1600`, and show that the
transposed linear map is the adjoint of the linear map.

## Main statements

* `round_ofLanes`, `rounds_ofLanes`: the bit-level rounds agree with VCVio.
* `rounds_add`, `materialize_eq`: consecutive runs of rounds compose, and storing a state keeps
  it.
* `linearTranspose_adjoint`: `linearTranspose` is the transpose of `linear`.
-/

namespace BinaryJoltQed.Piop.Keccak

/-- `piInv` undoes `pi` (`crates/binary-jolt-keccak-gkr/src/keccak.rs::PI`). -/
theorem piInv_pi (lane : Fin 25) : piInv (pi lane) = lane := by
  revert lane
  decide

/-- `pi` undoes `piInv` (`crates/binary-jolt-keccak-gkr/src/keccak.rs::PI`). -/
theorem pi_piInv (lane : Fin 25) : pi (piInv lane) = lane := by
  revert lane
  decide

/-- Lane containing position `j`. -/
private def laneAt (j : Fin 1600) : Fin 25 := ⟨j.val / 64, by omega⟩

/-- Every entry of the rotation table is a shift smaller than a word. -/
private theorem rho_lt (l : Fin 25) : rho l < 64 := by
  revert l
  decide

/-- The high coordinates of a position recover its lane. -/
private theorem laneAt_position (l : Fin 25) (z : Fin 64) :
    laneAt (position l z) = l := by
  apply Fin.ext
  simp only [laneAt, position]
  omega

/-- The low coordinates of a position recover its bit. -/
private theorem bit_position (l : Fin 25) (z : Fin 64) :
    (position l z).val % 64 = z.val := by
  simp only [position]
  omega

/-- The destination of an input position after the lane rotation and permutation. -/
private def rhoPi (j : Fin 1600) : Fin 1600 :=
  position (pi (laneAt j)) ⟨(j.val % 64 + rho (laneAt j)) % 64, Nat.mod_lt _ (by decide)⟩

/-- Source in the output of θ read by `linear`. -/
private def rhoPiInv (j : Fin 1600) : Fin 1600 :=
  position (piInv (laneAt j))
    ⟨(j.val % 64 + 64 - rho (piInv (laneAt j))) % 64, Nat.mod_lt _ (by decide)⟩

/-- A forward reindexing of the 1600 terms of the pairing. -/
private def rhoPiEquiv : Fin 1600 ≃ Fin 1600 where
  toFun := rhoPi
  invFun := rhoPiInv
  left_inv j := by
    simp only [rhoPiInv, rhoPi, laneAt_position, bit_position, piInv_pi]
    have h := rho_lt (laneAt j)
    apply Fin.ext
    simp only [position, laneAt] at *
    omega
  right_inv j := by
    have h := rho_lt (piInv (laneAt j))
    simp only [rhoPi, rhoPiInv, laneAt_position, bit_position, pi_piInv]
    apply Fin.ext
    simp only [position, laneAt] at *
    omega

/-- A cell in a valid lane is indexed by its six low bits. -/
private theorem cell_position {R : Type} (a : Fin 1600 → R) (l : Fin 25) (z : ℕ) :
    cell a l.val z = a (position l ⟨z % 64, Nat.mod_lt _ (by decide)⟩) := by
  unfold cell position
  congr 1
  apply Fin.ext
  dsimp only
  omega

/-- The lane and bit coordinates index the original position. -/
private theorem cell_laneAt {R : Type} (a : Fin 1600 → R) (j : Fin 1600) :
    cell a (laneAt j).val (j.val % 64) = a j := by
  rw [cell_position]
  congr 1
  apply Fin.ext
  simp only [position, laneAt]
  omega

/-- Reading the destination of `j` gives the output of θ at `j`. -/
private theorem linear_rhoPi {R : Type} [Add R] (a : Fin 1600 → R) (j : Fin 1600) :
    linear a (rhoPi j) = a j + thetaEffect a (j.val / 64 % 5) (j.val % 64) := by
  have hread : ((j.val % 64 + rho (laneAt j)) % 64 + 64 - rho (laneAt j)) % 64 =
      j.val % 64 := by
    have := rho_lt (laneAt j)
    omega
  let l := piInv (laneAt (rhoPi j))
  let z := ((rhoPi j).val % 64 + 64 - rho l) % 64
  change cell a l.val z + thetaEffect a (l.val % 5) z = _
  unfold z l
  simp only [rhoPi, laneAt_position, bit_position, piInv_pi, hread, cell_laneAt]
  rfl

/-- The weight of an input to ρ is the weight at its destination, with both indices
read cyclically. -/
private theorem cell_rhoPi {R : Type} (w : Fin 1600 → R) (l z : ℕ) :
    cell (w ∘ rhoPi) l z = cell w (pi (laneOf l)).val (z + rho (laneOf l)) := by
  have h : cell (w ∘ rhoPi) l z = cell (w ∘ rhoPi) (laneOf l).val z := by
    unfold cell laneOf
    congr 1
    apply Fin.ext
    dsimp only
    omega
  rw [h, cell_position, cell_position]
  simp only [Function.comp_apply, rhoPi, laneAt_position, bit_position, Nat.mod_add_mod]

/-- A shifted column of the state contributes its five rows to θ. -/
private def shiftedColumn {R : Type} [Add R] (a : Fin 1600 → R) (d t : ℕ)
    (j : Fin 1600) : R :=
  parity a ((j.val / 64 % 5 + d) % 5) (j.val % 64 + t)

/-- A summand in a shifted column exchanges the row of the output and the row being
summed. The other coordinates shift by `d` columns and `t` bits. -/
private def swapRows (d t : ℕ) (p : Fin 1600 × Fin 5) : Fin 1600 × Fin 5 :=
  (⟨64 * ((p.1.val / 64 % 5 + d) % 5 + 5 * p.2.val) + (p.1.val % 64 + t) % 64, by omega⟩,
    ⟨p.1.val / 64 / 5, by omega⟩)

/-- Opposite shifts and two row exchanges recover the original summand. -/
private theorem swapRows_cancel (d t d' t' : ℕ) (hd : (d + d') % 5 = 0)
    (ht : (t + t') % 64 = 0) (p : Fin 1600 × Fin 5) :
    swapRows d' t' (swapRows d t p) = p := by
  apply Prod.ext <;> apply Fin.ext <;> simp only [swapRows] <;> omega

/-- Expanding the parity of a shifted column as a sum over its rows. -/
private theorem shiftedColumn_sum {R : Type} [AddCommMonoid R] (a : Fin 1600 → R)
    (d t : ℕ) (j : Fin 1600) :
    shiftedColumn a d t j = ∑ i : Fin 5, a (swapRows d t (j, i)).1 := by
  have h (i : Fin 5) : a (swapRows d t (j, i)).1 =
      cell a ((j.val / 64 % 5 + d) % 5 + 5 * i.val) (j.val % 64 + t) := by
    congr 1
    apply Fin.ext
    simp only [swapRows]
    omega
  simp only [h, Fin.sum_univ_five]
  rfl

/-- Pulling a shifted column sum back through a pairing reverses the two shifts. -/
private theorem shiftedColumn_adjoint {R : Type} [CommSemiring R] (w a : Fin 1600 → R)
    (d t d' t' : ℕ) (hd : (d + d') % 5 = 0) (ht : (t + t') % 64 = 0) :
    ∑ j, w j * shiftedColumn a d t j = ∑ j, shiftedColumn w d' t' j * a j := by
  let e : (Fin 1600 × Fin 5) ≃ (Fin 1600 × Fin 5) :=
    ⟨swapRows d t, swapRows d' t', swapRows_cancel d t d' t' hd ht,
      swapRows_cancel d' t' d t (by rwa [Nat.add_comm]) (by rwa [Nat.add_comm])⟩
  simp only [shiftedColumn_sum, Finset.mul_sum, Finset.sum_mul]
  rw [← Fintype.sum_prod_type', ← Fintype.sum_prod_type']
  refine Fintype.sum_equiv e _ _ (fun p => ?_)
  change w p.1 * a (e p).1 = w (e.symm (e p)).1 * a (e p).1
  rw [e.symm_apply_apply]

/-- The three terms of the transpose are the rotated weight and its two reversed
column shifts. -/
private theorem linearTranspose_columns {R : Type} [CommSemiring R] (w : Fin 1600 → R)
    (j : Fin 1600) :
    linearTranspose w j =
      (w ∘ rhoPi) j + shiftedColumn (w ∘ rhoPi) 1 0 j + shiftedColumn (w ∘ rhoPi) 4 1 j := by
  rw [← cell_laneAt (w ∘ rhoPi) j]
  simp only [shiftedColumn, parity, cell_rhoPi, Nat.add_zero, linearTranspose, laneAt]

/-- The weights `w` paired with `linear a` equal `linearTranspose w` paired with `a`, over any
commutative semiring. The layer claim pulls its weights back through the round with this
identity, as `crates/binary-jolt-keccak-gkr/src/keccak.rs::linear_transpose` does. -/
theorem linearTranspose_adjoint {R : Type} [CommSemiring R] (w a : Fin 1600 → R) :
    ∑ j, w j * linear a j = ∑ k, linearTranspose w k * a k := by
  rw [← rhoPiEquiv.sum_comp (fun j => w j * linear a j)]
  change ∑ j, (w ∘ rhoPi) j * linear a (rhoPi j) = _
  have hθ (j : Fin 1600) : thetaEffect a (j.val / 64 % 5) (j.val % 64) =
      shiftedColumn a 4 0 j + shiftedColumn a 1 63 j := rfl
  simp only [linear_rhoPi, hθ, linearTranspose_columns, mul_add, add_mul, Finset.sum_add_distrib]
  rw [shiftedColumn_adjoint _ _ 4 0 1 0 (by decide) (by decide),
    shiftedColumn_adjoint _ _ 1 63 4 1 (by decide) (by decide), add_assoc]

open VCVio.Algorithms.Keccak (State)

/-- The parity of five whole words in a column. -/
private def wordParity (lanes : Array UInt64) (x : ℕ) : UInt64 :=
  lanes.getD x 0 ^^^ lanes.getD (x + 5) 0 ^^^ lanes.getD (x + 10) 0 ^^^
    lanes.getD (x + 15) 0 ^^^ lanes.getD (x + 20) 0

/-- The named fields of the word permutation's θ agree with the column formula. -/
private theorem theta_lane (lanes : Array UInt64) (l : Fin 25) :
    (State.ofArray lanes).theta.toArray.getD l.val 0 =
      lanes.getD l.val 0 ^^^ (wordParity lanes ((l.val % 5 + 4) % 5) ^^^
        State.rotl (wordParity lanes ((l.val % 5 + 1) % 5)) 1) := by
  fin_cases l <;> rfl

/-- Inverting π identifies the source and the rotation of each output lane. -/
private theorem rhoPi_lane (A : State) (l : Fin 25) :
    A.rho.pi.toArray.getD l.val 0 =
      State.rotl (A.toArray.getD (piInv l).val 0) (rho (piInv l)).toUInt64 := by
  fin_cases l <;> rfl

/-- The three words for χ are consecutive, wrapping at row boundaries. -/
private theorem chi_lane (A : State) (l : Fin 25) :
    A.chi.toArray.getD l.val 0 =
      A.toArray.getD l.val 0 ^^^
        (~~~(A.toArray.getD ((l.val % 5 + 1) % 5 + 5 * (l.val / 5)) 0) &&&
          A.toArray.getD ((l.val % 5 + 2) % 5 + 5 * (l.val / 5)) 0) := by
  fin_cases l <;> rfl

/-- The round constant changes just the first word. -/
private theorem iota_lane (A : State) (rc : UInt64) (l : Fin 25) :
    (State.iota rc A).toArray.getD l.val 0 =
      if l.val = 0 then A.toArray.getD l.val 0 ^^^ rc else A.toArray.getD l.val 0 := by
  fin_cases l <;> rfl

/-- A single word bit, interpreted in the prime field. -/
private def wordBit (x : UInt64) (z : ℕ) : ZMod 2 :=
  if x.toNat.testBit z then 1 else 0

/-- XOR is addition on each bit. -/
private theorem wordBit_xor (x y : UInt64) (z : ℕ) :
    wordBit (x ^^^ y) z = wordBit x z + wordBit y z := by
  unfold wordBit
  rw [UInt64.toNat_xor, Nat.testBit_xor]
  cases x.toNat.testBit z <;> cases y.toNat.testBit z <;> decide

/-- The masked word product in χ is multiplication by the complemented bit. -/
private theorem wordBit_mask (x y : UInt64) (z : ℕ) (hz : z < 64) :
    wordBit (~~~x &&& y) z = (1 + wordBit x z) * wordBit y z := by
  unfold wordBit
  rw [UInt64.toNat_and, Nat.testBit_and, ← UInt64.toNat_toBitVec (~~~x), UInt64.toBitVec_not,
    BitVec.testBit_toNat, BitVec.getLsbD_not, ← BitVec.testBit_toNat, UInt64.toNat_toBitVec,
    decide_eq_true hz]
  cases x.toNat.testBit z <;> cases y.toNat.testBit z <;> decide

/-- Rotation reads from the inverse shift, including the shift-zero case where UInt64
reduces both shift counts modulo 64. -/
private theorem wordBit_rotl (x : UInt64) (n z : ℕ) (hn : n < 64) (hz : z < 64) :
    wordBit (State.rotl x n.toUInt64) z = wordBit x ((z + 64 - n) % 64) := by
  have hn' : n.toUInt64.toNat = n := by
    rw [Nat.toUInt64_eq, UInt64.toNat_ofNat', Nat.mod_eq_of_lt (by omega)]
  have hsub : (64 - n.toUInt64).toNat = 64 - n := by
    rw [UInt64.toNat_sub_of_le _ _ (by
      change n.toUInt64.toNat ≤ 64
      omega), hn']
    rfl
  unfold wordBit State.rotl
  rw [UInt64.toNat_or, Nat.testBit_or, UInt64.toNat_shiftLeft, UInt64.toNat_shiftRight,
    hn', hsub, Nat.mod_eq_of_lt hn, Nat.testBit_mod_two_pow, Nat.testBit_shiftLeft,
    Nat.testBit_shiftRight, decide_eq_true hz, Bool.true_and]
  by_cases hzero : n = 0
  · subst n
    simp [Nat.mod_eq_of_lt hz]
  rw [Nat.mod_eq_of_lt (by omega : 64 - n < 64)]
  by_cases h : z ≥ n
  · have high : x.toNat.testBit (64 - n + z) = false :=
      Nat.testBit_lt_two_pow (lt_of_lt_of_le x.toNat_lt
        (Nat.pow_le_pow_right (by decide) (by omega)))
    rw [decide_eq_true h, Bool.true_and, high, Bool.or_false,
      show (z + 64 - n) % 64 = z - n by omega]
  · rw [decide_eq_false h, Bool.false_and, Bool.false_or,
      show (z + 64 - n) % 64 = 64 - n + z by omega]

/-- In a valid lane, a cell normalizes just the bit index. -/
private theorem cell_ofLanes (lanes : Array UInt64) (l z : ℕ) (hl : l < 25) :
    cell (ofLanes lanes) l z = wordBit (lanes.getD l 0) (z % 64) := by
  unfold cell ofLanes wordBit
  dsimp only
  rw [show (64 * l + z % 64) % 1600 / 64 = l by omega,
    show (64 * l + z % 64) % 1600 % 64 = z % 64 by omega]

/-- Column parity commutes with reading a bit. -/
private theorem parity_ofLanes (lanes : Array UInt64) (x z : ℕ) (hx : x < 5) :
    parity (ofLanes lanes) x z = wordBit (wordParity lanes x) (z % 64) := by
  simp (disch := omega) only [parity, wordParity, wordBit_xor, cell_ofLanes]

/-- The three linear steps of a word round read back as the linear bit map. -/
private theorem linear_ofLanes (lanes : Array UInt64) :
    linear (ofLanes lanes) = ofLanes (State.ofArray lanes).theta.rho.pi.toArray := by
  funext j
  let l := piInv (laneAt j)
  let z := (j.val % 64 + 64 - rho l) % 64
  change cell (ofLanes lanes) l.val z + thetaEffect (ofLanes lanes) (l.val % 5) z =
    wordBit ((State.ofArray lanes).theta.rho.pi.toArray.getD (laneAt j).val 0) (j.val % 64)
  rw [rhoPi_lane, wordBit_rotl _ _ _ (rho_lt _) (by omega), theta_lane, wordBit_xor,
    wordBit_xor, show (1 : UInt64) = (1 : ℕ).toUInt64 by rfl,
    wordBit_rotl _ 1 _ (by decide) (by omega)]
  have hz : z < 64 := Nat.mod_lt _ (by decide)
  rw [thetaEffect, parity_ofLanes _ _ _ (by omega), parity_ofLanes _ _ _ (by omega),
    cell_ofLanes _ _ _ l.isLt, Nat.mod_eq_of_lt hz]
  rw [show z + 64 - 1 = z + 63 by omega]

/-- A horizontal shift selects the corresponding word in the same row. -/
private theorem ofLanes_along (lanes : Array UInt64) (j : Fin 1600) (k : ℕ) :
    ofLanes lanes (along j k) =
      wordBit (lanes.getD (((laneAt j).val % 5 + k) % 5 + 5 * ((laneAt j).val / 5)) 0)
        (j.val % 64) := by
  let l := ((laneAt j).val % 5 + k) % 5 + 5 * ((laneAt j).val / 5)
  change wordBit (lanes.getD ((64 * l + j.val % 64) / 64) 0) ((64 * l + j.val % 64) % 64) = _
  rw [show (64 * l + j.val % 64) / 64 = l by omega,
    show (64 * l + j.val % 64) % 64 = j.val % 64 by omega]

/-- The word and bit versions of the nonlinear step agree. -/
private theorem chi_ofLanes (A : State) : chi (ofLanes A.toArray) = ofLanes A.chi.toArray := by
  funext j
  change chi (ofLanes A.toArray) j = wordBit (A.chi.toArray.getD (laneAt j).val 0) (j.val % 64)
  rw [chi, ofLanes_along, ofLanes_along, chi_lane, wordBit_xor, wordBit_mask _ _ _ (by omega)]
  rfl

/-- Reading ι as bits restricts the round constant to the first 64 positions. -/
private theorem iota_ofLanes (A : State) (r : ℕ) (j : Fin 1600) :
    ofLanes A.toArray j + iota r j = ofLanes (State.iota (roundConstant r) A).toArray j := by
  change _ = wordBit ((State.iota (roundConstant r) A).toArray.getD (laneAt j).val 0) (j.val % 64)
  rw [iota_lane]
  by_cases h : j.val < 64
  · rw [ite_eq_left (show (laneAt j).val = 0 from Nat.div_eq_of_lt h), wordBit_xor,
      Nat.mod_eq_of_lt h]
    simp [ofLanes, iota, h, wordBit, Nat.mod_eq_of_lt h, laneAt]
  · rw [ite_eq_right (show (laneAt j).val ≠ 0 by unfold laneAt; dsimp; omega)]
    simp [iota, h, ofLanes, wordBit, laneAt]

/-- Round `r` on the bits of an array of lanes is the bits of the VCVio round with constant
`roundConstant r`. Both sides read a missing lane as zero and ignore lanes past 24, as
`VCVio.Algorithms.Keccak.round_eq_toArray_round` shows for VCVio. The Rust round is
`crates/binary-jolt-keccak-gkr/src/round_state.rs::forward`. -/
theorem round_ofLanes (lanes : Array UInt64) (r : ℕ) :
    round r (ofLanes lanes) =
      ofLanes (VCVio.Algorithms.Keccak.round lanes (roundConstant r)) := by
  rw [VCVio.Algorithms.Keccak.round_eq_toArray_round, State.round]
  funext j
  rw [round, roundCore, linear_ofLanes, chi_ofLanes, iota_ofLanes]

/-- A stored state reads back as the state. Rust keeps the state between rounds in the same
way (`crates/binary-jolt-keccak-gkr/src/round_state.rs::forward`). -/
theorem materialize_eq (s : BitState) : materialize s = s := by
  funext j
  simp [materialize]

/-- Reading bits commutes with folding the word rounds over any list of round numbers. -/
theorem fold_round_ofLanes (rs : List ℕ) (lanes : Array UInt64) :
    rs.foldl (fun state r => materialize (round r state)) (ofLanes lanes) =
      ofLanes (rs.foldl (fun s r =>
        VCVio.Algorithms.Keccak.round s VCVio.Algorithms.Keccak.roundConstants[r]!) lanes) := by
  induction rs generalizing lanes with
  | nil => rfl
  | cons r rs ih =>
    rw [List.foldl_cons, materialize_eq, round_ofLanes, ih, List.foldl_cons,
      Array.getElem!_eq_getD]
    rfl

/-- The 24 rounds from round 0 on the bits of an array of lanes are the bits of
`VCVio.Algorithms.Keccak.f1600`, for an array of any size. The Rust rounds are
`crates/binary-jolt-keccak-gkr/src/round_state.rs::forward`. -/
theorem rounds_ofLanes (lanes : Array UInt64) :
    rounds 0 24 (ofLanes lanes) = ofLanes (VCVio.Algorithms.Keccak.f1600 lanes) := by
  rw [rounds, fold_round_ofLanes, VCVio.Algorithms.Keccak.f1600,
    show List.range 24 = List.range' 0 24 by decide]

/-- Running `count` rounds and then `more` rounds is running `count + more` rounds
(`crates/binary-jolt-keccak-gkr/src/round_state.rs::forward`). -/
theorem rounds_add (first count more : ℕ) (s : BitState) :
    rounds (first + count) more (rounds first count s) = rounds first (count + more) s := by
  simp only [rounds, ← List.foldl_append, List.range'_append_1]

end BinaryJoltQed.Piop.Keccak
