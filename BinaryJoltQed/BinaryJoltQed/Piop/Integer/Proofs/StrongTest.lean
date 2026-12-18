import BinaryJoltQed.Piop.Integer.Proofs.Sieve
import BinaryJoltQed.Piop.Integer.Proofs.Tape
import Mathlib.RingTheory.ZMod.UnitsCyclic
import Mathlib.NumberTheory.CarmichaelNumber

/-! # The strong-liar bound after trial division

Choose the last squaring level where some base reaches minus one. At that level
all passing bases map to one of two signs. The power map on units has at least
eight images, by counting independently on coprime factors.
-/

namespace BinaryJoltQed.Piop.Integer.StrongTest

open Finset

/-- The image of the power map on the units modulo a positive integer. -/
private abbrev Powers (n e : ℕ) := (powMonoidHom (α := (ZMod n)ˣ) e).range

/-- Each unit raised to the exponent times the image size is trivial. -/
private lemma power_card {n : ℕ} [NeZero n] (e : ℕ) (u : (ZMod n)ˣ) :
    u ^ (e * Nat.card (Powers n e)) = 1 := by
  rw [pow_mul]
  let x : Powers n e := ⟨u ^ e, u, rfl⟩
  exact congrArg Subtype.val (pow_card_eq_one' (x := x))

/-- CRT lets the two power residues vary independently. -/
private lemma crt_bound {a b : ℕ} [NeZero a] [NeZero b] (h : a.Coprime b) (e : ℕ) :
    Nat.card (Powers a e) * Nat.card (Powers b e) ≤ Nat.card (Powers (a*b) e) := by
  let f := (Units.mapEquiv (ZMod.chineseRemainder h).toMulEquiv).trans MulEquiv.prodUnits
  have pair (x : Powers (a*b) e) :
      (f x.val).1 ∈ Powers a e ∧ (f x.val).2 ∈ Powers b e := by
    obtain ⟨u, hu⟩ := x.property
    rw [← hu, powMonoidHom_apply, map_pow]
    exact ⟨⟨(f u).1, rfl⟩, ⟨(f u).2, rfl⟩⟩
  rw [← Nat.card_prod]
  apply Nat.card_le_card_of_surjective (fun x : Powers (a*b) e =>
    ((⟨(f x.val).1, (pair x).1⟩, ⟨(f x.val).2, (pair x).2⟩) : Powers a e × Powers b e))
  rintro ⟨⟨_, u, rfl⟩, ⟨_, v, rfl⟩⟩
  refine ⟨⟨(f.symm (u, v))^e, f.symm (u, v), rfl⟩, ?_⟩
  apply Prod.ext <;> apply Subtype.ext <;> simp [map_pow]

/-- A minus-one power forces even image size on every nontrivial odd divisor. -/
private lemma even_image {n e : ℕ} (neg : ∃ x : ZMod n, x ^ e = -1) (he : e ≠ 0)
    {m : ℕ} (hm : 2 < m) (hd : m ∣ n) : 2 ∣ Nat.card (Powers m e) := by
  let : NeZero m := ⟨by omega⟩
  obtain ⟨x, hx⟩ := neg
  let y := ZMod.castHom hd (ZMod m) x
  have hy : y ^ e = -1 := by simp only [y, ← map_pow, hx, map_neg, map_one]
  have hu : IsUnit y := (isUnit_pow_iff he).mp (by rw [hy]; exact isUnit_one.neg)
  have eq := congrArg Units.val (power_card e hu.unit)
  rw [Units.val_pow_eq_pow_val, IsUnit.unit_spec, Units.val_one, pow_mul, hy,
    neg_one_pow_eq_ite] at eq
  rw [← even_iff_two_dvd]
  by_contra ho
  rw [ite_eq_right ho, ZMod.neg_one_eq_one_iff] at eq
  omega

/-- A repeated prime factor contributes at least that prime to the image size. -/
private lemma repeated_factor_image {n e p : ℕ} [NeZero n] (hp : p.Prime) (hl : 8 ≤ p)
    (hd : p*p ∣ n) (he : e ∣ n - 1) :
    8 ≤ Nat.card (Powers n e) := by
  let : NeZero (p^2) := ⟨pow_ne_zero _ hp.ne_zero⟩
  obtain ⟨u, hu⟩ := isCyclic_iff_exists_orderOf_eq_natCard.mp
    (ZMod.isCyclic_units_of_prime_pow p hp (by omega) 2)
  rw [Nat.card_eq_fintype_card, ZMod.card_units_eq_totient,
    Nat.totient_prime_pow_succ hp 1, pow_one] at hu
  obtain ⟨v, hv⟩ := ZMod.unitsMap_surjective (pow_two p ▸ hd : p^2 ∣ n) u
  have div : orderOf u ∣ e * Nat.card (Powers n e) := by
    apply orderOf_dvd_of_pow_eq_one
    rw [← hv, ← map_pow, power_card, map_one]
  rw [hu] at div
  have hpn := dvd_trans (dvd_mul_right p p) hd
  have hne : ¬ p ∣ e := fun h => hp.not_dvd_one
    ((Nat.dvd_sub_iff_right (Nat.one_le_iff_ne_zero.mpr (NeZero.ne n)) hpn).mp (h.trans he))
  exact hl.trans (Nat.le_of_dvd Nat.card_pos
    ((hp.dvd_mul.mp ((dvd_mul_right _ _).trans div)).resolve_left hne))

/-- For distinct primes the larger component cannot have only the two signs. -/
private lemma larger_prime_image {p q e : ℕ} (hp : p.Prime) (hq : q.Prime) (hlt : p < q)
    (he : e * 2 ∣ p * q - 1) (even : 2 ∣ Nat.card (Powers q e)) :
    4 ≤ Nat.card (Powers q e) := by
  let : Fact q.Prime := ⟨hq⟩
  have hpos : 0 < Nat.card (Powers q e) := Nat.card_pos
  by_contra! small
  have eq : Nat.card (Powers q e) = 2 := by omega
  obtain ⟨u, hu⟩ := isCyclic_iff_exists_orderOf_eq_natCard.mp (ZMod.isCyclic_units_prime hq)
  rw [Nat.card_eq_fintype_card, ZMod.card_units] at hu
  have h := orderOf_dvd_of_pow_eq_one (power_card e u)
  rw [eq, hu] at h
  have hd := h.trans he
  have split : p - 1 + (q - 1) * p = p * q - 1 := by
    have := hp.one_lt
    have := hq.one_lt
    have := Nat.mul_le_mul_left p hq.one_le
    rw [Nat.sub_mul, one_mul, Nat.mul_comm q p]
    omega
  rw [← split, Nat.dvd_add_left (dvd_mul_right _ _)] at hd
  have := Nat.le_of_dvd (Nat.sub_pos_of_lt hp.one_lt) hd
  have := hp.one_lt
  omega

/-- Split off the smallest prime and retain the strict gap needed to omit trivial bases. -/
private lemma split_composite {n : ℕ} (large : 2 < n) (hn : ¬n.Prime)
    (odd : Odd n) : ∃ p q, n = p*q ∧ p.Prime ∧ 2 < p ∧ p ≤ q ∧ n.totient ≤ n - 3 := by
  obtain ⟨q, hq⟩ := Nat.minFac_dvd n
  have hp := Nat.minFac_prime (show n ≠ 1 by omega)
  have hl : 2 < n.minFac := by
    have ho := Nat.odd_iff.mp (odd.of_dvd_nat (Nat.minFac_dvd n))
    have := hp.two_le
    omega
  have hq2 : 2 ≤ q := by
    have := (Nat.not_prime_iff_minFac_lt (by omega : 2 ≤ n)).mp hn
    by_contra! h
    have := Nat.mul_le_mul_left n.minFac (show q ≤ 1 by omega)
    omega
  have hle := Nat.minFac_le_of_dvd hq2 (show q ∣ n from ⟨_, hq.trans (Nat.mul_comm _ _)⟩)
  refine ⟨_, _, hq, hp, hl, hle, ?_⟩
  have hu := Nat.totient_lt q (by omega)
  conv => lhs; rw [hq]
  rcases Nat.coprime_or_dvd_of_prime hp q with hc | hd
  · rw [Nat.totient_mul hc]
    have := Nat.mul_le_mul (Nat.totient_le n.minFac) (show q.totient ≤ q-1 by omega)
    rw [Nat.mul_sub, Nat.mul_one] at this
    omega
  · rw [Nat.totient_mul_of_dvd hd]
    have := Nat.mul_le_mul_left n.minFac (show q.totient ≤ q-1 by omega)
    rw [Nat.mul_sub, Nat.mul_one] at this
    omega

/-- Eight distinct powers suffice to bound the proportion mapping to either sign. -/
private lemma eight_le_power_image {n e : ℕ} (large : 2 < n) (hn : ¬n.Prime)
    (odd : Odd n) (sieve : ¬ HasSmallPrimeFactor n) (he : e * 2 ∣ n-1)
    (neg : ∃ x : ZMod n, x ^ e = -1) : 8 ≤ Nat.card (Powers n e) := by
  let : NeZero n := ⟨by omega⟩
  have hpos := Nat.pos_of_dvd_of_pos he (by omega : 0 < n-1)
  have even := @even_image n e neg (by intro h; simp [h] at hpos)
  have two (m : ℕ) (hm : 2 < m) (hd : m ∣ n) : 2 ≤ Nat.card (Powers m e) := by
    let : NeZero m := ⟨by omega⟩
    exact Nat.le_of_dvd Nat.card_pos (even hm hd)
  by_cases hs : Squarefree n
  · obtain ⟨p, q, hnq, hp, hl, hle, _⟩ := split_composite large hn odd
    subst n
    have hc := Nat.coprime_of_squarefree_mul hs
    have hq : 2 < q := by omega
    let : NeZero p := ⟨hp.ne_zero⟩
    let : NeZero q := ⟨by omega⟩
    refine le_trans (b := 2 * 4) le_rfl ((Nat.mul_le_mul
      (two p hl (dvd_mul_right _ _)) ?_).trans (crt_bound hc e))
    by_cases prime : q.Prime
    · exact larger_prime_image hp prime (lt_of_le_of_ne hle ((Nat.coprime_primes hp prime).mp hc))
        he (even hq (dvd_mul_left _ _))
    obtain ⟨a, b, eq, _, ha, hab, _⟩ := split_composite hq prime (odd.of_dvd_nat (dvd_mul_left _ _))
    subst q
    let : NeZero a := ⟨by omega⟩
    let : NeZero b := ⟨by omega⟩
    have hd : a*b ∣ p*(a*b) := dvd_mul_left _ _
    exact (Nat.mul_le_mul (two a ha ((dvd_mul_right _ _).trans hd))
      (two b (by omega) ((dvd_mul_left _ _).trans hd))).trans
        (crt_bound (Nat.coprime_of_squarefree_mul (hs.squarefree_of_dvd hd)) e)
  · rw [Nat.squarefree_iff_prime_squarefree] at hs
    push Not at hs
    obtain ⟨p, hp, hd⟩ := hs
    refine repeated_factor_image hp ?_ hd ((dvd_mul_right _ _).trans he)
    by_contra! h
    exact sieve ⟨p, mem_range.mpr (by unfold trialDivisionBound; omega), hp,
      (dvd_mul_right _ _).trans hd⟩

/-- At the last possible minus-one level all earlier minus ones have squared to one. -/
private lemma last_negative_level {n : ℕ} (large : 2 < n) (odd : Odd n) :
    ∃ e, e * 2 ∣ n - 1 ∧ (∃ x : ZMod n, x ^ e = -1) ∧
      ∀ a, StrongProbablePrime n a → (a : ZMod n)^e = 1 ∨ (a : ZMod n)^e = -1 := by
  classical
  let s := (n-1).factorization 2
  let d := (n-1) / 2^s
  have hn : n - 1 ≠ 0 := by omega
  have hd : Odd d := by
    have h := Nat.not_dvd_ordCompl Nat.prime_two hn
    exact Nat.not_even_iff_odd.mp (mt even_iff_two_dvd.mp h)
  have hs : 0 < s := by
    apply Nat.Prime.factorization_pos_of_dvd Nat.prime_two hn
    have := Nat.odd_iff.mp odd
    omega
  let P := fun j => j < s ∧ ∃ x : ZMod n, x ^ (d * 2^j) = -1
  have h0 : P 0 := ⟨hs, -1, by simpa using hd.neg_one_pow (α := ZMod n)⟩
  let k := Nat.findGreatest P s
  obtain ⟨hk, hneg⟩ : P k := Nat.findGreatest_spec (Nat.zero_le s) h0
  refine ⟨d * 2^k, ?_, hneg, ?_⟩
  · rw [mul_assoc, ← pow_succ]
    exact (mul_dvd_mul_left d (pow_dvd_pow 2 hk)).trans (dvd_of_eq (Nat.div_mul_cancel
      ((Nat.prime_two.pow_dvd_iff_le_factorization hn).mpr le_rfl)))
  intro a ha
  rcases ha with ha | ⟨j, hj, ha⟩
  · exact Or.inl (by rw [pow_mul, ha, one_pow])
  have hle : j ≤ k := Nat.le_findGreatest hj.le (show P j from ⟨hj, a, ha⟩)
  rcases hle.eq_or_lt with rfl | hlt
  · exact Or.inr ha
  obtain ⟨l, hl⟩ := Nat.exists_eq_add_of_le hlt
  left
  rw [hl, pow_add, ← mul_assoc, pow_mul, pow_succ, ← mul_assoc, pow_mul, ha]
  simp

/-- Pair each marked element with every power image, retaining just its sign and translate. -/
private lemma count_two_fibers {G X : Type} [CommGroup G] [Finite G] [Finite X]
    (e : ℕ) (f : X → G) (inj : Function.Injective f) (b : G)
    (signs : ∀ x, f x ^ e = 1 ∨ f x ^ e = b) :
    Nat.card X * Nat.card (powMonoidHom (α := G) e).range ≤ 2 * Nat.card G := by
  classical
  let R := (powMonoidHom (α := G) e).range
  have pre : ∀ y : R, ∃ u : G, u^e = y.val := fun y => y.property
  choose g hg using pre
  rw [← Nat.card_prod, ← Nat.card_fin 2, ← Nat.card_prod]
  apply Nat.card_le_card_of_injective (fun z : X × R =>
    ((if f z.1 ^ e = 1 then 0 else 1 : Fin 2), f z.1 * g z.2))
  rintro ⟨x, u⟩ ⟨y, v⟩ eq
  obtain ⟨hs, hm⟩ := Prod.mk.inj eq
  have h : f x ^ e = f y ^ e := by
    dsimp only at hs
    rcases signs x with hx | hx <;> rcases signs y with hy | hy <;> simp_all
  have huv := congrArg (· ^ e) hm
  dsimp only at huv
  rw [mul_pow, mul_pow, h, hg, hg, mul_right_inj] at huv
  obtain rfl := Subtype.ext huv
  exact Prod.ext (inj (mul_right_cancel hm)) rfl

/-- At most a quarter of the sampled bases can pass for an odd composite surviving the sieve. -/
theorem quarter {n : ℕ} (large : 2 < n) (hn : ¬n.Prime)
    (odd : Odd n) (sieve : ¬ HasSmallPrimeFactor n) :
    4 * ((range (n-3)).filter fun v => StrongProbablePrime n (2+v)).card ≤ n-3 := by
  let : NeZero n := ⟨by omega⟩
  obtain ⟨e, he, neg, signs⟩ := last_negative_level large odd
  have hpos := Nat.pos_of_dvd_of_pos he (by omega : 0 < n-1)
  let S := (range (n-3)).filter fun v => StrongProbablePrime n (2+v)
  let base := fun v : S => ((2 + v.val : ℕ) : ZMod n)
  have hs (v : S) : base v ^ e = 1 ∨ base v ^ e = -1 :=
    signs _ (mem_filter.mp v.property).2
  have hu (v : S) : IsUnit (base v) := by
    apply (isUnit_pow_iff (show e ≠ 0 by intro h; simp [h] at hpos)).mp
    rcases hs v with h | h <;> rw [h] <;> simp
  let f := fun v => (hu v).unit
  have val (v : S) : (f v).val.val = 2 + v.val := by
    have h := mem_range.mp (mem_filter.mp v.property).1
    exact ZMod.val_natCast_of_lt (by omega)
  have inj : Function.Injective f := by
    intro v w h
    have := (val v).symm.trans ((congrArg (fun u : (ZMod n)ˣ => u.val.val) h).trans (val w))
    exact Subtype.ext (Nat.add_left_cancel this)
  have bound := count_two_fibers e f inj (-1) (by
    intro v
    simpa only [Units.ext_iff, Units.val_pow_eq_pow_val, Units.val_one, Units.coe_neg_one,
      f, IsUnit.unit_spec] using hs v)
  have total := (Nat.mul_le_mul_left (Nat.card S) (eight_le_power_image large hn odd sieve he neg)).trans bound
  rw [Nat.card_eq_fintype_card, Fintype.card_coe, Nat.card_eq_fintype_card,
    ZMod.card_units_eq_totient] at total
  obtain ⟨_, _, _, _, _, _, ht⟩ := split_composite large hn odd
  change 4 * S.card ≤ _
  omega

end BinaryJoltQed.Piop.Integer.StrongTest
