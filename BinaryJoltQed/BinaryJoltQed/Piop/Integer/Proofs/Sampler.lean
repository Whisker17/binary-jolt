import BinaryJoltQed.Piop.Integer.Proofs.Sampler.Estimates
import BinaryJoltQed.Piop.Integer.Proofs.Sampler.Run
import BinaryJoltQed.Piop.Integer.Statements

/-!
# Proofs of the prime sampler and number-theory statements

This file proves the statements in `Piop/Integer/Statements.lean` about Rust's prime sampler,
the wide-draw atom, the prime factors of a nonzero residual and the lift of the equations.

## Main statements

* `drawPrime_hit_le`: `DrawPrimeHitLe`.
* `drawPrime_composite_le`: `DrawPrimeCompositeLe`.
* `drawPrime_rangeAbort_le`: `DrawPrimeRangeAbortLe`.
* `drawPrime_candidateAbort_le`: `DrawPrimeCandidateAbortLe`.
* `drawPrime_capAbort_le`: `DrawPrimeCapAbortLe`.
* `drawPrime_workAbort_free`: `DrawPrimeWorkAbortFree`.
* `drawPrime_mem_interval`: `DrawPrimeInInterval`.
* `sampledPrime_dominated_by_ideal`: `SampledPrimeDominatedByIdeal`.
* `decodeWide_atom_le`: `DecodeWideAtomLe`.
* `nonzero_residual_primeFactors_le`: `NonzeroResidualPrimeFactorsLe`.
* `idealPrime_dvd_le`: `IdealPrimeDividesLe`.
* `modularEquations_lift_of_large`: `ModularEquationsLiftOfLarge`.
* `primeAbortProbability_split`: `PrimeAbortProbabilitySplit`.
* `drawPrimeWithUse_agrees`: `DrawPrimeWithUseAgrees`.
* `drawPrime_reads_prefix`: `DrawPrimeReadsPrefix`.
-/

namespace BinaryJoltQed.Piop.Integer

open Sampling Finset OracleComp
open scoped Classical ENNReal

/-- The denominator of the ideal draw is at least the published count. -/
private lemma count_lower (i : SamplingInterval) :
    (i.primeCountLower : ℝ≥0∞) ≤ Fintype.card (AllowedPrime i) := by
  rw [allowed_card]
  exact Nat.cast_le.mpr i.prime_count_lower_le

/-- The quotient uniquely identifies a draw once the residue is fixed. -/
private lemma residue_count {N q : ℕ} (z : ZMod q) :
    (univ.filter fun a : Fin N => (a.val : ZMod q) = z).card ≤ N / q + 1 := by
  rw [← card_range (N / q + 1)]
  apply card_le_card_of_injOn (fun a => a.val / q)
  · exact fun a _ => mem_range.mpr (Nat.lt_succ_of_le (Nat.div_le_div_right a.isLt.le))
  · intro a ha b hb he
    have hmod := (ZMod.natCast_eq_natCast_iff _ _ q).mp
      ((mem_filter.mp ha).2.trans (mem_filter.mp hb).2.symm)
    change a.val % q = b.val % q at hmod
    dsimp only at he
    apply Fin.ext
    rw [← Nat.mod_add_div a.val q, ← Nat.mod_add_div b.val q, hmod, he]

/-- Dividing the rounded quotient count by the draw space costs one extra atom. -/
private lemma rounded_ratio {N q : ℕ} (hN : 0 < N) (hq : 0 < q) :
    ((N / q + 1 : ℕ) : ℝ) / N ≤ (q : ℝ)⁻¹ + (N : ℝ)⁻¹ := by
  have h : ((N / q : ℕ) : ℝ) * q ≤ N := by exact_mod_cast Nat.div_mul_le_self N q
  rw [Nat.cast_add, Nat.cast_one]
  field_simp
  linarith

/-- Rust's sampler returns a prime of a set $B$ with probability at most $|B|/P_{\mathrm{lower}}$. -/
theorem drawPrime_hit_le : DrawPrimeHitLe := by
  intro i w primes
  apply le_trans (b := Pr{let q ← $ᵗ AllowedPrime i}[q.val ∈ primes])
  · apply (ENNReal.toReal_le_toReal (prEvent_ne_top _) (prEvent_ne_top _)).mp
    exact ideal_bound i w (↑primes)
  rw [SampleableType.prEvent_uniformSample]
  refine ENNReal.div_le_div (Nat.cast_le.mpr ?_) (count_lower i)
  exact card_le_card_of_injOn (fun q => q.val) (fun _ h => (mem_filter.mp h).2)
    (fun _ _ _ _ => Subtype.ext)

/-- Rust's sampler returns a composite with probability at most $2^{-128}$. -/
theorem drawPrime_composite_le : DrawPrimeCompositeLe := by
  intro i w
  apply (ENNReal.toReal_le_toReal (prEvent_ne_top _) (by simp)).mp
  refine (composite_bound i w).trans ?_
  norm_num

/-- The range-attempt cap aborts with probability at most $4096 \cdot 71 \cdot 2^{-256}$. -/
theorem drawPrime_rangeAbort_le : DrawPrimeRangeAbortLe := by
  intro i w
  apply (ENNReal.toReal_le_toReal (prEvent_ne_top _)
    (ENNReal.mul_ne_top (ENNReal.mul_ne_top (by simp) (by simp)) (by simp))).mp
  refine (range_bound i w).trans ?_
  norm_num

/-- The candidate cap aborts with probability at most $(44/45)^{4096}$ for a dense interval. -/
theorem drawPrime_candidateAbort_le : DrawPrimeCandidateAbortLe := by
  intro i w hd
  apply (ENNReal.toReal_le_toReal (prEvent_ne_top _) (by finiteness)).mp
  simp only [ENNReal.toReal_pow, ENNReal.toReal_div, ENNReal.toReal_ofNat]
  exact candidate_bound i w hd

/-- The three caps together abort with probability at most $2^{-128}$ for a dense interval. -/
theorem drawPrime_capAbort_le : DrawPrimeCapAbortLe := by
  exact caps

/-- A work meter with the worst-case allowance never aborts. -/
theorem drawPrime_workAbort_free : DrawPrimeWorkAbortFree := by
  intro i w hw r
  have spec := run_spec i w r
  unfold drawPrime
  generalize runSampler i w r = z at *
  obtain ⟨res, y⟩ := z
  cases res with
  | ok => simp
  | error e => exact fun h => spec hw (Except.error.inj h)

/-- Rust's sampler returns an odd value of the interval. -/
theorem drawPrime_mem_interval : DrawPrimeInInterval := by
  intro i w r n hn
  have spec := run_spec i w r
  unfold drawPrime at hn
  generalize runSampler i w r = z at *
  obtain ⟨res, y⟩ := z
  cases res with
  | error => contradiction
  | ok a =>
    obtain rfl := Except.ok.inj hn
    exact spec.1

/-- Rust's sampler is dominated by the ideal sampler on primes. -/
theorem sampledPrime_dominated_by_ideal : SampledPrimeDominatedByIdeal := by
  intro i w s
  apply (ENNReal.toReal_le_toReal (prEvent_ne_top _) (prEvent_ne_top _)).mp
  exact ideal_bound i w s

/-- A wide draw reduced modulo $q$ takes a given value with probability at most $1/q + 2^{-320}$. -/
theorem decodeWide_atom_le : DecodeWideAtomLe := by
  intro q z hq
  apply (ENNReal.toReal_le_toReal (prEvent_ne_top _) (by simp [hq.ne'])).mp
  rw [SampleableType.prEvent_uniformSample, ENNReal.toReal_add (by simp [hq.ne']) (by simp)]
  simp only [WideDraw, Fintype.card_fin, ENNReal.toReal_div, ENNReal.toReal_natCast,
    ENNReal.toReal_inv, ENNReal.toReal_pow, ENNReal.toReal_ofNat]
  have h := rounded_ratio (N := 2^320) (by positivity) hq
  rw [Nat.cast_pow, Nat.cast_ofNat] at h
  rw [Nat.cast_pow, Nat.cast_ofNat]
  exact le_trans (div_le_div_of_nonneg_right
    (Nat.cast_le.mpr (residue_count (N := 2^320) z)) (show (0 : ℝ) ≤ 2^320 by positivity)) h

/-- A nonzero residual below $2^D$ has at most `primeFactorCap` prime factors at least $L$. -/
theorem nonzero_residual_primeFactors_le : NonzeroResidualPrimeFactorsLe := by
  intro low D r hl hr hbound
  let S := r.natAbs.primeFactors.filter (low ≤ ·)
  have hprod : (∏ p ∈ S, p) ∣ r.natAbs :=
    (prod_dvd_prod_of_subset S r.natAbs.primeFactors id (filter_subset _ _)).trans
      (Nat.prod_primeFactors_dvd _)
  have hsize : r.natAbs < 2^D := by
    rw [← Int.natCast_natAbs] at hbound
    exact_mod_cast hbound
  have hpow : low ^ S.card < 2^D := by
    refine lt_of_le_of_lt ?_ ((Nat.le_of_dvd (Int.natAbs_pos.mpr hr) hprod).trans_lt hsize)
    rw [← prod_const]
    exact prod_le_prod fun p hp => (mem_filter.mp hp).2
  have htwo := (Nat.pow_le_pow_left hl S.card).trans_lt hpow
  exact Nat.le_findGreatest (Nat.le_of_lt ((Nat.pow_lt_pow_iff_right (by decide : 1 < 2)).mp htwo)) hpow

/-- A uniform prime of the interval divides a nonzero residual with probability at most $k/P_{\mathrm{lower}}$. -/
theorem idealPrime_dvd_le : IdealPrimeDividesLe := by
  intro i D r hr hb
  rw [SampleableType.prEvent_uniformSample]
  refine ENNReal.div_le_div (Nat.cast_le.mpr ?_) (count_lower i)
  have := i.low_ge
  refine le_trans ?_ (nonzero_residual_primeFactors_le i.low D r (by omega) hr hb)
  apply card_le_card_of_injOn (fun q => q.val) _ (fun _ _ _ _ => Subtype.ext)
  intro q hq
  refine mem_filter.mpr ⟨Nat.mem_primeFactors.mpr ⟨q.property.1, ?_,
    (Int.natAbs_pos.mpr hr).ne'⟩, q.property.2.1⟩
  simpa using Int.natAbs_dvd_natAbs.mpr (mem_filter.mp hq).2

/-- The equations modulo $q \ge 2^D$ hold over the integers. -/
theorem modularEquations_lift_of_large : ModularEquationsLiftOfLarge := by
  intro system q bits hq hmod e j
  have hd := (ZMod.intCast_zmod_eq_zero_iff_dvd _ _).mp (hmod e j)
  have hs : |system.residual bits e j| < 2 ^ system.logBound := system.residual_lt bits e j
  rw [← Int.natCast_natAbs] at hs
  have hlt : (system.residual bits e j).natAbs < 2 ^ system.logBound := by exact_mod_cast hs
  by_contra h
  apply (hlt.trans_le hq).not_ge
  exact Nat.le_of_dvd (Int.natAbs_pos.mpr h) (by simpa using Int.natAbs_dvd_natAbs.mpr hd)

/-- The abort probability of a sampled source is the cap abort probability plus the work abort probability. -/
theorem primeAbortProbability_split : PrimeAbortProbabilitySplit := by
  intro i w
  let cap := fun r => drawPrime i w r = .error .rangeAttempts ∨
    drawPrime i w r = .error .rawDraws ∨ drawPrime i w r = .error .candidates
  let meter := fun r => drawPrime i w r = .error .work
  let abort := fun r => (drawPrime i w r).toOption.isNone = true
  have partition : univ.filter abort = univ.filter cap ∪ univ.filter meter := by
    ext r
    simp only [mem_filter, mem_univ, true_and, mem_union, abort, cap, meter]
    cases drawPrime i w r with
    | ok => simp [Except.toOption]
    | error e => cases e <;> simp [Except.toOption]
  have disj : Disjoint (univ.filter cap) (univ.filter meter) := by
    refine disjoint_filter.mpr fun r _ hc hw => ?_
    simp [cap, show drawPrime i w r = .error .work from hw] at hc
  change Pr{let r ← $ᵗ RawDraws}[abort r] =
    Pr{let r ← $ᵗ RawDraws}[cap r] + Pr{let r ← $ᵗ RawDraws}[meter r]
  rw [SampleableType.prEvent_uniformSample, SampleableType.prEvent_uniformSample,
    SampleableType.prEvent_uniformSample, partition, card_union_of_disjoint disj,
    Nat.cast_add, ENNReal.add_div]

/-- `drawPrimeWithUse` is `drawPrime` with the number of raw draws it read. -/
theorem drawPrimeWithUse_agrees : DrawPrimeWithUseAgrees := by
  intro i w r
  have spec := run_spec i w r
  unfold drawPrime drawPrimeWithUse
  generalize runSampler i w r = z at *
  obtain ⟨res, y⟩ := z
  cases res with
  | error => exact ⟨rfl, fun _ _ h => by contradiction⟩
  | ok n =>
    refine ⟨rfl, fun q k hk => ?_⟩
    change (Except.ok (n, y.drawsUsed) : Except SamplerAbort _) = .ok (q, k) at hk
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Except.ok.inj hk)
    exact spec.2

/-- The sampler reads only the prefix of raw draws it uses. -/
theorem drawPrime_reads_prefix : DrawPrimeReadsPrefix := by
  intro i w r padding n k hk
  have used : (runSampler i w r).2.drawsUsed = k := by
    unfold drawPrimeWithUse at hk
    generalize runSampler i w r = z at *
    obtain ⟨res, y⟩ := z
    cases res with
    | error => contradiction
    | ok q =>
      change (Except.ok (q, y.drawsUsed) : Except SamplerAbort _) = .ok (n, k) at hk
      exact (Prod.mk.inj (Except.ok.inj hk)).2
  unfold drawPrimeWithUse
  rw [runSampler_eq_of_prefix i w r _]
  · exact hk
  intro j hj
  rw [used] at hj
  have hlen : j.val < ((List.ofFn r).take k).length := by simp [hj, j.isLt]
  simp [padRawDraws, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hlen]

end BinaryJoltQed.Piop.Integer
