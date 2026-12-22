import BinaryJoltQed.Spec.Proofs.Frontier
import Batteries.Tactic.OpenPrivate

/-!
# Choosing a prime and schedule when M records share one block of slots

Under the layout bounds, the verifier can choose a prime and a feasible schedule for the
shared layout.
-/

namespace BinaryJoltQed.Spec

open Piop.Integer hiding choosePrime
open Piop.Integer.Records (MLayout Block)
open private frontier checkedSchedule levelChains scaledWork levelWork auxiliaryCost
  primeCost scheduleCost ScheduleCost.reservation samplerCharge choosePrime projectionBits primeSites
  frontProducts sparseCost layoutClasses Candidate Candidate.plan priceSchedule bestSchedule
  from BinaryJoltQed.Spec.Defs.Plan

/-- At these dimensions every choice of prime source passes the grind checks. -/
private theorem primeValid {layout : MLayout} (bound : layout.logBound ≤ 128)
    (slots : layout.logSlots ≤ 27) (rank : Fin 12) (prime : BitzPrime) :
      let (low, projection) := match prime with
        | .fixed => (fixedPrimeAt rank, 0)
        | .sampled choice => (modulusLowAt rank choice, projectionBits layout rank choice)
      projection ≤ 22 ∧ (primeSites layout).all (fun (loss, count) =>
        decide (count = 0 ∨ loss * 2 ^ (128 - 22 : ℕ) ≤ low)) = true := by
    have sites (low : ℕ) (hl : 2 ^ 114 ≤ low) :
        (primeSites layout).all (fun (loss, count) =>
          decide (count = 0 ∨ loss * 2 ^ (128 - 22 : ℕ) ≤ low)) = true := by
      simp only [primeSites, List.all_cons, List.all_nil, Bool.and_eq_true, decide_eq_true_eq]
      have big : (layout.logSlots + (if 1 < layout.equationCount then 1 else 0)) *
          2 ^ (128 - 22 : ℕ) ≤ low := by
        apply le_trans _ hl
        split <;> omega
      exact ⟨Or.inr big, Or.inr (le_trans (by decide) hl), Or.inr (le_trans (by decide) hl),
        Or.inr (le_trans (by decide) hl), trivial⟩
    cases prime with
    | fixed => exact ⟨by decide, sites _ ((by decide +kernel :
        ∀ r : Fin 12, 2 ^ 114 ≤ fixedPrimeAt r) rank)⟩
    | sampled c => exact ⟨projectionLimit bound rank c, sites _ ((by decide +kernel :
        ∀ r : Fin 12, ∀ i : Fin 5, 2 ^ 114 ≤ modulusLowAt r i) rank c)⟩

/-- Price comparisons may return any prime source without endangering feasibility. -/
private theorem primeExists {layout : MLayout} (bound : layout.logBound ≤ 128)
    (slots : layout.logSlots ≤ 27) (rank : Fin 12) :
    ∃ prime, choosePrime layout rank = some prime := by
  -- A concrete rank lets the kernel reduce the fixed-prime table lookup before the logarithm.
  have valid := primeValid bound slots rank
  fin_cases rank
  all_goals
    unfold choosePrime
    extract_lets cost prime
    clear_value prime
    have ok := valid prime
    refine ⟨prime, ?_⟩
    cases prime <;> dsimp only at ok ⊢ <;> exact ite_eq_left ok

/-- Bounds on the census-dependent terms of the shared schedule price. -/
structure PriceBounds (layout : MLayout) : Prop where
  bits : 7 ≤ layout.logBits ∧ layout.logBits ≤ 36
  slots : layout.logSlots ≤ 27
  defect : layout.logBound ≤ 128
  equations :
    ((layoutClasses layout).map fun opcode => opcode.integerClass.equations.length).sum ≤ 52
  products : frontProducts layout ≤ 4000
  late : (sparseCost layout).1 ≤ 300 ∧ (sparseCost layout).2 ≤ 50

/-- Substituting the census bounds can only increase the computed reservation. -/
private theorem costBound {layout : MLayout} (limits : PriceBounds layout)
    (chain : ExponentSchedule layout.logBits) :
    ScheduleCost.reservation (scheduleCost layout chain) ≤ reservationBound chain := by
  have slots := limits.slots
  have eq := limits.equations
  have prod := limits.products
  have late := limits.late
  have derived := List.length_filter_le (fun i : ℕ => i != 0)
    ((List.range chain.layerCount).map chain.parentVars)
  rw [List.length_map, List.length_range] at derived
  simp only [scheduleCost, reservationBound, scaledWork]
  split_ifs <;> omega

/-- The least-cost candidate exists whenever one frontier word is feasible. -/
theorem scheduleExists {layout : MLayout} (limits : PriceBounds layout) (kind : BitzLayout) :
    ∃ plan, bestSchedule kind layout = some plan := by
  obtain ⟨chain, member, cheap⟩ := affordableChain limits.bits.1 limits.bits.2
  simp only [affordable, Bool.and_eq_true, decide_eq_true_eq] at cheap
  obtain ⟨⟨⟨pos, small, cap⟩, aux⟩, work⟩ := cheap
  let rank : Fin 12 := ⟨chain.maxRowLog - 1, small⟩
  obtain ⟨prime, primeOk⟩ := primeExists limits.defect limits.slots rank
  obtain ⟨⟨rate, closing, symbols⟩, auxOk⟩ := Option.isSome_iff_exists.mp aux
  have charge : samplerCharge rank prime ≤ 22500 := by
    cases prime with
    | fixed => exact Nat.zero_le _
    | sampled i => exact (by decide +kernel :
        ∀ r : Fin 12, ∀ j : Fin 5, samplerCharge r (.sampled j) ≤ 22500) rank i
  have budget := (Nat.add_le_add (costBound limits chain) charge).trans work
  have priced : (priceSchedule kind layout chain).isSome := by
    simp only [priceSchedule, guard, pos, cap, and_self, small, ↓reduceDIte, ↓reduceIte, Option.bind_eq_bind,
      Option.pure_def, Option.bind_some, show (⟨_, small⟩ : Fin 12) = rank from rfl,
      primeOk, auxOk, budget, Option.isSome_some]
  obtain ⟨candidate, hc⟩ := Option.isSome_iff_exists.mp priced
  unfold bestSchedule
  suffices ∀ l : List _, candidate ∈ l → ∃ plan, l.head?.map Candidate.plan = some plan from
    this _ (List.mem_mergeSort.mpr (List.mem_filterMap.mpr ⟨chain, member, hc⟩))
  intro l h
  cases l
  · contradiction
  · exact ⟨_, rfl⟩

end BinaryJoltQed.Spec
