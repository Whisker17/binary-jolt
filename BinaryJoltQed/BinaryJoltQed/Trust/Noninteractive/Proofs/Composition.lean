import BinaryJoltQed.Trust.Noninteractive.Costs

/-! # Composition of simulation, binding and phase losses

A deterministic implication on supported cached traces suffices. We bound binding
failure and bad transitions in the same experiment, without conditioning on either.
-/

namespace BinaryJoltQed.Trust.Noninteractive

open OracleComp OracleSpec
open scoped ENNReal

/-- The three stage budgets add even when later calls depend on earlier answers. -/
theorem Game.program_bound {Public Request Error D K : Type}
    {digest : OracleSpec D} {other : OracleSpec K}
    {g : Game Public Request Error digest other} {A : Adversary g}
    {select : ℕ ⊕ (D ⊕ K) → Prop} [DecidablePred select] {s n v : ℕ}
    (overhead : g.Overhead select s v) (bounded : g.Bounded select n A) :
    IsQueryBoundP (g.program A) select (s + (n + v)) := by
  unfold program
  refine isQueryBoundP_bind ((isQueryBoundP_withQueryLog_iff ..).mpr overhead.1) ?_
  intro data hd
  refine isQueryBoundP_bind ((isQueryBoundP_withQueryLog_iff ..).mpr (bounded data hd)) ?_
  intro a _
  rw [isQueryBoundP_map_iff, isQueryBoundP_withQueryLog_iff]
  exact overhead.2 data hd a.1.1 a.1.2

variable {p : Protocol} {q : Budget} {c : Costs p}

/-- The digest budget of the binding game covers every simulated adversary. -/
theorem WithinCached.digest {B : Adversary p.cached}
    (h : WithinCached q c B) (ho : Overhead c) : WithinDigestBudget q c B :=
  Game.program_bound ho.cachedDigest h.2

/-- Without adversarial phase queries, the whole program still has the setup and
verification budgets. This includes a verifier that queries a previously unseen key. -/
theorem WithinCached.phase_zero {B : Adversary p.cached}
    (h : WithinCached q c B) (ho : Overhead c) (zero : c.Q = 0) :
    IsQueryBoundP (p.cached.program B) otherCall (c.setup + c.verify) := by
  simpa only [zero, zero_add] using Game.program_bound ho.phase h.1

/-- A constant submission uses no external queries, regardless of preprocessing. -/
theorem within_constant (p : Protocol) (q : Budget) (x : p.Request) (bytes : ByteArray) :
    Within p q (fun _ => pure (x, bytes)) := by
  constructor <;> intro _ _ <;> exact isQueryBoundP_pure _ _ _

/-- Bound the sum of the charges of any sequence of reachable trials and one
completion path. Repeated keys may conservatively occur in the sequence. -/
theorem Costs.charges_le (c : Costs p) (trials path : List p.Phase)
    (count : trials.length ≤ c.Q) (keys : ∀ h ∈ trials, p.reachable h)
    (complete : path ∈ p.completionPaths) :
    (trials.map c.price).sum + (path.map c.price).sum ≤ c.queryLoss := by
  have bound (l : List p.Phase) (hl : ∀ h ∈ l, p.reachable h) :
      (l.map c.price).sum ≤ (l.length : ℝ≥0∞) * c.eta := by
    induction l with
    | nil => simp
    | cons h t ih =>
      have hh : c.price h ≤ c.eta := by
        unfold eta
        exact le_iSup_of_le h (le_iSup_of_le (hl h (by simp)) le_rfl)
      simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one,
        add_mul, one_mul]
      rw [add_comm _ c.eta]
      exact add_le_add hh (ih fun i hi => hl i (List.mem_cons_of_mem _ hi))
  unfold queryLoss completion
  exact add_le_add ((bound trials keys).trans (mul_le_mul' (Nat.cast_le.mpr count) le_rfl))
    (le_iSup_of_le path (le_iSup_of_le complete le_rfl))

/-- Even an adversary with no phase queries can submit a proof for the verifier
to complete. This equality also holds for an infinite per-query supremum. -/
theorem Costs.queryLoss_zero (h : c.Q = 0) : c.queryLoss = c.completion := by
  simp [Costs.queryLoss, h]

/-- Forget private evidence of failure using inclusion on supported outcomes alone. -/
theorem event_mono {α : Type} (game : ProbComp α) {E F : α → Prop}
    (h : ∀ o ∈ support game, E o → F o) :
    Pr{let o ← game}[E o] ≤ Pr{let o ← game}[F o] :=
  prEvent_mono_of_support game E F h

/-- Compose a public simulation with an exceptional binding event and a bound
on bad phase transitions. The transition event may inspect the full cached log. -/
theorem compose_losses {b : Binding p} (ho : Overhead c) (hd : DuplexROM q c)
    (hb : MerkleBinding b q c) (D : Observation p.Public p.Request p.Error → Prop)
    (transition : b.Resolver → CachedOutcome p → Prop)
    (cover : ∀ r, b.PrefixStable r → ∀ B, WithinCached q c B →
      ∀ o ∈ support (p.runCached B), D o.observed → b.BindBad r o ∨ transition r o)
    (localBound : ∀ r, b.PrefixStable r → ∀ B, WithinCached q c B →
      Pr{let o ← p.runCached B}[transition r o] ≤ c.queryLoss)
    (A : Adversary p.duplex) (ha : Within p q A) :
    Pr{let o ← p.runDuplex A}[D o.observed] ≤ epsilon c := by
  obtain ⟨r, stable, binding⟩ := hb
  obtain ⟨B, bounded, sim⟩ := hd A ha
  unfold epsilon
  refine le_min (prEvent_le_one _) ((sim D).trans ?_)
  rw [add_comm _ c.duplex, add_assoc c.duplex]
  refine add_le_add le_rfl ?_
  exact (event_mono (p.runCached B) (E := fun o => D o.observed)
    (F := fun o => b.BindBad r o ∨ transition r o) (cover r stable B bounded)).trans
      ((prEvent_or_le _ (b.BindBad r) (transition r)).trans (add_le_add (binding B (bounded.digest ho))
        (localBound r stable B bounded)))

/-- At zero simulated phase queries both simulation losses and completion remain. -/
theorem epsilon_zero (h : c.Q = 0) :
    epsilon c = min 1 (c.duplex + c.bind + c.completion) := by
  rw [epsilon, Costs.queryLoss_zero h]

end BinaryJoltQed.Trust.Noninteractive
