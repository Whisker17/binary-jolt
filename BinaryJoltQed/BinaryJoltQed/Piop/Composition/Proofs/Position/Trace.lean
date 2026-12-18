import BinaryJoltQed.Piop.Composition.Proofs.Position.Ids

/-!
# Reading phase identifiers from a protocol tree

`Spells` records the phase identifiers on every branch of a protocol tree and omits
singleton draws.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction PFunctor FreeM Ledger

/-- Every branch has an inhabited message type and exactly the given number of
challenges, each with at least two possible values. -/
inductive Count : OracleProtocolSpec → ℕ → Prop where
  | done : Count OracleProtocolSpec.done 0
  | message {X : Type} [Nonempty X] {rest : X → OracleProtocolSpec} {n : ℕ}
      (next : ∀ x, Count (rest x) n) : Count (OracleProtocolSpec.message X rest) n
  | oracle {X : Type} [Nonempty X] {I : OracleInterface X} {rest : OracleProtocolSpec} {n : ℕ}
      (next : Count rest n) : Count (OracleProtocolSpec.oracle X I rest) n
  | challenge {X : Type} [Nontrivial X] {rest : OracleProtocolSpec} {n : ℕ}
      (next : Count rest n) : Count (OracleProtocolSpec.challenge X rest) (1 + n)

/-- Every branch spells the same list of identifiers, omitting precisely singleton draws. -/
inductive Spells : {spec : OracleProtocolSpec} → PhaseMap spec → List PhaseId → Prop where
  | done (p : PhaseMap OracleProtocolSpec.done) : Spells p []
  | message {X : Type} [Nonempty X] {rest : X → OracleProtocolSpec}
      {p : PhaseMap (OracleProtocolSpec.message X rest)} {ids}
      (next : ∀ x, Spells (spec := rest x)
        (fun c => p ⟨.inr ⟨x, c.val⟩, c.property⟩) ids) : Spells p ids
  | oracle {X : Type} [Nonempty X] {I : OracleInterface X} {rest : OracleProtocolSpec}
      {p : PhaseMap (OracleProtocolSpec.oracle X I rest)} {ids}
      (next : Spells (spec := rest) (fun c => p ⟨.inr ⟨⟨⟩, c.val⟩, c.property⟩) ids) :
      Spells p ids
  | challenge {X : Type} [Nontrivial X] {rest : OracleProtocolSpec}
      {p : PhaseMap (OracleProtocolSpec.challenge X rest)} {id ids}
      (head : p ⟨.inl ⟨⟩, rfl⟩ = some id)
      (next : Spells (spec := rest) (fun c => p ⟨.inr ⟨⟨⟩, c.val⟩, c.property⟩) ids) :
      Spells p (id :: ids)
  | skip {X : Type} [Nonempty X] [Subsingleton X] {rest : OracleProtocolSpec}
      {p : PhaseMap (OracleProtocolSpec.challenge X rest)} {ids}
      (head : p ⟨.inl ⟨⟩, rfl⟩ = none)
      (next : Spells (spec := rest) (fun c => p ⟨.inr ⟨⟨⟩, c.val⟩, c.property⟩) ids) :
      Spells p ids

variable {s t : OracleProtocolSpec} {m n : ℕ} {p : PhaseMap s} {q : PhaseMap t}
  {xs ys : List PhaseId}

/-- A constant continuation adds the same number of draws on every branch. -/
theorem Count.append (a : Count s m) (b : Count t n) :
    Count (s.append fun _ => t) (m + n) := by
  induction a with
  | done => rw [Nat.zero_add]; exact b
  | message _ ih => exact .message ih
  | oracle _ ih => exact .oracle ih
  | challenge _ ih => rw [Nat.add_assoc]; exact .challenge ih

/-- Binding scripts concatenates their phase lists in verifier order. -/
theorem Spells.append (a : Spells p xs) (b : Spells q ys) :
    Spells (PhaseMap.append s t p q) (xs ++ ys) := by
  induction a with
  | done => exact b
  | message _ ih => exact .message ih
  | oracle _ ih => exact .oracle ih
  | challenge head _ ih => exact .challenge head ih
  | skip head _ ih => exact .skip head ih

/-- An index-based label reads the enumerated list when every draw is charged. -/
theorem Count.spells (h : Count s n) (f : ℕ → Option PhaseId) (g : ℕ → PhaseId)
    (eq : ∀ i, i < n → f i = some (g i)) :
    Spells (spec := s) (fun node => f (PhaseMap.localIndex node)) ((List.range n).map g) := by
  induction h generalizing f g with
  | done => exact .done _
  | message next ih =>
    apply Spells.message
    intro x
    exact ih x (fun i => f (0 + i)) g (by simpa only [Nat.zero_add] using eq)
  | oracle next ih =>
    apply Spells.oracle
    exact ih (fun i => f (0 + i)) g (by simpa only [Nat.zero_add] using eq)
  | @challenge X _ rest k next ih =>
    rw [Nat.add_comm 1, List.range_succ_eq_map, List.map_cons, List.map_map]
    refine .challenge (eq 0 (by omega)) ?_
    exact ih (fun i => f (1 + i)) (g ∘ Nat.succ) fun i lt => by
      rw [Function.comp_apply, ← Nat.one_add]
      exact eq _ (by omega)

/-- The only challenge in a one-draw script has the given label. -/
theorem Count.single (h : Count s 1) (id : PhaseId) :
    Spells (spec := s) (fun _ => some id) [id] :=
  h.spells (fun _ => some id) (fun _ => id) (fun _ _ => rfl)

/-- A challenge-free script contributes no identifiers for any labelling. -/
theorem Count.empty (h : Count s 0) (p : PhaseMap s) : Spells p [] := by
  generalize zero : 0 = k at h
  induction h with
  | done => exact .done _
  | message _ ih => exact .message fun x => ih x _ zero
  | oracle _ ih => exact .oracle (ih _ zero)
  | challenge => omega

/-- A codec adds a prover message and one field challenge per round. -/
theorem Count.sumcheck {F : Type} [CommSemiring F] [Nontrivial F] {deg : ℕ}
    (codec : Sumcheck.Codec F deg) (rounds : ℕ) :
    Count (codec.sumcheckProtocolSpec rounds) rounds := by
  have : Nonempty codec.Msg := ⟨codec.encode ⟨0, by simp⟩⟩
  have step : Count codec.roundProtocolSpec 1 := .message fun _ => .challenge .done
  induction rounds with
  | zero => exact .done
  | succ n ih =>
    have total := step.append ih
    rw [Nat.add_comm 1 n] at total
    exact total

end BinaryJoltQed.Piop.Composition
