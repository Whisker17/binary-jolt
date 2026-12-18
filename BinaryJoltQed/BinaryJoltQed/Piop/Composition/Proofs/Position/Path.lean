import BinaryJoltQed.Piop.Composition.Proofs.Position.Trace

/-!
# Positions of the charged challenges on a path

On every path that spells a phase list, each list position corresponds to exactly one
charged challenge.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction PFunctor FreeM Ledger
open Classical

variable {s : OracleProtocolSpec} {p : PhaseMap s} {ids : List PhaseId}

/-- The contribution of one move to the number of preceding draws. -/
private def width : OraclePos → ℕ
  | .message _ | .oracle _ _ => 0
  | .challenge X => if Subsingleton X then 0 else 1

/-- Compute positions from moves alone so that binding batches needs no sampler casts. -/
def before : {s : OracleProtocolSpec} → ChallengeNode oracleRoles s → ℕ
  | .pure _, c => c.val.elim
  | .liftBind _ _, ⟨.inl _, _⟩ => 0
  | .liftBind a next, ⟨.inr ⟨b, c⟩, h⟩ => width a + before (s := next b) ⟨c, h⟩

/-- Uniform sampling uses the same positions as the underlying tree. -/
theorem before_eq (u : Choreo.UniformChallenges s) (c : ChallengeNode oracleRoles s) :
    before c = phasePosition u c := by
  induction u with
  | done => exact c.val.elim
  | message _ _ ih =>
    rcases c with ⟨_ | ⟨x, c⟩, h⟩
    · exact nomatch h
    · exact (Nat.zero_add _).trans (ih x ⟨c, h⟩)
  | oracle _ _ _ ih =>
    rcases c with ⟨_ | ⟨⟨⟩, c⟩, h⟩
    · exact nomatch h
    · exact (Nat.zero_add _).trans (ih ⟨c, h⟩)
  | challenge X _ ih =>
    rcases c with ⟨_ | ⟨⟨⟩, c⟩, h⟩
    · rfl
    · exact congrArg (width (.challenge X) + ·) (ih ⟨c, h⟩)

/-- The labels of any two scripts spelling the same list agree at every node. -/
theorem Spells.lookup (h : Spells p ids) (c : ChallengeNode oracleRoles s) :
    (p c = none ↔ Subsingleton ((challengeSpec oracleRoles s).Range c)) ∧
    (¬ Subsingleton ((challengeSpec oracleRoles s).Range c) → p c = ids[before c]?) := by
  induction h with
  | done => exact c.val.elim
  | message _ ih =>
    rcases c with ⟨_ | ⟨x, c⟩, hc⟩
    · exact nomatch hc
    · rw [before, show width (.message _) = 0 from rfl, Nat.zero_add]
      exact ih x ⟨c, hc⟩
  | oracle _ ih =>
    rcases c with ⟨_ | ⟨⟨⟩, c⟩, hc⟩
    · exact nomatch hc
    · simp only [OracleProtocolSpec.oracle, before, width, Nat.zero_add]
      exact ih ⟨c, hc⟩
  | @challenge X _ rest p id ids head next ih =>
    rcases c with ⟨⟨⟩ | ⟨⟨⟩, c⟩, hc⟩
    · exact ⟨iff_of_false (by rw [head]; simp) (not_subsingleton X), fun _ => head⟩
    · simp only [OracleProtocolSpec.challenge, before, width, not_subsingleton X,
        ↓reduceIte, Nat.one_add, List.getElem?_cons_succ]
      exact ih ⟨c, hc⟩
  | @skip X _ singleton rest p ids head next ih =>
    rcases c with ⟨⟨⟩ | ⟨⟨⟩, c⟩, hc⟩
    · exact ⟨iff_of_true head (inferInstanceAs (Subsingleton X)),
        fun nontrivial => (nontrivial (inferInstanceAs (Subsingleton X))).elim⟩
    · simp only [OracleProtocolSpec.challenge, before, width, singleton, ↓reduceIte, Nat.zero_add]
      exact ih ⟨c, hc⟩

/-- The list fixes the labels independently of the batch outputs. -/
theorem Spells.unique {q : PhaseMap s} (hp : Spells p ids) (hq : Spells q ids) : p = q := by
  funext c
  obtain ⟨omitted, lookup⟩ := hp.lookup c
  obtain ⟨omitted', lookup'⟩ := hq.lookup c
  by_cases singleton : Subsingleton ((challengeSpec oracleRoles s).Range c)
  · exact (omitted.mpr singleton).trans (omitted'.mpr singleton).symm
  · exact (lookup singleton).trans (lookup' singleton).symm

/-- The variables of a labelled protocol all have values, even on a rejecting run. -/
theorem Spells.transcript (h : Spells p ids) : Nonempty (Generic.Transcript oracleRoles s) := by
  induction h with
  | done => exact ⟨⟨⟩⟩
  | @message X _ _ _ _ _ ih =>
    obtain ⟨x⟩ := (inferInstance : Nonempty X)
    exact ⟨⟨x, Classical.choice (ih x)⟩⟩
  | @oracle X _ _ _ _ _ _ ih | @challenge X _ _ _ _ _ _ _ ih | @skip X _ _ _ _ _ _ _ ih =>
    exact ⟨⟨Classical.choice (inferInstance : Nonempty X), Classical.choice ih⟩⟩

/-- A child node remains on the path when the initial move is restored. -/
private theorem child_mem {a : OraclePoly.A} {next : OraclePoly.B a → OracleProtocolSpec}
    (b : OraclePoly.B a) {path : Path (next b)} {c : ChallengeNode oracleRoles (next b)}
    (hc : c ∈ challengeNodesOn oracleRoles (next b) path) :
    (⟨.inr ⟨b, c.val⟩, c.property⟩ : ChallengeNode oracleRoles (.liftBind a next)) ∈
      challengeNodesOn oracleRoles (.liftBind a next) ⟨b, path⟩ := by
  rw [challengeNodesOn]
  split
  · exact Finset.mem_cons.mpr (.inr (Finset.mem_map.mpr ⟨c, hc, rfl⟩))
  · exact Finset.mem_map.mpr ⟨c, hc, rfl⟩

/-- Each node extends to a complete path by choosing any remaining messages. -/
theorem Spells.reachable (h : Spells p ids) (c : ChallengeNode oracleRoles s) :
    ∃ path, c ∈ challengeNodesOn oracleRoles s path := by
  induction h with
  | done => exact c.val.elim
  | message _ ih =>
    rcases c with ⟨_ | ⟨x, c⟩, hc⟩
    · exact nomatch hc
    · obtain ⟨path, onPath⟩ := ih x ⟨c, hc⟩
      exact ⟨⟨x, path⟩, child_mem x onPath⟩
  | @oracle X _ I rest _ _ _ ih =>
    rcases c with ⟨_ | ⟨⟨⟩, c⟩, hc⟩
    · exact nomatch hc
    · obtain ⟨path, onPath⟩ := ih ⟨c, hc⟩
      exact ⟨⟨⟨⟩, path⟩, child_mem (a := .oracle X I) (next := fun _ => rest) () onPath⟩
  | @challenge X _ rest _ _ _ _ next ih | @skip X _ _ rest _ _ _ next ih =>
    rcases c with ⟨⟨⟩ | ⟨⟨⟩, c⟩, hc⟩
    · obtain ⟨tr⟩ := next.transcript
      refine ⟨⟨⟨⟩, Generic.Transcript.path tr⟩, ?_⟩
      rw [challengeNodesOn]
      exact Finset.mem_cons.mpr (.inl rfl)
    · obtain ⟨path, onPath⟩ := ih ⟨c, hc⟩
      exact ⟨⟨⟨⟩, path⟩, child_mem (a := .challenge X) (next := fun _ => rest) () onPath⟩

/-- Count the labelled nodes at one position. Each charged move shifts all later indices. -/
private theorem hits (h : Spells p ids) (path : Path s) (i : ℕ) :
    (∑ c ∈ challengeNodesOn oracleRoles s path,
      if p c ≠ none ∧ before c = i then 1 else 0 : ℕ) = if i < ids.length then 1 else 0 := by
  induction h generalizing i with
  | done => simp [OracleProtocolSpec.done, challengeNodesOn]
  | message _ ih =>
    obtain ⟨x, path⟩ := path
    rw [sum_challengeNodesOn_sender rfl]
    simp only [before, width, Nat.zero_add]
    exact ih x path i
  | oracle _ ih =>
    obtain ⟨⟨⟩, path⟩ := path
    rw [sum_challengeNodesOn_sender rfl]
    simp only [before, width, Nat.zero_add]
    exact ih path i
  | @skip X _ singleton rest p ids head next ih =>
    obtain ⟨⟨⟩, path⟩ := path
    rw [sum_challengeNodesOn_receiver rfl]
    simp only [head, ne_eq, not_true_eq_false, false_and, before, width,
      singleton, ↓reduceIte, Nat.zero_add]
    exact ih path i
  | @challenge X _ rest p id ids head next ih =>
    obtain ⟨⟨⟩, path⟩ := path
    rw [sum_challengeNodesOn_receiver rfl]
    cases i with
    | zero =>
      simp [before, width, not_subsingleton X, Nat.one_add]
      exact fun missing => Option.some_ne_none id (head.symm.trans missing)
    | succ i =>
      simp only [head, before, width, not_subsingleton X, ↓reduceIte, Nat.one_add,
        Nat.succ.injEq, show (0 : ℕ) ≠ i.succ by omega, and_false, Nat.zero_add,
        List.length_cons, Nat.succ_lt_succ_iff]
      exact ih path i

/-- Every index on a path has a unique charged preimage. -/
theorem Spells.ordered (h : Spells p ids) (path : Path s) (i : ℕ) (bound : i < ids.length) :
    ∃! c : ChallengeNode oracleRoles s, c ∈ challengeNodesOn oracleRoles s path ∧
      ¬ Subsingleton ((challengeSpec oracleRoles s).Range c) ∧ before c = i := by
  have one := hits h path i
  rw [ite_eq_left bound, Finset.sum_boole, Nat.cast_id] at one
  obtain ⟨c, singleton⟩ := Finset.card_eq_one.mp one
  have mem : ∀ d : ChallengeNode oracleRoles s, (d ∈ challengeNodesOn oracleRoles s path ∧
      ¬ Subsingleton ((challengeSpec oracleRoles s).Range d) ∧ before d = i) ↔ d = c := by
    intro d
    simpa only [Finset.mem_filter, ne_eq, (h.lookup d).1, Finset.mem_singleton] using
      (Finset.ext_iff.mp singleton d)
  exact ⟨c, (mem c).mpr rfl, fun d hd => (mem d).mp hd⟩

end BinaryJoltQed.Piop.Composition
