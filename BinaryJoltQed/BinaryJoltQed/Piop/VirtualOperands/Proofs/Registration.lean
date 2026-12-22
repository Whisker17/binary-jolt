import BinaryJoltQed.Piop.VirtualOperands.Registration
import BinaryJoltQed.Piop.VirtualOperands.Proofs.Claim
import BinaryJoltQed.Piop.VirtualOperands.Proofs.Source

/-!
# Registration preserves the batched discrepancy

Validation comes before any coefficient: a failed check reads no draw, and a passed check reads
exactly one coefficient per claim, in claim order. One coefficient per claim suffices. Scaling
all terms of a claim by its coefficient and adding its trace value once turns the gather
residual of a table into $\sum_c \lambda_c d_c$, where $d_c$ is the trace discrepancy of claim
$c$. Concatenating the gathers of independently registered tables adds their combinations, for
any dimensions and even when two tables name the same source.

Splitting a term into two terms of the same source leaves the gathers unchanged. Appending a
term of empty weight leaves every combined weight and the discrepancy unchanged, but it adds a
gather when its source was not yet read. Rust keeps such empty terms to fix the source order.

## Main results

* `validate_eq_ok_iff`: validation passes exactly on valid claims.
* `registerWith_error`, `registerWith_ok`, `registerWith_short`: the validation and
  coefficient order.
* `register_committed`, `sources_sorted`: committed functionals in order, gathers by code.
* `residual_gathers`, `residual_register`, `residual_tables`: the residual is the combination
  of the discrepancies, per table and over concatenated tables.
* `gathers_split`, `gatherWeight_append_zero`, `gathers_append_zero`: stability under
  subdivision and empty terms.
-/

namespace BinaryJoltQed.Piop.VirtualOperands

open scoped BigOperators

variable {F : Type} [CommRing F]

private theorem forM_ok {α : Type} (xs : List α) (check : α → Except Failure Unit) :
    xs.forM check = .ok () ↔ ∀ x ∈ xs, check x = .ok () := by
  induction xs with
  | nil => exact iff_of_true rfl (by simp)
  | cons x xs ih =>
    rw [List.forall_mem_cons, ← ih, List.forM_eq_forM, List.forM_cons]
    cases check x <;> simp [bind, Except.bind]

/-- Validation passes exactly when every claim is valid. -/
theorem validate_eq_ok_iff (d : ℕ) (claims : List (MixedClaim F)) :
    validate d claims = .ok () ↔ ∀ c ∈ claims, c.Valid d := by
  rw [validate, forM_ok]
  have term_ok (t : Term F) : t.check d = .ok () ↔
      t.weight.fits t.source.shape d = true ∧ t.weight.length ≤ maxTerms := by
    unfold Term.check
    cases t.weight.fits t.source.shape d <;> simp [ite_eq_right_iff]
  have claim_ok (c : MixedClaim F) : c.check d = .ok () ↔ c.Valid d := by
    by_cases h : c.trace = []
    · simp [MixedClaim.check, MixedClaim.Valid, h]
    · have nonempty : ¬c.trace.isEmpty = true := by simp [h]
      rw [MixedClaim.check, ite_eq_right nonempty, forM_ok]
      simp only [MixedClaim.Valid, term_ok, and_iff_right h]
  simp only [claim_ok]

/-- A failed validation is the registration's error, whatever the draws: no coefficient is
read. -/
theorem registerWith_error {T : RecordTable} {claims : List (MixedClaim F)} {e : Failure}
    (h : validate T.logRecords claims = .error e) (draws : List F) :
    registerWith T claims draws = .error e := by
  unfold registerWith
  split <;> simp_all

/-- After a passed validation, claim `i` takes draw `i`, and the rest of the draws stay unread. -/
theorem registerWith_ok {T : RecordTable} {claims : List (MixedClaim F)}
    (h : validate T.logRecords claims = .ok ()) {draws : List F}
    (hn : claims.length ≤ draws.length) :
    registerWith T claims draws =
      .ok (register (d := T.logRecords) ⟨claims, h⟩
          (fun i => draws[i.val]'(Nat.lt_of_lt_of_le i.isLt hn)),
        draws.drop claims.length) := by
  unfold registerWith
  split
  · simp_all
  · rw [dite_eq_left hn]

/-- After a passed validation, too few draws is a transcript failure. -/
theorem registerWith_short {T : RecordTable} {claims : List (MixedClaim F)}
    (h : validate T.logRecords claims = .ok ()) {draws : List F}
    (hn : draws.length < claims.length) :
    registerWith T claims draws = .error .draw := by
  unfold registerWith
  split
  · simp_all
  · rw [dite_eq_right (Nat.not_le_of_lt hn)]

/-- The committed functionals pass to the reduction unscaled and in claim order. -/
theorem register_committed {d : ℕ} (checked : Checked F d)
    (lambdas : Fin checked.1.length → F) :
    (register checked lambdas).2 = checked.1.flatMap (·.committed) :=
  rfl

/-- The gathers strictly increase by source code. -/
theorem sources_sorted (scaled : List (MixedClaim F × F)) :
    (sources scaled).Pairwise (fun a b => a.code < b.code) :=
  SourceId.all_sorted.filter _

omit [CommRing F] in
private theorem source_mem {scaled : List (MixedClaim F × F)} {p : MixedClaim F × F}
    (hp : p ∈ scaled) {t : Term F} (ht : t ∈ p.1.trace) : t.source ∈ sources scaled :=
  List.mem_filter.mpr ⟨SourceId.mem_all _, List.any_eq_true.mpr
    ⟨p, hp, List.any_eq_true.mpr ⟨t, ht, beq_self_eq_true _⟩⟩⟩

private theorem sum_at_source {scaled : List (MixedClaim F × F)} {a : SourceId}
    (ha : a ∈ sources scaled) (f : SourceId → F) :
    ((sources scaled).map fun s => if a = s then f s else 0).sum = f a := by
  have nodup : (sources scaled).Nodup :=
    (sources_sorted scaled).imp fun h e => (ne_of_lt h) (congrArg SourceId.code e)
  rw [← List.sum_toFinset _ nodup, Finset.sum_ite_eq, ite_eq_left (List.mem_toFinset.mpr ha)]

private theorem sum_swap {α β : Type} (xs : List α) (ys : List β) (f : α → β → F) :
    (xs.map fun x => (ys.map fun y => f x y).sum).sum =
      (ys.map fun y => (xs.map fun x => f x y).sum).sum := by
  induction xs with
  | nil => induction ys <;> simp_all
  | cons x xs ih => simp only [List.map_cons, List.sum_cons, List.sum_map_add, ih]

/-- Over nonempty traces, the shares sum to the combination of the trace values: each claim adds
its scaled value exactly once. -/
theorem gatherValue_sum {scaled : List (MixedClaim F × F)}
    (nonempty : ∀ p ∈ scaled, p.1.trace ≠ []) :
    ((sources scaled).map (gatherValue scaled)).sum =
      (scaled.map fun p => p.2 * p.1.traceValue).sum := by
  unfold gatherValue
  rw [sum_swap]
  congr 1
  apply List.map_congr_left
  intro p hp
  have h := nonempty p hp
  simp only [List.head?_eq_some_head h, Option.map_some, Option.some.injEq]
  exact sum_at_source (source_mem hp (List.head_mem h)) (fun _ => p.2 * p.1.traceValue)

private theorem pair_push_sum {α : Type} (T : RecordTable) (logT : ℕ) (S : Weight F)
    (xs : List α) (w : α → Weight F) :
    pair logT (T.push fun i b => (xs.map fun x => w x i b).sum) S =
      (xs.map fun x => pair logT (T.push (w x)) S).sum := by
  induction xs with
  | nil => simp [pair, RecordTable.push]
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons]
    change pair logT (T.push (w x + fun i b => (xs.map fun y => w y i b).sum)) S = _
    rw [RecordTable.push_add, pair_add, ih]

/-- Each term contributes to the pairing at its own source, including repeated sources. -/
private theorem pair_terms (T : RecordTable) (logT : ℕ) (S : SourceId → Weight F)
    (ts : List (Term F)) (s : SourceId) :
    pair logT (T.push fun i b =>
      ((ts.filter (·.source == s)).map (·.weight.eval i b)).sum) (S s) =
      (ts.map fun t => if t.source = s then pair logT (T.push t.weight.eval) (S s) else 0).sum := by
  rw [pair_push_sum T logT (S s) _ (fun t : Term F => t.weight.eval)]
  induction ts with
  | nil => rfl
  | cons t ts ih =>
    by_cases h : t.source = s <;> simp [h, ih]

private theorem pair_gatherWeight_sum (scaled : List (MixedClaim F × F))
    (T : RecordTable) (logT : ℕ) (S : SourceId → Weight F) :
    ((sources scaled).map fun s => pair logT (T.push (gatherWeight scaled s)) (S s)).sum =
      (scaled.map fun p => p.2 * p.1.traceSum T logT S).sum := by
  have expand (s : SourceId) :
      pair logT (T.push (gatherWeight scaled s)) (S s) =
        (scaled.map fun p => p.2 * (p.1.trace.map fun t =>
          if t.source = s then pair logT (T.push t.weight.eval) (S s) else 0).sum).sum := by
    unfold gatherWeight
    rw [pair_push_sum T logT (S s) scaled (fun p i b =>
      p.2 * ((p.1.trace.filter (·.source == s)).map (·.weight.eval i b)).sum)]
    simp only [RecordTable.push_smul, pair_smul, pair_terms]
  simp only [expand]
  rw [sum_swap]
  congr 1
  apply List.map_congr_left
  intro p hp
  rw [List.sum_map_mul_left, sum_swap, MixedClaim.traceSum]
  congr 2
  apply List.map_congr_left
  intro t ht
  exact sum_at_source (source_mem hp ht) (fun s => pair logT (T.push t.weight.eval) (S s))

private theorem sum_sub {α : Type} (xs : List α) (f g : α → F) :
    (xs.map fun x => f x - g x).sum = (xs.map f).sum - (xs.map g).sum :=
  xs.sum_hom₂ (· - ·) add_sub_add_comm (sub_zero _) f g

/-- Over nonempty traces, the residual of one table's gathers is the combination of the claims'
trace discrepancies under their coefficients. -/
theorem residual_gathers {scaled : List (MixedClaim F × F)}
    (nonempty : ∀ p ∈ scaled, p.1.trace ≠ []) (T : RecordTable) (logT : ℕ)
    (S : SourceId → Weight F) :
    residual logT S ((gathers scaled).map (T, ·)) =
      (scaled.map fun p => p.2 * p.1.discrepancy T logT S).sum := by
  simp only [residual, gathers, List.map_map, Function.comp_def, Gather.residual,
    MixedClaim.discrepancy, mul_sub, sum_sub, pair_gatherWeight_sum, gatherValue_sum nonempty]

/-- The residual of a checked registration is the combination of its discrepancies. -/
theorem residual_register (r : Registered F) (logT : ℕ) (S : SourceId → Weight F) :
    residual logT S r.gathers = r.combination logT S := by
  have valid := (validate_eq_ok_iff _ _).mp r.checked.2
  change residual logT S ((gathers (List.ofFn fun i => (r.checked.1.get i, r.lambdas i))).map
    (r.table, ·)) = _
  rw [residual_gathers, List.map_ofFn, List.sum_ofFn]
  · rfl
  · intro p hp
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hp
    exact (valid _ (List.get_mem _ i)).1

/-- The residual of concatenated gathers adds. -/
theorem residual_append (logT : ℕ) (S : SourceId → Weight F)
    (gs₁ gs₂ : List (RecordTable × Gather F)) :
    residual logT S (gs₁ ++ gs₂) = residual logT S gs₁ + residual logT S gs₂ := by
  simp [residual]

/-- Independently registered tables, of any dimensions and possibly with the same sources,
contribute their combinations separately to the concatenated residual. -/
theorem residual_tables (rs : List (Registered F)) (logT : ℕ) (S : SourceId → Weight F) :
    residual logT S (rs.flatMap Registered.gathers) =
      (rs.map (Registered.combination logT S)).sum := by
  induction rs with
  | nil => rfl
  | cons r rs ih =>
    rw [List.flatMap_cons, residual_append, residual_register, ih, List.map_cons, List.sum_cons]

private theorem gathers_eq {xs ys : List (MixedClaim F × F)} (hs : sources xs = sources ys)
    (hw : ∀ s, gatherWeight xs s = gatherWeight ys s)
    (hv : ∀ s, gatherValue xs s = gatherValue ys s) : gathers xs = gathers ys := by
  simp only [gathers, hs, hw, hv]

/-- Splitting a term's tensors into two terms of the same source leaves the gathers unchanged.
Rust splits long weights this way at `maxTerms`. -/
theorem gathers_split (before after : List (MixedClaim F × F)) (lambda : F)
    (pre post : List (Term F)) (s : SourceId) (ω₁ ω₂ : Omega F) (value : F)
    (committed : List (CommittedClaim F)) :
    gathers (before ++ (⟨pre ++ ⟨s, ω₁⟩ :: ⟨s, ω₂⟩ :: post, value, committed⟩, lambda) :: after) =
      gathers (before ++ (⟨pre ++ ⟨s, ω₁ ++ ω₂⟩ :: post, value, committed⟩, lambda) :: after) := by
  apply gathers_eq
  · unfold sources
    apply List.filter_congr
    intro t _
    simp only [List.any_append, List.any_cons, Bool.or_self_left]
  · intro t
    funext i b
    by_cases h : s = t <;>
      simp [gatherWeight, List.filter_append, h, Omega.eval_append, add_assoc]
  · intro t
    cases pre <;> simp [gatherValue]

/-- Appending a term of empty weight to a claim leaves every combined weight unchanged. -/
theorem gatherWeight_append_zero (before after : List (MixedClaim F × F)) (lambda : F)
    (c : MixedClaim F) (s s' : SourceId) :
    gatherWeight (before ++ ({ c with trace := c.trace ++ [⟨s, []⟩] }, lambda) :: after) s' =
      gatherWeight (before ++ (c, lambda) :: after) s' := by
  funext i b
  by_cases h : s = s' <;> simp [gatherWeight, List.filter_append, h, Omega.eval]

/-- Appending a term of empty weight on a source that some claim already reads leaves the
gathers unchanged, when the claim's trace is nonempty. -/
theorem gathers_append_zero (before after : List (MixedClaim F × F)) (lambda : F)
    (c : MixedClaim F) (s : SourceId) (nonempty : c.trace ≠ [])
    (read : s ∈ sources (before ++ (c, lambda) :: after)) :
    gathers (before ++ ({ c with trace := c.trace ++ [⟨s, []⟩] }, lambda) :: after) =
      gathers (before ++ (c, lambda) :: after) := by
  apply gathers_eq
  · unfold sources
    apply List.filter_congr
    intro t _
    by_cases h : s = t
    · subst t
      have present := (List.mem_filter.mp read).2
      simp only [List.any_append, List.any_cons, List.any_nil, beq_self_eq_true,
        Bool.true_or, Bool.or_true] at present ⊢
      exact present.symm
    · simp [beq_eq_false_iff_ne.mpr h]
  · exact gatherWeight_append_zero before after lambda c s
  · intro t
    simp [gatherValue, List.head?_eq_some_head nonempty]

end BinaryJoltQed.Piop.VirtualOperands
