import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Terminals
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Aliases

/-!
# Terminal agreement for the ten port members

Each terminal evaluates the same formula as its raw polynomial after substitution.
A mirror formula needs agreement only on the certified digits.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports

open Interactive Verifier.Transcript MvPolynomial

variable {O : OracleBundle} {g : PortGeometry} {f : StraddleFamily} {n : ℕ}

open Hosted (tailPoint)
open Terminal

variable {v : O.Data → PortTables g} {d : O.Data} {u : PortInput g} {p : FamilyParameters g f}
  {x : Fin (g.recordBits f + 1) → F128} {read : PortRead g f → F128}

/-- Only the low digit inspects the lane when evaluating a head factor. -/
private theorem head_column (h : Correct u p (v d) x read)
    (t : Fin (pointerChunks g.logRamWords)) (k : Fin (pointerChunks g.logRamWords)) :
    read (.head t k) = eval x (laneColumn fun l s =>
      ((pointerReads g f).headFactor u.shared.address t k l).apply (v d f s).baseAux) := by
  apply h.lane (show Used (PortRead.head (geometry := g) (family := f) t k) from ⟨t.isLt,k.isLt⟩)
  intro l s
  simp only [PortRead.atLane, PointerReads.headTermCount, PointerReads.headFactorCount,
    StraddleShape.baseChunks, PortGeometry.shape, t.isLt, k.isLt, ↓reduceDIte]

/-- Carry factors have no lane dependence. -/
private theorem carry_column (h : Correct u p (v d) x read)
    (t : Fin 1) (k : Fin (pointerChunks g.logRamWords)) :
    read (.carry t k) = eval (Fin.tail x) (recordColumn fun s =>
      ((pointerReads g f).carryFactor t k).apply (v d f s).baseAux) := by
  apply h.row (show Used (PortRead.carry (geometry := g) (family := f) t k) from ⟨t.isLt,k.isLt⟩)
  intro l s
  simp only [PortRead.atLane, PointerReads.carryProductCount, PointerReads.carryFactorCount,
    StraddleShape.baseChunks, PortGeometry.shape, t.isLt, k.isLt, ↓reduceDIte]

/-- Every link weight column is constant in the lane. -/
private theorem weights_term (h : Correct u p (v d) x read) :
    let m := linkWeightsMember g f (pointerReads g f) v u
    m.terminal read x = eval x (m.raw d) := by
  apply eval_formula
  rintro (j|k) <;> apply h.lane <;> first | exact trivial | intros; rfl

/-- LinkCount reads the same flags and cycle digits with the lane removed. -/
private theorem count_term (h : Correct u p (v d) x read) :
    let m := linkCountMember g f (pointerReads g f) v u
    m.terminal read (Fin.tail x) = eval (Fin.tail x) (m.raw d) := by
  apply eval_formula
  rintro (j|k) <;> apply h.row <;> first | exact trivial | intros; rfl

/-- Only non-discard values occur as variables of LinkTable. -/
private theorem key_term (h : Correct u p (v d) x read) :
    let m := linkTableMember g f (pointerReads g f) v u
    m.terminal read (Fin.tail x) = eval (Fin.tail x) (m.raw d) := by
  apply eval_formula
  rintro (j|(_|j))
  · apply h.row <;> first | exact trivial | intros; rfl
  · apply h.row <;> first | exact trivial | intros; rfl
  · apply h.row <;> first | exact j.property | intros; rfl

/-- The group folds use just the record flags. -/
private theorem group_term (h : Correct u p (v d) x read) :
    let m := groupFlagsMember g f v u p
    m.terminal read (Fin.tail x) = eval (Fin.tail x) (m.raw d) := by
  apply eval_formula
  intro j
  apply h.row <;> first | exact trivial | intros; rfl

/-- PortTable reads the interpolated low and high old words. -/
private theorem old_term (h : Correct u p (v d) x read) :
    let m := portTableMember g f v u
    m.terminal read x = eval x (m.raw d) := by
  apply eval_formula
  rintro (j|_) <;> apply h.lane <;> first | exact trivial | intros; rfl

/-- PortAccess uses one head entry per digit of its chosen carry path. -/
private theorem access_term (h : Correct u p (v d) x read) :
    let m := portAccessMember g f (pointerReads g f) v u
    m.terminal read x = eval x (m.raw d) := by
  apply eval_formula
  rintro (j|k|⟨t,k⟩)
  · apply h.lane <;> first | exact trivial | intros; rfl
  · apply h.lane <;> first | exact trivial | intros; rfl
  · exact head_column h t k

/-- PortBounds reads the single carry product on the record suffix. -/
private theorem bounds_term (h : Correct u p (v d) x read) :
    let m := portBoundsMember g f (pointerReads g f) v p
    m.terminal read (Fin.tail x) = eval (Fin.tail x) (m.raw d) := by
  apply eval_formula
  rintro (j|⟨t,k⟩)
  · apply h.row <;> first | exact trivial | intros; rfl
  · exact carry_column h t k

/-- The store endpoint includes both cycle reads and all the increment forms. -/
private theorem write_term {p : FamilyParameters g .store}
    {x : Fin (g.recordBits .store + 1) → F128} {read : PortRead g .store → F128}
    (h : Correct u p (v d) x read) :
    let m := portWriteMember g (pointerReads g .store) v u p
    m.terminal read x = eval x (m.raw d) := by
  apply eval_formula
  rintro (j|j|k|k|⟨t,k⟩)
  · apply h.lane <;> first | exact trivial | intros; rfl
  · apply h.lane <;> intros <;> rfl
  · apply h.lane <;> intros <;> rfl
  · apply h.lane <;> first | exact trivial | intros; rfl
  · exact head_column h t k

/-- Only certified digits need their direct and reflected columns in the mirror formula. -/
private theorem mirror_eval {k m : ℕ} {R : Type} (c : R → MvPolynomial (Fin n) F128)
    (a : R → F128) (z : Fin n → F128) (e : MvPolynomial (Fin n) F128)
    (s : Finset (Fin k)) (w b : Fin k → F128) (dir mir : Fin k → R) (pad : R) (flag : Fin m → R)
    (hd : ∀ i ∈ s, a (dir i) = eval z (c (dir i)))
    (hm : ∀ i ∈ s, a (mir i) = eval z (c (mir i)))
    (hp : a pad = eval z (c pad)) (hf : ∀ i, a (flag i) = eval z (c (flag i))) :
    let q := mirrorFormula e s w b dir mir pad flag
    eval (Sum.elim a z) q = eval z (formulaPolynomial c q) := by
  have pub : eval (Sum.elim a z) (publicFactor e) = eval z e := by
    rw [publicFactor, eval_rename]; rfl
  have var (r : R) : eval (Sum.elim a z) (readVariable r) = a r := by
    rw [readVariable, eval_X]; rfl
  have products : ∑ i ∈ s, w i * a (dir i) * a (mir i) =
      ∑ i ∈ s, w i * eval z (c (dir i)) * eval z (c (mir i)) :=
    Finset.sum_congr rfl fun i hi => by rw [hd i hi, hm i hi]
  simp only [mirrorFormula, formulaPolynomial, map_mul, map_add, map_sum, public_subst,
    read_subst, aeval_C, algebraMap_eq, pub, var, eval_C, hp, hf, products]

/-- The link-point mirror uses only certified cycle digits. -/
private theorem cycle_term (h : Correct u p (v d) x read) :
    let m := oneHotMember g f (pointerReads g f) v u p
    m.terminal read (Fin.tail x) = eval (Fin.tail x) (m.raw d) := by
  apply mirror_eval
  · intro i _; apply h.row <;> first | exact trivial | intros; rfl
  · intro i hi
    apply h.row
    · exact (Finset.mem_filter.mp hi).2
    · intros; rfl
  · apply h.row <;> first | exact trivial | intros; rfl
  · intro j; apply h.row <;> first | exact trivial | intros; rfl

/-- The late record-point mirror needs both RAM columns of each certified digit. -/
private theorem base_term (h : Correct u p (v d) x read) :
    let m := portOneHotMember g f (pointerReads g f) v u p
    m.terminal read (Fin.tail x) = eval (Fin.tail x) (m.raw d) := by
  apply mirror_eval
  · intro i hi
    apply h.row
    · exact (Finset.mem_filter.mp hi).2
    · intros; rfl
  · intro i hi
    apply h.row
    · exact (Finset.mem_filter.mp hi).2
    · intros; rfl
  · apply h.row <;> first | exact trivial | intros; rfl
  · intro j; apply h.row <;> first | exact trivial | intros; rfl

/-- The common block supplies the correct columns to all ten terminal formulas. -/
theorem family_terminals : FamilyTerminals := by
  intro O g f v u p d n point hlen values hv c hc
  let x := tailPoint (g.recordBits f + 1) point
  have h := restore u p (v d) x (fun i => values.getD i 0)
    (fun row r hr => alias_same u p row (x 0) r hr) hv
  have hb : Bounded c.1 d := allBounds g f (pointerReads g f) v u p d c hc
  rw [hb.raw]
  have suffix : tailPoint (g.recordBits f) point = Fin.tail x := (tail_suffix point hlen).symm
  simp only [familyMemberClaims, List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hc
  rcases hc with ((he|he|he|he|he|he|he)|hw)|(he|he)
  · subst c; exact weights_term h
  · subst c; simpa only [← suffix] using! count_term h
  · subst c; simpa only [← suffix] using! key_term h
  · subst c; simpa only [← suffix] using! cycle_term h
  · subst c; simpa only [← suffix] using! group_term h
  · subst c; exact old_term h
  · subst c; exact access_term h
  · cases f <;> simp only [writeMemberClaims, List.mem_singleton, List.not_mem_nil] at hw
    subst c; exact write_term h
  · subst c; simpa only [← suffix] using! bounds_term h
  · subst c; simpa only [← suffix] using! base_term h

end BinaryJoltQed.Piop.Reduce.Ports
