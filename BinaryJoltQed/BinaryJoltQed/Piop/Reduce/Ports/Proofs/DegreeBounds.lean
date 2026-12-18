import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Columns

/-!
# Formal degrees of the port members

The degree bounds apply to the raw polynomials. For each product, count only those
factors that use the selected coordinate. The store fold adds two products of equal degree.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports

open Interactive Verifier.Transcript MvPolynomial

variable {O : OracleBundle} {g : PortGeometry} {f : StraddleFamily} {n : ℕ}

/-- A nonempty address has exactly one low digit in every carry path. -/
theorem laneDegree : HeadLaneDegreeEq := by
  intro geometry family reads hpos
  have h : 0 < reads.headTermCount := by
    change 0 < (geometry.logRamWords + 3) / 4
    omega
  have count (t : Fin reads.headTermCount) :
      (Finset.univ.filter (fun i => reads.headUsesLane t i)).card = 1 := by
    apply Finset.card_eq_one.mpr
    refine ⟨⟨0, h⟩, ?_⟩
    ext i
    simp [PointerReads.headUsesLane, Fin.ext_iff]
  constructor
  · unfold PointerReads.headLaneDegree
    have : Nonempty (Fin reads.headTermCount) := ⟨⟨0, h⟩⟩
    simp only [count]
    exact Finset.sup_const Finset.univ_nonempty _
  · intro address term factor hoff
    simp [PointerReads.headFactor, hoff]

variable {i : Fin n} {a b : MvPolynomial (Fin n) F128} {m k : ℕ}

/-- Products add the bounds of their factors. -/
private theorem dMul (ha : a.degreeOf i ≤ m) (hb : b.degreeOf i ≤ k) :
    (a * b).degreeOf i ≤ m + k :=
  (degreeOf_mul_le i _ _).trans (Nat.add_le_add ha hb)

/-- Summing terms preserves a common bound. -/
private theorem dSum {α : Type} {s : Finset α} {p : α → MvPolynomial (Fin n) F128}
    (h : ∀ j ∈ s, (p j).degreeOf i ≤ m) : (∑ j ∈ s, p j).degreeOf i ≤ m :=
  (degreeOf_sum_le i s p).trans (Finset.sup_le h)

/-- A sum of two polynomials preserves their common bound. -/
private theorem dAdd (ha : a.degreeOf i ≤ m) (hb : b.degreeOf i ≤ m) :
    (a + b).degreeOf i ≤ m := (degreeOf_add_le i a b).trans (max_le ha hb)

/-- Each digit contributes at most the common factor degree. -/
private theorem dProd {p : Fin k → MvPolynomial (Fin n) F128}
    (h : ∀ j, (p j).degreeOf i ≤ m) : (∏ j, p j).degreeOf i ≤ k * m := by
  refine (degreeOf_prod_le i _ _).trans ?_
  simpa using Finset.sum_le_sum (s := Finset.univ) (fun j _ => h j)

/-- A product of multilinear factors costs one degree per factor. -/
private theorem dOne {p : Fin k → MvPolynomial (Fin n) F128}
    (h : ∀ j, (p j).degreeOf i ≤ 1) : (∏ j, p j).degreeOf i ≤ k :=
  (dProd h).trans (Nat.mul_one _).le

/-- Constant factors give a constant product in the selected coordinate. -/
private theorem dZero {p : Fin k → MvPolynomial (Fin n) F128}
    (h : ∀ j, (p j).degreeOf i ≤ 0) : (∏ j, p j).degreeOf i ≤ 0 :=
  (dProd h).trans (Nat.mul_zero _).le

/-- Public coefficients use no window coordinate. -/
private theorem dC {x : F128} : (C x).degreeOf i ≤ 0 := (degreeOf_C x i).le

/-- The record equality is multilinear. -/
private theorem dEq {x : Fin n → F128} : (equalityPolynomial x).degreeOf i ≤ 1 := by
  rw [equality_eq]
  exact eqPolynomial_degreeOf _ _

/-- Each record column is multilinear. -/
private theorem dRow {t : Vertex n → F128} : (recordColumn t).degreeOf i ≤ 1 := by
  rw [recordColumn, extension_eq]
  exact MLE_degreeOf _ _

/-- Each lane column is multilinear. -/
private theorem dLane {j : Fin (n+1)} {t : Fin 2 → Vertex n → F128} :
    (laneColumn t).degreeOf j ≤ 1 := by
  rw [laneColumn, extension_eq]
  exact MLE_degreeOf _ _

/-- A constant lane has degree zero in the low coordinate. -/
private theorem dFixed {t : Vertex n → F128} :
    (laneColumn (fun _ => t)).degreeOf 0 ≤ 0 := by
  rw [constant_lane, rename_lane]

/-- The lane degree counts only factors that read the lane. -/
private theorem dHead (r : PointerReads g f) (x : Fin g.logRamWords → F128)
    (t : Fin r.headTermCount) (rows : Vertex (g.recordBits f) → RecordRow f (g.shape f))
    (j : Fin (g.recordBits f + 1)) :
    degreeOf j (∏ k, laneColumn fun l s =>
      (r.headFactor x t k l).apply (rows s).baseAux) ≤
      if j = 0 then r.headLaneDegree else r.headDegree := by
  split
  · subst j
    refine (degreeOf_prod_le _ _ _).trans (le_trans ?_
      (Finset.le_sup (f := fun t => (Finset.univ.filter (fun k => r.headUsesLane t k)).card)
        (Finset.mem_univ t)))
    rw [← Nat.cast_id (Finset.univ.filter (fun k => r.headUsesLane t k)).card, ← Finset.sum_boole]
    apply Finset.sum_le_sum
    intro k _
    split
    · exact dLane
    · rename_i h
      have hoff := Bool.eq_false_iff.mpr h
      simp only [PointerReads.headFactor, hoff, Bool.false_eq_true, ↓reduceIte]
      exact dFixed
  · refine (dProd (m := 1) (fun _ => dLane)).trans ?_
    rw [mul_one]
    exact Finset.le_sup (f := r.headFactorCount) (Finset.mem_univ t)

/-- Formal bounds for a member before its degree guard. -/
def Bounded (p : PortMember O g f) (d : O.Data) : Prop :=
  ∀ j, (p.raw d).degreeOf j ≤ p.degrees j

/-- A bounded member's guard is transparent. -/
theorem Bounded.raw {p : PortMember O g f} {d : O.Data} (h : Bounded p d) :
    p.summand d = p.raw d := ite_eq_left h

variable (g : PortGeometry) (f : StraddleFamily) (r : PointerReads g f)
  (v : O.Data → PortTables g) (u : PortInput g) (p : FamilyParameters g f) (d : O.Data)

local macro "expandMember" : tactic => `(tactic|
  simp only [columnMember, formulaPolynomial, map_sum, map_prod, map_mul, map_add,
    public_subst, read_subst, aeval_C, algebraMap_eq])

/-- LinkCount multiplies one flag by the cycle digits. -/
theorem boundedCount : Bounded (linkCountMember g f r v u) d := by
  intro j
  unfold linkCountMember
  expandMember
  apply dSum
  intro flag _
  exact dMul dRow (dOne fun _ => dRow)

/-- GroupFlags uses one equality and two flags. -/
theorem boundedGroup : Bounded (groupFlagsMember g f v u p) d := by
  intro j
  unfold groupFlagsMember
  expandMember
  exact dSum fun _ _ => dSum fun _ _ => dMul (dMul (dMul dC dEq) dRow) dRow

/-- Each part of the record key uses at most two columns and one equality. -/
theorem boundedTable : Bounded (linkTableMember g f r v u) d := by
  intro j
  unfold linkTableMember
  expandMember
  refine dAdd (dSum fun _ _ => dMul (dMul dEq dRow) (dAdd (m := 1) ?_ (dMul dC dRow)))
    (dSum fun _ _ => dMul (dMul (dMul dC dEq) dRow) dRow)
  exact (dAdd (dMul dC dC) (dMul dC dC)).trans (Nat.zero_le _)

/-- One equality multiplies the quadratic mirror and padding checks. -/
theorem boundedCycle : Bounded (oneHotMember g f r v u p) d := by
  intro j
  unfold oneHotMember mirrorFormula
  expandMember
  refine dMul (k := 2) dEq ?_
  refine dAdd (dAdd (dAdd ?_ ?_) ?_) ?_
  · exact dSum fun _ _ => dMul (dMul dC dRow) dRow
  · exact dSum fun _ _ => (dMul dC dC).trans (Nat.zero_le _)
  · exact dRow.trans (show 1 ≤ 2 by decide)
  · exact dSum fun _ _ => dMul dRow dRow

/-- The RAM mirror uses the same quadratic check at the late record point. -/
theorem boundedBase : Bounded (portOneHotMember g f r v u p) d := by
  intro j
  unfold portOneHotMember mirrorFormula
  expandMember
  refine dMul (k := 2) dEq ?_
  refine dAdd (dAdd (dAdd ?_ ?_) ?_) ?_
  · exact dSum fun _ _ => dMul (dMul dC dRow) dRow
  · exact dSum fun _ _ => (dMul dC dC).trans (Nat.zero_le _)
  · exact dRow.trans (show 1 ≤ 2 by decide)
  · exact dSum fun _ _ => dMul dRow dRow

/-- Each carry product fits the largest carry path. -/
theorem boundedBounds : Bounded (portBoundsMember g f r v p) d := by
  intro j
  unfold portBoundsMember
  expandMember
  refine dSum fun _ _ => dSum fun t _ => dMul (dMul (dMul dC dEq) dRow) ?_
  refine (dProd (m := 1) fun _ => dRow).trans ?_
  rw [mul_one]
  exact Finset.le_sup (f := r.carryFactorCount) (Finset.mem_univ t)

/-- Only the lane selector contributes to the low degree of LinkWeights. -/
theorem boundedWeights : Bounded (linkWeightsMember g f r v u) d := by
  intro j
  unfold linkWeightsMember
  expandMember
  apply dSum
  intro flag _
  split
  · subst j
    unfold recordEquality
    refine dMul (k := 0) (dMul (dMul (m := 1) ?_ (rename_lane _).le) dFixed) ?_
    · exact (degreeOf_sub_le _ _ _).trans (max_le (by simp) (degreeOf_X_le _ _))
    · exact (dProd (m := 0) fun _ => dFixed).trans (by simp)
  · rename_i hj
    obtain ⟨i, rfl⟩ := Fin.exists_succ_eq_of_ne_zero hj
    refine dMul (dMul (dMul (m := 0) (k := 1) ?_ ?_) dLane) ?_
    · exact (degreeOf_sub_le _ _ _).trans (by simp [degreeOf_X_of_ne hj])
    · rw [recordEquality, degreeOf_rename_of_injective (Fin.succ_injective _)]
      exact dEq
    · exact dOne fun _ => dLane

/-- The flag is constant across lanes, leaving only the equality and old word. -/
theorem boundedOld : Bounded (portTableMember g f v u) d := by
  intro j
  unfold portTableMember
  expandMember
  split
  · subst j
    exact dSum fun _ _ => dMul (dMul (dMul dC dEq) dFixed) dLane
  · exact dSum fun _ _ => dMul (dMul (dMul dC dEq) dLane) dLane

/-- Access multiplies the cycle digits and the RAM path by a flag and equality. -/
theorem boundedAccess : Bounded (portAccessMember g f r v u) d := by
  intro j
  unfold portAccessMember
  expandMember
  refine dSum fun _ _ => dSum fun t _ => ?_
  have hh := dHead r u.shared.address t (v d f) j
  split at hh <;> rename_i hj <;> simp only [hj, ↓reduceIte]
  · subst j
    exact dMul (dMul (dMul (dMul (dMul dC dC) dEq) dFixed)
      (dZero fun _ => dFixed)) hh
  · exact dMul (dMul (dMul (dMul (dMul dC dC) dEq) dLane)
      (dOne fun _ => dLane)) hh

/-- The two write points occur in a sum, so they share one cycle degree bound. -/
theorem boundedWrite (r : PointerReads g .store) (p : FamilyParameters g .store) :
    Bounded (portWriteMember g r v u p) d := by
  intro j
  unfold portWriteMember
  expandMember
  cases h : p.protectionWeight <;> simp only [Option.map, Option.getD, map_zero, map_mul,
    map_prod, read_subst, aeval_C, algebraMap_eq]
  all_goals
    refine dSum fun _ _ => dSum fun t _ => ?_
    have hh := dHead r u.shared.address t (v d .store) j
  case none =>
    split at hh <;> rename_i hj <;> simp only [hj, ↓reduceIte]
    · subst j
      refine dMul (dMul (dMul dFixed dLane) (dAdd (m := 0)
        (dZero fun _ => dFixed) ?_)) hh
      simp
    · refine dMul (dMul (dMul dLane dLane) (dAdd (m := g.cycleChunks .store)
        (dOne fun _ => dLane) ?_)) hh
      exact (degreeOf_zero _).le.trans (Nat.zero_le _)
  case some =>
    split at hh <;> rename_i hj <;> simp only [hj, ↓reduceIte]
    · subst j
      refine dMul (dMul (dMul dFixed dLane) (dAdd (m := 0)
        (dZero fun _ => dFixed) ?_)) hh
      exact dMul dC (dZero fun _ => dFixed)
    · refine dMul (dMul (dMul dLane dLane) (dAdd (m := g.cycleChunks .store)
        (dOne fun _ => dLane) ?_)) hh
      exact (dMul dC (dOne fun _ => dLane)).trans (Nat.zero_add _).le

/-- The guard is redundant for every entry, including the optional store entry. -/
theorem allBounds : PortMemberDegreesRespected := by
  intro O g f r v u p d claim hc
  simp only [familyMemberClaims, List.mem_append, List.mem_cons, List.not_mem_nil,
    or_false] at hc
  rcases hc with ((h|h|h|h|h|h|h)|hw)|(h|h)
  · subst claim; exact boundedWeights g f r v u d
  · subst claim; exact boundedCount g f r v u d
  · subst claim; exact boundedTable g f r v u d
  · subst claim; exact boundedCycle g f r v u p d
  · subst claim; exact boundedGroup g f v u p d
  · subst claim; exact boundedOld g f v u d
  · subst claim; exact boundedAccess g f r v u d
  · cases f <;> simp only [writeMemberClaims, List.mem_singleton, List.not_mem_nil] at hw
    subst claim; exact boundedWrite g v u d r p
  · subst claim; exact boundedBounds g f r v p d
  · subst claim; exact boundedBase g f r v u p d

end BinaryJoltQed.Piop.Reduce.Ports
