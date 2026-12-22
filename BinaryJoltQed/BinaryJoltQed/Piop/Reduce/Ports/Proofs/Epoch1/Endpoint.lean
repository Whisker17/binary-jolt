import BinaryJoltQed.Piop.Reduce.Ports.Defs.Epoch1.Members
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Aliases
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Terminals

/-!
# The shared endpoint of an epoch-1 crossing family

All members of a family end at one point, where the first member sends the linear part of each
distinct read. Reads with the same alias have the same linear part, so each member's terminal,
which adds its read's own constant to the sent value, evaluates the read's extension there. The
terminal of every member of the family is then its summand at the endpoint, on a table whose ranks
past the capacity are unused. Each sent value is also a tensor claim: a weighted sum of the
committed cells of the allocated ranks.

## Main results

* `alias_linear`: a read and its alias have the same linear part.
* `fieldRead_eq_extension`: the terminal's value of a used read is its extension.
* `terminal_honest`: a member's terminal on the honest fields is its summand.
* `fieldOutputs_eq_cells`: a sent field is the weighted sum of the committed cells.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Epoch1

open BinaryJoltQed.Verifier.Transcript (F128)

variable {geometry : Geometry} {family : StraddleFamily}

open private direct_difference carry_difference from
  BinaryJoltQed.Piop.Reduce.Ports.Proofs.Aliases

section Lane

variable (u : SharedPoints geometry.ports) (p : Parameters geometry family)
  (row other : Row geometry family) (lane : Fin 2)

/-- In-range head indices select the specified head factor. -/
private theorem head_at {t k : ℕ} (ht : t < pointerChunks geometry.ports.logRamWords)
    (hk : k < pointerChunks geometry.ports.logRamWords) :
    (RecordRead.head t k).atLane u p row lane =
      ((pointerReads geometry.ports family).headFactor u.address ⟨t, ht⟩ ⟨k, hk⟩ lane).apply row.baseAux := by
  simp only [RecordRead.atLane, PointerReads.headTermCount, PointerReads.headFactorCount,
    StraddleShape.baseChunks, PortGeometry.shape, ht, hk, dite_true]

/-- The canonical head path has exactly the same carries at this digit. -/
private theorem canonical_head {t k : ℕ} (ht : t < pointerChunks geometry.ports.logRamWords)
    (hk : k < pointerChunks geometry.ports.logRamWords) :
    (RecordRead.head t k).alias.atLane u p row lane = (RecordRead.head t k).atLane u p row lane := by
  let t' := if t < k then 0 else min t (k + 1)
  have ht' : t' < pointerChunks geometry.ports.logRamWords := by unfold t'; split <;> omega
  have hin : headIncoming t' k = headIncoming t k := by
    unfold headIncoming t'
    apply decide_eq_decide.mpr
    split <;> omega
  have hout : headOutgoing t' k = headOutgoing t k := by
    unfold headOutgoing t'
    apply decide_eq_decide.mpr
    split <;> omega
  change (RecordRead.head t' k).atLane u p row lane = _
  rw [head_at _ _ _ _ ht' hk, head_at _ _ _ _ ht hk]
  simp only [PointerReads.headFactor, PointerReads.headUsesLane, hin, hout]
  rfl

/-- Above the lane digit, a path with no carry reads the unshifted digit. -/
private theorem upper_head (k : Fin (pointerChunks geometry.ports.logRamWords)) (hk : k.val ≠ 0) :
    (RecordRead.head 0 k.val).atLane u p row lane =
      (directRead u.address k).apply row.baseAux := by
  rw [head_at _ _ _ _ (by omega) k.isLt]
  simp only [PointerReads.headFactor, headIncoming, headOutgoing, PointerReads.headUsesLane,
    Nat.not_lt_zero, Nat.le_zero, hk, and_false, decide_false, Bool.toNat_false,
    beq_iff_eq, ite_false, Nat.add_zero, directRead, digit_apply]
  have hp := Nat.two_pow_pos (digitWidth geometry.ports.logRamWords k)
  simp only [Nat.zero_div, ite_true]
  refine congrArg₂ (· + ·) rfl ?_
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Nat.div_eq_of_lt (show j.val + 1 < 2 ^ digitWidth geometry.ports.logRamWords k by omega), ite_eq_left rfl]

/-- Unmirrored cycle reads have identical linear parts at every public point. -/
private theorem cycle_alias (k : Fin (geometry.shape family).cycleChunks)
    (h : ¬ (geometry.shape family).cycleMirrored k = true) (v : Fin geometry.ports.logCycles → F128) :
    ((pointerReads geometry.ports family).cycleRead u.read k).apply row.cycleAux -
      ((pointerReads geometry.ports family).cycleRead u.read k).apply other.cycleAux =
      ((pointerReads geometry.ports family).cycleRead v k).apply row.cycleAux -
        ((pointerReads geometry.ports family).cycleRead v k).apply other.cycleAux := by
  have hw : digitWidth geometry.ports.logCycles k = 1 := by simpa [StraddleShape.cycleMirrored] using h
  exact direct_difference k hw _ _ _ _

/-- At either lane the difference between two records is unchanged by a field alias. -/
private theorem lane_alias (r : RecordRead geometry family) (hr : ReadUsed r) :
    r.alias.atLane u p row lane - r.alias.atLane u p other lane =
      r.atLane u p row lane - r.atLane u p other lane := by
  cases r with
  | head t k =>
    rw [canonical_head u p row lane hr.1 hr.2, canonical_head u p other lane hr.1 hr.2]
  | carry t k =>
    obtain ⟨ht, hk⟩ := hr
    rw [RecordRead.alias]
    split
    · rename_i h
      let i : Fin (pointerChunks geometry.ports.logRamWords) := ⟨k, hk⟩
      refine Eq.trans (congrArg₂ (· - ·) (upper_head u p row lane i h.1)
        (upper_head u p other lane i h.1)) ?_
      simp only [RecordRead.atLane, PointerReads.carryFactorCount, PointerReads.carryProductCount,
        StraddleShape.baseChunks, PortGeometry.shape, ht, hk, dite_true]
      exact carry_difference i h.2 u.address row.baseAux other.baseAux
    · rfl
  | baseDirect k =>
    rw [RecordRead.alias]
    split
    · rfl
    · rename_i hk
      rw [upper_head u p row lane k hk, upper_head u p other lane k hk]
      rfl
  | cycleValue k | cycleLink k =>
    rw [RecordRead.alias]
    split
    · rfl
    · rename_i h
      exact cycle_alias u row other k h _
  | _ => rfl

end Lane

/-- **A read and its alias have the same linear part** at every lane point, for every row. In
characteristic two a one-bit digit reads coefficient one at every point, and a head factor's read
depends only on its digit's carries.
`crates/binary-jolt-verifier/src/stages/reduce/ports/linear.rs::Linear::alias_index` -/
theorem alias_linear (shared : SharedPoints geometry.ports) (params : Parameters geometry family)
    (row : Row geometry family) (lane : F128) (read : RecordRead geometry family)
    (used : ReadUsed read) :
    read.alias.atPoint shared params lane row - read.alias.constant shared params lane =
      read.atPoint shared params lane row - read.constant shared params lane := by
  simp only [RecordRead.constant, RecordRead.atPoint, add_sub_add_comm, ← mul_sub,
    lane_alias shared params row _ _ read used]

section Coverage

variable {g : Geometry} {f : StraddleFamily}

/-- Removing duplicate fields keeps the representative of every listed read. -/
private lemma field_mem {reads : List (RecordRead g f)} {read : RecordRead g f}
    (listed : read ∈ reads) : read.alias ∈ (reads.map RecordRead.alias).eraseDups :=
  List.mem_eraseDups.mpr (List.mem_map_of_mem listed)

/-- The plan keeps the representative of every read listed in a digit block. -/
private lemma base_entry {r : RecordRead g f} (chunk : Fin (g.shape f).baseChunks)
    (hr : r ∈ baseDigitFields g f chunk) : r.alias ∈ fieldPlan g f := by
  unfold fieldPlan
  apply field_mem
  have h : r ∈ (List.finRange (g.shape f).baseChunks).flatMap (baseDigitFields g f) :=
    List.mem_flatMap.mpr ⟨chunk, List.mem_finRange _, hr⟩
  simp only [List.mem_append, h, or_true, true_or]

/-- The three possible carry transitions all occur in the corresponding digit block. -/
private lemma head_entry (t k : ℕ) (ht : t < pointerChunks g.ports.logRamWords)
    (hk : k < pointerChunks g.ports.logRamWords) :
    (RecordRead.head (geometry := g) (family := f) t k).alias ∈ fieldPlan g f := by
  let i : Fin (g.shape f).baseChunks := ⟨k, hk⟩
  by_cases hlt : t < k
  · have he : (RecordRead.head t k : RecordRead g f).alias = (RecordRead.head 0 k).alias := by
      simp [RecordRead.alias, hlt]
    rw [he]
    exact base_entry i (by simp [baseDigitFields, i])
  by_cases hEq : t = k
  · subst t
    apply base_entry i
    by_cases h : k = 0 <;> simp [baseDigitFields, i, h]
  have he : (RecordRead.head t k : RecordRead g f).alias = (RecordRead.head (k + 1) k).alias := by
    simp [RecordRead.alias, hlt, min_eq_right (show k + 1 ≤ t by omega)]
  rw [he]
  have hj : k + 1 < (g.shape f).baseChunks := by
    change k + 1 < pointerChunks g.ports.logRamWords
    omega
  exact base_entry i (by simp [baseDigitFields, i, hj])

/-- In a zero-width RAM pointer every base bit vector equals the all-zero vector. -/
private lemma empty_base (h : ¬ 0 < (g.shape f).baseChunks)
    (row : Row g f) : row.baseAux = fun _ => false := by
  have hw : g.ports.logRamWords = 0 := by
    change ¬ 0 < (g.ports.logRamWords + 3) / 4 at h
    omega
  have hz : (g.shape f).baseAuxWidth = 0 := by
    change pointerWidth g.ports.logRamWords = 0
    rw [hw]
    rfl
  funext i
  exact False.elim (by have := i.isLt; omega)

/-- Each used read has an endpoint field, or its linear part vanishes identically. -/
private theorem plan_or_constant (r : RecordRead g f) (hr : ReadUsed r) :
    r.alias ∈ fieldPlan g f ∨
      ∀ (u : SharedPoints g.ports) (p : Parameters g f) (row : Row g f) (l : F128),
        r.atPoint u p l row = r.constant u p l := by
  cases r with
  | head t k => exact .inl (head_entry t k hr.1 hr.2)
  | carry t k =>
    obtain ⟨ht, hk⟩ := hr
    have hzero : t = 0 := by omega
    subst t
    exact .inl (base_entry ⟨k, hk⟩ (by simp [baseDigitFields]))
  | base =>
    by_cases h : 0 < (g.shape f).baseChunks
    · exact .inl (base_entry ⟨0, h⟩ (by simp [baseDigitFields]))
    · right
      intro u p row l
      simp only [RecordRead.constant, RecordRead.atPoint, RecordRead.atLane, Row.blank, Row.baseAt,
        empty_base h row]
  | basePadding =>
    by_cases h : 0 < (g.shape f).baseChunks
    · left
      unfold fieldPlan
      apply field_mem
      have hn : (List.finRange (g.shape f).baseChunks).isEmpty = false := by
        simp [h.ne']
      exact List.mem_append_right _ (by simp [hn])
    · right
      intro u p row l
      simp only [RecordRead.constant, RecordRead.atPoint, RecordRead.atLane, Row.blank, empty_base h row]
  | baseDirect i | baseMirror i =>
    exact .inl (base_entry i (by simp [baseDigitFields, show (g.shape f).baseMirrored i = true from hr]))
  | _ =>
    left
    unfold fieldPlan
    apply field_mem
    simp only [ReadUsed] at hr
    simp [hr, -List.mem_flatMap, Geometry.cycleChunks]

end Coverage

private theorem unused_read (shared : SharedPoints geometry.ports)
    (params : Parameters geometry family) (row : Row geometry family)
    (lane : Fin 2) (read : RecordRead geometry family) (used : ReadUsed read)
    (unused : row.Unused) :
    read.atLane shared params row lane = read.atLane shared params Row.blank lane := by
  have cycle := funext unused.1
  have base := funext unused.2.1
  cases read with
  | delta => simp only [RecordRead.atLane, Row.deltaAt, unused.2.2 used, Row.blank]
  | _ => simp only [RecordRead.atLane, Row.baseAt, base, cycle, Row.blank]

/-- **The terminal's value of a used read is its extension** at the endpoint, when the sent
fields are honest: either its alias is a sent field, or its linear part is zero. The sent fields
sum over the allocated ranks only, so the ranks past the capacity must be unused.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs::FamilyEnd::at` -/
theorem fieldRead_eq_extension (shared : SharedPoints geometry.ports)
    (params : Parameters geometry family)
    (table : Vertex (geometry.recordBits family) → Row geometry family)
    (point : Fin (geometry.recordBits family + 1) → F128) (read : RecordRead geometry family)
    (used : ReadUsed read) (unused : PastCapacityUnused geometry family table) :
    fieldRead shared params (point 0) (fieldValues shared params table point) read =
      MvPolynomial.eval point
        (laneColumn fun lane g => RecordRead.atLane shared params (table g) lane read) := by
  rw [fieldRead, Terminal.lane_sum]
  have linear :
      (((fieldPlan geometry family).idxOf? read.alias).map
        (fieldValues shared params table point)).getD 0 =
        ∑ g, equalityWeight (Fin.tail point) (vertexPoint g) *
          (read.atPoint shared params (point 0) (table g) - read.constant shared params (point 0)) := by
    cases h : (fieldPlan geometry family).idxOf? read.alias with
    | none =>
      have hc := (plan_or_constant read used).resolve_left (List.idxOf?_eq_none_iff.mp h)
      simp [hc]
    | some i =>
      obtain ⟨hi, he, _⟩ := List.idxOf?_eq_some_iff.mp h
      simp only [Option.map_some, Option.getD_some, fieldValues, dite_eq_left hi, fieldOutputs,
        List.get_eq_getElem, he, alias_linear _ _ _ _ _ used]
      refine Finset.sum_congr rfl fun g _ => ?_
      split
      · rfl
      · rename_i past
        have hg := unused g (Nat.le_of_not_lt past)
        simp only [RecordRead.atPoint, RecordRead.constant,
          unused_read shared params (table g) _ read used hg, sub_self, mul_zero]
  rw [linear]
  simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, Terminal.weights_sum, one_mul,
    sub_add_cancel, RecordRead.atPoint]

/-- A row read is affine if its differences on the single-cell rows recover its linear part. -/
private def RowAffine (f : Row geometry family → F128) : Prop :=
  ∀ row, (∑ cell, (f (Row.unit cell) - f Row.blank) * bitValue (row.cell cell)) =
    f row - f Row.blank

private theorem RowAffine.const (c : F128) : RowAffine (geometry := geometry)
    (family := family) (fun _ => c) := by
  intro row
  simp

private theorem RowAffine.cell (i : RowCell geometry family) :
    RowAffine (fun row : Row geometry family => bitValue (row.cell i)) := by
  have unit (j : RowCell geometry family) : (Row.unit j).cell i = decide (j = i) := by
    rcases i with i | i | i
    · rfl
    · rfl
    · rcases j with j | j | j <;>
        simp [Row.unit, Row.cell, BitVec.getLsbD_twoPow, Fin.ext_iff, eq_comm,
          -BitVec.getLsbD_eq_getElem]
  have blank : (Row.blank : Row geometry family).cell i = false := by
    rcases i with i | i | i <;> simp [Row.cell, Row.blank]
  intro row
  rw [Finset.sum_eq_single_of_mem i (Finset.mem_univ _)]
  · simp [unit, blank, bitValue]
  · intro j _ h
    simp [unit, blank, h, bitValue]

private theorem RowAffine.add {f g : Row geometry family → F128}
    (hf : RowAffine f) (hg : RowAffine g) : RowAffine (fun row => f row + g row) := by
  intro row
  simp only [add_sub_add_comm, add_mul, Finset.sum_add_distrib, hf row, hg row]

private theorem RowAffine.scale {f : Row geometry family → F128} (c : F128)
    (hf : RowAffine f) : RowAffine (fun row => c * f row) := by
  intro row
  simp only [← mul_sub, mul_assoc, ← Finset.mul_sum, hf row]

private theorem RowAffine.sum {ι : Type} [Fintype ι] {f : ι → Row geometry family → F128}
    (hf : ∀ k, RowAffine (f k)) : RowAffine (fun row => ∑ k, f k row) := by
  intro row
  simp only [← Finset.sum_sub_distrib, Finset.sum_mul]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun k _ => hf k row

private theorem row_affine (shared : SharedPoints geometry.ports)
    (params : Parameters geometry family) (lane : Fin 2) (read : RecordRead geometry family) :
    RowAffine (fun row => read.atLane shared params row lane) := by
  have hbase (a : AffineRead (geometry.shape family).baseAuxWidth) :
      RowAffine (fun row : Row geometry family => a.apply row.baseAux) := by
    unfold AffineRead.apply
    apply RowAffine.add (RowAffine.const _)
    apply RowAffine.sum
    exact fun i => RowAffine.scale _ (RowAffine.cell (.inr (.inl i)))
  have hcycle (a : AffineRead (geometry.shape family).cycleAuxWidth) :
      RowAffine (fun row : Row geometry family => a.apply row.cycleAux) := by
    unfold AffineRead.apply
    apply RowAffine.add (RowAffine.const _)
    apply RowAffine.sum
    exact fun i => RowAffine.scale _ (RowAffine.cell (.inl i))
  cases read with
  | delta =>
    simp only [RecordRead.atLane, Row.deltaAt, wordLift, Protocol.lift]
    apply RowAffine.sum
    intro i
    apply RowAffine.scale
    have small : i.val < 64 := i.isLt
    simp only [BitVec.getLsbD_extractLsb', small, decide_true, Bool.true_and]
    exact RowAffine.cell (.inr (.inr ⟨64 * lane.val + i.val, by omega⟩))
  | head t k | carry t k =>
    dsimp only [RecordRead.atLane]
    split
    · split
      · exact hbase _
      · exact RowAffine.const _
    · exact RowAffine.const _
  | base | baseDirect _ | baseMirror _ => exact hbase _
  | cycleRead _ | cycleValue _ | cycleLink _ | cycleMirror _ => exact hcycle _
  | cyclePadding =>
    dsimp only [RecordRead.atLane]
    apply RowAffine.sum
    exact fun i => RowAffine.scale _ (hcycle _)
  | basePadding =>
    dsimp only [RecordRead.atLane]
    apply RowAffine.sum
    exact fun i => RowAffine.scale _ (hbase _)

/-- **A sent field is a tensor claim on the committed cells**: every read is affine in the cells
of a row, so the field's value is the sum of the cell weights against the committed bits.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/claims.rs::tensor_claims` -/
theorem fieldOutputs_eq_cells (shared : SharedPoints geometry.ports)
    (params : Parameters geometry family)
    (table : Vertex (geometry.recordBits family) → Row geometry family)
    (point : Fin (geometry.recordBits family + 1) → F128)
    (index : Fin (fieldPlan geometry family).length) :
    fieldOutputs shared params table point index =
      ∑ g, ∑ cell, fieldWeight shared params point index g cell * bitValue ((table g).cell cell) := by
  let read := (fieldPlan geometry family).get index
  have affine : RowAffine (fun row => read.atPoint shared params (point 0) row) :=
    RowAffine.add (RowAffine.scale _ (row_affine shared params 0 read))
      (RowAffine.scale _ (row_affine shared params 1 read))
  unfold fieldOutputs
  refine Finset.sum_congr rfl fun g _ => ?_
  by_cases live : vertexIndex g < geometry.ports.recordCapacity family
  · simp only [fieldWeight, live, ↓reduceIte, mul_assoc, ← Finset.mul_sum]
    exact congrArg (equalityWeight (Fin.tail point) (vertexPoint g) * ·) (affine (table g)).symm
  · simp [fieldWeight, live]

open MvPolynomial

private theorem mirror_eval {k n : ℕ} {R : Type} (c : R → MvPolynomial (Fin n) F128)
    (a : R → F128) (z : Fin n → F128) (e : MvPolynomial (Fin n) F128)
    (s : Finset (Fin k)) (w b : Fin k → F128) (dir mir : Fin k → R) (pad : R) (used : MvPolynomial (Fin n) F128)
    (hd : ∀ i ∈ s, a (dir i) = eval z (c (dir i)))
    (hm : ∀ i ∈ s, a (mir i) = eval z (c (mir i)))
    (hp : a pad = eval z (c pad)) :
    let q := mirrorUsed e s w b dir mir pad used
    eval (Sum.elim a z) q = eval z (formulaPolynomial c q) := by
  have pub (e : MvPolynomial (Fin n) F128) : eval (Sum.elim a z) (publicFactor e) = eval z e := by
    rw [publicFactor, eval_rename]; rfl
  have var (r : R) : eval (Sum.elim a z) (readVariable r) = a r := by
    rw [readVariable, eval_X]; rfl
  have products : ∑ i ∈ s, w i * a (dir i) * a (mir i) =
      ∑ i ∈ s, w i * eval z (c (dir i)) * eval z (c (mir i)) :=
    Finset.sum_congr rfl fun i hi => by rw [hd i hi, hm i hi]
  simp only [mirrorUsed, formulaPolynomial, map_mul, map_add, map_sum, public_subst,
    read_subst, aeval_C, algebraMap_eq, pub, var, eval_C, hp, products]

private theorem eval_substitution {R : Type} {n : ℕ} (c : R → MvPolynomial (Fin n) F128)
    (z : Fin n → F128) (q : MvPolynomial (R ⊕ Fin n) F128) :
    eval z (formulaPolynomial c q) = eval (Sum.elim (fun r => eval z (c r)) z) q :=
  (Terminal.eval_formula _ _ _ _ (fun _ => rfl)).symm

local macro "evaluateMember" : tactic => `(tactic|
  (simp only [MemberKind.member, MemberKind.windowPoint, MemberKind.window,
    linkWeightsMember, linkCountMember,
    linkTableMember, portAccessMember, portWriteMember, portBoundsMember, laneMember, recordMember]
   erw [eval_substitution]
   simp only [map_sum, map_prod, map_add, map_mul, readVariable, eval_X, Sum.elim_inl,
    eval_C, publicFactor, eval_rename, Sum.elim_comp_inr]))

variable (geometry family)

/-- **A member's terminal on the honest fields is its summand** at the endpoint, when the ranks
past the capacity are unused. The record members read only lane-invariant reads, so their window
is the record point alone.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs::FamilyEnd::at` -/
theorem terminal_honest (input : Input geometry) (params : Parameters geometry family)
    (tables : Tables geometry) (point : Fin (geometry.recordBits family + 1) → F128)
    (kind : MemberKind) (listed : kind ∈ kinds family)
    (unused : PastCapacityUnused geometry family (tables family)) :
    (kind.member geometry family input params).terminal
        (fieldRead input.shared params (point 0) (fieldValues input.shared params (tables family) point))
        (kind.windowPoint geometry family point) =
      MvPolynomial.eval (kind.windowPoint geometry family point)
        ((kind.member geometry family input params).raw tables) := by
  let read := fieldRead input.shared params (point 0)
    (fieldValues input.shared params (tables family) point)
  have full (r : RecordRead geometry family) (hr : ReadUsed r) :
      read r = eval point (laneColumn fun lane g =>
        r.atLane input.shared params (tables family g) lane) :=
    fieldRead_eq_extension input.shared params _ point r hr unused
  have fixed (r : RecordRead geometry family) (hr : ReadUsed r)
      (same : ∀ row lane, r.atLane input.shared params row lane =
        r.atLane input.shared params row 0) :
      read r = eval (Fin.tail point) (recordColumn fun g =>
        r.atLane input.shared params (tables family g) 0) := by
    rw [full r hr]
    have hc : (fun lane g => r.atLane input.shared params (tables family g) lane) =
        fun (_ : Fin 2) g => r.atLane input.shared params (tables family g) 0 :=
      funext fun l => funext fun g => same _ l
    rw [hc, constant_lane, eval_rename]
    rfl
  unfold read at full fixed
  have head (t : Fin (geometry.baseChunks family)) (k : Fin (geometry.baseChunks family)) :=
    full (.head t k) ⟨t.isLt, k.isLt⟩
  have carry (k : Fin (geometry.baseChunks family)) :=
    fixed (.carry 0 k) ⟨Nat.zero_lt_succ 0, k.isLt⟩ (fun _ _ => rfl)
  have cycle (k : Fin (geometry.cycleChunks family)) := full (.cycleRead k) trivial
  cases kind with
  | linkWeights =>
    have link (k : Fin (geometry.cycleChunks family)) := full (.cycleLink k) trivial
    evaluateMember
    simp only [link]
  | linkCount =>
    have link (k : Fin (geometry.cycleChunks family)) :=
      fixed (.cycleLink k) trivial (fun _ _ => rfl)
    evaluateMember
    simp only [link]
  | linkTable =>
    evaluateMember
    rw [fixed .base trivial (fun _ _ => rfl)]
  | oneHot =>
    apply mirror_eval
    · intro i _; exact fixed _ trivial (fun _ _ => rfl)
    · intro i hi; exact fixed _ (Finset.mem_filter.mp hi).2 (fun _ _ => rfl)
    · exact fixed _ trivial (fun _ _ => rfl)
  | portOneHot =>
    apply mirror_eval
    · intro i hi; exact fixed _ (Finset.mem_filter.mp hi).2 (fun _ _ => rfl)
    · intro i hi; exact fixed _ (Finset.mem_filter.mp hi).2 (fun _ _ => rfl)
    · exact fixed _ trivial (fun _ _ => rfl)
  | portBounds =>
    evaluateMember
    simp only [carry]
  | portAccess =>
    evaluateMember
    simp only [head, cycle]
  | portWrite =>
    have store : family = .store := by cases family <;> simp_all only [kinds, List.mem_cons,
      List.not_mem_nil, reduceCtorEq, or_false]
    have value (k : Fin (geometry.cycleChunks family)) := full (.cycleValue k) store
    have delta := full .delta store
    evaluateMember
    cases params.protectionWeight <;>
      simp only [Option.map, Option.getD, map_zero, map_mul, map_prod, eval_C,
        eval_X, Sum.elim_inl, head, cycle, value, delta]

end BinaryJoltQed.Piop.Reduce.Ports.Epoch1
