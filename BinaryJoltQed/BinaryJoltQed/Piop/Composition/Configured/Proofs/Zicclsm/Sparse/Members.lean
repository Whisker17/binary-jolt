import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Sparse

/-!
# Sparse terminal formulas on physical columns

The registered comparison and decoder values determine the output vector
at the member's own tail point. The public terminal on these outputs has the
same degree schedule even when a source takes values outside the bit subfield.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured.PhysicalSparse

open Interactive Hosted Integer Integer.Records Integer.Bridge Verifier.Transcript
open Integer.Records.SparseProof
open private weight from BinaryJoltQed.Piop.Integer.Records.Proofs.Sparse.Polynomial
open private report_selected from BinaryJoltQed.Piop.Integer.Records.Proofs.Sparse.Bounds
open private cond from BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Sparse

variable (cols : Columns) (block : Block)

def PairHolds (p : List MEndpoint × List MEndpoint) : Prop :=
  (∀ c ∈ p.1, cols.Holds c) ∧ ∀ c ∈ p.2, cols.Holds c

def Realizes (m : HostedMemberData) : Prop :=
  ∃ out : (Fin m.variableCount → F128) → Fin m.endpointCount → F128,
    Bounded m.degrees (fun x => m.terminal x (out x)) ∧
    ∀ {t : ℕ} (p : Fin t → F128) (v : Fin m.endpointCount → F128),
      PairHolds cols (memberEndpoints p block (List.ofFn v)) →
      v = out (tailPoint m.variableCount p)

private def digit (i : Fin block.logCapacity → F128) (p : Fin 6 → F128) (c : Fin 2) :=
  padded cols block (.digit c) i fun b =>
    if b.val < 8 then cubeWeight (subPoint p (3 * c.val) 3) b else 0

private def key (i : Fin block.logCapacity → F128) (p : Fin wordBits → F128)
    (k : ComparisonKey) : F128 :=
  let low := fun b : Fin (2 ^ wordBits) =>
    if b.val < block.opcode.width then cubeWeight p b else 0
  match k with
  | .word field => padded cols block (.word field) i low
  | .complement field _ => padded cols block (.word field) i fun b =>
    low b + if b.val = block.opcode.width - 1 then ∑ j, low j else 0

private def scalar (i : Fin block.logCapacity → F128) (s : MSource) (k : ℕ) :=
  padded cols block s i fun b => if b.val = k then 1 else 0

private theorem key_eq (i : Fin block.logCapacity → F128) (p : Fin wordBits → F128)
    (k : ComparisonKey) (v : F128) (h : cols.Holds (keyEndpoint block i p k v)) :
    v = key cols block i p k := by
  cases k <;> exact padded_eq cols block _ _ _ _ h

variable {n : ℕ}

private theorem key_bound (a b : ℕ) (k : ComparisonKey) :
    Bounded (n := n) (fun j => window a block.logCapacity j + window b 6 j)
      (fun x => key cols block (subPoint x a block.logCapacity) (subPoint x b 6) k) := by
  cases k with
  | word f =>
    apply padded_bound
    exact fun i => cond _ (weight b 6 _)
  | complement f _ =>
    apply padded_bound
    intro i
    apply Bounded.add
    · exact cond _ (weight b 6 _)
    · refine cond (i.val = block.opcode.width - 1) ?_
      exact Bounded.sum fun j => cond _ (weight b 6 _)

private theorem digit_bound (a b : ℕ) (c : Fin 2) :
    Bounded (n := n) (fun j => window a block.logCapacity j + window (b + 3 * c.val) 3 j)
      (fun x => digit cols block (subPoint x a block.logCapacity) (subPoint x b 6) c) := by
  simp only [digit, slice_slice _ _ 6 (3 * c.val) 3 (by omega)]
  apply padded_bound
  exact fun i => cond _ (weight _ _ _)

private theorem scalar_bound (a b : ℕ) (s : MSource) (i : ℕ) :
    Bounded (n := n) (fun j => window a block.logCapacity j + window b 0 j)
      (fun x => scalar cols block (subPoint x a block.logCapacity) s i) := by
  apply padded_bound
  exact fun _ => Bounded.const _

private def comparison (x : Fin (12 + block.logCapacity) → F128) (v : Fin 8) : F128 :=
  let i := subPoint x 12 block.logCapacity
  let b := subPoint x 0 6
  let k := subPoint x 6 6
  match v with
  | 0 => key cols block i b (comparisonOf block.opcode).left
  | 1 => key cols block i b (comparisonOf block.opcode).right
  | 2 => key cols block i k (comparisonOf block.opcode).right
  | 3 => digit cols block i k 0
  | 4 => digit cols block i k 1
  | 5 => scalar cols block i (.flag .keysDiffer) 0
  | 6 => scalar cols block i (.flag .zeroDivisor) 0
  | 7 => scalar cols block i (.word .rs2) (block.opcode.width - 1)

private def report (x : Fin (12 + block.logCapacity) → F128)
    (v : Fin (comparisonOf block.opcode).target.endpointCount) :=
  comparison cols block x (Fin.ofNat 8 v.val)

variable (r : ℕ → MRecord) (tau : Fin block.logCapacity → F128)
  (xi : Fin 6 → F128) (alpha beta : F128)

private theorem comparison_bound :
    let m := comparisonMember block.opcode block.logCapacity r tau xi alpha beta block.records
    Bounded m.degrees (fun x => m.terminal x (report cols block x)) := by
  let n := block.logCapacity
  let op := block.opcode
  have diff := (key_bound (n := 12 + n) cols block 12 0 (comparisonOf op).left).add
    (key_bound cols block 12 0 (comparisonOf op).right)
  have right := key_bound (n := 12 + n) cols block 12 6 (comparisonOf op).right
  have mass := (digit_bound (n := 12 + n) cols block 12 6 0).mul (digit_bound cols block 12 6 1)
  have flag := scalar_bound (n := 12 + n) cols block 12 6 (.flag .keysDiffer) 0
  have nonzero := (Bounded.const 1).add
    (scalar_bound (n := 12 + n) cols block 12 6 (.flag .zeroDivisor) 0)
  have sign := scalar_bound (n := 12 + n) cols block 12 6 (.word .rs2) (op.width - 1)
  let target := fun x : Fin (12 + n) → SparseField =>
    let s := comparison cols block x
    if (comparisonOf op).target == .signedDivisor then
      (1 + s 6) * (1 + s 7 * (1 + s 5)) else 1 + s 6
  have targetBound : Bounded (fun j => if 12 ≤ j.val then 3 else 0) target := by
    unfold target
    by_cases signed : (comparisonOf op).target == .signedDivisor
    · simp only [ite_eq_left signed]
      apply (nonzero.mul ((Bounded.const 1).add (sign.mul ((Bounded.const 1).add flag)))).mono
      intro j
      simp only [window]
      split_ifs <;> omega
    · simp only [ite_eq_right signed]
      apply nonzero.mono
      intro j
      simp only [window]
      split_ifs <;> omega
  obtain ⟨less, equal⟩ := indicators_bound (n := 12 + n)
  have compared := (less.mul diff).add (equal.mono (by intro j; omega))
  have test := (flag.mul compared).add (diff.mono (by intro j; omega))
  have body := (((equality 0 6 xi).scale alpha).mul mass).mul test
  have selected := (mass.mul flag).mul right
  have zero := (equality_zero 6 6).mul targetBound
  let schedule := fun j : Fin (12 + n) => if j.val < 6 then 3 else if j.val < 12 then 2 else 5
  have result := ((equality 12 n tau).mul body).mono (e := schedule) (by
    intro j
    simp only [n, window, used, schedule, Nat.zero_add, Nat.zero_le, true_and]
    split_ifs <;> omega)
  let budget := fun j : Fin (12 + n) => if j.val < 6 then 0 else if j.val < 12 then 2 else 4
  have out := (selected.mono (e := budget) (by
    intro j
    simp only [n, window, budget]
    split_ifs <;> omega)).add (zero.mono (by
      intro j
      simp only [n, window, budget]
      split_ifs <;> omega))
  have final := ((equality 12 n tau).mul (((equality_zero 0 6).scale beta).mul out)).mono
    (e := schedule) (by
      intro j
      simp only [n, window, schedule, budget]
      split_ifs <;> omega)
  have both := result.add final
  simp only [← mul_add] at both
  obtain ⟨p, bound, eval⟩ := both
  refine ⟨p, bound, ?_⟩
  intro x
  refine (eval x).trans ?_
  let b := subPoint x 0 6
  let k := subPoint x 6 6
  let h := comparisonIndicators b k
  exact (report_selected (comparisonOf op).target (comparison cols block x)
    (pointEq tau (subPoint x 12 n)) (pointEq k 0) h.1 h.2 (alpha * pointEq xi b)
    (beta * pointEq b 0)).symm

private def decoded
    (x : Fin (decoderBitVariables block.opcode + 6 + block.logCapacity) → F128) (v : Fin 3) :=
  let d := decoderBitVariables block.opcode
  let i := subPoint x (d + 6) block.logCapacity
  let b := subPoint x 0 d
  let k := subPoint x d 6
  match v with
  | 0 => padded cols block (.word .advice) i fun t =>
      if t.val < block.opcode.width then cubeWeight b t else 0
  | 1 => digit cols block i k 0
  | 2 => digit cols block i k 1

private theorem decoder_bound (ps : List (DecoderPiece × F128 × F128)) :
    let m := decoderMember block.opcode block.logCapacity r ps block.records
    Bounded m.degrees (fun x => m.terminal x (decoded cols block x)) := by
  let d := decoderBitVariables block.opcode
  let t := d + 6 + block.logCapacity
  have kernel := joint (n := t) (d + 6) block.logCapacity 0 (d + 6) fun i j =>
    decoderKernel block.opcode (ps.map fun p => (p.1, p.2.1)) i (j % 2 ^ d) (j / 2 ^ d)
  have advice : Bounded (n := t) (fun j => window (d + 6) block.logCapacity j + window 0 d j)
      (fun x => decoded cols block x 0) :=
    padded_bound cols block (.word .advice) (d + 6) (w := fun x b =>
      if b.val < block.opcode.width then cubeWeight (subPoint x 0 d) b else 0)
        (fun b => cond _ (weight _ _ _))
  have low := digit_bound (n := t) cols block (d + 6) d 0
  have high := digit_bound (n := t) cols block (d + 6) d 1
  apply (((kernel.mul advice).mul low).mul high).mono
  intro j
  simp only [decoderMember, window, Nat.zero_add, Nat.zero_le, true_and,
    Fin.val_zero, Fin.val_one, d]
  split_ifs <;> omega


private theorem of_fn {n : ℕ} (f : Fin n → F128) (i : ℕ) (h : i < n) :
    (List.ofFn f).getD i 0 = f ⟨i, h⟩ := by
  simp [List.getD, h]

theorem decoder_realizes (present : SparseShape.hasDecoder block.opcode = true)
    (ps : List (DecoderPiece × F128 × F128)) :
    Realizes cols block (decoderMember block.opcode block.logCapacity r ps block.records) := by
  refine ⟨decoded cols block, decoder_bound cols block r ps, ?_⟩
  intro t p
  change ∀ v : Fin 3 → F128, PairHolds cols (memberEndpoints p block (List.ofFn v)) →
    v = decoded cols block (tailPoint _ p)
  intro v h
  unfold memberEndpoints at h
  rw [present] at h
  simp only [PairHolds, ↓reduceIte, List.ofFn_succ (n := 1),
    List.ofFn_succ (n := 0), List.ofFn_zero, List.forall_mem_cons, List.not_mem_nil,
    false_implies, implies_true, and_true, Nat.add_zero, Fin.val_zero, Fin.val_succ, Nat.reduceAdd, of_fn v 0 (by decide),
    of_fn v 1 (by decide), of_fn v 2 (by decide)] at h
  obtain ⟨a, b, c⟩ := h
  funext i
  fin_cases i
  · have value := padded_eq cols block _ _ _ _ a
    exact value
  · have low := padded_eq cols block _ _ _ _ b
    exact low
  · have high := padded_eq cols block _ _ _ _ c
    exact high


theorem comparison_realizes (absent : SparseShape.hasDecoder block.opcode = false) :
    Realizes cols block (comparisonMember block.opcode block.logCapacity r tau xi alpha beta
      block.records) := by
  refine ⟨report cols block, comparison_bound cols block r tau xi alpha beta, ?_⟩
  intro t p
  change ∀ v : Fin (comparisonOf block.opcode).target.endpointCount → F128,
    PairHolds cols (memberEndpoints p block (List.ofFn v)) →
      v = fun i => comparison cols block (tailPoint _ p) (Fin.ofNat 8 i.val)
  cases target : (comparisonOf block.opcode).target <;> intro v h <;>
    unfold memberEndpoints at h <;> rw [absent] at h
  all_goals
    simp only [PairHolds, target, ↓reduceIte, Bool.false_eq_true, reduceCtorEq, List.ofFn_succ (n := 1),
      List.ofFn_succ (n := 0), List.ofFn_zero, List.forall_mem_cons, List.not_mem_nil,
      List.forall_mem_append, false_implies, implies_true, and_true, Nat.add_zero, Fin.val_zero,
      Fin.val_succ, Nat.reduceAdd, of_fn v 0 (by decide), of_fn v 1 (by decide),
      of_fn v 2 (by decide), of_fn v 3 (by decide), of_fn v 4 (by decide),
      of_fn v 5 (by decide), of_fn v 6 (by decide)] at h
  case divisor =>
    obtain ⟨⟨a, b, c, f, g⟩, d, e⟩ := h
    funext i
    fin_cases i
    · exact key_eq cols block _ _ _ _ a
    · exact key_eq cols block _ _ _ _ b
    · exact key_eq cols block _ _ _ _ c
    · exact padded_eq cols block _ _ _ _ d
    · exact padded_eq cols block _ _ _ _ e
    · exact padded_eq cols block _ _ _ _ f
    · exact padded_eq cols block _ _ _ _ g
  case signedDivisor =>
    rw [of_fn v 7 (by decide)] at h
    obtain ⟨⟨⟨a, b, c, f, g⟩, sign⟩, d, e⟩ := h
    funext i
    fin_cases i
    · exact key_eq cols block _ _ _ _ a
    · exact key_eq cols block _ _ _ _ b
    · exact key_eq cols block _ _ _ _ c
    · exact padded_eq cols block _ _ _ _ d
    · exact padded_eq cols block _ _ _ _ e
    · exact padded_eq cols block _ _ _ _ f
    · exact padded_eq cols block _ _ _ _ g
    · exact padded_eq cols block _ _ _ _ sign

end BinaryJoltQed.Piop.Composition.Configured.PhysicalSparse
