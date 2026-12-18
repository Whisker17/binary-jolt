import BinaryJoltQed.Piop.Integer.Records.Proofs.Sparse.Polynomial

/-!
# Coordinate degrees and terminal values of each sparse summand

The auxiliary, decoder and comparison summands meet their coordinate degree bounds. The signed
comparison appends one sign value to the unsigned report.
-/

namespace BinaryJoltQed.Piop.Integer.Records.SparseProof

variable (op : MOpcode) (n : ℕ) (r : ℕ → MRecord) (tau : Fin n → SparseField)
  (xi : Fin 6 → SparseField) (alpha beta : SparseField) (live : ℕ)

/-- Each auxiliary factor is multilinear on the entire table. -/
theorem auxiliary_bound (a : AuxiliaryShape) (table : ℕ → SparseField)
    (gamma values : Fin a.claimCount → SparseField) :
    let member := auxiliaryMember a table gamma values
    Bounded member.degrees member.summand := by
  have weights : Bounded (n := a.variableCount) (fun _ => 1) (fun x =>
      ∑ c, gamma c * multilinearAt x (fun s => a.weight c s)) := by
    apply Bounded.sum
    exact fun c => (table_bound _).scale _
  exact weights.mul (table_bound table)

/-- Each low coordinate participates in the kernel and just one other decoder factor. -/
theorem decoder_bound (ps : List (DecoderPiece × SparseField × SparseField)) :
    let member := decoderMember op n r ps live
    Bounded member.degrees member.summand := by
  let d := decoderBitVariables op
  let axis := joint (n := d + 6 + n) (d + 6) n
  have kernel := axis 0 (d + 6) fun i j =>
    decoderKernel op (ps.map fun p => (p.1, p.2.1)) i (j % 2 ^ d) (j / 2 ^ d)
  have advice := axis 0 d fun i t => boolField ((truncate op.width (r i).advice.toNat).testBit t)
  have low := axis (d + 0) 3 fun i k => boolField (decide ((r i).position.val % 8 = k))
  have high := axis (d + 3) 3 fun i k => boolField (decide ((r i).position.val / 8 = k))
  have bound := (((kernel.mul advice).mul low).mul high).mono
    (e := fun j => if j.val < d + 6 then 2 else 4) (by
      intro j
      simp only [window, Nat.zero_add, Nat.add_zero, Nat.zero_le, true_and]
      split_ifs <;> omega)
  simp only [decoderMember, slice_slice _ _ 6 0 3 (by decide), slice_slice _ _ 6 3 3 (by decide)]
  exact bound

/-- The selected comparison has degree three in bits, two in positions, and five in records. -/
theorem comparison_bound :
    let member := comparisonMember op n r tau xi alpha beta live
    Bounded member.degrees member.summand := by
  let axis := joint (n := 12 + n) 12 n
  let source := comparisonSource op r
  have diff := (axis 0 6 (source 0)).add (axis 0 6 (source 1))
  have right := axis 6 6 (source 2)
  have mass := (axis (6 + 0) 3 (source 3)).mul (axis (6 + 3) 3 (source 4))
  have flag := axis (6 + 0) 0 (source 5)
  have nonzero := (Bounded.const 1).add (axis (6 + 0) 0 (source 6))
  have sign := axis (6 + 0) 0 (source 7)
  let target := fun x : Fin (12 + n) → SparseField =>
    let s := fun v => jointAt (subPoint x 12 n) (subPoint x (6 + 0) 0) (source v)
    if (comparisonOf op).target == .signedDivisor then
      (1 + s 6) * (1 + s 7 * (1 + s 5)) else 1 + s 6
  let schedule := fun j : Fin (12 + n) => if j.val < 6 then 3 else if j.val < 12 then 2 else 5
  let budget := fun j : Fin (12 + n) => if j.val < 6 then 0 else if j.val < 12 then 2 else 4
  let scalar := fun j : Fin (12 + n) => window 12 n j + window (6 + 0) 0 j
  let targetDegree := fun j => scalar j + (scalar j + scalar j)
  have targetBound : Bounded targetDegree target := by
    unfold target
    by_cases signed : (comparisonOf op).target == .signedDivisor
    · simp only [ite_eq_left signed]
      exact nonzero.mul ((Bounded.const 1).add (sign.mul ((Bounded.const 1).add flag)))
    · simp only [ite_eq_right signed]
      exact nonzero.mono (fun _ => Nat.le_add_right _ _)
  have degrees (j : Fin (12 + n)) :
      let record := window 12 n j
      let bit := window 0 6 j
      let position := window 6 6 j
      let digits := record + window (6 + 0) 3 j + (record + window (6 + 3) 3 j)
      let test := scalar j + (used 0 j + (record + bit))
      record + (bit + digits + test) ≤ schedule j ∧
      digits + scalar j + (record + position) ≤ budget j ∧
      position + targetDegree j ≤ budget j ∧
      record + (bit + budget j) ≤ schedule j := by
    simp only [schedule, budget, targetDegree, scalar, window, used, Nat.reduceAdd, Nat.zero_add,
      Nat.zero_le, true_and, j.isLt, and_true]
    split_ifs <;> omega
  obtain ⟨less, equal⟩ := indicators_bound (n := 12 + n)
  have compared := (less.mul diff).add (equal.mono (fun _ => Nat.le_add_right _ _))
  have test := (flag.mul compared).add (diff.mono (by intro j; omega))
  have body := (((equality 0 6 xi).scale alpha).mul mass).mul test
  have selected := (mass.mul flag).mul right
  have zero := (equality_zero 6 6).mul targetBound
  have result := ((equality 12 n tau).mul body).mono (e := schedule) (fun j => (degrees j).1)
  have out := (selected.mono (e := budget) (fun j => (degrees j).2.1)).add
    (zero.mono (fun j => (degrees j).2.2.1))
  have final := ((equality 12 n tau).mul (((equality_zero 0 6).scale beta).mul out)).mono
    (e := schedule) (fun j => (degrees j).2.2.2)
  have both := result.add final
  simp only [← mul_add] at both
  simp only [comparisonMember, slice_slice _ _ 6 0 3 (by decide),
    slice_slice _ _ 6 3 3 (by decide), slice_slice _ _ 6 0 0 (by decide)]
  exact both

/-- The eight candidate report components before the unsigned sign is dropped. -/
def comparisonValues (x : Fin (12 + n) → SparseField) (v : Fin 8) : SparseField :=
  let i := subPoint x 12 n
  let b := subPoint x 0 6
  let k := subPoint x 6 6
  match v with
  | 0 | 1 => jointAt i b (comparisonSource op r v)
  | 2 => jointAt i k (comparisonSource op r 2)
  | 3 => jointAt i (subPoint k 0 3) (comparisonSource op r 3)
  | 4 => jointAt i (subPoint k 3 3) (comparisonSource op r 4)
  | 5 | 6 | 7 => jointAt i (subPoint k 0 0) (comparisonSource op r v)

/-- Reading the first seven values always succeeds, and the eighth is needed only when signed. -/
private theorem report_selected (t : LessThanTarget) (s : Fin 8 → SparseField)
    (eq zero less equal body output : SparseField) :
    let report := fun i : Fin t.endpointCount => s (Fin.ofNat 8 i.val)
    let read := fun i : Fin 8 => drawAt report i.val
    comparisonSelected (t == .signedDivisor) eq (read 3 * read 4) zero less equal body output read =
      comparisonSelected (t == .signedDivisor) eq (s 3 * s 4) zero less equal body output s := by
  have read (j : Fin 8) (h : j.val < t.endpointCount) :
      drawAt (fun i : Fin t.endpointCount => s (Fin.ofNat 8 i.val)) j.val = s j := by
    rw [drawAt, dite_eq_left h]
    exact congrArg s (Fin.ext (Nat.mod_eq_of_lt j.isLt))
  have seven : 7 ≤ t.endpointCount := by cases t <;> decide
  dsimp only [comparisonSelected]
  rw [read 0 (by omega), read 1 (by omega), read 2 (by omega), read 3 (by omega),
    read 4 (by omega), read 5 (by omega), read 6 (by omega)]
  split
  · rename_i signed
    rw [read 7 (by rw [beq_iff_eq.mp signed]; decide)]
  · rfl

/-- The comparison terminal uses exactly the reported components of the summand. -/
theorem comparison_terminal :
    TerminalMatchesSummand (comparisonMember op n r tau xi alpha beta live) := by
  intro x
  let b := subPoint x 0 6
  let k := subPoint x 6 6
  let h := comparisonIndicators b k
  exact report_selected (comparisonOf op).target (comparisonValues op n r x)
    (pointEq tau (subPoint x 12 n)) (pointEq k 0) h.1 h.2 (alpha * pointEq xi b)
    (beta * pointEq b 0)

/-- The signed report appends the sign after the seven common values. -/
private theorem report_list (t : LessThanTarget) (s : Fin 8 → SparseField) :
    List.ofFn (fun i : Fin t.endpointCount => s (Fin.ofNat 8 i.val)) =
      [s 0, s 1, s 2, s 3, s 4, s 5, s 6] ++ (if t = .signedDivisor then [s 7] else []) := by
  cases t <;> rfl

/-- The catalog entry determines the endpoint length used by the member. -/
theorem ordered : ComparisonEndpointOrder := by
  intro block comparison present records tau xi alpha beta member point
  have known : comparisonOf block.opcode = comparison := by simp [comparisonOf, present]
  have order := report_list (comparisonOf block.opcode).target
    (comparisonValues block.opcode block.logCapacity records point)
  rw [← known]
  exact order

end BinaryJoltQed.Piop.Integer.Records.SparseProof
