import BinaryJoltQed.Exec.Committed
import BinaryJoltQed.Piop.Reduce.Cycles.Defs.Members

/-!
# Evaluating the native cycle summands

At the final cycle point, each factor can be read from the true trace column openings.
The chunk factors use the same restoration of digit zero as the executable verifier.
-/

namespace BinaryJoltQed.Piop.Reduce.Cycles

open Interactive MvPolynomial
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

/-- ArkLib's integer-indexed extension uses the cycle table's low-first bit order. -/
theorem eval_cycleMle {n : ℕ} (r : Fin n → F128) (f : Fin (2 ^ n) → F128) :
    eval r (cycleMle f) = EvalContext.mleAt r f := by
  rw [cycleMle, MLE'_eval, EvalContext.mleAt]
  refine Finset.sum_congr rfl fun i _ => ?_
  have hbits := funext (Exec.bits_finFunctionFinEquiv (F := F128) (finFunctionFinEquiv.symm i))
  rw [Equiv.apply_symm_apply] at hbits
  rw [← eq_eq_eqTilde, ← hbits]
  congr 1
  exact Finset.prod_congr rfl fun _ _ => add_right_comm _ _ _

/-- Interpolation in the second argument recovers the equality polynomial. -/
private theorem mleAt_equality {n : ℕ} (p r : Fin n → F128) :
    EvalContext.mleAt r (fun j => Protocol.eq p (bits j)) = Protocol.eq p r := by
  let f := fun j => Protocol.eq p (bits j)
  have hpoly : eqPolynomial p = cycleMle f := by
    refine eq_MLE_of_degreeOf_le_one_of_eval_zeroOne_eq (f ∘ finFunctionFinEquiv) _
      (eqPolynomial_degreeOf p) ?_
    intro v
    change eqTilde p (v : Fin n → F128) = Protocol.eq p (bits (finFunctionFinEquiv v))
    rw [eq_eq_eqTilde, funext (Exec.bits_finFunctionFinEquiv (F := F128) v)]
  rw [← eval_cycleMle, eq_eq_eqTilde p r, eqTilde, hpoly]

/-- The successor indicator extends first in the source cycle, then in the target cycle. -/
private theorem mleAt_successor {n : ℕ} (p r : Fin n → F128) :
    EvalContext.mleAt r (fun j => Protocol.next p (bits j)) = Protocol.next p r := by
  let f := fun a b : Fin (2 ^ n) => if b.val = a.val + 1 then (1 : F128) else 0
  let table := BooleanTable.ofTwo n n f
  have hnext (y : Fin n → F128) :
      Protocol.next p y = EvalContext.mleAt y fun j => EvalContext.mleAt p fun i => f i j := by
    rw [next_eq_MLE]
    change eval (Fin.append p y) (MLE table.eval) = _
    have heval := eval_cycleMle (Fin.append p y) (table.eval ∘ finFunctionFinEquiv.symm)
    erw [cycleMle, MLE', Function.comp_assoc, Equiv.symm_comp_self, Function.comp_id] at heval
    refine heval.trans ?_
    simpa only [Fin.append_left, Fin.append_right] using! Exec.extension_ofTwo f (Fin.append p y)
  rw [hnext r]
  refine congrArg (EvalContext.mleAt r) ?_
  funext j
  rw [hnext]
  simp [EvalContext.mleAt, eq_bits]

variable {admitted : Admitted} {O : OracleBundle}

/-- Restoring a digit commutes with extending the trace columns, including the affine digit zero. -/
private theorem mleAt_digit (view : TableView admitted O) (data : O.Data)
    (r : Fin admitted.logT → F128) (c : Fin (Layout.constraintChunks admitted.widths).length)
    (v : Fin (2 ^ digitWidth admitted.widths c)) :
    EvalContext.mleAt r (fun j => Tables.mirrorChunk admitted.widths
      (fun _ : Fin 1 => sheetZero (view.traceRow data j)) c v 0) =
    Tables.mirrorChunk admitted.widths (fun _ : Fin 1 => sheetZero (columnValuesAt view r data))
      c v 0 := by
  let rows := fun j => sheetZero (view.traceRow data j)
  let row := fun _ : Fin 1 => sheetZero (columnValuesAt view r data)
  have hcol (y : ℕ) : EvalContext.mleAt r (fun j => Tables.column rows j y) =
      Tables.column row 0 y := by
    by_cases hy : y < 256
    · by_cases hwidth : y < view.traceColumns <;>
        simp [Tables.column, rows, row, sheetZero, hy, hwidth, columnValuesAt, EvalContext.mleAt]
    · simp [Tables.column, hy, EvalContext.mleAt]
  exact Verifier.Stages.Reduce.mleAt_restoredEntry rows r _ hcol
    (fun w => chunkStartColumn admitted.widths c + w - 1) (digitWidth admitted.widths c) v

/-- Interchange the cycle and digit sums for either ordering of the chunk digits. -/
private theorem mleAt_chunk (view : TableView admitted O) (data : O.Data)
    (r : Fin admitted.logT → F128) (c : Fin (Layout.constraintChunks admitted.widths).length)
    (u : Fin (digitWidth admitted.widths c) → F128)
    (digit : Fin (2 ^ digitWidth admitted.widths c) → Fin (2 ^ digitWidth admitted.widths c)) :
    EvalContext.mleAt r (fun j => ∑ v, Protocol.eq u (bits v) * Tables.mirrorChunk admitted.widths
      (fun _ : Fin 1 => sheetZero (view.traceRow data j)) c (digit v) 0) =
    ∑ v, Protocol.eq u (bits v) * Tables.mirrorChunk admitted.widths
      (fun _ : Fin 1 => sheetZero (columnValuesAt view r data)) c (digit v) 0 := by
  simp only [EvalContext.mleAt, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun v _ => ?_
  rw [← mleAt_digit view data r c (digit v), EvalContext.mleAt, Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => mul_left_comm _ _ _

/-- A factor's table extends to its terminal value on the true trace column openings. -/
private theorem eval_factor (view : TableView admitted O) (data : O.Data)
    (r : Fin admitted.logT → F128) (factor : CycleFactor admitted view.traceColumns) :
    eval r (cycleMle (factor.table (view.traceRow data))) =
      factor.valueAt r (columnValuesAt view r data) := by
  rw [eval_cycleMle]
  cases factor with
  | equality p => exact mleAt_equality p r
  | successor p => exact mleAt_successor p r
  | column y => rfl
  | chunk c u => exact mleAt_chunk view data r c u id
  | flippedChunk c u => exact mleAt_chunk view data r c u Fin.rev

/-- On true column openings the terminal sum of products evaluates the native polynomial. -/
theorem eval_termsPolynomial (view : TableView admitted O) (data : O.Data)
    (r : Fin admitted.logT → F128) (terms : List (FactorTerm admitted view.traceColumns)) :
    eval r (termsPolynomial (view.traceRow data) terms) =
      termsValueAt r (columnValuesAt view r data) terms := by
  rw [termsPolynomial, map_list_sum, List.map_map, termsValueAt]
  refine congrArg List.sum (List.map_congr_left fun term _ => ?_)
  simp only [Function.comp_apply, FactorTerm.polynomial, map_mul, eval_C, map_list_prod,
    List.map_map, FactorTerm.valueAt]
  refine congrArg (term.1 * ·) (congrArg List.prod (List.map_congr_left fun factor _ => ?_))
  exact eval_factor view data r factor

end BinaryJoltQed.Piop.Reduce.Cycles
