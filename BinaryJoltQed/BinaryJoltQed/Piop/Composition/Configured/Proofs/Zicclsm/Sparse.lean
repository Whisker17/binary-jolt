import BinaryJoltQed.Piop.Composition.Proofs.Honest.LiveOuter
import BinaryJoltQed.Piop.Integer.Proofs.Physical

/-!
# Physical columns of the sparse outer members

An endpoint reads either a gather of native field values or a tensor on the
advice rectangles. Both operations preserve the degree bound of their weights,
including the odd cells of narrow interleaved words. Removing the public dummy
correction gives padded outputs on arbitrary commitments.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured.PhysicalSparse

open Interactive Hosted Integer Integer.Records Integer.Bridge Verifier.Transcript
open Integer.Records.SparseProof
open private weight from BinaryJoltQed.Piop.Integer.Records.Proofs.Sparse.Polynomial

abbrev Weights := ℕ → Fin (2 ^ wordBits) → F128

/-- A fixed column pairing preserves every coordinate bound on the endpoint weights. -/
structure Columns where
  read : MOpcode → MSource → Weights → F128
  bounded : ∀ {n : ℕ} {d : Fin n → ℕ} {w : (Fin n → F128) → Weights} (op : MOpcode)
    (source : MSource), (∀ i b, Bounded d (fun x => w x i b)) →
    Bounded d (fun x => read op source (w x))

def Columns.Holds (cols : Columns) (c : MEndpoint) : Prop :=
  c.value = cols.read c.opcode c.source c.weight

variable {n : ℕ} {d : Fin n → ℕ} {f : (Fin n → F128) → F128}

private theorem times (h : Bounded d f) (a : F128) : Bounded d (fun x => f x * a) := by
  simpa only [mul_comm a] using h.scale a

private theorem cond (p : Prop) [Decidable p] (h : Bounded d f) :
    Bounded d (fun x => if p then f x else 0) := by
  by_cases test : p
  · simpa only [ite_eq_left test]
  · simp only [ite_eq_right test]
    exact Bounded.const _

variable {bundle : OracleBundle} {layout : ConfiguredLayout}
  (view : BridgeView bundle) (placement : MPlacement layout)
  (data : bundle.Data)

set_option maxHeartbeats 220000 in
/-- Physical endpoint evaluation uses the pointer pullback at native sources. -/
def columns : Columns where
  read op source w :=
    match source.router with
    | some id => virtualClaim (fun rank bit =>
        match view.registration.placement.recordAt rank with
        | some (opcode, i) => if opcode = op then w i bit else 0
        | none => 0) (view.recordBit id.sourceId data)
    | none => tensorAt (committedTable view) data
        (placement.adviceClaim (committedTable view) ⟨op, source, w, 0⟩)
  bounded := by
    intro n d w op source h
    cases source.router with
    | some id =>
      apply Bounded.sum
      intro rank
      apply Bounded.sum
      intro bit
      apply times
      dsimp only
      cases view.registration.placement.recordAt rank with
      | none => exact Bounded.const _
      | some entry => exact cond _ (h _ _)
    | none =>
      apply Bounded.sum
      intro cycle
      apply Bounded.sum
      intro column
      apply times
      simp only [MPlacement.adviceClaim, ← Fin.sum_univ_eq_sum_range]
      apply Bounded.sum
      intro rank
      apply Bounded.sum
      intro bit
      refine cond (bit.val < op.width) ?_
      simp only [MEndpoint.onTiles]
      cases layout.rankRecord rank with
      | none =>
        dsimp only
        simp only [zero_mul]
        exact Bounded.const _
      | some entry =>
        dsimp only
        by_cases same : entry.1 = op
        · simp only [ite_eq_left same]
          split_ifs <;> exact times (h entry.2 bit) _
        · simp only [ite_eq_right same, zero_mul]
          exact Bounded.const _

/-- Coverage and the family opening fix the linear value of each normalized endpoint. -/
theorem endpoints {claims : MEndpoints} {plan : CyclePlan view} (order : EndpointOrder plan claims)
    (covered : (claims.values, data) ∈ coverageInputLanguage order.registeredView)
    (advice : ∀ c ∈ claims.advice, c.value = tensorAt (committedTable view) data
      (placement.adviceClaim (committedTable view) c))
    (none : ∀ c ∈ claims.advice, c.source.router = none) :
    ∀ c ∈ claims.native ++ claims.advice, (columns view placement data).Holds c := by
  rw [List.forall_mem_append, List.forall_mem_iff_get]
  constructor
  · intro i
    simp only [Columns.Holds, columns, order.source i]
    exact covered.1 i
  · intro c h
    simp only [Columns.Holds, columns, none c h]
    exact advice c h

variable (cols : Columns) (block : Block)

/-- Restore the padded value before it is inserted in the terminal formula. -/
def padded (source : MSource) (point : Fin block.logCapacity → F128)
    (w : Fin (2 ^ wordBits) → F128) : F128 :=
  let e := liveEndpoint block source point w 0
  cols.read block.opcode source e.weight + e.value

theorem padded_eq (source : MSource) (point : Fin block.logCapacity → F128)
    (w : Fin (2 ^ wordBits) → F128) (value : F128)
    (h : cols.Holds (liveEndpoint block source point w value)) :
    value = padded cols block source point w := by
  unfold padded
  unfold Columns.Holds at h
  dsimp only [liveEndpoint] at h ⊢
  rw [← h, zero_add, add_assoc, CharTwo.add_self_eq_zero, add_zero]

theorem padded_bound (source : MSource) (a : ℕ) {w : (Fin n → F128) → Fin (2 ^ wordBits) → F128}
    (hw : ∀ b, Bounded d (fun x => w x b)) :
    Bounded (fun j => window a block.logCapacity j + d j)
      (fun x => padded cols block source (subPoint x a block.logCapacity) (w x)) := by
  unfold padded
  apply Bounded.add
  · apply cols.bounded
    intro i b
    exact cond _ ((weight a block.logCapacity i).mul (hw b))
  · simp only [liveEndpoint, zero_add, ← Fin.sum_univ_eq_sum_range]
    apply Bounded.mul
    · exact (Bounded.const _).add (Bounded.sum fun i => weight a block.logCapacity i)
    · exact Bounded.sum fun b => times (hw b) _

end BinaryJoltQed.Piop.Composition.Configured.PhysicalSparse
