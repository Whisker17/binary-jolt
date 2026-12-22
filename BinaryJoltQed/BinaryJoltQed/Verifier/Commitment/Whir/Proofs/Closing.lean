import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Checks
import BinaryJoltQed.Verifier.Commitment.Whir.Draws
import BinaryJoltQed.Verifier.Commitment.Whir.Batch
import BinaryJoltQed.Verifier.Commitment.Whir.Bridge
import BinaryJoltQed.Verifier.Commitment.Whir.Code
import BinaryJoltQed.Verifier.Commitment.Whir.Spec.Accepts

/-!
# The closing identity

The last coordinates are the scalar closing challenges. Their number is the dimension
of the final message. These counts rule out every size error in the closing check.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript

variable {st : State} {r : BitsOpening} {p : Opening} {d : Draws}

/-- The last message supplies the complete vector of final values. -/
theorem finalValues_size (hs : st.WellFormed) (hp : p.Shaped st.schedule) :
    (finalValues st p).size = 2 ^ st.schedule.res := by
  let i := st.schedule.levels.size - 1
  have pos := Schedule.valid_pos hs.valid
  have hi : i < st.schedule.levels.size := by unfold i; omega
  have pi : i < p.levels.size := by rw [hp.levels]; exact hi
  have hm := (hp.level i hi).message
  unfold finalValues
  rw [getElem!_pos p.levels i pi]
  cases he : p.levels[i].message with
  | next =>
    rw [he] at hm
    obtain ⟨lt, _⟩ := hm
    unfold i at lt
    omega
  | final =>
    rw [he] at hm
    exact hm.2

/-- Removing all fold coordinates leaves just the closing challenges. -/
theorem Draws.closing_suffix (hs : st.WellFormed) (hd : d.Shaped st.schedule) :
    d.point.extract (st.schedule.mu - st.schedule.res) d.point.size = d.closing := by
  let a := d.levels.flatMap (fun l => l.rounds.map Challenge.a)
  have size : a.size + d.closing.size = st.schedule.mu := by
    rw [← Array.size_append]
    exact Draws.point_size hs.valid hd
  have off : st.schedule.mu - st.schedule.res = a.size := by rw [← size, hd.closing]; omega
  rw [off]
  change (a ++ d.closing).extract a.size (a ++ d.closing).size = d.closing
  apply Array.ext (by simp)
  intro i _ _
  rw [Array.getElem_extract, Array.getElem_append_right (by omega)]
  simp

/-- The sum of batch contributions after the first `i` batches have entered the walk. -/
noncomputable def batchWeight (st : State) (p : Opening) (d : Draws) (i : Nat) : F128 :=
  ((List.range i).map fun j => (batchAt st p d j).weight d.point).sum

/-- Evaluating an additional batch adds its specified weight. -/
theorem batchWeight_push (hs : st.WellFormed) (hd : d.Shaped st.schedule)
    {bs : Array Batch} {i : Nat}
    (h : (bs.toList.map fun b => b.eval d.point).sum = batchWeight st p d i) :
    ((bs.push (batchAt st p d i)).toList.map fun b => b.eval d.point).sum =
      batchWeight st p d (i+1) := by
  have size : d.point.size ≤ 33 := by
    rw [Draws.point_size hs.valid hd, Schedule.mu]
    exact Nat.succ_le_succ (Schedule.rows hs.valid).2
  rw [Array.toList_push, List.map_append, List.sum_append, h]
  simp [batchWeight, List.range_succ, Batch.eval_eq _ _ size]

/-- With the final point and batch weights fixed, the verifier checks exactly the closing
identity and returns its two sides.
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::run` -/
theorem closingIdentity_ok_iff (hs : st.WellFormed) (hp : p.Shaped st.schedule)
    (hd : d.Shaped st.schedule) (hr : r.rowPoint.size = st.geometry.logRows)
    {w : Walk} (hq : w.q = d.point) (hv : w.finalValues = finalValues st p)
    (hw : (w.batches.toList.map fun b => b.eval d.point).sum =
      batchWeight st p d st.schedule.levels.size) {out : F128 × F128} :
    closingIdentity st.schedule r d.alpha w = .ok out ↔
      w.sigma = mleSpec (finalValues st p) d.closing * finalWeight st r p d ∧
      out = (w.sigma, mleSpec (finalValues st p) d.closing * finalWeight st r p d) := by
  have size := Draws.point_size hs.valid hd
  have start : ¬d.point.size < st.schedule.mu - st.schedule.res := by omega
  have table : (#[r.columnPoint[7]!] ++ r.rowPoint).size = d.point.size := by
    simp [size, Schedule.mu, hr, hs.geometry, Nat.add_comm]
  have small : ¬64 < d.closing.size := by
    have h := Schedule.valid_total hs.valid
    have bound := (Schedule.rows hs.valid).2
    unfold Schedule.mu at h
    rw [hd.closing]
    omega
  have count : (finalValues st p).size = 2 ^ d.closing.size := by
    rw [hd.closing, finalValues_size hs hp]
  have weight : bridgeWeight (#[r.columnPoint[7]!] ++ r.rowPoint) d.point d.alpha +
      (w.batches.toList.map fun b => b.eval d.point).sum = finalWeight st r p d := by
    rw [bridgeWeight_eq _ _ _ table, hw]
    rfl
  have ne : (finalValues st p).isEmpty = false := by simp [Array.isEmpty, count]
  have no : ¬(d.closing.size < 64 ∧ 2 ^ d.closing.size < (finalValues st p).size) := by
    rw [count]; simp
  simp only [closingIdentity, hq, hv, start, ↓reduceIte, weight, Draws.closing_suffix hs hd,
    ne, Bool.not_false, small, no, evalFinal_eq _ _ count, pure, Except.pure,
    Bind.bind, Except.bind]
  by_cases h : w.sigma = mleSpec (finalValues st p) d.closing * finalWeight st r p d <;>
    simp [h, eq_comm, throw, throwThe, MonadExceptOf.throw]

end BinaryJoltQed.Verifier.Whir
