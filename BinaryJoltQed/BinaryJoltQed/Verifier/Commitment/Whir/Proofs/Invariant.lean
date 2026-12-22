import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Closing

/-!
# The state between opening levels

At level zero the bridge has already added the commit batch. Later levels receive a
deferred batch. The invariant records the sum of the weights so an empty commit batch
may be omitted from the walk.
-/

namespace BinaryJoltQed.Verifier.Whir.WalkProof

open Transcript

variable {st : State} {r : BitsOpening} {p : Opening} {d : Draws} {w : Walk} {i : Nat}

/-- Coordinates contributed by the first `i` levels. -/
def coords (d : Draws) (i : Nat) : Array F128 :=
  ((d.levels.toList.take i).flatMap fun l => l.rounds.toList.map Challenge.a).toArray

/-- Each level contributes one coordinate per fold round. -/
theorem coords_next (hi : i < d.levels.size) :
    coords d (i+1) = coords d i ++ d.levels[i]!.rounds.map Challenge.a := by
  apply Array.toList_inj.mp
  simp [coords, List.take_succ_eq_append_getElem (show i < d.levels.toList.length by simpa),
    getElem!_pos d.levels i hi]

/-- The coordinate count is also the offset of the next batch. -/
theorem coords_size (hd : d.Shaped st.schedule) (i : Nat) :
    (coords d i).size = st.schedule.offset i := by
  have eq : d.levels.toList.map (fun a => a.rounds.size) =
      st.schedule.levels.toList.map Level.k := by
    apply List.ext_getElem (by simp [hd.levels])
    intro j _ hj
    simp only [List.getElem_map, Array.getElem_toList]
    exact (hd.level j (by simpa using hj)).rounds
  unfold coords Schedule.offset
  rw [List.size_toArray, List.length_flatMap]
  simp only [List.length_map, Array.length_toList, List.map_take, eq]

/-- Appending the closing challenges completes the point. -/
theorem coords_end (hd : d.Shaped st.schedule) :
    coords d st.schedule.levels.size ++ d.closing = d.point := by
  apply Array.toList_inj.mp
  simp [coords, Draws.point, ← hd.levels, Array.toList_flatMap,
    List.take_of_length_le (show d.levels.toList.length ≤ d.levels.size by simp)]

/-- Appending the last entry extends the table of recorded results by one level. -/
theorem record_next {α : Type} (f : Nat → α) (i : Nat) :
    ((Array.range i).map f).push (f i) = (Array.range (i+1)).map f := by
  apply Array.toList_inj.mp
  simp [List.range_succ]

/-- The claim entering the fold, after the batch has been added. -/
noncomputable def afterBatch (st : State) (r : BitsOpening) (p : Opening) (d : Draws)
    (i : Nat) : F128 :=
  claimBefore st r p d i + (batchAt st p d i).claimSpec

/-- The batch awaiting its seeds at the next level. -/
noncomputable def deferred (st : State) (p : Opening) (d : Draws) (i : Nat) : Batch :=
  { lam := 0, gam := 0, offset := st.schedule.offset (i+1)
    positions := positionsAt st d i, values := foldedAt st p d i, samples := samplesAt p d i }

/-- The recorded results up to, but excluding, the level at index `i`. -/
structure Recorded (st : State) (r : BitsOpening) (p : Opening) (d : Draws)
    (i : Nat) (w : Walk) : Prop where
  q : w.q = coords d i
  batched : w.batched = (Array.range i).map (afterBatch st r p d)
  positions : w.positions = (Array.range i).map (positionsAt st d)
  folded : w.folded = (Array.range i).map (foldedAt st p d)

/-- The walk state just before entering level `i`, or before closing if all levels ran. -/
structure Before (st : State) (r : BitsOpening) (p : Opening) (d : Draws)
    (i : Nat) (w : Walk) : Prop extends Recorded st r p d i w where
  sigma : w.sigma = if i = 0 then afterBatch st r p d 0 else claimBefore st r p d i
  weight : (w.batches.toList.map fun b => b.eval d.point).sum =
    batchWeight st p d (max 1 i)
  root : i < st.schedule.levels.size → w.root = rootAt st p i
  pending : i < st.schedule.levels.size →
    w.pending = if i = 0 then none else some (deferred st p d (i-1))
  final : i = st.schedule.levels.size → w.finalValues = finalValues st p

/-- The state immediately before the fold rounds. -/
structure Entered (st : State) (r : BitsOpening) (p : Opening) (d : Draws)
    (i : Nat) (w : Walk) : Prop extends Recorded st r p d i w where
  sigma : w.sigma = afterBatch st r p d i
  weight : (w.batches.toList.map fun b => b.eval d.point).sum = batchWeight st p d (i+1)
  root : w.root = rootAt st p i

/-- At the bridge an empty commit batch contributes zero to both claim and weight. -/
theorem start (hs : st.WellFormed) (hd : d.Shaped st.schedule) (p : Opening)
    (hr : r.columns.size = 256) :
    Before st r p d 0 (Walk.start st
      (tau (partials r.columns r.columnPoint[7]!) d.alpha) (d.gamma₀.getD 0)) := by
  have pos := Schedule.valid_pos hs.valid
  have size : d.point.size ≤ 33 := by
    rw [Draws.point_size hs.valid hd, Schedule.mu]
    exact Nat.succ_le_succ (Schedule.rows hs.valid).2
  rw [partials_eq _ _ hr, tau_eq, Walk.start]
  split
  · rename_i h
    have he := Array.isEmpty_iff.mp h
    refine ⟨⟨by simp [coords], by simp, by simp, by simp⟩, ?_, ?_, fun _ => rfl, fun _ => rfl, fun e => by omega⟩
    · simp [afterBatch, claimBefore, batchAt, Batch.claimSpec, powerSpec, he]
    · simp [batchWeight, batchAt, Batch.weight, powerSpec, he]
  · refine ⟨⟨by simp [coords], by simp, by simp, by simp⟩, ?_, ?_, fun _ => rfl, fun _ => rfl, fun e => by omega⟩
    · simp [afterBatch, claimBefore, batchAt, Batch.claim_eq]
    · simp [batchWeight, batchAt, Batch.eval_eq _ _ size]

/-- The initial claim returned by the walk is the one entering the first fold. -/
theorem initial_claim (hs : st.WellFormed) (hd : d.Shaped st.schedule) (p : Opening)
    (hr : r.columns.size = 256) :
    (Walk.start st (tau (partials r.columns r.columnPoint[7]!) d.alpha) (d.gamma₀.getD 0)).sigma =
      afterBatch st r p d 0 := by
  exact (start hs hd p hr).sigma

/-- In a later level, adding the deferred batch advances the weight and the claim together. -/
theorem enter_next (hs : st.WellFormed) (hd : d.Shaped st.schedule)
    (h : Before st r p d (i+1) w) (hi : i+1 < st.schedule.levels.size) :
    let b := batchAt st p d (i+1)
    Entered st r p d (i+1)
      {w with sigma := w.sigma + b.claim, batches := w.batches.push b, pending := none} := by
  have weight : (w.batches.toList.map fun b => b.eval d.point).sum =
      batchWeight st p d (i+1) := by
    rw [h.weight, max_eq_right (by omega : 1 ≤ i+1)]
  refine ⟨⟨h.q,h.batched,h.positions,h.folded⟩, ?_, batchWeight_push hs hd weight, h.root hi⟩
  simp [h.sigma, Batch.claim_eq, afterBatch]

end BinaryJoltQed.Verifier.Whir.WalkProof
