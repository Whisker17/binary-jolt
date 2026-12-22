import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Authentication
import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Branch
import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Invariant
import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Steps

/-!
# Completing a level

The root, lane and overflow fix the authentication result. A nonfinal message defers
the batch of folded values. A final message checks those values against the final code.
-/

namespace BinaryJoltQed.Verifier.Whir.WalkProof

open Transcript

variable {st : State} {r : BitsOpening} {t : TypedOpening} {d : Draws} {w : Walk} {i : Nat}

/-- The two local checks at a level. Only the last level compares the final code. -/
def Good (st : State) (p : Opening) (d : Draws) (i : Nat) : Prop :=
  Opens st.suite (rootAt st p i) st.schedule.levels[i]!.d st.schedule.levels[i]!.leafBytes
    (positionsAt st d i) p.levels[i]!.leaves p.levels[i]!.digests ∧
  (i+1 = st.schedule.levels.size →
    foldedAt st p d i = (positionsAt st d i).map fun x =>
      encode st.schedule.res (fun j => (finalValues st p)[j]!) (ofRaw x))

/-- The update after the fold rounds. -/
noncomputable def foldResult (p : Opening) (d : Draws) (i : Nat) (w : Walk) : Walk :=
  { w with sigma := claimRounds w.sigma p.levels[i]!.rounds d.levels[i]!.rounds
           batched := w.batched.push w.sigma, lane := d.levels[i]!.rounds
           q := w.q ++ d.levels[i]!.rounds.map Challenge.a }

/-- The state if all local checks succeed. -/
noncomputable def completeResult (st : State) (p : Opening) (d : Draws) (i : Nat)
    (w : Walk) : Walk :=
  let v := { w with positions := w.positions.push (positionsAt st d i)
                    folded := w.folded.push (foldedAt st p d i) }
  match p.levels[i]!.message with
  | .next root _ _ => { v with root, pending := some (deferred st p d i) }
  | .final vs _ => { v with finalValues := vs }

private theorem level_shape (hp : t.proof.Shaped st.schedule) (hi : i < st.schedule.levels.size) :
    LevelProof.Shaped st.schedule i st.schedule.levels[i] t.proof.levels[i]! := by
  rw [getElem!_pos t.proof.levels i (by rw [hp.levels]; exact hi)]
  exact hp.level i hi

private theorem draw_shape (hd : d.Shaped st.schedule) (hi : i < st.schedule.levels.size) :
    LevelDraws.Shaped st.schedule i st.schedule.levels[i] d.levels[i]! := by
  rw [getElem!_pos d.levels i (by rw [hd.levels]; exact hi)]
  exact hd.level i hi

private theorem result (hp : t.proof.Shaped st.schedule) (hd : d.Shaped st.schedule)
    (hi : i < st.schedule.levels.size) (h : Entered st r t.proof d i w) :
    Before st r t.proof d (i+1) (completeResult st t.proof d i (foldResult t.proof d i w)) := by
  have di : i < d.levels.size := by rw [hd.levels]; exact hi
  have hm := (level_shape hp hi).message
  have q : (foldResult t.proof d i w).q = coords d (i+1) := by
    rw [coords_next di, foldResult, h.q]
  have claim : (foldResult t.proof d i w).sigma = claimBefore st r t.proof d (i+1) := by
    rw [foldResult, h.sigma, claimBefore]
    rfl
  have weight : (w.batches.toList.map fun b => b.eval d.point).sum =
      batchWeight st t.proof d (max 1 (i+1)) := by rw [max_eq_right (by omega)]; exact h.weight
  have batched : (foldResult t.proof d i w).batched =
      (Array.range (i+1)).map (afterBatch st r t.proof d) := by
    simp only [foldResult, h.batched, h.sigma, record_next]
  have ps := record_next (positionsAt st d) i
  have fs := record_next (foldedAt st t.proof d) i
  rw [← h.positions] at ps
  rw [← h.folded] at fs
  unfold completeResult
  cases he : t.proof.levels[i]!.message with
  | next root o vs =>
    rw [he] at hm
    obtain ⟨lt, _⟩ := hm
    refine ⟨⟨q,batched,ps,fs⟩, claim, weight, ?_, fun _ => rfl, fun e => by omega⟩
    intro _
    rw [rootAt, he]
  | final vs o =>
    rw [he] at hm
    obtain ⟨last, _⟩ := hm
    refine ⟨⟨q,batched,ps,fs⟩, claim, weight, fun e => by omega, fun e => by omega, ?_⟩
    intro _
    rw [finalValues, show st.schedule.levels.size - 1 = i by omega, he]

private theorem checks (hs : st.WellFormed) (hp : t.proof.Shaped st.schedule)
    (hd : d.Shaped st.schedule) (hi : i < st.schedule.levels.size)
    (root : w.root = rootAt st t.proof i) (lane : w.lane = d.levels[i]!.rounds)
    (size : w.q.size = st.schedule.offset (i+1)) :
    let p := t.proof.levels[i]!
    let l := st.schedule.levels[i]
    let ps := positionsAt st d i
    Branch (do
      let fs ← liftCheck (authenticate st.suite w.root i l ps p.leaves p.digests w.lane
        p.message.overflow)
      let v := { w with positions := w.positions.push ps, folded := w.folded.push fs }
      match p.message with
      | .next root _ _ =>
        let batch : Batch := ⟨0,0,w.q.size,ps,fs,samplesAt t.proof d i⟩
        pure { v with root, pending := some batch }
      | .final vs _ => do
        liftCheck (checkFinal l ps vs fs)
        pure { v with finalValues := vs })
      [] [] (Good st t.proof d i) (completeResult st t.proof d i w) := by
  have hl := Schedule.limits hs.valid i hi
  have a := draw_shape hd hi
  have p := level_shape hp hi
  have auth := Branch.check (x := foldedAt st t.proof d i)
    (q := authenticate st.suite w.root i st.schedule.levels[i] (positionsAt st d i)
      t.proof.levels[i]!.leaves t.proof.levels[i]!.digests w.lane
      t.proof.levels[i]!.message.overflow)
    (C := Opens st.suite (rootAt st t.proof i) st.schedule.levels[i]!.d
      st.schedule.levels[i]!.leafBytes (positionsAt st d i)
      t.proof.levels[i]!.leaves t.proof.levels[i]!.digests) (by
        intro y
        rw [root, lane, authenticate_ok_iff hl a.rounds p.overflow, foldedAt,
          getElem!_pos st.schedule.levels i hi])
  dsimp only
  unfold Good
  refine auth.bind (fs := []) (ys := []) ?_
  intro op
  have hm := p.message
  unfold completeResult
  cases he : t.proof.levels[i]!.message with
  | next root o vs =>
    rw [he] at hm
    obtain ⟨lt, _⟩ := hm
    rw [size]
    exact .pure (fun e => by omega)
  | final vs o =>
    rw [he] at hm
    obtain ⟨last, count⟩ := hm
    have final : finalValues st t.proof = vs := by
      rw [finalValues, show st.schedule.levels.size - 1 = i by omega, he]
    rw [imp_iff_right last, final]
    have dim := Schedule.last_dimension hs.valid hi last
    rw [getElem!_pos st.schedule.levels i hi] at op
    have ok := checkFinal_ok_iff (values := vs) (folded := foldedAt st t.proof d i)
      hl op.bounded (count.trans (by rw [dim])) (by simp [foldedAt])
    rw [dim] at ok
    dsimp only
    cases hc : checkFinal st.schedule.levels[i] (positionsAt st d i) vs
        (foldedAt st t.proof d i) with
    | error e => exact .fail (fun h => by have := ok.mpr h; rw [hc] at this; contradiction)
    | ok u => cases u; exact .pure (ok.mp hc)

/-- Completion consumes the sample points and the position words, then makes both checks. -/
theorem complete (hs : st.WellFormed) (hp : t.proof.Shaped st.schedule)
    (hd : d.Shaped st.schedule) (hi : i < st.schedule.levels.size)
    (h : Entered st r t.proof d i w) :
    let a := d.levels[i]!
    let p := t.proof.levels[i]!
    let l := st.schedule.levels[i]
    let v := foldResult t.proof d i w
    let out := completeResult st t.proof d i v
    Before st r t.proof d (i+1) out ∧
    Branch (completeLevel (typedSource t) st.suite i l v)
      (messageEvents p.message a.points ++
        (grindEvent l.positionBits p.positionNonce ++ drawEvents a.words.toList))
      (a.points.toList ++ a.words.toList) (Good st t.proof d i) out := by
  refine ⟨result hp hd hi h, ?_⟩
  have a := draw_shape hd hi
  have p := level_shape hp hi
  have di : i < d.levels.size := by rw [hd.levels]; exact hi
  have size : (foldResult t.proof d i w).q.size = st.schedule.offset (i+1) := by
    rw [← coords_size hd, coords_next di, foldResult, h.q]
  have auth := checks hs hp hd hi (w := foldResult t.proof d i w) h.root rfl size
  have pos := Path.positions i (Schedule.limits hs.valid i hi) p.positionNonce a.words
  have eq : st.schedule.levels[i].positionsSpec d.levels[i]!.words = positionsAt st d i := by
    rw [positionsAt, getElem!_pos st.schedule.levels i hi]
  rw [eq] at pos
  simp only [completeLevel, typedSource, Bind.bind, FS.bind, pure]
  refine (Path.message p a).thenBranch ?_
  exact pos.thenCheck auth

end BinaryJoltQed.Verifier.Whir.WalkProof
