import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Bounds
import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Levels
import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Supply

/-!
# Stream hints at the sampled positions

The position rule always returns a nonempty ordered subset of the domain. It passes the
stream hint check, and the sizes selected by that check rule out a count error.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript

/-- The position rule gives valid tree indices and determines how many siblings to read. -/
theorem Level.hints {l : Level} {ws : Array F128} (hl : l.Limits)
    (hw : ws.size = l.wordDraws) :
    let ps := l.positionsSpec ws
    0 < ps.size ∧ ps.toList.Pairwise (· < ·) ∧ (∀ j ∈ ps, j < 2^l.d) ∧
      (hintSiblings l ps).isSome := by
  have cap := l.positions_capacity ws
  dsimp only
  cases hk : l.kind with
  | exact =>
    have eq : l.positionsSpec ws = Array.range (2^l.d) := by simp [Level.positionsSpec, hk]
    rw [eq]
    refine ⟨by simp, by simpa using (List.pairwise_lt_range (n := 2^l.d)), ?_, ?_⟩
    · intro j hj
      simpa using hj
    · simp [hintSiblings, Wire.capacity, hk]
  | johnson q b =>
    have size : ws.size = (q+3)/4 := by simpa [Level.wordDraws,hk] using hw
    obtain ⟨eq,pos,bound⟩ := positionsOf_eq l.d q ws (hl.queries q b hk) size
    rw [eq] at pos bound
    have rule : l.positionsSpec ws = Whir.positionsSpec l.d q ws := by
      simp [Level.positionsSpec,hk]
    rw [rule] at cap ⊢
    have ordered := positionsSpec_ascending l.d q ws
    obtain ⟨n,hn⟩ := Siblings.exists_count pos ordered bound
    refine ⟨pos,ordered,bound,?_⟩
    rw [hintSiblings, ite_eq_right (by omega), hk]
    simp [hn]

/-- Positions computed from shaped challenges always pass the hint check. -/
theorem drawn_hints {st : State} {d : Draws} (hs : st.WellFormed) (hd : d.Shaped st.schedule) :
    HintsFit st.schedule ((Array.range st.schedule.levels.size).map (positionsAt st d)) := by
  intro i hi
  have di : i < d.levels.size := by rw [hd.levels]; exact hi
  have ok := (Level.hints (Schedule.limits hs.valid i hi) (hd.level i hi).words).2.2.2
  simpa [Array.getElem?_eq_getElem (show i < ((Array.range st.schedule.levels.size).map
    (positionsAt st d)).size by simpa), positionsAt, getElem!_pos st.schedule.levels i hi,
    getElem!_pos d.levels i di] using ok

private theorem other_root {suite : HashSuite} {r : Digest} {d width : Nat}
    {ps : Array Nat} {ls : Leaves} {ds : Array Digest} (op : Opens suite r d width ps ls ds)
    (root : Digest) (i : Nat) {e : Error}
    (he : verifyMultiproof suite root d width ps ls ds i = .error e) :
    e = .merkleAuthentication i := by
  have good := (verifyMultiproof_ok (level := i)).mpr op
  unfold verifyMultiproof at good he
  split_ifs at good he <;>
    simp_all only [Bind.bind, Except.bind, pure, Except.pure, throw, throwThe,
      MonadExceptOf.throw, reduceCtorEq]
  split_ifs at good he
  cases good
  cases he
  rfl

/-- With the stream's hint counts the only Merkle error is a root mismatch.
`crates/binary-jolt-verifier/src/whir/verify/body.rs::Walk::authenticate` -/
theorem stream_merkle_error {suite : HashSuite} {root : Digest} {i : Nat} {l : Level}
    {ws : Array F128} {ls : Leaves} {ds : Array Digest} {e : Error}
    (hl : l.Limits) (hw : ws.size = l.wordDraws)
    (width : ls.width = l.leafBytes) (count : ls.count = (l.positionsSpec ws).size)
    (digests : hintSiblings l (l.positionsSpec ws) = some ds.size)
    (he : verifyMultiproof suite root l.d l.leafBytes (l.positionsSpec ws) ls ds i = .error e) :
    e = .merkleAuthentication i := by
  obtain ⟨pos,order,bound,_⟩ := Level.hints hl hw
  have cap := l.positions_capacity ws
  rw [hintSiblings, ite_eq_right (by omega)] at digests
  suffices ∃ r, Opens suite r l.d l.leafBytes (l.positionsSpec ws) ls ds by
    obtain ⟨r, op⟩ := this
    exact other_root op root i he
  apply Siblings.some_root suite width count pos order bound
  cases hk : l.kind with
  | exact =>
    right
    have size : (l.positionsSpec ws).size = 2^l.d := by simp [Level.positionsSpec,hk]
    exact ⟨size, by
      apply Array.size_eq_zero_iff.mp
      simpa [hk, Wire.capacity, size] using digests.symm⟩
  | johnson q b => left; simpa [hk] using digests

end BinaryJoltQed.Verifier.Whir
