import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Rounds
import BinaryJoltQed.Verifier.Commitment.Whir.Positions

/-!
# Transcript steps between rounds

The commit samples determine the bridge draws. Each later group of sample points belongs
to the next batch. The position draws determine which leaves that batch will use.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript

/-- The transcript of the level message before the position site. -/
def messageEvents (m : LevelMessage) (points : Array F128) : List Event :=
  match m with
  | .next root overflow values =>
    .absorb (.digest root) :: fieldsEvent overflow ++ drawEvents points.toList ++ fieldsEvent values
  | .final values overflow => fieldsEvent values ++ fieldsEvent overflow

/-- The batch challenges supplied when entering a level. -/
def seedDraws (a : LevelDraws) : List F128 :=
  match a.seeds with
  | none => []
  | some (lam, gam) => lam :: gam.toList

/-- The position rule produces the same ordered set as the specification. -/
theorem Level.positions_eq {l : Level} {ws : Array F128} (hl : l.Limits)
    (hw : ws.size = l.wordDraws) : l.positions ws = l.positionsSpec ws := by
  unfold Level.positions Level.positionsSpec
  cases hk : l.kind with
  | exact => rfl
  | johnson q b =>
    exact (positionsOf_eq l.d q ws (hl.queries q b hk)
      (by simpa [Level.wordDraws, hk] using hw)).1

namespace Path

/-- A valid position step cannot reject the number of queries. -/
theorem positions {l : Level} (i : Nat) {n : Option UInt32} {ws : Array F128}
    (hl : l.Limits) (hn : NonceOk l.positionBits n) (hw : ws.size = l.wordDraws) :
    Path (positionsStep l i n) (grindEvent l.positionBits n ++ drawEvents ws.toList)
      ws.toList (l.positionsSpec ws) := by
  have body := (elements ws).ret l.positions
  rw [hw, Level.positions_eq hl hw] at body
  rw [positionsStep]
  refine (site ⟨.positions,i,0⟩ hl.position hn).bind (ys := ws.toList) ?_
  cases hk : l.kind with
  | exact => exact body
  | johnson q b =>
    cases q with
    | zero => exact (Nat.lt_irrefl _ (hl.queries 0 b hk)).elim
    | succ => exact body

/-- The level message draws and pairs the next samples, or absorbs the final values. -/
theorem message {s : Schedule} {i : Nat} {l : Level} {p : LevelProof} {a : LevelDraws}
    (hp : LevelProof.Shaped s i l p) (ha : LevelDraws.Shaped s i l a) :
    Path (messageStep p.message) (messageEvents p.message a.points) a.points.toList
      (match p.message with
       | .next _ _ vs => a.points.zip vs
       | .final .. => #[]) := by
  have hm := hp.message
  cases he : p.message with
  | next r o vs =>
    rw [he] at hm
    obtain ⟨_, size⟩ := hm
    have draw := elements a.points
    rw [ha.points.trans size.symm] at draw
    have samples := draw.bind (k := fun ps => do
      absorbFields vs
      FS.pure (ps.zip vs)) ((fields vs).ret (fun _ => a.points.zip vs))
    rw [List.append_nil] at samples
    have path := (fields o).bind (k := fun _ => drawSamples vs) samples
    simp only [messageEvents, List.cons_append, List.append_assoc]
    exact .absorb path
  | final vs o =>
    rw [he] at hm
    obtain ⟨last, _⟩ := hm
    have empty : a.points.toList = [] := by
      apply List.eq_nil_of_length_eq_zero
      simp [ha.points, last, Schedule.samplesBefore]
    rw [empty]
    exact (fields vs).bind (k := fun _ => do
      absorbFields o
      FS.pure #[]) ((fields o).ret (fun _ => #[]))

/-- The bridge draws a second field exactly when the commitment carries samples. -/
theorem bridge {st : State} {p : Opening} {d : Draws} (hs : st.WellFormed)
    (hp : p.Shaped st.schedule) (hd : d.Shaped st.schedule) (slices : Vector F128 128) :
    Path (do
      checkSite st.schedule.bridgeBits p.bridgeNonce ⟨.bridge,0,0⟩
      let alpha ← challenge
      let gamma ← if st.samples.isEmpty then FS.pure 0 else challenge
      FS.pure (alpha, Walk.start st (tau slices alpha) gamma))
      (grindEvent st.schedule.bridgeBits p.bridgeNonce ++ drawEvents [d.alpha] ++
        drawEvents d.gamma₀.toList) (d.alpha :: d.gamma₀.toList)
      (d.alpha, Walk.start st (tau slices d.alpha) (d.gamma₀.getD 0)) := by
  have hb : st.schedule.bridgeBits ≤ maxScheduleBits := by
    have hv := hs.valid
    simp only [Schedule.valid, Bool.and_eq_true, decide_eq_true_eq, and_assoc] at hv
    exact hv.2.2.1
  rw [List.append_assoc]
  refine (site ⟨.bridge,0,0⟩ hb hp.bridgeNonce).bind (ys := d.alpha :: d.gamma₀.toList) ?_
  refine .draw d.alpha ?_
  have g := hd.gamma₀
  rw [← hs.samples] at g
  cases hg : d.gamma₀ with
  | none =>
    have empty : st.samples.isEmpty := by simpa [hg, Array.isEmpty] using g
    simp only [empty, ite_true]
    exact .pure _
  | some x =>
    have pos : 0 < st.samples.size := by simpa [hg] using g
    have ne : ¬ st.samples.isEmpty := by simp [Array.isEmpty, Nat.ne_of_gt pos]
    simp only [ne]
    exact .draw x (.pure _)

/-- A deferred batch receives its two seeds, with zero in place of an absent sample seed. -/
theorem enter {s : Schedule} (t : TypedOpening) (d : Draws) (hv : s.valid)
    (hp : t.proof.Shaped s) (hd : d.Shaped s) (i : Nat) (hi : i < s.levels.size)
    (positive : 0 < i) (w : Walk) (b : Batch) (pending : w.pending = some b) :
    let a := d.levels[i]!
    let seeds := a.seeds.getD (0, none)
    let batch := {b with lam := seeds.1, gam := seeds.2.getD 0}
    Path (enterLevel (typedSource t) s i s.levels[i] w)
      (grindEvent (s.batchBits i) t.proof.levels[i]!.batchNonce ++ drawEvents (seedDraws a))
      (seedDraws a)
      {w with sigma := w.sigma + batch.claim, batches := w.batches.push batch, pending := none} := by
  have pi : i < t.proof.levels.size := by rw [hp.levels]; exact hi
  have di : i < d.levels.size := by rw [hd.levels]; exact hi
  have hn : NonceOk (s.batchBits i) t.proof.levels[i]!.batchNonce := by
    rw [getElem!_pos t.proof.levels i pi]; exact (hp.level i hi).batchNonce
  dsimp only
  rw [enterLevel, pending, getElem!_pos d.levels i di]
  simp only [typedSource, Bind.bind, FS.bind, Pure.pure]
  refine (site ⟨.batch,i,0⟩ (Schedule.batch_bound hv i hi) hn).bind
    (ys := seedDraws d.levels[i]) ?_
  obtain ⟨⟨lam,gam⟩,eq⟩ := Option.isSome_iff_exists.mp ((hd.level i hi).lam.mpr positive)
  have hg := (hd.level i hi).gam (lam,gam) eq
  simp only [seedDraws, eq, Option.getD_some, ← hg]
  cases gam with
  | none => exact .draw lam (.pure _)
  | some g => exact .draw lam (.draw g (.pure _))

end Path

end BinaryJoltQed.Verifier.Whir
