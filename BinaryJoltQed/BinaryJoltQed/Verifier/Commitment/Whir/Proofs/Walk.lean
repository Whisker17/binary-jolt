import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Completion

/-!
# The typed opening walk for prescribed challenges

At each level the challenges determine the next walk state even if a check rejects.
The branch records the checks that must pass to reach that state.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript

/-- Replacing a success condition by an equivalent proposition preserves the branch. -/
theorem Branch.iff {α : Type} {p : FS Error α} {es xs x} {C D : Prop}
    (eq : C ↔ D) (b : Branch p es xs C x) : Branch p es xs D x := by
  rwa [← propext eq]

namespace WalkProof

variable {st : State} {r : BitsOpening} {t : TypedOpening} {d : Draws} {w : Walk} {i : Nat}

private theorem enter (hs : st.WellFormed) (hp : t.proof.Shaped st.schedule)
    (hd : d.Shaped st.schedule) (hi : i < st.schedule.levels.size)
    (h : Before st r t.proof d i w) :
    ∃ v, Entered st r t.proof d i v ∧
      Path (enterLevel (typedSource t) st.schedule i st.schedule.levels[i] w)
        (grindEvent (st.schedule.batchBits i) t.proof.levels[i]!.batchNonce ++
          drawEvents (seedDraws d.levels[i]!)) (seedDraws d.levels[i]!) v := by
  cases i with
  | zero =>
    refine ⟨w, ⟨h.toRecorded, h.sigma, h.weight, h.root hi⟩, ?_⟩
    have di : 0 < d.levels.size := by rw [hd.levels]; exact hi
    have eq : d.levels[0]!.seeds = none := by
      rw [getElem!_pos d.levels 0 di]
      simpa using (hd.level 0 hi).lam
    rw [enterLevel, h.pending hi, seedDraws, eq]
    exact .pure _
  | succ i =>
    refine ⟨_, enter_next hs hd h hi, ?_⟩
    exact Path.enter t d hs.valid hp hd (i+1) hi (by omega) w (deferred st t.proof d i)
      (h.pending hi)

private def action (st : State) (t : TypedOpening) (w : Walk) (z : Level × Nat) :
    FS Error Walk := do
  let w ← enterLevel (typedSource t) st.schedule z.2 z.1 w
  let w ← foldLevel (typedSource t) z.2 z.1 w
  completeLevel (typedSource t) st.suite z.2 z.1 w

private theorem step (hs : st.WellFormed) (hp : t.proof.Shaped st.schedule)
    (hd : d.Shaped st.schedule) (hi : i < st.schedule.levels.size)
    (h : Before st r t.proof d i w) :
    ∃ v, Before st r t.proof d (i+1) v ∧
      Branch (action st t w (st.schedule.levels[i],i))
        (levelEvents st.schedule i t.proof.levels[i]! d.levels[i]!)
        d.levels[i]!.flatten (Good st t.proof d i) v := by
  obtain ⟨u,hu,first⟩ := enter hs hp hd hi h
  obtain ⟨last,tail⟩ := complete hs hp hd hi hu
  have fold := RoundRun.fold t d hs.valid hp hd i hi u
  refine ⟨_, last, ?_⟩
  have rest := fold.thenBranch (k := completeLevel (typedSource t) st.suite i st.schedule.levels[i])
    tail
  have all := first.thenBranch (k := fun v => do
    let v ← foldLevel (typedSource t) i st.schedule.levels[i] v
    completeLevel (typedSource t) st.suite i st.schedule.levels[i] v) rest
  simp only [List.append_assoc, messageEvents, seedDraws] at all
  simp only [levelEvents, getElem!_pos st.schedule.levels i hi, LevelDraws.flatten, List.append_assoc]
  exact all

private def Remaining (st : State) (p : Opening) (d : Draws) (i : Nat) : Prop :=
  ∀ j, i ≤ j → j < st.schedule.levels.size → Good st p d j

private theorem remaining_next (p : Opening) (d : Draws) (hi : i < st.schedule.levels.size) :
    Good st p d i ∧ Remaining st p d (i+1) ↔ Remaining st p d i := by
  constructor
  · rintro ⟨one,rest⟩ j le lt
    rcases le.eq_or_lt with rfl | h
    · exact one
    · exact rest j h lt
  · intro all
    exact ⟨all i le_rfl hi, fun j le => all j (by omega)⟩

private theorem levels (hs : st.WellFormed) (hp : t.proof.Shaped st.schedule)
    (hd : d.Shaped st.schedule) (h : Before st r t.proof d i w)
    (n : Nat) (length : i+n = st.schedule.levels.size) :
    ∃ v, Before st r t.proof d st.schedule.levels.size v ∧
      Branch ((st.schedule.levels.toList.zipIdx.drop i).foldlM (action st t) w)
        (((List.range st.schedule.levels.size).drop i).flatMap fun j =>
          levelEvents st.schedule j t.proof.levels[j]! d.levels[j]!)
        ((d.levels.toList.drop i).flatMap LevelDraws.flatten) (Remaining st t.proof d i) v := by
  induction n generalizing w i with
  | zero =>
    rw [Nat.add_zero] at length
    subst i
    refine ⟨w,h,?_⟩
    rw [List.drop_eq_nil_of_le (by simp : st.schedule.levels.toList.zipIdx.length ≤ _),
      List.drop_eq_nil_of_le (by simp : (List.range st.schedule.levels.size).length ≤ _),
      List.drop_eq_nil_of_le (by simp [hd.levels] : d.levels.toList.length ≤ _)]
    exact .pure (fun _ le lt => by omega)
  | succ n ih =>
    have hi : i < st.schedule.levels.size := by omega
    have di : i < d.levels.size := by rw [hd.levels]; exact hi
    obtain ⟨u,hu,one⟩ := step hs hp hd hi h
    obtain ⟨v,hv,rest⟩ := ih hu (by omega)
    refine ⟨v,hv,?_⟩
    rw [List.drop_eq_getElem_cons (show i < st.schedule.levels.toList.zipIdx.length by simpa),
      List.drop_eq_getElem_cons (show i < (List.range st.schedule.levels.size).length by simpa),
      List.drop_eq_getElem_cons (show i < d.levels.toList.length by simpa),
      List.foldlM_cons, List.flatMap_cons, List.flatMap_cons, List.getElem_zipIdx,
      Nat.zero_add, Array.getElem_toList, List.getElem_range, Array.getElem_toList,
      ← getElem!_pos d.levels i di]
    exact Branch.iff (remaining_next _ _ hi) (one.bind (fun _ => rest))

private def Identity (st : State) (r : BitsOpening) (p : Opening) (d : Draws) : Prop :=
  closingClaim st r p d = mleSpec (finalValues st p) d.closing * finalWeight st r p d

private theorem acceptance (hs : st.WellFormed) (hp : t.proof.Shaped st.schedule)
    (hd : d.Shaped st.schedule) (param : t.proof.parameters = st.parameters)
    (hg : r.geometry = st.geometry) (hc : r.columnPoint.size = 8)
    (hr : r.rowPoint.size = st.geometry.logRows) (hv : r.columns.size = 256) :
    Remaining st t.proof d 0 ∧ Identity st r t.proof d ↔ Accepts st r t.proof d := by
  constructor
  · rintro ⟨levels, close⟩
    refine ⟨hs,param,hg,hc,hr,hv,hp,hd,Draws.point_size hs.valid hd,?_,?_,close⟩
    · intro j hj
      have pj : j < t.proof.levels.size := by rw [hp.levels]; exact hj
      have op := (levels j (Nat.zero_le _) hj).1
      rw [getElem!_pos st.schedule.levels j hj, getElem!_pos t.proof.levels j pj] at op
      exact op
    · have pos := Schedule.valid_pos hs.valid
      exact (levels (st.schedule.levels.size-1) (Nat.zero_le _) (by omega)).2 (by omega)
  · intro acc
    refine ⟨fun j _ hj => ⟨?_, ?_⟩, acc.closing⟩
    · have pj : j < t.proof.levels.size := by rw [hp.levels]; exact hj
      rw [getElem!_pos st.schedule.levels j hj, getElem!_pos t.proof.levels j pj]
      exact acc.opened j hj
    · intro last
      rw [show j = st.schedule.levels.size-1 by omega]
      exact acc.final

private theorem finish (hs : st.WellFormed) (hp : t.proof.Shaped st.schedule)
    (hd : d.Shaped st.schedule) (hr : r.rowPoint.size = st.geometry.logRows)
    (h : Before st r t.proof d st.schedule.levels.size w) :
    Branch (do
      let v ← closingRounds (typedSource t) st.schedule w
      let closing ← liftCheck (closingIdentity st.schedule r d.alpha v)
      pure { levelZero := afterBatch st r t.proof d 0, batched := v.batched,
             positions := v.positions, folded := v.folded, closing })
      (roundEvents st.schedule.closingBits t.proof.closingRounds t.proof.closingNonces
        (d.closing.map .scalar)) d.closing.toList (Identity st r t.proof d)
      (openedOf st r t.proof d) := by
  have pos := Schedule.valid_pos hs.valid
  have sigma : w.sigma = claimBefore st r t.proof d st.schedule.levels.size := by
    rw [h.sigma, ite_eq_right (Nat.ne_of_gt pos)]
  have weight := h.weight
  rw [max_eq_right pos] at weight
  refine (RoundRun.closing t d hs.valid hp hd w).thenCheck ?_
  let v := {w with sigma := claimRounds w.sigma t.proof.closingRounds (d.closing.map .scalar)
                   q := w.q ++ d.closing}
  have ok (out : F128 × F128) := closingIdentity_ok_iff hs hp hd hr (w := v) (out := out) (by
    simp only [v,h.q,coords_end hd]) (h.final rfl) weight
  have claim : v.sigma = closingClaim st r t.proof d := by
    simp only [v,sigma,closingClaim]
  change Branch (liftCheck (closingIdentity st.schedule r d.alpha v) >>= fun closing =>
    pure (⟨afterBatch st r t.proof d 0, v.batched, v.positions, v.folded, closing⟩ : Opened))
    [] [] _ _
  cases he : closingIdentity st.schedule r d.alpha v with
  | error e =>
    refine .fail (fun eq => ?_)
    have yes := ok (out := (v.sigma, mleSpec (finalValues st t.proof) d.closing *
      finalWeight st r t.proof d)) |>.mpr ⟨claim.trans eq,rfl⟩
    rw [he] at yes
    contradiction
  | ok z =>
    obtain ⟨identity, rfl⟩ := (ok z).mp he
    have vb : v.batched = _ := h.batched
    have vp : v.positions = _ := h.positions
    have vf : v.folded = _ := h.folded
    rw [claim, vb, vp, vf]
    exact .pure (claim.symm.trans identity)

/-- The typed walk accepts precisely when all level checks and the closing identity hold. -/
theorem opening_branch (hs : st.WellFormed) (r : BitsOpening) (t : TypedOpening)
    (hd : d.Shaped st.schedule) :
    Branch (opening st r t) (openingEvents st.schedule t.proof d) d.flatten
      (Accepts st r t.proof d) (openedOf st r t.proof d) := by
  rw [opening]
  cases ht : checkTyped st t with
  | error e =>
    refine .fail (fun a => ?_)
    have yes := (checkTyped_eq_ok_iff hs).mpr ⟨a.parameters,a.shape⟩
    rw [ht] at yes
    contradiction
  | ok u =>
    cases u
    obtain ⟨param,hp⟩ := (checkTyped_eq_ok_iff hs).mp ht
    cases hr : checkRequest st r with
    | error e =>
      refine .fail (fun a => ?_)
      have rows := Schedule.rows hs.valid
      rw [hs.geometry, ← a.geometry] at rows
      have yes := (checkRequest_eq_ok_iff (slices := partials r.columns r.columnPoint[7]!)).mpr
        ⟨a.geometry,rows.1,rows.2,a.columnPoint,a.rowPoint,a.columns,rfl⟩
      rw [hr] at yes
      contradiction
    | ok slices =>
      obtain ⟨hg,_,_,hc,hrow,hv,rfl⟩ := checkRequest_eq_ok_iff.mp hr
      have bridge := Path.bridge hs hp hd (partials r.columns r.columnPoint[7]!)
      obtain ⟨v,hv',body⟩ := levels hs hp hd (start hs hd t.proof hv)
        st.schedule.levels.size (Nat.zero_add _)
      simp only [List.drop_zero] at body
      have close := finish hs hp hd hrow hv'
      have init := initial_claim hs hd t.proof hv
      rw [← init] at close
      refine Branch.iff (acceptance hs hp hd param hg hc hrow hv) ?_
      change Branch (walk (typedSource t) st r (partials r.columns r.columnPoint[7]!)) _ _ _ _
      rw [walk]
      simp only [typedSource, Bind.bind, FS.bind, pure]
      rw [openingEvents, Draws.flatten, List.append_assoc (_ ++ _ ++ _),
        List.append_assoc (d.alpha :: d.gamma₀.toList)]
      refine bridge.thenBranch ?_
      exact body.bind (fun _ => close)

end WalkProof

end BinaryJoltQed.Verifier.Whir
