import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.CompleteRead
import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Records
import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Walk

/-!
# The ordered walk for prescribed challenges

The two sources have the same walk state before each level. The read plan supplies
the cursor at the next level even when the current level would stop on a check.
-/

namespace BinaryJoltQed.Verifier.Whir.OrderedProof

open Transcript Codec WalkProof
open BinaryJoltQed.Verifier.Stream (Cursor)
open private read_default from BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Layout
open private WalkProof.level_shape from BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Completion

variable {st : State} {t : TypedOpening} {d : Draws} {i : Nat} {w : Walk}
  {r : BitsOpening} {full : Bool} {c : Cursor}

private theorem enter (hs : st.WellFormed) (hp : t.proof.Shaped st.schedule)
    (hd : d.Shaped st.schedule) (hi : i < st.schedule.levels.size)
    (h : Before st r t.proof d i w)
    (block : i ≠ 0 → NonceBlock .batch i (st.schedule.batchBits i) full c
      t.proof.levels[i]!.batchNonce) :
    ∃ v, Entered st r t.proof d i v ∧
      Sync ⟨st,t,d⟩ full false
        (enterLevel (streamSource st.schedule) st.schedule i st.schedule.levels[i] w)
        (enterLevel (typedSource t) st.schedule i st.schedule.levels[i] w)
        c (batchMessages st.schedule i)
        (Wire.nonceBytes (st.schedule.batchBits i) t.proof.levels[i]!.batchNonce)
        (seedDraws d.levels[i]!) v := by
  have pi : i < t.proof.levels.size := by rw [hp.levels]; exact hi
  have di : i < d.levels.size := by rw [hd.levels]; exact hi
  have ok := (WalkProof.level_shape hp hi).batchNonce
  cases i with
  | zero =>
    refine ⟨w, ⟨h.toRecorded,h.sigma,h.weight,h.root hi⟩,?_⟩
    have empty : d.levels[0]!.seeds = none := by
      rw [getElem!_pos d.levels 0 di]
      simpa using (hd.level 0 hi).lam
    have none : t.proof.levels[0]!.batchNonce = Option.none := by
      cases eq : t.proof.levels[0]!.batchNonce with
      | none => rfl
      | some => simp [eq,NonceOk,Schedule.batchBits] at ok
    rw [enterLevel,enterLevel,h.pending hi,seedDraws,empty,none]
    exact Sync.ret _ _ _ _ _
  | succ j =>
    let b := deferred st t.proof d j
    have pending : w.pending = some b := h.pending hi
    have path := Path.enter t d hs.valid hp hd (j+1) hi (by omega) w b pending
    let z : Inputs := ⟨st,t,d⟩
    let l := st.schedule.levels[j+1]
    let op (n : Option UInt32) : FS Error Walk := do
      checkSite (st.schedule.batchBits (j+1)) n ⟨.batch,j+1,0⟩
      let lam ← challenge
      let gam ← if l.isJohnson then challenge else pure 0
      let batch := {b with lam,gam}
      pure { w with
        sigma := w.sigma + batch.claim
        batches := w.batches.push batch
        pending := none }
    have eq : (nonceMessages .batch (j+1) (st.schedule.batchBits (j+1))).flatMap z.events =
        grindEvent (st.schedule.batchBits (j+1)) t.proof.levels[j+1]!.batchNonce ++
          drawEvents (seedDraws d.levels[j+1]!) := by
      simp only [nonceMessages,List.flatMap_cons,List.flatMap_nil,List.append_nil,z,
        Inputs.events,Message.events,read_default t.proof.levels _ pi,
        read_default d.levels _ di,seedDraws]
      cases d.levels[j+1]!.seeds <;> rfl
    dsimp only at path
    rw [← eq,enterLevel,pending] at path
    refine ⟨_,enter_next hs hd h hi,?_⟩
    rw [enterLevel,enterLevel,pending]
    exact Sync.readLast (z := z) (op := op) (block (by omega)) (.single _ _)
      (Stamped.nonce rfl ok) path

private def action {m : Type → Type} [Monad m] (source : Source m) (st : State)
    (w : Walk) (z : Level × Nat) : m Walk := do
  let w ← enterLevel source st.schedule z.2 z.1 w
  let w ← foldLevel source z.2 z.1 w
  completeLevel source st.suite z.2 z.1 w

private theorem step (hs : st.WellFormed) (shape : t.proof.StreamShaped st.schedule d)
    (hi : i < st.schedule.levels.size) (h : Before st r t.proof d i w)
    (blocks : LevelBlocks st.schedule i st.schedule.levels[i] (positionsAt st d i)
      full c t.proof.levels[i]!) :
    ∃ v, Before st r t.proof d (i+1) v ∧
      Sync ⟨st,t,d⟩ full false
        (action (streamSource st.schedule) st w (st.schedule.levels[i],i))
        (action (typedSource t) st w (st.schedule.levels[i],i))
        c (levelMessages st d (st.schedule.levels[i],i))
        (Wire.levelBytes st.schedule i st.schedule.levels[i] false t.proof.levels[i]!)
        d.levels[i]!.flatten v := by
  obtain ⟨batch,records,tail⟩ := blocks
  obtain ⟨u,hu,first⟩ := enter hs shape.shape shape.drawn hi h batch
  have fold := Records.fold hs.valid shape.shape shape.drawn i hi u records
  have di : i < d.levels.size := by rw [shape.drawn.levels]; exact hi
  have size : (foldResult t.proof d i u).q.size = st.schedule.offset (i+1) := by
    rw [← coords_size shape.drawn,coords_next di,foldResult,hu.q]
  have last := syncComplete hs shape hi (w := foldResult t.proof d i u) rfl size tail
  have next := (complete hs shape.shape shape.drawn hi hu).1
  let l := st.schedule.levels[i]
  have rest := fold.bind (k := completeLevel (streamSource st.schedule) st.suite i l)
    (l := completeLevel (typedSource t) st.suite i l) last
  have all := first.bind
    (k := fun v => foldLevel (streamSource st.schedule) i l v >>=
      completeLevel (streamSource st.schedule) st.suite i l)
    (l := fun v => foldLevel (typedSource t) i l v >>=
      completeLevel (typedSource t) st.suite i l) rest
  refine ⟨_,next,?_⟩
  simp only [levelMessages,levelLayout,Wire.levelBytes,Bool.false_eq_true,↓reduceIte,
    ByteArray.append_empty,ByteArray.append_assoc,List.append_assoc,LevelDraws.flatten]
  exact all

private theorem levels (hs : st.WellFormed) (shape : t.proof.StreamShaped st.schedule d)
    (h : Before st r t.proof d i w) (n : Nat) (length : i+n = st.schedule.levels.size)
    (blocks : Chain (levelMessages st d)
      (fun z => LevelBlocks st.schedule z.2 z.1 (positionsAt st d z.2))
      full (st.schedule.levels.toList.zipIdx.drop i) c (t.proof.levels.toList.drop i)) :
    ∃ v, Before st r t.proof d st.schedule.levels.size v ∧
      Sync ⟨st,t,d⟩ full false
        ((st.schedule.levels.toList.zipIdx.drop i).foldlM (action (streamSource st.schedule) st) w)
        ((st.schedule.levels.toList.zipIdx.drop i).foldlM (action (typedSource t) st) w)
        c ((st.schedule.levels.toList.zipIdx.drop i).flatMap (levelMessages st d))
        (series (levelEncoding st.schedule false) (st.schedule.levels.toList.zipIdx.drop i)
          (t.proof.levels.toList.drop i))
        ((d.levels.toList.drop i).flatMap LevelDraws.flatten) v := by
  induction n generalizing w i c with
  | zero =>
    rw [Nat.add_zero] at length
    subst i
    refine ⟨w,h,?_⟩
    rw [List.drop_eq_nil_of_le (by simp : st.schedule.levels.toList.zipIdx.length ≤ _),
      List.drop_eq_nil_of_le (by simp [shape.shape.levels] : t.proof.levels.toList.length ≤ _),
      List.drop_eq_nil_of_le (by simp [shape.drawn.levels] : d.levels.toList.length ≤ _)]
    exact Sync.ret _ _ _ _ _
  | succ n ih =>
    have hi : i < st.schedule.levels.size := by omega
    have di : i < d.levels.size := by rw [shape.drawn.levels]; exact hi
    have pi : i < t.proof.levels.size := by rw [shape.shape.levels]; exact hi
    rw [List.drop_eq_getElem_cons (show i < st.schedule.levels.toList.zipIdx.length by simpa),
      List.drop_eq_getElem_cons (show i < t.proof.levels.toList.length by simpa),
      List.getElem_zipIdx,Nat.zero_add,Array.getElem_toList,Array.getElem_toList,
      ← getElem!_pos t.proof.levels i pi] at blocks ⊢
    cases blocks with
    | cons head tail =>
      obtain ⟨u,hu,one⟩ := step hs shape hi h head
      obtain ⟨v,hv,rest⟩ := ih hu (by omega) tail
      refine ⟨v,hv,?_⟩
      rw [List.drop_eq_getElem_cons (show i < d.levels.toList.length by simpa),
        List.foldlM_cons,List.foldlM_cons,List.flatMap_cons,series_cons,List.flatMap_cons,
        Array.getElem_toList,← getElem!_pos d.levels i di]
      exact one.bind rest

section Programs

variable {m : Type → Type} [Monad m] (source : Source m)

private def result (st : State) (r : BitsOpening) (start : Walk) (alpha : F128) (w : Walk) :
    m Opened := do
  let closing ← source.run (liftCheck (closingIdentity st.schedule r alpha w))
  pure {levelZero := start.sigma, batched := w.batched, positions := w.positions
        folded := w.folded, closing}

private def close (st : State) (r : BitsOpening) (start : Walk) (alpha : F128) (w : Walk) :
    m Opened :=
  closingRounds source st.schedule w >>= result source st r start alpha

private def body (st : State) (r : BitsOpening) (a : F128 × Walk) : m Opened := do
  let w ← st.schedule.levels.toList.zipIdx.foldlM (action source st) a.2
  close source st r a.2 a.1 w

end Programs

private theorem finish (hs : st.WellFormed) (shape : t.proof.StreamShaped st.schedule d)
    (h : Before st r t.proof d st.schedule.levels.size w) (start : Walk)
    (blocks : RoundBlocks .closing st.schedule.levels.size false st.schedule.closingBits
      full c (t.proof.closingRounds,t.proof.closingNonces)) :
    ∃ out, Sync ⟨st,t,d⟩ full true
      (close (streamSource st.schedule) st r start d.alpha w)
      (close (typedSource t) st r start d.alpha w) c (closingMessages st.schedule)
      (Wire.roundBytes t.proof.closingRounds st.schedule.closingBits t.proof.closingNonces)
      d.closing.toList out := by
  have rounds := Records.closing hs.valid shape.shape shape.drawn w blocks
  let v := {w with sigma := claimRounds w.sigma t.proof.closingRounds (d.closing.map .scalar)
                   q := w.q ++ d.closing}
  let cur := advance c (closingMessages st.schedule)
  suffices ∃ out, Sync ⟨st,t,d⟩ full true
      (result (streamSource st.schedule) st r start d.alpha v)
      (result (typedSource t) st r start d.alpha v) cur [] .empty [] out by
    obtain ⟨out,last⟩ := this
    have endWalk := rounds.bind (k := result (streamSource st.schedule) st r start d.alpha)
      (l := result (typedSource t) st r start d.alpha) last
    simp only [List.append_nil,ByteArray.append_empty] at endWalk
    exact ⟨out,endWalk⟩
  unfold result
  cases he : closingIdentity st.schedule r d.alpha v with
  | ok pair =>
    exact ⟨⟨start.sigma,v.batched,v.positions,v.folded,pair⟩,.ok (Log.empty _ _) (.stop _ _)⟩
  | error e =>
    have point : v.q = d.point := by simp only [v,h.q,coords_end shape.drawn]
    have eq := closing_error (w := v) hs shape.shape shape.drawn point (h.final rfl) he
    subst e
    exact ⟨⟨start.sigma,v.batched,v.positions,v.folded,(0,0)⟩,
      Sync.failed (Log.empty _ _) (.inr ⟨rfl,rfl,rfl⟩) (.stop _ _)⟩

private def bridge (st : State) (slices : Vector F128 128) (n : Option UInt32) :
    FS Error (F128 × Walk) := do
  checkSite st.schedule.bridgeBits n ⟨.bridge,0,0⟩
  let alpha ← challenge
  let gamma ← if st.samples.isEmpty then pure 0 else challenge
  pure (alpha, Walk.start st (tau slices alpha) gamma)

/-- With a valid request, the two opening programs agree until a read or check fails.
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::run` -/
theorem compare_walk (hs : st.WellFormed) (param : t.proof.parameters = st.parameters)
    (shape : t.proof.StreamShaped st.schedule d)
    (blocks : Prepared st d full c t.proof) {slices : Vector F128 128}
    (request : checkRequest st r = .ok slices) :
    ∃ out, Sync ⟨st,t,d⟩ full true (openingStream st r) (opening st r t) c
      (drawnLayout st d) (writeBody st.schedule false t.proof) d.flatten out := by
  obtain ⟨_,_,_,_,_,cols,rfl⟩ := checkRequest_eq_ok_iff.mp request
  let slices := partials r.columns r.columnPoint[7]!
  let initial := Walk.start st (tau slices d.alpha) (d.gamma₀.getD 0)
  obtain ⟨first,chain,last⟩ := blocks
  obtain ⟨v,hv,mid⟩ := levels hs shape (WalkProof.start hs shape.drawn t.proof cols)
    st.schedule.levels.size (Nat.zero_add _) chain
  simp only [List.drop_zero] at mid
  obtain ⟨out,closePath⟩ := finish hs shape hv initial last
  have tail := mid.bind (k := close (streamSource st.schedule) st r initial d.alpha)
    (l := close (typedSource t) st r initial d.alpha) closePath
  let z : Inputs := ⟨st,t,d⟩
  have path := Path.bridge hs shape.shape shape.drawn slices
  have ev : (nonceMessages .bridge 0 st.schedule.bridgeBits).flatMap z.events =
      grindEvent st.schedule.bridgeBits t.proof.bridgeNonce ++ drawEvents [d.alpha] ++
        drawEvents d.gamma₀.toList := by
    simp only [nonceMessages,z,List.flatMap_cons,List.flatMap_nil,List.append_nil,
      Inputs.events,Message.events]
  rw [← ev] at path
  have all := Sync.readStep (z := z) (op := bridge st slices)
    (k := fun _ => body (streamSource st.schedule) st r)
    (l := fun _ => body (typedSource t) st r) first (.single _ _)
    (Stamped.nonce rfl shape.shape.bridgeNonce) path tail
  refine ⟨out,?_⟩
  rw [openingStream,opening,checkStreamed_ok hs,(checkTyped_eq_ok_iff hs).mpr ⟨param,shape.shape⟩,
    layout_eq,body_encoding _ _ _ shape.shape.levels,Draws.flatten,List.append_assoc]
  simp only [Bind.bind,Except.bind,request]
  exact all

end BinaryJoltQed.Verifier.Whir.OrderedProof
