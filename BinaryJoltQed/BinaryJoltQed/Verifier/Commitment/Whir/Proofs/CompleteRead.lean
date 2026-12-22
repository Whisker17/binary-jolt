import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Actions
import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Completion
import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Errors
import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Prepare

/-!
# Completing a level from the stream

The level message precedes the position draws. Its final span is the only one that
contributes events. After both hint reads, the two walks make the same checks.
-/

namespace BinaryJoltQed.Verifier.Whir.OrderedProof

open Transcript WalkProof
open BinaryJoltQed.Verifier.Stream (Cursor)
open private read_default from BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Layout
open private WalkProof.level_shape WalkProof.draw_shape
  from BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Completion

variable {st : State} {t : TypedOpening} {d : Draws} {i : Nat} {w : Walk}
  {z : Inputs} {full : Bool} {c : Cursor}

/-- A check at the end of a completed block precedes every later read. -/
theorem Sync.failed {α : Type} {s : Streaming α} {p : FS Error α} {a : ByteArray}
    {ms : List Message} {e : Error} {x : α} {final : Bool}
    (log : Log z c ms a) (why : Checked z final ms [] e)
    (path : Drive (s.run c) p (ms.flatMap z.events) [] (.fail (.check e)) (.fail e)) :
    Sync z full final s p c ms a [] x := by
  simpa only [List.append_nil,ByteArray.append_empty] using
    (Sync.check (full := full) (ys := []) (b := .empty) (x := x) log why path)

private theorem Quiet.cons {m : Message} {ms : List Message} (h : Quiet z ms)
    (empty : z.events m = []) : Quiet z (m::ms) := by
  intro pre n post eq
  cases pre with
  | nil => rfl
  | cons a pre =>
    obtain ⟨rfl,tail⟩ := List.cons.inj eq
    rw [List.flatMap_cons,empty,h _ _ _ tail]
    rfl

private theorem quiet (st : State) (t : TypedOpening) (d : Draws) (i : Nat) (l : Level) :
    Quiet ⟨st,t,d⟩ (contents st.schedule i l) := by
  unfold contents
  split
  · exact (Quiet.single _ _).cons rfl
  · rename_i ne
    refine ((Quiet.single _ _).cons ?_).cons rfl
    simp [Inputs.events,Message.events,ne]

private theorem unprotected (s : Schedule) (i : Nat) (l : Level) (p : Opening) (c : Cursor) :
    Stamped p c (contents s i l) := by
  unfold contents
  split
  · exact .cons (by simp [Message.nonce]) (.cons (by simp [Message.nonce]) .nil)
  · exact .cons (by simp [Message.nonce]) (.cons (by simp [Message.nonce])
      (.cons (by simp [Message.nonce]) .nil))

section Programs

variable {m : Type → Type} [Monad m] (source : Source m)

private def finishMessage (l : Level) (w : Walk) (msg : LevelMessage)
    (samples : Array (F128 × F128)) (ps : Array Nat) (fs : Array F128) : m Walk :=
  let v := {w with positions := w.positions.push ps, folded := w.folded.push fs}
  match msg with
  | .next root _ _ =>
    let batch : Batch := ⟨0,0,w.q.size,ps,fs,samples⟩
    pure {v with root, pending := some batch}
  | .final vs _ => do
    source.run (liftCheck (checkFinal l ps vs fs))
    pure {v with finalValues := vs}

private def hints (st : State) (i : Nat) (l : Level) (w : Walk) (msg : LevelMessage)
    (samples : Array (F128 × F128)) (ps : Array Nat) : m Walk := do
  let pair ← source.hints i l ps
  let fs ← source.run (liftCheck (authenticate st.suite w.root i l ps pair.1 pair.2
    w.lane msg.overflow))
  finishMessage source l w msg samples ps fs

private def positions (st : State) (i : Nat) (l : Level) (w : Walk) (msg : LevelMessage)
    (samples : Array (F128 × F128)) : m Walk := do
  let nonce ← source.positionNonce i l
  let ps ← source.run (positionsStep l i nonce)
  hints source st i l w msg samples ps

end Programs

private theorem syncHints (hs : st.WellFormed) (shape : t.proof.StreamShaped st.schedule d)
    (hi : i < st.schedule.levels.size) (lane : w.lane = d.levels[i]!.rounds)
    (size : w.q.size = st.schedule.offset (i+1))
    (block : Block (readHints i st.schedule.levels[i] (positionsAt st d i))
      (hintMessages i st.schedule.levels[i] (positionsAt st d i)) hintBytes full c
      (t.proof.levels[i]!.leaves,t.proof.levels[i]!.digests)) :
    let p := t.proof.levels[i]!
    let l := st.schedule.levels[i]
    let ps := positionsAt st d i
    let samples := samplesAt t.proof d i
    Sync ⟨st,t,d⟩ full false
      (hints (streamSource st.schedule) st i l w p.message samples ps)
      (hints (typedSource t) st i l w p.message samples ps)
      c (hintMessages i l ps) (hintBytes (p.leaves,p.digests)) []
      (completeResult st t.proof d i w) := by
  let l := st.schedule.levels[i]
  let ps := positionsAt st d i
  let ms := hintMessages i l ps
  let p := t.proof.levels[i]!
  let samples := samplesAt t.proof d i
  let z : Inputs := ⟨st,t,d⟩
  have hl := Schedule.limits hs.valid i hi
  have hiw := Level.hints hl (WalkProof.draw_shape shape.drawn hi).words
  have eq : l.positionsSpec d.levels[i]!.words = ps := by
    unfold ps
    rw [positionsAt,getElem!_pos st.schedule.levels i hi]
  rw [eq] at hiw
  have pos : 0 < totalLength ms := by
    have positive : 0 < ps.size := hiw.1
    have prod : 0 < ps.size * l.leafBytes := Nat.mul_pos positive (by unfold Level.leafBytes; positivity)
    simp only [ms,hintMessages,totalLength,List.map_cons,List.sum_cons,Message.length]
    omega
  have bad (e : Error) (why : e = .merkleAuthentication i ∨
      (i+1 = st.schedule.levels.size ∧ ∃ j, e = .finalCodeMismatch j)) :
      Checked z false ms [] e := by
    exact .inl ⟨[⟨.rows,i,0,ps.size,l.leafBytes,0⟩],
      ⟨.siblings,i,0,(hintSiblings l ps).getD 0,32,0⟩,rfl,pos,rfl,why⟩
  have silent : Quiet z ms := (Quiet.single _ _).cons rfl
  dsimp only
  unfold hints
  rw [← List.append_nil (hintMessages i st.schedule.levels[i] (positionsAt st d i)),
    ← (show hintBytes (t.proof.levels[i]!.leaves,t.proof.levels[i]!.digests) ++ ByteArray.empty =
      hintBytes (t.proof.levels[i]!.leaves,t.proof.levels[i]!.digests) from ByteArray.append_empty)]
  apply Sync.readBlock block silent
  intro done
  rw [List.append_nil,ByteArray.append_empty]
  have log : Log z c ms (hintBytes (p.leaves,p.digests)) :=
    ⟨done,.cons (by simp [Message.nonce]) (.cons (by simp [Message.nonce]) .nil)⟩
  simp only [typedSource,Bind.bind,FS.bind,Pure.pure,lane]
  rcases authentication hs shape hi w.root with auth | auth
  · rw [auth]
    change Sync z full false (fun _ => (finishMessage (streamSource st.schedule) l w
      p.message samples ps (foldedAt st t.proof d i)).run (advance c ms))
      (finishMessage (typedSource t) l w p.message samples ps (foldedAt st t.proof d i))
      c ms _ [] (completeResult st t.proof d i w)
    have hm := (WalkProof.level_shape shape.shape hi).message
    unfold finishMessage completeResult
    cases he : t.proof.levels[i]!.message with
    | next root o vs =>
      simp only [size]
      exact .ok log (.stop _ _)
    | final vs o =>
      rw [he] at hm
      obtain ⟨last,count⟩ := hm
      have dim := Schedule.last_dimension hs.valid hi last
      dsimp only
      cases hc : checkFinal l ps vs (foldedAt st t.proof d i) with
      | ok u => cases u; exact .ok log (.stop _ _)
      | error e =>
        have err := final_error hl (count.trans (by rw [dim])) hiw.2.2.1 hc
        exact Sync.failed log (bad e (.inr ⟨last,err⟩)) (.stop _ _)
  · rw [auth]
    exact Sync.failed log (bad _ (.inl rfl)) (.stop _ _)

/-- The level message, nonce and Merkle hints take the same path as the typed completion.
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::complete` -/
theorem syncComplete (hs : st.WellFormed) (shape : t.proof.StreamShaped st.schedule d)
    (hi : i < st.schedule.levels.size) (lane : w.lane = d.levels[i]!.rounds)
    (size : w.q.size = st.schedule.offset (i+1))
    (blocks :
      let l := st.schedule.levels[i]
      let msg := contents st.schedule i l
      let p := t.proof.levels[i]!
      let ps := positionsAt st d i
      let c' := advance c msg
      Block (Ordered.message st.schedule i l) msg Wire.messageEncoding full c p.message ∧
      NonceBlock .positions i l.positionBits full c' p.positionNonce ∧
      Block (readHints i l ps) (hintMessages i l ps) hintBytes full
        (advance c' (nonceMessages .positions i l.positionBits)) (p.leaves,p.digests)) :
    let l := st.schedule.levels[i]
    let p := t.proof.levels[i]!
    let a := d.levels[i]!
    Sync ⟨st,t,d⟩ full false (completeLevel (streamSource st.schedule) st.suite i l w)
      (completeLevel (typedSource t) st.suite i l w) c
      (contents st.schedule i l ++ (nonceMessages .positions i l.positionBits ++
        hintMessages i l (positionsAt st d i)))
      (Wire.messageEncoding p.message ++ (Wire.nonceBytes l.positionBits p.positionNonce ++
        hintBytes (p.leaves,p.digests))) (a.points.toList ++ a.words.toList)
      (completeResult st t.proof d i w) := by
  obtain ⟨msg,nonce,rows⟩ := blocks
  let z : Inputs := ⟨st,t,d⟩
  let l := st.schedule.levels[i]
  let p := t.proof.levels[i]!
  let a := d.levels[i]!
  have hp := WalkProof.level_shape shape.shape hi
  have hd := WalkProof.draw_shape shape.drawn hi
  have pi : i < t.proof.levels.size := by rw [shape.shape.levels]; exact hi
  have di : i < d.levels.size := by rw [shape.drawn.levels]; exact hi
  have pos := Path.positions i (Schedule.limits hs.valid i hi) hp.positionNonce hd.words
  have pe : (nonceMessages .positions i l.positionBits).flatMap z.events =
      grindEvent l.positionBits p.positionNonce ++ drawEvents a.words.toList := by
    simp only [nonceMessages,z,Inputs.events,List.flatMap_cons,List.flatMap_nil,Message.events,
      List.append_nil,read_default t.proof.levels i pi,read_default d.levels i di,
      getElem!_pos st.schedule.levels i hi]
    rfl
  have eq : l.positionsSpec a.words = positionsAt st d i := by
    rw [positionsAt,getElem!_pos st.schedule.levels i hi]
  rw [← pe,eq] at pos
  have tail := syncHints hs shape hi lane size rows
  have drawn := Sync.readStep (z := z) (op := positionsStep l i)
    (k := fun _ => hints (streamSource st.schedule) st i l w p.message (samplesAt t.proof d i))
    (l := fun _ => hints (typedSource t) st i l w p.message (samplesAt t.proof d i))
    nonce (.single _ _) (Stamped.nonce rfl hp.positionNonce) pos tail
  rw [List.append_nil] at drawn
  have path := Path.message hp hd
  have me : (contents st.schedule i l).flatMap z.events = messageEvents p.message a.points := by
    by_cases last : i+1 = st.schedule.levels.size <;>
      simp only [contents,last,↓reduceIte,z,Inputs.events,List.flatMap_cons,List.flatMap_nil,
        Message.events,List.append_nil,List.nil_append,read_default t.proof.levels i pi,
        read_default d.levels i di,p,a,messageEvents] <;>
      cases t.proof.levels[i]!.message <;> rfl
  rw [← me] at path
  exact Sync.readStep (z := z) (op := messageStep)
    (k := positions (streamSource st.schedule) st i l w)
    (l := positions (typedSource t) st i l w)
    msg (quiet st t d i l) (fun _ => unprotected ..) path drawn

end BinaryJoltQed.Verifier.Whir.OrderedProof
