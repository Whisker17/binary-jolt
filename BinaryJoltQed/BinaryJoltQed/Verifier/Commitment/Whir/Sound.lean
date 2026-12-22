import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Commit
import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.OrderedWalk
import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Outcomes
import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Rejected
import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Shapes
import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Typed

/-!
# WHIR commit and opening theorems

This module states what the commit program and the two opening walks of `Defs/Run.lean`
guarantee. The opening theorems take the hypothesis `State.WellFormed`: neither opening path
checks the retained schedule against the lookup, and the commit program builds every retained
state from the lookup (`commit_sound`).

* Validation: on a well-formed state, `checkTyped` passes exactly on a shaped proof that names
  the state's set, and `checkStreamed` always passes.
* Replay and the duplex: a run that accepts satisfies `Accepts` for its draws and returns
  `openedOf`. A duplex run accepts exactly when such draws exist and the transcript follows the
  listed events.
* Events: the program performs exactly the listed events on success. On failure it performs a
  prefix of them, ending with the rejected nonce of a failed proof of work.
* Failure sites: a failed proof of work is the last active site, at its index in
  `Schedule.grindSites`.
* Streaming: the production walk accepts exactly when the typed walk accepts the opening its
  bytes encode. It consumes exactly that encoding and performs exactly its events. A failed walk
  has an `ExecutionPrefix`: an opening and draws that agree with the bytes it read, the draws it
  took and the events it performed. A read failure is the next read of the layout at the drawn
  positions. A check failure follows the read that `FailsAfter` gives for it. A check or
  transcript failure is the typed walk's failure on that opening. A failed proof of work is at
  the site and with the nonce of the last read.
* Wire shape and words: an accepted opening has the standalone wire shape, the stream shape and
  a family of oracle words that its leaves read.

## Main definitions

* `drawnLayout`: the stream reads of an opening at the positions its draws give.
* `Message.events`: the transcript events between one stream read and the next.
* `ExecutionPrefix`: what a failed production walk has read, drawn and performed.
* `FailsAfter`: the read after which each check failure of the production walk happens.

## Main results

* `nonceOk_iff`, `Opening.check_eq_ok_iff`, `checkTyped_eq_ok_iff`, `checkStreamed_ok`,
  `checkRequest_eq_ok_iff`: validation.
* `commit_unsupported`, `commit_sound`, `commit_iff`, `commit_trace`: the commit program.
* `opening_sound`, `opening_iff`, `opening_trace`, `opening_observed_prefix`,
  `opening_transcript_error`, `opening_failed_site`: the typed opening.
* `layout_events`: the events of the reads are the opening's events.
* `openingStream_iff`, `openingStream_sound`, `openingStream_read_error`,
  `openingStream_check_error`, `openingStream_transcript_error`, `openingStream_failed_site`:
  the production walk.
* `Accepts.bounds`, `Accepts.wire`, `Accepts.streamShaped`, `Accepts.hasWords`: consequences of
  acceptance.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript OrderedProof

variable {st : State} {r : BitsOpening} {c : Stream.Cursor} {start : Duplex}

private theorem forward (hs : st.WellFormed) (r : BitsOpening) (c : Stream.Cursor)
    (start : Duplex) :
    ∃ (t : TypedOpening) (d : Draws), t.proof.parameters = st.parameters ∧
      t.proof.StreamShaped st.schedule d ∧
      ((∃ e, checkRequest st r = .error e ∧
        ((openingStream st r).run c).runDuplex start = .error (.stage (.check e)) ∧
        (opening st r t).runDuplex start = .error (.stage e) ∧
        observed ((openingStream st r).run c) start = [] ∧ observed (opening st r t) start = []) ∨
      ∃ out, Outcome ⟨st,t,d⟩ true (openingStream st r) (opening st r t) c
        (drawnLayout st d) (writeBody st.schedule false t.proof) d.flatten out start) := by
  obtain ⟨d,pad,extra,hd,agree⟩ := Draws.complete st.schedule
    (answers (observed ((openingStream st r).run c) start))
  obtain ⟨p,⟨param,shape⟩,blocks⟩ := (opening_plan hs hd).fill c
  let t : TypedOpening := ⟨p,by
    simp
    intro i hi
    exact shape.shape.closingForms _ (Array.getElem_mem hi)⟩
  refine ⟨t,d,param,shape,?_⟩
  cases hr : checkRequest st r with
  | error e =>
    refine .inl ⟨e,rfl,?_⟩
    have ht := (checkTyped_eq_ok_iff (typed := t) hs).mpr ⟨param,shape.shape⟩
    rw [openingStream,opening,checkStreamed_ok hs,ht]
    simp only [Bind.bind,Except.bind,hr]
    exact ⟨rfl,rfl,rfl,rfl⟩
  | ok slices =>
    obtain ⟨out,proof⟩ := compare_walk (t := t) hs param shape blocks hr
    exact .inr ⟨out,proof.run agree⟩

private theorem success {next : Stream.Cursor} {opened : Opened} {finish : Duplex}
    {draws : Array F128} (hs : st.WellFormed)
    (run : ((openingStream st r).run c).runDuplex start = .ok ((opened,next),finish,draws)) :
    ∃ (t : TypedOpening) (d : Draws),
      (opening st r t).runDuplex start = .ok (opened,finish,draws) ∧
      draws.toList = d.flatten ∧ t.proof.parameters = st.parameters ∧
      t.proof.StreamShaped st.schedule d ∧ next = advance c (drawnLayout st d) ∧
      writeBody st.schedule false t.proof = c.bytes.extract c.offset next.offset ∧
      observed ((openingStream st r).run c) start = openingEvents st.schedule t.proof d := by
  obtain ⟨t,d,param,shape,early | ⟨out,result⟩⟩ := forward hs r c start
  · obtain ⟨_,_,bad,_⟩ := early
    rw [run] at bad
    cases bad
  cases result with
  | ok log stream typed seen fields =>
    rw [run] at stream
    cases stream
    have seg := (log.done.valid (log.done.initial (positive_layout hs d))).1
    exact ⟨t,d,typed,fields,param,shape,rfl,seg.bytes,
      seen.trans (layout_events (positions := (Array.range st.schedule.levels.size).map
        (positionsAt st d)) hs.valid shape.shape shape.drawn)⟩
  | read _ _ _ _ stream _ | check _ _ _ _ stream _ _ _ | grind _ _ _ stream _ _ _ =>
    rw [run] at stream; contradiction

private theorem rejection {error : TranscriptError} (hs : st.WellFormed)
    (run : ((openingStream st r).run c).runDuplex start = .error (.transcript error)) :
    error = .grindRejected ∧
    ∃ (t : TypedOpening) (d : Draws) (ms ns : List Message) (a b : ByteArray),
      t.proof.parameters = st.parameters ∧ t.proof.StreamShaped st.schedule d ∧
      (opening st r t).runDuplex start = .error (.transcript error) ∧
      observed (opening st r t) start = observed ((openingStream st r).run c) start ∧
      drawnLayout st d = ms ++ ns ∧ writeBody st.schedule false t.proof = a ++ b ∧
      Log ⟨st,t,d⟩ c ms a ∧
      ∃ pre bits n post,
        ms.flatMap (Message.events st.schedule t.proof d) = pre ++ .grind bits n :: post ∧
        observed ((openingStream st r).run c) start = pre ++ [.grind bits n] := by
  obtain ⟨t,d,param,shape,early | ⟨out,result⟩⟩ := forward hs r c start
  · obtain ⟨_,_,bad,_⟩ := early
    rw [run] at bad
    cases bad
  cases result with
  | grind layout bytes log stream typed same stop =>
    rw [run] at stream
    cases stream
    exact ⟨rfl,t,d,_,_,_,_,param,shape,typed,same,layout,bytes,log,stop⟩
  | ok _ stream _ _ _ | read _ _ _ _ stream _ | check _ _ _ _ stream _ _ _ =>
    rw [run] at stream; cases stream

/-! ## The production walk -/

/-- On a well-formed state, the production walk accepts exactly when the typed walk accepts an
opening whose stream encoding the walk consumes. That opening names the state's set and has the
stream shape for the drawn challenges. The walk consumes exactly its encoding, `writeBody`
without counts, which is the total length of `layout` at the drawn positions. Both walks return
the same values, final state and draws.
`crates/binary-jolt-verifier/src/whir/verify.rs::WhirBits::verify_opening_stream`,
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::run` -/
theorem openingStream_iff {state : State} {request : BitsOpening} {cursor next : Stream.Cursor}
    {opened : Opened} {start finish : Duplex} {draws : Array F128} (hState : state.WellFormed)
    (hOffset : cursor.offset ≤ cursor.bytes.size) (hSize : cursor.bytes.size < Stream.usizeBound) :
    ((openingStream state request).run cursor).runDuplex start =
        .ok ((opened, next), finish, draws) ↔
      ∃ (typed : TypedOpening) (drawn : Draws),
        (opening state request typed).runDuplex start = .ok (opened, finish, draws) ∧
        draws.toList = drawn.flatten ∧ typed.proof.parameters = state.parameters ∧
        typed.proof.StreamShaped state.schedule drawn ∧
        next.bytes = cursor.bytes ∧
        next.offset = cursor.offset + totalLength (drawnLayout state drawn) ∧
        writeBody state.schedule false typed.proof =
          cursor.bytes.extract cursor.offset next.offset := by
  constructor
  · intro run
    obtain ⟨t,d,typed,fields,param,shape,rfl,bytes,_⟩ := success hState run
    exact ⟨t,d,typed,fields,param,shape,rfl,rfl,bytes⟩
  · rintro ⟨t,d,typed,fields,param,shape,bytes,offset,enc⟩
    have plan := opening_plan hState shape.drawn
    have size := plan.size t.proof ⟨param,shape⟩
    have seg : Codec.Segment cursor.bytes cursor.offset next.offset
        (writeBody state.schedule false t.proof) := by
      refine ⟨by omega,?_,enc⟩
      rw [enc,ByteArray.size_extract] at size
      omega
    have blocks := plan.read cursor t.proof next.offset ⟨hOffset,fun _ => hSize⟩ ⟨param,shape⟩ seg
    cases hr : checkRequest state request with
    | error e =>
      rw [opening,(checkTyped_eq_ok_iff hState).mpr ⟨param,shape.shape⟩] at typed
      simp only [Bind.bind,Except.bind,hr] at typed
      cases typed
    | ok slices =>
      obtain ⟨_,sync⟩ := compare_walk hState param shape blocks hr
      have eq : next = advance cursor (drawnLayout state d) := by
        cases next
        exact congrArg₂ Stream.Cursor.mk bytes offset
      rw [eq]
      exact sync.back typed fields

/-- On a well-formed state, an accepted production walk consumes exactly the stream encoding of
an opening that is accepted for the drawn challenges and has the stream shape. It returns
`openedOf`, performs exactly the events of `openingEvents`, and the transcript follows them.
`crates/binary-jolt-verifier/src/whir/verify.rs::WhirBits::verify_opening_stream` -/
theorem openingStream_sound {state : State} {request : BitsOpening} {cursor next : Stream.Cursor}
    {opened : Opened} {start finish : Duplex} {draws : Array F128} (hState : state.WellFormed)
    (hRun : ((openingStream state request).run cursor).runDuplex start =
      .ok ((opened, next), finish, draws)) :
    ∃ (typed : TypedOpening) (drawn : Draws),
      draws.toList = drawn.flatten ∧ Accepts state request typed.proof drawn ∧
      typed.proof.StreamShaped state.schedule drawn ∧
      opened = openedOf state request typed.proof drawn ∧
      observed ((openingStream state request).run cursor) start =
        openingEvents state.schedule typed.proof drawn ∧
      Follows start (openingEvents state.schedule typed.proof drawn) finish ∧
      next.bytes = cursor.bytes ∧
      next.offset = cursor.offset + (writeBody state.schedule false typed.proof).size ∧
      writeBody state.schedule false typed.proof =
        cursor.bytes.extract cursor.offset next.offset := by
  obtain ⟨t,d,typed,fields,param,shape,rfl,bytes,seen⟩ := success hState hRun
  obtain ⟨other,eq,acc,value,follows⟩ := (opening_iff hState).mp typed
  have same := (Draws.flatten_inj (suffix := []) (otherSuffix := []) acc.draws shape.drawn
    (by simp only [List.append_nil,← eq,← fields])).1
  subst other
  have size := (opening_plan hState shape.drawn).size t.proof ⟨param,shape⟩
  exact ⟨t,d,fields,acc,shape,value,seen,follows,rfl,by rw [size]; rfl,bytes⟩

/-- On a well-formed state, a read failure of the production walk is a wire failure, never a
failed hint check. It is the failure of the next read of `drawnLayout` after an execution prefix
of `reads` reads. Rust reports the start of that read unless a protected round has complete
coefficients and a truncated or malformed nonce. In that case it reports the start of the
nonce. The walk performed exactly the events after the completed reads.
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages`,
`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::span`,
`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::read_round` -/
theorem openingStream_read_error {state : State} {request : BitsOpening} {cursor : Stream.Cursor}
    {start : Duplex} {error : StreamError} (hState : state.WellFormed)
    (hOffset : cursor.offset ≤ cursor.bytes.size) (hSize : cursor.bytes.size < Stream.usizeBound)
    (hRun : ((openingStream state request).run cursor).runDuplex start =
      .error (.stage (.read error))) :
    ∃ (typed : TypedOpening) (drawn : Draws) (reads : Nat) (message : Message)
      (failure : Stream.WireError),
      ExecutionPrefix state request cursor start typed drawn reads ∧
      (drawnLayout state drawn)[reads]? = some message ∧
      message.failure cursor.bytes
          (cursor.offset + totalLength ((drawnLayout state drawn).take reads)) = some failure ∧
      error = .wire failure ∧
      observed ((openingStream state request).run cursor) start =
        ((drawnLayout state drawn).take reads).flatMap
          (Message.events state.schedule typed.proof drawn) := by
  obtain ⟨t,d,param,shape,early | ⟨out,result⟩⟩ := forward hState request cursor start
  · obtain ⟨_,_,bad,_⟩ := early
    rw [hRun] at bad; cases bad
  cases result with
  | @read pre post a b e layout bytes log bad stream seen =>
    rw [hRun] at stream
    cases stream
    have hc : Safe cursor := ⟨hOffset,hOffset.trans_lt hSize⟩
    obtain ⟨left,m,right,x,y,f,rfl,rfl,done,failed,rfl,quiet⟩ :=
      bad ⟨(log.done.safe hc).1,fun _ => hSize⟩
    rw [← List.append_assoc] at layout
    rw [← ByteArray.append_assoc] at bytes
    have events : observed ((openingStream state request).run cursor) start =
        (pre ++ left).flatMap (Message.events state.schedule t.proof d) := by
      change left.flatMap (Message.events state.schedule t.proof d) = [] at quiet
      rw [List.flatMap_append,quiet,List.append_nil]
      exact seen
    have ep := prefix_of_done param shape layout bytes (log.done.append done) hc events
    refine ⟨t,d,_,m,f,ep,?_,?_,rfl,?_⟩
    · rw [layout,List.getElem?_append_right le_rfl,Nat.sub_self]; rfl
    · rw [layout,List.take_left,← show (advance cursor (pre ++ left)).offset =
        cursor.offset + totalLength (pre ++ left) from rfl,advance_append]
      exact failed
    · rw [layout,List.take_left,events]
  | ok _ stream _ _ _ | check _ _ _ _ stream _ _ _ | grind _ _ _ stream _ _ _ =>
    rw [hRun] at stream; cases stream

/-- On a well-formed state, a check failure of the production walk follows an execution prefix
of `reads` reads, after exactly the events after those reads. `FailsAfter` fixes `reads` by the
check that fails, so the prefix holds every hint that check reads. The typed walk fails the same
way on the prefix's opening, after the same events.
`crates/binary-jolt-verifier/src/whir/verify/body.rs::OpeningBody::streamed` -/
theorem openingStream_check_error {state : State} {request : BitsOpening}
    {cursor : Stream.Cursor} {start : Duplex} {error : Error} (hState : state.WellFormed)
    (hRun : ((openingStream state request).run cursor).runDuplex start =
      .error (.stage (.check error))) :
    ∃ (typed : TypedOpening) (drawn : Draws) (reads : Nat),
      ExecutionPrefix state request cursor start typed drawn reads ∧
      FailsAfter (drawnLayout state drawn) state.schedule.levels.size reads error ∧
      observed ((openingStream state request).run cursor) start =
        ((drawnLayout state drawn).take reads).flatMap
          (Message.events state.schedule typed.proof drawn) ∧
      (opening state request typed).runDuplex start = .error (.stage error) ∧
      observed (opening state request typed) start =
        observed ((openingStream state request).run cursor) start := by
  obtain ⟨t,d,param,shape,early | ⟨out,result⟩⟩ := forward hState request cursor start
  · obtain ⟨e,hr,stream,typed,seen,other⟩ := early
    rw [hRun] at stream
    cases stream
    exact ⟨t,d,0,empty_prefix param shape seen,request_error hr _ _,seen,typed,
      other.trans seen.symm⟩
  cases result with
  | check layout bytes log bad stream typed seen same =>
    rw [hRun] at stream
    cases stream
    obtain ⟨pos,why⟩ := bad.failure hState layout
    have ep := prefix_of_done param shape layout bytes log.done (log.done.initial pos) seen
    exact ⟨t,d,_,ep,why,by rw [layout,List.take_left]; exact seen,typed,same⟩
  | ok _ stream _ _ _ | read _ _ _ _ stream _ | grind _ _ _ stream _ _ _ =>
    rw [hRun] at stream; cases stream

/-- On a well-formed state, the only transcript failure of the production walk is a rejected
proof of work, which Rust reports as `PhaseProofOfWork`. It follows an execution prefix of at
least one read, and the typed walk fails the same way on the prefix's opening, after the same
events.
`crates/binary-jolt-verifier/src/whir/verify.rs::check_site` -/
theorem openingStream_transcript_error {state : State} {request : BitsOpening}
    {cursor : Stream.Cursor} {start : Duplex} {error : TranscriptError} (hState : state.WellFormed)
    (hRun : ((openingStream state request).run cursor).runDuplex start =
      .error (.transcript error)) :
    error = .grindRejected ∧
      ∃ (typed : TypedOpening) (drawn : Draws) (reads : Nat),
        ExecutionPrefix state request cursor start typed drawn reads ∧ 0 < reads ∧
        (opening state request typed).runDuplex start = .error (.transcript error) ∧
        observed (opening state request typed) start =
          observed ((openingStream state request).run cursor) start := by
  obtain ⟨eq,t,d,_,_,_,_,param,shape,typed,same,layout,bytes,log,stop⟩ :=
    rejection hState hRun
  obtain ⟨reads,_,_,_,_,ep,pos,_⟩ := rejected hState param shape layout bytes log stop
  exact ⟨eq,t,d,reads,ep,pos,typed,same⟩

/-- On a well-formed state, a rejected proof of work in the production walk is at the nonce of
the last completed read. That read, `message`, ends in a nonce word, and the failed site is site
`n - 1` of `Schedule.grindSites`, with the read's level, round and difficulty. The failed nonce
is the word at the end of the read in the cursor's bytes. The active events are the first `n`
sites with the prefix opening's nonces, which the bytes fix. The walk's events are those after
the earlier reads, then a prefix of the events after `message` that ends with the failed proof
of work.
`crates/binary-jolt-verifier/src/whir/verify.rs::check_site`,
`crates/binary-jolt-verifier/src/whir/params.rs::Schedule::grind_sites`,
`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::nonce` -/
theorem openingStream_failed_site {state : State} {request : BitsOpening}
    {cursor : Stream.Cursor} {start : Duplex} (hState : state.WellFormed)
    (hRun : ((openingStream state request).run cursor).runDuplex start =
      .error (.transcript .grindRejected)) :
    ∃ (typed : TypedOpening) (drawn : Draws) (reads : Nat) (message : Message) (n : Nat)
      (site : Site) (nonce : UInt32),
      ExecutionPrefix state request cursor start typed drawn reads ∧ 0 < reads ∧
      (drawnLayout state drawn)[reads - 1]? = some message ∧ message.nonce = true ∧
      0 < n ∧ state.schedule.grindSites[n - 1]? = some (site, message.bits) ∧
      site.level = message.level ∧ site.round = message.round ∧
      typed.proof.nonceAt site = some nonce ∧
      nonce.toNat = readLE cursor.bytes
        (cursor.offset + totalLength ((drawnLayout state drawn).take reads) - 8) 8 ∧
      (∀ s ∈ state.schedule.grindSites.take n, (typed.proof.nonceAt s.1).isSome) ∧
      active (observed ((openingStream state request).run cursor) start) =
        (state.schedule.grindSites.take n).map
          (fun s => (s.2, ((typed.proof.nonceAt s.1).getD 0).toUInt64)) ∧
      ∃ before : List Event,
        observed ((openingStream state request).run cursor) start =
          ((drawnLayout state drawn).take (reads - 1)).flatMap
            (Message.events state.schedule typed.proof drawn) ++
            before ++ [.grind message.bits nonce.toUInt64] ∧
        before ++ [.grind message.bits nonce.toUInt64] <+:
          message.events state.schedule typed.proof drawn := by
  obtain ⟨_,t,d,_,_,_,_,param,shape,_,_,layout,bytes,log,stop⟩ := rejection hState hRun
  exact ⟨t,d,rejected hState param shape layout bytes log stop⟩

end BinaryJoltQed.Verifier.Whir
