import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Sync
import BinaryJoltQed.Verifier.Commitment.Whir.Schedule

/-!
# Execution prefixes of the production walk

Successful reads give a segment of the proposed encoding. The same holds for
every earlier prefix, including the prefix ending at a rejected nonce.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript

/-- The production walk from `cursor` and the duplex `start` has completed its first `reads`
stream reads, and `typed` and `drawn` agree with that execution. The opening names the state's
set and has the stream shape for the draws: the schedule's shape, one leaf per drawn position and
exactly the missing siblings. The reads are the first `reads` entries of `drawnLayout`, so each
level's rows and siblings use the positions of that level's draws. Every one of them succeeds on
the cursor's bytes, and the bytes they cover are the start of the opening's stream encoding.
Since the encoding has no counts, the stream shape is what makes the opening's leaves and
digests the ones the walk read. The walk's events contain every event after the reads
before the last one, and they lie within the events after the first `reads` reads. So the draws
that the events contain are the walk's actual draws.
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::run`,
`crates/binary-jolt-verifier/src/proof/stream.rs::Stream` -/
structure ExecutionPrefix (state : State) (request : BitsOpening) (cursor : Stream.Cursor)
    (start : Duplex) (typed : TypedOpening) (drawn : Draws) (reads : Nat) : Prop where
  /-- The opening names the state's parameter set. -/
  parameters : typed.proof.parameters = state.parameters
  /-- The opening has the stream shape for the draws, which includes the schedule's shape and
  the draws' counts. -/
  stream : typed.proof.StreamShaped state.schedule drawn
  /-- The completed reads are entries of the layout. -/
  within : reads ≤ (drawnLayout state drawn).length
  /-- Each completed read succeeds on the cursor's bytes. -/
  succeeded : firstFailure cursor.bytes cursor.offset ((drawnLayout state drawn).take reads) = none
  /-- The bytes of the completed reads start the opening's stream encoding. -/
  bytes : (writeBody state.schedule false typed.proof).extract 0
      (totalLength ((drawnLayout state drawn).take reads)) =
    cursor.bytes.extract cursor.offset
      (cursor.offset + totalLength ((drawnLayout state drawn).take reads))
  /-- The walk performed every event after the reads before the last completed one. -/
  completed : ((drawnLayout state drawn).take (reads - 1)).flatMap
      (Message.events state.schedule typed.proof drawn) <+:
    observed ((openingStream state request).run cursor) start
  /-- The walk performed no event after the next read. -/
  attempted : observed ((openingStream state request).run cursor) start <+:
    ((drawnLayout state drawn).take reads).flatMap
      (Message.events state.schedule typed.proof drawn)

/-- The production walk reports the check failure `error` right after its first `reads` reads
of `messages`, the reads of an opening with `levels` levels. A failed authentication of level
`i` follows that level's siblings read, and a final code mismatch follows the last level's
siblings read. A closing identity mismatch follows every read. On a well-formed state every
other check failure of the production walk is a request check, before any read.
`crates/binary-jolt-verifier/src/whir/verify/body.rs::Walk::authenticate`,
`crates/binary-jolt-verifier/src/whir/verify/body.rs::Walk::complete`,
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::run`,
`crates/binary-jolt-verifier/src/whir/verify.rs::WhirBits::opening_body` -/
def FailsAfter (messages : List Message) (levels reads : Nat) : Error → Prop
  | .merkleAuthentication i =>
    0 < reads ∧ (messages[reads - 1]?.map fun message => (message.kind, message.level)) =
      some (.siblings, i)
  | .finalCodeMismatch _ =>
    0 < reads ∧ (messages[reads - 1]?.map fun message => (message.kind, message.level)) =
      some (.siblings, levels - 1)
  | .closingIdentityMismatch => reads = messages.length
  | _ => reads = 0

namespace OrderedProof

open BinaryJoltQed.Verifier.Stream (Cursor)
open private Codec.failure_append from BinaryJoltQed.Verifier.Commitment.Whir.Consumption
open private checkRowExponent columnHigh from BinaryJoltQed.Verifier.Commitment.Whir.Defs.Check

variable {st : State} {r : BitsOpening} {t : TypedOpening} {d : Draws}
  {start : Duplex} {c : Cursor} {ms ns rest : List Message} {a b : ByteArray} {e : Error}

private theorem positive_level (s : Schedule) (i : Nat) (l : Level) (ps : Array Nat) :
    0 < totalLength (levelLayout s i l ps) := by
  unfold levelLayout
  rw [OpeningWireBound.total_append,OpeningWireBound.total_append]
  split_ifs <;> simp [totalLength,Message.length,Message.nonce,MessageKind.hasNonce]

/-- The opening always reads at least one root or final code. -/
theorem positive_layout (hs : st.WellFormed) (d : Draws) :
    0 < totalLength (drawnLayout st d) := by
  have h : 0 < st.schedule.levels.toList.zipIdx.length := by
    simpa using Schedule.valid_pos hs.valid
  unfold drawnLayout layout
  generalize st.schedule.levels.toList.zipIdx = ls at h ⊢
  cases ls with
  | nil => contradiction
  | cons z zs =>
    obtain ⟨l,i⟩ := z
    rw [List.flatMap_cons, ← List.singleton_append, OpeningWireBound.total_append,
      OpeningWireBound.total_append, OpeningWireBound.total_append]
    dsimp only
    have pos := positive_level st.schedule i l
      (((Array.range st.schedule.levels.size).map (positionsAt st d))[i]?.getD #[])
    omega

/-- A request error occurs before the first read. -/
theorem request_error (h : checkRequest st r = .error e) (ms : List Message) (n : Nat) :
    FailsAfter ms n 0 e := by
  simp only [checkRequest,checkRowExponent,checkLength,columnHigh,Bind.bind,Except.bind,
    Pure.pure,Except.pure,throw,throwThe,MonadExceptOf.throw] at h
  split_ifs at h <;> try (cases h; rfl)
  cases he : r.columnPoint.back? <;> simp only [he] at h <;> cases h
  rfl

/-- The stream check determines the last completed read. -/
theorem Checked.failure (hs : st.WellFormed)
    (h : Checked ⟨st,t,d⟩ true ms ns e) (layout : drawnLayout st d = ms ++ ns) :
    0 < totalLength ms ∧ FailsAfter (drawnLayout st d) st.schedule.levels.size ms.length e := by
  rw [layout]
  rcases h with ⟨pre,m,rfl,pos,kind,bad⟩ | ⟨_,rfl,rfl⟩
  · refine ⟨pos,?_⟩
    have idx : ((pre ++ [m]) ++ ns)[(pre ++ [m]).length - 1]? = some m := by
      rw [List.append_assoc,List.length_append,List.length_singleton,Nat.add_sub_cancel,
        List.getElem?_append_right le_rfl,Nat.sub_self]
      rfl
    rcases bad with rfl | ⟨last,j,rfl⟩
    · rw [FailsAfter,idx]
      simp [kind]
    · change m.level + 1 = st.schedule.levels.size at last
      rw [FailsAfter,idx]
      simp [kind,← last]
  · rw [List.append_nil] at layout ⊢
    exact ⟨layout ▸ positive_layout hs d,rfl⟩

/-- A failed initial check has an empty execution prefix, even at an invalid cursor. -/
theorem empty_prefix (param : t.proof.parameters = st.parameters)
    (shape : t.proof.StreamShaped st.schedule d)
    (seen : observed ((openingStream st r).run c) start = []) :
    ExecutionPrefix st r c start t d 0 := by
  refine ⟨param,shape,Nat.zero_le _,rfl,?_,?_,?_⟩
  · simp [totalLength]
  · rw [seen]; exact ⟨[],rfl⟩
  · rw [seen]; exact ⟨[],rfl⟩

/-- Truncate a successful log to any earlier boundary between reads. -/
theorem prefix_of_log (param : t.proof.parameters = st.parameters)
    (shape : t.proof.StreamShaped st.schedule d)
    (layout : drawnLayout st d = (ms ++ rest) ++ ns)
    (bytes : writeBody st.schedule false t.proof = a ++ b)
    (done : Done c (ms ++ rest) a) (hc : Safe c)
    (before : (ms.take (ms.length - 1)).flatMap (Message.events st.schedule t.proof d) <+:
      observed ((openingStream st r).run c) start)
    (after : observed ((openingStream st r).run c) start <+:
      ms.flatMap (Message.events st.schedule t.proof d)) :
    ExecutionPrefix st r c start t d ms.length := by
  obtain ⟨seg,valid⟩ := done.valid hc
  rw [Codec.failure_append] at valid
  have good : firstFailure c.bytes c.offset ms = none := by
    cases h : firstFailure c.bytes c.offset ms with
    | none => rfl
    | some => rw [h] at valid; contradiction
  have len := done.size
  rw [OpeningWireBound.total_append] at len
  have small : totalLength ms ≤ a.size := by omega
  have part := congrArg (fun x : ByteArray => x.extract 0 a.size) bytes
  rw [ByteArray.extract_append_eq_left rfl] at part
  have eq := part.trans seg.bytes
  have take := congrArg (fun x : ByteArray => x.extract 0 (totalLength ms)) eq
  have bound : c.offset + totalLength ms ≤ (advance c (ms ++ rest)).offset := by
    simp [advance,OpeningWireBound.total_append]
  simp only [ByteArray.extract_extract,Nat.zero_add,Nat.add_zero,Nat.min_eq_left small,
    Nat.min_eq_left bound] at take
  refine ⟨param,shape,?_,?_,?_,?_,?_⟩
  · simp [layout]
  · rw [layout,List.append_assoc,List.take_left]; exact good
  · rw [layout,List.append_assoc,List.take_left]; exact take
  · rw [layout,List.append_assoc,List.take_append_of_le_length (Nat.sub_le _ _)]
    exact before
  · rw [layout,List.append_assoc,List.take_left]; exact after

/-- After all events of a completed block, the observed list gives both prefix bounds. -/
theorem prefix_of_done (param : t.proof.parameters = st.parameters)
    (shape : t.proof.StreamShaped st.schedule d)
    (layout : drawnLayout st d = ms ++ ns)
    (bytes : writeBody st.schedule false t.proof = a ++ b)
    (done : Done c ms a) (hc : Safe c)
    (seen : observed ((openingStream st r).run c) start =
      ms.flatMap (Message.events st.schedule t.proof d)) :
    ExecutionPrefix st r c start t d ms.length := by
  apply prefix_of_log (rest := []) (ns := ns) param shape (by rwa [List.append_nil]) bytes
    (by rwa [List.append_nil]) hc
  · rw [seen]
    refine ⟨(ms.drop (ms.length - 1)).flatMap (Message.events st.schedule t.proof d),?_⟩
    rw [← List.flatMap_append,List.take_append_drop]
  · rw [seen]

end OrderedProof

end BinaryJoltQed.Verifier.Whir
