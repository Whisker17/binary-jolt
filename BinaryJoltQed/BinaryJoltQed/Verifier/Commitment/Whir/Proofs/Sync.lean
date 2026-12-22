import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Blocks
import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Drive
import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Layout

/-!
# Coupling the ordered and typed walks

Both walks follow the same path up to a read or a check failure. A read failure can
interrupt a block of several reads before the block's first transcript event.
-/

namespace BinaryJoltQed.Verifier.Whir.OrderedProof

open Transcript Codec
open BinaryJoltQed.Verifier.Stream (Cursor)

/-- The fixed inputs for comparing the two walks. -/
structure Inputs where
  state : State
  typed : TypedOpening
  drawn : Draws

/-- The events that follow each read in the layout. -/
def Inputs.events (z : Inputs) := Message.events z.state.schedule z.typed.proof z.drawn

/-- The site of an entry carrying a nonce. Only entries with `m.nonce` use this map. -/
def siteOf (m : Message) : Site :=
  let phase := match m.kind with
    | .fold => Phase.fold
    | .closing => .closing
    | .batch => .batch
    | .positions => .positions
    | _ => .bridge
  ⟨phase,m.level,m.round⟩

/-- Every active site gets its nonce from the final word of its read. -/
inductive Stamped (p : Opening) : Cursor → List Message → Prop
  | nil {c} : Stamped p c []
  | cons {c : Cursor} {m : Message} {ms}
      (word : m.nonce → ∃ n, p.nonceAt (siteOf m) = some n ∧
        n.toNat = readLE c.bytes ((advance c [m]).offset - 8) 8)
      (tail : Stamped p (advance c [m]) ms) : Stamped p c (m::ms)

variable {α β : Type} {z : Inputs} {full final : Bool} {c : Cursor}
  {ms ns : List Message} {a b : ByteArray} {xs ys : List F128} {x : α} {y : β}

/-- The cursor for the second list starts after the first. -/
theorem Stamped.append {p : Opening} (h : Stamped p c ms) (k : Stamped p (advance c ms) ns) :
    Stamped p c (ms ++ ns) := by
  induction h with
  | nil => exact k
  | @cons c m ms word _ ih =>
    refine .cons word (ih ?_)
    rw [← advance_append]
    exact k

/-- A completed part of the layout, including the provenance of its nonces. -/
structure Log (z : Inputs) (c : Cursor) (ms : List Message) (a : ByteArray) : Prop where
  done : Done c ms a
  stamped : Stamped z.typed.proof c ms

/-- The empty log has no active site. -/
theorem Log.empty (z : Inputs) (c : Cursor) : Log z c [] .empty :=
  ⟨Done.empty c,.nil⟩

/-- Joining two logs preserves every recorded nonce. -/
theorem Log.append (h : Log z c ms a) (k : Log z (advance c ms) ns b) :
    Log z c (ms ++ ns) (a ++ b) :=
  ⟨h.done.append k.done,h.stamped.append k.stamped⟩

/-- A read failure with no intervening events between the beginning of the block
and the failed read. -/
def Interrupted (z : Inputs) (c : Cursor) (ms : List Message) (bytes : ByteArray)
    (e : StreamError) : Prop :=
  ∃ xs m ys a b err, ms = xs ++ m :: ys ∧ bytes = a ++ b ∧ Done c xs a ∧
    m.failure c.bytes (advance c xs).offset = some err ∧ e = .wire err ∧
    xs.flatMap z.events = []

/-- Unread entries cannot affect an interrupted block. -/
theorem Interrupted.right {e : StreamError} (h : Interrupted z c ms a e)
    (ns : List Message) (b : ByteArray) : Interrupted z c (ms ++ ns) (a ++ b) e := by
  obtain ⟨pre,m,post,left,right,err,rfl,rfl,done,bad,rfl,quiet⟩ := h
  exact ⟨pre,m,post ++ ns,left,right ++ b,err,by simp,ByteArray.append_assoc ..,
    done,bad,rfl,quiet⟩

/-- Checks inside the walk follow a siblings entry or all the closing rounds.
The flag permits the closing check only at the end of the whole walk. -/
def Checked (z : Inputs) (final : Bool) (ms ns : List Message) (e : Error) : Prop :=
  (∃ (pre : List Message) (m : Message), ms = pre ++ [m] ∧ 0 < totalLength ms ∧ m.kind = .siblings ∧
    (e = .merkleAuthentication m.level ∨
      (m.level + 1 = z.state.schedule.levels.size ∧ ∃ j, e = .finalCodeMismatch j))) ∨
  (final = true ∧ ns = [] ∧ e = .closingIdentityMismatch)

/-- Earlier reads do not change the read immediately preceding a check. -/
theorem Checked.left {e : Error} {post : List Message} (h : Checked z final ns post e)
    (ms : List Message) : Checked z final (ms ++ ns) post e := by
  rcases h with ⟨pre,m,rfl,pos,kind,eq⟩ | last
  · exact .inl ⟨ms ++ pre,m,by simp,by rw [OpeningWireBound.total_append]; omega,kind,eq⟩
  · exact .inr last

/-- The remaining reads are irrelevant to an internal check failure. -/
theorem Checked.right {e : Error} (h : Checked z false ms ns e)
    (post : List Message) (last : Bool) : Checked z last ms (ns ++ post) e := by
  rcases h with before | bad
  · exact .inl before
  · cases bad.1

/-- A comparison for the given challenge list. Both programs reach the prescribed result,
or the stream hits a read error, or both programs hit the same check error. The duplex may
reject a proof of work earlier on the common path. -/
inductive Sync (z : Inputs) (full final : Bool) :
    Streaming α → FS Error α → Cursor → List Message → ByteArray → List F128 → α → Prop
  | ok {s : Streaming α} {p c ms a xs x} (log : Log z c ms a)
      (path : Drive (s.run c) p (ms.flatMap z.events) xs
        (.pure (x,advance c ms)) (.pure x)) : Sync z full final s p c ms a xs x
  | read {s : Streaming α} {p c pre post a b xs ys x e q} (partialInput : full = false)
      (log : Log z c pre a) (bad : InRange true (advance c pre) →
        Interrupted z (advance c pre) post b e)
      (path : Drive (s.run c) p (pre.flatMap z.events) xs (.fail (.read e)) q) :
      Sync z full final s p c (pre ++ post) (a ++ b) (xs ++ ys) x
  | check {s : Streaming α} {p c pre post a b xs ys x e} (log : Log z c pre a)
      (bad : Checked z final pre post e)
      (path : Drive (s.run c) p (pre.flatMap z.events) xs (.fail (.check e)) (.fail e)) :
      Sync z full final s p c (pre ++ post) (a ++ b) (xs ++ ys) x

namespace Sync

variable {s : Streaming α} {p : FS Error α} {k : α → Streaming β} {l : α → FS Error β}

private theorem run_bind (s : Streaming α) (k : α → Streaming β) (c : Cursor) :
    (s >>= k).run c = (s.run c >>= fun z => (k z.1).run z.2) := rfl

/-- Returning the same value in both programs consumes no input. -/
theorem ret (z : Inputs) (full final : Bool) (c : Cursor) (x : α) :
    Sync z full final (pure x) (pure x) c [] .empty [] x :=
  .ok (Log.empty z c) (.stop _ _)

/-- A successful comparison can continue at its new cursor. A stopped comparison
retains the same stopping point under either continuation. -/
theorem bind (h : Sync z full false s p c ms a xs x)
    (t : Sync z full final (k x) (l x) (advance c ms) ns b ys y) :
    Sync z full final (s >>= k) (p >>= l) c (ms ++ ns) (a ++ b) (xs ++ ys) y := by
  cases h with
  | ok log path =>
    have front := path.bind (fun z => (k z.1).run z.2) l
    cases t with
    | ok tail rest =>
      refine .ok (log.append tail) ?_
      rw [run_bind,advance_append,List.flatMap_append]
      exact front.append rest
    | @read pre post left right first last _ e q partialInput tail bad rest =>
      rw [← List.append_assoc, ← ByteArray.append_assoc, ← List.append_assoc]
      refine .read partialInput (log.append tail) (e := e) (q := q) ?_ ?_
      · rw [advance_append]; exact bad
      · rw [run_bind,List.flatMap_append]
        exact front.append rest
    | @check pre post left right first last _ e tail bad rest =>
      rw [← List.append_assoc, ← ByteArray.append_assoc, ← List.append_assoc]
      refine .check (log.append tail) (bad.left ms) ?_
      rw [run_bind,List.flatMap_append]
      exact front.append rest
  | @read pre post left right first last _ e q partialInput log bad path =>
    rw [List.append_assoc, ByteArray.append_assoc, List.append_assoc]
    refine .read partialInput log (e := e) (q := q >>= l) (fun hc => (bad hc).right ns b) ?_
    rw [run_bind]
    exact path.bind (fun z => (k z.1).run z.2) l
  | @check pre post left right first last _ e log bad path =>
    rw [List.append_assoc, ByteArray.append_assoc, List.append_assoc]
    refine .check log (bad.right ns final) ?_
    rw [run_bind]
    exact path.bind (fun z => (k z.1).run z.2) l

end Sync

end BinaryJoltQed.Verifier.Whir.OrderedProof
