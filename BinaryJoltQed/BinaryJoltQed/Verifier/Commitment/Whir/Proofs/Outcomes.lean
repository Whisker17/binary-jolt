import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Sync

/-!
# Outcomes of the two coupled walks

The observed draws determine how far both programs follow the common path. The first
failure can be a read, a check or a rejected nonce within that path.
-/

namespace BinaryJoltQed.Verifier.Whir.OrderedProof

open Transcript Codec
open BinaryJoltQed.Verifier.Stream (Cursor)

variable {α ε : Type} {z : Inputs} {full final : Bool} {c : Cursor}
  {ms : List Message} {a : ByteArray} {xs : List F128} {x : α}
  {s : Streaming α} {p : FS Error α} {start finish : Duplex} {draws : Array F128}

private theorem recorded {q : FS ε α} (acc : Array F128)
    (h : q.runDuplexFrom start acc = .ok (x,finish,draws)) :
    draws.toList = acc.toList ++ answers (observed q start) := by
  induction q generalizing start acc with
  | pure =>
    cases h
    simp [observed,answers]
  | fail => cases h
  | absorb _ _ ih => exact ih acc h
  | draw n k ih =>
    rw [FS.runDuplexFrom] at h
    cases he : drawDuplex n start with
    | error => rw [he] at h; contradiction
    | ok pair =>
      obtain ⟨v,t⟩ := pair
      rw [he] at h
      have eq := ih v (start := t) (acc ++ v.toArray) h
      rw [observed,he]
      change draws.toList = acc.toList ++ (v.toList ++ answers (observed (k v) t))
      rw [Array.toList_append,List.append_assoc] at eq
      exact eq
  | grind b n k ih =>
    rw [FS.runDuplexFrom] at h
    cases he : grindDuplex b n start with
    | error => rw [he] at h; contradiction
    | ok t =>
      rw [he] at h
      rw [observed,he]
      cases n <;> exact ih acc h

/-- The result array of a successful run lists the answers to its draw events. -/
theorem recorded_draws {q : FS ε α} (h : q.runDuplex start = .ok (x,finish,draws)) :
    draws.toList = answers (observed q start) :=
  recorded (q := q) (start := start) #[] h

/-- The common path has ended. The three failure cases retain the corresponding
part of the read log and the split of the proposed encoding. -/
inductive Outcome (z : Inputs) (final : Bool) (s : Streaming α) (p : FS Error α)
    (c : Cursor) (ms : List Message) (a : ByteArray) (xs : List F128) (x : α)
    (start : Duplex) : Prop
  | ok {finish : Duplex} {draws : Array F128} (log : Log z c ms a)
      (stream : (s.run c).runDuplex start = .ok ((x,advance c ms),finish,draws))
      (typed : p.runDuplex start = .ok (x,finish,draws))
      (seen : observed (s.run c) start = ms.flatMap z.events)
      (fields : draws.toList = xs)
  | read {pre post : List Message} {left right : ByteArray} {e : StreamError}
      (layout : ms = pre ++ post) (bytes : a = left ++ right)
      (log : Log z c pre left)
      (bad : InRange true (advance c pre) → Interrupted z (advance c pre) post right e)
      (stream : (s.run c).runDuplex start = .error (.stage (.read e)))
      (seen : observed (s.run c) start = pre.flatMap z.events)
  | check {pre post : List Message} {left right : ByteArray} {e : Error}
      (layout : ms = pre ++ post) (bytes : a = left ++ right)
      (log : Log z c pre left) (bad : Checked z final pre post e)
      (stream : (s.run c).runDuplex start = .error (.stage (.check e)))
      (typed : p.runDuplex start = .error (.stage e))
      (seen : observed (s.run c) start = pre.flatMap z.events)
      (same : observed p start = observed (s.run c) start)
  | grind {pre post : List Message} {left right : ByteArray}
      (layout : ms = pre ++ post) (bytes : a = left ++ right)
      (log : Log z c pre left)
      (stream : (s.run c).runDuplex start = .error (.transcript .grindRejected))
      (typed : p.runDuplex start = .error (.transcript .grindRejected))
      (same : observed p start = observed (s.run c) start)
      (stop : ∃ before bits n after, pre.flatMap z.events = before ++ .grind bits n :: after ∧
        observed (s.run c) start = before ++ [.grind bits n])

/-- Run the comparison forward with the answers observed on the stream. -/
theorem Sync.run (h : Sync z full final s p c ms a xs x)
    {pad extra : List F128} (agree : answers (observed (s.run c) start) ++ pad = xs ++ extra) :
    Outcome z final s p c ms a xs x start := by
  cases h with
  | ok log path =>
    rcases path.run #[] agree with ⟨f,ds,run,typed,seen,_⟩ | ⟨run,typed,same,stop⟩
    · have good : (s.run c).runDuplex start = .ok ((x,advance c ms),f,ds) := run
      simp only [observed,List.append_nil] at seen
      exact .ok log good typed seen ((recorded_draws good).trans (by rw [seen,path.fields]))
    · exact .grind (List.append_nil _).symm ByteArray.append_empty.symm log run typed same stop
  | read _ log bad path =>
    rw [List.append_assoc] at agree
    rcases path.run #[] agree with ⟨_,_,run,_,seen,_⟩ | ⟨run,typed,same,stop⟩
    · exact .read rfl rfl log bad run (by simpa only [observed,List.append_nil] using seen)
    · exact .grind rfl rfl log run typed same stop
  | check log bad path =>
    rw [List.append_assoc] at agree
    rcases path.run #[] agree with ⟨_,_,run,typed,seen,other⟩ | ⟨run,typed,same,stop⟩
    · simp only [observed,List.append_nil] at seen other
      exact .check rfl rfl log bad run typed seen (other.trans seen.symm)
    · exact .grind rfl rfl log run typed same stop

/-- A complete encoding precludes a read error. Typed success then forces the same
result on the stream, with the cursor at the end of the layout. -/
theorem Sync.back {y : α} (h : Sync z true final s p c ms a xs x)
    (run : p.runDuplex start = .ok (y,finish,draws)) (fields : draws.toList = xs) :
    (s.run c).runDuplex start = .ok ((y,advance c ms),finish,draws) := by
  have agree := (recorded_draws run).symm.trans fields
  unfold FS.runDuplex at run
  cases h with
  | ok log path =>
    rcases path.flip.run #[] (congrArg (fun l => l ++ []) agree) with
      ⟨f,ds,typed,stream,_,_⟩ | ⟨typed,_⟩
    · rw [run,FS.runDuplexFrom] at typed
      cases typed
      exact stream
    · rw [run] at typed; contradiction
  | read bad => cases bad
  | @check _ _ _ _ _ last _ _ log bad path =>
    rcases path.flip.run #[] (pad := []) (extra := last) (by rw [List.append_nil,agree]) with
      ⟨f,ds,typed,_,_,_⟩ | ⟨typed,_⟩
    · rw [run,FS.runDuplexFrom] at typed; contradiction
    · rw [run] at typed; contradiction

end BinaryJoltQed.Verifier.Whir.OrderedProof
