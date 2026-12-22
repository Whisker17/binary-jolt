import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Atoms
import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Sync

/-!
# Reads followed by transcript operations

A block has no transcript events until all its reads succeed. The last word of a
protected block then supplies the nonce for the next proof of work.
-/

namespace BinaryJoltQed.Verifier.Whir.OrderedProof

open Transcript Codec
open BinaryJoltQed.Verifier.Stream (Cursor)

variable {α β γ : Type} {z : Inputs} {full final : Bool} {c : Cursor}
  {ms ns : List Message} {a b : ByteArray} {xs ys : List F128}
  {r : OpeningRead α} {f : α → ByteArray} {x : α} {y : β} {out : γ}

/-- No proper prefix of the block contributes events. -/
def Quiet (z : Inputs) (ms : List Message) : Prop :=
  ∀ pre m post, ms = pre ++ m :: post → pre.flatMap z.events = []

/-- A single entry has only the empty proper prefix. -/
theorem Quiet.single (z : Inputs) (m : Message) : Quiet z [m] := by
  intro pre n post h
  cases pre with
  | nil => rfl
  | cons => simp at h

/-- A completed entry ending in an enabled nonce yields its value in the input. -/
theorem Stamped.single {p : Opening} {m : Message} {n : Option UInt32}
    (eq : p.nonceAt (siteOf m) = n) (ok : NonceOk m.bits n)
    (data : ByteArray) (done : Done c [m] (data ++ Wire.nonceBytes m.bits n)) :
    Stamped p c [m] := by
  refine .cons (fun active => ?_) .nil
  have nz : m.bits ≠ 0 := by
    intro zero
    simp [Message.nonce,zero] at active
  obtain ⟨v,hv,enc⟩ := (nonce_encoding ok).2 nz
  have pos : 0 < totalLength [m] := by simp [totalLength, Message.length, active]
  have seg := (done.valid (done.initial pos)).1
  rw [enc] at seg
  exact ⟨v,eq.trans hv,(last_word seg).symm⟩

/-- A standalone nonce has no preceding data in its entry. -/
theorem Stamped.nonce {p : Opening} {m : Message} {n : Option UInt32}
    (eq : p.nonceAt (siteOf m) = n) (ok : NonceOk m.bits n)
    (done : Done c [m] (Wire.nonceBytes m.bits n)) : Stamped p c [m] := by
  apply Stamped.single eq ok .empty
  rwa [ByteArray.empty_append]

namespace Sync

/-- Only the run from the specified cursor matters for the comparison. -/
theorem congr {s t : Streaming α} {p : FS Error α} (h : Sync z full final s p c ms a xs x)
    (eq : t.run c = s.run c) : Sync z full final t p c ms a xs x := by
  cases h with
  | ok log path => exact .ok log (eq.symm ▸ path)
  | read partialInput log bad path => exact .read partialInput log bad (eq.symm ▸ path)
  | check log bad path => exact .check log bad (eq.symm ▸ path)

/-- The read either stops before the first event or yields the proposed value and
advances to the next block. -/
theorem readBlock {k : α → Streaming β} {p : FS Error β}
    (block : Block r ms f full c x) (quiet : Quiet z ms)
    (success : Done c ms (f x) →
      Sync z full final (fun _ => (k x).run (advance c ms)) p c (ms ++ ns)
        (f x ++ b) xs y) :
    Sync z full final (liftRead r >>= k) p c (ms ++ ns) (f x ++ b) xs y := by
  unfold Block at block
  have run : (liftRead r >>= k).run c =
      match r c with
      | .ok (v,next) => (k v).run next
      | .error e => FS.fail (.read e) := by
    change (liftRead r c >>= fun v => (k v.1).run v.2) = _
    unfold liftRead
    cases r c <;> rfl
  cases hr : r c with
  | ok pair =>
    obtain ⟨v,next⟩ := pair
    rw [hr] at run block
    obtain ⟨rfl,rfl,done⟩ := block
    exact (success done).congr run
  | error e =>
    rw [hr] at run block
    have broken (hc : InRange true c) : Interrupted z c ms (f x) e := by
      obtain ⟨pre,m,post,left,right,err,eq,enc,done,bad,he⟩ := block.2 hc
      exact ⟨pre,m,post,left,right,err,eq,enc,done,bad,he,quiet _ _ _ eq⟩
    have stop : Drive ((liftRead r >>= k).run c) p [] [] (.fail (.read e)) p := by
      rw [run]
      exact .stop _ _
    simpa only [List.nil_append, ByteArray.empty_append] using
      (Sync.read (final := final) (ys := xs) (x := y) block.1 (Log.empty z c)
        (fun hc => (broken hc).right ns b) stop)

/-- A successful read and its transcript program can feed a continuation that
depends on both the value read and the challenges drawn. -/
theorem readStep {op : α → FS Error β} {k : α → β → Streaming γ} {l : α → β → FS Error γ}
    (block : Block r ms f full c x) (quiet : Quiet z ms)
    (stamp : Done c ms (f x) → Stamped z.typed.proof c ms)
    (path : Path (op x) (ms.flatMap z.events) xs y)
    (tail : Sync z full final (k x y) (l x y) (advance c ms) ns b ys out) :
    Sync z full final
      (liftRead r >>= fun v => (streamSource z.state.schedule).run (op v) >>= k v)
      (op x >>= l x) c (ms ++ ns) (f x ++ b) (xs ++ ys) out := by
  apply readBlock block quiet
  intro done
  have front : Sync z full false
      (fun _ => ((streamSource z.state.schedule).run (op x)).run (advance c ms))
      (op x) c ms (f x) xs y := .ok ⟨done,stamp done⟩ (Drive.lift path _)
  exact (front.bind (k := k x) (l := l x) tail).congr rfl

/-- When the read is the last action of the step, the transcript supplies its result. -/
theorem readLast {op : α → FS Error β}
    (block : Block r ms f full c x) (quiet : Quiet z ms)
    (stamp : Done c ms (f x) → Stamped z.typed.proof c ms)
    (path : Path (op x) (ms.flatMap z.events) xs y) :
    Sync z full final (liftRead r >>= fun v => (streamSource z.state.schedule).run (op v))
      (op x) c ms (f x) xs y := by
  rw [← List.append_nil ms, ← (show f x ++ ByteArray.empty = f x from ByteArray.append_empty)]
  apply readBlock block quiet
  intro done
  rw [List.append_nil, ByteArray.append_empty]
  exact .ok ⟨done,stamp done⟩ (Drive.lift path _)

end Sync

end BinaryJoltQed.Verifier.Whir.OrderedProof
