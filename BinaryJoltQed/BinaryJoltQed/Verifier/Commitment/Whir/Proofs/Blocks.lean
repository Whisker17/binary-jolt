import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Verifier.Commitment.Whir.Consumption
import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Run

/-!
# Reading blocks of the opening

A completed block accounts for its bytes and its layout entries. A broken block identifies
the first failing entry, even when some earlier entries of the same block succeeded.
Disabled nonce reads can succeed on an out-of-bounds cursor. A positive byte count restores
the cursor bounds.
-/

namespace BinaryJoltQed.Verifier.Whir.OrderedProof

open Codec BinaryJoltQed.Verifier.Stream
open OpeningWireBound (total_append)
open private Codec.failure_append Codec.run_bind from BinaryJoltQed.Verifier.Commitment.Whir.Consumption

variable {α β γ : Type} {c : Cursor} {xs ys : List Message} {a b : ByteArray}

/-- The cursor after the reads in the given part of the layout. -/
def advance (c : Cursor) (ms : List Message) : Cursor :=
  {c with offset := c.offset + totalLength ms}

/-- Advancing by successive blocks agrees with advancing by their concatenation. -/
theorem advance_append (c : Cursor) (xs ys : List Message) :
    advance c (xs ++ ys) = advance (advance c xs) ys := by
  simp [advance, total_append, Nat.add_assoc]

/-- The current position fits the input and a host word. -/
def Safe (c : Cursor) : Prop := c.offset ≤ c.bytes.size ∧ c.offset < usizeBound

/-- Successful reads cover a contiguous segment. For an invalid initial cursor the only
exception is a sequence of disabled nonce reads. -/
structure Done (c : Cursor) (xs : List Message) (a : ByteArray) : Prop where
  size : a.size = totalLength xs
  positive : 0 < totalLength xs → Safe (advance c xs)
  valid : Safe c → Segment c.bytes c.offset (advance c xs).offset a ∧
    firstFailure c.bytes c.offset xs = none

/-- The cursor bounds hold before a nonempty successful read. -/
theorem Done.initial (h : Done c xs a) (pos : 0 < totalLength xs) : Safe c := by
  have endOK := h.positive pos
  simp only [Safe,advance] at endOK ⊢
  constructor <;> omega

/-- Successful reads preserve the cursor bounds. -/
theorem Done.safe (h : Done c xs a) (hc : Safe c) : Safe (advance c xs) := by
  rcases Nat.eq_zero_or_pos (totalLength xs) with eq | pos
  · simpa [advance,eq] using hc
  · exact h.positive pos

/-- No reads consume no bytes. -/
theorem Done.empty (c : Cursor) : Done c [] .empty :=
  ⟨rfl,fun h => by contradiction,fun hc => ⟨Segment.empty hc.1,rfl⟩⟩

/-- Adjacent completed blocks form one completed block. -/
theorem Done.append (h : Done c xs a) (k : Done (advance c xs) ys b) :
    Done c (xs ++ ys) (a ++ b) := by
  refine ⟨by rw [ByteArray.size_append, h.size, k.size, total_append], ?_, ?_⟩
  · rw [total_append, advance_append]
    intro pos
    by_cases hx : 0 < totalLength xs
    · exact k.safe (h.positive hx)
    · exact k.positive (by omega)
  · intro hc
    obtain ⟨left,ok⟩ := h.valid hc
    obtain ⟨right,good⟩ := k.valid (h.safe hc)
    rw [advance_append, Codec.failure_append, ok]
    exact ⟨left.append right,good⟩

/-- A failed block has a completed prefix and a first failing layout entry. -/
def Broken (c : Cursor) (ms : List Message) (bytes : ByteArray) (e : StreamError) : Prop :=
  ∃ xs m ys a b err, ms = xs ++ m :: ys ∧ bytes = a ++ b ∧ Done c xs a ∧
    m.failure c.bytes (advance c xs).offset = some err ∧ e = .wire err

/-- A failure still occurs at the same read when more unread entries follow. -/
theorem Broken.right {e : StreamError} (h : Broken c xs a e) (ys : List Message) (b : ByteArray) :
    Broken c (xs ++ ys) (a ++ b) e := by
  obtain ⟨pre,m,post,left,right,err,rfl,rfl,done,bad,rfl⟩ := h
  exact ⟨pre,m,post ++ ys,left,right ++ b,err, by simp, ByteArray.append_assoc ..,done,bad,rfl⟩

/-- A completed block extends the prefix before a failure. -/
theorem Broken.left {e : StreamError} (h : Broken (advance c xs) ys b e) (k : Done c xs a) :
    Broken c (xs ++ ys) (a ++ b) e := by
  obtain ⟨pre,m,post,left,right,err,rfl,rfl,done,bad,rfl⟩ := h
  refine ⟨xs ++ pre,m,post,a ++ left,right,err,by simp,by simp [ByteArray.append_assoc],
    k.append done,?_,rfl⟩
  rw [advance_append]
  exact bad

/-- A block of stream reads and a proposed typed value agree on success. In the reverse
direction the whole encoding is supplied, so a failed read is impossible. -/
def Block (r : OpeningRead α) (ms : List Message) (f : α → ByteArray)
    (full : Bool) (c : Cursor) (x : α) : Prop :=
  match r c with
  | .ok (y,next) => y = x ∧ next = advance c ms ∧ Done c ms (f x)
  | .error e => full = false ∧ (InRange true c → Broken c ms (f x) e)

variable {full : Bool} {r : OpeningRead α} {q : OpeningRead β}
  {f : α → ByteArray} {g : β → ByteArray} {x : α} {y : β}

/-- Combining reads retains the first failed entry inside either block. -/
theorem Block.product (h : Block r xs f full c x) (k : Block q ys g full (advance c xs) y) :
    Block (do let a ← r; let b ← q; pure (a,b)) (xs ++ ys)
      (fun z => f z.1 ++ g z.2) full c (x,y) := by
  unfold Block at h k ⊢
  rw [Codec.run_bind]
  cases hr : r c with
  | error e =>
    rw [hr] at h
    exact ⟨h.1,fun hc => (h.2 hc).right _ _⟩
  | ok p =>
    obtain ⟨a,next⟩ := p
    rw [hr] at h
    obtain ⟨rfl,rfl,done⟩ := h
    simp only [Codec.run_bind]
    cases hq : q (advance c xs) with
    | error e =>
      rw [hq] at k
      refine ⟨k.1, fun hc => (k.2 ⟨?_,hc.2⟩).left done⟩
      exact (done.safe ⟨hc.1, hc.1.trans_lt (hc.2 rfl)⟩).1
    | ok p =>
      obtain ⟨b,next⟩ := p
      rw [hq] at k
      obtain ⟨rfl,rfl,good⟩ := k
      exact ⟨rfl,(advance_append ..).symm,done.append good⟩

/-- Changing the result record preserves a block when its encoding is unchanged. -/
theorem Block.repack (h : Block r xs f full c x) (build : α → β) (eq : g (build x) = f x) :
    Block (do let a ← r; pure (build a)) xs g full c (build x) := by
  unfold Block at h ⊢
  rw [Codec.run_bind,eq]
  cases hr : r c with
  | error => rw [hr] at h; exact h
  | ok p =>
    obtain ⟨a,next⟩ := p
    rw [hr] at h
    obtain ⟨rfl,rfl,done⟩ := h
    exact ⟨rfl,rfl,done⟩

/-- For arbitrary input the reader determines a shaped completion. On a supplied encoding,
each read returns the supplied value. The relation keeps the per-read facts for the walk. -/
structure Plan (ms : List Message) (P : α → Prop) (f : α → ByteArray)
    (R : Bool → Cursor → α → Prop) : Prop where
  size : ∀ x, P x → (f x).size = totalLength ms
  fill : ∀ c, ∃ x, P x ∧ R false c x
  read : ∀ c x j, InRange true c → P x → Segment c.bytes c.offset j (f x) → R true c x

variable {P : α → Prop} {Q : β → Prop} {R : Bool → Cursor → α → Prop}
  {S : Bool → Cursor → β → Prop}

/-- A pair of plans splits the encoding at the cursor between them. -/
theorem Plan.product (h : Plan xs P f R) (k : Plan ys Q g S) :
    Plan (xs ++ ys) (fun z : α × β => P z.1 ∧ Q z.2) (fun z => f z.1 ++ g z.2)
      (fun full c z => R full c z.1 ∧ S full (advance c xs) z.2) := by
  constructor
  · rintro ⟨x,y⟩ ⟨hx,hy⟩
    exact (ByteArray.size_append ..).trans (by rw [h.size x hx, k.size y hy, total_append])
  · intro c
    obtain ⟨x,hx,rx⟩ := h.fill c
    obtain ⟨y,hy,ry⟩ := k.fill (advance c xs)
    exact ⟨(x,y),⟨hx,hy⟩,rx,ry⟩
  · rintro c ⟨x,y⟩ j hc ⟨hx,hy⟩ seg
    obtain ⟨m,left,right⟩ := Segment.split (a := f x) (c := g y) seg
    have mid : (advance c xs).offset = m := by
      rw [advance, ← h.size x hx]
      exact left.size
    refine ⟨h.read c x m hc hx left, k.read _ y j ⟨?_,hc.2⟩ hy ?_⟩
    · rw [mid]; exact left.fits
    · rw [mid]; exact right

/-- Repacking a plan requires a decomposition of every valid output. -/
theorem Plan.repack (h : Plan xs P f R) (build : α → β)
    (forward : ∀ x, P x → Q (build x) ∧ g (build x) = f x)
    (back : ∀ y, Q y → ∃ x, P x ∧ build x = y)
    (link : ∀ full c x, P x → R full c x → S full c (build x)) :
    Plan xs Q g S := by
  constructor
  · intro y hy
    obtain ⟨x,hx,rfl⟩ := back y hy
    rw [(forward x hx).2,h.size x hx]
  · intro c
    obtain ⟨x,hx,rx⟩ := h.fill c
    exact ⟨_,(forward x hx).1,link _ c x hx rx⟩
  · intro c y j hc hy seg
    obtain ⟨x,hx,rfl⟩ := back y hy
    rw [(forward x hx).2] at seg
    exact link _ c x hx (h.read _ _ _ hc hx seg)

end BinaryJoltQed.Verifier.Whir.OrderedProof
