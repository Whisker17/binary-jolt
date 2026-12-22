import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Atoms

/-!
# Plans for the ordered opening reader

A plan groups the primitive reads in the same way as the walk. Rounds remain separate
because a challenge follows each read. The reads of a level message form one block,
as do the two reads of its Merkle hints.
-/

namespace BinaryJoltQed.Verifier.Whir.OrderedProof

open Transcript Codec Ordered
open BinaryJoltQed.Verifier.Stream (Cursor)

variable {α β γ : Type}

/-- The cursor for a list entry follows all preceding entries. -/
inductive Chain (ms : α → List Message) (R : α → Bool → Cursor → β → Prop) (full : Bool) :
    List α → Cursor → List β → Prop
  | nil {c} : Chain ms R full [] c []
  | cons {x y xs ys c} (head : R x full c y)
      (tail : Chain ms R full xs (advance c (ms x)) ys) :
      Chain ms R full (x::xs) c (y::ys)

/-- A list of plans reconstructs aligned lists in both directions. -/
theorem list_plan (xs : List α) (ms : α → List Message) (P : α → β → Prop)
    (f : α → β → ByteArray) (R : α → Bool → Cursor → β → Prop)
    (h : ∀ x ∈ xs, Plan (ms x) (P x) (f x) (R x)) :
    Plan (xs.flatMap ms) (Aligned P xs) (series f xs) (fun full => Chain ms R full xs) := by
  induction xs with
  | nil =>
    refine ⟨?_,fun _ => ⟨[],⟨rfl,by simp⟩,.nil⟩,?_⟩
    · intro ys _
      rfl
    · intro c ys j _ hs _
      have eq : ys = [] := List.eq_nil_of_length_eq_zero hs.length
      subst ys
      exact .nil
  | cons x xs ih =>
    have plan := (h x List.mem_cons_self).product (ih (fun z hz => h z (List.mem_cons_of_mem _ hz)))
    rw [List.flatMap_cons]
    refine plan.repack (fun z => z.1 :: z.2) (fun _ hx => ⟨aligned_cons.mpr hx,series_cons ..⟩)
      ?_ (fun _ _ _ _ hr => .cons hr.1 hr.2)
    intro zs hy
    cases zs with
    | nil => have := hy.length; simp at this
    | cons y ys => exact ⟨(y,ys),aligned_cons.mp hy,rfl⟩

private theorem join_blocks {xs ys : List Message} {P : α → Prop} {Q : β → Prop}
    {f : α → ByteArray} {g : β → ByteArray} {r : OpeningRead α} {q : OpeningRead β}
    (h : Plan xs P f (Block r xs f)) (k : Plan ys Q g (Block q ys g)) :
    Plan (xs ++ ys) (fun z : α × β => P z.1 ∧ Q z.2) (fun z => f z.1 ++ g z.2)
      (Block (do let x ← r; let y ← q; pure (x,y)) (xs ++ ys) (fun z => f z.1 ++ g z.2)) := by
  exact (h.product k).repack id (fun _ hp => ⟨hp,rfl⟩) (fun x hx => ⟨x,hx,rfl⟩)
    (fun _ _ _ _ hr => hr.1.product hr.2)

private theorem record {xs : List Message} {P : α → Prop} {Q : β → Prop}
    {f : α → ByteArray} {g : β → ByteArray} {r : OpeningRead α}
    (h : Plan xs P f (Block r xs f)) (build : α → β)
    (forward : ∀ x, P x → Q (build x) ∧ g (build x) = f x)
    (back : ∀ y, Q y → ∃ x, P x ∧ build x = y) :
    Plan xs Q g (Block (do let x ← r; pure (build x)) xs g) :=
  h.repack build forward back (fun _ _ x hx hr => hr.repack build (forward x hx).2)

/-- The single layout entry for a round and its nonce. -/
def roundMsg (k : MessageKind) (i : Nat) (a : Bool) (d : Nat × Nat) : Message :=
  ⟨k,i,d.2,if a then 4 else 2,16,d.1⟩

/-- A round reader for each difficulty, in the order of the coefficient and nonce arrays. -/
def RoundBlocks (k : MessageKind) (i : Nat) (a : Bool) (bs : Array Nat)
    (full : Bool) (c : Cursor) (p : Array Round × Array (Option UInt32)) : Prop :=
  ∃ ps, unzipRounds ps = p ∧ Chain (fun z => [roundMsg k i a z])
    (fun z => Block (Ordered.round a z.1) [roundMsg k i a z] (pairBytes z))
    full bs.toList.zipIdx c ps

/-- The round writer agrees with the interleaved reads of the walk. -/
theorem rounds_plan (k : MessageKind) (i : Nat) (a : Bool) (bs : Array Nat)
    (hk : k = .fold ∨ k = .closing) :
    Plan (bs.toList.zipIdx.map (roundMsg k i a)) (RoundsOk a bs)
      (fun p => Wire.roundBytes p.1 bs p.2) (RoundBlocks k i a bs) := by
  have h := list_plan bs.toList.zipIdx (fun z => [roundMsg k i a z]) (PairOk a) pairBytes
    (fun z => Block (Ordered.round a z.1) [roundMsg k i a z] (pairBytes z))
    (fun z _ => round_plan k i a z hk)
  have eq (zs : List (Nat × Nat)) :
      (zs.flatMap fun z => [roundMsg k i a z]) = zs.map (roundMsg k i a) := by
    induction zs <;> simp_all only [List.flatMap_nil, List.map_nil, List.flatMap_cons,
      List.map_cons, List.cons_append, List.nil_append]
  rw [eq] at h
  exact h.repack unzipRounds (fun ps hp => ⟨rounds_ok hp, round_encoding bs ps⟩)
    (fun _ hp => hp.pairs) (fun _ _ ps _ hr => ⟨ps,rfl,hr⟩)

/-- The layout entries read before absorbing a level message. -/
def contents (s : Schedule) (i : Nat) (l : Level) : List Message :=
  if i+1 = s.levels.size then
    [⟨.finalValues,i,0,2^s.res,16,0⟩,⟨.overflow,i,0,l.overflowLen,16,0⟩]
  else
    [⟨.root,i,0,1,32,0⟩,⟨.overflow,i,0,l.overflowLen,16,0⟩,
      ⟨.samples,i,0,s.samplesBefore (i+1),16,0⟩]

/-- A level message agrees with the cursor even when the second or third span fails. -/
theorem message_plan (s : Schedule) (i : Nat) (l : Level) (hi : i < s.levels.size) :
    Plan (contents s i l) (MessageOk s i l) Wire.messageEncoding
      (Block (Ordered.message s i l) (contents s i l) Wire.messageEncoding) := by
  have ov := fields_plan .overflow i l.overflowLen
  by_cases last : i+1 = s.levels.size
  · have plan := record (join_blocks (fields_plan .finalValues i (2^s.res)) ov)
      (Q := MessageOk s i l) (g := Wire.messageEncoding) (fun z => .final z.1 z.2)
      (fun _ h => ⟨⟨h.2,last,h.1⟩,rfl⟩) (by
        intro m h
        cases m with
        | next => have lt := h.2; simp [last] at lt
        | final vs o => exact ⟨(vs,o),⟨h.2.2,h.1⟩,rfl⟩)
    simp only [Ordered.message,contents,last,ite_true,bind_assoc,pure_bind] at plan ⊢
    exact plan
  · have plan := record (join_blocks (join_blocks (root_plan i) ov)
        (fields_plan .samples i (s.samplesBefore (i+1))))
      (Q := MessageOk s i l) (g := Wire.messageEncoding) (fun z => .next z.1.1 z.1.2 z.2)
      (fun _ h => ⟨⟨h.1.2,by omega,h.2⟩,rfl⟩) (by
        intro m h
        cases m with
        | next root o vs => exact ⟨((root,o),vs),⟨⟨trivial,h.1⟩,h.2.2⟩,rfl⟩
        | final => exact (last h.2.1).elim)
    simp only [Ordered.message,contents,last,ite_false,bind_assoc,pure_bind] at plan ⊢
    exact plan

/-- The two spans after the position draws. -/
def hintMessages (i : Nat) (l : Level) (ps : Array Nat) : List Message :=
  [⟨.rows,i,0,ps.size,l.leafBytes,0⟩,⟨.siblings,i,0,(hintSiblings l ps).getD 0,32,0⟩]

/-- Stream hints omit the two counts. -/
def hintBytes (h : Leaves × Array Digest) : ByteArray :=
  h.1.bytes ++ h.2.foldl (fun out d => out ++ (Msg.digest d).encode) .empty

/-- The rows and siblings have the dimensions determined by the opened positions. -/
def HintShape (l : Level) (ps : Array Nat) (h : Leaves × Array Digest) : Prop :=
  h.1.width = l.leafBytes ∧ h.1.count = ps.size ∧ hintSiblings l ps = some h.2.size

/-- A hint read agrees with the row and sibling spans. -/
theorem hints_plan (i : Nat) (l : Level) (ps : Array Nat) (hh : (hintSiblings l ps).isSome) :
    Plan (hintMessages i l ps) (HintShape l ps) hintBytes
      (Block (readHints i l ps) (hintMessages i l ps) hintBytes) := by
  obtain ⟨n,hn⟩ := Option.isSome_iff_exists.mp hh
  have plan := record (join_blocks (rows_plan l i ps.size) (siblings_plan i n))
    (Q := HintShape l ps) (g := hintBytes)
    (fun z => (⟨l.leafBytes,ps.size,z.1.val,z.1.property⟩,z.2))
    (fun _ h => ⟨⟨rfl,rfl,hn.trans (congrArg some h.2.symm)⟩,rfl⟩) (by
      rintro ⟨⟨width,count,bytes,hsize⟩,ds⟩ ⟨hw,hc,hd⟩
      change width = l.leafBytes at hw
      change count = ps.size at hc
      subst width count
      exact ⟨(⟨bytes,hsize⟩,ds),⟨trivial,Option.some.inj (hd.symm.trans hn)⟩,rfl⟩)
  simp only [readHints,hintMessages,hn,Option.getD_some,bind_assoc,pure_bind] at plan ⊢
  exact plan

end BinaryJoltQed.Verifier.Whir.OrderedProof
