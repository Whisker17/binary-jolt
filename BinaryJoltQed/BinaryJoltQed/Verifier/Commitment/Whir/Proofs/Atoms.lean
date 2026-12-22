import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Blocks

/-!
# Reading a single layout entry

The size and alignment of a valid encoding determine the span check. A protected entry
also has a final word whose value is the nonce. The segment lemmas recover the typed
value from a successful read of that encoding.
-/

namespace BinaryJoltQed.Verifier.Whir.OrderedProof

open Transcript Codec BinaryJoltQed.Verifier.Stream Ordered
open private Codec.read_round Codec.word_read from BinaryJoltQed.Verifier.Commitment.Whir.Consumption

variable {α : Type} {m : Message} {r : OpeningRead α} {P : α → Prop} {f : α → ByteArray}

/-- A single well-formed message has a fixed size and a valid nonce whenever one is present. -/
structure Encoded (m : Message) (a : ByteArray) : Prop where
  size : a.size = m.length
  aligned : m.length % 8 = 0
  word : m.nonce → ∃ b n, a = b ++ le64 (UInt32.toUInt64 n) ∧ NonceOk m.bits (some n)

/-- The last eight bytes of a segment encode the nonce after any preceding data. -/
theorem last_word {b a : ByteArray} {i j : Nat} {n : UInt32}
    (h : Segment b i j (a ++ le64 n.toUInt64)) : readLE b (j-8) 8 = n.toNat := by
  obtain ⟨k,_,right⟩ := h.split
  obtain ⟨endAt,_,value⟩ := word_segment.mp right
  rw [endAt, Nat.add_sub_cancel]
  exact value

private theorem Encoded.valid {a b : ByteArray} {i j : Nat} (h : Encoded m a)
    (seg : Segment b i j a) (hj : j < usizeBound) : m.failure b i = none := by
  have endAt : i + m.length = j := by rw [← h.size]; exact seg.size
  simp only [Message.failure, spanFailure, h.aligned, endAt, ne_eq, not_true_eq_false,
    Nat.not_le.mpr hj, Nat.not_lt.mpr seg.fits, or_self, ite_false]
  split
  · rename_i hn
    obtain ⟨pre,n,eq,ok⟩ := h.word hn
    rw [eq] at seg
    have bound : n.toNat < nonceBound m.bits := (show 0 < m.bits ∧ _ from ok).2
    simp [nonceFailure,last_word seg, Nat.not_le.mpr bound, Nat.not_le.mpr n.toNat_lt]
  · rfl

/-- The positive-length reads must fit the host offset even without an input size bound. -/
def Fits (r : OpeningRead α) (len : Nat) : Prop :=
  ∀ c x d, r c = .ok (x,d) → 0 < len → c.offset + len < usizeBound

/-- A decoder is injective on its valid encodings. -/
def Unique (P : α → Prop) (f : α → ByteArray) : Prop :=
  ∀ x y, P x → P y → f x = f y → x = y

private theorem done_one (spec : Reads true r [m] P f) (enc : ∀ x, P x → Encoded m (f x))
    (fits : Fits r m.length) {c x d} (run : r c = .ok (x,d)) :
    P x ∧ d = advance c [m] ∧ Done c [m] (f x) := by
  specialize spec c
  rw [run] at spec
  obtain ⟨bytes,off,hx,eq,_⟩ := spec
  have h := enc x hx
  have len : totalLength [m] = m.length := by simp [totalLength]
  have next : d = advance c [m] := by
    cases d
    dsimp only at bytes off
    unfold advance
    rw [bytes,off]
  have safe : 0 < m.length → Safe (advance c [m]) := by
    intro pos
    have size := congrArg ByteArray.size eq
    rw [h.size,ByteArray.size_extract,off,len] at size
    simp only [advance,Safe,len]
    exact ⟨by omega, fits c x d run pos⟩
  refine ⟨hx,next,h.size.trans len.symm,by rw [len]; exact safe,fun hc => ?_⟩
  have endOK : Safe (advance c [m]) := by
    rcases Nat.eq_zero_or_pos m.length with hz|hp
    · simpa [advance,len,hz] using hc
    · exact safe hp
  have seg : Segment c.bytes c.offset (advance c [m]).offset (f x) :=
    ⟨Nat.le_add_right ..,endOK.1,by rw [← next]; exact eq⟩
  exact ⟨seg, by rw [firstFailure,h.valid seg endOK.2]; rfl⟩

/-- A successful read returns the value of one layout entry. A failed read contributes no
completed entry, even when Rust advances the cursor before rejecting a malformed nonce.
`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::nonce`,
`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::read_round` -/
theorem atom (spec : Reads true r [m] P f) (enc : ∀ x, P x → Encoded m (f x))
    (fits : Fits r m.length) (unique : Unique P f) (defaultValue : ∃ x, P x) :
    Plan [m] P f (Block r [m] f) := by
  constructor
  · intro x hx
    simpa [totalLength] using (enc x hx).size
  · intro c
    cases h : r c with
    | error e =>
      obtain ⟨x,hx⟩ := defaultValue
      refine ⟨x,hx,?_⟩
      rw [Block,h]
      refine ⟨rfl,fun hc => ?_⟩
      obtain ⟨err,rfl,bad⟩ := (spec.error hc).mp h
      refine ⟨[],m,[],.empty,f x,err,rfl,by simp,Done.empty c,?_,rfl⟩
      rw [firstFailure] at bad
      cases eq : m.failure c.bytes c.offset <;> rw [eq] at bad
      · contradiction
      · exact eq.trans bad
    | ok pair =>
      obtain ⟨x,d⟩ := pair
      obtain ⟨hx,next,done⟩ := done_one spec enc fits h
      exact ⟨x,hx,by rw [Block,h]; exact ⟨rfl,next,done⟩⟩
  · intro c x j hc hx seg
    have valid := (enc x hx).valid seg (seg.fits.trans_lt (hc.2 rfl))
    rw [Block]
    cases h : r c with
    | error e =>
      obtain ⟨_,_,bad⟩ := (spec.error hc).mp h
      rw [firstFailure,valid] at bad
      contradiction
    | ok pair =>
      obtain ⟨y,d⟩ := pair
      obtain ⟨hy,next,done⟩ := done_one spec enc fits h
      have endAt : j = (advance c [m]).offset := by
        rw [← seg.size, (enc x hx).size]
        simp [advance,totalLength]
      have eq := (done.valid ⟨hc.1,hc.1.trans_lt (hc.2 rfl)⟩).1.bytes
      have same := unique y x hy hx (eq.trans (by rw [seg.bytes,endAt]))
      subst y
      exact ⟨rfl,next,done⟩

/-- A valid nonce is absent at difficulty zero and otherwise occupies a single word. -/
theorem nonce_encoding {d : Nat} {x : Option UInt32} (h : NonceOk d x) :
    (Wire.nonceBytes d x).size = (if d = 0 then 0 else 8) ∧
      (d ≠ 0 → ∃ n, x = some n ∧ Wire.nonceBytes d x = le64 n.toUInt64) := by
  cases x with
  | none => change d = 0 at h; simp [Wire.nonceBytes,h]
  | some n =>
    obtain ⟨pos,small⟩ := (show 0 < d ∧ n.toNat < nonceBound d from h)
    rw [Wire.nonceBytes,ite_eq_left ⟨Nat.ne_of_gt pos,small⟩,ite_eq_right (Nat.ne_of_gt pos)]
    exact ⟨(Array.size_map ..).trans Array.size_range,fun _ => ⟨n,rfl,rfl⟩⟩

private theorem nonce_unique (d : Nat) : Unique (NonceOk d) (Wire.nonceBytes d) := by
  intro x y hx hy eq
  by_cases hd : d = 0
  · subst d
    cases x <;> cases y <;> simp_all [NonceOk]
  obtain ⟨a,rfl,ha⟩ := (nonce_encoding hx).2 hd
  obtain ⟨b,rfl,hb⟩ := (nonce_encoding hy).2 hd
  rw [ha,hb] at eq
  have seg := Segment.whole (le64 a.toUInt64)
  have first := (word_segment.mp seg).2.2
  rw [eq] at seg
  rw [eq] at first
  have same : a.toNat = b.toNat := first.symm.trans (word_segment.mp seg).2.2
  exact congrArg some (UInt32.toNat_inj.mp same)

private theorem nonce_default (d : Nat) : ∃ n, NonceOk d n := by
  by_cases h : d = 0
  · exact ⟨none,h⟩
  · exact ⟨some 0, Nat.pos_of_ne_zero h, by change 0 < 2^(d+7); positivity⟩

/-- An oversized span cannot return a value. -/
theorem large_span (c : Cursor) (n : Nat) (b : Bool) (h : usizeBound ≤ c.offset+n) :
    spanFailure c.bytes c.offset n b = some ⟨c.offset,.length⟩ := by
  simp [spanFailure,h]

/-- A standalone nonce read has the bridge, batch or position site as its only entry. -/
theorem nonce_plan (k : MessageKind) (i d : Nat)
    (hk : k = .bridge ∨ k = .batch ∨ k = .positions) :
    let ms := [Message.mk k i 0 0 0 d]
    Plan ms (NonceOk d) (Wire.nonceBytes d) (Block (wire (Stream.nonce d)) ms (Wire.nonceBytes d)) := by
  have hn : k.hasNonce = true := by rcases hk with rfl|rfl|rfl <;> rfl
  have len : (Message.mk k i 0 0 0 d).length = if d = 0 then 0 else 8 := by
    simp [Message.length,Message.nonce,hn,ite_not]
  apply atom (read_nonce k i d hk) _ _ (nonce_unique d) (nonce_default d)
  · intro x hx
    refine ⟨(nonce_encoding hx).1.trans len.symm,by rw [len]; split <;> decide,?_⟩
    intro active
    have ne : d ≠ 0 := by simpa [Message.nonce,hn] using active
    obtain ⟨n,rfl,eq⟩ := (nonce_encoding hx).2 ne
    exact ⟨.empty,n,by rw [ByteArray.empty_append,eq],hx⟩
  · rw [len]
    intro c x next run pos
    by_cases hd : d = 0
    · simp [hd] at pos
    · rw [ite_eq_right hd]
      by_contra! large
      simp [wire,Stream.nonce,hd,Codec.word_read,large_span c 8 false large,Except.mapError,
        Bind.bind,Except.bind] at run


private theorem same_segment {a b : ByteArray} (h : a = b) : Segment a 0 a.size b := by
  rw [← h]; exact Segment.whole a

private theorem fields_size (vs : Array F128) : (Wire.fieldBytes vs).size = 16 * vs.size := by
  simpa [Wire.fieldBytes] using (fields_segment (xs := vs) |>.mp (Segment.whole _)).1

private theorem round_size {x : Round} {a : Bool} (form : x.isAffine = a) :
    (Wire.fieldBytes x.fields).size = 16 * (if a then 4 else 2) := by
  rw [fields_size,← form]
  cases x <;> rfl

/-- A fold or closing round reads its coefficients and its nonce as one block. -/
theorem round_plan (k : MessageKind) (i : Nat) (a : Bool) (d : Nat × Nat)
    (hk : k = .fold ∨ k = .closing) :
    let ms := [Message.mk k i d.2 (if a then 4 else 2) 16 d.1]
    Plan ms (PairOk a d) (pairBytes d) (Block (Ordered.round a d.1) ms (pairBytes d)) := by
  let n := if a then 4 else 2
  let m := Message.mk k i d.2 n 16 d.1
  have nonce : m.nonce = (d.1 != 0) := by rcases hk with rfl|rfl <;> rfl
  have len : m.length = roundLength n d.1 := by
    rw [Message.length,nonce]
    simp [m,roundLength,Nat.mul_comm,ite_not]
  apply atom (Codec.read_round k i a d hk)
  · rintro ⟨v,x⟩ ⟨form,hx⟩
    refine ⟨?_,?_,?_⟩
    · change (Wire.fieldBytes v.fields ++ Wire.nonceBytes d.1 x).size = m.length
      rw [ByteArray.size_append,round_size form,(nonce_encoding hx).1,len]
      rfl
    · rw [len,roundLength]
      split <;> omega
    · intro active
      have ne : d.1 ≠ 0 := by simpa [nonce] using (show m.nonce from active)
      obtain ⟨u,rfl,eq⟩ := (nonce_encoding hx).2 ne
      exact ⟨Wire.fieldBytes v.fields,u,by simp only [pairBytes,eq],hx⟩
  · rw [len]
    intro c x next run _
    by_contra! large
    unfold Ordered.round at run
    simp only [n] at large
    simp [Ordered.wire,Stream.round,Stream.span,large_span _ _ _ large,Except.mapError,
      Bind.bind,Except.bind,StateT.bind] at run
  · rintro ⟨v,x⟩ ⟨u,y⟩ ⟨hv,hx⟩ ⟨hu,hy⟩ eq
    obtain ⟨j,l,r⟩ := Segment.split (a := Wire.fieldBytes v.fields)
      (c := Wire.nonceBytes d.1 x) (Segment.whole (pairBytes d (v,x)))
    obtain ⟨j',l',r'⟩ := Segment.split (a := Wire.fieldBytes u.fields)
      (c := Wire.nonceBytes d.1 y) (same_segment eq)
    obtain ⟨ej,_,ev⟩ := (round_segment hv).mp l
    obtain ⟨ej',_,eu⟩ := (round_segment hu).mp l'
    have evu := ev.symm.trans eu
    have same : j' = j := ej'.trans ej.symm
    rw [same] at r'
    exact Prod.ext evu (nonce_unique d.1 _ _ hx hy (r.bytes.trans r'.bytes.symm))
  · obtain ⟨x,hx⟩ := nonce_default d.1
    cases a
    · exact ⟨(.scalar 0 0,x),rfl,hx⟩
    · exact ⟨(.affine 0 0 0 0,x),rfl,hx⟩

/-- The field vector reader handles overflow, samples and final values. -/
theorem fields_plan (kind : MessageKind) (i n : Nat) :
    let ms := [Message.mk kind i 0 n 16 0]
    Plan ms (fun vs : Array F128 => vs.size = n) Wire.fieldBytes
      (Block (wire (Stream.fields n)) ms Wire.fieldBytes) := by
  have len : (Message.mk kind i 0 n 16 0).length = 16*n := by
    simp [Message.length,Message.nonce,Nat.mul_comm]
  apply atom (read_fields kind i n)
  · intro vs hv
    exact ⟨by rw [fields_size,hv,len],by rw [len]; omega,by simp [Message.nonce]⟩
  · rw [len]
    intro c x next run _
    by_contra! large
    simp [wire,Stream.fields,Stream.span,large_span _ _ _ large,Bind.bind,Except.bind,
      Except.mapError] at run
  · intro x y hx hy eq
    have first := (fields_segment (xs := x) |>.mp (Segment.whole _)).2.2
    have second := (fields_segment (xs := y) |>.mp (same_segment eq)).2.2
    rw [hx] at first
    rw [hy] at second
    exact first.symm.trans second
  · exact ⟨Array.replicate n 0,by simp⟩

/-- A root is exactly one digest. -/
theorem root_plan (i : Nat) :
    let ms := [Message.mk .root i 0 1 32 0]
    let enc := fun d => (Msg.digest d).encode
    Plan ms (fun _ : Digest => True) enc (Block (wire Stream.digest) ms enc) := by
  apply atom (read_root i)
  · intro x _
    exact ⟨x.size_toArray, by change 32 % 8 = 0; rfl, fun h => by contradiction⟩
  · intro c x next run _
    change c.offset + 32 < usizeBound
    by_contra! large
    simp [wire,Stream.digest,Stream.span,large_span _ _ _ large,Bind.bind,Except.bind,
      Except.mapError] at run
  · intro x y _ _ eq
    exact (root_segment (x := x) |>.mp (Segment.whole _)).2.2.symm.trans
      (root_segment (x := y) |>.mp (same_segment eq)).2.2
  · exact ⟨Vector.replicate 32 0,trivial⟩

/-- Each sampled position has one row of the scheduled width. -/
theorem rows_plan (l : Level) (i n : Nat) :
    let ms := [Message.mk .rows i 0 n l.leafBytes 0]
    Plan ms (fun _ => True) Subtype.val (Block (wire (Stream.rows n l.leafBytes)) ms Subtype.val) := by
  have len : (Message.mk .rows i 0 n l.leafBytes 0).length = n*l.leafBytes := rfl
  apply atom (read_rows l i n)
  · intro x _
    exact ⟨x.property,by rw [len,Level.leafBytes,Nat.mul_left_comm]; omega,
      fun h => by contradiction⟩
  · rw [len]
    intro c x next run _
    by_contra! large
    simp [wire,Stream.rows,Stream.span,large_span _ _ _ large,Bind.bind,Except.bind,
      Except.mapError] at run
  · exact fun _ _ _ _ eq => Subtype.ext eq
  · exact ⟨⟨⟨Array.replicate (n*l.leafBytes) 0⟩,Array.size_replicate ..⟩,trivial⟩

set_option maxHeartbeats 800000 in
/-- The hint check fixes the number of 32-byte sibling hashes. -/
theorem siblings_plan (i n : Nat) :
    let ms := [Message.mk .siblings i 0 n 32 0]
    let enc := fun ds : Array Digest => ds.foldl (fun a d => a ++ (Msg.digest d).encode) .empty
    Plan ms (fun ds => ds.size = n) enc (Block (wire (Stream.siblings n)) ms enc) := by
  have len : (Message.mk .siblings i 0 n 32 0).length = 32*n := Nat.mul_comm n 32
  apply atom (read_siblings i n)
  · intro ds h
    refine ⟨?_,by rw [len]; omega,fun h => by contradiction⟩
    rw [len,← h]
    simpa using (roots_segment (xs := ds) |>.mp (Segment.whole _)).1
  · rw [len]
    intro c x next run _
    by_contra! large
    simp [wire,Stream.siblings,Stream.span,large_span _ _ _ large,Bind.bind,Except.bind,
      Except.mapError] at run
  · intro x y hx hy eq
    let b := x.foldl (fun a d => a ++ (Msg.digest d).encode) ByteArray.empty
    have first : rootsAt b 0 x.size = x := (roots_segment (xs := x) |>.mp (Segment.whole _)).2.2
    have second : rootsAt b 0 y.size = y := (roots_segment (xs := y) |>.mp (same_segment eq)).2.2
    rw [hx] at first
    rw [hy] at second
    exact first.symm.trans second
  · exact ⟨Array.replicate n (Vector.replicate 32 0),by simp⟩

end BinaryJoltQed.Verifier.Whir.OrderedProof
