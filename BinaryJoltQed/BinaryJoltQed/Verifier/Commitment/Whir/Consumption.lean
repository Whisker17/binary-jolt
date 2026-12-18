import BinaryJoltQed.Verifier.Commitment.Whir.Passes

/-!
# Consumption of WHIR message sequences

Successful reads preserve the input and reconstruct the selected interval. On inputs within
the native cursor bounds, the same traversal also predicts the first error. Only readers
with disabled nonce sites need the additional bound on the input length.
-/

namespace BinaryJoltQed.Verifier.Whir.Codec

open Transcript Ordered
open BinaryJoltQed.Verifier.Stream (Cursor spanFailure nonceFailure usizeBound)
open OpeningWireBound (total_append)

variable {α β : Type} {short : Bool} {xs ys : List Message} {r : OpeningRead α}
  {q : OpeningRead β} {P : α → Prop} {Q : β → Prop} {f : α → ByteArray} {g : β → ByteArray}

/-- The input bounds used for failure prediction. -/
def InRange (short : Bool) (c : Cursor) : Prop :=
  c.offset ≤ c.bytes.size ∧ (short = true → c.bytes.size < usizeBound)

/-- A reader follows the specified layout and returns values with the specified encoding. -/
def Reads (short : Bool) (r : OpeningRead α) (ms : List Message) (P : α → Prop)
    (enc : α → ByteArray) : Prop :=
  ∀ c, match r c with
  | .error e => InRange short c → ∃ err, e = .wire err ∧
      firstFailure c.bytes c.offset ms = some err
  | .ok (x,d) => d.bytes = c.bytes ∧ d.offset = c.offset + totalLength ms ∧ P x ∧
      enc x = c.bytes.extract c.offset d.offset ∧
      (InRange short c → InRange short d ∧ firstFailure c.bytes c.offset ms = none)

/-- The first failure in a concatenation is found before or after its unique split point. -/
private theorem failure_append (b : ByteArray) (i : Nat) (xs ys : List Message) :
    firstFailure b i (xs ++ ys) = (firstFailure b i xs).orElse
      (fun _ => firstFailure b (i + totalLength xs) ys) := by
  induction xs generalizing i with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.cons_append, firstFailure]
    cases x.failure b i with
    | some => rfl
    | none =>
      simp only [ih, totalLength, List.map_cons, List.sum_cons, Nat.add_assoc]

/-- Evaluate a bind by inspecting just its first read. -/
private theorem run_bind (r : OpeningRead α) (k : α → OpeningRead β) (c : Cursor) :
    (r >>= k) c = match r c with
      | .ok (x,d) => k x d
      | .error e => .error e := by
  change (r c >>= fun z => k z.1 z.2) = _
  cases r c <;> rfl

/-- Consecutive readers concatenate their layouts and their successful encodings. -/
theorem Reads.product (h : Reads short r xs P f) (k : Reads short q ys Q g) :
    Reads short (do let x ← r; let y ← q; pure (x,y)) (xs ++ ys)
      (fun p => P p.1 ∧ Q p.2) (fun p => f p.1 ++ g p.2) := by
  intro c
  specialize h c
  rw [run_bind]
  cases hr : r c with
  | error e =>
    rw [hr] at h
    intro hc
    obtain ⟨err, he, hf⟩ := h hc
    exact ⟨err,he,by rw [failure_append,hf]; rfl⟩
  | ok p =>
    obtain ⟨x,d⟩ := p
    rw [hr] at h
    obtain ⟨db,doff,px,bx,safe⟩ := h
    have shift : ∀ hc : InRange short c, firstFailure c.bytes c.offset (xs ++ ys) =
        firstFailure d.bytes d.offset ys := by
      intro hc
      rw [failure_append,(safe hc).2,db,doff]
      rfl
    specialize k d
    simp only [run_bind]
    cases hq : q d with
    | error e =>
      rw [hq] at k
      intro hc
      obtain ⟨err,he,hf⟩ := k (safe hc).1
      exact ⟨err,he,(shift hc).trans hf⟩
    | ok p =>
      obtain ⟨y,z⟩ := p
      rw [hq] at k
      obtain ⟨zb,zoff,py,byts,tail⟩ := k
      refine ⟨zb.trans db,by rw [total_append,zoff,doff,Nat.add_assoc],⟨px,py⟩,?_,?_⟩
      · rw [bx,byts,db,← ByteArray.extract_eq_extract_append_extract d.offset
          (by omega) (by omega)]
      · intro hc
        obtain ⟨hz,hf⟩ := tail (safe hc).1
        exact ⟨hz,(shift hc).trans hf⟩

/-- Changing the returned representation preserves the layout. -/
theorem Reads.repack (h : Reads short r xs P f) (build : α → β)
    (forward : ∀ x, P x → Q (build x) ∧ g (build x) = f x) :
    Reads short (r >>= fun x => pure (build x)) xs Q g := by
  intro c
  specialize h c
  rw [run_bind]
  cases hr : r c with
  | error e => rw [hr] at h; exact h
  | ok p =>
    obtain ⟨x,d⟩ := p
    rw [hr] at h
    obtain ⟨db,doff,px,bx,safe⟩ := h
    exact ⟨db,doff,(forward x px).1,(forward x px).2.trans bx,safe⟩

/-- A constant result with no reads consumes the empty interval. -/
private theorem no_reads {x : α} (hp : P x) (hf : f x = .empty) :
    Reads short (pure x) [] P f := by
  intro c
  exact ⟨rfl,rfl,hp,hf.trans ByteArray.extract_same.symm,fun hc => ⟨hc,rfl⟩⟩

/-- The layout of a traversal is the concatenation of the individual layouts. -/
theorem reads_list (xs : List α) (read : α → OpeningRead β) (ms : α → List Message)
    (ok : α → β → Prop) (enc : α → β → ByteArray)
    (step : ∀ x ∈ xs, Reads short (read x) (ms x) (ok x) (enc x)) :
    Reads short (xs.mapM read) (xs.flatMap ms) (Aligned ok xs) (series enc xs) := by
  induction xs with
  | nil =>
    rw [List.mapM_nil, List.flatMap_nil]
    exact no_reads ⟨rfl, by simp⟩ rfl
  | cons x xs ih =>
    have parts := (step x List.mem_cons_self).product (ih fun z hz => step z (by simp [hz]))
    have h := parts.repack (Q := Aligned ok (x::xs)) (g := series enc (x::xs))
      (fun p => p.1 :: p.2) (fun p hp => ⟨aligned_cons.mpr hp, series_cons ..⟩)
    simpa only [List.mapM_cons,List.flatMap_cons,bind_assoc,pure_bind] using h

/-- Failure prediction is equivalent to the reader's typed error. -/
theorem Reads.error (h : Reads short r xs P f) {c : Cursor} (hc : InRange short c)
    {e : StreamError} :
    r c = .error e ↔ ∃ err, e = .wire err ∧ firstFailure c.bytes c.offset xs = some err := by
  specialize h c
  cases hr : r c with
  | error err =>
    rw [hr] at h
    obtain ⟨w,rfl,hf⟩ := h hc
    simp [hf, eq_comm]
  | ok p =>
    cases p
    rw [hr] at h
    obtain ⟨_,_,_,_,safe⟩ := h
    simp [(safe hc).2]

/-- An absent span failure means the full interval fits. -/
private theorem span_fits {c : Cursor} {n : Nat} {endNonce : Bool}
    (h : spanFailure c.bytes c.offset n endNonce = none) : c.offset + n ≤ c.bytes.size := by
  unfold Stream.spanFailure at h
  split at h
  · contradiction
  · split at h <;> first | contradiction | omega

/-- One fixed span, with its typed decoder and no trailing nonce. -/
private theorem plain {m : Message} {read : Stream.Read α} (value : Cursor → α)
    (hn : m.nonce = false)
    (run : ∀ c, read c = match spanFailure c.bytes c.offset m.length false with
      | some e => .error e
      | none => .ok (value c, {c with offset := c.offset + m.length}))
    (spec : ∀ c, c.offset + m.length ≤ c.bytes.size → P (value c) ∧
      Segment c.bytes c.offset (c.offset+m.length) (f (value c))) :
    Reads short (wire read) [m] P f := by
  intro c
  simp only [wire, run, firstFailure, Message.failure, hn, Bool.and_false, Bool.false_eq_true,
    ite_false, totalLength, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero]
  cases h : spanFailure c.bytes c.offset m.length false with
  | some e => exact fun _ => ⟨e,rfl,rfl⟩
  | none =>
    have fit := span_fits (c := c) h
    have good := spec c fit
    exact ⟨rfl,rfl,good.1,good.2.bytes,fun hc => ⟨⟨fit,hc.2⟩,rfl⟩⟩

/-- The span check already rejects any oversized item count. -/
private theorem too_long (c : Cursor) {n : Nat} (h : usizeBound ≤ n) :
    spanFailure c.bytes c.offset n false = some ⟨c.offset,.length⟩ := by
  simp [Stream.spanFailure,show usizeBound ≤ c.offset+n by omega]

/-- Field reads use one span, including when the count is zero. -/
theorem read_fields (kind : MessageKind) (i n : Nat) :
    Reads short (wire (Stream.fields n)) [⟨kind,i,0,n,16,0⟩]
      (fun xs => xs.size = n) Wire.fieldBytes := by
  have hn : (Message.mk kind i 0 n 16 0).nonce = false := by simp [Message.nonce]
  have len : (Message.mk kind i 0 n 16 0).length = 16*n := by
    simp [Message.length,hn,Nat.mul_comm]
  apply plain (fun c => Stream.fieldsAt c.bytes c.offset n) hn
  · intro c
    rw [len, Stream.fields]
    split
    · rename_i h; rw [too_long c h]
    · unfold Stream.span
      cases spanFailure c.bytes c.offset (16*n) false <;> rfl
  · intro c
    rw [len]
    intro hf
    have hs : (Stream.fieldsAt c.bytes c.offset n).size = n := by simp [Stream.fieldsAt]
    exact ⟨hs,fields_segment.mpr (by rw [hs]; exact ⟨rfl,hf,rfl⟩)⟩

/-- Root reads preserve the digest bytes. -/
theorem read_root (i : Nat) :
    Reads short (wire Stream.digest) [⟨.root,i,0,1,32,0⟩] (fun _ => True)
      (fun d => (Msg.digest d).encode) := by
  apply plain (fun c => rootAt c.bytes c.offset) rfl
  · intro c
    unfold Stream.digest Stream.span
    rw [show (Message.mk .root i 0 1 32 0).length = 32 from rfl]
    cases spanFailure c.bytes c.offset 32 false <;> rfl
  · exact fun c hf => ⟨trivial,root_segment.mpr ⟨rfl,hf,rfl⟩⟩

/-- The cursor's row copy agrees byte for byte with extraction. -/
private theorem slice_bytes (c : Cursor) (n : Nat) (hf : c.offset+n ≤ c.bytes.size) :
    Segment c.bytes c.offset (c.offset+n) (Stream.slice c.bytes c.offset n) := by
  have hs : (Stream.slice c.bytes c.offset n).size = n :=
    (Array.size_map ..).trans Array.size_range
  refine ⟨by omega,hf,ByteArray.ext_getElem (by rw [ByteArray.size_extract]; omega) ?_⟩
  intro t ht ht'
  rw [ByteArray.getElem_extract, ByteArray.getElem_eq_getElem_data]
  simp only [Stream.slice, Array.getElem_map, Array.getElem_range]
  rw [getElem!_pos _ _ (by omega)]

/-- The scheduled row width is always a positive whole number of words. -/
theorem read_rows (l : Level) (i n : Nat) :
    Reads short (wire (Stream.rows n l.leafBytes)) [⟨.rows,i,0,n,l.leafBytes,0⟩]
      (fun _ => True) Subtype.val := by
  apply plain (fun c => ⟨Stream.slice c.bytes c.offset (n*l.leafBytes),
    (Array.size_map ..).trans Array.size_range⟩) rfl
  · intro c
    have hp : l.leafBytes ≠ 0 := by unfold Level.leafBytes; positivity
    have h8 : l.leafBytes % 8 = 0 := by unfold Level.leafBytes; omega
    simp only [Message.length,Message.nonce,MessageKind.hasNonce,Bool.false_and,
      Bool.false_eq_true,ite_false,Nat.add_zero,Stream.rows,hp,h8,ne_eq,not_true_eq_false,false_or]
    split
    · rename_i h; rw [too_long c h]
    · unfold Stream.span
      cases spanFailure c.bytes c.offset (n*l.leafBytes) false <;> rfl
  · exact fun c hf => ⟨trivial,slice_bytes c _ hf⟩

/-- Every sibling digest occupies 32 bytes. -/
theorem read_siblings (i n : Nat) :
    Reads short (wire (Stream.siblings n)) [⟨.siblings,i,0,n,32,0⟩]
      (fun ds => ds.size = n) (fun ds => ds.foldl (fun a d => a ++ (Msg.digest d).encode) .empty) := by
  have len : (Message.mk .siblings i 0 n 32 0).length = 32*n := Nat.mul_comm n 32
  apply plain (fun c => rootsAt c.bytes c.offset n) rfl
  · intro c
    rw [len,Stream.siblings]
    split
    · rename_i h; rw [too_long c h]
    · unfold Stream.span
      cases spanFailure c.bytes c.offset (32*n) false <;> rfl
  · intro c
    rw [len]
    intro hf
    have hs : (rootsAt c.bytes c.offset n).size = n := by simp [rootsAt]
    exact ⟨hs,roots_segment.mpr (by rw [hs]; exact ⟨rfl,hf,rfl⟩)⟩

/-- Lifting a commitment into the opening monad preserves the two cursor reads. -/
private theorem commitment_lift (p : UInt8) (s : Schedule) :
    wire (readCommitmentStream p s) = (do
      let d ← wire Stream.digest
      let xs ← wire (Stream.fields s.commitSamples)
      pure ⟨p,d,xs⟩) := by
  funext c
  rw [run_bind]
  unfold wire readCommitmentStream
  cases Stream.digest c with
  | error => rfl
  | ok z =>
    obtain ⟨d,k⟩ := z
    simp only [Except.mapError, Bind.bind, StateT.bind, Except.bind]
    cases Stream.fields s.commitSamples k <;> rfl

/-- The markerless commitment is the root followed by its scheduled samples. -/
theorem commitment_spec (p : UInt8) (s : Schedule) :
    Reads false (wire (readCommitmentStream p s)) (commitmentLayout s)
      (fun x => x.parameters = p ∧ x.samples.size = s.commitSamples)
      (fun x => (Msg.digest x.root).encode ++ (Msg.fields x.samples).encode) := by
  have h := ((read_root (short := false) 0).product (read_fields .samples 0 s.commitSamples)).repack
    (Q := fun x : Commitment => x.parameters = p ∧ x.samples.size = s.commitSamples)
    (g := fun x => (Msg.digest x.root).encode ++ (Msg.fields x.samples).encode)
    (fun x => ⟨p,x.1,x.2⟩) (fun x hx => ⟨⟨rfl,hx.2⟩,rfl⟩)
  rw [commitment_lift]
  simp only [bind_assoc,pure_bind] at h
  exact h

/-- The stream word operation checks a single eight-byte span. -/
private theorem word_read (c : Cursor) :
    Stream.word c = match spanFailure c.bytes c.offset 8 false with
      | some e => .error e
      | none => .ok (readLE c.bytes c.offset 8, {c with offset := c.offset+8}) := by
  change (Stream.span 8 false c >>= fun z => Except.ok (readLE z.2.bytes z.1 8,z.2)) = _
  unfold Stream.span
  cases spanFailure c.bytes c.offset 8 false <;> rfl

/-- Nonce sites have a separate word span and skip it for difficulty zero. -/
theorem read_nonce (k : MessageKind) (i d : Nat)
    (hk : k = .bridge ∨ k = .batch ∨ k = .positions) :
    Reads true (wire (Stream.nonce d)) [⟨k,i,0,0,0,d⟩] (NonceOk d) (Wire.nonceBytes d) := by
  have hn : k.hasNonce = true := by rcases hk with rfl|rfl|rfl <;> rfl
  have he : (k != .bridge && k != .batch && k != .positions) = false := by
    rcases hk with rfl|rfl|rfl <;> rfl
  intro c
  by_cases hd : d = 0
  · subst d
    simp only [wire,Stream.nonce,ite_true,Except.mapError,totalLength,List.map_cons,List.map_nil,
      List.sum_cons,List.sum_nil,Message.length,Message.nonce,hn,bne_self_eq_false,
      Bool.and_false,Bool.false_eq_true,ite_false,Nat.zero_mul,Nat.add_zero]
    refine ⟨trivial,trivial,rfl,ByteArray.extract_same.symm,fun hc => ⟨hc,?_⟩⟩
    have safe := hc.1.trans_lt (hc.2 rfl)
    simp [firstFailure,Message.failure,Message.length,Message.nonce,Stream.spanFailure,
      Nat.not_le.mpr safe,Nat.not_lt.mpr hc.1]
  · have hnonce : (Message.mk k i 0 0 0 d).nonce = true := by simp [Message.nonce,hn,hd]
    simp only [wire,Stream.nonce,hd,ite_false,word_read,firstFailure,Message.failure,he,
      Bool.false_and,hnonce,Message.length,ite_true,Nat.zero_mul,Nat.zero_add,
      Nat.add_sub_cancel,totalLength,List.map_cons,List.map_nil,List.sum_cons,List.sum_nil,
      Nat.add_zero]
    cases h : spanFailure c.bytes c.offset 8 false with
    | some e => exact fun _ => ⟨e,rfl,rfl⟩
    | none =>
      have fit := span_fits (c := c) h
      simp only [Bind.bind,Except.bind]
      cases hw : nonceFailure c.offset (readLE c.bytes c.offset 8) d with
      | some e => exact fun _ => ⟨e,rfl,rfl⟩
      | none =>
        have ok := nonce_word hd fit hw
        exact ⟨rfl,rfl,ok.1,ok.2.bytes,fun hc => ⟨⟨fit,hc.2⟩,rfl⟩⟩

/-- Reassembling the fields of a record selects precisely the parser's constructor. -/
private theorem assemble (b : ByteArray) (i : Nat) (a : Bool) :
    let xs := Stream.fieldsAt b i (if a then 4 else 2)
    (if a then Round.affine xs[0]! xs[1]! xs[2]! xs[3]! else Round.scalar xs[0]! xs[1]!) =
      roundAt b i a := by
  rw [round_fields]
  cases a <;> simp [roundAt,Round.fields]

/-- The fold and closing records use a combined field and nonce span. -/
private theorem read_round (k : MessageKind) (i : Nat) (a : Bool) (d : Nat × Nat)
    (hk : k = .fold ∨ k = .closing) :
    Reads true (Ordered.round a d.1) [⟨k,i,d.2,if a then 4 else 2,16,d.1⟩]
      (PairOk a d) (pairBytes d) := by
  let n := if a then 4 else 2
  let m : Message := ⟨k,i,d.2,n,16,d.1⟩
  have small : ¬usizeBound ≤ 16*n := by unfold n; split <;> decide
  have hn : m.nonce = (d.1 != 0) := by rcases hk with rfl|rfl <;> rfl
  have he : (k != .bridge && k != .batch && k != .positions) = true := by
    rcases hk with rfl|rfl <;> rfl
  have len : m.length = Stream.roundLength n d.1 := by
    rw [Message.length,hn]
    simp [m,Stream.roundLength,Nat.mul_comm,ite_not]
  intro c
  have form : (roundAt c.bytes c.offset a).isAffine = a := by cases a <;> rfl
  have record (hf : c.offset + 16*n ≤ c.bytes.size) :
      Segment c.bytes c.offset (c.offset+16*n)
        (Wire.fieldBytes (roundAt c.bytes c.offset a).fields) := by
    exact (round_segment form).mpr ⟨by unfold n; cases a <;> rfl,hf,rfl⟩
  have ha := assemble c.bytes c.offset a
  change (if a then Round.affine (Stream.fieldsAt c.bytes c.offset n)[0]!
    (Stream.fieldsAt c.bytes c.offset n)[1]! (Stream.fieldsAt c.bytes c.offset n)[2]!
    (Stream.fieldsAt c.bytes c.offset n)[3]! else Round.scalar
    (Stream.fieldsAt c.bytes c.offset n)[0]! (Stream.fieldsAt c.bytes c.offset n)[1]!) = _ at ha
  dsimp only [m,n] at small hn len ha
  unfold Ordered.round
  rw [run_bind]
  simp only [wire,Stream.round,small,ite_false,Stream.span,firstFailure,Message.failure,
    he,Bool.true_and,len,hn,totalLength,List.map_cons,List.map_nil,List.sum_cons,
    List.sum_nil,Nat.add_zero]
  by_cases hd : d.1 = 0
  · simp only [hd,Stream.roundLength,ite_true,ne_eq,not_true_eq_false,decide_false,
      bne_self_eq_false,Bool.false_eq_true,ite_false,Nat.add_zero]
    cases hs : spanFailure c.bytes c.offset (16*n) false with
    | some e => exact fun _ => ⟨e,rfl,rfl⟩
    | none =>
      have hf := span_fits (c := c) hs
      simp only [Bind.bind,Except.bind,pure,Except.pure,Except.mapError,StateT.pure,ha]
      refine ⟨by trivial,by trivial,⟨form,hd⟩,?_,fun hc => ⟨⟨hf,hc.2⟩,by trivial⟩⟩
      simpa only [pairBytes,Wire.nonceBytes,ByteArray.append_empty] using (record hf).bytes
  · have ne : (d.1 != 0) = true := by simp [hd]
    simp only [Stream.roundLength,hd,ite_false,ne,ite_true,decide_eq_true (show d.1 ≠ 0 from hd),
      ← Nat.add_assoc,Nat.add_sub_cancel]
    cases hs : spanFailure c.bytes c.offset (16*n+8) true with
    | some e => exact fun _ => ⟨e,rfl,rfl⟩
    | none =>
      have hf := span_fits (c := c) hs
      simp only [Bind.bind,Except.bind]
      cases hw : nonceFailure (c.offset+16*n) (readLE c.bytes (c.offset+16*n) 8) d.1 with
      | some e => exact fun _ => ⟨e,rfl,rfl⟩
      | none =>
        have ok := nonce_word hd (by omega : c.offset+16*n+8 ≤ c.bytes.size) hw
        simp only [pure,Except.pure,Except.mapError,StateT.pure,ha]
        exact ⟨by trivial,by trivial,⟨form,ok.1⟩,((record (by omega)).append ok.2).bytes,
          fun hc => ⟨⟨by omega,hc.2⟩,by trivial⟩⟩

/-- Reading all rounds in order preserves the array counts and nonce sites. -/
theorem read_rounds (k : MessageKind) (i : Nat) (a : Bool) (bits : Array Nat)
    (hk : k = .fold ∨ k = .closing) :
    Reads true (Ordered.rounds a bits)
      (bits.toList.zipIdx.map fun (d,j) => ⟨k,i,j,if a then 4 else 2,16,d⟩)
      (RoundsOk a bits) (fun p => Wire.roundBytes p.1 bits p.2) := by
  let msg (d : Nat × Nat) : Message := ⟨k,i,d.2,if a then 4 else 2,16,d.1⟩
  have pairs := reads_list bits.toList.zipIdx (Ordered.round a ∘ Prod.fst)
    (fun d => [msg d]) (PairOk a) pairBytes (fun d _ => read_round k i a d hk)
  have h := pairs.repack (Q := RoundsOk a bits)
    (g := fun p => Wire.roundBytes p.1 bits p.2) unzipRounds
    (fun ps hp => ⟨rounds_ok hp,round_encoding bits ps⟩)
  rw [← List.mapM_map,List.zipIdx_map_fst] at h
  have eq : ∀ ds : List (Nat × Nat), (ds.flatMap fun d => [msg d]) = ds.map msg := by
    intro ds
    induction ds <;> simp_all only [List.flatMap_nil,List.map_nil,List.flatMap_cons,
      List.map_cons,List.cons_append,List.nil_append]
  rw [eq] at h
  exact h

/-- Message spans between the folds and the Merkle hints. -/
private def contents (s : Schedule) (i : Nat) (l : Level) : List Message :=
  if i+1 = s.levels.size then
    [⟨.finalValues,i,0,2^s.res,16,0⟩,⟨.overflow,i,0,l.overflowLen,16,0⟩]
  else
    [⟨.root,i,0,1,32,0⟩,⟨.overflow,i,0,l.overflowLen,16,0⟩,
      ⟨.samples,i,0,s.samplesBefore (i+1),16,0⟩]

/-- Level messages consume either final values or a new commitment with samples. -/
private theorem read_message (s : Schedule) (i : Nat) (l : Level) (hi : i < s.levels.size) :
    Reads true (Ordered.message s i l) (contents s i l) (MessageOk s i l) Wire.messageEncoding := by
  have ov := read_fields (short := true) .overflow i l.overflowLen
  by_cases last : i+1 = s.levels.size
  · have h := ((read_fields .finalValues i (2^s.res)).product ov).repack
      (Q := MessageOk s i l) (g := Wire.messageEncoding) (fun p => .final p.1 p.2)
      (fun p hp => ⟨⟨hp.2,last,hp.1⟩,rfl⟩)
    simp only [Ordered.message,contents,last,ite_true,bind_assoc,pure_bind] at h ⊢
    exact h
  · have h := (((read_root i).product ov).product
        (read_fields .samples i (s.samplesBefore (i+1)))).repack
      (Q := MessageOk s i l) (g := Wire.messageEncoding) (fun p => .next p.1.1 p.1.2 p.2)
      (fun p hp => ⟨⟨hp.1.2,by omega,hp.2⟩,rfl⟩)
    simp only [Ordered.message,contents,last,ite_false,bind_assoc,pure_bind] at h ⊢
    exact h

/-- The first level has no batch read, even a zero-byte one. -/
private theorem read_batch (s : Schedule) (i : Nat) :
    Reads true (if i = 0 then pure none else wire (Stream.nonce (s.batchBits i)))
      (if i = 0 then [] else [⟨.batch,i,0,0,0,s.batchBits i⟩])
      (NonceOk (s.batchBits i)) (Wire.nonceBytes (s.batchBits i)) := by
  by_cases hi : i = 0
  · subst i
    exact no_reads (x := none) rfl rfl
  · simp only [hi,ite_false]
    exact read_nonce _ _ _ (Or.inr (Or.inl rfl))

/-- A stream level has exactly the row and digest counts selected by the positions. -/
def FromHints (s : Schedule) (i : Nat) (l : Level) (ps : Array Nat) (x : LevelProof) : Prop :=
  LevelOk s i l x ∧ x.leaves.count = ps.size ∧ hintSiblings l ps = some x.digests.size

/-- Each level consumes precisely its scheduled and position-dependent messages. -/
theorem read_level (s : Schedule) (i : Nat) (l : Level) (ps : Array Nat)
    (hi : i < s.levels.size) (hh : (hintSiblings l ps).isSome) :
    Reads true (Ordered.level s i l ps) (levelLayout s i l ps) (FromHints s i l ps)
      (Wire.levelBytes s i l false) := by
  obtain ⟨n,hn⟩ := Option.isSome_iff_exists.mp hh
  have folds := read_rounds .fold i l.isJohnson l.foldBits (Or.inl rfl)
  have before := ((read_batch s i).product folds).product (read_message s i l hi)
  have pos := read_nonce .positions i l.positionBits (Or.inr (Or.inr rfl))
  have tail := pos.product ((read_rows l i ps.size).product (read_siblings i n))
  have h := (before.product tail).repack (Q := FromHints s i l ps)
    (g := Wire.levelBytes s i l false)
    (fun (((z,rs),m),p,rows,ds) =>
      ⟨z,rs.1,rs.2,m,p,⟨l.leafBytes,ps.size,rows.val,rows.property⟩,ds⟩) (by
      rintro ⟨⟨⟨z,rs⟩,m⟩,p,rows,ds⟩ ⟨⟨⟨hz,hr⟩,hm⟩,hp,_,hd⟩
      refine ⟨⟨⟨hz,hr,hm,hp,rfl⟩,rfl,hn.trans (congrArg some hd.symm)⟩,?_⟩
      simp [Wire.levelBytes,ByteArray.append_assoc])
  by_cases first : i = 0 <;>
    simp only [Ordered.level,levelLayout,contents,hn,Option.getD_some,bind_assoc,pure_bind,
      first,ite_true,ite_false,List.cons_append,List.nil_append] at h ⊢ <;> exact h

/-- The stream reader's invariants before using schedule validity. -/
structure StreamShape (p : UInt8) (s : Schedule) (ps : Array (Array Nat)) (x : Opening) :
    Prop where
  parameters : x.parameters = p
  bridge : NonceOk s.bridgeBits x.bridgeNonce
  levels : Aligned (fun d => FromHints s d.2 d.1 (ps[d.2]?.getD #[]))
    s.levels.toList.zipIdx x.levels.toList
  closing : RoundsOk false s.closingBits (x.closingRounds,x.closingNonces)

/-- The opening consumes its complete layout in execution order. -/
theorem opening_spec (p : UInt8) (s : Schedule) (ps : Array (Array Nat)) (hh : HintsFit s ps) :
    Reads true (readOpeningStream p s ps) (layout s ps) (StreamShape p s ps) (writeBody s false) := by
  have bridge := read_nonce .bridge 0 s.bridgeBits (Or.inl rfl)
  have ls := reads_list (short := true) s.levels.toList.zipIdx
    (fun d => Ordered.level s d.2 d.1 (ps[d.2]?.getD #[]))
    (fun d => levelLayout s d.2 d.1 (ps[d.2]?.getD #[]))
    (fun d => FromHints s d.2 d.1 (ps[d.2]?.getD #[])) (levelEncoding s false) (by
      rintro ⟨l,i⟩ h
      obtain ⟨hi,he⟩ := getElem?_eq_some_iff.mp (List.mk_mem_zipIdx_iff_getElem?.mp h)
      subst l
      exact read_level s i _ _ hi (hh i hi))
  have close := read_rounds .closing s.levels.size false s.closingBits (Or.inr rfl)
  have h := (bridge.product (ls.product close)).repack
    (Q := StreamShape p s ps) (g := writeBody s false)
    (fun (z,xs,rs,ns) => ⟨p,z,xs.toArray,rs,ns⟩) (by
      rintro ⟨z,xs,rs,ns⟩ ⟨hz,hxs,hc⟩
      have len : xs.toArray.size = s.levels.size := by simpa using hxs.length
      refine ⟨⟨rfl,hz,by simpa using hxs,hc⟩,?_⟩
      rw [body_encoding _ _ _ len])
  simp only [readOpeningStream,layout,List.cons_append,List.nil_append,bind_assoc,pure_bind]
    at h ⊢
  exact h

end BinaryJoltQed.Verifier.Whir.Codec
