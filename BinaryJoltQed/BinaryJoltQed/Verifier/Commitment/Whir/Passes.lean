import BinaryJoltQed.Verifier.Commitment.Whir.Series

/-!
# Agreement of the standalone WHIR passes

A successful scan produces an interval which the parser turns into a shaped value, and
each shaped value's interval suffices for both passes. The two directions compose over
successive reads and over lists of scheduled reads.
-/

namespace BinaryJoltQed.Verifier.Whir.Codec

open Transcript Wire

variable {α β σ ε : Type}

/-- Success of a sequential state read factors at its intermediate cursor. -/
theorem bind_ok {r : StateT σ (Except ε) α} {f : α → StateT σ (Except ε) β}
    {i j : σ} {y : β} :
    (r >>= f) i = .ok (y,j) ↔ ∃ x k, r i = .ok (x,k) ∧ f x k = .ok (y,j) := by
  change (r i >>= fun p => f p.1 p.2) = _ ↔ _
  cases hr : r i with
  | error e => simp [Except.bind, Bind.bind]
  | ok p => cases p; simp [Except.bind, Bind.bind]

/-- Returning a value preserves the cursor. -/
theorem pure_ok {i j : σ} {x y : α} :
    (pure x : StateT σ (Except ε) α) i = .ok (y,j) ↔ x = y ∧ i = j :=
  by change Except.ok (ε := ε) (x,i) = .ok (y,j) ↔ _; simp

/-- Both passes consume the same segment and recover exactly its declared value. -/
structure Paired (b : ByteArray) (scan : WireRead Unit) (parse : WireRead α)
    (P : α → Prop) (enc : α → ByteArray) : Prop where
  sound : ∀ {i j}, i ≤ b.size → scan i = .ok ((), j) →
    ∃ x, parse i = .ok (x,j) ∧ P x ∧ Segment b i j (enc x)
  complete : ∀ {i j x}, P x → Segment b i j (enc x) →
    scan i = .ok ((), j) ∧ parse i = .ok (x,j)

variable {b : ByteArray} {s t : WireRead Unit} {r : WireRead α} {q : WireRead β}
  {P : α → Prop} {Q : β → Prop} {f : α → ByteArray} {g : β → ByteArray}

/-- Concatenate independent reads, retaining both parser results. -/
theorem Paired.product (h : Paired b s r P f) (k : Paired b t q Q g) :
    Paired b (s >>= fun _ => t) (do let x ← r; let y ← q; pure (x,y))
      (fun p => P p.1 ∧ Q p.2) (fun p => f p.1 ++ g p.2) := by
  constructor
  · intro i j hi hs
    obtain ⟨_, m, u, v⟩ := bind_ok.mp hs
    obtain ⟨x, rx, px, a⟩ := h.sound hi u
    obtain ⟨y, ry, py, c⟩ := k.sound a.fits v
    exact ⟨(x,y), bind_ok.mpr ⟨x, m, rx, bind_ok.mpr ⟨y, j, ry, rfl⟩⟩, ⟨px,py⟩, a.append c⟩
  · rintro i j ⟨x,y⟩ ⟨px,py⟩ seg
    obtain ⟨m, a, c⟩ := seg.split
    obtain ⟨u, rx⟩ := h.complete px a
    obtain ⟨v, ry⟩ := k.complete py c
    exact ⟨bind_ok.mpr ⟨(), m, u, v⟩,
      bind_ok.mpr ⟨x, m, rx, bind_ok.mpr ⟨y, j, ry, rfl⟩⟩⟩

/-- Repackage the parsed data by an encoding-preserving surjection on shaped values. -/
theorem Paired.repack (h : Paired b s r P f) (build : α → β)
    (forward : ∀ x, P x → Q (build x) ∧ g (build x) = f x)
    (backward : ∀ y, Q y → ∃ x, P x ∧ build x = y) :
    Paired b s (r >>= fun x => pure (build x)) Q g := by
  constructor
  · intro i j hi hs
    obtain ⟨x, rx, px, a⟩ := h.sound hi hs
    obtain ⟨py, e⟩ := forward x px
    exact ⟨build x, bind_ok.mpr ⟨x, j, rx, rfl⟩, py, e.symm ▸ a⟩
  · intro i j y py a
    obtain ⟨x, px, rfl⟩ := backward y py
    rw [(forward x px).2] at a
    obtain ⟨u, rx⟩ := h.complete px a
    exact ⟨u, bind_ok.mpr ⟨x, j, rx, rfl⟩⟩

/-- Lift one pair of readers to a whole list of schedule entries. -/
theorem paired_list (xs : List α) (skipOne : α → WireRead Unit) (readOne : α → WireRead β)
    (ok : α → β → Prop) (enc : α → β → ByteArray)
    (step : ∀ x ∈ xs, Paired b (skipOne x) (readOne x) (ok x) (enc x)) :
    Paired b (xs.forM skipOne) (xs.mapM readOne) (Aligned ok xs) (series enc xs) := by
  induction xs with
  | nil =>
    simp only [List.forM_eq_forM, List.forM_nil, List.mapM_nil]
    constructor
    · intro i j hi hs
      obtain ⟨_, rfl⟩ := pure_ok.mp hs
      exact ⟨[], rfl, ⟨rfl, by simp⟩, Segment.empty hi⟩
    · intro i j ys hy ha
      have he : ys = [] := List.eq_nil_of_length_eq_zero hy.length
      subst ys
      have hj : i = j := ha.size
      subst j
      exact ⟨rfl, rfl⟩
  | cons x xs ih =>
    have h := (step x List.mem_cons_self).product (ih fun z hz => step z (by simp [hz]))
    have combine := h.repack (Q := Aligned ok (x::xs)) (g := series enc (x::xs))
      (fun p => p.1 :: p.2)
      (fun p hp => ⟨aligned_cons.mpr hp, series_cons ..⟩) (by
        intro ys hy
        cases ys with
        | nil => have := hy.length; simp at this
        | cons y ys => exact ⟨(y,ys), aligned_cons.mp hy, rfl⟩)
    simpa only [List.forM_eq_forM, List.forM_cons, List.mapM_cons, bind_assoc, pure_bind] using combine

/-- A fixed-size scan is equivalent to the successful typed read on complete intervals. -/
theorem skipped (span : WireSpan) (n : Nat)
    (forward : ∀ i, i+n ≤ b.size → ∃ x, r i = .ok (x,i+n) ∧ P x ∧
      Segment b i (i+n) (f x))
    (backward : ∀ i j x, P x → Segment b i j (f x) → j = i+n ∧ r i = .ok (x,j)) :
    Paired b (skip b span n) r P f := by
  constructor
  · intro i j _ h
    unfold skip at h
    split at h
    · cases h; exact forward i (by assumption)
    · contradiction
  · intro i j x px seg
    obtain ⟨rfl, h⟩ := backward i j x px seg
    exact ⟨by simp [skip, seg.fits], h⟩

/-- Disabled sites consume nothing, while enabled sites read a bounded word in both passes. -/
theorem paired_nonce (b : ByteArray) (site : Site) (d : Nat) :
    Paired b (nonce b site d >>= fun _ => pure ()) (nonce b site d)
      (NonceOk d) (nonceBytes d) := by
  constructor
  · intro i j hi h
    obtain ⟨x, k, hx, ret⟩ := bind_ok.mp h
    obtain ⟨_, rfl⟩ := pure_ok.mp ret
    refine ⟨x, hx, ?_⟩
    unfold nonce at hx
    split at hx
    · cases hx; exact ⟨by assumption, Segment.empty hi⟩
    · split at hx
      · contradiction
      · dsimp only at hx
        split at hx
        · contradiction
        · cases hx; exact nonce_word (by assumption) (by omega) (by assumption)
  · intro i j x hx seg
    suffices h : nonce b site d i = .ok (x,j) from ⟨bind_ok.mpr ⟨x,j,h,rfl⟩, h⟩
    cases x with
    | none =>
      have eq : i = j := seg.size
      have hd : d = 0 := hx
      simp [nonce, hd, eq]
    | some x =>
      obtain ⟨hp, hb⟩ := (show 0 < d ∧ x.toNat < Stream.nonceBound d from hx)
      have hd := Nat.ne_of_gt hp
      rw [nonceBytes, ite_eq_left ⟨hd,hb⟩] at seg
      obtain ⟨rfl, hf, he⟩ := word_segment.mp seg
      simp [nonce, hd, Nat.not_lt.mpr hf, he, Stream.nonceFailure, Nat.not_le.mpr hb,
        Nat.not_le.mpr x.toNat_lt]

/-- The scalar or affine record beginning at a field offset. -/
def roundAt (b : ByteArray) (i : Nat) (a : Bool) : Round :=
  let x (t : Nat) := ofLE128 b (i+16*t)
  if a then .affine (x 0) (x 1) (x 2) (x 3) else .scalar (x 0) (x 1)

/-- The round's fields are precisely the two or four successive field reads. -/
theorem round_fields (b : ByteArray) (i : Nat) (a : Bool) :
    Stream.fieldsAt b i (if a then 4 else 2) = (roundAt b i a).fields := by
  cases a <;> apply Array.ext (by simp [roundAt, Round.fields, Stream.fieldsAt]) <;>
    intro t hi ht <;> simp only [Stream.fieldsAt, Array.getElem_map, Array.getElem_range] <;>
    simp [roundAt, Round.fields] at ht
  · rcases t with _ | _ | t
    · rfl
    · rfl
    · omega
  · rcases t with _ | _ | _ | _ | t
    · rfl
    · rfl
    · rfl
    · rfl
    · omega

/-- Equal field arrays determine the whole round, including its form. -/
private theorem fields_injective {x y : Round} (h : x.fields = y.fields) : x = y := by
  cases x <;> cases y <;> simp [Round.fields, Array.mk.injEq] at h <;> simp [h]

/-- A round of the requested form takes the same span as the parser. -/
theorem round_segment {i j : Nat} {a : Bool} {x : Round} (h : x.isAffine = a) :
    Segment b i j (fieldBytes x.fields) ↔
      j = i + (if a then 64 else 32) ∧ j ≤ b.size ∧ roundAt b i a = x := by
  have size : x.fields.size = if a then 4 else 2 := by
    subst a; cases x <;> rfl
  rw [fieldBytes, fields_segment, size, round_fields, show
    16 * (if a then 4 else 2) = (if a then 64 else 32) by cases a <;> rfl]
  exact and_congr_right fun _ => and_congr_right fun _ =>
    ⟨fields_injective, congrArg Round.fields⟩

/-- One record without the following nonce. -/
private theorem paired_round (b : ByteArray) (site : Site) (a : Bool) :
    Paired b (skip b (.round site) (if a then 64 else 32)) (round b site a)
      (fun x => x.isAffine = a) (fun x => fieldBytes x.fields) := by
  apply skipped
  · intro i hi
    have form : (roundAt b i a).isAffine = a := by cases a <;> rfl
    exact ⟨roundAt b i a, by simp only [Wire.round, hi, ite_true]; rfl, form,
      (round_segment form).mpr ⟨rfl, hi, rfl⟩⟩
  · intro i j x hx seg
    obtain ⟨rfl, hf, rfl⟩ := (round_segment hx).mp seg
    exact ⟨rfl, by simp only [Wire.round, hf, ite_true]; rfl⟩

/-- Each first-pass round skips its record and checks the nonce at that site. -/
def skipPair (b : ByteArray) (site : Nat → Site) (a : Bool) (d : Nat × Nat) :
    WireRead Unit := do
  skip b (.round (site d.2)) (if a then 64 else 32)
  let _ ← nonce b (site d.2) d.1

/-- The parser retains both the record and the checked nonce. -/
private def parsePair (b : ByteArray) (site : Nat → Site) (a : Bool) (d : Nat × Nat) :
    WireRead RoundPair := do
  let x ← round b (site d.2) a
  let n ← nonce b (site d.2) d.1
  pure (x,n)

/-- Paired traversals agree on the form and nonce of every round. -/
theorem paired_rounds (b : ByteArray) (site : Nat → Site) (a : Bool) (bits : Array Nat) :
    Paired b (bits.toList.zipIdx.forM (skipPair b site a)) (rounds b site a bits)
      (RoundsOk a bits) (fun p => roundBytes p.1 bits p.2) := by
  have pairs := paired_list (b := b) bits.toList.zipIdx (skipPair b site a)
    (parsePair b site a) (PairOk a) pairBytes (fun d _ =>
      (paired_round b (site d.2) a).product (paired_nonce b (site d.2) d.1))
  exact pairs.repack unzipRounds (fun ps hp => ⟨rounds_ok hp, round_encoding bits ps⟩)
    (fun _ h => h.pairs)

/-- Reading a field vector of known length never fails after its span check. -/
private theorem paired_fields (b : ByteArray) (span : WireSpan) (n : Nat) :
    Paired b (skip b span (16*n)) (fields b span n) (fun xs => xs.size = n) fieldBytes := by
  apply skipped
  · intro i hi
    have hs : (Stream.fieldsAt b i n).size = n := by simp [Stream.fieldsAt]
    refine ⟨Stream.fieldsAt b i n, by simp only [fields, hi, ite_true]; rfl, hs, ?_⟩
    exact fields_segment.mpr (by rw [hs]; exact ⟨rfl, hi, rfl⟩)
  · intro i j xs hx seg
    have spec := fields_segment.mp seg
    rw [hx] at spec
    obtain ⟨rfl, hf, rfl⟩ := spec
    exact ⟨rfl, by simp only [fields, hf, ite_true]; rfl⟩

/-- Bounds proofs and total indexing agree for a complete digest. -/
theorem root_eq (b : ByteArray) (i : Nat) (hf : i+32 ≤ b.size) :
    (Vector.ofFn fun t : Fin 32 => b[i+t.val]'(by omega)) = rootAt b i := by
  ext t ht
  simp [rootAt, getElem!_pos, show i+t < b.size by omega]

/-- Reading a root after its span check. -/
private theorem paired_root (b : ByteArray) (span : WireSpan) :
    Paired b (skip b span 32) (digest b span) (fun _ => True)
      (fun d => (Msg.digest d).encode) := by
  apply skipped
  · intro i hi
    exact ⟨rootAt b i, by rw [digest, dite_eq_left hi, root_eq b i hi], trivial,
      root_segment.mpr ⟨rfl, hi, rfl⟩⟩
  · intro i j d _ seg
    obtain ⟨rfl, hf, rfl⟩ := root_segment.mp seg
    exact ⟨rfl, by rw [digest, dite_eq_left hf, root_eq b i hf]⟩

/-- Splitting a fixed span changes neither its successful endpoint nor the typed read. -/
private theorem skip_join (b : ByteArray) (span : WireSpan) (m n : Nat) :
    (skip b span m >>= fun _ => skip b span n) = skip b span (m+n) := by
  funext i
  change (skip b span m i >>= fun p => skip b span n p.2) = _
  by_cases h : i+m ≤ b.size
  · simp [skip, h, Nat.add_assoc, Bind.bind, Except.bind]
  · simp [skip, h, show ¬ i+(m+n) ≤ b.size by omega, Bind.bind, Except.bind]

/-- The final and intermediate messages have different fixed layouts. -/
theorem paired_message (b : ByteArray) (s : Schedule) (i : Nat) (l : Level)
    (hi : i < s.levels.size) :
    Paired b (skip b (.message i) (messageBytes s i l)) (message b s i l)
      (MessageOk s i l) messageEncoding := by
  let vec := paired_fields b (.message i)
  by_cases last : i+1 = s.levels.size
  · have h := ((vec (2^s.res)).product (vec l.overflowLen)).repack
      (Q := MessageOk s i l) (g := messageEncoding) (fun p => .final p.1 p.2)
      (fun p hp => ⟨⟨hp.2,last,hp.1⟩,rfl⟩) (by
        intro y hm
        cases y with
        | next => simp [MessageOk, last] at hm
        | final v o => exact ⟨(v,o), ⟨hm.2.2,hm.1⟩,rfl⟩)
    simpa only [messageBytes, message, last, ite_true, skip_join, bind_assoc, pure_bind] using h
  · have h := (((paired_root b (.message i)).product (vec l.overflowLen)).product
        (vec (s.samplesBefore (i+1)))).repack
      (Q := MessageOk s i l) (g := messageEncoding) (fun p => .next p.1.1 p.1.2 p.2)
      (fun p hp => ⟨⟨hp.1.2,by omega,hp.2⟩,rfl⟩) (by
        intro y hm
        cases y with
        | final => simp [MessageOk, last] at hm
        | next d o v => exact ⟨((d,o),v), ⟨⟨trivial,hm.1⟩,hm.2.2⟩,rfl⟩)
    rw [skip_join, skip_join] at h
    simpa only [messageBytes, message, last, ite_false, bind_assoc, pure_bind] using h

end BinaryJoltQed.Verifier.Whir.Codec
