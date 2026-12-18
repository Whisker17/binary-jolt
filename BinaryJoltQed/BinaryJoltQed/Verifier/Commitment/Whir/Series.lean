import BinaryJoltQed.Verifier.Commitment.Whir.CodecBytes
import BinaryJoltQed.Verifier.Commitment.Whir.Bound

/-!
# Sequences of WHIR messages

Both readers pair successive values with the same schedule entries. The writer instead zips
the arrays of values and nonces. These lemmas relate the two orders and their shape conditions.
-/

namespace BinaryJoltQed.Verifier.Whir.Codec

open Transcript

variable {α β : Type}

/-- Pointwise specification of a list traversal. -/
structure Aligned (P : α → β → Prop) (xs : List α) (ys : List β) : Prop where
  length : ys.length = xs.length
  atIndex : ∀ i (hi : i < xs.length), P xs[i] (ys[i]'(by omega))

/-- Split the head pair off an aligned traversal. -/
theorem aligned_cons {P : α → β → Prop} {x : α} {y : β} {xs : List α} {ys : List β} :
    Aligned P (x :: xs) (y :: ys) ↔ P x y ∧ Aligned P xs ys := by
  constructor
  · intro h
    exact ⟨h.atIndex 0 (by simp), ⟨by simpa using h.length, fun i hi =>
      h.atIndex (i+1) (by simpa using hi)⟩⟩
  · rintro ⟨h, t⟩
    refine ⟨by simp [t.length], ?_⟩
    rintro (_|i) hi
    · exact h
    · exact t.atIndex i (by simpa using hi)

/-- Concatenate the encodings of corresponding input and output elements. -/
def series (f : α → β → ByteArray) (xs : List α) (ys : List β) : ByteArray :=
  (xs.zip ys).foldl (fun a xy => a ++ f xy.1 xy.2) .empty

/-- The first pair contributes the first block of bytes. -/
theorem series_cons (f : α → β → ByteArray) (x : α) (y : β) (xs : List α) (ys : List β) :
    series f (x::xs) (y::ys) = f x y ++ series f xs ys := by
  unfold series
  rw [List.zip_cons_cons, List.foldl_cons, ByteArray.empty_append]
  exact fold_start (fun xy : α × β => f xy.1 xy.2) _ _

/-- Round messages and their optional nonce words in reader order. -/
abbrev RoundPair := Round × Option UInt32

/-- The form and nonce conditions for one round. -/
def PairOk (a : Bool) (d : Nat × Nat) (p : RoundPair) : Prop :=
  p.1.isAffine = a ∧ NonceOk d.1 p.2

/-- The round and its nonce form one block in the stream. -/
def pairBytes (d : Nat × Nat) (p : RoundPair) : ByteArray :=
  Wire.fieldBytes p.1.fields ++ Wire.nonceBytes d.1 p.2

/-- The arrays used by the proof structure, in the order read. -/
def unzipRounds (ps : List RoundPair) : Array Round × Array (Option UInt32) :=
  ((ps.map Prod.fst).toArray, (ps.map Prod.snd).toArray)

/-- The round constraints expressed using the actual number of difficulties. -/
structure RoundsOk (a : Bool) (bits : Array Nat) (p : Array Round × Array (Option UInt32)) :
    Prop where
  rounds : p.1.size = bits.size
  forms : ∀ r ∈ p.1, r.isAffine = a
  nonces : p.2.size = bits.size
  nonce : ∀ i (hi : i < bits.size), NonceOk bits[i] (p.2[i]'(by omega))

/-- Reading a list of pairs gives shaped arrays. -/
theorem rounds_ok {a : Bool} {bits : Array Nat} {ps : List RoundPair}
    (h : Aligned (PairOk a) bits.toList.zipIdx ps) : RoundsOk a bits (unzipRounds ps) := by
  have len : ps.length = bits.size := by simpa using h.length
  have atPos (i : Nat) (hi : i < bits.size) :
      (ps[i]'(by omega)).1.isAffine = a ∧ NonceOk bits[i] (ps[i]'(by omega)).2 := by
    have pair := h.atIndex i (by simpa using hi)
    rw [List.getElem_zipIdx] at pair
    exact pair
  refine ⟨by simp [unzipRounds, len], ?_, by simp [unzipRounds, len], ?_⟩
  · intro r hr
    simp only [unzipRounds, List.mem_toArray, List.mem_map] at hr
    obtain ⟨p, hp, rfl⟩ := hr
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hp
    exact (atPos i (by omega)).1
  · intro i hi
    simpa [unzipRounds] using (atPos i hi).2

/-- Every shaped pair of arrays arises from an aligned traversal. -/
theorem RoundsOk.pairs {a : Bool} {bits : Array Nat} {p : Array Round × Array (Option UInt32)}
    (h : RoundsOk a bits p) :
    ∃ ps, Aligned (PairOk a) bits.toList.zipIdx ps ∧ unzipRounds ps = p := by
  have nr := h.rounds
  have nn := h.nonces
  refine ⟨p.1.toList.zip p.2.toList, ⟨by simp [nr, nn], ?_⟩, ?_⟩
  · intro i hi
    have hb : i < bits.size := by simpa using hi
    simp only [PairOk, List.getElem_zipIdx, List.getElem_zip, Array.getElem_toList]
    exact ⟨h.forms _ (Array.getElem_mem _), h.nonce i hb⟩
  · simp [unzipRounds, List.map_fst_zip, List.map_snd_zip, nr, nn]

/-- Zipping the two arrays back into the writer preserves the sequence of blocks. -/
theorem round_encoding (bits : Array Nat) (ps : List RoundPair) :
    Wire.roundBytes (unzipRounds ps).1 bits (unzipRounds ps).2 =
      series pairBytes bits.toList.zipIdx ps := by
  simp only [Wire.roundBytes, unzipRounds, List.toList_toArray, ByteArray.append_assoc]
  generalize bits.toList = ds
  suffices ∀ j, ((ps.map Prod.fst).zip (ds.zip (ps.map Prod.snd))).foldl
      (fun out p => out ++ (Wire.fieldBytes p.1.fields ++ Wire.nonceBytes p.2.1 p.2.2))
      ByteArray.empty = series pairBytes (ds.zipIdx j) ps from this 0
  intro j
  induction ps generalizing ds j with
  | nil => simp [series]
  | cons p ps ih =>
    cases ds with
    | nil => simp [series]
    | cons d ds =>
      rw [List.zipIdx_cons, series_cons, List.map_cons, List.map_cons, List.zip_cons_cons,
        List.zip_cons_cons, List.foldl_cons, ByteArray.empty_append, ← ih]
      exact fold_start (fun q : Round × Nat × Option UInt32 =>
        Wire.fieldBytes q.1.fields ++ Wire.nonceBytes q.2.1 q.2.2) _ _

/-- Encoding function paired with each indexed schedule entry. -/
def levelEncoding (s : Schedule) (counted : Bool) (d : Level × Nat) (p : LevelProof) :=
  Wire.levelBytes s d.2 d.1 counted p

/-- Moving the index across the zip does not change the writer's fold. -/
private theorem level_encoding (s : Schedule) (c : Bool) (ls : List Level)
    (ps : List LevelProof) (j : Nat) (acc : ByteArray) :
    ((ps.zip ls).zipIdx j).foldl
      (fun a x => a ++ Wire.levelBytes s x.2 x.1.2 c x.1.1) acc =
    (((ls.zipIdx j).zip ps)).foldl (fun a x => a ++ levelEncoding s c x.1 x.2) acc := by
  induction ls generalizing j ps acc with
  | nil => simp
  | cons l ls ih =>
    cases ps with
    | nil => simp
    | cons p ps => exact ih ps (j+1) (acc ++ Wire.levelBytes s j l c p)

/-- With matching level counts, the writer includes every level and the closing rounds. -/
theorem body_encoding (s : Schedule) (c : Bool) (p : Opening)
    (h : p.levels.size = s.levels.size) :
    writeBody s c p = Wire.nonceBytes s.bridgeBits p.bridgeNonce ++
      (series (levelEncoding s c) s.levels.toList.zipIdx p.levels.toList ++
        Wire.roundBytes p.closingRounds s.closingBits p.closingNonces) := by
  simp only [writeBody, h, le_refl, ite_true, series]
  rw [← level_encoding]

/-- The position of a message determines whether it carries samples or final values. -/
def MessageOk (s : Schedule) (i : Nat) (l : Level) (m : LevelMessage) : Prop :=
  m.overflow.size = l.overflowLen ∧ match m with
    | .next _ _ xs => i+1 < s.levels.size ∧ xs.size = s.samplesBefore (i+1)
    | .final xs _ => i+1 = s.levels.size ∧ xs.size = 2^s.res

/-- Fold and message constraints independent of the source of the Merkle counts. -/
structure LevelOk (s : Schedule) (i : Nat) (l : Level) (p : LevelProof) : Prop where
  batch : NonceOk (s.batchBits i) p.batchNonce
  folds : RoundsOk l.isJohnson l.foldBits (p.rounds, p.roundNonces)
  message : MessageOk s i l p.message
  position : NonceOk l.positionBits p.positionNonce
  width : p.leaves.width = l.leafBytes

/-- Validity identifies the parsed fold count with the schedule dimension. -/
theorem LevelOk.shaped {s : Schedule} {i : Nat} {l : Level} {p : LevelProof}
    (h : LevelOk s i l p) (hk : l.foldBits.size = l.k) : LevelProof.Shaped s i l p := by
  refine ⟨h.folds.rounds.trans hk, h.folds.forms, h.folds.nonces.trans hk, ?_,
    h.batch, h.message.1, h.message.2, h.position, fun _ => h.width⟩
  intro j hj
  rw [getElem!_pos _ _ (by omega)]
  exact h.folds.nonce j (by omega)

/-- Turn a checked word into a nonce and its exact eight-byte encoding. -/
theorem nonce_word {b : ByteArray} {i bits : Nat} (hp : bits ≠ 0) (hf : i+8 ≤ b.size)
    (hn : Stream.nonceFailure i (readLE b i 8) bits = none) :
    NonceOk bits (some (readLE b i 8).toUInt32) ∧
    Segment b i (i+8) (Wire.nonceBytes bits (some (readLE b i 8).toUInt32)) := by
  simp [Stream.nonceFailure] at hn
  have he : (readLE b i 8).toUInt32.toNat = readLE b i 8 := UInt32.toNat_ofNat_of_lt' hn.2
  have bound := he.symm ▸ hn.1
  rw [Wire.nonceBytes, ite_eq_left ⟨hp, bound⟩]
  exact ⟨⟨Nat.pos_of_ne_zero hp, bound⟩, word_segment.mpr ⟨rfl, hf, he.symm⟩⟩

end BinaryJoltQed.Verifier.Whir.Codec
