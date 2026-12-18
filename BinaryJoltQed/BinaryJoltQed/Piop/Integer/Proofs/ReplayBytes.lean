import BinaryJoltQed.Piop.Integer.Defs.Replay

/-!
# Byte streams for the prime sampler and the modular front

The two squeeze widths use the same little-endian round trip. Each successful squeeze
determines the consumed bytes uniquely and preserves the remaining stream.
-/

namespace BinaryJoltQed.Piop.Integer

/-- Successful replay of a bind splits at the intermediate byte stream. -/
theorem replay_bind_ok_iff {α β : Type} {first : Replay α} {next : α → Replay β}
    {stream unused : List (Fin 256)} {result : β} :
    (first >>= next).run stream = .ok (result, unused) ↔
      ∃ value rest, first.run stream = .ok (value, rest) ∧
        (next value).run rest = .ok (result, unused) := by
  rw [StateT.run_bind]
  constructor
  · intro accepted
    cases step : first.run stream with
    | error => rw [step] at accepted; cases accepted
    | ok pair =>
      rw [step] at accepted
      exact ⟨pair.1, pair.2, rfl, accepted⟩
  · rintro ⟨value, rest, step, accepted⟩
    rw [step]
    exact accepted

/-- Encoding starts with the low byte and continues with the quotient by 256. -/
private theorem encode_succ (width value : ℕ) :
    encodeLittleEndian (width + 1) value =
      Fin.ofNat 256 value :: encodeLittleEndian width (value / 256) := by
  simp only [encodeLittleEndian, List.ofFn_succ, Fin.val_zero, pow_zero, Nat.div_one,
    Fin.val_succ, pow_succ', Nat.div_div_eq_div_mul]

/-- The low byte contributes the units digit of the decoded integer. -/
private theorem littleEndian_cons (byte : Fin 256) (bytes : List (Fin 256)) :
    littleEndian (byte :: bytes) = byte.val + 256 * littleEndian bytes := rfl

/-- Decoding recovers every integer that fits in the specified number of bytes. -/
private theorem decode_encode (width value : ℕ) (fits : value < 256 ^ width) :
    littleEndian (encodeLittleEndian width value) = value := by
  induction width generalizing value with
  | zero =>
    have : value = 0 := Nat.eq_zero_of_le_zero (Nat.le_of_lt_succ fits)
    subst value
    rfl
  | succ width ih =>
    have smaller : value / 256 < 256 ^ width :=
      (Nat.div_lt_iff_lt_mul (by decide : 0 < 256)).mpr (by rwa [pow_succ] at fits)
    rw [encode_succ, littleEndian_cons, ih _ smaller, Fin.val_ofNat, Nat.mod_add_div]

/-- Re-encoding at the original width recovers even the high zero bytes. -/
private theorem encode_decode (bytes : List (Fin 256)) :
    littleEndian bytes < 256 ^ bytes.length ∧
      encodeLittleEndian bytes.length (littleEndian bytes) = bytes := by
  induction bytes with
  | nil => exact ⟨by decide, rfl⟩
  | cons byte bytes ih =>
    rw [List.length_cons, littleEndian_cons, pow_succ', encode_succ]
    constructor
    · have := byte.isLt
      omega
    · have low : Fin.ofNat 256 (byte.val + 256 * littleEndian bytes) = byte := by
        apply Fin.ext
        rw [Fin.val_ofNat, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt byte.isLt]
      rw [low, Nat.add_mul_div_left _ _ (by decide : 0 < 256), Nat.div_eq_of_lt byte.isLt,
        zero_add, ih.2]

/-- A fixed-width squeeze returns the unique word represented by the next block of bytes. -/
private theorem squeeze_draw_ok (width bound : ℕ) [NeZero bound] (size : bound = 256 ^ width)
    (stream : List (Fin 256)) (draw : Fin bound) (rest : List (Fin 256)) :
    (do
      let bytes ← squeezeBytes width
      pure (Fin.ofNat bound (littleEndian bytes)) : Replay (Fin bound)).run stream =
        .ok (draw, rest) ↔ stream = encodeLittleEndian width draw.val ++ rest := by
  simp only [squeezeBytes, StateT.run_bind, StateT.run_get, pure_bind]
  constructor
  · intro accepted
    split at accepted <;> [rename_i fits; cases accepted]
    cases accepted
    have len : (stream.take width).length = width := by simp [fits]
    obtain ⟨small, roundTrip⟩ := encode_decode (stream.take width)
    rw [len] at small roundTrip
    rw [Fin.val_ofNat, Nat.mod_eq_of_lt (small.trans_eq size.symm), roundTrip,
      List.take_append_drop]
  · intro encoded
    have len : (encodeLittleEndian width draw.val).length = width := by
      simp [encodeLittleEndian]
    have fits : width ≤ stream.length := by rw [encoded, List.length_append, len]; omega
    rw [ite_eq_left fits]
    change (Except.ok (Fin.ofNat bound (littleEndian (stream.take width)), stream.drop width) :
      Except ReplayFailure _) = .ok (draw, rest)
    rw [encoded, List.take_left' len, List.drop_left' len,
      decode_encode _ _ (draw.isLt.trans_eq size)]
    have recover : Fin.ofNat bound draw.val = draw := Fin.ext (Nat.mod_eq_of_lt draw.isLt)
    rw [recover]

-- The forty-byte width gives the bound 2^320 for a wide draw.
set_option exponentiation.threshold 320 in
/-- A vector squeeze consumes its forty-byte words in increasing coordinate order.
`crates/binary-jolt-verifier/src/bitz/piop/verify.rs::run` -/
theorem squeezeWideVector_ok (n : ℕ) (stream : List (Fin 256)) (v : Fin n → WideDraw)
    (rest : List (Fin 256)) :
    (squeezeWideVector n).run stream = .ok (v, rest) ↔
      stream = encodeWideDraws (List.ofFn v) ++ rest := by
  induction n generalizing stream with
  | zero =>
    have empty : v = Fin.elim0 := funext fun i => Fin.elim0 i
    subst v
    exact ⟨fun h => by cases h; rfl, fun h => by cases h; rfl⟩
  | succ n ih =>
    rw [squeezeWideVector, replay_bind_ok_iff]
    constructor
    · rintro ⟨first, remaining, head, tail⟩
      obtain ⟨suffix, last, draws, returned⟩ := replay_bind_ok_iff.mp tail
      cases returned
      have bytes := (squeeze_draw_ok 40 (2 ^ 320) rfl stream first remaining).mp head
      rw [bytes, (ih _ _).mp draws]
      simp only [List.ofFn_succ, Fin.cons_zero, Fin.cons_succ, encodeWideDraws,
        List.flatMap_cons, List.append_assoc]
    · intro encoded
      refine ⟨v 0, encodeWideDraws (List.ofFn (Fin.tail v)) ++ rest,
        (squeeze_draw_ok 40 (2 ^ 320) rfl _ _ _).mpr ?_,
        replay_bind_ok_iff.mpr ⟨Fin.tail v, rest, (ih _ _).mpr rfl, ?_⟩⟩
      · simp only [encoded, List.ofFn_succ, encodeWideDraws, List.flatMap_cons, List.append_assoc]
        rfl
      · rw [Fin.cons_self_tail]
        rfl

set_option exponentiation.threshold 320 in
/-- An accepted sequence of modular rounds checks both residues of every round and
consumes the forty-byte challenges in order. These conditions also suffice for acceptance.
`crates/binary-jolt-verifier/src/bitz/piop/rounds.rs::reduce_stream` -/
theorem replayRoundDraws_ok (prime : ℕ) (name : ReplayFailure) (n : ℕ) (words : Fin n → Word × Word)
    (gate : Fin n → Bool) (stream : List (Fin 256)) (v : Fin n → WideDraw) (rest : List (Fin 256)) :
    (replayRoundDraws prime name n words gate).run stream = .ok (v, rest) ↔
      (∀ i, (decodeWord prime (words i).1).isSome ∧ (decodeWord prime (words i).2).isSome ∧ gate i = true) ∧
      stream = encodeWideDraws (List.ofFn v) ++ rest := by
  induction n generalizing stream with
  | zero =>
    rw [and_iff_right (fun i => Fin.elim0 i)]
    exact squeezeWideVector_ok 0 stream v rest
  | succ n ih =>
    rw [replayRoundDraws, Fin.forall_fin_succ]
    unfold checkReplay
    split
    · rename_i valid
      rw [and_iff_right valid, pure_bind, replay_bind_ok_iff]
      constructor
      · rintro ⟨first, remaining, head, tail⟩
        obtain ⟨suffix, last, draws, returned⟩ := replay_bind_ok_iff.mp tail
        cases returned
        obtain ⟨checked, encoded⟩ := (ih _ _ _ _).mp draws
        refine ⟨checked, ?_⟩
        rw [(squeeze_draw_ok 40 (2 ^ 320) rfl stream first remaining).mp head, encoded]
        simp only [List.ofFn_succ, Fin.cons_zero, Fin.cons_succ, encodeWideDraws,
          List.flatMap_cons, List.append_assoc]
      · rintro ⟨checked, encoded⟩
        refine ⟨v 0, encodeWideDraws (List.ofFn (Fin.tail v)) ++ rest,
          (squeeze_draw_ok 40 (2 ^ 320) rfl _ _ _).mpr ?_,
          replay_bind_ok_iff.mpr ⟨Fin.tail v, rest, (ih _ _ _ _).mpr ⟨checked, rfl⟩, ?_⟩⟩
        · simp only [encoded, List.ofFn_succ, encodeWideDraws, List.flatMap_cons, List.append_assoc]
          rfl
        · rw [Fin.cons_self_tail]
          rfl
    · rename_i invalid
      exact ⟨fun h => (nomatch h), fun h => (invalid h.1.1).elim⟩

/-- A list of raw squeezes consumes exactly one sixteen-byte block per entry. -/
theorem squeezeRawDraws_ok (n : ℕ) (stream : List (Fin 256)) (ds : List (Fin (2 ^ 128)))
    (rest : List (Fin 256)) :
    ((List.range n).mapM fun _ => squeezeRawDraw).run stream = .ok (ds, rest) ↔
      ds.length = n ∧ stream = encodeRawDraws ds ++ rest := by
  induction n generalizing stream ds with
  | zero =>
    cases ds with
    | nil => exact ⟨fun h => by cases h; exact ⟨rfl, rfl⟩, fun h => by rw [h.2]; rfl⟩
    | cons =>
      constructor
      · intro h
        cases h
      · intro h
        cases h.1
  | succ n ih =>
    rw [List.range_succ_eq_map, List.mapM_cons]
    simp only [List.mapM_map, Function.comp_def]
    rw [replay_bind_ok_iff]
    constructor
    · rintro ⟨first, remaining, head, tail⟩
      obtain ⟨suffix, last, draws, returned⟩ := replay_bind_ok_iff.mp tail
      cases returned
      obtain ⟨len, bytes⟩ := (ih _ _).mp draws
      refine ⟨congrArg Nat.succ len, ?_⟩
      rw [(squeeze_draw_ok 16 (2 ^ 128) rfl stream first remaining).mp head, bytes]
      simp only [encodeRawDraws, List.flatMap_cons, List.append_assoc]
    · rintro ⟨len, encoded⟩
      cases ds with
      | nil => cases len
      | cons first suffix =>
        refine ⟨first, encodeRawDraws suffix ++ rest, (squeeze_draw_ok 16 (2 ^ 128) rfl _ _ _).mpr ?_,
          replay_bind_ok_iff.mpr ⟨suffix, rest, (ih _ _).mpr ⟨Nat.succ.inj len, rfl⟩, rfl⟩⟩
        rw [encoded]
        simp only [encodeRawDraws, List.flatMap_cons, List.append_assoc]

/-- Indexing the provisional sampler tape recovers each complete encoded raw draw. -/
theorem rawDrawsOfStream_encode (ds : List (Fin (2 ^ 128))) (rest : List (Fin 256))
    (i : Fin rawDrawCap) (hi : i.val < ds.length) :
    rawDrawsOfStream (encodeRawDraws ds ++ rest) i = ds[i.val] := by
  have block (j : ℕ) (hj : j < ds.length) :
      ((encodeRawDraws ds ++ rest).drop (16 * j)).take 16 = encodeLittleEndian 16 ds[j].val := by
    clear hi
    induction ds generalizing j with
    | nil => cases hj
    | cons draw ds ih =>
      have len : (encodeLittleEndian 16 draw.val).length = 16 := by simp [encodeLittleEndian]
      have split : encodeRawDraws (draw :: ds) ++ rest =
          encodeLittleEndian 16 draw.val ++ (encodeRawDraws ds ++ rest) := by
        simp only [encodeRawDraws, List.flatMap_cons, List.append_assoc]
      rw [split]
      cases j with
      | zero => simp only [Nat.mul_zero, List.drop_zero, List.take_left' len, List.getElem_cons_zero]
      | succ j =>
        rw [Nat.mul_succ, Nat.add_comm, ← List.drop_drop, List.drop_left' len]
        exact ih j (Nat.lt_of_succ_lt_succ hj)
  unfold rawDrawsOfStream
  apply Fin.ext
  rw [block _ hi, decode_encode 16 _ ds[i.val].isLt, Fin.val_ofNat, Nat.mod_eq_of_lt ds[i.val].isLt]

end BinaryJoltQed.Piop.Integer
