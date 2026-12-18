import VCVio.Algorithms.Keccak

/-!
# The Keccak overwrite duplex

The transcript sponge of the binary verifier: `Duplex` is the overwrite duplex `LaneKeccak` of
`crates/binary-jolt-transcript` (`crates/binary-jolt-transcript/src/lane.rs::LaneKeccak`,
`crates/binary-jolt-transcript/src/lane.rs::LaneKeccak::absorb`,
`crates/binary-jolt-transcript/src/lane.rs::LaneKeccak::squeeze`), on VCVio's Keccak-f[1600]
(`VCVio.Algorithms.Keccak.f1600`).

The state is 25 `u64` lanes, an absorb cursor and a squeeze cursor, each in $[0, 128]$. The rate
is 128 bytes (16 lanes) and the capacity 72 bytes. Rate byte $i$ is byte $i \bmod 8$,
little-endian, of lane $\lfloor i/8 \rfloor$. The initial state has zero lanes, absorb cursor 0
and squeeze cursor 128 (`lane.rs::default`).

- **Absorb** (`lane.rs::LaneKeccak::absorb`). An empty input changes nothing. Otherwise the squeeze
  cursor becomes 128; then, for each input byte, if the absorb cursor is 128 the state is permuted
  and the cursor set to 0, and the byte overwrites the rate byte at the cursor, which advances.
- **Squeeze** (`lane.rs::LaneKeccak::squeeze`). A request for zero bytes changes nothing. Otherwise
  the absorb cursor becomes 0; then, for each output byte, if the squeeze cursor is 128 the state is
  permuted and the cursor set to 0, and the rate byte at the cursor is output.

Rust copies whole spans between permutations; doing it one byte at a time with the same cursor
test before each byte gives the same state, because the permutation fires only when the cursor
is full and a byte remains.
-/

namespace BinaryJoltQed.Verifier.Transcript

/-- The rate in bytes, `LANE_RATE_BYTES`
(`crates/binary-jolt-transcript/src/lane.rs::LANE_RATE_BYTES`). -/
def rateBytes : Nat := 128

/-- The duplex state: 25 lanes and two cursors, each at most `rateBytes`. -/
structure Duplex where
  /-- The 25 Keccak lanes, in VCVio's order `x + 5 * y`. -/
  lanes : Array UInt64
  /-- The absorb cursor: the next rate byte an absorb writes. -/
  absorbed : Nat
  /-- The squeeze cursor: the next rate byte a squeeze reads. -/
  squeezed : Nat
  /-- There are 25 lanes. -/
  lanes_size : lanes.size = 25
  /-- The absorb cursor is within the rate. -/
  absorbed_le : absorbed ≤ rateBytes
  /-- The squeeze cursor is within the rate. -/
  squeezed_le : squeezed ≤ rateBytes

namespace Duplex

/-- Two states are equal when their lanes and cursors are. -/
instance : BEq Duplex :=
  ⟨fun a b => a.lanes == b.lanes && a.absorbed == b.absorbed && a.squeezed == b.squeezed⟩

instance : Repr Duplex := ⟨fun d n => reprPrec (d.lanes, d.absorbed, d.squeezed) n⟩

/-- The default state: zero lanes, absorb cursor 0, squeeze cursor 128. -/
def empty : Duplex := ⟨Array.replicate 25 0, 0, rateBytes, by simp, by decide, by decide⟩

instance : Inhabited Duplex := ⟨empty⟩

/-- Byte `i` of the state, little-endian within each lane. -/
def stateByte (lanes : Array UInt64) (i : Nat) : UInt8 :=
  ((lanes[i / 8]! >>> ((i % 8) * 8).toUInt64) &&& 0xFF).toUInt8

/-- Overwrite byte `i` of the state with `b`. -/
def setStateByte (lanes : Array UInt64) (i : Nat) (b : UInt8) : Array UInt64 :=
  let shift := ((i % 8) * 8).toUInt64
  let word := lanes[i / 8]!
  lanes.set! (i / 8) ((word &&& ~~~((0xFF : UInt64) <<< shift)) ||| (b.toUInt64 <<< shift))

/-- The 200 state bytes, lane by lane, little-endian. -/
def bytes (d : Duplex) : ByteArray :=
  ⟨(Array.range 200).map (stateByte d.lanes)⟩

/-- The permutation keeps 25 lanes. -/
theorem size_f1600 (lanes : Array UInt64) (h : lanes.size = 25) :
    (VCVio.Algorithms.Keccak.f1600 lanes).size = 25 := by
  unfold VCVio.Algorithms.Keccak.f1600
  induction List.range 24 generalizing lanes with
  | nil => exact h
  | cons r rs ih =>
    rw [List.foldl_cons]
    exact ih _ (by simp [VCVio.Algorithms.Keccak.round])

/-- Overwriting a state byte keeps the lane count. -/
theorem size_setStateByte (lanes : Array UInt64) (i : Nat) (b : UInt8) :
    (setStateByte lanes i b).size = lanes.size := by
  simp [setStateByte]

/-- Absorb `n` bytes of `input` starting at index `i`, with the lanes and absorb cursor. -/
def absorbLoop (input : ByteArray) : Nat → Nat → Array UInt64 → Nat → Array UInt64 × Nat
  | 0, _, lanes, pos => (lanes, pos)
  | n + 1, i, lanes, pos =>
    if pos = rateBytes then
      absorbLoop input n (i + 1) (setStateByte (VCVio.Algorithms.Keccak.f1600 lanes) 0 input[i]!) 1
    else absorbLoop input n (i + 1) (setStateByte lanes pos input[i]!) (pos + 1)

/-- The absorb loop keeps 25 lanes and a cursor at most `rateBytes`. -/
theorem absorbLoop_wf (input : ByteArray) (n i : Nat) (lanes : Array UInt64) (pos : Nat)
    (hl : lanes.size = 25) (hp : pos ≤ rateBytes) :
    (absorbLoop input n i lanes pos).1.size = 25 ∧ (absorbLoop input n i lanes pos).2 ≤ rateBytes := by
  induction n generalizing i lanes pos with
  | zero => exact ⟨hl, hp⟩
  | succ n ih =>
    simp only [absorbLoop]
    split
    · exact ih _ _ _ (by rw [size_setStateByte, size_f1600 _ hl]) (by decide)
    · exact ih _ _ _ (by rw [size_setStateByte, hl]) (by omega)

/-- Overwrite absorb (`crates/binary-jolt-transcript/src/lane.rs::LaneKeccak::absorb`). -/
def absorb (d : Duplex) (input : ByteArray) : Duplex :=
  if input.size = 0 then d
  else
    let r := absorbLoop input input.size 0 d.lanes d.absorbed
    have h := absorbLoop_wf input input.size 0 d.lanes d.absorbed d.lanes_size d.absorbed_le
    ⟨r.1, r.2, rateBytes, h.1, h.2, Nat.le_refl _⟩

/-- Squeeze `n` bytes into `out`, with the lanes and squeeze cursor. -/
def squeezeLoop : Nat → Array UInt64 → Nat → ByteArray → Array UInt64 × Nat × ByteArray
  | 0, lanes, pos, out => (lanes, pos, out)
  | n + 1, lanes, pos, out =>
    if pos = rateBytes then
      let lanes := VCVio.Algorithms.Keccak.f1600 lanes
      squeezeLoop n lanes 1 (out.push (stateByte lanes 0))
    else squeezeLoop n lanes (pos + 1) (out.push (stateByte lanes pos))

/-- The squeeze loop keeps 25 lanes and a cursor at most `rateBytes`. -/
theorem squeezeLoop_wf (n : Nat) (lanes : Array UInt64) (pos : Nat) (out : ByteArray)
    (hl : lanes.size = 25) (hp : pos ≤ rateBytes) :
    (squeezeLoop n lanes pos out).1.size = 25 ∧ (squeezeLoop n lanes pos out).2.1 ≤ rateBytes := by
  induction n generalizing lanes pos out with
  | zero => exact ⟨hl, hp⟩
  | succ n ih =>
    simp only [squeezeLoop]
    split
    · exact ih _ _ _ (size_f1600 _ hl) (by decide)
    · exact ih _ _ _ hl (by omega)

/-- Squeeze `n` bytes (`crates/binary-jolt-transcript/src/lane.rs::LaneKeccak::squeeze`): the bytes
and the next state. -/
def squeeze (d : Duplex) (n : Nat) : ByteArray × Duplex :=
  if n = 0 then (ByteArray.empty, d)
  else
    let r := squeezeLoop n d.lanes d.squeezed (ByteArray.emptyWithCapacity n)
    have h := squeezeLoop_wf n d.lanes d.squeezed (ByteArray.emptyWithCapacity n) d.lanes_size
      d.squeezed_le
    (r.2.2, ⟨r.1, 0, r.2.1, h.1, Nat.zero_le _, h.2⟩)

/-- `DuplexSpongeInit::init` (`crates/binary-jolt-transcript/src/lane.rs::init`): the default
state with the 32-byte session id absorbed. -/
def init (sessionId : ByteArray) : Duplex := empty.absorb sessionId

theorem squeezeLoop_size (n : Nat) (lanes : Array UInt64) (pos : Nat) (out : ByteArray) :
    (squeezeLoop n lanes pos out).2.2.size = out.size + n := by
  induction n generalizing lanes pos out with
  | zero => rfl
  | succ n ih =>
    simp only [squeezeLoop]
    split <;> (rw [ih]; simp [ByteArray.size_push]; omega)

/-- A squeeze of `n` bytes returns `n` bytes. -/
theorem squeeze_size (d : Duplex) (n : Nat) : (d.squeeze n).1.size = n := by
  unfold squeeze
  split
  · simp_all
  · rw [squeezeLoop_size]
    have : (ByteArray.emptyWithCapacity n).size = 0 := rfl
    omega

end Duplex

end BinaryJoltQed.Verifier.Transcript
