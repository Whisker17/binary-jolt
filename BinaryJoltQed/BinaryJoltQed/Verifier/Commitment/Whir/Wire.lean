import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Wire
import BinaryJoltQed.Verifier.Commitment.Whir.Spec.Shape
import BinaryJoltQed.Verifier.Commitment.Whir.Counted

/-!
# WHIR standalone codec theorems

This module states that the standalone WHIR codecs are canonical. The opening reader inverts the
writer on openings that name the reader's parameter set and have the wire shape of its trace
schedule (`Opening.WireShaped`). The commitment reader inverts the writer on commitments whose set
has a trace schedule at the geometry and that hold its number of samples. Every byte string a
reader accepts is the writer's output, and a reader rejects exactly the byte strings that no
such value encodes to. The typed opening reader fails with the first pass's error. The second
pass never fails. The codecs check no proof of work and no root. The planned transcript walk is to
prove `Accepts.wire`, which will show that an accepted opening is `Opening.WireShaped`.

## Main results

* `readOpening_write`: the opening reader recovers every wire-shaped opening from its bytes.
* `writeOpening_read`: every opening the reader accepts is wire-shaped and encodes to the bytes
  it was read from.
* `readCommitment_write`: the commitment reader recovers every commitment with a trace schedule
  and the right sample count.
* `writeCommitment_read`: every commitment the reader accepts encodes to the bytes it was read
  from, and has a trace schedule and the right sample count.
* `readOpening_eq_none_iff`, `readCommitment_eq_none_iff`: each reader rejects exactly the bytes
  that no admissible value encodes to.
* `Wire.decode_eq_error_iff`: the typed opening reader fails with the first pass's error.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript Codec

/-- The opening reader inverts the writer. Let `schedule` be the trace schedule of `parameters`
at `geometry`, and let `proof` name that set and have the wire shape of `schedule`. Then reading
the bytes that `writeOpening` produces gives back `proof`.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof::decode`,
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof::write_with_schedule` -/
theorem readOpening_write {parameters : UInt8} {geometry : BitsGeometry} {schedule : Schedule}
    {proof : Opening} (hLookup : publicTrace parameters geometry = some schedule)
    (hParameters : proof.parameters = parameters) (hShape : proof.WireShaped schedule) :
    readOpening parameters geometry (writeOpening schedule proof) = some proof := by
  have hx := section_of_shape (publicTrace_valid hLookup).1 hParameters hShape
  rw [readOpening, hLookup, Option.bind_some, decodeOpening, decode_section hx]
  rfl

/-- The opening reader accepts only canonical bytes. If it reads `proof` from `bytes`, then the
set and geometry have a trace schedule, and `proof` names that set. The proof also has the
schedule's wire shape, and writing it under that schedule gives back `bytes`.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof::first_pass`,
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof::decode` -/
theorem writeOpening_read {parameters : UInt8} {geometry : BitsGeometry} {bytes : ByteArray}
    {proof : Opening} (hRead : readOpening parameters geometry bytes = some proof) :
    ∃ schedule, publicTrace parameters geometry = some schedule ∧
      proof.parameters = parameters ∧ proof.WireShaped schedule ∧
      writeOpening schedule proof = bytes := by
  unfold readOpening at hRead
  obtain ⟨s, hs, ok⟩ := Option.bind_eq_some_iff.mp hRead
  have first : Wire.firstPass s bytes = .ok () := by
    cases hf : Wire.firstPass s bytes with
    | ok u => cases u; rfl
    | error e =>
      simp [decodeOpening, Wire.decode, hf, Bind.bind, Except.bind, Except.toOption] at ok
  obtain ⟨x, hx, shape, hw⟩ := parse_of_first parameters first
  simp [decodeOpening, Wire.decode, first, Bind.bind, Except.bind, hx, Except.toOption] at ok
  subst proof
  exact ⟨s, hs, shape.parameters, shape.shaped (publicTrace_valid hs).1, hw⟩

/-- The optional marker before a standalone commitment. -/
private def marker (p : UInt8) : ByteArray :=
  if p = 1 then .empty else ⟨#[0xff, p]⟩

/-- The marker is canonical, including when the bare root starts with a marker byte. -/
private theorem marker_of_prefix {b : ByteArray} {base : Schedule} {p : UInt8} {i : Nat}
    (h : parameterPrefix b base = some (p, i)) : Segment b 0 i (marker p) := by
  unfold parameterPrefix at h
  split at h
  · cases h
    exact Segment.empty (Nat.zero_le _)
  · by_cases h0 : b[0]? = some 0xff
    case neg => simp [h0, guard] at h
    simp only [h0, beq_self_eq_true, guard, ite_true, pure_bind] at h
    obtain ⟨q, h1, rest⟩ := Option.bind_eq_some_iff.mp h
    by_cases good : 2 ≤ q ∧ q ≤ 6
    case neg => simp [good] at rest
    simp [good.1, good.2] at rest
    obtain ⟨eqp, rfl⟩ := rest
    subst p
    obtain ⟨hs, eq⟩ := getElem?_eq_some_iff.mp h1
    have hp : q ≠ 1 := by
      intro hq
      have lo := good.1
      rw [hq] at lo
      exact (by decide : ¬ (2 : UInt8) ≤ 1) lo
    have hf : b[0]'(by omega) = 0xff := (getElem?_eq_some_iff.mp h0).choose_spec
    refine ⟨by omega, by omega, ?_⟩
    rw [marker, ite_eq_right hp, ByteArray.extract_add_two (by omega : 0+2 ≤ b.size), hf, eq]
    rfl

/-- On a complete commitment, the two-byte marker distinguishes the two length classes. -/
private theorem prefix_of_marker {b : ByteArray} {p : UInt8} {g : BitsGeometry}
    {base s : Schedule} {i : Nat} (hb : publicTrace 1 g = some base)
    (hs : publicTrace p g = some s) (h : Segment b 0 i (marker p))
    (hlen : b.size = i + 32 + 16*s.commitSamples) : parameterPrefix b base = some (p, i) := by
  have hi := h.size
  by_cases hp : p = 1
  · subst p
    rw [hb] at hs
    cases hs
    have hz : i = 0 := hi.symm
    rw [hz] at hlen ⊢
    simp [parameterPrefix, hlen]
  · rw [marker, ite_eq_right hp] at h hi
    have ht : i = 2 := hi.symm
    rw [ht] at hlen ⊢
    have h0 : b[0]! = 0xff := h.get 0 (Nat.zero_lt_succ 1)
    have h1 : b[1]! = p := h.get 1 (Nat.lt_succ_self 1)
    rw [getElem!_pos _ _ (by omega)] at h0
    rw [getElem!_pos _ _ (by omega)] at h1
    obtain ⟨_, _, lo, high⟩ := publicTrace_valid hs
    have low : 2 ≤ p := by
      have positive : 1 ≤ p.toNat := lo
      have other : p.toNat ≠ 1 := fun he => hp (UInt8.toNat_inj.mp he)
      change 2 ≤ p.toNat
      omega
    have ne : b.size ≠ 32 + 16 * base.commitSamples := by omega
    simp [parameterPrefix, ne, getElem?_pos, show 0 < b.size by omega, show 1 < b.size by omega,
      h0, h1, low, high, guard]

/-- Expose the two fixed-width reads once the schedule and length checks succeed. -/
private theorem commitment_reads {g : BitsGeometry} {b : ByteArray} {base s : Schedule}
    {p : UInt8} {i : Nat} (hb : publicTrace 1 g = some base)
    (hp : parameterPrefix b base = some (p, i)) (hs : publicTrace p g = some s)
    (hlen : b.size = i + 32 + 16*s.commitSamples) :
    readCommitment g b = some ⟨p, rootAt b i, Stream.fieldsAt b (i+32) s.commitSamples⟩ := by
  simp only [readCommitment, hb, hp, hs, Option.bind_some, Option.bind_eq_bind,
    dite_eq_left hlen, Option.pure_def]
  exact congrArg (fun d => some (Commitment.mk p d (Stream.fieldsAt b (i+32) s.commitSamples)))
    (root_eq b i (by omega))

/-- The commitment reader inverts the writer. Suppose the commitment's set has a trace schedule
at `geometry`, and the commitment holds that schedule's number of samples. Then reading its bytes
gives it back.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirCommitment::read_for` -/
theorem readCommitment_write {geometry : BitsGeometry} {schedule : Schedule}
    {commitment : Commitment}
    (hLookup : publicTrace commitment.parameters geometry = some schedule)
    (hSamples : commitment.samples.size = schedule.commitSamples) :
    readCommitment geometry (writeCommitment commitment) = some commitment := by
  have bounds : 1 ≤ geometry.logRows ∧ geometry.logRows ≤ 32 := by
    unfold publicTrace at hLookup
    split at hLookup
    · rename_i h; exact h.2.2
    · contradiction
  obtain ⟨base, hb⟩ := publicTrace_exists (parameterSet := 1) (by decide) bounds
  let b := writeCommitment commitment
  have whole : Segment b 0 b.size (marker commitment.parameters ++
      (Msg.digest commitment.root).encode ++ (Msg.fields commitment.samples).encode) :=
    Segment.whole b
  obtain ⟨j, before, samples⟩ := whole.split
  obtain ⟨i, hm, root⟩ := before.split
  obtain ⟨rfl, _, hr⟩ := root_segment.mp root
  obtain ⟨hlen, _, hx⟩ := fields_segment.mp samples
  rw [hSamples] at hlen hx
  have hp := prefix_of_marker hb hLookup hm hlen
  rw [commitment_reads hb hp hLookup hlen, hr, hx]

/-- The commitment reader accepts only canonical bytes. If it reads `commitment` from `bytes`,
then writing `commitment` gives back `bytes`. The commitment's set also has a trace schedule at
`geometry`, and the commitment holds that schedule's number of samples.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirCommitment::read_for` -/
theorem writeCommitment_read {geometry : BitsGeometry} {bytes : ByteArray}
    {commitment : Commitment} (hRead : readCommitment geometry bytes = some commitment) :
    writeCommitment commitment = bytes ∧
      ∃ schedule, publicTrace commitment.parameters geometry = some schedule ∧
        commitment.samples.size = schedule.commitSamples := by
  have success := hRead
  unfold readCommitment at success
  obtain ⟨base, hb, rest⟩ := Option.bind_eq_some_iff.mp success
  obtain ⟨⟨p, i⟩, hp, rest⟩ := Option.bind_eq_some_iff.mp rest
  obtain ⟨s, hs, rest⟩ := Option.bind_eq_some_iff.mp rest
  split at rest
  · rename_i hlen
    rw [commitment_reads hb hp hs hlen] at hRead
    cases hRead
    have hv : (Stream.fieldsAt bytes (i+32) s.commitSamples).size = s.commitSamples := by
      simp [Stream.fieldsAt]
    refine ⟨?_, s, hs, hv⟩
    have root := (root_segment (b := bytes) (i := i) (j := i+32) (x := rootAt bytes i)).mpr
      ⟨rfl, by omega, rfl⟩
    have samples := (fields_segment (b := bytes) (i := i+32) (j := bytes.size)
      (xs := Stream.fieldsAt bytes (i+32) s.commitSamples)).mpr (by rw [hv]; exact ⟨hlen, le_rfl, rfl⟩)
    exact (((marker_of_prefix hp).append root).append samples).bytes.trans
      ByteArray.extract_zero_size
  · contradiction

/-- The opening reader rejects exactly the bytes that no admissible opening encodes to. Either
the set and geometry have no trace schedule, or no opening with that schedule's wire shape
writes `bytes`.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof::read_with_parameters` -/
theorem readOpening_eq_none_iff {parameters : UInt8} {geometry : BitsGeometry}
    {bytes : ByteArray} :
    readOpening parameters geometry bytes = none ↔
      ∀ schedule, publicTrace parameters geometry = some schedule →
        ∀ proof : Opening, proof.WireShaped schedule → writeOpening schedule proof ≠ bytes := by
  constructor
  · intro h s hs p shape hw
    let q := { p with parameters := parameters }
    have hq : q.WireShaped s := by
      exact ⟨⟨shape.shape.levels, shape.shape.bridgeNonce, shape.shape.level, shape.shape.closing,
        shape.shape.closingForms, shape.shape.closingNonces, shape.shape.closingNonce⟩,
        shape.fits, shape.width, shape.counts⟩
    have ok := readOpening_write (proof := q) hs rfl hq
    rw [show writeOpening s q = bytes from hw, h] at ok
    contradiction
  · intro h
    cases hr : readOpening parameters geometry bytes with
    | none => rfl
    | some p =>
      obtain ⟨s, hs, _, shape, hw⟩ := writeOpening_read hr
      exact (h s hs p shape hw).elim

/-- The commitment reader rejects exactly the bytes that no admissible commitment encodes to.
An admissible commitment has a set with a trace schedule at `geometry` and holds that
schedule's number of samples.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirCommitment::read_for` -/
theorem readCommitment_eq_none_iff {geometry : BitsGeometry} {bytes : ByteArray} :
    readCommitment geometry bytes = none ↔
      ∀ (commitment : Commitment) (schedule : Schedule),
        publicTrace commitment.parameters geometry = some schedule →
        commitment.samples.size = schedule.commitSamples →
        writeCommitment commitment ≠ bytes := by
  constructor
  · intro h c s hs hn hw
    have ok := readCommitment_write hs hn
    rw [hw, h] at ok
    contradiction
  · intro h
    cases hr : readCommitment geometry bytes with
    | none => rfl
    | some c =>
      obtain ⟨hw, s, hs, hn⟩ := writeCommitment_read hr
      exact (h c s hs hn hw).elim

/-- The typed opening reader fails with exactly the first pass's error. Once the first pass
succeeds, the second pass reads the same spans and cannot fail, as Rust allocates the proof only
after the first pass.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof::first_pass`,
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof::decode` -/
theorem Wire.decode_eq_error_iff {parameters : UInt8} {schedule : Schedule} {bytes : ByteArray}
    {error : WireError} :
    Wire.decode parameters schedule bytes = .error error ↔
      Wire.firstPass schedule bytes = .error error := by
  cases hf : Wire.firstPass schedule bytes with
  | error e => simp [Wire.decode, hf, Bind.bind, Except.bind]
  | ok u =>
    cases u
    obtain ⟨x, hx, _⟩ := parse_of_first parameters hf
    rw [Wire.decode, hf]
    change Wire.parse parameters schedule bytes = .error error ↔ _
    rw [hx]
    simp

end BinaryJoltQed.Verifier.Whir
