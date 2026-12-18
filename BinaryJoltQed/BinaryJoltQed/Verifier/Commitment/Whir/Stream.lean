import BinaryJoltQed.Verifier.Commitment.Whir.Bound
import BinaryJoltQed.Verifier.Commitment.Whir.Consumption

/-!
# WHIR stream read theorems

This module states what the production readers of `Commitment/Whir/Defs/Stream.lean` consume and
how they fail. A successful read consumes exactly the bytes of its `layout`, and the bytes it
consumed are the uncounted encoding of the value it returns. A failed read reports the first
read of the layout that the bytes cannot satisfy, at Rust's offset and with Rust's error
(`firstFailure`). The positions of each level must pass the hint check (`HintsFit`), as the
positions that the transcript walk draws do. The opening a read consumes stays within the
admitted bound (`OpeningWireBound.forSchedule`).

`whir-wire-cases` checks the layout against every read that Rust records on the stream vectors.
It checks `firstFailure` against every recorded commitment or opening read failure. The test
checks the admission bound, the end-of-stream check and the direct cursor reads separately.

## Main results

* `readCommitmentStream_ok`, `readCommitmentStream_error_iff`: the commitment read.
* `readOpeningStream_ok`, `readOpeningStream_error_iff`: the opening read.
* `totalLength_layout_le`: the opening layout stays within the admitted bound.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript Codec

/-- A successful commitment read consumes the root and the commit samples, as
`commitmentLayout` lists them, and returns the value those bytes encode.
`crates/binary-jolt-verifier/src/whir/verify.rs::WhirCommitment::read_stream` -/
theorem readCommitmentStream_ok {parameters : UInt8} {schedule : Schedule}
    {cursor next : Stream.Cursor} {commitment : Commitment}
    (hRead : readCommitmentStream parameters schedule cursor = .ok (commitment, next)) :
    next.bytes = cursor.bytes ∧
      next.offset = cursor.offset + totalLength (commitmentLayout schedule) ∧
      commitment.parameters = parameters ∧
      commitment.samples.size = schedule.commitSamples ∧
      (Msg.digest commitment.root).encode ++ (Msg.fields commitment.samples).encode =
        cursor.bytes.extract cursor.offset next.offset := by
  have spec := commitment_spec parameters schedule cursor
  rw [Ordered.wire,hRead] at spec
  obtain ⟨same,off,⟨param,samples⟩,enc,_⟩ := spec
  exact ⟨same,off,param,samples,enc⟩

/-- The commitment read fails exactly when `firstFailure` finds a failing read, and with that
read's offset and error.
`crates/binary-jolt-verifier/src/whir/verify.rs::WhirCommitment::read_stream` -/
theorem readCommitmentStream_error_iff {parameters : UInt8} {schedule : Schedule}
    {cursor : Stream.Cursor} (hOffset : cursor.offset ≤ cursor.bytes.size)
    {error : Stream.WireError} :
    readCommitmentStream parameters schedule cursor = .error error ↔
      firstFailure cursor.bytes cursor.offset (commitmentLayout schedule) = some error := by
  have spec := (commitment_spec parameters schedule).error (c := cursor)
    (e := .wire error) ⟨hOffset,by simp⟩
  simp only [Ordered.wire,StreamError.wire.injEq,exists_eq_left'] at spec
  rw [← spec]
  cases readCommitmentStream parameters schedule cursor <;> simp [Except.mapError]

/-- A successful opening read consumes exactly the reads of `layout`, and the bytes it consumed
are the uncounted encoding of the opening it returns. The opening has the schedule's shape.
Each level opens one leaf per position and carries exactly the siblings that the hint check
counts for its positions.
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::run`,
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof::write_body` -/
theorem readOpeningStream_ok {parameters : UInt8} {schedule : Schedule}
    {positions : Array (Array Nat)} {cursor next : Stream.Cursor} {proof : Opening}
    (hValid : schedule.valid) (hHints : HintsFit schedule positions)
    (hRead : readOpeningStream parameters schedule positions cursor = .ok (proof, next)) :
    next.bytes = cursor.bytes ∧
      next.offset = cursor.offset + totalLength (layout schedule positions) ∧
      writeBody schedule false proof = cursor.bytes.extract cursor.offset next.offset ∧
      proof.parameters = parameters ∧
      proof.Shaped schedule ∧
      ∀ i (hLevel : i < proof.levels.size) (hSchedule : i < schedule.levels.size),
        proof.levels[i].leaves.count = (positions[i]?.getD #[]).size ∧
          hintSiblings schedule.levels[i] (positions[i]?.getD #[]) =
            some proof.levels[i].digests.size := by
  have spec := opening_spec parameters schedule positions hHints cursor
  rw [hRead] at spec
  obtain ⟨same,off,shape,enc,_⟩ := spec
  have len : proof.levels.size = schedule.levels.size := by simpa using shape.levels.length
  have level (i : Nat) (hi : i < schedule.levels.size) :
      FromHints schedule i schedule.levels[i] (positions[i]?.getD #[])
        (proof.levels[i]'(by omega)) := by
    have h := shape.levels.atIndex i (by simpa using hi)
    rw [List.getElem_zipIdx,Nat.zero_add] at h
    exact h
  refine ⟨same,off,enc,shape.parameters,
    ⟨len,shape.bridge,?_,shape.closing.rounds,shape.closing.forms,
      shape.closing.nonces,shape.closing.nonce⟩,fun i _ hi => (level i hi).2⟩
  intro i hi
  exact (level i hi).1.shaped (Schedule.fold_count hValid (by simp [Array.getElem_mem]))

/-- The opening read fails exactly when `firstFailure` finds a failing read of `layout`, and
with that read's offset and error. With positions that pass the hint check, every failure is a
wire failure. The proof must be shorter than $2^{64}$ bytes, as every proof Rust reads is. A site
of difficulty 0 reads nothing, and `Message.failure` checks its empty span only against that
bound.
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::run`,
`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::span` -/
theorem readOpeningStream_error_iff {parameters : UInt8} {schedule : Schedule}
    {positions : Array (Array Nat)} {cursor : Stream.Cursor}
    (hHints : HintsFit schedule positions) (hOffset : cursor.offset ≤ cursor.bytes.size)
    (hSize : cursor.bytes.size < Stream.usizeBound) {error : StreamError} :
    readOpeningStream parameters schedule positions cursor = .error error ↔
      ∃ failure, error = .wire failure ∧
        firstFailure cursor.bytes cursor.offset (layout schedule positions) = some failure := by
  exact (opening_spec parameters schedule positions hHints).error ⟨hOffset,fun _ => hSize⟩

/-- With a valid schedule and positions that pass the hint check, the opening layout takes at
most the admitted bound's bytes. Each level opens at most `Wire.capacity` leaves, and a Johnson level's siblings
number at most $d$ per leaf.
`crates/binary-jolt-verifier/src/admission/wire_bound.rs::OpeningWireBound::for_schedule`,
`crates/binary-jolt-verifier/src/whir/merkle.rs::sibling_bound` -/
theorem totalLength_layout_le {schedule : Schedule} {positions : Array (Array Nat)}
    (hValid : schedule.valid) (hHints : HintsFit schedule positions) :
    totalLength (layout schedule positions) ≤ (OpeningWireBound.forSchedule schedule).bytes := by
  exact OpeningWireBound.covers_layout hValid hHints

end BinaryJoltQed.Verifier.Whir
