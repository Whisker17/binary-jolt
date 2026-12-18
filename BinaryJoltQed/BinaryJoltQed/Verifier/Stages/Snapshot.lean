import BinaryJoltQed.Verifier.ProofForm
import BinaryJoltQed.Verifier.Transcript.Encode

/-!
# Continuation snapshots

A long execution may be proved as consecutive chunks, one proof each. A chunk proof receives the
RAM state at its start and hands on the RAM state at its end. Each state is a committed RAM
snapshot, a table of 256 columns separate from the execution trace, and the proof sends the
evaluations of its 256 columns at the snapshot's row point, which the RAM address point of the
memory read check fixes; these evaluations are the proof's *snapshot values*. The prover sends
them after the memory read check and before the memory value check. The continuation role fixes
which snapshots a proof has.

## Main definitions

* `Snapshot.Message`: the incoming and outgoing snapshot values of a proof in a given role.

## Main results

This module states no theorems.
-/

namespace BinaryJoltQed.Verifier.Stages.Snapshot

open Transcript

/-- The snapshot values of a proof in continuation role `role`: those of the incoming snapshot
exactly when the role receives one and those of the outgoing snapshot exactly when it hands one
on. Each is the 256 evaluations of the RAM snapshot's columns at the snapshot's row point, in
column order. A single proof has neither.
`crates/binary-jolt-verifier/src/proof/values.rs::SnapshotValues`,
`crates/binary-jolt-verifier/src/continuation.rs::requests` -/
structure Message (role : ContinuationRole) where
  /-- The incoming snapshot's values, absorbed before its eight column coordinates are drawn.
  Rust field `c_in`. -/
  incoming : When role.hasInput (Vector F128 256)
  /-- The outgoing snapshot's values, absorbed after the incoming ones and before its own eight
  column coordinates are drawn. Rust field `c_out`. -/
  outgoing : When role.hasOutput (Vector F128 256)

end BinaryJoltQed.Verifier.Stages.Snapshot
