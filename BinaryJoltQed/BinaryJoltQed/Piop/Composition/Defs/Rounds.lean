import BinaryJoltQed.Piop.Composition.Proofs.Header

/-!
# The public order of registration, routing and memory

Each occupied straddle family adds a link to the cycle router. An M reservation
adds the gather and a shared draw for pointers and column reads, even when
every M live count is zero.

## Main definitions

* `NativeWindows.empty` orders the batches without an M reservation.
* `RecordWindows` counts the prepared inputs of registration and memory.
* `NativeWindows.registered` orders the batches after the outer report with reserved M ranks.

## Main results

The proofs are in `Proofs/EmptySchedule.lean` and `Proofs/Registration.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction Integer.Bridge Hosted Reduce.Ports Router Verifier.Transcript

/-- The native windows use the exponents of the shape. Inhabitation supplies only
the lower bounds on the two round counts.
`crates/binary-jolt-verifier/src/hosting.rs::Hosting::before_bigint_records` -/
def headerWindows (shape : Spec.Shape) (possible : Nonempty (Spec.Instance shape)) : NativeWindows :=
  ⟨shape.logT, (header_positive possible).1, headerWidths shape, (header_positive possible).2,
    shape.configuration.adv, headerPorts shape, 0, shape.placement.logSheets⟩

/-- Counts fixed before the verifier registers the outer claims.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
structure RecordWindows where
  /-- Number of coordinates of a record point, including padding. -/
  logRecords : ℕ
  /-- Number of distinct sources in the gather. -/
  sources : ℕ
  /-- Number of column reads for those sources. -/
  reads : ℕ
  /-- Number of primitive claims before gathering equal sources. -/
  endpoints : ℕ
  /-- Number of advice claims in the final family reduction. -/
  advice : ℕ
  /-- The widths of the cycle pointer digits, low first. -/
  widths : List ℕ

namespace RecordWindows

variable (records : RecordWindows)

/-- Each digit has a direct read and all but the one-bit digits have a mirror read.
`crates/binary-jolt-verifier/src/bitz/bridge/certificate.rs::PointerCertificate::reads_for_pointer` -/
def mirrors : ℕ := records.widths.length + (records.widths.filter (· != 1)).length

/-- The record member reports the direct, mirror and padding reads.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
def member : MemberShape :=
  ⟨records.logRecords, fun _ => max (records.widths.length + 1) 3,
    fun _ => lt_of_lt_of_le (by decide : 0 < 3) (le_max_right _ _), records.mirrors + 1, false⟩

/-- The pointer certificate and the column reads share one vector challenge.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::rows` -/
def preparation : Moves :=
  let pointers := records.sources + (1 + (records.logRecords + records.mirrors))
  Moves.batch (OracleProtocolSpec.message F128 fun _ =>
    OracleProtocolSpec.challenge (Fin (pointers + records.reads) → F128) OracleProtocolSpec.done)

end RecordWindows

namespace NativeWindows

variable (windows : NativeWindows)

/-- Spartan draws the equality point before batching its native and hosted claims.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream` -/
def outer (shapes : List MemberShape) : Moves :=
  Moves.batch (OracleProtocolSpec.challenge (Fin (6 + windows.cycles) → F128)
    (hostProtocolSpec (outerShape windows.cycles) shapes))

/-- Five native routers share the link openings even without a gather.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
def cyclesOnly : Moves :=
  let load := windows.ports.occupied .load
  let store := windows.ports.occupied .store
  Moves.batch (Cycles.configuredProtocolSpec windows.cycles (linkPhase windows.ports)
    (5 + (straddleFamilies load store).length)
    (CycleValues false load store × StraddleOpening load store))

/-- Without an M reservation the front, coverage and record preparation require
no messages or draws. Both router batches and all three memory batches still run.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body`,
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` -/
def empty : Moves :=
  Moves.done.followedBy <|
  (windows.outer []).followedBy <|
  Moves.done.followedBy <|
  (Moves.batch (Slots.configuredProtocolSpec [])).followedBy <|
  windows.cyclesOnly.followedBy <|
  Moves.done.followedBy <|
  windows.memory <|
  (windows.bytecode []).followedBy (windows.finish false false 0)

/-- A gather adds one member after the five native routers. It opens one value
per source and one per column read before the straddle openings.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
def cyclesWithGather (records : RecordWindows) : Moves :=
  let load := windows.ports.occupied .load
  let store := windows.ports.occupied .store
  let values := Fin (records.sources + records.reads) → F128
  Moves.batch (Cycles.configuredProtocolSpec windows.cycles (linkPhase windows.ports)
    (5 + (0 + 1) + (straddleFamilies load store).length)
    ((CycleValues true load store × Unit × values) × StraddleOpening load store))

/-- The record member precedes the occupied ports even when its window has zero
rounds. The final reduction takes the pointer claims before the advice claims and port tensors.
`crates/binary-jolt-verifier/src/hosting.rs::Hosting::before_bigint_records`,
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify`,
`crates/binary-jolt-verifier/src/verifier/reduce.rs::family_claims` -/
def withRecords (records : RecordWindows) (auxiliary : Bool) : Moves :=
  (windows.bytecode [records.member]).followedBy
    (windows.finish (if records.reads = 0 then false else true) auxiliary
      (records.mirrors + 1 + records.advice))

/-- Register the endpoint values, route the gathers and links, and prepare the
shared read before the first memory challenge.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` registers the
endpoints (`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer`) and
runs the slot reduction with the gather prefix
(`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream`).
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` then runs the
cycle reduction with the gather and the record preparation. -/
def registered (records : RecordWindows) (auxiliary : Bool) : Moves :=
  (Moves.batch (coverageProtocolSpec records.logRecords records.endpoints)).followedBy <|
  (Moves.batch (Slots.prefixedProtocolSpec (gatherShapes records.sources))).followedBy <|
  (windows.cyclesWithGather records).followedBy <|
  records.preparation.followedBy <|
  windows.memory (windows.withRecords records auxiliary)

end NativeWindows

end BinaryJoltQed.Piop.Composition
