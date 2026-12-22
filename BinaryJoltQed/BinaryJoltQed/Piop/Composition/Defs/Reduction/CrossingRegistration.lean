import BinaryJoltQed.Piop.Composition.Defs.Reduction.Prefix
import BinaryJoltQed.Spec.Proofs.Straddle.Epoch1

/-!
# Crossing registration before the slot batch

Each reserved family has one point challenge, one vector of prover values and, only
on success, one challenge of three coefficients. The continuation is inside the
message branch. A failed check therefore ends the transcript before any further draw.

* `one` runs a single family and passes the checked response to a continuation.
* `both` visits the reservations in load, store order.
* `Sample.gather` uses the same sources for the honest message and the slot products.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction Verifier Verifier.Transcript Router.Cycles
open Spec.Epoch1 (PlacedHeader)
open Straddle (Family ValueFields)
open VirtualOperands (SourceId Weight)

variable {bundle : OracleBundle} {frame : PlacedHeader} {family : Family}

/-- The table projections fixed before the first value challenge. A record pointer
in a `Join.CrossingGather` is independent of the oracle datum. -/
structure Sources (bundle : OracleBundle) where
  /-- The cycle of each record, indexed by family and rank. -/
  pointer : Family → ℕ → ℕ
  /-- Trace words indexed by cycle and bit. -/
  trace : bundle.Data → SourceId → Weight F128
  /-- The two pre-state words of each record. -/
  ram : Router.Slots.Virtual.RamSources bundle

/-- Use the placed increment bits, including the inactive part of the reservation.
The witness has a single committed view for the store increment. -/
def placedSources {admitted : Admitted} {view : Reduce.Cycles.TableView admitted bundle}
    (placed : Placement view) (sources : Sources bundle) (data : bundle.Data)
    (family : Family) : Straddle.ValueWitness F128 where
  pointer := sources.pointer family
  sources := sources.trace data
  oldWords rank lane := sources.ram.old data (Ports.PortId.ofStraddle family).familyIndex lane rank
  committed _ rank bit :=
    if placed.frame.readRecord (placed.witness data) (.crossing (.delta rank bit)) then 1 else 0

/-- The record dimension comes from capacity even if every class is idle. -/
def shape (frame : PlacedHeader) (family : Family) : Straddle.ValueShape family :=
  ⟨frame.census family, frame.logRecords family, frame.ranks family, 0⟩

/-- One draw, with the record coordinates first and the lane selector last for stores.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::draw` -/
abbrev Point (frame : PlacedHeader) (family : Family) :=
  Fin (frame.logRecords family + family.valueBits) → F128

/-- The first $m$ coordinates. -/
def records (x : Point frame family) : Fin (frame.logRecords family) → F128 :=
  fun i => x (Fin.castAdd family.valueBits i)

/-- The remaining six or seven coordinates. -/
def theta (x : Point frame family) : Fin family.valueBits → F128 :=
  fun i => x (Fin.natAdd (frame.logRecords family) i)

/-- The stream reads exactly three fields for loads and four for stores. -/
def arity : Family → ℕ
  | .load => 3
  | .store => 4

abbrev Message (family : Family) := Fin (arity family) → F128

/-- The honest prover reports the trace and the two old words, then the store increment. -/
def encode (v : ValueFields F128) : (family : Family) → Message family
  | .load => ![v.trace, v.low, v.high]
  | .store => ![v.trace, v.low, v.high, v.delta.getD 0]

/-- The verifier checks the actual vector, independently of the honest computation. -/
def decode (family : Family) (msg : Message family) : Option (ValueFields F128) :=
  Straddle.readValues family (List.ofFn msg)

/-- Only a checked message can supply the three endpoint values. -/
structure Sample (frame : PlacedHeader) (family : Family) where
  point : Point frame family
  message : Message family
  sent : ValueFields F128
  checked : decode family message = some sent
  coefficients : Fin 3 → F128

/-- The trace and RAM gathers use the actual point, response and three coefficients.
The store increment remains unscaled in `sent.delta`.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
def Sample.gather (sample : Sample frame family) (sources : Sources bundle) :
    Join.CrossingGather bundle where
  family := family
  shape := shape frame family
  valid := ⟨frame.census_live_le_ranks family, frame.ranks_le_pow family⟩
  recordPoint := records sample.point
  theta := theta sample.point
  sent := sample.sent
  accepted := ⟨List.ofFn sample.message, sample.checked⟩
  coefficients := sample.coefficients
  pointer := sources.pointer family
  sources := sources.trace
  ramSources := sources.ram

/-- No coefficient or suffix challenge exists on the rejecting branch. -/
def afterSpec (tail : OracleProtocolSpec) : Option (ValueFields F128) → OracleProtocolSpec
  | none => OracleProtocolSpec.done
  | some _ => OracleProtocolSpec.challenge (Fin 3 → F128) tail

/-- The prover chooses the message after seeing the point. -/
def oneSpec (frame : PlacedHeader) (family : Family) (tail : OracleProtocolSpec) :
    OracleProtocolSpec :=
  OracleProtocolSpec.challenge (Point frame family)
    (OracleProtocolSpec.message (Message family) fun msg => afterSpec tail (decode family msg))

/-- The gather has a uniform draw precisely on the successful branch. -/
@[reducible] def afterUniform (tail : OracleProtocolSpec) [u : Choreo.HasUniformChallenges tail] :
    (answer : Option (ValueFields F128)) → Choreo.HasUniformChallenges (afterSpec tail answer)
  | none => Choreo.HasUniformChallenges.done
  | some _ => @Choreo.HasUniformChallenges.challenge (Fin 3 → F128) inferInstance tail u

/-- Sample the entire point uniformly before reading the prover's vector. -/
@[reducible] instance oneUniform (frame : PlacedHeader) (family : Family)
    (tail : OracleProtocolSpec) [Choreo.HasUniformChallenges tail] :
    Choreo.HasUniformChallenges (oneSpec frame family tail) :=
  @Choreo.HasUniformChallenges.challenge (Point frame family) inferInstance _ <|
    @Choreo.HasUniformChallenges.message (Message family)
      (fun msg => afterSpec tail (decode family msg)) fun msg =>
        afterUniform tail (decode family msg)

variable {out : OracleBundle} {Result : Type} {tail : OracleProtocolSpec}

/-- A continuation can retain the oracles or run the remaining checks and discard them. -/
abbrev Script (bundle out : OracleBundle) (Result : Type) (spec : OracleProtocolSpec) :=
  Choreo .oracle (.base bundle) out Unit Unit Result spec

/-- A rejection has no remaining interaction. The caller supplies only the final
output and oracle projection of that branch. -/
def afterMessage (stop : Script bundle out Result OracleProtocolSpec.done)
    (next : Sample frame family → Script bundle out Result tail)
    (x : Point frame family) (msg : Message family) :
    (answer : Option (ValueFields F128)) → decode family msg = answer →
      Script bundle out Result (afterSpec tail answer)
  | none, _ => Choreo.check "misaligned value identity" false stop
  | some sent, checked =>
      Choreo.challenge (Fin 3 → F128) fun coefficients =>
        next ⟨x, msg, sent, checked, coefficients⟩

variable {admitted : Admitted} {view : Reduce.Cycles.TableView admitted bundle}
    (placed : Placement view) (sources : Sources bundle)

/-- The honest prover evaluates all terms on the same witness. -/
def honest (family : Family) (x : Point placed.frame family) (data : bundle.Data) :
    Message family :=
  encode (Straddle.trueFields admitted.logT (shape placed.frame family)
    (placedSources placed sources data family) (records x) (theta x)) family

/-- Draw, receive and check one reserved family before sampling its gather coefficients.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
def one (family : Family) (stop : Script bundle out Result OracleProtocolSpec.done)
    (next : Sample placed.frame family → Script bundle out Result tail) :
    Script bundle out Result (oneSpec placed.frame family tail) :=
  Choreo.challenge (Point placed.frame family) fun x =>
    Choreo.send (P' := fun _ => Unit) (Message family)
      (fun w data => pure ⟨honest placed sources family x data, w⟩)
      fun msg => afterMessage stop next x msg (decode family msg) rfl

/-- A standalone interaction returns no registration on failure. -/
def protocolFor (family : Family) :
    Script bundle bundle (Option (Join.CrossingGather bundle))
      (oneSpec placed.frame family OracleProtocolSpec.done) :=
  one placed sources family (Choreo.done none (OracleMap.id bundle)) fun sample =>
    Choreo.done (some (sample.gather sources)) (OracleMap.id bundle)

/-- An absent family has no sample. Even an idle reservation has one. -/
structure Selection (frame : PlacedHeader) (family : Family) where
  sample : Option (Sample frame family)
  present : sample.isSome = (portGeometry frame).occupied family

/-- Missing families contribute no moves to the specification. -/
def reservedSpec (frame : PlacedHeader) (family : Family) (tail : OracleProtocolSpec) :=
  if (portGeometry frame).occupied family then oneSpec frame family tail else tail

/-- No sampler is needed for a missing family. -/
@[reducible] instance reservedUniform (frame : PlacedHeader) (family : Family)
    (tail : OracleProtocolSpec) [u : Choreo.HasUniformChallenges tail] :
    Choreo.HasUniformChallenges (reservedSpec frame family tail) := by
  unfold reservedSpec
  split
  · exact oneUniform frame family tail
  · exact u

/-- Skip exactly the families with zero capacity. -/
def reserved (family : Family) (stop : Script bundle out Result OracleProtocolSpec.done)
    (next : Selection placed.frame family → Script bundle out Result tail) :
    Script bundle out Result (reservedSpec placed.frame family tail) := by
  unfold reservedSpec
  by_cases h : (portGeometry placed.frame).occupied family = true
  · rw [if_pos h]
    exact one placed sources family stop fun sample => next ⟨some sample, h.symm⟩
  · rw [if_neg h]
    exact next ⟨none, (Bool.eq_false_iff.mpr h).symm⟩

/-- The two reservations in stream order. -/
structure Selections (frame : PlacedHeader) where
  load : Selection frame .load
  store : Selection frame .store

/-- The load check precedes even the store point. -/
def bothSpec (frame : PlacedHeader) (tail : OracleProtocolSpec) :=
  reservedSpec frame .load (reservedSpec frame .store tail)

/-- Sample the reserved families in sequence. -/
@[reducible] instance bothUniform (frame : PlacedHeader) (tail : OracleProtocolSpec)
    [Choreo.HasUniformChallenges tail] : Choreo.HasUniformChallenges (bothSpec frame tail) :=
  @reservedUniform frame .load _ (reservedUniform frame .store tail)

/-- Register all crossings between the preceding batch and the slot draws.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
def both (stop : Script bundle out Result OracleProtocolSpec.done)
    (next : Selections placed.frame → Script bundle out Result tail) :
    Script bundle out Result (bothSpec placed.frame tail) :=
  reserved placed sources .load stop fun load =>
    reserved placed sources .store stop fun store => next ⟨load, store⟩

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
