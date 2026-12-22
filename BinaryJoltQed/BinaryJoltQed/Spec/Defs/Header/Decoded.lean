import BinaryJoltQed.Spec.Defs.Instance
import BinaryJoltQed.Spec.Full.Defs.Placement
import BinaryJoltQed.Verifier.DecodedProof

/-!
# The configured instance of a decoded proof

A proof's trace exponent indexes its messages and bounds its record capacities. Projecting its
header retains this index, so admission and the run relation use the same number of cycles.
`DecodedExecution` retains the record block with the decoded messages. The class counts and
family exponents must be the projections of this block.

## Main definitions

* `Header.ofProof` reads the fields of the execution header.
* `Shape.ofProof` pairs these fields with the placement and BitZ plan checked by admission.
* `Instance.ofProof` uses the final PC of the same proof.
* `Epoch1.DecodedExecution`, `Epoch1.Header.ofProof`: the same projections over the epoch-1
  record block, whose flag exponents read family totals.

## Main results

This module states no theorems.
-/

namespace BinaryJoltQed.Spec

open Bytecode Verifier Rv64i

variable {dimensions : Dims} {scheme : CommitmentScheme}

/-- The logical exponent vector derived from the six flag capacities. Class slots
contribute zero when the stage interface expands the vector.
`crates/binary-jolt-verifier/src/proof/execution_header.rs::RegisteredHeaderLayout::read_exponents`,
`crates/binary-jolt-verifier/src/statement/records.rs::Flags::exponent` -/
def recordExponents (cfg : Configuration) (records : Full.RecordEntries) : FamilyExponents cfg :=
  let byte := fun (enabled : Bool) (ty : Full.RecordType) =>
    show When enabled UInt8 from
      if h : enabled = true then .some h (UInt8.ofNat (records.sizeByte ty))
      else .none (by simpa using h)
  ⟨byte cfg.xgf128 .gfMultiply, byte cfg.xkeccak (.keccak false),
    byte cfg.xkeccak (.keccak true), byte cfg.zbc .carrylessMultiply,
    byte cfg.zicclsm .straddleLoad, byte cfg.zicclsm .straddleStore⟩

/-- A decoded execution retains the exact block that supplied the stage messages' header
fields. Live counts and size bytes alone cannot recover a reservation.
`crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::Header::records`,
`crates/binary-jolt-verifier/src/proof/execution_header.rs::RegisteredHeaderLayout::classes` -/
structure DecodedExecution (configuration : Configuration) (dimensions : Dims)
    (scheme : CommitmentScheme) extends DecodedProof configuration dimensions scheme where
  /-- The unique record block in this proof. -/
  records : Full.RecordEntries
  /-- The entries pass the wire checks and fit the cycle budget.
  `crates/binary-jolt-verifier/src/format.rs::RecordBlock::read_checked` -/
  checked : (Full.Header.mk (logT := dimensions.logT) dimensions.logKRam.toUInt8 records
    finalPc).wellFormed configuration = true
  /-- The M counts come from this block, including zeros for omitted classes. -/
  integer : classCounts.integer =
    (⟨dimensions.logKRam.toUInt8, finalPc, records⟩ : Header configuration dimensions.logT).integerWords
  /-- The M reservation selects the arithmetic front, coverage and closing together.
  `crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::prepare`,
  `crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::has_integer_records`,
  `crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
  pointer : integerPointer = decide (0 < Full.integerReserved records)
  /-- The Xbigint counts come from the same block. -/
  bigint : classCounts.bigint =
    (⟨dimensions.logKRam.toUInt8, finalPc, records⟩ : Header configuration dimensions.logT).bigintWords
  /-- The flag exponents come from the declared capacities. -/
  flags : familyExponents = recordExponents configuration records

/-- Read the execution header directly from the decoded proof.
`crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::Header::records` -/
def Header.ofProof {configuration : Configuration}
    (proof : DecodedExecution configuration dimensions scheme) : Header configuration dimensions.logT :=
  ⟨dimensions.logKRam.toUInt8, proof.finalPc, proof.records⟩

-- Neither an empty block nor a zero-live reservation projects to a live MUL.
#guard
  let mul := fun records =>
    let h : Header Configuration.rv64imZicclsm 8 := ⟨9, 0, records⟩
    h.integerWords.toOption.map fun (counts : Vector UInt32 mClassCount) => counts.get ⟨0, by decide⟩
  mul [⟨.m 0, 1, some 1⟩] == some 1 && mul [] == some 0 && mul [⟨.m 0, 1, some 0⟩] == some 0

-- A reserved but empty DIV class still requires membership.
#guard Full.integerReserved [⟨.m 4, 16, some 0⟩] == 16 && Full.integerReserved [] == 0

open Stages.Arithmetic in
-- keep: (b) DIV padding still requires all three segments of a mask-3 proof.
example (proof : DecodedExecution Configuration.rv64imZicclsm dimensions scheme)
    (div : proof.records = [⟨.m 4, 16, some 0⟩]) :
    ArithmeticFrontPlaceholder × CoverageRegistrationPlaceholder × RecordClosingPlaceholder := by
  have present : proof.integerPointer = true := by rw [proof.pointer, div]; decide
  exact ⟨When.get present proof.frontExtensions.arithmetic,
    proof.coverageRegistration.get present,
    proof.recordClosing.get (by simp [closesRecords, present])⟩

variable (registration : Registration)
  (proof : DecodedExecution registration.configuration dimensions scheme)
  (placement : Placement) (plan : Option BitzPlan)

/-- The shape at which the verifier checks the proof. Admission checks the placement and
plan against the header and the bytecode exponent against the program.
`crates/binary-jolt-verifier/src/statement/registration.rs::validate_registration_header` -/
def Shape.ofProof : Shape where
  registration := registration
  logT := dimensions.logT
  logKRam := (Header.ofProof proof).logKRam
  logKBytecode := dimensions.logKBytecode
  records := proof.records
  placement := placement
  bitzPlan := plan

-- CHECK: crates/binary-jolt-verifier/src/proof.rs::check_trace_exponent
-- checks the exponent of this proof against the registration.
/-- The instance of the Sail relation for a decoded proof whose header passed configured
admission. The source and digest conditions are the trusted preprocessing conditions of
`Instance`. They refer to the program that fixes the initial PC.
`crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::Header::records` -/
def Instance.ofProof (statement : ConfiguredStatement registration.configuration)
    (source : Program) (admitted : Admitted registration dimensions.logT)
    (accepted : admitHeader registration statement (Header.ofProof proof) placement plan =
      .ok admitted)
    (bytecode : statement.program.logKBytecode = dimensions.logKBytecode)
    (listed : SourceProgram registration.configuration admitted.base source)
    (digest : statement.program.DigestMatches source) :
    Instance (Shape.ofProof registration proof placement plan) :=
  ⟨statement, source, proof.finalPc, admitted, accepted, bytecode, listed, digest⟩

end BinaryJoltQed.Spec

/-! ### The epoch-1 decoded execution -/

namespace BinaryJoltQed.Spec.Epoch1

open Bytecode Verifier

variable {dimensions : Dims} {scheme : CommitmentScheme}

/-- The six flag exponents of the epoch-1 statement. A Keccak slot reads its partition. The GF,
carry-less, load and store slots read the capacity sum of their family.
`crates/binary-jolt-verifier/src/statement/records.rs::Flags::exponent` -/
def recordExponents (cfg : Configuration) (records : Full.Epoch1.RecordEntries) :
    FamilyExponents cfg :=
  let byte := fun (enabled : Bool) (kind : Full.FamilyKind) (sponge : Bool) =>
    show When enabled UInt8 from
      if h : enabled = true then
        .some h (UInt8.ofNat (Full.Epoch1.familyExponent records kind sponge))
      else .none (by simpa using h)
  ⟨byte cfg.xgf128 .gfMultiply false, byte cfg.xkeccak .keccak false,
    byte cfg.xkeccak .keccak true, byte cfg.zbc .carrylessMultiply false,
    byte cfg.zicclsm .straddleLoad false, byte cfg.zicclsm .straddleStore false⟩

/-- The live counts of the M classes as the 32-bit words of the stage interface. -/
def integerWords (cfg : Configuration) (records : Full.Epoch1.RecordEntries) :
    When cfg.m (Vector UInt32 mClassCount) :=
  if holds : cfg.m = true then
    .some holds (Vector.ofFn fun mClass => UInt32.ofNat (records.liveCount (.m mClass)))
  else .none (by simpa using holds)

/-- The live counts of the Xbigint classes as 32-bit words. -/
def bigintWords (cfg : Configuration) (records : Full.Epoch1.RecordEntries) :
    When cfg.xbigint (Vector UInt32 bigintClassCount) :=
  if holds : cfg.xbigint = true then
    .some holds (Vector.ofFn fun flavour => UInt32.ofNat (records.liveCount (.bigint flavour)))
  else .none (by simpa using holds)

/-- A decoded epoch-1 execution retains the record block that supplied its header fields. Its
counts per class, its M pointer and its flag exponents are projections of this one block.
`crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::Header::records` -/
structure DecodedExecution (configuration : Configuration) (dimensions : Dims)
    (scheme : CommitmentScheme) extends DecodedProof configuration dimensions scheme where
  /-- The unique record block in this proof. -/
  records : Full.Epoch1.RecordEntries
  /-- The entries pass the wire checks and fit the cycle budget.
  `crates/binary-jolt-verifier/src/format.rs::RecordBlock::read_checked` -/
  checked : (Full.Epoch1.Header.mk (logT := dimensions.logT) dimensions.logKRam.toUInt8 records
    finalPc).wellFormed configuration = true
  /-- The M counts come from this block. -/
  integer : classCounts.integer = integerWords configuration records
  /-- The M reservation selects the arithmetic front, coverage and closing together, even when no
  M record is live. Live counts and exponents alone cannot recover it.
  `crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::pointer`,
  `crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::prepare` -/
  pointer : integerPointer = decide (0 < Full.Epoch1.familyCapacity records .integerM)
  /-- The Xbigint counts come from this block. -/
  bigint : classCounts.bigint = bigintWords configuration records
  /-- The flag exponents come from the family totals of this block. -/
  flags : familyExponents = recordExponents configuration records

/-- Read the epoch-1 execution header from the decoded proof.
`crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::Header::records` -/
def Header.ofProof {configuration : Configuration}
    (proof : DecodedExecution configuration dimensions scheme) :
    Header configuration dimensions.logT :=
  ⟨dimensions.logKRam.toUInt8, proof.finalPc, proof.records⟩

open Stages.Arithmetic in
-- keep: (b) an epoch-1 DIV reservation with no live record still requires all three segments.
example (proof : DecodedExecution Configuration.rv64imZicclsm dimensions scheme)
    (div : proof.records = [⟨.m 4, 16, some 0⟩]) :
    ArithmeticFrontPlaceholder × CoverageRegistrationPlaceholder × RecordClosingPlaceholder := by
  have present : proof.integerPointer = true := by rw [proof.pointer, div]; decide
  exact ⟨When.get present proof.frontExtensions.arithmetic,
    proof.coverageRegistration.get present,
    proof.recordClosing.get (by simp [closesRecords, present])⟩

end BinaryJoltQed.Spec.Epoch1
