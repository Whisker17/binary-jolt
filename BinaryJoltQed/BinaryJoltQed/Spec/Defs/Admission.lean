import BinaryJoltQed.Spec.Defs.Plan
import BinaryJoltQed.Spec.Defs.Placement

/-!
# Admission of a public single execution

The verifier checks the public header against the registration and recomputes both the
integer plan and the ordered rectangles before checking the compiled resource bounds.

## Main definitions

* `GeometryAdmitted` checks the native and committed dimensions and resource limits.
* `admitHeader` checks the statement, header and the two selections.
* `Admitted.widths` gives the native widths of the selected placement.

## Main results

`Spec/Statements.lean` states the honest-header admission results.
-/

namespace BinaryJoltQed.Spec

open Bytecode Verifier Protocol Tables
open Layout (ChunkWidths)

/-! ### Geometry -/

/-- The two native digit lists. The integer pointer has its own width and count limits
in `pointerFrontier`.
`crates/binary-jolt-verifier/src/admission/descriptor/domain.rs::RegistrationDescriptor::check_compiled_geometry` -/
def Placement.digitLists (placement : Placement) (logKBytecode logKRam : ℕ) : List (List ℕ) :=
  let widths := placement.widths logKBytecode logKRam
  [widths.bytecode, widths.ram]

/-- The expanded coefficients of the compiled families: $2^w$ for each program and RAM digit
$w$, and with M $2^{w_i}$ for each digit $w_i$ of the record pointer.
`crates/binary-jolt-verifier/src/admission/descriptor/domain.rs::RegistrationDescriptor::validate_resources` -/
def Placement.expandedCoefficients (placement : Placement) (logT logKBytecode logKRam : ℕ) :
    ℕ :=
  (((placement.widths logKBytecode logKRam).bytecode ++
      (placement.widths logKBytecode logKRam).ram).map (2 ^ ·)).sum +
    (placement.integer.map fun integer =>
      ((Layout.balancedWidths logT integer.pointerChunks).map (2 ^ ·)).sum).getD 0

/-- The pointer-read entries of the compiled families: with M,
$2 (3d + 2) \sum_i 2^{w_i}$ over the $d$ digits of the record pointer, and none without.
`crates/binary-jolt-verifier/src/admission/descriptor/domain.rs::RegistrationDescriptor::validate_resources` -/
def Placement.pointerReadEntries (placement : Placement) (logT : ℕ) : ℕ :=
  (placement.integer.map fun integer =>
    2 * (3 * integer.pointerChunks + 2) *
      ((Layout.balancedWidths logT integer.pointerChunks).map (2 ^ ·)).sum).getD 0

/-- The native sheets are within the native policy, each native digit list has at most `digitCountMax` digits of at most `digitWidthMax` bits, the
committed-row exponent $t + g$ is in the registration's mask, and the tiles, expanded
coefficients and pointer-read entries are within the resource caps.
`crates/binary-jolt-verifier/src/admission/descriptor/domain.rs::RegistrationDescriptor::check_compiled_geometry`,
`crates/binary-jolt-verifier/src/admission/descriptor/domain.rs::RegistrationDescriptor::validate_resources` -/
def GeometryAdmitted (registration : Registration) {logT : ℕ}
    (header : Header registration.configuration logT) (logKBytecode : ℕ)
    (placement : Placement) : Prop :=
  2 ^ placement.nativeLogSheets logKBytecode header.logKRam.toNat ≤
      registration.nativePolicy.nativeSheetsMax ∧
    (∀ digits ∈ placement.digitLists logKBytecode header.logKRam.toNat,
      digits.length ≤ registration.nativePolicy.digitCountMax ∧
        ∀ width ∈ digits, width ≤ registration.nativePolicy.digitWidthMax) ∧
    registration.sizes.committedRowBits (logT + placement.logSheets) = true ∧
    placement.rects.length ≤ registration.caps.tiles ∧
    placement.expandedCoefficients logT logKBytecode header.logKRam.toNat ≤
      registration.caps.expandedCoefficients ∧
    placement.pointerReadEntries logT ≤ registration.caps.pointerReadEntries

instance (registration : Registration) {logT : ℕ}
    (header : Header registration.configuration logT) (logKBytecode : ℕ) (placement : Placement) :
    Decidable (GeometryAdmitted registration header logKBytecode placement) := by
  unfold GeometryAdmitted; infer_instance

/-! ### Admission -/

/-- The static table has a bytecode face and an image face with four words per row.
The high bit selects the face.
`crates/binary-jolt-verifier/src/commitment.rs::StaticGeometry::log_rows` -/
def ConfiguredProgram.staticRowBits {configuration : Configuration}
    (program : ConfiguredProgram configuration) : ℕ :=
  1 + max program.logKBytecode (program.logImageWords - 2)

/-- The five dimensions of the unpadded public execution lie in the registration's masks.
There is no chunk role or pad index in `ConfiguredProgram`. The image must fit RAM and
the valid rows must fit the bytecode table.
`crates/binary-jolt-verifier/src/admission/descriptor/domain.rs::RegistrationDescriptor::validate_metadata_restrictions`,
`crates/binary-jolt-verifier/src/admission/descriptor/domain.rs::RegistrationDescriptor::validate_dimensions` -/
def dimensionsAdmitted (registration : Registration) {logT : ℕ}
    (statement : ConfiguredStatement registration.configuration)
    (header : Header registration.configuration logT) : Bool :=
  registration.sizes.traceBits logT && registration.sizes.ramBits header.logKRam.toNat &&
    registration.sizes.bytecodeBits statement.program.logKBytecode &&
    registration.sizes.imageBits statement.program.logImageWords &&
    registration.sizes.staticRowBits statement.program.staticRowBits &&
    decide (statement.program.logImageWords ≤ header.logKRam.toNat ∧
      statement.program.extent ≤ 2 ^ statement.program.logKBytecode)

/-- The statement is within the registration's statement caps: the public I/O words
$\lceil |\mathrm{in}|/8 \rceil + \lceil |\mathrm{out}|/8 \rceil + 2$ are at most
`public_io_words_max` and $2^{22}$, and the memory layout's untrusted advice size is at most
`advice_bytes_max`. A single execution carries no untrusted advice, so its advice length passes.
`crates/binary-jolt-verifier/src/admission/descriptor/production.rs::RegistrationDescriptor::validate_statement_caps` -/
def statementCapsAdmitted (registration : Registration)
    (statement : ConfiguredStatement registration.configuration) : Bool :=
  decide (wordCount statement.inputs + wordCount statement.outputs + 2 ≤
      min registration.statementCaps.publicIoWordsMax (2 ^ 22) ∧
    statement.memoryLayout.maxUntrustedAdviceSize.toNat ≤
      registration.statementCaps.adviceBytesMax)

/-- The descriptor names the dimension, context or resource that failed.
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::DomainError` -/
inductive HeaderDomainError
  /-- A property of the public program conflicts with the descriptor. -/
  | context (name : String)
  /-- The named exponent lies outside its descriptor mask. -/
  | dimension (name : String)
  /-- A native sheet or address digit exceeds the descriptor policy. -/
  | nativeGeometry
  /-- The compiler cannot represent the requested geometry within the protocol limits. -/
  | geometry
  /-- A required type is absent or a declaration has no matching domain. -/
  | declarations
  /-- The named resource exceeds its bound. -/
  | resource (name : String)
  deriving DecidableEq, Repr

/-- The trace byte can fail conversion, the protocol bounds or the row's mask.
`crates/binary-jolt-verifier/src/error.rs::ProofDecodeError` -/
inductive HeaderDecodeError
  /-- A zero trace exponent or an invalid RAM exponent. -/
  | dimensions
  /-- The trace exponent exceeds the implementation bound. -/
  | traceExponentTooLarge (logT : ℕ)
  /-- The descriptor excludes an otherwise valid trace exponent. -/
  | descriptor (error : HeaderDomainError)
  deriving DecidableEq, Repr

/-- The verifier distinguishes a failure in the proof prefix from an incompatible
statement and an invalid header. A wire error reports the cursor offset.
`crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::read_header`,
`crates/binary-jolt-verifier/src/statement/registration.rs::CheckedInputs::validate_registration_header` -/
inductive AdmissionFailure
  /-- The configuration is out of scope. -/
  | configuration
  /-- The descriptor fails parameter validation or lacks public single-execution coverage. -/
  | registration
  /-- The statement checks failed. -/
  | statement (error : AdmissionError)
  /-- The request fails the descriptor's public context or statement checks. -/
  | descriptor (error : HeaderDomainError)
  /-- A malformed record field, at the byte the cursor had reached. -/
  | wire (offset : ℕ) (error : Decode.DecodeError)
  /-- A decoding failure outside the record fields, such as an invalid RAM exponent. -/
  | proofDecode (error : HeaderDecodeError)
  /-- A record declaration or resource failed a header check. -/
  | invalidHeader (error : HeaderDomainError)
  /-- The BitZ plan is not valid for the M capacities. -/
  | bitzPlan
  /-- The placement does not hold the header's segments. -/
  | placement

/-- Diagnose a rejected exponent pair. The verifier checks the trace byte before
reading RAM. A valid registration masks out zero and every exponent above the limit.
`crates/binary-jolt-verifier/src/proof.rs::read_trace_exponent`,
`crates/binary-jolt-verifier/src/proof.rs::check_trace_exponent`,
`crates/binary-jolt-verifier/src/proof.rs::Cursor::ram_exponent` -/
private def exponentFailure (sizes : SizeMasks) (logT : ℕ) : HeaderDecodeError :=
  if Decode.logTMax < logT then .traceExponentTooLarge logT
  else if logT = 0 then .dimensions
  else if !sizes.traceBits logT then .descriptor (.dimension "trace")
  else .dimensions

/-- When a dimension check fails, the verifier checks the program masks before
the execution masks, then checks the image and program extent.
`crates/binary-jolt-verifier/src/admission/descriptor/domain.rs::RegistrationDescriptor::validate_metadata_restrictions`,
`crates/binary-jolt-verifier/src/admission/descriptor/domain.rs::RegistrationDescriptor::validate_context` -/
private def dimensionFailure (sizes : SizeMasks) (bytecode image staticRows trace ram : ℕ) :
    HeaderDomainError :=
  if !sizes.bytecodeBits bytecode then .dimension "bytecode"
  else if !sizes.imageBits image then .dimension "image"
  else if !sizes.staticRowBits staticRows then .dimension "static rows"
  else if !sizes.traceBits trace then .dimension "trace"
  else if !sizes.ramBits ram then .dimension "RAM"
  else .context "program metadata"

/-- Diagnose the program and execution dimensions of the submitted header.
`crates/binary-jolt-verifier/src/statement/registration.rs::CheckedInputs::validate_registration_header` -/
private def contextFailure (reg : Registration) {logT : ℕ}
    (statement : ConfiguredStatement reg.configuration) (header : Header reg.configuration logT) :
    AdmissionFailure :=
  let program := statement.program
  .descriptor (dimensionFailure reg.sizes program.logKBytecode program.logImageWords
    program.staticRowBits logT header.logKRam.toNat)

/-- A rejected statement reports the I/O limit first, even if advice is also too large.
`crates/binary-jolt-verifier/src/admission/descriptor/production.rs::RegistrationDescriptor::validate_statement_caps`,
`crates/binary-jolt-verifier/src/admission/bounds.rs::ContextBound::io_words` -/
private def statementLimit (caps : StatementCaps) (ioWords : ℕ) : HeaderDomainError :=
  if min caps.publicIoWordsMax (2 ^ 22) < ioWords then .resource "public I/O words"
  else .resource "untrusted advice"

/-- Count the input words, output words and two control words for a failed cap check.
`crates/binary-jolt-verifier/src/admission/bounds.rs::ContextBound::io_words` -/
private def statementFailure (reg : Registration)
    (statement : ConfiguredStatement reg.configuration) : AdmissionFailure :=
  .descriptor (statementLimit reg.statementCaps
    (wordCount statement.inputs + wordCount statement.outputs + 2))

/-- Compilation first checks its absolute limits. The descriptor then compares tile,
coefficient and pointer counts in that order.
`crates/binary-jolt-verifier/src/admission/bounds.rs::CompilationBound::staged`,
`crates/binary-jolt-verifier/src/admission/descriptor/domain.rs::RegistrationDescriptor::validate_resources` -/
private def resourceFailure (caps : ResourceCaps) (tiles coefficients reads : ℕ) :
    HeaderDomainError :=
  if 2 ^ 16 < tiles ∨ 2 ^ 24 < coefficients ∨ 2 ^ 20 < reads then .geometry
  else if caps.tiles < tiles then .resource "tiles"
  else if caps.expandedCoefficients < coefficients then .resource "expanded coefficients"
  else .resource "pointer reads"

/-- For rejected geometry, native sheet and digit limits precede the committed-row
mask. Only a layout within those bounds reaches the compiled resource checks.
`crates/binary-jolt-verifier/src/admission/descriptor/domain.rs::RegistrationDescriptor::check_compiled_geometry` -/
private def geometryFailure (reg : Registration) {logT : ℕ}
    (header : Header reg.configuration logT) (logKBytecode : ℕ) (placement : Placement) :
    HeaderDomainError :=
  let ram := header.logKRam.toNat
  let policy := reg.nativePolicy
  let logSheets := placement.nativeLogSheets logKBytecode ram
  if 64 ≤ logSheets then .geometry
  else if policy.nativeSheetsMax < 2 ^ logSheets then .nativeGeometry
  else if (placement.digitLists logKBytecode ram).any (fun digits =>
      decide (policy.digitCountMax < digits.length) ||
        digits.any (fun width => decide (policy.digitWidthMax < width))) then .nativeGeometry
  else if !reg.sizes.committedRowBits (logT + placement.logSheets) then
    .dimension "committed rows"
  else resourceFailure reg.caps placement.rects.length
    (placement.expandedCoefficients logT logKBytecode ram) (placement.pointerReadEntries logT)

-- The fixture row admits trace exponents 1 through 28. Byte conversion precedes its mask.
#guard
  let sizes := (fixtureFields Configuration.rv64i .publicProgram).sizes
  exponentFailure sizes 0 = .dimensions ∧
    exponentFailure sizes 29 = .descriptor (.dimension "trace") ∧
    exponentFailure sizes 32 = .traceExponentTooLarge 32 ∧
    dimensionFailure sizes 29 27 30 1 32 = .dimension "bytecode" ∧
    dimensionFailure sizes 5 2 6 1 32 = .dimension "RAM"

-- The native width check precedes the committed-row mask even when both fail.
#guard
  let reg := fixtureFields Configuration.rv64i .publicProgram
  let header : Header reg.configuration 1 := ⟨5, 0, []⟩
  let placement : Placement := ⟨1, 1, 32, none, []⟩
  geometryFailure reg header 7 placement = .nativeGeometry ∧
    geometryFailure reg header 5 placement = .dimension "committed rows"

-- With simultaneous failures the first limit determines the reported resource.
#guard
  let caps : ResourceCaps := ⟨1, 2, 3⟩
  statementLimit ⟨2, 0⟩ 3 = .resource "public I/O words" ∧
    statementLimit ⟨2, 0⟩ 2 = .resource "untrusted advice" ∧
    resourceFailure caps 2 3 4 = .resource "tiles" ∧
    resourceFailure caps 1 3 4 = .resource "expanded coefficients" ∧
    resourceFailure caps 1 2 4 = .resource "pointer reads" ∧
    resourceFailure caps 2 3 (2 ^ 20 + 1) = .geometry

/-- Validate each typed entry before charging it. The cursor advances past the ID before
checking the capacity, and past the capacity before checking an integer count.
`crates/binary-jolt-verifier/src/format.rs::RecordBlock::read_entry`,
`crates/binary-jolt-verifier/src/proof/execution_header.rs::RegisteredHeaderLayout::read` -/
private def entryError (cfg : Configuration) (offset minimum remaining : ℕ) :
    Full.RecordEntries → Option AdmissionFailure
  | [] => none
  | entry :: rest =>
    if entry.type.id < minimum || !entry.type.family.enabled cfg then some (.wire offset .proofShape)
    else if entry.capacity = 0 ∨ 2 ^ 32 ≤ entry.capacity then some (.wire (offset + 1) .proofShape)
    else if !entry.valid then some (.wire (offset + 5) .proofShape)
    else if remaining < entry.capacity then some (.invalidHeader (.resource "live cycles"))
    else entryError cfg (offset + if entry.type.isInteger then 9 else 5)
      (entry.type.id + 1) (remaining - entry.capacity) rest

/-- Check the record block of a single, unadvised proof. The length follows the format
prefix, registration digest, trace exponent and RAM exponent. A typed block has no truncation.
`crates/binary-jolt-verifier/src/format.rs::RecordBlock::read_checked`,
`crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::read_header` -/
def recordBlockError (cfg : Configuration) (logT : ℕ) (records : Full.RecordEntries) :
    Option AdmissionFailure :=
  let offset := Decode.prefixBytes + 32 + 2
  if Decode.recordTypeCount < records.length then some (.wire offset .proofShape)
  else entryError cfg (offset + 1) 0 (2 ^ logT) records

/-- Diagnose a rejected descriptor in component order, with M before the straddle families.
A public key covers every enabled type up to exponent 32, so every valid wire capacity fits it.
`crates/binary-jolt-verifier/src/admission/descriptor/capacity.rs::RegistrationDescriptor::check_capacities`,
`crates/binary-jolt-verifier/src/admission/descriptor/domain.rs::capacity_name`,
`crates/binary-jolt-verifier/src/key.rs::FamilyEntry::admits_record` -/
private def domainError (reg : Registration) (records : Full.RecordEntries) : HeaderDomainError :=
  let types := reg.recordTypes
  let order := types.filter (·.isInteger) ++ types.filter (!·.isInteger)
  match order.find? (fun ty => !(reg.domainOf ty).admitsType records ty) with
  | some ty =>
    if (records.get ty).isSome then
      .resource (if ty.isInteger then "M records" else "straddle records")
    else .declarations
  | none => if Full.mCapacity records > 2 ^ 27 then .resource "M capacities" else .declarations

/-- Report the first failure when the combined record predicate fails. Wire validation
and the running cycle charge precede the PC. Only arithmetic proofs check the PC before
the descriptor's per-type limits.
`crates/binary-jolt-verifier/src/proof/execution_header.rs::admit_fields`,
`crates/binary-jolt-verifier/src/proof/execution_header.rs::read_registered_header` -/
private def recordFailure (reg : Registration) (logT : ℕ) (records : Full.RecordEntries)
    (finish : Unit → Except AdmissionError Unit) : AdmissionFailure :=
  match recordBlockError reg.configuration logT records with
  | some error => error
  | none =>
    if reg.configuration.m then
      match finish () with
      | .error error => .statement error
      | .ok _ => .invalidHeader (domainError reg records)
    else .invalidHeader (domainError reg records)

-- A malformed count fails at its own field. A valid but unaffordable reservation
-- exhausts the cycle budget before either a later malformed entry or the final PC.
#guard
  let reg := fixtureFields { Configuration.rv64i with m := true } .publicProgram
  let badPc := fun _ : Unit => (checkFinalPc 0 5 1).map fun _ => ()
  let check := fun entries => recordFailure reg 8 entries badPc
  (match recordFailure reg 1 [⟨.m 0, 3, some 0⟩] badPc with
    | .invalidHeader (.resource "live cycles") => true | _ => false) &&
  (match recordFailure reg 4 [⟨.m 0, 17, some 0⟩] badPc with
    | .invalidHeader (.resource "live cycles") => true | _ => false) &&
  (match check [⟨.m 0, 257, some 0⟩] with
    | .invalidHeader (.resource "live cycles") => true | _ => false) &&
  (match check [⟨.m 0, 257, some 258⟩] with
    | .wire 49 .proofShape => true | _ => false) &&
  (match check [⟨.m 0, 257, some 0⟩, ⟨.m 1, 1, some 2⟩] with
    | .invalidHeader (.resource "live cycles") => true | _ => false)

-- The same over-limit straddle record loses to the PC check only on the arithmetic path.
#guard
  let check := fun m =>
    let reg := fixtureFields { Configuration.rv64i with m := m, zicclsm := true } .publicProgram
    let row := { reg with straddleDomain := fun _ => catalogueDomain 0 }
    recordFailure row 8 [⟨.straddleStore, 2, none⟩] fun _ => .error .finalPcMisaligned
  (match check true with | .statement .finalPcMisaligned => true | _ => false) &&
  (match check false with | .invalidHeader (.resource "straddle records") => true | _ => false)

/-- Native proofs check the descriptor dimensions and statement caps before the final PC.
Arithmetic proofs run the public memory and PC checks before either descriptor check.
`crates/binary-jolt-verifier/src/statement/registration/native.rs::CheckedInputs::admit_native_records`,
`crates/binary-jolt-verifier/src/proof/execution_header.rs::admit_fields` -/
private def baseFailure (reg : Registration) {logT : ℕ}
    (statement : ConfiguredStatement reg.configuration) (header : Header reg.configuration logT)
    (error : AdmissionError) : AdmissionFailure :=
  if reg.configuration.m then
    match checkFinish statement header.logKRam.toNat header.finalPc (fun _ _ _ => .ok ()) with
    | .error early => .statement early
    | .ok _ => later
  else later
where
  later : AdmissionFailure :=
    if !dimensionsAdmitted reg statement header then contextFailure reg statement header
    else if !statementCapsAdmitted reg statement then statementFailure reg statement
    else .statement error

-- CHECK: crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::log_T returns
-- the exponent checked for this proof header.
/-- The result of configured admission: the statement checks' result, the header, the
placement and the BitZ plan, with the trace exponent, the plan, the placement and the geometry
checked. The statement checks' `BaseAdmitted.widths` are the initial chunk widths, used only for
their sum $a$; the placement's widths are `Admitted.widths`.
`crates/binary-jolt-verifier/src/statement.rs::CheckedInputs` -/
structure Admitted (registration : Registration) (logT : ℕ) where
  /-- The registration covers the public single-execution route. -/
  validRegistration : registration.ValidPublic
  /-- The result of the statement checks. -/
  base : BaseAdmitted registration.configuration
  /-- The admitted header. -/
  header : Header registration.configuration logT
  /-- The placement of the families. -/
  placement : Placement
  /-- The BitZ plan of the M records. -/
  bitzPlan : Option BitzPlan
  /-- The base checks used the trace exponent of this header. -/
  traceExponent : base.traceExponent = logT
  /-- The record entries passed the capacity checks. -/
  recordsValid : recordsAdmitted registration logT header.records = true
  /-- The BitZ plan is valid for the M capacities. -/
  bitzPlanValid : bitzPlanAdmitted header.integerCapacity bitzPlan = true
  /-- The placement holds the header's segments. -/
  placementValid : PlacementAdmitted registration header base.logKBytecode placement
  /-- The geometry checks passed. -/
  geometry : GeometryAdmitted registration header base.logKBytecode placement

/-- The live counts of the M classes as the 32-bit words of the stage interface, present when
the configuration has M. -/
def Header.integerWords {configuration : Configuration} {logT : ℕ}
    (header : Header configuration logT) : When configuration.m (Vector UInt32 mClassCount) :=
  if holds : configuration.m = true then
    .some holds (Vector.ofFn fun mClass => UInt32.ofNat (header.records.liveCount (.m mClass)))
  else .none (by simpa using holds)

/-- The live counts of the Xbigint classes as 32-bit words, present when the configuration has
Xbigint. -/
def Header.bigintWords {configuration : Configuration} {logT : ℕ}
    (header : Header configuration logT) :
    When configuration.xbigint (Vector UInt32 bigintClassCount) :=
  if holds : configuration.xbigint = true then
    .some holds (Vector.ofFn fun flavour => UInt32.ofNat (header.records.liveCount (.bigint flavour)))
  else .none (by simpa using holds)

/-- Admitted record entries keep the live integer counts within the trace: each count is at
most its capacity, and the capacities together charge at most the $2^{\mathrm{logT}}$ cycles.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntries::new`,
`crates/binary-jolt-arith/src/family/capacity.rs::capacity_charge` -/
theorem Header.classWords_withinTrace {registration : Registration} {logT : ℕ}
    (header : Header registration.configuration logT)
    (admitted : recordsAdmitted registration logT header.records = true) :
    (header.integerWords.toOption.map fun counts => (counts.toList.map UInt32.toNat).sum).getD 0 +
      (header.bigintWords.toOption.map fun counts => (counts.toList.map UInt32.toNat).sum).getD 0 ≤
      2 ^ logT := by
  simp only [recordsAdmitted, Full.RecordEntries.valid, Bool.and_eq_true,
    decide_eq_true_eq] at admitted
  have live (rs : Full.RecordEntries) (ok : rs.all Full.RecordEntry.valid = true) :
      (∑ i, rs.liveCount (.m i)) + (∑ i, rs.liveCount (.bigint i)) ≤ Full.capacityCharge rs := by
    induction rs with
    | nil => simp [Full.RecordEntries.liveCount, Full.RecordEntries.get, Full.capacityCharge]
    | cons e rs ih =>
      rw [List.all_cons, Bool.and_eq_true] at ok
      have bound := (Bool.and_eq_true_iff.mp ok.1).2
      have add (n : ℕ) (key : Fin n → Full.RecordType) :
          (∑ i, Full.RecordEntries.liveCount (e :: rs) (key i)) ≤
            (∑ i, if e.type = key i then e.capacity else 0) + ∑ i, Full.RecordEntries.liveCount rs (key i) := by
        rw [← Finset.sum_add_distrib]
        refine Finset.sum_le_sum fun i _ => ?_
        by_cases hit : e.type = key i
        · simp only [Full.RecordEntries.liveCount, Full.RecordEntries.get, List.find?_cons,
            hit, beq_self_eq_true, Option.bind_some, ite_true]
          exact (of_decide_eq_true bound).trans (Nat.le_add_right _ _)
        · simp [Full.RecordEntries.liveCount, Full.RecordEntries.get, hit]
      have one : (∑ i, if e.type = .m i then e.capacity else 0) +
          (∑ i, if e.type = .bigint i then e.capacity else 0) ≤ e.capacity := by
        cases e.type <;> simp
      refine (Nat.add_le_add (add _ Full.RecordType.m) (add _ Full.RecordType.bigint)).trans ?_
      rw [Nat.add_add_add_comm]
      exact Nat.add_le_add one (ih ok.2)
  have words {n : ℕ} (c : Fin n → ℕ) :
      ((Vector.ofFn fun i => UInt32.ofNat (c i)).toList.map UInt32.toNat).sum ≤ ∑ i, c i := by
    have order : (Vector.ofFn fun i => UInt32.ofNat (c i)).toList =
        (List.finRange n).map fun i => UInt32.ofNat (c i) := by
      apply List.ext_getElem <;> simp
    rw [order, List.map_map, ← List.sum_toFinset _ (List.nodup_finRange _)]
    simp only [List.toFinset_finRange, Function.comp_apply, UInt32.toNat_ofNat']
    exact Finset.sum_le_sum fun _ _ => Nat.mod_le _ _
  have read {b : Bool} (h : b = true) {α : Type} (x : α) :
      (When.some h x).toOption = some x := by subst b; rfl
  have skip {b : Bool} (h : b = false) {α : Type} :
      (When.none (messageType := α) h).toOption = none := by subst b; rfl
  apply le_trans _ ((live header.records admitted.1.1.1.1).trans admitted.2.1)
  apply Nat.add_le_add
  · unfold Header.integerWords
    split
    · rw [read]; exact words (fun i : Fin mClassCount => header.records.liveCount (.m i))
    · rw [skip]; exact Nat.zero_le _
  · unfold Header.bigintWords
    split
    · rw [read]; exact words (fun i : Fin bigintClassCount => header.records.liveCount (.bigint i))
    · rw [skip]; exact Nat.zero_le _

/-- The live integer counts of an admitted header in the form the arithmetic stage reads.
`crates/binary-jolt-verifier/src/statement/records.rs::CheckedInputs::records` -/
def Admitted.classCounts {registration : Registration} {logT : ℕ}
    (admitted : Admitted registration logT) : ClassCounts registration.configuration logT :=
  ⟨admitted.header.integerWords, admitted.header.bigintWords,
    admitted.header.classWords_withinTrace admitted.recordsValid⟩

/-- The chunk widths of the admitted placement. -/
def Admitted.widths {registration : Registration} {logT : ℕ}
    (admitted : Admitted registration logT) : ChunkWidths :=
  admitted.placement.widths admitted.base.logKBytecode admitted.header.logKRam.toNat

-- CHECK: crates/binary-jolt-verifier/src/proof.rs::check_trace_exponent checks the trace
-- mask before the verifier computes any dimension from the proof.
open scoped Classical in
/-- The verifier checks the trace and RAM exponents before the record block. It reports
the first rejection in wire and proof-kind order. Context and statement limits produce
descriptor errors. Compiled geometry failures produce invalid-header errors. On success
the verifier retains the checks on the statement, records, BitZ plan and placement.
`crates/binary-jolt-verifier/src/proof/execution_header.rs::admit_fields`,
`crates/binary-jolt-verifier/src/statement/registration.rs::validate_registration_header`,
`crates/binary-jolt-verifier/src/admission/descriptor/capacity.rs::RegistrationDescriptor::check_capacities` -/
noncomputable def admitHeader (registration : Registration) {logT : ℕ}
    (statement : ConfiguredStatement registration.configuration)
    (header : Header registration.configuration logT) (placement : Placement)
    (bitzPlan : Option BitzPlan) : Except AdmissionFailure (Admitted registration logT) := do
  unless registration.configuration.InScope do throw .configuration
  unless registration.programModes .publicProgram do throw (.descriptor (.context "program mode"))
  if valid : registration.ValidPublic then
    unless registration.sizes.traceBits logT && decide (Decode.RamExponentAdmitted header.logKRam.toNat) do
      throw (.proofDecode (exponentFailure registration.sizes logT))
    if hrecords : recordsAdmitted registration logT header.records = true then
      let base ← (admitBase statement logT header.logKRam.toNat header.finalPc).mapError
        (baseFailure registration statement header)
      if htrace : base.traceExponent = logT then
        unless dimensionsAdmitted registration base.statement header do
          throw (contextFailure registration base.statement header)
        unless statementCapsAdmitted registration base.statement do
          throw (statementFailure registration base.statement)
        if hplan : bitzPlanAdmitted header.integerCapacity bitzPlan = true then
          if hplacement : PlacementAdmitted registration header base.logKBytecode placement then
            if hgeometry : GeometryAdmitted registration header base.logKBytecode placement then
              pure ⟨valid, base, header, placement, bitzPlan, htrace, hrecords, hplan, hplacement,
                hgeometry⟩
            else throw (.invalidHeader (geometryFailure registration header base.logKBytecode placement))
          else throw .placement
        else throw .bitzPlan
      else throw (.descriptor (.dimension "trace"))
    else throw (recordFailure registration logT header.records fun _ =>
      checkFinish statement header.logKRam.toNat header.finalPc fun _ _ _ => .ok ())
  else throw .registration

end BinaryJoltQed.Spec
