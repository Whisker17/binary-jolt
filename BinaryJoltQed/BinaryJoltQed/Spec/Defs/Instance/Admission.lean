import BinaryJoltQed.Spec.Defs.Instance.Epoch1
import BinaryJoltQed.Spec.Defs.Relation.PublicRun
import BinaryJoltQed.Spec.Program.Check

/-!
# Public admission for one epoch-1 execution

The descriptor fixes the allowed sizes, record domains and resource limits. The public
statement fixes the program, memory layout, I/O and panic bit. Its source is checked against
the table and initial RAM. The digest uses the epoch-1 domain and the original statement.

## Main definitions

* `PublicDomain` checks the descriptor against the actual sizes and selected geometry.
* `Instance` binds the checked statement, base, source and final PC at one public shape.
* `HaltingSailRun` relates this instance to a number of retired instructions.
-/

namespace BinaryJoltQed.Spec.Epoch1

open Verifier Rv64i
open VCVio.Algorithms.Keccak (sha3Digest256)

/-- Descriptor checks for a single public execution without advice. A registration may
cover more sizes than the ones used here. `capacitiesAdmitted` checks the trace mask,
the trace and M limits, and the joint integer budget when Xbigint is enabled.
`crates/binary-jolt-verifier/src/admission/descriptor/domain.rs::RegistrationDescriptor::validate_context`,
`crates/binary-jolt-verifier/src/admission/descriptor/production.rs::RegistrationDescriptor::validate_statement_caps`,
`crates/binary-jolt-verifier/src/admission/descriptor/domain.rs::RegistrationDescriptor::check_compiled_geometry` -/
structure PublicDomain (s : Shape) (statement : ConfiguredStatement s.configuration) : Prop where
  /-- Descriptor parameter checks, including route classification. -/
  valid : s.registration.Valid
  /-- The program is public. -/
  mode : s.registration.programMode = .publicProgram
  /-- The declared trace and capacities fit the registered domains and budgets. -/
  capacities : s.registration.capacitiesAdmitted s.logT s.records = true
  /-- The RAM dimension is registered. -/
  ram : Full.maskContains s.registration.sizes.ramBits s.logKRam.toNat = true
  /-- The program-table dimension is registered. -/
  bytecode : Full.maskContains s.registration.sizes.bytecodeBits s.logKBytecode = true
  /-- The image dimension is registered. -/
  image : Full.maskContains s.registration.sizes.imageBits statement.program.logImageWords = true
  /-- The static table dimension is registered. -/
  staticRows : Full.maskContains s.registration.sizes.staticRowBits statement.program.staticRowBits = true
  /-- The image and text fit the declared dimensions. -/
  fits : statement.program.logImageWords ≤ s.logKRam.toNat ∧
    statement.program.extent ≤ 2 ^ s.logKBytecode
  /-- Public I/O includes both control words. -/
  io : wordCount statement.inputs + wordCount statement.outputs + 2 ≤
    min s.registration.statementCaps.publicIoWordsMax (2 ^ 22)
  /-- The memory layout still declares a maximum advice size. -/
  advice : statement.memoryLayout.maxUntrustedAdviceSize.toNat ≤
    s.registration.statementCaps.adviceBytesMax
  /-- The native layout fits its sheet budget. -/
  nativeSheets : 2 ^ s.placement.nativeLogSheets s.logKBytecode s.logKRam.toNat ≤
    s.registration.nativePolicy.nativeSheetsMax
  /-- Both native address partitions fit the digit policy. -/
  digits : ∀ xs ∈ s.placement.digitLists s.logKBytecode s.logKRam.toNat,
    xs.length ≤ s.registration.nativePolicy.digitCountMax ∧
      ∀ w ∈ xs, w ≤ s.registration.nativePolicy.digitWidthMax
  /-- The committed table includes the additional record sheets. -/
  committed : Full.maskContains s.registration.sizes.committedRowBits
    (s.logT + s.placement.logSheets) = true
  /-- One tile per rectangle in the placement. -/
  tiles : s.placement.rects.length ≤ s.registration.caps.tiles
  /-- Native digits and the M pointer contribute expanded coefficients. -/
  coefficients : s.placement.expandedCoefficients s.logT s.logKBytecode s.logKRam.toNat ≤
    s.registration.caps.expandedCoefficients
  /-- The pointer-read budget of the selected M layout. -/
  reads : s.placement.pointerReadEntries s.logT ≤ s.registration.caps.pointerReadEntries

/-- Enumerate the source on the public PC grid. Gaps contribute no instruction.
`SourceProgram.lowers` puts every instruction on this grid. -/
def sourceListing {cfg : Bytecode.Configuration} (base : BaseAdmitted cfg) (src : Program) :
    ProgramCheck.Listing :=
  ((List.finRange (2 ^ base.logKBytecode)).map base.pub.pc).filterMap fun pc =>
    (src pc).map fun instr => (pc, instr)

/-- Ideal public admission. No proof messages or run are needed to form an instance.
`crates/binary-jolt-verifier/src/statement/registration.rs::validate_registration_header`,
`crates/binary-jolt-verifier/src/program.rs::PublicProgram::new` -/
structure Instance (s : Shape) where
  /-- The original configured statement, including its digest. -/
  statement : ConfiguredStatement s.configuration
  /-- The final PC reported separately from the shape. -/
  finalPc : UInt64
  /-- The result of the statement and initial layout checks. -/
  base : BaseAdmitted s.configuration
  /-- The source program supplied in public preprocessing. -/
  source : Program
  /-- RV64I with any subset of M and Zicclsm. -/
  scope : s.configuration.InScope = true
  /-- Registered dimensions, capacities and resource checks. -/
  domain : PublicDomain s statement
  /-- Strict wire order, positive capacities and valid count fields. -/
  records : s.records.valid = true
  /-- The search result and the rectangle checks at the selected widths. -/
  placement : PlacementAdmitted s.registration (s.header finalPc) s.logKBytecode s.placement
  /-- Exact base admission at the declared dimensions and PC. -/
  checked : admitBase statement s.logT s.logKRam.toNat finalPc = .ok base
  /-- Program table size used throughout placement and admission. -/
  bytecode : statement.program.logKBytecode = s.logKBytecode
  /-- Both directions of table coverage and instruction bytes in the admitted RAM. -/
  sourceProgram : SourceProgram s.configuration base source
  /-- SHA3-256 of the epoch-1 program, image and metadata. -/
  digest : statement.program.digest.toArray =
    (sha3Digest256 (ProgramCheck.epochOnePublic statement.program (sourceListing base source))).data

/-- The single execution header of an admitted instance. -/
abbrev Instance.header {s : Shape} (i : Instance s) : Header s.configuration s.logT :=
  s.header i.finalPc

/-- The witness is the length of the successful Sail prefix. One sequence supplies
the canonical start, execution, live class bounds, shared slots and final PC. -/
def HaltingSailRun {s : Shape} (i : Instance s) (n : ℕ) : Prop :=
  PublicRun (s.header i.finalPc) i.base i.source n

/-- Additional public checks when the header came from a typed execution. These
are inputs to the typed adapter only. The wire block supplies its own validity.
`crates/binary-jolt-verifier/src/proof/execution_header.rs::RegisteredHeaderLayout::read` -/
structure DecodedChecks {d : Dims} {scheme : CommitmentScheme}
    (r : Full.Epoch1.Registration) (proof : DecodedExecution r.configuration d scheme)
    (statement : ConfiguredStatement r.configuration) (base : BaseAdmitted r.configuration)
    (text : ProgramCheck.Listing) (p : Placement) : Prop where
  /-- Public program form of the messages. -/
  publicProgram : d.program = .publicProgram
  /-- A single execution. -/
  single : d.role = .single
  /-- The descriptor checks the exact projected shape. -/
  domain : PublicDomain (Shape.ofProof r proof p) statement
  /-- Base admission uses the decoded exponents and reported PC. -/
  checked : admitBase statement d.logT d.logKRam proof.finalPc = .ok base
  /-- The original program digest and both directions of source coverage. -/
  program : ProgramCheck.checkEpochOne d.logKBytecode statement.program text (ramImage base) = true
  /-- The joint placement selected from the proof's one record block. -/
  placement : PlacementAdmitted r (Header.ofProof proof) d.logKBytecode p
  /-- Agreement with the explicit message index. -/
  sheets : p.logSheets = d.logCommittedSheets

end BinaryJoltQed.Spec.Epoch1
