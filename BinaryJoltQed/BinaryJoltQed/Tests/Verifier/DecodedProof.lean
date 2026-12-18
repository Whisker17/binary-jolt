import BinaryJoltQed.Spec.Defs.Domain
import BinaryJoltQed.Tests.Verifier.Stages.ReduceCycles
import BinaryJoltQed.Verifier.DecodedProof

/-!
# Decoded proofs from public execution fixtures

The stage tests read each prover message from Rust's proof bytes, using the section offsets
that each fixture records. This test assembles those messages, the header fields, the
commitment and the opening into one `DecodedProof` at the base RV64I configuration, the
dimensions that `Dims.validate` gives and the transparent commitment scheme, which every
fixture uses. This shows that the type holds Rust's proofs at real dimensions.

Each execution fixture is a single proof of a public RV64I program without advice, so the family
exponents, class counts, advice header, extension, continuation, committed-program and advice
fields are absent, and the test fills them with the absent value of their type. The fixtures
therefore do not cover `adviceHeader`, `frontExtensions`, `coverageRegistration`,
`recordClosing`, `memoryImage`, `adviceReduction`, the two snapshots, `columns`,
`auxiliaryOpening`, `adviceOpening`, or the placeholders that the core batches hold off the base
path. Separate type checks below exercise the numbers of record groups, the presence of
port exits and the distinction between empty and nonempty integer tables. They do not
check placement-dependent widths or verify extension proofs.

## Main definitions

* `checkRun`: assemble a decoded proof from a program record and one recorded execution.

## Main results

The `#eval` requires all 16 recorded executions to yield decoded proofs. They include the
panicking counting loop, whose RAM chunk partition gives the final Sum-check degree four
(`Tests/Verifier/Stages/ReduceCycles.lean` checks that degree). The benchmark test checks
that an exponent above the transparent limit can still index a decoded proof.
-/

namespace BinaryJoltQed.Tests.Verifier.DecodedProof

open Lean BinaryJoltQed.Bytecode BinaryJoltQed.Verifier
open BinaryJoltQed.Verifier.Stages (onBasePath CoreBatch)
open BinaryJoltQed.Verifier.Stages.Arithmetic (ArithmeticFrontAt)
open BinaryJoltQed.Tests.Verifier.Fixtures
open BinaryJoltQed.Tests.Verifier.Stages

/-- Assemble a decoded proof from one recorded execution, at the base RV64I configuration and
the transparent commitment scheme. The program record gives the statement, and the proof
header gives the trace and RAM sizes. `DimsOf` then fixes a single proof of a public program
without advice and a committed table of one sheet. Fail unless the dimensions agree with those
the stage readers used, every nonce and the opening fit the type, and the two point nonces reach
the verifier's proof-of-work state in the order of the draws. -/
private def checkRun (record run : Json) : Except String Unit := do
  let bytes ← ofHex (← str run "proof")
  let (proofHeader, headerEnd) ← runHeader run bytes
  let publicStatement ← statement record
  let some ⟨dimensions, agreement⟩ := Dims.validate publicStatement proofHeader
    | throw "invalid proof dimensions"
  let admission ← admitted publicStatement proofHeader
  let geometry : BitsGeometry := ⟨dimensions.logCommittedRows⟩
  let some digest := Transparent.readCommitment proofHeader.commitment geometry
    | throw "invalid trace commitment"
  let traceTable ← get run "trace_table"
  let traceBytes := bytes.extract (← nat traceTable "start") (← nat traceTable "end")
  let some opening := Transparent.readOpening traceBytes geometry
    | throw "invalid trace opening"
  let (constraintInput, spartanOuter) ← SpartanOuter.inputs admission bytes run headerEnd
  let [constraintNonce] := constraintInput.vectors.nonces | throw "expected one constraint nonce"
  let (outputNonce, _, _) ← Memory.Read.outputNonce admission bytes run
  let routerSlots ← RouterSlots.message bytes run
  let routerCycles ← RouterCycles.message admission bytes run
  let memoryRead ← Memory.Read.message admission bytes run
  let memoryValue ← Memory.Value.message admission bytes run
  let memoryBytecode ← Memory.Bytecode.message admission bytes run
  let reduceCycles ← ReduceCycles.message admission bytes run
  if hSizes : proofHeader.logT.toNat = admission.logT ∧
      publicStatement.program.logKBytecode = admission.logKBytecode ∧
      dimensions.logKRam = admission.logKRam ∧ dimensions.widths = admission.widths then
    have hTrace := agreement.trace.trans hSizes.1
    have hBytecode := agreement.bytecode.trans hSizes.2.1
    if hBounds : constraintNonce.toNat < pointNonceBound .f2 dimensions ∧
        outputNonce.toUInt64.toNat < pointNonceBound .output dimensions ∧
        opening.words.size = 32 * 2 ^ dimensions.logCommittedRows then
      have onBase : onBasePath Configuration.rv64i dimensions = true := by
        simp [onBasePath, agreement.single, agreement.publicProgram, agreement.unadvised,
          agreement.oneSheet]
      let familyExponents : FamilyExponents Configuration.rv64i :=
        ⟨When.none rfl, When.none rfl, When.none rfl, When.none rfl, When.none rfl,
          When.none rfl⟩
      let classCounts : ClassCounts Configuration.rv64i dimensions.logT :=
        ⟨When.none rfl, When.none rfl, by simp [When.toOption, Configuration.rv64i]⟩
      let proof : DecodedProof Configuration.rv64i dimensions transparentScheme :=
        { finalPc := proofHeader.finalPc
          familyExponents
          classCounts
          adviceHeader := When.none (by simp [agreement.unadvised])
          commitment := digest
          frontExtensions :=
            ⟨ArithmeticFrontAt.ofIntegerFront rfl (When.none rfl), When.none rfl⟩
          constraintPointNonce := CoreBatch.ofBase onBase ⟨constraintNonce, hBounds.1⟩
          spartanOuter := CoreBatch.ofBase onBase (by rw [hTrace]; exact spartanOuter)
          coverageRegistration := When.none rfl
          routerSlots := CoreBatch.ofBase onBase routerSlots
          routerCycles := CoreBatch.ofBase onBase (by rw [hTrace]; exact routerCycles)
          recordClosing := When.none rfl
          outputPointNonce := When.some (by simp [agreement.single, ContinuationRole.hasOutput])
            (CoreBatch.ofBase onBase ⟨outputNonce.toUInt64, hBounds.2.1⟩)
          memoryRead := CoreBatch.ofBase onBase
            (by rw [hSizes.2.2.1, hTrace]; exact memoryRead)
          memoryImage :=
            When.none (by simp [agreement.publicProgram, ProgramForm.isCommitted])
          adviceReduction := When.none (by simp [agreement.unadvised, AdviceForm.isAdvised])
          snapshot :=
            ⟨When.none (by simp [agreement.single, ContinuationRole.hasInput]),
              When.none (by simp [agreement.single, ContinuationRole.hasOutput])⟩
          memoryValue := CoreBatch.ofBase onBase (by rw [hTrace]; exact memoryValue)
          memoryBytecode := CoreBatch.ofBase onBase (by rw [hBytecode]; exact memoryBytecode)
          reduceCycles := CoreBatch.ofBase onBase (by
            rw [hTrace, hSizes.2.2.2]
            exact reduceCycles)
          columns := When.none (by simp [agreement.oneSheet])
          opening := CommitmentScheme.Opening.ofPublic agreement.publicProgram
            ⟨opening, agreement.transparentRows, hBounds.2.2⟩
          auxiliaryOpening := When.none rfl
          adviceOpening := When.none (by simp [agreement.unadvised, AdviceForm.isAdvised]) }
      let expectedNonces := [constraintNonce, outputNonce.toUInt64]
      unless (proof.pointVerifier onBase).nonces = expectedNonces do
        throw "point nonces are out of order"
    else throw "a point nonce or the opening size is out of range"
  else throw "proof dimensions differ from the stage readers' dimensions"

-- keep: (d) every recorded proof gives a decoded proof, all seven messages at one set of dimensions
#eval fixtureCheck (Runs.checkStages "decoded proofs" fun _ => checkRun)

-- keep: (b) a registered trace can exceed the transparent opening limit.
-- CHECK: crates/binary-jolt-verifier/src/admission/descriptor/rows.rs::benchmark_sizes
-- permits trace exponents through 26 and committed row exponents through 32.
/-- A single sheet with $2^{21}$ cycles, two bytecode rows and 32 RAM words. -/
private def benchmarkDimensions : Dims where
  logT := 21
  logKRam := 5
  logKBytecode := 1
  logCommittedSheets := 0
  hTrace := by decide
  hRows := by decide
  hRam := by decide
  hBytecode := by decide
  widths := ⟨[5], [1]⟩
  hLayout := by decide
  role := .single
  program := .publicProgram
  advice := .none
  hAdviceProgram := nofun
  hAdviceRole := nofun

#guard
  let sizes := (BinaryJoltQed.Spec.benchmarkFields Configuration.rv64imZicclsm).sizes
  benchmarkDimensions.logT == 21 && sizes.traceBits benchmarkDimensions.logT &&
    sizes.committedRowBits benchmarkDimensions.logCommittedRows

#guard match Transparent.checkRows ⟨benchmarkDimensions.logCommittedRows⟩ with
  | .error (.dimension 21) => true
  | _ => false

open BinaryJoltQed.Verifier.Stages.Memory.HostedRecords
open BinaryJoltQed.Verifier.Stages.Arithmetic (closesRecords)

/-- Enable every family so that only the header distinguishes empty and occupied tables. -/
private def extensions : Configuration :=
  { m := true, xbigint := true, xkeccak := true, xgf128 := true, zbc := true, zicclsm := true }

/-- A header with no records in any family counted by exponent. -/
private def emptyExponents : FamilyExponents extensions :=
  ⟨When.some rfl 0, When.some rfl 0, When.some rfl 0, When.some rfl 0,
    When.some rfl 0, When.some rfl 0⟩

/-- The class counts of a four-cycle trace with neither M nor Xbigint records. -/
private def emptyCounts : ClassCounts extensions 2 :=
  ⟨When.some rfl (Vector.replicate mClassCount 0),
    When.some rfl (Vector.replicate bigintClassCount 0), by decide⟩

/-- The same trace budget with a single Xbigint record and no M records. -/
private def bigintCounts : ClassCounts extensions 2 :=
  ⟨emptyCounts.integer, When.some rfl #v[1, 0, 0, 0, 0, 0, 0, 0, 0, 0], by decide⟩

/-- One M record, with no Xbigint records to close. -/
private def integerCounts : ClassCounts extensions 2 :=
  ⟨When.some rfl #v[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], emptyCounts.bigint, by decide⟩

-- keep: (b) empty M coverage needs no closing, but Xbigint can require it independently
#guard !emptyCounts.integerLive && !closesRecords false emptyCounts.bigintLive &&
  !bigintCounts.integerLive && closesRecords false bigintCounts.bigintLive &&
  integerCounts.integerLive && closesRecords true integerCounts.bigintLive

-- keep: (b) identical exponent bytes can require different port messages
example (empty : ExtendedProgramTableBatch extensions emptyExponents emptyCounts)
    (bigint : ExtendedProgramTableBatch extensions emptyExponents bigintCounts) :
    Unit × PortExits :=
  (empty.portExits, bigint.portExits)

-- keep: (b) a single straddling load requires port exits without Keccak or Xbigint
example (batch : ExtendedProgramTableBatch extensions
    { emptyExponents with straddleLoad := When.some rfl 1 } emptyCounts) : PortExits :=
  batch.portExits

-- keep: (b) the two occupied partitions and two binary families each need their own group
example (batch : ExtendedProgramTableBatch extensions
    { emptyExponents with
      keccakShort := When.some rfl 1
      keccakSponge := When.some rfl 1
      gfMultiply := When.some rfl 1
      carrylessMultiply := When.some rfl 1 } emptyCounts) :
    Vector KeccakRecord 2 × Vector (List Transcript.F128) 2 × PortExits :=
  (batch.keccakRecords, (batch.binaryRecords.get rfl).outputs, batch.portExits)

-- keep: (b) an occupied sponge partition needs its own address even without short inputs
example (batch : ExtendedProgramTableBatch extensions
    { emptyExponents with keccakSponge := When.some rfl 1 } emptyCounts) :
    Vector KeccakRecord 1 :=
  batch.keccakRecords

-- keep: (b) one binary family sends one output group and needs no RAM port
example (batch : ExtendedProgramTableBatch extensions
    { emptyExponents with carrylessMultiply := When.some rfl 1 } emptyCounts) :
    Vector (List Transcript.F128) 1 × Unit :=
  ((batch.binaryRecords.get rfl).outputs, batch.portExits)

end BinaryJoltQed.Tests.Verifier.DecodedProof
