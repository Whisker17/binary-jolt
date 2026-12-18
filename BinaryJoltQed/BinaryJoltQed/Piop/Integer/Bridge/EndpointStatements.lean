import BinaryJoltQed.Piop.Integer.Bridge.Defs.SparseEndpoints

/-!
# Arithmetic claims at the entrance to coverage

The predecessor and coverage use the same witness. The exponent argument indexes
logical bits by arithmetic slot. The bridge indexes native sources by live record.

## Main definitions

`ArithmeticWitness` reads the records and `SparseOpenings` collects the sparse claims.

## Main results

* `EndpointRegistrationExists` constructs the endpoints with the prepared source order.
* `SignedDivWeights` identifies both contributions of a complemented bit.
* `EndpointClaimsIff` identifies the native claims in the two indexings.
* `EndpointRegistrationIff` transfers the claims to the arithmetic front's output language.
* `ArithmeticOperandsOfBridge` supplies the operands and class checks of each live slot.
* `ArithmeticIntegerRecords` gives the machine's integer-record obligation.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge

open Interactive Verifier.Transcript Records

-- CHECK: crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer
-- checks the composition. `registration_of_composition` supplies the endpoints and indices.
/-- Registration is possible exactly when the configured layout agrees and the
prepared list contains precisely the sources of the native and membership claims.
Strict ordering fixes their indices. The construction keeps the original commitment
and every prepared gather, even if several endpoints name the same source. -/
def EndpointRegistrationExists : Prop :=
  ∀ {O : OracleBundle} (view : BridgeView O) (witness : ArithmeticWitness view)
    (stage : IntegerStage) (split : stage.Split) (reported : SparseOpenings witness.sparse),
    (witness.layout = stage.plan.layout ∧
      ∀ source, source ∈ view.composition ↔ source = .advice ∨ source = .imm ∨
        ∃ endpoint ∈ witness.endpoints stage split reported, endpoint.source = source) ↔
    ∃ order : SourceOrder view.sourceCount, List.ofFn order.source = view.composition ∧
      let updated : BridgeView O :=
        { view with registration := ⟨order, view.registration.placement⟩ }
      let placed : ArithmeticWitness updated :=
        ⟨witness.layout, witness.admitted, witness.counts, witness.sparse, witness.blocks,
          witness.advice, witness.auxiliary⟩
      placed.ListsEndpoints stage split reported

-- CHECK: crates/binary-jolt-verifier/src/bitz/leaves/source.rs::LeafSource::reads
-- supplies both terms of the sum in `signed_div_weights`.
/-- Each complemented advice column contributes its coefficient once to the
advice bit and once to the Rs1 sign. The sign is bit 31 for DIVW and 63 for DIV.
`crates/binary-jolt-verifier/src/bitz/leaves/compile.rs::original` -/
def SignedDivWeights (stage : IntegerStage) (split : stage.Split) : Prop :=
  ∀ (opcode : MOpcode) (bit : Fin opcode.width) (slot : Fin (2 ^ stage.plan.layout.logSlots)),
    opcode.shape = .div →
    let column := 3 * opcode.width + bit.val
    let weight := columnWeight stage.plan (stage.originalWeight split) slot column
    let reads := (columnReads opcode)[column]?.getD []
    let coefficient := fun (source : RecordSource) (index : ℕ) =>
      weight * (reads.map fun term =>
        if term.1 = source ∧ term.2 = index then (1 : F128) else 0).sum
    coefficient (.word .advice) bit = weight ∧ coefficient (.word .rs1) (opcode.width - 1) = weight

-- CHECK: crates/binary-jolt-verifier/src/bitz/leaves/compile.rs::original
-- uses both reads of a complemented bit. `sourceSplit_reconstructs` accounts for
-- the padding and `registration_of_composition` constructs the registered endpoints.
/-- Registration preserves and reflects the native leaf and sparse claims together
with class membership. The configured split assigns each complemented DIV bit to
both advice and the dividend sign. The public padding corrects the combined value
once, before the live split. One-hot pointers and positions identify the native
reads on the trace with the words and digits of each record.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
def EndpointClaimsIff : Prop :=
  ∀ {O : OracleBundle} (view : BridgeView O) (witness : ArithmeticWitness view)
    (stage : IntegerStage) (split : stage.Split) (reported : SparseOpenings witness.sparse)
    (data : O.Data),
    witness.ListsEndpoints stage split reported →
    view.pointer.OneHot view.live data → Protocol.PositionSelected (fieldTable (view.trace data)) →
    let weight := stage.originalWeight split
    let bits := stage.plan.bitsOf (witness.live data)
    SignedDivWeights stage split ∧
    (∑ bit, weight bit * Integer.bitValue (bits bit)) =
      paddingValue stage.plan weight +
        ∑ piece, ∑ bit, stage.catalogue.binding.weight weight piece bit * Integer.bitValue (bits bit) ∧
    ((view.registration.endpointValues, data) ∈ coverageInputLanguage view ↔
      (∀ claim ∈ (stage.claims split).normalized.native, claim.Holds bits) ∧
      reported.NativeHolds (witness.sources data) ∧ MembershipHolds view data)

-- CHECK: crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream
-- uses one front. `committed_view` and `registered_front` construct its registered commitment.
-- `pointer_identities_iff` and `selected_chunks` give the pointer and row checks.
/-- Coverage authenticates the native conjunct of the front's output language on
the original sheets. The remaining claims concern the preceding statement, decoder,
advice and partial tables. Membership identifies the pointed rows as ADVICE rows,
where the unmasked destination read agrees with the front's machine read. -/
def EndpointRegistrationIff : Prop :=
  EndpointClaimsIff ∧
  ∀ {O : OracleBundle} (view : BridgeView O) (context : FrontOn view)
    (split : context.front.stage.Split) (reported : SparseOpenings (context.witness split).sparse)
    (data : O.Data) (earlier : context.front.stage.Stage),
    context.Registered split reported →
    view.pointer.OneHot view.live data → Protocol.PositionSelected (fieldTable (view.trace data)) →
    BytecodeSelected view data →
    let stage := context.front.stage
    let output := context.data data
    let bits := stage.bits output.1
    let claims := stage.claims split
    (MembershipHolds view data →
      stage.projection.f output.1 = stage.plan.bitsOf ((context.witness split).live data) ∧
      stage.plan.bitsOf ((context.witness split).live data) = bits) ∧
    (((view.registration.endpointValues, data) ∈ coverageInputLanguage view ∧
      (earlier, output.1) ∈ stage.carried ∧
      (∀ claim ∈ claims.decoder, claim.Holds bits) ∧
      (∀ claim ∈ claims.normalized.advice, claim.Holds bits) ∧
      (∀ level, (claims.normalized.auxiliary level).HoldsOnTable (stage.levels.tablesOf output.2 level))) ↔
      ((earlier, split), output) ∈ stage.outputLanguage ∧
        reported.NativeHolds ((context.witness split).sources data) ∧ MembershipHolds view data)

/-- Every pointed record passes its class checks on the three words read at that slot.
The arithmetic equations and sparse relations must use the same records. The residual
bound is the one required by the arithmetic layout's integer system.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement` -/
def ArithmeticOperandsOfBridge : Prop :=
  ∀ {O : OracleBundle} (view : BridgeView O) (witness : ArithmeticWitness view)
    (hBound : witness.layout.ResidualBounded) (input : PrologueInput witness.sparse) (data : O.Data),
    IntegerEquationsHold (witness.layout.toIntegerSystem hBound)
      (witness.layout.logicalVector (witness.live data)) →
    witness.sparse.SparseRelationsHold input (witness.sources data) →
    ∀ (slot : Fin (2 ^ view.logRecords)) opcode localIndex, slot.val < view.live →
      view.registration.placement.recordAt slot = some (opcode, localIndex) →
      let record := witness.live data opcode localIndex
      MRecordChecks opcode record ∧ record.rs1 = view.recordWord .rs1 data slot ∧
        record.rs2 = view.recordWord .rs2 data slot ∧ record.rd = view.recordWord .rdOut data slot

/-- The arithmetic checks on the bridge witness imply the machine's integer-record
entry. Bytecode selection and membership identify each operation, while the pointer
and parity checks ensure that every active cycle has a checked record.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage` -/
def ArithmeticIntegerRecords : Prop :=
  ∀ {O : OracleBundle} (view : BridgeView O) (witness : ArithmeticWitness view)
    (hBound : witness.layout.ResidualBounded) (input : PrologueInput witness.sparse) (data : O.Data),
    IntegerEquationsHold (witness.layout.toIntegerSystem hBound)
      (witness.layout.logicalVector (witness.live data)) →
    witness.sparse.SparseRelationsHold input (witness.sources data) →
    BytecodeSelected view data → view.pointer.OneHot view.live data → ParityCoverage view data →
    MembershipHolds view data →
    Constraints.Run.IntegerRecordsHold view.bytecode.configuration view.admitted.widths
      (fieldTable (view.trace data)) (view.straddles data) view.bytecode.pub

end BinaryJoltQed.Piop.Integer.Bridge
