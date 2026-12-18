import BinaryJoltQed.Piop.Integer.Defs.SharedCycle

/-!
# The router's shared draws test pointer validity and coverage

The cycle host binds one more coordinate of every residual in each round. A false
identity can become true on at most two challenges. The cycle gather already needs
degree two in every round, so the host's ledger covers this test.

## Main definitions

* `CycleResidualsAtStart` and `CycleResidualsAtExit` identify the two boundary languages.
* `CycleResidualRootsLe` and `SharedCycleDegrees` give the bound at each shared draw.
* `SharedCycleComplete`, `SharedCycleRoundByRoundSound` and `SharedCycleKnowledgeSound`
  include the pointer and coverage obligations in the host reduction.
* `BridgeHoldsOfSharedCycle` relates the decoded records to the global bridge identities.

## Main results

The corresponding theorems are in `Piop/Integer/Proofs/SharedCycle.lean`.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Interaction OracleComp Hosted Bridge Verifier.Transcript

/-- **The initial residuals vanish exactly for valid pointers and full coverage.**
The identity for every mirror point forces the digit polynomial to contain one factor
per bit, either $X$ or $1 + X$. The restored zero digit fixes its scale. The
padding check then forces every dead digit to be zero.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::MirrorCertificate::residual` -/
def CycleResidualsAtStart : Prop :=
  ∀ {bundle : OracleBundle} {view : BridgeView bundle} (columns : PointerColumns view)
    (data : bundle.Data),
    columns.ResidualsVanish data (bound := 0) Fin.elim0 ↔
      (∀ cycle, liveCountTable view data cycle = view.adviceTable data cycle) ∧
      columns.Valid data

/-- **A false residual can disappear at at most two values of the next coordinate.**
Fix a continuation witnessing failure. The resulting polynomial in that coordinate
is nonzero and has degree at most two, even for the reflected digit product. -/
def CycleResidualRootsLe : Prop :=
  ∀ {bundle : OracleBundle} {view : BridgeView bundle} (columns : PointerColumns view)
    (data : bundle.Data) (bound : ℕ), bound < view.logT → ∀ draws : Fin bound → F128,
    ¬ columns.ResidualsVanish data draws →
      ∃ exceptional : Finset F128, exceptional.card ≤ 2 ∧ ∀ draw : F128,
        columns.ResidualsVanish data
          (Fin.snoc (α := fun _ : Fin (bound + 1) => F128) draws draw) →
        draw ∈ exceptional

/-- **The gather covers the residuals' degree in every cycle round.** Equal window
lengths ensure the gather is active from the first draw.
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::CycleGather::new` -/
def SharedCycleDegrees : Prop :=
  ∀ {bundle : OracleBundle} {view : BridgeView bundle} (plan : CyclePlan view)
    (shape : NativeShape), shape.rounds = view.logT →
    ∀ round, 2 ≤ degreeSchedule shape [plan.shape] round

/-- **The digit product opens the pointer table even on malformed indicators.**
The chunks use disjoint coordinates, so their product is the multilinear extension.
`crates/binary-jolt-verifier/src/bitz/bridge/certificate.rs::PointerCertificate::terminal` -/
def SharedDigitsMatchPointer : Prop :=
  ∀ {bundle : OracleBundle} {view : BridgeView bundle} (batch : SharedCycle view)
    (data : bundle.Data) (point : Fin view.logT → F128),
    DigitsMatchPointer (batch.certificateAt point) data point

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare
-- uses one vector for the mirror check and the padding read at the host point.
/-- **At the host point the residuals are exactly the remaining record inputs.**
The host output supplies the pushed weights and reads. The native table identities
identify the advice value and fix the number of draws.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare` -/
def CycleResidualsAtExit : Prop :=
  ∀ {bundle : OracleBundle} {view : BridgeView bundle} {shape : NativeShape}
    (batch : SharedCycle view) (native : NativePart bundle shape)
    (output : HostOutput shape [batch.plan.shape]) (data : bundle.Data),
    batch.plan.NativeTablesAgree batch.pending native →
    (output, data) ∈ hostOutputLanguage native
      (singleMember (batch.plan.member batch.weights batch.pending)) →
    let point := tailPoint view.logT output.1
    batch.columns.ResidualsVanish data point ↔
      (batch.plan.recordInput output, data) ∈ recordPreparationInputLanguage view
        (batch.certificateAt point) batch.weights batch.pending.bitPoint point batch.plan.reads.get

/-- **Valid pointers and coverage give the honest record inputs at every host point.**
The native terminal and table identities ensure that the verifier accepts the joint sum
and that the advice opening names the same table as the coverage identity. -/
def SharedCycleComplete : Prop :=
  ∀ {bundle : OracleBundle} {view : BridgeView bundle} {shape : NativeShape}
    (batch : SharedCycle view) (native : NativePart bundle shape),
    NativeTermsAgree native → batch.plan.NativeTablesAgree batch.pending native →
    ∀ oracle : StatefulOracle unifSpec
      (challengeSpec oracleRoles (hostProtocolSpec shape [batch.plan.shape])),
      (Choreo.oracleReduction (hostProtocol native
        (singleMember (batch.plan.member batch.weights batch.pending)))).completeness oracle
        {input | input.1 ∈ batch.inputLanguage native}
        {output | output.1 ∈ batch.outputLanguage native} 0

/-- **Round-by-round soundness of the shared cycle draws.** The native and bridge
tables must agree for the gather terminal. At a false state one can fix either a
false residual or a false Sum-check claim before the draw. The larger degree bounds
the error, so each cycle draw costs the scheduled degree divided by the field size. -/
def SharedCycleRoundByRoundSound : Prop :=
  ∀ {bundle : OracleBundle} {view : BridgeView bundle} {shape : NativeShape}
    (batch : SharedCycle view) (native : NativePart bundle shape),
    NativeTermsAgree native → batch.plan.NativeTablesAgree batch.pending native →
    (Choreo.oracleVerifier (hostProtocol native
      (singleMember (batch.plan.member batch.weights batch.pending)))).rbrSoundness
      (batch.inputLanguage native) (batch.outputLanguage native)
      (hostRbrError shape [batch.plan.shape])

/-- **Knowledge soundness uses the same shared draws and ledger.** The indicators
remain in the original oracles. The native identities identify the tables as in
`SharedCycleRoundByRoundSound`. -/
def SharedCycleKnowledgeSound : Prop :=
  ∀ {bundle : OracleBundle} {view : BridgeView bundle} {shape : NativeShape}
    (batch : SharedCycle view) (native : NativePart bundle shape),
    NativeTermsAgree native → batch.plan.NativeTablesAgree batch.pending native →
    (Choreo.oracleVerifier (hostProtocol native
      (singleMember (batch.plan.member batch.weights batch.pending)))).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ batch.inputLanguage native)
      (fun _ _ output (_ : Unit) => output ∈ batch.outputLanguage native)
      (hostRbrError shape [batch.plan.shape])

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register
-- fixes both the membership sources and the placement for this batch.
/-- **The global cycle obligations supply the decoded pointers and coverage.**
The placement fixes how the decoder reads each committed digit. The gather and
membership checks supply the virtual source identities and opcode checks separately.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
def BridgeHoldsOfSharedCycle : Prop :=
  ∀ {bundle : OracleBundle} {view : BridgeView bundle} {shape : NativeShape}
    (batch : SharedCycle view) (native : NativePart bundle shape)
    (layout : ConfiguredLayout) (witness : layout.Witness)
    (claims : Fin (shape.claimCount + [batch.plan.shape].length) → F128) (data : bundle.Data),
    batch.columns.Placement layout witness view.registration data →
    VirtualAgreesWithTrace view data → MembershipHolds view data →
    (claims, data) ∈ batch.inputLanguage native →
    layout.BridgeHolds witness view data

end BinaryJoltQed.Piop.Integer
