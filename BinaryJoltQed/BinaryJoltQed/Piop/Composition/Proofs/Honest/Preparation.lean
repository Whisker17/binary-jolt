import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Configured
import BinaryJoltQed.Piop.Ledger.Proofs.Records
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Composition

/-!
# Preparing the honest record and column claims

The cycle output fixes the word and cycle points before the verifier draws the
shared coefficients. Both projections of the draw use the original oracle data.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction OracleComp Verifier.Transcript Integer.Bridge Hosted Reduce.Cycles

variable {bundle : OracleBundle}

/-- Splitting the shared challenge leaves the original oracle bundle intact. -/
private theorem preparation_data (view : BridgeView bundle)
    (certificate : PointerCertificateView view) (cycle : Fin view.logT → F128)
    {n : ℕ} (input : RecordPreparationInput view.sourceCount n) (data : bundle.Data)
    (transcript : OracleTranscript (Ledger.sharedRecordProtocolSpec view certificate n)) :
    ((Ledger.prepareSharedRecords view certificate cycle n input).evalClaim data transcript).2 =
      data := by
  obtain ⟨contribution, draws, ⟨⟩⟩ := transcript
  rfl

/-- The certified pointers and the cycle count establish both checks at the reported point. -/
private theorem preparation_residuals (host : CycleHost bundle)
    (certificate : PointerCertificateView host.view) (output : host.Output) (data : bundle.Data)
    (hot : host.view.pointer.OneHot host.view.live data) (parity : ParityCoverage host.view data) :
    host.residualsAt certificate output data := by
  obtain ⟨certified, coverage⟩ := pointer_identities_iff host.view certificate data
  refine ⟨certified.mpr hot _, ?_⟩
  rw [CertificateProofs.count_eq certificate data]
  exact coverage.mpr parity _

/-- Every honest shared draw produces a true record sum and a true folded column read. -/
theorem prepare_shared_honest (host : CycleHost bundle)
    (certificate : PointerCertificateView host.view) (statement : host.Statement)
    (output : host.batch.Out) (data : bundle.Data) (agree : host.OpeningsAgree)
    (valid : (output, data) ∈ Router.Cycles.configuredOutputLanguage host.configured none)
    (hot : host.view.pointer.OneHot host.view.live data) (parity : ParityCoverage host.view data) :
    ∀ o ∈ support ((Ledger.prepareSharedRecords host.view certificate (host.cyclePoint output.1)
      host.readCount (host.projectInput output.1)).jointRunAux () data true),
      o.2.2 = some o.2.1.1 ∧ o.2.1.1.2 = data ∧
        (o.2.1.1.1, data) ∈ recordPreparationOutputLanguage host.view certificate host.weights
          (host.bitPoint output.1) (host.cyclePoint output.1) host.reads := by
  have checks := preparation_residuals host certificate output.1 data hot parity
  have input := ((cycle_preparation_iff host certificate statement output data agree).2.mp
    ⟨valid, checks⟩).2
  have perfect := perfect_of_complete (Ledger.shared_records_complete host.view certificate
    host.weights (host.bitPoint output.1) (host.cyclePoint output.1) host.reads)
  intro o ho
  obtain ⟨accepted, prepared⟩ := perfect (host.projectInput output.1, data) () input o ho
  have retained : o.2.1.1.2 = data := by
    rw [Choreo.jointRunAux_claim_eq_evalClaim (Ledger.prepareSharedRecords host.view certificate
      (host.cyclePoint output.1) host.readCount (host.projectInput output.1)) () data true o ho]
    exact preparation_data host.view certificate (host.cyclePoint output.1)
      (host.projectInput output.1) data o.1
  refine ⟨accepted, retained, ?_⟩
  rw [← retained]
  exact prepared

/-- The first coefficients weight the pointer claim and the remaining ones fold the reads. -/
theorem prepared_claims (host : BytecodeHost bundle)
    (native : Memory.Bytecode.ConfiguredInput host.view.admitted host.view.bytecode host.occupancy)
    (ports : Reduce.Ports.PortInput host.schedule.geometry) {readCount : ℕ}
    (reads : Fin readCount → BridgeRead)
    (prepared : RecordPreparationInput host.view.sourceCount readCount ×
      RecordPreparation host.view host.certificate readCount)
    (data : bundle.Data) (plan : ReadPlanMatches host.view reads)
    (draws : host.draws = prepared.2.pointerDraws)
    (valid : (prepared, data) ∈ recordPreparationOutputLanguage host.view host.certificate
      host.weights (prefixHead wordBits native.base.points.x) native.base.points.r₃ reads) :
    let projected := host.projectInput native ports reads prepared
    host.batch.recordHolds native projected.1.record data ∧
      ∀ record : StageInput host.view.admitted, pointOf record.r₃ = native.base.points.r₃ →
        ∀ claim ∈ projected.2, termsSum ((committedTable host.view).traceRow data)
          (addedClaimTerms record ![claim] ![1]) = claim.value := by
  dsimp only [BytecodeHost.projectInput]
  constructor
  · change recordInputClaim host.draws prepared.1.pushed prepared.2.contribution =
      cubeSum (recordSummand host.view host.certificate host.weights
        (prefixHead wordBits native.base.points.x) native.base.points.r₃ host.draws data)
    rw [draws]
    exact valid.1
  · intro record samePoint
    rw [bridge_column_claim_iff _ _ _ _ _ _ _ plan, samePoint]
    exact valid.2

end BinaryJoltQed.Piop.Composition
