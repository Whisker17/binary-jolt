import BinaryJoltQed.Piop.Integer.Bridge.Defs.Certificate
import BinaryJoltQed.Piop.Integer.Bridge.Defs.Gather

/-!
# Record preparation and the record member

After `router.cycles`, the cycle gather has left one pushed weight
$W_j(r_{\mathrm{bit}}, r_3)$ per source and the column reads at the native cycle point $r_3$.
Record preparation turns them into one claim over the record slots:
1. the prover sends the M table's coverage contribution
   $\mathrm{count}_M = \sum_{i < \mathit{live}} P_i(r_3)$, and the verifier checks the advice
   coverage equation $\mathrm{count}_M + \mathrm{count}_{\mathrm{other}} = \mathrm{Advice}(r_3)$;
2. the verifier draws, in one vector, one coefficient $c_j$ per gather, the coverage
   coefficient $\beta$, the certificate point $\tau$ of $m$ coordinates, and the mirror
   coefficients of the pointer certificate, followed by one coefficient $\gamma_k$ per read.
3. the input claim of the record member is $\sum_j c_j W_j(r_{\mathrm{bit}}, r_3) + \beta \,
   \mathrm{count}_M$;
4. the verifier uses the suffix of the same draw to fold the reads into one
   `Bits` claim $\sum_k \gamma_k \, \mathrm{read}_k$ for the cycle reduction.

The record member of `memory.bytecode` proves the input claim over the $m$ record variables:
$$\sum_i \bigl(\Omega_c(i, r_{\mathrm{bit}}) + \beta [i < \mathit{live}]\bigr) \prod_u D_u(i)
  + \mathrm{eq}(\tau, i) \, \mathrm{res}(i),$$
with the pointer digits $D_u$ at $r_3$ and the certificate's mirror and padding residual. With
one reserved rank ($m = 0$) the member has no round, and the host scales its constant by the idle
factor of every round. Without reserved M ranks the verifier checks the coverage equation with $\mathrm{count}_M = 0$, and draws nothing.

## Main definitions

* `PointerCertificateView`, `digitProduct`, `DigitsMatchPointer`, `PointerCertified`: the pointer
  certificate's reads and residual.
* `RecordPreparationInput`, `RecordPreparation`, `recordPreparationProtocolSpec`,
  `prepareRecords`, `recordPreparationRbrError`: record preparation.
* `recordInputClaim`, `columnValue`, `recordWeightTable`: what it computes.
* `recordPreparationInputLanguage`, `recordPreparationOutputLanguage`, `recordTraceLanguage`:
  its languages and the trace facts behind its input.
* `recordSummand`, `recordMember`: the record member of `memory.bytecode`.
* `emptyRecordPreparation`: the advice coverage check without reserved M ranks.

## Main results

The security statements and degree bounds are in `Bridge.Statements`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge

open scoped ENNReal Interactive.Choreo.ProtocolNotation
open Interactive Interaction PFunctor FreeM Verifier.Transcript Piop.Hosted

variable {O : OracleBundle}

variable {view : BridgeView O}

/-- **The input statement of record preparation**: the pushed weights and the column read values
that the cycle gather output, the `ADVICE` lane at $r_3$, and the other advice families' record
counts at $r_3$ (from the router's native values). -/
structure RecordPreparationInput (sourceCount readCount : ℕ) where
  /-- The pushed weights $W_j(r_{\mathrm{bit}}, r_3)$, one per source. -/
  pushed : Fin sourceCount → F128
  /-- The column read values, in read-plan order. -/
  reads : Fin readCount → F128
  /-- $\mathrm{Advice}(r_3)$. -/
  advice : F128
  /-- The other advice families' counts at $r_3$. -/
  otherCounts : F128

/-- The length of the pointer certificate vector: one coefficient per gather, the coverage
coefficient, the $m$ coordinates of the certificate point, and the mirror coefficients. -/
abbrev pointerDrawCount (view : BridgeView O) (certificate : PointerCertificateView view) : ℕ :=
  view.sourceCount + (1 + (view.logRecords + certificate.mirrorCount))

/-- **The output statement of record preparation**: the coverage contribution
$\mathrm{count}_M$, the pointer certificate vector, and the read coefficients $\gamma_k$. -/
structure RecordPreparation (view : BridgeView O) (certificate : PointerCertificateView view)
    (readCount : ℕ) where
  /-- The coverage contribution $\mathrm{count}_M$. -/
  contribution : F128
  /-- The pointer certificate vector. -/
  pointerDraws : Fin (pointerDrawCount view certificate) → F128
  /-- The read coefficients $\gamma_k$, one per column read. -/
  readCoefficients : Fin readCount → F128

/-- The gather coefficients $c_j$ of a pointer certificate vector. -/
def gatherCoefficients {certificate : PointerCertificateView view}
    (draws : Fin (pointerDrawCount view certificate) → F128) : Fin view.sourceCount → F128 :=
  fun source => draws (Fin.castAdd _ source)

/-- The coverage coefficient $\beta$ of a pointer certificate vector. -/
def coverageCoefficient {certificate : PointerCertificateView view}
    (draws : Fin (pointerDrawCount view certificate) → F128) : F128 :=
  draws (Fin.natAdd view.sourceCount (Fin.castAdd _ 0))

/-- The certificate point $\tau$ of a pointer certificate vector. -/
def certificatePoint {certificate : PointerCertificateView view}
    (draws : Fin (pointerDrawCount view certificate) → F128) : Fin view.logRecords → F128 :=
  fun coordinate => draws (Fin.natAdd view.sourceCount (Fin.natAdd 1 (Fin.castAdd _ coordinate)))

/-- The mirror coefficients of a pointer certificate vector. -/
def mirrorCoefficients {certificate : PointerCertificateView view}
    (draws : Fin (pointerDrawCount view certificate) → F128) :
    Fin certificate.mirrorCount → F128 :=
  fun index => draws (Fin.natAdd view.sourceCount (Fin.natAdd 1 (Fin.natAdd _ index)))

/-- **The input claim of the record member**:
$\sum_j c_j W_j(r_{\mathrm{bit}}, r_3) + \beta \, \mathrm{count}_M$.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare` -/
def recordInputClaim {certificate : PointerCertificateView view}
    (draws : Fin (pointerDrawCount view certificate) → F128)
    (pushed : Fin view.sourceCount → F128) (contribution : F128) : F128 :=
  ∑ source, gatherCoefficients draws source * pushed source +
    coverageCoefficient draws * contribution

/-- **The folded column claim** $\sum_k \gamma_k \, \mathrm{read}_k$ that record preparation
hands to the cycle reduction.
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::column_claim` -/
def columnValue {readCount : ℕ} (coefficients reads : Fin readCount → F128) : F128 :=
  ∑ read, coefficients read * reads read

/-- **The batched record weight** at the word-bit point:
$\Omega_c(i, r_{\mathrm{bit}}) = \sum_j c_j \, \Omega_j(i, r_{\mathrm{bit}})$.
`crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::Omega::add_scaled` -/
def recordWeightTable
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (bitPoint : Fin wordBits → F128) (coefficients : Fin view.sourceCount → F128) :
    Fin (2 ^ view.logRecords) → F128 :=
  fun record => ∑ source, coefficients source *
    weightAtBit (gatherWeights source) bitPoint record

/-- **The messages and challenges of record preparation**: the prover's coverage contribution,
then one vector of certificate and read coefficients. -/
abbrev recordPreparationProtocolSpec (view : BridgeView O)
    (certificate : PointerCertificateView view) (readCount : ℕ) : OracleProtocolSpec :=
  OracleProtocolSpec.message F128 fun _ =>
    OracleProtocolSpec.challenge (Fin (pointerDrawCount view certificate + readCount) → F128)
      OracleProtocolSpec.done

/-- **Record preparation with reserved M ranks.** The input is the cycle gather's outputs and the
advice values at $r_3$, with the oracles attached.
1. The prover sends the coverage contribution $\mathrm{count}_M$, the live records' digit
   products at $r_3$, which for one-hot digits is their pointer indicator mass at $r_3$; the
   verifier checks
   $\mathrm{count}_M + \mathrm{count}_{\mathrm{other}} = \mathrm{Advice}(r_3)$ and absorbs it.
2. The verifier draws the certificate vector followed by one coefficient per column read
   in the same challenge node (`PhaseSite::PointerCertificate`).
The output carries the input, the contribution and the two parts of that vector; the record member's input claim is
`recordInputClaim` and the folded read claim is `columnValue`.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare`,
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage`,
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::column_claim` -/
def prepareRecords (view : BridgeView O) (certificate : PointerCertificateView view)
    (cyclePoint : Fin view.logT → F128) (readCount : ℕ) :
    Choreo.OracleScript (RecordPreparationInput view.sourceCount readCount) O
      (RecordPreparationInput view.sourceCount readCount ×
        RecordPreparation view certificate readCount) O
      (recordPreparationProtocolSpec view certificate readCount) :=
  protocol
    input input, oracles data
    prover sends contribution : F128 := ∑ record : Fin (2 ^ view.logRecords),
      if (record : ℕ) < view.live then digitProduct certificate data cyclePoint record else 0
    verifier checks "advice coverage" : contribution + input.otherCounts = input.advice
    verifier sends challenge draws : Fin (pointerDrawCount view certificate + readCount) → F128
    output (input, ⟨contribution, draws ∘ Fin.castAdd readCount,
      draws ∘ Fin.natAdd (pointerDrawCount view certificate)⟩), oracles data

/-- **Record preparation without reserved M ranks.** The verifier checks the advice coverage
equation with $\mathrm{count}_M = 0$ and draws nothing.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`,
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare` -/
def emptyRecordPreparation {sourceCount readCount : ℕ} :
    Choreo.OracleScript (RecordPreparationInput sourceCount readCount) O Unit O
      OracleProtocolSpec.done :=
  protocol
    input input, oracles data
    verifier checks "advice coverage" : 0 + input.otherCounts = input.advice
    output (), oracles data

/-- **The true inputs of record preparation**, what the protocol reduces: each pushed weight is
the record sum $\sum_i \Omega_j(i, r_{\mathrm{bit}}) \prod_u D_u(i)$, the advice values satisfy
the coverage identity at $r_3$ with the live digit products, the reads are the true reads at
$(r_{\mathrm{bit}}, r_3)$, and the pointer certificate holds. It holds only what the protocol
checks; `RecordInputOfTrace` derives it from the trace facts. -/
def recordPreparationInputLanguage (view : BridgeView O)
    (certificate : PointerCertificateView view)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (bitPoint : Fin wordBits → F128) (cyclePoint : Fin view.logT → F128) {readCount : ℕ}
    (reads : Fin readCount → BridgeRead) :
    Set (RecordPreparationInput view.sourceCount readCount × O.Data) :=
  {input |
    (∀ source, input.1.pushed source = ∑ record : Fin (2 ^ view.logRecords),
      weightAtBit (gatherWeights source) bitPoint record *
        digitProduct certificate input.2 cyclePoint record) ∧
    (∑ record : Fin (2 ^ view.logRecords),
      if (record : ℕ) < view.live then digitProduct certificate input.2 cyclePoint record else 0) +
        input.1.otherCounts = input.1.advice ∧
    (∀ read, input.1.reads read = readValue view input.2 bitPoint cyclePoint (reads read)) ∧
    PointerCertified certificate input.2 cyclePoint}

/-- **The cycle-level facts behind record preparation**: the pushed weights and the reads are
the cycle gather's true outputs at $(r_{\mathrm{bit}}, r_3)$, the advice values are the router's
true values at $r_3$, the coverage identity holds at every cycle, the digits are one-hot
with zero padding, and the gather weights vanish off the live records. -/
def recordTraceLanguage (view : BridgeView O)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (bitPoint : Fin wordBits → F128) (cyclePoint : Fin view.logT → F128) {readCount : ℕ}
    (reads : Fin readCount → BridgeRead) :
    Set (RecordPreparationInput view.sourceCount readCount × O.Data) :=
  {input |
    (∀ source, input.1.pushed source = multilinearAt cyclePoint
      (atBitPoint bitPoint (pushedWeightTable view (gatherWeights source) input.2))) ∧
    (∀ read, input.1.reads read = readValue view input.2 bitPoint cyclePoint (reads read)) ∧
    input.1.advice = multilinearAt cyclePoint (view.adviceTable input.2) ∧
    input.1.otherCounts = multilinearAt cyclePoint (view.otherCountTable input.2) ∧
    (∀ cycle, liveCountTable view input.2 cycle + view.otherCountTable input.2 cycle =
      view.adviceTable input.2 cycle) ∧
    view.pointer.OneHot view.live input.2 ∧
    ∀ source, WeightsOnLive view.live (gatherWeights source)}

/-- **The record summand** over the record variables:
$\bigl(\tilde\Omega_c(X, r_{\mathrm{bit}}) + \beta \, \widetilde{\mathrm{live}}(X)\bigr)
\prod_u \tilde D_u(X) + \mathrm{eq}(\tau, X) \, \mathrm{res}(X)$, capped at the degree
$\max(d + 1, 3)$.
`crates/binary-jolt-verifier/src/bitz/bridge/records.rs::RecordRelation::masked_terminal`,
`crates/binary-jolt-verifier/src/bitz/bridge/certificate.rs::PointerCertificate::terminal` -/
def recordSummand (view : BridgeView O) (certificate : PointerCertificateView view)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (bitPoint : Fin wordBits → F128) (cyclePoint : Fin view.logT → F128)
    (draws : Fin (pointerDrawCount view certificate) → F128) (data : O.Data) :
    MvPolynomial (Fin view.logRecords) F128 :=
  (tableExtension (recordWeightTable gatherWeights bitPoint (gatherCoefficients draws)) +
      MvPolynomial.C (coverageCoefficient draws) * liveMask view.logRecords view.live) *
    ∏ u, tableExtension (certificate.readTable data cyclePoint (mirrorCoefficients draws) (certificate.digit u)) +
  tableExtension (fun record => cubeWeight (certificatePoint draws) record) *
    MvPolynomial.aeval
      (fun read : Option (Fin certificate.readCount) => read.elim
        (liveMask view.logRecords view.live)
        fun k => tableExtension (certificate.readTable data cyclePoint (mirrorCoefficients draws) k))
      (certificate.residual cyclePoint (mirrorCoefficients draws))

/-- The record member runs over the record slots. The digit product needs degree $d+1$ and
the masked residual needs degree three. The prover reports one value per certificate read.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RecordReduction::planned_degrees` -/
def recordShape (view : BridgeView O) (certificate : PointerCertificateView view) :
    MemberShape where
  windowLength := view.logRecords
  degrees := fun _ => max (certificate.digitCount + 1) 3
  degrees_pos := fun _ => lt_of_lt_of_le (by decide : 0 < 3) (le_max_right _ _)
  outputCount := certificate.readCount
  defers := false

/-- **The record member of `memory.bytecode`**: $m$ record rounds of degree $\max(d + 1, 3)$
over `recordSummand`. At its point $\rho$ it outputs the certificate reads, the digits first, and
its terminal is $\bigl(\tilde\Omega_c(\rho, r_{\mathrm{bit}}) + \beta \,
\mathrm{prefixMass}(\rho)\bigr) \prod_u D_u + \mathrm{eq}(\tau, \rho) \,
\mathrm{res}(\mathrm{reads}, \mathrm{prefixMass}(\rho))$. It does not defer. With $m = 0$ it has
no round.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RecordCheck`,
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RecordReduction::planned_degrees`,
`crates/binary-jolt-verifier/src/hosting.rs::Hosting::before_bigint_records` -/
def recordMember (view : BridgeView O) (certificate : PointerCertificateView view)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (bitPoint : Fin wordBits → F128) (cyclePoint : Fin view.logT → F128)
    (draws : Fin (pointerDrawCount view certificate) → F128) :
    HostedMember O (recordShape view certificate) where
  summand := fun data => boundedPolynomial (max (certificate.digitCount + 1) 3)
    (recordSummand view certificate gatherWeights bitPoint cyclePoint draws data)
  degreeOf_summand_le := fun data round =>
    degreeOf_boundedPolynomial_le _
      (recordSummand view certificate gatherWeights bitPoint cyclePoint draws data) round
  outputs := fun data point read =>
    multilinearAt point (certificate.readTable data cyclePoint (mirrorCoefficients draws) read)
  expectedFinalClaim := fun host =>
    let point := host.windowPoint
    let values := host.ownOutputs
    (multilinearAt point (recordWeightTable gatherWeights bitPoint (gatherCoefficients draws)) +
        coverageCoefficient draws * liveMass point view.live) *
      ∏ u, values (certificate.digit u) +
    Records.pointEq (certificatePoint draws) point *
      MvPolynomial.eval
        (fun read : Option (Fin certificate.readCount) => read.elim (liveMass point view.live)
          values)
        (certificate.residual cyclePoint (mirrorCoefficients draws))

/-- **The true outputs of record preparation**: the record member's input claim is the sum of
its summand over the record cube, and the folded column claim is the folded true reads. -/
def recordPreparationOutputLanguage (view : BridgeView O)
    (certificate : PointerCertificateView view)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (bitPoint : Fin wordBits → F128) (cyclePoint : Fin view.logT → F128) {readCount : ℕ}
    (reads : Fin readCount → BridgeRead) :
    Set ((RecordPreparationInput view.sourceCount readCount ×
      RecordPreparation view certificate readCount) × O.Data) :=
  {output |
    recordInputClaim output.1.2.pointerDraws output.1.1.pushed output.1.2.contribution =
      cubeSum (recordSummand view certificate gatherWeights bitPoint cyclePoint
        output.1.2.pointerDraws output.2) ∧
    columnValue output.1.2.readCoefficients output.1.1.reads =
      ∑ read, output.1.2.readCoefficients read *
        readValue view output.2 bitPoint cyclePoint (reads read)}

/-- The certificate and column coefficients share one challenge node. Its loss is
$(m + 3)/q$ for the record point and three linear groups. With no reads the suffix is empty.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::pointer_groups`,
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::BitzSite` -/
def recordPreparationRbrError (view : BridgeView O) (certificate : PointerCertificateView view)
    (readCount : ℕ) :
    ChallengeNode oracleRoles (recordPreparationProtocolSpec view certificate readCount) →
      ℝ≥0∞ :=
  fun _ => ((view.logRecords + 3 : ℕ) : ℝ≥0∞) / (Fintype.card F128 : ℝ≥0∞)

end BinaryJoltQed.Piop.Integer.Bridge
