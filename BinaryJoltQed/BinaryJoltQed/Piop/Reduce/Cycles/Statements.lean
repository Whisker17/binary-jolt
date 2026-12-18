import BinaryJoltQed.Piop.Reduce.Cycles.Defs.Interface
import BinaryJoltQed.Piop.Reduce.Cycles.Defs.Transcript
import BinaryJoltQed.Protocol.Constraints.Equations
import BinaryJoltQed.Protocol.Constraints.Lemmas
import BinaryJoltQed.Verifier.Stages.Reduce.Sound

/-!
# Statements about the final cycle reduction

This file states, without proof, what the final cycle reduction (batch 5b, `reduceCycles`) must
satisfy. The proofs are in `Proofs/`.

The first three statements compare the RV64I specialization (`baseView`, `BatchShape.base`)
with the executable verifier `Verifier.Stages.Reduce.Cycles.run`, which mirrors the Rust stage,
and say that it hosts no member. The next two are the premises that the host batch of
`Piop.Hosted` asks of its parts. The next four are ArkLib's security notions for the configured
protocol with uniform challenges: completeness with error 0 (the batch samples no prime),
round-by-round soundness and round-by-round knowledge soundness with the error of
`reduceCyclesRoundError`, which includes `Hosted.hostRbrError`, and the sum of those errors along
one execution. The interface statements say that the record passes through and that the input
claims are the canonical openings of the earlier stages. The last statements say what the mirror
member means for the machine tables: they turn it into the one-hot chunks and the RAM word
selection of `Protocol.ReduceCyclesEntries`.

The Fiat–Shamir transform, grinding and the commitment opening are outside this model.

## Main definitions

None.

## Main statements

* `ReduceCyclesRefines`: every accepting replay of the executable verifier passes every check of
  the RV64I protocol, with the same outputs.
* `ReduceCyclesDecisionAgreement`: once the executable verifier has drawn its challenges, it
  accepts exactly when the RV64I protocol does, and otherwise rejects at the final check.
* `ReduceCyclesBaseHostsNoMembers`: the RV64I batch has four native claims and no hosted member.
* `ReduceCyclesSummandsWithinDegree`: every summand meets its degree bound, so
  `Integer.Bridge.boundedPolynomial` changes nothing.
* `ReduceCyclesHostPremises`: the native part and the hosted members meet the premises of the
  host statements.
* `ReduceCyclesComplete`: completeness with error 0.
* `ReduceCyclesRoundByRoundSound`, `ReduceCyclesKnowledgeSound`: round-by-round soundness and
  knowledge soundness.
* `ReduceCyclesPathErrorLe`: the errors along one execution sum to at most $(2 + tD)/2^{128}$.
* `ReduceCyclesUpdateKeeps`: the update keeps the record and the output.
* `ReduceCyclesInputClaimsIff`: the input claims of a projected record are the canonical
  openings, the added and tensor claims, and the evaluated mirror residuals.
* `OneBitChunkOneHot`: a chunk of one-bit digits of a Boolean table is one-hot (Lemma E).
* `CertifiedMirrorIndexEq`: the certified mirror set lists the chunks in Rust's order.
* `MirrorIndexOpeningsEq`: for any mirror set, each index's digit point and chunk values are the
  layout chunk's.
* `MirrorIndexOpeningsExecutable`: the same for the executable output's points and openings.
* `MirrorClaimIffResidualEval`: a mirror claim holds exactly when the chunk's mirror residual
  vanishes at the drawn point.
* `ChunksOneHotOfMirrorResiduals`: zero mirror residuals on the mirror set give one-hot chunks.
* `ReduceCyclesEntriesOfMirrorResiduals`: they give the entries `Protocol.ReduceCyclesEntries`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Cycles

open scoped ENNReal
open Interactive Interaction OracleComp PFunctor FreeM Hosted
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Verifier.Stages
open BinaryJoltQed.Verifier.Sumcheck (rounds)
open BinaryJoltQed.Protocol

/-! ## Agreement with the executable verifier -/

/-- **Refinement.** Fix an admitted configuration, the stage input `record`, the prover's message
`message` (the compressed round polynomials, their grinding nonces and the 256 column values) and
a list of challenges. Suppose the executable verifier `Verifier.Stages.Reduce.Cycles.run`,
replayed on those challenges, accepts with draws `draws` and output `output`. Then, for every
witness table `bits`, the verifier of the RV64I `reduceCycles` (`baseView`, `BatchShape.base`),
run on the transcript built from the same message and draws (`reduceCyclesTranscript`), passes
every check, outputs the same final point and column values with no family endpoint
(`protocolOutput`), and passes the witness table on unchanged.

Acceptance does not show that the column values are true: the ideal opening checks them.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream` -/
def ReduceCyclesRefines : Prop :=
  ∀ (admitted : Admitted) (record : StageInput admitted)
      (message : Verifier.Stages.Reduce.Cycles.Msg admitted) (challenges : List F128)
      (draws : Verifier.Stages.Reduce.Cycles.Draws admitted)
      (output : Verifier.Stages.Reduce.Cycles.Out admitted) (bits : BitTable admitted)
      (unusedChallenges : List F128),
    (Verifier.Stages.Reduce.Cycles.run admitted record message).runReplay challenges =
      .ok ((draws, output), unusedChallenges) →
    let evaluation :=
      (reduceCycles (baseView admitted) (BatchShape.base admitted)
          (ConfiguredInput.ofBase (baseView admitted) record)).eval bits
        (reduceCyclesTranscript message draws)
    (∀ check ∈ evaluation.1, check.holds = true) ∧
      evaluation.2.1 = protocolOutput output ∧ evaluation.2.2 = bits

/-- **Decision agreement.** Suppose the executable verifier, replayed on `challenges`, draws the
member coefficients $(\delta, \gamma, \mu)$, then the batching coefficients $\beta$ after
absorbing the four input claims, then runs the $t$ Sum-check rounds of degree $D$ to the final
claim `finalClaim` and the final point $r_6$. These are the three premises. Then the whole
executable verifier accepts, with these draws and its output at $r_6$, exactly when every check
of the RV64I `reduceCycles` passes on the same transcript, for any witness table `bits`.
Otherwise it rejects at the final check, with `StageError.outputMismatch 6`.

The final check compares the final claim with the batched expected value; the column values
enter it, and no draw happens after it. -/
def ReduceCyclesDecisionAgreement : Prop :=
  ∀ (admitted : Admitted) (record : StageInput admitted)
      (message : Verifier.Stages.Reduce.Cycles.Msg admitted) (bits : BitTable admitted)
      (draws : Verifier.Stages.Reduce.Cycles.Draws admitted) (finalClaim : F128)
      (challenges challengesAfterCoefficients challengesAfterBatching unusedChallenges :
        List F128),
    (Verifier.Stages.Reduce.Cycles.drawCoefficients admitted).runReplay challenges =
      .ok ((draws.δ, draws.γ, draws.μ), challengesAfterCoefficients) →
    (Verifier.Stages.Reduce.Cycles.challenges (ε := StageError) 4).runReplay
        challengesAfterCoefficients = .ok (draws.β, challengesAfterBatching) →
    (rounds (ε := StageError) admitted.logT (Verifier.Stages.Reduce.Cycles.degree admitted)
        (Verifier.Stages.Reduce.Cycles.batched draws.β
          (Verifier.Stages.Reduce.Cycles.inputClaims record draws.δ draws.γ draws.μ))
        message.rounds message.nonces).runReplay challengesAfterBatching =
      .ok ((finalClaim, draws.rounds), unusedChallenges) →
    let evaluation :=
      (reduceCycles (baseView admitted) (BatchShape.base admitted)
          (ConfiguredInput.ofBase (baseView admitted) record)).eval bits
        (reduceCyclesTranscript message draws)
    (Verifier.Stages.Reduce.Cycles.run admitted record message).runReplay challenges =
      if evaluation.1.all (fun check => check.holds) then
        .ok ((draws, Verifier.Stages.Reduce.Cycles.output record message draws.rounds),
          unusedChallenges)
      else .error (.stage (.outputMismatch 6))

/-- **The RV64I batch hosts nothing.** At the RV64I specialization the host batch has exactly the
four native claims and no hosted member, so the protocol is the native batch of
`Verifier.Stages.Reduce.Cycles`. -/
def ReduceCyclesBaseHostsNoMembers : Prop :=
  ∀ admitted : Admitted,
    familyShapes (baseView admitted) (BatchShape.base admitted) = [] ∧
      checkedCount (baseView admitted) (BatchShape.base admitted) = 0

/-! ## The premises of the host batch -/

/-- **Every summand meets its degree bound.** For every committed table, shape, input, member
coefficients and oracle data, each native member's polynomial has degree at most $D$ in each
cycle variable, and the family member's polynomial has degree at most 2, so
`Integer.Bridge.boundedPolynomial` returns each polynomial unchanged.
A term of $m$ factors has degree at most $m$, and the bytecode member
has $1 + m_{\rm bc} \le D$ factors per term, the RAM member $1 + m_{\rm ram} \le D$, the
bits-reduction member 2 and the chunk-mirror member 3. -/
def ReduceCyclesSummandsWithinDegree : Prop :=
  ∀ {admitted : Admitted} {O : OracleBundle} (view : TableView admitted O)
      (shape : BatchShape admitted) (input : ConfiguredInput view shape)
      (coefficients : MemberCoefficients shape) (data : O.Data) (round : Fin admitted.logT),
    (∀ member, (termsPolynomial (view.traceRow data) (nativeTerms input coefficients member)).degreeOf
        round ≤ Verifier.Stages.Reduce.Cycles.degree admitted) ∧
      (familyPolynomial view input.family coefficients.2.2.2.2 data).degreeOf round ≤ 2

/-- **The host premises hold.** For every committed table, shape, input and member coefficients,
the native part and the hosted members of the batch meet the premises of
`Hosted.HostComplete` and `Hosted.HostRoundByRoundSound`: every round has positive degree, at
most one member defers, and the terminal terms are the summands (`Hosted.TermsAgree`). The last
one says that each native term computed from the true column values at a point is the native
summand at that point; for the checked family member this uses that the table does not grow, so
every committed column is a trace column. -/
def ReduceCyclesHostPremises : Prop :=
  ∀ {admitted : Admitted} {O : OracleBundle} (view : TableView admitted O)
      (shape : BatchShape admitted) (input : ConfiguredInput view shape)
      (coefficients : MemberCoefficients shape),
    PositiveDegrees (nativeShape view shape) (familyShapes view shape) ∧
      deferralCount (familyShapes view shape) ≤ 1 ∧
      TermsAgree (nativePart view shape input coefficients) (familyMembers view shape)

/-! ## Security -/

/-- **Completeness with error 0.** For every admitted configuration, committed table `view`,
batch shape `shape` and challenge oracle, ArkLib's oracle reduction of `reduceCycles view shape`
(the honest prover with the protocol's verifier) is complete with error 0 from the input language
(every input claim of `InputClaimsHold` is true of the attached table) to the output language
(the column values are the true values at the final point, and the family endpoint, under
growth, carries the true weighted residual). The witness is empty (`Unit`), since the claims
carry the committed table as oracle data.

The error is 0 because the batch samples no prime and every check is an identity that the honest
prover meets exactly. -/
def ReduceCyclesComplete : Prop :=
  ∀ {admitted : Admitted} {O : OracleBundle} (view : TableView admitted O)
      (shape : BatchShape admitted)
      (oracle : StatefulOracle unifSpec
        (challengeSpec oracleRoles (reduceCyclesProtocolSpec view shape))),
    (Choreo.oracleReduction (reduceCycles view shape)).completeness oracle
      {claim | claim.1 ∈ inputLanguage view shape}
      {claim | claim.1 ∈ outputLanguage view shape} 0

/-- **Round-by-round soundness.** For every admitted configuration, committed table `view` and
batch shape `shape`, the verifier of `reduceCycles view shape` with uniform challenges is
round-by-round sound from the input language to the output language, with the error of each
challenge given by `reduceCyclesRoundError`: $1/q$ for the member coefficients
$(\delta, \kappa, \gamma, \mu, \gamma_F)$ drawn as one challenge, then the host error
`Hosted.hostRbrError`: $1/q$ for the batching coefficients and $D/q$ for each of the $t$ rounds,
where $q = 2^{128}$ and $D$ is the round degree `Verifier.Stages.Reduce.Cycles.degree`
(`docs/arklib-model/ledger.md`, row `reduce/cycles`). Informally: if some input claim is false,
the verifier accepts with true output claims only if some challenge is bad, and each challenge is
bad with probability at most its error. -/
def ReduceCyclesRoundByRoundSound : Prop :=
  ∀ {admitted : Admitted} {O : OracleBundle} (view : TableView admitted O)
      (shape : BatchShape admitted),
    (Choreo.oracleVerifier (reduceCycles view shape)).rbrSoundness
      (inputLanguage view shape) (outputLanguage view shape)
      (reduceCyclesRoundError view shape)

/-- **Round-by-round knowledge soundness**, with the same uniform challenges and errors as
`ReduceCyclesRoundByRoundSound`. The relations are the two languages with an empty auxiliary
witness (`Unit`): the committed table is attached to every claim as oracle data, so nothing is
left to extract, and the statement is no stronger than `ReduceCyclesRoundByRoundSound`. -/
def ReduceCyclesKnowledgeSound : Prop :=
  ∀ {admitted : Admitted} {O : OracleBundle} (view : TableView admitted O)
      (shape : BatchShape admitted),
    (Choreo.oracleVerifier (reduceCycles view shape)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ inputLanguage view shape)
      (fun _ _ output (_ : Unit) => output ∈ outputLanguage view shape)
      (reduceCyclesRoundError view shape)

/-- **The error along one execution.** For every admitted configuration with $2^t$ cycles and
round degree $D$, every committed table and every batch shape, the errors of
`reduceCyclesRoundError` along any execution of the protocol sum to at most $(2 + tD)/2^{128}$:
$1/q$ for the member coefficients, $1/q$ for the batching coefficients and $D/q$ for each round.
The joint family member has degree 2 over the same $t$ rounds, so it raises no round's degree.
An execution (a `Path`) is one sequence of prover messages and verifier challenges; the bound
holds for each, so it holds for an adaptive prover. -/
def ReduceCyclesPathErrorLe : Prop :=
  ∀ {admitted : Admitted} {O : OracleBundle} (view : TableView admitted O)
      (shape : BatchShape admitted) (path : Path (reduceCyclesProtocolSpec view shape)),
    ∑ node ∈ challengeNodesOn oracleRoles (reduceCyclesProtocolSpec view shape) path,
        reduceCyclesRoundError view shape node
      ≤ (2 + (admitted.logT : ℝ≥0∞) * (Verifier.Stages.Reduce.Cycles.degree admitted : ℝ≥0∞)) /
        (2 : ℝ≥0∞) ^ 128

/-! ## The interface -/

/-- **The update keeps the record.** For every record type `R`, record `r` and stage output
`output`, the record after the stage holds `r` unchanged, with every claim that the stage does
not consume, and the stage's output. -/
def ReduceCyclesUpdateKeeps : Prop :=
  ∀ {admitted : Admitted} {O : OracleBundle} {view : TableView admitted O}
      {shape : BatchShape admitted} {R : Type} (r : R) (output : CyclesOutput view shape),
    (updateOutput r output).1 = r ∧ (updateOutput r output).2 = output

/-- **The input claims are the canonical openings.** For every record type `R` with a projection
`upstream`, record `r` and oracle data `data`, the input claims of the projected input hold
(`InputClaimsHold`) exactly when:
1. the eight RV64I claims are the canonical openings of the earlier stages at their upstream
   points (`CanonicalClaimsHold`), read on the first sheet of the trace and with the folds that
   the projection derives from the record. The two position claims are the openings of the
   restored chunk tables `Tables.posTable`, whose digit zero is one plus the sum of the stored
   digits; this is where the digit-zero corrections of `bitsReductionInput` come from;
2. each added column claim is $\sum_j \mathrm{eq}(r_3, j) \sum_y w_y\, \mathrm{Bits}(y, j)$;
3. each tensor claim is $\sum_j \sum_z \hat\omega(j, z)\, \mathrm{Bits}(j, z)$;
4. the batched mirror residual of each chunk of the mirror set vanishes at $(r_3, u_c)$.

With `Prior.upstream`, this is the statement for RV64I records, whose folds come from the 17
bytecode coefficients (`bytecodeFoldsOf`) and which have no added or tensor claim.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::from_upstream` -/
def ReduceCyclesInputClaimsIff : Prop :=
  ∀ {admitted : Admitted} {O : OracleBundle} {R : Type} (view : TableView admitted O)
      (shape : BatchShape admitted) (upstream : Upstream R view shape) (r : R) (data : O.Data),
    let input := projectInput upstream r
    let record := input.base
    InputClaimsHold view shape input data ↔
      CanonicalClaimsHold record (fun j => sheetZero (view.traceRow data j)) ∧
        (∀ i, (input.added i).value = ∑ j, Protocol.eq (pointOf record.r₃) (Protocol.bits j) *
          ∑ y, (input.added i).columnWeight y * view.traceRow data j y) ∧
        (∀ i, (input.family i).value =
          ∑ j, ∑ z, (input.family i).weight j z * view.cells data j z) ∧
        ∀ k, MvPolynomial.eval
            (Sum.elim (pointOf record.r₃) (digitPoint record (mirrorIndex shape.mirror k)))
            (OneHotMirror.batchedResidual (Protocol.mirrorFamily admitted.widths
              (fun j => sheetZero (view.traceRow data j)) (mirrorIndex shape.mirror k))) = 0

/-! ## The mirror set and the machine tables -/

/-- **Lemma E.** Over any field of characteristic two, if every entry of the table `bits` is 0 or
1 (`Protocol.BitsBoolean`), then every chunk of one-bit digits is one-hot at every cycle: its two
restored entries are $1 + b$ and $b$ for the stored bit $b$, so exactly one of them is 1. This is
why the mirror set may omit such chunks (`MirrorSet.digitWidth_eq_one_of_not_mem`).
`crates/binary-jolt-arith/src/layout.rs::certified_chunks` -/
def OneBitChunkOneHot : Prop :=
  ∀ {F : Type} [Field F] [CharP F 2] {T : ℕ} (widths : Layout.ChunkWidths)
      (bits : Fin T → Fin 256 → F) (c : Fin (Layout.constraintChunks widths).length),
    digitWidth widths c = 1 → Protocol.BitsBoolean bits →
    ∀ j : Fin T, ∃ v, ∀ w, Protocol.Tables.mirrorChunk widths bits c w j = if w = v then 1 else 0

/-- **The certified mirror set in Rust's order.** Listing the chunks of
`certifiedMirrorSet widths` by `mirrorIndex` gives the certified chunk indices
`Protocol.certifiedIndices`, the chunks whose digits have more than one bit, in increasing order.
So the $k$-th mirror coefficient $\mu_k$ of the protocol weights the same chunk as entry $k$ of
the executable verifier's $\mu$.
`crates/binary-jolt-arith/src/layout.rs::certified_chunks` -/
def CertifiedMirrorIndexEq : Prop :=
  ∀ widths : Layout.ChunkWidths,
    List.ofFn (mirrorIndex (certifiedMirrorSet widths)) =
      Protocol.certifiedIndices (Layout.constraintChunks widths)

/-- **The openings of each mirror index.** For every admitted configuration, mirror set `M`,
stage input `record`, table `bits`, point $r_6$ and index `k`, with $c$ = `mirrorIndex M k` the
`k`-th chunk of `M` and $u$ its digit point:
1. $u$ is the chunk's slice of the upstream points (`layoutDigitPoints`): a slice of
   $a_{\rm bc}$, of $a_{\rm ram}$, or $p_0$ or $p_1$;
2. the chunk factor at $r_6$, computed from the true column values at $r_6$, is the extension of
   the layout chunk table `Tables.mirrorChunk` at $(u, r_6)$;
3. the complemented factor is the extension of `Tables.mirrorFlip` at $(u, r_6)$. -/
def MirrorIndexOpeningsEq : Prop :=
  ∀ (admitted : Admitted) (M : MirrorSet admitted.widths) (record : StageInput admitted)
      (bits : Fin (2 ^ admitted.logT) → Fin 256 → F128) (r₆ : Fin admitted.logT → F128)
      (k : Fin M.chunks.card),
    let c := mirrorIndex M k
    let u := digitPoint record c
    let C : Fin 256 → F128 := fun y => ∑ j, Protocol.eq r₆ (Protocol.bits j) * bits j y
    (layoutDigitPoints record)[c.val]? = some (List.ofFn u) ∧
      chunkValueAt admitted.widths C c u = tableAt u r₆ (Tables.mirrorChunk admitted.widths bits c) ∧
      flippedChunkValueAt admitted.widths C c u =
        tableAt u r₆ (Tables.mirrorFlip admitted.widths bits c)

/-- **The executable mirror openings are the protocol's factors.** Suppose the executable
verifier, replayed on `challenges`, accepts the input `record` and the message `message` with
draws `draws` and output `output`. Then for each index `k` of the certified mirror set, with $c$
= `mirrorIndex (certifiedMirrorSet _) k` and $u$ its digit point, the executable openings
`.mirrorChunk k` and `.mirrorFlip k` of `Out.openings` sit at the point $(u, r_6)$ (`Out.point`)
and equal the protocol's chunk factor and complemented factor computed from the output's column
values. With `MirrorIndexOpeningsEq` and `Verifier.Stages.Reduce.Cycles.run_chunks`, these are
the openings of the layout chunk tables when the column values are true. -/
def MirrorIndexOpeningsExecutable : Prop :=
  ∀ (admitted : Admitted) (record : StageInput admitted)
      (message : Verifier.Stages.Reduce.Cycles.Msg admitted)
      (challenges unusedChallenges : List F128)
      (draws : Verifier.Stages.Reduce.Cycles.Draws admitted)
      (output : Verifier.Stages.Reduce.Cycles.Out admitted),
    (Verifier.Stages.Reduce.Cycles.run admitted record message).runReplay challenges =
      .ok ((draws, output), unusedChallenges) →
    ∀ k : Fin (certifiedMirrorSet admitted.widths).chunks.card,
      let c := mirrorIndex (certifiedMirrorSet admitted.widths) k
      let u := digitPoint record c
      let C : Fin 256 → F128 := fun y => output.columns[y]
      output.point ⟨.virtual (.mirrorChunk k.val), .chunkMirror⟩ =
          some ((List.ofFn u).toArray ++ output.r₆.toArray) ∧
        output.point ⟨.virtual (.mirrorFlip k.val), .chunkMirror⟩ =
          some ((List.ofFn u).toArray ++ output.r₆.toArray) ∧
        output.openings ⟨.virtual (.mirrorChunk k.val), .chunkMirror⟩ =
          chunkValueAt admitted.widths C c u ∧
        output.openings ⟨.virtual (.mirrorFlip k.val), .chunkMirror⟩ =
          flippedChunkValueAt admitted.widths C c u

/-- **The mirror claim evaluates the mirror residual.** For the mirror set `M`, the stage input
`record`, the table `bits` and the $k$-th mirrored chunk $c$, the $k$-th mirror claim of
`InputClaimsHold`,
$\sum_j \mathrm{eq}(r_3, j)\, \mathrm{Chunk}_c(u_c, j)\, \mathrm{Flip}_c(u_c, j)
= \prod_h u_{c,h}(1 + u_{c,h})$,
holds exactly when the batched mirror residual of chunk $c$
(`OneHotMirror.batchedResidual` of `mirrorFamily`) vanishes at the point $(r_3, u_c)$. This is
the deferred mirror residual of `docs/arklib-model/obligations.md`, evaluated at the points that
earlier stages drew. -/
def MirrorClaimIffResidualEval : Prop :=
  ∀ (admitted : Admitted) (M : MirrorSet admitted.widths) (record : StageInput admitted)
      (bits : Fin (2 ^ admitted.logT) → Fin 256 → F128) (k : Fin M.chunks.card),
    (termsSum bits (chunkMirrorTerms M record (Pi.single k 1)) =
        Protocol.mirrorTarget (digitPoint record (mirrorIndex M k))) ↔
      MvPolynomial.eval (Sum.elim (pointOf record.r₃) (digitPoint record (mirrorIndex M k)))
        (OneHotMirror.batchedResidual
          (Protocol.mirrorFamily admitted.widths bits (mirrorIndex M k))) = 0

/-- **Zero mirror residuals give one-hot chunks.** Over any field of characteristic two, if every
entry of the table `bits` is 0 or 1 and the batched mirror residual of every chunk of the mirror
set `M` is the zero polynomial, then every chunk is one-hot at every cycle
(`Protocol.ChunksOneHot`). Chunks in `M` use `chunksOneHot_iff_mirrorResidual`; chunks outside
`M` have one-bit digits and use Lemma E (`OneBitChunkOneHot`). This is the row
`reduceCycles.chunksOneHot` of the derivation table in `docs/arklib-model/obligations.md`; one-hot
chunks are a premise of `SpartanOuter.ConstraintRowsAndRoutingOfResidualVanishes`. -/
def ChunksOneHotOfMirrorResiduals : Prop :=
  ∀ {F : Type} [Field F] [CharP F 2] {logT : ℕ} (widths : Layout.ChunkWidths)
      (M : MirrorSet widths) (bits : Fin (2 ^ logT) → Fin 256 → F),
    Protocol.BitsBoolean bits →
    (∀ c ∈ M.chunks, OneHotMirror.batchedResidual (Protocol.mirrorFamily widths bits c) = 0) →
    Protocol.ChunksOneHot widths bits

/-- **Zero mirror residuals give the entries of `reduce.cycles`.** Over any field of
characteristic two, if every entry of the table `bits` is 0 or 1 and the batched mirror residual
of every chunk of the mirror set `M` is the zero polynomial, then the machine entries of batch
`reduce.cycles` hold (`Protocol.ReduceCyclesEntries`): every chunk is one-hot
(`ChunksOneHotOfMirrorResiduals`), and the RAM chunks select one word index below $2^a$ at every
cycle (`RamWordSelected`, from the one-hot RAM chunks by `Protocol.ramWordSelected_ramIndex`). -/
def ReduceCyclesEntriesOfMirrorResiduals : Prop :=
  ∀ {F : Type} [Field F] [CharP F 2] {logT : ℕ} (widths : Layout.ChunkWidths)
      (M : MirrorSet widths) (bits : Fin (2 ^ logT) → Fin 256 → F),
    Protocol.BitsBoolean bits →
    (∀ c ∈ M.chunks, OneHotMirror.batchedResidual (Protocol.mirrorFamily widths bits c) = 0) →
    Protocol.ReduceCyclesEntries widths bits

end BinaryJoltQed.Piop.Reduce.Cycles
