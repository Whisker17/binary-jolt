import BinaryJoltQed.Piop.Memory.Read.Defs.PortLanguages
import BinaryJoltQed.Piop.Memory.Read.Defs.Protocol
import BinaryJoltQed.Run.Protection
import BinaryJoltQed.Verifier.Admit

/-!
# Statements about the memory read batch

The statements that the memory read batch (paper batch 3) owes, as propositions. Their proofs
are in `Proofs/`.

## Main statements

* `MemoryReadPathErrorLe`: the errors of `memoryReadRoundError` sum to at most
  $(4a + 3t + 2)/2^{128}$ on every execution.
* `MemoryReadRefines`: every accepting replay of the executable verifier passes every check of
  `protocol` with the same output.
* `MemoryReadDecisionAgreement`: once the executable verifier has drawn its challenges, it
  accepts exactly when `protocol` does, and otherwise rejects at the final check.
* `MemoryReadComplete`: completeness with error zero.
* `MemoryReadRoundByRoundSound`, `MemoryReadKnowledgeSound`: round-by-round soundness and
  knowledge soundness with the errors of `memoryReadRoundError`.
* `MemoryReadMirrorRoundByRoundSound`: round-by-round soundness that also carries the mirror
  residuals of the RAM chunks from $r_3$ to the address point, with the same errors.
* `ProtectedStoresKeepIffResidualVanishes`, `ProtectedStoresKeepOfExtensionVanishes`: algebraic
  helpers that relate the protected-write residual to `ProtectedStoresKeep`.
* `ProtectedWordsKeepOfResidualVanishes`, `CodeWordsKeepOfResidualVanishes`: with one RAM word
  selected per cycle (`RamAccess`), a vanishing residual keeps every protected word, and after
  admission every word that holds code.
* `OutputsAgreeIffResidualVanishes`: what the output residual means for the machine.
* `ProtectionVanishesInitiallyIff`, `OutputsVanishInitiallyIff`, `ProtectionCarriesAtBit`,
  `ProtectionCarriesAtCycle`, `OutputsCarryAtBit`, `InputHoldsIffCarried`: the residuals pass
  from the machine entries through the draws of $p$ and $r_3$ to `InputHolds`.
* `InputHoldsOfEntries`: the machine entries make the input claims true at every point.
* `ProtectedValueSplits`: the `ramVal` output is the RAM state plus the protection weight
  $\gamma_p \widetilde C(a_{\rm ram})$ times the stored increment.
* `UpdateKeepsUpstream`: the record update keeps every upstream claim.
* `ReadDimensionsOfAdmission`: configured placement preserves the public row domains.
* `ConfiguredPathErrorLe`, `ConfiguredComplete`, `ConfiguredRoundByRoundSound`,
  `ConfiguredKnowledgeSound`, `ConfiguredMirrorRoundByRoundSound`: the ledger and the security
  of `configuredProtocol` for a port plan.
* `ConfiguredProtectionVanishesInitiallyIff`, `ConfiguredProtectionCarriesAtBit`,
  `ConfiguredProtectionCarriesAtCycle`: the combined residual through the bit and cycle draws.
* `ComparisonsVanishInitiallyIff`, `ComparisonsCarryAtBit`, `PortReadsIffCarried`:
  the recorded old words through the bit draws and their share of the port read claim.
* `ConfiguredOutputsVanishInitiallyIff`, `ConfiguredOutputsCarryAtBit`,
  `ConfiguredInputHoldsIffCarried`: the output residual and the two fully restricted claims.
* `ConfiguredLanguagesNative`: at the empty plan the configured languages are the native ones.
* `PortWritesVanishInitiallyIff`, `PortWritesCarryAtBit`, `PortWritesCarryAtCycle`: the
  port-write residual through the draws of $p$ and $r_3$.
* `PortWordsKeepOfResidualsVanish`: the two protection residuals keep every protected word in
  the history with the port writes.
* `ConfiguredUpdateKeepsUpstream`, `ConfiguredMapsNative`: the record maps for a port plan.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Read

open scoped ENNReal NNReal
open Interactive Interaction PFunctor FreeM OracleComp Sumcheck
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Stages
open BinaryJoltQed.Verifier.Sumcheck (rounds)
open BinaryJoltQed.Protocol.EvalContext (mleAt)

/-! ## The soundness ledger -/

/-- For $a$ address and $t$ cycle variables, the errors of `memoryReadRoundError` along any
execution of the memory read batch sum to at most $(4a + 3t + 2)/2^{128}$: $a/q$ for
$(\tau, \gamma)$, $1/q$ each for $\gamma_p$ and $\beta$, and $3/q$ for each of the $a + t$
rounds. An execution (a `Path`) is one sequence of prover messages and verifier challenges, so
the bound holds whatever messages an adaptive prover sends. -/
def MemoryReadPathErrorLe : Prop :=
  ∀ (addressBits cycleBits : ℕ) (path : Path (memoryReadProtocolSpec addressBits cycleBits)),
    ∑ node ∈ challengeNodesOn oracleRoles (memoryReadProtocolSpec addressBits cycleBits) path,
        memoryReadRoundError addressBits cycleBits node
      ≤ (4 * (addressBits : ℝ≥0∞) + 3 * cycleBits + 2) / (2 : ℝ≥0∞) ^ 128

/-! ## Agreement with the executable verifier -/

/-- **The executable verifier of the memory read batch refines `protocol`.** If replaying
`Verifier.Stages.Memory.Read.run admitted input message` on the challenge list `challenges`
accepts with draws `draws`, output `output` and leftover challenges `unusedChallenges`, then the
verifier of `protocol`, on the input `protocolInput input`, the same message and the same draws
(`memoryReadTranscript`), and for every attached witness table `bits`, passes every check,
outputs `protocolOutput draws output`, and leaves the table unchanged. The leftover challenges
belong to later batches. -/
def MemoryReadRefines : Prop :=
  ∀ (admitted : Admitted) (input : Stages.Memory.Read.In admitted.logT)
      (message : Stages.Memory.Read.Msg admitted.logKRam admitted.logT) (challenges : List F128)
      (draws : Stages.Memory.Read.Draws admitted.logKRam admitted.logT)
      (output : Stages.Memory.Read.Out admitted.logKRam admitted.logT) (bits : BitTable admitted)
      (unusedChallenges : List F128),
    (Stages.Memory.Read.run admitted input message).runReplay challenges =
      .ok ((draws, output), unusedChallenges) →
    let evaluation :=
      (protocol admitted (protocolInput input)).eval bits (memoryReadTranscript message draws)
    (∀ check ∈ evaluation.1, check.holds = true) ∧
      evaluation.2.1 = protocolOutput draws output ∧ evaluation.2.2 = bits

/-- **The executable verifier of the memory read batch and `protocol` make the same decision.**
Replay `Verifier.Stages.Memory.Read.run admitted input message` on `challenges`, and suppose that
its draws succeed in turn: $\tau$ at the `Output` site of the vector schedule, $\gamma$ in the
`RegisterRead` phase leaving the schedule `schedule`, $\gamma_p$, the three batching coefficients,
and the $a + t$ rounds, ending with the claim `finalClaim`, the round challenges and the leftover
challenges `unusedChallenges`. Then for every attached witness table `bits`, the replay accepts
exactly when every check of `protocol` on the same message and draws passes. On acceptance it
returns the draws and the protocol's output (`replayOutput`); otherwise it rejects with the
final-check mismatch `outputMismatch 4`.

The premises exclude only the rejections that the protocol cannot express: a failure of the
vector schedule, a grinding nonce of the wrong shape, or a draw that the challenge list cannot
supply. Replay does not check the proof of work. No premise mentions the final check. -/
def MemoryReadDecisionAgreement : Prop :=
  ∀ (admitted : Admitted) (input : Stages.Memory.Read.In admitted.logT)
      (message : Stages.Memory.Read.Msg admitted.logKRam admitted.logT) (bits : BitTable admitted)
      (draws : Stages.Memory.Read.Draws admitted.logKRam admitted.logT)
      (pointSchedule schedule : Grinding.VectorVerifier) (finalClaim : F128)
      (challenges afterPoint afterRegister afterProtection afterFirst afterSecond afterThird
        unusedChallenges : List F128),
    (input.vectors.draw StageError.grinding .output admitted.logKRam).runReplay challenges =
      .ok ((draws.τ, pointSchedule), afterPoint) →
    (pointSchedule.registerRead StageError.grinding).runReplay afterPoint =
      .ok ((draws.γ, schedule), afterRegister) →
    (challenge (ε := StageError)).runReplay afterRegister = .ok (draws.γp, afterProtection) →
    (challenge (ε := StageError)).runReplay afterProtection = .ok (draws.β[0], afterFirst) →
    (challenge (ε := StageError)).runReplay afterFirst = .ok (draws.β[1], afterSecond) →
    (challenge (ε := StageError)).runReplay afterSecond = .ok (draws.β[2], afterThird) →
    (rounds (ε := StageError) (admitted.logKRam + admitted.logT) 3
      (Stages.Memory.Read.initialClaim draws.γ draws.β input) message.rounds
      message.nonces).runReplay afterThird =
      .ok ((finalClaim, draws.rounds), unusedChallenges) →
    let evaluation :=
      (protocol admitted (protocolInput input)).eval bits (memoryReadTranscript message draws)
    (Stages.Memory.Read.run admitted input message).runReplay challenges =
      if evaluation.1.all (fun check => check.holds) then
        .ok ((draws, replayOutput admitted schedule evaluation.2.1), unusedChallenges)
      else .error (.stage (.outputMismatch 4))

/-! ## Security -/

/-- **Completeness of the memory read batch** with error zero, for every challenge oracle: on a
true input claim (`inputLanguage`) the honest prover's run is accepted with probability one, and
its output claim is true (`outputLanguage`). This batch samples no prime. -/
def MemoryReadComplete : Prop :=
  ∀ (admitted : Admitted)
    (oracle : StatefulOracle unifSpec
      (challengeSpec oracleRoles (memoryReadProtocolSpec admitted.logKRam admitted.logT))),
    (Choreo.oracleReduction (protocol admitted)).completeness oracle
      {claim | claim.1 ∈ inputLanguage admitted} {claim | claim.1 ∈ outputLanguage admitted} 0

/-- **Round-by-round soundness of the memory read batch.** For every admitted configuration, the
verifier of `protocol` with uniform challenges is round-by-round sound from `inputLanguage` to
`outputLanguage`, with the error of each challenge given by `memoryReadRoundError`: $a/q$ for
$(\tau, \gamma)$, $1/q$ for $\gamma_p$, $1/q$ for $\beta$ and $3/q$ for each Sum-check challenge.
Informally: if a read claim is false, or the protected-write residual is nonzero at $(p, r_3)$, or
some masked word's final value disagrees with the public output at $p$, the verifier accepts with
seven true values only if some challenge is bad. Acceptance alone does not make the seven values
true: later batches check them. -/
def MemoryReadRoundByRoundSound : Prop :=
  ∀ admitted : Admitted, (Choreo.oracleVerifier (protocol admitted)).rbrSoundness
    (inputLanguage admitted) (outputLanguage admitted)
    (memoryReadRoundError admitted.logKRam admitted.logT)

/-- **Round-by-round knowledge soundness of the memory read batch**, with the challenges and
errors of `MemoryReadRoundByRoundSound` and an empty auxiliary witness (`Unit`): the witness table
is attached to every claim as oracle data, so there is nothing left to extract. It does not say
that a witness can be extracted from a commitment to the table. -/
def MemoryReadKnowledgeSound : Prop :=
  ∀ admitted : Admitted,
    (Choreo.oracleVerifier (protocol admitted)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ inputLanguage admitted)
      (fun _ _ output (_ : Unit) => output ∈ outputLanguage admitted)
      (memoryReadRoundError admitted.logKRam admitted.logT)

/-- **Round-by-round soundness of the memory read batch with the RAM mirror residuals.** Fix the
RAM chunks `selected` and the cycle point $r_3$, and suppose $\sum_i k_i = a$ (the RAM chunks
cover the address bits). The verifier of `protocol` with uniform challenges is round-by-round
sound, with the errors of `memoryReadRoundError`, from the true input claims whose mirror
residuals vanish at $r_3$ (`RamMirrorRestricted`) to the true output claims whose mirror
residuals vanish at $r_3$ and the slices of $a_{\rm ram}$ (`RamMirrorPending`). The point $r_3$
is a parameter that the input statement does not have to match: the composer sets it to the
upstream record's $r_3$.

The address rounds bind the digit variables of each selected chunk, in which the restricted
residual has degree at most two (`OneHotMirror.batchedResidual`), so a nonzero restriction
survives a round challenge except on at most two values. The $3/q$ of each round covers
this, and the other challenges do not touch the mirror residuals. -/
def MemoryReadMirrorRoundByRoundSound : Prop :=
  ∀ (admitted : Admitted)
      (selected : List (Fin (Layout.constraintChunks admitted.widths).length))
      (r₃ : Fin admitted.logT → F128),
    admitted.widths.ram.sum = admitted.logKRam →
    (∀ chunk ∈ selected, IsRamChunk (ReadConfig.native admitted) chunk) →
    (Choreo.oracleVerifier (protocol admitted)).rbrSoundness
      {claim | claim ∈ inputLanguage admitted ∧
        RamMirrorRestricted (ReadConfig.native admitted) selected r₃ claim.2}
      {claim | claim ∈ outputLanguage admitted ∧
        RamMirrorPending (ReadConfig.native admitted) selected r₃ claim.1.aRam claim.2}
      (memoryReadRoundError admitted.logKRam admitted.logT)

/-! ## What the claims mean for the machine -/

/-- **The protected-write residual vanishes exactly when the protection equation holds.** For
every witness table, $P[i, j] = 0$ at every bit $i$ and cycle $j$ (`protectedResidual`) exactly
when `ProtectedStoresKeep` holds for the protected words of `admitted`. This is an algebraic
helper: `ProtectedStoresKeep` says that no store changes a protected word only when each cycle
selects one RAM word, since equal protected increments at two words cancel in characteristic two.
`ProtectedWordsKeepOfResidualVanishes` adds that premise. -/
def ProtectedStoresKeepIffResidualVanishes : Prop :=
  ∀ (admitted : Admitted) (bits : BitTable admitted),
    (∀ bit cycle, protectedResidual (ReadConfig.native admitted) bits bit cycle = 0) ↔
      ProtectedStoresKeep admitted.widths (fieldTable bits) admitted.pub admitted.protectedWords

/-- **A residual whose extension vanishes everywhere vanishes on the cube.** If
$\widetilde P(p, r_3) = 0$ at every bit point $p$ and cycle point $r_3$, then the protection
equation `ProtectedStoresKeep` holds. Like `ProtectedStoresKeepIffResidualVanishes` it is an
algebraic helper, which means that no store changes a protected word only under the one-hot
premise of `ProtectedWordsKeepOfResidualVanishes`. The input claim `InputHolds.protectedWrites`
asserts the vanishing at one point only; `ProtectionCarriesAtBit` and `ProtectionCarriesAtCycle`
carry it from the cube to that point. -/
def ProtectedStoresKeepOfExtensionVanishes : Prop :=
  ∀ (admitted : Admitted) (bits : BitTable admitted),
    (∀ (p : Fin 6 → F128) (r₃ : Fin admitted.logT → F128),
      twoPartValue p r₃ (protectedResidual (ReadConfig.native admitted) bits) = 0) →
    ProtectedStoresKeep admitted.widths (fieldTable bits) admitted.pub admitted.protectedWords

/-- **A vanishing protected-write residual keeps every protected word.** If each cycle selects one
RAM word (`RamAccess`) and $P[i, j] = 0$ at every bit $i$ and cycle $j$, then at every cycle $j$
every protected word $k$ (`ProtectedWord`) has the same value in each bit $i$ before and after
the cycle (`Run.Sound.ramAt`). -/
def ProtectedWordsKeepOfResidualVanishes : Prop :=
  ∀ (admitted : Admitted) (bits : BitTable admitted),
    RamAccess admitted.widths (fieldTable bits) admitted.pub →
    (∀ bit cycle, protectedResidual (ReadConfig.native admitted) bits bit cycle = 0) →
    ∀ (cycle : Fin (2 ^ admitted.logT)) (k : Fin (2 ^ Tables.logKRam admitted.widths)),
      ProtectedWord admitted.protectedWords k → ∀ bit,
        Run.Sound.ramAt admitted.widths (fieldTable bits) admitted.pub k bit (cycle.val + 1) =
          Run.Sound.ramAt admitted.widths (fieldTable bits) admitted.pub k bit cycle.val

/-- **A vanishing protected-write residual keeps the code.** If the admission checks of the
statement `statement` with header `header` succeed with `admitted`, each cycle selects one RAM
word, and $P$ vanishes on the cube, then every RAM word that holds a byte of a valid bytecode
row's instruction keeps its value in every bit across every cycle. Admission makes the protected
words cover the code (`Verifier.admitCoversCode`). -/
def CodeWordsKeepOfResidualVanishes : Prop :=
  ∀ (statement : Statement) (header : Decode.Header) (admitted : Admitted)
      (bits : BitTable admitted),
    admitChecks statement header = .ok admitted →
    RamAccess admitted.widths (fieldTable bits) admitted.pub →
    (∀ bit cycle, protectedResidual (ReadConfig.native admitted) bits bit cycle = 0) →
    ∀ (row : Fin (2 ^ Tables.logKBytecode admitted.widths)) (byte : ℕ)
      (word : Fin (2 ^ Tables.logKRam admitted.widths)),
      admitted.pub.valid row = true → byte < 4 →
      Rv64i.wordHolds admitted.lowestAddress.toBitVec word.val
        ((admitted.pub.pc row).toNat + byte) →
      ∀ (cycle : Fin (2 ^ admitted.logT)) bit,
        Run.Sound.ramAt admitted.widths (fieldTable bits) admitted.pub word bit (cycle.val + 1) =
          Run.Sound.ramAt admitted.widths (fieldTable bits) admitted.pub word bit cycle.val

/-- **The output residual vanishes at every bit point exactly when the outputs agree.** For
every witness table, the output residual vanishes at every RAM word and every bit point
$p \in \mathbb{F}_{2^{128}}^6$ exactly when `OutputsAgree` holds: the final RAM agrees with the
public I/O words under the I/O mask. -/
def OutputsAgreeIffResidualVanishes : Prop :=
  ∀ (admitted : Admitted) (bits : BitTable admitted),
    (∀ (p : Fin 6 → F128) k, outputResidual (ReadConfig.native admitted) bits p k = 0) ↔
      OutputsAgree admitted.widths (fieldTable bits) admitted.pub

/-! ## The residuals through the draws of $p$ and $r_3$ -/

/-- **With no coordinate fixed, the protected-write residual vanishes exactly when the
protection equation holds.** -/
def ProtectionVanishesInitiallyIff : Prop :=
  ∀ (admitted : Admitted) (bits : BitTable admitted),
    ProtectionVanishesAfter admitted bits (Fin.elim0 : Fin 0 → F128) (Fin.elim0 : Fin 0 → F128) ↔
      ProtectedStoresKeep admitted.widths (fieldTable bits) admitted.pub admitted.protectedWords

/-- **With no bit coordinate fixed, the output residual vanishes exactly when the outputs
agree.** -/
def OutputsVanishInitiallyIff : Prop :=
  ∀ (admitted : Admitted) (bits : BitTable admitted),
    OutputsVanishAfter admitted bits (Fin.elim0 : Fin 0 → F128) ↔
      OutputsAgree admitted.widths (fieldTable bits) admitted.pub

/-- **Fixing one more bit coordinate carries the protected-write residual.** With
`bitCount < 6` bit coordinates and at most $t$ cycle coordinates fixed: if the residual vanishes,
it vanishes after fixing the next bit coordinate to any value; if it does not, at most one value
of the next coordinate makes it vanish, since the extension is multilinear. A challenge that
fixes the coordinate is bad with probability at most $1/q$, within the charge of the round that
draws it. -/
def ProtectionCarriesAtBit : Prop :=
  ∀ (admitted : Admitted) (bits : BitTable admitted) (bitCount cycleCount : ℕ)
      (bitPrefix : Fin bitCount → F128) (cyclePrefix : Fin cycleCount → F128),
    bitCount < 6 → cycleCount ≤ admitted.logT →
    (ProtectionVanishesAfter admitted bits bitPrefix cyclePrefix →
      ∀ value, ProtectionVanishesAfter admitted bits (Fin.snoc bitPrefix value) cyclePrefix) ∧
    (¬ ProtectionVanishesAfter admitted bits bitPrefix cyclePrefix →
      {value | ProtectionVanishesAfter admitted bits (Fin.snoc bitPrefix value) cyclePrefix}.Subsingleton)

/-- **Fixing one more cycle coordinate carries the protected-write residual**, as
`ProtectionCarriesAtBit` with at most six bit coordinates and fewer than $t$ cycle coordinates
fixed. -/
def ProtectionCarriesAtCycle : Prop :=
  ∀ (admitted : Admitted) (bits : BitTable admitted) (bitCount cycleCount : ℕ)
      (bitPrefix : Fin bitCount → F128) (cyclePrefix : Fin cycleCount → F128),
    bitCount ≤ 6 → cycleCount < admitted.logT →
    (ProtectionVanishesAfter admitted bits bitPrefix cyclePrefix →
      ∀ value, ProtectionVanishesAfter admitted bits bitPrefix (Fin.snoc cyclePrefix value)) ∧
    (¬ ProtectionVanishesAfter admitted bits bitPrefix cyclePrefix →
      {value | ProtectionVanishesAfter admitted bits bitPrefix (Fin.snoc cyclePrefix value)}.Subsingleton)

/-- **Fixing one more bit coordinate carries the output residual**, as `ProtectionCarriesAtBit`
for `OutputsVanishAfter` with fewer than six bit coordinates fixed. -/
def OutputsCarryAtBit : Prop :=
  ∀ (admitted : Admitted) (bits : BitTable admitted) (bitCount : ℕ)
      (bitPrefix : Fin bitCount → F128),
    bitCount < 6 →
    (OutputsVanishAfter admitted bits bitPrefix →
      ∀ value, OutputsVanishAfter admitted bits (Fin.snoc bitPrefix value)) ∧
    (¬ OutputsVanishAfter admitted bits bitPrefix →
      {value | OutputsVanishAfter admitted bits (Fin.snoc bitPrefix value)}.Subsingleton)

/-- **With all coordinates fixed, the carried residuals are the input claims.** `InputHolds` holds
exactly when the four read claims are the true values at $(p, r_3)$ (`trueInputStatement`), the
protected-write residual vanishes with $p$ and $r_3$ fixed, and the output residual vanishes with
$p$ fixed. -/
def InputHoldsIffCarried : Prop :=
  ∀ (admitted : Admitted) (claims : InputStatement admitted) (bits : BitTable admitted),
    InputHolds admitted claims bits ↔
      claims = trueInputStatement admitted bits claims.p claims.r₃ ∧
        ProtectionVanishesAfter admitted bits claims.p claims.r₃ ∧
        OutputsVanishAfter admitted bits claims.p

/-- **The machine entries make the input claims true.** If protected stores keep and the outputs
agree for the witness table `bits`, then at every bit point $p$ and cycle point $r_3$ the true
read claims (`trueInputStatement`) lie in the input language. This is how an honest run reaches
the input of the batch. -/
def InputHoldsOfEntries : Prop :=
  ∀ (admitted : Admitted) (bits : BitTable admitted) (p : Fin 6 → F128)
      (r₃ : Fin admitted.logT → F128),
    ProtectedStoresKeep admitted.widths (fieldTable bits) admitted.pub admitted.protectedWords →
    OutputsAgree admitted.widths (fieldTable bits) admitted.pub →
    InputHolds admitted (trueInputStatement admitted bits p r₃) bits

/-- **The `ramVal` output splits into the machine state and the protection term.** The true
`ramVal` value at $(a_{\rm ram}, p, r_4)$ is $\widetilde{\mathrm{RamVal}}(a_{\rm ram}, p, r_4)$
plus $\gamma_p \widetilde C(a_{\rm ram})$ times the extension of $\mathrm{Store}[j]\,
\mathrm{Inc}[i, j]$ at $(p, r_4)$, with $C$ the protected-word mask. The factor
$\gamma_p \widetilde C(a_{\rm ram})$ is the protection weight that `memory.value` reads and
removes. -/
def ProtectedValueSplits : Prop :=
  ∀ (admitted : Admitted) (bits : BitTable admitted) (p : Fin 6 → F128) (γp : F128)
      (aRam : Fin admitted.logKRam → F128) (r₄ : Fin admitted.logT → F128),
    (trueValues (ReadConfig.native admitted) bits p γp aRam r₄).ramVal =
      threePartValue aRam p r₄ (Tables.ramVal admitted.widths (fieldTable bits) admitted.pub) +
        γp * mleAt aRam (Tables.protectedMask admitted.protectedWords) *
          twoPartValue p r₄ fun bit cycle =>
            Tables.store admitted.widths (fieldTable bits) admitted.pub cycle *
              Tables.incTable (fieldTable bits) bit cycle

/-! ## The interface records -/

/-- **The record update keeps every upstream claim.** For any upstream record type `R` and
projection `reads`, `updateOutput` returns the upstream record unchanged next to this batch's
fields, so the batch's input statement read from the updated record is the one read before. -/
def UpdateKeepsUpstream : Prop :=
  ∀ (admitted : Admitted) (R : Type) (reads : R → UpstreamReads admitted) (record : R)
      (output : OutputStatement admitted),
    (updateOutput record output).1 = record ∧
      projectInput (reads ∘ Prod.fst) (updateOutput record output) = projectInput reads record

/-! ## The batch for a port plan -/

-- CHECK: the configured replay refinement and decision agreement wait for an executable stage
-- with ports; `Verifier.Stages.Memory.Read.run` is the RV64I stage only.

/-- **Configured admission preserves the RAM and bytecode domains.** The header fixes
the RAM exponent and the program fixes the bytecode exponent. Successful admission checks
both chunk counts, so the placement can split the addresses without changing their sizes.
`ReadConfig.ofAdmission` uses these equalities to index the public rows. -/
def ReadDimensionsOfAdmission : Prop :=
  ∀ (registration : Spec.Registration) (logT : ℕ)
    (statement : Spec.ConfiguredStatement registration.configuration)
    (header : Spec.Header registration.configuration logT) (placement : Spec.Placement)
    (bitzPlan : Option Spec.BitzPlan) (admitted : Spec.Admitted registration logT),
    Spec.admitHeader registration statement header placement bitzPlan = .ok admitted →
      ReadDimensionsAgree admitted

/-- For a port plan with $a$ address and $t$ cycle variables, the errors of
`configuredRoundError` along any execution sum to at most $(4a + 3t + 2 + e)/2^{128}$, where
$e$ adds one for the separate `RegisterRead` phase when some family compares,
$\nu_P + n_P + 1$ for each comparison, and, when a family writes, $a$ for the writer
address and one more if the plan has read folds. -/
def ConfiguredPathErrorLe : Prop :=
  ∀ (plan : PortPlan) (addressBits cycleBits : ℕ)
      (path : Path (configuredProtocolSpec plan addressBits cycleBits)),
    ∑ node ∈ challengeNodesOn oracleRoles (configuredProtocolSpec plan addressBits cycleBits) path,
        configuredRoundError plan addressBits cycleBits node
      ≤ ((4 * addressBits + 3 * cycleBits + 2 +
            (if (portComparisons plan).isEmpty then 0 else 1) +
            ((portComparisons plan).map fun shape => shape.pointBits + 1).sum +
            extraProtectionLoss plan addressBits : ℕ) : ℝ≥0∞) /
          (2 : ℝ≥0∞) ^ 128

/-- **Completeness of the memory read batch for a port plan** with error zero, for every
occupied plan, its port data `hooks` and every challenge oracle: on a true configured input
claim the honest prover's run is accepted with probability one, and its output claim is true. -/
def ConfiguredComplete : Prop :=
  ∀ (config : ReadConfig) (oracle : OracleBundle) (bitsOf : oracle.Data → ReadBits config)
    (plan : PortPlan) (hooks : PortHooks config oracle plan)
    (challenges : StatefulOracle unifSpec
      (challengeSpec oracleRoles (configuredProtocolSpec plan config.logKRam config.logT))),
    PlanOccupied plan →
    (Choreo.oracleReduction (configuredProtocol config oracle bitsOf plan hooks)).completeness
      challenges
      {claim | claim.1 ∈ configuredInputLanguage config oracle bitsOf plan hooks}
      {claim | claim.1 ∈ configuredOutputLanguage config oracle bitsOf plan hooks} 0

/-- **Round-by-round soundness of the memory read batch for a port plan**, from
`configuredInputLanguage` to `configuredOutputLanguage`, with uniform challenges and the errors
of `configuredRoundError`. The comparison terms of `PortHooks.readTable` have degree at most
$\nu_P+n_P+1$ in their own draws. Fresh folds separate them and the virtual reads from the
native claim and the combined protection residual. Both languages require the same disjointness
of port reads and native increments on the witness. -/
def ConfiguredRoundByRoundSound : Prop :=
  ∀ (config : ReadConfig) (oracle : OracleBundle) (bitsOf : oracle.Data → ReadBits config)
    (plan : PortPlan) (hooks : PortHooks config oracle plan),
    PlanOccupied plan →
    (Choreo.oracleVerifier (configuredProtocol config oracle bitsOf plan hooks)).rbrSoundness
      (configuredInputLanguage config oracle bitsOf plan hooks)
      (configuredOutputLanguage config oracle bitsOf plan hooks)
      (configuredRoundError plan config.logKRam config.logT)

/-- **Round-by-round knowledge soundness of the memory read batch for a port plan**, with the
challenges and errors of `ConfiguredRoundByRoundSound` and an empty auxiliary witness. -/
def ConfiguredKnowledgeSound : Prop :=
  ∀ (config : ReadConfig) (oracle : OracleBundle) (bitsOf : oracle.Data → ReadBits config)
    (plan : PortPlan) (hooks : PortHooks config oracle plan),
    PlanOccupied plan →
    (Choreo.oracleVerifier (configuredProtocol config oracle bitsOf plan hooks)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ configuredInputLanguage config oracle bitsOf plan hooks)
      (fun _ _ output (_ : Unit) =>
        output ∈ configuredOutputLanguage config oracle bitsOf plan hooks)
      (configuredRoundError plan config.logKRam config.logT)

/-- **The address rounds carry both native and straddle mirror residuals.** The selected
native RAM chunks cover their own slices of the address when the widths sum to $a$. Their
cycle point $r_3$ is fixed as in `MemoryReadMirrorRoundByRoundSound`. Each occupied straddle
family also has one base in plan order. Every certified chunk of each base uses its own
slice of the same address draw, for every record. Each residual has individual degree at
most two, within the cubic error of each address round. -/
def ConfiguredMirrorRoundByRoundSound : Prop :=
  ∀ (config : ReadConfig) (oracle : OracleBundle) (bitsOf : oracle.Data → ReadBits config)
    (plan : PortPlan) (hooks : PortHooks config oracle plan)
    (selected : List (Fin (Layout.constraintChunks config.widths).length))
    (bases : Fin plan.length → StraddleBase config oracle) (r₃ : Fin config.logT → F128),
    PlanOccupied plan → config.widths.ram.sum = config.logKRam →
    (∀ chunk ∈ selected, IsRamChunk config chunk) →
    (Choreo.oracleVerifier (configuredProtocol config oracle bitsOf plan hooks)).rbrSoundness
      {claim | claim ∈ configuredInputLanguage config oracle bitsOf plan hooks ∧
        RamMirrorRestricted config selected r₃ (bitsOf claim.2) ∧
        ∀ family, BaseMirrorsVanish (bases family) claim.2}
      {claim | claim ∈ configuredOutputLanguage config oracle bitsOf plan hooks ∧
        RamMirrorPending config selected r₃ (ConfiguredOutput.native plan claim.1).aRam
          (bitsOf claim.2) ∧
        ∀ family, BaseMirrorsVanishAt (bases family) claim.2
          (ConfiguredOutput.native plan claim.1).aRam}
      (configuredRoundError plan config.logKRam config.logT)

/-- **At the empty plan the configured languages are the native ones.** Over the witness table
with no port data, `configuredInputLanguage` is `inputLanguage` and `configuredOutputLanguage`
is `outputLanguage`, so the configured statements specialize to the native ones. -/
def ConfiguredLanguagesNative : Prop :=
  ∀ admitted : Admitted,
    configuredInputLanguage (ReadConfig.native admitted) (bitsOracle admitted) id []
        (emptyHooks (ReadConfig.native admitted) _) =
        inputLanguage admitted ∧
      configuredOutputLanguage (ReadConfig.native admitted) (bitsOracle admitted) id []
        (emptyHooks (ReadConfig.native admitted) _) =
        outputLanguage admitted

/-! ## The configured residuals through the bit and cycle draws -/

/-- **On Boolean cycles the combined protection equation gives both separate equations.**
The origin and native constraints exclude simultaneous native and port increments. This is
where the two terms separate, before any coordinates are fixed. The separate equations
then give `PortWordsKeepOfResidualsVanish` when RAM addresses are one-hot. -/
def ConfiguredProtectionVanishesInitiallyIff : Prop :=
  ∀ (config : ReadConfig) (oracle : OracleBundle) (plan : PortPlan)
    (hooks : PortHooks config oracle plan) (bits : ReadBits config) (data : oracle.Data),
    WriteSupportsDisjoint config hooks bits data →
      (ConfiguredProtectionVanishesAfter config hooks bits data
          (Fin.elim0 : Fin 0 → F128) (Fin.elim0 : Fin 0 → F128) ↔
        (∀ bit cycle, protectedResidual config bits bit cycle = 0) ∧
          PortWritesVanishAfter config hooks data
            (Fin.elim0 : Fin 0 → F128) (Fin.elim0 : Fin 0 → F128))

/-- **Fixing one more bit coordinate carries the combined protection residual.** With
a bit coordinate left, vanishing persists at every value. Otherwise at most one value
makes all the residuals vanish, since each is multilinear. -/
def ConfiguredProtectionCarriesAtBit : Prop :=
  ∀ (config : ReadConfig) (oracle : OracleBundle) (plan : PortPlan)
    (hooks : PortHooks config oracle plan) (bits : ReadBits config) (data : oracle.Data)
    (bitCount cycleCount : ℕ) (bitPrefix : Fin bitCount → F128) (cyclePrefix : Fin cycleCount → F128),
    bitCount < 6 → cycleCount ≤ config.logT →
    let vanishes := ConfiguredProtectionVanishesAfter config hooks bits data bitPrefix cyclePrefix
    let afterBit := fun value => ConfiguredProtectionVanishesAfter config hooks bits data
      (Fin.snoc bitPrefix value) cyclePrefix
    (vanishes → ∀ value, afterBit value) ∧ (¬ vanishes → {value | afterBit value}.Subsingleton)

/-- **Fixing one more cycle coordinate carries the combined protection residual**, with
the same singleton bound as `ConfiguredProtectionCarriesAtBit` when a cycle coordinate remains. -/
def ConfiguredProtectionCarriesAtCycle : Prop :=
  ∀ (config : ReadConfig) (oracle : OracleBundle) (plan : PortPlan)
    (hooks : PortHooks config oracle plan) (bits : ReadBits config) (data : oracle.Data)
    (bitCount cycleCount : ℕ) (bitPrefix : Fin bitCount → F128) (cyclePrefix : Fin cycleCount → F128),
    bitCount ≤ 6 → cycleCount < config.logT →
    let vanishes := ConfiguredProtectionVanishesAfter config hooks bits data bitPrefix cyclePrefix
    let afterCycle := fun value => ConfiguredProtectionVanishesAfter config hooks bits data
      bitPrefix (Fin.snoc cyclePrefix value)
    (vanishes → ∀ value, afterCycle value) ∧ (¬ vanishes → {value | afterCycle value}.Subsingleton)

/-- **Before the bit draws the configured output residual vanishes exactly when the
final RAM with the port writes agrees with the public output on all 64 bits.** -/
def ConfiguredOutputsVanishInitiallyIff : Prop :=
  ∀ (config : ReadConfig) (oracle : OracleBundle) (plan : PortPlan)
    (hooks : PortHooks config oracle plan) (bits : ReadBits config) (data : oracle.Data),
    ConfiguredOutputsVanishAfter config hooks bits data (Fin.elim0 : Fin 0 → F128) ↔
      ConfiguredOutputsAgree config hooks bits data

/-- **Fixing one more bit coordinate carries the output residual with the port writes.**
With fewer than six coordinates fixed, a zero residual stays zero and a nonzero one
vanishes for at most one value of the next coordinate. -/
def ConfiguredOutputsCarryAtBit : Prop :=
  ∀ (config : ReadConfig) (oracle : OracleBundle) (plan : PortPlan)
    (hooks : PortHooks config oracle plan) (bits : ReadBits config) (data : oracle.Data)
    (bitCount : ℕ) (bitPrefix : Fin bitCount → F128),
    bitCount < 6 →
    let vanishes := ConfiguredOutputsVanishAfter config hooks bits data bitPrefix
    let afterBit := fun value => ConfiguredOutputsVanishAfter config hooks bits data
      (Fin.snoc bitPrefix value)
    (vanishes → ∀ value, afterBit value) ∧ (¬ vanishes → {value | afterBit value}.Subsingleton)

/-- **Before the bit draws the comparison residuals vanish exactly when the old words
agree with RAM.** The test covers all 64 bits at every lane, record and participating port. -/
def ComparisonsVanishInitiallyIff : Prop :=
  ∀ (config : ReadConfig) (oracle : OracleBundle) (plan : PortPlan)
    (hooks : PortHooks config oracle plan) (bits : ReadBits config) (data : oracle.Data),
    ComparisonsVanishAfter config hooks bits data (Fin.elim0 : Fin 0 → F128) ↔
      ComparisonsAgree config hooks bits data

/-- **Fixing one more bit coordinate carries every old-word comparison.** With fewer
than six coordinates fixed, vanishing persists at every value. If a discrepancy remains,
at most one value makes all comparisons vanish, since each discrepancy is multilinear.
This gives the $6/|\mathbb F|$ bound over the six bit draws. -/
def ComparisonsCarryAtBit : Prop :=
  ∀ (config : ReadConfig) (oracle : OracleBundle) (plan : PortPlan)
    (hooks : PortHooks config oracle plan) (bits : ReadBits config) (data : oracle.Data)
    (bitCount : ℕ) (bitPrefix : Fin bitCount → F128),
    bitCount < 6 →
    let vanishes := ComparisonsVanishAfter config hooks bits data bitPrefix
    let afterBit := fun value => ComparisonsVanishAfter config hooks bits data
      (Fin.snoc bitPrefix value)
    (vanishes → ∀ value, afterBit value) ∧ (¬ vanishes → {value | afterBit value}.Subsingleton)

/-- **At the full bit point the comparisons and the bridge give exactly the port read
claim.** The independent folds separate the comparison targets and the bridge target.
Within a comparison, Boolean points select lanes and records, and the port coefficients
select individual ports. Only the virtual reads use the bridge's fixed weights. -/
def PortReadsIffCarried : Prop :=
  ∀ (config : ReadConfig) (oracle : OracleBundle) (plan : PortPlan)
    (hooks : PortHooks config oracle plan) (bits : ReadBits config) (data : oracle.Data)
    (p : Fin 6 → F128) (memory : Fin (memoryReads plan) → F128),
    FoldedReadsHold config hooks bits data p memory ↔
      ComparisonsVanishAfter config hooks bits data p ∧
        VirtualReadsHold config hooks bits data p memory

/-- **With all coordinates fixed, the carried residuals give the configured input claims.**
Alongside the read claims, the batch requires combined protection at $(p,r_3)$ and output
agreement at $p$, both over every RAM word. -/
def ConfiguredInputHoldsIffCarried : Prop :=
  ∀ (config : ReadConfig) (oracle : OracleBundle) (bitsOf : oracle.Data → ReadBits config)
    (plan : PortPlan) (hooks : PortHooks config oracle plan) (claims : ReadInput config)
    (memory : Fin (memoryReads plan) → F128) (data : oracle.Data),
    ConfiguredInputHolds config bitsOf hooks claims memory data ↔
      ConfiguredReadsHold config bitsOf hooks claims memory data ∧
        ConfiguredProtectionVanishesAfter config hooks (bitsOf data) data claims.p claims.r₃ ∧
        ConfiguredOutputsVanishAfter config hooks (bitsOf data) data claims.p

/-- **With no coordinate fixed, the port-write residual vanishes exactly when no port write
changes a protected word**: $C(k) \sum_P \mathrm{WA}_P[k, i, j] = 0$ at every word, bit and
cycle. -/
def PortWritesVanishInitiallyIff : Prop :=
  ∀ (config : ReadConfig) (oracle : OracleBundle) (plan : PortPlan)
    (hooks : PortHooks config oracle plan) (data : oracle.Data),
    PortWritesVanishAfter config hooks data (Fin.elim0 : Fin 0 → F128)
        (Fin.elim0 : Fin 0 → F128) ↔
      ∀ (k : Fin (2 ^ config.logKRam)) bit cycle,
        Tables.protectedMask config.protectedWords k * portWrites config hooks data k bit cycle = 0

/-- **Fixing one more bit coordinate carries the port-write residual**, as
`ProtectionCarriesAtBit`. -/
def PortWritesCarryAtBit : Prop :=
  ∀ (config : ReadConfig) (oracle : OracleBundle) (plan : PortPlan)
    (hooks : PortHooks config oracle plan) (data : oracle.Data) (bitCount cycleCount : ℕ)
    (bitPrefix : Fin bitCount → F128) (cyclePrefix : Fin cycleCount → F128),
    bitCount < 6 → cycleCount ≤ config.logT →
    (PortWritesVanishAfter config hooks data bitPrefix cyclePrefix →
      ∀ value, PortWritesVanishAfter config hooks data (Fin.snoc bitPrefix value) cyclePrefix) ∧
    (¬ PortWritesVanishAfter config hooks data bitPrefix cyclePrefix →
      {value | PortWritesVanishAfter config hooks data (Fin.snoc bitPrefix value)
        cyclePrefix}.Subsingleton)

/-- **Fixing one more cycle coordinate carries the port-write residual**, as
`ProtectionCarriesAtCycle`. -/
def PortWritesCarryAtCycle : Prop :=
  ∀ (config : ReadConfig) (oracle : OracleBundle) (plan : PortPlan)
    (hooks : PortHooks config oracle plan) (data : oracle.Data) (bitCount cycleCount : ℕ)
    (bitPrefix : Fin bitCount → F128) (cyclePrefix : Fin cycleCount → F128),
    bitCount ≤ 6 → cycleCount < config.logT →
    (PortWritesVanishAfter config hooks data bitPrefix cyclePrefix →
      ∀ value, PortWritesVanishAfter config hooks data bitPrefix (Fin.snoc cyclePrefix value)) ∧
    (¬ PortWritesVanishAfter config hooks data bitPrefix cyclePrefix →
      {value | PortWritesVanishAfter config hooks data bitPrefix
        (Fin.snoc cyclePrefix value)}.Subsingleton)

-- CHECK: the history is the machine's RAM once `reduce.ports` authenticates the write shares
-- against the records and the coverage chain gives every crossing access a record
-- (`docs/arklib-model/mask3-ports.md`, items 1 and 5); those premises belong to that batch.
/-- **The two protection residuals keep every protected word in the history with the port
writes.** If each cycle selects one RAM word, the native protected-write residual vanishes on the
cube, and the port-write residual vanishes on the cube, then at every cycle every protected word
has the same value in each bit before and after the cycle (`portRamAt`). A split store has zero
native increment, so the port-write residual is what protects its words. -/
def PortWordsKeepOfResidualsVanish : Prop :=
  ∀ (config : ReadConfig) (oracle : OracleBundle) (bitsOf : oracle.Data → ReadBits config)
    (plan : PortPlan) (hooks : PortHooks config oracle plan) (data : oracle.Data),
    RamAccess config.widths (readFieldTable (bitsOf data)) config.pub →
    (∀ bit cycle, protectedResidual config (bitsOf data) bit cycle = 0) →
    PortWritesVanishAfter config hooks data (Fin.elim0 : Fin 0 → F128)
      (Fin.elim0 : Fin 0 → F128) →
    ∀ (cycle : Fin (2 ^ config.logT)) (k : Fin (2 ^ Tables.logKRam config.widths)),
      ProtectedWord config.protectedWords k → ∀ bit,
        portRamAt config hooks (bitsOf data) data k bit (cycle.val + 1) =
          portRamAt config hooks (bitsOf data) data k bit cycle.val

/-- **The record update for a port plan keeps every upstream claim.** The update returns the
upstream record unchanged, and the projection reads the native input through `reads` and the
bridge target through `memory`. -/
def ConfiguredUpdateKeepsUpstream : Prop :=
  ∀ (config : ReadConfig) (R : Type) (plan : PortPlan) (reads : R → ReadSources config)
    (memory : R → Fin (memoryReads plan) → F128) (record : R)
    (output : ConfiguredOutput config plan),
    (updateConfiguredOutput plan record output).1 = record ∧
      ConfiguredInput.native plan (projectConfiguredInput plan reads memory record) =
        (reads record).toInput ∧
      ConfiguredInput.memory plan (projectConfiguredInput plan reads memory record) =
        memory record

/-- **At the empty plan the record maps are the native ones.** -/
def ConfiguredMapsNative : Prop :=
  ∀ (admitted : Admitted) (R : Type) (reads : R → UpstreamReads admitted)
    (memory : R → Fin (memoryReads []) → F128),
    projectConfiguredInput [] reads memory = projectInput reads ∧
      updateConfiguredOutput (config := ReadConfig.native admitted) (R := R) [] = updateOutput

end BinaryJoltQed.Piop.Memory.Read
