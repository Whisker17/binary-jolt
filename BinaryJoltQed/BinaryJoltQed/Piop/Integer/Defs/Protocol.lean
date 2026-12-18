import BinaryJoltQed.Piop.Field
import BinaryJoltQed.Piop.Integer.Defs.ProtocolSpec

/-!
# The prime-field prefix of the integer argument

The front of the integer argument reduces the integer equations of the M records to one claim
about the committed bits: the value modulo $q$ of their multilinear extension at a point. It first
fixes the prime $q$ (fixed, sampled by Rust's rules, or drawn by the ideal sampler), then runs two
Sum-checks modulo $q$: one over the record slots that turns the equations into $3E$ claims about
the forms at a record point, and one over the bits that turns the batched claims into the bit
query. The exponent argument in `Piop/Integer/Exponent/Defs/Protocol.lean` takes this query
to the decoder pieces and normalized claims.

## Main definitions

* `integerBitsInterface`, `integerBitsOracle`: the committed bits as an oracle.
* `RecordRoundState`, `recordRound`: a round over the record slots, with its honest coefficients
  `recordRoundCoefficients`.
* `BitRoundState`, `bitRound`: a round over the bits, with its honest coefficients
  `bitRoundCoefficients`.
* `BitQuery`, `bitQueryLanguage`: the output claim and its language.
* `drawJointOn`: the joint draw, with no move when it has no coordinates.
* `modularFront`: the front modulo a given $q$.
* `choosePrime`, `chooseIdealPrime`: the choice of $q$.
* `bitzFront`, `idealBitzFront`: the prime-field prefix.
* `recordRoundOn`, `bitRoundOn`, `modularFrontOn`, `choosePrimeOn`, `chooseIdealPrimeOn`,
  `bitzFrontOn`, `idealBitzFrontOn`: the same scripts over a configured oracle bundle, from whose
  data the prover reads the bits. The scripts above use `integerBitsOracle`.
* `emptyFront`: the front of a proof with zero M capacity, which has no moves.
* `integerLanguage`, `modularLanguage`, `soundModularLanguage`, `modularRelation`: the input
  languages and relations.
* `primeAbortProbability`: the completeness error of Rust's prime source.

## Main statements

This file states no theorems. The statements are in `Piop/Integer/Statements.lean`.

-/

namespace BinaryJoltQed.Piop.Integer

open scoped BigOperators Interactive.Choreo.ProtocolNotation
open Interactive Interaction OracleComp BF128Ghash

variable (system : IntegerSystem)

/-- Oracle access to the committed bits: a query is a point of $\mathbb{F}_{2^{128}}^n$, and the
answer is the multilinear extension of the bits over $\mathbb{F}_{2^{128}}$ at that point.
-- CHECK: The configured projection fixes the logical bits. The opening stage still needs
-- to authenticate the resulting primitive claims against the committed columns. -/
@[reducible]
def integerBitsInterface : OracleInterface system.Bits where
  Query := Fin system.logBits → ConcreteBF128Ghash
  spec := (Fin system.logBits → ConcreteBF128Ghash) →ₒ ConcreteBF128Ghash
  answer bits point := multilinearAt point fun bit => if bits bit then 1 else 0

/-- The committed bits as an oracle. -/
@[reducible]
def integerBitsOracle : OracleBundle :=
  OracleBundle.of system.Bits (integerBitsInterface system)

/-- **The integer language**: the M records' equations hold over $\mathbb{Z}$ on the attached
bits. The input statement carries no data. -/
def integerLanguage : Set (Unit × (integerBitsOracle system).Data) :=
  {input | IntegerEquationsHold system input.2}

/-- **The modular language**: the equations hold modulo the prime in the statement. -/
def modularLanguage : Set (ℕ × (integerBitsOracle system).Data) :=
  {input | ModularEquationsHold system input.1 input.2}

/-- **The modular language for soundness with primes at least `primeLow`**: the equations hold
modulo $q$, or $q$ is not a prime at least `primeLow`. The front modulo $q$ is sound only for such
primes; the error of the prime choice accounts for the other values (`primeError`). -/
def soundModularLanguage (primeLow : ℕ) : Set (ℕ × (integerBitsOracle system).Data) :=
  {input | ¬ (input.1.Prime ∧ primeLow ≤ input.1) ∨ ModularEquationsHold system input.1 input.2}

/-- **The completeness relation of the front modulo $q$**: the equations hold modulo $q$, and
$0 < q < 2^{128}$, so that every residue has a canonical word. -/
def modularRelation : Set ((ℕ × (integerBitsOracle system).Data) × Unit) :=
  {input | 0 < input.1.1 ∧ input.1.1 < 2 ^ 128 ∧ ModularEquationsHold system input.1.1 input.1.2}

/-! ### The Sum-check over the record slots -/

/-- The verifier's state before record round `rounds`, modulo `prime`: the record point $\tau$,
the equation weights $\eta$, the current claim with the equality factors of the bound
coordinates removed, and the challenges so far. -/
structure RecordRoundState (prime rounds : ℕ) where
  /-- The record point $\tau$. -/
  recordPoint : Fin system.logRecords → ZMod prime
  /-- The equation weights $\eta$, with $\eta_0 = 1$. -/
  equationWeight : Fin system.equationCount → ZMod prime
  /-- The current claim. -/
  claim : ZMod prime
  /-- The round challenges so far. -/
  challenges : Fin rounds → ZMod prime

/-- The state before the first record round, from the joint draw: $\tau$ is the first $m$ draws,
$\eta_0 = 1$ and $\eta_e$ is draw $m + e - 1$, each reduced modulo `prime`. The claim is zero. -/
def initialRecordState (prime : ℕ) (joint : Fin system.jointDrawCount → WideDraw) :
    RecordRoundState system prime 0 where
  recordPoint k := decodeWide prime (joint ⟨k, by unfold IntegerSystem.jointDrawCount; omega⟩)
  equationWeight e :=
    if hFirst : e.val = 0 then 1
    else decodeWide prime (joint ⟨system.logRecords + (e - 1), by
      unfold IntegerSystem.jointDrawCount; have := e.isLt; omega⟩)
  claim := 0
  challenges := Fin.elim0

/-- The value at the round point of record round `state` of one side of one equation, with the
free coordinate at `free` and the coordinates above it read from `tail`. -/
def recordSideAt {prime rounds : ℕ} (bits : system.Bits) (state : RecordRoundState system prime rounds)
    (equation : Fin system.equationCount) (side : FormSide) (free : ZMod prime) (tail : ℕ) :
    ZMod prime :=
  system.formAt prime bits equation side (roundPoint state.challenges free tail)

/-- **The honest coefficients of a record round**: the linear and quadratic coefficients $q_1$,
$q_2$ of $h_j(X) = \sum_{y} \mathrm{eq}(\tau_{>j}, y) \, G(r_{<j}, X, y)$, where
$G = \sum_e \eta_e (\tilde A_e \tilde B_e - \tilde C_e)$. Each form is affine in $X$, so with
$A_0$, $A_1$ its values at $X = 0, 1$ and $\Delta A = A_1 - A_0$:
$q_2 = \sum_y \mathrm{eq} \sum_e \eta_e \Delta A \, \Delta B$ and
$q_1 = \sum_y \mathrm{eq} \sum_e \eta_e (A_0 \Delta B + \Delta A \, B_0 - \Delta C)$. -/
def recordRoundCoefficients {prime rounds : ℕ} (bits : system.Bits)
    (state : RecordRoundState system prime rounds) : ZMod prime × ZMod prime :=
  let side := recordSideAt system bits state
  let delta := fun equation formSide tail =>
    side equation formSide 1 tail - side equation formSide 0 tail
  (∑ tail ∈ tailIndices system.logRecords rounds,
      tailWeight state.recordPoint rounds tail * ∑ equation, state.equationWeight equation *
        (side equation .left 0 tail * delta equation .right tail +
          delta equation .left tail * side equation .right 0 tail - delta equation .output tail),
    ∑ tail ∈ tailIndices system.logRecords rounds,
      tailWeight state.recordPoint rounds tail * ∑ equation, state.equationWeight equation *
        (delta equation .left tail * delta equation .right tail))

/-- The verifier's state after record round `round`: with $q_1$, $q_2$ decoded and the challenge
$r$ reduced modulo `prime`, the constant coefficient is $c - \tau_j (q_1 + q_2)$ and the next claim
is $h_j(r) = c - \tau_j (q_1 + q_2) + q_1 r + q_2 r^2$.
`crates/binary-jolt-verifier/src/bitz/piop/rounds.rs::reduce_stream` -/
def nextRecordState {prime : ℕ} (round : Fin system.logRecords)
    (state : RecordRoundState system prime round) (linear quadratic : Word) (draw : WideDraw) :
    RecordRoundState system prime (round + 1) where
  recordPoint := state.recordPoint
  equationWeight := state.equationWeight
  claim :=
    let linearValue := decodeWordOrZero prime linear
    let quadraticValue := decodeWordOrZero prime quadratic
    let challenge := decodeWide prime draw
    state.claim - state.recordPoint round * (linearValue + quadraticValue) +
      linearValue * challenge + quadraticValue * challenge ^ 2
  challenges := Fin.snoc state.challenges (decodeWide prime draw)

/-- **One round of the Sum-check over the record slots, over a configured oracle bundle.** The
prover reads the bits from the bundle's data with `bitsOf` and sends the words of $q_1$ and $q_2$;
the verifier checks that both are canonical, draws the challenge and updates the state with
`nextRecordState`. The oracles pass through. -/
def recordRoundOn (bundle : OracleBundle) (bitsOf : bundle.Data → system.Bits) (prime : ℕ)
    (round : Fin system.logRecords) :
    Choreo.OracleScript (RecordRoundState system prime round) bundle
      (RecordRoundState system prime (round + 1)) bundle outerRoundProtocolSpec :=
  protocol
    input state, oracles tables
    prover sends linear : Word :=
      encodeResidue prime (recordRoundCoefficients system (bitsOf tables) state).1
    prover sends quadratic : Word :=
      encodeResidue prime (recordRoundCoefficients system (bitsOf tables) state).2
    verifier checks "canonical record round words" :
      (decodeWord prime linear).isSome ∧ (decodeWord prime quadratic).isSome
    verifier sends challenge draw : WideDraw
    output nextRecordState system round state linear quadratic draw, oracles tables

/-- **One round of the Sum-check over the record slots**, with the committed bits as the only
oracle: `recordRoundOn` over `integerBitsOracle`. -/
def recordRound (prime : ℕ) (round : Fin system.logRecords) :
    Choreo.OracleScript (RecordRoundState system prime round) (integerBitsOracle system)
      (RecordRoundState system prime (round + 1)) (integerBitsOracle system)
      outerRoundProtocolSpec :=
  recordRoundOn system (integerBitsOracle system) id prime round

/-! ### The Sum-check over the bits -/

/-- The verifier's state before bit round `rounds`, modulo `prime`: the record point $\rho$ from
the first Sum-check, the claim weights $\lambda$, the current claim and the challenges so far. -/
structure BitRoundState (prime rounds : ℕ) where
  /-- The record point $\rho$. -/
  recordPoint : Fin system.logRecords → ZMod prime
  /-- The claim weights $\lambda$. -/
  claimWeight : Fin (3 * system.equationCount) → ZMod prime
  /-- The current claim. -/
  claim : ZMod prime
  /-- The round challenges so far. -/
  challenges : Fin rounds → ZMod prime

/-- The batched claim of the bit Sum-check: $\sum_{e,\text{side}} \lambda_{3e+\text{side}}
(v_{e,\text{side}} - \mathrm{const}_{e,\text{side}}(\rho))$, for the claim values $v$.
`crates/binary-jolt-verifier/src/bitz/piop/query.rs::batched_claim` -/
def batchedQueryClaim {prime : ℕ} (recordPoint : Fin system.logRecords → ZMod prime)
    (claimWeight : Fin (3 * system.equationCount) → ZMod prime)
    (claimValue : Fin system.equationCount → FormSide → ZMod prime) : ZMod prime :=
  ∑ equation, ∑ side, claimWeight (system.claimIndex equation side) *
    (claimValue equation side - system.formConstantAt prime equation side recordPoint)

/-- The weight of the bit query at a point: the multilinear extension of `queryWeight` over the
bits. -/
def queryWeightAt {prime rounds : ℕ} (state : BitRoundState system prime rounds)
    (point : Fin system.logBits → ZMod prime) : ZMod prime :=
  multilinearAt point (system.queryWeight prime state.recordPoint state.claimWeight)

/-- **The honest coefficients of a bit round**: the constant and quadratic coefficients $c_0$,
$c_2$ of $p_j(X) = \sum_y \tilde W(r_{<j}, X, y) \, \tilde x(r_{<j}, X, y)$. With $W_0$, $W_1$,
$x_0$, $x_1$ the values at $X = 0, 1$: $c_0 = \sum_y W_0 x_0$ and
$c_2 = \sum_y (W_1 - W_0)(x_1 - x_0)$. -/
def bitRoundCoefficients {prime rounds : ℕ} (bits : system.Bits)
    (state : BitRoundState system prime rounds) : ZMod prime × ZMod prime :=
  let weight := fun free tail => queryWeightAt system state (roundPoint state.challenges free tail)
  let value := fun free tail =>
    multilinearAt (roundPoint state.challenges free tail) (system.bitTable prime bits)
  (∑ tail ∈ tailIndices system.logBits rounds, weight 0 tail * value 0 tail,
    ∑ tail ∈ tailIndices system.logBits rounds,
      (weight 1 tail - weight 0 tail) * (value 1 tail - value 0 tail))

/-- The verifier's state after bit round `round`: with $c_0$, $c_2$ decoded and the challenge $r$
reduced modulo `prime`, the linear coefficient is $c - 2 c_0 - c_2$ and the next claim is
$c_0 + (c - 2 c_0 - c_2) r + c_2 r^2$.
`crates/binary-jolt-verifier/src/bitz/piop/rounds.rs::reduce_stream` -/
def nextBitState {prime : ℕ} (round : Fin system.logBits)
    (state : BitRoundState system prime round) (constant quadratic : Word) (draw : WideDraw) :
    BitRoundState system prime (round + 1) where
  recordPoint := state.recordPoint
  claimWeight := state.claimWeight
  claim :=
    let constantValue := decodeWordOrZero prime constant
    let quadraticValue := decodeWordOrZero prime quadratic
    let challenge := decodeWide prime draw
    constantValue + (state.claim - 2 * constantValue - quadraticValue) * challenge +
      quadraticValue * challenge ^ 2
  challenges := Fin.snoc state.challenges (decodeWide prime draw)

/-- **One round of the Sum-check over the bits, over a configured oracle bundle.** The prover
reads the bits with `bitsOf` and sends the words of $c_0$ and $c_2$; the verifier checks that both
are canonical, draws the challenge and updates the state with `nextBitState`. -/
def bitRoundOn (bundle : OracleBundle) (bitsOf : bundle.Data → system.Bits) (prime : ℕ)
    (round : Fin system.logBits) :
    Choreo.OracleScript (BitRoundState system prime round) bundle
      (BitRoundState system prime (round + 1)) bundle innerRoundProtocolSpec :=
  protocol
    input state, oracles tables
    prover sends constant : Word :=
      encodeResidue prime (bitRoundCoefficients system (bitsOf tables) state).1
    prover sends quadratic : Word :=
      encodeResidue prime (bitRoundCoefficients system (bitsOf tables) state).2
    verifier checks "canonical bit round words" :
      (decodeWord prime constant).isSome ∧ (decodeWord prime quadratic).isSome
    verifier sends challenge draw : WideDraw
    output nextBitState system round state constant quadratic draw, oracles tables

/-- **One round of the Sum-check over the bits**, with the committed bits as the only oracle:
`bitRoundOn` over `integerBitsOracle`. -/
def bitRound (prime : ℕ) (round : Fin system.logBits) :
    Choreo.OracleScript (BitRoundState system prime round) (integerBitsOracle system)
      (BitRoundState system prime (round + 1)) (integerBitsOracle system)
      innerRoundProtocolSpec :=
  bitRoundOn system (integerBitsOracle system) id prime round

/-! ### The front -/

/-- **The bit query**, the output claim of the front: the prime $q$, a point
$r \in \mathbb{F}_q^n$ and a claimed value. `crates/binary-jolt-verifier/src/bitz/piop/verify.rs::run`
(`LogicalBitQuery`) -/
structure BitQuery where
  /-- The prime $q$. -/
  prime : ℕ
  /-- The bit point $r$. -/
  point : Fin system.logBits → ZMod prime
  /-- The claimed value of the bits' multilinear extension modulo $q$ at $r$. -/
  value : ZMod prime

/-- **The output language**: the claimed value is the multilinear extension modulo $q$ of the
attached bits at the bit point. -/
def bitQueryLanguage : Set (BitQuery system × (integerBitsOracle system).Data) :=
  {output | output.1.value = multilinearAt output.1.point (system.bitTable output.1.prime output.2)}

/-- The state before the first bit round, after the record Sum-check ended at $\rho$ with the
claim values `claimValue` and the claim weights drawn as `weights`. -/
def initialBitState {prime : ℕ} (recordPoint : Fin system.logRecords → ZMod prime)
    (claimValue : Fin system.equationCount → FormSide → ZMod prime)
    (weights : Fin (3 * system.equationCount) → WideDraw) : BitRoundState system prime 0 where
  recordPoint := recordPoint
  claimWeight f := decodeWide prime (weights f)
  claim := batchedQueryClaim system recordPoint (fun f => decodeWide prime (weights f)) claimValue
  challenges := Fin.elim0

/-- **The joint draw**, over a configured oracle bundle: the input statement is the prime, and
the output pairs it with the drawn vector. A draw of no coordinates makes no move and outputs the
empty vector. -/
def drawJointOn (bundle : OracleBundle) : (count : ℕ) →
    Choreo.OracleScript ℕ bundle (ℕ × (Fin count → WideDraw)) bundle (jointDrawProtocolSpecOf count)
  | 0 =>
    protocol
      input prime, oracles tables
      output (prime, Fin.elim0), oracles tables
  | count + 1 =>
    protocol
      input prime, oracles tables
      verifier sends challenge joint : Fin (count + 1) → WideDraw
      output (prime, joint), oracles tables

/-- **The front modulo $q$, over a configured oracle bundle.** The input statement is the prime
$q$; the prover reads the bits from the bundle's data with `bitsOf`, and the oracles pass through.
1. The verifier draws the joint vector, if it has coordinates (`drawJointOn`), and sets $\tau$
   and $\eta$ (`initialRecordState`).
2. $m$ record rounds (`recordRoundOn`) end at the record point $\rho$ with a claim $c$.
3. The prover sends the $3E$ claim words $v_{e,\text{side}} = \tilde F_{e,\text{side}}(\rho)$; the
   verifier checks that they are canonical and that
   $c = \sum_e \eta_e (v_{e,\mathrm{left}} v_{e,\mathrm{right}} - v_{e,\mathrm{output}})$.
4. The verifier draws the claim weights $\lambda$.
5. $n$ bit rounds (`bitRoundOn`) start from the batched claim and end at the bit point $r$ with a
   claim $c'$.
6. The prover sends the value word $u = \tilde x(r)$; the verifier checks that it is canonical and
   that $c' = \tilde W(r) \cdot u$.
The output is the bit query $(q, r, u)$.
`crates/binary-jolt-verifier/src/bitz/piop/verify.rs::run` (checks `OuterCheck`,
`InnerCheck`) -/
def modularFrontOn (bundle : OracleBundle) (bitsOf : bundle.Data → system.Bits) :
    Choreo.OracleScript ℕ bundle (BitQuery system) bundle (modularFrontProtocolSpec system) :=
  protocol
    input _
    run (prime, joint) ← drawJointOn bundle system.jointDrawCount
    repeat i < system.logRecords from initialRecordState system prime joint,
        statement (RecordRoundState system prime i), oracles bundle
      run recordRoundOn system bundle bitsOf prime i
    input recordState, oracles tables
    prover sends claims : Fin system.equationCount → FormSide → Word :=
      fun equation side =>
        encodeResidue prime (system.formAt prime (bitsOf tables) equation side
          recordState.challenges)
    verifier checks "canonical claim words" :
      ∀ equation side, (decodeWord prime (claims equation side)).isSome
    verifier checks "outer check" :
      recordState.claim = ∑ equation, recordState.equationWeight equation *
        (decodeWordOrZero prime (claims equation .left) *
            decodeWordOrZero prime (claims equation .right) -
          decodeWordOrZero prime (claims equation .output))
    verifier sends challenge weights : Fin (3 * system.equationCount) → WideDraw
    repeat i < system.logBits from
        initialBitState system recordState.challenges
          (fun equation side => decodeWordOrZero prime (claims equation side)) weights,
        statement (BitRoundState system prime i), oracles bundle
      run bitRoundOn system bundle bitsOf prime i
    input bitState, oracles tables
    prover sends value : Word :=
      encodeResidue prime (multilinearAt bitState.challenges (system.bitTable prime (bitsOf tables)))
    verifier checks "canonical value word" : (decodeWord prime value).isSome
    verifier checks "inner check" :
      bitState.claim = queryWeightAt system bitState bitState.challenges *
        decodeWordOrZero prime value
    output ⟨prime, bitState.challenges, decodeWordOrZero prime value⟩, oracles tables

/-- **The front modulo $q$**, with the committed bits as the only oracle: `modularFrontOn` over
`integerBitsOracle`. The input statement is the prime $q$. -/
def modularFront :
    Choreo.OracleScript ℕ (integerBitsOracle system) (BitQuery system) (integerBitsOracle system)
      (modularFrontProtocolSpec system) :=
  modularFrontOn system (integerBitsOracle system) id

/-- The prime that Rust's sampler returns on the raw draws, and zero when it aborts (the verifier
has then rejected). -/
def sampledPrime (interval : SamplingInterval) (work : SamplerWork) (draws : RawDraws) : ℕ :=
  ((drawPrime interval work draws).toOption).getD 0

/-- **The choice of the prime by Rust's rules, over a configured oracle bundle.** A fixed prime
is output with no move. A sampled prime is drawn by `drawPrime` from the raw draws; the verifier
rejects when the sampler aborts.
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs::verify_planned` -/
def choosePrimeOn (bundle : OracleBundle) : (source : PrimeSource) →
    Choreo.OracleScript Unit bundle ℕ bundle (primeProtocolSpec source)
  | .fixed prime .. =>
    protocol
      input _, oracles tables
      output prime, oracles tables
  | .sampled interval work =>
    protocol
      input _, oracles tables
      verifier sends challenge draws : RawDraws
      verifier checks "prime sampled" : (drawPrime interval work draws).toOption.isSome
      output sampledPrime interval work draws, oracles tables

/-- **The choice of the prime by Rust's rules**, with the committed bits as the only oracle. -/
def choosePrime : (source : PrimeSource) →
    Choreo.OracleScript Unit (integerBitsOracle system) ℕ (integerBitsOracle system)
      (primeProtocolSpec source) :=
  choosePrimeOn (integerBitsOracle system)

/-- **The completeness error of Rust's prime source**: zero for a fixed prime, and for a sampled
prime the probability that the sampler aborts on uniform raw draws. -/
noncomputable def primeAbortProbability : PrimeSource → ENNReal
  | .fixed .. => 0
  | .sampled interval work =>
      Pr{let draws ← $ᵗ RawDraws}[(drawPrime interval work draws).toOption.isNone]

/-- **The choice of the prime by the ideal sampler, over a configured oracle bundle**: a uniform
prime of the interval. -/
def chooseIdealPrimeOn (bundle : OracleBundle) (interval : SamplingInterval) :
    Choreo.OracleScript Unit bundle ℕ bundle (idealPrimeProtocolSpec interval) :=
  protocol
    input _, oracles tables
    verifier sends challenge prime : AllowedPrime interval
    output prime.val, oracles tables

/-- **The choice of the prime by the ideal sampler**: a uniform prime of the interval. -/
def chooseIdealPrime (interval : SamplingInterval) :
    Choreo.OracleScript Unit (integerBitsOracle system) ℕ (integerBitsOracle system)
      (idealPrimeProtocolSpec interval) :=
  chooseIdealPrimeOn (integerBitsOracle system) interval

/-- **The prime-field prefix with Rust's prime source, over a configured oracle
bundle**: `choosePrimeOn`, then `modularFrontOn` modulo the chosen prime. The oracles pass
through. `crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream` -/
def bitzFrontOn (bundle : OracleBundle) (bitsOf : bundle.Data → system.Bits)
    (source : PrimeSource) :
    Choreo.OracleScript Unit bundle (BitQuery system) bundle (bitzFrontProtocolSpec source system) :=
  protocol
    input statement
    run prime ← choosePrimeOn bundle source
    run modularFrontOn system bundle bitsOf

/-- **The prime-field prefix with Rust's prime source**: `bitzFrontOn` with the
committed bits as the only oracle.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream` -/
def bitzFront (source : PrimeSource) :
    Choreo.OracleScript Unit (integerBitsOracle system) (BitQuery system)
      (integerBitsOracle system) (bitzFrontProtocolSpec source system) :=
  bitzFrontOn system (integerBitsOracle system) id source

/-- **The prime-field prefix with the ideal sampler, over a configured oracle
bundle**: `chooseIdealPrimeOn`, then `modularFrontOn`. -/
def idealBitzFrontOn (bundle : OracleBundle) (bitsOf : bundle.Data → system.Bits)
    (interval : SamplingInterval) :
    Choreo.OracleScript Unit bundle (BitQuery system) bundle
      (idealBitzFrontProtocolSpec interval system) :=
  protocol
    input statement
    run prime ← chooseIdealPrimeOn bundle interval
    run modularFrontOn system bundle bitsOf

/-- **The prime-field prefix with the ideal sampler**: `idealBitzFrontOn` with the
committed bits as the only oracle. -/
def idealBitzFront (interval : SamplingInterval) :
    Choreo.OracleScript Unit (integerBitsOracle system) (BitQuery system)
      (integerBitsOracle system) (idealBitzFrontProtocolSpec interval system) :=
  idealBitzFrontOn system (integerBitsOracle system) id interval

/-- With zero M capacity the verifier skips arithmetic and preserves the statement
and the oracles.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_prepared_stream`,
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan` -/
def emptyFront (Stmt : Type) (bundle : OracleBundle) :
    Choreo.OracleScript Stmt bundle Stmt bundle OracleProtocolSpec.done :=
  protocol
    input statement, oracles tables
    output statement, oracles tables

end BinaryJoltQed.Piop.Integer
