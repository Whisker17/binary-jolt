import BinaryJoltQed.Piop.Integer.Exponent.Defs.Interface

/-!
# The exponent argument as a protocol

The exponent argument takes the bit query $(q, r, u)$ of the front modulo $q$ and reduces it to
pending claims on the committed tables, in $\mathbb{F}_{2^{128}}$
(`crates/binary-jolt-verifier/src/bitz/front.rs::verify_prepared`, the path without Keccak
chains):
1. the prover commits a single auxiliary payload if there are nonterminal levels;
2. the prover discloses the terminal partials; the verifier checks the modulus admission and the
   terminal target $\sum_j c_j (T_j \bmod q) = u$;
3. the verifier draws the column point $\kappa$, the prover asserts the roots of the nonterminal
   levels, and the verifier draws the slot point $\sigma$ and forms the root claim;
4. $J$ arity-four layers reduce the root claim to a claim on the leaves, each with a child-product
   check and a selector;
5. the prover sends the leaf values, and the verifier checks the padded leaf claim;
6. the verifier draws one coefficient per bit equation (left, right, parity) and forms the
   combined claim on the level tables;
7. for multiple pieces the prover sends the splits. Their sum must equal the combined value
   plus the contribution of the dummy records;
8. the verifier separates the decoder pieces (`split_decoder`) and sorts the other pieces into
   native, advice and auxiliary claims (`normalize_endpoints`).

The output is the pending claims that the rest of the PIOP consumes. Composed after `bitzFrontOn`,
the exponent argument gives the whole front, `fullBitzFront`.

## Main definitions

* `drawPoint`, `sendFieldValues`, `sendPayload`: the moves omitted on empty inputs.
* `exponentLayer`: the Sum-check rounds, child-product check and selector.
* `exponentArgument`, `exponentFront`: the exponent argument after and before the optional send.
* `fullBitzFront`, `idealFullBitzFront`: the two fronts in the accumulating verifier.
* `exponentRelation`: the true bit queries at positive admitted moduli.

## Main results

`Statements.lean` states completeness, round-by-round soundness and knowledge soundness.

## Implementation notes

There is no executable Lean stage for the exponent argument, so no executable refinement is
stated. ArkLib's equality-factored loop uses the product on the shared bundle from `layerRounds`.
The child-product check and selector are specific to this forest.

-- NOTE: Rust also has a path with Keccak chains (`exponent::gkr::verify_chains`), which shares the
-- forest with the Keccak GKR; it is not modelled.
-- NOTE: Rust absorbs the partials, roots, children, leaf values, equation identities and splits
-- into the transcript; these absorptions are part of the Fiat–Shamir transform only.
-/

namespace BinaryJoltQed.Piop.Integer

open scoped BigOperators Interactive.Choreo.ProtocolNotation
open Interactive Interaction OracleComp BF128Ghash

namespace ExponentSchedule

variable {inputLogBits : ℕ} (schedule : ExponentSchedule inputLogBits)

/-- **Every prime of a source is admitted**: the fixed prime is, or the sampling interval lies
below $2^{128 - \max_k r_k}$. -/
def AdmitsSource : PrimeSource → Prop
  | .fixed prime .. => schedule.AdmitsModulus prime
  | .sampled interval _ => interval.high ≤ 2 ^ (128 - schedule.maxRowLog)

/-- Every prime of the interval is admitted. -/
def AdmitsInterval (interval : SamplingInterval) : Prop :=
  interval.high ≤ 2 ^ (128 - schedule.maxRowLog)

end ExponentSchedule

/-- The verifier constructs the empty point locally and draws every nonempty point in one move.
`crates/binary-jolt-verifier/src/bitz/exponent/mod.rs::draw_point` -/
def drawPoint (Statement : Type) (bundle : OracleBundle) : (dimension : ℕ) →
    Choreo.OracleScript Statement bundle (Fin dimension → ConcreteBF128Ghash) bundle
      (pointProtocolSpec dimension)
  | 0 =>
    protocol
      input _, oracles tables
      output Fin.elim0, oracles tables
  | dimension + 1 =>
    protocol
      input _, oracles tables
      verifier sends challenge point : Fin (dimension + 1) → ConcreteBF128Ghash
      output point, oracles tables

/-- The prover sends the specified roots or splits in one vector. A length of zero omits
the message and returns the empty vector to the verifier. -/
def sendFieldValues (Statement : Type) (bundle : OracleBundle) : (count : ℕ) →
    (bundle.Data → Fin count → ConcreteBF128Ghash) →
    Choreo.OracleScript Statement bundle (Fin count → ConcreteBF128Ghash) bundle
      (fieldValuesProtocolSpec count)
  | 0, _ =>
    protocol
      input _, oracles tables
      output Fin.elim0, oracles tables
  | count + 1, honest =>
    protocol
      input _, oracles tables
      prover sends values : Fin (count + 1) → ConcreteBF128Ghash := honest tables
      output values, oracles tables

variable (sources : LeafSources) (schedule : ExponentSchedule sources.system.logBits)

/-- The prover commits the partial bits after the query. With one level the original
bundle passes through unchanged.
`crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::commit_session` -/
noncomputable def sendPayload : (present : Bool) →
    Choreo.OracleScript (BitQuery sources.system) sources.bundle (BitQuery sources.system)
      (frontBundle sources schedule present) (payloadProtocolSpec schedule present)
  | false => emptyFront _ _
  | true =>
    protocol
      input query, oracles data
      prover sends oracle payload : schedule.AuxiliaryPayload using schedule.auxiliaryInterface :=
        schedule.honestPayload query.point (sources.bitsOf data)
      output query, oracles (data, payload)

/-- **One arity-four layer.** After the equality-factored rounds the prover sends the four
child values. The verifier checks their product, draws the two selector coordinates and
interpolates the next claim. A layer without parent variables starts with the product check.
`crates/binary-jolt-verifier/src/bitz/exponent/gkr.rs::verify_layer` -/
noncomputable def exponentLayer {prime : ℕ} (point : Fin sources.system.logBits → ZMod prime)
    (layer : ℕ) :
    Choreo.OracleScript (LayerState schedule layer) (exponentOracles sources schedule)
      (LayerState schedule (layer + 1)) (exponentOracles sources schedule)
      (layerProtocolSpec schedule layer) :=
  protocol
    input state
    run finalRound, oracles tables ← layerRounds schedule (exponentOracles sources schedule)
      (frontTables sources schedule) point layer
    prover sends children : Fin 4 → ConcreteBF128Ghash := fun child =>
      multilinearAt finalRound.point
        (schedule.childTable point (frontTables sources schedule tables) layer child)
    verifier checks "layer product" : finalRound.claim = ∏ child, children child
    verifier sends challenge selector : Fin 2 → ConcreteBF128Ghash
    output ⟨schedule.childPoint layer finalRound.point selector,
        ∑ child : Fin 4, cubeWeight selector child * children child⟩, oracles tables

/-- The combined weight of each table and the adjusted split target. The verifier adds
the public constant in characteristic two.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::CompiledLeaves::bind` -/
def splitTarget (weight : ℕ → ℕ → ConcreteBF128Ghash) (combined : ConcreteBF128Ghash) :
    ConcreteBF128Ghash :=
  combined + sources.constant (fun index => weight 0 index)

/-- Bind the split values to the public target and return the claims in source order.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::CompiledLeaves::bind` -/
def bindSplits (weight : ℕ → ℕ → ConcreteBF128Ghash) (target : ConcreteBF128Ghash) :
    Choreo.OracleScript (LayerState schedule schedule.layerCount) (exponentOracles sources schedule)
      (ExponentClaims sources schedule) (exponentOracles sources schedule)
      (splitValuesProtocolSpec schedule sources) :=
  protocol
    input _
    run sent, oracles tables ← sendFieldValues _ (exponentOracles sources schedule)
      (splitArity schedule sources) fun data index =>
        pointAt (honestSplits sources schedule weight
          (configuredData sources schedule schedule.hasAuxiliary data)
          (auxiliaryData sources schedule schedule.hasAuxiliary data)) index
    verifier checks "split sum" : ∑ index, boundValues sources schedule target sent index = target
    output exponentClaims sources schedule weight (boundValues sources schedule target sent),
      oracles tables

/-- The terminal check on the disclosed partials. Positivity ensures that residues have
canonical nonnegative representatives even on arbitrary intermediate statements.
`crates/binary-jolt-verifier/src/bitz/exponent/mod.rs::PublicInput::check_target` -/
noncomputable def terminalCheck :
    Choreo.OracleScript (BitQuery sources.system) (exponentOracles sources schedule)
      (Fin (2 ^ schedule.columnLog schedule.terminal) → Word) (exponentOracles sources schedule)
      (terminalPartialsProtocolSpec schedule) :=
  protocol
    input query, oracles tables
    prover sends partials : Fin (2 ^ schedule.columnLog schedule.terminal) → Word :=
      schedule.honestTerminalPartials query.point (frontTables sources schedule tables)
    verifier checks "modulus admitted" : 0 < query.prime ∧ schedule.AdmitsModulus query.prime
    verifier checks "terminal target" : schedule.terminalTarget query.point partials = query.value
    output partials, oracles tables

/-- The forest reduction starts from the checked terminal partials. The leaf check
precedes the independent draw for the bit equations.
`crates/binary-jolt-verifier/src/bitz/exponent/mod.rs::open_leaves` -/
noncomputable def exponentArgument :
    Choreo.OracleScript (BitQuery sources.system) (exponentOracles sources schedule)
      (ExponentClaims sources schedule) (exponentOracles sources schedule)
      (exponentArgumentProtocolSpec schedule sources) :=
  protocol
    input query
    run partials ← terminalCheck sources schedule
    run columnPoint ← drawPoint _ (exponentOracles sources schedule) schedule.maxColumnLog
    run roots ← sendFieldValues _ (exponentOracles sources schedule) schedule.nonterminalCount
      fun data level => schedule.honestRoot query.point (frontTables sources schedule data)
        columnPoint level
    run slotPoint ← drawPoint _ (exponentOracles sources schedule) schedule.slotLog
    repeat layer < schedule.layerCount from
        (⟨schedule.rootPoint columnPoint slotPoint,
          schedule.rootClaim columnPoint slotPoint roots partials⟩ : LayerState schedule 0),
        statement (LayerState schedule layer), oracles (exponentOracles sources schedule),
        protocol (layerProtocolSpec schedule layer)
      run exponentLayer sources schedule query.point layer
    input leafState, oracles leafTables
    prover sends leaves : Fin schedule.slotCount → ConcreteBF128Ghash := fun slot =>
      schedule.honestLeafValue query.point (frontTables sources schedule leafTables)
        leafState.point slot
    verifier checks "leaf claim" : schedule.leafClaim leafState.point leaves = leafState.claim
    verifier sends challenge coefficients : Fin schedule.equationCount → ConcreteBF128Ghash
    run bindSplits sources schedule (schedule.tableWeight query.point leafState.point coefficients)
      (splitTarget sources (schedule.tableWeight query.point leafState.point coefficients)
        (schedule.combinedValue leafState.point coefficients leaves partials))

/-- The argument from the bit query to the pending claims, including the optional oracle.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic` -/
noncomputable def exponentFront :
    Choreo.OracleScript (BitQuery sources.system) sources.bundle (ExponentClaims sources schedule)
      (exponentOracles sources schedule) (exponentFrontProtocolSpec schedule sources) :=
  protocol
    input query
    run sendPayload sources schedule schedule.hasAuxiliary
    run exponentArgument sources schedule

/-- Perfect completeness requires a true query at a positive admitted modulus. -/
noncomputable def exponentRelation :
    Set ((BitQuery sources.system × sources.bundle.Data) × Unit) :=
  {input | 0 < input.1.1.prime ∧ schedule.AdmitsModulus input.1.1.prime ∧
    (input.1.1, sources.bitsOf input.1.2) ∈ bitQueryLanguage sources.system}

variable (context : FullFrontContext sources)

/-- Run the supplied modular front on the configured records. Keep its public points and
extend the preceding statement with the claims produced by the exponent argument. -/
noncomputable def accumulateFront (primeSpec : OracleProtocolSpec)
    (front : Choreo.OracleScript Unit sources.bundle (BitQuery sources.system) sources.bundle
      (PFunctor.FreeM.append primeSpec fun _ => modularFrontProtocolSpec sources.system)) :
    Choreo.OracleScript context.Stage sources.bundle (FullFrontOutput sources schedule context)
      (exponentOracles sources schedule)
      (PFunctor.FreeM.append
        (PFunctor.FreeM.append primeSpec fun _ => modularFrontProtocolSpec sources.system)
        fun _ => exponentFrontProtocolSpec schedule sources) :=
  protocol
    input stage
    run points ← fun previous =>
      withVerifierView (front (FullFrontContext.project sources context previous))
        (frontPoints sources.system primeSpec)
    run fun _ => (exponentFront sources schedule points.query).mapStmt
      (FullFrontContext.update sources schedule context stage points)

/-- The whole front with Rust's prime source, in the preceding public context.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic` -/
noncomputable def fullBitzFront (source : PrimeSource) :
    Choreo.OracleScript context.Stage sources.bundle (FullFrontOutput sources schedule context)
      (exponentOracles sources schedule)
      (fullBitzFrontProtocolSpec source sources.system schedule sources) :=
  accumulateFront sources schedule context (primeProtocolSpec source)
    (bitzFrontOn sources.system sources.bundle sources.bitsOf source)

/-- The whole front with a uniform prime from the interval and the same output update. -/
noncomputable def idealFullBitzFront (interval : SamplingInterval) :
    Choreo.OracleScript context.Stage sources.bundle (FullFrontOutput sources schedule context)
      (exponentOracles sources schedule)
      (idealFullBitzFrontProtocolSpec interval sources.system schedule sources) :=
  accumulateFront sources schedule context (idealPrimeProtocolSpec interval)
    (idealBitzFrontOn sources.system sources.bundle sources.bitsOf interval)

end BinaryJoltQed.Piop.Integer
