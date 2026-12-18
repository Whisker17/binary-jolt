import BinaryJoltQed.Piop.Integer.Exponent.Defs.Claims

/-!
# The integer front in the accumulating verifier

The front keeps the earlier public data, the prime, the final points of both Sum-checks modulo
the prime and the pending leaf claims. The record point comes from the public challenges of
the existing modular protocol. Reading them requires no additional message or oracle query.

## Main definitions

* `withVerifierView`, `recordDraws`, `frontPoints`: the two points of the modular front.
* `FullFrontContext`, `FullFrontOutput`: the preceding obligations and the updated statement.
* `exponentOracles`, `configuredData`, `auxiliaryData`: the oracles after the optional send.

## Main results

`Statements.lean` states preservation and security of both fronts in this context.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Interaction PFunctor FreeM

/-- The public moves of a protocol. In oracle mode the verifier sees only a marker
for each oracle message. -/
abbrev PublicMoves : (mode : Choreo.Mode) → mode.Tree → Type
  | .plain => Transcript
  | .oracle => ViewTranscript

/-- Map the final statement using only moves visible to the verifier. As in ArkLib's
`Choreo.mapStmt`, every step is unchanged up to the final result. -/
def withVerifierView {Statement Result : Type} :
    {mode : Choreo.Mode} → {scope : Choreo.OracleScope} → {output : OracleBundle} →
    {before after : Type} → {spec : mode.Tree} → Choreo mode scope output before after Statement spec →
    (PublicMoves mode spec → Statement → Result) →
    Choreo mode scope output before after Result spec
  | .plain, _, _, _, _, _, .finish oracles decision, update =>
    .finish oracles (update ⟨⟩ <$> decision)
  | .oracle, _, _, _, _, _, .finish oracles decision, update =>
    .finish oracles (update ⟨⟩ <$> decision)
  | .plain, _, _, _, _, _, .send Message send next, update =>
    .send Message send fun value =>
      withVerifierView (next value) fun rest => update ⟨value, rest⟩
  | .oracle, _, _, _, _, _, .send Message send next, update =>
    .send Message send fun value =>
      withVerifierView (next value) fun rest => update ⟨value, rest⟩
  | .oracle, _, _, _, _, _, .sendOracle Table interface send next, update =>
    .sendOracle Table interface send fun handle =>
      withVerifierView (next handle) fun rest => update ⟨(), rest⟩
  | .plain, _, _, _, _, _, .challenge Challenge next, update =>
    .challenge Challenge fun draw =>
      withVerifierView (next draw) fun rest => update ⟨draw, rest⟩
  | .oracle, _, _, _, _, _, .challenge Challenge next, update =>
    .challenge Challenge fun draw =>
      withVerifierView (next draw) fun rest => update ⟨draw, rest⟩
  | _, _, _, _, _, _, .proverUpdate step next, update =>
    .proverUpdate step (withVerifierView next update)
  | _, _, _, _, _, _, .verifierRun step next, update =>
    .verifierRun step fun value => withVerifierView (next value) update

/-- The public draw after the two coefficient words of each record round, in binding order,
and the remaining transcript. The tail separates the record draws from the bit rounds.
`crates/binary-jolt-verifier/src/bitz/piop/rounds.rs::reduce_stream` -/
def recordDraws : (count : ℕ) → (tail : OracleProtocolSpec) →
    ViewTranscript (Choreo.repeatProtocolSpec (fun _ => outerRoundProtocolSpec) count tail) →
    (Fin count → WideDraw) × ViewTranscript tail
  | 0, _, view => (Fin.elim0, view)
  | count + 1, tail, view =>
    let previous := recordDraws count (FreeM.append outerRoundProtocolSpec fun _ => tail) view
    (Fin.snoc previous.1 previous.2.2.2.1, previous.2.2.2.2)

/-- The prime, bit query and final record point $\rho$ of the two modular Sum-checks. -/
structure FrontPoints (system : IntegerSystem) where
  /-- The modulus, bit point and claimed value. -/
  query : BitQuery system
  /-- The record challenges reduced modulo that same modulus. -/
  recordPoint : Fin system.logRecords → ZMod query.prime

/-- Recover the record point after the prime choice and the optional joint draw. The prime
protocol determines the length of the prefix for each sampler. -/
def frontPoints (system : IntegerSystem) (primeSpec : OracleProtocolSpec)
    (view : ViewTranscript (FreeM.append primeSpec fun _ => modularFrontProtocolSpec system))
    (query : BitQuery system) : FrontPoints system :=
  let modular := (Generic.Transcript.split primeSpec
    (fun _ => modularFrontProtocolSpec system) view).2
  let rounds := (Generic.Transcript.split (jointDrawProtocolSpec system)
    (fun _ => Choreo.repeatProtocolSpec (fun _ => outerRoundProtocolSpec) system.logRecords
      (queryProtocolSpec system)) modular).2
  let draws := (recordDraws system.logRecords (queryProtocolSpec system) rounds).1
  ⟨query, fun round => decodeWide query.prime (draws round)⟩

variable (sources : LeafSources) (schedule : ExponentSchedule sources.system.logBits)

/-- The original bundle alone for one level, and the original bundle paired with the
committed payload when there are nonterminal levels. -/
def frontBundle : Bool → OracleBundle
  | false => sources.bundle
  | true => sources.bundle.sum (OracleBundle.of schedule.AuxiliaryPayload schedule.auxiliaryInterface)

/-- The oracles passed to the next stage. -/
abbrev exponentOracles : OracleBundle := frontBundle sources schedule schedule.hasAuxiliary

/-- The configured witness read back from the oracles after the commitment step. -/
def configuredData : (present : Bool) → (frontBundle sources schedule present).Data →
    sources.bundle.Data
  | false, data => data
  | true, data => data.1

/-- The payload read back from the oracles. With one level there are no auxiliary indices
to read, and the zero function supplies the unused argument of `levelBits`. -/
def auxiliaryData : (present : Bool) → (frontBundle sources schedule present).Data →
    schedule.AuxiliaryPayload
  | false, _ => fun _ => false
  | true, data => data.2

/-- The level tables of the same configured data and optional auxiliary commitment. -/
noncomputable def frontTables (data : (exponentOracles sources schedule).Data) : ℕ → ℕ → Bool :=
  schedule.levelBits (sources.bitsOf (configuredData sources schedule schedule.hasAuxiliary data))
    (auxiliaryData sources schedule schedule.hasAuxiliary data)

/-- The stage data and all preceding obligations that the integer front leaves untested. -/
structure FullFrontContext where
  /-- The public statement before the front. -/
  Stage : Type
  /-- The earlier claims on that statement and the configured oracles. -/
  carried : Set (Stage × sources.bundle.Data)

variable (context : FullFrontContext sources)

/-- The local front has no public input beyond the fixed plan. The update retains the
projected-away context for later stages. -/
def FullFrontContext.project (_stage : context.Stage) : Unit := ()

/-- The updated public statement. The original data remain available to the next stage. -/
structure FullFrontOutput where
  /-- The preceding public data, including any untested obligations. -/
  previous : context.Stage
  /-- The prime and points of both modular Sum-checks. -/
  points : FrontPoints sources.system
  /-- The claims on the configured records and the optional auxiliary payload. -/
  claims : ExponentClaims sources schedule

/-- Add the modular points and pending claims to the earlier stage data. -/
def FullFrontContext.update (stage : context.Stage) (points : FrontPoints sources.system)
    (claims : ExponentClaims sources schedule) : FullFrontOutput sources schedule context :=
  ⟨stage, points, claims⟩

/-- The output language of the exponent argument evaluates all claims on their own oracles. -/
def exponentClaimsLanguage :
    Set (ExponentClaims sources schedule × (exponentOracles sources schedule).Data) :=
  {output | output.1.Holds (configuredData sources schedule schedule.hasAuxiliary output.2)
    (auxiliaryData sources schedule schedule.hasAuxiliary output.2)}

/-- The input language combines the carried obligations with the integer equations on
the configured records. -/
def FullFrontContext.inputLanguage : Set (context.Stage × sources.bundle.Data) :=
  {input | input ∈ context.carried ∧ IntegerEquationsHold sources.system (sources.bitsOf input.2)}

/-- The output language keeps the earlier obligations and replaces the equations by the
pending claims. The bit query remains public after its reduction. -/
def FullFrontContext.outputLanguage :
    Set (FullFrontOutput sources schedule context × (exponentOracles sources schedule).Data) :=
  {output | (output.1.previous, configuredData sources schedule schedule.hasAuxiliary output.2)
      ∈ context.carried ∧ (output.1.claims, output.2) ∈ exponentClaimsLanguage sources schedule}

end BinaryJoltQed.Piop.Integer
