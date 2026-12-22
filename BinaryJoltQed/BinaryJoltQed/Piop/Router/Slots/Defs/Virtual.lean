import BinaryJoltQed.Piop.Integer.Bridge.Defs.Tables
import BinaryJoltQed.Piop.Router.Slots.Defs.Gathers
import BinaryJoltQed.Piop.VirtualOperands.Pending
import BinaryJoltQed.Piop.VirtualOperands.Registration

/-!
# The epoch-1 slot prefix

In epoch 1 the providers of virtual operands register their gathers in two groups. Xbigint and
Keccak register before the Spartan outer batch, and M, the binary products and the crossing
families register after it. That schedule fixes the order of the challenges. The list of gathers
that `router.slots` receives is in a different order: M, binary products, Xbigint, Keccak, then
the trace gather and the RAM gather of each occupied crossing family. After the lane coefficients
the verifier draws the native coefficient $a_0$ and, when some gather exists, **one common
coefficient** $\alpha$ for all gathers. The six word-bit rounds reduce
$$\sum_b \Big[a_0 \sum_u F_{\mathrm{slots}}(b, u) + \alpha \sum_j G_j(b)\Big],$$
where $G_j$ is the bit polynomial of gather $j$. The whole gather is therefore one hosted member,
the joint gather, and $(a_0, \alpha)$ are the two independent coefficients of the hosted prefix.
Its input claim is the sum of the registered shares, which the verifier computes from the gathers.

A gather has one registered share and one coefficient, but its bit polynomial may be a sum of
several products, each with its own route. A trace gather's products are record weights pushed
to the trace cycles, each paired with the gather's source on the trace domain and routed to the
trace. Most trace gathers have one such product; Xbigint's Advice and Imm gathers have one per
class, each class contributing its own pushed weight against the same source. A RAM gather has
one weight per provider and pointer offset, and its products stay on the records.
Each weight pairs, record by record, with the virtual word that the record's address and cycle
select before the cycle, routed to the memory target. A weight of the post-state gather also
pairs with its provider's increment at the record, routed to that provider's increment target,
since the new word is the old word plus the increment. Pushing a RAM weight to the cycles would
merge records that share a cycle before the key links show that they read the same word.

The cycle exponent of the batch is the trace exponent of its domain, which Rust checks against
the outer cycle point before the batch and uses for the cycle gather.

At the word-bit point $r_{\mathrm{bit}}$ the prover sends $c_{\mathrm{native}}$, the memory target
$c_{\mathrm{mem}}$ when a virtual reader exists and one increment target per post-state provider.
The remaining eleven rounds continue on $c_{\mathrm{native}}$ alone. The gather residual is the
sixth claim minus $c_{\mathrm{native}}$, honestly $\alpha \sum_j G_j(r_{\mathrm{bit}})$. Honest port
targets are $\alpha$ times the routed sums, and the cycle join receives the gather residual plus
the port fields, which in characteristic two is $\alpha$ times the trace part.

With no gather the batch runs without a prefix (`nativeProtocol`), after checking that the exit
has no memory target: Rust rejects a port exit without gathers before any draw.

Each verifier check is labelled with the Rust error it models. The checked script records a
failed check where Rust returns an error, in the same order: `ProofShape` for a port exit without
gathers, before the lane coefficients; `StageClaimSumcheckFailed` for the prefix shape, after the
coefficients and before the first round; `StageClaimSumcheckFailed` for the continued claim on the
prefixed path. On the plain path the continued claim is the check `router slots` of
`nativeProtocol`, Rust's `StageClaimOutputMismatch { stage: 3 }`.

## Main definitions

* `bitPolynomial`, `Indexing`, `Product`, `RoutedGather`, `OffsetWeight`, `RamSources`: the
  gathers.
* `jointSummand`, `jointMember`, `jointValue`, `mixClaim`, `mixWeights`: the joint gather and the
  slot mix.
* `prefixProtocol`, `prefixProtocolSpec`, `prefixRoundError`: the hosted prefix with the port exit.
* `VirtualOutput`, `batchProtocol`, `batchRoundError`: the batch with gathers.
* `inputLanguage`, `outputLanguage`, `honestOutputLanguage`: its languages.
* `nilProtocol`, `configuredProtocol`, `configuredRoundError`, `configuredInputLanguage`,
  `configuredOutputLanguage`, `configuredHonestOutputLanguage`: the batch for any gather list.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Router.Slots.Virtual

open scoped Interactive.Choreo.ProtocolNotation ENNReal
open Interactive Interaction PFunctor FreeM Sumcheck CoreDefinitions
open Integer.Bridge (wordBits tableExtension boundedPolynomial degreeOf_boundedPolynomial_le)
open Hosted (symbolicSummand boundedInput pointOfChallenges scheduledSumcheck degreeLeftOf
  scheduledRbrError)
open VirtualOperands (Route ExitShape PortExit PendingClaim RecordTable Gather Weight pair
  routedSum honestExit)
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

variable {bundle : OracleBundle}

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

/-! ## The gathers -/

/-- **The bit polynomial** of a record weight `W` pushed to the trace and a source table `S`:
$\sum_{c < 2^{\log T}} \tilde W(X, c)\, \tilde S(X, c)$ in the six word-bit variables $X$, each
extension multilinear in $X$. Its sum over the word-bit cube is `pair logT W S`.
`crates/binary-jolt-verifier/src/bitz/bridge/slots.rs::GATHER_DEGREES` -/
def bitPolynomial (logT : ℕ) (W S : Weight F128) : MvPolynomial (Fin wordBits) F128 :=
  ∑ cycle : Fin (2 ^ logT),
    tableExtension (fun bit : Fin (2 ^ wordBits) => W cycle bit) *
      tableExtension (fun bit : Fin (2 ^ wordBits) => S cycle bit)

/-- Where a product sums its record weight: over the trace cycles after the push, or over the
records themselves.
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::PortWeights::evaluate_pushed` -/
inductive Indexing
  /-- The weight is pushed to the cycles and read against a table on the trace domain. -/
  | cycles
  /-- The weight stays on its live records and is read against a table on the records. -/
  | records
  deriving DecidableEq, Repr

/-- A record weight restricted to the live records of its table. -/
def liveWeight (T : RecordTable) (w : Weight F128) : Weight F128 :=
  fun record bit => if record < T.live then w record bit else 0

/-- **One product of a gather**: a record weight on its record table, the table that the weight
reads, the route of its value after the prefix, and whether the weight is summed over the cycles
or over the records.
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::OffsetWeight` -/
structure Product (bundle : OracleBundle) where
  /-- Where the product's value at $r_{\mathrm{bit}}$ goes. -/
  route : Route
  /-- The record table of the weight. -/
  table : RecordTable
  /-- The record weight. -/
  weight : Weight F128
  /-- The table that the weight reads: on the trace domain for `cycles`, on the records for
  `records`. -/
  source : bundle.Data → Weight F128
  /-- Whether the weight is pushed to the cycles or stays on the records. -/
  indexing : Indexing

/-- The weight that a product pairs with its source: the pushed weight on the cycles, or the live
record weight. -/
def Product.indexedWeight (p : Product bundle) : Weight F128 :=
  match p.indexing with
  | .cycles => p.table.push p.weight
  | .records => liveWeight p.table p.weight

/-- The exponent of the domain that a product sums over: $\log T$ on the cycles, the record
dimension on the records. -/
def Product.logLength (logT : ℕ) (p : Product bundle) : ℕ :=
  match p.indexing with
  | .cycles => logT
  | .records => p.table.logRecords

/-- The bit polynomial of a product. -/
def Product.polynomial (logT : ℕ) (p : Product bundle) (data : bundle.Data) :
    MvPolynomial (Fin wordBits) F128 :=
  bitPolynomial (p.logLength logT) p.indexedWeight (p.source data)

/-- The pairing of a product's weight with its source. -/
def Product.pairing (logT : ℕ) (p : Product bundle) (data : bundle.Data) : F128 :=
  pair (p.logLength logT) p.indexedWeight (p.source data)

/-- **A gather of the slot prefix**: one registered share, which takes one copy of $\alpha$, and
the routed products whose sum is the gather's bit polynomial.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceGather`,
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::OffsetGather` -/
structure RoutedGather (bundle : OracleBundle) where
  /-- The registered share. -/
  value : F128
  /-- The routed products. -/
  products : List (Product bundle)

/-- The trace gather of a registration on table `T`: one product that pushes its weight to the
cycles and reads its native source. -/
def RoutedGather.ofTrace (T : RecordTable)
    (S : bundle.Data → VirtualOperands.SourceId → Weight F128) (g : Gather F128) :
    RoutedGather bundle :=
  ⟨g.value, [⟨.trace, T, g.weight, fun data => S data g.source, .cycles⟩]⟩

/-- The two RAM gathers: the pre-state gather reads the old words, and the post-state gather
reads the new words, the old words plus the increments.
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::register_port_gathers_with` -/
inductive RamSide
  /-- The gather of `SourceId::RamPre`. -/
  | pre
  /-- The gather of `SourceId::RamPost`. -/
  | post
  deriving DecidableEq, Repr

/-- **One weight of a RAM gather**, for one provider and pointer offset. A crossing family keeps
one weight per lane. For a post-state weight, `provider` is the provider's position among the
increment targets.
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::OffsetWeight`,
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
structure OffsetWeight where
  /-- The provider. -/
  provider : ℕ
  /-- The pointer offset of the word. -/
  offset : ℕ
  /-- The record table of the provider. -/
  table : RecordTable
  /-- The combined record weight of all endpoints at this offset. -/
  weight : Weight F128

/-- The record tables that RAM weights read, by provider and offset. At each record they hold the
word that the record's selector and address pick: the virtual word before the record's cycle and
the provider's increment.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_access` -/
structure RamSources (bundle : OracleBundle) where
  /-- The old word of each record, by provider and offset. -/
  old : bundle.Data → ℕ → ℕ → Weight F128
  /-- The increment of each record, by provider and offset. -/
  increment : bundle.Data → ℕ → ℕ → Weight F128

/-- **The products of one RAM weight**, both on the records. Both gathers read the old word,
routed to the memory target. The post-state gather also reads the increment, routed to the
provider's increment target, so one weight contributes to both targets.
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::PortView::includes` -/
def OffsetWeight.products (side : RamSide) (sources : RamSources bundle) (w : OffsetWeight) :
    List (Product bundle) :=
  ⟨.memory, w.table, w.weight, fun data => sources.old data w.provider w.offset, .records⟩ ::
    match side with
    | .pre => []
    | .post =>
      [⟨.increment w.provider, w.table, w.weight,
        fun data => sources.increment data w.provider w.offset, .records⟩]

/-- A RAM gather with its registered share and its weights, one per provider and offset.
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::OffsetGather` -/
def RoutedGather.ofRam (side : RamSide) (sources : RamSources bundle) (value : F128)
    (weights : List OffsetWeight) : RoutedGather bundle :=
  ⟨value, weights.flatMap (·.products side sources)⟩

/-- The bit polynomial of a gather: the sum of its products' bit polynomials. -/
def RoutedGather.polynomial (logT : ℕ) (g : RoutedGather bundle) (data : bundle.Data) :
    MvPolynomial (Fin wordBits) F128 :=
  (g.products.map fun p => p.polynomial logT data).sum

/-- The residual of a gather: the sum of its products' pairings, minus its share. -/
def RoutedGather.residual (logT : ℕ) (g : RoutedGather bundle) (data : bundle.Data) : F128 :=
  (g.products.map fun p => p.pairing logT data).sum - g.value

/-- Every product of the gather has a field in the exit shape. -/
def RoutedGather.Fits (exit : ExitShape) (g : RoutedGather bundle) : Prop :=
  ∀ p ∈ g.products, p.route.Fits exit

/-- The summand of the joint gather: the sum of the gathers' bit polynomials.
`crates/binary-jolt-verifier/src/bitz/bridge/slots.rs::draw_mix` -/
def jointSummand (logT : ℕ) (gathers : List (RoutedGather bundle)) (data : bundle.Data) :
    MvPolynomial (Fin wordBits) F128 :=
  (gathers.map fun g => g.polynomial logT data).sum

/-- The joint summand cut to degree two per variable, which it never exceeds. -/
def jointPolynomial (logT : ℕ) (gathers : List (RoutedGather bundle)) (data : bundle.Data) :
    MvPolynomial (Fin wordBits) F128 :=
  boundedPolynomial 2 (jointSummand logT gathers data)

/-- The joint gather runs the six word-bit rounds at degree two and defers its claim.
`crates/binary-jolt-verifier/src/bitz/bridge/slots.rs::GATHER_DEGREES` -/
def jointShape : Hosted.MemberShape where
  windowLength := wordBits
  degrees := fun _ => 2
  degrees_pos := fun _ => by decide
  outputCount := 0
  defers := true

/-- **The joint gather** as a hosted member: the joint polynomial, no output claim, and a
deferred terminal.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def jointMember (logT : ℕ) (gathers : List (RoutedGather bundle)) :
    Hosted.HostedMember bundle jointShape where
  summand := jointPolynomial logT gathers
  degreeOf_summand_le := fun data round =>
    degreeOf_boundedPolynomial_le 2 (jointSummand logT gathers data) round
  outputs := fun _ _ => Fin.elim0
  expectedFinalClaim := fun _ => 0

/-- The members of the prefix: the joint gather alone. -/
def jointMembers (logT : ℕ) (gathers : List (RoutedGather bundle)) :
    Hosted.HostedMembers bundle [jointShape] :=
  fun member => match member with
    | ⟨0, _⟩ => jointMember logT gathers
    | ⟨_ + 1, h⟩ => absurd h (by simp)

/-- The index of the joint gather among the prefix members. -/
def jointIndex : Fin [jointShape].length :=
  ⟨0, by simp⟩

/-! ## The mix -/

/-- The registered target of the joint gather: the sum of the gathers' shares.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceGather` -/
def jointValue (gathers : List (RoutedGather bundle)) : F128 :=
  (gathers.map (·.value)).sum

/-- The claim that the slot rounds start from: the native coefficient times the native input
plus $\alpha$ times each gather's share.
`crates/binary-jolt-verifier/src/bitz/bridge/slots.rs::draw_mix` -/
def mixClaim (coefficient alpha input : F128) (values : List F128) : F128 :=
  coefficient * input + (values.map fun value => alpha * value).sum

/-- The prefix weights of the native claim and the joint gather. -/
abbrev Weights : Type :=
  Fin (slotsShape.claimCount + [jointShape].length) → F128

/-- The weights $(a_0, \alpha)$ of the native claim and the joint gather.
`crates/binary-jolt-verifier/src/bitz/bridge/slots.rs::draw_mix` -/
def mixWeights (coefficient alpha : F128) : Weights :=
  Fin.addCases (fun _ => coefficient) (fun _ => alpha)

/-- The common gather coefficient $\alpha$ among the prefix weights. -/
def gatherAlpha (weights : Weights) : F128 :=
  Hosted.memberWeight (shape := slotsShape) weights jointIndex

/-! ## The port exit -/

/-- The value of each product at the word-bit point, scaled by $\alpha$, with its route, in
gather order. -/
def gatherParts (logT : ℕ) (gathers : List (RoutedGather bundle)) (alpha : F128)
    (head : Fin wordBits → F128) (data : bundle.Data) : List (Route × F128) :=
  gathers.flatMap fun g =>
    g.products.map fun p => (p.route, alpha * MvPolynomial.eval head (p.polynomial logT data))

/-- The honest port fields at the word-bit point: $\alpha$ times the routed sums, memory target
first, in absorb order. -/
def honestPortFields (logT : ℕ) (gathers : List (RoutedGather bundle)) (exit : ExitShape)
    (alpha : F128) (head : Fin wordBits → F128) (data : bundle.Data) :
    Fin exit.fieldCount → F128 :=
  fun field => (honestExit exit (gatherParts logT gathers alpha head data)).fields.getD field 0

/-! ## The prefix with the port exit -/

/-- The messages after the six word-bit rounds: $c_{\mathrm{native}}$, then the port fields.
`crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_prefix` -/
abbrev exitMessagesSpec (exit : ExitShape) : OracleProtocolSpec :=
  OracleProtocolSpec.message F128 fun _ =>
    OracleProtocolSpec.message (Fin exit.fieldCount → F128) fun _ => OracleProtocolSpec.done

/-- The last message: the five router folds. -/
abbrev valuesSpec : OracleProtocolSpec :=
  OracleProtocolSpec.message (Fin slotsShape.valueCount → F128) fun _ => OracleProtocolSpec.done

/-- **The messages and challenges of the epoch-1 prefix**, in order:
1. the verifier draws $(a_0, \alpha)$, one coefficient for the native claim and one for the joint
   gather;
2. six word-bit rounds of degree two that host the joint gather with the native summand;
3. the prover sends $c_{\mathrm{native}}$ and then the port fields of the exit shape;
4. eleven native rounds of degree two;
5. the prover sends the five router folds.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream`,
`crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_prefix` -/
abbrev prefixProtocolSpec (exit : ExitShape) : OracleProtocolSpec :=
  FreeM.append (Batching.combineClaimsProtocolSpec Weights) fun _ =>
    FreeM.append (Hosted.prefixHeadProtocolSpec slotsShape [jointShape] wordBits) fun _ =>
      OracleProtocolSpec.message F128 fun _ =>
        OracleProtocolSpec.message (Fin exit.fieldCount → F128) fun _ =>
          FreeM.append (Hosted.prefixTailProtocolSpec slotsShape wordBits) fun _ =>
            OracleProtocolSpec.message (Fin slotsShape.valueCount → F128) fun _ =>
              OracleProtocolSpec.done

/-- The output of the prefix: the slot point, the weights $(a_0, \alpha)$, the five folds,
$c_{\mathrm{native}}$, the port fields and the gather residual. -/
abbrev PrefixOutput (exit : ExitShape) : Type :=
  (Fin slotsShape.rounds → F128) × Weights × (Fin slotsShape.valueCount → F128) × F128 ×
    (Fin exit.fieldCount → F128) × F128

/-- **The epoch-1 prefix of `router.slots`** for the native part `native`, the gathers on a trace
of $2^{\log T}$ cycles and the exit shape `exit`. The input is the native claim and the joint
gather's registered target.
1. The verifier draws the weights $(a_0, \alpha)$ (`Batching.combineClaims`) and checks the prefix
   shape before the first round, as Rust validates `PrefixExit`.
2. Six rounds run over `Hosted.prefixHeadPolynomial` with the joint gather, ending at
   $r_{\mathrm{bit}}$ with the sixth claim.
3. The prover sends $c_{\mathrm{native}}$, the cube sum of `Hosted.prefixTailPolynomial` at
   $r_{\mathrm{bit}}$, and then the honest port fields.
4. Eleven native rounds run from $c_{\mathrm{native}}$ over the tail polynomial alone.
5. The prover sends the folds, and the verifier checks the continued claim.
The output carries the gather residual, the sixth claim minus $c_{\mathrm{native}}$.
`crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_prefix`,
`crates/binary-jolt-verifier/src/stages/hosted/prefix.rs::PrefixExit::new`,
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def prefixProtocol (native : Hosted.NativePart bundle slotsShape) (logT : ℕ)
    (gathers : List (RoutedGather bundle)) (exit : ExitShape) :
    Choreo.OracleScript Weights bundle (PrefixOutput exit) bundle (prefixProtocolSpec exit)
      Unit Unit :=
  protocol
    input claims
    run (target, weights, _) ← fun _ =>
      Batching.combineClaims (Stmt := fun _ => Unit) (B := bundle)
        (independentGenerator (Fin (slotsShape.claimCount + [jointShape].length)) F128) Unit
        (fun index => (claims index, ()))
    verifier checks "StageClaimSumcheckFailed: prefix-exit" :
      Hosted.PrefixShape slotsShape [jointShape] wordBits
    run (prefixClaim, (_, headChallenges)), oracles data ← fun _ =>
      scheduledSumcheck
        (symbolicSummand bundle
          (Finset.univ.sup (Hosted.prefixDegreeSchedule slotsShape [jointShape] wordBits))).recordChallenges
        (degreeLeftOf (Hosted.prefixDegreeSchedule slotsShape [jointShape] wordBits)) wordBits Unit
        (target, (fun data => boundedInput _ (Hosted.prefixHeadPolynomial native
          (jointMembers logT gathers) wordBits weights data), []))
    prover sends exitValue : F128 :=
      Hosted.cubeSum (Hosted.prefixTailPolynomial native [jointShape] wordBits weights
        (pointOfChallenges wordBits headChallenges) data)
    prover sends portFields : Fin exit.fieldCount → F128 :=
      honestPortFields logT gathers exit (gatherAlpha weights)
        (pointOfChallenges wordBits headChallenges) data
    run (finalClaim, (_, tailChallenges)), oracles data ← fun _ =>
      scheduledSumcheck (symbolicSummand bundle (Hosted.nativeMaxDegree slotsShape)).recordChallenges
        (degreeLeftOf (Hosted.prefixTailDegreeSchedule slotsShape wordBits))
        (slotsShape.rounds - wordBits) Unit
        (exitValue, (fun data => boundedInput _ (Hosted.prefixTailPolynomial native [jointShape]
          wordBits weights (pointOfChallenges wordBits headChallenges) data), []))
    prover sends nativeValues : Fin slotsShape.valueCount → F128 :=
      native.values data (Hosted.prefixPoint wordBits (pointOfChallenges wordBits headChallenges)
        (pointOfChallenges (slotsShape.rounds - wordBits) tailChallenges))
    verifier checks "StageClaimSumcheckFailed: native outputs" : finalClaim =
      ∑ claim : Fin slotsShape.claimCount, Hosted.nativeWeight weights claim *
        native.term (Hosted.prefixPoint wordBits (pointOfChallenges wordBits headChallenges)
          (pointOfChallenges (slotsShape.rounds - wordBits) tailChallenges)) nativeValues claim
    output (Hosted.prefixPoint wordBits (pointOfChallenges wordBits headChallenges)
        (pointOfChallenges (slotsShape.rounds - wordBits) tailChallenges), weights, nativeValues,
        exitValue, portFields, prefixClaim - exitValue), oracles data

/-- **The round-by-round error of the prefix**: $1/q$ for $(a_0, \alpha)$, $d_j/q$ for each of
the six word-bit rounds and each of the eleven native rounds, and nothing for the exit, port
and fold messages, with $q = |\mathbb{F}_{2^{128}}|$. -/
def prefixRoundError (exit : ExitShape) :
    ChallengeNode oracleRoles (prefixProtocolSpec exit) → ℝ≥0∞ :=
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (Batching.combineClaimsProtocolSpec Weights)
    (fun _ => FreeM.append (Hosted.prefixHeadProtocolSpec slotsShape [jointShape] wordBits)
      fun _ => FreeM.append (exitMessagesSpec exit) fun _ =>
        FreeM.append (Hosted.prefixTailProtocolSpec slotsShape wordBits) fun _ => valuesSpec)
    (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
    (Hosted.prefixHeadProtocolSpec slotsShape [jointShape] wordBits)
    (fun _ => FreeM.append (exitMessagesSpec exit) fun _ =>
      FreeM.append (Hosted.prefixTailProtocolSpec slotsShape wordBits) fun _ => valuesSpec)
    (scheduledRbrError (Finset.univ.sup (Hosted.prefixDegreeSchedule slotsShape [jointShape] wordBits))
      (degreeLeftOf (Hosted.prefixDegreeSchedule slotsShape [jointShape] wordBits)) wordBits)
    fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (exitMessagesSpec exit)
    (fun _ => FreeM.append (Hosted.prefixTailProtocolSpec slotsShape wordBits) fun _ => valuesSpec)
    (fun _ => 0) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (Hosted.prefixTailProtocolSpec slotsShape wordBits)
    (fun _ => valuesSpec)
    (scheduledRbrError (Hosted.nativeMaxDegree slotsShape)
      (degreeLeftOf (Hosted.prefixTailDegreeSchedule slotsShape wordBits))
      (slotsShape.rounds - wordBits))
    fun _ _ => 0

/-! ## The batch with gathers -/

/-- The output of the batch with gathers.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::Prefix` -/
structure VirtualOutput (domain : TraceDomain) (exit : ExitShape) where
  /-- The input from batch 1, unchanged. -/
  input : Input domain
  /-- The lane coefficients, the native coefficient $a_0$, the slot point and the folds. -/
  claims : SlotClaims
  /-- The native exit value $c_{\mathrm{native}}$. -/
  exitValue : F128
  /-- The common gather coefficient $\alpha$. -/
  alpha : F128
  /-- The number of gathers, each with one copy of $\alpha$. -/
  count : ℕ
  /-- The port fields, memory target first. -/
  port : Fin exit.fieldCount → F128
  /-- The gather residual, the sixth claim minus $c_{\mathrm{native}}$. -/
  residual : F128

/-- The word-bit point $r_{\mathrm{bit}}$, the first six slot coordinates. -/
def VirtualOutput.prefixPoint {domain : TraceDomain} {exit : ExitShape}
    (output : VirtualOutput domain exit) : Fin wordBits → F128 :=
  fun index => output.claims.slotPoint (bitSlot index)

/-- The port exit read from the port fields.
`crates/binary-jolt-verifier/src/bitz/bridge/ports/prefix.rs::PortExit` -/
def VirtualOutput.portExit {domain : TraceDomain} {exit : ExitShape}
    (output : VirtualOutput domain exit) : PortExit F128 :=
  PortExit.ofFields exit (List.ofFn output.port)

/-- The pending claim for the cycle batch, with $\alpha$ once per gather. Reading
$r_{\mathrm{bit}}$ from the slot point enforces Rust's equality check.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::PendingCycleClaim` -/
def VirtualOutput.pending {domain : TraceDomain} {exit : ExitShape}
    (output : VirtualOutput domain exit) : PendingClaim F128 :=
  ⟨output.prefixPoint, List.replicate output.count output.alpha, output.residual⟩

/-- The trace residual of the cycle join: the gather residual plus the port fields.
`crates/binary-jolt-verifier/src/bitz/bridge/ports/prefix.rs::PortExit::trace` -/
def VirtualOutput.trace {domain : TraceDomain} {exit : ExitShape}
    (output : VirtualOutput domain exit) : F128 :=
  output.pending.trace output.portExit

/-- The output without its gathers, an output of `protocol`. -/
def VirtualOutput.toOutput {domain : TraceDomain} {exit : ExitShape}
    (output : VirtualOutput domain exit) : Output domain :=
  ⟨output.input, output.claims⟩

/-- The input claims of the prefix: the native claim, then the registered target, which the
verifier computes from the gathers.
`crates/binary-jolt-verifier/src/bitz/bridge/slots.rs::draw_mix` -/
def prefixClaims {domain : TraceDomain} (input : Input domain) (laneCoefficients : Fin 2 → F128)
    (gathers : List (RoutedGather bundle)) : Weights :=
  Fin.addCases (fun _ => slotClaim input laneCoefficients) (fun _ => jointValue gathers)

/-- The output of the batch from its input, the lane coefficients, the gathers and the prefix
output.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def virtualOutput {domain : TraceDomain} {exit : ExitShape} (input : Input domain)
    (laneCoefficients : Fin 2 → F128) (gathers : List (RoutedGather bundle))
    (result : PrefixOutput exit) : VirtualOutput domain exit where
  input := input
  claims := ⟨laneCoefficients, result.2.1 (Fin.castAdd [jointShape].length (0 : Fin 1)),
    result.1, fun router => result.2.2.1 (routerIndex router)⟩
  exitValue := result.2.2.2.1
  alpha := gatherAlpha result.2.1
  count := gathers.length
  port := result.2.2.2.2.1
  residual := result.2.2.2.2.2

/-- The messages and challenges of the batch with gathers: the lane coefficients, then the
prefix. -/
abbrev batchProtocolSpec (exit : ExitShape) : OracleProtocolSpec :=
  OracleProtocolSpec.challenge (Fin 2 → F128) <|
    FreeM.append (prefixProtocolSpec exit) fun _ => OracleProtocolSpec.done

/-- `batchProtocolSpec` as two steps. -/
abbrev batchProtocolSpecParts (exit : ExitShape) : OracleProtocolSpec :=
  FreeM.append laneCoefficientProtocolSpec fun _ =>
    FreeM.append (prefixProtocolSpec exit) fun _ => OracleProtocolSpec.done

/-- Uniform sampling of every challenge of the prefix. -/
@[reducible] noncomputable instance prefixUniformChallenges (exit : ExitShape) :
    Choreo.HasUniformChallenges (prefixProtocolSpec exit) :=
  @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
    @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
      @Choreo.HasUniformChallenges.message _ _ fun _ =>
        @Choreo.HasUniformChallenges.message _ _ fun _ =>
          @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ => inferInstance

/-- Uniform sampling of every challenge of the batch with gathers. -/
@[reducible] noncomputable instance batchUniformChallenges (exit : ExitShape) :
    Choreo.HasUniformChallenges (batchProtocolSpec exit) :=
  show Choreo.HasUniformChallenges (batchProtocolSpecParts exit) from
  @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
    @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ => inferInstance

/-- **The epoch-1 router slots batch with gathers.** The verifier draws the lane coefficients,
then the prefix runs on the native part and the joint gather from the native claim and the
registered target that the verifier computes from the gathers. The gathers sum over the
$2^{\log T}$ cycles of the domain, whose exponent Rust checks against the outer cycle point.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream`,
`crates/binary-jolt-verifier/src/stages/router/slots/verify.rs::from_upstream_with_routes` -/
def batchProtocol (domain : TraceDomain) (routing : NativeRouting domain bundle)
    (gathers : List (RoutedGather bundle)) (exit : ExitShape) :
    Choreo.OracleScript (Input domain) bundle (VirtualOutput domain exit) bundle
      (batchProtocolSpec exit) Unit Unit :=
  protocol
    input σ
    verifier sends challenge c : Fin 2 → F128
    run result, oracles data ← fun _ =>
      prefixProtocol (slotsNative routing σ c) domain.logT gathers exit
        (prefixClaims σ c gathers)
    output virtualOutput σ c gathers result, oracles data

/-- The round-by-round error of the batch with gathers: $1/q$ for the lane coefficients, then
the prefix's errors. -/
def batchRoundError (exit : ExitShape) :
    ChallengeNode oracleRoles (batchProtocolSpecParts exit) → ℝ≥0∞ :=
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles laneCoefficientProtocolSpec
    (fun _ => FreeM.append (prefixProtocolSpec exit) fun _ => OracleProtocolSpec.done)
    (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (prefixProtocolSpec exit)
    (fun _ => OracleProtocolSpec.done) (prefixRoundError exit) fun _ _ => 0

/-- **The registered sum**: the registered target is the joint gather's sum over the word-bit
cube. Only the sum is claimed, not each share. -/
def RegisteredSum (logT : ℕ) (gathers : List (RoutedGather bundle)) (value : F128)
    (data : bundle.Data) : Prop :=
  value = Hosted.cubeSum (jointPolynomial logT gathers data)

/-- The true inputs: the batch-1 input is true and the sum of the registered shares is the joint
sum on the trace domain. -/
def inputLanguage {domain : TraceDomain} (routing : NativeRouting domain bundle)
    (gathers : List (RoutedGather bundle)) : Set (Input domain × bundle.Data) :=
  {claim | claim ∈ Slots.inputLanguage routing ∧
    RegisteredSum domain.logT gathers (jointValue gathers) claim.2}

/-- The true outputs that later batches check: the folds are true and the gather residual is
$\alpha$ times the joint polynomial at $r_{\mathrm{bit}}$. The port fields carry no claim here,
since the read and increment checks prove them. -/
def outputLanguage {domain : TraceDomain} (routing : NativeRouting domain bundle)
    (gathers : List (RoutedGather bundle)) (exit : ExitShape) :
    Set (VirtualOutput domain exit × bundle.Data) :=
  {claim | (claim.1.toOutput, claim.2) ∈ Slots.outputLanguage routing ∧
    claim.1.residual = claim.1.alpha *
      MvPolynomial.eval claim.1.prefixPoint (jointPolynomial domain.logT gathers claim.2)}

/-- The honest outputs also carry the true native exit value and the honest port fields. -/
def honestOutputLanguage {domain : TraceDomain} (routing : NativeRouting domain bundle)
    (gathers : List (RoutedGather bundle)) (exit : ExitShape) :
    Set (VirtualOutput domain exit × bundle.Data) :=
  {claim | claim ∈ outputLanguage routing gathers exit ∧
    claim.1.exitValue = Hosted.cubeSum (Hosted.prefixTailPolynomial
      (slotsNative routing claim.1.input claim.1.claims.laneCoefficients) [jointShape]
      wordBits (mixWeights claim.1.claims.batchingCoefficient claim.1.alpha)
      claim.1.prefixPoint claim.2) ∧
    claim.1.port =
      honestPortFields domain.logT gathers exit claim.1.alpha claim.1.prefixPoint claim.2}

/-! ## The batch for any gather list -/

/-- Rust rejects a port exit without gathers before any draw.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def exitAdmitted (gathers : List (RoutedGather bundle)) (exit : ExitShape) : Bool :=
  !(gathers.isEmpty && exit.memory)

/-- The messages and challenges of the batch without gathers: those of `nativeProtocol`. -/
abbrev nilProtocolSpec : OracleProtocolSpec :=
  FreeM.append routerSlotsProtocolSpec fun _ => OracleProtocolSpec.done

/-- Uniform sampling of every challenge of the batch without gathers. -/
@[reducible] noncomputable instance nilUniformChallenges :
    Choreo.HasUniformChallenges nilProtocolSpec :=
  @Choreo.HasUniformChallenges.append _ _ routerSlotsUniformChallenges fun _ => inferInstance

/-- **The batch without gathers.** The verifier rejects an exit with a memory target before any
draw (`ProofShape`). Otherwise `nativeProtocol` runs.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def nilProtocol (domain : TraceDomain) (routing : NativeRouting domain bundle)
    (exit : ExitShape) :
    Choreo.OracleScript (Input domain) bundle (Output domain) bundle nilProtocolSpec Unit Unit :=
  protocol
    input σ
    verifier checks "ProofShape: port exit without gathers" : exit.memory = false
    run result, oracles data ← fun _ => nativeProtocol domain routing σ
    output result, oracles data

/-- The round-by-round error of the batch without gathers: that of `nativeProtocol`. -/
def nilRoundError : ChallengeNode oracleRoles nilProtocolSpec → ℝ≥0∞ :=
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles routerSlotsProtocolSpec
    (fun _ => OracleProtocolSpec.done) routerSlotsRoundError fun _ _ => 0

/-- The output statement for a gather list: `Output` with no gather. -/
abbrev ConfiguredOutput (domain : TraceDomain) (exit : ExitShape) :
    List (RoutedGather bundle) → Type
  | [] => Output domain
  | _ :: _ => VirtualOutput domain exit

/-- The messages and challenges for a gather list: `nilProtocolSpec` with no gather. -/
abbrev configuredProtocolSpec (exit : ExitShape) :
    List (RoutedGather bundle) → OracleProtocolSpec
  | [] => nilProtocolSpec
  | _ :: _ => batchProtocolSpec exit

/-- Uniform sampling of every challenge of the batch for a gather list. -/
@[reducible] noncomputable instance configuredUniformChallenges (exit : ExitShape) :
    (gathers : List (RoutedGather bundle)) →
      Choreo.HasUniformChallenges (configuredProtocolSpec exit gathers)
  | [] => nilUniformChallenges
  | _ :: _ => batchUniformChallenges exit

/-- **The configured epoch-1 router slots batch**: `nilProtocol` with no gather, as in Rust,
which runs the prefix only when gathers exist, and `batchProtocol` otherwise.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def configuredProtocol (domain : TraceDomain) (routing : NativeRouting domain bundle)
    (exit : ExitShape) :
    (gathers : List (RoutedGather bundle)) →
      Choreo.OracleScript (Input domain) bundle (ConfiguredOutput domain exit gathers) bundle
        (configuredProtocolSpec exit gathers) Unit Unit
  | [] => nilProtocol domain routing exit
  | g :: rest => batchProtocol domain routing (g :: rest) exit

/-- The round-by-round error for a gather list: `nilRoundError` with no gather. -/
def configuredRoundError (exit : ExitShape) :
    (gathers : List (RoutedGather bundle)) →
      ChallengeNode oracleRoles (configuredProtocolSpec exit gathers) → ℝ≥0∞
  | [] => nilRoundError
  | _ :: _ =>
    show ChallengeNode oracleRoles (batchProtocolSpecParts exit) → ℝ≥0∞ from
      batchRoundError exit

/-- The true inputs for a gather list: `Slots.inputLanguage` with no gather. -/
def configuredInputLanguage {domain : TraceDomain} (routing : NativeRouting domain bundle) :
    (gathers : List (RoutedGather bundle)) → Set (Input domain × bundle.Data)
  | [] => Slots.inputLanguage routing
  | g :: rest => inputLanguage routing (g :: rest)

/-- The true outputs for a gather list: `Slots.outputLanguage` with no gather. -/
def configuredOutputLanguage {domain : TraceDomain} (routing : NativeRouting domain bundle)
    (exit : ExitShape) : (gathers : List (RoutedGather bundle)) →
      Set (ConfiguredOutput domain exit gathers × bundle.Data)
  | [] => Slots.outputLanguage routing
  | g :: rest => outputLanguage routing (g :: rest) exit

/-- The honest outputs for a gather list: `Slots.outputLanguage` with no gather. -/
def configuredHonestOutputLanguage {domain : TraceDomain} (routing : NativeRouting domain bundle)
    (exit : ExitShape) : (gathers : List (RoutedGather bundle)) →
      Set (ConfiguredOutput domain exit gathers × bundle.Data)
  | [] => Slots.outputLanguage routing
  | g :: rest => honestOutputLanguage routing (g :: rest) exit

end BinaryJoltQed.Piop.Router.Slots.Virtual
