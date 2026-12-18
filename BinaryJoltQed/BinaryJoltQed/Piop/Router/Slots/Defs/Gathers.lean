import BinaryJoltQed.Piop.Integer.Bridge.Defs.Gather
import BinaryJoltQed.Piop.Router.Slots.Defs.Protocol
import BinaryJoltQed.Piop.Router.Slots.Defs.Residuals
import Mathlib.Tactic.IrreducibleDef

/-!
# The router slots batch with hosted gathers

Under mask 3 the router slots batch hosts the grouped source gathers of the BitZ bridge in a
six-round prefix (`docs/executable-layer/mask3-events.md`). After the lane coefficients
$(c_A, c_B)$, the verifier draws the native coefficient $\beta$ and one coefficient $\alpha_j$
per gather. The first six rounds run on $\beta$ times the native summand, summed over the last
eleven slot coordinates, plus $\sum_j \alpha_j G_j$, where $G_j$ is the summand of gather $j$ in
the six word-bit coordinates, at degree two. The prover then sends the exit value
$c_{\mathrm{native}}$, the native claim at the prefix point, and the eleven native rounds
continue from it. The residual $c_{\mathrm{prefix}} - c_{\mathrm{native}}$ becomes a pending
cycle claim at the word-bit point $x[0:6]$.

This file builds that batch from the shared host construction (`Hosted.prefixProtocol`): the
native part is `slotsNative`, built from a routing of the configuration and occupancy, and the
gathers have one member per shape in `shapes`. Both branches pass the full oracle bundle
through unchanged. With no gather the native batch runs alone, including when the routing
uses straddle records.

## Main definitions

* `slotsNative`: the native part of the batch, for a routing, an input and lane coefficients.
* `slotsShape`: the counts and degrees that fix the message types.
* `GatherShape`: the shape that Rust requires of each gather: six rounds of degree two.
* `GatheredInput`, `GatheredOutput`: the statements of the batch with gathers.
* `prefixedProtocol`, `prefixedRoundError`: the batch with at least one gather, and its errors.
* `configuredProtocol`, `configuredRoundError`, `configuredInputLanguage`,
  `configuredOutputLanguage`: the batch for any gather list, which is `nativeProtocol` with no gather.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Router.Slots

open scoped Interactive.Choreo.ProtocolNotation ENNReal
open Interactive Interaction PFunctor FreeM Sumcheck
open Integer.Bridge (PendingCycleClaim wordBits)
open BinaryJoltQed.Protocol (Router)
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

variable {bundle : OracleBundle}

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

/-- One gather over the full oracle bundle for each member shape, in source order. -/
abbrev Gathers (bundle : OracleBundle) (shapes : List Hosted.MemberShape) :=
  Hosted.HostedMembers bundle shapes

/-! ## The native part -/

/-- The position of each router among the five native values, in Rust's order. -/
def routerIndex : Router → Fin 5
  | .variant => 0
  | .shift => 1
  | .memory => 2
  | .compare => 3
  | .branch => 4

/-- The router at each position among the five native values, in Rust's order. -/
def routerAt : Fin 5 → Router :=
  ![.variant, .shift, .memory, .compare, .branch]

/-- The native summand $\sum_r W_r(u) \, \mathrm{Fold}_r(u)$ as a Mathlib polynomial in the 17
slot coordinates: `slotResidual` before any round, with batching coefficient one. It is
irreducible (`nativePolynomial_def` unfolds it) so that elaborating the protocol
does not evaluate the summand on the cube. -/
irreducible_def nativePolynomial {domain : TraceDomain} (routing : NativeRouting domain bundle)
    (input : Input domain) (laneCoefficients : Fin 2 → F128) (data : bundle.Data) :
    MvPolynomial (Fin slotCount) F128 :=
  CPoly.polyRingEquiv (slotResidual routing data (initialStatement input laneCoefficients 1))

/-- The native summand has degree at most two in each slot coordinate. -/
theorem degreeOf_nativePolynomial_le {domain : TraceDomain} (routing : NativeRouting domain bundle)
    (input : Input domain) (laneCoefficients : Fin 2 → F128) (data : bundle.Data)
    (slot : Fin slotCount) :
    (nativePolynomial routing input laneCoefficients data).degreeOf slot ≤ 2 := by
  have hEquiv := congrFun (CPoly.degreeOf_equiv (S := F128)
    (p := slotResidual routing data (initialStatement input laneCoefficients 1))) slot
  rw [nativePolynomial_def, CPoly.coe_polyRingEquiv, ← hEquiv]
  exact slotResidual_degreeOf_le routing data _ slot

/-- The honest native values at the slot point `point`: the five router folds, in Rust's order.
Irreducible for the reason given at `nativePolynomial`. -/
irreducible_def nativeValues {domain : TraceDomain} (routing : NativeRouting domain bundle)
    (input : Input domain) (data : bundle.Data) (point : Fin slotCount → F128) :
    Fin 5 → F128 :=
  fun index => routing.foldsAt data input.cyclePoint point (routerAt index)

/-- The native claim's value at the slot point `point` that the final check computes from the
reported folds `values`: $\sum_r W_r(x) \, \mathrm{Fold}_r$. Irreducible for the reason given at
`nativePolynomial`. -/
irreducible_def nativeTerm {domain : TraceDomain} (routing : NativeRouting domain bundle)
    (input : Input domain) (laneCoefficients : Fin 2 → F128) (point : Fin slotCount → F128)
    (values : Fin 5 → F128) : F128 :=
  sumRouters fun router =>
    routing.routeWeight input.rowPoint laneCoefficients point router * values (routerIndex router)

/-- The degree of every native round: two. -/
def slotsDegrees : Fin slotCount → ℕ := fun _ => 2

/-- The native claim runs over all 17 slots at degree two. The prover sends five router folds.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def slotsShape : Hosted.NativeShape where
  claimCount := 1
  rounds := slotCount
  rounds_pos := by decide
  degrees := slotsDegrees
  degrees_pos _ := by decide +revert
  valueCount := 5

/-- **The native part of the router slots batch** for the routing `routing`, the input `input`
and the lane coefficients `laneCoefficients`: one claim, 17 rounds of degree two, the summand
`nativePolynomial`, and the five router folds as native values. The term of the claim is
$\sum_r W_r(x) \, \mathrm{Fold}_r$ with the route weights that the verifier computes, as in the
final check of `protocol`.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def slotsNative {domain : TraceDomain} (routing : NativeRouting domain bundle) (input : Input domain)
    (laneCoefficients : Fin 2 → F128) : Hosted.NativePart bundle slotsShape where
  summand _ data := nativePolynomial routing input laneCoefficients data
  degreeOf_summand_le _ data slot :=
    degreeOf_nativePolynomial_le routing input laneCoefficients data slot
  values := nativeValues routing input
  term point values _ := nativeTerm routing input laneCoefficients point values

/-- **The shape of the gathers**: every gather runs on the six prefix rounds at degree two, as
Rust's prefix schedule requires.
`crates/binary-jolt-verifier/src/bitz/bridge/slots.rs::GATHER_DEGREES`,
`crates/binary-jolt-verifier/src/stages/hosted/prefix.rs::PrefixExit::new` -/
def GatherShape (shapes : List Hosted.MemberShape) : Prop :=
  ∀ member ∈ shapes, member.windowLength = wordBits ∧ ∀ round, member.degrees round = 2

/-! ## Statements of the batch with gathers -/

/-- The input statement of the batch with `gatherCount` gathers: the input of batch 1 and the
claimed value of each gather, its sum over the six word bits.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceGather` -/
structure GatheredInput (domain : TraceDomain) (gatherCount : ℕ) where
  /-- The input from batch 1. -/
  input : Input domain
  /-- The claimed value of each gather. -/
  gatherValues : Fin gatherCount → F128

/-- The output statement of the batch with `gatherCount` gathers: the input, the draws, the slot
point $x$, the folds, the native exit value and the data of the pending cycle claim. -/
structure GatheredOutput (domain : TraceDomain) (gatherCount : ℕ) where
  /-- The input statement, unchanged. -/
  input : GatheredInput domain gatherCount
  /-- The lane coefficients, the native coefficient $\beta$, the 17-coordinate slot point $x$
  and the five folds. -/
  claims : SlotClaims
  /-- The native claim sent after the six word-bit rounds. -/
  exitValue : F128
  /-- The coefficient of each gather in the prefix. -/
  alphas : Fin gatherCount → F128
  /-- The last prefix claim minus the native exit value. -/
  residual : F128

/-- The prefix point, the six word-bit coordinates $x[0:6]$ of the slot point. -/
def GatheredOutput.prefixPoint {domain : TraceDomain} {gatherCount : ℕ}
    (output : GatheredOutput domain gatherCount) : Fin wordBits → F128 :=
  fun index => output.claims.slotPoint (bitSlot index)

/-- The claim that the cycle batch receives. Reading the word-bit point from the native
point enforces Rust's equality check on every record.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def GatheredOutput.pending {domain : TraceDomain} {gatherCount : ℕ}
    (output : GatheredOutput domain gatherCount) : PendingCycleClaim gatherCount :=
  ⟨output.prefixPoint, output.alphas, output.residual⟩

/-- The output without its gathers, an output of `protocol`. -/
def GatheredOutput.toOutput {domain : TraceDomain} {gatherCount : ℕ}
    (output : GatheredOutput domain gatherCount) : Output domain :=
  ⟨output.input.input, output.claims⟩

/-! ## The batch with at least one gather -/

/-- The input claims of the prefix: the native claim $c_A v_A + c_B v_B + v_C +
\theta^4 \mathrm{eq}(\rho_1, 1)$ first, then the gather values in order.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def prefixClaims {domain : TraceDomain} {gatherCount : ℕ}
    (input : GatheredInput domain gatherCount) (laneCoefficients : Fin 2 → F128) :
    Fin (1 + gatherCount) → F128 :=
  Fin.addCases (fun _ => slotClaim input.input laneCoefficients) input.gatherValues

/-- The output of the batch from its input `input`, the lane coefficients and the output `result`
of the prefix: the slot point $x$ is the native point, $\beta$ and the $\alpha_j$ are the prefix's
coefficients, the folds are its native values, and the pending cycle claim is at $x[0:6]$ with the
prefix's residual.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def gatheredOutput {domain : TraceDomain} {shapes : List Hosted.MemberShape}
    (input : GatheredInput domain shapes.length) (laneCoefficients : Fin 2 → F128)
    (result : Hosted.PrefixOutput slotsShape shapes) :
    GatheredOutput domain shapes.length where
  input := input
  claims := ⟨laneCoefficients, result.2.1 (Fin.castAdd shapes.length (0 : Fin 1)), result.1,
    fun router => result.2.2.1 (routerIndex router)⟩
  exitValue := result.2.2.2.1
  alphas index := result.2.1 (Fin.natAdd 1 index)
  residual := result.2.2.2.2

/-- The prefix (`Hosted.prefixProtocol`) on the native part `slotsNative routing input c` and the
registered gathers. The shapes determine the messages. -/
def prefixRun {domain : TraceDomain} (routing : NativeRouting domain bundle)
    {shapes : List Hosted.MemberShape} (gathers : Gathers bundle shapes)
    (input : Input domain) (laneCoefficients : Fin 2 → F128) :
    Choreo.OracleScript (Fin (1 + shapes.length) → F128) bundle
      (Hosted.PrefixOutput slotsShape shapes) bundle
      (Hosted.prefixProtocolSpec slotsShape shapes wordBits) Unit Unit :=
  Hosted.prefixProtocol (slotsNative routing input laneCoefficients) gathers wordBits

/-- The messages and challenges of the batch with the gathers: the lane coefficients as one
challenge, then those of the prefix (`Hosted.prefixProtocolSpec`). -/
abbrev prefixedProtocolSpec (shapes : List Hosted.MemberShape) :
    OracleProtocolSpec :=
  OracleProtocolSpec.challenge (Fin 2 → F128) <|
    FreeM.append (Hosted.prefixProtocolSpec slotsShape shapes wordBits) fun _ =>
      OracleProtocolSpec.done

/-- `prefixedProtocolSpec` as two steps: the lane coefficients (`laneCoefficientProtocolSpec`)
and the prefix. -/
abbrev prefixedProtocolSpecParts (shapes : List Hosted.MemberShape) :
    OracleProtocolSpec :=
  FreeM.append laneCoefficientProtocolSpec fun _ =>
    FreeM.append (Hosted.prefixProtocolSpec slotsShape shapes wordBits) fun _ =>
      OracleProtocolSpec.done

/-- The two steps specify exactly the messages and challenges of the batch with gathers. -/
theorem prefixedProtocolSpec_eq_parts (shapes : List Hosted.MemberShape) :
    prefixedProtocolSpec shapes = prefixedProtocolSpecParts shapes :=
  rfl

/-- **The router slots batch with the gathers**, for the routing `routing`.
1. The verifier draws the lane coefficients $c = (c_A, c_B)$.
2. The prefix runs (`Hosted.prefixProtocol`) on the native part `slotsNative routing σ c` and the
   gathers, with six prefix rounds, from the native claim and the gather values: the verifier
   draws $\beta$ and the $\alpha_j$; six rounds host the gathers; the prover sends
   $c_{\mathrm{native}}$; eleven native rounds follow; the prover sends the five folds; the
   verifier checks the prefix shape and the native final claim.
The output keeps the input, draws, slot point $x$, folds and native exit value, and adds
the pending cycle claim at $x[0:6]$ with the $\alpha_j$ and the residual.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def prefixedProtocol (domain : TraceDomain) (routing : NativeRouting domain bundle)
    {shapes : List Hosted.MemberShape} (gathers : Gathers bundle shapes) :
    Choreo.OracleScript (GatheredInput domain shapes.length) bundle
      (GatheredOutput domain shapes.length) bundle
      (prefixedProtocolSpec shapes) Unit Unit :=
  protocol
    input σ
    verifier sends challenge c : Fin 2 → F128
    run result, oracles data ← fun _ =>
      prefixRun routing gathers σ.input c (prefixClaims σ c)
    output gatheredOutput (shapes := shapes) σ c result, oracles data

/-- The round-by-round error of the batch with the gathers: $1/q$ for the lane coefficients,
then the errors of the prefix (`Hosted.prefixRbrError`). -/
def prefixedRoundError (shapes : List Hosted.MemberShape) :
    ChallengeNode oracleRoles (prefixedProtocolSpecParts shapes) → ℝ≥0∞ :=
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles laneCoefficientProtocolSpec
    (fun _ => FreeM.append (Hosted.prefixProtocolSpec slotsShape shapes wordBits)
      fun _ => OracleProtocolSpec.done)
    (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
    (Hosted.prefixProtocolSpec slotsShape shapes wordBits)
    (fun _ => OracleProtocolSpec.done) (Hosted.prefixRbrError slotsShape shapes wordBits)
    fun _ _ => 0

/-- The true input claims of the batch with the gathers: the input of batch 1 is true
(`inputLanguage`) and each gather value is the sum of the gather's summand over its six
word bits. -/
def gatheredInputLanguage {domain : TraceDomain} (routing : NativeRouting domain bundle)
    {shapes : List Hosted.MemberShape} (gathers : Gathers bundle shapes) :
    Set (GatheredInput domain shapes.length × bundle.Data) :=
  {claim | (claim.1.input, claim.2) ∈ inputLanguage routing ∧
    ∀ j, claim.1.gatherValues j = Hosted.cubeSum ((gathers j).summand claim.2)}

/-- The true output claims of the batch with the gathers: the folds are true
(`outputLanguage`), and the residual of the pending cycle claim is
$\sum_j \alpha_j G_j(r_{\mathrm{bit}})$, the claim that a later batch proves. -/
def gatheredOutputLanguage {domain : TraceDomain} (routing : NativeRouting domain bundle)
    {shapes : List Hosted.MemberShape} (gathers : Gathers bundle shapes) :
    Set (GatheredOutput domain shapes.length × bundle.Data) :=
  {claim | (claim.1.toOutput, claim.2) ∈ outputLanguage routing ∧
    claim.1.residual = ∑ j : Fin shapes.length, claim.1.alphas j *
      MvPolynomial.eval claim.1.prefixPoint
        (Hosted.prefixMemberPolynomial wordBits (gathers j) claim.2)}

/-! ## The batch for any gather list -/

/-- The input statement of the batch with the gathers: `Input` with no gather. -/
abbrev ConfiguredInput (domain : TraceDomain) : List Hosted.MemberShape → Type
  | [] => Input domain
  | member :: rest => GatheredInput domain (member :: rest).length

/-- The output statement of the batch with the gathers: `Output` with no gather. -/
abbrev ConfiguredOutput (domain : TraceDomain) : List Hosted.MemberShape → Type
  | [] => Output domain
  | member :: rest => GatheredOutput domain (member :: rest).length

/-- The messages and challenges of the batch with the gathers: `routerSlotsProtocolSpec`
with no gather. -/
abbrev configuredProtocolSpec :
    List Hosted.MemberShape → OracleProtocolSpec
  | [] => routerSlotsProtocolSpec
  | member :: rest => prefixedProtocolSpec (member :: rest)

/-- Uniform sampling of every challenge of the batch with the gathers. -/
@[reducible] noncomputable instance configuredUniformChallenges :
    (shapes : List Hosted.MemberShape) →
      Choreo.HasUniformChallenges (configuredProtocolSpec shapes)
  | [] => routerSlotsUniformChallenges
  | member :: rest =>
    show Choreo.HasUniformChallenges (prefixedProtocolSpecParts (member :: rest)) from
    @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
      @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ => inferInstance

/-- **The configured router slots batch**: the routing `routing` of the configuration and
occupancy, and the gathers that the BitZ bridge registers. With no gather it is `nativeProtocol`,
the batch without a prefix, as in Rust, which runs the prefix only when gathers exist; with
gathers it is `prefixedProtocol`.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def configuredProtocol (domain : TraceDomain) (routing : NativeRouting domain bundle) :
    (shapes : List Hosted.MemberShape) → Gathers bundle shapes →
      Choreo.OracleScript (ConfiguredInput domain shapes) bundle
        (ConfiguredOutput domain shapes) bundle (configuredProtocolSpec shapes)
        Unit Unit
  | [], _ => nativeProtocol domain routing
  | _ :: _, gathers => prefixedProtocol domain routing gathers

/-- The round-by-round error of the configured batch: `routerSlotsRoundError` with no gather,
`prefixedRoundError` with gathers. -/
def configuredRoundError :
    (shapes : List Hosted.MemberShape) →
      ChallengeNode oracleRoles (configuredProtocolSpec shapes) → ℝ≥0∞
  | [] => routerSlotsRoundError
  | member :: rest =>
    show ChallengeNode oracleRoles (prefixedProtocolSpecParts (member :: rest)) →
        ℝ≥0∞ from
      prefixedRoundError (member :: rest)

/-- The true input claims of the configured batch: `inputLanguage` with no gather. -/
def configuredInputLanguage {domain : TraceDomain} (routing : NativeRouting domain bundle) :
    (shapes : List Hosted.MemberShape) → Gathers bundle shapes →
      Set (ConfiguredInput domain shapes × bundle.Data)
  | [], _ => inputLanguage routing
  | _ :: _, gathers => gatheredInputLanguage routing gathers

/-- The true output claims of the configured batch: `outputLanguage` with no gather. -/
def configuredOutputLanguage {domain : TraceDomain} (routing : NativeRouting domain bundle) :
    (shapes : List Hosted.MemberShape) → Gathers bundle shapes →
      Set (ConfiguredOutput domain shapes × bundle.Data)
  | [], _ => outputLanguage routing
  | _ :: _, gathers => gatheredOutputLanguage routing gathers

end BinaryJoltQed.Piop.Router.Slots
