import BinaryJoltQed.Piop.Hosted.Defs.Protocol
import BinaryJoltQed.Piop.Integer.Bridge.Defs.Gather
import BinaryJoltQed.Piop.Integer.Bridge.Defs.Tables
import BinaryJoltQed.Piop.Memory.Read.Defs.Summand
import BinaryJoltQed.Piop.Ports.Defs.Id
import BinaryJoltQed.Piop.Router.Cycles.Defs.Native
import BinaryJoltQed.Piop.Router.Slots.Defs.Virtual
import BinaryJoltQed.Piop.Straddle.ValueCheck

/-!
# The epoch-1 cycle join

In epoch 1 the slot prefix leaves one pending claim for `router.cycles`: the word-bit point
$r_{\mathrm{bit}}$, one copy of the gather coefficient $\alpha$ per registered gather, and the
gather residual. The cycle batch adds the port fields to get the trace residual and splits the
claim among the providers (`VirtualOperands.Providers.split`). It then joins the parts of M, the
binary products, Xbigint and the scalar crossings into **one hosted member** over the cycle
variables. Keccak takes a part of the split but has no trace product, so it does not join.

Each provider brings the gathers it registered in the slot prefix (`Slots.Virtual.RoutedGather`).
The products of those gathers routed to the trace are the terms of the join: a record weight
pushed to the trace cycles (`Slots.Virtual.Indexing.cycles`) and the table it is gathered against.
RAM products stay on the records and reach the port fields. The joined member
* has input claim the sum of the parts' residual shares, which is the trace residual;
* has summand $\sum_j \alpha_j\, \tilde W_j(r_{\mathrm{bit}}, X)\, \tilde S_j(r_{\mathrm{bit}}, X)$
  over the trace products, with $\alpha_j$ the coefficient of the product's gather, degree two in
  each cycle variable;
* sends, part after part, each trace product's pushed weight at $r_3$ and then the part's
  trailing values;
* has terminal $\sum_j \alpha_j\, W_j(r_{\mathrm{bit}}, r_3)\, S_j(r_{\mathrm{bit}}, r_3)$, where
  each part computes its source values from the native openings and its own trailing values.

The trailing values differ by provider. M sends its column reads. The scalar crossings send
none, since every crossing source is a native opening. A binary product sends its column reads,
and Xgf128 then sends its three reflected values. Xbigint sends its increment and then one
coverage count per port class; it can push several weights per gather, one per trace product, all
against the gather's source.

The split fails, and Rust rejects the proof with `ProofShape`, when the coefficient vector does
not fit the providers' gathers, when no provider can take a nonzero trace residual, or when a
provider that joins has no part (`Registered.split`).

In epoch 1 the link phase draws no binary link. It draws the port link groups and then, for each
occupied crossing family (load, then store), two coefficients and a point of the family's record
dimension. A crossing sends one target.

## Main definitions

* `atBit`, `traceProducts`, `productPolynomial`: a weight at the word-bit point, the trace
  products of a gather and their cycle polynomials.
* `ProviderKind`, `Provider`: a provider's kind, which fixes its read plan and trailing values,
  and its registered gathers and source values.
* `CycleSource`, `ProviderKind.sources`, `ProviderKind.traceCounts`, `Provider.Fixed`: the fixed
  gather sources of the binary products and Xbigint, and the source values they fix.
* `Joined`, `JoinTerm`, `joinTerms`, `claimValue`: the providers paired with their pending parts.
* `joinSummand`, `joinPolynomial`, `joinShape`, `joinMember`, `joinCycleMember`: the join as a
  hosted member and as a router cycle member.
* `honestOutputs`, `terminalFrom`, `Provider.SourcesAgree`, `NativeInterface`: the joined outputs,
  the terminal, the provider contract on source values and its form in a host.
* `slotOutput`, `prefixOf`, `cycleInput`: the slot batch's output and the cycle input it gives.
* `FlagFamily`, `BigintClass`, `BigintClass.mirrorDraws`, `Families`, `Families.advice`,
  `Families.bigintKind`, `Families.crossingCount`, `Families.portGroups`, `Families.exitShape`:
  the admitted families and what they fix.
* `Registered`, `Registered.gathers`, `Registered.providers`, `Registered.split`,
  `Registered.ofOutput`, `Registered.splits`, `Registered.joinedOf`: the registered providers of
  the admitted families, their gathers in the prefix, and the split of the prefix's pending claim
  into joined parts.
* `Provider.columnReads`, `Registered.bigintFits`, `Registered.BigintCycle`,
  `Registered.bigintCycle`, `Registered.classCounts`, `Registered.bigintDrawCount`,
  `Registered.crossingWeights`: the read plans, Xbigint's decoded outputs and the placement that
  the draws after the batch read.
* `CrossingGather`, `crossingSource`, `crossingProvider`, `crossingScalar`, `Registered.scalar`,
  `Registered.crossings`, `Registered.crossingOnly`: the scalar crossings and the crossing-only
  providers.
* `CrossingLinks`, `CrossingLinks.phase`, `Families.links`, `Families.phase`: the epoch-1 link
  phase.

## Main statements

None. The statements are in `Proofs/Join.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Router.Cycles.Join

open Interactive Verifier.Transcript
open Integer (cubeWeight multilinearAt)
open Integer.Bridge (wordBits tableExtension boundedPolynomial degreeOf_boundedPolynomial_le
  BridgeRead)
open VirtualOperands (Weight Route PendingClaim PortExit Providers Split RecordTable)
open Slots.Virtual (Product RoutedGather VirtualOutput)

variable {bundle : OracleBundle}

/-! ### Trace products -/

/-- **The restriction of a weight to the word-bit point**: the table
$c \mapsto \sum_{b < 64} \mathrm{eq}(r_{\mathrm{bit}}, b)\, W(c, b)$ on the $2^{\log T}$ cycles. -/
def atBit (logT : ℕ) (bitPoint : Fin wordBits → F128) (W : Weight F128) :
    Fin (2 ^ logT) → F128 :=
  fun cycle => ∑ bit : Fin (2 ^ wordBits), cubeWeight bitPoint bit.val * W cycle bit.val

/-- **The trace products of a gather**: its products routed to the cycle join. The others reach
the port fields.
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::OffsetWeight` -/
def traceProducts (g : RoutedGather bundle) : List (Product bundle) :=
  g.products.filter fun p => decide (p.route = Route.trace)

/-- A trace product's polynomial over the cycle variables:
$\tilde W(r_{\mathrm{bit}}, X)\, \tilde S(r_{\mathrm{bit}}, X)$ for its pushed weight $W$ and
source $S$. -/
def productPolynomial (logT : ℕ) (bitPoint : Fin wordBits → F128) (p : Product bundle)
    (data : bundle.Data) : MvPolynomial (Fin logT) F128 :=
  tableExtension (atBit logT bitPoint (p.table.push p.weight)) *
    tableExtension (atBit logT bitPoint (p.source data))

/-! ### Providers -/

/-- **The source of a registered gather** as the cycle batch's terminal computes it: a bridge
source from the native openings and the column reads, or one of Xgf128's three reflected values
$\mathrm{Rs1Hi}, \mathrm{Rs2Hi}, \mathrm{RdPreHi}$.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::native_claim_with_high` -/
inductive CycleSource where
  /-- A bridge source. -/
  | native (source : Integer.Bridge.SourceId)
  /-- A reflected value, which Xgf128 sends after its column read. -/
  | high (index : Fin 3)

/-- **A gather source's value at the word-bit point**, from the native openings and the
provider's trailing values: a bridge source reads the column reads from position zero, and
reflected value `i` is trailing value `1 + i`, after Xgf128's one increment read.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::native_claim_with_high`,
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::CycleGather::with_reflected` -/
def CycleSource.value (native : Integer.Bridge.GatherSources) (read : ℕ → F128)
    (bitPoint : Fin wordBits → F128) : CycleSource → F128
  | .native source => source.nativeClaim native read bitPoint
  | .high index => read (1 + index.val)

/-- **The kind of a joining provider**, which fixes its read plan and its trailing values.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` -/
inductive ProviderKind where
  /-- M, with the read plan of its registered sources. -/
  | integer (plan : List BridgeRead)
  /-- The Xgf128 binary product. -/
  | gf
  /-- The Zbc binary product. -/
  | clmul
  /-- Xbigint, with its number of admitted classes. -/
  | bigint (classes : ℕ)
  /-- The scalar crossings. -/
  | crossing

namespace ProviderKind

/-- **The column reads of a provider's read plan.** M reads the plan of its sources. Both binary
products and Xbigint read only `RdOut` or `RamPost`, one increment read. The crossings read
nothing, since every crossing source has a native opening.
`crates/binary-jolt-verifier/src/bitz/bridge/gf.rs::SOURCES`,
`crates/binary-jolt-verifier/src/bitz/bridge/gf.rs::ZBC_SOURCES`,
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::straddle` -/
def plan : ProviderKind → List BridgeRead
  | .integer plan => plan
  | .gf | .clmul | .bigint _ => [.increment]
  | .crossing => []

/-- **The trailing values after the column reads**: Xgf128's three reflected values, Xbigint's
coverage count per class, and none for the other providers.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` -/
def tailCount : ProviderKind → ℕ
  | .gf => 3
  | .bigint classes => classes
  | .integer _ | .clmul | .crossing => 0

/-- The number of trailing values after the pushed weights: the column reads, then the tail. -/
def readCount (kind : ProviderKind) : ℕ :=
  kind.plan.length + kind.tailCount

/-- **The fixed gather sources of a binary product or Xbigint**, in registration order. Xgf128
registers `SOURCES` and Zbc `ZBC_SOURCES`, and the verifier rejects any other order. Xbigint
registers `RamPre` and `RamPost`, then `Advice` and `Imm`. M and the crossings are definitions
(`Integer.Bridge.mProvider`, `crossingProvider`), so they fix no list here.
`crates/binary-jolt-verifier/src/bitz/bridge/gf.rs::SOURCES`,
`crates/binary-jolt-verifier/src/bitz/bridge/gf.rs::ZBC_SOURCES`,
`crates/binary-jolt-verifier/src/bitz/bridge/coverage/gf.rs::RegisteredProduct::register`,
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs::RegisteredBigint::register` -/
def sources : ProviderKind → List CycleSource
  | .gf => [.native .rs1, .native .rs2, .native .rdPre, .native .rdOut, .native .advice,
      .native .imm, .high 0, .high 1, .high 2]
  | .clmul => [.native .rs1, .native .rs2, .native .rdOut, .native .advice, .native .imm]
  | .bigint _ => [.native .ramPre, .native .ramPost, .native .advice, .native .imm]
  | .integer _ | .crossing => []

/-- **The number of trace products of each fixed gather.** A binary product pushes one weight per
gather. Xbigint's RAM gathers reach the port fields only, and its `Advice` and `Imm` gathers push
one weight per class, in class order.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch`,
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs::RegisteredBigint::cycle_member` -/
def traceCounts : ProviderKind → List ℕ
  | .gf => List.replicate 9 1
  | .clmul => List.replicate 5 1
  | .bigint classes => [0, 0, classes, classes]
  | .integer _ | .crossing => []

end ProviderKind

/-- **A provider of the join**, one `CycleGather` or the Xbigint cycle member in Rust: its kind,
the gathers it registered in the slot prefix, and how its terminal computes each trace product's
source value from the native openings and the reported trailing values. The kind fixes the
trailing values.
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::CycleGather`,
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs::RegisteredBigint::cycle_member` -/
structure Provider (bundle : OracleBundle) (logT : ℕ) where
  /-- The provider's kind. -/
  kind : ProviderKind
  /-- The registered gathers, in registration order. -/
  gathers : List (RoutedGather bundle)
  /-- The true trailing values at the word-bit point and the cycle point. -/
  reads : bundle.Data → (Fin wordBits → F128) → (Fin logT → F128) → Fin kind.readCount → F128
  /-- The source value of each trace product, from the word-bit point, the native openings in
  their expanded order and the reported trailing values. -/
  sourceValue : (Fin wordBits → F128) → List F128 → (Fin kind.readCount → F128) →
    Fin (gathers.flatMap traceProducts).length → F128
  /-- Every trace product pushes its weight to the cycles, as a trace gather does. -/
  onCycles : ∀ p ∈ gathers.flatMap traceProducts, p.indexing = .cycles

namespace Provider

variable {logT : ℕ} (provider : Provider bundle logT)

/-- The provider's trace products, gather after gather. -/
def products : List (Product bundle) :=
  provider.gathers.flatMap traceProducts

/-- The number of trailing values after the pushed weights. -/
abbrev readCount : ℕ :=
  provider.kind.readCount

/-- **The number of column reads of the read plan.** After a binary product's advice count the
verifier draws one coefficient per column read: Xgf128's one increment read gives one coefficient,
and its three reflected values none.
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::column_claim` -/
def columnReads : ℕ :=
  provider.kind.plan.length

/-- The number of outputs: one pushed weight per trace product, then the trailing values. -/
def outputCount : ℕ :=
  provider.products.length + provider.readCount

/-- The coefficient of each trace product: its gather's entry of `alphas`. -/
def termAlphas (alphas : List F128) : List F128 :=
  (provider.gathers.zip alphas).flatMap fun ga => (traceProducts ga.1).map fun _ => ga.2

/-- The provider's true outputs at the common points: each trace product's pushed weight
$W(r_{\mathrm{bit}}, r_3)$, then its trailing values.
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::CycleGather::with_reflected`,
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs::BigintCycleValues` -/
def honestOutputs (data : bundle.Data) (bitPoint : Fin wordBits → F128)
    (cyclePoint : Fin logT → F128) : List F128 :=
  List.ofFn (fun term : Fin provider.products.length => multilinearAt cyclePoint
      (atBit logT bitPoint ((provider.products.get term).table.push
        (provider.products.get term).weight))) ++
    List.ofFn (provider.reads data bitPoint cyclePoint)

/-- The provider's terminal $\sum_j \alpha_j W_j S_j$ from its pending part and its reported
outputs: each reported pushed weight times its gather's coefficient and the source value
computed from the native openings and the reported trailing values. Missing outputs read as zero.
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::CycleGather::expected_final_claim` -/
def terminal (part : VirtualOperands.Part F128) (native : List F128) (outputs : List F128) :
    F128 :=
  ∑ term : Fin provider.products.length,
    (provider.termAlphas part.alphas).getD term 0 * outputs.getD term 0 *
      provider.sourceValue part.bitPoint native
        (fun read => outputs.getD (provider.products.length + read) 0) term

/-- **The provider contract on source values**: at the common points, with true native openings
and true trailing values, every trace product's source value is its source table at
$(r_{\mathrm{bit}}, r_3)$. Each provider proves it for itself. -/
def SourcesAgree (data : bundle.Data) (bitPoint : Fin wordBits → F128)
    (cyclePoint : Fin logT → F128) (native : List F128) : Prop :=
  ∀ term, provider.sourceValue bitPoint native (provider.reads data bitPoint cyclePoint) term =
    multilinearAt cyclePoint (atBit logT bitPoint ((provider.products.get term).source data))

/-- The source of each trace product: its gather's fixed source. -/
def termSources : List CycleSource :=
  (provider.gathers.zip provider.kind.sources).flatMap fun gs =>
    (traceProducts gs.1).map fun _ => gs.2

/-- The trailing values indexed from zero, zero past the end. -/
def readAt (reads : Fin provider.readCount → F128) (index : ℕ) : F128 :=
  if h : index < provider.readCount then reads ⟨index, h⟩ else 0

/-- **A provider with fixed sources**: its gathers push the fixed number of trace products of
its kind, and each trace product's source value is its gather's fixed source, computed from the
native openings in their expanded order and the trailing values.
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::CycleGather::with_reflected`,
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs::RegisteredBigint::cycle_member` -/
def Fixed (load store : Bool) : Prop :=
  provider.gathers.map (fun g => (traceProducts g).length) = provider.kind.traceCounts ∧
    ∀ bitPoint native reads term, provider.sourceValue bitPoint native reads term =
      ((provider.termSources[term.val]?).map
        (CycleSource.value (Integer.Bridge.GatherSources.ofExpanded load store native)
          (provider.readAt reads) bitPoint)).getD 0

end Provider

/-! ### The joined member -/

/-- **The joined parts**: each joining provider with its part of the pending split, in the order
M, binary products, Xbigint, scalar crossings.
`crates/binary-jolt-verifier/src/verifier/bigint.rs::JoinedCycle` -/
abbrev Joined (bundle : OracleBundle) (logT : ℕ) : Type :=
  List (Provider bundle logT × VirtualOperands.Part F128)

/-- A term of the join: a trace product with its gather's coefficient and its part's word-bit
point. -/
structure JoinTerm (bundle : OracleBundle) where
  /-- The coefficient of the product's gather. -/
  alpha : F128
  /-- The word-bit point of the product's part. -/
  bitPoint : Fin wordBits → F128
  /-- The trace product. -/
  product : Product bundle

/-- All terms of the join, part after part and gather after gather. -/
def joinTerms {logT : ℕ} (joined : Joined bundle logT) : List (JoinTerm bundle) :=
  joined.flatMap fun pair => (pair.1.gathers.zip pair.2.alphas).flatMap fun ga =>
    (traceProducts ga.1).map fun p => ⟨ga.2, pair.2.bitPoint, p⟩

/-- **The joined input claim**: the sum of the parts' residual shares. Rust gives the whole trace
residual to one part and zero to the others.
`crates/binary-jolt-verifier/src/verifier/bigint.rs::JoinedCycle`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::Pending::claim` -/
def claimValue {logT : ℕ} (joined : Joined bundle logT) : F128 :=
  (joined.map fun pair => pair.2.residual).sum

/-- **The join summand** over the cycle variables:
$\sum_j \alpha_j\, \tilde W_j(r_{\mathrm{bit}}, X)\, \tilde S_j(r_{\mathrm{bit}}, X)$ over all
terms. -/
def joinSummand (logT : ℕ) (joined : Joined bundle logT) (data : bundle.Data) :
    MvPolynomial (Fin logT) F128 :=
  ((joinTerms joined).map fun term =>
    MvPolynomial.C term.alpha * productPolynomial logT term.bitPoint term.product data).sum

/-- The join summand cut to degree two per variable, which it never exceeds. -/
def joinPolynomial (logT : ℕ) (joined : Joined bundle logT) (data : bundle.Data) :
    MvPolynomial (Fin logT) F128 :=
  boundedPolynomial 2 (joinSummand logT joined data)

/-- The number of output claims of the join: each provider's outputs, part after part. -/
def outputCount {logT : ℕ} (joined : Joined bundle logT) : ℕ :=
  (joined.map fun pair => pair.1.outputCount).sum

/-- The joined member runs over the cycle variables at degree two, sends the providers' outputs
and does not defer.
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::CYCLE_DEGREE` -/
def joinShape {logT : ℕ} (joined : Joined bundle logT) : Hosted.MemberShape where
  windowLength := logT
  degrees := fun _ => 2
  degrees_pos := fun _ => by decide
  outputCount := outputCount joined
  defers := false

/-- The true outputs of the join, part after part, each at its part's word-bit point. -/
def honestOutputs {logT : ℕ} (joined : Joined bundle logT) (data : bundle.Data)
    (cyclePoint : Fin logT → F128) : List F128 :=
  joined.flatMap fun pair => pair.1.honestOutputs data pair.2.bitPoint cyclePoint

/-- The terminal of the join: each provider reads its own block of the reported outputs, in part
order. -/
def terminalFrom {logT : ℕ} (native : List F128) : Joined bundle logT → List F128 → F128
  | [], _ => 0
  | pair :: rest, outputs => pair.1.terminal pair.2 native (outputs.take pair.1.outputCount) +
      terminalFrom native rest (outputs.drop pair.1.outputCount)

/-- **The joined member**: the join polynomial, the providers' outputs, and the terminal that
reads the native openings of the host and the member's own outputs.
`crates/binary-jolt-verifier/src/verifier/bigint.rs::JoinedCycle` -/
def joinMember {logT : ℕ} (joined : Joined bundle logT) :
    Hosted.HostedMember bundle (joinShape joined) where
  summand := joinPolynomial logT joined
  degreeOf_summand_le := fun data round =>
    degreeOf_boundedPolynomial_le 2 (joinSummand logT joined data) round
  outputs := fun data point index => (honestOutputs joined data point).getD index 0
  expectedFinalClaim := fun host =>
    terminalFrom host.nativeValues joined (List.ofFn host.ownOutputs)

/-- **The native interface of the join** in a host with native part `native`: the native window
runs the $\log T$ cycle rounds, and at every native point every provider's source values with
the reported native values are its source tables there. Rust checks that the joined member ends
at the native point $r_3$.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` -/
def NativeInterface {shape : Hosted.NativeShape} (native : Hosted.NativePart bundle shape)
    {logT : ℕ} (joined : Joined bundle logT) : Prop :=
  ∃ hRounds : shape.rounds = logT, ∀ data point, ∀ pair ∈ joined,
    pair.1.SourcesAgree data pair.2.bitPoint (point ∘ Fin.cast hRounds.symm)
      (List.ofFn (native.values data point))

/-- **The join as a router cycle member**: the same products as `joinSummand`, as a sum of
products of three tables (the constant $\alpha_j$, the restricted pushed weight and the
restricted source), with a leading zero product so that every term count fits
`Memory.Read.productSumSummand`. Its degree is at most three, within the router's five.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` -/
def joinCycleMember (admitted : Verifier.Admitted) (joined : Joined bundle admitted.logT) :
    CycleMember admitted bundle :=
  let summand := Memory.Read.productSumSummand admitted.logT bundle (joinTerms joined).length
    fun data => Fin.cons (fun _ _ => 0) fun index =>
      let term := (joinTerms joined).get index
      ![fun _ => term.alpha,
        fun vertex => atBit admitted.logT term.bitPoint
          (term.product.table.push term.product.weight) (finFunctionFinEquiv vertex),
        fun vertex => atBit admitted.logT term.bitPoint (term.product.source data)
          (finFunctionFinEquiv vertex)]
  { poly := fun fixed data => (summand.poly fixed data).val
    degreeOf_le := fun fixed data index =>
      ((summand.poly fixed data).property index).trans (by decide : 3 ≤ 5)
    partialEvalFirst_poly := fun fixed data challenge =>
      (summand.poly_fix challenge fixed data).symm }

/-! ### The registered providers and the split -/

/-! ### The slot batch's output -/

/-- The native part of the slot batch's output: its input and slot claims, whether or not a
prefix ran.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def slotOutput {domain : Slots.TraceDomain} {exit : VirtualOperands.ExitShape} :
    (gathers : List (RoutedGather bundle)) →
      Slots.Virtual.ConfiguredOutput domain exit gathers → Slots.Output domain
  | [], output => output
  | _ :: _, output => output.toOutput

/-- The prefix output, present exactly when some gather is registered. Without one Rust runs no
prefix.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::Pending::split` -/
def prefixOf {domain : Slots.TraceDomain} {exit : VirtualOperands.ExitShape} :
    (gathers : List (RoutedGather bundle)) →
      Slots.Virtual.ConfiguredOutput domain exit gathers → Option (VirtualOutput domain exit)
  | [], _ => none
  | _ :: _, output => some output

/-- **The router cycle input of a slot output**: the outer cycle point, the seventeen slot
coordinates and the five folds in member order.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::from_upstream` -/
def cycleInput (admitted : Verifier.Admitted) (output : Slots.Output ⟨admitted.logT⟩) :
    Cycles.Input admitted :=
  ⟨output.input.cyclePoint, output.claims.slotPoint,
    output.claims.folds ∘ memberCatalogueRouter⟩

/-- **An admitted Keccak flag family** with a port link: its number of flavours, the number of
register-rooted ports its flavours use and the record dimension $e_P - 1$ of its link point.
`crates/binary-jolt-verifier/src/claims/router_cycle/ports.rs::FlagLink`,
`crates/binary-jolt-verifier/src/stages/router/cycles/ports.rs::PortLinks::new` -/
structure FlagFamily where
  /-- The number of flavours, every flavour the family's kind admits. -/
  flavours : ℕ
  /-- The number of distinct port registers, `FlagLink::ports`. -/
  ports : ℕ
  /-- The record dimension of the link point $r_{\mathrm{link},P}$. -/
  recordBits : ℕ

/-- **An admitted Xbigint class** with its port tiles. The ideal admission admits only classes
with port tiles; Rust rejects a class without them when it decodes the class's pushed weights.
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs::class_pushed_count`,
`crates/binary-jolt-verifier/src/bitz/bridge/bigint_record.rs::BigintRecordReduction::prepare`,
`crates/binary-jolt-verifier/src/claims/router_cycle/ports.rs::ClassLink` -/
structure BigintClass where
  /-- The record dimension of the class's reserved table, which its record point has. -/
  logRecords : ℕ
  /-- The digit widths of the class's affine pointer. -/
  widths : List ℕ
  /-- The number of port registers the class uses, `ClassLink::registers`. -/
  registers : ℕ
  /-- The record dimension $m_c$ of the class's link point $r_{\mathrm{link},c}$. -/
  linkBits : ℕ

/-- **The mirror coefficients of a class's pointer**: one per digit, and a second one for each
digit wider than one bit, which an affine pointer mirrors.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::MirrorCoefficients::affine_draws` -/
def BigintClass.mirrorDraws (c : BigintClass) : ℕ :=
  (c.widths.map fun width => if width = 1 then 1 else 2).sum

/-- **One occupied family at value registration.** The same value check supplies the trace
and both old-word terms. The three coefficients precede the common slot coefficient and the
post-cycle trace coefficient.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
structure CrossingGather (bundle : OracleBundle) where
  /-- Load or store, which fixes the trace source and the output dimension. -/
  family : Straddle.Family
  /-- Public tile census and record geometry. -/
  shape : Straddle.ValueShape family
  /-- Live records fit in the allocated table. -/
  valid : shape.Valid
  /-- The record and bit challenges of the value check. -/
  recordPoint : Fin shape.logRecords → F128
  /-- The output-bit challenge. -/
  theta : Fin family.valueBits → F128
  /-- The values sent before drawing the gather coefficients. -/
  sent : Straddle.ValueFields F128
  /-- A successful value check, including the store increment exactly for stores. -/
  accepted : ∃ values, Straddle.readValues family values = some sent
  /-- The trace, low and high gather coefficients, in that order. -/
  coefficients : Fin 3 → F128
  /-- The cycle pointer of each record. -/
  pointer : ℕ → ℕ
  /-- The native trace tables. -/
  sources : bundle.Data → VirtualOperands.SourceId → Weight F128
  /-- The old words of the two lanes. -/
  ramSources : Slots.Virtual.RamSources bundle

namespace CrossingGather

variable (c : CrossingGather bundle)

/-- All three terms use the same record table. -/
def table : RecordTable := ⟨c.shape.logRecords, c.shape.census.live, c.pointer⟩

/-- The registered trace share. -/
def value : F128 := c.coefficients 0 * c.sent.trace

/-- The trace term of the value identity, scaled at registration. -/
def weight : Weight F128 := fun r b => c.coefficients 0 *
  VirtualOperands.Omega.eval (Straddle.tileWeights c.family c.shape.census c.recordPoint
    c.theta .trace) r b

/-- A load reads RdOut and a store reads RdPreValue. -/
def source (data : bundle.Data) : Weight F128 := c.sources data c.family.valueSource

/-- The old-word term at one offset, scaled at registration. -/
def laneWeight (lane : Fin 2) : Weight F128 := fun r b =>
  c.coefficients (if lane = 0 then 1 else 2) *
    VirtualOperands.Omega.eval (Straddle.tileWeights c.family c.shape.census c.recordPoint
      c.theta (if lane = 0 then .low else .high)) r b

/-- The pre-state gather reads both offsets, including when either coefficient vanishes.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
def ram : RoutedGather bundle :=
  let provider := (Piop.Ports.PortId.ofStraddle c.family).familyIndex
  RoutedGather.ofRam .pre c.ramSources (c.coefficients 1 * c.sent.low + c.coefficients 2 * c.sent.high)
    [⟨provider, 0, c.table, c.laneWeight 0⟩, ⟨provider, 1, c.table, c.laneWeight 1⟩]

end CrossingGather

/-- The registered gather of a crossing: one trace product, pushed to the cycles. -/
def CrossingGather.gather (c : CrossingGather bundle) : RoutedGather bundle :=
  ⟨c.value, [⟨Route.trace, c.table, c.weight, c.source, .cycles⟩]⟩

/-- **The admitted families that shape the cycle batch**: M's reserved records, the binary tables,
the Keccak flag families, Xbigint's classes, the record dimension of each occupied crossing family
and the AP extension. Every other shape of the batch is a function of these.
`crates/binary-jolt-verifier/src/proof/router_cycle.rs::LinkPresence::of_families`,
`crates/binary-jolt-verifier/src/stages/router/cycles/ports.rs::PortLinks::new` -/
structure Families where
  /-- Whether M's records are reserved. -/
  integer : Bool
  /-- Whether the Xgf128 binary table is admitted. -/
  gf : Bool
  /-- Whether the Zbc binary table is admitted. -/
  clmul : Bool
  /-- The Keccak flag families, in key order. -/
  flags : List FlagFamily
  /-- Xbigint's classes in placement order, empty without Xbigint. -/
  classes : List BigintClass
  /-- The record dimension of the straddle load family, when occupied. -/
  load : Option ℕ
  /-- The record dimension of the straddle store family, when occupied. -/
  store : Option ℕ
  /-- Whether the configuration has the AP extension, which opens the exit cell. -/
  exit : Bool

namespace Families

variable (families : Families)

/-- **Whether `router.cycles` opens Advice**: with a binary table, M, a bigint class or a flag
family.
`crates/binary-jolt-verifier/src/proof/router_cycle.rs::LinkPresence::advice` -/
def advice : Bool :=
  families.gf || families.clmul || families.integer || !families.classes.isEmpty ||
    !families.flags.isEmpty

/-- The kinds of the binary products, Xgf128 then Zbc. -/
def binaryKinds : List ProviderKind :=
  (if families.gf then [.gf] else []) ++ if families.clmul then [.clmul] else []

/-- **Xbigint's kind**: registered exactly when some class is admitted, with one coverage count
per class. Rust skips registration with no class.
`crates/binary-jolt-verifier/src/statement/bigint.rs::FamilyDescriptor::has_bigint_classes` -/
def bigintKind : Option ProviderKind :=
  if families.classes.isEmpty then none else some (.bigint families.classes.length)

/-- The number of occupied crossing families, load then store. -/
def crossingCount : ℕ :=
  families.load.isSome.toNat + families.store.isSome.toNat

/-- **The port link groups in draw order**: per flag family a coefficient vector of its ports
plus three and then its link point, and per class its link point and then a coefficient vector
of its registers plus one.
`crates/binary-jolt-verifier/src/stages/router/cycles/ports.rs::PortLinks::push_groups` -/
def portGroups : List ℕ :=
  families.flags.flatMap (fun f => [f.ports + 3, f.recordBits]) ++
    families.classes.flatMap fun c => [c.linkBits, c.registers + 1]

/-- **The port exit of the slot prefix**: one increment per Keccak flag family and per class,
and the memory target when one of them or a crossing family is present.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_router`,
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def exitShape : VirtualOperands.ExitShape :=
  .slots (families.flags.length + families.classes.length)
    (families.load.isSome || families.store.isSome)

end Families

/-- **The providers registered in the slot prefix**, as the admitted families fix them. M, each
binary product, Xbigint and the scalar crossings join the cycle batch. Keccak's gathers and the RAM
gather of each occupied crossing family reach the port fields only, so they have no trace product.
Each crossing family registers a trace gather, part of the scalar provider, and then a RAM gather.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::RouterSession` -/
structure Registered (bundle : OracleBundle) (logT : ℕ) (families : Families) where
  /-- M, when coverage is registered. -/
  integer : Option (Provider bundle logT)
  /-- M is registered exactly when its records are reserved. -/
  integer_present : integer.isSome = families.integer
  /-- M reads the plan of its sources. -/
  integer_kind : ∀ p ∈ integer, ∃ plan, p.kind = .integer plan
  /-- The occupied binary products, Xgf128 then Zbc. -/
  products : List (Provider bundle logT)
  /-- One binary product per admitted binary table. -/
  products_kind : products.map Provider.kind = families.binaryKinds
  /-- Xbigint, when registered. -/
  bigint : Option (Provider bundle logT)
  /-- Xbigint is registered exactly when a class is admitted, with one coverage count per
  class. -/
  bigint_kind : bigint.map Provider.kind = families.bigintKind
  /-- Each binary product and Xbigint registers the fixed sources of its kind. -/
  fixed : ∀ p ∈ products ++ bigint.toList, p.Fixed families.load.isSome families.store.isSome
  /-- **Xbigint's pushed weights belong to the classes in order**: the `i`-th `Advice` and `Imm`
  trace products are on class `i`'s record table. Rust also requires each weight's word offset to
  be zero; a `Product` pushes its weight at offset zero, so the model has no offset.
  `crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs::RegisteredBigint::prepare` -/
  bigint_classes : ∀ p ∈ bigint,
    p.products.map (·.table.logRecords) = (families.classes ++ families.classes).map (·.logRecords)
  /-- Keccak's gathers. -/
  hash : List (RoutedGather bundle)
  /-- **Keccak registers its two RAM gathers** exactly when a flag family is admitted.
  `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_router` -/
  hash_length : hash.length = if families.flags.isEmpty then 0 else 2
  /-- The trace gather of the straddle load family. -/
  load : Option (CrossingGather bundle)
  /-- The trace gather of the straddle store family. -/
  store : Option (CrossingGather bundle)
  /-- A load gather is registered exactly when the load family is occupied, on its records. -/
  load_records : load.map (·.table.logRecords) = families.load
  /-- A store gather is registered exactly when the store family is occupied, on its records. -/
  store_records : store.map (·.table.logRecords) = families.store
  /-- Only a load registration can supply the load term. -/
  load_kind : ∀ c ∈ load, c.family = .load
  /-- Only a store registration can supply the store term. -/
  store_kind : ∀ c ∈ store, c.family = .store
  /-- Keccak's two RAM gathers contribute no trace terms. -/
  hash_offTrace : ∀ g ∈ hash, traceProducts g = []

/-- **A crossing family's source value from the native openings**, in their expanded order. A
store reads $\mathrm{Rd}$ before the cycle. A load reads $\mathrm{Rd}$ before the cycle plus the
native increment, which an occupied load opens just before the last three cells KeyKind, Branch
and ShouldBranch. Its position from the end does not depend on whether Advice is opened, so the
host's own cells fix it.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::native_claim`,
`crates/binary-jolt-verifier/src/proof/router_cycle/stream.rs::CycleInputs::read_native` -/
def crossingSource (native : List F128) (isLoad : Bool) : F128 :=
  if isLoad then native.getD 2 0 + native.getD (native.length - 4) 0
  else native.getD 2 0

/-- **The scalar crossings as a provider**: one trace gather per occupied family, load first, and
no column reads, since every source already has a native opening.
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::straddle`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` -/
def crossingProvider {logT : ℕ} (load store : Option (CrossingGather bundle)) :
    Provider bundle logT where
  kind := .crossing
  gathers := (load.toList ++ store.toList).map CrossingGather.gather
  reads _ _ _ := nofun
  sourceValue _ native _ term :=
    (((load.toList.map fun _ => true) ++ store.toList.map fun _ => false)[term.val]?).elim 0
      (crossingSource native)
  onCycles p hp := by
    obtain ⟨_, hGather, hp⟩ := List.mem_flatMap.mp hp
    obtain ⟨_, -, rfl⟩ := List.mem_map.mp hGather
    obtain rfl := List.mem_singleton.mp (List.mem_filter.mp hp).1
    rfl

/-- The scalar provider of the occupied crossing families, none when no family is occupied. -/
def crossingScalar {logT : ℕ} :
    Option (CrossingGather bundle) → Option (CrossingGather bundle) →
      Option (Provider bundle logT)
  | none, none => none
  | load, store => some (crossingProvider load store)

namespace Registered

variable {logT : ℕ} {families : Families} (r : Registered bundle logT families)

/-- The scalar crossings, one trace gather per occupied crossing family. -/
def scalar : Option (Provider bundle logT) :=
  crossingScalar r.load r.store

/-- The trace gathers of the occupied crossing families, load first. -/
def crossings : List (CrossingGather bundle) :=
  r.load.toList ++ r.store.toList

/-- The RAM gathers come from the very same registrations as the scalar trace products. -/
def ram : List (RoutedGather bundle) := r.crossings.map CrossingGather.ram

/-- The number of gathers of an optional provider. -/
def countOf (provider : Option (Provider bundle logT)) : ℕ :=
  (provider.map fun p => p.gathers.length).getD 0

/-- The providers that join the cycle batch, in join order. -/
def joinProviders : List (Provider bundle logT) :=
  r.integer.toList ++ r.products ++ r.bigint.toList ++ r.scalar.toList

/-- Whether some provider joins: without one Rust hosts no joined member.
`crates/binary-jolt-verifier/src/verifier/bigint.rs::JoinedCycle::new` -/
def joins : Bool :=
  !r.joinProviders.isEmpty

/-- The number of outputs of the joined member. -/
def outputCount : ℕ :=
  (r.joinProviders.map Provider.outputCount).sum

/-- The true outputs of the joined member at a word-bit point and a cycle point. -/
def honestOutputs (data : bundle.Data) (bitPoint : Fin wordBits → F128)
    (cyclePoint : Fin logT → F128) : List F128 :=
  r.joinProviders.flatMap fun p => p.honestOutputs data bitPoint cyclePoint

/-- **The gathers of the slot prefix**, in the order of its coefficient vector: M, the binary
products, Xbigint, Keccak, then the trace and RAM gathers of each occupied crossing family.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::Pending::split` -/
def gathers : List (RoutedGather bundle) :=
  (r.integer.toList ++ r.products ++ r.bigint.toList).flatMap Provider.gathers ++ r.hash ++
    ((r.scalar.toList.flatMap Provider.gathers).zip r.ram).flatMap fun tm => [tm.1, tm.2]

/-- The gather counts that the split reads. -/
def providers : Providers :=
  ⟨countOf r.integer, r.products.map fun p => p.gathers.length, countOf r.bigint, r.hash.length,
    countOf r.scalar⟩

/-- Pair an optional provider with its optional part. A provider without a part, or a part
without a provider, fails.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::Pending::check_gathers` -/
def pairPart (provider : Option (Provider bundle logT))
    (part : Option (VirtualOperands.Part F128)) : Option (Joined bundle logT) :=
  match provider, part with
  | some p, some q => some [(p, q)]
  | none, none => some []
  | _, _ => none

/-- **Pair the joining providers with the parts of a split.** It fails when M or Xbigint has no
part, as `Pending::check_gathers` does, or when the number of binary parts differs from the
number of products. Keccak's part does not join.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` -/
def join (s : Split F128) : Option (Joined bundle logT) := do
  let integer ← pairPart r.integer s.integer
  let products ← if r.products.length = s.products.length then
    some (r.products.zip s.products) else none
  let bigint ← pairPart r.bigint s.bigint
  let scalar ← pairPart r.scalar s.scalar
  pure (integer ++ products ++ bigint ++ scalar)

/-- **The joined parts of a pending claim**: the split of the claim among the providers, then the
pairing of the joining providers with their parts. `none` is Rust's `ProofShape` rejection.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::Pending::split`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` -/
def split (pending : PendingClaim F128) (exit : PortExit F128) : Option (Joined bundle logT) :=
  (r.providers.split pending exit).bind r.join

/-- The joined parts of a slot prefix output: its pending claim and its port exit.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::PendingCycleClaim` -/
def ofOutput {domain : Slots.TraceDomain} {exit : VirtualOperands.ExitShape}
    (output : VirtualOutput domain exit) : Option (Joined bundle logT) :=
  r.split output.pending output.portExit

/-- **Whether the slot batch's output splits.** With gathers, the prefix's pending claim must
split among the providers. Without gathers there is no prefix and no pending claim, so M and
Xbigint, which need a part, cannot be registered. A failure is Rust's `ProofShape` rejection.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::Pending::split`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::Pending::check_gathers` -/
def splits {domain : Slots.TraceDomain} {exit : VirtualOperands.ExitShape}
    (output : Slots.Virtual.ConfiguredOutput domain exit r.gathers) : Bool :=
  match prefixOf r.gathers output with
  | none => r.integer.isNone && r.bigint.isNone
  | some slotPrefix => (r.ofOutput slotPrefix).isSome

/-- The joined parts of the slot batch's output, none without a prefix or when the split fails,
which the verifier has already rejected. -/
def joinedOf {domain : Slots.TraceDomain} {exit : VirtualOperands.ExitShape}
    (output : Slots.Virtual.ConfiguredOutput domain exit r.gathers) : Joined bundle logT :=
  match prefixOf r.gathers output with
  | none => []
  | some slotPrefix => (r.ofOutput slotPrefix).getD []

/-- **Whether Xbigint's registered weights fit its placement**: two pushed weights per class,
Advice then Imm. Its kind already fixes one increment read and one coverage count per class, and
`Registered.fixed` makes it hold. Without Xbigint there is nothing to fit.
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs::BigintCycleValues::from_fields` -/
def bigintFits : Bool :=
  match r.bigint with
  | none => true
  | some bigint => bigint.products.length == 2 * families.classes.length

/-- **Xbigint's decoded cycle values**: the pushed weights, the increment and one coverage count
per class.
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs::BigintCycleValues` -/
structure BigintCycle where
  /-- The pushed weights, Advice then Imm for each class. -/
  pushed : List F128
  /-- The increment read. -/
  inc : F128
  /-- The coverage count of each class. -/
  coverage : List F128

/-- **Xbigint's block of the joined outputs, decoded**, none without Xbigint. The block follows
M's and the binary products' outputs.
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs::BigintCycleValues::from_fields` -/
def bigintCycle (values : List F128) : Option BigintCycle :=
  r.bigint.map fun bigint =>
    let start := ((r.integer.toList ++ r.products).map Provider.outputCount).sum
    let block := (values.drop start).take bigint.outputCount
    ⟨block.take bigint.products.length, block.getD bigint.products.length 0,
      block.drop (bigint.products.length + 1)⟩

/-- **Xbigint's class coverage counts in the joined outputs**, summed, zero without Xbigint. Every
admitted class has port tiles, so every count is a term of the coverage equation.
`crates/binary-jolt-verifier/src/bitz/bridge/bigint/link.rs::BigintCycleValues::class_counts`,
`crates/binary-jolt-verifier/src/stages/router/cycles/ports/coverage.rs::check_port_advice_coverage` -/
def classCounts (values : List F128) : F128 :=
  ((r.bigintCycle values).map fun cycle => cycle.coverage.sum).getD 0

/-- **The draws of Xbigint's record preparation**, none without Xbigint: one coefficient per
pushed weight, then for each class the coverage coefficient, the record point and the mirror
coefficients. No prover message falls between them, so they form one uniform vector.
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs::RegisteredBigint::prepare`,
`crates/binary-jolt-verifier/src/bitz/bridge/bigint_record.rs::BigintRecordReduction::prepare` -/
def bigintDrawCount : Option ℕ :=
  r.bigint.map fun _ => 2 * families.classes.length +
    (families.classes.map fun c => 1 + c.logRecords + c.mirrorDraws).sum

/-- The crossings' pushed weights in the joined outputs, one per occupied crossing family, after
the other providers' outputs. -/
def crossingWeights (values : List F128) : List F128 :=
  let start := ((r.integer.toList ++ r.products ++ r.bigint.toList).map Provider.outputCount).sum
  (values.drop start).take r.crossings.length

end Registered

/-- The admitted families of a crossing-only batch: only the occupied crossing families, with the
record dimensions of their gathers. -/
def Families.crossingOnly (load store : Option (CrossingGather bundle)) : Families :=
  ⟨false, false, false, [], [], load.map (·.table.logRecords), store.map (·.table.logRecords),
    false⟩

/-- **The crossing-only providers**: the scalar crossings alone join, without M, binary products,
Xbigint or Keccak. Each occupied family has its trace gather and its RAM gather.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` -/
def Registered.crossingOnly {logT : ℕ} (load store : Option (CrossingGather bundle))
    (hLoad : ∀ c ∈ load, c.family = .load)
    (hStore : ∀ c ∈ store, c.family = .store) :
    Registered bundle logT (Families.crossingOnly load store) where
  integer := none
  integer_present := rfl
  integer_kind := by simp
  products := []
  products_kind := rfl
  bigint := none
  bigint_kind := rfl
  fixed := by simp
  bigint_classes := by simp
  hash := []
  hash_length := rfl
  load := load
  store := store
  load_records := rfl
  store_records := rfl
  load_kind := hLoad
  store_kind := hStore
  hash_offTrace := by simp

/-! ### The epoch-1 link phase -/

/-- **The link groups of an epoch-1 cycle batch**: the lengths of the port link groups, the port
flag families and classes that send targets, and the record dimension $m$ of each occupied
crossing family. There is no binary link.
`crates/binary-jolt-verifier/src/hosting.rs::Hosting::link_groups` -/
structure CrossingLinks where
  /-- The length of each port link group, in draw order. -/
  portGroups : List ℕ
  /-- The number of port flag families. -/
  portFlags : ℕ
  /-- The number of port classes. -/
  portClasses : ℕ
  /-- The record dimension of the straddle load family, when occupied. -/
  load : Option ℕ
  /-- The record dimension of the straddle store family, when occupied. -/
  store : Option ℕ

/-- The draws of one occupied crossing family: the two coefficients $\alpha_K, \alpha_A$ and
the point $u_P$ of length $m$.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleDraws::draw_groups` -/
def crossingDraws (records : ℕ) : ℕ :=
  2 + records

/-- The number of link draws: the port groups, then each occupied crossing family, load first. -/
def CrossingLinks.drawCount (links : CrossingLinks) : ℕ :=
  links.portGroups.sum + ((links.load.toList ++ links.store.toList).map crossingDraws).sum

/-- Whether the batch has any link group. -/
def CrossingLinks.present (links : CrossingLinks) : Bool :=
  !links.portGroups.isEmpty || links.load.isSome || links.store.isSome

/-- **The epoch-1 link phase**: absent when there is no link group, and otherwise the port
draws followed by the crossing draws, with no binary link.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::draw_links` -/
def CrossingLinks.phase (links : CrossingLinks) : Option LinkPhase :=
  if links.present then
    some ⟨links.drawCount, false, false, links.portFlags, links.portClasses, links.load.isSome,
      links.store.isSome⟩
  else none

/-- **The link groups of the admitted families**: their port groups, one port link per flag
family and per Xbigint class, and the occupied crossing families with their record dimensions.
`crates/binary-jolt-verifier/src/hosting.rs::Hosting::link_groups` -/
def Families.links (families : Families) : CrossingLinks :=
  ⟨families.portGroups, families.flags.length, families.classes.length, families.load,
    families.store⟩

/-- The epoch-1 link phase of the admitted families. -/
abbrev Families.phase (families : Families) : Option LinkPhase :=
  families.links.phase

end BinaryJoltQed.Piop.Router.Cycles.Join
