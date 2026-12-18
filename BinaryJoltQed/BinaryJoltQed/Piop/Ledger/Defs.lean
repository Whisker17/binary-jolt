import BinaryJoltQed.Piop.Field
import BinaryJoltQed.Piop.Hosted.Defs.Summand
import BinaryJoltQed.Piop.Integer.Bridge.Defs.Coverage
import BinaryJoltQed.Piop.Integer.Bridge.Defs.Records
import BinaryJoltQed.Piop.Integer.Defs.PrimePlan
import BinaryJoltQed.Piop.Integer.Records.Defs.Selected
import BinaryJoltQed.Piop.Integer.Records.Defs.Sparse
import BinaryJoltQed.Piop.Ledger.Defs.ProtocolSpec
import BinaryJoltQed.Spec.Defs.Instance
import BinaryJoltQed.Verifier.Stages.Reduce.Cycles

/-!
# The protocol soundness ledger

The ledger charges the round-by-round soundness error one challenge phase at a time. A
*phase* normally consists of the challenges between two absorbs. Record preparation draws the
pointer certificate and column-read coefficients in one vector. Each phase has an identifier,
a name and a price. The ledger lists the phases of one execution in order. Their errors add up
to `binaryJoltError`, the bound that the paper calls
$\varepsilon_{\mathrm{PIOP}}$.

A phase over $\mathbb{F}_{2^{128}}$ with loss $\ell$ costs $\ell / 2^{128}$. The loss of a phase
that draws several challenge groups is the largest sum of group losses over the relations the
groups enter (`phaseLoss`, Rust's `grinding/phase.rs::loss`). A phase over the prime field
$\mathbb{F}_q$ costs $\ell \cdot (1/L_q + 2^{-320})$, where $L_q$ is a positive lower bound on
$q$: the wide draw gives each residue probability at most $1/q + 2^{-320}$. The phase that
samples the prime costs $B / P + 2^{-128}$, where $B$ bounds the number of bad primes and
$P$ is the published prime-count floor. Only the ideal sampler omits the composite term.

The ledger follows the verifier's order (`verifier.rs::verify_body`):
* the BitZ front, from the shape's BitZ plan: the arithmetic proof over $\mathbb{F}_q$, the
  exponent batch, and the sparse prologue of the bridge;
* Spartan's outer Sum-check, the membership and gather draws, the router's slot and cycle
  stages, the shared pointer certificate and column-read draw;
* the memory read, value and bytecode batches and the reduction of the cycle claims;
* the opening of the record columns.

The rounds of each base batch have the degrees of the tail-aligned merge of the batch's native
rounds with its hosted members (`Hosted.degreeSchedule`), one phase per round. Each phase that
Rust omits is absent from the list, so it costs nothing. The rows that sample WHIR queries belong
to the opening and are not in the ledger.

The declared capacities and selected BitZ plan determine the sparse members and port groups.
The record placement fixes the pointer degrees and the number of column rounds. Rebinding the
live counts preserves the ledger, even when every reserved class is empty.

## Main definitions

* `mirrorDrawCount`, `chunkStart`: the layout of the mirror pairs of a pointer.
* `Price`, `PhaseId`, `Phase`, `pathError`: a priced, addressable phase and the error of a list.
* `GroupKind`, `ChallengeGroup`, `phaseLoss`: challenge groups and the loss of a phase.
* `hostedDegrees`: the per-round degrees of a batch with hosted members.
* `BaseParameters`, `ReadGrouping`, `basePhases`, `basePathError`: the base path.
* `arithmeticPhases`, `exponentPhases`: the BitZ front, derived from the plan.
* `ScheduleInputs.ofShape`: the groups, bridge and hosted degrees of the selected geometry.
* `coveragePhaseId`, `recordPhaseId`: the phases of the bridge's ArkLib challenge nodes.
* `ledger`, `phasePrice`, `binaryJoltError`: the ledger of a shape, its price at each phase, and
  its sum.

## Main results

`Piop/Ledger/Statements.lean` states the closed form of the base path, the loss of the
`RamProtect` phase, the agreement with the prime and bridge errors, and uniqueness of phase IDs.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports

open scoped ENNReal
open Interactive Interaction PFunctor FreeM Verifier.Transcript

/-- The number of mirror draws of a pointer whose digits are certified as `mirrored` says: each
digit draws a padding weight $\beta''$, and a certified digit first draws a mirror weight
$\beta$.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::MirrorCoefficients::draws` -/
def mirrorDrawCount {chunks : ℕ} (mirrored : Fin chunks → Bool) : ℕ :=
  ∑ chunk, (1 + (mirrored chunk).toNat)

/-- The position of the first mirror draw of digit `chunk` among the mirror draws of its
pointer: the draws of the earlier digits come first.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::MirrorCoefficients::split` -/
def chunkStart {chunks : ℕ} (mirrored : Fin chunks → Bool) (chunk : Fin chunks) : ℕ :=
  ∑ earlier ∈ Finset.univ.filter (fun earlier : Fin chunks => earlier < chunk),
    (1 + (mirrored earlier).toNat)

end BinaryJoltQed.Piop.Reduce.Ports

namespace BinaryJoltQed.Piop.Ledger

open scoped ENNReal
open BF128Ghash
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Spec (BitzPlan Shape StraddleFamily)
open BinaryJoltQed.Piop.Integer.Records (Block SparseShape)
open Interactive Interaction PFunctor FreeM Verifier.Transcript
open BinaryJoltQed.Verifier (mClassCount)

/-! ### Prices -/

/-- The number of elements of $\mathbb{F}_{2^{128}}$, as an extended real. -/
def fieldSize : ℝ≥0∞ := Fintype.card ConcreteBF128Ghash

/-- The error of a challenge phase over $\mathbb{F}_{2^{128}}$ with loss `loss`: by the
Schwartz–Zippel lemma, a nonzero polynomial of degree `loss` vanishes at a uniform point with
probability at most $\mathrm{loss}/2^{128}$.
`crates/binary-jolt-verifier/src/grinding/phase.rs::loss` -/
def nodeError (loss : ℕ) : ℝ≥0∞ := loss / fieldSize

/-- The error of a challenge phase over the prime field $\mathbb{F}_q$ with loss `loss`:
$\mathrm{loss} \cdot (1/L_q + 2^{-320})$, with `lowerBound` the positive lower bound $L_q$ on
$q$. A challenge is a wide draw reduced mod $q$, so each residue has probability at most
$1/q + 2^{-320}$; this per-residue bound, not a distance from uniform, is what the
Schwartz–Zippel argument uses.
`crates/binary-jolt-verifier/src/grinding/coverage.rs::PhasePrice::PrimeField` -/
def primeNodeError (lowerBound : ℕ+) (loss : ℕ) : ℝ≥0∞ :=
  loss * Integer.wideDrawAtom lowerBound

/-- The price of one phase. -/
inductive Price
  /-- A phase over $\mathbb{F}_{2^{128}}$ with the given loss. -/
  | binary (loss : ℕ)
  /-- A phase over $\mathbb{F}_q$ with the given loss, for $q$ at least `lowerBound`. -/
  | prime (lowerBound : ℕ+) (loss : ℕ)
  /-- The sampled-prime draw. The largest row exponent and the interval index determine
  both the smallest candidate and the prime-count floor. The residual bound gives the number
  of bad primes.
  `crates/binary-jolt-verifier/src/bitz/plan/prime.rs::PrimeSource::projection_error_counts` -/
  | primeSample (rank : Fin 12) (choice : Fin 5) (logBound : ℕ)

/-- The ideal sampler charges only the probability of a prime dividing a nonzero residual.
All other draws have their usual prices.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::projection_prime_count` -/
def Price.idealError : Price → ℝ≥0∞
  | .binary loss => nodeError loss
  | .prime lowerBound loss => primeNodeError lowerBound loss
  | .primeSample rank choice logBound =>
    (Integer.primeFactorCap (Integer.modulusLowAt rank choice) logBound : ℝ≥0∞) /
      Integer.publishedPrimeCountFloor rank choice

/-- The actual sampler can also accept a composite. Its 4096 candidates and 70 strong tests
per candidate contribute at most $4096 \cdot 4^{-70} = 2^{-128}$ once at the prime draw.
Aborting affects completeness only.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::PrimeSource` -/
def Price.error (price : Price) : ℝ≥0∞ :=
  match price with
  | .primeSample .. => price.idealError + ((2 : ℝ≥0∞) ^ 128)⁻¹
  | _ => price.idealError

/-! ### Phases -/

/-- The batches of the ledger, in verifier order. -/
inductive Batch
  /-- The BitZ arithmetic proof over $\mathbb{F}_q$. -/
  | bitzArithmetic
  /-- The column and slot points and the claim-table combination of the BitZ exponent batch. -/
  | bitzExponent
  /-- The layers of the BitZ exponent batch. -/
  | bitzExponentLayer
  /-- The sparse prologue of the bridge. -/
  | sparsePrologue
  /-- Spartan's outer Sum-check. -/
  | spartanOuter
  /-- The membership phase of the bridge. -/
  | membership
  /-- The coefficients that combine the endpoint and membership claims by source. -/
  | gather
  /-- The slot stage of the router. -/
  | routerSlots
  /-- The cycle stage of the router. -/
  | routerCycles
  /-- The pointer certificate of the bridge. -/
  | pointerCertificate
  /-- The extra read charge used only in the split upper bound. -/
  | columnReads
  /-- The memory-read batch. -/
  | memoryRead
  /-- The memory value batch. -/
  | memoryValue
  /-- The bytecode batch. -/
  | memoryBytecode
  /-- The reduction of the cycle claims. -/
  | reduceCycles
  /-- The opening of the record columns. -/
  | openColumns
  deriving DecidableEq, Repr

/-- The position of a phase in its batch and layer: the `index`-th draw outside the Sum-check
rounds, or round `index`. -/
inductive Position
  /-- A draw outside the rounds. -/
  | draw (index : ℕ)
  /-- A Sum-check round. -/
  | round (index : ℕ)
  deriving DecidableEq, Repr

/-- The identifier of a phase: its batch, its layer (the exponent layer, or the outer and inner
parts of the arithmetic proof, and 0 elsewhere) and its position. A composer maps each
challenge round of the protocol to one identifier. -/
structure PhaseId where
  /-- The batch. -/
  batch : Batch
  /-- The layer in the batch. -/
  layer : ℕ
  /-- The position in the layer. -/
  position : Position
  deriving DecidableEq, Repr

/-- A draw before it is placed: a name for the challenges, as Rust's batches and sites name
them, and the price. -/
structure Draw where
  /-- The name of the challenges. -/
  name : String
  /-- The price. -/
  price : Price

/-- A challenge phase of the ledger: its identifier, its name and its price. -/
structure Phase where
  /-- The identifier. -/
  id : PhaseId
  /-- The name of the challenges. -/
  name : String
  /-- The price. -/
  price : Price

/-- The error of a phase. -/
def Phase.error (phase : Phase) : ℝ≥0∞ := phase.price.error

/-- The error of a list of phases: the sum of their errors. -/
def pathError (phases : List Phase) : ℝ≥0∞ := (phases.map Phase.error).sum

/-- A draw over $\mathbb{F}_{2^{128}}$. -/
def binaryDraw (name : String) (loss : ℕ) : Draw := ⟨name, .binary loss⟩

/-- The draws `draws` of a batch and layer, at draw positions from `start` on. -/
def drawPhases (batch : Batch) (layer : ℕ) (draws : List Draw) (start : ℕ := 0) : List Phase :=
  (draws.zipIdx start).map fun (draw, index) =>
    ⟨⟨batch, layer, .draw index⟩, draw.name, draw.price⟩

/-- The Sum-check rounds of a batch and layer with prices `prices`, one phase per round. -/
def roundPhases (batch : Batch) (layer : ℕ) (name : String) (prices : List Price) :
    List Phase :=
  prices.zipIdx.map fun (price, index) => ⟨⟨batch, layer, .round index⟩, name, price⟩

/-! ### Hosted rounds -/

/-- The per-round degrees of a batch with `rounds` native rounds of degree `degree` and hosted
members with per-round degrees `members`. As in `Hosted.degreeSchedule`, each round takes the
largest padded degree. The ledger also prices schedules before admission, when the native window
may be empty or a degree may be zero, so it uses `Hosted.paddedDegree` on the raw windows.
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostSchedule::new` -/
def hostedDegrees (rounds degree : ℕ) (members : List (List ℕ)) : List ℕ :=
  let total := members.foldr (fun degrees longest => max degrees.length longest) rounds
  List.ofFn fun round : Fin total =>
    members.foldr (fun degrees current =>
      max (Hosted.paddedDegree total degrees.length degrees.get round) current)
      (Hosted.paddedDegree total rounds (fun _ => degree) round)

/-- The hosted rounds of a batch over $\mathbb{F}_{2^{128}}$, one phase per round. -/
def hostedRoundPhases (batch : Batch) (name : String) (rounds degree : ℕ)
    (members : List (List ℕ)) : List Phase :=
  roundPhases batch 0 name ((hostedDegrees rounds degree members).map .binary)

/-! ### Challenge groups -/

/-- How a challenge group's values enter its relations, which fixes the group's loss.
`crates/binary-jolt-verifier/src/grinding/phase.rs::GroupKind` -/
inductive GroupKind
  /-- A point of `len` coordinates at which a multilinear identity is tested; loss `len`. -/
  | point (len : ℕ)
  /-- A point used by two error events; loss `2 * len`. -/
  | doublePoint (len : ℕ)
  /-- `len` coefficients that enter the relation linearly and jointly; loss 1. -/
  | linear (len : ℕ)
  /-- One $\gamma$ whose powers weight `degree + 1` claims; loss `degree`. -/
  | powers (degree : ℕ)
  /-- A commitment column point of `len` coordinates; loss 1. -/
  | columnPoint (len : ℕ)

/-- The number of field elements a group draws. -/
def GroupKind.len : GroupKind → ℕ
  | .point len | .doublePoint len | .linear len | .columnPoint len => len
  | .powers _ => 1

/-- The Schwartz–Zippel loss of a group alone. -/
def GroupKind.loss : GroupKind → ℕ
  | .point len => len
  | .doublePoint len => 2 * len
  | .powers degree => degree
  | .linear _ | .columnPoint _ => 1

/-- A challenge group: its kind and the relation tags its values enter.
`crates/binary-jolt-verifier/src/grinding/phase.rs::ChallengeGroup` -/
structure ChallengeGroup where
  /-- The kind of the group. -/
  kind : GroupKind
  /-- The relation tags the group's values enter. -/
  relations : List ℕ

/-- The group of kind `kind` entering relation `relation`, or nothing when it draws no element,
as `PhaseGroups::push` leaves empty groups out.
`crates/binary-jolt-verifier/src/grinding/phase.rs::PhaseGroups::push` -/
def group (kind : GroupKind) (relation : ℕ) : List ChallengeGroup :=
  if kind.len = 0 then [] else [⟨kind, [relation]⟩]

/-- The relation tag as Rust's relation set stores it: tags from 63 up share the top bit 63.
`crates/binary-jolt-verifier/src/grinding/phase.rs::RelationSet::of` -/
def relationBit (tag : ℕ) : ℕ := min tag 63

/-- The loss of a phase drawing `groups`: the largest sum of group losses for any relation, and
1 for a phase without groups. Relations are compared after `relationBit`, so tags from 63 up are
one relation, which can only raise the loss.
`crates/binary-jolt-verifier/src/grinding/phase.rs::loss` -/
def phaseLoss (groups : List ChallengeGroup) : ℕ :=
  let bits := (groups.flatMap fun g => g.relations.map relationBit).dedup
  if bits.isEmpty then 1
  else (bits.map fun bit =>
    ((groups.filter fun g => bit ∈ g.relations.map relationBit).map (·.kind.loss)).sum).foldr
      max 0

/-- The draw of `groups`, priced by `phaseLoss`. -/
def groupDraw (name : String) (groups : List ChallengeGroup) : Draw :=
  binaryDraw name (phaseLoss groups)

/-- The groups of the `RamProtect` phase under a port plan: the address $q$ over the $a$ RAM
coordinates when a writer is occupied, $\gamma$, then `folds` read folds. The address and the
coefficients share relation 0 when a writer is present, so the loss is then at least $a + 1$.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::groups` -/
def ramProtectGroups (writer : Bool) (logKRam folds : ℕ) : List ChallengeGroup :=
  (if writer then group (.point logKRam) 0 else []) ++ group (.linear 1) 0 ++
    group (.linear folds) (if writer then 0 else 1)

/-- The groups of the comparison phase of one comparing family: the point $\rho$ over its lane
and record bits and its `ports` coefficients $\beta_\pi$, in one relation.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::comparison_groups` at `9780f8d31a` -/
def comparisonGroups (laneBits recordBits ports : ℕ) : List ChallengeGroup :=
  group (.point (laneBits + recordBits)) 0 ++ group (.linear ports) 0

/-- The groups of the `reduce.ports` parameter phase: each family's groups (its `GroupFlags`
folds, cycle mirrors, $\mu$, $\mu'$, $\tau_P$, the $\eta_\pi$ and the mirror pairs) in one
relation per family.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/draws.rs::parameter_groups` -/
def parameterGroups (families : List (List GroupKind)) : List ChallengeGroup :=
  (families.zipIdx.flatMap fun (kinds, relation) => kinds.flatMap (group · relation))

/-! ### The base path -/

/-- The sizes that fix the base path: the trace exponent $t$, the RAM exponent $a$, the
program-table exponent $b$, and the chunk widths of program and RAM addresses. -/
structure BaseParameters where
  /-- The trace exponent $t$: the trace has $2^t$ cycles. -/
  logT : ℕ
  /-- The RAM exponent $a$: the RAM has $2^a$ eight-byte words. -/
  logKRam : ℕ
  /-- The program-table exponent $b$: the program table has $2^b$ rows. -/
  logKBytecode : ℕ
  /-- The chunk widths of program-table and RAM addresses. -/
  widths : ChunkWidths

/-- The degree $D$ of the rounds of the cycle reduction, `Reduce.Cycles.degreeFor`. -/
abbrev BaseParameters.reduceDegree (p : BaseParameters) : ℕ :=
  Verifier.Stages.Reduce.Cycles.degreeFor p.widths

/-- The base parameters of a shape: its trace, RAM and program-table exponents and the chunk
widths of its placement. -/
def BaseParameters.ofShape (shape : Shape) : BaseParameters where
  logT := shape.logT
  logKRam := shape.logKRam.toNat
  logKBytecode := shape.logKBytecode
  widths := shape.placement.widths shape.logKBytecode shape.logKRam.toNat

/-- How the memory-read batch draws its address point, its register-read coefficients and its
protection coefficient.
`crates/binary-jolt-verifier/src/grinding.rs::PhaseTable::insert_read_phases` -/
inductive ReadGrouping
  /-- No port plan: the register-read coefficients join the output point's phase, and the
  protection coefficient $\gamma$ is one challenge. -/
  | native
  /-- A port plan with the given comparison phases and `RamProtect` groups. Without a
  comparison, the register-read coefficients join the output point's phase; with one, they are
  a phase of their own after the comparisons. A nonempty `RamProtect` phase draws $\gamma$. -/
  | ports (comparisons : List (List ChallengeGroup)) (protect : List ChallengeGroup)

/-- Spartan's outer Sum-check draws the equality point $\tau \in \mathbb{F}^{6+t}$ and a
batching coefficient. The native window has $6+t$ cubic rounds. Sparse and auxiliary
members can extend the window or raise a round's degree. With no members the bound equals
`Piop/SpartanOuter/ProtocolSpec.lean::SpartanOuterPathErrorLe`. -/
def spartanOuterPhases (p : BaseParameters) (hosted : List (List ℕ)) : List Phase :=
  drawPhases .spartanOuter 0
      [binaryDraw "spartan.outer tau" (6 + p.logT), binaryDraw "spartan.outer batching" 1] ++
    hostedRoundPhases .spartanOuter "spartan.outer round" (6 + p.logT) 3 hosted

/-- The slot stage of the router: the claim coefficients $(c_A, c_B)$ (1), the batching
coefficient (1), and 17 hosted quadratic rounds.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def routerSlotsPhases (hosted : List (List ℕ)) : List Phase :=
  drawPhases .routerSlots 0
      [binaryDraw "router.slots claim coefficients" 1, binaryDraw "router.slots batching" 1] ++
    hostedRoundPhases .routerSlots "router.slots round" 17 2 hosted

/-- The cycle stage of the router: the link phase when Zicclsm has link groups, the batching
coefficients (1) and $t$ hosted rounds of degree 5.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`,
`crates/binary-jolt-verifier/src/hosting.rs::Hosting::link_groups` -/
def routerCyclesPhases (p : BaseParameters) (link : List ChallengeGroup)
    (hosted : List (List ℕ)) : List Phase :=
  drawPhases .routerCycles 0
      ((if link.isEmpty then [] else [groupDraw "router.cycles link" link]) ++
        [binaryDraw "router.cycles batching" 1]) ++
    hostedRoundPhases .routerCycles "router.cycles round" p.logT 5 hosted

/-- The draws of the memory-read batch before its rounds under `grouping`. -/
def memoryReadDraws (p : BaseParameters) : ReadGrouping → List Draw
  | .native =>
    [binaryDraw "memory.read output point and register-read coefficients" p.logKRam,
      binaryDraw "memory.read protection" 1]
  | .ports comparisons protect =>
    (if comparisons.isEmpty then
      [binaryDraw "memory.read output point and register-read coefficients" p.logKRam]
    else
      [binaryDraw "memory.read output point" p.logKRam] ++
        comparisons.map (groupDraw "memory.read comparison") ++
        [binaryDraw "memory.read register-read coefficients" 1]) ++
    (if protect.isEmpty then [binaryDraw "memory.read protection" 1]
    else [groupDraw "memory.read RamProtect" protect])

/-- The memory-read batch: the draws of `grouping`, the batching coefficients (1), and $a + t$
hosted cubic rounds. -/
def memoryReadPhases (p : BaseParameters) (grouping : ReadGrouping) (hosted : List (List ℕ)) :
    List Phase :=
  drawPhases .memoryRead 0 (memoryReadDraws p grouping ++ [binaryDraw "memory.read batching" 1]) ++
    hostedRoundPhases .memoryRead "memory.read round" (p.logKRam + p.logT) 3 hosted

/-- The memory value batch: the value and final-image coefficients (1), the batching
coefficients (1), and $t$ hosted rounds of degree 4. -/
def memoryValuePhases (p : BaseParameters) (hosted : List (List ℕ)) : List Phase :=
  drawPhases .memoryValue 0
      [binaryDraw "memory.value coefficients" 1, binaryDraw "memory.value batching" 1] ++
    hostedRoundPhases .memoryValue "memory.value round" p.logT 4 hosted

/-- The bytecode batch draws the field-folding coefficients, the port parameters for
occupied Zicclsm families and a shared batching coefficient. The native window has $b$
quadratic rounds. The record and port windows can extend it or raise a round's degree.
`crates/binary-jolt-verifier/src/grinding.rs::PhaseTable::insert_memory_ingress` -/
def memoryBytecodePhases (p : BaseParameters) (ports : List ChallengeGroup)
    (hosted : List (List ℕ)) : List Phase :=
  drawPhases .memoryBytecode 0
      ([binaryDraw "memory.bytecode folding" 1] ++
        (if ports.isEmpty then [] else [groupDraw "reduce.ports parameters" ports]) ++
        [binaryDraw "memory.bytecode batching" 1]) ++
    hostedRoundPhases .memoryBytecode "memory.bytecode round" p.logKBytecode 2 hosted

/-- The reduction of the cycle claims: the folding coefficients (1), the batching coefficients
(1), and $t$ hosted rounds of degree $D$. -/
def reduceCyclesPhases (p : BaseParameters) (hosted : List (List ℕ)) : List Phase :=
  drawPhases .reduceCycles 0
      [binaryDraw "reduce.cycles folding" 1, binaryDraw "reduce.cycles batching" 1] ++
    hostedRoundPhases .reduceCycles "reduce.cycles round" p.logT p.reduceDegree hosted

/-- The base path without ports, hosted members or records, in batch order. The ideal opening
of the 256 column claims draws no challenge and adds nothing. -/
def basePhases (p : BaseParameters) : List Phase :=
  spartanOuterPhases p [] ++ routerSlotsPhases [] ++ routerCyclesPhases p [] [] ++
    memoryReadPhases p .native [] ++ memoryValuePhases p [] ++ memoryBytecodePhases p [] [] ++
    reduceCyclesPhases p []

/-- The error of Spartan's outer Sum-check. -/
def spartanOuterError (p : BaseParameters) : ℝ≥0∞ :=
  pathError (spartanOuterPhases p [])

/-- The error along the base path without ports. -/
def basePathError (p : BaseParameters) : ℝ≥0∞ := pathError (basePhases p)

/-! ### The BitZ front -/

/-- The lower bound on the selected modulus. The fixed case uses the published Proth prime.
The sampled case uses the low end of the selected interval.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::PrimeSource` -/
def primeLowerBound (plan : BitzPlan) : ℕ+ :=
  match plan.prime with
  | .fixed => Nat.toPNat' (Integer.fixedPrimeAt plan.rank)
  | .sampled choice => Nat.toPNat' (Integer.modulusLowAt plan.rank choice)

/-- Only a sampled plan starts with a prime projection. The capacities fix the residual
bound and the number $E$ of equation slots. Layer 0 draws $\tau \| \eta$ when its
$\log_2(\mathrm{slots}) + E - 1$ coordinates are nonempty, then runs one quadratic
round per slot bit. Layer 1 draws all $3E$ coefficients of $\lambda$ at unit loss
and runs one quadratic round per bit variable.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::arithmetic_rows`,
`crates/binary-jolt-verifier/src/bitz/piop/verify.rs::OUTER_DEGREE`,
`crates/binary-jolt-verifier/src/bitz/piop/verify.rs::INNER_DEGREE` -/
def arithmeticPhases (counts : Fin mClassCount → ℕ) (plan : BitzPlan) : List Phase :=
  let layout := plan.toMLayout counts
  let lowerBound := primeLowerBound plan
  let jointLoss := plan.logSlots + if 1 < layout.equationCount then 1 else 0
  drawPhases .bitzArithmetic 0
      ((match plan.prime with
        | .sampled choice =>
          [⟨"bitz.prime projection", .primeSample plan.rank choice layout.logBound⟩]
        | .fixed => []) ++
      (if plan.logSlots + layout.equationCount - 1 = 0 then []
        else [⟨"bitz.fq.joint", .prime lowerBound jointLoss⟩])) ++
    roundPhases .bitzArithmetic 0 "bitz.fq.outer"
      (List.replicate plan.logSlots (.prime lowerBound 2)) ++
    drawPhases .bitzArithmetic 1 [⟨"bitz.fq.lambda", .prime lowerBound 1⟩] ++
    roundPhases .bitzArithmetic 1 "bitz.fq.inner"
      (List.replicate plan.logBits (.prime lowerBound 2))

/-- The exponent schedule fixes the column and slot points, one round per parent variable
and a two-coordinate child draw even in layers with no parent variables. Empty points
draw nothing. The final claim-table combination keeps draw index 2 in every case.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::PhaseTable::append_exponent_rows`,
`crates/binary-jolt-verifier/src/bitz/exponent/batch.rs::Batch::grind_sites_with_ticks` -/
def exponentPhases (plan : BitzPlan) : List Phase :=
  plan.toExponentSchedule.toList.flatMap fun schedule =>
    let column := schedule.maxColumnLog
    let slot := schedule.slotLog
    drawPhases .bitzExponent 0
        ((if column = 0 then [] else [binaryDraw "bitz.exponent column" column]) ++
          (if slot = 0 then [] else [binaryDraw "bitz.exponent slot" slot])) ++
      (List.range schedule.layerCount).flatMap (fun layer =>
        roundPhases .bitzExponentLayer layer "bitz.exponent round"
            (List.replicate (schedule.parentVars layer) (.binary 4)) ++
          drawPhases .bitzExponentLayer layer [binaryDraw "bitz.exponent child" 2]) ++
      drawPhases .bitzExponent 0 [binaryDraw "bitz.exponent combination" 1] (start := 2)

/-! ### The straddle families -/

/-- The occupied families in key order and the number of record bits of each: the capacity
rounded up to a power of two. A capacity of one record is present with zero record bits.
`crates/binary-jolt-verifier/src/statement/straddle.rs::FamilyDescriptor::straddle_records`,
`crates/binary-jolt-arith/src/family/capacity/table.rs::RecordTable::log_records`,
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortPlan::with_straddle` -/
def occupiedStraddles (shape : Shape) : List (StraddleFamily × ℕ) :=
  StraddleFamily.all.filterMap fun family =>
    let capacity := shape.records.capacityOf family.recordType
    if capacity = 0 then none else some (family, Nat.clog 2 capacity)

/-- Each digit draws a padding weight. Every affine digit wider than one bit also draws
a mirror weight.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::MirrorCoefficients::affine_draws` -/
def mirrorDraws (widths : List ℕ) : ℕ :=
  Reduce.Ports.mirrorDrawCount fun digit : Fin widths.length => widths.get digit != 1

/-- The six groups of the late parameters of a straddle family, before dropping empty groups.
A family has one two-word port. Only a store draws a protection weight. Neither family has
an increment residual.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/draws.rs::family_parameter_groups` -/
def straddleParameters (shape : Shape) (family : StraddleFamily) (recordBits : ℕ) :
    List GroupKind :=
  [.linear (family.port.flagCount - 1), .linear (mirrorDraws (Spec.straddleWidths shape.logT)),
   .linear (decide (family = .store)).toNat, .point recordBits, .linear 1,
   .linear (mirrorDraws (Spec.straddleWidths shape.logKRam.toNat))]

/-- Each occupied family compares the two old words of its one port, with one lane bit and
one coefficient. The read batch folds each comparison once. The store is the only writer.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::comparison_groups` at `9780f8d31a`,
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::groups` -/
def straddleReads (shape : Shape) (families : List (StraddleFamily × ℕ)) : ReadGrouping :=
  if families.isEmpty then .native else
    .ports (families.map fun family => comparisonGroups 1 family.2 1)
      (ramProtectGroups (families.any fun family => family.1 == .store)
        shape.logKRam.toNat families.length)

/-- One family's degrees in member order. The first five members check the link weights,
count, table, cycle digits and flags. The port members check the old words, addresses,
writes for a store, bounds and base digits. Only the lowest base digit depends on the lane.
All cycle and base digits contribute to the degree in the record bits.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::member_relations`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs::Builder::finish`,
`crates/binary-jolt-verifier/src/stages/link/record.rs::RecordCheck::scoped_degrees` -/
def straddleDegrees (shape : Shape) (family : StraddleFamily) (recordBits : ℕ) :
    List (List ℕ) :=
  let cycle := (Spec.straddleWidths shape.logT).length
  let base := (Spec.straddleWidths shape.logKRam.toNat).length
  let records := fun degree : ℕ => List.replicate recordBits degree
  let addresses := 2 :: records (2 + cycle + base)
  [1 :: records (2 + cycle), records (1 + cycle), records 3, records 3, records 3,
    2 :: records 3, addresses] ++
    (if family = .store then [addresses] else []) ++ [records (2 + base), records 3]

/-! ### The sparse prologue and the M bridge -/

/-- The auxiliary table stores the nonterminal partials. Its first part has the size of
the second level. If more parts follow, the capacity doubles. The commitment has eight
column bits and at least one row bit.
`crates/binary-jolt-verifier/src/bitz/plan/geometry.rs::Levels::aux_layout`,
`crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::AuxSource::variables` -/
def auxiliaryVariables (plan : BitzPlan) : Option ℕ :=
  match plan.levels with
  | _ :: second :: later => some (max 9 (second.vars + (if later.isEmpty then 0 else 1)))
  | _ => none

/-- The comparison and decoder members of one block. Each checks bit variables, the six
position variables and then the block's record variables.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::EndpointValues::degrees` -/
def sparseDegrees (block : Block) : List (List ℕ) :=
  (if SparseShape.hasComparison block.opcode then
    [List.replicate 6 3 ++ List.replicate 6 2 ++ List.replicate block.logCapacity 5]
  else []) ++
  (if SparseShape.hasDecoder block.opcode then
    [List.replicate (Integer.Records.decoderBitVariables block.opcode + 6) 2 ++
      List.replicate block.logCapacity 4]
  else [])

/-- The largest loss among the comparison, sign-extension, decoder and auxiliary draws.
The two comparison weights enter linearly together, so the loss is one less than their
block's draw count. A decoder or auxiliary table adds a linear combination.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparseGeometry::new` -/
def sparseLoss (blocks : List Block) (auxiliary : Option ℕ) : ℕ :=
  let linear := auxiliary.isSome || blocks.any fun block => SparseShape.hasDecoder block.opcode
  (blocks.map fun block =>
    max (SparseShape.comparisonDraws block - 1) (SparseShape.signExtensionDraws block)).foldr
      max linear.toNat

/-- The number of native claims of a block before membership. The three register words
always occur. Division and remainder add the zero-divisor flag and signed division adds
overflow. Comparisons add two right keys, the two flags, two position digits and, for
unsigned remainder or signed division, a left key or sign. The decoder adds two position
digits. Word operations also check sign extension.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::LeafSchedule::new`,
`crates/binary-jolt-verifier/src/bitz/sparse.rs::planned_native_sources` -/
def blockEndpoints (block : Block) : ℕ :=
  let opcode := block.opcode
  let comparison := SparseShape.hasComparison opcode
  let decoder := SparseShape.hasDecoder opcode
  let native := 3 + (comparison || decoder).toNat + (opcode.shape == .div).toNat
  let keys := if comparison then 6 + (opcode.shape != .divu).toNat else 0
  native + keys + 2 * decoder.toNat + opcode.integerClass.signExtension.isSome.toNat

/-- The public dimensions of coverage and record preparation for a reserved M table.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic` -/
structure BridgePlan where
  /-- The record exponent, including any padding of the ranks. -/
  logRecords : ℕ
  /-- The widths of the digits of a cycle pointer. -/
  widths : List ℕ
  /-- The number of native claims before the two membership claims. -/
  endpointCount : ℕ
  /-- The number of distinct sources after membership, one gather per source. -/
  sourceCount : ℕ
  /-- The number of authenticated column reads. -/
  readCount : ℕ

/-- The sources common to every reserved M table are the three register words, advice and the
immediate. Division and remainder add two position digits and the zero-divisor flag.
Comparison adds the keys-differ flag and signed division adds overflow. Each source occurs
once in the read plan. The destination needs the increment read, each position digit its
stored indicators, and each of the last two flags its own bit.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceComposition::push`,
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::SourceId::reads`,
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::log_records` -/
def bridgePlan (logT : ℕ) (integer : Spec.IntegerPlacement) (blocks : List Block) :
    BridgePlan :=
  let comparison := blocks.any fun block => SparseShape.hasComparison block.opcode
  let positions := comparison || blocks.any fun block => SparseShape.hasDecoder block.opcode
  let overflow := blocks.any fun block => block.opcode.shape == .div
  let indicators := (Protocol.Layout.posChunks.map fun digit =>
    Protocol.Layout.indicators digit.2).sum
  { logRecords := Nat.clog 2 integer.ranks
    widths := Protocol.Layout.balancedWidths logT integer.pointerChunks
    endpointCount := (blocks.map blockEndpoints).sum
    sourceCount := 5 + 3 * positions.toNat + comparison.toNat + overflow.toNat
    readCount := 1 + indicators * positions.toNat + comparison.toNat + overflow.toNat }

/-- The certificate combines the gathers, coverage, the record point and the mirror pairs
in one relation. Its coordinates precede the read coefficients.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::pointer_groups` -/
def BridgePlan.pointerGroups (bridge : BridgePlan) : List ChallengeGroup :=
  group (.linear bridge.sourceCount) 0 ++ group (.linear 1) 0 ++
    group (.point bridge.logRecords) 0 ++ group (.linear (mirrorDraws bridge.widths)) 0

/-- The column-read coefficients share the certificate draw. They test a separate linear
identity, so they add coordinates while the larger of the two losses sets the price.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::rows` -/
def BridgePlan.sharedGroups (bridge : BridgePlan) : List ChallengeGroup :=
  bridge.pointerGroups ++ group (.linear bridge.readCount) 1

/-- Each record round checks a product with one factor per digit and a masked cubic residual.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RecordReduction::planned_degrees` -/
def BridgePlan.degrees (bridge : BridgePlan) : List ℕ :=
  List.replicate bridge.logRecords (max (bridge.widths.length + 1) 3)

/-! ### The ledger -/

/-- The phase groups and hosted rounds that the selected placement and arithmetic plan add
to the base path.
`crates/binary-jolt-verifier/src/grinding/coverage.rs::PhaseTable::for_checked` -/
structure ScheduleInputs where
  /-- The grouping of the memory-read challenges. -/
  reads : ReadGrouping
  /-- The groups of the link phase of `router.cycles`. -/
  link : List ChallengeGroup
  /-- The groups of the `reduce.ports` parameter phase. -/
  ports : List ChallengeGroup
  /-- The loss of the sparse prologue, zero when absent. -/
  sparsePrologueLoss : ℕ
  /-- The coverage and record dimensions, present exactly for a reserved M table. -/
  bridge : Option BridgePlan
  /-- The number of column rounds when records require additional sheets. -/
  openColumnRounds : Option ℕ
  /-- The per-round degrees of the hosted members of each batch. -/
  hosted : Batch → List (List ℕ)

/-- The verifier derives each group and hosted window from the public shape. An M reservation
adds the sparse checks, the six-round gather prefix, a cycle gather and the masked pointer
check. The prefix stops at round six, so its remaining eleven degrees are idle. Each occupied
straddle family adds a cycle link and the port members. The two kinds of
records share the quadratic family reduction. Growth beyond the native sheets requires a
column opening over the eight column coordinates and all committed sheet coordinates.
`crates/binary-jolt-verifier/src/hosting.rs::Hosting::before_bigint_records`,
`crates/binary-jolt-verifier/src/hosting.rs::Hosting::with_port_schedule`,
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream`,
`crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::round_count` -/
def ScheduleInputs.ofShape (shape : Shape) : ScheduleInputs :=
  let families := occupiedStraddles shape
  let blocks := (shape.bitzPlan.map fun plan =>
    (plan.boundLayout (shape.header 0).integerCapacity
      (shape.header 0).integerCount).classBlocks).getD []
  let auxiliary := shape.bitzPlan.bind auxiliaryVariables
  let bridge := shape.placement.integer.map fun integer => bridgePlan shape.logT integer blocks
  let nativeSheets := shape.placement.nativeLogSheets shape.logKBytecode shape.logKRam.toNat
  let cycleMember := List.replicate shape.logT 2
  { reads := straddleReads shape families
    link := parameterGroups (families.map fun family => [.linear 3, .point family.2])
    ports := parameterGroups (families.map fun family => straddleParameters shape family.1 family.2)
    sparsePrologueLoss := sparseLoss blocks auxiliary
    bridge := bridge
    openColumnRounds := if nativeSheets < shape.placement.logSheets then
      some (8 + shape.placement.logSheets) else none
    hosted := fun batch => match batch with
      | .spartanOuter =>
        blocks.flatMap sparseDegrees ++ auxiliary.toList.map fun rounds => List.replicate rounds 2
      | .routerSlots => List.replicate ((bridge.map BridgePlan.sourceCount).getD 0)
          (List.replicate 6 2 ++ List.replicate 11 1)
      | .routerCycles => List.replicate (families.length + bridge.isSome.toNat) cycleMember
      | .memoryBytecode =>
        bridge.toList.map BridgePlan.degrees ++
        families.flatMap fun family => straddleDegrees shape family.1 family.2
      | .reduceCycles => if families.isEmpty && bridge.isNone then [] else [cycleMember]
      | _ => [] }

/-- The sparse prologue before Spartan's outer Sum-check. -/
def sparseProloguePhases (inputs : ScheduleInputs) : List Phase :=
  if inputs.sparsePrologueLoss = 0 then []
  else drawPhases .sparsePrologue 0 [binaryDraw "bridge.sparse prologue" inputs.sparsePrologueLoss]

/-- The verifier derives the advice and immediate claims from the membership point.
It draws one gather coefficient per native endpoint and one per derived claim without
absorbing either claim. A singleton reservation skips the point and keeps both coefficients.
`crates/binary-jolt-verifier/src/bitz/bridge/classes.rs::draw_membership`,
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
def coveragePhases (bridge : BridgePlan) : List Phase :=
  (if bridge.logRecords = 0 then [] else
    drawPhases .membership 0 [binaryDraw "bridge.membership" bridge.logRecords]) ++
  drawPhases .gather 0 [groupDraw "bridge.gather" (group (.linear (bridge.endpointCount + 2)) 0)]

/-- After the router's cycle stage, the pointer certificate and the column reads share
one challenge vector. A singleton reservation omits the record point but retains the
linear coefficients and pointer weights.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::rows` -/
def pointerCertificatePhases (bridge : BridgePlan) : List Phase :=
  drawPhases .pointerCertificate 0 [groupDraw "bridge.pointer certificate" bridge.sharedGroups]

/-- The split upper bound adds a separate charge for a nonempty read plan.
Only `SplitBridgePathErrorLe` uses this list. -/
def splitRecordPhases (bridge : BridgePlan) : List Phase :=
  drawPhases .pointerCertificate 0 [groupDraw "bridge.pointer certificate" bridge.pointerGroups] ++
  if bridge.readCount = 0 then [] else
    drawPhases .columnReads 0 [groupDraw "bridge.column reads" (group (.linear bridge.readCount) 0)]

/-- The opening of the record columns with `rounds` rounds: the column coefficient $\delta$ (1),
the batching coefficient $\alpha$ (1), and quadratic rounds (2 each). -/
def openColumnsPhases (rounds : ℕ) : List Phase :=
  drawPhases .openColumns 0
      [binaryDraw "openColumns delta" 1, binaryDraw "openColumns alpha" 1] ++
    roundPhases .openColumns 0 "openColumns round" (List.replicate rounds (.binary 2))

/-- **The ledger of a shape**, in verifier order: the BitZ front from the shape's plan (the
arithmetic proof, the exponent batch, the sparse prologue), Spartan's outer Sum-check, the
membership and gather phases, the router, the pointer certificate and column-read coefficients,
the memory batches, the reduction of the cycle claims and the opening of the record columns.
Every base batch has the hosted degrees of its members.
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` -/
def ledger (shape : Shape) (inputs : ScheduleInputs) : List Phase :=
  let p := BaseParameters.ofShape shape
  let capacities := (shape.header 0).integerCapacity
  (shape.bitzPlan.map fun plan => arithmeticPhases capacities plan ++ exponentPhases plan).getD [] ++
    sparseProloguePhases inputs ++
    spartanOuterPhases p (inputs.hosted .spartanOuter) ++
    inputs.bridge.toList.flatMap coveragePhases ++
    routerSlotsPhases (inputs.hosted .routerSlots) ++
    routerCyclesPhases p inputs.link (inputs.hosted .routerCycles) ++
    inputs.bridge.toList.flatMap pointerCertificatePhases ++
    memoryReadPhases p inputs.reads (inputs.hosted .memoryRead) ++
    memoryValuePhases p (inputs.hosted .memoryValue) ++
    memoryBytecodePhases p inputs.ports (inputs.hosted .memoryBytecode) ++
    reduceCyclesPhases p (inputs.hosted .reduceCycles) ++
    (inputs.openColumnRounds.map openColumnsPhases).getD []

/-- The price of the phase `id` in the ledger of a shape, `none` when the ledger has no such
phase. -/
def phasePrice (shape : Shape) (inputs : ScheduleInputs) (id : PhaseId) : Option Price :=
  ((ledger shape inputs).find? (·.id = id)).map (·.price)

/-- **The protocol soundness error** at a shape, before Fiat–Shamir, WHIR and grinding.
The shape determines every charge. The caller supplies no schedule. -/
def binaryJoltError (shape : Shape) : ℝ≥0∞ :=
  pathError (ledger shape (ScheduleInputs.ofShape shape))

/-- The same ledger for the ideal prime sampler. It omits only the probability of accepting
a composite at the prime draw. -/
def idealBinaryJoltError (shape : Shape) : ℝ≥0∞ :=
  ((ledger shape (ScheduleInputs.ofShape shape)).map fun phase => phase.price.idealError).sum

/-! ### The bridge challenges -/

/-- The ledger position of the single vector draw of a bridge batch. -/
def bridgeId (batch : Batch) : PhaseId := ⟨batch, 0, .draw 0⟩

/-- The interactive coverage protocol has two challenge nodes. The ledger omits the
membership draw for a singleton reservation and always charges the gather draw.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
def coveragePhaseId (logRecords endpointCount : ℕ) :
    ChallengeNode oracleRoles (Integer.Bridge.coverageProtocolSpec logRecords endpointCount) →
      Option PhaseId :=
  combineDraw (m := fun _ => Option PhaseId) oracleRoles
    (OracleProtocolSpec.challenge (Fin logRecords → F128) OracleProtocolSpec.done)
    (fun _ => OracleProtocolSpec.challenge (Fin (endpointCount + 2) → F128)
      OracleProtocolSpec.done)
    (fun _ => if logRecords = 0 then none else some (bridgeId .membership))
    fun _ _ => some (bridgeId .gather)

/-- The single challenge after the coverage contribution uses the certificate entry.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::rows` -/
def recordPhaseId {oracle : OracleBundle} (view : Integer.Bridge.BridgeView oracle)
    (certificate : Integer.Bridge.PointerCertificateView view) (readCount : ℕ) :
    ChallengeNode oracleRoles (sharedRecordProtocolSpec view certificate readCount) →
      Option PhaseId :=
  fun _ => some (bridgeId .pointerCertificate)

/-- The certificate phase covers the whole challenge. In the split upper bound
the extra column charge has no challenge node of its own.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare` -/
def splitRecordPhaseId {oracle : OracleBundle} (view : Integer.Bridge.BridgeView oracle)
    (certificate : Integer.Bridge.PointerCertificateView view) (readCount : ℕ) :
    ChallengeNode oracleRoles
      (Integer.Bridge.recordPreparationProtocolSpec view certificate readCount) → Option PhaseId :=
  recordPhaseId view certificate readCount

/-- The error at a bridge challenge in the ledger of the selected shape. A challenge with
no coordinates has no entry and costs zero. -/
def bridgeCharge (shape : Shape) (position : Option PhaseId) : ℝ≥0∞ :=
  ((position.bind (phasePrice shape (ScheduleInputs.ofShape shape))).map Price.error).getD 0

/-- The price of a phase in the split upper bound for `Integer.Bridge.prepareRecords`. -/
def splitRecordCharge (bridge : BridgePlan) (position : Option PhaseId) : ℝ≥0∞ :=
  ((position.bind fun id => (splitRecordPhases bridge).find? (·.id = id)).map Phase.error).getD 0

end BinaryJoltQed.Piop.Ledger
