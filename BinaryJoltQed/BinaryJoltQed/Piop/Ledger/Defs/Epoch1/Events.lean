import BinaryJoltQed.Piop.Ledger.Defs
import BinaryJoltQed.Verifier.Sumcheck

/-!
# Events of the epoch-1 transcript

The epoch-1 verifier's transcript is a sequence of absorbs, checks, grinding nonces, challenge
draws and Sum-check rounds. This file defines one schedule entry of each kind. A draw records its
site, its field, its guard (which fixes the nonce before it) and its challenge groups. A phase
whose nonce the verifier reads before the items its grind check binds is its own entry. A
Sum-check window records its per-round degrees and the absorbs read between its rounds. The
schedule itself is in `Piop/Ledger/Defs/Epoch1/Schedule.lean`.

The schedule lists every absorb that separates two draws and every check that can reject
between two draws, including each batch's terminal check and the absorb of its outputs. A check
stands for the acceptance condition it decides; the schedule does not distinguish the errors Rust
reports. The commitment roots, the round
coefficients inside a window, the values read without an absorb, and the absorbs and checks inside
a WHIR opening are left out.

## Main definitions

* `Site`, `Stage`: the site of a draw and the batch of a window.
* `Absorb`, `Check`: the transcript items and the verifier checks that the schedule names.
* `Closure`: whether a batch checks its terminal equation or defers its family residual.
* `Squeeze`, `Window`, `Event`: one draw, one Sum-check window, one schedule entry.
* `Nonce`, `Nonce.difficulty`: one grinding nonce and its difficulty as the verifier computes it.
-/

namespace BinaryJoltQed.Piop.Ledger.Epoch1

open BinaryJoltQed.Spec (StraddleFamily)

/-! ### Sites and stages -/

/-- The binary product families: field multiplication (GF) and carryless multiplication (CL),
in the order the verifier registers them.
`crates/binary-jolt-verifier/src/stages/hosted/gf.rs::rounds` -/
inductive Product
  /-- Multiplication of two 128-bit elements in $\mathbb{F}_{2^{128}}$.
  `crates/binary-jolt-arith/src/family/binary.rs::GfRecord::new` -/
  | gf
  /-- Carryless multiplication. -/
  | cl
  deriving DecidableEq, Repr

/-- The number of linear source coefficients of a product's `BinaryRecords` phase: the nine
field sources and two more for GF, the five carryless sources and one more for CL.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage/gf.rs::gf_record_phase` -/
def Product.recordCoefficients : Product → ℕ
  | .gf => 11
  | .cl => 6

/-- The family groups of the cycle reduction, in ascending family-kind code: GF (1), M (3), CL
(4) and the two crossing families under one key (9).
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/claims.rs::FamilyClaims::split_ordered` -/
inductive FamilyGroup
  /-- The GF product. -/
  | gf
  /-- The M table. -/
  | integer
  /-- The CL product. -/
  | cl
  /-- The straddle load and store families. -/
  | straddle
  deriving DecidableEq, Repr

/-- The batches with Sum-check rounds, in verifier order. The first three run in the BitZ front.
`crates/binary-jolt-verifier/src/grinding.rs::PhaseTable::native` -/
inductive Stage
  /-- The zerocheck rounds of the integer argument over $\mathbb{F}_q$. -/
  | fqOuter
  /-- The inner rounds of the integer argument over $\mathbb{F}_q$. -/
  | fqInner
  /-- The rounds of one layer of the exponent forest. -/
  | exponentLayer (layer : ℕ)
  /-- Spartan's outer Sum-check. -/
  | outer
  /-- The slot stage of the router. -/
  | slots
  /-- The cycle stage of the router. -/
  | cycles
  /-- The memory-read batch. -/
  | read
  /-- The memory-image batch of a committed program. -/
  | image
  /-- The memory value batch. -/
  | value
  /-- The bytecode batch. -/
  | bytecode
  /-- The reduction of the cycle claims. -/
  | reduction
  /-- The opening of grown record columns. -/
  | columns
  deriving DecidableEq, Repr

/-- A draw site of the auxiliary WHIR opening, as `Schedule::grind_sites` lists them: the bridge
draw, a fold round of a level, the out-of-domain samples after a level, the query positions of a
level, the batching draw after a level's queries, and a closing round.
`crates/binary-jolt-verifier/src/whir/params.rs::Schedule::grind_sites` -/
inductive WhirSite
  /-- The bridge draw before the first level. -/
  | bridge
  /-- Fold round `round` of level `level`. -/
  | fold (level round : ℕ)
  /-- The out-of-domain samples after level `level`'s root. -/
  | samples (level : ℕ)
  /-- The query positions of level `level`. -/
  | queries (level : ℕ)
  /-- The batching draw that follows level `level`'s queries. -/
  | batch (level : ℕ)
  /-- Closing round `round`. -/
  | closing (round : ℕ)
  deriving DecidableEq, Repr

/-- The site of a challenge draw outside the Sum-check rounds. -/
inductive Site
  /-- The prime sampler's candidate and base draws (`BitzSite::PrimeProjection`). -/
  | primeSampler
  /-- The zerocheck point $\tau$ and the equation weights $\eta$ over $\mathbb{F}_q$. -/
  | fqJoint
  /-- The $3E$ claim coefficients $\lambda$ over $\mathbb{F}_q$. -/
  | fqLambda
  /-- The sample positions of the auxiliary commitment. -/
  | auxiliarySamples
  /-- The column point of the exponent forest. -/
  | exponentColumn
  /-- The slot point of the exponent forest. -/
  | exponentSlot
  /-- The child point of one forest layer. -/
  | exponentChild (layer : ℕ)
  /-- The combination of the forest's claim tables. -/
  | combination
  /-- The coefficients of the sparse prologue, drawn under its phase nonce. -/
  | sparsePrologue
  /-- The auxiliary coefficients, one per auxiliary claim, drawn under the sparse prologue's
  nonce.
  `crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::AuxDraw::new` -/
  | auxiliaryCoefficients
  /-- The outer point $\tau$ and the product points (`PhaseSite::F2`). -/
  | f2
  /-- The batching coefficients of a batch. -/
  | batching (stage : Stage)
  /-- The native challenges a batch draws before its batching coefficients. -/
  | challenges (stage : Stage)
  /-- The M membership point. -/
  | membership
  /-- The M gather coefficients, one per endpoint claim and two for the membership claims. -/
  | gather
  /-- A product's record point and gather coefficients (`PhaseSite::BinaryGather`). -/
  | binaryGather (product : Product)
  /-- A crossing family's value point (`PhaseSite::StraddleValue`). -/
  | straddleValue (family : StraddleFamily)
  /-- A crossing family's gather coefficients (`PhaseSite::StraddleGather`). -/
  | straddleGather (family : StraddleFamily)
  /-- The slot lane coefficients, drawn plainly when no gather carries them. -/
  | slotLanes
  /-- The slot mix coefficients, drawn plainly when no gather carries them. -/
  | slotMix
  /-- The link phase of the cycle stage (`PhaseSite::Link`). -/
  | link
  /-- The crossing weights $\beta$ after the cycle stage. -/
  | straddleWeights
  /-- A product's column-read coefficients after the cycle stage. -/
  | productReads (product : Product)
  /-- The M pointer certificate and its column reads (`PhaseSite::PointerCertificate`). -/
  | pointerCertificate
  /-- The RAM output point with the register-read coefficients as a disjoint tail. -/
  | output
  /-- The RAM protection coefficient $\gamma$ without a port plan. -/
  | readProtection
  /-- The `RamProtect` phase of a port plan. -/
  | ramProtect
  /-- The static column point of a committed table (image or bytecode). -/
  | staticColumns (stage : Stage)
  /-- A product's record phase (`PhaseSite::BinaryRecords`). -/
  | binaryRecords (product : Product)
  /-- The port parameter phase (`PhaseSite::Ports`). -/
  | ports
  /-- The coefficients $\gamma$ of one family group's ordered claims. -/
  | familyGammas (group : FamilyGroup)
  /-- The sheet-fold coordinates of the direct trace opening. -/
  | sheetFold
  /-- The eight late column coordinates $\rho$ of the direct trace opening. -/
  | rho
  /-- A draw of the auxiliary WHIR opening, after the trace opening.
  `crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
  | auxiliaryOpening (site : WhirSite)
  deriving DecidableEq, Repr

/-! ### Absorbs and checks -/

/-- A transcript item that the verifier absorbs between two draws. -/
inductive Absorb
  /-- The $3E$ terminal claims of the zerocheck. -/
  | fqClaims
  /-- The inner value $u$ of the integer argument. -/
  | fqValue
  /-- The root of the auxiliary commitment. -/
  | auxiliaryRoot
  /-- The answers at the auxiliary sample positions. -/
  | auxiliaryAnswers
  /-- The exponent partials. -/
  | exponentPartials
  /-- The asserted roots of the nonterminal levels. -/
  | exponentRoots
  /-- The four children of one forest layer. -/
  | exponentChildren (layer : ℕ)
  /-- The forest leaves. -/
  | leaves
  /-- The class splits, none for a single class. -/
  | splits
  /-- The tag of the sparse prologue. -/
  | prologueTag
  /-- A crossing family's term vector. -/
  | straddleTerms (family : StraddleFamily)
  /-- The native exit claim of the slot stage. -/
  | slotExit
  /-- The memory exit claim of the slot stage and its increment deltas. -/
  | slotMemory
  /-- The port and crossing input claims of the cycle batch. -/
  | cycleInputs
  /-- A binary product's live record count. -/
  | productCount (product : Product)
  /-- The M coverage contributions. -/
  | coverage
  /-- The claimed initial-image evaluation. -/
  | imageClaim
  /-- The output claims of a batch after its terminal check.
  `crates/binary-jolt-verifier/src/stages/hosted.rs::append_outputs` -/
  | outputs (stage : Stage)
  /-- The 128 partials of the column opening, one message each. -/
  | columnPartials
  deriving DecidableEq, Repr

/-- How a batch closes its last round.
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal` -/
inductive Closure
  /-- The verifier checks the terminal equation. -/
  | checked
  /-- The family member defers its residual to the column opening, so the terminal equation is
  not checked here; the column endpoint check closes it.
  `crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs::FamilyMember::closure` -/
  | deferred
  deriving DecidableEq, Repr

/-- A verifier check that can reject between two draws. -/
inductive Check
  /-- An empty configured M table has no record pointer. -/
  | noPointer
  /-- The prime phase's work reservation fits the budget. -/
  | workReservation
  /-- The zerocheck's terminal claims match its last round. -/
  | fqResidual
  /-- The inner output equals $W(\mathrm{point}) \cdot u$. -/
  | fqInner
  /-- The auxiliary commitment verifies under the planned WHIR geometry. -/
  | auxiliaryCommitment
  /-- The exponent partials meet the target. -/
  | exponentTarget
  /-- The four children of a forest layer multiply to its claim. -/
  | layerProduct (layer : ℕ)
  /-- The leaves match the forest's last claim. -/
  | leafClaim
  /-- The combination draw carries no grinding nonce. -/
  | combinationGrind
  /-- The splits have the planned count and the splits of each claim sum to it. The order of
  the two checks around the absorb changes neither a draw nor the accepted set.
  `crates/binary-jolt-verifier/src/bitz/leaves.rs::CompiledLeaves::bind` -/
  | splitSum
  /-- The sparse prologue's nonce meets its difficulty after the tag.
  `crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::verify` -/
  | prologueGrind
  /-- Each decoder input names a decoder class with a block and has a weight that fits it.
  `crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::draw` -/
  | sparseInputs
  /-- Every auxiliary term lies on an auxiliary table.
  `crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::AuxDraw::new` -/
  | auxiliaryTerms
  /-- A crossing family sends $3 + \mathrm{slot}$ values that sum to zero.
  `crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
  | valueIdentity (family : StraddleFamily)
  /-- A batch's terminal check under its closure.
  `crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal` -/
  | terminal (stage : Stage) (closure : Closure)
  /-- A binary product finds advice coverage for its count.
  `crates/binary-jolt-verifier/src/bitz/bridge/coverage/gf.rs::RegisteredProduct::residual` -/
  | productAdvice (product : Product)
  /-- The remaining advice is covered by the ports and the M contributions.
  `crates/binary-jolt-verifier/src/stages/router/cycles/ports/coverage.rs::check_port_advice_coverage` -/
  | coverage
  /-- A public program's final row is the halt that its panic bit claims, checked before any
  bytecode coefficient.
  `crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt` -/
  | publicHalt
  /-- The column opening's endpoint agrees with the partials, which closes the deferred family
  residual.
  `crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::verify_stream` -/
  | columnEndpoint
  deriving DecidableEq, Repr

/-! ### Draws, nonces and windows -/

/-- The field of a draw or a window and the price kind it implies: $\mathbb{F}_{2^{128}}$,
$\mathbb{F}_q$ for the selected modulus $q$, or the prime sampler's binary-field squeezes, which
the ledger charges at the sampled-prime price. The ledger prices $\mathbb{F}_q$ at the plan's lower
bound on $q$, and the nonces use $q$ itself. -/
inductive Field
  /-- $\mathbb{F}_{2^{128}}$. -/
  | binary
  /-- $\mathbb{F}_q$ for the selected modulus `q`, which the plan bounds below by `lowerBound`. -/
  | prime (lowerBound : ℕ+) (q : ℕ)
  /-- The prime sampler at the given row exponent, interval and residual bound. -/
  | sampler (rank : Fin 12) (choice : Fin 5) (logBound : ℕ)
  deriving DecidableEq, Repr

/-- The price of a node of loss `loss` over `field`. -/
def Field.price : Field → ℕ → Price
  | .binary, loss => .binary loss
  | .prime lowerBound _, loss => .prime lowerBound loss
  | .sampler rank choice logBound, _ => .primeSample rank choice logBound

/-- The guard of a draw. A plain draw has no nonce, a phase has a nonce priced at its loss (at
least `minimum`), the prime sampler has the planned projection nonce, and an opening draw has
no nonce and no ledger node, because the trace opening's analysis prices it. A draw of the
auxiliary WHIR opening has the opening's grind bits and no ledger node, because the WHIR analysis
prices it. A covered draw has no nonce and no node of its own: an earlier phase entry reads its
nonce and charges its loss.
`crates/binary-jolt-verifier/src/grinding.rs::PlanEntry::priced` -/
inductive Guard
  /-- A plain transcript draw. -/
  | plain
  /-- A grinding phase whose nonce is priced at the phase loss, at least `minimum`. -/
  | phase (minimum : ℕ)
  /-- The prime projection nonce with the planned bits. -/
  | projection (bits : ℕ)
  /-- A draw of the trace opening. -/
  | opening
  /-- A draw of the auxiliary WHIR opening after a nonce of `bits` bits, none at zero. -/
  | whir (bits : ℕ)
  /-- A draw under the nonce of an earlier phase entry. -/
  | covered
  deriving DecidableEq, Repr

/-- Whether a draw with this guard has ledger nodes of its own. -/
def Guard.priced : Guard → Bool
  | .plain | .phase _ | .projection _ => true
  | .opening | .whir _ | .covered => false

/-- One grinding nonce: its bits over $\mathbb{F}_{2^{128}}$, the selected modulus and loss over
$\mathbb{F}_q$, or the planned bits of the prime projection. -/
inductive Nonce
  /-- A binary-field nonce of the given bits. -/
  | binary (bits : ℕ)
  /-- A prime-field nonce at the given loss over the selected modulus `q`. -/
  | modulus (q : ℕ) (loss : ℕ)
  /-- The prime projection nonce of the given bits. -/
  | projection (bits : ℕ)
  deriving DecidableEq, Repr

/-- The smallest modulus the verifier accepts, $2^{64}$.
`crates/binary-jolt-integer/src/field.rs::MIN_MODULUS` -/
def minModulus : ℕ := 2 ^ 64

/-- **The difficulty of a nonce as the verifier computes it**, `none` when it rejects. Over
$\mathbb{F}_q$ it rejects a modulus below $2^{64}$ or an even one, and otherwise takes the least
$g$ with $2^g q \ge 2^{128} \cdot \mathrm{loss}$, zero at loss 0.
`crates/binary-jolt-verifier/src/grinding/coverage.rs::PricedRow::realize` -/
def Nonce.difficulty : Nonce → Option ℕ
  | .binary bits | .projection bits => some bits
  | .modulus q loss =>
    if q < minModulus ∨ q % 2 = 0 then none
    else if loss = 0 then some 0
    else Verifier.Sumcheck.grindBitsForLoss loss q Verifier.Sumcheck.securityBits

/-- The number of nonce bits of a binary phase with loss `loss`:
$\lceil \log_2 \mathrm{loss} \rceil$.
`crates/binary-jolt-verifier/src/grinding.rs::phase_bits` -/
def nonceBits (loss : ℕ) : ℕ := Nat.clog 2 loss

/-- The number of field elements that `groups` draw. -/
def coordinates (groups : List ChallengeGroup) : ℕ :=
  (groups.map (·.kind.len)).sum

/-- A subdraw that Rust's coverage table records inside a larger draw: the record coefficients
and column-read coefficients of the pointer certificate, and a WHIR batching draw without a nonce
that joins the preceding query draw.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::BitzSite` -/
inductive Subdraw
  /-- The record coefficients of the pointer certificate. -/
  | recordCoefficients
  /-- The column-read coefficients of the pointer certificate. -/
  | columnReads
  /-- The batching draw after level `level`'s queries. -/
  | auxiliaryBatch (level : ℕ)
  deriving DecidableEq, Repr

/-- One challenge draw: its site, field and guard, its challenge groups split into ledger parts,
and the subdraws it contains with their coordinate counts. All parts are one physical draw. Only
the closing gather has two parts. -/
structure Squeeze where
  /-- The site. -/
  site : Site
  /-- The field. -/
  field : Field
  /-- The guard. -/
  guard : Guard
  /-- The challenge groups, one list per ledger part. -/
  parts : List (List ChallengeGroup)
  /-- The subdraws, each with its number of field elements. -/
  shared : List (Subdraw × ℕ)

/-- All challenge groups of a squeeze. -/
def Squeeze.groups (squeeze : Squeeze) : List ChallengeGroup := squeeze.parts.flatten

/-- The number of field elements a squeeze draws. -/
def Squeeze.coordinates (squeeze : Squeeze) : ℕ := Epoch1.coordinates squeeze.groups

/-- The physical loss of a squeeze. -/
def Squeeze.loss (squeeze : Squeeze) : ℕ := phaseLoss squeeze.groups

/-- The nonce before a squeeze, `none` when no nonce is sent. -/
def Squeeze.nonce (squeeze : Squeeze) : Option Nonce :=
  match squeeze.guard, squeeze.field with
  | .plain, _ | .opening, _ | .covered, _ => none
  | .projection bits, _ => if bits = 0 then none else some (.projection bits)
  | .whir bits, _ => if bits = 0 then none else some (.binary bits)
  | .phase _, .prime _ q => some (.modulus q squeeze.loss)
  | .phase minimum, .binary | .phase minimum, .sampler .. =>
    let bits := nonceBits (max squeeze.loss minimum)
    if bits = 0 then none else some (.binary bits)

/-- One Sum-check window: `rounds` native rounds of degree `degree`, tail-aligned members whose
degrees can exceed it, a head-aligned prefix (the slot gathers), and the items absorbed after a
given number of rounds.
`crates/binary-jolt-verifier/src/stages/hosted.rs::begin`,
`crates/binary-jolt-verifier/src/sumcheck/stream.rs::reduce_prefix` -/
structure Window where
  /-- The batch. -/
  stage : Stage
  /-- The field of the rounds. -/
  field : Field
  /-- The number of native rounds. -/
  rounds : ℕ
  /-- The uniform native degree. -/
  degree : ℕ
  /-- The per-round degrees of the tail-aligned members, native or hosted. -/
  members : List (List ℕ)
  /-- The per-round degrees of the head-aligned prefix. -/
  prefixDegrees : List ℕ
  /-- The items absorbed after the given number of rounds, before the next round. -/
  exits : List (ℕ × List Absorb)

/-- The per-round degrees of a window. -/
def Window.degrees (window : Window) : List ℕ :=
  (hostedDegrees window.rounds window.degree window.members).zipIdx.map fun (degree, index) =>
    max degree (window.prefixDegrees.getD index 0)

/-- One entry of the schedule. -/
inductive Event
  /-- An absorb between two draws. -/
  | absorb (item : Absorb)
  /-- A check between two draws. -/
  | check (check : Check)
  /-- A challenge draw outside the rounds, after its nonce. -/
  | squeeze (squeeze : Squeeze)
  /-- The nonce of a binary phase at `site` whose `groups` the later covered draws take, read
  before the transcript items that its grind check binds. -/
  | phase (site : Site) (groups : List ChallengeGroup)
  /-- A Sum-check window. -/
  | rounds (window : Window)

/-- The draw at `site` over `field`, left out when it draws no field element.
`crates/binary-jolt-verifier/src/grinding/phase.rs::PhaseGroups::push` -/
def fieldDraw (site : Site) (field : Field) (guard : Guard) (parts : List (List ChallengeGroup))
    (shared : List (Subdraw × ℕ) := []) : List Event :=
  if coordinates parts.flatten = 0 then [] else [.squeeze ⟨site, field, guard, parts, shared⟩]

/-- The binary-field draw at `site`, left out when it draws no field element. -/
def draw (site : Site) (guard : Guard) (parts : List (List ChallengeGroup))
    (shared : List (Subdraw × ℕ) := []) : List Event :=
  fieldDraw site .binary guard parts shared

/-- A plain draw of `count` linear coefficients. -/
def plainLinear (site : Site) (count : ℕ) : List Event :=
  draw site .plain [group (.linear count) 0]

/-- The terminal check of a batch under its closure and the absorb of its outputs.
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal`,
`crates/binary-jolt-verifier/src/stages/hosted.rs::append_outputs` -/
def exit (stage : Stage) (closure : Closure) : List Event :=
  [.check (.terminal stage closure), .absorb (.outputs stage)]

/-- A Sum-check window, left out when it has no round. -/
def sumcheck (window : Window) : List Event :=
  if (hostedDegrees window.rounds window.degree window.members).isEmpty then []
  else [.rounds window]

end BinaryJoltQed.Piop.Ledger.Epoch1
