import BinaryJoltQed.Piop.Integer.Defs.PrimeSampler
import BinaryJoltQed.Piop.Ledger.Defs.Epoch1.Events

/-!
# The BitZ front of a reserved M table

A reserved M table runs the BitZ front before Spartan: the prime phase, the integer argument over
$\mathbb{F}_q$, the auxiliary commitment, the exponent forest, and later the sparse prologue
with the auxiliary coefficients, and the auxiliary WHIR opening at the end. This file derives
these events from the selected `BitzPlan` and the declared M capacities. A fixed plan fixes the
modulus $q$. For a sampled plan the transcript decides which candidate the sampler accepts and
how many draws it reads, so the front records the accepted candidate's offset in the interval
and the draws beyond the 71 that an accepted candidate needs; `FrontShape.Accepted` states that
the sampler accepts the candidate. The WHIR schedule of the auxiliary commitment, an input here,
fixes its commit samples and its opening draws.

The Keccak shared-tick variant of the forest and the Bigint and Keccak steps between the front
and the sparse prologue are out of scope.

## Main definitions

* `SamplerRun`, `WhirDraw`: a sampler run and one draw of the auxiliary opening.
* `FrontShape`: the plan, the capacities, the sampler run and the auxiliary WHIR schedule.
* `FrontShape.selected`, `FrontShape.Accepted`: the modulus $q$ and the sampler's acceptance.
* `FrontShape.events`: the prime, arithmetic, auxiliary-commitment and exponent events.
* `FrontShape.sparseEvents`: the sparse prologue and the auxiliary coefficients before F2.
* `FrontShape.outerMembers`: the sparse and auxiliary members of Spartan's outer Sum-check.
* `FrontShape.openingEvents`: the draws of the auxiliary WHIR opening.
-/

namespace BinaryJoltQed.Piop.Ledger.Epoch1

open BinaryJoltQed.Piop.Integer.Records (Block MLayout SparseShape)

/-- The run of the prime sampler that a sampled plan's transcript produces: the offset $v$ of the
accepted candidate $L + 2v + 1$, taken modulo the number of odd values of the interval, and the
raw draws read beyond the accepted candidate's own offset draw and its 70 base draws (rejected
candidates and rejected range attempts).
`crates/binary-jolt-verifier/src/bitz/prime/sampler.rs::sample` -/
structure SamplerRun where
  /-- The offset of the accepted candidate. -/
  offset : ℕ
  /-- The raw draws beyond the minimum of an accepted candidate. -/
  extraDraws : ℕ

/-- One draw of the auxiliary WHIR opening, as the WHIR schedule lists it: its site, its number
of field elements and its grind bits.
`crates/binary-jolt-verifier/src/whir/params.rs::Schedule::grind_sites` -/
structure WhirDraw where
  /-- The site. -/
  site : WhirSite
  /-- Each scheduled draw consumes at least one field element. Rust rejects zero query counts
  and omits empty sample sets. The bridge, folds, batches and closing all have positive width.
  `crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::auxiliary_rows` -/
  coordinates : ℕ+
  /-- The grind bits before the draw, zero for none. -/
  bits : ℕ

/-- **The public inputs of the BitZ front** of a reserved M table. -/
structure FrontShape where
  /-- The selected plan. -/
  plan : Spec.BitzPlan
  /-- The declared capacity of each M class. -/
  capacities : Fin Verifier.mClassCount → ℕ
  /-- The sampler run, used only for a sampled plan. -/
  sampler : SamplerRun
  /-- The number of sample positions of the auxiliary commitment, from the WHIR schedule.
  `crates/binary-jolt-verifier/src/whir/verify.rs::draw_samples` -/
  commitSamples : ℕ
  /-- The draws of the auxiliary opening in transcript order, from the WHIR schedule. -/
  opening : List WhirDraw

namespace FrontShape

variable (front : FrontShape)

/-- The integer layout of the plan at the declared capacities. -/
def layout : MLayout := front.plan.toMLayout front.capacities

/-- The M blocks that the sparse prologue visits, one per reserved class.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::m_blocks` -/
def blocks : List Block := front.layout.classBlocks

/-- The number $E$ of equation slots. -/
def equations : ℕ := front.layout.equationCount

/-- The plan's lower bound on the modulus $q$, which prices the $\mathbb{F}_q$ draws. -/
def lowerBound : ℕ+ := primeLowerBound front.plan

/-- The number of odd values of a sampled plan's interval $[L, U)$: $(U - L)/2$. -/
def oddCount (rank : Fin 12) (choice : Fin 5) : ℕ :=
  (Integer.modulusHighAt rank - Integer.modulusLowAt rank choice) / 2

/-- **The selected modulus $q$**: the fixed prime of a fixed plan, and the candidate
$L + 2v + 1$ of a sampled plan, which lies in $[L, U)$ and is odd.
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs::bind_prime`,
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::PrimeSource::fq_grind` -/
def selected : ℕ :=
  match front.plan.prime with
  | .fixed => Integer.fixedPrimeAt front.plan.rank
  | .sampled choice =>
    Integer.modulusLowAt front.plan.rank choice +
      2 * (front.sampler.offset % oddCount front.plan.rank choice) + 1

/-- The number of raw draws the sampler reads: one offset draw and 70 base draws for the
accepted candidate, and the extra draws.
`crates/binary-jolt-verifier/src/bitz/plan/version.rs::PRIME_MR_BASES` -/
def primeDraws : ℕ := 1 + Integer.strongTestCount + front.sampler.extraDraws

/-- **The sampler accepts the selected candidate**: for a sampled plan it has no prime factor
up to 257 and passes 70 strong tests to bases in $[2, q - 2]$. A fixed plan samples nothing.
`crates/binary-jolt-verifier/src/bitz/prime/sampler.rs::sample` -/
def Accepted : Prop :=
  match front.plan.prime with
  | .fixed => True
  | .sampled _ =>
    ¬ Integer.HasSmallPrimeFactor front.selected ∧
      ∃ bases : List ℕ, bases.length = Integer.strongTestCount ∧
        ∀ base ∈ bases, 2 ≤ base ∧ base ≤ front.selected - 2 ∧
          Integer.StrongProbablePrime front.selected base

/-- The field $\mathbb{F}_q$ of the selected modulus. -/
def field : Field := .prime front.lowerBound front.selected

/-- Whether the plan has an auxiliary commitment: more than one level. -/
def auxiliary : Bool := (auxiliaryVariables front.plan).isSome

/-- The prime phase: the work-reservation check, then for a sampled prime the projection nonce
and the sampler's draws, which are never empty.
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs::verify_stream` -/
def primeEvents : List Event :=
  [.check .workReservation] ++
    match front.plan.prime with
    | .sampled choice =>
      [.squeeze ⟨.primeSampler, .sampler front.plan.rank choice front.layout.logBound,
        .projection (Integer.Planner.projectionBits front.layout front.plan.rank choice),
        [group (.linear front.primeDraws) 0], []⟩]
    | .fixed => []

/-- The integer argument over $\mathbb{F}_q$: $\tau \| \eta$ at loss $m + [E > 1]$, $m$ quadratic
zerocheck rounds, the $3E$ terminal claims and their check, the $3E$ coefficients $\lambda$ at
loss 1, $n$ quadratic inner rounds, and the value $u$ with the inner check.
`crates/binary-jolt-verifier/src/bitz/piop/verify.rs::run` -/
def arithmeticEvents : List Event :=
  let field := front.field
  fieldDraw .fqJoint field (.phase 1)
      [group (.point front.plan.logSlots) 0 ++ group (.linear (front.equations - 1)) 0] ++
    sumcheck ⟨.fqOuter, field, front.plan.logSlots, 2, [], [], []⟩ ++
    [.absorb .fqClaims, .check .fqResidual] ++
    fieldDraw .fqLambda field (.phase 1) [group (.linear (3 * front.equations)) 0] ++
    sumcheck ⟨.fqInner, field, front.plan.logBits, 2, [], [], []⟩ ++
    [.absorb .fqValue, .check .fqInner]

/-- The auxiliary commitment of a plan with more than one level: its root and the sample
positions with their answers.
`crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::commit_stream` -/
def auxiliaryCommitEvents : List Event :=
  if front.auxiliary then
    [.check .auxiliaryCommitment, .absorb .auxiliaryRoot] ++
      draw .auxiliarySamples .opening [group (.linear front.commitSamples) 0] ++
      [.absorb .auxiliaryAnswers]
  else []

/-- The exponent forest: the partials, the column point of $C$ coordinates, the asserted roots,
the slot point of $s$ coordinates, then per layer its rounds of degree 4, its children and the
two-coordinate child point, and finally the leaves, the combination of the $3(L - 1) + 2$ claim
tables and the splits.
`crates/binary-jolt-verifier/src/bitz/exponent/mod.rs::open_root`,
`crates/binary-jolt-verifier/src/bitz/exponent/gkr.rs::verify_forest`,
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_prepared_stream` -/
def exponentEvents : List Event :=
  front.plan.toExponentSchedule.toList.flatMap fun schedule =>
    [.check .exponentTarget, .absorb .exponentPartials] ++
      draw .exponentColumn (.phase 1) [group (.point schedule.maxColumnLog) 0] ++
      (if 0 < schedule.nonterminalCount then [.absorb .exponentRoots] else []) ++
      draw .exponentSlot (.phase 1) [group (.point schedule.slotLog) 0] ++
      (List.range schedule.layerCount).flatMap (fun layer =>
        sumcheck ⟨.exponentLayer layer, .binary, schedule.parentVars layer, 4, [], [], []⟩ ++
          [.absorb (.exponentChildren layer), .check (.layerProduct layer)] ++
          draw (.exponentChild layer) (.phase 1) [group (.point 2) 0]) ++
      [.absorb .leaves, .check .leafClaim, .check .combinationGrind] ++
      draw .combination (.phase 1) [group (.linear (3 * schedule.nonterminalCount + 2)) 0] ++
      [.absorb .splits, .check .splitSum]

/-- **The BitZ front before Spartan**, in verifier order. It always draws the $3E \ge 3$
coefficients $\lambda$, so it is never empty.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_prepared_stream` -/
def events : List Event :=
  front.primeEvents ++ front.arithmeticEvents ++ front.auxiliaryCommitEvents ++
    front.exponentEvents

/-- The groups of the sparse coefficients, each block's classes in their own relations: a
comparison draws $\tau$ ($\ell$), $\xi$ (6), $\alpha$ and $\beta$ at loss $\ell + 7$, a decoder its
two piece coefficients at loss 1, and a sign extension $\tau$ and $\xi$ at loss $\ell + 6$.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparseGeometry::new` -/
def sparseGroups : List ChallengeGroup :=
  (front.blocks.zipIdx.flatMap fun (block, index) =>
    (if SparseShape.hasComparison block.opcode then
      group (.point block.logCapacity) (3 * index) ++ group (.point 6) (3 * index) ++
        group (.linear 2) (3 * index)
    else []) ++
    (if SparseShape.hasDecoder block.opcode then group (.linear 2) (3 * index + 1) else []) ++
    (if block.opcode.integerClass.signExtension.isSome then
      group (.point block.logCapacity) (3 * index + 2) ++ group (.point 6) (3 * index + 2)
    else []))

/-- The groups of the auxiliary coefficients, one per nonterminal level in their own relation,
present only with an auxiliary commitment. -/
def auxiliaryGroups : List ChallengeGroup :=
  if front.auxiliary then
    group (.linear (front.plan.levels.length - 1)) (3 * front.blocks.length)
  else []

/-- The groups that the sparse prologue's nonce prices: the sparse and auxiliary coefficients.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::rows` -/
def prologueGroups : List ChallengeGroup := front.sparseGroups ++ front.auxiliaryGroups

/-- **The sparse prologue before F2**, in Rust's order. With a positive loss, the nonce, the
absorbed tag and the grind check; then the decoder-input check and the sparse coefficients; then,
with an auxiliary commitment, the auxiliary-term check and the auxiliary coefficients. Both draws
are covered by the one nonce.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_batch`,
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::verify`,
`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::AuxDraw::new` -/
def sparseEvents : List Event :=
  (if coordinates front.prologueGroups = 0 then []
  else [.phase .sparsePrologue front.prologueGroups, .absorb .prologueTag,
    .check .prologueGrind]) ++
    [.check .sparseInputs] ++ draw .sparsePrologue .covered [front.sparseGroups] ++
    (if front.auxiliary then
      .check .auxiliaryTerms :: draw .auxiliaryCoefficients .covered [front.auxiliaryGroups]
    else [])

/-- The sparse and auxiliary members of Spartan's outer Sum-check. -/
def outerMembers : List (List ℕ) :=
  front.blocks.flatMap sparseDegrees ++
    (auxiliaryVariables front.plan).toList.map fun rounds => List.replicate rounds 2

/-- **The auxiliary WHIR opening** of a plan with more than one level, after the trace opening:
each draw of the WHIR schedule after its grind bits. Its absorbs and checks belong to the WHIR
analysis.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream`,
`crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::open_stream` -/
def openingEvents : List Event :=
  if front.auxiliary then
    front.opening.flatMap fun whir =>
      draw (.auxiliaryOpening whir.site) (.whir whir.bits) [group (.linear whir.coordinates.val) 0]
  else []

end FrontShape

end BinaryJoltQed.Piop.Ledger.Epoch1
