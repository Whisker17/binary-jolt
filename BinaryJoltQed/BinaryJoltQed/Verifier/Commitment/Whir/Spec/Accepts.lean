import BinaryJoltQed.Verifier.Commitment.Whir.Spec.Shape
import BinaryJoltQed.Verifier.Commitment.Whir.Spec.Formulas
import BinaryJoltQed.Verifier.Commitment.Whir.Spec.Merkle

/-!
# WHIR acceptance for given challenges

This module states when the WHIR verifier accepts an opening, for a supplied list of
challenges. Acceptance here is deterministic: it does not run the transcript. Acceptance in the
duplex transcript also requires `Follows` over `openingEvents`, both in `Spec/Events.lean`.
That relation fixes the challenges by the transcript and checks every proof of work.

Acceptance has four parts. The commit state, the opening request, the proof and the draws must
have the shapes the schedule fixes. Every level's opened leaves must authenticate against the
level's root. At the last level, every folded leaf value must equal the final codeword at its
position. After the closing rounds, the running claim must equal a product of two values. They
are the final message's value at the closing point and the final weight.

The running claim starts as the bridge claim. At each level the verifier adds a batch of
claims and then runs the level's fold rounds. The batch at level $i > 0$ holds the folded leaf
values and sample values of level $i - 1$.

Many definitions here read arrays with `[i]!` and take a level index `i` as a plain number.
`Accepts` uses them below the number of levels, with one exception. `closingClaim` calls
`claimBefore` at the level count itself. That is safe because `claimBefore` at an index reads
only levels strictly below it. Each step reads the level before it and recurses on the earlier
levels.

The shape fields keep every level-array read in range. They do not bound the leaf bytes: a
shaped proof may open no leaves at all. The field `Accepts.opened` gives that bound. Through
`Opens.count`, `Opens.width` and `Leaves.size_eq`, each level holds one full leaf per opened
position. Past the end, a read gives the default: an empty level proof, empty level draws or 0.
A leaf element past the end of the leaf bytes reads as 0.

## Main definitions

* `rootAt`, `positionsAt`, `foldedAt`, `samplesAt`: the root, opened positions, folded values
  and samples of a level.
* `batchAt`, `claimRounds`, `claimBefore`, `closingClaim`: the running claim.
* `finalValues`, `finalWeight`: the two factors of the closing identity.
* `Accepts`: the verifier accepts.
* `Words`, `Reads`: a full table of codewords, and the proof's leaves agree with it.
* `openedOf`: the values an opening computes.

## Main results

This module states no theorems.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript

section Values

variable (state : State) (request : BitsOpening) (proof : Opening) (drawn : Draws)

/-- The Merkle root of level `i`. Level 0 uses the commitment's root. Level $i + 1$ uses the
root that level $i$'s message sends. A final message sends no root, and then the commitment's
root stands in. Under `Accepts` that case never arises. -/
def rootAt : Nat → Digest
  | 0 => state.root
  | i + 1 =>
    match (proof.levels[i]!).message with
    | .next root _ _ => root
    | .final .. => state.root

/-- The opened positions of level `i`, from its position draws.
`crates/binary-jolt-verifier/src/whir/challenge.rs::draw_positions` -/
def positionsAt (i : Nat) : Array Nat :=
  (state.schedule.levels[i]!).positionsSpec (drawn.levels[i]!).words

/-- The folded value $c_x$ at each opened position $x$ of level `i`. It is the fold of the leaf
at $x$ by the level's round challenges, plus the overflow correction at $\beta(x)$. The leaf
at $x$ is the next leaf of the proof, in position order.
`crates/binary-jolt-verifier/src/whir/fold.rs::folded_leaf_view` -/
noncomputable def foldedAt (i : Nat) : Array F128 :=
  (positionsAt state drawn i).mapIdx fun leaf position =>
    foldSpec (drawn.levels[i]!).rounds.toList ((proof.levels[i]!).leaves.elem leaf)
        (ofRaw position) +
      overflowSpec (state.schedule.levels[i]!).c (proof.levels[i]!).message.overflow
        (ofRaw position)

/-- The out-of-domain samples that level `i` sends for level $i + 1$: each drawn point with the
value the proof claims there. The last level sends none. -/
def samplesAt (i : Nat) : Array (F128 × F128) :=
  match (proof.levels[i]!).message with
  | .next _ _ values => (drawn.levels[i]!).points.zip values
  | .final .. => #[]

/-- The batch added to the running claim at the start of level `i`. At level 0 it holds the
commit samples, combined with $\gamma_0$, and no positions. At level $i + 1$ it holds the
positions, folded values and samples of level $i$. Its challenges $\lambda$ and $\gamma$ are
level $i + 1$'s batching draws.
`crates/binary-jolt-verifier/src/whir/verify/body.rs::Walk::enter` -/
noncomputable def batchAt : Nat → Batch
  | 0 =>
    { lam := 0
      gam := drawn.gamma₀.getD 0
      offset := 0
      positions := #[]
      values := #[]
      samples := state.samples }
  | i + 1 =>
    let seeds := (drawn.levels[i + 1]!).seeds.getD (0, none)
    { lam := seeds.1
      gam := seeds.2.getD 0
      offset := state.schedule.offset (i + 1)
      positions := positionsAt state drawn i
      values := foldedAt state proof drawn i
      samples := samplesAt proof drawn i }

/-- The running claim after the rounds `rounds` with their challenges, from the claim $\sigma$.
Each round applies `claimSpec`. -/
def claimRounds (σ : F128) (rounds : Array Round) (challenges : Array Challenge) : F128 :=
  (rounds.toList.zip challenges.toList).foldl
    (fun claim roundAndChallenge => claimSpec claim roundAndChallenge.1 roundAndChallenge.2) σ

/-- The running claim before the batch of level `i`. It starts as the bridge claim
$\tau(s, \alpha)$, from the partials at the last column coordinate $\rho_7$. Each level adds
its batch and then runs its fold rounds. The request's column point has 8 coordinates under
`Accepts`, which makes `columnPoint[7]!` the last one.
`crates/binary-jolt-verifier/src/whir/bridge.rs::tau` -/
noncomputable def claimBefore : Nat → F128
  | 0 => tauSpec (partialsSpec request.columns request.columnPoint[7]!) drawn.alpha
  | i + 1 =>
    claimRounds (claimBefore i + (batchAt state proof drawn i).claimSpec)
      (proof.levels[i]!).rounds (drawn.levels[i]!).rounds

/-- The running claim after the closing rounds. -/
noncomputable def closingClaim : F128 :=
  claimRounds (claimBefore state request proof drawn state.schedule.levels.size)
    proof.closingRounds (drawn.closing.map .scalar)

/-- The final values the last level sends, or none if its message is not final. -/
def finalValues : Array F128 :=
  match (proof.levels[state.schedule.levels.size - 1]!).message with
  | .final values _ => values
  | .next .. => #[]

/-- The final weight $\Omega(q)$ at the final point $q$: the bridge weight plus every batch's
weight. The bridge weight uses the table's opening point $(\rho_7, \text{row point})$.
`crates/binary-jolt-verifier/src/whir/verify/body.rs::OpeningBody::run` adds the two parts, and
`crates/binary-jolt-verifier/src/whir/verify/body.rs::Walk::weight` sums the batch weights. -/
noncomputable def finalWeight : F128 :=
  bridgeSpec (#[request.columnPoint[7]!] ++ request.rowPoint) drawn.point drawn.alpha +
    ((List.range state.schedule.levels.size).map
      fun i => (batchAt state proof drawn i).weight drawn.point).sum

/-- The WHIR verifier accepts the opening `proof` of the request `request` against the commit
state `state`. It does so for the supplied challenges `drawn`. This predicate is deterministic. It
bounds the nonce sizes but does not run the transcript or check any proof of work. Acceptance in the
duplex transcript also requires `Follows` over `openingEvents` (`Spec/Events.lean`). The shape
fields come first, and the later fields read level arrays only in range.
`crates/binary-jolt-verifier/src/whir/verify.rs::opening_body` -/
structure Accepts : Prop where
  /-- The commit state is consistent. -/
  retained : state.WellFormed
  /-- The proof names the commitment's parameter set. -/
  parameters : proof.parameters = state.parameters
  /-- The request's geometry is the commitment's. -/
  geometry : request.geometry = state.geometry
  /-- The request has 8 column coordinates. -/
  columnPoint : request.columnPoint.size = 8
  /-- The request has one row coordinate per row variable. -/
  rowPoint : request.rowPoint.size = state.geometry.logRows
  /-- The request claims 256 column values. -/
  columns : request.columns.size = 256
  /-- The proof has the schedule's shape. -/
  shape : proof.Shaped state.schedule
  /-- The draws have the schedule's counts. -/
  draws : drawn.Shaped state.schedule
  /-- The final point has $\mu$ coordinates. -/
  pointSize : drawn.point.size = state.schedule.mu
  /-- Every level's leaves authenticate against the level's root at its opened positions. -/
  opened : ∀ i (hLevel : i < state.schedule.levels.size),
    let levelProof := proof.levels[i]'(by rw [shape.levels]; exact hLevel)
    Opens state.suite (rootAt state proof i) state.schedule.levels[i].d
      state.schedule.levels[i].leafBytes (positionsAt state drawn i) levelProof.leaves
      levelProof.digests
  /-- At the last level, each folded value is the final codeword at its position. -/
  final : foldedAt state proof drawn (state.schedule.levels.size - 1) =
    (positionsAt state drawn (state.schedule.levels.size - 1)).map fun position =>
      encode state.schedule.res (fun j => (finalValues state proof)[j]!) (ofRaw position)
  /-- The closing identity: the final claim is the final message at the closing point times
  the final weight. -/
  closing : closingClaim state request proof drawn =
    mleSpec (finalValues state proof) drawn.closing * finalWeight state request proof drawn

/-- A full table of codewords for a schedule. It gives one field element for each level $i$,
position and leaf element. Level $i$ has $2^{d_i}$ positions and $2^{k_i}$ elements per leaf. -/
abbrev Words (schedule : Schedule) :=
  (i : Fin schedule.levels.size) →
    Fin (2 ^ schedule.levels[i].d) → Fin (2 ^ schedule.levels[i].k) → F128

/-- The proof's opened leaves agree with the table `words`. For each level and each opened
position, every element of the opened leaf equals the table's entry. The read
`proof.levels[i]!` is in range when the proof has the schedule's shape. -/
def Reads (words : Words state.schedule) : Prop :=
  ∀ (i : Fin state.schedule.levels.size) (leaf : Fin (positionsAt state drawn i).size),
    ∃ position : Fin (2 ^ state.schedule.levels[i].d),
      position.val = (positionsAt state drawn i)[leaf] ∧
      ∀ element : Fin (2 ^ state.schedule.levels[i].k),
        words i position element = (proof.levels[i.val]!).leaves.elem leaf element

end Values

/-- The values an opening computes, grouped by kind as `Opened` collects them. When the schedule
has a level, the field `levelZero` equals the first entry of `batched`. A valid schedule has one
(`Schedule.valid_pos`). -/
noncomputable def openedOf (state : State) (request : BitsOpening) (proof : Opening)
    (drawn : Draws) : Opened :=
  let levelCount := state.schedule.levels.size
  let claimAfterBatch := fun i =>
    claimBefore state request proof drawn i + (batchAt state proof drawn i).claimSpec
  { levelZero := claimAfterBatch 0
    batched := (Array.range levelCount).map claimAfterBatch
    positions := (Array.range levelCount).map (positionsAt state drawn)
    folded := (Array.range levelCount).map (foldedAt state proof drawn)
    closing :=
      (closingClaim state request proof drawn,
        mleSpec (finalValues state proof) drawn.closing *
          finalWeight state request proof drawn) }

end BinaryJoltQed.Verifier.Whir
