import BinaryJoltQed.Piop.Integer.Defs.Configured
import BinaryJoltQed.Piop.Integer.Defs.PrimePlan
import BinaryJoltQed.Piop.Integer.Exponent.Defs.Schedule
import BinaryJoltQed.Piop.Integer.Records.Defs.Layout
import BinaryJoltQed.Verifier.Decode

/-!
# The prime schedule selected for an M layout

The planner chooses a prime source for each possible maximum row exponent. It compares the
expected grinding work of the five intervals before checking the grinding limits. For each
admissible source it prices the exponent levels, the prime-field checks, the sparse checks and
the sampler. The transcript meter reserves all of this work except the expected sampler charge.

## Main definitions

* `Planner.layoutProducts`, `Planner.sparseCost`: the costs that depend on the record layout.
* `Planner.intervalWork`, `Planner.ChoosesSource`: the choice of prime source and the grind caps.
* `Planner.reservation`, `Planner.score`: the work reservation and the planner's tie breaks.
* `Planner.primaryLayout` is the P1 layout of the declared capacities.
* `Planner.rowLogCap` is the tiered cap on the largest row exponent.
* `Planner.SelectedLayout` permits the shared placement only if the P1 attempt returns
  `NoSchedule`. It checks the live binding of the selected reservation.
* `PrimeSchedule.MatchesPlanner` prices the selected layout at the incoming transcript cursor.

## Main results

The security statements for the planned front are in `Piop/Integer/Statements.lean`.
-/

namespace BinaryJoltQed.Piop.Integer

open Records

namespace Planner

/-! ### Work of the record layout -/

/-- The prime-field products and largest block height of each M rectangle, indexed by opcode,
first column and log width. Missing entries reject a placement with no weight calculation.
`crates/binary-jolt-verifier/src/bitz/piop/weight/plans.rs::PLANS` -/
def rectangleCost (opcode : MOpcode) (firstColumn logWidth : ℕ) : Option (ℕ × ℕ) :=
  match opcode.index.val, firstColumn, logWidth with
  | 0, 0, 8 | 3, 0, 8 => some (5, 6)
  | 1, 0, 8 => some (29, 6)
  | 2, 0, 8 => some (22, 6)
  | 4, 0, 9 => some (39, 6)
  | 4, 256, 1 => some (2, 0)
  | 4, 0, 8 => some (28, 6)
  | 5, 0, 9 | 7, 0, 9 => some (14, 6)
  | 5, 256, 0 | 7, 256, 0 => some (0, 0)
  | 5, 0, 8 | 7, 0, 8 => some (4, 6)
  | 6, 0, 9 => some (43, 6)
  | 6, 256, 6 => some (8, 6)
  | 6, 0, 8 => some (30, 6)
  | 8, 0, 7 => some (5, 5)
  | 9, 0, 8 => some (35, 5)
  | 9, 128, 1 => some (2, 0)
  | 9, 0, 7 => some (25, 5)
  | 10, 0, 8 | 12, 0, 8 => some (13, 5)
  | 10, 128, 0 | 12, 128, 0 => some (0, 0)
  | 10, 0, 7 | 12, 0, 7 => some (4, 5)
  | 11, 0, 8 => some (39, 5)
  | 11, 128, 5 => some (7, 5)
  | 11, 0, 7 => some (27, 5)
  | _, _, _ => none

/-- The number of forms with a nonzero constant in the block's equations.
`crates/binary-jolt-verifier/src/bitz/piop/claims.rs::constant_forms` -/
def constantForms (block : Block) : ℕ :=
  (block.opcode.integerClass.equations.map fun equation =>
    ([equation.left, equation.right, equation.output].filter fun form =>
      decide (form.constantTerm ≠ 0)).length).sum

/-- The sizes of the dyadic tiles in a live prefix, given by the positions of its set bits. -/
def tileLogs (live : ℕ) : List ℕ :=
  (List.range live.size).filter live.testBit

/-- The planner includes every reserved opcode in catalogue order, even at zero live count.
`crates/binary-jolt-verifier/src/bitz/plan/layout.rs::Present::all` -/
def presentOpcodes (layout : MLayout) : List MOpcode :=
  MOpcode.all.filter fun opcode => decide (layout.capacities opcode ≠ 0)

/-- The most set bits of a record count up to a capacity: the set bits of the capacity, or the
exponent of its highest bit when that is larger.
`crates/binary-jolt-arith/src/family/capacity.rs::tile_charge` -/
def tileCharge (capacity : ℕ) : ℕ :=
  max (tileLogs capacity).length (Nat.log 2 capacity)

/-- **The number of prime-field multiplications in the modular prefix.** A P1 layout charges
every block's weight and constants and every piece's record factor and position, and charges
each piece's weight plan once, at its class's highest rank span. The shared layout uses each
class's whole plan, padded to the common width, and prices both walks over the tiles that any
live count up to the capacity can need.
`crates/binary-jolt-verifier/src/bitz/plan/frontend.rs::multiplications`,
`crates/binary-jolt-verifier/src/bitz/plan/frontend.rs::shared_multiplications` -/
def layoutProducts (layout : MLayout) : Option ℕ := do
  let common := 3 * layout.logSlots + 5 * layout.equationCount + 2 * layout.logBits
  match layout.placement with
  | .perClass rectangles =>
    let blocks := (layout.blocks.map fun block =>
      let constants := constantForms block
      (layout.logSlots - block.logCapacity) + constants +
        (if 0 < constants ∧ block.logCapacity < layout.logSlots then 1 else 0)).sum
    let prices ← rectangles.mapM fun rectangle => do
      let block ← layout.blocks[rectangle.block]?
      let position := layout.logBits - (rectangle.logWidth + block.logCapacity)
      let factor := 2 * block.logCapacity + position
      if layout.rankStarts.getD rectangle.block 0 = 0 then
        let (products, height) ← rectangleCost block.opcode rectangle.firstBit rectangle.logWidth
        pure (products + factor, height)
      else pure (factor, 0)
    let height := (prices.map Prod.snd).foldr max 0
    return common + blocks + (prices.map Prod.fst).sum + 2 * (height - 1)
  | .shared logWidth _ =>
    let prices ← layout.blocks.mapM fun block => do
      let width := Nat.clog 2 block.opcode.integerClass.logicalBits
      let (products, _) ← rectangleCost block.opcode 0 width
      pure (products + (logWidth - width) + constantForms block + 2)
    let tiles := ((presentOpcodes layout).map fun opcode => tileCharge (layout.capacities opcode)).sum
    let edges := 2 * (tiles - 1) + (layout.logSlots - 1)
    let tileWork := 2 * edges + 3 * layout.logSlots + tiles
    let reserved := (4 + 2 * layout.blocks.length) * layout.logSlots
    return common + 10 + prices.sum + max tileWork reserved

/-- The number of prime-field equations summed over present classes. A count larger than the
number of classes means that the joint challenge includes guard coefficients.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_present` -/
def equationRows (layout : MLayout) : ℕ :=
  ((presentOpcodes layout).map fun opcode => opcode.integerClass.equations.length).sum

/-- The number of elements and rounds charged for the late sparse checks. A class's sparse
domain has $\lceil \log_2 B \rceil$ record bits for its capacity $B$. A comparison uses six
bit coordinates. The decoder alone uses five if only REMW is present.
`crates/binary-jolt-verifier/src/bitz/plan/late.rs::SparseDims::of`,
`crates/binary-jolt-verifier/src/bitz/plan/late.rs::Placement` -/
def sparseCost (layout : MLayout) : ℕ × ℕ :=
  let comparisons := (presentOpcodes layout).filter fun opcode =>
    opcode.integerClass.comparison.isSome
  let decoders := (presentOpcodes layout).filter fun opcode => decide (opcode.shape = .rem)
  let logOf := fun opcode => Nat.clog 2 (layout.capacities opcode)
  let comparisonLog := (comparisons.map logOf).foldr max 0
  let decoderLog := (decoders.map logOf).foldr max 0
  if !comparisons.isEmpty then
    (30 + 5 * comparisonLog + 4 * (decoderLog - comparisonLog), 12 + max comparisonLog decoderLog)
  else if decoders.isEmpty then (0, 0)
  else
    let bitLog := (decoders.map fun opcode => Nat.log 2 opcode.width).foldr max 0
    (2 * bitLog + 12 + 4 * decoderLog, bitLog + 6 + decoderLog)

/-! ### Prime selection and admissibility -/

/-- Each prime-field challenge's loss and multiplicity, in transcript order. The planner
counts one unit of grind work for an empty joint draw even though the protocol omits the draw.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::FqSites::sites` -/
def challengeSites (layout : MLayout) : List (ℕ × ℕ) :=
  let guards := if (presentOpcodes layout).length < equationRows layout then 1 else 0
  [(layout.logSlots + guards, 1), (2, layout.logSlots), (1, 1), (2, layout.logBits)]

/-- The cost $2^g$ of the least grind satisfying $2^g q ≥ 2^{128} c$ for loss $c$ at modulus
$q$. All moduli under consideration are at least $2^{64}$.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::exact_q_grind` -/
def grindWork (modulus loss : ℕ) : ℕ :=
  2 ^ Nat.clog 2 ((2 ^ 128 * loss + modulus - 1) / modulus)

/-- The total grinding work at a known modulus.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::FqSites::fixed_work` -/
def siteWork (layout : MLayout) (modulus : ℕ) : ℕ :=
  ((challengeSites layout).map fun site => site.2 * grindWork modulus site.1).sum

/-- The projection grind of an interval, including the error of accepting a composite.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::projection_grind` -/
def projectionBits (layout : MLayout) (rank : Fin 12) (choice : Fin 5) : ℕ :=
  projectionGrindBitsOf (primeFactorCap (modulusLowAt rank choice) layout.logBound)
    (publishedPrimeCountFloor rank choice)

/-- The common denominator of the expected grinding costs. Every interval has length
$(8-e)2^{125-r}$ for $2 ≤ e ≤ 6$ and $1 ≤ r ≤ 12$. -/
def grindScale : ℕ := 60 * 2 ^ 124

/-- **Expected work for one interval**, in units of $1/\texttt{grindScale}$. Rust averages the
prime-field grind over all integers in the interval and adds the projection grind once.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::FqSites::expected_work`,
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::PrimeSource::choose` -/
def intervalWork (layout : MLayout) (rank : Fin 12) (choice : Fin 5) : ℕ :=
  let low := modulusLowAt rank choice
  let high := modulusHighAt rank
  let bits := projectionBits layout rank choice
  let projection := if bits = 0 then 0 else 2 ^ bits
  projection * grindScale +
    (grindScale / (high - low)) * ∑ modulus ∈ Finset.Ico low high, siteWork layout modulus

/-- The expected replay charge rounded up, for each published interval. The entries evaluate
the default version's fixed-point formula with 64 fractional bits, truncating each product and
division before rounding the total up. The row is $r_{\max}-1$, the column is $e-2$.
`crates/binary-jolt-verifier/src/bitz/plan/sampler.rs::expected_charge`,
`crates/binary-jolt-verifier/src/bitz/plan/tables.rs::INTERVALS` -/
def samplerCharge : Fin 12 → Fin 5 → ℕ :=
  ![![22452, 22482, 22396, 22412, 22326],
    ![22156, 22187, 22101, 22117, 22031],
    ![21993, 22023, 21939, 21954, 21869],
    ![21831, 21860, 21777, 21791, 21707],
    ![21668, 21698, 21615, 21629, 21545],
    ![21506, 21535, 21453, 21467, 21383],
    ![21214, 21242, 21161, 21174, 21091],
    ![21052, 21081, 21000, 21013, 20930],
    ![20891, 20919, 20839, 20852, 20770],
    ![20731, 20758, 20679, 20692, 20610],
    ![20570, 20597, 20519, 20531, 20450],
    ![20280, 20307, 20229, 20241, 20160]]

/-- The planner uses a fixed prime precisely when the defect width is below its binary logarithm.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::PrimeSource::choose` -/
def fixedSource (layout : MLayout) (rank : Fin 12) : Bool :=
  decide (layout.logBound < Nat.log 2 (fixedPrimeAt rank))

/-- **The chosen prime passes the policy.** For a sampled source, the first minimum of the
five costs wins. The projection and every present prime-field challenge must fit 22 grind bits
at the smallest modulus. A fixed source has no interval choice or projection grind.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::PrimeSource::choose`,
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::PrimeSource::admissible`,
`crates/binary-jolt-verifier/src/grinding/policy.rs::BITZ_PRIME_MAX_BITS` -/
def ChoosesSource (layout : MLayout) (rank : Fin 12) (choice : Fin 5) : Prop :=
  let smallest := if fixedSource layout rank then fixedPrimeAt rank else modulusLowAt rank choice
  (∀ site ∈ challengeSites layout, site.2 ≠ 0 → grindWork smallest site.1 ≤ 2 ^ 22) ∧
    (fixedSource layout rank = false →
      projectionBits layout rank choice ≤ 22 ∧
      ∀ other, intervalWork layout rank choice < intervalWork layout rank other ∨
        (intervalWork layout rank choice = intervalWork layout rank other ∧ choice ≤ other))

/-! ### Work, proof size and the order of candidate schedules -/

variable {logBits : ℕ} (levels : ExponentSchedule logBits)

/-- The work of one level outside the shared forest, in units of $1/25$ of a weight unit.
At later levels only one base per 128 rows needs a fresh exponentiation. A terminal level
also checks each disclosed partial.
`crates/binary-jolt-verifier/src/bitz/plan/schedule.rs::counts` -/
def levelWork (level : ℕ) : ℕ :=
  let rows := 2 ^ levels.logRows level
  let terminal := decide (level = levels.terminal)
  let columns := if terminal then 2 ^ levels.columnLog level else 0
  let seeds := if level = 0 then rows else rows / 128
  let derived := if level ≠ 0 ∧ 7 ≤ levels.logRows level then rows - seeds else 0
  let binaryProducts := 3 * rows + 2 * derived +
    (if terminal then 2 + 3 * columns else 3 + 3 * 128)
  let primeProducts := seeds + columns
  let powers := primeProducts + (if level = 0 ∧ level ≠ levels.terminal then 1 else 0)
  25 * binaryProducts + 41 * primeProducts + 375 * powers

/-- The number of rounds over all layers of the arity-four forest.
`crates/binary-jolt-verifier/src/bitz/plan/schedule.rs::batch_counts` -/
def forestRounds : ℕ :=
  ((List.range levels.layerCount).map levels.parentVars).sum

/-- The planner's byte charge before the auxiliary closing. It charges three words
per equation summed across classes (`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_present`).
The wire takes three per equation slot, the maximum across classes
(`crates/binary-jolt-verifier/src/bitz/piop/verify.rs::verify`). The forest sends a root per
nonterminal level, four elements per round and per layer, and one leaf value per slot.
`crates/binary-jolt-verifier/src/bitz/plan/schedule.rs::ScheduleRequest::select`,
`crates/binary-jolt-verifier/src/bitz/exponent/batch.rs::BatchGeometry::sent_values` -/
def plainBytes (layout : MLayout) : ℕ :=
  let forest := levels.nonterminalCount + 4 * (forestRounds levels + levels.layerCount) +
    levels.slotCount
  let modular := 3 * equationRows layout + 2 * layout.logSlots + 2 * layout.logBits + 1
  let partials := 2 ^ levels.columnLog levels.terminal
  16 * (partials + forest + modular + (sparseCost layout).1)

/-- **The fixed work reservation** is the cost of all checks except the sampler, rounded up.
The transcript absorbs the input claim of each positive-dimensional Sum-check. Combining the
equations only squeezes one coefficient per equation. The default prices in units of
$1/25$ are 25 per binary product, 41 per prime-field product and 765 per permutation.
`crates/binary-jolt-verifier/src/bitz/plan/schedule.rs::ScheduleRequest::select`,
`crates/binary-jolt-verifier/src/bitz/leaves.rs::combination_transcript_bytes` -/
def reservation (layout : MLayout) (products : ℕ) : ℕ :=
  let inputs := ((List.range levels.layerCount).filter fun layer =>
    decide (0 < levels.parentVars layer)).length +
    (if layout.logSlots = 0 then 0 else 1) + (if layout.logBits = 0 then 0 else 1)
  let absorbed := plainBytes levels layout + 16 * inputs
  let squeezed := 16 * levels.equationCount
  let (lateElements, lateRounds) := sparseCost layout
  let rounds := forestRounds levels
  let permutations := rounds + lateRounds + layout.logSlots + layout.logBits + 3 +
    (absorbed + 127) / 128 + (squeezed + 127) / 128
  let levelTotal := ((List.range levels.levelCount).map (levelWork levels)).sum
  let scaled := levelTotal + 25 * (5 * rounds + 6 * levels.layerCount + lateElements) +
    41 * products + 765 * permutations
  (scaled + 24) / 25

/-- The auxiliary capacity exponent. With two or more tables, the smaller tables together
fit in the second half of the payload.
`crates/binary-jolt-verifier/src/bitz/plan/geometry.rs::aux_log_capacity` -/
def auxiliaryLog : ℕ :=
  levels.logBits 1 + (if 1 < levels.nonterminalCount then 1 else 0)

/-- The chosen rate exponent and the expected opening bytes (integer and fractional parts,
the latter in units of $2^{-128}$ bytes) for each feasible auxiliary capacity. These are the
minima of the published opening costs under the default symbol and rate caps, with ties going
to the smaller exponent. No rate fits beyond $2^{32}$ bits.
`crates/binary-jolt-verifier/src/bitz/plan/aux.rs::choose_rate`,
`crates/binary-jolt-verifier/src/bitz/plan/tables.rs::OPENING_BYTES` -/
def openingPrice : ℕ → Option (ℕ × ℕ × ℕ)
  | 8 => some (1, 267, 124780228516917811832672793250191246768)
  | 9 => some (1, 267, 124780228516917811832672793250191246768)
  | 10 => some (1, 428, 124780228516917811832672793250191246768)
  | 11 => some (1, 717, 124780228516917811832672793250191246768)
  | 12 => some (1, 1262, 124780228516917811832672793250191246768)
  | 13 => some (1, 2383, 124780228516917811832672793250191246768)
  | 14 => some (1, 4464, 124780228516917811832672793250191246768)
  | 15 => some (1, 8593, 124780228516917811832672793250191246768)
  | 16 => some (1, 16946, 124780228516917811832672793250191246768)
  | 17 => some (8, 24758, 144933174333972667199434664641832129816)
  | 18 => some (8, 25615, 195871457533734111170981025792898815352)
  | 19 => some (8, 27670, 176376539739133771104203309786979293028)
  | 20 => some (7, 32773, 195871457533734111170981025792898815352)
  | 21 => some (6, 40650, 212137873836632581918472239384202493260)
  | 22 => some (5, 54139, 335824349901894697799712906930927774806)
  | 23 => some (4, 65954, 70566089830998042176554217396032242042)
  | 24 => some (4, 71862, 260489380115872542713022739797651347648)
  | 25 => some (4, 77685, 170022157803091496109065103746930287523)
  | 26 => some (4, 85307, 244850898981645467235909898228772912408)
  | 27 => some (4, 91163, 248080404932573846745259864809089768019)
  | 28 => some (4, 97067, 55497969096655456378700455218087168633)
  | 29 => some (4, 103358, 309569637992467107583158252492987391843)
  | 30 => some (3, 128954, 47692777208900357565012887164910893817)
  | 31 => some (2, 172175, 106084414000584977030950489642874233721)
  | 32 => some (1, 277843, 265325806648746644491373749670991081357)
  | _ => none

/-- The selected rate exponent and the full closing cost in units of $2^{-128}$ bytes.
The verifier adds the root and the linear reduction to the opening price.
`crates/binary-jolt-verifier/src/bitz/plan/aux.rs::closing` -/
def closingPrice (capacity : ℕ) : Option (ℕ × ℕ) := do
  let (rate, whole, fraction) ← openingPrice capacity
  let reduction := 16 * (2 * (capacity - 7) + 128)
  return (rate, (64 + reduction + whole) * 2 ^ 128 + fraction)

/-- The expected closing cost in units of $2^{-128}$ bytes and the number of symbol bytes.
One level needs no auxiliary commitment. More levels require a feasible opening price.
`crates/binary-jolt-verifier/src/bitz/plan/aux.rs::closing` -/
def auxiliaryCost : Option (ℕ × ℕ) := do
  if levels.nonterminalCount = 0 then return (0, 0)
  let capacity := auxiliaryLog levels
  let (rate, price) ← closingPrice capacity
  return (price, 2 ^ (capacity + rate) / 8)

/-- The total cost, including the rounded expected sampler charge. The fixed source never
runs the sampler. `crates/binary-jolt-verifier/src/bitz/plan/schedule.rs::ScheduleRequest::select` -/
def totalWork (layout : MLayout) (products : ℕ) (rank : Fin 12) (choice : Fin 5) : ℕ :=
  reservation levels layout products +
    (if fixedSource layout rank then 0 else samplerCharge rank choice)

/-- **The ordering of feasible schedules**: the combined cost, then expected proof bytes, total
work, expected grind, auxiliary symbol bytes, number of levels and the row exponents in order.
The combined cost adds to the expected bytes one byte per 64 work units, 512 bytes per level and
one byte per 65536 symbol bytes, all in units of $2^{-128}$ bytes.
`crates/binary-jolt-verifier/src/bitz/plan/schedule.rs::Score`,
`crates/binary-jolt-verifier/src/bitz/plan/schedule.rs::cost` -/
def score (layout : MLayout) (products : ℕ) (rank : Fin 12) (choice : Fin 5) : List ℕ :=
  let (closing, symbols) := (auxiliaryCost levels).getD (0, 0)
  let grind := if fixedSource layout rank then grindScale * siteWork layout (fixedPrimeAt rank)
    else intervalWork layout rank choice
  let bytes := plainBytes levels layout * 2 ^ 128 + closing
  let work := totalWork levels layout products rank choice
  [bytes + (work / 64 + 512 * levels.levelCount + symbols / 65536) * 2 ^ 128, bytes, work, grind,
    symbols, levels.levelCount] ++ (List.range levels.levelCount).map levels.logRows

/-- The largest row exponent the default version allows for a bit vector of $2^n$ bits: 9 up to
$n = 22$, 10 up to 26, 11 up to 28 and 12 above, and never more than $n$.
`crates/binary-jolt-verifier/src/bitz/plan/version.rs::BitzVersion::r_log_cap_for`,
`crates/binary-jolt-verifier/src/bitz/plan/schedule.rs::ScheduleRequest::fixed_costs` -/
def rowLogCap (logBits : ℕ) : ℕ :=
  min logBits (if logBits ≤ 22 then 9 else if logBits ≤ 26 then 10 else if logBits ≤ 28 then 11
    else 12)

/-- **A schedule passes the planner's limits.** The levels determine the row maximum used for
prime selection, which the tiered row cap bounds. The terminal-column cost is included in the
work cap, and an auxiliary commitment must have a feasible rate.
`crates/binary-jolt-verifier/src/bitz/plan/schedule.rs::ScheduleRequest::select` -/
def Feasible (layout : MLayout) (products : ℕ) (rank : Fin 12) (choice : Fin 5) : Prop :=
  levels.maxRowLog = rank.val + 1 ∧ rank.val + 1 ≤ rowLogCap logBits ∧
    levels.levelCount ≤ logBits - 8 + 1 ∧
    ChoosesSource layout rank choice ∧ (auxiliaryCost levels).isSome = true ∧
    totalWork levels layout products rank choice ≤ workBudget

/-! ### Selection of the logical layout -/

/-- **The P1 layout of the planned counts**: the slot spans and bit pieces of the counts under
the default widen mask. At planning time the counts are the declared capacities.
`crates/binary-jolt-verifier/src/bitz/plan/layout.rs::Layout::new`,
`crates/binary-jolt-arith/src/family/capacity/slots.rs::SlotSpans::new` -/
def primaryLayout (counts : MOpcode → ℕ) : MLayout :=
  p1Layout counts counts (optimalWidenMask counts)

/-- **The primary attempt fails in a way that permits a retry**: pricing succeeds and no schedule
at the primary dimension is feasible. A P1 vector above $2^{36}$ bits or a missing weight plan
rejects the plan without a retry.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected`,
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_present_with` -/
def AllowsFallback (primary : MLayout) : Prop :=
  primary.logBits ≤ 36 ∧ ∃ products, layoutProducts primary = some products ∧
    ∀ (chain : ExponentSchedule primary.logBits) rank choice,
      ¬ Feasible chain primary products rank choice

/-- The planner prices the selected geometry with all reserved ranks in use.
The shared layout keeps its dimensions and replaces the live tiles by the capacity tiles.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::prepare`,
`crates/binary-jolt-verifier/src/bitz/prepared.rs::selected_layout` -/
def reservedLayout (layout : MLayout) : MLayout :=
  let caps := layout.capacities
  match layout.placement with
  | .perClass _ => primaryLayout caps
  | .shared width _ =>
    ⟨caps, liveBlocks caps, layout.logSlots, layout.logBits, .shared width (canonicalTiles caps), []⟩

/-- The shared layout sizes the rows and columns from the reserved classes. Binding the
live counts changes the tiles and the population of each class. At most five low row bits
may index a source table, and each word table has at most 2,048 entries.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_shared`,
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::bind_bigint_counts` -/
def SharedLayout (layout : MLayout) : Prop :=
  let caps := layout.capacities
  let blocks := liveBlocks caps
  let logRecords := Nat.clog 2 (MOpcode.all.map caps).sum
  let width := Nat.clog 2 ((blocks.map fun block =>
    block.opcode.integerClass.logicalBits).foldr max 0)
  let logBits := logRecords + width
  let low := min 12 logBits - width
  layout = ⟨layout.counts, layout.classBlocks, logRecords, logBits,
    .shared width (canonicalTiles layout.counts), MOpcode.all.map caps⟩ ∧
    logRecords ≤ 28 ∧ logBits ≤ 36 ∧ low ≤ 5 ∧
    ∀ block ∈ blocks, 64 * 2 ^ min low (Nat.log 2 (caps block.opcode)) ≤ 2048

/-- The public trace must fit a nonempty reservation. The verifier selects P1 from the
capacities and tries shared rows only if P1 has no feasible schedule. It then checks that
the live counts fit and that binding them produces the configured layout exactly.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected`,
`crates/binary-jolt-verifier/src/bitz/prepared.rs::placed_layout`,
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::bind_bigint_counts` -/
def SelectedLayout (layout : MLayout) (logT : ℕ) : Prop :=
  let caps := layout.capacities
  let reserved := (MOpcode.all.map caps).sum
  1 ≤ logT ∧ logT ≤ Verifier.Decode.logTMax ∧ 0 < reserved ∧ reserved ≤ 2 ^ logT ∧
    (∀ opcode, layout.counts opcode ≤ caps opcode) ∧
    (layout = p1Layout caps layout.counts (optimalWidenMask caps) ∨
      (AllowsFallback (primaryLayout caps) ∧ SharedLayout layout))

end Planner

/-- **The planner prices the reservation and the verifier checks the bound system.**
The supplied levels must minimize the score among feasible chains for the reserved layout.
Rust precomputes a frontier to prune this search.
The reservation is the selected work minus its sampler charge. The cursor comes from the
transcript at entry, since the first absorb can cross a rate boundary.
`crates/binary-jolt-verifier/src/bitz/plan/schedule.rs::ScheduleRequest::select`,
`crates/binary-jolt-verifier/src/bitz/plan/schedule/generate.rs::frontier_bucket`,
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs::verify_planned` -/
def PrimeSchedule.MatchesPlanner (schedule : PrimeSchedule)
    (levels : ExponentSchedule schedule.system.logBits) (layout : MLayout) (cursor : LaneCursor)
    (logT : ℕ) : Prop :=
  let reserved := Planner.reservedLayout layout
  Planner.SelectedLayout layout logT ∧
  layout.Admitted ∧ (∃ hBound, schedule.system = layout.toIntegerSystem hBound) ∧
  reserved.logBits ≤ 36 ∧
  schedule.entryCursor = cursor ∧ cursor.absorbed ≤ laneRate ∧ cursor.squeezed ≤ laneRate ∧
  (cursor.absorbed = 0 ∨ cursor.squeezed = laneRate) ∧
  ∃ products, Planner.layoutProducts reserved = some products ∧
    Planner.Feasible levels reserved products schedule.rank schedule.choice ∧
    schedule.reservation = Planner.reservation levels reserved products ∧
    ∀ (other : ExponentSchedule schedule.system.logBits) rank choice,
      Planner.Feasible other reserved products rank choice →
        ¬ List.Lex (· < ·) (Planner.score other reserved products rank choice)
          (Planner.score levels reserved products schedule.rank schedule.choice)

end BinaryJoltQed.Piop.Integer
