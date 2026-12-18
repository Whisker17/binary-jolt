import BinaryJoltQed.Piop.Integer.Defs.Planner
import BinaryJoltQed.Piop.Integer.Exponent.Defs.Schedule
import BinaryJoltQed.Piop.Integer.Records.Defs.Layout
import BinaryJoltQed.Spec.Defs.Domain

/-!
# The BitZ plan selected by the declared M capacities

The verifier plans from the declared capacities, so the live counts can change without
replanning. It first tries the P1 layout, which gives each rank span of each present opcode its
own slots and packs the bit pieces. If no schedule fits the budget, it tries one shared block of
reserved records. In either layout it prices the level chains on the published frontier, using
the integer protocol's class equations, defect bounds and prime tables.

## Main definitions

* `BitzPlan.toMLayout` gives the integer argument's planned layout, including the positions of
  the bits.
* `BitzPlan.toExponentSchedule` recovers the schedule used for both pricing and verification.
* `choosePrime` selects a fixed prime or the cheapest sampling interval for a row exponent.
* `priceSchedule` applies the work, grinding and auxiliary symbol limits.
* `selectedPlan` and `bitzPlanAdmitted` recompute the plan and check the header's choice.

## Main results

`Spec/Statements/Exponent.lean` states that every selected plan gives an exponent schedule.
-/

namespace BinaryJoltQed.Spec

open Verifier Piop.Integer
open Piop.Integer.Records (MOpcode MLayout Block Rectangle SharedTile liveBlocks p1Layout
  optimalWidenMask slotSpansWith dyadicExponents rectangleLogSize)

/-- The M classes with a positive capacity, in catalogue order.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::present_classes` -/
def presentClasses (counts : Fin mClassCount → ℕ) : List (Fin mClassCount) :=
  (List.finRange mClassCount).filter (counts · ≠ 0)

/-- The two ways to arrange the M records in the integer argument.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected` -/
inductive BitzLayout
  /-- The P1 layout: each rank span of each present class has its own slots. -/
  | primary
  /-- All reserved records share one block of slots of $2^{\mathrm{slotWidth}}$ bits each. -/
  | shared (slotWidth : ℕ)
  deriving DecidableEq, Repr

/-- The two prime sources, indexed by the published tables of the integer protocol.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::PrimeSource` -/
inductive BitzPrime
  /-- The fixed Proth prime at the largest row exponent. -/
  | fixed
  /-- The interval at the largest row exponent and the selected column of the prime table. -/
  | sampled (choice : Fin 5)
  deriving DecidableEq, Repr

/-- One level of the exponent schedule, with $2^{\mathrm{vars}}$ bits. -/
structure BitzLevel where
  /-- The number of variables of the level. -/
  vars : ℕ
  /-- The base-two logarithm of the number of rows. -/
  rows : ℕ
  deriving DecidableEq, Repr

/-- The plan for a nonempty M reservation. The verifier also needs the work reservation to
initialize the sampler's meter.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::BitzPlan` -/
structure BitzPlan where
  /-- The layout of the record slots. -/
  layout : BitzLayout
  /-- The base-two logarithm of the number of slots. -/
  logSlots : ℕ
  /-- The base-two logarithm of the length of the bit vector. -/
  logBits : ℕ
  /-- The exponent levels, in verifier order. -/
  levels : List BitzLevel
  /-- The largest row exponent minus one, indexing the twelve prime tables. -/
  rank : Fin 12
  /-- The prime source selected at this rank. -/
  prime : BitzPrime
  /-- The verifier work other than the expected sampler charge. -/
  reservation : ℕ
  /-- The negative binary logarithm of the auxiliary code rate, absent for one level. -/
  auxiliaryRate : Option ℕ
  deriving DecidableEq, Repr

/-- The largest row exponent of the selected levels. -/
def BitzPlan.maxRows (plan : BitzPlan) : ℕ := plan.rank.val + 1

/-- The multiple of $2^{j+1}$ formed by the bits strictly above bit $j$. This gives the
first local index of a part of size $2^j$. -/
private def higherBits (value j : ℕ) : ℕ := value / 2 ^ (j + 1) * 2 ^ (j + 1)

/-- The planned M tiles in shared slot order. Split each opcode's capacity into powers of two,
sort by decreasing size with ties in opcode order, and assign consecutive global offsets.
`crates/binary-jolt-arith/src/family/dyadic_tiles.rs::DyadicTiledTable::from_counts` -/
def mTiles (counts : Fin mClassCount → ℕ) : List SharedTile :=
  let tiles := MOpcode.all.flatMap fun opcode =>
    let count := counts opcode.index
    (dyadicSpans count).map fun exponent =>
      (⟨opcode, higherBits count exponent, exponent, 0⟩ : SharedTile)
  let ordered := tiles.mergeSort fun left right => decide (right.logSize ≤ left.logSize)
  ordered.zipIdx.map fun (tile, index) =>
    { tile with offset := ((ordered.take index).map fun prior => 2 ^ prior.logSize).sum }

/-- The integer argument's planned layout for the declared capacities `counts`: the P1 layout
under the default widen mask, or the shared layout with the tiles of the capacities. Both take
their dimensions from the plan, which equal the layout's own when the plan is selected. The
verifier later rebinds the live counts.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::from_bigint_plan`,
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::from_shared` -/
def BitzPlan.toMLayout (plan : BitzPlan) (counts : Fin mClassCount → ℕ) : MLayout :=
  let byOpcode := fun opcode : MOpcode => counts opcode.index
  match plan.layout with
  | .primary =>
    { p1Layout byOpcode byOpcode (optimalWidenMask byOpcode) with
      logSlots := plan.logSlots, logBits := plan.logBits }
  | .shared width =>
    ⟨byOpcode, liveBlocks byOpcode, plan.logSlots, plan.logBits, .shared width (mTiles counts), []⟩

/-! ### The cost of the integer equations -/

/-- The products of the weight polynomial for a rectangle of an M opcode. The three
entries count the products for the whole width, the larger part and the smaller part.
Multiplication classes always use their whole width.
`crates/binary-jolt-verifier/src/bitz/piop/weight/plans.rs::PLANS` -/
private def weightProducts (opcode : MOpcode) (logWidth : ℕ) : ℕ :=
  let costs : Fin 13 → ℕ × ℕ × ℕ :=
    ![(5,5,0), (29,29,0), (22,22,0), (5,5,0), (39,28,2), (14,4,0), (43,30,8),
      (14,4,0), (5,5,0), (35,25,2), (13,4,0), (39,27,7), (13,4,0)]
  let (whole, larger, smaller) := costs opcode.index
  let full := Nat.clog 2 opcode.integerClass.logicalBits
  if logWidth = full then whole else if logWidth + 1 = full then larger else smaller

/-- Each form with a nonzero constant takes one product in the block constant.
`crates/binary-jolt-verifier/src/bitz/piop/claims.rs::constant_forms` -/
private def constantForms (opcode : MOpcode) : ℕ :=
  (opcode.integerClass.equations.map fun equation =>
    ([equation.left, equation.right, equation.output].filter fun form =>
      decide (form.constantTerm ≠ 0)).length).sum

/-- The present opcodes of a layout and their planned counts, in catalogue order. -/
private def layoutClasses (layout : MLayout) : List MOpcode :=
  MOpcode.all.filter fun opcode => decide (layout.counts opcode ≠ 0)

/-- The most set bits of a record count up to a capacity.
`crates/binary-jolt-arith/src/family/capacity.rs::tile_charge` -/
private def tileCharge (capacity : ℕ) : ℕ :=
  max (dyadicExponents capacity).length (Nat.log 2 capacity)

/-- The verifier products over the prime field. The P1 layout pays for every block and piece,
for the weight plan of each piece once at its class's highest rank span, and for the highest
dyadic block of a word. The shared layout pays for the two walks of the tree of tiles that any
live count up to the capacities can need, with a minimum reservation for each present class.
`crates/binary-jolt-verifier/src/bitz/plan/frontend.rs::multiplications`,
`crates/binary-jolt-verifier/src/bitz/plan/frontend.rs::shared_multiplications` -/
private def frontProducts (layout : MLayout) : ℕ :=
  let slots := layout.logSlots
  let bits := layout.logBits
  let common := 3 * slots + 5 * layout.equationCount + 2 * bits
  match layout.placement with
  | .perClass rectangles =>
    let constants := (layout.blocks.map fun block =>
      let forms := constantForms block.opcode
      slots - block.logCapacity + forms +
        (if forms > 0 ∧ slots > block.logCapacity then 1 else 0)).sum
    let highest := fun (rectangle : Rectangle) => layout.rankStarts.getD rectangle.block 0 = 0
    let weights := (rectangles.map fun rectangle =>
      match layout.blocks[rectangle.block]? with
      | none => 0
      | some block =>
        (if highest rectangle then weightProducts block.opcode rectangle.logWidth else 0) +
          2 * block.logCapacity + (bits - rectangleLogSize layout.blocks rectangle)).sum
    let height := (layout.blocks.map fun block => Nat.log 2 block.opcode.width).foldr max 0
    common + constants + weights + 2 * (height - 1)
  | .shared width _ =>
    let weights := (layout.blocks.map fun block =>
      let full := Nat.clog 2 block.opcode.integerClass.logicalBits
      weightProducts block.opcode full + (width - full) + constantForms block.opcode + 2).sum
    let tiles := ((layoutClasses layout).map fun opcode => tileCharge (layout.counts opcode)).sum
    let edges := 2 * (tiles - 1) + (slots - 1)
    let walks := 2 * edges + 3 * slots + tiles
    common + 10 + weights + max walks ((4 + 2 * layout.blocks.length) * slots)

/-- The field elements and rounds of the late sparse checks, with comparison and packed
remainder records sharing the rounds in which both are present. A class's sparse domain has
$\lceil \log_2 B \rceil$ record bits for its planned count $B$.
`crates/binary-jolt-verifier/src/bitz/plan/late.rs::SparseDims::of`,
`crates/binary-jolt-verifier/src/bitz/plan/late.rs::Placement::elements`,
`crates/binary-jolt-verifier/src/bitz/plan/late.rs::Placement::rounds` -/
private def sparseCost (layout : MLayout) : ℕ × ℕ :=
  let comparisons := (layoutClasses layout).filter fun opcode =>
    opcode.integerClass.comparison.isSome
  let decoders := (layoutClasses layout).filter fun opcode => decide (opcode.shape = .rem)
  let logOf := fun opcode => Nat.clog 2 (layout.counts opcode)
  let comparisonLog := (comparisons.map logOf).foldr max 0
  let decoderLog := (decoders.map logOf).foldr max 0
  if !comparisons.isEmpty then
    (30 + 5 * comparisonLog + 4 * (decoderLog - comparisonLog), 12 + max comparisonLog decoderLog)
  else if !decoders.isEmpty then
    let bits := (decoders.map fun opcode => Nat.log 2 opcode.width).foldr max 0
    (2 * bits + 12 + 4 * decoderLog, bits + 6 + decoderLog)
  else (0, 0)

/-! ### Selection of the prime -/

/-- The loss and multiplicity of each challenge over the prime field. A second equation
requires guard weights in the joint draw.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::FqSites::sites` -/
private def primeSites (layout : MLayout) : List (ℕ × ℕ) :=
  [(layout.logSlots + (if 1 < layout.equationCount then 1 else 0), 1),
   (2, layout.logSlots), (1, 1), (2, layout.logBits)]

/-- A common denominator for the expected grinding work. Every interval length is a
power of two times an integer from two through six. -/
private def grindScale : ℕ := 60 * 2 ^ 128

/-- The scaled expected work of one challenge of loss `loss` for a uniform integer modulus
in $[\mathrm{low}, \mathrm{high})$. At difficulty $g$, count exactly the moduli above
the threshold $\mathrm{loss}\cdot 2^{128-g}$ that missed the previous threshold.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::FqSites::expected_work` -/
private def grindCost (low high loss : ℕ) : ℕ :=
  let total := ((List.range 129).map fun difficulty =>
    let threshold := loss * 2 ^ (128 - difficulty)
    let top := if difficulty = 0 then high else min high (2 * threshold)
    (top - max low threshold) * 2 ^ difficulty).sum
  total * grindScale / (high - low)

/-- The projection difficulty for this interval uses the integer protocol's bound on
the number of bad factors and its published prime-count floor.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::projection_grind` -/
private def projectionBits (layout : MLayout) (rank : Fin 12) (choice : Fin 5) : ℕ :=
  projectionGrindBitsOf (primeFactorCap (modulusLowAt rank choice) layout.logBound)
    (publishedPrimeCountFloor rank choice)

/-- The scaled expected grinding work, including projection when its difficulty is positive.
A singleton interval gives the exact cost at a fixed prime.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::PrimeSource::choose` -/
private def primeCost (layout : MLayout) (rank : Fin 12) (prime : BitzPrime) : ℕ :=
  let (low, high, projection) := match prime with
    | .fixed => (fixedPrimeAt rank, fixedPrimeAt rank + 1, 0)
    | .sampled choice =>
      (modulusLowAt rank choice, modulusHighAt rank, projectionBits layout rank choice)
  let expected := ((primeSites layout).map fun (loss, count) => count * grindCost low high loss).sum
  expected + (if projection = 0 then 0 else grindScale * 2 ^ projection)

/-- The fixed prime is sufficient exactly when its binary logarithm exceeds the defect
width. Otherwise minimize the expected work, breaking ties by the lower interval endpoint.
Then check the 22-bit limit on both projection and each active field challenge.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::PrimeSource::choose`,
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::PrimeSource::admissible` -/
private def choosePrime (layout : MLayout) (rank : Fin 12) : Option BitzPrime :=
  let prime : BitzPrime :=
    if layout.logBound < Nat.log 2 (fixedPrimeAt rank) then .fixed
    else
      let cost := fun choice => primeCost layout rank (.sampled choice)
      .sampled ((List.finRange 5).foldl (fun best choice =>
        if cost choice < cost best then choice else best) 0)
  let (low, projection) := match prime with
    | .fixed => (fixedPrimeAt rank, 0)
    | .sampled choice => (modulusLowAt rank choice, projectionBits layout rank choice)
  if projection ≤ 22 ∧ (primeSites layout).all (fun (loss, count) =>
      decide (count = 0 ∨ loss * 2 ^ (128 - 22 : ℕ) ≤ low)) then some prime
  else none

/-- The expected work of replaying the sampler, rounded up once for each published interval.
These are the default charges in the `intervals` vectors of
the BitZ planner vector file, ordered by rank and interval.
`crates/binary-jolt-verifier/src/bitz/plan/sampler.rs::expected_charge` -/
private def samplerCharge (rank : Fin 12) (prime : BitzPrime) : ℕ :=
  let charges : Fin 12 → Fin 5 → ℕ :=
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
  match prime with
  | .fixed => 0
  | .sampled choice => charges rank choice

/-! ### The published schedule frontier and auxiliary root -/

/-- Rust's frontier for each bit exponent. Each word gives the row exponents of a
chain in hexadecimal order, first level first. Rust pads these words on the right
with zeros to 32 digits and groups them by maximum exponent. No level can have
exponent zero.
`crates/binary-jolt-verifier/src/bitz/plan/schedule/frontier.rs::ROWS`,
`crates/binary-jolt-verifier/src/bitz/plan/schedule/frontier.rs::INDICES`,
`crates/binary-jolt-verifier/src/bitz/plan/schedule/frontier.rs::START` -/
private def frontier : ℕ → List String
  | 1 =>
    ["1"]
  | 2 =>
    ["1 2"]
  | 3 =>
    ["1 2 3"]
  | 4 =>
    ["1 2 3 4"]
  | 5 =>
    ["1 2 3 4 5"]
  | 6 =>
    ["1 2 3 4 5 6"]
  | 7 =>
    ["1 2 3 4 5 6 7"]
  | 8 =>
    ["1 2 3 4 5 6 7 8"]
  | 9 =>
    ["1 2 3 4 5 6 7 8 9"]
  | 10 =>
    ["1 2 3 4 5 6 7 8 9 89"]
  | 11 =>
    ["1 2 3 4 5 6 7 8 9 89"]
  | 12 =>
    ["1 2 3 4 5 6 7 8 9 89"]
  | 13 =>
    ["1 2 3 4 5 6 7 8 9 89"]
  | 14 =>
    ["1 2 3 4 5 6 7 8 9 89"]
  | 15 =>
    ["2 3 4 5 6 7 8 9 89"]
  | 16 =>
    ["3 4 5 6 7 8 88 9 89"]
  | 17 =>
    ["4 5 6 7 8 88 8888 888 9 99 89"]
  | 18 =>
    ["5 6 7 8 88888 8888 9 99 8999 899"]
  | 19 =>
    ["6 7 8 888888 88888 9 9999 999 8999 8899 899"]
  | 20 =>
    ["7 8888888 888888 9 9999 9899 999 8999"]
  | 21 =>
    ["88888888 8888888 9999 89999 88999 8999"]
  | 22 =>
    ["888888888 88888888 99999 98999 9999 899999 89999"]
  | 23 =>
    ["8888888888 888888888 999999 99999 899999 889999 89999 aaaa a9aa a99a a9999 a8999 a999",
     "9aaa 99aa 9999a 9899a 999a 8aaa 899aa 89999a 8999a"]
  | 24 =>
    ["88888888888 8888888888 999999 989999 99999 8999999 899999 aaaa a9aa a999a a9999 9aaaa",
     "9aaa 999aa 99999a 9999a 89aaa 899aa 89999a 88999a 8999a"]
  | 25 =>
    ["888888888888 88888888888 9999999 999999 8999999 8899999 899999 aaaaa aaaa a99aa a9999a",
     "a999a a99999 a89999 a9999 9aaaa 99aaa 999aa 99999a 98999a 9999a 89aaa 8999aa 899999a",
     "89999a"]
  | 26 =>
    ["8888888888888 888888888888 9999999 9899999 999999 89999999 8999999 aaaaa a9aaa a99aa",
     "a9999a a999999 a99999 9aaaa 999aaa 99aaa 9999aa 999999a 99999a 8aaaa 899aaa 89999aa",
     "8999aa 899999a 889999a 89999a"]
  | 27 =>
    ["88888888888888 8888888888888 99999999 9999999 89999999 88999999 8999999 aaaaa a99aaa",
     "a9aaa a999aa a99999a a9999a a999999 a899999 a99999 99aaaa 9aaaa 999aaa 99999aa 9999aa",
     "999999a 989999a 99999a 899aaa 89999aa 8999999a 899999a bbbb babb baab baaaa b9aaa",
     "b999aa b99aa b9999a b999999 b99999 abbb aabb aaaab a9aab a999ab a99ab a9999b a8999b",
     "a999b 9aaab 999aab 99aab 9999ab 999999b 99999b 899aab 89999ab 8999ab 899999b 889999b",
     "89999b"]
  | 28 =>
    ["888888888888888 88888888888888 99999999 98999999 9999999 89999999 aaaaaa a9aaaa aaaaa",
     "a99aaa a9999aa a999aa a99999a a9999999 a999999 9aaaaa 99aaaa 9999aaa 999aaa 99999aa",
     "9999999a 999999a 8999aaa 899999aa 89999aa 8999999a 8899999a 899999a bbbb babb baaab",
     "baaaa b99aaa b9aaa b999aa b99999a b9999a b999999 b899999 b99999 abbb aaabb aaaab",
     "a99aab a9aab a999ab a99999b a9999b 9aabb 9aaaab 99aaab 9aaab 999aab 99999ab 9999ab",
     "999999b 989999b 99999b 899aab 89999ab 8999999b 899999b"]
  | 29 =>
    ["8888888888888888 888888888888888 99999999 899999999 889999999 89999999 aaaaaa a9aaaa",
     "a999aaa a99aaa a9999aa a999999a a99999a a9999999 a8999999 a999999 9aaaaa 999aaaa",
     "99aaaa 9999aaa 999999aa 99999aa 9999999a 9899999a 999999a 8999aaa 899999aa 8999999a",
     "bbbbb bbbb baabb baaab baaaaa b9aaaa baaaa b99aaa b9999aa b999aa b99999a b9999999",
     "b999999 aabbb aaabb aaaaab a9aaab aaaab a99aab a9999ab a999ab a99999b a89999b a9999b",
     "9aaaab 99aaab 9999aab 999aab 99999ab 9999999b 999999b 8999aab 899999ab 89999ab",
     "8999999b 8899999b 899999b cccc cbcc cbbc cbbb cabb caaab caaaa c99aaa c9aaa c999aa",
     "c99999a c9999a c999999 c899999 c99999 bbcc bbbc babc baaac b9aac b999ac b99ac b9999c",
     "b8999c b999c abbc aaabc aaaac a99aac a9aac a999ac a99999c a9999c 9aabc 9aaaac 99aaac",
     "9aaac 999aac 99999ac 9999ac 999999c 989999c 99999c 899aac 89999ac 8999999c 899999c"]
  | 30 =>
    ["88888888888888888 8888888888888888 999999999 989999999 99999999 8999999999 899999999",
     "aaaaaa a99aaaa a9aaaa a999aaa a99999aa a9999aa a999999a a9999999 99aaaaa 9aaaaa",
     "999aaaa 99999aaa 9999aaa 999999aa 9999999a 89999aaa 899999aa 89999999a 88999999a",
     "8999999a bbbbb babbb baabb baaaab baaaaa b9aaaa b999aaa b99aaa b9999aa b999999a",
     "b99999a b9999999 b8999999 b999999 aabbb aaaabb aaaaab a9aaab a999aab a99aab a9999ab",
     "a999999b a99999b 9aaaab 999aaab 99aaab 9999aab 999999ab 99999ab 9999999b 9899999b",
     "999999b 8999aab 899999ab 8999999b cccc cbcc cbbc cbbbb cbbb caabb caaab caaaaa c9aaaa",
     "caaaa c99aaa c9999aa c999aa c99999a c9999999 c999999 bbcc bbbbc bbbc baabc baaac",
     "b99aac b9aac b999ac b99999c b9999c abcc abbbc aabbc aaabc aaaaac a9aaac aaaac a99aac",
     "a9999ac a999ac a99999c a89999c a9999c 9aaaac 99aaac 9999aac 999aac 99999ac 9999999c",
     "999999c 8999aac 899999ac 89999ac 8999999c 8899999c 899999c"]
  | 31 =>
    ["888888888888888888 88888888888888888 9999999999 999999999 8999999999 8899999999",
     "899999999 aaaaaaa a9aaaaa aaaaaa a99aaaa a9999aaa a999aaa a99999aa a999999a a99999999",
     "a89999999 a9999999 99aaaaa 9999aaaa 999aaaa 99999aaa 999999aa 99999999a 98999999a",
     "9999999a 89999aaa 8999999aa 899999999a 89999999a bbbbb babbb baaabb baaaab baaaaa",
     "b99aaaa b9aaaa b999aaa b99999aa b9999aa b999999a b9999999 aaaabb aaaaab a99aaab a9aaab",
     "a999aab a99999ab a9999ab a999999b a899999b a99999b 99aaaab 9aaaab 999aaab 99999aab",
     "9999aab 999999ab 9999999b 89999aab 899999ab 89999999b 88999999b 8999999b cccc cbcc",
     "cbbbc cbbc cbbbb cabbb caabb caaaab caaaaa c9aaaa c999aaa c99aaa c9999aa c999999a",
     "c99999a c9999999 c8999999 c999999 bbcc bbbbc babbc baabc baaaac b9aaac baaac b99aac",
     "b9999ac b999ac b99999c b89999c b9999c abbbc aabbc aaaabc aaaaac a9aaac a999aac a99aac",
     "a9999ac a999999c a99999c 9aaaac 999aaac 99aaac 9999aac 999999ac 99999ac 9999999c",
     "9899999c 999999c 8999aac 899999ac 8999999c"]
  | 32 =>
    ["8888888888888888888 888888888888888888 9999999999 9899999999 999999999 89999999999",
     "8999999999 aaaaaaa a9aaaaa a999aaaa a99aaaa a9999aaa a99999aa a9999999a a999999999",
     "a99999999 9aaaaaa 999aaaaa 99aaaaa 9999aaaa 99999aaa 9999999aa 999999999a 99999999a",
     "8999aaaa 899999aaa 89999999aa 8999999aa 899999999a 889999999a 89999999a bbbbb baabbb",
     "baaabb baaaab baaaaaa b9aaaaa baaaaa b99aaaa b9999aaa b999aaa b99999aa b999999a",
     "b99999999 b89999999 b9999999 aaaabb aaaaaab a9aaaab aaaaab a99aaab a9999aab a999aab",
     "a99999ab a999999b 9aaaaab 99aaaab 9999aaab 999aaab 99999aab 999999ab 99999999b",
     "98999999b 9999999b 89999aab 8999999ab 899999999b 89999999b cccc cbbcc cbcc cbbbc cbbbb",
     "cabbb caaabb caaaab caaaaa c99aaaa c9aaaa c999aaa c99999aa c9999aa c999999a c9999999",
     "bbbbc babbc baaabc baaaac b9aaac b999aac b99aac b9999ac b999999c b99999c abbbc aaabbc",
     "aaaabc aaaaac a99aaac a9aaac a999aac a99999ac a9999ac a999999c a899999c a99999c",
     "99aaaac 9aaaac 999aaac 99999aac 9999aac 999999ac 9999999c 89999aac 899999ac 89999999c",
     "88999999c 8999999c"]
  | 33 =>
    ["99999999999 9999999999 aaaaaaa a99aaaaa a9aaaaa a999aaaa a9999aaa a999999aa a99999999a",
     "a9999999a a999999999 a899999999 a99999999 99aaaaaa 9aaaaaa 999aaaaa 9999aaaa 999999aaa",
     "99999999aa 9999999aa 999999999a 989999999a 99999999a bbbbbb babbbb baabbb baaabb",
     "baaaaab baaaaaa b9aaaaa b999aaaa b99aaaa b9999aaa b99999aa b9999999a b999999999",
     "b99999999 aaabbb aaaaabb aaaaaab a9aaaab a999aaab a99aaab a9999aab a99999ab a9999999b",
     "a8999999b a999999b 9aaaaab 999aaaab 99aaaab 9999aaab 99999aab 9999999ab 999999999b",
     "99999999b ccccc cbccc cccc cbbcc cbbbc cbbbb caabbb caaabb caaaab caaaaaa c9aaaaa",
     "caaaaa c99aaaa c9999aaa c999aaa c99999aa c999999a c99999999 c89999999 c9999999 bbbbc",
     "baabbc baaabc baaaac b99aaac b9aaac b999aac b99999ac b9999ac b999999c b899999c b99999c",
     "aaabbc aaaabc aaaaaac a9aaaac aaaaac a99aaac a9999aac a999aac a99999ac a999999c",
     "9aaaaac 99aaaac 9999aaac 999aaac 99999aac 999999ac 99999999c 98999999c 9999999c"]
  | 34 =>
    ["aaaaaaaa a9aaaaaa aaaaaaa a99aaaaa a999aaaa a99999aaa a9999999aa a999999aa a99999999a",
     "a9999999999 a999999999 bbbbbb babbbb baabbb baaaabb baaaaab baaaaaa b99aaaaa b9aaaaa",
     "b999aaaa b9999aaa b999999aa b99999999a b9999999a b999999999 b899999999 b99999999",
     "aaaaabb aaaaaab a99aaaab a9aaaab a999aaab a9999aab a999999ab a99999999b a9999999b",
     "ccccc cbccc cbbcc cbbbc cbbbbb cabbbb caabbb caaabb caaaaab caaaaaa c9aaaaa c999aaaa",
     "c99aaaa c9999aaa c99999aa c9999999a c999999999 c99999999 bbbcc bbbbbc babbbc baabbc",
     "baaabc baaaaac b9aaaac baaaac b99aaac b9999aac b999aac b99999ac b999999c aabbbc aaabbc",
     "aaaaabc aaaaaac a9aaaac a999aaac a99aaac a9999aac a99999ac a9999999c a8999999c",
     "a999999c"]
  | 35 =>
    ["bbbbbb babbbb baaabbb baaaabb baaaaab baaaaaaa b9aaaaaa baaaaaa b99aaaaa b999aaaa",
     "b99999aaa b9999999aa b999999aa b99999999a b9999999999 b999999999 ccccc cbccc cbbcc",
     "cbbbbc cbbbbb cabbbb caabbb caaaabb caaaaab caaaaaa c99aaaaa c9aaaaa c999aaaa c9999aaa",
     "c999999aa c99999999a c9999999a c999999999 c899999999 c99999999 bbbbbc babbbc baabbc",
     "baaaabc baaaaac b9aaaac b999aaac b99aaac b9999aac b99999ac b9999999c b8999999c",
     "b999999c"]
  | 36 =>
    ["ccccc cbccc cbbbcc cbbbbc cbbbbb cabbbb caaabbb caaaabb caaaaab caaaaaaa c9aaaaaa",
     "caaaaaa c99aaaaa c999aaaa c99999aaa c9999999aa c999999aa c99999999a c9999999999",
     "c999999999"]
  | _ => []

/-- Check the row exponents against the integer protocol's level transition. Each level
has at least one row bit. A nonterminal level needs eight row bits to shrink the next
table and at least one column bit. An empty list fails the first row check.
`crates/binary-jolt-verifier/src/bitz/plan/geometry.rs::checked_levels` -/
private def checkedSchedule (logBits : ℕ) (rows : List ℕ) : Option (ExponentSchedule logBits) :=
  let terminal := rows.length - 1
  let logRows := fun level : ℕ => rows[level]?.getD 0
  let levelBitsCount := chainLogBits logBits logRows
  if hRows : ∀ level : Fin (terminal + 1),
      1 ≤ logRows level ∧ logRows level ≤ levelBitsCount level then
    if hNext : ∀ level : Fin terminal,
        nonterminalRowLogMin ≤ logRows level ∧ logRows level < levelBitsCount level then
      some {
        nonterminalCount := terminal
        logRows := logRows
        logRows_pos := fun level hLevel => (hRows ⟨level, Nat.lt_succ_of_le hLevel⟩).1
        logRows_le := fun level hLevel => (hRows ⟨level, Nat.lt_succ_of_le hLevel⟩).2
        nonterminal_admitted := fun level hLevel => hNext ⟨level, hLevel⟩ }
    else none
  else none

/-- The variable and row exponents of each level, in the order the verifier checks them.
`crates/binary-jolt-verifier/src/bitz/plan/geometry.rs::Levels::chain` -/
def exponentLevels {logBits : ℕ} (schedule : ExponentSchedule logBits) : List BitzLevel :=
  (List.range schedule.levelCount).map fun level => ⟨schedule.logBits level, schedule.logRows level⟩

/-- Recover the exponent schedule of the plan. The level dimensions must agree with the
chain starting at the plan's bit count, and its largest row exponent fixes the prime table.
`crates/binary-jolt-verifier/src/bitz/plan/geometry.rs::Levels::chain`,
`crates/binary-jolt-verifier/src/bitz/exponent/batch.rs::Batch::new` -/
def BitzPlan.toExponentSchedule (plan : BitzPlan) : Option (ExponentSchedule plan.logBits) := do
  let schedule ← checkedSchedule plan.logBits (plan.levels.map BitzLevel.rows)
  guard (exponentLevels schedule = plan.levels ∧ schedule.maxRowLog = plan.maxRows)
  return schedule

/-- Decode each frontier entry as the row exponents of one checked schedule.
`crates/binary-jolt-verifier/src/bitz/plan/geometry.rs::Levels::chain` -/
private def levelChains (logBits : ℕ) : List (ExponentSchedule logBits) :=
  ((frontier logBits).flatMap (fun line => line.splitOn " ")).filterMap fun word =>
    let digits := word.toList.map fun digit =>
      if digit ≤ '9' then digit.toNat - '0'.toNat else digit.toNat - 'a'.toNat + 10
    checkedSchedule logBits digits

/-- Work in units of $1/25$. The four counts are binary-field products, prime-field
products, exponentiations and permutations.
`crates/binary-jolt-verifier/src/bitz/plan/version.rs::BitzVersion::DEFAULT` -/
private def scaledWork (binaryProducts primeProducts powers permutations : ℕ) : ℕ :=
  25 * binaryProducts + 41 * primeProducts + 375 * powers + 765 * permutations

/-- The scaled work at a level outside the shared exponent circuit. Only the first level
uses a fresh power for every row. Later levels use seeds for groups of 128 rows.
`crates/binary-jolt-verifier/src/bitz/plan/schedule.rs::counts` -/
private def levelWork {logBits : ℕ} (schedule : ExponentSchedule logBits) (level : ℕ) : ℕ :=
  let first := level == 0
  let terminal := level == schedule.terminal
  let rows := 2 ^ schedule.logRows level
  let seeds := if first then rows else rows / 128
  let fromSeeds :=
    if first || schedule.logRows level < partialRowLog then 0 else 2 * (rows - seeds)
  let binaryProducts := 3 * rows + fromSeeds + (if terminal then 2 else 128 + 3 + 256)
  let columns := if terminal then 2 ^ schedule.columnLog level else 0
  let powers := seeds + columns + (if first && !terminal then 1 else 0)
  scaledWork (binaryProducts + 3 * columns) (seeds + columns) powers 0

/-- The argument's element counts and verifier work outside the prime sampler.
`crates/binary-jolt-verifier/src/bitz/plan/schedule.rs::ScheduleRequest::select` -/
private structure ScheduleCost where
  /-- Bytes of field elements before the auxiliary opening. -/
  plainBytes : ℕ
  /-- Verifier work, rounded up to whole units. -/
  reservation : ℕ

/-- Price the exponent circuit, the integer equations, the sparse checks and the transcript.
A layer with no parent variables sends values but has no derived input claim.
Combining equations squeezes a coefficient per equation and absorbs no additional bytes.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::combination_transcript_bytes`,
`crates/binary-jolt-verifier/src/bitz/plan/schedule.rs::batch_counts`,
`crates/binary-jolt-verifier/src/bitz/plan/schedule.rs::ScheduleRequest::select` -/
private def scheduleCost (layout : MLayout) (schedule : ExponentSchedule layout.logBits) :
    ScheduleCost :=
  let slots := layout.logSlots
  let bits := layout.logBits
  let layers := schedule.layerCount
  let parents := (List.range layers).map schedule.parentVars
  let rounds := parents.sum
  let forestValues := schedule.nonterminalCount + schedule.slotCount + 4 * (rounds + layers)
  let forestWork := scaledWork (5 * rounds + 6 * layers) 0 0 rounds
  let levelsWork := ((List.range schedule.levelCount).map (levelWork schedule)).sum
  let terminalValues := 2 ^ schedule.columnLog schedule.terminal
  let equationRows := ((layoutClasses layout).map fun opcode =>
    opcode.integerClass.equations.length).sum
  let primeValues := 3 * equationRows + 2 * slots + 2 * bits + 1
  let (lateValues, lateRounds) := sparseCost layout
  let plain := 16 * (forestValues + terminalValues + primeValues + lateValues)
  let derived := (parents.filter (· != 0)).length + (if slots = 0 then 0 else 1) +
    (if bits = 0 then 0 else 1)
  let equations := schedule.equationCount
  let absorbed := plain + 16 * derived
  let squeezed := 16 * equations
  let permutations := slots + bits + 3 + lateRounds + (absorbed + 127) / 128 + (squeezed + 127) / 128
  let scaled := levelsWork + forestWork + scaledWork lateValues (frontProducts layout) 0 permutations
  ⟨plain, (scaled + 24) / 25⟩

/-- The auxiliary code rate, scaled closing price and symbol bytes of the level chain.
The first partial table fixes the capacity, doubled when a second partial table follows.
`crates/binary-jolt-verifier/src/bitz/plan/geometry.rs::aux_log_capacity`,
`crates/binary-jolt-verifier/src/bitz/plan/aux.rs::choose_rate` -/
private def auxiliaryCost : List BitzLevel → Option (Option ℕ × ℕ × ℕ)
  | [] => none
  | [_] => some (none, 0, 0)
  | _ :: second :: rest => do
    let capacity := second.vars + (if rest.isEmpty then 0 else 1)
    let (rate, price) ← Planner.closingPrice capacity
    let symbols := 2 ^ (capacity + rate) / 8
    guard (symbols ≤ 2 ^ 30)
    return (some rate, price, symbols)

/-- The largest row exponent the default version allows for a bit vector of $2^n$ bits: 9 up to
$n = 22$, 10 up to 26, 11 up to 28 and 12 above, and never more than $n$.
`crates/binary-jolt-verifier/src/bitz/plan/version.rs::BitzVersion::r_log_cap_for`,
`crates/binary-jolt-verifier/src/bitz/plan/schedule.rs::ScheduleRequest::fixed_costs` -/
def rowLogCap (logBits : ℕ) : ℕ :=
  Planner.rowLogCap logBits

/-- A candidate plan and the key the verifier minimizes in lexicographic order.
`crates/binary-jolt-verifier/src/bitz/plan/schedule.rs::Score` -/
private structure Candidate where
  /-- Combined cost, expected bytes, work, expected grinding work, symbol bytes, level count and
  row exponents. -/
  score : List ℕ
  /-- The plan with the choices that attained this score. -/
  plan : BitzPlan

/-- Price a frontier chain at its largest row exponent. Reject it if that exponent exceeds the
tiered row cap, the selected prime exceeds the grinding limit, no auxiliary rate fits, or total
work exceeds the budget. The combined cost adds to the expected bytes one byte per 64 work units,
512 bytes per level and one byte per 65536 symbol bytes, in units of $2^{-128}$ bytes.
`crates/binary-jolt-verifier/src/bitz/plan/schedule.rs::ScheduleRequest::select`,
`crates/binary-jolt-verifier/src/bitz/plan/schedule.rs::cost` -/
private def priceSchedule (kind : BitzLayout) (layout : MLayout)
    (schedule : ExponentSchedule layout.logBits) : Option Candidate := do
  let levels := exponentLevels schedule
  let rows := levels.map BitzLevel.rows
  let largest := schedule.maxRowLog
  guard (0 < largest ∧ largest ≤ rowLogCap layout.logBits)
  if inTable : largest - 1 < 12 then
    let rank : Fin 12 := ⟨largest - 1, inTable⟩
    let prime ← choosePrime layout rank
    let (rate, closing, symbols) ← auxiliaryCost levels
    let cost := scheduleCost layout schedule
    let work := cost.reservation + samplerCharge rank prime
    guard (work ≤ workBudget)
    let bytes := cost.plainBytes * 2 ^ 128 + closing
    let combined := bytes + (work / 64 + 512 * levels.length + symbols / 65536) * 2 ^ 128
    let score := [combined, bytes, work, primeCost layout rank prime, symbols, levels.length] ++
      rows
    return ⟨score, ⟨kind, layout.logSlots, layout.logBits, levels, rank, prime, cost.reservation, rate⟩⟩
  else none

/-- Select the least score on the published frontier. The table contains chains only up
to the version's limit of 36 variables. A terminal column alone costs three binary-field
products, one prime-field product and one power, all included in the work check.
`crates/binary-jolt-verifier/src/bitz/plan/schedule.rs::ScheduleRequest::plan` -/
private def bestSchedule (kind : BitzLayout) (layout : MLayout) : Option BitzPlan :=
  let candidates := (levelChains layout.logBits).filterMap (priceSchedule kind layout)
  let ordered := candidates.mergeSort fun left right => compare left.score right.score != .gt
  ordered.head?.map Candidate.plan

/-- The BitZ plan for the declared M capacities. The P1 layout reserves every rank span and
packs the bit pieces under the default widen mask. A P1 vector above $2^{36}$ bits rejects the
plan. Only the absence of a feasible schedule triggers the shared layout. Rust also requires the
summed capacities to fit the $2^{\mathrm{logT}}$ cycles there, which `recordsAdmitted` already
enforces through the capacity charge. In that layout the five-bit bound on local row
addresses limits each table of 64-bit words to at most 2048 fields. No reservation and a failed
search both return `none`, which `bitzPlanAdmitted` distinguishes by checking the capacities.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected`,
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_present_with`,
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_shared` -/
def selectedPlan (counts : Fin mClassCount → ℕ) : Option BitzPlan := do
  let byOpcode := fun opcode : MOpcode => counts opcode.index
  let live := liveBlocks byOpcode
  guard (!live.isEmpty)
  let primary := p1Layout byOpcode byOpcode (optimalWidenMask byOpcode)
  guard (primary.logBits ≤ 36)
  match bestSchedule .primary primary with
  | some plan => return plan
  | none =>
    let reserved := (live.map Block.records).sum
    let width := Nat.clog 2 ((live.map fun block => block.opcode.integerClass.logicalBits).foldr max 0)
    let sharedSlots := Nat.clog 2 reserved
    let sharedBits := sharedSlots + width
    guard (0 < reserved ∧ sharedSlots ≤ 28 ∧ sharedBits ≤ 36 ∧ min 12 sharedBits - width ≤ 5)
    bestSchedule (.shared width)
      ⟨byOpcode, live, sharedSlots, sharedBits, .shared width (mTiles counts), []⟩

/-- A header carries no plan exactly when it reserves no M record. Even with zero live
records, a positive capacity requires the plan the verifier recomputes from the capacities.
A failed search rejects that header.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected` -/
def bitzPlanAdmitted (counts : Fin mClassCount → ℕ) : Option BitzPlan → Bool
  | none => (presentClasses counts).isEmpty
  | some plan => decide (selectedPlan counts = some plan)

end BinaryJoltQed.Spec
