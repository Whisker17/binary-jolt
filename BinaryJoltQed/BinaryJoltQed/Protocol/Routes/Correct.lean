import BinaryJoltQed.Protocol.Routes.Correct.Parity
import BinaryJoltQed.Protocol.Routes.Correct.Bounds
import BinaryJoltQed.Protocol.Routes.Correct.Dense
import BinaryJoltQed.Protocol.Routes.Correct.Sparse
import BinaryJoltQed.Protocol.Routes.Correct.Selectors
import BinaryJoltQed.Protocol.Routes.Correct.Sources
import BinaryJoltQed.Protocol.Routes.Correct.Forms
import BinaryJoltQed.Protocol.Routes.Correct.Columns
import BinaryJoltQed.Protocol.Routes.Correct.Rails
import BinaryJoltQed.Protocol.Routes.Correct.Outputs
import BinaryJoltQed.Protocol.Routes.Correct.Matches

/-!
# Correctness of the lane route tensor

The proof that the routed witness at the lane route tensor (`Routes.laneRoute`) reproduces the
lane witness, split by step:

* `Correct/Parity.lean`: `canonical` keeps the entries that the toggles set an odd number of
  times.
* `Correct/Bounds.lean`: the decode-table forms fit in one word, so every toggle lies in the index
  ranges of the route tensor.
* `Correct/Dense.lean`: over $\mathbb{F}_2$, the dense router sum at the lane route tensor is the
  sum over the toggles.
* `Correct/Sparse.lean`: over any commutative ring, the dense route sum against a column, a source
  and a selector weight is the sum over `canonical` of the weights at each entry, the step from
  `EvalContext.routeWeight` to the runtime route weight.
* `Correct/Selectors.lean`: at a cycle with one-hot position and bytecode chunks whose fetched row
  stores a source row, each router contributes the source values of the toggles under its
  selected index.
* `Correct/Sources.lean`: the source table summed over the indices of one wire is the bit of the
  source word that `Sources.fromParts` builds from the lane row, base words and source parts.
* `Correct/Forms.lean`: a form is the XOR of its wires, so the toggles of a placed form contribute
  the bits of the form evaluated at the cycle's sources.
* `Correct/Columns.lean`: a witness column is the sum of the bits of its seven blocks, and a
  placed wire or form contributes the bits of its source word or value.
* `Correct/Rails.lean`: the rail forms and the compare block give LaneA, LaneB, LaneC,
  RightKeyBit and LessThan.
* `Correct/Outputs.lean`: the Variant, Shift, Memory and Branch routers give the control
  residual and the rd, RAM and next-PC residuals.
* `Correct/Matches.lean`: the routed witness is the lane witness column by column, so
  `RoutedWitnessMatches` holds for every Boolean table whose chunks are one-hot and whose
  fetched rows store source rows (`routedWitnessMatches_of_rows`).
-/
