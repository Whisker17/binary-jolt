import BinaryJoltQed.Verifier.Stages.Router.Data.Patterns
import BinaryJoltQed.Verifier.Stages.Router.Template.Codec

/-!
# The route data by router

`streams r` is router `r`'s packed groups, the concatenation of the generated lists of its parts,
and `patterns` the Variant router's packed patterns, a generated literal. `streams_eq` equates the
decoded packed groups with the builder's groups, from the generated checks and `decode_encode`, and
`patterns_eq` equates the packed patterns with the builder's by the generated `Data.patterns_spec`.
Neither proof evaluates the builder in the kernel.
-/

namespace BinaryJoltQed.Verifier.Stages.Router.Lookup

open Template
open BinaryJoltQed.Protocol.Tables (LaneRouter)

/-- Router `r`'s packed groups: one match. -/
def streams : LaneRouter → List Packed
  | .variant => Data.variant
  | .shift => Data.shift
  | .memory => Data.memory
  | .compare => Data.compare
  | .branch => Data.branch

/-- The Variant router's packed patterns: a constant. -/
def patterns : List PackedPattern := Data.patterns

/-- The packed groups of router `r` are its encoded groups. -/
theorem streams_encode (r : LaneRouter) : streams r = encode (buildStreams r) := by
  cases r
  · exact Data.variant_spec
  · exact Data.shift_spec
  · exact Data.memory_spec
  · exact Data.compare_spec
  · exact Data.branch_spec

/-- Decoding router `r`'s packed groups gives the builder's groups. -/
theorem streams_eq (r : LaneRouter) : decode (streams r) = buildStreams r := by
  rw [streams_encode, decode_encode]

/-- The packed patterns are the builder's. -/
theorem patterns_eq : patterns = buildPatterns := Data.patterns_spec

end BinaryJoltQed.Verifier.Stages.Router.Lookup
