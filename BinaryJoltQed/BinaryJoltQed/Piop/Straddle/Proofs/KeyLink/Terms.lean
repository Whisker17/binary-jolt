import BinaryJoltQed.Piop.Straddle.KeyLink

/-!
# The key terms as epoch-5 link terms

With a zero value coefficient, the epoch-5 link terms of either family evaluate to the key terms
on the shared code and address. The epoch-1 cycle member can therefore reuse the epoch-5 link
summand.

## Main results

* `evaluateLink_toLink`: the epoch-5 terminal with a zero value coefficient is the key terminal.
-/

namespace BinaryJoltQed.Piop.Straddle

/-- The epoch-5 link terms under the key coefficients evaluate to the key terms on the shared
cells, whatever the native words. -/
theorem evaluateLink_toLink (family : Family) (α : KeyCoefficients Verifier.Transcript.F128)
    (weight : Verifier.Transcript.F128) (openings : LinkOpenings) :
    evaluateLink (linkTerms family α.toLink) weight openings.source =
      evaluateLink (keyTerms α) weight (keySource ⟨openings.code, openings.address⟩) := by
  cases family <;>
    simp [evaluateLink, linkTerms, keyTerms, keySource, LinkOpenings.source,
      KeyCoefficients.toLink]

end BinaryJoltQed.Piop.Straddle
