import BinaryJoltQed.Run.Sail.Protected

/-!
`sailExtractSoundProtected` lifts the extracted trace to Sail up to its first halt under the
three protection premises: the protection equation (`keep`), a valid public row for every listed
instruction (`rows`), and public code coverage (`code`).
-/

namespace BinaryJoltQed.Run.Sail

/-- The protection premises supply the store refinement required by the Sail lift. -/
theorem sailExtractSoundProtected : SailExtractSoundProtected := by
  intro F _ _ _ logT widths bits pub lo panic prog ha hf ws image s hs hp w σ hr
  exact sailExtractSound F logT widths bits pub lo panic prog ha hf image s hs hr
    (storesRefineOfProtection F logT widths bits pub lo panic prog ha hf ws image hs hp)

end BinaryJoltQed.Run.Sail
