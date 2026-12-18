import BinaryJoltQed.Run.Complete.Transfer
import BinaryJoltQed.Run.Protection

/-!
`honestCompleteProtected` adds the RAM protection equation to the honest table's constraints
when the run preserves the protected words.
-/

namespace BinaryJoltQed.Run

/-- On the honest table, the RAM histories are the actual run's words. Preservation
by each step therefore gives the protection equation at every cycle. -/
theorem honestCompleteProtected : HonestCompleteProtected := by
  intro F _ _ logT widths pub prog w panic σ ws hp hk bits
  have hc := honestComplete F logT widths pub prog w panic σ hp
  refine ⟨hc, (protectedStoresKeep_iff ws (hc 0).routerCycles.ramAccess).mpr ?_⟩
  intro j k hword i
  obtain ⟨σ₁, σ₂, _, _, _, _, h⟩ := cycleFacts hp j.isLt
  have he := hk j.val j.isLt σ₁ σ₂ h.before (run_step prog w _ _ _ h.before h.after) k hword
  rw [ramAt_honest F hp k i _ j.isLt σ₂ h.after,
    ramAt_honest F hp k i _ j.isLt.le σ₁ h.before, he]

end BinaryJoltQed.Run
