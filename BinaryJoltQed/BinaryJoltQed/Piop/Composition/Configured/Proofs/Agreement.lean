import BinaryJoltQed.Piop.Composition.Configured.Proofs.Statements
import BinaryJoltQed.Piop.Composition.Defs.ScriptClaims

/-!
# The configured protocol at mask 3

At mask 3 the configured protocol is `Composition.binaryJolt`. The two differ only in proof
terms and in the router terminal, which agree when Zicclsm is enabled.
The configured headline statements therefore imply the mask-3 ones.

## Main results

* `routerTerm_true` recovers the mask-3 router terminal with Zicclsm.
* `binaryJoltSpec_eq`, `binaryJoltDraw_eq`, `phaseAt_eq` and `binaryJoltNodeError_eq` hold by
  definition.
* `binaryJolt_eq` and `binaryJoltReduction_eq` identify the two protocols.
* `complete_of_configured`, `rbrKnowledgeSoundAt_of_configured` and
  `pathErrorLe_of_configured` specialize the configured statements to mask 3.
-/

namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Interaction PFunctor.FreeM Spec Ledger Verifier.Transcript Integer.Bridge

/-- With Zicclsm the configured router terminal is the mask-3 terminal. -/
theorem routerTerm_true {advice load store : Bool} (slot : Fin 17 → F128)
    (values : CycleValues advice load store) (index : Fin 5) :
    routerTerm true slot values index = Composition.routerTerm slot values index := by
  simp [routerTerm]

/-- Under Zicclsm the two terminals agree for every choice of advice and port flags. -/
private theorem routerTerm_eq {zicclsm : Bool} (enabled : zicclsm = true) :
    @routerTerm zicclsm = @Composition.routerTerm := by
  subst zicclsm
  funext advice load store slot values index
  exact routerTerm_true slot values index

section

variable {shape : Shape} {inst : Instance shape}

/-- Without M records the cycle batch uses the same routers without a gather. -/
private theorem emptyBatches_eq (inst : Instance shape) (mask : shape.configuration.mask = 3) :
    emptyBatches inst (inScope_of_mask mask) = Composition.emptyBatches inst mask := by
  have enabled := (configured (native_rows inst) mask).2
  dsimp only [emptyBatches]
  unfold withoutGather nativeRouter routers
  rw [routerTerm_eq enabled]
  rfl

/-- Registration uses the same gather host when the bridge enables Zicclsm. -/
private theorem registered_eq {bundle : OracleBundle} (live : Composition.LivePlan inst)
    (view : BridgeView bundle) (enabled : view.bytecode.configuration.zicclsm = true) :
    (LivePlan.ofMask live).registered view = live.registered view := by
  funext placement certificate reads endpoints input opening
  unfold LivePlan.registered gatherHost nativeRouter routers
  rw [routerTerm_eq enabled]
  rfl

/-- The outer reports update the registration and preserve the native bytecode. -/
private theorem outerWithBridge_eq (live : Composition.LivePlan inst) {bundle : OracleBundle}
    {read : bundle.Data → Witness shape} (view : BridgeView bundle)
    (matched : (LivePlan.ofMask live).Matches read view) (originalMatch : live.Matches read view) :
    (LivePlan.ofMask live).outerWithBridge view matched =
      live.outerWithBridge view originalMatch := by
  funext certificate extend split prologue opening
  dsimp only [LivePlan.outerWithBridge, Composition.LivePlan.outerWithBridge]
  apply congrArg
  funext result
  rw [registered_eq live]
  · rfl
  · exact (configured matched.native live.mask).2

/-- The two plans construct the same bridge from the commitment. -/
private theorem afterPrologue_eq (live : Composition.LivePlan inst) (bundle : OracleBundle) :
    (LivePlan.ofMask live).afterPrologue (bundle := bundle) =
      live.afterPrologue (bundle := bundle) := by
  funext read extend split prologue opening
  dsimp only [LivePlan.afterPrologue]
  rw [outerWithBridge_eq live ((LivePlan.ofMask live).bridge read)
    ((LivePlan.ofMask live).bridge_matches read) (live.bridge_matches read)]
  rfl

/-- The original and extended bundles use the same post-prologue batches at mask 3. -/
private theorem liveBatches_eq (live : Composition.LivePlan inst) :
    (LivePlan.ofMask live).batches = live.batches := by
  dsimp only [LivePlan.batches]
  rw [afterPrologue_eq live (original shape),
    afterPrologue_eq live (LivePlan.ofMask live).front.stage.extended]
  rfl

/-- The common header selects equal batches for either M census. -/
private theorem afterCommit_eq (inst : Instance shape) (mask : shape.configuration.mask = 3) :
    afterCommit inst (inScope_of_mask mask) = Composition.afterCommit inst mask := by
  unfold afterCommit Composition.afterCommit
  split <;> split
  · exact emptyBatches_eq inst mask
  · rename_i absent _ present
    cases absent.symm.trans present
  · rename_i _ present absent
    cases absent.symm.trans present
  · rename_i plan selected other present
    obtain rfl := Option.some.inj (selected.symm.trans present)
    exact liveBatches_eq (livePlan inst mask plan selected)

end

variable (shape : Shape) (mask : shape.configuration.mask = 3)

/-- The configured schedule at mask 3 is the mask-3 schedule. -/
theorem binaryJoltSpec_eq :
    binaryJoltSpec shape (inScope_of_mask mask) = Composition.binaryJoltSpec shape mask := rfl

-- CHECK: crates/binary-jolt-verifier/src/verifier.rs::verify_body
/-- At mask 3 the configured script is the mask-3 script. The native configuration enables
Zicclsm. Therefore `routerTerm_true` applies at every router terminal. -/
theorem binaryJolt_eq :
    binaryJolt shape (inScope_of_mask mask) = Composition.binaryJolt shape mask := by
  have tail : remaining shape (inScope_of_mask mask) = Composition.remaining shape mask := by
    funext inst
    unfold remaining Composition.remaining
    have run_eq {a b : Batches (original shape)} (same : a = b)
        (ha : a.Follows (remainingSpec shape (inScope_of_mask mask)))
        (hb : b.Follows (Composition.remainingSpec shape mask)) :
        a.run _ ha = b.run _ hb := by
      cases same
      rfl
    rw [run_eq (afterCommit_eq inst mask) (afterCommit_follows inst (inScope_of_mask mask))
      (Composition.afterCommit_follows inst mask)]
    rfl
  unfold binaryJolt Composition.binaryJolt
  rw [tail]
  rfl

/-- At mask 3 the configured reduction is the mask-3 reduction. -/
theorem binaryJoltReduction_eq :
    binaryJoltReduction shape (inScope_of_mask mask) =
      Composition.binaryJoltReduction shape mask := by
  unfold binaryJoltReduction Composition.binaryJoltReduction
  rw [binaryJolt_eq shape mask]
  rfl

/-- The uniform draws agree by definition. -/
theorem binaryJoltDraw_eq :
    binaryJoltDraw shape (inScope_of_mask mask) = Composition.binaryJoltDraw shape mask := rfl

/-- The ledger positions agree by definition. -/
theorem phaseAt_eq : phaseAt shape (inScope_of_mask mask) = Composition.phaseAt shape mask := rfl

/-- The node errors agree because both read the same positions of the same ledger. -/
theorem binaryJoltNodeError_eq :
    binaryJoltNodeError shape (inScope_of_mask mask) =
      Composition.binaryJoltNodeError shape mask := by
  funext node
  unfold binaryJoltNodeError Composition.binaryJoltNodeError
  rw [phaseAt_eq shape mask]
  cases Composition.phaseAt shape mask node <;> rfl

/-- Configured completeness gives mask-3 completeness. -/
theorem complete_of_configured (complete : BinaryJoltComplete) :
    Composition.BinaryJoltComplete := by
  intro shape mask oracle
  have atShape := complete shape (inScope_of_mask mask) oracle
  rwa [binaryJoltReduction_eq shape mask] at atShape

/-- Configured knowledge soundness at a shape gives mask-3 knowledge soundness there. -/
theorem rbrKnowledgeSoundAt_of_configured
    (sound : BinaryJoltRbrKnowledgeSoundAt shape (inScope_of_mask mask)) :
    Composition.BinaryJoltRbrKnowledgeSoundAt shape mask := by
  unfold BinaryJoltRbrKnowledgeSoundAt at sound
  rwa [binaryJoltReduction_eq shape mask, binaryJoltNodeError_eq shape mask] at sound

/-- Configured knowledge soundness gives mask-3 knowledge soundness. -/
theorem rbrKnowledgeSound_of_configured (sound : BinaryJoltRbrKnowledgeSound) :
    Composition.BinaryJoltRbrKnowledgeSound := fun shape mask =>
  rbrKnowledgeSoundAt_of_configured shape mask (sound shape (inScope_of_mask mask))

/-- The configured path bound gives the mask-3 path bound. -/
theorem pathErrorLe_of_configured (bounded : BinaryJoltPathErrorLe) :
    Composition.BinaryJoltPathErrorLe := by
  intro shape mask path
  have atShape := bounded shape (inScope_of_mask mask) path
  rwa [binaryJoltNodeError_eq shape mask] at atShape

/-- Mask-3 completeness follows from the family obligations. -/
theorem binaryJolt_complete_mask : Composition.BinaryJoltComplete :=
  complete_of_configured binaryJolt_complete

/-- Mask-3 knowledge soundness follows from the family obligations. -/
theorem binaryJolt_rbrKnowledgeSound_mask (primeCount : Integer.PublishedPrimeCountBound) :
    Composition.BinaryJoltRbrKnowledgeSound :=
  rbrKnowledgeSound_of_configured (binaryJolt_rbrKnowledgeSound primeCount)

/-- The mask-3 path bound follows from the family obligations. -/
theorem binaryJolt_pathError_le_mask : Composition.BinaryJoltPathErrorLe :=
  pathErrorLe_of_configured binaryJolt_pathError_le

end BinaryJoltQed.Piop.Composition.Configured
