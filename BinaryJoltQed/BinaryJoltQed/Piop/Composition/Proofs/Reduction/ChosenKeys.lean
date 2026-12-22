import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CycleCharges
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.MatchingLoss
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PhaseSoundness
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ProviderAgreement
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.RouterTerminal
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.TerminalKeys

/-!
# Link soundness and terminal agreement for selected crossings

The placement fixes the link price. The selected gathers additionally fix
the provider sources used by the joined terminal. Both conclusions concern
the same checked batch, before the later crossing weights are drawn.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Verifier Router.Cycles Ledger
open Reduce.Cycles (TableView)

variable {a : Admitted} {oracles : ConfiguredOracles a}
    {view : TableView a oracles.bundle}

/-- The full link vector uses the loss of the native plan's cycle projection.
When neither family is reserved the protocol omits the phase.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::draw_links`,
`crates/binary-jolt-verifier/src/grinding/phase.rs::loss` -/
theorem Native.cycle_link_sound {placed : Placement view} (plan : Native oracles placed) :
    LinkPhaseSound (nodeError (phaseLoss plan.cycleProjection.linkGroups)) plan.host.phase
      plan.source.checkedBatch.toNativeConfiguration none :=
  plan.key_link_sound plan.cycle_dimensions (plan.key_matching_bound (shape := plan.cycleProjection))

namespace CrossingRegistration

/-- The terminal and link premises for the staged bind, in argument order.
The same selected entries supply the scalar provider and the crossing keys.
Terminal agreement is conditional on true output claims, for every opening.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` -/
theorem selected_keys (placed : Placement view)
    (prog : Memory.Bytecode.NativeConfiguration a)
    (configuration : prog.configuration = placed.frame.registration.configuration)
    (scope : prog.configuration.InScope = true)
    (absent : placed.frame.placement.integer.isSome = false)
    (route : Straddle.Family → ℕ → ℕ) (samples : Selections placed.frame) :
    let src := Placed.fixed placed prog route
    let first := noM (oracles := oracles) placed absent
    let plan : Native oracles placed :=
      { program := prog
        configuration := configuration
        scope := scope
        absent := absent
        load := samples.load.entry src
        store := samples.store.entry src
        loadKind := samples.load.kind src
        storeKind := samples.store.kind src
        layout := layout first src samples }
    (plan.source.checkedBatch.batch.withHosted a none).TerminalAgrees ∧
      LinkPhaseSound (nodeError (phaseLoss plan.cycleProjection.linkGroups)) plan.host.phase
        plan.source.checkedBatch.toNativeConfiguration none := by
  intro src first plan
  refine ⟨plan.source.checkedBatch_terminal plan.routers_terminal ?_, plan.cycle_link_sound⟩
  exact selected_sources_agree (oracles := oracles) placed prog configuration scope absent
    route samples

end CrossingRegistration

end BinaryJoltQed.Piop.Composition.Epoch1
