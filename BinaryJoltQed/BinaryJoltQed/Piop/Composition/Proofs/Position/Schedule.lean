import BinaryJoltQed.Piop.Composition.Proofs.Position.Front
import BinaryJoltQed.Piop.Composition.Proofs.Position.Ledger
import BinaryJoltQed.Piop.Composition.Proofs.Position.Windows

/-!
# The phase list of the configured batches

The configured batches produce the phase list in the header ledger for every choice of
prime and commitment order.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction Integer Integer.Bridge Integer.Records Hosted Ledger Protocol

variable {shape : Spec.Shape} {inst : Spec.Instance shape} {bundle : OracleBundle}

namespace LivePlan

variable (live : LivePlan inst)

/-- Registration uses the public windows for every outer report and either opening. -/
private theorem outer_names {read : bundle.Data → Witness shape} (view : BridgeView bundle)
    (matched : live.Matches read view) (certificate : PointerCertificateView view)
    (extend : bundle.Data → live.front.stage.extended.Data) (split : live.front.stage.Split)
    (prologue : SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    (opening : ∀ view : BridgeView bundle,
      HostOutput (outerShape view.logT) (live.members split prologue).shapes →
        LastOpening (committedTable view)) :
    let w := headerWindows shape ⟨inst⟩
    (live.outerWithBridge view matched certificate extend split prologue opening).Names
      (hostedIds .spartanOuter 2 (hostRounds (outerShape w.cycles) (sparseWindows live.sparse.shape)) ++
        w.registeredIds (recordWindows shape live.integer live.sparse)) := by
  intro w
  let native := tableWindows view.bytecode (committedTable view)
    (portGeometry inst view.straddleLoad view.straddleStore)
  have same : native = w := table_windows_eq matched.native (committedTable view) rfl matched.sheets
    (live.geometry_eq matched) ⟨inst⟩
  have ram : 0 < Tables.logKRam native.widths := by
    rw [same]
    exact header_ram_pos inst
  rw [← same, ← live.member_windows split prologue]
  unfold outerWithBridge
  extract_lets placement batch tables stage
  refine .step ((native.count_outer batch.shapes).hosted .spartanOuter) fun result => ?_
  extract_lets claims orderExists order endpoints
  have records := live.record_windows matched split prologue result orderExists.choose
    orderExists.choose_spec.1 order
  rw [← records]
  exact live.registered_names order.registeredView placement _
    orderExists.choose.reads endpoints _ (opening view result) ram

/-- The original sheets determine the bridge in both commitment branches. -/
private theorem after_prologue_names (read : bundle.Data → Witness shape)
    (extend : bundle.Data → live.front.stage.extended.Data) (split : live.front.stage.Split)
    (prologue : SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    (opening : ∀ view : BridgeView bundle,
      HostOutput (outerShape view.logT) (live.members split prologue).shapes →
        LastOpening (committedTable view)) :
    let w := headerWindows shape ⟨inst⟩
    (live.afterPrologue read extend split prologue opening).Names
      (hostedIds .spartanOuter 2 (hostRounds (outerShape w.cycles) (sparseWindows live.sparse.shape)) ++
        w.registeredIds (recordWindows shape live.integer live.sparse)) :=
  live.outer_names (live.bridge read) (live.bridge_matches read)
    ⟨_, rfl, live.certificate_placed read⟩ extend split prologue opening

/-- All four choices of prime and commitment order lead to the same public suffix. -/
theorem batches_names : live.batches.Names live.ids := by
  unfold batches arithmetic ids
  dsimp only
  split
  · cases prime : live.plan.prime with
    | fixed =>
      exact .step (live.spells_single_fixed prime) fun result =>
        .step (live.spells_sparse result.2) fun prologue => live.after_prologue_names _ _ _ _ _
    | sampled choice =>
      exact .step (live.spells_single_sampled prime) fun result =>
        .step (live.spells_sparse result.2) fun prologue => live.after_prologue_names _ _ _ _ _
  · cases prime : live.plan.prime with
    | fixed =>
      exact .step (live.spells_multiple_fixed prime) fun result =>
        .step (live.spells_sparse result.2) fun prologue => live.after_prologue_names _ _ _ _ _
    | sampled choice =>
      exact .step (live.spells_multiple_sampled prime) fun result =>
        .step (live.spells_sparse result.2) fun prologue => live.after_prologue_names _ _ _ _ _

end LivePlan

/-- Each instance gives the same list, namely the identifiers of the header ledger.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic` -/
theorem afterCommit_names (inst : Spec.Instance shape) (mask : shape.configuration.mask = 3) :
    (afterCommit inst mask).Names ((ledger shape (ScheduleInputs.ofShape shape)).map Phase.id) := by
  unfold afterCommit
  split
  · rename_i absent
    rw [empty_ledger_ids inst absent]
    exact empty_names inst mask (header_ram_pos inst)
  · rename_i plan selected
    let recovered := plan_recovered inst plan selected
    let integer := shape.placement.integer.get (Option.isSome_iff_exists.mpr recovered.1)
    let sparse := (arithmeticPlan inst.header.integerCapacity inst.header.integerCount plan).get
      (Option.isSome_iff_exists.mpr recovered.2)
    let live : LivePlan inst :=
      ⟨mask, plan, integer, sparse, selected, (Option.some_get _).symm, (Option.some_get _).symm⟩
    rw [live.ledger_ids live.layout_eq live.auxiliary_variables]
    exact live.batches_names

end BinaryJoltQed.Piop.Composition
