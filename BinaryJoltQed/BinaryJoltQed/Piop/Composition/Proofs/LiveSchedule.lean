import BinaryJoltQed.Piop.Composition.Defs.Schedule
import BinaryJoltQed.Piop.Composition.Proofs.RecordWindows

/-!
# The schedule with live integer records

The single-level and multilevel arguments use the same sparse and native
batches. Only the latter carries a second commitment into the openings.

## Main definitions

`liveMoves` selects the schedule from the recovered integer plan.

## Main results

* `LivePlan.outer_follows` checks every joint outer report and its registration.
* `LivePlan.batches_follows` checks both prime sources and both commitment branches.
-/

namespace BinaryJoltQed.Piop.Composition.LivePlan

open Interactive Interaction Integer Integer.Bridge Integer.Records Hosted

variable {shape : Spec.Shape} {inst : Spec.Instance shape} {bundle : OracleBundle}
  (live : LivePlan inst)

-- CHECK: crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream
/-- The joint outer point and its reports change the registered claims. Every
report leaves the same windows, provided the opening script uses the commitment
branch selected before the outer batch. -/
theorem outer_follows {read : bundle.Data → Witness shape} (view : BridgeView bundle)
    (matched : live.Matches read view) (certificate : PointerCertificateView view)
    (extend : bundle.Data → live.front.stage.extended.Data) (split : live.front.stage.Split)
    (prologue : SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    (opening : ∀ view : BridgeView bundle,
      HostOutput (outerShape view.logT) (live.members split prologue).shapes →
        LastOpening (committedTable view))
    (auxiliary : Bool) (branch : ∀ result, (opening view result).hasAuxiliary = auxiliary) :
    let windows := headerWindows shape ⟨inst⟩
    (live.outerWithBridge view matched certificate extend split prologue opening).Follows
      ((windows.outer (sparseWindows live.sparse.shape)).followedBy
        (windows.registered (recordWindows shape live.integer live.sparse) auxiliary)).spec := by
  intro windows
  have native : tableWindows view.bytecode (committedTable view)
      (portGeometry inst view.straddleLoad view.straddleStore) = windows :=
    table_windows_eq matched.native (committedTable view) rfl matched.sheets
      (live.geometry_eq matched) ⟨inst⟩
  rw [← native]
  unfold outerWithBridge
  extract_lets placement batch tables stage
  refine Batches.follows_step ?_ fun result => ?_
  · rw [← live.member_windows split prologue]
    rfl
  · extract_lets claims orderExists order endpoints
    have records := live.record_windows matched split prologue result orderExists.choose
      orderExists.choose_spec.1 order
    rw [← records, ← branch result]
    exact live.registered_follows order.registeredView placement _
      orderExists.choose.reads endpoints _ (opening view result)

-- CHECK: crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream
/-- The original projection fixes the committed bridge for either opening script. -/
theorem after_prologue_follows (read : bundle.Data → Witness shape)
    (extend : bundle.Data → live.front.stage.extended.Data) (split : live.front.stage.Split)
    (prologue : SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    (opening : ∀ view : BridgeView bundle,
      HostOutput (outerShape view.logT) (live.members split prologue).shapes →
        LastOpening (committedTable view))
    (auxiliary : Bool)
    (branch : ∀ view result, (opening view result).hasAuxiliary = auxiliary) :
    let windows := headerWindows shape ⟨inst⟩
    (live.afterPrologue read extend split prologue opening).Follows
      ((windows.outer (sparseWindows live.sparse.shape)).followedBy
        (windows.registered (recordWindows shape live.integer live.sparse) auxiliary)).spec :=
  live.outer_follows (live.bridge read) (live.bridge_matches read)
    ⟨_, rfl, live.certificate_placed read⟩ extend split prologue opening auxiliary
      (branch (live.bridge read))

-- CHECK: crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic
/-- The selected prime changes only the modular prefix. Both choices leave the
same logical partition, with a payload precisely for a multilevel plan. -/
theorem batches_follows :
    live.batches.Follows (liveMoves shape ⟨inst⟩ live.plan live.integer live.sparse
      live.valid.bounded).spec := by
  unfold batches arithmetic liveMoves
  dsimp only
  split
  · rename_i single
    have one : live.sparse.schedule.nonterminalCount = 0 := single
    rw [ite_eq_left one]
    cases prime : live.plan.prime <;>
      refine Batches.follows_step ?_ fun result => Batches.follows_step ?_ fun prologue => ?_
    all_goals
      first
      | simp only [frontMoves, modularMoves, prime]; rfl
      | rw [← live.split_shape result.2]; rfl
      | apply live.after_prologue_follows; intros; rfl
  · rename_i multiple
    have many : live.sparse.schedule.nonterminalCount ≠ 0 := multiple
    rw [ite_eq_right many]
    cases prime : live.plan.prime <;>
      refine Batches.follows_step ?_ fun result => Batches.follows_step ?_ fun prologue => ?_
    all_goals
      first
      | simp only [frontMoves, modularMoves, prime]; rfl
      | rw [← live.split_shape result.2]; rfl
      | apply live.after_prologue_follows; intros; rfl

end BinaryJoltQed.Piop.Composition.LivePlan
