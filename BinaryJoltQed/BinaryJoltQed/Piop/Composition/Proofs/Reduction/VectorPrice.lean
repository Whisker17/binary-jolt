import BinaryJoltQed.Piop.Composition.Proofs.Reduction.AppendPrice
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.StagedBind

/-!
# The crossing vector in the staged cycle price

The post-batch script has no challenge after the crossing vector on a cycle
source. Its error function therefore agrees with the ledger even off a chosen
path. The common price in `staged_weight_bind_checked` can use the checked
cycle rows followed by the continuation's own rows. The continuation may also
supply an arbitrary error function on a fixed schedule.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open scoped ENNReal
open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript Router.Cycles
open Integer.Bridge Ledger Ledger.Epoch1
open Router.Slots (Errors)
open Memory.Bytecode.HostComposition (errors)
open Reduce.Cycles (TableView)
open BinaryDraws (price prefixPrice)
open CrossingRegistration (cycleWeightError)

variable {a : Admitted} {o : ConfiguredOracles a} {view : TableView a o.bundle}
    {placed : Placement view} {host : JoinHost a o} {shape : ReplayShape}

namespace CrossingWeight

private theorem draw_only (n : ℕ) {q : OracleProtocolSpec} (empty : q = OracleProtocolSpec.done) :
    errors (p := drawSpec n) (q := q) (draw_error n) (fun _ => 0) =
      fun _ => if n = 0 then 0 else nodeError 1 := by
  subst q
  cases n with
  | zero =>
    funext c
    exact c.val.elim
  | succ =>
    funext c
    rcases c with ⟨⟨⟩ | ⟨⟨⟩, child⟩, _⟩
    · rfl
    · exact child.elim

/-- The empty product and Xbigint schedules leave just the vector root at any
positive width. At width zero there is no node, even a deterministic one.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::Straddles::bind`,
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::rows` -/
theorem after_error_eq (source : CycleSource host placed) :
    after_error host =
      fun _ => if host.families.crossingCount = 0 then 0 else nodeError 1 := by
  have empty := congrArg₂ (fun big products =>
    FreeM.append (bigintSpec big) fun _ =>
      FreeM.append (productRoundsSpec products) fun _ => OracleProtocolSpec.done)
    source.afterBatch_shape.2 source.afterBatch_shape.1
  exact draw_only host.families.crossingCount empty

end CrossingWeight

namespace CycleSource

variable (source : CycleSource host placed)

include source in
/-- The true post-batch error reads the single weight row when present.
An idle reservation has the same price as a live one. -/
theorem after_error_price (dims : CycleDimensions host shape) :
    CrossingWeight.after_error host =
      price (s := host.afterBatchSpec)
        (cycleRows (plainLinear .straddleWeights shape.crossings.length)) := by
  exact (CrossingWeight.after_error_eq source).trans (source.post_price dims).symm

/-- The error in the staged soundness tree agrees at each node of the checked
script, including the optional link and the crossing draw after the terminal.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
theorem cycle_weight_error_eq (dims : CycleDimensions host shape) :
    cycleWeightError source (nodeError (phaseLoss shape.linkGroups)) =
      price (s := source.checkedSpec) (cycleRows (checkedCycleEvents shape)) := by
  unfold cycleWeightError
  rw [CrossingWeight.after_error_eq source]
  exact source.checked_price dims

/-- The price premise of `staged_weight_bind_checked` with one table for all
returns. The suffix keeps its local indices, including deterministic draws.
No assumption on the existence of a transcript is needed. -/
theorem staged_weight_prices (dims : CycleDimensions host shape)
    {q tail : OracleProtocolSpec} (rows : List (ℕ × Ledger.Epoch1.Node)) :
    let later : Errors q := price rows
    let cost : Errors tail := price (cycleRows (checkedCycleEvents shape) ++ rows)
    ∀ e : tail = FreeM.append source.checkedSpec (fun _ => q),
      (e ▸ cost : Errors (FreeM.append source.checkedSpec fun _ => q)) =
        errors (cycleWeightError source (nodeError (phaseLoss shape.linkGroups))) later := by
  intro later cost e
  unfold cycleWeightError
  rw [CrossingWeight.after_error_eq source]
  exact source.checked_price_append dims (q := q) (tail := tail) rows e

/-- A continuation already priced on its own tree can keep that assignment
verbatim. Only the first schedule is identified with the selected cycle script. -/
theorem staged_weight_errors (dims : CycleDimensions host shape)
    {first q : OracleProtocolSpec} (same : first = source.checkedSpec) (later : Errors q) :
    let tail := FreeM.append first fun _ => q
    let cost : Errors tail := errors (price (s := first) (cycleRows (checkedCycleEvents shape))) later
    ∀ e : tail = FreeM.append source.checkedSpec (fun _ => q),
      (e ▸ cost : Errors (FreeM.append source.checkedSpec fun _ => q)) =
        errors (cycleWeightError source (nodeError (phaseLoss shape.linkGroups))) later := by
  subst first
  intro tail cost e
  exact congrArg (fun f : Errors source.checkedSpec => errors f later)
    (source.cycle_weight_error_eq dims).symm

/-- Cut the common table at any challenge index. The cycle part uses its
actual staged errors up to the cut. No suffix node is charged at a split or
terminal failure, and a cut past the vector retains its price. -/
theorem staged_weight_prefix (dims : CycleDimensions host shape)
    {q tail : OracleProtocolSpec} (rows : List (ℕ × Ledger.Epoch1.Node)) (k : ℕ)
    (e : tail = FreeM.append source.checkedSpec fun _ => q) :
    let first := cycleRows (checkedCycleEvents shape)
    (e ▸ prefixPrice (s := tail) (first ++ rows) k :
      Errors (FreeM.append source.checkedSpec fun _ => q)) =
      errors (p := source.checkedSpec) (q := q)
        (fun c => if before c < k then
          cycleWeightError source (nodeError (phaseLoss shape.linkGroups)) c else 0)
        (prefixPrice rows (k - first.length)) := by
  intro first
  subst tail
  refine ((source.run_prices dims).prefixPrice_append q rows k).trans ?_
  refine congrArg (fun f : Errors source.checkedSpec =>
    errors f (prefixPrice (s := q) rows (k - first.length))) ?_
  funext c
  have index := ((source.run_prices dims).sample_at c).1
  obtain ⟨row, found, _, cost⟩ := (source.run_prices dims).price_at c
  rw [source.cycle_weight_error_eq dims, cost]
  change ((((cycleRows (checkedCycleEvents shape)).take k)[PhaseMap.localIndex c]?).map
    fun r => r.2.price.error).getD 0 = _
  rw [List.getElem?_take, found, index]
  by_cases reached : before c < k <;> simp [reached]

end CycleSource

namespace CrossingRegistration

open private cycleMoves memoryMoves router_specs memory_follows_all from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule

/-- Fix the schedule and both price tables before varying the selected crossing
samples or the slot return. Any native plan for this placement and program can
serve as the reference. The stage follows that schedule on every result, and
the displayed equality supplies the price premise for every transport proof.

The rows of the memory continuation are parameters. Its checked certificate
must still use that assignment on the unread transcript.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`,
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
theorem native_staged_prices (base : Native o placed) (rows : List (ℕ × Ledger.Epoch1.Node)) :
    let cycles := cycleMoves a.logT (families placed.frame)
    let suffix := memoryMoves base.program placed
    let tail := (cycles.followedBy suffix).spec
    let sh := base.cycleProjection
    let later : Errors suffix.spec := price rows
    let cost : Errors tail := price (cycleRows (checkedCycleEvents sh) ++ rows)
    ∀ (plan : Native o placed), plan.program = base.program →
      ∀ access : Openings.ColumnAccess view,
      let rest := withoutInteger plan.source plan.absent access
      (∀ y, (rest y).Follows suffix.spec) ∧
      (∀ stmt, (plan.source.staged stmt rest).Follows tail) ∧
      tail = FreeM.append plan.source.checkedSpec (fun _ => suffix.spec) ∧
      ∀ e : tail = FreeM.append plan.source.checkedSpec (fun _ => suffix.spec),
        (e ▸ cost : Errors (FreeM.append plan.source.checkedSpec fun _ => suffix.spec)) =
          errors (cycleWeightError plan.source (nodeError (phaseLoss sh.linkGroups))) later := by
  intro cycles suffix tail sh later cost plan same access rest
  have runs : ∀ y, (rest y).Follows suffix.spec := by
    intro y
    change (rest y).Follows (memoryMoves base.program placed).spec
    rw [← same]
    exact memory_follows_all plan.source plan.absent access y
  have spec : tail = FreeM.append plan.source.checkedSpec (fun _ => suffix.spec) :=
    congrArg (fun s : OracleProtocolSpec => FreeM.append s fun _ => suffix.spec)
      (router_specs plan).2.symm
  have projection : plan.cycleProjection = base.cycleProjection := by
    unfold Native.cycleProjection
    rw [same]
  have dims : CycleDimensions plan.host base.cycleProjection :=
    projection ▸ plan.cycle_dimensions
  refine ⟨runs, fun _ => ⟨suffix.spec, spec, runs⟩, spec, ?_⟩
  exact plan.source.staged_weight_prices dims (q := suffix.spec) (tail := tail) rows

end CrossingRegistration

end BinaryJoltQed.Piop.Composition.Epoch1
