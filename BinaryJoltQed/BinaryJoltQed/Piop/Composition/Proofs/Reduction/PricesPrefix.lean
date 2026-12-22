import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PricesPhases

/-!
# Ledger charges at the checked cycle verifier's stopping points

An ArkLib transcript supplies a complete path even on rejection. In `runWith`
the pending split precedes all challenges. The quintic codec recovers the
omitted coefficient from the claimed sum, so the round equations hold by
construction. The next possible failures are the output and terminal checks
in `checkedCore`, before the crossing weights. The advice coverage check in
`afterBatch` follows those weights.

This accounts for assigned prices only. Local soundness of the checks is a
separate obligation.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript Router.Cycles
open Integer.Bridge Ledger Ledger.Epoch1
open Reduce.Cycles (TableView)

private theorem path_card {s : OracleProtocolSpec} {events : List Event}
    (draws : BinaryDraws s (cycleRows events)) (path : Path s) :
    (challengeNodesOn oracleRoles s path).card = (events.flatMap Event.nodes).length := by
  have count {t : OracleProtocolSpec} {rows : List (ℕ × Ledger.Epoch1.Node)}
      (h : BinaryDraws t rows) (p : Path t) :
      (∑ _ ∈ challengeNodesOn oracleRoles t p, (1 : ℕ)) = rows.length := by
    induction h with
    | done => simp [OracleProtocolSpec.done, challengeNodesOn]
    | message _ ih =>
      obtain ⟨x, p⟩ := p
      rw [sum_challengeNodesOn_sender rfl]
      exact ih x p
    | scalar _ ih | vector _ _ ih =>
      obtain ⟨⟨⟩, p⟩ := p
      rw [sum_challengeNodesOn_receiver rfl, ih p, List.length_cons, Nat.add_comm]
  rw [← cycleRows_nodes, List.length_map]
  simpa only [Finset.sum_const, nsmul_eq_mul, Nat.cast_id, mul_one] using count draws path

namespace CycleSource

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {host : JoinHost admitted oracles} {view : TableView admitted oracles.bundle}
    {placement : Placement view} {shape : ReplayShape}
    (source : CycleSource host placement)

private theorem labelled_price (dims : CycleDimensions host shape)
    (path : Path source.checkedSpec) (k : ℕ) :
    (∑ c ∈ (challengeNodesOn oracleRoles source.checkedSpec path).filter
        (fun c => before c < k ∧ source.checkedPhases c ≠ none),
      (((cycleRows (checkedCycleEvents shape))[before c]?).map
        fun row => row.2.price.error).getD 0) =
      ((((checkedCycleEvents shape).flatMap Event.nodes).take k).map
        fun node => node.price.error).sum := by
  rw [← source.run_prefix_error dims path k, Finset.sum_filter]
  refine Finset.sum_congr rfl ?_
  intro c _
  obtain ⟨index, row, _, sample⟩ := (source.run_prices dims).sample_at c
  have named : source.checkedPhases c ≠ none :=
    fun missing => sample.charged (((source.checked_spells dims).lookup c).1.mp missing)
  change _ = ((((cycleRows (checkedCycleEvents shape)).take k)[PhaseMap.localIndex c]?).map
    fun entry => entry.2.price.error).getD 0
  simp only [and_iff_left named, index, List.getElem?_take]
  by_cases reached : before c < k <;> simp [reached]

private theorem stopping_cut (pending passed : Bool) {batch full : List Ledger.Epoch1.Node}
    {n m : ℕ} (batchCount : n = batch.length) (fullCount : m = full.length)
    (post : ∃ rest, full = batch ++ rest) :
    let stop := if pending then (if passed then m else n) else 0
    let paid := if pending then (if passed then full else batch) else []
    stop = paid.length ∧ ∃ rest, full = paid ++ rest := by
  cases pending with
  | false => exact ⟨rfl, full, (List.nil_append full).symm⟩
  | true =>
    cases passed with
    | false => exact ⟨batchCount, post⟩
    | true => exact ⟨fullCount, [], (List.append_nil full).symm⟩

set_option maxHeartbeats 600000 in
/-- Count challenges on the transcript of the checked batch up to its first
failed check. Passing the batch reaches the whole fragment, even if the later
coverage check fails. Each nonempty crossing vector contributes one node. -/
theorem stopping_prefix_error (dims : CycleDimensions host shape) (statement : host.Statement)
    (data : oracles.bundle.Data) (tr : OracleTranscript source.checkedSpec) :
    let batch := (Generic.Transcript.split (host.runSpec source.checkedBatch)
      (fun _ => FreeM.append host.afterBatchSpec fun _ => OracleProtocolSpec.done) tr).1
    let pending := host.registered.splits (host.slots statement)
    let passed := ((host.runWith source.checkedBatch statement).eval data batch).1.all
      Choreo.VerifierCheck.holds
    let nodes := challengeNodesOn oracleRoles source.checkedSpec (Generic.Transcript.path tr)
    let stop := if pending then
        if passed then nodes.card
        else (challengeNodesOn oracleRoles (host.runSpec source.checkedBatch) batch.path).card
      else 0
    let paid := if pending then
        if passed then (checkedCycleEvents shape).flatMap Event.nodes
        else (cycleBatchEvents shape).flatMap Event.nodes
      else []
    stop = paid.length ∧
      (shape.cycleEvents.flatMap Event.nodes).take stop = paid ∧
      (∑ c ∈ nodes.filter (fun c => before c < stop ∧ source.checkedPhases c ≠ none),
        (((cycleRows (checkedCycleEvents shape))[before c]?).map
          fun row => row.2.price.error).getD 0) =
        (paid.map fun node => node.price.error).sum ∧
      (paid.map fun node => node.price.error).sum ≤
        (((checkedCycleEvents shape).flatMap Event.nodes).map fun node => node.price.error).sum := by
  intro batch pending passed nodes stop paid
  have cut : stop = paid.length ∧
      ∃ rest, (checkedCycleEvents shape).flatMap Event.nodes = paid ++ rest := by
    refine stopping_cut pending passed (path_card (source.batch_prices dims) batch.path)
      (path_card (source.run_prices dims) (Generic.Transcript.path tr)) ?_
    rw [checkedCycleEvents, List.flatMap_append]
    exact ⟨_, rfl⟩
  obtain ⟨count, rest, parts⟩ := cut
  refine ⟨count, ?_, ?_, ?_⟩
  · obtain ⟨later, schedule⟩ := checkedCycleEvents_prefix shape
    rw [schedule, List.flatMap_append, parts, List.append_assoc, count, List.take_left]
  · have taken : ((checkedCycleEvents shape).flatMap Event.nodes).take stop = paid := by
      rw [parts, count, List.take_left]
    exact (source.labelled_price dims (Generic.Transcript.path tr) stop).trans
      (congrArg (fun xs : List Ledger.Epoch1.Node => (xs.map fun node => node.price.error).sum)
        taken)
  · rw [parts, List.map_append, List.sum_append]
    exact le_self_add

end CycleSource

end BinaryJoltQed.Piop.Composition.Epoch1
