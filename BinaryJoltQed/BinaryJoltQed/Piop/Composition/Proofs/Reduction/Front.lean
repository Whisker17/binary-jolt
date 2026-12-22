import BinaryJoltQed.Piop.Composition.Defs.Reduction.Front
import BinaryJoltQed.Piop.Composition.Proofs.Carry
import BinaryJoltQed.Piop.Composition.Proofs.SparseWindows
import BinaryJoltQed.Piop.Composition.Proofs.Windows
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Hosted.Registration

/-!
# Checks and claims at the arithmetic boundary

The evaluator splits one transcript at a batch boundary. A failed check remains
a failure even though evaluation also computes the continuation. The prologue
itself has no checks and returns the original oracle data on either schedule.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Interactive Interaction PFunctor.FreeM Verifier.Transcript Integer Integer.Bridge Hosted
open Integer.Records (SparseOutput sparseDraw sparseDrawProtocolSpec updateOutput)
open private run_applyBatch from BinaryJoltQed.Piop.Composition.Proofs.Carry

variable {bundle next : OracleBundle} {spec tail : OracleProtocolSpec}

/-- At the arithmetic and joint outer boundaries, acceptance requires both the
checks of the first batch and those of the continuation on its actual output.
The schedule proof only fixes the types of the moves. -/
theorem step_checks {Output : Type}
    (first : Choreo .oracle (.base bundle) next Unit Unit Output spec)
    (phases : PhaseMap spec) (rest : Output → Batches next)
    (runs : ∀ result, (rest result).Follows tail)
    (data : bundle.Data) (tr : OracleTranscript (spec.append fun _ => tail)) :
    let parts := Generic.Transcript.split spec (fun _ => tail) tr
    let checked := first.eval data parts.1
    let joined := (Batches.step first phases rest).run (spec.append fun _ => tail)
      ⟨tail, rfl, runs⟩
    (joined.eval data tr).1.all Choreo.VerifierCheck.holds = true ↔
      checked.1.all Choreo.VerifierCheck.holds = true ∧
        (((rest checked.2.1).run tail (runs checked.2.1)).eval checked.2.2 parts.2).1.all
          Choreo.VerifierCheck.holds = true := by
  intro parts checked joined
  have bind : joined = first.bind (fun result => (rest result).run tail (runs result)) :=
    run_applyBatch (fun _ : Unit => first) id phases (fun _ : Unit => rest)
      (fun _ => runs) (fun _ => ⟨tail, rfl, runs⟩) () tr
  rw [bind]
  conv_lhs => rw [← Generic.Transcript.append_split spec (fun _ => tail) tr]
  rw [Choreo.eval_bind, List.all_append, Bool.and_eq_true]

/-- The challenge coordinates of the supplied transcript. There is no challenge
node when only the empty vector is possible. -/
def sparseCoordinates : (count : ℕ) → OracleTranscript (sparseDrawProtocolSpec count) →
    Fin count → F128
  | 0, _ => Fin.elim0
  | _ + 1, ⟨draws, _⟩ => draws

/-- No supplemental challenge or prover message is needed to host the sparse members. -/
theorem sparse_eval {Stage : Type} (earlier : Stage) (data : bundle.Data) (count : ℕ)
    (tr : OracleTranscript (sparseDrawProtocolSpec count)) :
    (sparseDraw Stage bundle count earlier).eval data tr =
      ([], updateOutput earlier count (sparseCoordinates count tr), data) := by
  cases count <;> cases tr <;> rfl

variable {stage : IntegerStage}

/-- Running the sparse draw preserves the split and uses each coordinate of the
given transcript, also when there are no coordinates. -/
theorem Prologue.ofSparse_eval (queries : FrontOracles bundle stage) (split : stage.Split)
    (earlier : stage.Stage) (data : bundle.Data)
    (tr : OracleTranscript (sparseDrawProtocolSpec (stage.sparseShape split).drawCount)) :
    let count := (stage.sparseShape split).drawCount
    let run := (sparseDraw stage.Stage bundle count earlier).eval data tr
    let sparse := Prologue.ofSparse queries split run.2.1
    sparse.split = split ∧ sparse.draws = sparseCoordinates count tr ∧ run.2.2 = data := by
  have recover (n : ℕ) (draws : Fin n → F128) :
      Integer.Records.drawsOf (Stage := stage.Stage) n (updateOutput earlier n draws) = draws := by
    cases n with
    | zero => exact Subsingleton.elim _ _
    | succ => rfl
  dsimp only
  rw [sparse_eval]
  exact ⟨rfl, recover _ _, rfl⟩

/-- With one level the projection preserves every original cell and reads no payload. -/
theorem FrontOracles.single_extend (one : stage.levels.nonterminalCount = 0)
    (data : stage.bundle.Data) :
    (FrontOracles.single stage one).extend data = (data, fun _ => false) := by
  unfold FrontOracles.extend
  rw [dite_eq_left one]
  rfl

/-- With several levels the sparse members use exactly the committed pair, even
when the prover sent an incorrect payload. -/
theorem FrontOracles.multiple_extend (many : stage.levels.nonterminalCount ≠ 0)
    (data : stage.extended.Data) :
    (FrontOracles.multiple stage).extend data = data := by
  unfold FrontOracles.extend
  rw [dite_eq_right many]
  rfl

namespace FrontSetup

variable {front : CommittedFront} {queries : FrontOracles bundle front.stage}
    (setup : FrontSetup front queries) (split : front.stage.Split)
    (out : SparseOutput front.stage.Stage (front.stage.sparseShape split).drawCount)
    (output : HostOutput (outerShape setup.bridge.logT) (Prologue.ofSparse queries split out).batch.shapes)

/-- Coverage sees all the primitive endpoints in order, with the original weights
and values. The same host point and native values supply the slot input.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer` -/
theorem registered_output :
    let sparse := Prologue.ofSparse queries split out
    let result := sparse.finish (logT := setup.bridge.logT) output
    let rebound := setup.rebind split out output
    List.ofFn rebound.order.registration.endpoint =
        result.endpoints.native.filterMap HostedProofs.primitive ∧
      rebound.order.registration.endpointValues = result.endpoints.values ∧
      rebound.layout.front.slots =
        slotInput (domain := ⟨setup.bridge.logT⟩) (shapes := sparse.batch.shapes) output := by
  intro sparse result rebound
  exact ⟨HostedProofs.registered_list rebound.order, rfl, congrArg FrontResult.slots rebound.same⟩

/-- Rebinding changes neither the native witness nor the placement of the M ranks. -/
theorem registered_witness (data : bundle.Data) :
    let rebound := setup.rebind split out output
    let bridge := rebound.order.registeredView
    bridge.registration.placement = setup.bridge.registration.placement ∧
      ∀ coverage, jointWitness setup.placed data =
        (rebound.register coverage).integer.checked.routed data := by
  intro rebound bridge
  exact ⟨rfl, fun coverage => jointWitness_eq (bridge := bridge) setup.placed
    (rebound.register coverage).integer data⟩

/-- The sparse step retains the input oracles and continues on the coordinates of
this transcript. With zero coordinates the entire transcript belongs to the suffix. -/
theorem sparse_checks (earlier : front.stage.Stage)
    (runs : ∀ result, (setup.afterDraw split result).Follows tail)
    (data : bundle.Data)
    (tr : OracleTranscript ((sparseDrawProtocolSpec (front.stage.sparseShape split).drawCount).append
      fun _ => tail)) :
    let count := (front.stage.sparseShape split).drawCount
    let parts := Generic.Transcript.split (sparseDrawProtocolSpec count) (fun _ => tail) tr
    let result := updateOutput earlier count (sparseCoordinates count parts.1)
    let draw := Batches.applyBatch (sparseDraw front.stage.Stage bundle count) earlier
      (fun _ => some (Ledger.bridgeId .sparsePrologue)) (setup.afterDraw split)
    ((draw.run ((sparseDrawProtocolSpec count).append fun _ => tail) ⟨tail, rfl, runs⟩).eval data tr).1.all
      Choreo.VerifierCheck.holds = true ↔
      (((setup.afterDraw split result).run tail (runs result)).eval data parts.2).1.all
        Choreo.VerifierCheck.holds = true := by
  intro count parts result draw
  have checks := step_checks (sparseDraw front.stage.Stage bundle count earlier)
    (fun _ => some (Ledger.bridgeId .sparsePrologue)) (setup.afterDraw split) runs data tr
  dsimp only at checks
  rw [sparse_eval] at checks
  exact checks.trans (and_iff_right rfl)

end FrontSetup

/-- The physical reader used after registration has the arithmetic front's advice
and pointer addresses, including any separate upper halves. -/
theorem FrontSetup.physical_eq {shape : Spec.Shape} {inst : Spec.Instance shape}
    (live : LivePlan inst) {queries : FrontOracles bundle live.front.stage}
    (setup : FrontSetup live.front queries) :
    live.physical = physicalAt setup.placed.frame setup.reservation live.front.stage.plan := by
  have time : live.front.packing.placement.logT = setup.placed.frame.logT :=
    (setup.placed.trace.trans setup.commitment.traceLength).symm
  have pointers : live.front.packing.placement.pointerSpans =
      Integer.Records.recordSpans setup.reservation.ranks
        (Spec.pointerCells setup.placed.frame.logT setup.reservation.pointerChunks) := by
    unfold Integer.Records.RecordPlacement.pointerSpans Integer.Records.RecordPlacement.pointerWidths
    rw [setup.ranks, time, setup.chunks]
    rfl
  have capacity : live.front.packing.placement.capacity = fun opcode =>
      setup.placed.frame.placement.integerCapacity opcode.index :=
    live.front.stage.plan.reservation.trans (funext setup.capacities)
  simp only [LivePlan.physical, physicalAt, setup.suffix, setup.shared, setup.upper,
    setup.interleaved, pointers, capacity]

/-- Both branches use the member windows selected before the exponent split.
Sign extensions contribute coordinates without adding an outer report. -/
theorem prologue_windows {front : CommittedFront} {plan : Integer.Records.SparsePlan}
    (pinned : front.Pinned plan) (queries : FrontOracles bundle front.stage)
    (split : front.stage.Split)
    (out : SparseOutput front.stage.Stage (front.stage.sparseShape split).drawCount) :
    (Prologue.ofSparse queries split out).batch.shapes = sparseWindows plan.shape := by
  let sparse := Prologue.ofSparse queries split out
  exact (represented_windows sparse.batch sparse.represents
    ⟨fun _ _ _ => false, fun _ => false⟩).trans (congrArg sparseWindows (pinned_shape pinned split))

/-- Once the coverage suffix has a common schedule, the joint outer window is
fixed for every split and draw. Only the cycle dimension of the native schedule
enters this batch. -/
theorem FrontSetup.afterDraw_follows {front : CommittedFront} {plan : Integer.Records.SparsePlan}
    {queries : FrontOracles bundle front.stage} (setup : FrontSetup front queries)
    (pinned : front.Pinned plan) (windows : NativeWindows) (cycles : setup.bridge.logT = windows.cycles)
    (split : front.stage.Split)
    (out : SparseOutput front.stage.Stage (front.stage.sparseShape split).drawCount)
    (later : Moves)
    (suffix : ∀ output,
      let next := setup.rebind split out output
      (next.layout.fromCoverage next.register next.certificate next.access).Follows later.spec) :
    (setup.afterDraw split out).Follows
      ((windows.outer (sparseWindows plan.shape)).followedBy later).spec := by
  unfold FrontSetup.afterDraw fromPrologue
  refine Batches.follows_step ?_ suffix
  exact congrArg₂ (fun cycles shapes =>
    OracleProtocolSpec.challenge (Fin (6 + cycles) → F128)
      (hostProtocolSpec (outerShape cycles) shapes)) cycles (prologue_windows pinned queries split out)

end BinaryJoltQed.Piop.Composition.Epoch1
