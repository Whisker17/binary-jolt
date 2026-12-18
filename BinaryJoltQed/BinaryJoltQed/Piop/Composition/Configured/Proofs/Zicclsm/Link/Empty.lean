import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Early
import BinaryJoltQed.Piop.Composition.Proofs.Header

/-!
# Routing without a live integer gather

This applies both router reductions directly to the continuation of the empty
coverage batch. The memory reports are needed only at outputs built from the
actual link draws, cycle point and prover opening.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured.LinkProof

open Interactive Router Reduce.Ports Verifier.Transcript Integer.Bridge Protocol

variable {shape : Spec.Shape} {inst : Spec.Instance shape} {a : Verifier.Admitted}
  {B : OracleBundle} {v : Reduce.Cycles.TableView a B}
  (n : Memory.Bytecode.NativeConfiguration a)
  (p : PortPlacement (PortGeometry.ofAdmitted inst.admitted) v)
  (trace : B.Data → BitTable a) (d : B.Data) (x : Slots.Input ⟨a.logT⟩)

def project (out : Slots.Output ⟨a.logT⟩) : Cycles.Input a :=
  ⟨out.input.cyclePoint, out.claims.slotPoint,
    fun i => out.claims.folds (Cycles.memberCatalogueRouter i)⟩

set_option maxRecDepth 4096
set_option maxHeartbeats 650000

theorem empty_run (scope : shape.configuration.InScope = true) (rows : NativeRows inst n)
    (read : B.Data → Witness shape)
    (count : CountCorrect p (inst.decodeStraddle ∘ read) d)
    (safe : Safe n p trace (inst.decodeStraddle ∘ read) d)
    (rest : ∀ s : Slots.Output ⟨a.logT⟩,
      (withoutGather n trace (inst.decodeStraddle ∘ read) p (project s)).batch.Out → Batches B)
    (callback : ∀ s, let batch := withoutGather n trace (inst.decodeStraddle ∘ read) p (project s)
      ∀ l y o, let out := batch.batch.output l y o
        let router := routerClaims (PortGeometry.ofAdmitted inst.admitted) (project s) y o.1 l o.2
        (rest s out).Proves shape d
          (MemoryFacts n p (trace d) (inst.decodeStraddle (read d)) d router ∧
            RouterMirrors (trace d) router.slot router.cycle))
    (address : AddressFailure n p d →
      ∀ s, let batch := withoutGather n trace (inst.decodeStraddle ∘ read) p (project s)
        ∀ l y o, (rest s (batch.batch.output l y o)).Proves shape d False) :
    let g := PortGeometry.ofAdmitted inst.admitted
    let tables := machineTables (bundle := B) n trace (inst.decodeStraddle ∘ read)
    let r := Slots.NativeRouting.configured tables (g.occupied .load)
    (Batches.applyBatch (Slots.configuredProtocol _ r [] Hosted.noMembers) x
      (PhaseMap.hosted .routerSlots 2) fun s =>
      let batch := withoutGather n trace (inst.decodeStraddle ∘ read) p (project s)
      Batches.applyBatch (Cycles.configuredProtocol a (linkPhase g) batch none) ()
        (PhaseMap.hosted .routerCycles (1 + (linkPhase g).isSome.toNat)) (rest s)).Proves shape d
        ((x,d) ∈ Slots.inputLanguage r ∧ Routed n p trace (inst.decodeStraddle ∘ read) d) := by
  intro g tables r
  let recs := inst.decodeStraddle ∘ read
  let batch := fun s => withoutGather n trace recs p (project s)
  let child := fun s => cycleRun trace (batch s) (rest s)
  let parent := Batches.applyBatch (Slots.configuredProtocol _ r [] Hosted.noMembers) x
    (PhaseMap.hosted .routerSlots 2) child
  refine pipeline n p trace recs d (project (a := a)) child parent
    (fun s => (s,d) ∈ Slots.outputLanguage r) _ safe ?_ ?_ ?_
  · intro s
    let input := project (a := a) s
    let checked := withoutGather_stage n trace input scope rows read p
    refine make_step n p trace recs d input (batch s) checked rows.1 (header_ports inst)
      (rest s) _ (fun ok => (withoutGather_input_claims n trace recs p s d ok).1)
      ?_ (fun bad => address bad s) ?_
    · intro l y o
      apply (callback s l y o).mono
      rintro ⟨facts, mirror⟩
      refine ⟨reports_of_output n p trace recs d input l y o.1 o.2 facts mirror, ?_⟩
      intro hot decoded req
      obtain ⟨nv, op, pending⟩ := router_output n p trace recs d input y l false o.1 o.2
        count (by simp) hot decoded req facts
      exact ⟨⟨nv, op⟩, pending⟩
    · intro hot decoded
      let pre := (nativeRouter (bundle := B) n trace recs input g p.tables false).batch
      let valid : Set (pre.Out × B.Data) := {q | q.1.2.1 = adjust
        (routerValues n trace recs input (g.occupied .load) false (g.occupied .store) q.1.1 q.2)
        (overlap n p trace input q.2 q.1.1)}
      refine early_links n p trace recs input d false pre id (revised n p trace recs input)
        valid rows.1 (header_ports inst) checked.contract (fun _ _ => rfl) ?_
        (fun _ _ _ _ h => h) (rest s) ?_
      · intro l y o data valid
        exact revised_terminal n p trace recs input data y false o
          (router_terminal n trace scope rows read input p false).2.2 valid
      · intro l y o
        exact (callback s l y o).mono fun h =>
          adjusted_output n p trace recs input d y l false o.1 o.2 count (by simp) hot decoded h.1
  · intro tail
    apply Batches.Proves.mono (native_slots_run r x d (ι := Empty) (fun _ => 0)
      (fun _ _ => 0) (fun i => nomatch i)
      (Slots.configured_initial tables _) (Slots.configured_terminal tables _) child
      (fun s _ => (tail s).mono fun h => ⟨h, fun i => nomatch i⟩))
    exact And.left
  · intro m q deg tail
    exact native_restrict r x d q deg child (fun s _ => tail s)

end BinaryJoltQed.Piop.Composition.Configured.LinkProof
