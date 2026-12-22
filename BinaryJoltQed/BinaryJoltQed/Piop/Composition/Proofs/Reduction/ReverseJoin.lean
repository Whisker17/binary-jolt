import BinaryJoltQed.Piop.Composition.Proofs.Reduction.EvaluatedSlot
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.Native

/-!
# Recovering the virtual slot claims from the crossing-only cycle batch

The five native sums determine the reported folds. The joined sum accounts for
the trace part of the prefix. The port fields must still account for its RAM part.
The implication uses the common multiplier as sampled, including zero.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.Native

open Interactive Interaction Protocol Verifier Verifier.Transcript Router.Cycles Integer.Bridge
open Reduce.Cycles (TableView)
open EvalContext (mleAt)
open Router.Slots (Checked Errors slotsNative)
open Router.Slots.Virtual (VirtualOutput RoutedGather virtualOutput honestPortFields
  prefixProtocol prefixProtocolSpec prefixClaims)
open VirtualOperands (ExitShape)
open private cycle_sum selector_product from BinaryJoltQed.Piop.Composition.Proofs.Interfaces
open private crossing_shape from BinaryJoltQed.Piop.Composition.Proofs.Reduction.NativeJoin
open private CrossingRegistration.virtual_projection CrossingRegistration.virtual_type
  CrossingRegistration.prefix_data from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.EvaluatedSlot
open Integer.Bridge.AdapterProofs
open private forall_append from BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Adapter

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {view : TableView admitted oracles.bundle} {placement : Placement view}
    (plan : Native oracles placement)

open CPoly in
private theorem reported_fold (linked : LinkedStatement plan.host.Statement plan.host.phase)
    (data : oracles.bundle.Data)
    (sums : (linked, data) ∈ plan.routers.toMemberBatch.inputLanguage) (index : Fin 5) :
    let slots := Join.slotOutput (domain := ⟨admitted.logT⟩) (exit := plan.host.exit)
      plan.registered.gathers linked.statement
    let router := memberCatalogueRouter index
    slots.claims.folds router =
      plan.source.routing.foldValue data slots.input.cyclePoint slots.claims.slotPoint router := by
  intro slots router
  let col := plan.factors (plan.input linked.statement) index data
  have claim := sums index
  change (∑ v : Fin admitted.logT → Fin 2,
    (Router.Cycles.cycleProduct (FixedCycleCoordinates.initial admitted) col).eval
      (![0, 1] ∘ v)) = slots.claims.folds router at claim
  rw [← claim, cycle_sum, plan.fold]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Fin.prod_univ_five]
  let sel := selectors plan.program slots.claims.slotPoint (plan.trace data) router.toLane
  change col 0 j * col 1 j * sel 0 j * sel 1 j * sel 2 j =
    col 0 j * col 1 j * mleAt (fun i => slots.claims.slotPoint (router.toLane.selectSlot i))
      (fun a => Tables.select admitted.widths (fieldTable (plan.trace data))
        plan.program.pub router.toLane a j)
  rw [selector_product plan.program]
  simp only [sel, mul_assoc]

private theorem reported_folds (linked : LinkedStatement plan.host.Statement plan.host.phase)
    (data : oracles.bundle.Data)
    (sums : (linked, data) ∈ plan.routers.toMemberBatch.inputLanguage) :
    (Join.slotOutput (exit := plan.host.exit) plan.registered.gathers linked.statement, data) ∈
      Router.Slots.outputLanguage plan.source.routing := by
  intro router
  have order : memberCatalogueRouter (Router.Slots.routerIndex router) = router := by
    cases router <;> rfl
  let slots := Join.slotOutput (domain := ⟨admitted.logT⟩) (exit := plan.host.exit)
    plan.registered.gathers linked.statement
  have h : slots.claims.folds (memberCatalogueRouter (Router.Slots.routerIndex router)) =
      plan.source.routing.foldValue data slots.input.cyclePoint slots.claims.slotPoint
        (memberCatalogueRouter (Router.Slots.routerIndex router)) :=
    plan.reported_fold linked data sums (Router.Slots.routerIndex router)
  rw [order] at h
  exact h

/-- The pending split belongs to the very statement sent to the cycle batch.
The count comes from the returned vector, independently of the weighted fold check. -/
private theorem bound_split {exit : ExitShape} (same : plan.host.exit = exit)
    (present : plan.registered.gathers ≠ [])
    (pack : VirtualOutput ⟨admitted.logT⟩ exit = plan.Statement)
    (v : VirtualOutput ⟨admitted.logT⟩ exit)
    (count : v.count = plan.registered.gathers.length) :
    plan.registered.split v.pending v.portExit =
      some (plan.host.joined (plan.binding.statement (cast pack v))) := by
  subst exit
  obtain ⟨_, owner, providers, _⟩ :=
    crossing_shape admitted.logT plan.load plan.store plan.loadKind plan.storeKind
  have success := Join.ofOutput_isSome plan.registered v count providers (Or.inl (owner present))
  obtain ⟨joined, hj⟩ := Option.isSome_iff_exists.mp success
  have pending := (CrossingRegistration.virtual_projection plan.registered.gathers
    present pack v).2
  change plan.registered.ofOutput v = some (plan.registered.joinedOf
    (domain := ⟨admitted.logT⟩) (exit := plan.host.exit) (cast pack v))
  unfold Join.Registered.joinedOf
  rw [pending]
  change plan.registered.ofOutput v = some ((plan.registered.ofOutput v).getD [])
  rw [hj, Option.getD_some]

/-- The port equality is an independent obligation on the reported fields. The
joined member supplies exactly the scaled residual, without cancelling alpha.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::from_upstream`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::Pending::split` -/
theorem output_of_sums {exit : ExitShape} (shape : plan.host.exit = exit)
    (present : plan.registered.gathers ≠ [])
    (pack : VirtualOutput ⟨admitted.logT⟩ exit = plan.Statement)
    (v : VirtualOutput ⟨admitted.logT⟩ exit) (data : oracles.bundle.Data)
    (linked : LinkedStatement plan.host.Statement plan.host.phase)
    (same : linked.statement = plan.binding.statement (cast pack v))
    (native : (linked, data) ∈ plan.routers.toMemberBatch.inputLanguage)
    (split : plan.registered.split v.pending v.portExit = some (plan.host.joined linked.statement))
    (joint : Join.claimValue (plan.host.joined linked.statement) =
      Hosted.cubeSum (Join.joinSummand admitted.logT (plan.host.joined linked.statement) data))
    (ports : v.port = honestPortFields admitted.logT plan.registered.gathers exit
      v.alpha v.prefixPoint data) :
    (v, data) ∈ Router.Slots.Virtual.outputLanguage plan.source.routing
      plan.registered.gathers exit := by
  subst exit
  have folds := plan.reported_folds linked data native
  rw [same] at folds
  have slot := (CrossingRegistration.virtual_projection plan.registered.gathers present pack v).1
  change (Join.slotOutput (domain := ⟨admitted.logT⟩) (exit := plan.host.exit)
    plan.registered.gathers (cast pack v), data) ∈ Router.Slots.outputLanguage plan.source.routing
    at folds
  rw [slot] at folds
  have fits : ∀ g ∈ plan.registered.gathers, g.Fits plan.host.exit :=
    (crossing_shape admitted.logT plan.load plan.store plan.loadKind plan.storeKind).2.2.2
  have bound : plan.registered.ofOutput v = some (plan.host.joined linked.statement) := split
  exact ⟨folds, (Join.join_claim_iff (fun x => CharTwo.add_self_eq_zero x)
    (domain := ⟨admitted.logT⟩) plan.registered v data
    (joined := plan.host.joined linked.statement) bound fits ports).mp joint⟩

/-- At any typed mix transcript, bind the returned slot point and the entire
pending claim. The native and joined sums refer to that binding. The oracle datum
is unchanged even if a prefix check failed.
`crates/binary-jolt-verifier/src/bitz/bridge/slots.rs::draw_mix`,
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
theorem evaluated_output_of_sums {exit : ExitShape} (shape : plan.host.exit = exit)
    (present : plan.registered.gathers ≠ [])
    (input : Router.Slots.Input ⟨admitted.logT⟩) (z : Fin 5 → F128)
    (gs : List (RoutedGather oracles.bundle)) (gathers : plan.registered.gathers = gs)
    (data : oracles.bundle.Data) (tr : OracleTranscript (prefixProtocolSpec exit))
    (linked : LinkedStatement plan.host.Statement plan.host.phase) :
    let pack : VirtualOutput ⟨admitted.logT⟩ exit = plan.Statement :=
      CrossingRegistration.virtual_type (domain := ⟨admitted.logT⟩) shape present
    let lanes := ![z 3, z 4]
    let mix := prefixProtocol (slotsNative plan.source.routing input lanes) admitted.logT gs exit
      (prefixClaims input lanes gs)
    let run := mix.eval data tr
    let v := virtualOutput input lanes gs run.2.1
    let stmt := plan.binding.statement (cast pack v)
    let joined := plan.host.joined stmt
    run.2.2 = data ∧ v.input = input ∧ v.claims.laneCoefficients = lanes ∧
      v.claims.slotPoint = run.2.1.1 ∧
      v.pending.alphas = List.replicate plan.registered.gathers.length v.alpha ∧
      plan.registered.split v.pending v.portExit = some joined ∧
      (linked.statement = stmt →
        (linked, data) ∈ plan.routers.toMemberBatch.inputLanguage →
        Join.claimValue joined = Hosted.cubeSum (Join.joinSummand admitted.logT joined data) →
        v.port = honestPortFields admitted.logT plan.registered.gathers exit
          v.alpha v.prefixPoint data →
        (v, data) ∈ Router.Slots.Virtual.outputLanguage plan.source.routing
          plan.registered.gathers exit) := by
  intro pack lanes mix run v stmt joined
  have kept : run.2.2 = data := by
    have evaluated : mix.eval data tr = run := rfl
    have script : mix = prefixProtocol (slotsNative plan.source.routing input lanes)
        admitted.logT gs exit (prefixClaims input lanes gs) := rfl
    rw [← evaluated, script]
    exact CrossingRegistration.prefix_data (slotsNative plan.source.routing input lanes)
      admitted.logT gs exit (prefixClaims input lanes gs) data tr
  clear_value run
  have count : v.count = plan.registered.gathers.length := congrArg List.length gathers.symm
  have split := plan.bound_split shape present pack v count
  refine ⟨kept, rfl, rfl, rfl, congrArg (fun n => List.replicate n v.alpha) count, split, ?_⟩
  intro same native joint ports
  refine plan.output_of_sums shape present pack v data linked same native ?_ ?_ ports
  · rw [same]
    exact split
  · rw [same]
    exact joint

/-- Project one set of member sums out of the configured input relation.
With links that relation holds for every draw, so zero suffices for projection. -/
private theorem member_witness {S : Type} {phase : Option LinkPhase}
    (native : Router.Cycles.NativeConfiguration admitted oracles S phase)
    (stmt : S) (data : oracles.bundle.Data)
    (h : (stmt, data) ∈ Router.Cycles.configuredInputLanguage phase native none) :
    ∃ linked : LinkedStatement S phase, linked.statement = stmt ∧
      (linked, data) ∈ native.batch.toMemberBatch.inputLanguage := by
  cases phase with
  | none => exact ⟨stmt, rfl, h.1⟩
  | some phase =>
    let draws := fun _ : Fin phase.draws => (0 : F128)
    let linked : LinkedStatement S (some phase) :=
      LinkedInput.mk stmt draws (native.linkClaimsAt stmt draws data)
    exact ⟨linked, rfl, (h.2 draws).1⟩

private theorem checked_members {host : JoinHost admitted oracles}
    (source : CycleSource host placement) (stmt : host.Statement) (data : oracles.bundle.Data)
    (joins : host.registered.joins = true)
    (h : (stmt, data) ∈ Router.Cycles.configuredInputLanguage host.phase
      source.checkedBatch.toNativeConfiguration none) :
    ∃ linked : LinkedStatement host.Statement host.phase, linked.statement = stmt ∧
      (linked, data) ∈ host.native.batch.toMemberBatch.inputLanguage ∧
      Join.claimValue (host.joined linked.statement) =
        Hosted.cubeSum (Join.joinSummand admitted.logT (host.joined linked.statement) data) := by
  obtain ⟨linked, same, members⟩ :=
    member_witness source.checkedBatch.toNativeConfiguration stmt data h
  let P (a : F128) (m : CycleMember admitted oracles.bundle) :=
    ((a, FixedCycleCoordinates.initial admitted), data) ∈
      m.toSummand.language ![0, 1] admitted.logT
  change (linked, data) ∈ (keyBatch host source.links).batch.inputLanguage at members
  unfold keyBatch at members
  rw [ite_eq_left joins] at members
  have gathered : (linked, data) ∈ host.gatherBatch.inputLanguage :=
    ((forall_append P (host.gatherBatch.claim linked) (source.links.claim linked)
      (host.gatherBatch.member linked) (source.links.member linked)).mp members).1
  obtain ⟨pair, joint⟩ := (host.gatherBatch_inputLanguage_iff linked data).mp gathered
  exact ⟨linked, same, ((forall_append P (host.native.batch.claim linked)
    (host.portLinks.claim linked) (host.native.batch.member linked)
    (host.portLinks.member linked)).mp pair).1, joint⟩

/-- Specialization to the continuation in `evaluated_slot_checked`. The staged
certificate still has to protect both the checked cycle input and the port fields.
The latter remain an obligation for memory and openings. All checks, the suffix
schedule and its price function are unchanged. -/
theorem checked_slot_of_cycle_and_ports {exit : ExitShape} (shape : plan.host.exit = exit)
    (present : plan.registered.gathers ≠ [])
    (pack : VirtualOutput ⟨admitted.logT⟩ exit = plan.Statement)
    (v : VirtualOutput ⟨admitted.logT⟩ exit) (data : oracles.bundle.Data)
    (rest : CycleResult plan.host plan.source.links placement → Batches oracles.bundle)
    {tail : OracleProtocolSpec} [Choreo.HasUniformChallenges tail] (cost : Errors tail) :
    let stmt := plan.binding.statement (cast pack v)
    let batches := plan.source.staged stmt rest
    ∀ follows : batches.Follows tail,
    let next := batches.run tail follows
    plan.registered.split v.pending v.portExit = some (plan.host.joined stmt) →
    Checked next data
      ((stmt, data) ∈ Router.Cycles.configuredInputLanguage plan.host.phase
        plan.source.checkedBatch.toNativeConfiguration none ∧
        v.port = honestPortFields admitted.logT plan.registered.gathers exit
          v.alpha v.prefixPoint data)
      (fun _ _ => True) cost →
    Checked next data
      ((v, data) ∈ Router.Slots.Virtual.outputLanguage plan.source.routing
        plan.registered.gathers exit) (fun _ _ => True) cost := by
  intro stmt batches follows next split cert
  refine cert.weaken ?_ (fun _ _ h => h)
  rintro ⟨input, ports⟩
  have joins : plan.host.registered.joins = true :=
    (crossing_shape admitted.logT plan.load plan.store plan.loadKind plan.storeKind).1.mpr present
  obtain ⟨linked, same, native, joint⟩ := checked_members plan.source stmt data joins input
  refine plan.output_of_sums shape present pack v data linked same native ?_ joint ports
  rw [same]
  exact split

end BinaryJoltQed.Piop.Composition.Epoch1.Native
