import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.IntegerHost
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.RegisteredCharges

/-!
# Checked cycle charges for a reserved M table

The Advice source gives M a nonempty part of the evaluated prefix even with no
live crossing rows. M receives the trace residual. Only the terminal can reject
inside the checked cycle fragment. The M contribution is checked separately by
record preparation in the continuation.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration.IntegerHost

open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript Router.Cycles
open Integer.Bridge Ledger Ledger.Epoch1
open Reduce.Cycles (TableView)
open Router.Slots.Virtual (ConfiguredOutput)
open Choreo (VerifierCheck)
open private Native.prefix_present from BinaryJoltQed.Piop.Composition.Proofs.Reduction.NativeJoin
open private Native.bind_last Native.only_terminal Native.paid_events from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.CycleCharges
open private CycleSource.batch_rejection from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.BatchRejection
open private path_card from BinaryJoltQed.Piop.Composition.Proofs.Reduction.PricesPrefix
open private linear_rows from BinaryJoltQed.Piop.Composition.Proofs.Reduction.Prices
open private two_steps from BinaryJoltQed.Piop.Composition.Proofs.Reduction.RegisteredCharges

variable {bundle : OracleBundle}

private theorem scalar_gathers {logT : ℕ} (lo st : Option (Join.CrossingGather bundle)) :
    ∀ p ∈ (Join.crossingScalar (logT := logT) lo st).toList, p.gathers ≠ [] := by
  cases lo <;> cases st
  · exact fun _ h => (List.not_mem_nil h).elim
  all_goals
    intro p hp
    obtain rfl := List.mem_singleton.mp hp
    intro h
    cases h

/-- One coefficient per M source and two per crossing. The split needs a
recipient for the residual even if both crossing lists are empty.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::Pending::split` -/
private theorem counted_m {domain : Router.Slots.TraceDomain} {exit : VirtualOperands.ExitShape}
    {fs : Join.Families} (r : Join.Registered bundle domain.logT fs)
    (m : Join.Provider bundle domain.logT) (n : ℕ) (positive : 0 < n)
    (size : m.gathers.length = n) (first : r.integer = some m)
    (products : r.products = []) (big : r.bigint = none) (hash : r.hash = [])
    (out : ConfiguredOutput domain exit r.gathers) (count : Native.Counted r.gathers out) :
    r.splits out = true ∧
      ∃ slot, Join.prefixOf r.gathers out = some slot ∧
        slot.count = n + 2 * r.crossings.length ∧
        (r.joinedOf out).map Prod.fst = r.joinProviders ∧
        Join.claimValue (r.joinedOf out) = slot.trace := by
  have nonempty : m.gathers ≠ [] := by
    intro empty
    rw [empty, List.length_nil] at size
    exact positive.ne size
  have providers : ∀ p ∈ r.joinProviders, p.gathers ≠ [] := by
    intro p hp
    rw [Join.Registered.joinProviders, first, products, big] at hp
    change p ∈ m :: r.scalar.toList at hp
    rcases List.mem_cons.mp hp with rfl | h
    · exact nonempty
    · exact scalar_gathers r.load r.store p h
  have integer : r.providers.integer = n := by
    change Join.Registered.countOf r.integer = n
    rw [first]
    exact size
  have owner : r.providers.HasOwner := by
    left
    rw [integer]
    exact (Nat.add_pos_left (Nat.add_pos_left positive _) _).ne'
  have crossing : r.providers.crossings = r.crossings.length := by
    change Join.Registered.countOf (Join.crossingScalar (logT := domain.logT) r.load r.store) =
      (r.load.toList ++ r.store.toList).length
    cases r.load <;> cases r.store <;> rfl
  have length : r.gathers.length = n + 2 * r.crossings.length := by
    rw [Join.gathers_length, VirtualOperands.Providers.gatherCount, integer, crossing]
    simp [Join.Registered.providers, products, big, hash, Join.Registered.countOf]
  have present : r.gathers ≠ [] := by
    intro empty
    rw [empty, List.length_nil] at length
    exact (Nat.add_pos_left positive _).ne length
  obtain ⟨slot, hp⟩ :=
    Native.prefix_present (domain := domain) (exit := exit) r.gathers out present
  have split := Join.ofOutput_isSome r slot (count slot hp) providers (Or.inl owner)
  obtain ⟨joined, hj⟩ := Option.isSome_iff_exists.mp split
  have parts : r.joinedOf out = joined := by
    simp only [Join.Registered.joinedOf, hp, hj, Option.getD_some]
  refine ⟨?_, slot, hp, (count slot hp).trans length, ?_, ?_⟩
  · unfold Join.Registered.splits
    rw [hp]
    exact split
  · rw [parts]
    exact Join.split_providers r slot.pending slot.portExit hj
  · rw [parts]
    exact Join.split_claimValue r slot.pending slot.portExit hj

section Checked

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {host : JoinHost admitted oracles} {view : TableView admitted oracles.bundle}
    {placement : Placement view} {shape : ReplayShape}

private theorem crossing_length (dims : CycleDimensions host shape) :
    host.registered.crossings.length = shape.crossings.length := by
  have lo := host.registered.load_records.trans dims.load
  have st := host.registered.store_records.trans dims.store
  rw [Join.Registered.crossings, ReplayShape.crossings, ← lo, ← st]
  cases host.registered.load <;> cases host.registered.store <;> rfl

/-- The no-M guard passes by registration. The equality involving the M
contribution remains a check of `withInteger`. -/
private theorem after_last (registered : host.registered.integer.isSome = true)
    (output : host.Output) (data : oracles.bundle.Data) (tr : OracleTranscript host.afterBatchSpec) :
    ∃ xs : List VerifierCheck, ((host.afterBatch output).eval data tr).1 =
      xs ++ [⟨"router.cycles: advice coverage without M", true⟩] := by
  unfold JoinHost.afterBatch
  refine Native.bind_last (first := drawVector oracles.bundle host.families.crossingCount ()) ?_
  intro betas d t
  refine Native.bind_last (first := bigintPrepare oracles.bundle (host.prepareBigint output)
    host.registered.bigintDrawCount ()) ?_
  intro bigint d' t'
  refine Native.bind_last (first := productRounds oracles.bundle host.advicePresent
    (fun index tables => (host.honestCounts output tables).getD index 0)
    0 host.productShape ()) ?_
  intro outcome tables last
  have guardOK : host.registered.integer.isSome = true ∨
      host.otherCounts output outcome = host.advice output := Or.inl registered
  exact ⟨[], congrArg (fun b => [(⟨"router.cycles: advice coverage without M", b⟩ :
    VerifierCheck)]) (decide_eq_true guardOK)⟩

set_option maxHeartbeats 800000 in
private theorem run_last (source : CycleSource host placement)
    (registered : host.registered.integer.isSome = true)
    (stmt : host.Statement) (data : oracles.bundle.Data) (tr : OracleTranscript source.checkedSpec) :
    ∃ xs : List VerifierCheck, ((source.run stmt).eval data tr).1 =
      xs ++ [⟨"router.cycles: advice coverage without M", true⟩] := by
  unfold CycleSource.run
  refine Native.bind_last (first := host.runWith source.checkedBatch stmt) ?_
  intro checked d t
  rw [← Generic.Transcript.append_split host.afterBatchSpec (fun _ => OracleProtocolSpec.done) t]
  generalize Generic.Transcript.split host.afterBatchSpec (fun _ => OracleProtocolSpec.done) t = parts
  rcases parts with ⟨post, ⟨⟩⟩
  obtain ⟨xs, eq⟩ := after_last (host := host) registered
    ((keyBatch host source.links).toBatch.result checked) d post
  refine ⟨xs, ?_⟩
  erw [Choreo.eval_bind]
  exact (List.append_nil _).trans eq

private theorem weight_count (n : ℕ) :
    ((plainLinear .straddleWeights n).flatMap Event.nodes).length =
      if n = 0 then 0 else 1 := by
  cases n with
  | zero => rfl
  | succ n =>
    simp [← cycleRows_nodes, linear_rows .straddleWeights (Nat.succ_pos n)]

/-- One batching draw and one draw per round. Occupied crossings share a link
draw and, only on success, a weight draw. -/
private theorem paid_count (sh : ReplayShape) (ok : Bool) :
    ((if ok then checkedCycleEvents sh else cycleBatchEvents sh).flatMap Event.nodes).length =
      sh.logT + 1 + (if sh.crossings.length = 0 then 0 else if ok then 2 else 1) := by
  have linked : (sh.load.isSome || sh.store.isSome).toNat =
      if sh.crossings.length = 0 then 0 else 1 := by
    unfold ReplayShape.crossings
    cases sh.load <;> cases sh.store <;> rfl
  have full := congrArg List.length (cycle_phase_order sh)
  simp only [cyclePhaseIds, hostedIds, List.length_map, List.length_append, List.length_range,
    linked] at full
  have both := full
  rw [checkedCycleEvents, List.flatMap_append, List.length_append, weight_count] at both
  cases ok <;> by_cases h : sh.crossings.length = 0 <;>
    simp [h] at full both ⊢ <;> omega

private theorem cut_count (n k batch total : ℕ) (ok : Bool) (sh : ReplayShape)
    (position : k = if ok then n + 5 else n + 3)
    (batchSize : batch = ((cycleBatchEvents sh).flatMap Event.nodes).length)
    (fullSize : total = ((checkedCycleEvents sh).flatMap Event.nodes).length) :
    (if k = 0 then 0 else if k = n + 3 then batch else total) =
      ((if ok then checkedCycleEvents sh else cycleBatchEvents sh).flatMap Event.nodes).length := by
  cases ok <;> simp [position, batchSize, fullSize]

set_option maxHeartbeats 1000000 in
private theorem charged (source : CycleSource host placement) (dims : CycleDimensions host shape)
    (registered : host.registered.integer.isSome = true)
    (stmt : host.Statement) (data : oracles.bundle.Data) (tc : OracleTranscript source.checkedSpec)
    (pending : host.registered.splits (host.slots stmt) = true) :
    let cs := ((source.run stmt).eval data tc).1
    let k := (cs.takeWhile VerifierCheck.holds).length
    let ok := cs.all VerifierCheck.holds
    let batch := (Generic.Transcript.split (host.runSpec source.checkedBatch)
      (fun _ => FreeM.append host.afterBatchSpec fun _ => OracleProtocolSpec.done) tc).1
    let nodes := challengeNodesOn oracleRoles source.checkedSpec (Generic.Transcript.path tc)
    let stop := if k = 0 then 0 else if k = admitted.logT + 3 then
        (challengeNodesOn oracleRoles (host.runSpec source.checkedBatch) batch.path).card
      else nodes.card
    let paid := (if ok then checkedCycleEvents shape else cycleBatchEvents shape).flatMap Event.nodes
    cs = ((⟨"ProofShape: pending split", true⟩ : VerifierCheck) ::
      (List.replicate admitted.logT (⟨"sum", true⟩ : VerifierCheck) ++
        [⟨"ProofShape: bigint coverage tail", true⟩,
         ⟨"router.cycles:ports: a port link needs inc_link and Advice(r_3)", true⟩,
         ⟨"router cycles", ok⟩])) ++ [⟨"router.cycles: advice coverage without M", true⟩] ∧
    k = (if ok then admitted.logT + 5 else admitted.logT + 3) ∧
    cs[admitted.logT + 3]? = some ⟨"router cycles", ok⟩ ∧
    stop = paid.length ∧
    stop = admitted.logT + 1 + (if shape.crossings.length = 0 then 0 else if ok then 2 else 1) ∧
    (shape.cycleEvents.flatMap Event.nodes).take stop = paid ∧
    (∑ c ∈ nodes.filter (fun c => before c < stop ∧ source.checkedPhases c ≠ none),
      (((cycleRows (checkedCycleEvents shape))[before c]?).map
        fun row => row.2.price.error).getD 0) =
      (paid.map fun node => node.price.error).sum ∧
    (paid.map fun node => node.price.error).sum ≤
      (((checkedCycleEvents shape).flatMap Event.nodes).map fun node => node.price.error).sum := by
  intro cs k ok batch nodes stop paid
  obtain ⟨terminal, covered, checks, position, taken, charge, bound⟩ :=
    CycleSource.batch_rejection source dims stmt data tc
  obtain ⟨pass, verdict, site⟩ := Native.only_terminal admitted.logT cs _ terminal covered pending
    checks (run_last source registered stmt data tc)
  have prefixEq : (shape.cycleEvents.flatMap Event.nodes).take stop = paid :=
    taken.trans (Native.paid_events shape _ terminal ok pending verdict)
  have price := congrArg
    (fun xs : List Ledger.Epoch1.Node => (xs.map fun node => node.price.error).sum) prefixEq
  rw [pending, pass, ← verdict] at position checks
  have length : stop = paid.length := cut_count admitted.logT k _ _ ok shape position
    (path_card (source.batch_prices dims) batch.path)
    (path_card (source.run_prices dims) (Generic.Transcript.path tc))
  refine ⟨checks, position, ?_, length, ?_, prefixEq, charge.trans price, price.symm.trans_le bound⟩
  · exact site.trans (congrArg (fun b => some (⟨"router cycles", b⟩ : VerifierCheck)) verdict.symm)
  · rw [dims.cycles]
    exact length.trans (paid_count shape ok)

end Checked

set_option maxHeartbeats 1800000 in
/-- The registered M host consumes the actual slot result, including on rejecting
transcripts. Its terminal determines the charged prefix. In the composed script,
the slot checks and the continuation's own checks are still required.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
theorem reserved_charges {bridge : BridgeView bundle} {placed : Placement (committedTable bridge)}
    (front : IntegerLayout placed) (fit : BridgeShape placed)
    (pointer : ℕ → ℕ) (route : Straddle.Family → ℕ → ℕ)
    (point : Fin bridge.logRecords → F128)
    (coeffs : Fin (bridge.registration.endpointCount + 2) → F128)
    (samples : Selections placed.frame) (metadata : Ledger.Epoch1.FrontShape) (data : bundle.Data) :
    let draw := (coverageProtocol bridge bridge.registration.endpointValues).eval
      data ⟨point, coeffs, ⟨⟩⟩
    let cov : Coverage bridge := ⟨point, coeffs,
      gatherValue bridge.registration bridge.live point coeffs bridge.registration.endpointValues⟩
    let first := fromM front pointer cov
    let s := Placed.fixed placed bridge.bytecode route
    let reg := register first s samples
    let pieces := parts front pointer route cov samples
    let host := cycleHost (oracles := cycleOracles bridge) first s samples pieces
    let bind := binding (oracles := cycleOracles bridge) first s samples pieces
    let m : MJoin bridge := ⟨host, cov, pointer, rfl, ⟨fit.load, fit.store⟩⟩
    let integer : IntegerSource m placed :=
      ⟨pieces.contract, fit.configuration, rfl, layout first s samples⟩
    let source := integer.checked
    let sh := cycleReplay front metadata
    let spec := Router.Slots.Virtual.configuredProtocolSpec host.exit reg.gathers
    let slots := Router.Slots.Virtual.configuredProtocol ⟨bridge.logT⟩ source.routing
      host.exit reg.gathers front.front.slots
    draw = ([], cov, data) ∧
    reg.gathers = first.provider.toList.flatMap Join.Provider.gathers ++
      reg.crossings.flatMap (fun c => [c.gather, c.ram]) ∧
    reg.crossings.length = sh.crossings.length ∧
    (keyBatch host source.links).batch.count = 6 + sh.crossings.length ∧
    ∀ (ts : OracleTranscript spec) (tc : OracleTranscript source.checkedSpec),
      let q := slots.eval draw.2.2 ts
      let y := (source.run (bind.statement q.2.1)).eval q.2.2 tc
      let k := (y.1.takeWhile VerifierCheck.holds).length
      let ok := y.1.all VerifierCheck.holds
      let batch := (Generic.Transcript.split (host.runSpec source.checkedBatch)
        (fun _ => FreeM.append host.afterBatchSpec fun _ => OracleProtocolSpec.done) tc).1
      let nodes := challengeNodesOn oracleRoles source.checkedSpec (Generic.Transcript.path tc)
      let stop := if k = 0 then 0 else if k = bridge.logT + 3 then
          (challengeNodesOn oracleRoles (host.runSpec source.checkedBatch) batch.path).card
        else nodes.card
      let paid := (if ok then checkedCycleEvents sh else cycleBatchEvents sh).flatMap Event.nodes
      q.2.2 = data ∧
      reg.splits (domain := ⟨bridge.logT⟩) (exit := host.exit) q.2.1 = true ∧
      (∃ slot, Join.prefixOf (domain := ⟨bridge.logT⟩) (exit := host.exit) reg.gathers q.2.1 =
          some slot ∧ slot.count = bridge.sourceCount + 2 * reg.crossings.length ∧
        (reg.joinedOf (domain := ⟨bridge.logT⟩) (exit := host.exit) q.2.1).map Prod.fst =
          reg.joinProviders ∧
        Join.claimValue (reg.joinedOf (domain := ⟨bridge.logT⟩) (exit := host.exit) q.2.1) =
          slot.trace) ∧
      (y.1 = ((⟨"ProofShape: pending split", true⟩ : VerifierCheck) ::
        (List.replicate bridge.logT (⟨"sum", true⟩ : VerifierCheck) ++
          [⟨"ProofShape: bigint coverage tail", true⟩,
           ⟨"router.cycles:ports: a port link needs inc_link and Advice(r_3)", true⟩,
           ⟨"router cycles", ok⟩])) ++ [⟨"router.cycles: advice coverage without M", true⟩] ∧
      k = (if ok then bridge.logT + 5 else bridge.logT + 3) ∧
      y.1[bridge.logT + 3]? = some ⟨"router cycles", ok⟩ ∧
      stop = paid.length ∧
      stop = bridge.logT + 1 + (if sh.crossings.length = 0 then 0 else if ok then 2 else 1) ∧
      (sh.cycleEvents.flatMap Event.nodes).take stop = paid ∧
      (∑ c ∈ nodes.filter (fun c => before c < stop ∧ source.checkedPhases c ≠ none),
        (((cycleRows (checkedCycleEvents sh))[before c]?).map
          fun row => row.2.price.error).getD 0) =
        (paid.map fun node => node.price.error).sum ∧
      (paid.map fun node => node.price.error).sum ≤
        (((checkedCycleEvents sh).flatMap Event.nodes).map fun node => node.price.error).sum) ∧
      ∀ (certificate : PointerCertificateView bridge) (access : FrontAccess front)
        (tail : OracleProtocolSpec)
        (runs : ∀ result, (withInteger m integer certificate front access result).Follows tail)
        (tt : OracleTranscript tail),
      let later := FreeM.append source.checkedSpec fun _ => tail
      let schedule := FreeM.append spec fun _ => later
      let tr := Generic.Transcript.append spec (fun _ => later) ts
        (Generic.Transcript.append source.checkedSpec (fun _ => tail) tc tt)
      let start := withM front pointer fit certificate access s cov samples pieces
      ∃ h : start.Follows schedule,
        (((start.run schedule h).eval draw.2.2 tr).1.all VerifierCheck.holds = true ↔
          q.1.all VerifierCheck.holds = true ∧ ok = true ∧
            (((withInteger m integer certificate front access y.2.1).run tail
              (runs y.2.1)).eval y.2.2 tt).1.all VerifierCheck.holds = true) := by
  intro draw cov first s reg pieces host bind m integer source sh spec slots
  obtain ⟨evaluated, order, _, dims, _, _, _, _, _, _, checked⟩ :=
    reserved_cycle_host front pointer route point coeffs samples metadata
  refine ⟨evaluated data, order, crossing_length dims, (checked fit).1, ?_⟩
  intro ts tc q y k ok batch nodes stop paid
  obtain ⟨kept, count⟩ :=
    Native.eval_slots source.routing host.exit reg.gathers front.front.slots draw.2.2 ts
  let provider := mProvider bridge
    (gatherWeight bridge.registration bridge.live cov.membershipPoint cov.coefficients)
    cov.gatherValues pointer
  have size : provider.gathers.length = bridge.sourceCount := by
    simp only [provider, mProvider, mGathers, List.length_ofFn]
  have positive : 0 < bridge.sourceCount :=
    Nat.lt_of_le_of_lt (Nat.zero_le _) bridge.registration.adviceSource.isLt
  obtain ⟨pending, residual⟩ := counted_m (domain := ⟨bridge.logT⟩) (exit := host.exit)
    reg provider bridge.sourceCount positive size m.integer_eq rfl rfl rfl q.2.1 count
  have unchanged : draw.2.2 = data := congrArg Prod.snd (congrArg Prod.snd (evaluated data))
  refine ⟨kept.trans unchanged, pending, residual,
    charged source dims rfl (bind.statement q.2.1) q.2.2 tc pending, ?_⟩
  intro certificate access tail runs tt
  exact two_steps (s := spec) (t := source.checkedSpec) (u := tail) slots
    (fun out => source.run (bind.statement out)) (PhaseMap.hosted .routerSlots 2)
    source.checkedPhases (withInteger m integer certificate front access) runs draw.2.2 ts tc tt

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration.IntegerHost
