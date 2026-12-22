import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.BatchRejection
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.NativeSlots

/-!
# Cycle charges after the native slot evaluation

The slot evaluator counts gathers even on a rejecting transcript. This count
suffices for the pending split. With no M reservation, the crossing-only host
also has zero on both sides of the final advice check. Thus the terminal is
the only possible failure within the cycle fragment.

The projection below fixes only the cycle schedule. The charges are assigned
to challenges on the supplied paths. Earlier slot failures take precedence in
a composed verifier, and no local soundness bound is inferred from the prices.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript Router.Cycles
open Integer.Bridge Ledger Ledger.Epoch1
open Reduce.Cycles (TableView)
open Choreo (VerifierCheck)
open private CycleSource.batch_rejection skip_rounds from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.BatchRejection

namespace Native

open private crossing_shape nonempty_of_prefix from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.NativeJoin

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {view : TableView admitted oracles.bundle} {placement : Placement view}
    (p : Native oracles placement)

/-- Public dimensions used by the cycle ledger. A configured but unreserved M
table is empty. A reserved crossing contributes even with no live rows. -/
def cycleProjection : ReplayShape :=
  let links := crossingLinks (portGeometry placement.frame)
  { baseShape admitted.logT admitted.logKRam admitted.logKBytecode admitted.widths with
    zicclsm := p.program.configuration.zicclsm
    m := if p.program.configuration.m then .empty else .absent
    load := links.load
    store := links.store }

/-- The native batch consists of the five routers. Joined and key members
are accounted for by the placement and the crossing registration. -/
theorem cycle_dimensions : CycleDimensions p.host p.cycleProjection := by
  refine ⟨rfl, rfl, congrArg Join.Families.load p.families,
    congrArg Join.Families.store p.families, ?_, rfl, rfl⟩
  rw [p.families, p.absent]
  change false = p.cycleProjection.reserved.isSome
  unfold cycleProjection
  cases p.program.configuration.m <;> rfl

private theorem counted_split (out : p.Statement)
    (count : Counted (domain := ⟨admitted.logT⟩) (exit := p.host.exit)
      p.registered.gathers out) :
    p.registered.splits (domain := ⟨admitted.logT⟩) (exit := p.host.exit) out = true := by
  unfold Join.Registered.splits
  cases hp : Join.prefixOf (domain := ⟨admitted.logT⟩) (exit := p.host.exit)
      p.registered.gathers out with
  | none => rfl
  | some slot =>
    obtain ⟨_, owner, providers, _⟩ :=
      crossing_shape admitted.logT p.load p.store p.loadKind p.storeKind
    have present := nonempty_of_prefix p.registered.gathers out slot hp
    exact Join.ofOutput_isSome p.registered slot (count slot hp) providers (Or.inl (owner present))

private theorem zero_flags {n : ℕ} (hn : n = 0) (value : Fin n → F128) :
    ∑ i, value i = 0 := by
  subst n
  simp

private theorem coverage (output : p.host.Output) (outcome : ProductOutcome p.host.productShape) :
    p.host.otherCounts output outcome = p.host.advice output := by
  have flags : portFlagsOf p.host.families.phase = 0 := by
    rw [p.families, Join.Families.phase, Join.CrossingLinks.phase]
    split <;> rfl
  change (∑ flag, p.host.ports.flagCount output.portOpening flag) + (0 : F128) +
    ([] : List F128).sum = 0
  simp only [zero_flags flags, List.sum_nil, add_zero]

/- The last check of a continuation stays last even if an earlier check fails. -/
private theorem bind_last {O : OracleBundle} {X Y : Type} {s t : OracleProtocolSpec}
    {first : Choreo .oracle (.base O) O Unit Unit X s}
    {next : X → Choreo .oracle (.base O) O Unit Unit Y t}
    {data : O.Data} {tr : OracleTranscript (FreeM.append s fun _ => t)}
    (last : ∀ x d u, ∃ xs : List VerifierCheck, ((next x).eval d u).1 =
      xs ++ [⟨"router.cycles: advice coverage without M", true⟩]) :
    ∃ xs : List VerifierCheck, ((first.bind next).eval data tr).1 =
      xs ++ [⟨"router.cycles: advice coverage without M", true⟩] := by
  let parts := Generic.Transcript.split s (fun _ => t) tr
  let result := first.eval data parts.1
  obtain ⟨xs, h⟩ := last result.2.1 result.2.2 parts.2
  refine ⟨result.1 ++ xs, ?_⟩
  rw [← Generic.Transcript.append_split s (fun _ => t) tr, Choreo.eval_bind, List.append_assoc]
  exact congrArg (fun ys => result.1 ++ ys) h

private theorem after_last (output : p.host.Output) (data : oracles.bundle.Data)
    (tr : OracleTranscript p.host.afterBatchSpec) :
    ∃ xs : List VerifierCheck, ((p.host.afterBatch output).eval data tr).1 =
      xs ++ [⟨"router.cycles: advice coverage without M", true⟩] := by
  unfold JoinHost.afterBatch
  refine bind_last (first := drawVector oracles.bundle p.host.families.crossingCount ()) ?_
  intro betas d t
  refine bind_last (first := bigintPrepare oracles.bundle (p.host.prepareBigint output)
    p.host.registered.bigintDrawCount ()) ?_
  intro bigint d' t'
  refine bind_last (first := productRounds oracles.bundle p.host.advicePresent
    (fun index tables => (p.host.honestCounts output tables).getD index 0)
    0 p.host.productShape ()) ?_
  intro outcome tables last
  have h : p.host.registered.integer.isSome = true ∨
      p.host.otherCounts output outcome = p.host.advice output :=
    Or.inr (p.coverage output outcome)
  exact ⟨[], congrArg (fun b => [(⟨"router.cycles: advice coverage without M", b⟩ :
    VerifierCheck)]) (decide_eq_true h)⟩

set_option maxHeartbeats 800000 in
private theorem run_last (stmt : p.host.Statement) (data : oracles.bundle.Data)
    (tr : OracleTranscript p.source.checkedSpec) :
    ∃ xs : List VerifierCheck, ((p.source.run stmt).eval data tr).1 =
      xs ++ [⟨"router.cycles: advice coverage without M", true⟩] := by
  unfold CycleSource.run
  refine bind_last (first := p.host.runWith p.source.checkedBatch stmt) ?_
  intro checked d t
  rw [← Generic.Transcript.append_split p.host.afterBatchSpec (fun _ => OracleProtocolSpec.done) t]
  generalize Generic.Transcript.split p.host.afterBatchSpec (fun _ => OracleProtocolSpec.done) t = parts
  rcases parts with ⟨post, ⟨⟩⟩
  obtain ⟨xs, eq⟩ := p.after_last ((keyBatch p.host p.source.links).toBatch.result checked) d post
  refine ⟨xs, ?_⟩
  erw [Choreo.eval_bind]
  exact (List.append_nil _).trans eq

private theorem only_terminal (n : ℕ) (checks : List VerifierCheck)
    (pending terminal covered : Bool) (splitOK : pending = true)
    (layout : checks = ((⟨"ProofShape: pending split", pending⟩ : VerifierCheck) ::
      (List.replicate n (⟨"sum", true⟩ : VerifierCheck) ++
        [⟨"ProofShape: bigint coverage tail", true⟩,
         ⟨"router.cycles:ports: a port link needs inc_link and Advice(r_3)", true⟩,
         ⟨"router cycles", terminal⟩])) ++ [⟨"router.cycles: advice coverage without M", covered⟩])
    (last : ∃ xs : List VerifierCheck, checks =
      xs ++ [⟨"router.cycles: advice coverage without M", true⟩]) :
    covered = true ∧ checks.all VerifierCheck.holds = terminal ∧
      checks[n + 3]? = some ⟨"router cycles", terminal⟩ := by
  obtain ⟨xs, lastEq⟩ := last
  have same := congrArg List.reverse (layout.symm.trans lastEq)
  simp only [List.reverse_append, List.reverse_singleton, List.singleton_append] at same
  have pass : covered = true := congrArg VerifierCheck.holds (List.cons.inj same).1
  refine ⟨pass, ?_, ?_⟩
  · rw [layout, splitOK, pass, List.cons_append, List.append_assoc]
    let tail : List VerifierCheck :=
      [⟨"ProofShape: bigint coverage tail", true⟩,
       ⟨"router.cycles:ports: a port link needs inc_link and Advice(r_3)", true⟩,
       ⟨"router cycles", terminal⟩, ⟨"router.cycles: advice coverage without M", true⟩]
    exact (skip_rounds n tail).2.trans (by cases terminal <;> rfl)
  · have after : (List.replicate n (⟨"sum", true⟩ : VerifierCheck)).length ≤ n + 2 := by
      rw [List.length_replicate]
      exact Nat.le_add_right _ _
    rw [layout, List.cons_append, List.append_assoc, show n + 3 = (n + 2) + 1 from rfl,
      List.getElem?_cons_succ, List.getElem?_append_right after]
    conv_lhs => rw [List.length_replicate, Nat.add_sub_cancel_left]
    rfl

private theorem paid_events (sh : ReplayShape) (pending terminal ok : Bool)
    (splitOK : pending = true) (verdict : ok = terminal) :
    (if pending then
      (if terminal then (checkedCycleEvents sh).flatMap Event.nodes
       else (cycleBatchEvents sh).flatMap Event.nodes)
     else []) =
      (if ok then checkedCycleEvents sh else cycleBatchEvents sh).flatMap Event.nodes := by
  rw [splitOK, verdict]
  cases terminal <;> rfl

set_option maxHeartbeats 1200000 in
/-- On arbitrary typed slot and cycle transcripts the pending split succeeds.
The checked cycle fragment fails only at the terminal, after the optional link,
batching and all rounds. A passing terminal also pays for the crossing weights
when present. The labelled sum counts cycle challenges only. -/
theorem cycle_charges (i : Router.Slots.Input ⟨admitted.logT⟩) (d : oracles.bundle.Data)
    (ts : OracleTranscript (Router.Slots.Virtual.configuredProtocolSpec
      p.host.exit p.registered.gathers))
    (tc : OracleTranscript p.source.checkedSpec) :
    let sh := p.cycleProjection
    let q := (Router.Slots.Virtual.configuredProtocol ⟨admitted.logT⟩ p.source.routing p.host.exit
      p.registered.gathers i).evalClaim d ts
    let cs := ((p.source.run (p.binding.statement q.1)).eval q.2 tc).1
    let k := (cs.takeWhile VerifierCheck.holds).length
    let ok := cs.all VerifierCheck.holds
    let batch := (Generic.Transcript.split (p.host.runSpec p.source.checkedBatch)
      (fun _ => FreeM.append p.host.afterBatchSpec fun _ => OracleProtocolSpec.done) tc).1
    let nodes := challengeNodesOn oracleRoles p.source.checkedSpec (Generic.Transcript.path tc)
    let stop := if k = 0 then 0 else if k = admitted.logT + 3 then
        (challengeNodesOn oracleRoles (p.host.runSpec p.source.checkedBatch) batch.path).card
      else nodes.card
    let paid := (if ok then checkedCycleEvents sh else cycleBatchEvents sh).flatMap Event.nodes
    q.2 = d ∧ p.registered.splits q.1 = true ∧
      k = (if ok then admitted.logT + 5 else admitted.logT + 3) ∧
      cs[admitted.logT + 3]? = some ⟨"router cycles", ok⟩ ∧
      (sh.cycleEvents.flatMap Event.nodes).take stop = paid ∧
      (∑ c ∈ nodes.filter (fun c => before c < stop ∧ p.source.checkedPhases c ≠ none),
        (((cycleRows (checkedCycleEvents sh))[before c]?).map
          fun row => row.2.price.error).getD 0) =
        (paid.map fun node => node.price.error).sum ∧
      (paid.map fun node => node.price.error).sum ≤
        (((checkedCycleEvents sh).flatMap Event.nodes).map fun node => node.price.error).sum := by
  intro sh q cs k ok batch nodes stop paid
  obtain ⟨kept, count⟩ := eval_slots p.source.routing p.host.exit p.registered.gathers i d ts
  have splitOK := p.counted_split q.1 count
  let stmt := p.binding.statement q.1
  have pending : p.host.registered.splits (p.host.slots stmt) = true := splitOK
  obtain ⟨terminal, covered, layout, position, taken, charge, bound⟩ :=
    CycleSource.batch_rejection p.source p.cycle_dimensions stmt q.2 tc
  obtain ⟨pass, verdict, site⟩ := only_terminal admitted.logT cs _ terminal covered pending
    layout (p.run_last stmt q.2 tc)
  have prefixEq : (sh.cycleEvents.flatMap Event.nodes).take stop = paid :=
    taken.trans (paid_events sh _ terminal ok pending verdict)
  have price := congrArg
    (fun xs : List Ledger.Epoch1.Node => (xs.map fun node => node.price.error).sum) prefixEq
  refine ⟨kept, splitOK, ?_, ?_, prefixEq, charge.trans price, price.symm.trans_le bound⟩
  · rw [pending, pass, ← verdict] at position
    exact position
  · exact site.trans (congrArg (fun b => some (⟨"router cycles", b⟩ : VerifierCheck)) verdict.symm)

end Native

end BinaryJoltQed.Piop.Composition.Epoch1
