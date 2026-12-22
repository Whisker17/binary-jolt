import BinaryJoltQed.Piop.Composition.Proofs.Reduction.TransportedMemory

/-!
# Reserved M reads before memory

Changing the crossing routes preserves the M input projected from the checked
cycle report. The same contribution is checked before splitting the shared
draw into certificate and column coefficients. The comparison uses the
returned oracle data even when a check fails.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction Verifier Verifier.Transcript Router.Cycles Integer.Bridge Hosted
open Straddle (Family)
open Reduce.Ports (claimShapes)

variable {B : OracleBundle} {b : BridgeView B} {p : Placement (committedTable b)}

-- The report packs the outcome with its type. Compare counts only after
-- identifying the two product shapes.
private theorem same_counts {i j : List ℕ} (x : ProductOutcome i) (y : ProductOutcome j)
    (shape : i = j)
    (same : (⟨ProductOutcome i, x⟩ : Σ T : Type, T) = ⟨ProductOutcome j, y⟩) :
    x.counts = y.counts := by
  subst j
  have eq : x = y := eq_of_heq (Sigma.mk.inj same).2
  rw [eq]

private theorem no_classes (m : MJoin b) (s : IntegerSource m p) (values : List F128) :
    m.toJoinHost.registered.classCounts values = 0 := by
  have kind : m.toJoinHost.registered.bigint.map Join.Provider.kind = none :=
    m.toJoinHost.registered.bigint_kind.trans (congrArg Join.Families.bigintKind s.families)
  have absent : m.toJoinHost.registered.bigint = none := by simpa using kind
  simp [Join.Registered.classCounts, Join.Registered.bigintCycle, absent]

set_option maxHeartbeats 800000 in
private theorem input_of_report (m n : MJoin b) (s : IntegerSource m p) (t : IntegerSource n p)
    (y : CycleResult m.toJoinHost s.checked.links p)
    (z : CycleResult n.toJoinHost t.checked.links p)
    (report : continuationReport s.checked y = continuationReport t.checked z) :
    m.toJoinHost.bitPoint y.after.output = n.toJoinHost.bitPoint z.after.output ∧
    m.toJoinHost.cyclePoint y.after.output = n.toJoinHost.cyclePoint z.after.output ∧
    m.mInput y.after.output y.after.outcome = n.mInput z.after.output z.after.outcome := by
  have batch := congrArg (fun r : ContinuationReport b.admitted => r.batch) report
  have values : List.ofFn y.after.output.values = List.ofFn z.after.output.values :=
    congrArg CycleReport.values batch
  have advice : m.toJoinHost.advice y.after.output = n.toJoinHost.advice z.after.output :=
    congrArg CycleReport.advice batch
  have flags : (∑ i, m.toJoinHost.ports.flagCount y.after.output.portOpening i) =
      ∑ i, n.toJoinHost.ports.flagCount z.after.output.portOpening i :=
    congrArg CycleReport.flags batch
  have counts := same_counts y.after.outcome z.after.outcome
    (s.checked.afterBatch_shape.1.trans t.checked.afterBatch_shape.1.symm)
    (congrArg (fun r : ContinuationReport b.admitted => r.outcome) report)
  have other : m.toJoinHost.otherCounts y.after.output y.after.outcome =
      n.toJoinHost.otherCounts z.after.output z.after.outcome := by
    unfold JoinHost.otherCounts
    rw [flags, no_classes m s, no_classes n t, counts]
  refine ⟨congrArg CycleReport.bitPoint batch, congrArg CycleReport.cyclePoint batch, ?_⟩
  unfold MJoin.mInput
  rw [values, advice, other]

-- The member shape depends only on the reservation and certificate. In
-- particular, both tensor projections accept the same hosted output.
private theorem prepared_claims (m n : MJoin b) (x : m.toJoinHost.AfterBatch)
    (y : n.toJoinHost.AfterBatch) (certificate : PointerCertificateView b)
    (u v : RecordPreparation b certificate (Integer.Bridge.readPlan b).length)
    (weights : m.weights = n.weights)
    (bit : m.toJoinHost.bitPoint x.output = n.toJoinHost.bitPoint y.output)
    (point : m.toJoinHost.cyclePoint x.output = n.toJoinHost.cyclePoint y.output)
    (input : m.mInput x.output x.outcome = n.mInput y.output y.outcome) (same : u = v) :
    integerRecord m x u = integerRecord n y v ∧
    claimShapes [integerRecord m x u] = [recordShape b certificate] ∧
    integerColumn m x u = integerColumn n y v ∧
    (integerColumn m x u = none ↔ (Integer.Bridge.readPlan b).length = 0) ∧
    ∀ (shapes : List MemberShape)
        (out : HostOutput (addressShape b.admitted) (recordShape b certificate :: shapes)),
      integerTensors m x u (shapes := shapes) out =
        integerTensors n y v (shapes := shapes) out := by
  subst v
  refine ⟨?_, rfl, ?_, ?_, ?_⟩
  · unfold integerRecord
    rw [weights, bit, point, input]
  · unfold integerColumn
    rw [bit, input]
  · unfold integerColumn bridgeColumnClaim
    split
    · exact iff_of_true rfl ‹_›
    · exact iff_of_false (Option.some_ne_none _) ‹_›
  · intro shapes out
    exact congrArg (fun cycle : Fin b.logT → F128 =>
      List.ofFn (pointerClaims b certificate cycle (mirrorCoefficients u.pointerDraws)
        (tailPoint b.logRecords out.1) (out.2.2.2.1 ⟨0, Nat.zero_lt_succ _⟩))) point

set_option maxRecDepth 32768 in
set_option maxHeartbeats 2000000 in
/-- Keep M's pointer, coverage and certificate fixed and transport only the
crossing routes. The actual slot and cycle outputs feed record preparation.
Its ordered checks include the Advice decision on the sent contribution,
even on a rejecting transcript. The singleton record survives zero rounds.
The optional column and the pointer tensors use the two parts of the same
draw. Memory receives the prepared values with a common continuation.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`,
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::read_coverage`,
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare`,
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::column_claim`,
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
theorem transported_prepared_reads (front : IntegerLayout p) (fit : BridgeShape p)
    (pointer : ℕ → ℕ) (cov : Coverage b) (xs : Selections p.frame)
    (ρ σ : Family → ℕ → ℕ)
    (parts : CycleParts (cycleOracles b) p.frame
      (register (fromM front pointer cov) (Placed.fixed p b.bytecode ρ) xs).gathers) :
    let e := fromM front pointer cov
    let l := Placed.fixed p b.bytecode ρ
    let r := Placed.fixed p b.bytecode σ
    let moved := transportParts (oracles := cycleOracles b) p b.bytecode e xs ρ σ parts
    let left := cycleHost (oracles := cycleOracles b) e l xs parts
    let right := cycleHost (oracles := cycleOracles b) e r xs moved
    let m : MJoin b := ⟨left, cov, pointer, rfl, ⟨fit.load, fit.store⟩⟩
    let n : MJoin b := ⟨right, cov, pointer, rfl, ⟨fit.load, fit.store⟩⟩
    let i : IntegerSource m p := ⟨parts.contract, fit.configuration, rfl, layout e l xs⟩
    let j : IntegerSource n p := ⟨moved.contract, fit.configuration, rfl, layout e r xs⟩
    let s := i.checked
    let t := j.checked
    let spec := fun h : JoinHost b.admitted (cycleOracles b) =>
      Router.Slots.Virtual.configuredProtocolSpec h.exit h.registered.gathers
    let reads := Integer.Bridge.readPlan b
    let mc := MemoryClaims (geometry := portGeometry p.frame) b.bytecode (committedTable b)
    m.weights = n.weights ∧
    ∃ es : spec left = spec right, ∀ (d : B.Data) (ts : OracleTranscript (spec left)),
      let q := (Router.Slots.Virtual.configuredProtocol ⟨b.logT⟩ s.routing left.exit
        left.registered.gathers front.front.slots).eval d ts
      let q' := (Router.Slots.Virtual.configuredProtocol ⟨b.logT⟩ t.routing right.exit
        right.registered.gathers front.front.slots).eval d
          (cast (congrArg (fun w => OracleTranscript w) es) ts)
      ∃ ec : s.checkedSpec = t.checkedSpec, ∀ tc : OracleTranscript s.checkedSpec,
        let u := (s.run q.2.1).eval q.2.2 tc
        let w := (t.run q'.2.1).eval q'.2.2 (cast (congrArg (fun v => OracleTranscript v) ec) tc)
        let y := u.2.1
        let z := w.2.1
        let input := m.mInput y.after.output y.after.outcome
        let input' := n.mInput z.after.output z.after.outcome
        q.1 = q'.1 ∧ q.2.2 = q'.2.2 ∧ u.1 = w.1 ∧ u.2.2 = w.2.2 ∧
        continuationReport s y = continuationReport t z ∧
        left.bitPoint y.after.output = right.bitPoint z.after.output ∧
        left.cyclePoint y.after.output = right.cyclePoint z.after.output ∧
        input = input' ∧
        ∀ certificate : PointerCertificateView b,
          let prepare := Ledger.prepareSharedRecords b certificate
            (left.cyclePoint y.after.output) reads.length input
          let prepare' := Ledger.prepareSharedRecords b certificate
            (right.cyclePoint z.after.output) reads.length input'
          prepare = prepare' ∧
          ∀ (contribution : F128)
              (draws : Fin (pointerDrawCount b certificate + reads.length) → F128),
            let tr : OracleTranscript (Ledger.sharedRecordProtocolSpec b certificate reads.length) :=
              ⟨contribution, draws, ⟨⟩⟩
            let a := prepare.eval u.2.2 tr
            let a' := prepare'.eval w.2.2 tr
            let prepared := a.2.1.2
            let prepared' := a'.2.1.2
            a = a' ∧
            (q.1 ++ u.1) ++ a.1 = (q'.1 ++ w.1) ++ a'.1 ∧
            a.1 = [⟨"advice coverage", decide (contribution + input.otherCounts = input.advice)⟩] ∧
            a.2.2 = u.2.2 ∧ a'.2.2 = w.2.2 ∧ a.2.1.1 = input ∧
            prepared = prepared' ∧ prepared.contribution = contribution ∧
            prepared.pointerDraws = (fun k => draws (Fin.castAdd reads.length k)) ∧
            prepared.readCoefficients =
              (fun k => draws (Fin.natAdd (pointerDrawCount b certificate) k)) ∧
            (integerRecord m y.after prepared = integerRecord n z.after prepared' ∧
              claimShapes [integerRecord m y.after prepared] = [recordShape b certificate] ∧
              integerColumn m y.after prepared = integerColumn n z.after prepared' ∧
              (integerColumn m y.after prepared = none ↔ reads.length = 0) ∧
              ∀ (shapes : List MemberShape)
                  (out : HostOutput (addressShape b.admitted) (recordShape b certificate :: shapes)),
                integerTensors m y.after prepared (shapes := shapes) out =
                  integerTensors n z.after prepared' (shapes := shapes) out) ∧
            ∀ K : RecordPreparation b certificate reads.length → (Z : MemorySources B) →
                mc Z → Reduce.Ports.Epoch1.Input (.ofPlaced p.frame) → Batches B,
              s.withMemory y (K prepared ((Crossings.fromRouter y.after).sources s.records)) =
                t.withMemory z (K prepared' ((Crossings.fromRouter z.after).sources t.records)) := by
  intro e l r moved left right m n i j s t spec reads mc
  obtain ⟨es, slots⟩ := transported_memory (o := cycleOracles b) p b.bytecode e xs ρ σ parts
    fit.configuration
  have weights : m.weights = n.weights := rfl
  refine ⟨weights, es, ?_⟩
  intro d ts q q'
  obtain ⟨ec, cycles⟩ := slots front.front.slots d ts
  refine ⟨ec, ?_⟩
  intro tc u w y z input input'
  obtain ⟨checks, data, checked, returned, report, _, _, _, _, memory⟩ := cycles tc
  obtain ⟨bit, point, same⟩ := input_of_report m n i j y z report
  refine ⟨checks, data, checked, returned, report, bit, point, same, ?_⟩
  intro certificate prepare prepare'
  have scripts : prepare = prepare' :=
    congrArg₂ (fun (r₃ : Fin b.logT → F128) (x : RecordPreparationInput b.sourceCount reads.length) =>
      Ledger.prepareSharedRecords b certificate r₃ reads.length x) point same
  refine ⟨scripts, ?_⟩
  intro contribution draws tr a a' prepared prepared'
  have evaluated : a = a' := by
    have data_eq : u.2.2 = w.2.2 := returned
    unfold a a'
    rw [scripts, data_eq]
  have values : prepared = prepared' :=
    congrArg Prod.snd (congrArg Prod.fst (congrArg Prod.snd evaluated))
  refine ⟨evaluated, ?_, rfl, rfl, rfl, rfl, values, rfl, rfl, rfl,
    prepared_claims m n y.after z.after certificate prepared prepared' weights bit point same values,
    ?_⟩
  · exact congrArg₂ List.append (congrArg₂ List.append checks checked) (congrArg Prod.fst evaluated)
  · intro K
    rw [values]
    exact memory (K prepared')

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
