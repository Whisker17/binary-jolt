import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PortTransport
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PreparedReads

/-!
# Reserved M pointers at the joint bytecode host

The M record prepared before memory is member zero of the joint batch.
Its suffix of the host point and its full vector of reads determine the
pointer tensors passed to the final reduction, ahead of the advice tensors.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction PFunctor Verifier Verifier.Transcript Router.Cycles Integer.Bridge Hosted
open Choreo (VerifierCheck)
open Straddle (Family)
open Reduce.Cycles (TableView TensorClaim)
open Reduce.Ports (HostedClaim claimShapes)
open Reduce.Ports.Epoch1 (crossingShapes portProtocolSpec)
open private jointWire from BinaryJoltQed.Piop.Composition.Proofs.Reduction.PortTransport

-- Only the memory claim is indexed by the sources. Transport it after the
-- two evaluations, keeping the check lists and returned datum in order.
private theorem memory_outputs {Z T R W D : Type} {C : Z → Type}
    (run : (x : Z) → T → R → W → D → List VerifierCheck × List VerifierCheck × C x × D)
    {x x' : Z} {t t' : T} {r r' : R} {w w' : W} {d d' : D}
    (hz : x = x') (ht : t = t') (hr : r = r') (hw : w = w') (hd : d = d') :
    let l := run x t r w d
    let k := run x' t' r' w' d'
    l.1 = k.1 ∧ l.2.1 = k.2.1 ∧ cast (congrArg C hz) l.2.2.1 = k.2.2.1 ∧
      l.2.2.2 = k.2.2.2 := by
  subst x' t' r' w' d'
  exact ⟨rfl, rfl, rfl, rfl⟩

-- The port comparison uses a common list of preceding claims. Restore the
-- right route's own list, which also indexes the transcript and hosted output.
private theorem restore_prefix {a : Admitted} {o : ConfiguredOracles a}
    {v : TableView a o.bundle} {placed : Placement v} {h : JoinHost a o}
    (s : CycleSource h placed) (y : CycleResult h s.links placed)
    {c c' : MemoryClaims (geometry := portGeometry placed.frame) s.native v
      ((Crossings.fromRouter y.after).sources s.records)}
    {l r : List (HostedClaim o.bundle)} {d d' : o.bundle.Data}
    (hc : c = c') (hr : l = r) (hd : d = d')
    (u : OracleTranscript (jointWire placed s.native l))
    (w : OracleTranscript (jointWire placed s.native r)) (same : HEq u w) :
    let x := (s.bytecodeProtocol y c l ()).eval d u
    let z := (s.bytecodeProtocol y c' r ()).eval d' w
    x.1 = z.1 ∧ x.2.2 = z.2.2 ∧ x.2.1.address = z.2.1.address ∧
      x.2.1.ports = z.2.1.ports ∧ HEq x.2.1.hosted z.2.1.hosted := by
  subst c' r d'
  have eq : u = w := eq_of_heq same
  subst w
  exact ⟨rfl, rfl, rfl, rfl, HEq.rfl⟩

variable {B : OracleBundle} {b : BridgeView B} {p : Placement (committedTable b)}

private theorem member_zero (m n : MJoin b) (y : m.toJoinHost.AfterBatch)
    (z : n.toJoinHost.AfterBatch) (certificate : PointerCertificateView b)
    (u v : RecordPreparation b certificate (Integer.Bridge.readPlan b).length)
    (shapes : List MemberShape)
    (x w : HostOutput (addressShape b.admitted) (recordShape b certificate :: shapes))
    (same : x = w) (column : integerColumn m y u = integerColumn n z v)
    (tensors : integerTensors m y u (shapes := shapes) x =
      integerTensors n z v (shapes := shapes) x)
    (advice : List (TensorClaim (committedTable b))) :
    let left := integerTensors m y u (shapes := shapes) x
    let right := integerTensors n z v (shapes := shapes) w
    tailPoint b.logRecords x.1 = tailPoint b.logRecords w.1 ∧
    x.2.2.2.1 ⟨Nat.zero, Nat.zero_lt_succ _⟩ = w.2.2.2.1 ⟨Nat.zero, Nat.zero_lt_succ _⟩ ∧
    left = List.ofFn (pointerClaims b certificate (m.toJoinHost.cyclePoint y.output)
      (mirrorCoefficients u.pointerDraws) (tailPoint b.logRecords x.1)
      (x.2.2.2.1 ⟨Nat.zero, Nat.zero_lt_succ _⟩)) ∧
    left = right ∧
    (⟨integerColumn m y u, left ++ advice⟩ : IntegerClaims (committedTable b)) =
      ⟨integerColumn n z v, right ++ advice⟩ := by
  subst w
  have extra := congrArg₂ (fun c (ts : List (TensorClaim (committedTable b))) =>
    (⟨c, ts ++ advice⟩ : IntegerClaims (committedTable b))) column tensors
  exact ⟨rfl, rfl, rfl, tensors, extra⟩

-- Keep replay abstract while comparing its source-indexed results. In the
-- application it runs the read and value protocols on the two given wires.
private theorem after_preparation (m n : MJoin b) (i : IntegerSource m p) (j : IntegerSource n p)
    (y : CycleResult m.toJoinHost i.checked.links p)
    (z : CycleResult n.toJoinHost j.checked.links p)
    (certificate : PointerCertificateView b)
    (prepared prepared' : RecordPreparation b certificate (Integer.Bridge.readPlan b).length)
    {prior prior' : List VerifierCheck} {d d' : B.Data}
    (ordered : prior = prior') (common : d = d')
    (reads : y.reads b.bytecode = z.reads b.bytecode) (fields : y.fields = z.fields)
    (hz : (Crossings.fromRouter y.after).sources i.checked.records =
      (Crossings.fromRouter z.after).sources j.checked.records)
    (records : [integerRecord m y.after prepared] = [integerRecord n z.after prepared'])
    (column : integerColumn m y.after prepared = integerColumn n z.after prepared')
    (advice : List (TensorClaim (committedTable b))) :
    let s := i.checked
    let t := j.checked
    let A := (Crossings.fromRouter y.after).sources s.records
    let A' := (Crossings.fromRouter z.after).sources t.records
    let before := [integerRecord m y.after prepared]
    let before' := [integerRecord n z.after prepared']
    let geometry := portGeometry p.frame
    let mc := MemoryClaims (geometry := geometry) b.bytecode (committedTable b)
    let shapes := crossingShapes (.ofPlaced p.frame)
    ∀ (replay : (Z : MemorySources B) → (B.Data → BitTable b.admitted) →
        Memory.Read.ReadSources (readConfig b.bytecode) →
        (Fin (memoryExitShape geometry).fieldCount → F128) → B.Data →
        List VerifierCheck × List VerifierCheck × mc Z × B.Data)
      (trJoint : OracleTranscript (OracleProtocolSpec.challenge s.AddressCoefficients
        (FreeM.append (portProtocolSpec (.ofPlaced p.frame) (addressShape b.admitted)
          [recordShape b certificate]) fun _ => OracleProtocolSpec.done))),
      (∀ out : HostOutput (addressShape b.admitted) (recordShape b certificate :: shapes),
        integerTensors m y.after prepared (shapes := shapes) out =
          integerTensors n z.after prepared' (shapes := shapes) out) →
      (∀ (c : mc A) (data : B.Data),
        let c' := cast (congrArg mc hz) c
        let a₁ := (s.bytecodeProtocol y c before ()).eval data trJoint
        let a₂ := (t.bytecodeProtocol z c' before ()).eval data trJoint
        a₁.1 = a₂.1 ∧ a₁.1.all VerifierCheck.holds = a₂.1.all VerifierCheck.holds ∧
        a₁.2.2 = a₂.2.2 ∧ a₁.2.1.address = a₂.2.1.address ∧
        a₁.2.1.ports = a₂.2.1.ports ∧ a₁.2.1.hosted = a₂.2.1.hosted) →
      let mem := replay A s.trace (y.reads b.bytecode) y.fields d
      let mem' := replay A' t.trace (z.reads b.bytecode) z.fields d'
      let x := (s.bytecodeProtocol y mem.2.2.1 before ()).eval mem.2.2.2 trJoint
      let x' := (t.bytecodeProtocol z mem'.2.2.1 before' ()).eval mem'.2.2.2 trJoint
      let checks := ((prior ++ mem.1) ++ mem.2.1) ++ x.1
      let checks' := ((prior' ++ mem'.1) ++ mem'.2.1) ++ x'.1
      let out : HostOutput (addressShape b.admitted) (recordShape b certificate :: shapes) :=
        x.2.1.hosted
      let out' : HostOutput (addressShape b.admitted) (recordShape b certificate :: shapes) :=
        x'.2.1.hosted
      let ptr := integerTensors m y.after prepared (shapes := shapes) out
      let ptr' := integerTensors n z.after prepared' (shapes := shapes) out'
      mem.1 = mem'.1 ∧ mem.2.1 = mem'.2.1 ∧
      cast (congrArg mc hz) mem.2.2.1 = mem'.2.2.1 ∧ mem.2.2.2 = mem'.2.2.2 ∧
      x.1 = x'.1 ∧ checks = checks' ∧
      checks.all VerifierCheck.holds = checks'.all VerifierCheck.holds ∧
      x.2.2 = x'.2.2 ∧ x.2.1.address = x'.2.1.address ∧ x.2.1.ports = x'.2.1.ports ∧
      out = out' ∧
      tailPoint b.logRecords out.1 = tailPoint b.logRecords out'.1 ∧
      out.2.2.2.1 ⟨Nat.zero, Nat.zero_lt_succ _⟩ =
        out'.2.2.2.1 ⟨Nat.zero, Nat.zero_lt_succ _⟩ ∧
      ptr = List.ofFn (pointerClaims b certificate (m.toJoinHost.cyclePoint y.after.output)
        (mirrorCoefficients prepared.pointerDraws) (tailPoint b.logRecords out.1)
        (out.2.2.2.1 ⟨Nat.zero, Nat.zero_lt_succ _⟩)) ∧
      ptr = ptr' ∧
      (⟨integerColumn m y.after prepared, ptr ++ advice⟩ : IntegerClaims (committedTable b)) =
        ⟨integerColumn n z.after prepared', ptr' ++ advice⟩ := by
  intro s t A A' before before' geometry mc shapes replay trJoint tensors compareJoint
    mem mem' x x' checks checks' out out' ptr ptr'
  have trace : s.trace = t.trace := rfl
  have pair := memory_outputs (C := mc) replay hz trace reads fields common
  have aligned : cast (congrArg mc hz) mem.2.2.1 = mem'.2.2.1 := pair.2.2.1
  have datum : mem.2.2.2 = mem'.2.2.2 := pair.2.2.2
  have joint := compareJoint mem.2.2.1 mem.2.2.2
  -- Fix the common wire before either dependent prefix can determine its type.
  have wire : HEq trJoint trJoint := HEq.rfl
  have restored := restore_prefix t z aligned records datum trJoint trJoint wire
  have jointChecks : x.1 = x'.1 := joint.1.trans restored.1
  have allChecks : checks = checks' :=
    congrArg₂ List.append (congrArg₂ List.append
      (congrArg₂ List.append ordered pair.1) pair.2.1) jointChecks
  have shared : out = out' :=
    eq_of_heq ((heq_of_eq joint.2.2.2.2.2).trans restored.2.2.2.2)
  exact ⟨pair.1, pair.2.1, aligned, datum, jointChecks, allChecks,
    congrArg (fun cs : List VerifierCheck => cs.all VerifierCheck.holds) allChecks,
    joint.2.2.1.trans restored.2.1, joint.2.2.2.1.trans restored.2.2.1,
    joint.2.2.2.2.1.trans restored.2.2.2.1, shared,
    member_zero m n y.after z.after certificate prepared prepared' shapes out out' shared column
      (tensors out) advice⟩

set_option maxRecDepth 32768 in
set_option maxHeartbeats 3200000 in
/-- Transport crossing routes with a fixed M pointer and coverage. Each route
uses its own evaluated preparation, memory claims and joint output. The checks
are compared even on rejection. An empty read plan removes only the column,
and a zero-round M reservation still precedes every occupied crossing.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`,
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify`,
`crates/binary-jolt-verifier/src/bitz/bridge/certificate.rs::PointerCertificate::claims` -/
theorem transported_hosted_pointers (front : IntegerLayout p) (fit : BridgeShape p)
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
        let A := (Crossings.fromRouter y.after).sources s.records
        let A' := (Crossings.fromRouter z.after).sources t.records
        q.1 = q'.1 ∧ q.2.2 = q'.2.2 ∧ u.1 = w.1 ∧ u.2.2 = w.2.2 ∧
        continuationReport s y = continuationReport t z ∧
        left.bitPoint y.after.output = right.bitPoint z.after.output ∧
        left.cyclePoint y.after.output = right.cyclePoint z.after.output ∧
        input = input' ∧
        ∃ hz : A = A', ∀ certificate : PointerCertificateView b,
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
            let before := [integerRecord m y.after prepared]
            let before' := [integerRecord n z.after prepared']
            let geometry := portGeometry p.frame
            let plan := (Epoch1.readPlan geometry).toPortPlan
            let config := readConfig b.bytecode
            let shapes := crossingShapes (.ofPlaced p.frame)
            a = a' ∧
            (q.1 ++ u.1) ++ a.1 = (q'.1 ++ w.1) ++ a'.1 ∧
            a.1 = [⟨"advice coverage", decide (contribution + input.otherCounts = input.advice)⟩] ∧
            a.2.2 = u.2.2 ∧ a'.2.2 = w.2.2 ∧ a.2.1.1 = input ∧
            prepared = prepared' ∧ prepared.contribution = contribution ∧
            prepared.pointerDraws = (fun k => draws (Fin.castAdd reads.length k)) ∧
            prepared.readCoefficients =
              (fun k => draws (Fin.natAdd (pointerDrawCount b certificate) k)) ∧
            before = before' ∧
            claimShapes before ++ shapes = recordShape b certificate :: shapes ∧
            integerColumn m y.after prepared = integerColumn n z.after prepared' ∧
            (integerColumn m y.after prepared = none ↔ reads.length = 0) ∧
            ∀ (trRead : OracleTranscript (Memory.Read.configuredProtocolSpec plan
                  config.logKRam config.logT))
              (trValue : OracleTranscript (Memory.Value.valueEvaluationProtocolSpec
                  b.admitted.logT (Memory.Read.writerCount plan)))
              (trJoint : OracleTranscript (OracleProtocolSpec.challenge s.AddressCoefficients
                (FreeM.append (portProtocolSpec (.ofPlaced p.frame) (addressShape b.admitted)
                  [recordShape b certificate]) fun _ => OracleProtocolSpec.done))),
              let replay := fun (Z : MemorySources B) (trace : B.Data → BitTable b.admitted)
                  (src : Memory.Read.ReadSources config)
                  (fields : Fin (memoryExitShape geometry).fieldCount → F128) (datum : B.Data) =>
                let target := slotTarget geometry fields
                let rd := (Memory.Read.Epoch1.readProtocol config B trace (Epoch1.readPlan geometry)
                  (readHooks (geometry := geometry) b.bytecode Z)
                  (src.toInput, target)).eval datum trRead
                let val := (Memory.Value.recordProtocol _
                  (valueView (geometry := geometry) b.bytecode (committedTable b) Z src)
                  (Memory.Read.ConfiguredOutput.native plan rd.2.1)).eval rd.2.2 trValue
                let c : mc Z := ⟨src, target, slotTarget_present geometry fields, rd.2.1, val.2.1.2⟩
                (rd.1, val.1, c, val.2.2)
              let mem := replay A s.trace (y.reads b.bytecode) y.fields a.2.2
              let mem' := replay A' t.trace (z.reads b.bytecode) z.fields a'.2.2
              let x := (s.bytecodeProtocol y mem.2.2.1 before ()).eval mem.2.2.2 trJoint
              let x' := (t.bytecodeProtocol z mem'.2.2.1 before' ()).eval mem'.2.2.2 trJoint
              let checks := ((((q.1 ++ u.1) ++ a.1) ++ mem.1) ++ mem.2.1) ++ x.1
              let checks' := ((((q'.1 ++ w.1) ++ a'.1) ++ mem'.1) ++ mem'.2.1) ++ x'.1
              let out : HostOutput (addressShape b.admitted) (recordShape b certificate :: shapes) :=
                x.2.1.hosted
              let out' : HostOutput (addressShape b.admitted) (recordShape b certificate :: shapes) :=
                x'.2.1.hosted
              let ptr := integerTensors m y.after prepared (shapes := shapes) out
              let ptr' := integerTensors n z.after prepared' (shapes := shapes) out'
              let advice := front.front.endpoints.advice.map
                (front.physical.adviceClaim (committedTable b))
              mem.1 = mem'.1 ∧ mem.2.1 = mem'.2.1 ∧
              cast (congrArg mc hz) mem.2.2.1 = mem'.2.2.1 ∧ mem.2.2.2 = mem'.2.2.2 ∧
              x.1 = x'.1 ∧ checks = checks' ∧
              checks.all VerifierCheck.holds = checks'.all VerifierCheck.holds ∧
              x.2.2 = x'.2.2 ∧ x.2.1.address = x'.2.1.address ∧ x.2.1.ports = x'.2.1.ports ∧
              out = out' ∧
              tailPoint b.logRecords out.1 = tailPoint b.logRecords out'.1 ∧
              out.2.2.2.1 ⟨Nat.zero, Nat.zero_lt_succ _⟩ =
                out'.2.2.2.1 ⟨Nat.zero, Nat.zero_lt_succ _⟩ ∧
              ptr = List.ofFn (pointerClaims b certificate (left.cyclePoint y.after.output)
                (mirrorCoefficients prepared.pointerDraws) (tailPoint b.logRecords out.1)
                (out.2.2.2.1 ⟨Nat.zero, Nat.zero_lt_succ _⟩)) ∧
              ptr = ptr' ∧
              (⟨integerColumn m y.after prepared, ptr ++ advice⟩ : IntegerClaims (committedTable b)) =
                ⟨integerColumn n z.after prepared', ptr' ++ advice⟩ := by
  intro e l r moved left right m n i j s t spec reads mc
  have preparedPath := transported_prepared_reads front fit pointer cov xs ρ σ parts
  obtain ⟨es, prepSlots⟩ := preparedPath.2
  obtain ⟨_, memSlots⟩ := transported_memory (o := cycleOracles b) p b.bytecode e xs ρ σ parts
    fit.configuration
  obtain ⟨_, portSlots⟩ := transported_ports (o := cycleOracles b) p b.bytecode e xs ρ σ parts
    fit.configuration
  refine ⟨preparedPath.1, es, ?_⟩
  intro d ts q q'
  obtain ⟨ec, prepCycles⟩ := prepSlots d ts
  obtain ⟨_, memCycles⟩ := memSlots front.front.slots d ts
  obtain ⟨_, portCycles⟩ := portSlots front.front.slots d ts
  refine ⟨ec, ?_⟩
  intro tc u w y z input input' A A'
  -- Project the cycle facts without eliminating the whole dependent continuation.
  have path := prepCycles tc
  have points := path.2.2.2.2
  have memory := (memCycles tc).2.2.2.2.2
  obtain ⟨hz, ports⟩ := (portCycles tc).2.2.2.2.2.2
  refine ⟨path.1, path.2.1, path.2.2.1, path.2.2.2.1, points.1, points.2.1, points.2.2.1,
    points.2.2.2.1, hz, ?_⟩
  intro certificate prepare prepare'
  have scripts := points.2.2.2.2 certificate
  refine ⟨scripts.1, ?_⟩
  intro contribution draws tr a a' prepared prepared' before before' geometry plan config shapes
  have evaluated := scripts.2 contribution draws
  have returned := evaluated.2.2.2
  have values := returned.2.2.2
  have claims := values.2.2.2.2.1
  have records : before = before' := congrArg (fun member => [member]) claims.1
  have column : integerColumn m y.after prepared = integerColumn n z.after prepared' :=
    claims.2.2.1
  refine ⟨evaluated.1, evaluated.2.1, evaluated.2.2.1, returned.1, returned.2.1, returned.2.2.1,
    values.1, values.2.1, values.2.2.1, values.2.2.2.1, records, rfl, column, claims.2.2.2.1, ?_⟩
  intro trRead trValue trJoint replay
  clear_value replay
  have common : a.2.2 = a'.2.2 := congrArg (fun result => result.2.2) evaluated.1
  have ordered : (q.1 ++ u.1) ++ a.1 = (q'.1 ++ w.1) ++ a'.1 := evaluated.2.1
  have sources : y.reads b.bytecode = z.reads b.bytecode := memory.2.1
  have fields : y.fields = z.fields := memory.1
  refine after_preparation m n i j y z certificate prepared prepared' ordered common sources
    fields hz records column (front.front.endpoints.advice.map (front.physical.adviceClaim
      (committedTable b))) replay trJoint (claims.2.2.2.2 shapes) ?_
  intro c data
  exact ((ports before).1 c).2.2.2 data trJoint

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
