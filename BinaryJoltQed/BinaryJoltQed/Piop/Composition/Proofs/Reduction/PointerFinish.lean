import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.HostedPointers
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.IntegerSchedule

/-!
# Cycle reduction and openings at the transported M endpoints

The two checked routes use the same original commitment and front access.
The memory claims are indexed by their sources. After aligning those indices,
the hosted pointer reads and advice tensors precede the store increment and
the occupied port fields in the reduction on each route.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction PFunctor Verifier Verifier.Transcript Protocol Router.Cycles
open Integer.Bridge Hosted
open Choreo (VerifierCheck)
open Straddle (Family)
open Reduce.Cycles (TableView StageInput AddedColumnClaim TensorClaim familySize reduceCycles)
open Reduce.Ports.Epoch1 (Geometry PortOutput crossingShapes portProtocolSpec)
open private keyData key_inj key_data reportKeys from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.TransportedMemory

open private after_preparation from BinaryJoltQed.Piop.Composition.Proofs.Reduction.HostedPointers

variable {B : OracleBundle} {b : BridgeView B} {p : Placement (committedTable b)}

section Inputs

variable (placed : Placement (committedTable b))

private abbrev AtSources (Z : MemorySources B) :=
  MemoryClaims (geometry := portGeometry placed.frame) b.bytecode (committedTable b) Z

private abbrev Address :=
  Memory.Bytecode.ConfiguredOutput b.admitted b.bytecode (bytecodeOccupancy placed.frame)

-- Factor out the source index before transporting the RAM and bytecode reports.
private def nativeAt (batch : CycleReport b.admitted) {Z : MemorySources B}
    (claims : AtSources placed Z) (output : Address placed) : StageInput b.admitted :=
  let router := batch.base
  let read := Memory.Read.ConfiguredOutput.native
    (Epoch1.readPlan (portGeometry placed.frame)).toPortPlan claims.read
  { claims := ⟨output.addressClaim, read.values.ramRa, claims.value.values.ramRa,
      router.variantBits, router.pos0, router.pos1, router.shouldBranch, claims.value.values.inc⟩
    x := Vector.ofFn batch.slotPoint
    r₃ := Vector.ofFn batch.cyclePoint
    r₄ := Vector.ofFn read.r₄
    r₅ := Vector.ofFn claims.value.r₅
    aRam := Vector.ofFn read.aRam
    aBc := Vector.ofFn output.aBc
    folds := bytecodeFolds output }

private theorem native_same {Z Z' : MemorySources B} (hz : Z = Z')
    {batch batch' : CycleReport b.admitted} (hb : batch = batch')
    {c : AtSources placed Z} {c' : AtSources placed Z'}
    (hc : cast (congrArg (AtSources placed) hz) c = c')
    {addr addr' : Address placed} (ha : addr = addr') :
    nativeAt placed batch c addr = nativeAt placed batch' c' addr' := by
  subst Z' batch' addr'
  have eq : c = c' := hc
  exact congrArg (fun x : AtSources placed Z => nativeAt placed batch x addr) eq

private def columnsAt {adv : Bool} (keys : KeyOutput (.ofPlaced placed.frame) adv)
    (slot : Fin 17 → F128) (extra : IntegerClaims (committedTable b)) :
    List (AddedColumnClaim 256) :=
  let bridge := fun _ : placed.frame.placement.integer.isSome = true => extra.bridge
  let point := EvalContext.slice slot 0 6
  (if load : (portGeometry placed.frame).occupied .load then
      [(⟨(BridgeRead.weight point · .increment), keys.values.increment load⟩ : AddedColumnClaim 256)]
    else []) ++
    (if reserved : placed.frame.placement.integer.isSome then (bridge reserved).toList else []) ++
    (if crossing : (bytecodeOccupancy placed.frame).straddle then
      [(⟨fun column => addressValue placed.frame.widths point (fun bit => bit == column),
        (keys.cells.cells crossing).address⟩ : AddedColumnClaim 256)] else [])

private theorem columns_same {adv adv' : Bool} (ha : adv = adv')
    (k : KeyOutput (.ofPlaced placed.frame) adv) (k' : KeyOutput (.ofPlaced placed.frame) adv')
    (hk : keyData k = keyData k') {slot slot' : Fin 17 → F128} (hs : slot = slot')
    {extra extra' : IntegerClaims (committedTable b)} (he : extra = extra') :
    columnsAt placed k slot extra = columnsAt placed k' slot' extra' := by
  subst adv' slot' extra'
  exact congrArg (fun keys => columnsAt placed keys slot extra) (key_inj hk)

end Inputs

private theorem packet_same {geo : Geometry} {l r : Reduce.Ports.Epoch1.Input geo}
    (inputs : l = r) {x x' : PortOutput geo} (ports : x = x')
    {delta delta' : Option Increment} (inc : delta = delta')
    (hl : delta.isSome = geo.ports.occupied .store)
    (hr : delta'.isSome = geo.ports.occupied .store) :
    (⟨l.shared, x.draws, x.point, x.fields, delta, hl⟩ : Packet geo) =
      ⟨r.shared, x'.draws, x'.point, x'.fields, delta', hr⟩ := by
  subst r x' delta'
  rfl

-- Abstract the lists before comparing the lengths and the proof-indexed
-- family lookup. Each side specializes definitionally to CycleSource.finish.
private def reduceAt {a : Admitted} (view : TableView a B) (opening : LastOpening view)
    (base : StageInput a) (added : List (AddedColumnClaim 256))
    (families : List (TensorClaim view)) : Batches B :=
  let shape := reductionShape a added.length families.length
  let input : Reduce.Cycles.ConfiguredInput view shape :=
    { base := base
      added := fun index =>
        let claim := added.get index
        ⟨fun column => if within : column.val < 256 then claim.columnWeight ⟨column, within⟩
          else 0, claim.value⟩
      family := fun index => families.get (Fin.cast (by
        simp [shape, reductionShape, familySize]; split <;> simp_all) index) }
  Batches.applyBatch (reduceCycles view shape) input (PhaseMap.hosted .reduceCycles 2) fun result =>
    LastOpening.run shape result opening

private theorem expose_finish (m : MJoin b) (i : IntegerSource m p)
    (y : CycleResult m.toJoinHost i.checked.links p)
    (c : AtSources p ((Crossings.fromRouter y.after).sources i.checked.records))
    (addr : Address p) (ports : PortOutput (.ofPlaced p.frame))
    (extra : IntegerClaims (committedTable b)) (opening : LastOpening (committedTable b)) :
    let s := i.checked
    let packet := s.packet y c ports.draws ports.point ports.fields
    s.finish y c addr (fun _ => extra) ports.draws ports.point ports.fields opening =
      reduceAt (committedTable b) opening (s.nativeInput y c addr)
        (s.addedColumns y (fun _ => extra.bridge)) (extra.tensors ++ packet.tensors p) := by
  intro s packet
  let integer := fun _ : p.frame.placement.integer.isSome = true => extra
  let first := if h : p.frame.placement.integer.isSome then (integer h).tensors else []
  have first_eq : first = extra.tensors := by
    simp only [first, integer, dite_eq_left (integer_present m i)]
  exact congrArg (fun ts => reduceAt (committedTable b) opening (s.nativeInput y c addr)
    (s.addedColumns y (fun _ => extra.bridge)) (ts ++ packet.tensors p)) first_eq

private theorem finish_run (L R : Batches B) (wire : OracleProtocolSpec)
    (same : L = R) (fl : L.Follows wire) (fr : R.Follows wire)
    {prior prior' : List VerifierCheck} (checks : prior = prior')
    {d d' : B.Data} (data : d = d') (tr : OracleTranscript wire) :
    let a := (L.run wire fl).eval d tr
    let a' := (R.run wire fr).eval d' tr
    a = a' ∧ prior ++ a.1 = prior' ++ a'.1 ∧
      (prior ++ a.1).all VerifierCheck.holds = (prior' ++ a'.1).all VerifierCheck.holds := by
  subst R prior' d'
  exact ⟨rfl, rfl, rfl⟩

namespace IntegerHost

open private integer_finish finishMoves integerMoves follows from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.IntegerSchedule

set_option maxRecDepth 16384 in
set_option maxHeartbeats 1400000 in
private theorem finish_at_outputs (m n : MJoin b) (i : IntegerSource m p) (j : IntegerSource n p)
    (front : IntegerLayout p) (access : FrontAccess front)
    (y : CycleResult m.toJoinHost i.checked.links p)
    (z : CycleResult n.toJoinHost j.checked.links p)
    (report : continuationReport i.checked y = continuationReport j.checked z)
    (delta : increment (Crossings.fromRouter y.after) = increment (Crossings.fromRouter z.after))
    (certificate : PointerCertificateView b)
    (prepared prepared' : RecordPreparation b certificate (Integer.Bridge.readPlan b).length) :
    let s := i.checked
    let t := j.checked
    let A := (Crossings.fromRouter y.after).sources s.records
    let A' := (Crossings.fromRouter z.after).sources t.records
    let mc := AtSources p
    let shapes := crossingShapes (.ofPlaced p.frame)
    ∀ (hz : A = A')
      (mem : List VerifierCheck × List VerifierCheck × mc A × B.Data)
      (mem' : List VerifierCheck × List VerifierCheck × mc A' × B.Data)
      (x : List VerifierCheck × s.BytecodeResult [integerRecord m y.after prepared] × B.Data)
      (x' : List VerifierCheck × t.BytecodeResult [integerRecord n z.after prepared'] × B.Data)
      (checks checks' : List VerifierCheck),
    (∀ c : mc A, y.ports s.records (native := b.bytecode) c =
      z.ports t.records (native := b.bytecode) (cast (congrArg mc hz) c)) →
    let out : HostOutput (addressShape b.admitted) (recordShape b certificate :: shapes) :=
      x.2.1.hosted
    let out' : HostOutput (addressShape b.admitted) (recordShape b certificate :: shapes) :=
      x'.2.1.hosted
    let ptr := integerTensors m y.after prepared (shapes := shapes) out
    let ptr' := integerTensors n z.after prepared' (shapes := shapes) out'
    let advice := front.front.endpoints.advice.map
      (front.physical.adviceClaim (committedTable b))
    (mem.1 = mem'.1 ∧ mem.2.1 = mem'.2.1 ∧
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
        ⟨integerColumn n z.after prepared', ptr' ++ advice⟩) →
    let extra : IntegerClaims (committedTable b) := ⟨integerColumn m y.after prepared, ptr ++ advice⟩
    let extra' : IntegerClaims (committedTable b) :=
      ⟨integerColumn n z.after prepared', ptr' ++ advice⟩
    let u₁ := x.2.1.ports
    let u₂ := x'.2.1.ports
    let packet := s.packet y mem.2.2.1 u₁.draws u₁.point u₁.fields
    let packet' := t.packet z mem'.2.2.1 u₂.draws u₂.point u₂.fields
    let L := s.finish y mem.2.2.1 x.2.1.address (fun _ => extra)
      u₁.draws u₁.point u₁.fields access.opening
    let R := t.finish z mem'.2.2.1 x'.2.1.address (fun _ => extra')
      u₂.draws u₂.point u₂.fields access.opening
    let wire := (finishMoves (tableWindows b.bytecode (committedTable b) (portGeometry p.frame))
      p.frame (registeredWindows b (Integer.Bridge.readPlan b) front.front.endpoints)
      access.opening.hasAuxiliary).spec
    cast (congrArg mc hz) mem.2.2.1 = mem'.2.2.1 ∧ mem.2.2.2 = mem'.2.2.2 ∧
    checks = checks' ∧ x.2.2 = x'.2.2 ∧
    y.ports s.records (native := b.bytecode) mem.2.2.1 =
      z.ports t.records (native := b.bytecode) mem'.2.2.1 ∧
    ptr = ptr' ∧ extra = extra' ∧
    s.nativeInput y mem.2.2.1 x.2.1.address = t.nativeInput z mem'.2.2.1 x'.2.1.address ∧
    s.addedColumns y (fun _ => extra.bridge) = t.addedColumns z (fun _ => extra'.bridge) ∧
    packet = packet' ∧ extra.tensors ++ packet.tensors p = extra'.tensors ++ packet'.tensors p ∧
    L = R ∧
    ∃ (fl : L.Follows wire) (fr : R.Follows wire), ∀ trFinish : OracleTranscript wire,
      let last := (L.run wire fl).eval x.2.2 trFinish
      let last' := (R.run wire fr).eval x'.2.2 trFinish
      last = last' ∧ checks ++ last.1 = checks' ++ last'.1 ∧
        (checks ++ last.1).all VerifierCheck.holds = (checks' ++ last'.1).all VerifierCheck.holds := by
  intro s t A A' mc shapes hz mem mem' x x' checks checks' inputs out out' ptr ptr' advice
    joint extra extra' u₁ u₂ packet packet' L R wire
  obtain ⟨_, _, aligned, memData, _, ordered, _, data, addr, ports, _, _, _, _, pointers,
    extras⟩ := joint
  have hp := (inputs mem.2.2.1).trans
    (congrArg (fun c : mc A' => z.ports t.records (native := b.bytecode) c) aligned)
  have batch := congrArg (fun r : ContinuationReport b.admitted => r.batch) report
  have keys := (key_data s y).trans ((congrArg reportKeys batch).trans (key_data t z).symm)
  have native : s.nativeInput y mem.2.2.1 x.2.1.address =
      t.nativeInput z mem'.2.2.1 x'.2.1.address :=
    native_same p hz batch aligned addr
  have added : s.addedColumns y (fun _ => extra.bridge) =
      t.addedColumns z (fun _ => extra'.bridge) :=
    columns_same p (s.advice_occupancy.symm.trans t.advice_occupancy)
      (s.keyOpenings y) (t.keyOpenings z) keys (congrArg CycleReport.slotPoint batch) extras
  have packets : packet = packet' :=
    packet_same hp ports delta y.increment_isSome z.increment_isSome
  have families : extra.tensors ++ packet.tensors p = extra'.tensors ++ packet'.tensors p :=
    congrArg₂ List.append (congrArg IntegerClaims.tensors extras)
      (congrArg (fun pkt => Packet.tensors p pkt) packets)
  have scripts : L = R := by
    refine (expose_finish m i y mem.2.2.1 x.2.1.address u₁ extra access.opening).trans
      (Eq.trans ?_ (expose_finish n j z mem'.2.2.1 x'.2.1.address u₂ extra' access.opening).symm)
    have baseColumns := congrArg₂ (fun base cols =>
      reduceAt (committedTable b) access.opening base cols (extra.tensors ++ packet.tensors p))
      native added
    exact baseColumns.trans (congrArg (reduceAt (committedTable b) access.opening
      (t.nativeInput z mem'.2.2.1 x'.2.1.address)
      (t.addedColumns z (fun _ => extra'.bridge))) families)
  have fl : L.Follows wire := integer_finish m i certificate front access y prepared mem.2.2.1 x.2.1
  have fr : R.Follows wire := integer_finish n j certificate front access z prepared' mem'.2.2.1 x'.2.1
  exact ⟨aligned, memData, ordered, data, hp, pointers, extras, native, added, packets, families,
    scripts, fl, fr, finish_run L R wire scripts fl fr ordered data⟩

set_option maxRecDepth 32768 in
set_option maxHeartbeats 3200000 in
/-- The concrete reserved-M finishes agree on corresponding checked paths.
The slot datum supplies both uniform continuation schedules. Each joint
evaluation supplies its own pointer vector, claim package and next datum.
Checks through the final opening are compared in order, including rejection.
The optional column can disappear while the reserved record stays in the host.
`crates/binary-jolt-verifier/src/verifier/reduce.rs::verify_stream`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/claims.rs::PortClaims::take_straddles`,
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
theorem transported_pointer_finish (front : IntegerLayout p) (access : FrontAccess front)
    (fit : BridgeShape p)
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
    let moves := integerMoves b.admitted p.frame front.reservation front.front.stage.plan.layout
      front.front.stage.levels.nonterminalCount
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
        continuationReport s y = continuationReport t z ∧
        increment (Crossings.fromRouter y.after) = increment (Crossings.fromRouter z.after) ∧
        ∃ hz : A = A', ∀ certificate : PointerCertificateView b,
          let prepare := Ledger.prepareSharedRecords b certificate
            (left.cyclePoint y.after.output) reads.length input
          let prepare' := Ledger.prepareSharedRecords b certificate
            (right.cyclePoint z.after.output) reads.length input'
          (∀ result, (withInteger m i certificate front access result).Follows moves.spec) ∧
          (∀ result, (withInteger n j certificate front access result).Follows moves.spec) ∧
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
            a.1 = [⟨"advice coverage", decide (contribution + input.otherCounts = input.advice)⟩] ∧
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
              let extra : IntegerClaims (committedTable b) :=
                ⟨integerColumn m y.after prepared, ptr ++ advice⟩
              let extra' : IntegerClaims (committedTable b) :=
                ⟨integerColumn n z.after prepared', ptr' ++ advice⟩
              let u₁ := x.2.1.ports
              let u₂ := x'.2.1.ports
              let packet := s.packet y mem.2.2.1 u₁.draws u₁.point u₁.fields
              let packet' := t.packet z mem'.2.2.1 u₂.draws u₂.point u₂.fields
              let L := s.finish y mem.2.2.1 x.2.1.address (fun _ => extra)
                u₁.draws u₁.point u₁.fields access.opening
              let R := t.finish z mem'.2.2.1 x'.2.1.address (fun _ => extra')
                u₂.draws u₂.point u₂.fields access.opening
              let wire := (finishMoves (tableWindows b.bytecode (committedTable b) (portGeometry p.frame))
                p.frame (registeredWindows b (Integer.Bridge.readPlan b) front.front.endpoints)
                access.opening.hasAuxiliary).spec
              cast (congrArg mc hz) mem.2.2.1 = mem'.2.2.1 ∧ mem.2.2.2 = mem'.2.2.2 ∧
              checks = checks' ∧ x.2.2 = x'.2.2 ∧
              y.ports s.records (native := b.bytecode) mem.2.2.1 =
                z.ports t.records (native := b.bytecode) mem'.2.2.1 ∧
              ptr = ptr' ∧ extra = extra' ∧
              s.nativeInput y mem.2.2.1 x.2.1.address = t.nativeInput z mem'.2.2.1 x'.2.1.address ∧
              s.addedColumns y (fun _ => extra.bridge) = t.addedColumns z (fun _ => extra'.bridge) ∧
              packet = packet' ∧ extra.tensors ++ packet.tensors p = extra'.tensors ++ packet'.tensors p ∧
              L = R ∧
              ∃ (fl : L.Follows wire) (fr : R.Follows wire), ∀ trFinish : OracleTranscript wire,
                let last := (L.run wire fl).eval x.2.2 trFinish
                let last' := (R.run wire fr).eval x'.2.2 trFinish
                last = last' ∧ checks ++ last.1 = checks' ++ last'.1 ∧
                  (checks ++ last.1).all VerifierCheck.holds =
                    (checks' ++ last'.1).all VerifierCheck.holds := by
  intro e l r moved left right m n i j s t spec reads mc moves
  obtain ⟨es, prepSlots⟩ := (transported_prepared_reads front fit pointer cov xs ρ σ parts).2
  obtain ⟨_, memSlots⟩ := transported_memory (o := cycleOracles b) p b.bytecode e xs ρ σ parts
    fit.configuration
  obtain ⟨_, portSlots⟩ := transported_ports (o := cycleOracles b) p b.bytecode e xs ρ σ parts
    fit.configuration
  refine ⟨es, ?_⟩
  intro d ts q q'
  obtain ⟨ec, prepCycles⟩ := prepSlots d ts
  obtain ⟨_, memCycles⟩ := memSlots front.front.slots d ts
  obtain ⟨_, portCycles⟩ := portSlots front.front.slots d ts
  refine ⟨ec, ?_⟩
  intro tc u w y z input input' A A'
  have path := (prepCycles tc).2.2.2.2
  have report : continuationReport s y = continuationReport t z := path.1
  have memory := (memCycles tc).2.2.2.2.2
  obtain ⟨delta, hz, ports⟩ := (portCycles tc).2.2.2.2.2
  refine ⟨report, delta, hz, ?_⟩
  intro certificate prepare prepare'
  refine ⟨fun result => follows m i certificate front access result d,
    fun result => follows n j certificate front access result d, ?_⟩
  intro contribution draws tr a a' prepared prepared' before before' geometry plan config shapes
  have evaluated := (path.2.2.2.2 certificate).2 contribution draws
  have values := evaluated.2.2.2.2.2.2
  have claims := values.2.2.2.2.1
  refine ⟨evaluated.2.2.1, claims.2.2.2.1, ?_⟩
  intro trRead trValue trJoint replay
  -- Apply the hosted comparison before unfolding the read and value protocols.
  clear_value replay
  intro mem mem' x x' checks checks'
  have records : before = before' := congrArg (fun member => [member]) claims.1
  have column : integerColumn m y.after prepared = integerColumn n z.after prepared' :=
    claims.2.2.1
  have common : a.2.2 = a'.2.2 := congrArg (fun result => result.2.2) evaluated.1
  have ordered : (q.1 ++ u.1) ++ a.1 = (q'.1 ++ w.1) ++ a'.1 := evaluated.2.1
  have sources : y.reads b.bytecode = z.reads b.bytecode := memory.2.1
  have fields : y.fields = z.fields := memory.1
  have joint := (ports before).1
  refine finish_at_outputs m n i j front access y z report delta certificate prepared prepared'
    hz mem mem' x x' checks checks' (fun c => (joint c).1) ?_
  refine after_preparation m n i j y z certificate prepared prepared' ordered common sources
    fields hz records column (front.front.endpoints.advice.map (front.physical.adviceClaim
      (committedTable b))) replay trJoint (claims.2.2.2.2 shapes) ?_
  intro c data
  exact (joint c).2.2.2 data trJoint

end IntegerHost

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
