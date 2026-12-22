import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PortTransport
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule

/-!
# Transport through the original opening without an integer reservation

The checked cycle supplies the native router values, the added columns and
the unscaled store increment. Memory supplies the other claims and points.
The joint address and port output fixes the remaining openings and tensors.
The same continuation therefore works on both sides of the source cast.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction PFunctor Verifier Verifier.Transcript Router.Cycles Integer.Bridge
open Reduce.Cycles
open private key_data key_inj reportKeys from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.TransportedMemory
open private AtMemory PortStatement OpeningsAtHost memoryWire jointWire Together from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.PortTransport
open private finishMoves finish_follows memoryMoves memory_follows_all from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule

variable {a : Admitted} {o : ConfiguredOracles a} {v : TableView a o.bundle}
    {h : JoinHost a o}

private def noClaims (p : Placement v) (off : p.frame.placement.integer.isSome = false) :
    p.frame.placement.integer.isSome = true → IntegerClaims v :=
  fun present => False.elim (Bool.false_ne_true (off.symm.trans present))

private structure FinishData (p : Placement v) where
  batch : CycleReport a
  columns : List (AddedColumnClaim 256)
  delta : Option Increment
  present : delta.isSome = (portGeometry p.frame).occupied .store

private def carriedData {p : Placement v} (s : CycleSource h p) (y : CycleResult h s.links p)
    (off : p.frame.placement.integer.isSome = false) : FinishData p :=
  ⟨(continuationReport s y).batch,
    s.addedColumns y (fun i => (noClaims p off i).bridge),
    increment (Crossings.fromRouter y.after), y.increment_isSome⟩

private theorem data_eq {p : Placement v} {x y : FinishData p} (batch : x.batch = y.batch)
    (columns : x.columns = y.columns) (delta : x.delta = y.delta) : x = y := by
  rcases x with ⟨b, cs, d, hd⟩
  rcases y with ⟨b', cs', d', hd'⟩
  change b = b' at batch
  change cs = cs' at columns
  change d = d' at delta
  subst b' cs' d'
  rfl

section Continuation

variable (p : Placement v) (prog : Memory.Bytecode.NativeConfiguration a)

-- Factor the eight native claims before hiding the memory-source index.
private def reductionInput (b : CycleReport a) {Z : MemorySources o.bundle}
    (c : AtMemory p prog Z)
    (address : Memory.Bytecode.ConfiguredOutput a prog (bytecodeOccupancy p.frame)) :
    StageInput a :=
  let read := Memory.Read.ConfiguredOutput.native
    (Epoch1.readPlan (portGeometry p.frame)).toPortPlan c.read
  { claims := ⟨address.addressClaim, read.values.ramRa, c.value.values.ramRa,
      b.base.variantBits, b.base.pos0, b.base.pos1, b.base.shouldBranch, c.value.values.inc⟩
    x := Vector.ofFn b.slotPoint
    r₃ := Vector.ofFn b.cyclePoint
    r₄ := Vector.ofFn read.r₄
    r₅ := Vector.ofFn c.value.r₅
    aRam := Vector.ofFn read.aRam
    aBc := Vector.ofFn address.aBc
    folds := bytecodeFolds address }

private abbrev Next :=
  (Z : MemorySources o.bundle) → AtMemory p prog Z → PortStatement p →
    OpeningsAtHost p prog [] → Batches o.bundle

-- The list indices are formed only after fixing the entire ordered packet.
-- The specialization to CycleSource.finish below is definitional.
private def finishAt (off : p.frame.placement.integer.isSome = false)
    (access : Openings.ColumnAccess v) (prior : FinishData p) : Next p prog :=
  fun _ c ports out =>
    let packet : Packet (.ofPlaced p.frame) :=
      ⟨ports.shared, out.2.1.draws, out.2.1.point, out.2.1.fields, prior.delta, prior.present⟩
    let added := prior.columns
    let first := if i : p.frame.placement.integer.isSome then (noClaims p off i).tensors else []
    let families := first ++ packet.tensors p
    let shape := reductionShape a added.length families.length
    let input : Reduce.Cycles.ConfiguredInput v shape :=
      { base := reductionInput p prog prior.batch c out.1
        added := fun index =>
          let claim := added.get index
          ⟨fun column => if within : column.val < 256 then claim.columnWeight ⟨column, within⟩
            else 0, claim.value⟩
        family := fun index => families.get (Fin.cast (by
          simp [shape, reductionShape, familySize]; split <;> simp_all) index) }
    Batches.applyBatch (reduceCycles v shape) input (PhaseMap.hosted .reduceCycles 2) fun result =>
      LastOpening.run shape result (.original access)

end Continuation

section Specialize

variable {p : Placement v}

private abbrev sourcesAt (s : CycleSource h p) (y : CycleResult h s.links p) :=
  (Crossings.fromRouter y.after).sources s.records

private def resumeMemory (s : CycleSource h p) (y : CycleResult h s.links p)
    (k : Next p s.native) : Batches o.bundle :=
  s.withMemory y fun c ports =>
    s.withBytecode y c [] fun b => k (sourcesAt s y) c ports (b.address, b.ports, b.hosted)

variable (s : CycleSource h p) (y : CycleResult h s.links p)
    (off : p.frame.placement.integer.isSome = false) (access : Openings.ColumnAccess v)

set_option maxRecDepth 16384 in
set_option maxHeartbeats 800000 in
private theorem finish_at (c : AtMemory p s.native (sourcesAt s y))
    (out : OpeningsAtHost p s.native []) :
    finishAt p s.native off access (carriedData s y off) (sourcesAt s y) c
      (y.ports s.records (native := s.native) c) out =
    s.finish y c out.1 (noClaims p off) out.2.1.draws out.2.1.point out.2.1.fields
      (.original access) := by
  rfl

set_option maxRecDepth 16384 in
set_option maxHeartbeats 800000 in
private theorem resume_eq :
    resumeMemory s y (finishAt p s.native off access (carriedData s y off)) =
      withoutInteger s off access y := by
  unfold resumeMemory withoutInteger CycleSource.withMemory CycleResult.withMemory
  refine congrArg (memory s.native v (sourcesAt s y) p s.trace (y.reads s.native) y.fields) ?_
  funext c
  refine congrArg (s.withBytecode y c []) ?_
  funext b
  exact finish_at s y off access c (b.address, b.ports, b.hosted)

private theorem finish_runs (c : AtMemory p s.native (sourcesAt s y))
    (out : OpeningsAtHost p s.native []) :
    (finishAt p s.native off access (carriedData s y off) (sourcesAt s y) c
      (y.ports s.records (native := s.native) c) out).Follows (finishMoves s.native p).spec := by
  rw [finish_at]
  exact finish_follows (source := s) (absent := off) (access := access) (cycle := y)
    c ⟨out.1, out.2.1, out.2.2⟩ (noClaims p off)

end Specialize

private theorem finish_congr (p : Placement v) (prog : Memory.Bytecode.NativeConfiguration a)
    (off : p.frame.placement.integer.isSome = false) (access : Openings.ColumnAccess v)
    {prior prior' : FinishData p} (same : prior = prior')
    {Z Z' : MemorySources o.bundle} (hz : Z = Z') (c : AtMemory p prog Z)
    {ps pt : PortStatement p} (ports : ps = pt)
    {x y : OpeningsAtHost p prog []} (output : x = y) :
    finishAt p prog off access prior Z c ps x =
      finishAt p prog off access prior' Z' (cast (congrArg (AtMemory p prog) hz) c) pt y := by
  subst prior' Z' pt y
  rfl

-- Keep the memory, value and bytecode specs folded when changing the
-- continuation. The placement fixes the schedule before any evaluation.
private theorem wire_eq (p : Placement v) (prog : Memory.Bytecode.NativeConfiguration a) :
    memoryWire p prog (FreeM.append (jointWire p prog []) fun _ => (finishMoves prog p).spec) =
      (memoryMoves prog p).spec := rfl

private theorem concrete_runs {B : OracleBundle} {w w' : OracleProtocolSpec}
    {X : Type 1} (l r : X → Batches B) (x y : X) (L R : Batches B)
    (wire : w = w') (same : x = y) (hl : l x = L) (hr : r y = R)
    (both : Together w (l x) (r x)) :
    Together w' L R := by
  subst w' y L R
  exact both

private theorem evaluate_at {B : OracleBundle} {wire : OracleProtocolSpec}
    {L R : Batches B} (both : Together wire L R) (fl : L.Follows wire) (fr : R.Follows wire)
    {d d' : B.Data} (data : d = d') (tr : OracleTranscript wire) :
    (L.run wire fl).eval d tr = (R.run wire fr).eval d' tr := by
  subst d'
  obtain ⟨_, _, same⟩ := both
  exact same d tr

section Selected

variable (p : Placement v) (prog : Memory.Bytecode.NativeConfiguration a)
    (off : p.frame.placement.integer.isSome = false)
    (xs : Selections p.frame) (ρ σ : Straddle.Family → ℕ → ℕ)
    (parts : CycleParts o p.frame
      (register (noM (oracles := o) p off) (Placed.fixed p prog ρ) xs).gathers)
    (configuration : prog.configuration = p.frame.registration.configuration)
    (access : Openings.ColumnAccess v)

-- Use the actual key casts of the two cycles. The load column and the
-- shared address are selected by the same reservation predicates.
set_option maxRecDepth 16384 in
set_option maxHeartbeats 900000 in
private theorem carried_eq :
    let e := noM (oracles := o) p off
    let l := Placed.fixed p prog ρ
    let r := Placed.fixed p prog σ
    let moved := transportParts (oracles := o) p prog e xs ρ σ parts
    let left := cycleHost (oracles := o) e l xs parts
    let right := cycleHost (oracles := o) e r xs moved
    let s : CycleSource left p := ⟨parts.contract, prog, configuration, rfl, layout e l xs⟩
    let t : CycleSource right p := ⟨moved.contract, prog, configuration, rfl, layout e r xs⟩
    ∀ (y : CycleResult left s.links p) (z : CycleResult right t.links p),
      continuationReport s y = continuationReport t z →
      increment (Crossings.fromRouter y.after) = increment (Crossings.fromRouter z.after) →
      carriedData s y off = carriedData t z off := by
  intro e l r moved left right s t y z report delta
  have batch := congrArg (fun q : ContinuationReport a => q.batch) report
  have slot : s.slotPoint y = t.slotPoint z :=
    congrArg (fun q : CycleReport a => q.slotPoint) batch
  have keys : s.keyOpenings y = t.keyOpenings z :=
    key_inj ((key_data s y).trans ((congrArg reportKeys batch).trans (key_data t z).symm))
  refine data_eq (x := carriedData s y off) (y := carriedData t z off) batch ?_ delta
  change s.addedColumns y (fun i => (noClaims p off i).bridge) =
    t.addedColumns z (fun i => (noClaims p off i).bridge)
  unfold CycleSource.addedColumns
  erw [slot, keys]

-- First instantiate the joint transport on arbitrary typed cycle results.
-- Only the checked evaluations in the public theorem supply these hypotheses.
set_option maxRecDepth 16384 in
set_option maxHeartbeats 1200000 in
private theorem concrete_tail :
    let e := noM (oracles := o) p off
    let l := Placed.fixed p prog ρ
    let r := Placed.fixed p prog σ
    let moved := transportParts (oracles := o) p prog e xs ρ σ parts
    let left := cycleHost (oracles := o) e l xs parts
    let right := cycleHost (oracles := o) e r xs moved
    let s : CycleSource left p := ⟨parts.contract, prog, configuration, rfl, layout e l xs⟩
    let t : CycleSource right p := ⟨moved.contract, prog, configuration, rfl, layout e r xs⟩
    ∀ (y : CycleResult left s.links p) (z : CycleResult right t.links p),
      carriedData s y off = carriedData t z off →
      (∀ (tail : OracleProtocolSpec) (k : Next p prog),
        (∀ c out, (k (sourcesAt s y) c (y.ports s.records (native := prog) c) out).Follows tail) →
        Together (memoryWire p prog (FreeM.append (jointWire p prog []) fun _ => tail))
          (resumeMemory s y k) (resumeMemory t z k)) →
      Together (memoryMoves prog p).spec
        (withoutInteger s off access y) (withoutInteger t off access z) := by
  intro e l r moved left right s t y z same bind
  let suffix := finishAt p prog off access
  exact concrete_runs (fun prior => resumeMemory s y (suffix prior))
    (fun prior => resumeMemory t z (suffix prior)) (carriedData s y off) (carriedData t z off)
    (withoutInteger s off access y) (withoutInteger t off access z)
    (wire_eq p prog) same (resume_eq s y off access) (resume_eq t z off access)
    (bind (finishMoves prog p).spec (suffix (carriedData s y off)) (finish_runs s y off access))

set_option maxRecDepth 16384 in
set_option maxHeartbeats 1200000 in
private theorem concrete_finish :
    let e := noM (oracles := o) p off
    let l := Placed.fixed p prog ρ
    let r := Placed.fixed p prog σ
    let moved := transportParts (oracles := o) p prog e xs ρ σ parts
    let left := cycleHost (oracles := o) e l xs parts
    let right := cycleHost (oracles := o) e r xs moved
    let s : CycleSource left p := ⟨parts.contract, prog, configuration, rfl, layout e l xs⟩
    let t : CycleSource right p := ⟨moved.contract, prog, configuration, rfl, layout e r xs⟩
    ∀ (y : CycleResult left s.links p) (z : CycleResult right t.links p),
      carriedData s y off = carriedData t z off →
      ∀ (hz : sourcesAt s y = sourcesAt t z) (c : AtMemory p prog (sourcesAt s y)),
        let c' := cast (congrArg (AtMemory p prog) hz) c
        y.ports s.records (native := prog) c = z.ports t.records (native := prog) c' →
        ∀ (b : s.BytecodeResult []) (b' : t.BytecodeResult []),
          b.address = b'.address → b.ports = b'.ports → b.hosted = b'.hosted →
          s.finish y c b.address (noClaims p off) b.ports.draws b.ports.point b.ports.fields
            (.original access) =
          t.finish z c' b'.address (noClaims p off) b'.ports.draws b'.ports.point b'.ports.fields
            (.original access) := by
  intro e l r moved left right s t y z same hz c c' ports b b' address packet hosted
  let x : OpeningsAtHost p prog [] := (b.address, b.ports, b.hosted)
  let x' : OpeningsAtHost p prog [] := (b'.address, b'.ports, b'.hosted)
  have output : x = x' := Prod.ext address (Prod.ext packet hosted)
  exact (finish_at s y off access c x).symm.trans
    ((finish_congr p prog off access same hz c ports output).trans
      (finish_at t z off access c' x'))

-- Match the expanded continuation from transported_ports while the two
-- results are still variables. Unfolding it at a checked evaluation would
-- also reduce the source indices through the slot and cycle protocols.
private theorem tail_of_ports :
    let e := noM (oracles := o) p off
    let l := Placed.fixed p prog ρ
    let r := Placed.fixed p prog σ
    let moved := transportParts (oracles := o) p prog e xs ρ σ parts
    let left := cycleHost (oracles := o) e l xs parts
    let right := cycleHost (oracles := o) e r xs moved
    let s : CycleSource left p := ⟨parts.contract, prog, configuration, rfl, layout e l xs⟩
    let t : CycleSource right p := ⟨moved.contract, prog, configuration, rfl, layout e r xs⟩
    ∀ (y : CycleResult left s.links p) (z : CycleResult right t.links p),
      carriedData s y off = carriedData t z off →
      let A := (Crossings.fromRouter y.after).sources s.records
      let A' := (Crossings.fromRouter z.after).sources t.records
      let mc := MemoryClaims (geometry := portGeometry p.frame) prog v
      (∀ (tail : OracleProtocolSpec)
        (k : (Z : MemorySources o.bundle) → mc Z → PortStatement p →
          OpeningsAtHost p prog [] → Batches o.bundle),
        (∀ c out, (k A c (y.ports s.records (native := prog) c) out).Follows tail) →
        let L := s.withMemory y fun c ports =>
          s.withBytecode y c [] fun b => k A c ports (b.address, b.ports, b.hosted)
        let R := t.withMemory z fun c ports =>
          t.withBytecode z c [] fun b => k A' c ports (b.address, b.ports, b.hosted)
        let wire := memoryWire p prog (FreeM.append (jointWire p prog []) fun _ => tail)
        ∃ (fl : L.Follows wire) (fr : R.Follows wire),
          ∀ (data : o.bundle.Data) (tr : OracleTranscript wire),
            ((L.run wire fl).eval data tr) = ((R.run wire fr).eval data tr)) →
      Together (memoryMoves prog p).spec
        (withoutInteger s off access y) (withoutInteger t off access z) := by
  intro e l r moved left right s t y z same A A' mc run
  refine concrete_tail (o := o) p prog off xs ρ σ parts configuration access y z same ?_
  intro tail k fits
  unfold resumeMemory
  exact run tail k fits

set_option maxRecDepth 32768 in
set_option maxHeartbeats 2000000 in
/-- With no integer reservation, both transported hosts follow the same
memory-to-opening schedule on every cycle result. At the checked results
their full tails agree on every remaining transcript, starting with the
respective returned oracle data. The pointwise conclusion also identifies
the actual reduction and original opening at the joint batch's output.
No check is required to pass.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::from_upstream`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/claims.rs::PortClaims::take_straddles`,
`crates/binary-jolt-verifier/src/verifier/reduce.rs::verify_stream`,
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
theorem transported_withoutInteger :
    let e := noM (oracles := o) p off
    let l := Placed.fixed p prog ρ
    let r := Placed.fixed p prog σ
    let moved := transportParts (oracles := o) p prog e xs ρ σ parts
    let left := cycleHost (oracles := o) e l xs parts
    let right := cycleHost (oracles := o) e r xs moved
    let s : CycleSource left p := ⟨parts.contract, prog, configuration, rfl, layout e l xs⟩
    let t : CycleSource right p := ⟨moved.contract, prog, configuration, rfl, layout e r xs⟩
    let spec := fun host : JoinHost a o =>
      Router.Slots.Virtual.configuredProtocolSpec host.exit host.registered.gathers
    let tail := (memoryMoves prog p).spec
    ∃ (fl : ∀ y, (withoutInteger s off access y).Follows tail)
      (fr : ∀ z, (withoutInteger t off access z).Follows tail)
      (es : spec left = spec right),
      ∀ (i : Router.Slots.Input ⟨a.logT⟩) (d : o.bundle.Data) (ts : OracleTranscript (spec left)),
        let q := (Router.Slots.Virtual.configuredProtocol ⟨a.logT⟩ s.routing left.exit
          left.registered.gathers i).eval d ts
        let q' := (Router.Slots.Virtual.configuredProtocol ⟨a.logT⟩ t.routing right.exit
          right.registered.gathers i).eval d (cast (congrArg (fun w => OracleTranscript w) es) ts)
        ∃ ec : s.checkedSpec = t.checkedSpec, ∀ tc : OracleTranscript s.checkedSpec,
          let u := (s.run q.2.1).eval q.2.2 tc
          let w := (t.run q'.2.1).eval q'.2.2 (cast (congrArg (fun j => OracleTranscript j) ec) tc)
          let y := u.2.1
          let z := w.2.1
          q.1 = q'.1 ∧ q.2.2 = q'.2.2 ∧ u.1 = w.1 ∧ u.2.2 = w.2.2 ∧
          (∀ tr : OracleTranscript tail,
            ((withoutInteger s off access y).run tail (fl y)).eval u.2.2 tr =
            ((withoutInteger t off access z).run tail (fr z)).eval w.2.2 tr) ∧
          ∃ hz : sourcesAt s y = sourcesAt t z, ∀ c : AtMemory p prog (sourcesAt s y),
            let c' := cast (congrArg (AtMemory p prog) hz) c
            y.ports s.records (native := prog) c = z.ports t.records (native := prog) c' ∧
            ∀ (data : o.bundle.Data) (tr : OracleTranscript (jointWire p prog [])),
              let x := (s.bytecodeProtocol y c [] ()).eval data tr
              let x' := (t.bytecodeProtocol z c' [] ()).eval data tr
              let b := x.2.1
              let b' := x'.2.1
              let L := s.finish y c b.address (noClaims p off) b.ports.draws b.ports.point
                b.ports.fields (.original access)
              let R := t.finish z c' b'.address (noClaims p off) b'.ports.draws b'.ports.point
                b'.ports.fields (.original access)
              x.1 = x'.1 ∧ x.2.2 = x'.2.2 ∧ L = R ∧
              L.Follows (finishMoves prog p).spec ∧ R.Follows (finishMoves prog p).spec := by
  intro e l r moved left right s t spec tail
  let fl : ∀ y, (withoutInteger s off access y).Follows tail := memory_follows_all s off access
  let fr : ∀ z, (withoutInteger t off access z).Follows tail := memory_follows_all t off access
  obtain ⟨es, slots⟩ := transported_ports (o := o) p prog e xs ρ σ parts configuration
  refine ⟨fl, fr, es, ?_⟩
  intro i d ts q q'
  obtain ⟨ec, cycles⟩ := slots i d ts
  refine ⟨ec, ?_⟩
  intro tc u w y z
  obtain ⟨checks, data, checked, returned, report, delta, hz, paths⟩ := cycles tc
  have prior := carried_eq (o := o) p prog off xs ρ σ parts configuration y z report delta
  refine ⟨checks, data, checked, returned, ?_, hz, ?_⟩
  · have both : Together tail (withoutInteger s off access y) (withoutInteger t off access z) := by
      refine tail_of_ports (o := o) p prog off xs ρ σ parts configuration access y z prior ?_
      with_reducible exact (paths []).2
    exact evaluate_at (B := o.bundle) (wire := tail)
      (L := withoutInteger s off access y) (R := withoutInteger t off access z)
      both (fl y) (fr z) (d := u.2.2) (d' := w.2.2) returned
  · intro c c'
    have point := (paths []).1 c
    refine ⟨point.1, ?_⟩
    intro d' tr x x' b b' L R
    have joint := point.2.2.2 d' tr
    with_reducible exact ⟨joint.1, joint.2.2.1,
      concrete_finish (o := o) p prog off xs ρ σ parts configuration access y z prior hz c
        point.1 b b' joint.2.2.2.1 joint.2.2.2.2.1 joint.2.2.2.2.2,
      finish_follows (source := s) (absent := off) (access := access) (cycle := y)
        c b (noClaims p off),
      finish_follows (source := t) (absent := off) (access := access) (cycle := z)
        c' b' (noClaims p off)⟩

end Selected

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
