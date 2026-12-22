import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Defs.Memory.Hosted
import BinaryJoltQed.Piop.Composition.Proofs.Carry
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.TransportedMemory

/-!
# The joint address and port check after transported memory

The raw host result has a common type even though the two cycle sources index
different bytecode results. Retain every opening, including those of preceding
record members, when passing from the checked batch to its continuation.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction PFunctor Verifier Verifier.Transcript Router.Cycles Integer.Bridge
open Choreo (VerifierCheck)
open Reduce.Cycles (TableView)
open Reduce.Ports (HostedClaim claimShapes)
open Reduce.Ports.Epoch1 (PortOutput crossingShapes portProtocol portProtocolSpec placedRows)
open Memory.Bytecode (bytecodeNative configuredHaltCheck configuredInputClaim hostedNativeOutput)
open private run_applyBatch from BinaryJoltQed.Piop.Composition.Proofs.Carry

variable {B : OracleBundle} {a : Admitted}

section Carry

variable {X Y Z D : Type} {spec tail : OracleProtocolSpec}

private def projected (f : X → Z) (r : List VerifierCheck × X × D) :
    List VerifierCheck × Z × D :=
  (r.1, f r.2.1, r.2.2)

private abbrev Together (w : OracleProtocolSpec) (l r : Batches B) : Prop :=
  ∃ (hl : l.Follows w) (hr : r.Follows w), ∀ d tr,
    ((l.run w hl).eval d tr) = ((r.run w hr).eval d tr)

private def resumeAt (k : Z → Batches B) (runs : ∀ z, (k z).Follows tail)
    (tr : OracleTranscript tail) (r : List VerifierCheck × Z × B.Data) :=
  let last := ((k r.2.1).run tail (runs r.2.1)).eval r.2.2 tr
  (r.1 ++ last.1, last.2)

private theorem step_at (first : Choreo .oracle (.base B) B Unit Unit X spec)
    (phases : PhaseMap spec) (f : X → Z) (k : Z → Batches B)
    (runs : ∀ z, (k z).Follows tail)
    (d : B.Data) (tr : OracleTranscript (FreeM.append spec fun _ => tail)) :
    let pieces := Generic.Transcript.split spec (fun _ => tail) tr
    let batch := Batches.step first phases (fun x => k (f x))
    (batch.run (FreeM.append spec fun _ => tail) ⟨tail, rfl, fun x => runs (f x)⟩).eval d tr =
      resumeAt k runs pieces.2 (projected f (first.eval d pieces.1)) := by
  intro pieces batch
  have bind : batch.run (FreeM.append spec fun _ => tail) ⟨tail, rfl, fun x => runs (f x)⟩ =
      first.bind (fun x => (k (f x)).run tail (runs (f x))) :=
    run_applyBatch (fun _ : Unit => first) id phases (fun _ : Unit => fun x => k (f x))
      (fun _ x => runs (f x)) (fun _ => ⟨tail, rfl, fun x => runs (f x)⟩) () tr
  rw [bind]
  conv_lhs => rw [← Generic.Transcript.append_split spec (fun _ => tail) tr]
  exact Choreo.eval_bind first (fun x => (k (f x)).run tail (runs (f x))) d pieces.1 pieces.2

-- The continuation receives the evaluated claim and oracle data even on rejection.
private theorem projected_step (first : Choreo .oracle (.base B) B Unit Unit X spec)
    (second : Choreo .oracle (.base B) B Unit Unit Y spec)
    (phases : PhaseMap spec) (f : X → Z) (g : Y → Z) (l r : Z → Batches B)
    (same : ∀ d tr, projected f (first.eval d tr) = projected g (second.eval d tr))
    (rest : ∀ z, Together tail (l z) (r z)) :
    Together (FreeM.append spec fun _ => tail)
      (.step first phases fun x => l (f x)) (.step second phases fun y => r (g y)) := by
  let hl := fun z => (rest z).choose
  let hr := fun z => (rest z).choose_spec.choose
  refine ⟨⟨tail, rfl, fun x => hl (f x)⟩, ⟨tail, rfl, fun y => hr (g y)⟩, ?_⟩
  intro d tr
  refine (step_at first phases f l hl d tr).trans (Eq.trans ?_
    (step_at second phases g r hr d tr).symm)
  rw [same]
  let pieces := Generic.Transcript.split spec (fun _ => tail) tr
  let out := projected g (second.eval d pieces.1)
  exact congrArg (fun z : List VerifierCheck × Unit × OracleBundle.empty.Data =>
    (out.1 ++ z.1, z.2))
    ((rest out.2.1).choose_spec.choose_spec out.2.2 pieces.2)

private theorem common_step {first : Choreo .oracle (.base B) B Unit Unit X spec}
    {phases : PhaseMap spec} {l r : X → Batches B}
    (rest : ∀ x, Together tail (l x) (r x)) :
    Together (FreeM.append spec fun _ => tail) (.step first phases l) (.step first phases r) :=
  projected_step first first phases id id l r (fun _ _ => rfl) rest

end Carry

section Joint

variable {view : TableView a B} (placed : Placement view)
    (prog : Memory.Bytecode.NativeConfiguration a)

private abbrev AtMemory (Z : MemorySources B) :=
  MemoryClaims (geometry := portGeometry placed.frame) prog view Z

private abbrev memoryWire (tail : OracleProtocolSpec) :=
  let plan := (Epoch1.readPlan (portGeometry placed.frame)).toPortPlan
  FreeM.append (Memory.Read.configuredProtocolSpec plan (readConfig prog).logKRam
    (readConfig prog).logT) fun _ =>
      FreeM.append (Memory.Value.valueEvaluationProtocolSpec a.logT
        (Memory.Read.writerCount plan)) fun _ => tail

-- Eliminate the source equality before opening the two binds. In particular,
-- the value batch constructs the claims for the continuation from its own report.
set_option maxHeartbeats 800000 in
private theorem memory_steps {Z Z' : MemorySources B} (hz : Z = Z')
    (trace : B.Data → BitTable a) {u u' : Memory.Read.ReadSources (readConfig prog)}
    {w w' : Fin (memoryExitShape (portGeometry placed.frame)).fieldCount → F128}
    (hu : u = u') (hw : w = w') (tail : OracleProtocolSpec)
    (l : AtMemory placed prog Z → Batches B) (r : AtMemory placed prog Z' → Batches B)
    (rest : ∀ c, Together tail (l c) (r (cast (congrArg (AtMemory placed prog) hz) c))) :
    Together (memoryWire placed prog tail)
      (memory prog view Z placed trace u w l) (memory prog view Z' placed trace u' w' r) := by
  subst Z' u' w'
  unfold memory memoryWire Batches.applyBatch
  refine common_step (tail := FreeM.append (Memory.Value.valueEvaluationProtocolSpec a.logT
    (Memory.Read.writerCount (Epoch1.readPlan (portGeometry placed.frame)).toPortPlan))
      fun _ => tail) ?_
  intro read
  refine common_step (tail := tail) ?_
  intro values
  exact rest ⟨u, slotTarget (portGeometry placed.frame) w,
    slotTarget_present (portGeometry placed.frame) w, read, values.2⟩

private abbrev PortStatement := Reduce.Ports.Epoch1.Input (.ofPlaced placed.frame)
private abbrev AddressStatement :=
  Memory.Bytecode.ConfiguredInput a prog (bytecodeOccupancy placed.frame)
private abbrev Coefficients :=
  Fin (17 + Memory.Bytecode.addedDraws prog (bytecodeOccupancy placed.frame)) → F128

variable (before : List (HostedClaim B))

private abbrev portWire :=
  portProtocolSpec (.ofPlaced placed.frame) (addressShape a) (claimShapes before)

private abbrev jointWire :=
  OracleProtocolSpec.challenge (Coefficients placed prog)
    (FreeM.append (portWire placed before) fun _ => OracleProtocolSpec.done)

private abbrev RawOpenings :=
  PortOutput (.ofPlaced placed.frame) × Hosted.HostOutput (addressShape a)
    (claimShapes before ++ crossingShapes (.ofPlaced placed.frame))

private abbrev OpeningsAtHost :=
  Memory.Bytecode.ConfiguredOutput a prog (bytecodeOccupancy placed.frame) ×
    RawOpenings placed before

-- Use the same placed sheets and the original native target, including the
-- occupancy-dependent terms, before projecting any of the member outputs.
private def rawBatch (trace : B.Data → BitTable a) (x : AddressStatement placed prog)
    (ports : PortStatement placed) (coeff : Coefficients placed prog) :
    Choreo .oracle (.base B) B Unit Unit (RawOpenings placed before) (portWire placed before) :=
  portProtocol (O := B) (shape := addressShape a) (.ofPlaced placed.frame)
    (fun d => placedRows placed.frame (placed.bit d))
    (bytecodeNative (bundle := B) trace prog (bytecodeOccupancy placed.frame)
      x.base.points coeff) before
    (fun _ => configuredInputClaim a prog (bytecodeOccupancy placed.frame) x coeff) ports

private def jointRead (trace : B.Data → BitTable a) (x : AddressStatement placed prog)
    (ports : PortStatement placed) (d : B.Data) (tr : OracleTranscript (jointWire placed prog before)) :
    List VerifierCheck × OpeningsAtHost placed prog before × B.Data :=
  let body := Generic.Transcript.split (portWire placed before)
    (fun _ => OracleProtocolSpec.done) tr.2
  let out := (rawBatch placed prog before trace x ports tr.1).eval d body.1
  let address := hostedNativeOutput x tr.1
    (claimShapes before ++ crossingShapes (.ofPlaced placed.frame)) out.2.1.2
  (⟨"final row halts", decide (configuredHaltCheck a prog = true)⟩ :: (out.1 ++ []),
    (address, out.2.1), out.2.2)

end Joint

variable {o : ConfiguredOracles a} {v : TableView a o.bundle}
    {p : Placement v} {h : JoinHost a o}

private def openingsOf (s : CycleSource h p) (before : List (HostedClaim o.bundle))
    (out : s.BytecodeResult before) : OpeningsAtHost p s.native before :=
  (out.address, out.ports, out.hosted)

set_option maxRecDepth 16384 in
set_option maxHeartbeats 1000000 in
private theorem bytecode_read (s : CycleSource h p) (y : CycleResult h s.links p)
    (c : AtMemory p s.native ((Crossings.fromRouter y.after).sources s.records))
    (before : List (HostedClaim o.bundle)) (d : o.bundle.Data)
    (tr : OracleTranscript (jointWire p s.native before)) :
    projected (openingsOf s before) ((s.bytecodeProtocol y c before ()).eval d tr) =
      jointRead p s.native before s.trace (s.bytecode y c)
        (y.ports s.records (native := s.native) c) d tr := by
  obtain ⟨coeff, rest⟩ := tr
  let spec := portWire p before
  obtain ⟨body, ⟨⟩, whole, pieces⟩ :
      ∃ (first : OracleTranscript spec) (last : OracleTranscript OracleProtocolSpec.done),
        rest = Generic.Transcript.append spec (fun _ => OracleProtocolSpec.done) first last ∧
        Generic.Transcript.split spec (fun _ => OracleProtocolSpec.done) rest = ⟨first, last⟩ :=
    ⟨_, _, (Generic.Transcript.append_split spec (fun _ => OracleProtocolSpec.done) rest).symm, rfl⟩
  conv_rhs =>
    dsimp only [jointRead]
    erw [pieces]
  conv_lhs =>
    rw [whole]
    unfold CycleSource.bytecodeProtocol
    erw [Choreo.eval_check, Choreo.eval.eq_6, Choreo.eval_bind]
  rfl

private theorem joint_components {X Y A P H D : Type} (f : X → A × P × H)
    (g : Y → A × P × H) (x : List VerifierCheck × X × D) (y : List VerifierCheck × Y × D)
    (same : projected f x = projected g y) :
    x.1 = y.1 ∧ x.1.all VerifierCheck.holds = y.1.all VerifierCheck.holds ∧
      x.2.2 = y.2.2 ∧ (f x.2.1).1 = (g y.2.1).1 ∧
      (f x.2.1).2.1 = (g y.2.1).2.1 ∧ (f x.2.1).2.2 = (g y.2.1).2.2 := by
  have checks : x.1 = y.1 := congrArg Prod.fst same
  have outputs : f x.2.1 = g y.2.1 := congrArg (fun q => q.2.1) same
  exact ⟨checks, congrArg (fun cs : List VerifierCheck => cs.all VerifierCheck.holds) checks,
    congrArg (fun q => q.2.2) same, congrArg Prod.fst outputs,
    congrArg (fun q => q.2.1) outputs, congrArg (fun q => q.2.2) outputs⟩

-- Only the schedule of the common continuation is required. Transport
-- the actual memory report and input before specializing it.
private theorem carried_rest {view : TableView a B} (placed : Placement view)
    (prog : Memory.Bytecode.NativeConfiguration a) {Z Z' : MemorySources B}
    (hz : Z = Z') (c : AtMemory placed prog Z) {u u' : PortStatement placed} (hu : u = u')
    {X : Type} (tail : OracleProtocolSpec)
    (k : (S : MemorySources B) → AtMemory placed prog S → PortStatement placed → X → Batches B)
    (runs : ∀ x, (k Z c u x).Follows tail) (x : X) :
    Together tail (k Z c u x) (k Z' (cast (congrArg (AtMemory placed prog) hz) c) u' x) := by
  subst Z' u'
  exact ⟨runs x, runs x, fun _ _ => rfl⟩

-- Expose the memory boundary with an abstract source. Reducing Follows
-- on the concrete cycle evaluation would expand both dependent batches.
private theorem expose_memory (s : CycleSource h p) (y : CycleResult h s.links p)
    (k : AtMemory p s.native ((Crossings.fromRouter y.after).sources s.records) →
      PortStatement p → Batches o.bundle) :
    s.withMemory y k =
      memory s.native v ((Crossings.fromRouter y.after).sources s.records) p s.trace
        (y.reads s.native) y.fields (fun c => k c (y.ports s.records (native := s.native) c)) :=
  rfl

private theorem common_trace {g : JoinHost a o} (s : CycleSource h p) (t : CycleSource g p) :
    s.trace = t.trace := rfl

private theorem lift_memory {view : TableView a B} (placed : Placement view)
    (prog : Memory.Bytecode.NativeConfiguration a) {Z Z' : MemorySources B} (hz : Z = Z')
    {trace trace' : B.Data → BitTable a} (ht : trace = trace')
    {u u' : Memory.Read.ReadSources (readConfig prog)}
    {w w' : Fin (memoryExitShape (portGeometry placed.frame)).fieldCount → F128}
    (hu : u = u') (hw : w = w') (tail : OracleProtocolSpec)
    (l : AtMemory placed prog Z → Batches B) (r : AtMemory placed prog Z' → Batches B)
    (L R : Batches B)
    (hl : L = memory prog view Z placed trace u w l)
    (hr : R = memory prog view Z' placed trace' u' w' r)
    (rest : ∀ c, Together tail (l c) (r (cast (congrArg (AtMemory placed prog) hz) c))) :
    Together (memoryWire placed prog tail) L R := by
  subst trace' L R
  exact memory_steps placed prog hz trace hu hw tail l r rest

private theorem expose_joint (s : CycleSource h p) (y : CycleResult h s.links p)
    (c : AtMemory p s.native ((Crossings.fromRouter y.after).sources s.records))
    (before : List (HostedClaim o.bundle))
    (k : OpeningsAtHost p s.native before → Batches o.bundle) :
    s.withBytecode y c before (fun b => k (b.address, b.ports, b.hosted)) =
      Batches.step (s.bytecodeProtocol y c before ())
        (PhaseMap.hosted .memoryBytecode
          (2 + (!(Reduce.Ports.occupiedFamilies (portGeometry p.frame)).isEmpty).toNat))
        (fun b => k (openingsOf s before b)) :=
  rfl

-- Compare the two scripts before reducing the source-indexed output types.
private theorem lift_joint {view : TableView a B} (placed : Placement view)
    (prog : Memory.Bytecode.NativeConfiguration a) {Z Z' : MemorySources B} (hz : Z = Z')
    (c : AtMemory placed prog Z) (u u' : PortStatement placed) (hu : u = u')
    {X Y W : Type} {spec : OracleProtocolSpec} (tail : OracleProtocolSpec)
    (k : (S : MemorySources B) → AtMemory placed prog S → PortStatement placed → W → Batches B)
    (runs : ∀ x, (k Z c u x).Follows tail)
    (first : Choreo .oracle (.base B) B Unit Unit X spec)
    (second : Choreo .oracle (.base B) B Unit Unit Y spec)
    (phases : PhaseMap spec) (f : X → W) (g : Y → W)
    (same : ∀ d tr, projected f (first.eval d tr) = projected g (second.eval d tr))
    (L R : Batches B)
    (hl : L = Batches.step first phases (fun b => k Z c u (f b)))
    (hr : R = Batches.step second phases
      (fun b => k Z' (cast (congrArg (AtMemory placed prog) hz) c) u' (g b))) :
    Together (FreeM.append spec fun _ => tail) L R := by
  subst L R
  exact projected_step first second phases f g (k Z c u)
    (k Z' (cast (congrArg (AtMemory placed prog) hz) c) u') same
    (carried_rest placed prog hz c hu tail k runs)

-- Keep the cycle results as variables while the two dependent continuations
-- are assembled. The caller specializes them to the actual checked outputs.
set_option maxRecDepth 16384 in
set_option maxHeartbeats 1400000 in
private theorem after_memory (p : Placement v) (prog : Memory.Bytecode.NativeConfiguration a)
    (e : Earlier p.frame o.bundle a.logT) (xs : Selections p.frame)
    (ρ σ : Straddle.Family → ℕ → ℕ)
    (parts : CycleParts o p.frame (register e (Placed.fixed p prog ρ) xs).gathers)
    (configuration : prog.configuration = p.frame.registration.configuration) :
    let l := Placed.fixed p prog ρ
    let r := Placed.fixed p prog σ
    let moved := transportParts (oracles := o) p prog e xs ρ σ parts
    let left := cycleHost (oracles := o) e l xs parts
    let right := cycleHost (oracles := o) e r xs moved
    let s : CycleSource left p := ⟨parts.contract, prog, configuration, rfl, layout e l xs⟩
    let t : CycleSource right p := ⟨moved.contract, prog, configuration, rfl, layout e r xs⟩
    let mc := MemoryClaims (geometry := portGeometry p.frame) prog v
    ∀ (y : CycleResult left s.links p) (z : CycleResult right t.links p),
      let A := (Crossings.fromRouter y.after).sources s.records
      let A' := (Crossings.fromRouter z.after).sources t.records
      ∀ (hz : A = A') (before : List (HostedClaim o.bundle)),
        y.reads prog = z.reads prog → y.fields = z.fields →
        (∀ c : mc A, y.ports s.records (native := prog) c =
          z.ports t.records (native := prog) (cast (congrArg mc hz) c)) →
        (∀ (c : mc A) (d : o.bundle.Data) (tr : OracleTranscript (jointWire p prog before)),
          let c' := cast (congrArg mc hz) c
          projected (openingsOf s before) ((s.bytecodeProtocol y c before ()).eval d tr) =
          projected (openingsOf t before) ((t.bytecodeProtocol z c' before ()).eval d tr)) →
        ∀ (tail : OracleProtocolSpec)
          (k : (Z : MemorySources o.bundle) → mc Z → PortStatement p →
            OpeningsAtHost p prog before → Batches o.bundle),
          (∀ c out, (k A c (y.ports s.records (native := prog) c) out).Follows tail) →
          let L := s.withMemory y fun c ports =>
            s.withBytecode y c before fun b => k A c ports (b.address, b.ports, b.hosted)
          let R := t.withMemory z fun c ports =>
            t.withBytecode z c before fun b => k A' c ports (b.address, b.ports, b.hosted)
          Together (memoryWire p prog (FreeM.append (jointWire p prog before) fun _ => tail)) L R := by
  intro l r moved left right s t mc y z A A' hz before reads fields ports joint tail k runs L R
  let nextL := fun (c : mc A) (ports : PortStatement p) =>
    s.withBytecode y c before fun b => k A c ports (b.address, b.ports, b.hosted)
  let nextR := fun (c : mc A') (ports : PortStatement p) =>
    t.withBytecode z c before fun b => k A' c ports (b.address, b.ports, b.hosted)
  refine lift_memory p prog (Z := A) (Z' := A') hz (common_trace s t)
    (u := y.reads prog) (u' := z.reads prog) (w := y.fields) (w' := z.fields) reads fields
    (FreeM.append (jointWire p prog before) fun _ => tail)
    (fun c => nextL c (y.ports s.records (native := prog) c))
    (fun c => nextR c (z.ports t.records (native := prog) c))
    L R (expose_memory s y nextL) (expose_memory t z nextR) ?_
  intro c
  let c' := cast (congrArg mc hz) c
  let ps : PortStatement p := y.ports s.records (native := prog) c
  let pt : PortStatement p := z.ports t.records (native := prog) c'
  let occupied := !(Reduce.Ports.occupiedFamilies (portGeometry p.frame)).isEmpty
  exact lift_joint p prog (Z := A) (Z' := A') hz c ps pt (ports c)
    (X := s.BytecodeResult before) (Y := t.BytecodeResult before)
    (W := OpeningsAtHost p prog before) (spec := jointWire p prog before) tail k (runs c)
    (s.bytecodeProtocol y c before ()) (t.bytecodeProtocol z c' before ())
    (PhaseMap.hosted .memoryBytecode (2 + occupied.toNat))
    (openingsOf s before) (openingsOf t before) (joint c)
    (nextL c ps) (nextR c' pt)
    (expose_joint s y c before (k A c ps)) (expose_joint t z c' before (k A' c' pt))

set_option maxRecDepth 32768 in
set_option maxHeartbeats 2400000 in
/-- Continue the evaluated slot and cycle path through the read, value and
joint bytecode batches. For every transported memory report the raw port
evaluation agrees, as do the ordered checks, acceptance, data and all three
projections of the actual bytecode protocol. A common continuation on those
projections needs only a schedule on every output. The preceding list can
be empty or contain the same prepared M member. Establishing agreement of
M preparation and of the later reduction is separate.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify`,
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::draw_host_challenges`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::prepare_ports_stream`,
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Inputs::finish_stream` -/
theorem transported_ports (p : Placement v) (prog : Memory.Bytecode.NativeConfiguration a)
    (e : Earlier p.frame o.bundle a.logT) (xs : Selections p.frame)
    (ρ σ : Straddle.Family → ℕ → ℕ)
    (parts : CycleParts o p.frame (register e (Placed.fixed p prog ρ) xs).gathers)
    (configuration : prog.configuration = p.frame.registration.configuration) :
    let l := Placed.fixed p prog ρ
    let r := Placed.fixed p prog σ
    let moved := transportParts (oracles := o) p prog e xs ρ σ parts
    let left := cycleHost (oracles := o) e l xs parts
    let right := cycleHost (oracles := o) e r xs moved
    let s : CycleSource left p := ⟨parts.contract, prog, configuration, rfl, layout e l xs⟩
    let t : CycleSource right p := ⟨moved.contract, prog, configuration, rfl, layout e r xs⟩
    let spec := fun host : JoinHost a o =>
      Router.Slots.Virtual.configuredProtocolSpec host.exit host.registered.gathers
    let mc := MemoryClaims (geometry := portGeometry p.frame) prog v
    ∃ es : spec left = spec right,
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
          let A := (Crossings.fromRouter y.after).sources s.records
          let A' := (Crossings.fromRouter z.after).sources t.records
          q.1 = q'.1 ∧ q.2.2 = q'.2.2 ∧ u.1 = w.1 ∧ u.2.2 = w.2.2 ∧
          continuationReport s y = continuationReport t z ∧
          increment (Crossings.fromRouter y.after) = increment (Crossings.fromRouter z.after) ∧
          ∃ hz : A = A', ∀ before : List (HostedClaim o.bundle),
            (∀ c : mc A,
              let c' := cast (congrArg mc hz) c
              let ps := y.ports s.records (native := prog) c
              let pt := z.ports t.records (native := prog) c'
              ps = pt ∧ s.bytecode y c = t.bytecode z c' ∧
              (∀ (coeff : s.AddressCoefficients) (data : o.bundle.Data)
                  (tr : OracleTranscript (portWire p before)),
                let run := portProtocol (O := o.bundle) (shape := addressShape a)
                  (.ofPlaced p.frame) (fun d => placedRows p.frame (p.bit d))
                (run (s.addressPart y c coeff) before
                  (fun _ => configuredInputClaim a prog (bytecodeOccupancy p.frame)
                    (s.bytecode y c) coeff) ps).eval data tr =
                (run (t.addressPart z c' coeff) before
                  (fun _ => configuredInputClaim a prog (bytecodeOccupancy p.frame)
                    (t.bytecode z c') coeff) pt).eval data tr) ∧
              ∀ (data : o.bundle.Data) (tr : OracleTranscript (jointWire p prog before)),
                let a₁ := (s.bytecodeProtocol y c before ()).eval data tr
                let a₂ := (t.bytecodeProtocol z c' before ()).eval data tr
                a₁.1 = a₂.1 ∧ a₁.1.all VerifierCheck.holds = a₂.1.all VerifierCheck.holds ∧
                a₁.2.2 = a₂.2.2 ∧ a₁.2.1.address = a₂.2.1.address ∧
                a₁.2.1.ports = a₂.2.1.ports ∧ a₁.2.1.hosted = a₂.2.1.hosted) ∧
            ∀ (tail : OracleProtocolSpec)
              (k : (Z : MemorySources o.bundle) → mc Z → PortStatement p →
                OpeningsAtHost p prog before → Batches o.bundle),
              (∀ c out, (k A c (y.ports s.records (native := prog) c) out).Follows tail) →
              let L := s.withMemory y fun c ports =>
                s.withBytecode y c before fun b => k A c ports (b.address, b.ports, b.hosted)
              let R := t.withMemory z fun c ports =>
                t.withBytecode z c before fun b => k A' c ports (b.address, b.ports, b.hosted)
              let wire := memoryWire p prog (FreeM.append (jointWire p prog before) fun _ => tail)
              ∃ (fl : L.Follows wire) (fr : R.Follows wire),
                ∀ (data : o.bundle.Data) (tr : OracleTranscript wire),
                  ((L.run wire fl).eval data tr) = ((R.run wire fr).eval data tr) := by
  intro l r moved left right s t spec mc
  obtain ⟨es, slots⟩ := transported_memory (o := o) p prog e xs ρ σ parts configuration
  refine ⟨es, ?_⟩
  intro i d ts q q'
  obtain ⟨ec, cycles⟩ := slots i d ts
  refine ⟨ec, ?_⟩
  intro tc u w y z A A'
  obtain ⟨checks, data, checked, returned, report, fields, reads, delta, ⟨hz, inputs⟩, _⟩ :=
    cycles tc
  refine ⟨checks, data, checked, returned, report, delta, hz, ?_⟩
  intro before
  have joint : ∀ (c : mc A) (d' : o.bundle.Data) (tr : OracleTranscript (jointWire p prog before)),
      let c' := cast (congrArg mc hz) c
      projected (openingsOf s before) ((s.bytecodeProtocol y c before ()).eval d' tr) =
      projected (openingsOf t before) ((t.bytecodeProtocol z c' before ()).eval d' tr) := by
    intro c d' tr c'
    exact (bytecode_read s y c before d' tr).trans
      ((congrArg₂ (fun x ports => jointRead p prog before s.trace x ports d' tr)
        (inputs c).2 (inputs c).1).trans (bytecode_read t z c' before d' tr).symm)
  constructor
  · intro c c' ps pt
    refine ⟨(inputs c).1, (inputs c).2, ?_, ?_⟩
    · intro coeff d' tr
      exact congrArg₂ (fun x ports => (rawBatch p prog before s.trace x ports coeff).eval d' tr)
        (inputs c).2 (inputs c).1
    · intro d' tr a₁ a₂
      exact joint_components (openingsOf s before) (openingsOf t before) a₁ a₂ (joint c d' tr)
  · exact after_memory (o := o) p prog e xs ρ σ parts configuration y z hz before reads fields
      (fun c => (inputs c).1) joint

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
