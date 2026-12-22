import BinaryJoltQed.Machine.Run.Proofs.Complete
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Bytecode
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.MachineRows
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CheckedPorts
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PacketClaims
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.RecordValueChecked
import BinaryJoltQed.Protocol.Constraints.Lemmas

/-!
# Honest support of the joint bytecode and crossing host

The address coefficients precede the optional crossing draw. One host consumes
the configured row sum and all occupied member sums. Its native and family
suffixes feed the reduction on the unchanged sheets. No integer member precedes
the crossing blocks.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.JointHostSupport

open Interactive Interaction OracleComp PFunctor Hosted
open Verifier (Admitted)
open Verifier.Transcript (F128)
open Router.Cycles (ConfiguredOracles)
open Integer.Bridge (JoinHost)
open Reduce.Ports (HostedClaim occupiedFamilies)
open Reduce.Ports.Epoch1
open Memory.Bytecode (configuredInputClaim configuredRowSum configuredHaltCheck
  BytecodeMirrorsVanish bytecode_native_terms_agree)
open Memory.Bytecode.HostComposition (HonestAt honest_bind perfect_of_complete)

section Parameters

variable {O : OracleBundle}

private theorem draw_cast {g : Geometry} {p q : OracleProtocolSpec} (same : p = q)
    {castSpec : Choreo.OracleScript Unit O (Draws g) O p Unit Unit =
      Choreo.OracleScript Unit O (Draws g) O q Unit Unit}
    {script : Choreo.OracleScript Unit O (Draws g) O q Unit Unit} {d : O.Data}
    {post : Draws g → O.Data → Prop} (valid : HonestAt (script ()) d post) :
    HonestAt (castSpec.mpr script ()) d post := by
  subst q
  exact valid

/-- No draw is made for an empty schedule. Otherwise the entire vector
is drawn at once, even when a reserved family has no live entries.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/draws.rs::draw_parameters` -/
theorem draw_honest (g : Geometry) (d : O.Data) :
    HonestAt (portDrawProtocol (O := O) g ()) d fun z e =>
      e = d ∧ ((occupiedFamilies g.ports).isEmpty = true → z = 0) := by
  unfold portDrawProtocol
  split <;> rename_i empty
  · apply draw_cast (g := g) (O := O) (p := portDrawSpec g) (q := OracleProtocolSpec.done)
      (by simp [portDrawSpec, empty])
    intro obs hobs
    simp only [Choreo.withInputOracles, Choreo.jointRunAux_finish, mem_support_pure_iff] at hobs
    subst obs
    exact ⟨rfl, rfl, fun _ => rfl⟩
  · apply draw_cast (g := g) (O := O) (p := portDrawSpec g)
      (q := OracleProtocolSpec.challenge (Draws g) OracleProtocolSpec.done)
      (by simp [portDrawSpec, empty])
    intro obs hobs
    simp only [Choreo.withInputOracles, Choreo.jointRunAux_challenge,
      Choreo.jointRunAux_finish, mem_support_bind_iff,
      Choreo.support_simulateQ_liftChalChallenge, mem_support_pure_iff] at hobs
    obtain ⟨_, _, _, rfl, rfl⟩ := hobs
    exact ⟨rfl, rfl, fun h => (empty h).elim⟩

private theorem deferrals (g : Geometry) : deferralCount (crossingShapes g) ≤ 1 := by
  have none : (crossingShapes g).filter (·.defers) = [] := by
    apply List.filter_eq_nil_iff.mpr
    intro shape member
    simp only [crossingShapes, List.mem_flatMap, List.mem_map] at member
    obtain ⟨_, _, _, _, rfl⟩ := member
    simp [MemberKind.shape]
  rw [deferralCount, none]
  exact Nat.zero_le _

end Parameters

section Host

variable {a : Admitted} {o : ConfiguredOracles a} {host : JoinHost a o}
    {v : Reduce.Cycles.TableView a o.bundle} {p : Placement v}
    (s : CycleSource host p) (y : CycleResult host s.links p)
    (claims : MemoryClaims (geometry := portGeometry p.frame) s.native v
      ((Crossings.fromRouter y.after).sources s.records))
    (d : o.bundle.Data)

/-- The native equation is independent of the later port parameters. -/
def Address : Prop :=
  ∀ c : s.AddressCoefficients,
    configuredInputClaim a s.native (bytecodeOccupancy p.frame) (s.bytecode y claims) c =
      configuredRowSum s.native (bytecodeOccupancy p.frame) (s.bytecode y claims) (s.trace d) c

/-- Each occupied family owes exactly its listed equations on the placed rows,
with the same router, read and value points. -/
def Members : Prop :=
  ∀ z, EqAt (y.ports s.records claims) (placedRows p.frame (p.bit d)) z

/-- Without either crossing reservation the native host still runs. -/
theorem members_empty (empty : occupiedFamilies (portGeometry p.frame) = []) :
    Members s y claims d := by
  intro z f hf
  change f ∈ occupiedFamilies (portGeometry p.frame) at hf
  rw [empty] at hf
  exact (List.not_mem_nil hf).elim

/-- One-hot chunks suffice for every address draw, independently of the sum equations. -/
theorem mirrors_of_oneHot (hot : Protocol.ChunksOneHot a.widths (fieldTable (s.trace d))) :
    BytecodeMirrorsVanish a (s.trace d) (s.bytecode y claims).base.points.r₃ := by
  intro c _
  unfold Memory.Bytecode.mirrorResidualAtCycle
  rw [(Protocol.chunksOneHot_iff_mirrorResidual a.widths (fieldTable (s.trace d))).mp hot c,
    _root_.map_zero]

/-- The full member output remains available along with the exact packet
consumed by the finish. A vacant family has no block and returns zero fields. -/
structure Reports (out : s.BytecodeResult []) : Prop where
  checked : CheckedPorts.Reports s y claims out d
  points : out.address.points = (s.bytecode y claims).base.points
  address : out.address.aBc = tailPoint a.logKBytecode out.hosted.1
  value : out.address.addressClaim = out.hosted.2.2.1 (0 : Fin 1)
  packet : out.ports = portOutput (shape := addressShape a) (.ofPlaced p.frame)
    out.ports.draws ([] : List (HostedClaim o.bundle)) out.hosted
  undrawn : (occupiedFamilies (portGeometry p.frame)).isEmpty = true → out.ports.draws = 0
  suffix : ∀ f, out.ports.point f =
    tailPoint ((Geometry.ofPlaced p.frame).recordBits f + 1) out.hosted.1
  blocks : PacketClaims.Blocks (s.packet y claims out.ports.draws out.ports.point out.ports.fields)
    (placedRows p.frame (p.bit d))
  ordered : ∀ f, (portGeometry p.frame).occupied f = true →
    List.ofFn (out.ports.fields f) =
      (List.ofFn fun j => List.ofFn (out.hosted.2.2.2.1 j)).getD
        (firstMember (.ofPlaced p.frame) 0 f) []
  vacant : ∀ f, (portGeometry p.frame).occupied f = false → out.ports.fields f = 0
  immediate : out.hosted.2.2.2.2.isNone = true
  hosted :
    let g := Geometry.ofPlaced p.frame
    let view := fun x : o.bundle.Data => placedRows p.frame (p.bit x)
    (out.hosted, d) ∈ hostOutputLanguage (s.addressPart y claims out.address.coefficients)
      (hostMembers (O := o.bundle) g view (y.ports s.records claims) out.ports.draws [])

variable (c : s.AddressCoefficients) (z : Draws (.ofPlaced p.frame))

/-- Both term agreements apply to this one host. In particular the coefficient
on a crossing member multiplies its target and its own padded polynomial. -/
theorem host_honest
    (address : configuredInputClaim a s.native (bytecodeOccupancy p.frame)
      (s.bytecode y claims) c = configuredRowSum s.native (bytecodeOccupancy p.frame)
        (s.bytecode y claims) (s.trace d) c)
    (members : EqAt (y.ports s.records claims) (placedRows p.frame (p.bit d)) z) :
    let g := Geometry.ofPlaced p.frame
    let view := fun x : o.bundle.Data => placedRows p.frame (p.bit x)
    let input := y.ports s.records claims
    let native := s.addressPart y claims c
    let parts := hostMembers (O := o.bundle) g view input z []
    let targets := hostTargets (O := o.bundle) (shape := addressShape a) g view input z []
      (fun _ => configuredInputClaim a s.native (bytecodeOccupancy p.frame) (s.bytecode y claims) c)
    HonestAt (hostProtocol native parts targets) d fun u e =>
      e = d ∧ (u, d) ∈ hostOutputLanguage native parts := by
  intro g view input native parts targets
  have valid := (SharedHost.host_input_iff s y claims c z d).mpr ⟨address, members⟩
  have perfect := perfect_of_complete (host_complete native parts
    ⟨bytecode_native_terms_agree a o.bundle s.trace s.native (bytecodeOccupancy p.frame)
      (s.bytecode y claims).base.points c,
     SharedHost.crossing_terms_agree (O := o.bundle) p.frame p.bit native input z⟩
    (deferrals g))
  intro obs hobs
  obtain ⟨accepted, output⟩ := perfect (targets, d) () valid obs hobs
  have kept : obs.2.1.1.2 = d := by
    rw [Choreo.jointRunAux_claim_eq_evalClaim (hostProtocol native parts targets) () d true obs hobs]
    exact Memory.Bytecode.host_data native parts targets d obs.1
  change (obs.2.1.1.1, obs.2.1.1.2) ∈ hostOutputLanguage native parts at output
  rw [kept] at output
  exact ⟨accepted, kept, output⟩

private theorem project (u : HostOutput (addressShape a) (crossingShapes (.ofPlaced p.frame)))
    (undrawn : (occupiedFamilies (portGeometry p.frame)).isEmpty = true → z = 0)
    (mirrors : BytecodeMirrorsVanish a (s.trace d) (s.bytecode y claims).base.points.r₃)
    (truth : (u, d) ∈ hostOutputLanguage (s.addressPart y claims c)
      (hostMembers (O := o.bundle) (.ofPlaced p.frame) (fun x => placedRows p.frame (p.bit x))
        (y.ports s.records claims) z [])) :
    Reports s y claims d (s.bytecodeResult y claims [] c
      (portOutput (shape := addressShape a) (.ofPlaced p.frame) z
        ([] : List (HostedClaim o.bundle)) u, u)) := by
  obtain ⟨address, blocks, closed⟩ := (SharedHost.address_output_iff s y claims c z d u).mp truth
  let g := Geometry.ofPlaced p.frame
  let preceding : List (HostedClaim o.bundle) := []
  have sampled : Memory.Bytecode.BytecodeMirrorsVanishAt a (s.trace d)
      (s.bytecode y claims).base.points.r₃ (tailPoint a.logKBytecode u.1) := by
    intro k covered
    rw [← Memory.Bytecode.eval_mirror, mirrors k covered, _root_.map_zero]
  refine ⟨⟨⟨address, sampled⟩, blocks⟩, rfl, rfl, rfl, rfl, undrawn,
    portOutput_point (shape := addressShape a) g z preceding u, blocks,
    portOutput_fields (shape := addressShape a) g z preceding u, ?_, closed, truth⟩
  intro f vacant
  change g.ports.occupied f = false at vacant
  change (portOutput (shape := addressShape a) g z preceding u).fields f = 0
  funext i
  simp [portOutput, vacant]

/-- The late phase, joint rounds and explicit no-deferral check of the actual
port script. Its result is projected only after the check succeeds.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::prepare_ports` -/
theorem ports_honest (valid : CheckedPorts.AtCoefficients s y claims c d) :
    let g := Geometry.ofPlaced p.frame
    let view := fun x : o.bundle.Data => placedRows p.frame (p.bit x)
    let input := y.ports s.records claims
    let native := s.addressPart y claims c
    let targets := fun _ : Fin (addressShape a).claimCount =>
      configuredInputClaim a s.native (bytecodeOccupancy p.frame) (s.bytecode y claims) c
    HonestAt (portProtocol (O := o.bundle) g view native [] targets input) d
      (fun r e => e = d ∧ Reports s y claims d (s.bytecodeResult y claims [] c r)) := by
  intro g view input native targets
  unfold portProtocol
  refine honest_bind (p := portDrawSpec g)
    (q := FreeM.append (hostProtocolSpec (addressShape a) (crossingShapes g))
      fun _ => OracleProtocolSpec.done) (draw_honest (O := o.bundle) g d) ?_
  rintro draws e ⟨sameDraw, undrawn⟩
  subst e
  refine honest_bind (p := hostProtocolSpec (addressShape a) (crossingShapes g))
    (q := OracleProtocolSpec.done)
    (host_honest s y claims d c draws valid.1.1 (valid.2 draws)) ?_
  rintro u data ⟨same, truth⟩
  subst data
  have reports := project s y claims d c draws u undrawn valid.1.2 truth
  have closed : u.2.2.2.2.isNone = true := reports.immediate
  intro obs hobs
  simp only [closed, decide_true, Choreo.jointRunAux_finish, mem_support_pure_iff] at hobs
  subst obs
  exact ⟨rfl, rfl, reports⟩

/-- Retain the exact bytecode result of the single host after the halt guard
and the native draw. The reported coefficients are the first challenge.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::draw_host_challenges`,
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Inputs::finish_stream` -/
theorem bytecode_honest (valid : CheckedPorts.BeforeCoefficients s y claims d) :
    ∀ obs ∈ support ((s.bytecodeProtocol y claims [] ()).jointRunAux () d true),
      obs.2.2 = some obs.2.1.1 ∧ obs.2.1.1.2 = d ∧
      obs.2.1.1.1.address.coefficients = obs.1.1 ∧ Reports s y claims d obs.2.1.1.1 := by
  intro obs hobs
  have halt : configuredHaltCheck a s.native = true := valid.1.1
  simp only [CycleSource.bytecodeProtocol, Choreo.jointRunAux_check, halt, decide_true,
    Bool.and_true, Choreo.jointRunAux_challenge, mem_support_bind_iff,
    Choreo.support_simulateQ_liftChalChallenge, mem_support_pure_iff] at hobs
  obtain ⟨coeff, _, tail, ht, rfl⟩ := hobs
  have atDraw : CheckedPorts.AtCoefficients s y claims coeff d :=
    ⟨⟨valid.1.2.1 coeff, valid.1.2.2⟩, valid.2⟩
  have result := ports_honest s y claims d coeff atDraw
  have finished := honest_bind (q := OracleProtocolSpec.done)
    (t := fun pair => Choreo.finish (OracleMap.id o.bundle)
      (pure (s.bytecodeResult y claims [] coeff pair)))
    (post := fun out e => e = d ∧ out.address.coefficients = coeff ∧ Reports s y claims d out)
    result (by
      rintro pair e ⟨same, reports⟩ last hl
      simp only [Choreo.jointRunAux_finish, mem_support_pure_iff] at hl
      subst last
      exact ⟨rfl, same, rfl, reports⟩)
  exact finished tail ht

/-- A continuation may use the address, mirrors and every ordered field block
on precisely the original datum. -/
theorem complete_withBytecode
    (rest : s.BytecodeResult [] → Batches o.bundle)
    (valid : CheckedPorts.BeforeCoefficients s y claims d)
    (next : ∀ out, Reports s y claims d out → (rest out).CompleteAt d) :
    (s.withBytecode y claims [] rest).CompleteAt d := by
  unfold CycleSource.withBytecode Batches.applyBatch
  refine Batches.complete_step fun obs hobs => ?_
  obtain ⟨accepted, kept, _, reports⟩ := bytecode_honest s y claims d valid obs hobs
  refine ⟨accepted, ?_⟩
  rw [kept]
  exact next _ reports

end Host

section Upstream

open Memory
open Protocol (EntryPc ChunksOneHot)
open Verifier.Stages.Memory.Bytecode (Claims)
open private registerPoint_eq_slice from BinaryJoltQed.Piop.Composition.Proofs.Honest.Bytecode
open private Memory.Read.twoPart_right from BinaryJoltQed.Piop.Memory.Read.Proofs.Meaning

/-- Only these ten native claims come from the cycle router. -/
def RouterFields (x t : Claims) : Prop :=
  x.imm = t.imm ∧ x.fallThroughPC = t.fallThroughPC ∧ x.pcPlusImm = t.pcPlusImm ∧
  x.pc = t.pc ∧ x.nextPC = t.nextPC ∧ x.variant = t.variant ∧ x.shiftKind = t.shiftKind ∧
  x.accessKind = t.accessKind ∧ x.keyKind = t.keyKind ∧ x.branch = t.branch

private theorem assemble {x t : Claims} (router : RouterFields x t)
    (memory : x.rs1Ra = t.rs1Ra ∧ x.rs2Ra = t.rs2Ra ∧ x.rdWaRead = t.rdWaRead ∧
      x.rdWaWrite = t.rdWaWrite ∧ x.store = t.store) : x = t := by
  obtain ⟨a, b, c, d, e, f, g, h, i, j⟩ := router
  cases x
  cases t
  rw [Claims.mk.injEq]
  exact ⟨a, b, c, d, e, f, g, h, i, j, memory⟩

variable {a : Admitted} {o : ConfiguredOracles a} {host : JoinHost a o}
    {v : Reduce.Cycles.TableView a o.bundle} {p : Placement v}
    (s : CycleSource host p) (y : CycleResult host s.links p)
    (claims : MemoryClaims (geometry := portGeometry p.frame) s.native v
      ((Crossings.fromRouter y.after).sources s.records))
    (d : o.bundle.Data)

/-- The two memory equalities used here are the native projections of the
configured read and value reports. All five fields share the read address.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::from_upstream` -/
theorem base_openings (binary : ∀ i j, v.cells d i j = 0 ∨ v.cells d i j = 1) :
    let g := portGeometry p.frame
    let src := (Crossings.fromRouter y.after).sources s.records
    let r := Read.ConfiguredOutput.native (readPlan g).toPortPlan claims.read
    let record := s.bytecode y claims
    let expected := Memory.Bytecode.configuredOpeningsAt a s.native record.base.points (s.trace d)
    RouterFields record.base.claims expected →
    r.values = Read.portTrueValues (readConfig s.native) (readHooks (geometry := g) s.native src)
      (s.trace d) d r.p r.γp r.aRam r.r₄ →
    RecordValueChecked.Openings g s.native v src r d claims.value →
    record.base.claims = expected := by
  intro g src r record expected router read value
  let cfg := valueTables (geometry := g) s.native v src
  have same : cfg.trace d = fieldTable (s.trace d) := RecordValueChecked.same_trace s y d binary
  refine assemble router ⟨(congrArg (fun u => u.rs1Ra) read).trans ?_,
    (congrArg (fun u => u.rs2Ra) read).trans ?_,
    (congrArg (fun u => u.rdWa) read).trans ?_,
    (congrArg (fun u => u.rdWa) value.1).trans ?_,
    (congrArg (fun u => u.store) value.1).trans ?_⟩
  · simp only [Read.portTrueValues, Read.trueValues, registerPoint_eq_slice, Memory.Read.twoPart_right]
    rfl
  · simp only [Read.portTrueValues, Read.trueValues, registerPoint_eq_slice, Memory.Read.twoPart_right]
    rfl
  · simp only [Read.portTrueValues, Read.trueValues, registerPoint_eq_slice, Memory.Read.twoPart_right]
    rfl
  · have write : Value.writeAddressTable cfg d r.aRam =
        Router.Cycles.cycleFactor a (Protocol.Tables.rdWa a.widths (fieldTable (s.trace d))
          s.native.pub) (Value.registerPoint cfg r.aRam) := by
      funext j
      unfold Value.writeAddressTable
      rw [same]
      rfl
    exact congrArg (Protocol.EvalContext.mleAt claims.value.r₅) write
  · have store : Value.storeTable cfg d =
        Protocol.Tables.store a.widths (fieldTable (s.trace d)) s.native.pub := by
      funext j
      unfold Value.storeTable
      rw [same]
      rfl
    exact congrArg (Protocol.EvalContext.mleAt claims.value.r₅) store

/-- The original input equations suffice before either draw. -/
theorem before (halt : configuredHaltCheck a s.native = true)
    (address : Address s y claims d)
    (mirror : BytecodeMirrorsVanish a (s.trace d) (s.bytecode y claims).base.points.r₃)
    (members : Members s y claims d) : CheckedPorts.BeforeCoefficients s y claims d :=
  ⟨⟨halt, address, mirror⟩, members⟩

/-- Discharge the row sum from the fetched openings, including both optional
selectors. The public entry PC fixes the separate cycle-zero term. -/
theorem before_of_openings (halt : configuredHaltCheck a s.native = true)
    (entry : EntryPc a.widths (fieldTable (s.trace d)) s.native.pub)
    (hot : ChunksOneHot a.widths (fieldTable (s.trace d)))
    (openings : Memory.Bytecode.ConfiguredClaimsHold a s.native (bytecodeOccupancy p.frame)
      (s.bytecode y claims) (s.trace d))
    (members : Members s y claims d) : CheckedPorts.BeforeCoefficients s y claims d := by
  refine (CheckedPorts.before_iff s y claims d).mpr
    ⟨⟨halt, ⟨openings, ?_⟩, mirrors_of_oneHot s y claims d hot⟩, members⟩
  change EntryPc a.widths (fieldTable (s.trace d)) a.pub at entry
  unfold Memory.Bytecode.entryResidualAt
  exact Finset.sum_eq_zero fun i _ => by rw [entry i, sub_self, mul_zero]

end Upstream

section Original

open CrossingRegistration
open Spec.Epoch1 (Shape Instance)
open Commitment (reader Bundle Committed)
open Protocol.Layout (ChunkWidths)
open Protocol.Tables (PublicRows logKRam logKBytecode)
open private Machine.Run.Replay.final_row from BinaryJoltQed.Machine.Run.Proofs.Complete

private theorem halt_at_reader {a : Admitted} (n : Memory.Bytecode.NativeConfiguration a)
    {w : ChunkWidths} {pub : PublicRows (logKRam w) (logKBytecode w)}
    (hw : w = a.widths) (hp : HEq n.pub pub)
    (halt : Constraints.Run.FinalRowHalts n.configuration w pub a.statement.panic) :
    configuredHaltCheck a n = true := by
  subst w
  obtain rfl := eq_of_heq hp
  obtain ⟨_, _, row, _, selected, immediate, registers⟩ := halt
  unfold configuredHaltCheck
  rw [row]
  simp only [Bool.and_eq_true, decide_eq_true_eq]
  exact ⟨⟨selected, immediate⟩, registers⟩

variable {shape : Shape} (i : Instance shape)

/-- The public halt guard uses the selected execution's actual final PC and
panic bit. This step does not inspect any of the crossing reservations. -/
theorem halt_of_execution (execution : HonestExecution i) :
    configuredHaltCheck (reader i).admitted (reader i).program = true := by
  obtain ⟨_, prem⟩ := execution.finalState
  have pub : HEq (rows i) i.base.pub :=
    (Constraints.Run.Epoch1.selectedRowsOfFrame i.frame i.base i.source i.sourceProgram rfl
      i.baseChecks.2.2.1 i.selectedLayout i.baseChecks.2.1).1
  refine halt_at_reader (reader i).program (reader i).widths ((reader i).pub.trans pub.symm) ?_
  rw [(reader i).config, (reader i).panic]
  exact Machine.Run.Replay.final_row prem

private theorem absent_claim (present : Bool) (x : F128) (off : present = false) :
    (addedClaim present x).value = 0 := by
  subst present
  rfl

variable (d : (Bundle shape).Data) (off : shape.placement.integer = none)
    (route : Straddle.Family → ℕ → ℕ) (xs : Selections i.frame)

/-- At any crossing capacity the read and value reports supply five openings.
With no M reservation the Advice producer is zero. If a crossing is reserved,
the remaining selector is the actual shared kind, including on idle blocks. -/
theorem before_reports (committed : Committed i d) :
    let plan := ResumeCycles.plan off i route xs
    let s := plan.source
    let a := (reader i).admitted
    let v := Original.table i.frame a
    let g := portGeometry i.frame
    ∀ (y : CycleResult plan.host s.links (ResumeCycles.placement i))
      (claims : MemoryClaims (geometry := g) s.native v
        ((Crossings.fromRouter y.after).sources s.records)),
      let src := (Crossings.fromRouter y.after).sources s.records
      let r := Memory.Read.ConfiguredOutput.native (readPlan g).toPortPlan claims.read
      let record := s.bytecode y claims
      RouterFields record.base.claims
        (Memory.Bytecode.configuredOpeningsAt a s.native record.base.points (s.trace d.2)) →
      r.values = Memory.Read.portTrueValues (readConfig s.native)
        (readHooks (geometry := g) s.native src) (s.trace d.2) d.2 r.p r.γp r.aRam r.r₄ →
      RecordValueChecked.Openings g s.native v src r d.2 claims.value →
      Protocol.EntryPc a.widths (fieldTable (s.trace d.2)) s.native.pub →
      Protocol.ChunksOneHot a.widths (fieldTable (s.trace d.2)) →
      (s.native.configuration.adv = true →
        Protocol.EvalContext.mleAt record.base.points.r₃
          (Protocol.Tables.fetch a.widths (fieldTable (s.trace d.2))
            (Memory.Bytecode.adviceRowTable s.native)) = 0) →
      (∀ active : (bytecodeOccupancy i.frame).straddle = true,
        ((s.keyOpenings y).cells.cells active).code =
          Protocol.EvalContext.mleAt record.base.points.r₃
            (Protocol.Tables.fetch a.widths (fieldTable (s.trace d.2))
              (Memory.Bytecode.straddleRowTable s.native))) →
      Members s y claims d.2 →
      CheckedPorts.BeforeCoefficients s y claims d.2 := by
  intro plan s a v g y claims src r record router read value entry hot advice kind members
  refine before_of_openings s y claims d.2 (halt_of_execution i committed.execution)
    entry hot ⟨?_, ?_, ?_⟩ members
  · exact base_openings s y claims d.2 (Original.binary i.frame a d.2) router read value
  · intro enabled
    have noAdvice : (bytecodeOccupancy i.frame).advice = false := plan.absent
    refine Eq.trans ?_ (advice enabled).symm
    exact absent_claim (Memory.Bytecode.advicePresent s.native (bytecodeOccupancy i.frame))
      (plan.host.advice y.after.output)
      (by rw [Memory.Bytecode.advicePresent, noAdvice, Bool.false_and])
  · intro active
    exact (s.bytecode_kind y claims active).trans (kind active)

/-- When neither crossing is allocated, replay supplies entry, one-hot and
the zero Advice table even for a configured Advice consumer. The only inputs
left here are the ten router fields and the actual read and value reports. -/
theorem before_empty (committed : Committed i d) (absent : ∀ f, i.frame.ranks f = 0) :
    let plan := ResumeCycles.plan off i route xs
    let s := plan.source
    let a := (reader i).admitted
    let v := Original.table i.frame a
    let g := portGeometry i.frame
    ∀ (y : CycleResult plan.host s.links (ResumeCycles.placement i))
      (claims : MemoryClaims (geometry := g) s.native v
        ((Crossings.fromRouter y.after).sources s.records)),
      let src := (Crossings.fromRouter y.after).sources s.records
      let r := Memory.Read.ConfiguredOutput.native (readPlan g).toPortPlan claims.read
      let record := s.bytecode y claims
      RouterFields record.base.claims
        (Memory.Bytecode.configuredOpeningsAt a s.native record.base.points (s.trace d.2)) →
      r.values = Memory.Read.portTrueValues (readConfig s.native)
        (readHooks (geometry := g) s.native src) (s.trace d.2) d.2 r.p r.γp r.aRam r.r₄ →
      RecordValueChecked.Openings g s.native v src r d.2 claims.value →
      CheckedPorts.BeforeCoefficients s y claims d.2 := by
  intro plan s a v g y claims src r record router read value
  have eqs := (MachineRows.of_committed i d off absent committed).equations 0
  have empty : occupiedFamilies g = [] := by
    simp [g, occupiedFamilies, portGeometry, absent]
  refine before_reports i d off route xs committed y claims router read value
    eqs.entryPc eqs.chunksOneHot ?_ ?_ (members_empty s y claims d.2 empty)
  · intro _
    have table : ∀ j, Protocol.Tables.fetch a.widths (fieldTable (s.trace d.2))
        (Memory.Bytecode.adviceRowTable s.native) j = 0 :=
      MachineRows.advice_zero i d off absent committed
    unfold Protocol.EvalContext.mleAt
    exact Finset.sum_eq_zero fun j _ => by rw [table j, mul_zero]
  · intro active
    change (bytecodeOccupancy i.frame).straddle = true at active
    simp [bytecodeOccupancy, portGeometry, absent] at active

/-- The unreserved continuation on the original sheets. The two input sums
and the mirror condition are separated from the remaining reduction and
opening obligations on the actual packet. -/
theorem complete_resume (committed : Committed i d) :
    let plan := ResumeCycles.plan off i route xs
    let s := plan.source
    let a := (reader i).admitted
    ∀ (y : CycleResult plan.host s.links (ResumeCycles.placement i))
      (claims : MemoryClaims (geometry := portGeometry i.frame) s.native (Original.table i.frame a)
        ((Crossings.fromRouter y.after).sources s.records)),
      Address s y claims d.2 →
      BytecodeMirrorsVanish a (s.trace d.2) (s.bytecode y claims).base.points.r₃ →
      Members s y claims d.2 →
      (∀ out, Reports s y claims d.2 out →
        (s.finish y claims out.address
          (fun present => False.elim (Bool.false_ne_true (plan.absent.symm.trans present)))
          out.ports.draws out.ports.point out.ports.fields
          (.original (Original.access i.frame a))).CompleteAt d.2) →
      (s.withBytecode y claims [] fun out =>
        s.finish y claims out.address
          (fun present => False.elim (Bool.false_ne_true (plan.absent.symm.trans present)))
          out.ports.draws out.ports.point out.ports.fields
          (.original (Original.access i.frame a))).CompleteAt d.2 := by
  intro plan s a y claims address mirrors members next
  exact complete_withBytecode s y claims d.2 _
    (before s y claims d.2 (halt_of_execution i committed.execution) address mirrors members) next

end Original

end BinaryJoltQed.Piop.Composition.Epoch1.JointHostSupport
