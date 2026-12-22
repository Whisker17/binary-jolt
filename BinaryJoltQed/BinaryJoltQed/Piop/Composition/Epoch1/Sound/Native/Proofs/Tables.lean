import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.Residuals
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Parity
import BinaryJoltQed.Piop.Composition.Epoch1.Sound.Native.Blocks
import BinaryJoltQed.Piop.Composition.Epoch1.Sound.Proofs.Obligations
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.NilSlotReturn
import BinaryJoltQed.Piop.Ports.Proofs.Run.UnreservedAdvice

/-!
# Native table checks with no crossing ranks

The packed control equation rules out crossing accesses. For memory and Advice,
a failed table identity selects a polynomial before the slot draw. The slot and
cycle rounds restrict it to the points used by the read and bytecode batches.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.NativeObligations

open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript
open Spec.Epoch1 (Shape Instance PlacedHeader)
open Commitment (Bundle reader)
open CrossingRegistration
open CrossingRegistration.AdmittedShape (Auxiliary)
open CrossingRegistration.ResumeCycles (localTail)
open CrossingRegistration.GroupedSlots (absentSelections)
open Router.Slots (Checked Errors)
open Obligations
open private Obligations.keep from
  BinaryJoltQed.Piop.Composition.Epoch1.Sound.Proofs.Obligations

variable {s : Shape}

section Crossing

open Constraints.Run Protocol
open Protocol.Tables (PublicRows logKRam logKBytecode ofBool)
open private MachineProof.validSelection from BinaryJoltQed.Piop.Composition.Proofs.Machine.Entries

/-- When both histories are empty the two routers read the same counts and RAM words. -/
private theorem empty_witness {t : ℕ} (w : Layout.ChunkWidths) (B : Fin t → Fin 256 → F128)
    (P : PublicRows (logKRam w) (logKBytecode w)) {cfg : Bytecode.Configuration}
    (rt : ConfiguredRoutes cfg) :
    Constraints.Run.Epoch1.routedWitness w B [] P rt = routedWitness w B [] P rt := by
  have same : Constraints.Run.Epoch1.source w B [] P cfg.zicclsm rt.straddleLoad =
      source w B [] P cfg.zicclsm rt.straddleLoad := by
    funext r u j
    cases r <;> rfl
  unfold Constraints.Run.Epoch1.routedWitness routedWitness
  rw [same]

/-- A valid fetched row fixes the Variant selector. Its crossing contribution
is the fourth coefficient of the packed zero equation. -/
private theorem crossing_clear {t : ℕ} {w : Layout.ChunkWidths}
    {P : PublicRows (logKRam w) (logKBytecode w)} {cfg : Bytecode.Configuration}
    {low : Rv64i.Word} {prog : Rv64i.Program} (valid : ValidInstance cfg t w P low prog)
    (scope : cfg.InScope = true) (B : Fin (2 ^ t) → Fin 256 → Bool) (occ : Bool)
    (one : ChunksOneHot w fun j c => (ofBool (B j c) : F128))
    (lanes : ∀ row cycle, Tables.laneResidual Encoding.theta
      (Constraints.Run.Epoch1.routedWitness w (fun j c => ofBool (B j c)) [] P
        (Router.Slots.canonicalRoutes cfg w low occ)) row cycle = 0) :
    ∀ j, crossingBit cfg B w P j = false := by
  intro j
  by_cases on : cfg.zicclsm = true
  case neg =>
    unfold crossingBit Bytecode.BytecodeRow.crossesWord
    split <;> simp [on]
  have routes : Router.Slots.canonicalRoutes cfg w low occ = laneRoute cfg w low occ := by
    unfold Router.Slots.canonicalRoutes laneRoute
    congr 1
    funext r c u h
    cases r <;> cases occ <;> rfl
  rw [empty_witness, routes] at lanes
  have hot : Machine.Run.Hot w B := hot_of_embed B w (fun _ _ => rfl) one
  obtain ⟨bound, read⟩ := bytecodeRowSelected_bytecodeIndex (R := F128) w B j
    (fun c hc => hot j c (by simp [Layout.constraintChunks, hc]))
  have hv := MachineProof.validSelection valid.encoded B [] (laneRoute cfg w low occ)
    j ⟨_, bound⟩ read (lanes 1 j)
  obtain ⟨_, bc, _, _, stored⟩ := valid.lists _ hv
  have control := canonical_crossing_control cfg
    ((Composition.Configured.inScope_iff_mask_le _).mp scope) on F128 w P low occ _ B [] j
    (hot j) ⟨⟨_, bound⟩, bc, rfl, stored⟩
  have bit (c : Fin 448) : Tables.IsBit
      (routedWitness w (fun k u => (ofBool (B k u) : F128)) [] P (laneRoute cfg w low occ) c j) := by
    rw [Tables.embed_eq_mapTable, Router.Slots.Routing.witness_map]
    exact Tables.isBit_bitHom _
  have zero := control.symm.trans (Composition.Configured.AccessProof.packedCrossing _ j bit
    (lanes 4 j))
  cases cross : crossingBit cfg B w P j
  · rfl
  · simp [crossingCorrection, on, familyCount, Rv64i.StraddleRecord.recordsAt, cross, ofBool] at zero

/-- Transport the reader's lane residuals back to the selected public rows. -/
private theorem clear_at_sheets (off : s.placement.integer = none) (aux : Auxiliary)
    (i : Instance s) (d : (Bundle s).Data)
    (nilRows : (i.frame.decodeTable d.2 .load).live ++
      (i.frame.decodeTable d.2 .store).live = [])
    (lanes : LaneResidualZero i d) (one : ChunksHold i d.2) :
    LocalChecked off aux i d (NoCrossingAccess i d.2) := by
  obtain ⟨pub, low, _, _, valid⟩ := Constraints.Run.Epoch1.selectedRowsOfFrame i.frame i.base
    i.source i.sourceProgram rfl i.baseChecks.2.2.1 i.selectedLayout i.baseChecks.2.1
  rw [low] at valid
  let r := reader i
  let B := d.2 ⟨0, Nat.two_pow_pos _⟩
  have move (t : ℕ) (w : Layout.ChunkWidths) (P : PublicRows (logKRam w) (logKBytecode w))
      (ht : t = s.logT) (hw : w = i.frame.widths) (hp : HEq P (SheetExtraction.selectedRows i))
      (cfg : Bytecode.Configuration) (hc : cfg = s.configuration) (base : Rv64i.Word)
      (hb : base = i.base.lowestAddress.toBitVec)
      (res : ∀ row cycle, Tables.laneResidual Encoding.theta
        (Constraints.Run.Epoch1.routedWitness w
          (fun j c => ofBool (B (Fin.cast (congrArg (2 ^ ·) ht) j) c)) [] P
          (Router.Slots.canonicalRoutes cfg w base ((portGeometry i.frame).occupied .load)))
          row cycle = 0) : NoCrossingAccess i d.2 := by
    subst t w cfg base
    obtain rfl := eq_of_heq hp
    exact crossing_clear valid i.scope B _ one res
  unfold LaneResidualZero at lanes
  rw [IndexedOuter.witness_eq, nilRows] at lanes
  have clear := move _ _ r.program.pub r.time.symm r.widths.symm (r.pub.trans pub.symm)
    _ r.config _ (congrArg UInt64.toBitVec r.low) lanes
  exact ⟨Obligations.keep _ fun _ _ => clear⟩

end Crossing

open Memory Router.Cycles Integer.Bridge
open Reduce.Ports (occupiedFamilies)
open Memory.Bytecode.HostComposition (errors)
open Composition.Configured.BaseResiduals (AtPoint Initial)
open private MemoryCarry.value_step from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.MemoryCarry
open private NativeSlotReturn.nil_values NativeSlotReturn.finish NativeSlotReturn.no_families
  NativeSlotReturn.checked_align from BinaryJoltQed.Piop.Composition.Proofs.Reduction.NilSlotReturn
open private CrossingRegistration.checked_step CrossingRegistration.carry_checked from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.StagedBind
open private CrossingRegistration.cycle_wire CrossingRegistration.read_input from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.OccupiedWeights
open private CrossingRegistration.cycle_data from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.CheckedOuter
open private Constraints.Run.Epoch1.adviceAt from
  BinaryJoltQed.Piop.Ports.Proofs.Run.UnreservedAdvice

section Memory

variable {a : Admitted} {f : PlacedHeader}
    {ht : f.logT = a.logT} {hr : f.logKRam = a.logKRam} {hw : f.widths = a.widths}
    (p : Native (Original.oracles f a ht) (Original.placement f a ht hr hw))
    (y : CycleResult p.host p.source.links (Original.placement f a ht hr hw))
    (d : f.Sheets)

set_option maxHeartbeats 1200000 in
/-- Retain a consequence of the bytecode input together with the read input.
The empty plan has no comparison endpoints to recover. -/
private theorem checked_returns (empty : occupiedFamilies (portGeometry f) = [])
    (S : Prop) (recover : ∀ m, CheckedPorts.BeforeCoefficients p.source y m d →
      MemoryCarry.ReadTruth p y d → S) :
    MemoryCarry.Protects p y d S := by
  have bridge : MemoryCarry.AtReturns p y d True True S := by
    refine fun _ _ _ _ _ _ _ _ before _ _ => ?_
    exact ⟨trivial, recover _ before⟩
  unfold MemoryCarry.Protects
  intro rest h
  let _ : Choreo.HasUniformChallenges (MemoryCarry.moves p).spec :=
    ⟨(MemoryCarry.moves p).uniform⟩
  let tail := BytecodeFinish.schedule p.source
  let _ : Choreo.HasUniformChallenges tail.spec := ⟨tail.uniform⟩
  let g := portGeometry f
  let rp := readPlan g
  let ports := rp.toPortPlan
  let c := readConfig p.program
  let src := (Crossings.fromRouter y.after).sources p.source.records
  let hooks := readHooks (geometry := g) p.program src
  let reads := y.reads p.program
  let target := slotTarget g y.fields
  let read := Read.Epoch1.readProtocol c (Original.bundle f) p.source.trace rp hooks
    (reads.toInput, target)
  let v := valueView (geometry := g) p.program (Original.table f a) src reads
  let attach := fun (u : Read.ConfiguredOutput c ports)
      (values : Value.ValueClaims (valueTables (geometry := g) p.program (Original.table f a)
        src)) =>
    (⟨reads, target, slotTarget_present g y.fields, u, values⟩ :
      MemoryClaims (geometry := g) p.program (Original.table f a) src)
  let value := fun u : Read.ConfiguredOutput c ports =>
    Batches.applyBatch (Value.recordProtocol _ v) (Read.ConfiguredOutput.native ports u)
      (PhaseMap.hosted .memoryValue 2)
      (fun z => BytecodeFinish.batches p.source y (attach u z.2) p.absent)
  let q := FreeM.append (Value.valueEvaluationProtocolSpec a.logT (Read.writerCount ports))
    fun _ => tail.spec
  have runs : ∀ u, (value u).Follows q := fun u =>
    ⟨tail.spec, rfl, fun z => BytecodeFinish.follows p.source y (attach u z.2) p.absent⟩
  have nilPlan : rp = [] := by
    change readPlan (portGeometry f) = []
    rw [readPlan, empty, List.map_nil]
  have nilPorts : ports = [] := congrArg Read.Epoch1.ReadPlan.toPortPlan nilPlan
  have carry : Read.CarriesThroughRounds (fun _ => True) :=
    ⟨fun _ _ _ => trivial, fun _ bad => (bad trivial).elim⟩
  have first := EpochReadChecked.checked_read c (Original.bundle f) p.source.trace rp
    hooks reads.toInput target d carry
  let later := errors (Value.valueEvaluationRoundError a.logT (Read.writerCount ports))
    (BytecodeFinish.combinedErrors p.source)
  let pending := MemoryCarry.ReadTruth p y d → S
  refine Checked.weaken (CrossingRegistration.checked_step
    (q := q) (schedule := (MemoryCarry.moves p).spec)
    read (PhaseMap.hosted .memoryRead 3) value runs h d
    (err := Read.configuredRoundError ports a.logKRam a.logT) later (MemoryCarry.cost p)
    (fun _ => rfl) (CrossingRegistration.carry_checked first pending) ?_) ?_ (fun _ _ ok => ok)
  · intro tr rd passed
    have stable : rd.2.2 = d := EpochReadChecked.read_stable c (Original.bundle f)
      p.source.trace rp hooks reads.toInput target d tr
    have point : (Read.ConfiguredOutput.native ports rd.2.1).p = reads.toInput.p :=
      readProtocol_point c (Original.bundle f) p.source.trace rp hooks (reads.toInput, target) d tr
    have valid : BadCycle.Valid (Original.placement f a ht hr hw) d := by
      intro family hf
      change family ∈ occupiedFamilies (portGeometry f) at hf
      rw [empty] at hf
      cases hf
    have bases : ∀ x, BasePoint f ((Original.placement f a ht hr hw).bit d) x := by
      intro x family hf
      rw [empty] at hf
      cases hf
    refine Checked.weaken (MemoryCarry.value_step p y d valid bases (NativeSlotReturn.finish p y d)
      bridge tr passed (runs rd.2.1)) ?_ (fun _ _ ok => ok)
    rintro ⟨values, _, _, fixed⟩
    refine ⟨⟨stable, NativeSlotReturn.nil_values c (Original.bundle f) p.source.trace ports nilPorts hooks
      rd.2.1 d ?_, trivial⟩, fixed⟩
    rw [point]
    exact values
  · rintro ⟨⟨input, _⟩, lift⟩
    exact lift input

/-- With no writers the hooks have no effect on either residual. -/
private theorem empty_read {B : OracleBundle} (c : Read.ReadConfig) (ports : Read.PortPlan)
    (nil : ports = []) (hooks : Read.PortHooks c B ports) (b : B.Data → Read.ReadBits c)
    (data : B.Data) (r : Read.ReadInput c) (m : Fin (Read.memoryReads ports) → F128)
    (input : Read.ConfiguredInputHolds c b hooks r m data) :
    Read.ConfiguredProtectionVanishesAfter c (Read.emptyHooks c B) (b data) data r.p r.r₃ ∧
    Read.ConfiguredOutputsVanishAfter c (Read.emptyHooks c B) (b data) data r.p := by
  subst ports
  have same : Read.portWrites c hooks data = Read.portWrites c (Read.emptyHooks c B) data := by
    funext k bit j
    change (∑ w : Fin 0, hooks.writeTable w data k bit j) =
      ∑ w : Fin 0, (Read.emptyHooks c B).writeTable w data k bit j
    simp
  have carried := ((Read.configuredInputHolds_iff_carried c B b [] hooks r m data).mp input).2
  unfold Read.ConfiguredProtectionVanishesAfter Read.ConfiguredOutputsVanishAfter
    Read.combinedProtectionResidual Read.portWriteResidual Read.portOutputResidual
    Read.portRamFinal at carried ⊢
  rwa [same] at carried

open MvPolynomial
open Router.Slots (bitSlot restrictSlots)
open private CycleSlice.run_checked from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.CycleSlice
open private BadCycle.carry from BinaryJoltQed.Piop.Composition.Proofs.Reduction.BadCycle
open private Composition.Configured.LinkProof.attach from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Pipeline
open private Router.Slots.eval_restrictSlots from
  BinaryJoltQed.Piop.Router.Slots.Proofs.Residuals

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

set_option maxHeartbeats 1200000 in
/-- The read and bytecode inputs refer to the same two router points. The
unreserved Advice consumer reads zero when M is enabled. -/
private theorem at_return (empty : occupiedFamilies (portGeometry f) = [])
    (q : MvPolynomial (Fin 17 ⊕ Fin a.logT) F128)
    (value : ∀ x z, AtPoint p.program (Read.emptyHooks _ (Original.bundle f))
        ((Original.oracles f a ht).trace d) d (x ∘ bitSlot) z →
      (p.program.configuration.m = true → Protocol.EvalContext.mleAt z
        (Protocol.Tables.fetch a.widths (fieldTable ((Original.oracles f a ht).trace d))
          (Memory.Bytecode.adviceRowTable p.program)) = 0) →
      eval (Sum.elim x z) q = 0) :
    MemoryCarry.Protects p y d (eval (Sum.elim (p.source.slotPoint y) y.after.output.point) q = 0) := by
  refine checked_returns p y d empty _ ?_
  intro m before truth
  have trace := Original.trace_eq f a ht hr hw p.source d
  refine value _ _ ?_ ?_
  · rw [← trace]
    have bc := Composition.Configured.BaseResiduals.bytecode (n := p.program) (o := bytecodeOccupancy f)
      (x := p.source.bytecode y m) (b := p.source.trace d) before.1
    let g := portGeometry f
    let src := (Crossings.fromRouter y.after).sources p.source.records
    let hooks := readHooks (geometry := g) p.program src
    let ports := (readPlan g).toPortPlan
    have nil : ports = [] := by
      change (readPlan (portGeometry f)).toPortPlan = []
      rw [readPlan, empty, List.map_nil]
      rfl
    have input := CrossingRegistration.read_input (readConfig p.program) (Original.bundle f)
      p.source.trace (y.reads p.program).toInput (slotTarget g y.fields) ports hooks d truth
    have carried := empty_read (B := Original.bundle f) (readConfig p.program)
      ports nil hooks p.source.trace d (y.reads p.program).toInput
      (fun _ => (slotTarget g y.fields).getD 0) input
    have bit : (y.reads p.program).toInput.p = p.source.slotPoint y ∘ bitSlot := rfl
    have cycle : (y.reads p.program).toInput.r₃ = y.after.output.point :=
      (p.source.output_points y.after.output).2.1
    rw [bit, cycle] at carried
    exact ⟨bc.1, bc.2, carried⟩
  · intro enabled
    have adv : p.program.configuration.adv = true := by
      simp only [BinaryJoltQed.Bytecode.Configuration.adv_eq, enabled, Bool.true_or]
    have zero := Constraints.Run.Epoch1.adviceAt p.program (bytecodeOccupancy f)
      (p.source.bytecode y m) (p.source.trace d) adv p.absent before.1.2.1
    rw [p.source.bytecode_cycle y m, trace] at zero
    exact zero

/-- Restrict a cycle polynomial through the checked host and its post-batch draw. -/
private theorem cycle_test (stmt : p.host.Statement) (loss : ℕ)
    (r : ConfiguredResidual p.host.phase a.logT) (deg : ∀ j, r.degreeOf (.inr j) ≤ 2)
    (budget : (∑ j, r.degreeOf (.inl j)) ≤ loss) :
    Checked (p.source.run stmt) d (r = 0)
      (fun u _ => eval (Sum.elim u.after.output.linked.links.draws u.after.output.point) r = 0)
      (cycleWeightError p.source (Ledger.nodeError loss)) := by
  let h := p.host
  let src := p.source
  have batch := CycleSlice.run_checked src r deg loss budget stmt d
  unfold CycleSource.run
  refine Checked.bind_evaluated
    (q := FreeM.append h.afterBatchSpec fun _ => OracleProtocolSpec.done)
    (cost := errors (q := OracleProtocolSpec.done) (CrossingWeight.after_error h) (fun _ => 0))
    batch ?_
  intro tr _
  let result := ((h.runWith src.checkedBatch stmt).eval d tr).2
  let out := (keyBatch h src.links).toBatch.result result.1
  let pending := eval (Sum.elim out.linked.links.draws out.point) r = 0
  refine Checked.bind_evaluated (q := OracleProtocolSpec.done) (cost := fun _ => 0)
    (BadCycle.carry (h.afterBatch out) result.2 pending (CrossingWeight.after_error h)) ?_
  exact fun _ _ => ⟨.done fun failed accepted => failed accepted.2⟩

set_option maxHeartbeats 1200000 in
/-- The link coordinates have degree zero. Only the cycle coordinates remain
after restricting the first seventeen variables to the returned slot point. -/
private theorem staged_test (stmt : p.host.Statement)
    (empty : occupiedFamilies (portGeometry f) = [])
    (q : MvPolynomial (Fin 17 ⊕ Fin a.logT) F128) (deg : ∀ j, q.degreeOf j ≤ 2)
    (value : ∀ x z, AtPoint p.program (Read.emptyHooks _ (Original.bundle f))
        ((Original.oracles f a ht).trace d) d (x ∘ bitSlot) z →
      (p.program.configuration.m = true → Protocol.EvalContext.mleAt z
        (Protocol.Tables.fetch a.widths (fieldTable ((Original.oracles f a ht).trace d))
          (Memory.Bytecode.adviceRowTable p.program)) = 0) →
      eval (Sum.elim x z) q = 0)
    {w : OracleProtocolSpec} [Choreo.HasUniformChallenges w]
    (runs : (p.source.noIntegerScript p.absent (Original.access f a) stmt).Follows w)
    (loss : ℕ) (cost : Errors w)
    (prices : ∀ e : w = FreeM.append p.source.checkedSpec (fun _ => (MemoryCarry.moves p).spec),
      (e ▸ cost : Errors (FreeM.append p.source.checkedSpec fun _ => (MemoryCarry.moves p).spec)) =
        errors (cycleWeightError p.source (Ledger.nodeError loss)) (MemoryCarry.cost p)) :
    Checked ((p.source.noIntegerScript p.absent (Original.access f a) stmt).run w runs) d
      (restrictSlots q (p.host.native.view stmt).slotPoint = 0) (fun _ _ => True) cost := by
  let _ : Choreo.HasUniformChallenges (MemoryCarry.moves p).spec := ⟨(MemoryCarry.moves p).uniform⟩
  let x := (p.host.native.view stmt).slotPoint
  obtain ⟨r, degree, budget, zero, evaluate⟩ := Composition.Configured.LinkProof.attach
    (n := linkDrawCount p.host.phase) (restrictSlots q x)
    (fun j => (Residual.degree_restrict q x j).trans (deg _))
  have first := cycle_test p d stmt loss r degree (budget.trans_le (Nat.zero_le _))
  let rest := withoutInteger p.source p.absent (Original.access f a)
  refine Checked.weaken (CrossingRegistration.checked_step
    (q := (MemoryCarry.moves p).spec) (schedule := w)
    (p.source.run stmt) p.source.checkedPhases rest (MemoryCarry.follows p) runs d
    (err := cycleWeightError p.source (Ledger.nodeError loss)) (MemoryCarry.cost p) cost prices
    first ?_) zero (fun _ _ ok => ok)
  intro tr result passed
  have kept : result.2.2 = d := CrossingRegistration.cycle_data p.source stmt d tr
  let u := result.2.1
  have wire : u.after.output.linked.statement = stmt :=
    (CrossingRegistration.cycle_wire p.source stmt d tr passed).1
  have slot : p.source.slotPoint u = x := by
    exact (p.source.output_points u.after.output).1.trans
      (congrArg (fun v => (p.host.native.view v).slotPoint) wire)
  rw [kept]
  refine Checked.weaken (at_return p u d empty q value (MemoryCarry.follows p u))
    ?_ (fun _ _ ok => ok)
  intro van
  rw [slot] at van
  exact (evaluate _ _).trans ((Router.Slots.eval_restrictSlots q x _).trans van)

end Memory

open MvPolynomial
open Router.Slots (bitSlot restrictSlots)
open Router.Slots.Virtual (configuredProtocolSpec configuredRoundError)
open GroupedSlots (Gs slots wire_configured)
open private Router.Slots.native_tracks from BinaryJoltQed.Piop.Router.Slots.Proofs.Carry

section Exchange

/-- The exit guard only adds checks, and the identity return preserves the
tracked statement. Keep the protocol abstract when projecting its output. -/
private theorem guarded_return {B : OracleBundle} {X : Type} {w : OracleProtocolSpec}
    [Choreo.HasUniformChallenges w] (name : String) (flag : Bool)
    (call : Script B B X w) (d : B.Data) (state : Prop) (post : X → Prop) (rate : Errors w)
    (tracks : Router.Slots.Tracks call d state (fun out _ => post out) rate) :
    Checked (Choreo.check name flag (call.bind fun out => Choreo.done out (OracleMap.id B)))
      d state (fun out _ => post out) (errors (q := OracleProtocolSpec.done) rate (fun _ => 0)) := by
  have cert := Router.Slots.Tracks.bind (q := OracleProtocolSpec.done)
    (k := fun out => Choreo.done out (OracleMap.id B))
    (post := fun out _ => post out) (cost := fun _ => 0) tracks
    (fun _ _ => ⟨.done fun hn ok => hn ok⟩)
  obtain ⟨tree⟩ := cert
  refine ⟨tree.weaken id ?_⟩
  intro tr accepted
  rw [Choreo.eval_check] at accepted
  exact accepted.2

set_option maxHeartbeats 1200000 in
/-- The empty-gather exit guard and identity return leave the native slot
restriction unchanged. -/
private theorem slot_test {B : OracleBundle} {domain : Router.Slots.TraceDomain}
    (routing : Router.Slots.NativeRouting domain B) (exit : VirtualOperands.ExitShape)
    (gs : List (Router.Slots.Virtual.RoutedGather B)) (empty : gs = [])
    (input : Router.Slots.Input domain) (d : B.Data)
    (q : MvPolynomial (Fin 17 ⊕ Fin domain.logT) F128) (deg : ∀ j, q.degreeOf j ≤ 2) :
    Checked (Router.Slots.Virtual.configuredProtocol domain routing exit gs input) d (q = 0)
      (fun out _ => restrictSlots q
        (Join.slotOutput (domain := domain) (exit := exit) gs out).claims.slotPoint = 0)
      (configuredRoundError exit gs) := by
  subst gs
  exact guarded_return (w := Router.Slots.routerSlotsProtocolSpec)
    "ProofShape: port exit without gathers" (decide (exit.memory = false))
    (Router.Slots.nativeProtocol domain routing input) d (q = 0)
    (fun out => restrictSlots q out.claims.slotPoint = 0) Router.Slots.routerSlotsRoundError
    (Router.Slots.native_tracks routing (fun _ => q) (fun _ j => deg (.inl j)) input d)

set_option maxHeartbeats 1200000 in
/-- At zero capacity the exchange consists of a single slot call and the
continuation on its evaluated result. -/
private theorem exchange_test {a : Admitted} {B : OracleBundle}
    {v : Reduce.Cycles.TableView a B} {w : OracleProtocolSpec} [Choreo.HasUniformChallenges w]
    (p : Placement v) (n : Memory.Bytecode.NativeConfiguration a) (c : Commitment.Closing p)
    (active : ∀ u ∈ c.first.provider, u.gathers ≠ [])
    (stop : Script B .empty Unit OracleProtocolSpec.done)
    (k : ∀ xs : Selections p.frame, SlotResult a p.frame (Gs p n c xs) → Script B .empty Unit w)
    (lo : p.frame.ranks .load = 0) (st : p.frame.ranks .store = 0)
    (d : B.Data) (later : Errors w) (q : MvPolynomial (Fin 17 ⊕ Fin a.logT) F128)
    (deg : ∀ j, q.degreeOf j ≤ 2) :
    let xs := absentSelections p.frame lo st
    let gs := Gs p n c xs
    let e := (families p.frame).exitShape
    gs = [] →
    (∀ out, Checked (k xs out) d (restrictSlots q (inputOf a p.frame gs out).slotPoint = 0)
      (fun _ _ => True) later) →
    Checked (GroupedSlots.run p n c active stop k) d (q = 0) (fun _ _ => True)
      (BudgetSlots.along (wire_configured (q := w) p n c active lo st)
        (errors (p := configuredProtocolSpec e gs) (configuredRoundError e gs) later)) := by
  intro xs gs e empty next
  have first := slot_test c.routing e gs empty c.input d q deg
  rewrite [GroupedSlots.run, dite_eq_left lo, dite_eq_left st]
  refine NativeSlotReturn.checked_align (wire_configured (q := w) p n c active lo st)
    ((slots p n c xs).bind (k xs)) d _ _ ?_
  refine Checked.bind_evaluated (k := k xs) (cost := later) first ?_
  intro tr _passed
  rw [(GroupedSlots.slots_eval p n c xs d tr).1]
  exact next _

end Exchange

variable (off : s.placement.integer = none) (aux : Auxiliary)
    (empty : NoCrossingCapacity s) (i : Instance s) (d : (Bundle s).Data)

set_option maxHeartbeats 1200000 in
include empty in
/-- Carry a polynomial chosen on the original sheets through the two router
batches. Both checks use the selected reader at the same commitment. -/
private theorem checked_test
    (q : MvPolynomial (Fin 17 ⊕ Fin (reader i).admitted.logT) F128)
    (deg : ∀ j, q.degreeOf j ≤ 2)
    (value : ∀ x z, AtPoint (reader i).program (Read.emptyHooks _ (Original.bundle i.frame))
        ((ResumeCycles.oracles i).trace d.2) d.2 (x ∘ bitSlot) z →
      ((reader i).program.configuration.m = true → Protocol.EvalContext.mleAt z
        (Protocol.Tables.fetch (reader i).admitted.widths
          (fieldTable ((ResumeCycles.oracles i).trace d.2))
          (Memory.Bytecode.adviceRowTable (reader i).program)) = 0) →
      eval (Sum.elim x z) q = 0) :
    LocalChecked off aux i d (q = 0) := by
  apply localChecked_of_exchange
  refine fun tr _ => ?_
  let result := (IndexedOuter.run off i).eval d tr
  let _ : Choreo.HasUniformChallenges (localTail i).spec := ⟨(localTail i).uniform⟩
  let route := RunSlots.routeAt i d.2
  let input := OuterBind.forward i result.2.1
  let placement := ResumeCycles.placement i
  let c := RunSlots.closing off i route input
  obtain ⟨lo, st⟩ := empty i
  let xs := absentSelections i.frame lo st
  let p := ResumeCycles.plan off i route xs
  have nil : Gs placement (reader i).program c xs = [] :=
    (GroupedSlots.bare_gathers placement (reader i).program c lo st).trans rfl
  rw [CompressedBudget.neither i aux off route input lo st]
  refine exchange_test (w := (localTail i).spec) placement (reader i).program c
    (GroupedSlots.active_of_absent placement c (congrArg Option.isSome off)) (ResumeCycles.stop i)
    (ResumeCycles.run off i route) lo st d.2 (CompressedBudget.cycleRate i aux) q deg nil ?_
  intro out
  let stmt := ResumeCycles.statement off i route xs out
  have checked := staged_test p d.2 stmt (NativeSlotReturn.no_families i lo st) q deg value
    (w := (localTail i).spec) (ResumeCycles.follows off i route xs out)
    (Ledger.phaseLoss (AdmittedShape.replay i aux).linkGroups)
    (CompressedBudget.cycleRate i aux) (fun _ => CompressedBudget.staged i aux off route xs)
  have point : p.host.native.view stmt = inputOf (reader i).admitted i.frame
      (Gs placement (reader i).program c xs) out := ResumeCycles.input_eq off i route xs out
  rw [point] at checked
  exact checked

section Extraction

open Constraints.Run.Epoch1 (OutputsAgree ProtectionHolds)
open Protocol.Tables (PublicRows logKRam logKBytecode ofBool)
open private Read.twoPart_empty Read.twoPart_add_scaled from
  BinaryJoltQed.Piop.Memory.Read.Proofs.Meaning
open private Router.Slots.mleAt_eq_eval from BinaryJoltQed.Piop.Router.Slots.Proofs.Relation
open private Memory.Bytecode.mle_bits from BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Language
open private Reduce.Ports.renamed_degree from BinaryJoltQed.Piop.Reduce.Ports.Proofs.ZicclsmDecode

set_option maxHeartbeats 1200000 in
/-- No port writes occur in an empty plan, so the combined protection check
is exactly the native one and the RAM history has no extra increments. -/
private theorem initial_memory {a : Admitted} {B : OracleBundle}
    (n : Memory.Bytecode.NativeConfiguration a) (b : BitTable a) (data : B.Data)
    (h : Initial n (Read.emptyHooks _ B) b data) :
    OutputsAgree a.widths (fieldTable b) [] n.pub ∧
      ProtectionHolds a.widths (fieldTable b) [] n.pub a.protectedWords := by
  have writes (k bit j) : Read.portWrites (readConfig n) (Read.emptyHooks _ B) data k bit j = 0 := by
    change (∑ w : Fin 0, (Read.emptyHooks (readConfig n) B).writeTable w data k bit j) = 0
    simp
  have protect := h.2.2.1
  simp only [Read.ConfiguredProtectionVanishesAfter, Read.combinedProtectionResidual,
    Read.portWriteResidual, Read.twoPart_add_scaled, Read.twoPart_empty, writes, mul_zero,
    add_zero] at protect
  have output := (Read.configuredOutputs_vanish_initially_iff (readConfig n) B []
    (Read.emptyHooks _ B) b data).mp h.2.2.2
  refine ⟨?_, fun bit j => protect ⟨0, Nat.two_pow_pos _⟩ bit j, ?_⟩
  · intro k bit
    have result := output k bit
    have history : Read.portRamFinal (readConfig n) (Read.emptyHooks _ B) b data k bit =
        Constraints.Run.Epoch1.ramFinal a.widths (fieldTable b) [] n.pub k bit :=
      congrArg (fun z => Protocol.Tables.ramFinal a.widths (fieldTable b) n.pub k bit + z)
        (Finset.sum_congr rfl fun j _ => writes k bit j)
    rw [history] at result
    exact result
  · intro k bit j
    exact mul_zero _

include empty in
/-- Pull both memory identities back along the reader's time and width equalities. -/
private theorem checked_io : LocalChecked off aux i d (NativeMemoryHolds i d.2) := by
  let r := reader i
  let b := (ResumeCycles.oracles i).trace d.2
  obtain ⟨q, deg, zero, value⟩ := Composition.Configured.BaseResiduals.test r.program
    (Read.emptyHooks _ (Original.bundle i.frame)) b d.2
  refine LocalChecked.mono off aux i d ?_ (checked_test off aux empty i d q
    (fun j => (deg j).trans one_le_two) (fun x z h _ => value x z h))
  intro vanish
  have io := initial_memory (B := Original.bundle i.frame) r.program b d.2 (zero.mp vanish)
  rw [r.protection] at io
  have move (t : ℕ) (w : Protocol.Layout.ChunkWidths)
      (P : PublicRows (logKRam w) (logKBytecode w))
      (ht : t = s.logT) (hw : w = i.frame.widths) (hp : HEq P (SheetExtraction.selectedRows i)) :
      let bits := fun (j : Fin (2 ^ t)) c =>
        (ofBool (d.2 ⟨0, Nat.two_pow_pos _⟩ (Fin.cast (congrArg (2 ^ ·) ht) j) c) : F128)
      OutputsAgree w bits [] P ∧ ProtectionHolds w bits [] P i.base.protectedWords →
        NativeMemoryHolds i d.2 := by
    subst t w
    obtain rfl := eq_of_heq hp
    exact id
  have pub : HEq (SheetExtraction.selectedRows i) i.base.pub :=
    cast_heq (congrArg₂ PublicRows i.selectedLayout.2.2.1.symm i.selectedLayout.2.2.2.symm) _
  exact move _ _ r.program.pub r.time.symm r.widths.symm (r.pub.trans pub.symm) io

include empty in
/-- Lift the Advice fetch table into the cycle variables. A zero polynomial
vanishes on every Boolean cycle, including the first and last. -/
private theorem checked_advice : LocalChecked off aux i d (UnreservedAdviceHolds i d.2) := by
  let r := reader i
  let b := (ResumeCycles.oracles i).trace d.2
  let f := Protocol.Tables.fetch r.admitted.widths (fieldTable b)
    (Memory.Bytecode.adviceRowTable r.program)
  let q : MvPolynomial (Fin 17 ⊕ Fin r.admitted.logT) F128 :=
    rename Sum.inr (MLE fun j => f (finFunctionFinEquiv j))
  have deg : ∀ j, q.degreeOf j ≤ 2 := by
    intro j
    exact (Reduce.Ports.renamed_degree Sum.inr_injective
      (MLE fun u => f (finFunctionFinEquiv u)) (fun _ => 1) (MLE_degreeOf _) j).trans one_le_two
  have evaluate (x : Fin 17 → F128) (z : Fin r.admitted.logT → F128) :
      eval (Sum.elim x z) q = Protocol.EvalContext.mleAt z f := by
    unfold q
    rw [eval_rename, Sum.elim_comp_inr, ← Router.Slots.mleAt_eq_eval]
    simp only [Equiv.apply_symm_apply]
  by_cases enabled : r.program.configuration.m = true
  · refine LocalChecked.mono off aux i d ?_ (checked_test off aux empty i d q deg
      (fun x z _ adv => (evaluate x z).trans (adv enabled)))
    intro vanish _
    have pub : HEq (SheetExtraction.selectedRows i) i.base.pub :=
      cast_heq (congrArg₂ PublicRows i.selectedLayout.2.2.1.symm i.selectedLayout.2.2.2.symm) _
    refine ⟨r.admitted, r.program, r.time.symm, r.widths.symm, r.config, r.pub.trans pub.symm, ?_⟩
    refine fun j => ?_
    change f j = 0
    rw [← Memory.Bytecode.mle_bits j f, ← evaluate (fun _ => 0), vanish, map_zero]
  · have disabled : UnreservedAdviceHolds i d.2 := by
      intro on
      exact False.elim (enabled ((congrArg (fun cfg => cfg.m) r.config).trans on))
    exact ⟨Obligations.keep _ fun _ _ => disabled⟩

end Extraction

end BinaryJoltQed.Piop.Composition.Epoch1.NativeObligations
