import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.Residuals
import BinaryJoltQed.Piop.Composition.Epoch1.Sound.Native.Blocks
import BinaryJoltQed.Piop.Composition.Epoch1.Sound.Proofs.Obligations
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.NilSlotReturn

/-!
# Chunk and bytecode checks on the native exchange

Fix the sheets before choosing a failed equation. The bytecode batch checks the entry
residual at the low slot coordinates and the mirrors of the bytecode digits. The final
opening supplies the other mirrors. The read rounds remove the RAM address coordinates,
leaving a polynomial in the slot and cycle points. Its individual degrees fit the two
router batches.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.NativeObligations

open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript MvPolynomial
open Spec.Epoch1 (Instance Shape PlacedHeader)
open Integer.Bridge (JoinHost)
open Memory
open Memory.Bytecode.HostComposition (errors)
open Router.Slots (Checked restrictSlots)
open CrossingRegistration
open CrossingRegistration.AdmittedShape (Auxiliary)
open Commitment (reader Bundle)
open Obligations

open private Configured.ram_digit Configured.pos_digit from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Mirror
open private Read.sliceVanishes_nil Read.sliceVanishes_full Read.degreeOf_fixedMirror
  Read.eval_fixedMirror from BinaryJoltQed.Piop.Memory.Read.Proofs.Mirrors
open private BytecodeFinish.rows from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.BytecodeFinish
open private RecordValueChecked.unpack from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.RecordValueChecked
open private CrossingRegistration.checked_step from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.StagedBind
open private BadCycle.carry from BinaryJoltQed.Piop.Composition.Proofs.Reduction.BadCycle
open private CycleSlice.run_checked from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.CycleSlice
open private Configured.LinkProof.attach from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Pipeline
open private Router.Slots.eval_restrictSlots Router.Slots.bitSlot_injective from
  BinaryJoltQed.Piop.Router.Slots.Proofs.Residuals
open private Router.Slots.native_tracks from BinaryJoltQed.Piop.Router.Slots.Proofs.Carry
open private NativeSlotReturn.checked_align from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.NilSlotReturn
open private CrossingRegistration.cycle_data from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.CheckedOuter

variable {a : Admitted}

section Memory

open Protocol.EvalContext Reduce.Cycles
open Router.Slots (posChunk posChunk_width posSlot posMirrorResidual)

variable {f : PlacedHeader}
    {ht : f.logT = a.logT} {hr : f.logKRam = a.logKRam} {hw : f.widths = a.widths}
    {host : JoinHost a (Original.oracles f a ht)}
    (s : CycleSource host (Original.placement f a ht hr hw))
    (y : CycleResult host s.links (Original.placement f a ht hr hw))
    (d : f.Sheets)

set_option maxHeartbeats 800000 in
private theorem sampled_mirrors
    (m : MemoryClaims (geometry := portGeometry f) s.native (Original.table f a)
      ((Crossings.fromRouter y.after).sources s.records))
    (before : CheckedPorts.BeforeCoefficients s y m d)
    (kept : BytecodeFinish.Retained s y m d) :
    let r := Read.ConfiguredOutput.native (readPlan (portGeometry f)).toPortPlan m.read
    Configured.MirrorCarry (s.trace d) (s.slotPoint y) (host.cyclePoint y.after.output)
      (List.ofFn (Fin.append r.aRam r.r₄)) := by
  intro r
  obtain ⟨out, _, evidence, _⟩ := kept.2
  have mirrors := evidence.2
  rw [BytecodeFinish.rows s y d] at mirrors
  constructor
  · intro c hi hw'
    split
    next lo =>
      rw [Read.sliceVanishes_nil _ _ (Read.degreeOf_fixedMirror _ _)]
      have hz := before.1.2.2 c ⟨lo, hw'⟩
      rw [Bytecode.mirrorResidualAtCycle, aeval_eq_bind₁] at hz
      exact hz
    next lo =>
      let base := s.nativeInput y m out.address
      have ram := Configured.ram_digit base c (le_of_not_gt lo) hi
      have same : pointOf base.aRam = r.aRam := RecordValueChecked.unpack r.aRam
      rw [List.ofFn_fin_append, Read.sliceVanishes_full _ _ _ (digitPoint base c)
        (fun j => by rw [List.length_append, List.length_ofFn]
                     exact (ram j).1.trans_le (Nat.le_add_right _ _))
        (fun j => by
          rw [(ram j).2, same, List.getD_eq_getElem?_getD,
            List.getElem?_append_left (by rw [List.length_ofFn]; exact (ram j).1)]
          have lt : (a.widths.ram.take (c.val - a.widths.bytecode.length)).sum +
              j.val < (readConfig s.native).logKRam := (ram j).1
          simp [coord, lt, (ram j).1]
          rfl),
        Read.eval_fixedMirror]
      have hz := mirrors c hw'
      rw [show pointOf (s.nativeInput y m out.address).r₃ = host.cyclePoint y.after.output from
        RecordValueChecked.unpack _] at hz
      exact hz
  · intro digit
    have hz := mirrors (posChunk a.widths digit) (by
      unfold digitWidth
      rw [posChunk_width]
      decide)
    rw [Configured.pos_digit] at hz
    simp only [CycleSource.nativeInput, RecordValueChecked.unpack] at hz
    rw [posMirrorResidual, eval_rename]
    have point : Sum.elim (s.slotPoint y) (host.cyclePoint y.after.output) ∘
        Sum.elim Sum.inr (fun h => Sum.inl (posSlot digit
          (Fin.cast (posChunk_width a.widths digit) h))) =
        Sum.elim (host.cyclePoint y.after.output) (fun h => s.slotPoint y (posSlot digit
          (Fin.cast (posChunk_width a.widths digit) h))) := by
      funext i
      cases i <;> rfl
    rw [point]
    exact hz

private theorem carry_and {P : List F128 → Prop} (h : Read.CarriesThroughRounds P) (Q : Prop) :
    Read.CarriesThroughRounds (fun xs => P xs ∧ Q) := by
  constructor
  · exact fun xs ok r => ⟨h.keep xs ok.1 r, ok.2⟩
  · intro xs bad
    by_cases fixed : Q
    · simpa only [fixed, and_true] using h.bound xs (fun hp => bad ⟨hp, fixed⟩)
    · simp [fixed]

variable (p : Native (Original.oracles f a ht) (Original.placement f a ht hr hw))

set_option maxHeartbeats 1200000 in
private theorem memory_checks
    (z : CycleResult p.host p.source.links (Original.placement f a ht hr hw)) :
    MemoryCarry.Protects p z d
      (Configured.RouterMirrors (p.source.trace d) (p.source.slotPoint z)
        (p.host.cyclePoint z.after.output) ∧
       Bytecode.configuredHaltCheck a p.program = true ∧
       Bytecode.entryResidualAt a (p.source.trace d)
         (p.source.slotPoint z ∘ Router.Slots.bitSlot) = 0) := by
  unfold MemoryCarry.Protects
  intro rest h
  let s := p.source
  let off := p.absent
  let _ : Choreo.HasUniformChallenges (MemoryCarry.moves p).spec :=
    ⟨(MemoryCarry.moves p).uniform⟩
  let tail := BytecodeFinish.schedule s
  let _ : Choreo.HasUniformChallenges tail.spec := ⟨tail.uniform⟩
  let g := portGeometry f
  let plan := (readPlan g).toPortPlan
  let sources := (Crossings.fromRouter z.after).sources s.records
  let reads := z.reads s.native
  let target := slotTarget g z.fields
  let hooks := readHooks (geometry := g) s.native sources
  let read := Read.Epoch1.readProtocol (readConfig s.native) (Original.bundle f) s.trace
    (readPlan g) hooks (reads.toInput, target)
  let view := valueView (geometry := g) s.native (Original.table f a) sources reads
  let value := fun u : Read.ConfiguredOutput (readConfig s.native) plan =>
    Value.recordProtocol _ view (Read.ConfiguredOutput.native plan u)
  let claim := fun (u : Read.ConfiguredOutput (readConfig s.native) plan)
      (v : Read.ReadOutput (readConfig s.native) ×
        Value.ValueClaims (valueTables (geometry := g) s.native (Original.table f a) sources)) =>
    (⟨reads, target, slotTarget_present g z.fields, u, v.2⟩ :
      MemoryClaims (geometry := g) s.native (Original.table f a) sources)
  let after := fun u => Batches.step (value u) (PhaseMap.hosted .memoryValue 2)
    (fun v => BytecodeFinish.batches s z (claim u v) off)
  let q := FreeM.append (Value.valueEvaluationProtocolSpec a.logT
    (Read.writerCount plan)) fun _ => tail.spec
  have runs : ∀ u, (after u).Follows q := fun u =>
    ⟨tail.spec, rfl, fun v => BytecodeFinish.follows s z (claim u v) off⟩
  let readCost := Read.configuredRoundError plan a.logKRam a.logT
  let valueCost := Value.valueEvaluationRoundError a.logT (Read.writerCount plan)
  let lastCost := BytecodeFinish.combinedErrors s

  let x := s.slotPoint z
  let t := p.host.cyclePoint z.after.output
  let fixed := Bytecode.configuredHaltCheck a p.program = true ∧
    Bytecode.entryResidualAt a (s.trace d) (x ∘ Router.Slots.bitSlot) = 0
  let atRead := fun u : Read.ConfiguredOutput (readConfig s.native) plan =>
    let r := Read.ConfiguredOutput.native plan u
    Configured.MirrorCarry (s.trace d) x t (List.ofFn (Fin.append r.aRam r.r₄)) ∧ fixed
  have first := EpochReadChecked.checked_restriction (readConfig s.native) (Original.bundle f)
    s.trace (readPlan g) hooks reads.toInput target d
    (carry_and (Configured.mirror_carry (s.trace d) x t) fixed)
  refine CrossingRegistration.checked_step (q := q) (schedule := (MemoryCarry.moves p).spec)
    read (PhaseMap.hosted .memoryRead 3) after runs h d
    (mid := fun u _ => atRead u) (err := readCost)
    (errors valueCost lastCost) (MemoryCarry.cost p) (fun _ => rfl) first ?_
  intro trRead rd _readOk
  have kept : rd.2.2 = d := EpochReadChecked.read_stable (readConfig s.native)
    (Original.bundle f) s.trace (readPlan g) hooks reads.toInput target d trRead
  let r := Read.ConfiguredOutput.native plan rd.2.1
  have carry := RecordValueChecked.checked_carry g s.native (Original.table f a)
    sources reads r rd.2.2 (atRead rd.2.1)
  refine CrossingRegistration.checked_step (q := tail.spec) (schedule := q)
    (value rd.2.1) (PhaseMap.hosted .memoryValue 2)
    (fun v => BytecodeFinish.batches s z (claim rd.2.1 v) off)
    (fun v => BytecodeFinish.follows s z (claim rd.2.1 v) off)
    (runs rd.2.1) rd.2.2 (mid := fun _ _ => atRead rd.2.1)
    (err := valueCost) lastCost (errors valueCost lastCost) (fun _ => rfl) carry ?_
  intro trValue vals _valueOk
  have same : vals.2.2 = d := (RecordValueChecked.kept _ view r rd.2.2 trValue).2.trans kept
  rw [same]
  let m := claim rd.2.1 vals.2.1
  refine Checked.weaken (BytecodeFinish.checked_bytecode_finish s z m off d) ?_ (fun _ _ ok => ok)
  rintro ⟨before, packet⟩
  exact ⟨sampled_mirrors s z d m before packet,
    Configured.BaseResiduals.bytecode (x := s.bytecode z m) (b := s.trace d) before.1⟩

end Memory

section Router

open Router.Cycles hiding configuredProtocolSpec configuredRoundError
open Memory.Bytecode (configuredHaltCheck entryResidualAt)

set_option maxHeartbeats 1000000 in
private theorem cycle_check {o : ConfiguredOracles a} {v : Reduce.Cycles.TableView a o.bundle}
    {p : Placement v} {host : JoinHost a o} (s : CycleSource host p)
    (stmt : host.Statement) (d : o.bundle.Data) (loss : ℕ)
    (q : MvPolynomial (Fin 17 ⊕ Fin a.logT) F128) (deg : ∀ i, q.degreeOf i ≤ 2) :
    Checked (s.run stmt) d (restrictSlots q (host.native.view stmt).slotPoint = 0)
      (fun y _ => eval (Sum.elim (s.slotPoint y) (host.cyclePoint y.after.output)) q = 0)
      (cycleWeightError s (Ledger.nodeError loss)) := by
  let x := (host.native.view stmt).slotPoint
  obtain ⟨r, dr, budget, zero, value⟩ := Configured.LinkProof.attach
    (n := linkDrawCount host.phase) (restrictSlots q x)
    (fun j => (Residual.degree_restrict q x j).trans (deg (.inr j)))
  have batch := CycleSlice.run_checked s r dr loss (budget.trans_le (Nat.zero_le _)) stmt d
  unfold CycleSource.run
  refine Checked.bind_evaluated
    (q := FreeM.append host.afterBatchSpec fun _ => OracleProtocolSpec.done)
    (cost := errors (q := OracleProtocolSpec.done) (CrossingWeight.after_error host) (fun _ => 0))
    (batch.weaken zero (fun _ _ h => h)) ?_
  intro tr _
  let result := ((host.runWith s.checkedBatch stmt).eval d tr).2
  let out := (keyBatch host s.links).toBatch.result result.1
  obtain ⟨_, linked, _, _, same, _, link, _⟩ := s.runWith_shape stmt d tr
  have input : out.linked.statement = stmt :=
    (congrArg (fun l : LinkedStatement host.Statement host.phase => l.statement) link).trans same
  have slot : host.native.batch.outputSlotPoint (host.nativeOut out) = x :=
    (s.output_points out).1.trans (congrArg (fun u => (host.native.view u).slotPoint) input)
  let pending := eval (Sum.elim out.linked.links.draws out.point) r = 0
  refine Checked.bind_evaluated (q := OracleProtocolSpec.done) (cost := fun _ => 0)
    (BadCycle.carry (host.afterBatch out) result.2 pending (CrossingWeight.after_error host)) ?_
  intro u _
  refine ⟨.done fun failed accepted => failed ?_⟩
  unfold pending
  rw [value, Router.Slots.eval_restrictSlots, ← slot, ← (s.output_points out).2.1]
  exact accepted.2

variable {s : Shape} (off : s.placement.integer = none) (aux : Auxiliary) (i : Instance s)
    (route : UnreservedVerifier.Route) (d : i.frame.Sheets)
    (q : MvPolynomial (Fin 17 ⊕ Fin (reader i).admitted.logT) F128)
    (deg : ∀ j, q.degreeOf j ≤ 2)
    (vanish : ∀ x t,
      Configured.RouterMirrors ((ResumeCycles.oracles i).trace d) x t →
      configuredHaltCheck (reader i).admitted (reader i).program = true →
      entryResidualAt (reader i).admitted ((ResumeCycles.oracles i).trace d)
        (x ∘ Router.Slots.bitSlot) = 0 → eval (Sum.elim x t) q = 0)

set_option maxHeartbeats 1200000 in
include deg vanish in
private theorem resume_check (xs : Selections i.frame) (out : ResumeCycles.Result off i route xs) :
    let p := ResumeCycles.plan off i route xs
    let stmt := ResumeCycles.statement off i route xs out
    let tail := ResumeCycles.localTail i
    @Checked (Original.bundle i.frame) .empty Unit tail.spec ⟨tail.uniform⟩
      (ResumeCycles.run off i route xs out) d
      (restrictSlots q (p.host.native.view stmt).slotPoint = 0)
      (fun _ _ => True) (CompressedBudget.cycleRate i aux) := by
  intro p stmt tail
  let _ : Choreo.HasUniformChallenges tail.spec := ⟨tail.uniform⟩
  let _ : Choreo.HasUniformChallenges (MemoryCarry.moves p).spec :=
    ⟨(MemoryCarry.moves p).uniform⟩
  let rest := withoutInteger p.source p.absent (Original.access i.frame (reader i).admitted)
  have first := cycle_check p.source stmt d
    (Ledger.phaseLoss (AdmittedShape.replay i aux).linkGroups) q deg
  refine CrossingRegistration.checked_step (q := (MemoryCarry.moves p).spec) (schedule := tail.spec)
    (p.source.run stmt) p.source.checkedPhases rest (MemoryCarry.follows p)
    (ResumeCycles.follows off i route xs out) d
    (err := cycleWeightError p.source
      (Ledger.nodeError (Ledger.phaseLoss (AdmittedShape.replay i aux).linkGroups)))
    (MemoryCarry.cost p) (CompressedBudget.cycleRate i aux)
    (fun _ => CompressedBudget.staged i aux off route xs) first ?_
  intro tr r _
  have kept : r.2.2 = d := CrossingRegistration.cycle_data p.source stmt d tr
  rw [kept]
  refine Checked.weaken (memory_checks d p r.2.1 (MemoryCarry.follows p r.2.1)) ?_
    (fun _ _ ok => ok)
  rintro ⟨mirrors, halt, entry⟩
  have trace := Original.trace_eq i.frame (reader i).admitted (reader i).time
    (reader i).ram (reader i).widths p.source d
  rw [trace] at mirrors entry
  exact vanish _ _ mirrors halt entry

open Router.Slots.Virtual (RoutedGather configuredProtocolSpec configuredRoundError)
open GroupedSlots (Gs slots absentSelections wire_configured)

-- Keep the transcript abstract through the exit guard and the identity return.
private theorem checked_return {B : OracleBundle} {X : Type} {wire : OracleProtocolSpec}
    [Choreo.HasUniformChallenges wire] (name : String) (flag : Bool)
    (call : Script B B X wire) (data : B.Data) (root : Prop)
    (post : X → B.Data → Prop) (rate : Router.Slots.Errors wire)
    (first : Router.Slots.Tracks call data root post rate) :
    Checked (Choreo.check name flag (call.bind fun out => Choreo.done out (OracleMap.id B)))
      data root post (errors (q := OracleProtocolSpec.done) rate (fun _ => 0)) := by
  have body := Router.Slots.Tracks.bind (q := OracleProtocolSpec.done)
    (k := fun out : X => Choreo.done out (OracleMap.id B)) (post := post) (cost := fun _ => 0)
    first (fun _ _ => ⟨.done fun bad ok => bad ok⟩)
  obtain ⟨tree⟩ := body
  refine ⟨tree.weaken id ?_⟩
  intro tr ok
  rw [Choreo.eval_check] at ok
  exact ok.2

set_option maxHeartbeats 800000 in
private theorem slot_check {B : OracleBundle} (f : PlacedHeader)
    (routing : Router.Slots.NativeRouting ⟨a.logT⟩ B)
    (input : Router.Slots.Input ⟨a.logT⟩) (data : B.Data)
    (gs : List (RoutedGather B)) (empty : gs = [])
    (poly : MvPolynomial (Fin 17 ⊕ Fin a.logT) F128) (bound : ∀ j, poly.degreeOf j ≤ 2) :
    Checked (Router.Slots.Virtual.configuredProtocol ⟨a.logT⟩ routing (families f).exitShape
      gs input) data (poly = 0)
      (fun out _ => restrictSlots poly (inputOf a f gs out).slotPoint = 0)
      (configuredRoundError (families f).exitShape gs) := by
  subst gs
  exact checked_return (wire := Router.Slots.routerSlotsProtocolSpec)
    "ProofShape: port exit without gathers" (decide ((families f).exitShape.memory = false))
    (Router.Slots.nativeProtocol ⟨a.logT⟩ routing input) data (poly = 0)
    (fun out _ => restrictSlots poly out.claims.slotPoint = 0) Router.Slots.routerSlotsRoundError
    (Router.Slots.native_tracks routing (fun _ => poly) (fun _ j => bound (.inl j)) input data)

set_option maxHeartbeats 800000 in
private theorem bind_slots {B : OracleBundle} {v : Reduce.Cycles.TableView a B}
    {tail : OracleProtocolSpec} [Choreo.HasUniformChallenges tail]
    (p : Placement v) (n : Bytecode.NativeConfiguration a) (c : Commitment.Closing p)
    (active : ∀ u ∈ c.first.provider, u.gathers ≠ [])
    (stop : Script B .empty Unit OracleProtocolSpec.done)
    (k : ∀ xs : Selections p.frame, SlotResult a p.frame (Gs p n c xs) → Script B .empty Unit tail)
    (lo : p.frame.ranks .load = 0) (store : p.frame.ranks .store = 0)
    (data : B.Data) (later : Router.Slots.Errors tail)
    (poly : MvPolynomial (Fin 17 ⊕ Fin a.logT) F128) (bound : ∀ j, poly.degreeOf j ≤ 2) :
    let xs := absentSelections p.frame lo store
    let gs := Gs p n c xs
    let e := (families p.frame).exitShape
    gs = [] →
    (∀ out, Checked (k xs out) data (restrictSlots poly (inputOf a p.frame gs out).slotPoint = 0)
      (fun _ _ => True) later) →
    Checked (GroupedSlots.run p n c active stop k) data (poly = 0) (fun _ _ => True)
      (BudgetSlots.along (wire_configured (q := tail) p n c active lo store)
        (errors (p := configuredProtocolSpec e gs) (configuredRoundError e gs) later)) := by
  intro xs gs e empty next
  have first : Checked (slots p n c xs) data (poly = 0)
      (fun out _ => restrictSlots poly (inputOf a p.frame gs out).slotPoint = 0)
      (configuredRoundError e gs) :=
    slot_check (a := a) p.frame c.routing c.input data gs empty poly bound
  rewrite [GroupedSlots.run, dite_eq_left lo, dite_eq_left store]
  refine NativeSlotReturn.checked_align (wire_configured (q := tail) p n c active lo store)
    ((slots p n c xs).bind (k xs)) data _ _ ?_
  refine Checked.bind_evaluated (k := k xs) (cost := later) first ?_
  intro tr _
  rw [(GroupedSlots.slots_eval p n c xs data tr).1]
  exact next _

set_option maxHeartbeats 1200000 in
include deg vanish in
private theorem exchange_check (empty : NoCrossingCapacity s) (input : RunSlots.Input i) :
    @Checked (Original.bundle i.frame) .empty Unit (RunSlots.exchangeWire i)
      (@GroupedSlots.wireUniform i.frame (ResumeCycles.localTail i).spec
        ⟨(ResumeCycles.localTail i).uniform⟩)
      (RunSlots.exchange off i route input) d (q = 0)
      (fun _ _ => True) (CompressedBudget.exchangeRate i aux) := by
  let tail := ResumeCycles.localTail i
  let _ : Choreo.HasUniformChallenges tail.spec := ⟨tail.uniform⟩
  obtain ⟨l, st⟩ := empty i
  let p := ResumeCycles.placement i
  let c := RunSlots.closing off i route input
  let xs := GroupedSlots.absentSelections i.frame l st
  have nil : Gs p (reader i).program c xs = [] :=
    (GroupedSlots.bare_gathers p (reader i).program c l st).trans rfl
  rw [CompressedBudget.neither i aux off route input l st]
  refine bind_slots (tail := tail.spec) p (reader i).program c
    (GroupedSlots.active_of_absent p c (congrArg Option.isSome off)) (ResumeCycles.stop i)
    (ResumeCycles.run off i route) l st d (CompressedBudget.cycleRate i aux) q deg nil ?_
  intro out
  have child := resume_check off aux i route d q deg vanish xs out
  have point := congrArg (fun v : Router.Cycles.Input (reader i).admitted =>
    restrictSlots q v.slotPoint) (ResumeCycles.input_eq off i route xs out)
  exact Checked.weaken child (fun h => point.symm.trans h) (fun _ _ h => h)

end Router

open Memory.Bytecode (configuredHaltCheck entryResidualAt)

private theorem batch_polynomial (n : Bytecode.NativeConfiguration a) (b : BitTable a) :
    ∃ q : MvPolynomial (Fin 17 ⊕ Fin a.logT) F128, (∀ j, q.degreeOf j ≤ 2) ∧
      (q = 0 → Protocol.ChunksOneHot a.widths (fieldTable b) ∧
        Protocol.EntryPc a.widths (fieldTable b) n.pub ∧
        Constraints.Run.FinalRowHalts n.configuration a.widths n.pub a.statement.panic) ∧
      ∀ x t, Configured.RouterMirrors b x t → configuredHaltCheck a n = true →
        entryResidualAt a b (x ∘ Router.Slots.bitSlot) = 0 → eval (Sum.elim x t) q = 0 := by
  by_cases hot : Protocol.ChunksOneHot a.widths (fieldTable b)
  case neg =>
    obtain ⟨q, ne, deg, vanish⟩ := Configured.failed_hot_residual b hot
    exact ⟨q, deg, fun h => (ne h).elim, fun x t ok _ _ => vanish x t ok⟩
  by_cases halt : configuredHaltCheck a n = true
  case neg =>
    exact ⟨1, fun _ => by simp, fun h => (one_ne_zero h).elim, fun _ _ _ h => (halt h).elim⟩
  let f := fun i : Fin (2 ^ 6) =>
    Protocol.Tables.pc a.widths (fieldTable b) a.pub i ⟨0, Nat.two_pow_pos _⟩ -
      Protocol.Tables.wordBit a.pub.entry i
  obtain ⟨q, deg, value⟩ := Configured.BaseResiduals.bit_polynomial (t := a.logT) f
  refine ⟨q, fun j => (deg j).trans (by cases j <;> simp), ?_,
    fun x t _ _ entry => (value x t).trans entry⟩
  intro zero
  refine ⟨hot, Bytecode.configured_entries_of_residuals a n b halt ?_⟩
  intro bit
  let point := Protocol.bits bit (R := F128)
  let x := Function.extend Router.Slots.bitSlot point (fun _ => 0)
  have proj : x ∘ Router.Slots.bitSlot = point :=
    funext (Router.Slots.bitSlot_injective.extend_apply point (fun _ => 0))
  have h := value x 0
  rw [proj, zero, map_zero] at h
  exact h.symm

private theorem reindex_batches (n : Bytecode.NativeConfiguration a)
    {t : ℕ} {w : Protocol.Layout.ChunkWidths}
    {P : Protocol.Tables.PublicRows (Protocol.Tables.logKRam w) (Protocol.Tables.logKBytecode w)}
    (time : t = a.logT) (widths : w = a.widths) (rows : HEq n.pub P)
    (B : Fin (2 ^ t) → Fin 256 → Bool) :
    let b : BitTable a := fun j => B (Fin.cast (congrArg (2 ^ ·) time.symm) j)
    let bits := fun j c => (Protocol.Tables.ofBool (B j c) : F128)
    Protocol.ChunksOneHot a.widths (fieldTable b) ∧
      Protocol.EntryPc a.widths (fieldTable b) n.pub ∧
      Constraints.Run.FinalRowHalts n.configuration a.widths n.pub a.statement.panic →
    Protocol.ChunksOneHot w bits ∧ Protocol.EntryPc w bits P ∧
      Constraints.Run.FinalRowHalts n.configuration w P a.statement.panic := by
  subst t w
  obtain rfl := eq_of_heq rows
  exact id

set_option maxHeartbeats 1000000 in
private theorem checked_batches {s : Shape} (off : s.placement.integer = none) (aux : Auxiliary)
    (empty : NoCrossingCapacity s) (i : Instance s) (d : (Bundle s).Data) :
    LocalChecked off aux i d (ChunksHold i d.2 ∧ BytecodeHolds i d.2) := by
  let r := reader i
  obtain ⟨q, deg, recover, vanish⟩ := batch_polynomial r.program ((ResumeCycles.oracles i).trace d.2)
  refine LocalChecked.mono off aux i d (A := q = 0) ?_
    (localChecked_of_exchange off aux i d (fun _ _ =>
      exchange_check off aux i (RunSlots.routeAt i d.2) d.2 q deg vanish empty _))
  intro zero
  have rows : HEq r.program.pub (SheetExtraction.selectedRows i) :=
    r.pub.trans (cast_heq (congrArg₂ Protocol.Tables.PublicRows i.selectedLayout.2.2.1.symm
      i.selectedLayout.2.2.2.symm) i.base.pub).symm
  obtain ⟨hot, entry, halt⟩ := reindex_batches r.program r.time r.widths rows
    (d.2 ⟨0, Nat.two_pow_pos _⟩) (recover zero)
  rw [r.config, r.panic] at halt
  obtain ⟨_, k, final, valid⟩ := halt
  refine ⟨hot, entry, ?_⟩
  intro j hj
  obtain rfl := Option.some.inj (hj.symm.trans final)
  exact valid

end BinaryJoltQed.Piop.Composition.Epoch1.NativeObligations
