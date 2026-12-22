import BinaryJoltQed.Piop.Composition.Proofs.Reduction.AdmittedShape
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ClosingRound
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.LedgerPrefix
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.NativeSlots
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.OuterRegistration
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.SelectedCrossing

/-!
# The last reserved gather at a fixed history

The prior provider and any checked load are fixed before the final coefficients.
Only a successful value check exposes the grouped challenge. Its first three
coordinates complete registration and the last two weight the native lanes.

This local check stops at the slot return. Transport through the two original
sends still has to preserve intermediate registration, any rejection and private
strategy updates, then resume the actual suffix. The grouped price gives no
separate round-by-round bounds for those sends.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open private readBoth both_eval from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.OuterRegistration

namespace FinalGather

open scoped ENNReal
open Interactive Interaction OracleComp PFunctor FreeM Verifier Verifier.Transcript
open Integer.Bridge Router.Cycles Ledger Ledger.Epoch1
open Hosted (HostOutput hostProtocolSpec hostProtocol noMembers)
open Router.Slots (Checked Errors slotsNative)
open Router.Slots.Virtual (RoutedGather VirtualOutput prefixProtocolSpec prefixRoundError
  prefixClaims prefixProtocol PrefixOutput virtualOutput batchProtocol configuredProtocol)
open VirtualOperands (ExitShape)
open Spec.Epoch1 (PlacedHeader)
open Reduce.Ports.StraddleFamily (headerFamily)
open Straddle (Family ValueFields)

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

/-- A history ends immediately before the final family. Even an idle reservation
takes its turn. A preceding load has already received its own three coefficients. -/
inductive History (frame : PlacedHeader) : Family → Type where
  | loadOnly (load : frame.ranks .load ≠ 0) (store : frame.ranks .store = 0) :
      History frame .load
  | storeOnly (load : frame.ranks .load = 0) (store : frame.ranks .store ≠ 0) :
      History frame .store
  | both (load : frame.ranks .load ≠ 0) (store : frame.ranks .store ≠ 0)
      (prior : Sample frame .load) : History frame .store

variable {frame : PlacedHeader} {f : Family} {B : OracleBundle} {t : ℕ}
  {s : Spec.Epoch1.Shape}

theorem History.closes (h : History frame f) : AdmittedShape.closes frame f := by
  cases h with
  | loadOnly l st => exact ⟨l, fun _ => st⟩
  | storeOnly _ st => exact ⟨st, fun e => by cases e⟩
  | both _ st _ => exact ⟨st, fun e => by cases e⟩

def History.extend (h : History frame f) (last : Sample frame f) : Selections frame := by
  cases h with
  | loadOnly l st =>
    exact ⟨⟨some last, by simp [portGeometry, l]⟩, ⟨none, by simp [portGeometry, st]⟩⟩
  | storeOnly l st =>
    exact ⟨⟨none, by simp [portGeometry, l]⟩, ⟨some last, by simp [portGeometry, st]⟩⟩
  | both l st prior =>
    exact ⟨⟨some prior, by simp [portGeometry, l]⟩, ⟨some last, by simp [portGeometry, st]⟩⟩

/-- Decompose every successful pair of selections, including the empty mask. -/
theorem histories (xs : Selections frame) :
    (frame.ranks .load = 0 ∧ frame.ranks .store = 0) ∨
      ∃ (k : Family) (h : History frame k) (last : Sample frame k), h.extend last = xs := by
  have off (k : Family) (e : false = (portGeometry frame).occupied k) : frame.ranks k = 0 := by
    by_contra nz
    simp [portGeometry, nz] at e
  have allocated (k : Family) (e : true = (portGeometry frame).occupied k) : frame.ranks k ≠ 0 := by
    intro zero
    simp [portGeometry, zero] at e
  obtain ⟨⟨lo, hl⟩, ⟨st, hs⟩⟩ := xs
  cases lo with
  | none =>
    cases st with
    | none => exact .inl ⟨off .load hl, off .store hs⟩
    | some store => exact .inr ⟨.store, .storeOnly (off .load hl) (allocated .store hs), store, rfl⟩
  | some load =>
    cases st with
    | none => exact .inr ⟨.load, .loadOnly (allocated .load hl) (off .store hs), load, rfl⟩
    | some store => exact .inr ⟨.store, .both (allocated .load hl) (allocated .store hs) load, store, rfl⟩

def History.previous (h : History frame f) (src : Sources B) : List (RoutedGather B) := by
  cases h with
  | loadOnly _ _ => exact []
  | storeOnly _ _ => exact []
  | both _ _ prior => exact [(prior.gather src).gather, (prior.gather src).ram]

def History.earlier (h : History frame f) (first : Earlier frame B t) (src : Sources B) :=
  first.provider.toList.flatMap Join.Provider.gathers ++ h.previous src

/-- The fresh sample contributes exactly the final trace and RAM pair.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
theorem History.registered (h : History frame f) (first : Earlier frame B t)
    (src : Sources B) (last : Sample frame f) :
    (register first src (h.extend last)).gathers =
      h.earlier first src ++ [(last.gather src).gather, (last.gather src).ram] := by
  rw [gather_order, History.earlier, List.append_assoc]
  cases h <;> rfl

/-- With neither reservation, only the earlier provider remains. The lane
challenge on this branch has no crossing triple to group with it. -/
theorem no_crossing (i : Spec.Epoch1.Instance s) (aux : AdmittedShape.Auxiliary)
    (l : i.frame.ranks .load = 0) (st : i.frame.ranks .store = 0)
    (first : Earlier i.frame B t) (src : Sources B) (xs : Selections i.frame)
    (tail : OracleProtocolSpec) :
    (AdmittedShape.replay i aux).finalCrossing = none ∧ bothSpec i.frame tail = tail ∧
    (register first src xs).gathers = first.provider.toList.flatMap Join.Provider.gathers := by
  obtain ⟨empty, last, _, _, spec, _⟩ := AdmittedShape.neither i aux l st tail
  have noPairs := List.map_eq_nil_iff.mp
    ((AdmittedShape.registration i aux first src xs).1.trans empty)
  refine ⟨last, spec, ?_⟩
  rw [gather_order, noPairs, List.flatMap_nil, List.append_nil]

/-- When store closes, the prior load keeps its own unfused price and draw. -/
theorem separate_load (i : Spec.Epoch1.Instance s) (aux : AdmittedShape.Auxiliary)
    (l : i.frame.ranks .load ≠ 0) (st : i.frame.ranks .store ≠ 0)
    (prior : Sample i.frame .load) (first : Earlier i.frame B t) (src : Sources B)
    (tail : OracleProtocolSpec) :
    (History.both l st prior).earlier first src =
      first.provider.toList.flatMap Join.Provider.gathers ++
        [(prior.gather src).gather, (prior.gather src).ram] ∧
    (∃ d, (AdmittedShape.replay i aux).squeezeAt (.straddleGather .load) = some d ∧
      d.loss = 1 ∧ d.coordinates = 3) ∧
    afterSpec (reservedSpec i.frame .store tail) (decode .load prior.message) =
      OracleProtocolSpec.challenge (Fin 3 → F128) (oneSpec i.frame .store tail) :=
  ⟨rfl, AdmittedShape.nonclosing_load i aux l st tail prior.message prior.checked⟩

variable {a : Admitted} {view : Reduce.Cycles.TableView a B}

/-- The point has already been drawn. A failed decode leaves no coefficient draw
and no continuation, even when a store would follow a load.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
theorem failed (i : Spec.Epoch1.Instance s) (aux : AdmittedShape.Auxiliary)
    (p : Placement view) (same : p.frame = i.frame) (occupied : p.frame.ranks f ≠ 0)
    (src : Sources B) {out : OracleBundle} {Result : Type}
    {tail : OracleProtocolSpec} (stop : Script B out Result OracleProtocolSpec.done)
    (next : Sample p.frame f → Script B out Result tail)
    (x : Point p.frame f) (msg : Message f) (bad : decode f msg = none) (data : B.Data) :
    reservedSpec p.frame f tail = oneSpec p.frame f tail ∧
    (∃ d, (AdmittedShape.replay i aux).squeezeAt (.straddleValue (headerFamily f)) = some d ∧
      d.loss = i.frame.logRecords f + f.valueBits ∧
      d.coordinates = i.frame.logRecords f + f.valueBits) ∧
    afterSpec tail (decode f msg) = OracleProtocolSpec.done ∧
      ∀ tr : OracleTranscript (afterSpec tail (decode f msg)),
        ((one p src f stop next).eval data ⟨x, msg, tr⟩).1.all Choreo.VerifierCheck.holds =
          false := by
  have active : i.frame.ranks f ≠ 0 := by
    rw [← same]
    exact occupied
  exact ⟨reserved_positive occupied,
    (AdmittedShape.crossing_prices i aux f active msg tail).2.2.1,
    Placed.reject_before_suffix p src stop next x msg bad data⟩

/-- At the two-family interface, a decode error cuts off the entire slot script.
On success the very same tail runs on the extended selections. -/
theorem registration (p : Placement view) (src : Sources B) {tail : OracleProtocolSpec}
    (tr : OracleTranscript (bothSpec p.frame tail)) :
    (∀ {out : OracleBundle} {Result : Type} (stop : Script B out Result OracleProtocolSpec.done)
      (next : Selections p.frame → Script B out Result tail) (data : B.Data),
      let run := (both p src stop next).eval data tr
      run = (Choreo.check "misaligned value identity" false stop).eval data ⟨⟩ ∧
        run.1.all Choreo.VerifierCheck.holds = false) ∨
    ∃ (xs : Selections p.frame) (rest : OracleTranscript tail),
      ((p.frame.ranks .load = 0 ∧ p.frame.ranks .store = 0) ∨
        ∃ (k : Family) (h : History p.frame k) (last : Sample p.frame k), h.extend last = xs) ∧
      ∀ {out : OracleBundle} {Result : Type} (stop : Script B out Result OracleProtocolSpec.done)
        (next : Selections p.frame → Script B out Result tail) (data : B.Data),
        (both p src stop next).eval data tr = (next xs).eval data rest := by
  cases eq : readBoth p.frame tail tr with
  | error =>
    left
    intro out Result stop next data
    dsimp only
    rw [both_eval p src stop next data tr, eq]
    exact ⟨rfl, rfl⟩
  | ok path =>
    refine .inr ⟨path.1, path.2, histories path.1, ?_⟩
    intro out Result stop next data
    have run := both_eval p src stop next data tr
    rw [eq] at run
    exact run

/-- The original two sends on the actual registrations. This is the deterministic
continuation to which the local interleaving law can be applied. -/
theorem sends (p : Placement view) (prog : Memory.Bytecode.NativeConfiguration a)
    (first : Earlier p.frame B a.logT) (route : Family → ℕ → ℕ) (h : History p.frame f)
    (routing : Router.Slots.NativeRouting ⟨a.logT⟩ B) (input : Router.Slots.Input ⟨a.logT⟩)
    (stop : Script B B (VirtualOutput ⟨a.logT⟩ (families p.frame).exitShape) OracleProtocolSpec.done)
    (x : Point p.frame f) (msg : Message f) (sent : ValueFields F128) (ok : decode f msg = some sent) :
    let exit := (families p.frame).exitShape
    let src := Placed.fixed p prog route
    let gs := fun last => (register first src (h.extend last)).gathers
    let slots := fun last => batchProtocol ⟨a.logT⟩ routing (gs last) exit input
    let next := fun (c : Fin 3 → F128) (lanes : Fin 2 → F128) =>
      let gathers := gs ⟨x, msg, sent, ok, c⟩
      (prefixProtocol (slotsNative routing input lanes) a.logT gathers exit
        (prefixClaims input lanes gathers)).bind fun result =>
          Choreo.done (virtualOutput input lanes gathers result) (OracleMap.id B)
    (∀ last, HEq (configuredProtocol ⟨a.logT⟩ routing exit (gs last) input) (slots last)) ∧
    afterMessage stop slots x msg (some sent) ok =
      Choreo.challenge (Fin 3 → F128) fun c => Choreo.challenge (Fin 2 → F128) (next c) := by
  intro exit src gs slots next
  have order : gs = fun last : Sample p.frame f =>
      let g := last.gather src
      h.earlier first src ++ [g.gather, g.ram] := funext (h.registered first src)
  refine ⟨?_, rfl⟩
  intro last
  change HEq (configuredProtocol ⟨a.logT⟩ routing exit (gs last) input)
    (batchProtocol ⟨a.logT⟩ routing (gs last) exit input)
  rw [order]
  exact (closing_round.2.2.2.2.2 src (h.earlier first src) routing exit input stop x msg sent ok).1 last

abbrev groupedSpec (exit : ExitShape) :=
  OracleProtocolSpec.challenge (Fin 5 → F128)
    (FreeM.append (prefixProtocolSpec exit) fun _ => OracleProtocolSpec.done)

def rows (k : Family) : List (ℕ × Ledger.Epoch1.Node) :=
  let site := Site.straddleGather (headerFamily k)
  let d : Squeeze := ⟨site, .binary, .phase 1, gatherParts [] 3 true, []⟩
  let w : Ledger.Epoch1.Window :=
    ⟨.slots, .binary, 17, 2, [], List.replicate 6 2, [(6, [.slotExit, .slotMemory])]⟩
  (d.parts.map coordinates).zip d.nodes ++ w.nodes.map fun node => (1, node)

def charges (k : Family) (exit : ExitShape) : Errors (groupedSpec exit) :=
  fun c => (((rows k)[before c]?).map fun row => row.2.price.error).getD ⊤

/-- The admitted frame determines both indices of the local price function. The
segment is disjoint from the rest of replay even when a load precedes the store.
`crates/binary-jolt-verifier/src/grinding/phase.rs::PhaseGroups::straddle_gather` -/
theorem prices (i : Spec.Epoch1.Instance s) (aux : AdmittedShape.Auxiliary)
    (same : frame = i.frame) (h : History frame f) :
    let r := AdmittedShape.replay i aux
    let exit := (families frame).exitShape
    let err := charges f exit
    let ns := (rows f).map Prod.snd
    r.finalCrossing = some (headerFamily f) ∧
    exit = .slots 0 (!r.crossings.isEmpty) ∧
    err ⟨.inl ⟨⟩, rfl⟩ = nodeError 1 ∧
    (∀ z, errChild oracleRoles err z =
      combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (prefixProtocolSpec exit)
        (fun _ => OracleProtocolSpec.done) (prefixRoundError exit) fun _ _ => 0) ∧
    (∃ pre post : List Ledger.Epoch1.Node, r.nodes = pre ++ ns ++ post ∧
      List.Disjoint (ns.map (·.id)) ((pre ++ post).map (·.id))) ∧
    (ns.map (·.id)).Nodup ∧ (rows f).length = 19 ∧ BinaryDraws (groupedSpec exit) (rows f) ∧
    nodeError 36 ≤ r.ledgerError ∧
    ∀ path : Path (groupedSpec exit),
      (∀ k : ℕ, (∑ c ∈ challengeNodesOn oracleRoles (groupedSpec exit) path,
        if before c < k then err c else 0) = ((ns.take k).map (·.price.error)).sum) ∧
      (∑ c ∈ challengeNodesOn oracleRoles (groupedSpec exit) path, err c) = nodeError 36 := by
  subst frame
  intro r exit err ns
  have last := (AdmittedShape.closing_iff i aux f).mpr h.closes
  obtain ⟨price, child, _, _, _, _, _, segment, distinct, _, count, draws, _, total, bound, paths⟩ :=
    grouped_mix_slot_ledger r (headerFamily f) last exit
  exact ⟨last, (AdmittedShape.exit_alignment i aux).2.1, price, child, segment, distinct,
    count, draws, total.symm.le.trans bound, fun path =>
      ⟨(paths path).2.1, (paths path).2.2.1.trans total⟩⟩

/-- The checked script uses the full registration at each branch. Its starting
predicate retains both the old residual sum and the final response discrepancy. -/
def AtHistory (p : Placement view) (prog : Memory.Bytecode.NativeConfiguration a)
    (first : Earlier p.frame B a.logT) (route : Family → ℕ → ℕ) (h : History p.frame f)
    (routing : Router.Slots.NativeRouting ⟨a.logT⟩ B) (input : Router.Slots.Input ⟨a.logT⟩)
    (data : B.Data) (x : Point p.frame f) (msg : Message f) (sent : ValueFields F128)
    (ok : decode f msg = some sent) : Prop :=
  let exit := (families p.frame).exitShape
  let src := Placed.fixed p prog route
  let pre := h.earlier first src
  let truth := Straddle.trueFields a.logT (shape p.frame f)
    (Placed.witness p prog data f) (records x) (theta x)
  let prior := (pre.map fun g => g.residual a.logT data).sum
  let sample := fun z : Fin 5 → F128 =>
    (⟨x, msg, sent, ok, ![z 0, z 1, z 2]⟩ : Sample p.frame f)
  let gs := fun z => (register first src (h.extend (sample z))).gathers
  let lanes := fun z : Fin 5 → F128 => ![z 3, z 4]
  let mix := fun z => prefixProtocol (slotsNative routing input (lanes z)) a.logT (gs z) exit
    (prefixClaims input (lanes z) (gs z))
  let output := fun z (result : PrefixOutput exit) => virtualOutput input (lanes z) (gs z) result
  let child := fun z => (mix z).bind fun result =>
    Choreo.done (z, output z result) (OracleMap.id B)
  let post := fun y : (Fin 5 → F128) × VirtualOutput ⟨a.logT⟩ exit =>
    fun d => (y.2, d) ∈ Router.Slots.Virtual.outputLanguage routing (gs y.1) exit
  Checked (Choreo.challenge (Fin 5 → F128) child) data
    ((input, data) ∈ Router.Slots.inputLanguage routing ∧ prior = 0 ∧ sent.discrepancy truth = 0)
    post (charges f exit)

/-- Uniformly in the prior history, the final triple changes only the last pair.
The fixed route must still agree with the placed witness on the final live ranks.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_inputs` -/
theorem checked (i : Spec.Epoch1.Instance s) (aux : AdmittedShape.Auxiliary)
    (p : Placement view) (same : p.frame = i.frame) (prog : Memory.Bytecode.NativeConfiguration a)
    (first : Earlier p.frame B a.logT) (route : Family → ℕ → ℕ) (h : History p.frame f)
    (routing : Router.Slots.NativeRouting ⟨a.logT⟩ B) (input : Router.Slots.Input ⟨a.logT⟩)
    (sums : routing.SumsToClaim) (terms : routing.FinalValueMatches)
    (data : B.Data) (live : ∀ j < (p.frame.census f).live,
      route f j = ((Placed.table p data f).row j).cycle)
    (x : Point p.frame f) (msg : Message f) (sent : ValueFields F128)
    (ok : decode f msg = some sent) :
    (AdmittedShape.replay i aux).finalCrossing = some (headerFamily f) ∧
    AtHistory p prog first route h routing input data x msg sent ok := by
  obtain ⟨last, _, price, child, _⟩ := prices i aux same h
  refine ⟨last, ?_⟩
  unfold AtHistory
  intro exit src pre truth prior sample gs
  have order : gs = fun z =>
      let g := (sample z).gather src
      pre ++ [g.gather, g.ram] :=
    funext fun z => h.registered first src (sample z)
  rw [order]
  intro lanes mix output branch post
  exact grouped_mix_checked p prog data f x msg sent ok pre route live routing input sums terms
    exit (fun z v => (z, v)) post (err := charges f exit) price child (fun _ _ _ hpost => hpost)

/-- Without M the actual outer result supplies the slot input and datum. All
extensions of this history use one routing, including at zero coefficients. -/
theorem outer_checked (i : Spec.Epoch1.Instance s) (aux : AdmittedShape.Auxiliary)
    {o : ConfiguredOracles a} {v : Reduce.Cycles.TableView a o.bundle}
    (p : Placement v) (same : p.frame = i.frame)
    (prog : Memory.Bytecode.NativeConfiguration a)
    (cfg : prog.configuration = p.frame.registration.configuration)
    (scope : prog.configuration.InScope = true) (off : p.frame.placement.integer.isSome = false)
    (route : Family → ℕ → ℕ) (h : History p.frame f)
    (data : o.bundle.Data) (tr : OracleTranscript (OracleProtocolSpec.challenge
      (Fin (6 + a.logT) → F128) (hostProtocolSpec (outerShape a.logT) [])))
    (x : Point p.frame f) (msg : Message f) (sent : ValueFields F128)
    (ok : decode f msg = some sent) :
    let src := Placed.fixed p prog route
    let first := noM (oracles := o) p off
    let plan := fun xs : Selections p.frame =>
      ({ program := prog
         configuration := cfg
         scope := scope
         absent := off
         load := xs.load.entry src
         store := xs.store.entry src
         loadKind := xs.load.kind src
         storeKind := xs.store.kind src
         layout := layout first src xs } : Native o p)
    let outer : Script o.bundle o.bundle (HostOutput (outerShape a.logT) [])
        (OracleProtocolSpec.challenge (Fin (6 + a.logT) → F128)
          (hostProtocolSpec (outerShape a.logT) [])) :=
      Choreo.challenge (Fin (6 + a.logT) → F128) fun tau =>
        hostProtocol (routedPart (bundle := o.bundle) (outerWitness p prog) tau)
          (shapes := []) noMembers ![0]
    let q := outer.eval data tr
    let input := slotInput (domain := ⟨a.logT⟩) (shapes := []) q.2.1
    (∀ j < (p.frame.census f).live, route f j = ((Placed.table p q.2.2 f).row j).cycle) →
    ∃ routing : Router.Slots.NativeRouting ⟨a.logT⟩ o.bundle,
      (∀ xs, (plan xs).source.routing = routing ∧
        (plan xs).host.exit = (families p.frame).exitShape ∧
        (plan xs).host.registered.gathers = (register first src xs).gathers) ∧
      (AdmittedShape.replay i aux).finalCrossing = some (headerFamily f) ∧
      AtHistory p prog first route h routing input q.2.2 x msg sent ok := by
  intro src first plan outer q input live
  -- Zero only picks a representative of the routing common to every selection.
  let source := (plan (h.extend ⟨x, msg, sent, ok, 0⟩)).source
  refine ⟨source.routing, ?_, checked i aux p same prog first route h source.routing input
    (Native.placed_initial source) (Native.placed_terminal source) q.2.2 live x msg sent ok⟩
  intro xs
  exact ⟨rfl, congrArg Join.Families.exitShape (plan xs).families,
    (Placed.noM_slots (oracles := o) p off src xs).2⟩

/-- The reserved path starts with the coverage protocol's own output and the
joint outer report. The public placement and bound class layout identify the
earlier M provider on replay. Its residual stays inside the prior sum. -/
theorem coverage_checked (i : Spec.Epoch1.Instance s) (aux : AdmittedShape.Auxiliary)
    {v : BridgeView B} {p : Placement (committedTable v)}
    (front : IntegerLayout p) (fit : BridgeShape p) (same : p.frame = i.frame)
    {b : Spec.BitzPlan} (hb : s.bitzPlan = some b)
    (classes : front.front.stage.plan.layout = b.boundLayout s.integerCapacity i.header.integerCount)
    (pointer : ℕ → ℕ) (route : Family → ℕ → ℕ) (h : History p.frame f)
    (point : Fin v.logRecords → F128) (coeffs : Fin (v.registration.endpointCount + 2) → F128)
    (data : B.Data) (live : ∀ j < (p.frame.census f).live,
      route f j = ((Placed.table p data f).row j).cycle)
    (x : Point p.frame f) (msg : Message f) (sent : ValueFields F128)
    (ok : decode f msg = some sent) :
    let draw := (coverageProtocol v v.registration.endpointValues).eval data ⟨point, coeffs, ⟨⟩⟩
    let cov : Coverage v := ⟨point, coeffs,
      gatherValue v.registration v.live point coeffs v.registration.endpointValues⟩
    let first := fromM front pointer cov
    let src := Placed.fixed p v.bytecode route
    let w := registeredWindows v (Integer.Bridge.readPlan v) front.front.endpoints
    let parts := IntegerHost.parts front pointer route cov
    let host := fun xs : Selections p.frame => cycleHost (oracles := cycleOracles v) first src xs (parts xs)
    let source := fun xs : Selections p.frame =>
      let m : MJoin v := ⟨host xs, cov, pointer, rfl, ⟨fit.load, fit.store⟩⟩
      let integer : IntegerSource m p :=
        ⟨(parts xs).contract, fit.configuration, rfl, layout first src xs⟩
      integer.checked
    draw = ([], cov, data) ∧
    (AdmittedShape.replay i aux).reserved = some (AdmittedShape.bridgeOf w) ∧
    (first.provider.toList.flatMap Join.Provider.gathers).length =
      (AdmittedShape.bridgeOf w).sourceCount ∧
    0 < (AdmittedShape.bridgeOf w).sourceCount ∧
    ∃ routing : Router.Slots.NativeRouting ⟨v.logT⟩ B,
      (∀ xs, (source xs).routing = routing ∧
        (host xs).exit = (families p.frame).exitShape ∧
        (host xs).registered.gathers = (register first src xs).gathers) ∧
      (AdmittedShape.replay i aux).finalCrossing = some (headerFamily f) ∧
      AtHistory p v.bytecode first route h routing front.front.slots draw.2.2 x msg sent ok := by
  intro draw cov first src w parts host source
  obtain ⟨reserved, _, _, count, pos⟩ :=
    AdmittedShape.registered_coverage i aux front data same hb classes pointer cov
  -- The representative fixes routing. AtHistory registers the actual triple.
  let base := source (h.extend ⟨x, msg, sent, ok, 0⟩)
  exact ⟨rfl, reserved, count, pos, base.routing, fun _ => ⟨rfl, rfl, rfl⟩,
    checked i aux p same v.bytecode first route h base.routing front.front.slots
      (Native.placed_initial base) (Native.placed_terminal base) data live x msg sent ok⟩

end FinalGather

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
