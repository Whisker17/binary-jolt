import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ActualGather
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CheckedOuter
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.OccupiedBind

/-!
# The closing crossing through the occupied cycle batch without M

The outer transcript fixes the slot input and datum. Registration on a successful
last response fixes the selected host for each triple. The remaining certificate
starts at the memory batches of that host, on passing slot and cycle executions.

The grouped challenge has one price. This construction gives no intermediate
soundness bound for the two sends and no converse simulation of strategies.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open private outer_data from BinaryJoltQed.Piop.Composition.Proofs.Reduction.CheckedOuter
open private occupied_gathers from BinaryJoltQed.Piop.Composition.Proofs.Reduction.OccupiedBind
open private virtual_type from BinaryJoltQed.Piop.Composition.Proofs.Reduction.EvaluatedSlot
open private cycleMoves memoryMoves from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule

namespace ActualGather.NoM

open scoped ENNReal
open Interactive Interaction OracleComp PFunctor FreeM Verifier Verifier.Transcript
open Router.Cycles Integer.Bridge Ledger Ledger.Epoch1
open Hosted (HostOutput hostProtocolSpec hostProtocol noMembers)
open Router.Slots (Checked Errors)
open Router.Slots.Virtual (batchProtocolSpec honestPortFields)
open Memory.Bytecode.HostComposition (errors)
open Reduce.Ports (occupiedFamilies)
open Reduce.Ports.StraddleFamily (headerFamily)
open BinaryDraws (price)
open Straddle (Family ValueFields)
open FinalGather (History groupedSpec)

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

variable {a : Admitted} {o : ConfiguredOracles a} {view : Reduce.Cycles.TableView a o.bundle}
    {placed : Placement view} {f : Family} {s : Spec.Epoch1.Shape}

/-- Capacity determines the branch, including a store alone and idle reservations. -/
theorem occupied {frame : Spec.Epoch1.PlacedHeader} (h : History frame f) :
    occupiedFamilies (portGeometry frame) ≠ [] := by
  have mem : f ∈ occupiedFamilies (portGeometry frame) := by
    apply List.mem_filter.mpr
    exact ⟨by cases f <;> simp, by simp [portGeometry, h.closes.1]⟩
  intro empty
  rw [empty] at mem
  exact List.not_mem_nil mem

abbrev outerSpec (n : ℕ) :=
  OracleProtocolSpec.challenge (Fin (6 + n) → F128) (hostProtocolSpec (outerShape n) [])

def outer (base : Native o placed) :
    Script o.bundle o.bundle (HostOutput (outerShape a.logT) []) (outerSpec a.logT) :=
  Choreo.challenge (Fin (6 + a.logT) → F128) fun tau =>
    hostProtocol (routedPart (bundle := o.bundle) (outerWitness (oracles := o) placed base.program)
      tau) (shapes := []) noMembers ![0]

/-- Only the program and placement of the reference plan are reused. Both entries
are rebuilt from these selections on the fixed route. -/
def selected (base : Native o placed) (route : Family → ℕ → ℕ)
    (xs : Selections placed.frame) : Native o placed :=
  let src := Placed.fixed placed base.program route
  let first := noM (oracles := o) placed base.absent
  { program := base.program
    configuration := base.configuration
    scope := base.scope
    absent := base.absent
    load := xs.load.entry src
    store := xs.store.entry src
    loadKind := xs.load.kind src
    storeKind := xs.store.kind src
    layout := layout first src xs }

theorem alignment (base : Native o placed) (route : Family → ℕ → ℕ)
    (xs : Selections placed.frame) :
    let p := selected base route xs
    p.source.routing = base.source.routing ∧ p.host.exit = exitOf placed ∧
    p.host.registered.gathers = (register (noM (oracles := o) placed base.absent)
      (Placed.fixed placed base.program route) xs).gathers := by
  intro p
  exact ⟨rfl, congrArg Join.Families.exitShape p.families,
    (Placed.noM_slots (oracles := o) placed base.absent
      (Placed.fixed placed base.program route) xs).2⟩

def decoded (base : Native o placed) (route : Family → ℕ → ℕ) (h : History placed.frame f)
    (data : o.bundle.Data) (tr : OracleTranscript (outerSpec a.logT))
    (x : Point placed.frame f) (msg : Message f) (sent : ValueFields F128)
    (ok : decode f msg = some sent) : Decoded placed f where
  prog := base.program
  first := noM (oracles := o) placed base.absent
  route := route
  history := h
  routing := base.source.routing
  input := slotInput (domain := ⟨a.logT⟩) (shapes := []) ((outer base).eval data tr).2.1
  x := x
  msg := msg
  sent := sent
  ok := ok

/-- The old residual includes the load pair exactly when it precedes the store.
The response checks alone imply neither residual correctness nor native truth. -/
def start (u : Decoded placed f) (d : o.bundle.Data) : Prop :=
  let src := Placed.fixed placed u.prog u.route
  let pre := u.history.earlier u.first src
  let truth := Straddle.trueFields a.logT (shape placed.frame f)
    (Placed.witness placed u.prog d f) (records u.x) (theta u.x)
  (u.input, d) ∈ Router.Slots.inputLanguage u.routing ∧
    (pre.map fun g => g.residual a.logT d).sum = 0 ∧ u.sent.discrepancy truth = 0

def target (u : Decoded placed f) (y : Five × Result placed) (d : o.bundle.Data) : Prop :=
  (y.2, d) ∈ Router.Slots.Virtual.outputLanguage u.routing
    (u.gathers (u.sample (triple y.1))) (exitOf placed)

/-- The actual outer return determines both projections. Live agreement is needed
on the closing family at the original datum, independently of the earlier sum.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
theorem outer_certificate (i : Spec.Epoch1.Instance s) (aux : AdmittedShape.Auxiliary)
    (base : Native o placed) (same : placed.frame = i.frame)
    (route : Family → ℕ → ℕ) (h : History placed.frame f)
    (data : o.bundle.Data) (tr : OracleTranscript (outerSpec a.logT))
    (live : ∀ j < (placed.frame.census f).live,
      route f j = ((Placed.table placed data f).row j).cycle)
    (x : Point placed.frame f) (msg : Message f) (sent : ValueFields F128)
    (ok : decode f msg = some sent) :
    let d := ((outer base).eval data tr).2.2
    let u := decoded base route h data tr x msg sent ok
    d = data ∧ (AdmittedShape.replay i aux).finalCrossing = some (headerFamily f) ∧
    Checked u.grouped d (start (o := o) u d) (target (o := o) u)
      (FinalGather.charges f (exitOf placed)) := by
  intro d u
  have kept : d = data := outer_data (B := o.bundle) (n := a.logT)
    (routedPart (bundle := o.bundle) (outerWitness (oracles := o) placed base.program)) data tr
  have atReturn : ∀ j < (placed.frame.census f).live,
      route f j = ((Placed.table placed d f).row j).cycle := by
    rw [kept]
    exact live
  obtain ⟨routing, aligned, last, cert⟩ := FinalGather.outer_checked i aux
    (o := o) placed same base.program base.configuration base.scope base.absent
    route h data tr x msg sent ok atReturn
  have common : routing = base.source.routing :=
    (aligned (u.selections 0)).1.symm.trans (alignment base route (u.selections 0)).1
  rw [common] at cert
  exact ⟨kept, last, (u.certificate d).mp cert⟩

/-- The common tail has one checked cycle stage followed by the native memory,
bytecode, reduction and opening stages. -/
def tail (base : Native o placed) : Moves :=
  (cycleMoves a.logT (families placed.frame)).followedBy (memoryMoves base.program placed)

def tailPrice (base : Native o placed) (rows : List (ℕ × Ledger.Epoch1.Node)) :
    Errors (tail base).spec :=
  price (cycleRows (checkedCycleEvents base.cycleProjection) ++ rows)

/-- The cast follows from the exit shape and nonempty gather list. No fields
of the virtual return are recomputed. -/
def statement (p : Native o placed) (occ : occupiedFamilies (portGeometry placed.frame) ≠ [])
    (v : Result placed) : p.host.Statement :=
  let same : p.host.exit = exitOf placed := congrArg Join.Families.exitShape p.families
  let pack := virtual_type (domain := ⟨a.logT⟩) same (occupied_gathers p occ)
  p.binding.statement (cast pack v)

def continuation (base : Native o placed) (rows : List (ℕ × Ledger.Epoch1.Node))
    (occ : occupiedFamilies (portGeometry placed.frame) ≠ [])
    (route : Family → ℕ → ℕ) (access : Openings.ColumnAccess view)
    (xs : Selections placed.frame) (v : Result placed) :
    Script o.bundle .empty Unit (tail base).spec :=
  let p := selected base route xs
  let stmt := statement p occ v
  let prices := native_staged_prices base rows p rfl access
  (p.source.staged stmt (withoutInteger p.source p.absent access)).run
    (tail base).spec (prices.2.1 stmt)

/-- What memory and the later batches still have to protect. The cycle report
is evaluated at the bound slot statement. The trace claim uses the sampled
betas, while RAM keeps the slot alpha. Coverage is an aggregate equality.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::Straddles::bind` -/
def Suffix (base : Native o placed) (rows : List (ℕ × Ledger.Epoch1.Node))
    (occ : occupiedFamilies (portGeometry placed.frame) ≠ [])
    (route : Family → ℕ → ℕ) (access : Openings.ColumnAccess view)
    (xs : Selections placed.frame) (v : Result placed) (data : o.bundle.Data) : Prop :=
  let p := selected base route xs
  let stmt := statement p occ v
  let rest := withoutInteger p.source p.absent access
  let suffix := memoryMoves base.program placed
  let prices := native_staged_prices base rows p rfl access
  let ports := v.port = honestPortFields a.logT p.host.registered.gathers
    (exitOf placed) v.alpha v.prefixPoint data
  ∀ tr : OracleTranscript p.source.checkedSpec,
    let r := (p.source.run stmt).eval data tr
    let y := r.2.1
    (∀ chk ∈ r.1, chk.holds = true) → r.2.2 = data →
    p.host.otherCounts y.after.output y.after.outcome = p.host.advice y.after.output →
    (p.host.crossingPrefix y.after).map (fun entry => (entry.ram, entry.alpha)) =
      p.host.registered.ram.map (fun g => (g, p.host.scalarAlpha y.after.output.linked.statement)) →
    letI : Choreo.HasUniformChallenges suffix.spec := ⟨suffix.uniform⟩
    Checked ((rest y).run suffix.spec (prices.1 y)) data
      (WeightPost p.source y data ∧ ports) (fun _ _ => True) (price rows)

-- Compare the plan and its statement before projecting the evaluated cycle return.
private def atStatement (base : Native o placed) (rows : List (ℕ × Ledger.Epoch1.Node))
    (access : Openings.ColumnAccess view) (v : Result placed) (data : o.bundle.Data)
    (p : Native o placed) (same : p.program = base.program) (stmt : p.host.Statement) : Prop :=
  let rest := withoutInteger p.source p.absent access
  let suffix := memoryMoves base.program placed
  let prices := native_staged_prices base rows p same access
  let ports := v.port = honestPortFields a.logT p.host.registered.gathers
    (exitOf placed) v.alpha v.prefixPoint data
  ∀ tr : OracleTranscript p.source.checkedSpec,
    let r := (p.source.run stmt).eval data tr
    let y := r.2.1
    (∀ chk ∈ r.1, chk.holds = true) → r.2.2 = data →
    p.host.otherCounts y.after.output y.after.outcome = p.host.advice y.after.output →
    (p.host.crossingPrefix y.after).map (fun entry => (entry.ram, entry.alpha)) =
      p.host.registered.ram.map (fun g => (g, p.host.scalarAlpha y.after.output.linked.statement)) →
    letI : Choreo.HasUniformChallenges suffix.spec := ⟨suffix.uniform⟩
    Checked ((rest y).run suffix.spec (prices.1 y)) data
      (WeightPost p.source y data ∧ ports) (fun _ _ => True) (price rows)

private theorem at_selection (base : Native o placed) (rows : List (ℕ × Ledger.Epoch1.Node))
    (occ : occupiedFamilies (portGeometry placed.frame) ≠ [])
    (route : Family → ℕ → ℕ) (access : Openings.ColumnAccess view)
    (xs : Selections placed.frame) (v : Result placed) (data : o.bundle.Data)
    (later : Suffix base rows occ route access xs v data) :
    letI : Choreo.HasUniformChallenges (tail base).spec := ⟨(tail base).uniform⟩
    Checked (continuation base rows occ route access xs v) data
      ((v, data) ∈ Router.Slots.Virtual.outputLanguage base.source.routing
        (register (noM (oracles := o) placed base.absent)
          (Placed.fixed placed base.program route) xs).gathers (exitOf placed))
      (fun _ _ => True) (tailPrice base rows) := by
  have atPlan : atStatement base rows access v data (selected base route xs) rfl
      (statement (selected base route xs) occ v) := later
  have supplied :
    let src := Placed.fixed placed base.program route
    let first := noM (oracles := o) placed base.absent
    let p : Native o placed :=
      { program := base.program
        configuration := base.configuration
        scope := base.scope
        absent := base.absent
        load := xs.load.entry src
        store := xs.store.entry src
        loadKind := xs.load.kind src
        storeKind := xs.store.kind src
        layout := layout first src xs }
    let same : p.host.exit = (families placed.frame).exitShape :=
      congrArg Join.Families.exitShape p.families
    let pack := virtual_type (domain := ⟨a.logT⟩) same (occupied_gathers p occ)
    let stmt := p.binding.statement (cast pack v)
    atStatement base rows access v data p rfl stmt := atPlan
  exact occupied_bind base rows occ route xs access v data supplied

/-- Bind before expanding the concrete protocols. Only passing split slot
transcripts need a continuation proof. Rejection is handled by the graft. -/
private theorem bind_draw {B : OracleBundle} {V : Type} {e : VirtualOperands.ExitShape}
    {q : OracleProtocolSpec} [Choreo.HasUniformChallenges q]
    (split : Five → Script B B V (batchProtocolSpec e))
    (joint : Script B B (Five × V) (groupedSpec e))
    (next : Five × V → Script B .empty Unit q) (data : B.Data)
    (state : Prop) (mid : Five × V → B.Data → Prop) (err : Errors (groupedSpec e))
    (cost : Errors q) (extra need : Five → V → Prop)
    (facts : ∀ z (t : OracleTranscript (Unread e)),
      let run := (split z).eval data ⟨lanes z, t⟩
      joint.eval data ⟨z, t⟩ = (run.1, (z, run.2.1), run.2.2) ∧
      run.2.2 = data ∧ extra z run.2.1)
    (first : Checked joint data state mid err)
    (later : ∀ z (t : OracleTranscript (Unread e)),
      let run := (split z).eval data ⟨lanes z, t⟩
      (∀ chk ∈ run.1, chk.holds = true) → extra z run.2.1 →
      need z run.2.1)
    (step : ∀ z v, need z v →
      Checked (next (z, v)) data (mid (z, v) data) (fun _ _ => True) cost) :
    Checked (joint.bind next) data state (fun _ _ => True) (errors err cost) := by
  refine Router.Slots.Checked.bind_evaluated (k := next) (cost := cost) first ?_
  rintro ⟨z, t⟩ passed
  have eq := facts z t
  let run := (split z).eval data ⟨lanes z, t⟩
  have result : joint.eval data ⟨z, t⟩ = (run.1, (z, run.2.1), data) :=
    eq.1.trans (congrArg (fun d => (run.1, (z, run.2.1), d)) eq.2.1)
  rw [result] at passed ⊢
  exact step z run.2.1 (later z t passed eq.2.2)

set_option maxHeartbeats 800000 in
/-- At each decoded history the grouped slot certificate feeds the selected
occupied cycle host. The suffix obligation concerns only the actual slot
return and passing cycle transcripts. It still covers false reports and
zero coefficients. Its row table must be justified separately.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
theorem occupied_checked (i : Spec.Epoch1.Instance s) (aux : AdmittedShape.Auxiliary)
    (base : Native o placed) (same : placed.frame = i.frame)
    (route : Family → ℕ → ℕ) (h : History placed.frame f)
    (data : o.bundle.Data) (tr : OracleTranscript (outerSpec a.logT))
    (live : ∀ j < (placed.frame.census f).live,
      route f j = ((Placed.table placed data f).row j).cycle)
    (x : Point placed.frame f) (msg : Message f) (sent : ValueFields F128)
    (ok : decode f msg = some sent) (access : Openings.ColumnAccess view)
    (rows : List (ℕ × Ledger.Epoch1.Node)) :
    let d := ((outer base).eval data tr).2.2
    let u := decoded base route h data tr x msg sent ok
    let next := continuation base rows (occupied h) route access
    (∀ z : Five, ∀ t : OracleTranscript (Unread (exitOf placed)),
      let last := u.sample (triple z)
      let run := (u.slots last).eval d ⟨lanes z, t⟩
      let v := run.2.1
      (∀ chk ∈ run.1, chk.holds = true) →
      v.claims.laneCoefficients = lanes z ∧ v.count = (u.gathers last).length →
      Suffix base rows (occupied h) route access (u.selections (triple z)) v d) →
    letI : Choreo.HasUniformChallenges (tail base).spec := ⟨(tail base).uniform⟩
    Checked (u.retained next) d (start (o := o) u d) (fun _ _ => True)
      (errors (FinalGather.charges f (exitOf placed)) (tailPrice base rows)) := by
  intro d u next later
  let _ : Choreo.HasUniformChallenges (tail base).spec := ⟨(tail base).uniform⟩
  have first := (outer_certificate i aux base same route h data tr live x msg sent ok).2.2
  refine bind_draw (e := exitOf placed) (q := (tail base).spec) (V := Result placed)
    (fun z => u.slots (u.sample (triple z))) u.grouped
    (fun y => next (u.selections (triple y.1)) y.2) d
    (start (o := o) u d) (target (o := o) u) (FinalGather.charges f (exitOf placed))
    (tailPrice base rows) (fun z v => v.claims.laneCoefficients = lanes z ∧
      v.count = (u.gathers (u.sample (triple z))).length)
    (fun z v => Suffix base rows (occupied h) route access (u.selections (triple z)) v d)
    (u.slot_eval d) first later ?_
  intro z v
  exact at_selection base rows (occupied h) route access (u.selections (triple z)) v d

end ActualGather.NoM

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
