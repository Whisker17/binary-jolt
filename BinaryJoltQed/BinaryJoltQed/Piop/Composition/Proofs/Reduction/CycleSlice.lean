import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.MatchingLoss
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PendingMembers
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.Certificates
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.ZicclsmDecode
import BinaryJoltQed.Piop.Router.Cycles.Proofs.ConfiguredCore
import BinaryJoltQed.Piop.Router.Cycles.Proofs.ConfiguredPolynomials
import BinaryJoltQed.Piop.Router.Slots.Proofs.GatherSoundness

/-!
# Cycle pointer certificates at the earlier router draws

The late epoch-1 vector controls the digit weights. The record point comes
from the link draw and the cycle point from the cycle rounds. A failure on
fixed rows selects one polynomial before either point is drawn.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Interactive Interaction Verifier Verifier.Transcript Router.Cycles Reduce.Ports
open Reduce.Ports.Epoch1 (Geometry Tables Draws drawOf parameters kinds selector placedRows)
open private select_slot certificate certificate_iff from
  BinaryJoltQed.Piop.Reduce.Ports.Proofs.DecodeChecks
open private Reduce.Ports.Epoch1.cycle_certificate from
  BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.Certificates
open private digit_weights padding_lt weighted_poly certificate_poly from
  BinaryJoltQed.Piop.Reduce.Ports.Proofs.ZicclsmDecode

variable {G : Geometry} {f : StraddleFamily}

/-- All digit tests at one fixed pair of upstream points. The sum includes
inactive ranks and the virtual suffix of a non-full cube. -/
def CycleSlice (T : Tables G) (f : StraddleFamily) (u : Fin (G.recordBits f) → F128)
    (r₃ : Fin G.ports.logCycles → F128) : Prop :=
  ∀ (w : {i // (G.shape f).cycleMirrored i = true} → F128)
    (b : Fin (G.cycleChunks f) → F128),
    ∑ g, equalityWeight u (vertexPoint g) *
      certificate (bits := G.ports.logCycles) (T f g).cycleAux (selector G f g) r₃ w b = 0

/-- Keep the input and the raw rows fixed across the whole late vector. -/
def CycleSlice.AllLate (I : Reduce.Ports.Epoch1.Input G) (T : Tables G) : Prop :=
  ∀ (z : Draws G), ∀ family ∈ occupiedFamilies G.ports, ∀ k ∈ kinds family,
    (k.member G family I (parameters G z family)).sum T =
      k.target G family I (parameters G z family)

private theorem late_space (occ : f ∈ occupiedFamilies G.ports) :
    G.familyOffset f + G.familyDrawCount f ≤ G.drawCount := by
  cases f <;> cases h : G.ports.occupied .load <;> cases k : G.ports.occupied .store <;>
    simp [Geometry.familyOffset, Geometry.drawCount, occupiedFamilies, h, k,
      StraddleFamily.load, StraddleFamily.store] at occ ⊢

-- Cycle digits come before the conditional protection draw, record point,
-- bound weight and base digits. Only mirrored chunks consume two positions.
private theorem late_weights (occ : f ∈ occupiedFamilies G.ports)
    (w : {i // (G.shape f).cycleMirrored i = true} → F128)
    (b : Fin (G.cycleChunks f) → F128) :
    ∃ z : Draws G, (parameters G z f).cycleMirror = w ∧
      (parameters G z f).cyclePadding = b := by
  have span : G.familyOffset f + G.ports.cycleDrawCount f ≤ G.drawCount := by
    have h := late_space (G := G) occ
    unfold Geometry.familyDrawCount Geometry.baseMirrorStart Geometry.recordPointStart
      Geometry.protectionStart at h
    omega
  obtain ⟨v, cm, cp⟩ := digit_weights (G.shape f).cycleMirrored w b
  let z : Draws G := fun j => v (j.val - G.familyOffset f)
  have read (i : ℕ) (lt : i < G.ports.cycleDrawCount f) :
      drawOf z (G.familyOffset f + i) = v i := by
    have inside := Nat.lt_of_lt_of_le (Nat.add_lt_add_left lt _) span
    simp [drawOf, inside, z]
  refine ⟨z, ?_, ?_⟩
  · funext i
    have lt : chunkStart (G.shape f).cycleMirrored i.val < G.ports.cycleDrawCount f :=
      lt_of_le_of_lt (Nat.le_add_right _ _) (padding_lt _ _)
    exact (read _ lt).trans (cm i)
  · funext i
    have lt := padding_lt (G.shape f).cycleMirrored i
    change _ < G.ports.cycleDrawCount f at lt
    simp only [parameters, Nat.add_assoc, read _ lt, cp]

/-- Project the actual OneHot member without any decoding assumption.
Neither earlier point varies in this implication.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/draws.rs::draw_parameters` -/
theorem late_cycle_slice (I : Reduce.Ports.Epoch1.Input G) (T : Tables G) (f : StraddleFamily)
    (occ : f ∈ occupiedFamilies G.ports) (allLate : CycleSlice.AllLate I T) :
    CycleSlice T f (I.family f).linkPoint I.shared.link := by
  intro w b
  obtain ⟨z, hw, hb⟩ := late_weights (G := G) occ w b
  have h : (Reduce.Ports.Epoch1.oneHotMember G f I (parameters G z f)).sum T = 0 :=
    allLate z f occ .oneHot (by cases f <;> simp [kinds])
  rw [Reduce.Ports.Epoch1.cycle_certificate, hw, hb] at h
  exact h

/-- Select each rank by its Boolean vertex, keeping all cycle points
available for the mirror identities and all weights for digit isolation. -/
theorem cycle_recover (T : Tables G) (f : StraddleFamily)
    (allSlices : ∀ u r₃, CycleSlice T f u r₃) :
    ∀ g, CheckedPointer (bits := G.ports.logCycles) (T f g).cycleAux (selector G f g) := by
  intro g
  apply (certificate_iff _ _).mp
  intro r₃ w b
  have h := allSlices (vertexPoint g) r₃ w b
  simp only [select_slot] at h
  exact h

/-- The successful branch supplies the slice at every later choice of points. -/
theorem cycle_slice_of_checked (T : Tables G) (f : StraddleFamily)
    (checks : ∀ g, CheckedPointer (bits := G.ports.logCycles) (T f g).cycleAux (selector G f g)) :
    ∀ u r₃, CycleSlice T f u r₃ := by
  intro u r₃ w b
  exact Finset.sum_eq_zero fun g _ => mul_eq_zero_of_right _
    ((certificate_iff _ _).mpr (checks g) r₃ w b)

private theorem key_space {g : PortGeometry} (occ : f ∈ occupiedFamilies g) :
    keyStart g f + 2 + g.recordBits f ≤ linkDrawCount (keyPhase g) := by
  cases h : g.occupied .load <;> cases k : g.occupied .store <;> cases f <;>
    simp [keyStart, keyPhase, crossingLinks, Join.CrossingLinks.phase,
      Join.CrossingLinks.present, Join.CrossingLinks.drawCount, Join.crossingDraws,
      linkDrawCount, occupiedFamilies, h, k, StraddleFamily.load, StraddleFamily.store] at occ ⊢
  omega

-- Each occupied group starts with the two key coefficients. The store
-- starts at zero if the load is absent.
private theorem key_index {g : PortGeometry} (occ : f ∈ occupiedFamilies g) :
    ∃ index : Fin (g.recordBits f) ↪ Fin (linkDrawCount (keyPhase g)),
      ∀ r, keyPoint g (List.ofFn r) f = r ∘ index := by
  let start := keyStart g f + 2
  have fits (i : Fin (g.recordBits f)) : start + i.val < linkDrawCount (keyPhase g) :=
    Nat.lt_of_lt_of_le (Nat.add_lt_add_left i.isLt start) (key_space occ)
  let ix : Fin (g.recordBits f) → Fin (linkDrawCount (keyPhase g)) :=
    fun i => ⟨start + i.val, fits i⟩
  have unique : Function.Injective ix := by
    intro i j eq
    exact Fin.ext (Nat.add_left_cancel (show start + i.val = start + j.val from
      congrArg Fin.val eq))
  refine ⟨⟨ix, unique⟩, fun r => ?_⟩
  funext i
  change (List.ofFn r).getD (start + i.val) 0 = r (ix i)
  simp [List.getD, fits, ix]

open MvPolynomial

/-- A fixed bad table gives one residual, independent of the sampled link
vector, the cycle rounds, and all subsequent reports and challenges. -/
theorem cycle_residual {phase : Option LinkPhase} {t : ℕ} (T : Tables G) (f : StraddleFamily)
    (occ : f ∈ occupiedFamilies G.ports)
    (fit : phase = keyPhase G.ports) (time : G.ports.logCycles = t)
    (bad : ¬ ∀ g, CheckedPointer (bits := G.ports.logCycles) (T f g).cycleAux (selector G f g)) :
    ∃ p : ConfiguredResidual phase t, p ≠ 0 ∧ (∀ i, p.degreeOf (.inr i) ≤ 2) ∧
      (∑ j, p.degreeOf (.inl j)) ≤ G.recordBits f ∧
      ∀ (r : Fin (linkDrawCount phase) → F128) (x : Fin t → F128),
        CycleSlice T f (keyPoint G.ports (List.ofFn r) f) (x ∘ Fin.cast time) →
          eval (Sum.elim r x) p = 0 := by
  classical
  subst phase t
  obtain ⟨index, eq⟩ := key_index occ
  by_contra no
  apply bad
  apply cycle_recover T f
  intro u x w b
  let val := fun (g : Vertex (G.recordBits f)) (y : Fin G.ports.logCycles → F128) =>
    certificate (bits := G.ports.logCycles) (T f g).cycleAux (selector G f g) y w b
  obtain ⟨p, deg, total, hp⟩ := weighted_poly index val (fun _ => certificate_poly _ _ _ _)
  have zero : p = 0 := by
    by_contra ne
    refine no ⟨p, ne, deg, total, ?_⟩
    intro r y h
    rw [hp, ← eq r]
    exact h w b
  have h := hp (Function.extend index u 0) x
  rw [Function.extend_comp index.injective, zero, map_zero] at h
  exact h.symm

open Integer.Bridge Ledger Ledger.Epoch1
open Reduce.Cycles (TableView)
open private CycleSource.link_fields from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.PendingMembers

variable {a : Admitted} {o : ConfiguredOracles a} {v : TableView a o.bundle} {p : Placement v}

/-- For the raw placed bits, choose the failing family before the link draw.
The same residual works at every subsequent batch output, crossing weight
and memory return. The degree fits the existing occupied link groups. -/
theorem Native.cycle_residual_of_failure (plan : Native o p) {shape : ReplayShape}
    (dims : CycleDimensions plan.host shape) (data : o.bundle.Data)
    (bad : ¬ ∀ family ∈ occupiedFamilies (portGeometry p.frame), ∀ g,
      CheckedPointer (bits := p.frame.logT) (placedRows p.frame (p.bit data) family g).cycleAux
        (selector (.ofPlaced p.frame) family g)) :
    ∃ q : ConfiguredResidual plan.host.phase a.logT, q ≠ 0 ∧
      (∀ i, q.degreeOf (.inr i) ≤ 2) ∧
      (∑ j, q.degreeOf (.inl j)) ≤ phaseLoss shape.linkGroups ∧
      ∀ (y : CycleResult plan.host plan.source.links p)
        (claims : MemoryClaims (geometry := portGeometry p.frame) plan.source.native v
          ((Crossings.fromRouter y.after).sources plan.source.records)),
        CycleSlice.AllLate (y.ports plan.source.records claims) (placedRows p.frame (p.bit data)) →
        let out := (keyBatch plan.host plan.source.links).joinOutput y.result
        eval (Sum.elim out.linked.links.draws out.point) q = 0 := by
  obtain ⟨family, h⟩ := not_forall.mp bad
  obtain ⟨occ, fail⟩ := not_imp.mp h
  have fit := matchesGeometry_of_families plan.host (geometry := .ofPlaced p.frame)
    plan.source.families
  obtain ⟨q, ne, deg, total, van⟩ := cycle_residual (G := .ofPlaced p.frame)
    (placedRows p.frame (p.bit data)) family occ fit.phase p.trace fail
  refine ⟨q, ne, deg, total.trans ((Nat.le_succ _).trans
    (plan.key_degree_le_loss dims family occ)), ?_⟩
  intro y claims allLate out
  have slice := late_cycle_slice _ _ family occ allLate
  obtain ⟨_, point, _⟩ := CycleSource.link_fields plan.source y claims family
    (List.mem_filter.mp occ).2
  have cycle : (y.ports plan.source.records claims).shared.link = out.point ∘ Fin.cast p.trace := by
    change plan.host.cyclePoint y.after.output ∘ Fin.cast p.trace = _
    rw [y.same]
    exact congrArg (fun x => x ∘ Fin.cast p.trace) (plan.source.output_points out).2.1
  apply van
  rw [point, cycle] at slice
  exact slice

open scoped ENNReal NNReal Interactive.Choreo.ProtocolNotation
open OracleComp Sumcheck CoreDefinitions
open Router.Slots (Checked)

namespace CycleSlice

open private Core.members Core.combine Core.rounds from
  BinaryJoltQed.Piop.Router.Cycles.Proofs.ConfiguredCore

attribute [local instance] Router.Cycles.fieldComparison Router.Cycles.lawfulFieldComparison

section CoreRounds

variable {B : OracleBundle} {S : Type} (batch : MemberBatch a B S)
    (lead : Fin batch.count) (input : S) (q : MvPolynomial (Fin a.logT) F128)

-- The lead prefix is enough. This branch needs no claim about the other
-- members, the sum, or the truth of a reported opening.
private def remaining (k : ℕ) :
    Set ((F128 × (Core.members batch input).Stmt k) × ((Core.members batch input).Oracle k).Data) :=
  {x | Residual.Vanishes q (x.1.2.2 lead).val k}

private theorem step_sound (deg : ∀ i, q.degreeOf i ≤ 2) (k : ℕ) :
    (Choreo.oracleVerifier
      ((Core.members batch input).roundWith ![0, 1] quinticCodec k)).rbrSoundnessUsing
      (remaining batch lead input q (k + 1)) (remaining batch lead input q k)
      ⟨Choreo.uniformDraw quinticCodec.roundProtocolSpec⟩
      (fun _ => (((5 : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞)) := by
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _
    fun ⟨⟨s, stmt⟩, tables⟩ failed => .messageKeep fun msg => ?_
  refine .oracleChallenge (fun r => Residual.Vanishes q ((stmt.2 lead).val ++ [r]) k)
    (fun _ => Residual.step q deg (stmt.2 lead).val k failed) fun r =>
      .done fun bad acc => bad ?_
  erw [Choreo.oracleVerifier_validAcceptance_iff] at acc
  exact acc.2

private theorem loop_sound (deg : ∀ i, q.degreeOf i ≤ 2) (n : ℕ) :
    (Choreo.oracleVerifier
      ((Core.members batch input).sumcheckWith ![0, 1] quinticCodec n)).rbrSoundnessUsing
      (remaining batch lead input q n) (remaining batch lead input q 0)
      ⟨Choreo.uniformDraw (quinticCodec.sumcheckProtocolSpec n)⟩
      (quinticCodec.sumcheckRbrError n) := by
  refine Choreo.rbrSoundness_repeatDown (T := fun k => F128 × (Core.members batch input).Stmt k)
    (B := (Core.members batch input).Oracle) (W := fun _ => Unit)
    (p := fun _ => quinticCodec.roundProtocolSpec) n
    (fun k => (Core.members batch input).roundWith ![0, 1] quinticCodec k)
    ((Core.members batch input).sumcheckWith ![0, 1] quinticCodec 0)
    (remaining batch lead input q) _ (fun k => step_sound batch lead input q deg k.val) ?_
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨x, d⟩ h =>
    .done fun _ acc => h ?_
  erw [Choreo.oracleVerifier_validAcceptance_iff] at acc
  exact acc.2

private theorem rounds_sound (deg : ∀ i, q.degreeOf i ≤ 2) :
    (Choreo.oracleVerifier (Core.rounds batch input)).rbrSoundnessUsing
      {x | (x.1, fun _ => x.2) ∈ remaining batch lead input q a.logT}
      (remaining batch lead input q 0)
      ⟨Choreo.uniformDraw (quinticCodec.sumcheckProtocolSpec a.logT)⟩
      (quinticCodec.sumcheckRbrError a.logT) := by
  apply sound_of_pointwise
  rintro ⟨x, d⟩ failed
  refine soundAt_of_verifier (loop_sound batch lead input q deg a.logT)
    (x, fun _ => d) failed ?_
  intro tr acc
  erw [Choreo.oracleVerifier_validAcceptance_iff] at acc ⊢
  unfold Core.rounds Choreo.withInputOracles at acc
  erw [Choreo.eval_mapBundle] at acc
  exact acc

-- Keep both epoch-1 guards between the opening and the terminal check.
private def checkedReport (fits ports : Bool) :
    Choreo.OracleScript (F128 × (Core.members batch input).Stmt 0)
      ((Core.members batch input).Oracle 0) batch.Out B
      (OracleProtocolSpec.message batch.Opening fun _ => OracleProtocolSpec.done) Unit Unit :=
  protocol
    input (s, (β, fixed)), oracles tables
    prover sends opening : batch.Opening :=
      batch.openingAt input (FixedCycleCoordinates.toPoint (fixed lead)) (tables lead)
    verifier checks "ProofShape: bigint coverage tail" : fits = true
    verifier checks "router.cycles:ports: a port link needs inc_link and Advice(r_3)" :
      ports = true
    verifier checks "router cycles" :
      s = ∑ k, β k * batch.terminal input (FixedCycleCoordinates.toPoint (fixed lead)) opening k
    output batch.output input (FixedCycleCoordinates.toPoint (fixed lead)) opening,
      oracles (OracleMap.component _ lead).comp tables

private theorem checked_core (fits ports : Bool) (d : B.Data)
    (deg : ∀ i, q.degreeOf i ≤ 2) (post : batch.Out → Prop)
    (finish : ∀ x opening, post (batch.output input x opening) → eval x q = 0) :
    Checked (checkedCore a batch lead fits ports input) d (q = 0) (fun out _ => post out)
      (configuredCoreRoundError a.logT batch.count batch.Opening) := by
  have blocks : checkedCore a batch lead fits ports input =
      (Core.combine batch input ()).bind fun claim =>
        (Core.rounds batch input claim).bind (checkedReport batch lead input fits ports) := rfl
  rw [blocks]
  unfold configuredCoreRoundError
  refine Checked.bind (s := Core.combine batch input ())
    (mid := fun x _ => Residual.Vanishes q (x.2.2 lead).val a.logT)
    ?_ (fun claim data => ?_)
  · refine ⟨.oracleChallenge (fun _ : Fin batch.count → F128 => q = 0) (fun bad => ?_)
      fun _ => .done fun h ok => h (Residual.initial q deg ok.2)⟩
    exact (prEvent_eq_zero_of_forall_not _ _ (fun _ => bad)).trans_le bot_le
  · refine Checked.bind (s := Core.rounds batch input claim)
      (k := checkedReport batch lead input fits ports)
      (mid := fun x _ => Residual.Vanishes q (x.2.2 lead).val 0)
      (Checked.of_sound (rounds_sound batch lead input q deg) (fun h => h) (fun _ h => h)) ?_
    intro x tables
    refine ⟨.messageKeep fun opening => .done fun failed ok => failed ?_⟩
    intro y
    let fixed : FixedCycleCoordinates a 0 := x.2.2 lead
    rw [show y = Fin.elim0 from Subsingleton.elim _ _]
    exact (congrArg (fun z => eval z q) (columnPoint_fixed fixed)).trans
      (finish fixed.toPoint opening ok.2)

end CoreRounds

private theorem restrict_eval {phase : Option LinkPhase} (q : ConfiguredResidual phase a.logT)
    (links : LinkData phase) (x : Fin a.logT → F128) :
    eval x (restrictLinks q links) = eval (Sum.elim links.draws x) q := by
  unfold restrictLinks
  rw [← aeval_eq_eval, aeval_bind₁, aeval_eq_eval]
  have point : (fun i => aeval x (Sum.elim (fun j => C (links.draws j)) X i)) =
      Sum.elim links.draws x := by
    funext i
    cases i <;> simp
  rw [point]

private theorem checked_after {S : Type} {phase : Option LinkPhase}
    (native : NativeConfiguration a o S phase) (fits ports : Bool)
    (q : ConfiguredResidual phase a.logT) (deg : ∀ i, q.degreeOf (.inr i) ≤ 2)
    (post : native.batch.Out → Prop)
    (finish : ∀ (l : LinkedStatement S phase) x opening,
      post (native.batch.output l x opening) → eval (Sum.elim l.links.draws x) q = 0)
    (l : LinkedStatement S phase) (d : o.bundle.Data) :
    Checked (checkedCore a (native.batch.withHosted a none)
      (native.batch.firstRouter a none) fits ports l) d (restrictLinks q l.links = 0)
      (fun out _ => post out)
      (configuredCoreRoundError a.logT native.batch.count native.batch.Opening) := by
  refine checked_core (native.batch.withHosted a none) (native.batch.firstRouter a none)
    l (restrictLinks q l.links) fits ports d
    (fun i => (Residual.degree_restrict q l.links.draws i).trans (deg i)) post ?_
  intro x opening h
  rw [restrict_eval (a := a)]
  exact finish l x opening h

-- The prover supplies targets after the full link vector. They do not
-- enter the event tested at that vector. No phase means no such charge.
private theorem checked_protocol {S : Type} {phase : Option LinkPhase}
    (native : NativeConfiguration a o S phase) (fits ports : Bool)
    (q : ConfiguredResidual phase a.logT) (deg : ∀ i, q.degreeOf (.inr i) ≤ 2)
    (loss : ℕ) (budget : (∑ j, q.degreeOf (.inl j)) ≤ loss)
    (post : native.batch.Out → Prop)
    (finish : ∀ (l : LinkedStatement S phase) x opening,
      post (native.batch.output l x opening) → eval (Sum.elim l.links.draws x) q = 0)
    (x : S) (d : o.bundle.Data) :
    Checked (checkedProtocol a fits ports phase native none x) d (q = 0)
      (fun out _ => post out)
      (configuredRoundError a.logT (nodeError loss) phase native.batch.count native.batch.Opening) := by
  cases phase with
  | none =>
    exact (checked_after native fits ports q deg post finish x d).weaken
      (fun h => Residual.empty_restrict q h) (fun _ _ h => h)
  | some phase =>
    have link : Checked (Router.Cycles.linkPhase a phase native x) d (q = 0)
        (fun l _ => restrictLinks q l.links = 0) (fun _ => nodeError loss) := by
      refine ⟨.oracleChallenge (fun r : Fin phase.draws → F128 => Residual.restrict q r = 0)
        (fun bad => ?_) fun _ => .messageKeep fun _ => .done fun h ok => h ok.2⟩
      change Pr{let r ← $ᵗ (Fin phase.draws → F128)}[Residual.restrict q r = 0] ≤ nodeError loss
      exact (Residual.prob_restrict q bad).trans
        (ENNReal.div_le_div_right (Nat.cast_le.mpr budget) _)
    exact Checked.bind (k := checkedCore a (native.batch.withHosted a none)
      (native.batch.firstRouter a none) fits ports) link
      (checked_after native fits ports q deg post finish)

private theorem key_output (host : JoinHost a o) (links : CycleKeys host)
    (l : LinkedStatement host.Statement host.phase) (x : Fin a.logT → F128) :
    let b := keyBatch host links
    ∀ opening,
      let out := b.joinOutput (b.batch.output l x opening)
      out.linked = l ∧ out.point = x := by
  unfold keyBatch
  split <;> exact fun _ => ⟨rfl, rfl⟩

private theorem run_checked {host : JoinHost a o} (s : CycleSource host p)
    (q : ConfiguredResidual host.phase a.logT) (deg : ∀ i, q.degreeOf (.inr i) ≤ 2)
    (loss : ℕ) (budget : (∑ j, q.degreeOf (.inl j)) ≤ loss)
    (x : host.Statement) (d : o.bundle.Data) :
    Checked (host.runWith s.checkedBatch x) d (q = 0)
      (fun result _ =>
        let out := (keyBatch host s.links).joinOutput result
        eval (Sum.elim out.linked.links.draws out.point) q = 0)
      (host.runRoundError (nodeError loss) s.checkedBatch) := by
  let b := s.checkedBatch
  let post := fun result : b.batch.Out =>
    let out := (keyBatch host s.links).joinOutput result
    eval (Sum.elim out.linked.links.draws out.point) q = 0
  have finish (l : LinkedStatement host.Statement host.phase) point opening
      (h : post (b.batch.output l point opening)) : eval (Sum.elim l.links.draws point) q = 0 := by
    obtain ⟨hl, hx⟩ := key_output host s.links l point opening
    change eval (Sum.elim ((keyBatch host s.links).joinOutput
      ((keyBatch host s.links).batch.output l point opening)).linked.links.draws
      ((keyBatch host s.links).joinOutput
        ((keyBatch host s.links).batch.output l point opening)).point) q = 0 at h
    rwa [hl, hx] at h
  have cert := checked_protocol b.toNativeConfiguration host.registered.bigintFits
    host.membersOpen q deg loss budget post finish x d
  have body := Checked.bind (q := OracleProtocolSpec.done)
    (k := fun r => Choreo.done r (OracleMap.id o.bundle))
    (post := fun r _ => post r) (cost := fun _ => 0) cert
    (fun _ _ => ⟨.done fun bad ok => bad ok.2⟩)
  obtain ⟨tree⟩ := body
  refine ⟨tree.weaken (fun h => h) ?_⟩
  intro tr ok
  unfold JoinHost.runWith at ok
  erw [Choreo.eval_check] at ok
  exact ⟨fun chk hc => ok.1 chk (List.mem_cons_of_mem _ hc), ok.2⟩

end CycleSlice

/-- Protect the bad cycle-pointer branch through the actual checked batch.
The output condition is a continuation test at the very same result.
No truth of any semantic opening is required on this branch, and the
ledger's link, batching and cycle nodes are used only once. -/
theorem Native.checked_cycle_failure (plan : Native o p) {shape : ReplayShape}
    (dims : CycleDimensions plan.host shape) (x : plan.host.Statement) (data : o.bundle.Data)
    (bad : ¬ ∀ family ∈ occupiedFamilies (portGeometry p.frame), ∀ g,
      CheckedPointer (bits := p.frame.logT) (placedRows p.frame (p.bit data) family g).cycleAux
        (selector (.ofPlaced p.frame) family g)) :
    Checked (plan.host.runWith plan.source.checkedBatch x) data False
      (fun result _ => ∃ (y : CycleResult plan.host plan.source.links p),
        y.result = result ∧
        ∃ claims : MemoryClaims (geometry := portGeometry p.frame) plan.source.native v
          ((Crossings.fromRouter y.after).sources plan.source.records),
          CycleSlice.AllLate (y.ports plan.source.records claims) (placedRows p.frame (p.bit data)))
      (plan.host.runRoundError (nodeError (phaseLoss shape.linkGroups)) plan.source.checkedBatch) := by
  obtain ⟨q, ne, deg, budget, van⟩ := plan.cycle_residual_of_failure dims data bad
  refine (CycleSlice.run_checked plan.source q deg _ budget x data).weaken ne ?_
  rintro result _ ⟨y, rfl, claims, allLate⟩
  exact van y claims allLate

end BinaryJoltQed.Piop.Composition.Epoch1
