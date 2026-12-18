import BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.Links
import BinaryJoltQed.Piop.Integer.Records.Proofs.DrawTests
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Parameters

/-!
# Soundness of the joint straddle link draw

Each occupied family uses three linear coefficients and one multilinear
record point. If the two link sums disagree for some draw, the discrepancy of
one family bounds the probability of agreement at a uniform draw. All members
before the straddle links have claims independent of this draw.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Interaction OracleComp Verifier.Transcript Router Reduce.Ports
open Integer.Bridge Integer.Records.DrawProof
open scoped ENNReal

/-- The ledger charges the record dimension plus one for each link relation,
then takes the maximum over occupied families. -/
def straddleLinkLoss (g : PortGeometry) : ℕ :=
  Ledger.phaseLoss (Ledger.parameterGroups
    ((occupiedFamilies g).map fun f => [.linear 3, .point (g.recordBits f)]))

namespace LinkProof

open Ledger
open Reduce.Ports.Parameters
open private charged charged_append point_charge le_fold_max from BinaryJoltQed.Piop.Reduce.Ports.Proofs.Parameters

variable {g : PortGeometry} {f : StraddleFamily} {n T : ℕ}

/-- The coefficient triple has a single relation tag, including for a one-slot family. -/
private theorem triple_charge {r : ℕ} {gs : List ChallengeGroup}
    (h : ⟨.linear 3, [r]⟩ ∈ gs) : charged r gs ≤ phaseLoss gs := by
  let bits := (gs.flatMap fun group => group.relations.map relationBit).dedup
  have hb : relationBit r ∈ bits :=
    List.mem_dedup.mpr (List.mem_flatMap.mpr ⟨_, h, by simp⟩)
  have hn : bits.isEmpty ≠ true := fun he => by simp [List.isEmpty_iff.mp he] at hb
  unfold phaseLoss
  rw [ite_eq_right hn]
  exact le_fold_max (List.mem_map.mpr ⟨_, hb, rfl⟩)

theorem degree_le_loss (hf : f ∈ occupiedFamilies g) :
    g.recordBits f + 1 ≤ straddleLinkLoss g := by
  let groups := (occupiedFamilies g).map fun k =>
    [GroupKind.linear 3, .point (g.recordBits k)]
  have h : [GroupKind.linear 3, .point (g.recordBits f)] ∈ groups.zipIdx.map Prod.fst := by
    rw [List.zipIdx_map_fst]
    exact List.mem_map_of_mem hf
  obtain ⟨⟨l,r⟩, hm, he⟩ := List.mem_map.mp h
  change l = _ at he
  subst l
  obtain ⟨s,t,hst⟩ := List.mem_iff_append.mp hm
  change _ ≤ phaseLoss (parameterGroups groups)
  unfold parameterGroups
  rw [hst, List.flatMap_append, List.flatMap_cons]
  refine le_trans ?_ (triple_charge (r := r) ?_)
  · simp only [List.flatMap_cons, charged_append, point_charge]
    have hw : charged r (Ledger.group (.linear 3) r) = 1 := by
      simp [charged, Ledger.group, GroupKind.len, GroupKind.loss]
    omega
  · simp [Ledger.group, GroupKind.len]

private theorem coordinate (j : ℕ) :
    Low 1 (fun x : Fin n → F128 => (List.ofFn x).getD j 0) := by
  have eq (x : Fin n → F128) :
      (List.ofFn x).getD j 0 = Integer.Records.drawAt x j := by
    by_cases h : j < n <;> simp [List.getD, Integer.Records.drawAt, h]
  simp_rw [eq]
  exact Low.draw _

variable (g : PortGeometry) (f : StraddleFamily)

private theorem point_low (v : Vertex (g.recordBits f)) :
    Low (g.recordBits f) (fun x : Fin n → F128 =>
      equalityWeight (recordPoint g (List.ofFn x) f) (vertexPoint v)) := by
  unfold equalityWeight Protocol.eq
  exact Low.product fun i => ((Low.const 1).add (coordinate (linkStart g f + 3 + i.val))).add
    (Low.const (vertexPoint v i))

private theorem triple_low (a b c : F128) :
    Low 1 (fun x : Fin n → F128 =>
      let α := coefficients g (List.ofFn x) f
      α.kind * a + α.address * b + α.value * c) :=
  (((coordinate (linkStart g f + 0)).scale a).add
    ((coordinate (linkStart g f + 1)).scale b)).add ((coordinate (linkStart g f + 2)).scale c)

variable (slot : Fin 17 → F128) (table : PortTables g)
  (cols : Straddle.LinkColumn → Fin T → F128)

/-- The trace side uses only the committed tables, the slot point and the link draw. -/
def traceTarget (draws : List F128) : F128 :=
  ∑ cycle : Fin T,
    (∑ record, let row := table f record
      equalityWeight (recordPoint g draws f) (vertexPoint record) * row.selectorSum *
        Reduce.Ports.cycleProduct (pointerReads g f) (indexPoint g.logCycles cycle.val) row) *
      Straddle.linkValue (if f = .load then .load else .store) (coefficients g draws f)
        (cols .code cycle) (cols .address cycle) (cols .rdPre cycle) (cols .inc cycle)

/-- The two sides use one degree per record coordinate and one for the coefficient triple. -/
private theorem record_low :
    Low (g.recordBits f + 1) (fun x : Fin n → F128 =>
      linkTarget g slot table (List.ofFn x) f) := by
  unfold linkTarget
  refine Low.sum _ fun i => ?_
  exact (point_low g f i).mul (triple_low g f _ _ _)

private theorem trace_low :
    Low (g.recordBits f + 1) (fun x : Fin n → F128 =>
      traceTarget g f table cols (List.ofFn x)) := by
  unfold traceTarget
  refine Low.sum _ fun j => Low.mul (Low.sum _ fun i => ?_) ?_
  · exact ((point_low g f i).scale _).scale _
  · exact triple_low g f _ _ _

variable {g}

/-- Equality of the two sums in every occupied family. -/
def matching (slot : Fin 17 → F128) (table : PortTables g)
    (cols : Straddle.LinkColumn → Fin T → F128) (draws : List F128) : Prop :=
  ∀ family ∈ occupiedFamilies g, linkTarget g slot table draws family =
    traceTarget g family table cols draws

theorem matching_bound {slot : Fin 17 → F128} {table : PortTables g}
    {cols : Straddle.LinkColumn → Fin T → F128}
    (bad : ¬ ∀ x : Fin n → F128, matching slot table cols (List.ofFn x)) :
    Pr{let x ← $ᵗ (Fin n → F128)}[matching slot table cols (List.ofFn x)] ≤
      nodeError (straddleLinkLoss g) := by
  obtain ⟨x, hx⟩ := not_forall.mp bad
  obtain ⟨family, h⟩ := not_forall.mp hx
  obtain ⟨mem, ne⟩ := not_imp.mp h
  obtain ⟨p, degree, eval⟩ := (record_low (n := n) g family slot table).sub
    (trace_low g family table cols)
  have nz : p ≠ 0 := by
    rintro rfl
    exact ne (sub_eq_zero.mp ((eval x).symm.trans (map_zero _)))
  refine le_trans ?_ (prEvent_eval_eq_zero_univ_le_div p nz (degree.trans (degree_le_loss mem)))
  exact prEvent_mono _ _ _ fun y hy => (eval y).trans (sub_eq_zero.mpr (hy family mem))


variable {admitted : Verifier.Admitted} {bundle : OracleBundle}

/-- Before the prover supplies its targets, the verifier has fixed both link sums. -/
private theorem sound_of_matching {oracles : Cycles.ConfiguredOracles admitted}
    {ph : Option Cycles.LinkPhase} (batch : Cycles.NativeConfiguration admitted oracles Unit ph)
    (g : PortGeometry) (slot : Fin 17 → F128) (tables : oracles.bundle.Data → PortTables g)
    (cols : oracles.bundle.Data → Straddle.LinkColumn → Fin (2 ^ admitted.logT) → F128)
    (fixed : oracles.bundle.Data → Prop)
    (proj : ∀ linked data, (linked,data) ∈ Cycles.configuredCoreInputLanguage batch none →
       fixed data ∧ matching slot (tables data) (cols data) (List.ofFn linked.links.draws))
    (intro' : ∀ data, fixed data → (∀ x : Fin (Cycles.linkDrawCount ph) → F128,
         matching slot (tables data) (cols data) (List.ofFn x)) →
       ((),data) ∈ Cycles.configuredInputLanguage ph batch none) :
    Cycles.LinkPhaseSound (nodeError (straddleLinkLoss g)) ph batch none := by
  cases ph with
  | none => trivial
  | some ph =>
    rw [Cycles.LinkPhaseSound]
    refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨⟨⟩, data⟩ bad => ?_
    let good := fun x : Fin ph.draws → F128 =>
      fixed data ∧ matching slot (tables data) (cols data) (List.ofFn x)
    refine .oracleChallenge good (fun _ => ?_) fun r => .messageKeep fun targets =>
      .done fun hn ha => hn ?_
    · change Pr{let x ← $ᵗ (Fin ph.draws → F128)}[good x] ≤ nodeError (straddleLinkLoss g)
      by_cases hs : fixed data
      · have fail : ¬ ∀ x : Fin ph.draws → F128,
            matching slot (tables data) (cols data) (List.ofFn x) := fun h => bad (intro' data hs h)
        exact (prEvent_mono _ _ _ fun _ h => h.2).trans (matching_bound fail)
      · exact (prEvent_eq_zero_of_forall_not _ _ fun _ h => hs h.1).trans_le bot_le
    · erw [Choreo.oracleVerifier_validAcceptance_iff] at ha
      exact proj (Cycles.LinkedInput.mk () r targets) data ha.2

private def zeroStatement : (ph : Option Cycles.LinkPhase) → Cycles.LinkedStatement Unit ph
  | none => ()
  | some _ => Cycles.LinkedInput.mk () 0 0

open private Straddle.initial_link_claim from BinaryJoltQed.Piop.Straddle.Proofs.Link
open Integer.Bridge.AdapterProofs
open private forall_append from BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Adapter
open private input_of_honest_targets from BinaryJoltQed.Piop.Composition.Proofs.Honest.Slots

variable (native : Memory.Bytecode.NativeConfiguration admitted)
    (trace : bundle.Data → BitTable admitted) (records : bundle.Data → List Rv64i.StraddleRecord)
    (input : Cycles.Input admitted) (tables : bundle.Data → PortTables g)

private theorem order :
    straddleFamilies (g.occupied .load) (g.occupied .store) = occupiedFamilies g := by
  simp only [straddleFamilies, occupiedFamilies, List.filter_cons, List.filter_nil]
  cases g.occupied .load <;> cases g.occupied .store <;> rfl

private theorem member_sum (linked : Cycles.LinkedStatement Unit (linkPhase g))
    (data : bundle.Data) (i : Fin (straddleFamilies (g.occupied .load) (g.occupied .store)).length) :
    let s := links (bundle := bundle) g native trace tables input
    ((s.claim linked i, Cycles.FixedCycleCoordinates.initial admitted), data) ∈
      (s.member linked i).toSummand.language ![0,1] admitted.logT ↔
      traceTarget g ((occupiedFamilies g).getD i.val .load) (tables data)
        (s.shared (zeroStatement (linkPhase g)) data) (List.ofFn linked.links.draws) =
      (linkTargets linked.links).getD i.val 0 := by
  intro s
  let family := (occupiedFamilies g).getD i.val .load
  have same : family =
      (straddleFamilies (g.occupied .load) (g.occupied .store)).get i := by
    dsimp only [family]
    rw [← order]
    simp [List.getD, i.isLt]
  have kind : (if family = .load then Straddle.Family.load else .store) = family := by
    cases family <;> rfl
  refine (Straddle.initial_link_claim admitted.logT
    ((straddleFamilies (g.occupied .load) (g.occupied .store)).get i)
    (s.coefficients linked i) (s.tables linked i data) (s.claim linked i)).trans ?_
  unfold traceTarget
  rw [← same, kind]
  rfl


/-- Appending the straddle members preserves the input obligations of the earlier
members. Those obligations are independent of the fresh link draws and targets. -/
private theorem sound_attached (advice : Bool)
    (pre : Cycles.NativeBatch admitted ⟨bundle, trace⟩ Unit (linkPhase g))
    (project : pre.Opening → CycleValues advice (g.occupied .load) (g.occupied .store))
    (static : ∀ linked linked' data, (linked,data) ∈ pre.toMemberBatch.inputLanguage →
      (linked',data) ∈ pre.toMemberBatch.inputLanguage) :
    let batch := { nativeRouter (bundle := bundle) native trace records input g tables advice with
      batch := attachStraddles pre project (links (bundle := bundle) g native trace tables input) }
    Cycles.LinkPhaseSound (nodeError (straddleLinkLoss g)) (linkPhase g) batch none := by
  intro batch
  let s := links (bundle := bundle) g native trace tables input
  let P (data : bundle.Data) (a : F128) (m : Cycles.CycleMember admitted bundle) :=
    ((a, Cycles.FixedCycleCoordinates.initial admitted), data) ∈
      m.toSummand.language ![0, 1] admitted.logT
  have size : ((linkPhase g).map Cycles.LinkPhase.targetCount).getD 0 =
      (occupiedFamilies g).length := by
    simp only [linkPhase, occupiedFamilies, List.filter_cons, List.filter_nil]
    cases g.occupied .load <;> cases g.occupied .store <;> rfl
  have index (family : StraddleFamily) (mem : family ∈ occupiedFamilies g) :
      (occupiedFamilies g).getD ((occupiedFamilies g).idxOf family) .load = family := by
    have bound := List.idxOf_lt_length_of_mem mem
    simp only [List.getD, List.getElem?_eq_getElem bound, List.getElem_idxOf, Option.getD_some]
  apply sound_of_matching batch g input.slotPoint tables (s.shared (zeroStatement (linkPhase g)))
    (fun data => ∀ linked, (linked,data) ∈ pre.toMemberBatch.inputLanguage)
  · intro linked data core
    obtain ⟨prev, checked⟩ := (forall_append (P data) (pre.claim linked) (s.claim linked)
      (pre.member linked) (s.member linked)).mp core.1
    refine ⟨fun linked' => static linked linked' data prev, ?_⟩
    intro family mem
    let i : Fin (straddleFamilies (g.occupied .load) (g.occupied .store)).length :=
      ⟨(occupiedFamilies g).idxOf family, by rw [order]; exact List.idxOf_lt_length_of_mem mem⟩
    have eq := (member_sum (bundle := bundle) native trace input tables linked data i).mp (checked i)
    dsimp only [i] at eq
    rw [index family mem] at eq
    exact (core.2 family mem).symm.trans eq.symm
  · intro data prev agree
    have families : batch.familyHolds () data := fun family mem linked =>
      agree linked.links.draws family mem
    apply input_of_honest_targets batch g input.slotPoint tables data size rfl families
    intro linked targets
    constructor
    · change ∀ i, P data (Fin.append (pre.claim linked) (s.claim linked) i)
        (Fin.append (pre.member linked) (s.member linked) i)
      apply (forall_append (P data) _ _ _ _).mpr
      refine ⟨prev linked, fun i => ?_⟩
      have bound : i.val < (occupiedFamilies g).length := by rw [← order]; exact i.isLt
      have mem : (occupiedFamilies g).getD i.val .load ∈ occupiedFamilies g := by
        simp only [List.getD, List.getElem?_eq_getElem bound, Option.getD_some]
        exact List.getElem_mem _
      apply (member_sum (bundle := bundle) native trace input tables linked data i).mpr
      exact (agree linked.links.draws _ mem).symm.trans (targets ⟨i.val, bound⟩).symm
    · intro family mem
      have target := targets ⟨_, List.idxOf_lt_length_of_mem mem⟩
      dsimp only at target
      rw [index family mem] at target
      exact target

/-- The configured router without an M gather pays exactly the straddle link error. -/
theorem withoutGather_link_sound {view : Reduce.Cycles.TableView admitted bundle}
    (placement : PortPlacement g view) :
    Cycles.LinkPhaseSound (nodeError (straddleLinkLoss g)) (linkPhase g)
      (withoutGather native trace records placement input) none := by
  let base := nativeRouter (bundle := bundle) native trace records input g placement.tables false
  exact sound_attached (bundle := bundle) native trace records input placement.tables false
    base.batch (fun x => x) (fun _ _ _ h => h)

open Integer

/-- The gather claims use only the slot record and leave the link error unchanged. -/
theorem gatherHost_link_sound {shape : Spec.Shape} (inst : Spec.Instance shape)
    (view : BridgeView bundle)
    (placement : PortPlacement (portGeometry inst view.straddleLoad view.straddleStore)
      (committedTable view))
    (coverage : CoverageOutput view.logRecords view.sourceCount view.registration.endpointCount)
    (record : SlotRecord view) (reads : List BridgeRead) :
    let geometry := portGeometry inst view.straddleLoad view.straddleStore
    let host := gatherHost inst view placement coverage record reads
    Cycles.LinkPhaseSound (nodeError (straddleLinkLoss geometry)) (linkPhase geometry)
      host.configured none := by
  intro geometry host
  exact sound_attached (bundle := bundle) view.bytecode view.trace view.straddles record.projectInput
    placement.tables true host.gatherBatch (fun opening => host.values opening.1) (fun _ _ _ h => h)

end LinkProof

end BinaryJoltQed.Piop.Composition.Configured
