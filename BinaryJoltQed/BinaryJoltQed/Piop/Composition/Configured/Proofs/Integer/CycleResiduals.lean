import BinaryJoltQed.Piop.Composition.Configured.Proofs.Integer.CycleResiduals.Pointer
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Live
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Empty
import BinaryJoltQed.Piop.Integer.Proofs.Shared.Cycle
import BinaryJoltQed.Piop.Integer.Records.Proofs.Witness

/-!
# Advice coverage and pointer selection through the configured router

Without a reservation the memory opening forces the advice selector to vanish.
With a reservation the preparation check binds the count to the same opening
and tests every pointer, including padding. The prefixed slots and registration
then supply the native endpoints and membership on the original commitment.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured.CycleResiduals

open Interactive Interaction Protocol Hosted Integer Integer.Bridge Router Reduce.Ports
open Verifier.Transcript LinkProof Ledger
open private bridge_mle from BinaryJoltQed.Piop.Composition.Proofs.Interfaces
open private LinkProof.gather_eval LinkProof.native_keeps from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Slots
open private LivePlan.pointer_cost from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Bridge
open private skip from BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Empty

variable {s : Spec.Shape} {inst : Spec.Instance s} {B : OracleBundle}

set_option maxRecDepth 4096
set_option maxHeartbeats 800000

/-- The native slot protocol preserves the oracle. M step 1 applies this to the
fixed advice table checked by the following cycle batch. -/
private theorem through_slots {dom : Router.Slots.TraceDomain} (r : Slots.NativeRouting dom B)
    (x : Slots.Input dom) (data : B.Data) (rest : Slots.Output dom → Batches B) {P : Prop}
    (tail : ∀ out, (rest out).Proves s data P) :
    (Batches.applyBatch (Slots.configuredProtocol dom r [] noMembers) x
      (PhaseMap.hosted .routerSlots 2) rest).Proves s data P := by
  refine Batches.proves_step (M := fun _ => P) (.direct fun _ h => h.2) ?_
  intro tr
  obtain ⟨out, _, result⟩ := LinkProof.native_keeps r x data tr
  erw [result]
  exact tail out

/-- M step 1 for an enabled extension with no reservation. The case split in
`afterCommit` supplies `empty`, and `m_batches_sound` supplies scope and the M flag.
`absence` drops the record quantifier. The empty preparation and `empty_memory`
test advice at the same cycle, and `prove_empty` supplies the one-hot chunks.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage` -/
theorem unreserved (inst : Spec.Instance s) (scope : s.configuration.InScope = true)
    (enabled : s.configuration.m = true) (empty : s.bitzPlan = none) (d : Witness s) :
    (emptyBatches inst scope).Proves s d (IntegerIdentities inst d) := by
  have gone := absence inst empty
  have decoded : inst.decodeInteger d = [] := by simp [Spec.Instance.decodeInteger, gone]
  let n := nativeConfiguration inst
  let rows := native_rows inst
  let bits : BitTable (nativeContext inst) := fun cycle =>
    d ⟨0, Nat.two_pow_pos _⟩ (Fin.cast (congrArg (2 ^ ·) rows.1) cycle)
  let advice := Tables.fetch (nativeContext inst).widths (fieldTable bits)
    (Memory.Bytecode.adviceRowTable n)
  have adv : n.configuration.adv = true := by
    rw [show n.configuration = _ from rows.2.2.1]
    simp [Bytecode.Configuration.adv_eq, enabled]
  have zero : (emptyBatches inst scope).Proves s d (∀ j, advice j = 0) := by
    unfold emptyBatches
    extract_lets a v g p trace tables load routing
    apply skip
    refine Batches.proves_step (M := fun _ => ∀ j, advice j = 0) (.direct fun _ h => h.2) ?_
    rintro ⟨tau, tr⟩
    dsimp only [Choreo.eval]
    rw [Reduce.Cycles.host_data]
    apply skip
    apply through_slots
    intro out
    have stage := withoutGather_stage n trace (project out) scope rows id p
    apply advice_restrict _ stage.contract rows.1 (header_ports inst) d _ advice
    intro l y o
    let router := routerClaims g (project out) y o.1 l o.2
    refine (empty_check (B := original s) d router.advice (fun _ => _)
      (empty_memory inst scope gone d router rfl (by apply router_shared))).mono ?_
    exact fun h => (h.2.1.advice adv).symm.trans h.1
  apply ((prove_empty inst scope empty d).and zero).mono
  rintro ⟨crossing, vanish⟩
  have hot : ChunksOneHot (nativeContext inst).widths (fieldTable bits) := by
    have cast_hot (t : ℕ) (b : Fin (2 ^ t) → Fin 256 → Bool) (ht : t = s.logT)
        (hb : HEq b (d ⟨0, Nat.two_pow_pos _⟩)) :
        ChunksOneHot inst.admitted.widths (fun i j => Tables.ofBool (R := F128) (b i j)) := by
      subst t
      obtain rfl := eq_of_heq hb
      exact crossing.2.1
    rw [rows.2.1]
    exact cast_hot _ _ rows.1 (original_trace rows.1 d)
  have absent := no_advice n bits rows (original_trace rows.1 d) hot vanish
  simp [IntegerIdentities, decoded, Constraints.Run.mRecordsAt, Bool.toNat, NoAdviceRows] at absent ⊢
  exact fun j => decide_eq_false_iff_not.mpr (absent j)

-- keep: (c) With M enabled but no reservation, the verifier skips registration draws and
-- gathers but still checks for empty endpoints and verifies advice coverage.
example (inst : Spec.Instance s) (scope : s.configuration.InScope = true)
    (enabled : s.configuration.m = true) (empty : s.bitzPlan = none) (d : Witness s) :
    (afterCommit inst scope).Proves s d (IntegerIdentities inst d) := by
  unfold afterCommit
  split
  · exact unreserved inst scope enabled empty d
  · grind

variable (live : LivePlan inst) {read : B.Data → Witness s}
  (v : BridgeView B) (matched : live.Matches read v)
  (p : PortPlacement (portGeometry inst v.straddleLoad v.straddleStore) (committedTable v))
  (cert : PointerCertificateView v) (reads : List BridgeRead) (endpoints : MEndpoints)
  (opening : LastOpening (committedTable v)) (d : B.Data)
  (cov : CoverageOutput v.logRecords v.sourceCount v.registration.endpointCount)
  (rec : SlotRecord v)
  (sound : live.tailSound v p cert reads endpoints opening d (AddressFailure v.bytecode p d))

include matched sound in
/-- Supply the continuation checks for the registered prefix `v.live` at the cycle
exit. `LivePlan.allocated` proves that the reservation is positive. When `v.live = 0`,
the count vanishes and the certificate still checks every padding rank.
`prove_tail` authenticates the reports and `pointer_cost` charges the joint draw.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare` -/
theorem prepared :
    let host := gatherHost inst v p cov rec reads
    ∀ l y o, let out := host.batch.output l y o
      (live.afterCycles v p cert reads endpoints opening cov rec out).Proves s d
        ((host.projectInput out.1, d) ∈ recordPreparationInputLanguage v cert host.weights
          (host.bitPoint out.1) y reads.get ∧
          (host.projectInput out.1).advice = multilinearAt y (v.adviceTable d)) := by
  intro host l y o out
  let router := routerClaims (portGeometry inst v.straddleLoad v.straddleStore) rec.projectInput
    out.2.2.1 out.1.native.2.1 out.2.1 out.2.2.2
  apply Batches.Proves.and
  · unfold LivePlan.afterCycles
    refine Batches.proves_apply (prepareRecords_round_by_round_sound v cert host.weights
      (host.bitPoint out.1) y reads.get) (fun node => (LivePlan.pointer_cost live matched cert _ node).le) ?_
    intro tr
    exact ((sound host.weights router _ (by apply router_shared)).1 True
      (fun _ _ _ _ _ _ _ => trivial)).mono And.left
  · apply (live.afterCycles_valid v p cert reads endpoints opening d matched cov rec sound l y o).1.mono
    intro h
    refine (h.1.advice ?_).trans (bridge_mle y (v.adviceTable d)).symm
    rw [v.configured]
    simp [Bytecode.Configuration.adv_eq]

include matched sound in
/-- Recover the count and pointer equations before the linked draws. The host
contract comes from `gatherHost_stage`, with the read order from `registered_reads`
and scope from the configured plan. `prepared` uses `registered_matches` and
`prove_tail`. The count uses only live digits, the certificate uses all ranks. -/
theorem cycles (ordered : ReadPlanMatches v reads.get) :
    let host := gatherHost inst v p cov rec reads
    (Batches.applyBatch host.run () (PhaseMap.hosted .routerCycles (1 + host.phase.isSome.toNat))
      (live.afterCycles v p cert reads endpoints opening cov rec)).Proves s d
        (ParityCoverage v d ∧ v.pointer.OneHot v.live d) := by
  intro host
  let rest := live.afterCycles v p cert reads endpoints opening cov rec
  have stage := gatherHost_stage v p cov rec reads live matched live.scope ordered
  have geom := (live.geometry_eq matched).trans (header_ports inst)
  have exit := prepared live v matched p cert reads endpoints opening d cov rec sound
  refine (reserved cert d v.live le_rfl host.configured stage.contract matched.native.1 geom
    rest ?_).mono ?_
  · intro l y o
    apply (exit l y o).mono
    rintro ⟨prep, advice⟩
    exact ⟨(add_zero _).symm.trans (prep.2.1.trans advice), prep.2.2.2⟩
  · rintro ⟨count, hot⟩
    refine ⟨fun j => ?_, hot⟩
    rw [BridgeView.otherCountTable, add_zero]
    exact count j

include matched sound in
/-- Carry both identities through the prefix and registration. The proof of
`registered_of_router` uses `coverage_valid` and `live_run` to check all endpoints
and membership. `registered_matches`, `port_rectangles`, `registered_reads` and
`prove_tail` supply the four premises at the outer exit in M step 3. -/
theorem registered (input : Slots.Input ⟨v.logT⟩)
    (rects : p.configured.placement.rects = s.placement.rects)
    (ordered : ReadPlanMatches v reads.get) :
    let tables := machineTables (bundle := B) v.bytecode v.trace v.straddles
    let routing := Slots.NativeRouting.configured tables v.straddleLoad
    (live.registered v p cert reads endpoints input opening).Proves s d
      (((v.registration.endpointValues,d) ∈ coverageInputLanguage v ∧
        (input,d) ∈ Slots.inputLanguage routing ∧
        ChunksOneHot v.admitted.widths (fieldTable (v.trace d)) ∧
        LivePlan.Agreement inst (read d) ∧ live.earlier v endpoints opening d) ∧
        ParityCoverage v d ∧ v.pointer.OneHot v.live d) := by
  intro tables routing
  refine (live.registered_of_router v p cert reads endpoints opening d matched rects input sound
    (fun c => live_run v p c reads live matched live.scope ordered d input)).and ?_
  unfold LivePlan.registered
  apply bridge_coverage
  intro coverage
  let _ : Choreo.HasUniformChallenges (Slots.prefixedProtocolSpecParts (gatherShapes v.sourceCount)) :=
    @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
      @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ => inferInstance
  refine Batches.proves_step (M := fun _ => ParityCoverage v d ∧ v.pointer.OneHot v.live d)
    (.direct fun _ h => h.2) ?_
  intro tr
  obtain ⟨_, lanes, result, actual, _⟩ := LinkProof.gather_eval d v routing coverage input tr
  erw [actual]
  exact cycles live v matched p cert reads endpoints opening d coverage
    ⟨input, lanes, result⟩ sound ordered

include matched in
/-- Transfer the checked digits to the committed record witness. The facts come
from `registered` and `registered_matches`. `digits_valid` applies `checked_pointer`
and `checked_position` to those same cells. Membership and parity then give
the bridge checks by `bridge_holds_of_coverage`. -/
theorem committed (hot : ChunksOneHot v.admitted.widths (fieldTable (v.trace d)))
    (coverage : ParityCoverage v d) (pointers : v.pointer.OneHot v.live d)
    (membership : MembershipHolds v d) :
    let placement := live.front.packing.placement
    BytecodeSelected v d ∧ placement.BridgeHolds (read d) := by
  intro placement
  have admitted : placement.Admitted := live.placement_admitted
  have allocation := admitted.2.2.2.2.2.2.1
  have positions := (selected_chunks v d hot).1
  have selected : BytecodeSelected v d := selected_of_hot hot
  have valid := placement.digits_valid read v matched.commitment d allocation pointers positions
  exact ⟨selected, Records.bridge_holds_of_coverage placement (read d) admitted valid B v d
    (placement.checked_reads read v matched.commitment d allocation pointers positions selected)
    membership (fun _ _ _ _ => rfl) coverage⟩

open private Records.RecordPlacement.selected_cycle from
  BinaryJoltQed.Piop.Integer.Records.Proofs.VerifiedDigits

/-- At the selected cycle the digit product interpolates just one nonzero entry.
`shared_digits_match_pointer` or `pointer_residual_degrees` identifies the
digits. `selected_cycle` or `pointerVertex` gives the Boolean selection.
M step 7 indexes the live prefix when reading a decoded record. -/
private theorem weight {point : Fin v.logT → F128}
    (digits : DigitsMatchPointer cert d point) {rank : Fin (2 ^ v.logRecords)}
    (active : rank.val < v.live) {cycle : Fin (2 ^ v.logT)}
    (points : PointsTo v d rank cycle) :
    digitProduct cert d point rank = cubeWeight point cycle := by
  rw [digits rank active]
  unfold PointsTo at points
  simp [multilinearAt, points]

/-- Every rank selects a cycle, with cycle zero on padding. For live ranks
the digit product is the equality weight at every field point. The one-hot
premise comes from `registered`, before any arithmetic checks in M step 7. -/
theorem selected (pointers : v.pointer.OneHot v.live d) (rank : Fin (2 ^ v.logRecords)) :
    ∃ cycle, PointsTo v d rank cycle ∧ (v.live ≤ rank.val → cycle.val = 0) ∧
      (rank.val < v.live → ∀ point, digitProduct cert d point rank = cubeWeight point cycle) := by
  obtain ⟨j, pad, points⟩ := Records.RecordPlacement.selected_cycle v d pointers rank
  exact ⟨j, points, pad, fun active point =>
    weight v cert d ((pointer_residual_degrees v cert d).1 point) active points⟩

include matched sound in
-- keep: (c) An empty live prefix still checks the first allocated pointer and all padding.
example (input : Slots.Input ⟨v.logT⟩) (rects : p.configured.placement.rects = s.placement.rects)
    (ordered : ReadPlanMatches v reads.get) (empty : v.live = 0) :
    (live.registered v p cert reads endpoints input opening).Proves s d
      ((∀ j, v.adviceTable d j = 0) ∧
        live.front.packing.placement.PointsTo (read d) 0 ⟨0, Nat.two_pow_pos _⟩ ∧
        ∀ rank, PointsTo v d rank ⟨0, Nat.two_pow_pos _⟩) := by
  apply (registered live v matched p cert reads endpoints opening d sound input rects ordered).mono
  rintro ⟨⟨coverage, _, hot, _⟩, parity, pointers⟩
  have bridge := (committed live v matched d hot parity pointers coverage.2).2
  have count := v.live_eq
  rw [matched.commitment.counts, empty] at count
  refine ⟨fun j => ?_, bridge.1.2.2 0 live.allocated count.symm.le, fun rank => ?_⟩
  · simpa [liveCountTable, BridgeView.otherCountTable, empty] using (parity j).symm
  · obtain ⟨j, points, pad, _⟩ := selected v cert d pointers rank
    have zero : j = ⟨0, Nat.two_pow_pos _⟩ := Fin.ext (pad (by simp [empty]))
    exact zero ▸ points

-- keep: (c) A live singleton needs no record coordinates to recover its cycle weight.
example (singleton : v.logRecords = 0) (active : 0 < v.live)
    (pointers : v.pointer.OneHot v.live d) :
    ∃ cycle, ∀ rank, PointsTo v d rank cycle ∧
      ∀ point, digitProduct cert d point rank = cubeWeight point cycle := by
  let first : Fin (2 ^ v.logRecords) := ⟨0, Nat.two_pow_pos _⟩
  obtain ⟨cycle, points, _, weights⟩ := selected v cert d pointers first
  refine ⟨cycle, fun rank => ?_⟩
  have eq : rank = first := Fin.ext (Nat.eq_zero_of_le_zero (by
    simpa [singleton] using rank.isLt))
  exact eq.symm ▸ And.intro points (weights active)

/-- The single gather member gives the same parity and live weights as the
configured host. In the `IntegerMembers.cycles` case, `agree` is the table
premise of `sharedCycle_round_by_round_sound`. Restricting only the residuals
dispenses with terminal agreement. The linked host uses `cycles` directly. -/
theorem shared_member {shape : NativeShape} (batch : SharedCycle v)
    (native : NativePart B shape) (agree : batch.plan.NativeTablesAgree batch.pending native) :
    (Choreo.oracleVerifier (hostProtocol native
      (singleMember (batch.plan.member batch.weights batch.pending)))).rbrSoundness
      {x | ParityCoverage v x.2 ∧ batch.columns.Valid x.2 ∧
        ∀ rank : Fin (2 ^ v.logRecords), rank.val < v.live →
          ∃ j, PointsTo v x.2 rank j ∧ ∀ point,
            digitProduct (batch.certificateAt point) x.2 point rank = cubeWeight point j}
      (batch.outputLanguage native) (hostRbrError shape [batch.plan.shape]) := by
  have rounds := agree.choose
  have length : hostRounds shape [batch.plan.shape] = v.logT := by
    simp [hostRounds, CyclePlan.shape, rounds]
  have side := SharedDraws.residualSound cycle_residual_roots_le batch.columns native
    (singleMember (batch.plan.member batch.weights batch.pending)) length
    (sharedCycle_degrees batch.plan shape rounds)
  apply Cycles.sound_of_pointwise
  intro x bad
  refine Cycles.soundAt_of_verifier side x (fun start => bad ?_) ?_
  · have init : batch.columns.ResidualsVanish x.2 (bound := 0) Fin.elim0 := by
      rw [show (Fin.elim0 : Fin 0 → F128) = pointOfChallenges 0 [] from Subsingleton.elim _ _]
      exact start
    obtain ⟨count, valid⟩ := (cycle_residuals_at_start batch.columns x.2).mp init
    refine ⟨fun j => (add_zero _).trans (count j), valid, ?_⟩
    intro rank active
    obtain ⟨j, enc⟩ := valid.1 rank active
    have points : PointsTo v x.2 rank j := by
      intro k
      rw [batch.reads.indicators x.2 rank active k]
      exact (SharedDigits.pointerVertex batch.columns x.2 rank enc k).trans (by simp [Fin.val_inj])
    exact ⟨j, points, fun point =>
      weight v _ _ (shared_digits_match_pointer batch x.2 point) active points⟩
  · rintro tr ⟨⟨out, data⟩, decision, host, prep⟩
    exact ⟨(out, data), decision, (cycle_residuals_at_exit batch native out data agree host).mpr prep⟩

end BinaryJoltQed.Piop.Composition.Configured.CycleResiduals
