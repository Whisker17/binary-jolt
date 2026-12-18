import ArkLib.Interactive.Choreo.Completeness
import ArkLib.Interactive.Choreo.Knowledge
import BinaryJoltQed.Piop.Hosted.Proofs.Statements
import BinaryJoltQed.Piop.Integer.Bridge.ConfiguredStatements
import BinaryJoltQed.Piop.Integer.Bridge.EndpointStatements
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Adapter
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Endpoint
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Host
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Machine
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Replay
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Certificate
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.CycleResidual
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Discrepancy
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Record
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.SlotTransfer
import BinaryJoltQed.Piop.Integer.Bridge.ReplayStatements
import BinaryJoltQed.Piop.Integer.Bridge.Statements
import Mathlib.Data.List.GetD

/-!
# Proofs for the bridge on the configured trace

## Main definitions

The languages, transcript maps and opening claims are defined in `Defs`.

## Main results

These obligations connect the configured batches, the committed pointer reads and the
machine's integer records. The replay results identify each accepting transcript.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge

open Interactive Verifier.Transcript Hosted

variable {O : OracleBundle}

/-- Empty registration is round-by-round knowledge sound. -/
theorem empty_coverage_knowledge_sound : EmptyCoverageKnowledgeSound := by
  intro O endpointCount
  refine Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (s := emptyCoverageProtocol (O := O) endpointCount)
    (inputLanguage := {_input | endpointCount = 0}) (outputLanguage := Set.univ) ?_
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨values, data⟩ hfalse => ?_
  refine .done fun _ hacc => hfalse ?_
  rw [Choreo.oracleVerifier_validAcceptance_iff] at hacc
  exact of_decide_eq_true (hacc.1 _ List.mem_cons_self)

/-- The pointer-weighted sum over cycles is the pullback to live records. -/
private theorem gather_total : GatherClaimIdentity := by
  intro O view weights source data hVirtual hLive
  rw [cubeSum_eq_sum, virtualClaim, Finset.sum_comm (f := fun record bit =>
    weights source record bit * view.virtualSource source data record bit)]
  refine Finset.sum_congr rfl fun bit _ => ?_
  simp only [prefixGatherSummand, map_sum, map_mul, eval_tableExtension_vertex,
    pushedWeightTable, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun record _ => ?_
  by_cases h : record.val < view.live
  · simp only [h, ite_true, hVirtual source record bit h, Finset.mul_sum, mul_assoc]
  · simp only [h, ite_false, hLive record bit (le_of_not_gt h), zero_mul, Finset.sum_const_zero]

/-- A prefix gather sums products of two multilinear extensions. -/
private lemma gather_degree (view : BridgeView O)
    (weights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (data : O.Data) (source : Fin view.sourceCount) (coordinate : Fin wordBits) :
    (prefixGatherSummand view weights source data).degreeOf coordinate ≤ 2 := by
  unfold prefixGatherSummand
  refine (MvPolynomial.degreeOf_sum_le _ _ _).trans (Finset.sup_le fun cycle _ => ?_)
  exact (MvPolynomial.degreeOf_mul_le _ _ _).trans
    (Nat.add_le_add (degreeOf_tableExtension _ _) (degreeOf_tableExtension _ _))

/-- A shape-independent observation of a gather ignores its transport along the replicated list. -/
private theorem observe_gather {α : Type} (view : BridgeView O)
    (weights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (member : Fin (gatherShapes view.sourceCount).length)
    (observe : ∀ {s}, HostedMember O s → α) :
    observe (gatherMembers view weights member) =
      observe (prefixGatherMember view weights (Fin.cast (by simp [gatherShapes]) member)) := by
  have hShape : (gatherShapes view.sourceCount).get member = prefixGatherShape := by
    unfold gatherShapes at member ⊢
    change (List.replicate view.sourceCount prefixGatherShape)[member.val]'member.isLt = _
    simp
  have hTransport : ∀ (s : MemberShape) (h : s = prefixGatherShape)
      (m : HostedMember O prefixGatherShape),
      observe (show HostedMember O s by rw [h]; exact m) = observe m := by
    intro s h m
    subst s
    rfl
  exact hTransport _ hShape
    (prefixGatherMember view weights (Fin.cast (by simp [gatherShapes]) member))

/-- A gather combines only weights that vanish outside the live prefix. -/
private theorem gather_on_live (view : BridgeView O)
    (point : Fin view.logRecords → F128)
    (coefficients : Fin (view.registration.endpointCount + 2) → F128)
    (hWeights : ∀ e, WeightsOnLive view.live (view.registration.endpointWeight e))
    (source : Fin view.sourceCount) :
    WeightsOnLive view.live
      (gatherWeight view.registration view.live point coefficients source) := by
  intro record bit hPad
  refine Finset.sum_eq_zero fun claim _ => ?_
  have hZero : registeredWeight view.registration view.live point claim record bit = 0 := by
    refine Fin.addCases (fun e => ?_) (fun e => ?_) claim
    · simp only [registeredWeight, Fin.append_left, hWeights e record bit hPad]
    · fin_cases e <;> simp [registeredWeight, adviceMembershipWeight, immMembershipWeight,
        not_lt.mpr hPad]
  simp [hZero]

/-- At a fixed word-bit point the prefix evaluation sums the cycle gather over the cycle cube. -/
private theorem cycle_sum (view : BridgeView O)
    (weights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (pending : PendingCycleClaim view.sourceCount) (data : O.Data) :
    cubeSum (cycleGatherSummand view weights pending data) =
      ∑ source, pending.alphas source * MvPolynomial.eval pending.bitPoint
        (prefixGatherSummand view weights source data) := by
  rw [cubeSum_eq_sum]
  simp only [cycleGatherSummand, map_sum, map_mul, MvPolynomial.eval_C, eval_tableExtension_vertex]
  simp only [map_sum, map_mul, prefixGatherSummand, eval_tableExtension, Finset.mul_sum, mul_assoc]
  rw [Finset.sum_comm]
  rfl

/-- A padded slot lies outside every tile, hence has no endpoint weight. -/
private lemma endpoint_live (view : BridgeView O) (e : Fin view.registration.endpointCount) :
    WeightsOnLive view.live (view.registration.endpointWeight e) := by
  intro i b hpad
  have absent : view.registration.placement.recordAt i = none := by
    unfold RecordPlacement.recordAt
    rw [List.find?_eq_none.mpr]
    · rfl
    intro tile ht
    simp only [decide_eq_true_eq]
    intro hi
    exact (not_lt.mpr hpad) (view.live_eq.symm ▸
      (view.registration.placement.packed i).mpr ⟨tile, ht, hi⟩)
  simp [Registration.endpointWeight, absent]

/-- Registration and the native claims give exactly the prefix input language. -/
theorem registered_slots_input_iff : RegisteredSlotsInputIff := by
  intro O shape native view input data
  have virtual : VirtualAgreesWithTrace view data := fun _ _ _ _ => rfl
  have support : ∀ source, WeightsOnLive view.live (input.weights source) :=
    gather_on_live view _ _ (endpoint_live view)
  refine ⟨virtual, support, ?_⟩
  let e := finCongr (show (gatherShapes view.sourceCount).length = view.sourceCount by
    simp [gatherShapes])
  have total (i : Fin (gatherShapes view.sourceCount).length) :
      cubeSum ((gatherMembers view input.weights i).summand data) =
        virtualClaim (input.weights (e i)) (view.virtualSource (e i) data) := by
    rw [observe_gather view input.weights i (fun m => cubeSum (m.summand data))]
    change cubeSum (boundedPolynomial 2 (prefixGatherSummand view input.weights (e i) data)) = _
    rw [boundedPolynomial, ite_eq_left (gather_degree view input.weights data (e i))]
    exact gather_total view input.weights _ data virtual (support _)
  simp only [hostInputLanguage, Set.mem_ofPred_eq, RegisteredSlots.projectInput, slotsPrefixInput,
    Fin.append_left, Fin.append_right, Function.comp_apply, total]
  rw [and_comm]
  exact and_congr (e.forall_congr_right (q := fun s => input.coverage.gatherValues s =
    virtualClaim (input.weights s) (view.virtualSource s data))) Iff.rfl

/-- The prefix output keeps the exit, native openings and pending sum. -/
theorem registered_slots_output_iff : RegisteredSlotsOutputIff := by
  intro O shape native view input output data _
  let weights := input.weights
  refine (and_assoc.trans (and_congr Iff.rfl and_comm)).trans ?_
  refine and_congr Iff.rfl (and_congr Iff.rfl ?_)
  change (_ = _) ↔ output.2.2.2.2 = cubeSum (cycleGatherSummand view weights
    (pendingOfPrefix shape view.sourceCount output) data)
  rw [cycle_sum]
  apply iff_of_eq
  apply congrArg (output.2.2.2.2 = ·)
  let e := finCongr (show (gatherShapes view.sourceCount).length = view.sourceCount by
    simp [gatherShapes])
  refine Fintype.sum_equiv e _ _ fun member => ?_
  have hPoly := observe_gather view weights member (fun m => prefixMemberPolynomial wordBits m data)
  rw [hPoly]
  have hBound := gather_degree view weights data (e member)
  have hMember : prefixMemberPolynomial wordBits (prefixGatherMember view weights (e member)) data =
      prefixGatherSummand view weights (e member) data := by
    rw [prefixMemberPolynomial,
      dite_eq_left (show prefixGatherShape.windowLength = wordBits from rfl)]
    change MvPolynomial.rename id
      (boundedPolynomial 2 (prefixGatherSummand view weights (e member) data)) = _
    rw [MvPolynomial.rename_id_apply, boundedPolynomial, ite_eq_left hBound]
  erw [hMember]
  rfl

/-- The configured prefix reduces to the native folds and the pending sum. -/
theorem registered_slots_round_by_round_sound : RegisteredSlotsRoundByRoundSound := by
  exact SlotProofs.registered_slots_round_by_round_sound
    registered_slots_input_iff registered_slots_output_iff

/-- The mirror residual is quadratic per cycle coordinate and linear in the draws. -/
theorem pointer_residual_degrees : PointerResidualDegrees := by
  exact CertificateProofs.pointer_residual_degrees

/-- The identities characterize one-hot digits, zero padding and parity. -/
theorem pointer_identities_iff : PointerIdentitiesIff := by
  exact CertificateProofs.pointer_identities_iff

/-- The live records cover all active rows and agree with their native sources. -/
theorem active_rows_of_bridge : ActiveRowsOfBridge := by
  exact MachineProofs.active_rows_of_bridge

/-- The checked virtual records give the machine's integer-record entry. -/
theorem integer_records_of_bridge : IntegerRecordsOfBridge := by
  exact MachineProofs.integer_records_of_bridge

/-- The cycle challenges test the pointer and coverage identities. -/
theorem cycle_host_carries_pointers : CycleHostCarriesPointers := by
  exact CycleProofs.cycle_host_carries_pointers

/-- A false input leaves a nonzero record or column discrepancy of bounded degree. -/
theorem preparation_discrepancy_bound : PreparationDiscrepancyBound := by
  exact DiscrepancyProofs.preparation_discrepancy_bound

/-- The zero-contribution check is round-by-round knowledge sound. -/
theorem empty_record_preparation_knowledge_sound : EmptyRecordPreparationKnowledgeSound := by
  intro O sourceCount readCount
  refine Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (s := emptyRecordPreparation (O := O) (sourceCount := sourceCount) (readCount := readCount))
    (inputLanguage := {input | input.1.otherCounts = input.1.advice})
    (outputLanguage := Set.univ) ?_
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨input, data⟩ hfalse => ?_
  refine .done fun _ hacc => hfalse ?_
  rw [Choreo.oracleVerifier_validAcceptance_iff] at hacc
  have h : 0 + input.otherCounts = input.advice :=
    of_decide_eq_true (hacc.1 _ List.mem_cons_self)
  exact (zero_add _).symm.trans h

open Reduce.Cycles

/-- The cycle equality factor is the little-endian weight of the row. -/
private lemma equality_weight {n : ℕ} (p : Fin n → F128) (j : Fin (2 ^ n)) :
    Protocol.eq p (Protocol.bits j) = cubeWeight p j := by
  refine Finset.prod_congr rfl fun i _ => ?_
  unfold Protocol.bits
  split <;> simp_all [CharTwo.sub_eq_add, CharTwo.add_self_eq_zero, add_comm, add_left_comm]

/-- The singleton added claim is the weighted sum of the trace column openings. -/
private lemma added_columns (view : BridgeView O) (record : StageInput view.admitted)
    (data : O.Data) (claim : AddedColumnClaim 256) :
    termsSum ((committedTable view).traceRow data) (addedClaimTerms record ![claim] ![1]) =
      ∑ y, claim.columnWeight y * view.bitsColumnAt data y (pointOf record.r₃) := by
  have hr : List.finRange 1 = [0] := rfl
  simp only [termsSum, addedClaimTerms, hr, List.flatMap_singleton, List.map_ofFn,
    Function.comp_def, Matrix.cons_val_zero, one_mul, List.map_cons, List.map_nil,
    List.prod_cons, List.prod_nil, mul_one, CycleFactor.table, equality_weight,
    ← List.ofFn_eq_map, List.sum_ofFn, BridgeView.bitsColumnAt, multilinearAt, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun y _ => Finset.sum_congr rfl fun j _ => ?_
  rw [Protocol.Tables.column, dite_eq_left (show y.val < 256 from y.isLt)]
  rfl

/-- The increment is a word opening, and each scalar read selects a single column. -/
private lemma read_columns (view : BridgeView O) (data : O.Data) (b : Fin wordBits → F128)
    (p : Fin view.logT → F128) (read : BridgeRead) :
    (∑ y : Fin 256, read.weight b y * view.bitsColumnAt data y p) =
      readValue view data b p read := by
  cases read with
  | column y => simp [BridgeRead.weight, readValue]
  | increment =>
    simp only [BridgeRead.weight, ite_mul, zero_mul, readValue]
    rw [Fin.sum_univ_eq_sum_range (fun y =>
      if y < 2 ^ wordBits then cubeWeight b y * view.bitsColumnAt data y p else 0),
      ← Finset.sum_filter, Fin.sum_univ_eq_sum_range
        (fun y => cubeWeight b y * view.bitsColumnAt data y p)]
    apply congrArg (fun s : Finset ℕ => ∑ y ∈ s, cubeWeight b y * view.bitsColumnAt data y p)
    ext i
    simp only [Finset.mem_filter, Finset.mem_range, wordBits]
    omega

/-- The added column functional checks the folded reads. -/
theorem bridge_column_claim_iff : BridgeColumnClaimIff := by
  intro O view record bits n reads coefficients values data _
  by_cases hn : n = 0
  · subst n
    simp [bridgeColumnClaim, columnValue]
  simp only [bridgeColumnClaim, ite_eq_right hn, Option.mem_def, Option.some.injEq,
    forall_eq', added_columns]
  rw [eq_comm]
  apply iff_of_eq
  apply congrArg (columnValue coefficients values = ·)
  simp only [Finset.sum_mul, mul_assoc]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← Finset.mul_sum, read_columns]

/-- Summing a single stored address picks its cell, with zero for an absent rank. -/
private lemma sum_stored_cell (view : BridgeView O) (data : O.Data)
    (record : Fin (2 ^ view.logRecords)) (digit : Fin view.pointer.digitCount)
    (entry : Fin (2 ^ view.pointer.width digit - 1)) (w : F128) :
    (∑ cycle, ∑ column,
      (if view.pointer.address record digit entry = some (cycle.val, column.val)
        then w else 0) * (committedTable view).cells data cycle column) =
      w * view.pointer.stored data record digit entry := by
  unfold PointerLayout.stored
  cases h : view.pointer.address record digit entry with
  | none => simp
  | some pair =>
    obtain ⟨t, y⟩ := pair
    by_cases hb : t < 2 ^ view.logT ∧ y < 256 * 2 ^ view.pointer.committedSheetsLog
    · let i : Fin (2 ^ view.logT) := ⟨t, hb.1⟩
      let j : Fin (256 * 2 ^ view.pointer.committedSheetsLog) := ⟨y, hb.2⟩
      erw [Fintype.sum_eq_single i, Fintype.sum_eq_single j]
      · simp [i, j, committedTable, hb]
      · intro b hne
        simp [i, show y ≠ b.val from fun h => hne (Fin.ext h.symm)]
      · intro a hne
        simp [show t ≠ a.val from fun h => hne (Fin.ext h.symm)]
    · simp only [dite_eq_right hb, mul_zero]
      refine Finset.sum_eq_zero fun i _ => Finset.sum_eq_zero fun j _ => ?_
      have bad : ¬ (t = i.val ∧ y = j.val) := by
        rintro ⟨rfl, rfl⟩
        exact hb ⟨i.isLt, j.isLt⟩
      simp [bad]

/-- Commute a finite sum past both indices of a rectangular array. -/
private lemma sum_cells {α β γ : Type} [Fintype α] [Fintype β] [Fintype γ]
    (f : α → β → γ → F128) :
    (∑ i, ∑ j, ∑ k, f i j k) = ∑ k, ∑ i, ∑ j, f i j k := by
  rw [Finset.sum_comm (f := fun k i => ∑ j, f i j k)]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_comm

/-- Moving the public constant across the equality leaves exactly the stored entries. -/
private lemma affine_pointer_sum (view : BridgeView O) (c : PointerCertificateView view)
    (p : Fin view.logT → F128) (m : Fin c.mirrorCount → F128)
    (r : Fin view.logRecords → F128) (v : Fin c.readCount → F128) (data : O.Data)
    (k : Fin c.readCount) :
    (∑ i, ∑ j, (pointerClaims view c p m r v k).weight i j *
      (committedTable view).cells data i j) =
      multilinearAt r (c.readTable data p m k) + c.readConstant p m k := by
  simp only [multilinearAt, PointerCertificateView.readTable, mul_add,
    Finset.sum_add_distrib, ← Finset.sum_mul, sum_cubeWeight, one_mul]
  rw [add_comm (c.readConstant _ _ _), add_assoc, CharTwo.add_self_eq_zero, add_zero]
  simp only [pointerClaims, Finset.sum_mul, mul_assoc]
  rw [sum_cells]
  refine Finset.sum_congr rfl fun record _ => ?_
  simp only [← Finset.mul_sum]
  congr 1
  rw [sum_cells]
  refine Finset.sum_congr rfl fun d _ => ?_
  rw [sum_cells]
  exact Finset.sum_congr rfl fun entry _ => sum_stored_cell view data record d entry _

/-- The tensor claims check the affine pointer reads. -/
theorem pointer_claims_iff : PointerClaimsIff := by
  intro O view c p m r v data
  apply forall_congr'
  intro k
  rw [affine_pointer_sum]
  exact (add_left_inj _).trans eq_comm

/-- The bytecode input and column claim retain the preparation obligations. -/
theorem prepared_bytecode_input_iff : PreparedBytecodeInputIff := by
  intro O host native ports readCount reads prepared record data plan draws points
  dsimp only [BytecodeHost.projectInput]
  rw [bridge_column_claim_iff _ _ _ _ _ _ _ plan, points]
  change ((_ ∧ recordInputClaim host.draws prepared.1.pushed prepared.2.contribution =
    cubeSum (recordSummand host.view host.certificate host.weights
      (prefixHead wordBits native.base.points.x) native.base.points.r₃ host.draws data) ∧
    (ports, data) ∈ host.schedule.inputLanguage) ∧ _) ↔ _
  rw [draws]
  exact ⟨fun ⟨⟨hn, hr, hp⟩, hc⟩ => ⟨hn, hp, hr, hc⟩, fun ⟨hn, hp, hr, hc⟩ => ⟨⟨hn, hr, hp⟩, hc⟩⟩

/-- The final tensor claims check the first member's actual openings. -/
theorem bytecode_pointer_claims_iff : BytecodePointerClaimsIff := by
  intro O host output data
  let result := output.2.2.2
  let first : Fin host.shapes.length := ⟨0, Nat.zero_lt_succ _⟩
  exact (pointer_claims_iff host.view host.certificate output.1.native.base.points.r₃
    (mirrorCoefficients host.draws) (tailPoint host.view.logRecords result.1)
    (result.2.2.2.1 first) data).trans funext_iff.symm

/-- The configured cycle batch adds exactly the pending sum to its input. -/
theorem configured_cycle_adapter : ConfiguredCycleAdapter := by
  exact AdapterProofs.configured_cycle_adapter

/-- Sum over records first to separate each bit weight from its cycle indicator. -/
private lemma pushed_at_point {O : OracleBundle} (view : BridgeView O)
    (certificate : PointerCertificateView view) (data : O.Data)
    (weight : Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (bits : Fin wordBits → F128) (cycles : Fin view.logT → F128)
    (hLive : WeightsOnLive view.live weight) :
    multilinearAt cycles (atBitPoint bits (pushedWeightTable view weight data)) =
      ∑ i : Fin (2 ^ view.logRecords),
        weightAtBit weight bits i * digitProduct certificate data cycles i := by
  have hDigits := (pointer_residual_degrees view certificate data).1 cycles
  have hBit (t : Fin (2 ^ view.logT)) :
      atBitPoint bits (pushedWeightTable view weight data) t =
        ∑ i, weightAtBit weight bits i * view.pointerIndicator data i t := by
    simp only [atBitPoint, pushedWeightTable, Finset.mul_sum, weightAtBit, Finset.sum_mul]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun b _ => ?_
    by_cases h : i.val < view.live
    · rw [ite_eq_left h, mul_assoc]
    · simp [h, hLive i b (le_of_not_gt h)]
  simp only [multilinearAt, hBit, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  by_cases h : i.val < view.live
  · rw [hDigits i h, multilinearAt, Finset.mul_sum]
    exact Finset.sum_congr rfl fun _ _ => mul_left_comm _ _ _
  · simp [weightAtBit, fun b => hLive i b (le_of_not_gt h)]

/-- The preparation input and the other claims characterize the cycle output. -/
theorem cycle_preparation_iff : CyclePreparationIff := by
  intro O host c statement output data hAgree
  have pushed (s : Fin host.view.sourceCount) :=
    pushed_at_point host.view c data (host.weights s) (host.bitPoint output.1)
      (host.cyclePoint output.1) (gather_on_live host.view host.membershipPoint
        host.coefficients (endpoint_live host.view) s)
  have coverage (hn : (output.1.native, data) ∈ host.native.batch.outputClaims)
      (hp : (output.1.ports, data) ∈ host.ports.outputClaims) :=
    hAgree.2.2 output.1 data hn hp
  refine ⟨rfl, ?_⟩
  constructor
  · rintro ⟨⟨⟨⟨hn, hp, hw, hr⟩, hs⟩, hl⟩, hc, he⟩
    refine ⟨⟨⟨⟨hn, hp⟩, hs⟩, hl⟩, fun s => (hw s).trans (pushed s), ?_, hr, hc⟩
    obtain ⟨ha, ho⟩ := coverage hn hp
    rw [CertificateProofs.count_eq c data, ← ha, ← ho] at he
    exact he
  · rintro ⟨⟨⟨⟨hn, hp⟩, hs⟩, hl⟩, hw, he, hr, hc⟩
    refine ⟨⟨⟨⟨hn, hp, fun s => (hw s).trans (pushed s).symm, hr⟩, hs⟩, hl⟩, hc, ?_⟩
    obtain ⟨ha, ho⟩ := coverage hn hp
    rw [CertificateProofs.count_eq c data, ← ha, ← ho]
    exact he

/-- An empty reservation leaves the router batches and the port list unchanged.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer` -/
theorem empty_bridge_selection : EmptyBridgeSelection := by
  intro O census empty endpointCount nonce draws output data hzero
  have hnot : ¬ 0 < (Records.MOpcode.all.map census.capacities).sum := by omega
  dsimp only
  rw [BridgeCensus.select, dite_eq_right hnot]
  refine ⟨rfl, ?_, rfl, rfl, fun _ => rfl, rfl, rfl, rfl, rfl, ?_, ?_⟩
  · by_cases he : endpointCount = 0 <;>
      simp [replayEmptyCoverage, he, failWith, FS.runReplay,
        Pure.pure, Bind.bind, FS.bind]
  · change (decide ((0 : F128) + 0 = 0) && true) = true ↔ (0 : F128) = 0
    simp
  · simp [replayEmptyPreparation, EmptyBatches.projectInput,
      CycleValues.adviceValue, Pure.pure, FS.runReplay]

/-- The record member precedes the ports even when its window is empty. -/
theorem live_record_selection : LiveRecordSelection := by
  intro O host input parameters
  refine ⟨rfl, rfl, fun hZero point => ?_⟩
  change idleScale (_ - host.view.logRecords) point = _
  rw [hZero, Nat.sub_zero, idleScale, Finset.filter_true_of_mem (fun i _ => i.isLt)]

/-- The bytecode batch is perfectly complete with or without records. -/
theorem bytecode_host_complete : BytecodeHostComplete := by
  exact HostProofs.bytecode_host_complete

/-- The joint bytecode batch is round-by-round sound. -/
theorem bytecode_host_round_by_round_sound : BytecodeHostRoundByRoundSound := by
  exact HostProofs.bytecode_host_round_by_round_sound

/-- The joint bytecode batch is round-by-round knowledge sound. -/
theorem bytecode_host_knowledge_sound : BytecodeHostKnowledgeSound := by
  exact HostProofs.bytecode_host_knowledge_sound

/-- Registration replay gives the interactive gathers. -/
theorem coverage_replay_refines : CoverageReplayRefines := by
  exact ReplayProofs.coverage_replay_refines

/-- Empty registration checks for stray endpoints and consumes no draws.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
theorem empty_coverage_replay_refines : EmptyCoverageReplayRefines := by
  exact ReplayProofs.empty_coverage_replay_refines

/-- Without gathers replay gives the ordinary slot output. -/
theorem slots_replay_refines : SlotsReplayRefines := by
  exact ReplayProofs.slots_replay_refines

/-- Replay of the prefix gives the native exit, folds and pending sum. -/
theorem prefix_replay_refines : PrefixReplayRefines := by
  exact ReplayProofs.prefix_replay_refines

/-- Replay of the linked cycle batch gives the configured openings. -/
theorem cycle_replay_refines : CycleReplayRefines := by
  exact ReplayProofs.cycle_replay_refines

/-- Replay draws the links before the cycle batching coefficients. -/
theorem linked_cycle_replay_refines : LinkedCycleReplayRefines := by
  exact ReplayProofs.linked_cycle_replay_refines

/-- Preparation replay splits the shared draw at the certificate length. -/
theorem preparation_replay_refines : PreparationReplayRefines := by
  exact ReplayProofs.preparation_replay_refines

/-- Empty preparation checks advice coverage without sampling. -/
theorem empty_preparation_replay_refines : EmptyPreparationReplayRefines := by
  exact ReplayProofs.empty_preparation_replay_refines

/-- Bytecode replay returns the address, record and port openings. -/
theorem bytecode_replay_refines : BytecodeReplayRefines := by
  exact ReplayProofs.bytecode_replay_refines

/-- With no members replay gives the native bytecode output. -/
theorem empty_bytecode_replay_refines : EmptyBytecodeReplayRefines := by
  exact ReplayProofs.empty_bytecode_replay_refines

/-- Registration checks the same native and sparse claims as the arithmetic argument. -/
theorem endpoint_registration_iff : EndpointRegistrationIff := by
  exact MachineProofs.endpoint_registration_iff

/-- The arithmetic checks apply to the words of every pointed record. -/
theorem arithmetic_operands_of_bridge : ArithmeticOperandsOfBridge := by
  exact MachineProofs.arithmetic_operands_of_bridge

/-- The arithmetic witness gives the integer records of the configured machine. -/
theorem arithmetic_integer_records : ArithmeticIntegerRecords := by
  exact MachineProofs.arithmetic_integer_records

/-- The expanded openings give the native sources for every straddle occupancy. -/
theorem cycle_opening_order : CycleOpeningOrder := AdapterProofs.cycle_opening_order

/-- Scalar replay consumes exactly the supplied vector, even when it is empty. -/
private lemma replay_vector {n : ℕ} (v : Fin n → F128) (tail : List F128) :
    (drawScalars n).runReplay (List.ofFn v ++ tail) = .ok (v, tail) := by
  induction n with
  | zero =>
    have hv : v = Fin.elim0 := funext fun i => i.elim0
    subst v
    rfl
  | succ n ih =>
    rw [drawScalars, List.ofFn_succ, List.cons_append, FS.runReplay_bind]
    change ((drawScalars n) >>= fun rest => pure (Fin.cons (α := fun _ : Fin (n+1) => F128) (v 0) rest)).runReplay
      (List.ofFn (Fin.tail v) ++ tail) = _
    rw [FS.runReplay_bind, ih]
    change Except.ok (Fin.cons (α := fun _ : Fin (n+1) => F128) (v 0) (Fin.tail v), tail) = _
    rw [Fin.cons_self_tail]

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register
-- uses the record height of the placement, even when only one rank is live.
/-- The prefix, cycle gather and record member use the reserved record height.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::log_records` -/
theorem positive_bridge_selection : PositiveBridgeSelection := by
  intro O census empty endpointCount nonce positive
  let live := census.live positive
  let host := live.cycles
  let view := host.view
  have live_count := view.live_eq.trans (congrArg
    (fun counts => (Records.MOpcode.all.map counts).sum) (census.counts_eq positive))
  dsimp only
  rw [BridgeCensus.select, dite_eq_left positive]
  refine ⟨live_count, rfl, ?_, rfl, ?_, rfl, rfl, rfl, rfl, ?_⟩
  · intro unused phase
    rw [FS.runReplay_bind, replayCoverage, FS.runReplay_bind, phase]
    simp only [List.append_assoc, FS.runReplay_bind, replay_vector, pure, FS.runReplay] <;> rfl
  · have hne : view.registration.adviceSource ≠ view.registration.immSource := by
      intro h
      have eq := congrArg view.registration.source h
      rw [view.registration.advice_eq, view.registration.imm_eq] at eq
      cases eq
    simp only [gatherShapes, List.length_replicate]
    change 2 ≤ view.sourceCount
    have := Fin.val_ne_of_ne hne
    omega
  · refine ⟨view.registration.placement.height, ?_, ?_⟩
    · change view.logRecords = 0 ↔ view.registration.placement.ranks = 1
      have reserved := view.reserved_pos
      conv_lhs => rw [view.registration.placement.height]
      constructor
      · intro zero
        have bound := Nat.le_pow_clog (by decide : 1 < 2) view.registration.placement.ranks
        rw [zero, pow_zero] at bound
        exact Nat.le_antisymm bound reserved
      · intro one
        rw [one]
        decide
    · have same : recordShape live.memory.view live.memory.certificate =
          recordShape view live.certificate := by
        have transport {v w : BridgeView O} {c : PointerCertificateView v}
            {d : PointerCertificateView w} (h : v = w) (hc : HEq c d) :
            recordShape v c = recordShape w d := by
          subst w
          rw [eq_of_heq hc]
        exact transport live.sameView live.sameCertificate
      change recordShape live.memory.view live.memory.certificate :: live.memory.ports = _
      rw [same]

/-- The late parameters determine the port claims of the bytecode batch. -/
theorem bytecode_parameters_iff : BytecodeParametersIff := by
  exact HostProofs.bytecode_parameters_iff

/-- The cycle replay shares the native cells with the gather and straddle links. -/
theorem gather_replay_refines : GatherReplayRefines := by
  exact ReplayProofs.gather_replay_refines

end BinaryJoltQed.Piop.Integer.Bridge
