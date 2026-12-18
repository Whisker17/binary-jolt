import BinaryJoltQed.Piop.Composition.Configured.Proofs.Integer.Coverage
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Integer.FrontSound
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Integer.OuterSums
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Integer.Projection
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Sparse.Host

/-!
# Sparse checks on the committed M records

At each outer exit the ordered gathers and advice tensors determine the reports
on the packed records. The auxiliary member, when present, uses the same
payload as the opening. The indexed outer sums then give the sparse claims
for the split that entered the prologue.
-/

namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Interaction Hosted Integer Integer.Records Integer.Bridge Verifier.Transcript
open Router Reduce.Ports Openings Reduce.Cycles
open private bridge_tiles original_table from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.Completion
open private counts_eq from BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.PackingRows
open private record_rank from BinaryJoltQed.Piop.Integer.Records.Proofs.Bridge
open private MachineProofs.source_eq from BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Machine
open private MachineProofs.native_record MachineProofs.native_record_eq MachineProofs.packed_native
  from BinaryJoltQed.Piop.Integer.Bridge.Proofs.CommittedFront
open private LivePlan.members_represent from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Sources
open private PhysicalSparse.unchanged PhysicalSparse.last from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Sparse.Host

variable {s : Spec.Shape} {inst : Spec.Instance s} {B : OracleBundle}
  (live : LivePlan inst) {read : B.Data → Witness s} {view : BridgeView B}

namespace SparseSound

/-- At each live rank the pointer certificate selects the cycle for the native gather.
The checked native chunks determine the position digits at that cycle.
`crates/binary-jolt-verifier/src/bitz/bridge/certificate.rs::PointerCertificate::new`,
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::SourceId::reads` -/
private theorem source (matched : live.Matches read view) (d : B.Data)
    (split : live.front.stage.Split)
    (hot : view.pointer.OneHot view.live d) (positions : Protocol.PositionSelected
      (fieldTable (view.trace d))) (selected : BytecodeSelected view d)
    (member : MembershipHolds view d) (rank : Fin (2 ^ view.logRecords))
    (active : rank.val < view.live) (op : MOpcode) (i : ℕ)
    (found : live.front.stage.plan.rankRecord rank.val = some (op, i))
    (src : SourceId) (allowed : MachineProofs.native src) (bit : Fin 64) :
    view.recordBit src d rank bit =
      MachineProofs.sourceBit (live.front.stage.plan.recordsOf (read d) op i) src bit := by
  let p := live.front.packing.placement
  let plan := live.front.stage.plan
  let w : ArithmeticWitness view :=
    ⟨plan.layout, plan.admitted, (counts_eq live).symm.trans matched.commitment.counts.symm,
      live.front.stage.sparseShape split, rfl, fun x => p.advice (read x), fun _ _ => 0⟩
  have lookup : view.registration.placement.recordAt rank = some (op, i) := by
    rw [Bridge.RecordPlacement.recordAt, bridge_tiles live matched]
    exact found
  rw [live.rank_record_eq] at found
  obtain ⟨bound, placed⟩ := record_rank p found
  have reads := p.checked_reads read view matched.commitment d
    live.placement_admitted.2.2.2.2.2.2.1 hot positions selected
  let cycle := p.pointer (read d) op i
  let time := Fin.cast (congrArg (2 ^ ·) matched.commitment.traceLength.symm) cycle
  have points : PointsTo view d rank time := by
    have same : Fin.ofNat (2 ^ view.logRecords) (p.recordRanks op i).1 = rank :=
      Fin.ext (by rw [placed]; exact Nat.mod_eq_of_lt rank.isLt)
    have values := (reads.2.2.2 op i bound).2
    rw [same] at values
    intro j
    refine (values j).trans ?_
    change boolField (decide (cycle.val = j.val)) = _
    simp only [boolField, decide_eq_true_eq, Fin.ext_iff, time, Fin.val_cast]
    simp only [eq_comm (a := cycle.val)]
  have native := MachineProofs.native_record w lookup active points positions selected member
  have transfer := MachineProofs.native_record_eq matched.commitment.traceLength
    matched.commitment.widths (matched.commitment.trace d) matched.commitment.publicRows
    time cycle rfl (p.advice (read d) op i)
  have eq : w.live d op i = plan.recordsOf (read d) op i :=
    native.trans (transfer.trans (MachineProofs.packed_native live.front.packing (read d) op i
      (bound.trans_eq (live.front.packing.live op))).symm)
  rw [MachineProofs.source_eq w hot positions lookup src allowed bit, eq]

private theorem endpoints (matched : live.Matches read view) (d : B.Data)
    (split : live.front.stage.Split)
    (prologue : SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    (result : HostOutput (outerShape view.logT) (live.members split prologue).shapes)
    (opening : LastOpening (committedTable view)) :
    let stage := live.front.stage
    let batch := live.members split prologue
    let draws := (stage.prologueOutput split prologue).2
    let claims := stage.endpoints (nativeShape := outerShape view.logT) split
      (stage.sparseShape split) draws batch result
    let ord := live.order_exists matched split prologue result
    let order := Classical.choice ord.choose_spec.2.2
    let input := slotInput (domain := ⟨view.logT⟩) (shapes := batch.shapes) result
    Coverage.Facts live read order.registeredView claims input opening d →
      claims.Holds stage.plan (stage.plan.recordsOf (read d)) := by
  intro stage batch draws claims ord order input facts
  have reg := live.registered_matches matched order
  have count : view.live = (MOpcode.all.map stage.plan.layout.counts).sum := by
    rw [view.live_eq, matched.commitment.counts, counts_eq live]
  rw [MEndpoints.Holds, List.forall_mem_append]
  refine ⟨?_, (live.advice_tensors_iff reg d split _ draws batch
    (nativeShape := outerShape view.logT) result).mp facts.earlier.1⟩
  suffices valid : (claims.values, d) ∈ coverageInputLanguage order.registeredView ↔
      MembershipHolds order.registeredView d ∧
      ∀ c ∈ claims.native, c.value = c.evaluate stage.plan (stage.plan.recordsOf (read d)) from
    (valid.mp facts.covered).2
  refine coverage_input_of_endpoints view ord.choose stage.plan claims order d
    (stage.plan.recordsOf (read d)) (bridge_tiles live matched) count ?_
  intro endpoint rank active claim i found bit used
  obtain ⟨allowed, same⟩ := endpoint_source stage split _ draws batch
    (nativeShape := outerShape view.logT) result claim (claims.native.get_mem endpoint)
    (ord.choose.source (order.index endpoint)) (order.source endpoint)
    (stage.plan.recordsOf (read d) claim.opcode i) i bit used
  exact (source live reg d split facts.pointers (selected_chunks _ _ facts.hot).1
    facts.selected facts.membership rank active claim.opcode i found _ allowed bit).trans same

private theorem member_sums {shape : SparseShape} {input : PrologueInput shape}
    {sources : B.Data → SparseSources shape} {draws : Fin shape.drawCount → F128}
    {batch : SparseBatch B} (rep : batch.Represents shape input sources draws) (d : B.Data)
    (sums : ∀ i, batch.claims i = Hosted.cubeSum ((batch.members i).summand d)) :
    ∀ m ∈ shape.sparseMembers input (sources d) draws, MemberClaimHolds m := by
  obtain ⟨aligned, wire⟩ := rep.2 d
  rw [PhysicalSparse.unchanged _ _ aligned] at wire
  rw [wire]
  intro m mem
  obtain ⟨i, rfl⟩ := List.mem_ofFn.mp mem
  exact (SparseProof.host_cube ((batch.members i).summand d)).trans (sums i).symm

private theorem primitive (stage : IntegerStage) (split : stage.Split) (x : stage.extended.Data)
    (values : ∀ piece, (stage.sources.kind piece).IsDecoder = false →
      split.values.1 piece = ∑ bit, stage.catalogue.binding.weight (stage.originalWeight split)
        piece bit * Integer.bitValue (stage.bits x.1 bit)) (earlier : stage.Stage)
    (carried : (earlier, x.1) ∈ stage.carried) :
    stage.remaining split earlier x := by
  refine ⟨carried, ?_, ?_⟩ <;> intro claim mem <;>
    simp only [IntegerStage.claims, LeafBinding.claims, normalizeEndpoints, splitDecoder,
      List.mem_filter, List.mem_ofFn] at mem <;>
    obtain ⟨⟨⟨piece, rfl⟩, plain⟩, _⟩ := mem <;>
    exact values piece (by simpa only [Bool.not_eq_true'] using plain)

/-- With no coordinates a failed sparse relation would give a nonzero constant
that vanishes on the empty vector. Thus even a single output proves the input.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::verify` -/
theorem zero_draws (stage : IntegerStage) (split : stage.Split)
    (empty : (stage.sparseShape split).drawCount = 0)
    (out : SparseOutput stage.Stage (stage.sparseShape split).drawCount)
    (x : stage.extended.Data)
    (checked : (stage.prologueOutput split out, x) ∈ stage.afterPrologue split) :
    ((stage.prologueOutput split out).1.1, x) ∈ stage.beforePrologue split := by
  refine (prologue_input_exact stage split _ x).mpr ⟨checked.2.1, ?_⟩
  by_contra bad
  obtain ⟨p, ne, _, vanishes⟩ := (DrawProof.relations _ (stage.sparseInput split)
    (stage.sourcesForSparse (stage.sparseShape split) x)
    (configured_routing stage split).1.valid).2 bad
  have : IsEmpty (Fin (stage.sparseShape split).drawCount) :=
    ⟨fun i => (Fin.cast empty i).elim0⟩
  have zero := vanishes (stage.prologueOutput split out).2 checked.2.2
  rw [p.eq_C_of_isEmpty, MvPolynomial.eval_C] at zero
  apply ne
  rw [p.eq_C_of_isEmpty, zero, map_zero]

end SparseSound

namespace LivePlan

/-- The registered view and the data for one actual outer exit. The same projection
of the data supplies the packed records and the native rows. -/
def Covered (sheets : Witness s) : Prop :=
  ∃ (bundle : OracleBundle) (project : bundle.Data → Witness s) (v : BridgeView bundle)
    (claims : MEndpoints) (input : Slots.Input ⟨v.logT⟩) (opening : LastOpening (committedTable v))
    (d : bundle.Data), live.Matches project v ∧ project d = sheets ∧
      Coverage.Facts live project v claims input opening d

set_option maxRecDepth 4096 in
set_option maxHeartbeats 1200000 in
/-- The original member indices determine both the reported outputs and the input
sums. Coverage checks the native endpoints, and the opening checks the advice
tensors and any pending partials of the same payload.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream`,
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::register`,
`crates/binary-jolt-verifier/src/bitz/front.rs::advice_claims` -/
theorem sparse_outer (view : BridgeView B) (matched : live.Matches read view)
    (certificate : PointerCertificateView view)
    (extend : B.Data → live.front.stage.extended.Data) (split : live.front.stage.Split)
    (prologue : SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    (opening : ∀ v : BridgeView B,
      HostOutput (outerShape v.logT) (live.members split prologue).shapes →
        LastOpening (committedTable v))
    (d : B.Data) (same : (extend d).1 = read d)
    (ok : ∀ result, AccessCorrect (opening view result))
    (opens : ∀ result, (opening view result).Holds d → ∀ pending,
      live.front.stage.pendingOpening (nativeShape := outerShape view.logT)
        split (live.members split prologue) result = some pending → pending.Holds (extend d).2) :
    (live.outerWithBridge view matched certificate extend split prologue opening).Proves s d
      ((live.front.stage.prologueOutput split prologue, extend d) ∈
        live.front.stage.afterPrologue split ∧ live.Covered (read d)) := by
  unfold outerWithBridge
  extract_lets placement batch tables
  let stage := live.front.stage
  let sparse := stage.sparseShape split
  let out := stage.prologueOutput split prologue
  let draws := out.2
  let x := extend d
  let sources := stage.sourcesForSparse sparse
  let projected : SparseBatch B :=
    ⟨batch.shapes, projectMembers (bundle := B) (extended := stage.extended) extend batch.members,
      batch.claims, batch.register, batch.terminal⟩
  have rep := LivePlan.members_represent live split prologue
  have projectedRep : projected.Represents sparse (stage.sparseInput split)
      (sources ∘ extend) draws := ⟨rep.1, fun data => rep.2 (extend data)⟩
  have terms := fun tau => (integerMember_terms_agree (outerNative tables view.straddleLoad tau)
    projected.members (.outer sparse (stage.sparseInput split) (sources ∘ extend) draws projected
      (configured_routing stage split).1.valid projectedRep)).1
  let P := stage.remaining split out.1.1 x ∧
    (∀ c ∈ sparse.signExtensionClaims (sources x) draws, c = 0) ∧ live.Covered (read d)
  refine (proves_outer_sums tables view.straddleLoad d projected.members projected.members
    batch.claims (fun _ => rfl) terms (fun i => (rep.1 i).1) matched.native.1
    (live.outer_degrees split prologue matched.native.1) _ P ?_).mono ?_
  · intro result
    let ord := live.order_exists matched split prologue result
    let order := Classical.choice ord.choose_spec.2.2
    refine (Coverage.outer_exit live view matched certificate split prologue result
      (opening view result) d (ok result)).mono ?_
    intro facts
    have checked := SparseSound.endpoints live matched d split prologue result
      (opening view result) facts
    have logical := registered_endpoints_exact stage x sparse (stage.sparseInput split)
      draws batch (outerShape view.logT) result split rfl rep
    have records : stage.witness x.1 = read d := same
    obtain ⟨values, prefixReports, signs⟩ := logical.mp (by rw [records]; exact checked)
    refine ⟨facts.slot, ?_, SparseSound.primitive stage split x values out.1.1 (Set.mem_univ _),
      signs, B, read, order.registeredView, _, _, _, d, live.registered_matches matched order,
      rfl, facts⟩
    intro i
    by_cases hi : i.val < (sparseBlocks sparse).length
    · exact prefixReports i hi
    · refine PhysicalSparse.last stage split x draws batch rep
        (PhysicalSparse.columns view live.physical d) (s := outerShape view.logT) result
        ⟨?_, opens result facts.earlier.2⟩ i hi
      refine PhysicalSparse.endpoints view live.physical d order facts.covered ?_
        (PhysicalSparse.unrouted stage split draws batch (s := outerShape view.logT) result)
      intro c hc
      exact (facts.earlier.1 _ (List.mem_map.mpr ⟨c, hc, rfl⟩)).symm
  · rintro ⟨_, sums, remaining, signs, covered⟩
    exact ⟨⟨rfl, remaining, SparseSound.member_sums rep x sums, signs⟩, covered⟩

open private pending_of_answers from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Front
open private sparse_sound from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Integer.FrontSound

private theorem after_sparse (read : B.Data → Witness s)
    (extend : B.Data → live.front.stage.extended.Data) (split : live.front.stage.Split)
    (out : SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    (opening : ∀ v : BridgeView B, HostOutput (outerShape v.logT) (live.members split out).shapes →
      LastOpening (committedTable v))
    (d : B.Data) (same : (extend d).1 = read d)
    (ok : ∀ result, AccessCorrect (opening (live.bridge read) result))
    (opens : ∀ result, (opening (live.bridge read) result).Holds d → ∀ pending,
      live.front.stage.pendingOpening (nativeShape := outerShape (live.bridge read).logT)
        split (live.members split out) result = some pending → pending.Holds (extend d).2) :
    (live.afterPrologue read extend split out opening).Proves s d
      ((live.front.stage.prologueOutput split out, extend d) ∈ live.front.stage.afterPrologue split) :=
  (live.sparse_outer (live.bridge read) (live.bridge_matches read)
    ⟨_, rfl, live.certificate_placed read⟩ extend split out opening d same ok opens).mono And.left

/-- At one level the payload has empty domain. Every extension therefore gives
the same reports and the same prologue input. -/
theorem single_payload (one : live.front.levels.nonterminalCount = 0)
    (payload : live.front.levels.Payload) : payload = fun _ => false := by
  funext i
  have empty : live.front.levels.payloadSize = 0 := by
    rw [ExponentSchedule.payloadSize, ite_eq_left one]
  exact (Fin.cast empty i).elim0

/-- Pull the outer reports back through the sparse draw on either bundle. When
the coordinate vector is empty the protocol preserves the statement directly.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::verify` -/
theorem sparse_input (read : B.Data → Witness s) (extend : B.Data → live.front.stage.extended.Data)
    (split : live.front.stage.Split)
    (opening : ∀ out : SparseOutput Unit (live.front.stage.sparseShape split).drawCount,
      ∀ v : BridgeView B, HostOutput (outerShape v.logT) (live.members split out).shapes →
        LastOpening (committedTable v))
    (same : ∀ d, (extend d).1 = read d)
    (ok : ∀ out result, AccessCorrect (opening out (live.bridge read) result))
    (opens : ∀ out result d, (opening out (live.bridge read) result).Holds d → ∀ pending,
      live.front.stage.pendingOpening (nativeShape := outerShape (live.bridge read).logT)
        split (live.members split out) result = some pending → pending.Holds (extend d).2)
    (d : B.Data) :
    (Batches.applyBatch (sparseDraw Unit B (live.front.stage.sparseShape split).drawCount)
      () (fun _ => some (Ledger.bridgeId .sparsePrologue))
      (fun out => live.afterPrologue read extend split out (opening out))).Proves s d
      (((), extend d) ∈ live.front.stage.beforePrologue split) := by
  refine sparse_sound live (B := B) extend split _ ?_ () d
  intro out data
  exact live.after_sparse read extend split out (opening out) data (same data)
    (ok out) (fun result => opens out result data)

set_option maxRecDepth 4096 in
set_option maxHeartbeats 1200000 in
/-- The reserved batches establish the front equations and all live sparse checks
on the original sheets. The registered coverage facts refer to those same sheets.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream`,
`crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::AuxPending` -/
theorem sparse_checks (count : PublishedPrimeCountBound) (sheets : Witness s) :
    live.batches.Proves s sheets
      (IntegerEquationsHold live.front.stage.plan.system (live.front.stage.bits sheets) ∧
        (∀ op i, i < live.front.stage.plan.layout.counts op →
          SparseChecksHold op (live.front.stage.plan.recordsOf sheets op i)) ∧
        live.Covered sheets) := by
  have covered : live.batches.Proves s sheets (live.Covered sheets) := by
    refine live.front_proves sheets ?_
    intro bundle project extend split out opening x v eq same ok opens
    rw [← eq]
    exact (live.sparse_outer v (live.bridge_matches project)
      ⟨v.registration.placement.ranks, rfl, live.certificate_placed project⟩
      extend split out opening x same ok opens).mono And.right
  suffices front : live.batches.Proves s sheets
      (((), sheets) ∈ live.front.stage.withSparse.inputLanguage) from
    (front.and covered).mono fun h => ⟨h.1.2, h.1.1.2, h.2⟩
  unfold batches
  dsimp only
  refine live.arithmetic_sound count _ _ ?_ ?_ sheets
  · intro one split out d
    let v := live.bridge (bundle := original s) id
    have matched := live.bridge_matches (bundle := original s) id
    refine live.after_sparse (B := original s) id (fun w => (w, fun _ => false))
      split out _ d rfl ?_ ?_
    · intro _
      change (originalAccess (committedTable v)).Agrees
      have eq := original_table (shape := s) (committedTable v) rfl matched.sheets
        (fun data j z => congrArg boolField (matched.cells data j z))
      rw [eq]
      exact original_agrees v.bytecode matched.native
    · intro result _ pending found
      have absent := (auxiliary_host_endpoint live.front.stage split (d, fun _ => false)
        _ (live.members split out) (outerShape v.logT) result
        (LivePlan.members_represent live split out)).1.mpr one
      cases found.symm.trans absent
  · intro multiple split out d
    let v := live.bridge (bundle := live.front.stage.extended) Prod.fst
    have matched := live.bridge_matches (bundle := live.front.stage.extended) Prod.fst
    refine live.after_sparse (B := live.front.stage.extended) Prod.fst id split out _ d rfl
      (fun _ => extended_agrees live v matched) ?_
    intro result check pending found
    have present := live.auxiliary_present multiple split out
      (nativeShape := outerShape v.logT) result
    have same := Option.some.inj (found.symm.trans
      (Option.some_get (Option.isSome_iff_exists.mpr present)).symm)
    subst pending
    exact pending_of_answers check.2

end LivePlan

end BinaryJoltQed.Piop.Composition.Configured
