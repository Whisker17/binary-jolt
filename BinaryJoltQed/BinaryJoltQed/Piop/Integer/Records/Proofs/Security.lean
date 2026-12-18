import BinaryJoltQed.Piop.Integer.Records.Proofs.Bridge
import BinaryJoltQed.Piop.Integer.Records.Proofs.Leaf.Handoff
import BinaryJoltQed.Piop.Integer.Records.Proofs.Leaf.Tensors
import BinaryJoltQed.Piop.Integer.Records.Proofs.PrologueTests

/-!
# Proofs of the sparse-prologue security statements

This file proves the completeness, round-by-round soundness and knowledge soundness, evaluation, draw ledger and empty case of the sparse prologue, stated in `Piop/Integer/Records/Statements.lean`.

## Main definitions

The statements are in `Piop/Integer/Records/Statements.lean`.

## Main results

* `decoder_inventory`: `DecoderInventory`.
* `exponent_weights`: `ExponentWeights`.
* `exponent_handoff`: `ExponentHandoff`.

* `sparse_prologue_interfaces`: `SparsePrologueInterfaces`.
* `sparse_prologue_replay`: `SparsePrologueReplay`.
* `sparse_prologue_ledger`: `SparsePrologueLedger`.

* `sparsePrologue_perfectlyComplete`: `SparseProloguePerfectlyComplete`.
* `sparsePrologue_roundByRoundSound`: `SparsePrologueRoundByRoundSound`.
* `sparsePrologue_knowledgeSound`: `SparsePrologueKnowledgeSound`.
* `sparsePrologue_eval`: `SparsePrologueEval`.
* `sparseDraws_eq_coordinates`: `SparseDrawsEqCoordinates`.
* `sparsePrologue_empty`: `SparsePrologueEmpty`.
-/

namespace BinaryJoltQed.Piop.Integer.Records

open Interactive Interaction PFunctor FreeM
open scoped ENNReal
open LayoutProof LeafProof

/-- The stage and the challenge are both recoverable, including the empty vector. -/
private theorem recover_output {Stage : Type} (stage : Stage) (count : ℕ)
    (draws : Fin count → SparseField) :
    stageOf (Stage := Stage) count (updateOutput stage count draws) = stage ∧
    drawsOf (Stage := Stage) count (updateOutput stage count draws) = draws := by
  cases count with
  | zero => exact ⟨rfl, Subsingleton.elim _ _⟩
  | succ => exact ⟨rfl, rfl⟩

/-- The optional challenge is the entire interaction. -/
private theorem draw_eval {Stage : Type} (stage : Stage) (bundle : OracleBundle)
    (data : bundle.Data) (count : ℕ) (draws : Fin count → SparseField) :
    let run := (sparseDraw Stage bundle count stage).eval data (sparseTranscript count draws)
    run.1 = [] ∧ run.2 = (updateOutput stage count draws, data) := by
  cases count <;> exact ⟨rfl, rfl⟩

/-- Count a list of pieces once each by its unique owning block. -/
private theorem count_pieces (blocks : List Block) (pieces : List DecoderSource)
    (distinct : (blocks.map Block.opcode).Nodup)
    (owned : ∀ p ∈ pieces, SparseShape.hasDecoder p.opcode ∧
      ∃ b ∈ blocks, b.opcode = p.opcode) :
    (blocks.map fun b => if SparseShape.hasDecoder b.opcode then
      (pieces.filter fun p => decide (p.opcode = b.opcode)).length else 0).sum =
      pieces.length := by
  induction pieces with
  | nil => simp
  | cons p ps ih =>
    obtain ⟨hd, b, hb, he⟩ := owned p (by simp)
    have one : ((blocks.map Block.opcode).map fun op =>
        if p.opcode = op then 1 else 0).sum = 1 := by
      rw [← List.sum_toFinset _ distinct]
      have mem : p.opcode ∈ blocks.map Block.opcode := List.mem_map.mpr ⟨b, hb, he⟩
      simp [mem]
    rw [List.map_map] at one
    rw [List.length_cons, ← ih (fun q h => owned q (List.mem_cons_of_mem _ h)), ← one]
    rw [← List.sum_map_add]
    apply congrArg List.sum
    apply List.map_congr_left
    intro a _
    by_cases h : p.opcode = a.opcode
    · simp [← h, hd]
    · simp [h]

/-- Each signed remainder block has two decoder inputs in source order. -/
theorem decoder_inventory : DecoderInventory := by
  intro p ha
  have count : (p.shape.blocks.map p.shape.decoderDraws).sum = p.shape.decoderPieces.length :=
    count_pieces _ _ (keys ha.1) (fun _ => decoder_owner ha)
  refine ⟨?_, decoder_order _, ?_, fun _ hb => parts ha hb, ?_⟩
  · rw [← count]
    have per (b : Block) (hb : b ∈ p.shape.blocks) :
        p.shape.decoderDraws b = if SparseShape.hasDecoder b.opcode then 2 else 0 := by
      have h := congrArg List.length (parts ha hb)
      rw [List.length_map] at h
      unfold SparseShape.decoderDraws
      split <;> simp_all only [↓reduceIte, List.length_cons, List.length_nil]
    rw [List.map_congr_left per]
    change _ = 2 * (p.shape.blocks.filter _).length
    generalize p.shape.blocks = bs
    induction bs with
    | nil => rfl
    | cons b bs ih =>
      by_cases h : SparseShape.hasDecoder b.opcode <;> simp [h, ih]
      omega
  · intro d hd
    have get := decoder_get p.layout hd
    have lt := (List.getElem?_eq_some_iff.mp get).choose
    rw [MLayout.plannedClasses, List.getElem?_append_left (by simpa), List.getElem?_map, get]
    rfl
  · intro t
    refine ⟨decoder_indices ha t, normalized_indices ha t .native rfl,
      normalized_indices ha t .advice rfl, ?_⟩
    rw [earlier_length ha t]
    exact congrArg₂ Nat.add
      ((List.length_map (f := LogicalClaim.piece) (as := t.claims.normalized.native)).symm.trans
        (congrArg List.length (normalized_indices ha t .native rfl)))
      ((List.length_map (f := LogicalClaim.piece) (as := t.claims.normalized.advice)).symm.trans
        (congrArg List.length (normalized_indices ha t .advice rfl)))

/-- Every transcript yields the planned weights and auxiliary offsets. -/
theorem exponent_weights : ExponentWeights := by
  intro p ha t
  refine ⟨?_, fun _ hs _ _ get _ hc => logical ha t hs get hc, original ha t, ?_, ?_⟩
  · exact weights_fit ha t
  · intro i
    let d := p.shape.decoderPieces[i]
    have hd : d ∈ p.shape.decoderPieces := List.getElem_mem _
    have get := decoder_get p.layout hd
    have claim : t.claims.decoder[i.val]? = some (claimAt t (ordinal p d.piece)) := by
      rw [decoder_scan ha, List.getElem?_map, List.getElem?_eq_getElem i.isLt]
      rfl
    refine ⟨_, claim, ordinal_val ha (List.getElem?_eq_some_iff.mp get).choose,
      kind_get ha get, ?_, decoder_coefficient ha t hd⟩
    simp [SparsePlan.projectInput, claim]
  · intro level
    have h : level.val < p.shape.auxiliaryClaims := by rw [aux_count]; exact level.isLt
    refine ⟨⟨level.val, h⟩, rfl, ?_⟩
    simp only [SparsePlan.projectInput, level.isLt, ↓reduceDIte, true_and]
    exact aux_at t level

/-- The logical and physical split values give equivalent claims on the configured oracles. -/
theorem exponent_handoff : ExponentHandoff := by
  intro p h hBound placement witness payload t
  let o := placement.sparseOracle witness payload
  refine ⟨involution h t o, unchanged_input h t o, split_sum h t o, ?_⟩
  change t.claims.Holds (p.layout.logicalVector o.records) (p.tables payload) ↔ _
  have cols := columns_hold h t o
  have dec := decoder_hold h t o
  have aux := auxiliary_hold h t o payload
  constructor
  · rintro ⟨d, n, a, r⟩
    exact ⟨cols.mp ⟨n, a⟩, dec.mp d, aux.mp r⟩
  · rintro ⟨c, d, r⟩
    exact ⟨dec.mpr d, (cols.mpr c).1, (cols.mpr c).2, aux.mpr r⟩

/-- Admitted plans give the sparse members their shape conditions. -/
private theorem shape_wf (plan : Option SparsePlan) (ha : ∀ p ∈ plan, p.Admitted) :
    (shapeOfPlan plan).WellFormed := by
  cases plan with
  | none => simp [shapeOfPlan, SparseShape.WellFormed]
  | some p =>
    have h := ha p rfl
    refine ⟨keys h.1, fun _ => decoder_owner h, ?_⟩
    intro a ha
    simp [shapeOfPlan, SparsePlan.shape] at ha
    obtain ⟨_, _, rfl⟩ := ha
    simp [auxiliaryPartialBits, SparsePlan.variableCount]
    omega

/-- A block extends its live prefix with the class's public dummy. -/
private theorem block_records {p : SparsePlan} (ha : p.Admitted) (src : SparseSources p.shape)
    {i : ℕ} {b : Block} (get : p.shape.blocks[i]? = some b) :
    src.records i = recordAt p.layout.counts src.live b.opcode := by
  have count := (block_info ha.1 (List.mem_of_getElem? get)).2.1
  funext j
  simp [SparseSources.records, get, count, recordAt]

/-- Each reserved class contains its live prefix. The public dummy satisfies all sparse
checks on every remaining rank of the rounded class domain.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::MemberBlock::from_block`,
`crates/binary-jolt-arith/src/integer/rv64m.rs::MOpcode::dummy` -/
private theorem live_iff {p : SparsePlan} (ha : p.Admitted) (src : SparseSources p.shape) :
    (∀ op i, i < p.layout.counts op → SparseChecksHold op (src.live op i)) ↔
      p.shape.RecordChecksHold src := by
  constructor
  · intro live i b get j _
    rw [block_records ha src get, recordAt]
    split
    · exact live _ _ ‹_›
    · exact (dummyRecord_checks _).2.2.2.2
  · intro checks op j hj
    have le := ha.1.live_le op
    let b : Block := ⟨op, p.layout.counts op, Nat.clog 2 (p.layout.capacities op), 0⟩
    have hb : b ∈ p.layout.classBlocks := List.mem_map.mpr
      ⟨op, List.mem_filter.mpr ⟨catalog_mem _, decide_eq_true (by omega)⟩, rfl⟩
    obtain ⟨i, get⟩ := List.mem_iff_getElem?.mp hb
    have test := checks i b get j (hj.trans_le (le.trans (Nat.le_pow_clog (by decide) _)))
    rw [block_records ha src get] at test
    change SparseChecksHold op (recordAt p.layout.counts src.live op j) at test
    rwa [recordAt, ite_eq_left hj] at test

/-- A decoder projection uses the padded records of the owning class, across all spans.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::draw` -/
private theorem owner_iff {p : SparsePlan} (ha : p.Admitted) (src : SparseSources p.shape)
    (input : PrologueInput p.shape) (j : Fin p.shape.decoderPieces.length) :
    (∃ b ∈ p.layout.classBlocks, b.opcode = (input.piece j).opcode ∧
      input.decoderValues j = decoderProjection (input.piece j).opcode b.logCapacity
        (recordAt p.layout.counts src.live (input.piece j).opcode) (input.piece j)) ↔
    ∃ i b, p.shape.blocks[i]? = some b ∧ b.opcode = p.shape.decoderPieces[j].opcode ∧
      SparseShape.hasDecoder b.opcode ∧ input.decoderValues j =
        decoderProjection b.opcode b.logCapacity (src.records i) (input.piece j) := by
  have hd := (decoder_owner ha (d := p.shape.decoderPieces[j]) (List.getElem_mem _)).1
  constructor
  · rintro ⟨b, hb, eq, val⟩
    obtain ⟨i, get⟩ := List.mem_iff_getElem?.mp hb
    refine ⟨i, b, get, eq, eq.symm ▸ hd, ?_⟩
    rw [block_records ha src get, eq]
    exact val
  · rintro ⟨i, b, get, eq, _, val⟩
    rw [block_records ha src get, eq] at val
    exact ⟨b, List.mem_of_getElem? get, eq, val⟩

/-- A missing auxiliary geometry indexes no claims. -/
private theorem payload_iff (p : SparsePlan) (src : SparseSources p.shape)
    (input : PrologueInput p.shape) :
    (∀ j, input.auxiliaryValues j = ∑ s ∈ Finset.range (2 ^ p.variableCount),
      input.auxiliaryWeight j s * src.auxiliaryTable s) ↔
    ∀ (a : AuxiliaryGeometry) (h : p.shape.auxiliary = some a) (c : Fin a.claimCount),
      have hc : p.shape.auxiliaryClaims = a.claimCount := by simp [SparseShape.auxiliaryClaims, h]
      input.auxiliaryValues (Fin.cast hc.symm c) = ∑ s ∈ Finset.range (2 ^ a.variableCount),
        input.auxiliaryWeight (Fin.cast hc.symm c) s * src.auxiliaryTable s := by
  constructor
  · intro all a h c
    simp [SparsePlan.shape] at h
    obtain ⟨_, _, rfl⟩ := h
    exact all _
  · intro all j
    cases h : p.capacity with
    | none =>
      have hj := j.isLt
      simp [SparseShape.auxiliaryClaims, SparsePlan.shape, h] at hj
    | some k =>
      have aux : p.shape.auxiliary = some ⟨p.variableCount, p.schedule.nonterminalCount⟩ := by
        simp [SparsePlan.shape, h]
      exact all _ aux (Fin.cast (aux_count p) j)

/-- Changing splits twice recovers the pending leaves and separates the live checks. -/
private theorem leaves_iff (placement : RecordPlacement) (w : placement.Witness) (bits : ℕ → Bool)
    (plan : Option SparsePlan)
    (sel : ∀ p, plan = some p → p.Admitted ∧ p.layout.counts = placement.counts)
    (t : PendingLeaves plan) :
    LeavesHold placement w bits plan t ↔
      (∀ c ∈ earlierLeaves plan t, c.Holds (placement.sparseOracle w bits)) ∧
      (shapeOfPlan plan).SparseRelationsHold (projectLeaves plan t)
        (placement.sparseSources (shapeOfPlan plan) w bits) := by
  cases plan with
  | none =>
    simp [LeavesHold, earlierLeaves, shapeOfPlan, SparseShape.SparseRelationsHold,
      SparseShape.RecordChecksHold]
  | some p =>
    obtain ⟨ha, counts⟩ := sel p rfl
    let src := placement.sparseSources p.shape w bits
    let o := placement.sparseOracle w bits
    let u := p.projectInput t.claims
    have hand (bound : p.layout.ResidualBounded) :=
      (exponent_handoff p ha bound placement w bits (t.changeSplits o)).2.2.2
    dsimp only at hand
    rw [involution ha t o] at hand
    have live := live_iff ha src
    rw [counts] at live
    constructor
    · rintro ⟨⟨bound, holds⟩, checks⟩
      obtain ⟨early, dec, aux⟩ := (hand bound).mp holds
      exact ⟨early, live.mp checks, fun j => (owner_iff ha src u j).mp (dec j),
        (payload_iff p src u).mp aux⟩
    · rintro ⟨early, checks, dec, aux⟩
      exact ⟨⟨mLayout_residualBounded _ ha.1, (hand _).mpr ⟨early,
        fun j => (owner_iff ha src u j).mpr (dec j), (payload_iff p src u).mpr aux⟩⟩,
        live.mpr checks⟩

open private plan_fits ClaimFits from BinaryJoltQed.Piop.Integer.Records.Proofs.Bridge

/-- The prologue checks the live records of every reserved opcode and supplies the
corresponding input claims to the host.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream`,
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::draw` -/
theorem sparse_prologue_interfaces : SparsePrologueInterfaces := by
  intro front ha
  obtain ⟨_, _, _, _, _, _, _, _, _, planMatch⟩ := ha.1
  have selected (p : SparsePlan) (hp : front.plan = some p) :
      p.Admitted ∧ p.layout.counts = front.placement.counts ∧
        p.layout.capacities = front.placement.capacity := by
    refine ⟨ha.2 p hp, ?_⟩
    cases h : front.admitted.bitzPlan with
    | none => simp [hp, h] at planMatch
    | some _ =>
      rw [hp, h] at planMatch
      exact ⟨planMatch.1, planMatch.2.1⟩
  have counts (p : SparsePlan) (hp : front.plan = some p) :
      p.Admitted ∧ p.layout.counts = front.placement.counts :=
    ⟨(selected p hp).1, (selected p hp).2.1⟩
  refine ⟨shape_wf _ ha.2, ?_, ?_, ?_⟩
  · ext ⟨stage, data⟩
    simp only [SparseFront.frontOutputLanguage, sparseInputLanguage, Set.mem_ofPred_eq,
      SparseFront.Carried, leaves_iff _ _ _ _ counts, and_assoc]
    rfl
  · intro stage e he
    obtain ⟨c, hc, eq⟩ := List.mem_filterMap.mp he
    exact (plan_fits _ _ selected stage.2).2 c hc e eq
  · intro stage data draws shapes host realizes
    obtain ⟨st, dr⟩ := recover_output stage _ draws
    simp only [sparseOutputLanguage, Set.mem_ofPred_eq, st, dr, SparseShape.SparseClaimsHold,
      (sparse_host_input_iff _ _ _ _ _ _ _ realizes data).1]

/-- The prologue changes only the sparse checks, preserving all earlier obligations. -/
private theorem front_test (front : SparseFront) (ha : front.Admitted)
    (stage : front.Stage) (data : front.bundle.Data) :
    DrawProof.Test front.shape.prologueLoss ((stage, data) ∈ sparseInputLanguage front)
      (fun x => (updateOutput stage front.shape.drawCount x, data) ∈ sparseOutputLanguage front) := by
  have check := DrawProof.relations _ (front.projectInput stage) (front.sources data)
    (shape_wf _ ha.2)
  refine ((DrawProof.Test.fixed (front.Carried stage data)).and check).congr Iff.rfl ?_
  intro x
  obtain ⟨st, dr⟩ := recover_output stage _ x
  simp only [sparseOutputLanguage, Set.mem_ofPred_eq, st, dr]

/-- Perfect completeness of the sparse prologue. -/
theorem sparsePrologue_perfectlyComplete : SparseProloguePerfectlyComplete := by
  intro front ha
  exact DrawProof.complete (bundle := front.bundle) (L := sparseInputLanguage front)
    (K := sparseOutputLanguage front) (fun s o => (front_test front ha s o).1)

/-- Round-by-round soundness of the sparse prologue. -/
theorem sparsePrologue_roundByRoundSound : SparsePrologueRoundByRoundSound := by
  intro front ha
  exact DrawProof.sound (bundle := front.bundle) (L := sparseInputLanguage front)
    (K := sparseOutputLanguage front) (front_test front ha)

/-- Round-by-round knowledge soundness of the sparse prologue. -/
theorem sparsePrologue_knowledgeSound : SparsePrologueKnowledgeSound := by
  intro front ha
  exact Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing (sparsePrologue_roundByRoundSound front ha)

/-- The prologue makes no check and outputs its draws. -/
theorem sparsePrologue_eval : SparsePrologueEval := by
  intro front stage data draws
  exact draw_eval stage front.bundle data _ draws

/-- The sparse draws are Rust's coordinates. -/
theorem sparseDraws_eq_coordinates : SparseDrawsEqCoordinates := by
  intro shape wf
  have count : (shape.blocks.map shape.decoderDraws).sum = shape.decoderPieces.length :=
    count_pieces _ _ wf.1 wf.2.1
  unfold SparseShape.sparseDraws SparseShape.blockDraws
  rw [List.sum_map_add, List.sum_map_add, count, Nat.add_comm _ shape.decoderPieces.length]

open BinaryJoltQed.Verifier.Transcript

/-- Nonterminal levels each decrease the bit exponent by at least one. -/
private theorem levels_bound {n : ℕ} (s : ExponentSchedule n) :
    s.nonterminalCount ≤ n := by
  have bound (i : ℕ) (hi : i ≤ s.nonterminalCount) : s.logBits i + i ≤ n := by
    induction i with
    | zero => exact le_rfl
    | succ i ih =>
      have prev := ih (by omega)
      obtain ⟨rows, fit⟩ := s.nonterminal_admitted i hi
      change 8 ≤ s.logRows i at rows
      change s.logRows i < s.logBits i at fit
      change s.logBits i - s.logRows i + 7 + (i + 1) ≤ n
      omega
  exact (Nat.le_add_left _ _).trans (bound _ le_rfl)

/-- Every individual batch fits the transcript's byte cap. -/
private theorem lengths_fit (front : SparseFront) (ha : front.Admitted) :
    ∀ n ∈ front.shape.drawLengths, drawFits n := by
  have fit : ∀ plan ∈ front.plan, plan.Admitted := ha.2
  unfold SparseFront.shape
  generalize front.plan = p at fit ⊢
  cases p with
  | none => simp [shapeOfPlan, SparseShape.drawLengths]
  | some plan =>
    have adm := fit plan rfl
    have bits := adm.2.2.1
    intro n hn
    unfold drawFits maxChallengeBytes
    rcases List.mem_append.mp hn with hn | hn
    · obtain ⟨b, hb, h⟩ := List.mem_flatMap.mp hn
      have small := (block_info adm.1 hb).2.2.2
      unfold blockDrawLengths at h
      split_ifs at h <;> simp [List.mem_replicate] at h <;> omega
    · have small := levels_bound plan.schedule
      simp only [shapeOfPlan, SparsePlan.shape, SparseShape.auxiliaryClaims, SparsePlan.capacity] at hn
      split at hn <;> simp_all only [Option.map_none, Option.isSome_none, Bool.false_eq_true,
        ↓reduceIte, List.not_mem_nil, Option.map_some, Option.getD_some, Option.isSome_some,
        List.mem_singleton]
      omega

/-- The replay loop takes a prefix and reverses its accumulated vectors into draw order. -/
private theorem replay_vectors (ns : List ℕ) (fit : ∀ n ∈ ns, drawFits n)
    (acc : List (List SparseField)) (stream recorded rest : List SparseField) :
    (do
      let vs ← List.mapM.loop (m := FS Unit) (fun n => do
        let v ← drawF n
        pure v.toArray.toList) ns acc
      pure vs.flatten : FS Unit (List SparseField)).runReplay stream = .ok (recorded, rest) ↔
      ∃ xs : List SparseField, stream = xs ++ rest ∧ xs.length = ns.sum ∧
        recorded = acc.reverse.flatten ++ xs := by
  induction ns generalizing acc stream with
  | nil =>
    change (Except.ok (acc.reverse.flatten, stream) : Except (Failure Unit) _) = .ok (recorded, rest) ↔ _
    simp [eq_comm, and_comm]
  | cons n ns ih =>
    have ok := fit n (by simp)
    have tail := ih (fun k h => fit k (List.mem_cons_of_mem _ h))
    simp only [List.mapM.loop, FS.runReplay_bind, drawF, FS.runReplay, ok, ↓reduceIte]
    by_cases enough : (stream.take n).length = n
    · simp only [enough, ↓reduceDIte, show @Pure.pure (FS Unit) _ = @FS.pure Unit from rfl, FS.runReplay]
      simp only [FS.runReplay_bind, drawF, show @Pure.pure (FS Unit) _ = @FS.pure Unit from rfl, FS.runReplay] at tail
      rw [tail]
      simp only [List.reverse_cons, List.flatten_append, List.flatten_singleton, List.append_assoc,
        List.sum_cons]
      constructor
      · rintro ⟨xs, hd, hx, hr⟩
        refine ⟨stream.take n ++ xs, ?_, by simp [hx, enough], hr⟩
        rw [List.append_assoc, ← hd, List.take_append_drop]
      · rintro ⟨xs, rfl, hx, hr⟩
        have le : n ≤ xs.length := by omega
        refine ⟨xs.drop n, by simp [List.drop_append_of_le_length le], by simp; omega, ?_⟩
        rw [List.take_append_of_le_length le, List.take_append_drop, hr]
    · simp only [enough, ↓reduceDIte, List.sum_cons]
      constructor
      · intro h; contradiction
      rintro ⟨xs, rfl, hx, _⟩
      exact (enough (by simp [hx]; omega)).elim

/-- The executable draw program and the interactive verifier return the same coordinates. -/
theorem sparse_prologue_replay : SparsePrologueReplay := by
  intro front ha stage data stream recorded rest
  have len := front.shape.drawLengths_sum
  have run := sparsePrologue_eval front stage data
  have replay := replay_vectors front.shape.drawLengths (lengths_fit front ha)
    [] stream recorded rest
  change (sparseReplay front.shape).runReplay stream = .ok (recorded, rest) ↔ _ at replay
  simp only [List.reverse_nil, List.flatten_nil, List.nil_append, len] at replay
  rw [replay]
  constructor
  · rintro ⟨xs, hs, hx, hr⟩
    subst recorded
    subst stream
    refine ⟨fun i => xs[i.val]'(by omega), rfl, ?_, (run _).1, ?_⟩
    · exact List.ext_getElem (by simp [hx]) (by intros; simp)
    · rw [(run _).2]
      exact ⟨(recover_output _ _ _).1, (recover_output _ _ _).2, rfl⟩
  · rintro ⟨draws, hs, hr, _⟩
    exact ⟨recorded, hs, by simp [hr], rfl⟩

/-- The capacity marker is present precisely for a nonempty list of partial tables. -/
private theorem plan_counts (p : Option SparsePlan) (h : ∀ plan ∈ p, plan.Admitted) :
    let shape := shapeOfPlan p
    shape.decoderPieces = (p.map fun plan => plan.layout.decoderInventory).getD [] ∧
    shape.decoderPieces.length = 2 * (shape.blocks.filter fun b =>
      SparseShape.hasDecoder b.opcode).length ∧
    shape.auxiliaryClaims = (p.map fun plan => plan.schedule.nonterminalCount).getD 0 ∧
    (shape.auxiliaryClaims = 0 ↔ shape.auxiliary = none) := by
  cases p with
  | none => exact ⟨rfl, rfl, rfl, ⟨fun _ => rfl, fun _ => rfl⟩⟩
  | some plan =>
    refine ⟨rfl, (decoder_inventory plan (h plan rfl)).1, ?_⟩
    by_cases hn : plan.schedule.nonterminalCount = 0 <;>
      simp [shapeOfPlan, SparsePlan.shape, SparseShape.auxiliaryClaims, SparsePlan.capacity, hn]

/-- The maximum of the block losses vanishes exactly when both coordinate sums vanish. -/
private theorem block_loss_zero (bs : List Block) (base : ℕ) :
    (bs.map fun b =>
      max (if SparseShape.hasComparison b.opcode then b.logCapacity + 7 else 0)
        (if b.opcode.integerClass.signExtension.isSome then b.logCapacity + 6 else 0)).foldr
      max base = 0 ↔ base = 0 ∧ (bs.map SparseShape.comparisonDraws).sum = 0 ∧
        (bs.map SparseShape.signExtensionDraws).sum = 0 := by
  induction bs with
  | nil => simp
  | cons b bs ih =>
    rw [List.map_cons, List.foldr_cons, Nat.max_eq_zero_iff, ih, List.map_cons,
      List.map_cons, List.sum_cons, List.sum_cons, SparseShape.comparisonDraws,
      SparseShape.signExtensionDraws]
    split_ifs <;> simp [and_comm]

/-- The optional phase has no moves exactly when its charge is zero. -/
private theorem loss_zero (shape : SparseShape) (wf : shape.WellFormed)
    (present : shape.auxiliaryClaims = 0 ↔ shape.auxiliary = none) :
    shape.prologueLoss = 0 ↔ shape.drawCount = 0 := by
  rw [SparseShape.prologueLoss, block_loss_zero, SparseShape.drawCount,
    sparseDraws_eq_coordinates shape wf]
  simp only [Nat.add_eq_zero_iff, present, List.length_eq_zero_iff, ite_eq_left_iff,
    one_ne_zero, imp_false, not_not, Bool.and_eq_true, List.isEmpty_iff, Option.isNone_iff_eq_none]
  tauto

/-- A vector challenge contributes a single node and its full error to every path. -/
private theorem draw_ledger (count loss : ℕ) (zero : loss = 0 ↔ count = 0)
    (path : Path (sparseDrawProtocolSpec count)) :
    let nodes := challengeNodesOn oracleRoles (sparseDrawProtocolSpec count) path
    nodes.card = (if loss = 0 then 0 else 1) ∧
      (∑ _ ∈ nodes, (loss : ℝ≥0∞) / 2 ^ 128) = (loss : ℝ≥0∞) / 2 ^ 128 := by
  cases count with
  | zero =>
    obtain rfl := zero.mpr rfl
    cases path
    simp only [sparseDrawProtocolSpec, challengeNodesOn_pure]
    simp
  | succ n =>
    have ne : loss ≠ 0 := fun h => Nat.succ_ne_zero n (zero.mp h)
    simp only [sparseDrawProtocolSpec] at path ⊢
    obtain ⟨_, ⟨⟩⟩ := path
    constructor
    · rw [card_challengeNodesOn_receiver (h := rfl), challengeNodesOn_pure,
        Finset.card_empty, ite_eq_right ne]
    · rw [sum_challengeNodesOn_receiver (h := rfl), challengeNodesOn_pure,
        Finset.sum_empty, add_zero]

/-- Every path charges the loss once and uses Rust's total coordinate count. -/
theorem sparse_prologue_ledger : SparsePrologueLedger := by
  intro front ha
  have wf := (sparse_prologue_interfaces front ha).1
  obtain ⟨inventory, count, aux, present⟩ := plan_counts front.plan ha.2
  have zero := loss_zero front.shape wf present
  refine ⟨SparseShape.drawLengths_sum _, fun h => ?_, inventory, ?_, ?_⟩
  · unfold sparsePrologueProtocolSpec
    rw [zero.mp h]
    rfl
  · unfold SparseShape.drawCount
    rw [sparseDraws_eq_coordinates _ wf, count, aux]
  · exact draw_ledger _ _ zero

/-- Without arithmetic the prologue is the identity. -/
theorem sparsePrologue_empty : SparsePrologueEmpty := by
  rintro ⟨placement, admitted, plan, rest, carried⟩ h
  change plan = none at h
  subst plan
  refine ⟨rfl, rfl, rfl, rfl, rfl, ?_⟩
  intro stage data draws
  exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩

end BinaryJoltQed.Piop.Integer.Records
