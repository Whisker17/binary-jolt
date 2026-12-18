import BinaryJoltQed.Constraints.Run.Proofs.Native
import BinaryJoltQed.Constraints.Run.Proofs.Registers
import BinaryJoltQed.Constraints.Run.Proofs.Routes

/-!
# Configured whole runs: the owed proofs

The theorems of the statements in `Constraints/Run/Statements.lean`.

## Main statements

* `recordDelta_of_agreeing`: `RecordDeltaOfAgreeing`.
* `extraction_step_eq`: `ExtractionStepEq`.
* `laneRow_of_storesRow`: `LaneRowOfStoresRow`.
* `extract_of_rv64i`: `ExtractOfRv64i`.
* `soundPremises_of_validInstance`: `SoundPremisesOfValidInstance`.
* `honestPremises_of_validInstance`: `HonestPremisesOfValidInstance`.
* `recordIncrement_eq`: `RecordIncrementEq`.
* `canonical_crossing_control`: `CanonicalCrossingControl`.
* `canonical_lane_routes_correct`: `CanonicalLaneRoutesCorrect`.
* `routedWitnessMatches_of_identity`: `RoutedWitnessMatchesOfIdentity`.
* `honest_record_counts`: `HonestRecordCounts`.
* `honest_records_representable`: `HonestRecordsRepresentable`.
* `honest_m_record_recovery`: `HonestMRecordRecovery`.
* `honest_witness_projects`: `HonestWitnessProjects`.
* `honest_placed_m_records`: `HonestPlacedMRecords`.
* `constraintEquations_of_native_agree`: `ConstraintEquationsOfNativeAgree`.
* `scan_agrees_with_history`: `ScanAgreesWithHistory`.
* `scan_agrees_with_extract`: `ScanAgreesWithExtract`.
-/

namespace BinaryJoltQed.Constraints.Run

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Rv64i.StraddleRecord (recordsAt)
open BinaryJoltQed.Bytecode (Configuration BytecodeRow BaseWords SourceParts Variant stores)
open BinaryJoltQed.Protocol (boolTable wordOf laneParts)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)

open Protocol.Tables (ofBool)
open Protocol (registerName)

/-- The XOR of the updates of agreeing records is one record's update or zero. -/
theorem recordDelta_of_agreeing : RecordDeltaOfAgreeing := by
  intro K cfg σ row base parts records j agrees k
  unfold recordDelta
  generalize recordsAt records j = rs at *
  cases rs with
  | nil => rfl
  | cons r rs =>
    have same := fun a ha => delta_eq_of_agrees (agrees a ha) (agrees r (by simp)) k
    rw [xor_fold_constant _ (r.delta k) _ same]
    simp

/-- The extraction step on a checked cycle is `Configured.postWithRecord`. -/
theorem extraction_step_eq : ExtractionStepEq := by
  intro K cfg hap prog w σ i _ row lower base parts ob lane records j checked
  have delta := recordDelta_of_agreeing cfg σ row base parts records j checked.agrees
  unfold stepWithRecords Run.postTotal Configured.postWithRecord
  rw [dite_eq_left ob.ramIndex]
  cases head : (recordsAt records j).head? with
  | none =>
    simp only [head] at delta
    simp [delta]
  | some r =>
    have odd := odd_of_record hap lower ob lane checked (List.mem_of_mem_head? head)
    simp only [head, odd, ↓reduceIte] at delta
    simp [delta, StraddleRecord.delta, StraddleRecord.applyIncrements]
    rfl

/-- A cycle that selects a stored lowered row fetches it. -/
theorem laneRow_of_storesRow : LaneRowOfStoresRow := by
  intro cfg T B widths pub low k i row j lower hs hf
  obtain ⟨hexit, htag, hpc, hft, hmode⟩ := lowered_fields lower
  have hv := fetched_variant hs hf
  simp only [laneRow] at hv
  have hreg : ∀ (g : Fin (2 ^ logKBytecode widths) → Fin 32 → Bool) (r : BitVec 8),
      r.toNat < 32 → (∀ u, g k u = decide (u.val = r.toNat)) →
      registerName (fun u => Protocol.Tables.fetch widths (boolTable B)
        (fun x => ofBool (g x u)) j) = r := by
    intro g r hr hg
    simp only [hf, hg]
    exact Protocol.registerName_toNat r hr
  have a : registerName (fun u => Protocol.Tables.rs1Ra widths (boolTable B) pub u j) =
      row.rs1 := hreg pub.rs1Ra _ hs.rs1_lt hs.rs1
  have b : registerName (fun u => Protocol.Tables.rs2Ra widths (boolTable B) pub u j) =
      row.rs2 := hreg pub.rs2Ra _ hs.rs2_lt hs.rs2
  have d : registerName (fun u => Protocol.Tables.rdWa widths (boolTable B) pub u j) =
      row.rd := hreg pub.rdWa _ hs.rd_lt hs.rd
  simp only [laneRow, hv, Protocol.Tables.pc, Protocol.Tables.imm, Protocol.Tables.ft,
    Protocol.Tables.pcImm, hf, Protocol.wordOf_wordBit, hs.imm, hs.pcImm, PublicRows.ft,
    a, b, d, ← hmode, ← hexit, ← htag]
  rw [← show row.fallThroughPc = pub.pc k + 4#64 from hft, ← hpc]

/-- The configured extractor at `Configuration.rv64i` without records is `Run.extract`. -/
theorem extract_of_rv64i : ExtractOfRv64i := by
  intro F _ _ logT widths bits pub
  funext j
  unfold extract BinaryJoltQed.Run.extract
  generalize j.val = n
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [stateAt, BinaryJoltQed.Run.stateAt, ih, cycleState, BinaryJoltQed.Run.cycleState, laneRow_rv64i,
      stepWithRecords, recordDelta, recordsAt, List.filter_nil, List.map_nil,
      List.foldl_nil, show (0 : Word) = 0#64 from rfl, BitVec.xor_zero]

/-- A valid instance and the configured entries give the soundness premises. -/
theorem soundPremises_of_validInstance : SoundPremisesOfValidInstance := by
  intro F _ _ cfg logT widths bits records pub low routes panic prog valid equations
  exact ⟨valid.dims, valid.encoded, valid.programAligned, valid.rows.admitted, valid.lists,
    equations⟩

/-- A valid instance and a halting run give the completeness premises. -/
theorem honestPremises_of_validInstance : HonestPremisesOfValidInstance := by
  intro cfg logT widths pub low prog valid panic σ w runs halts final outputs
  exact ⟨rfl, valid.admissible, valid.pcRange, valid.rows, valid.rows.admitted,
    runs, halts, final, outputs⟩

/-- The record update as a field table is the embedded bit of `recordDelta`. -/
theorem recordIncrement_eq : RecordIncrementEq := by
  intro R _ _ T widths records k i j
  unfold recordDelta recordIncrement
  rw [xor_fold_bit, show (0 : Word) = 0#64 from rfl, BitVec.getLsbD_zero]
  simp [Function.comp_def, Protocol.Tables.ofBool]

/-- With either Memory tensor, control bit 3 gives the crossing equation under Zicclsm. -/
theorem canonical_crossing_control : CanonicalCrossingControl := by
  intro cfg hm hz F _ _ widths pub low occupied T B records j hot stored
  obtain ⟨identity,zero⟩ := Routing.column (F := F) B widths records pub j low cfg occupied
    recordIncrement_eq (Routing.no_port hm) hot stored ⟨crossingColumn,by decide⟩ (Or.inl rfl)
  simpa only [zero hz, Protocol.Tables.ofBool, Bool.false_eq_true, ↓reduceIte, zero_add]
    using identity

/-- On an admissible layout the configured tensor realizes the witness in both occupancy cases. -/
theorem canonical_lane_routes_correct : CanonicalLaneRoutesCorrect := by
  intro cfg hm widths pub low _ occupied
  refine ⟨rfl, ?_⟩
  intro F _ _ T B records hot stored admitted
  refine ⟨B, fun _ _ => rfl, fun c _ j => ?_⟩
  exact (Routing.column (F := F) B widths records pub j low cfg occupied recordIncrement_eq
    (Routing.no_port hm) (hot j) (stored j) c (Or.inr fun absent => admitted absent j)).1

/-- The record parity cancels the crossing term of control bit 3. -/
theorem routedWitnessMatches_of_identity : RoutedWitnessMatchesOfIdentity := by
  rintro F _ _ T cfg widths bits records pub low routes ⟨B, embed, identity⟩
    ⟨_, C, embed', checked⟩
  cases embedded_unique embed embed'
  refine ⟨B, embed, fun c hc j => ?_⟩
  have parity : (recordsAt records j.val).length % 2 =
      (crossingBit cfg B widths pub j).toNat := (checked j).parity
  have zero : crossingCorrection (R := F) cfg B widths records pub j = 0 := by
    unfold crossingCorrection
    split
    · rw [add_assoc, familyCount_sum, CharP.cast_eq_mod F 2, parity]
      cases crossingBit cfg B widths pub j <;> simp [Protocol.Tables.ofBool, CharTwo.add_self_eq_zero]
    · rfl
  simp [identity c hc j, zero]

/-- The honest witness has the run-derived record counts. -/
theorem honest_record_counts : HonestRecordCounts := by
  intro cfg encode widths pub prog w σ₀ σ T table straddle integer runs honest
  refine ⟨fun op => ?_, fun fam => ?_, fun j hj => ?_⟩
  · unfold mCount
    rw [filter_length_by_index integer MRecord.cycle honest.integerInTrace, filter_range_count]
    refine Finset.sum_congr rfl fun j hj => ?_
    obtain ⟨s, before⟩ := Run.run_prefix prog w σ₀ σ runs (Finset.mem_range.mp hj).le
    obtain ⟨i, bc, base, parts, fetch, _, _, _, _, _, hm, _⟩ :=
      honest.cycles ⟨j, Finset.mem_range.mp hj⟩ s before
    simp only [before, fetch, Option.bind_some]
    cases h : activeMOp i with
    | none => simp only [h, mRecordsAt] at hm; rw [hm]; rfl
    | some o =>
      simp only [h, mRecordsAt] at hm
      by_cases e : o = op <;> simp [hm.2, e]
  · unfold crossingCount
    rw [filter_length_by_index straddle StraddleRecord.cycle honest.straddleInTrace,
      filter_range_count]
    refine Finset.sum_congr rfl fun j hj => ?_
    obtain ⟨s, before⟩ := Run.run_prefix prog w σ₀ σ runs (Finset.mem_range.mp hj).le
    obtain ⟨i, bc, base, parts, fetch, _, _, _, _, _, _, hs⟩ :=
      honest.cycles ⟨j, Finset.mem_range.mp hj⟩ s before
    simp only [before, fetch, Option.bind_some]
    cases h : crossingFamily w s i with
    | none => simp only [h, recordsAt] at hs; rw [hs]; rfl
    | some f =>
      simp only [h, recordsAt] at hs
      obtain ⟨r, hr, hf, _⟩ := hs
      by_cases e : f = fam <;> simp [hr, hf, e]
  · obtain ⟨s, before⟩ := Run.run_prefix prog w σ₀ σ runs hj.le
    obtain ⟨i, bc, base, parts, _, _, _, _, _, _, hm, hs⟩ :=
      honest.cycles ⟨j, hj⟩ s before
    constructor
    · split at hs
      · obtain ⟨_, hr, _⟩ := hs
        simp [hr]
      · simp [hs]
    · split at hm
      · simp [hm.2]
      · simp [hm]

/-- Each honest record points inside the trace and each straddle fits in RAM. -/
theorem honest_records_representable : HonestRecordsRepresentable := by
  intro cfg encode widths pub prog w σ₀ σ T table straddle integer runs honest
  refine ⟨fun r mem => ?_, honest.integerInTrace⟩
  have hj := honest.straddleInTrace r mem
  obtain ⟨s, before⟩ := Run.run_prefix prog w σ₀ σ runs hj.le
  obtain ⟨i, bc, base, parts, _, _, _, _, _, _, _, hs⟩ := honest.cycles ⟨_, hj⟩ s before
  have here : r ∈ recordsAt straddle r.cycle := by simp [recordsAt, mem]
  refine ⟨hj, ?_⟩
  split at hs
  · obtain ⟨a, ha, _, agree⟩ := hs
    rw [ha, List.mem_singleton] at here
    rw [here]
    exact agree.inside
  · rw [hs] at here
    contradiction

/-- From the public initial state, the honest table recovers every virtual M field. -/
theorem honest_m_record_recovery : HonestMRecordRecovery := by
  intro cfg mask encode logT widths pub prog w panic final table straddle integer prem honest r mem
  have bound := honest.integerInTrace r mem
  obtain ⟨σ, before⟩ := Run.run_prefix _ _ _ _ prem.runs bound.le
  let j : Fin (2 ^ logT) := ⟨r.cycle, bound⟩
  obtain ⟨i, bc, base, parts, fetch, lower, ob, _, _, row, hm, _⟩ := honest.cycles j σ before
  have here : r ∈ mRecordsAt integer j.val := by simp [mRecordsAt, j, mem]
  split at hm
  · rename_i op active
    obtain ⟨flags, records⟩ := hm
    rw [records, List.mem_singleton] at here
    have native := encoded_base prem honest (lines_of_three mask) before fetch lower ob row
    have decoded := Run.laneParts_committedRow widths prem.admissible table j _ _ row
      ob.ramIndex ob.pos
    have recover := virtualize_record j op base (encode op base.rs1Value base.rs2Value)
      (pub := pub) (widths := widths) (table := table) native (by rw [decoded]; exact flags)
    have transfer (a b : MRecord) (e : a = b) (ha : a.cycle < 2 ^ logT)
        (ok : a.committed.virtualize table widths pub ha = a.withCommittedAdvice) :
        ∃ hb : b.cycle < 2 ^ logT,
          b.committed.virtualize table widths pub hb = b.withCommittedAdvice := by
      subst b
      exact ⟨ha, ok⟩
    exact transfer _ _ here.symm bound recover
  · rw [hm] at here
    contradiction

/-- With the live counts the honest witness fits and projects back. -/
theorem honest_witness_projects : HonestWitnessProjects := by
  intro cfg encode widths pub prog w σ₀ σ T table straddle integer geo lawful cover live cap
    runs honest
  obtain ⟨hm, hs, _⟩ := honest_record_counts cfg encode widths pub prog w σ₀ σ T table
    straddle integer runs honest
  have fits : geo.Fits straddle integer :=
    ⟨fun op => (hm op).trans (live op), fun fam => (hs fam).trans_le (cap fam)⟩
  have bounds := honest_records_representable cfg encode widths pub prog w σ₀ σ T table
    straddle integer runs honest
  refine ⟨fits, lawful.2 table straddle integer ?_ fits bounds⟩
  intro j c spare
  obtain ⟨s, before⟩ := Run.run_prefix prog w σ₀ σ runs j.isLt.le
  obtain ⟨_, _, _, parts, _, _, _, _, _, row, _⟩ := honest.cycles j s before
  rw [row]
  exact committed_spare widths _ parts c (cover.trans spare)

/-- Reconstructing the M records from the placed witness gives records that pass BitZ. -/
theorem honest_placed_m_records : HonestPlacedMRecords := by
  intro cfg mask arg logT widths pub prog w panic final table straddle integer geo witness
    prem honest cover proj record mem
  obtain ⟨r, hr, rfl⟩ := List.mem_map.mp (proj.integer.mem_iff.mp mem)
  obtain ⟨bound, recover⟩ := honest_m_record_recovery cfg mask arg.encode logT widths pub prog
    w panic final table straddle integer prem honest r hr
  have agree : NativeAgree widths (witness ⟨0, Nat.two_pow_pos _⟩) table :=
    fun j c hc => proj.native j c (hc.trans_le cover)
  have same : r.committed.virtualize (witness ⟨0, Nat.two_pow_pos _⟩) widths pub bound =
      r.committed.virtualize table widths pub bound := by
    simp only [CommittedMRecord.virtualize, (agree.words pub straddle).1, agree.parts]
  refine ⟨bound, ?_⟩
  rw [same, recover, ← arg.committed]
  obtain ⟨σ, before⟩ := Run.run_prefix _ _ _ _ prem.runs bound.le
  obtain ⟨i, bc, base, parts, _, lower, _, _, int, _, hm, _⟩ :=
    honest.cycles ⟨_, bound⟩ σ before
  have here : r ∈ mRecordsAt integer r.cycle := by simp [mRecordsAt, hr]
  split at hm
  · rename_i op active
    rw [hm.2, List.mem_singleton] at here
    rw [here, active_result lower int active]
    exact arg.complete _ _ _ _
  · rw [hm] at here
    contradiction

/-- The configured entries, extraction and protection read only the used columns. -/
theorem constraintEquations_of_native_agree : ConstraintEquationsOfNativeAgree := by
  intro F _ _ _ cfg logT widths B C records pub low routes panic agree bits bits' equations
  have h : NativeAgree widths C B := agree
  refine ⟨fun r => h.equations (equations r), ?_, fun ws => ?_⟩
  · funext j
    simp only [extract, bits, bits', Run.Sound.boolOf_embed]
    exact congrFun (h.states pub records cfg) j.val
  · have reads := h.reads F
    simp only [ProtectionHolds, Protocol.ProtectedStoresKeep, bits, bits', Protocol.Tables.store,
      reads.ramEq, reads.fetchEq, reads.incEq]

/-- The record-aware scan is the configured RAM history. -/
theorem scan_agrees_with_history : ScanAgreesWithHistory := by
  intro T B widths records pub hot
  have bits := scan_prefix_bits B widths records pub recordIncrement_eq hot
  have history (k : Fin (2 ^ logKRam widths)) (j : Fin T) :
      wordOf (fun i => ramVal widths (boolTable B) records pub k i j) =
        scanRam B widths records pub j.val k := by
    apply Run.Sound.wordOf_eq_of_bits
    intro i
    rw [ramVal, Run.Sound.ramVal_eq_ramAt]
    exact bits k i j.val j.isLt.le
  refine ⟨history, fun j => ?_, fun k => ?_⟩
  · obtain ⟨hk, sel⟩ := Protocol.ramWordSelected_ramIndex (R := ZMod 2) widths B j
      (fun c hc => hot j c (by simp [Protocol.Layout.constraintChunks, hc]))
    change ∀ k, Protocol.Tables.ramRa widths (boolTable B) k j = _ at sel
    simp only [scanRead, dite_eq_left hk, ramRead, sel, ite_mul, one_mul, zero_mul,
      Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
    exact history _ j
  · apply Run.Sound.wordOf_eq_of_bits
    intro i
    have endBits := bits k i T le_rfl
    rw [Run.Sound.sum_prefix_of_le _ le_rfl] at endBits
    rw [ramFinal, Run.Sound.ramFinal_eq_ramAt]
    exact endBits

/-- The record-aware scan is the RAM of the configured extractor. -/
theorem scan_agrees_with_extract : ScanAgreesWithExtract := by
  intro F _ _ _ cfg logT widths bits B records pub low routes panic prog sound embed j
  obtain ⟨_, _, equations⟩ := sound.constraints
  have hot := hot_of_embed B widths embed equations.chunksOneHot
  have readback : Run.boolOf bits = B := by
    rw [show bits = fun j c => (Protocol.Tables.ofBool (B j c) : F) from
      funext fun j => funext (embed j)]
    exact Run.Sound.boolOf_embed B
  unfold extract
  rw [readback]
  generalize j.val = n
  induction n with
  | zero => rfl
  | succ n ih =>
    funext k
    rw [stateAt, scanRam]
    by_cases hn : n < 2 ^ logT
    · let t : Fin (2 ^ logT) := ⟨n, hn⟩
      have idx := Protocol.laneParts_ramIndex_toNat B widths t
        (fun c hc => hot t c (by simp [Protocol.Layout.constraintChunks, hc]))
        (by have := sound.dims.ram.2; omega)
      have flag := storesAt_eq B widths pub sound.encoded sound.lists t (hot t)
      simp only [dite_eq_left hn, cycleState, stepWithRecords]
      rw [postTotal_ram _ _ _ _ (Protocol.laneParts_ramIndex_lt B widths t), ih,
        flag, idx, incWord_eq B widths]
    · simp [hn, ih]

end BinaryJoltQed.Constraints.Run
