import BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.EncodingReplay
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Integer
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.IndexedOuter
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ResumeCycles
import BinaryJoltQed.Piop.Ports.Proofs.Run.Tables

/-!
# Honest machine rows without M or crossing reservations

The header bounds both crossing histories by zero. This still allows Zicclsm
and its Variant control bit. The selected execution supplies the missing-load
condition for the canonical routes. Replay transfers through the used columns
of the actual first sheet, including when the spare columns contain other data.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.MachineRows

open Verifier.Transcript
open Spec.Epoch1 (Shape Instance)
open Commitment (Bundle Committed reader)
open CrossingRegistration
open Constraints.Run (ConstraintEquations NativeAgree crossingBit crossingCount
  honest_record_counts laneRow mCount)
open Constraints.Run.Epoch1 (HonestEncoding selectedRowsOfFrame)
open Protocol.Layout (ChunkWidths)
open Protocol.Tables (PublicRows logKRam logKBytecode ofBool)
open private Configured.adviceAt from BinaryJoltQed.Piop.Composition.Configured.Proofs.Integer

variable {s : Shape} (i : Instance s) (d : (Bundle s).Data)

/-- Sheet zero and the two live lists as read by the cycle continuation. -/
abbrev nativeTrace := Placed.trace (ResumeCycles.placement i) d.2

abbrev history := Placed.rows (ResumeCycles.placement i) d.2

abbrev bits := fieldTable (nativeTrace i d)

abbrev routes :=
  Router.Slots.canonicalRoutes (reader i).program.configuration (reader i).admitted.widths
    (reader i).admitted.lowestAddress.toBitVec ((portGeometry i.frame).occupied .load)

/-- The projection from the paired oracle to the original sheets changes neither read. -/
theorem paired :
    Placed.trace (IndexedOuter.placement i) d = nativeTrace i d ∧
    Placed.rows (IndexedOuter.placement i) d = history i d :=
  ⟨rfl, rfl⟩

/-- The outer factors use precisely the sources, counts and selectors of these rows.
`crates/binary-jolt-verifier/src/stages/router/slots/verify.rs::from_upstream` -/
theorem witness_eq :
    IndexedOuter.witness i d = Constraints.Run.Epoch1.routedWitness
      (reader i).admitted.widths (bits i d) (history i d) (reader i).program.pub (routes i) := by
  let r := reader i
  have trace : nativeTrace i d =
      (Original.oracles i.frame r.admitted r.time).trace d.2 :=
    (r.physical d.2).2.2.2.1
  have scan : history i d =
      (i.frame.decodeTable d.2 .load).live ++ (i.frame.decodeTable d.2 .store).live :=
    (r.physical d.2).2.2.2.2.2.1
  refine (IndexedOuter.witness_eq i d).trans ?_
  unfold bits
  rewrite [trace, scan]
  rfl

/-- Empty reservations force the lists of this encoding to be empty. The
native column agreement refers to the same table that was placed.
`crates/binary-jolt-prover/src/family/counts.rs::FamilyCallCounts::declarations` -/
theorem empty_encoding (off : s.placement.integer = none)
    (absent : ∀ f, i.frame.ranks f = 0) (h : Committed i d) :
    history i d = [] ∧
    ∃ tab, HonestEncoding s.configuration Integer.encodeIntegerFields i.frame.widths
        (rows i) i.source (window i) (Run.initialState (rows i)) (2 ^ s.logT) tab [] [] ∧
      d.2 = i.frame.placeRecords tab [] [] ∧
      NativeAgree i.frame.widths (d.2 ⟨0, Nat.two_pow_pos _⟩) tab := by
  obtain ⟨tab, rs, ms, enc, placed, fits, _, proj, bundle, _⟩ := h.encoding
  obtain ⟨empty, scan⟩ := bundle.2.unreserved absent
  have noM : ms = [] := by
    cases ms with
    | nil => rfl
    | cons x xs =>
      have zero := (fits.1 x.op).trans
        (((IndexedOuter.unreserved off i).2.2.2 (Integer.Records.MOpcode.index x.op)).2)
      simp at zero
  subst rs ms
  exact ⟨(paired i d).2.symm.trans scan, tab, enc, placed, proj.native⟩

/-- Counts concern executed operations. A load discarded into x0 still counts
if it crosses, while a discarded M result does not require Advice. -/
theorem counts (off : s.placement.integer = none)
    (absent : ∀ f, i.frame.ranks f = 0) (h : Committed i d) :
    (∀ fam, crossingCount i.source (window i) (Run.initialState (rows i))
      (2 ^ s.logT) fam = 0) ∧
    ∀ op, mCount i.source (window i) (Run.initialState (rows i)) (2 ^ s.logT) op = 0 := by
  obtain ⟨_, tab, enc, _⟩ := empty_encoding i d off absent h
  obtain ⟨σ, prem⟩ := h.execution.finalState
  have exactCounts := honest_record_counts s.configuration Integer.encodeIntegerFields
    i.frame.widths (rows i) i.source (window i) (Run.initialState (rows i)) σ
    (2 ^ s.logT) tab [] [] prem.runs enc.toHonestEncoding
  exact ⟨fun fam => (exactCounts.2.1 fam).symm, fun op => (exactCounts.1 op).symm⟩

private def NativeRows (t : ℕ) (cfg : Bytecode.Configuration) (w : ChunkWidths)
    (pub : PublicRows (logKRam w) (logKBytecode w)) (low : Rv64i.Word)
    (ws : List (ℕ × ℕ)) (panic load : Bool) (table : Fin (2 ^ t) → Fin 256 → Bool) : Prop :=
  let b := fun j c => (ofBool (table j c) : F128)
  (∀ point : Fin t → F128,
    ConstraintEquations cfg w b [] pub low (Router.Slots.canonicalRoutes cfg w low load)
      panic point (Run.columnRow b point)) ∧
  Constraints.Run.ProtectionHolds w b [] pub ws ∧
  ∀ j, (laneRow cfg table w pub j).variant ≠ some .ADVICE

private theorem replay (off : s.placement.integer = none)
    (absent : ∀ f, i.frame.ranks f = 0) (h : Committed i d) :
    NativeRows s.logT s.configuration i.frame.widths (rows i) (window i).lowestAddress
      i.base.protectedWords i.statement.panic ((portGeometry i.frame).occupied .load)
      (d.2 ⟨0, Nat.two_pow_pos _⟩) := by
  obtain ⟨_, tab, enc, _, agree⟩ := empty_encoding i d off absent h
  obtain ⟨σ, prem⟩ := h.execution.finalState
  let rt := Router.Slots.canonicalRoutes s.configuration i.frame.widths (window i).lowestAddress
    ((portGeometry i.frame).occupied .load)
  have realize : Constraints.Run.RoutesRealize s.configuration i.frame.widths (rows i)
      (window i).lowestAddress rt :=
    (Router.Slots.canonical_routes_realize_witness _ _ _ _ i.scope
      ((portGeometry i.frame).occupied .load)).2
  have normal := MachineProof.noExpansion (cfg := s.configuration) i.scope
  let native := fun j c => (ofBool (tab j c) : F128)
  have equations : ∀ point : Fin s.logT → F128,
      ConstraintEquations s.configuration i.frame.widths native [] (rows i)
        (window i).lowestAddress rt i.statement.panic point (Run.columnRow native point) := by
    cases enabled : s.configuration.zicclsm with
    | true =>
      exact Machine.Run.Replay.equations ⟨enabled, normal⟩ prem enc.toHonestEncoding F128
        realize (fun _ => (counts i d off absent h).1 .load)
    | false =>
      exact Machine.Run.AlignedEncoding.equations
        ⟨⟨enabled, normal⟩, h.execution.valid.programAligned⟩ prem enc.toHonestEncoding F128 realize
  have protection : Constraints.Run.ProtectionHolds i.frame.widths native [] (rows i)
      i.base.protectedWords := by
    cases enabled : s.configuration.zicclsm with
    | true =>
      exact Machine.Run.Replay.protection ⟨enabled, normal⟩ prem enc.toHonestEncoding
        F128 _ h.execution.keeps
    | false =>
      exact Machine.Run.AlignedEncoding.protection
        ⟨⟨enabled, normal⟩, h.execution.valid.programAligned⟩ prem enc.toHonestEncoding
          F128 _ h.execution.keeps
  refine ⟨fun point => agree.equations (equations point), ?_, ?_⟩
  · obtain ⟨stores, updates⟩ := protection
    have reads := agree.reads F128
    refine ⟨?_, updates⟩
    unfold Protocol.ProtectedStoresKeep Protocol.Tables.store
    rw [reads.ramEq, reads.incEq, reads.fetchEq]
    exact stores
  · intro j
    rw [agree.row (rows i) s.configuration]
    have parity := (Configured.adviceAt j prem enc.toHonestEncoding).2
    intro active
    simp [Constraints.Run.mRecordsAt, active] at parity

/-- Reindex the trace and public rows together. Only the address dimensions
and trace exponent change indices, and the reader supplies all three equalities. -/
private theorem reader_rows (off : s.placement.integer = none)
    (absent : ∀ f, i.frame.ranks f = 0) (h : Committed i d) :
    let r := reader i
    NativeRows r.admitted.logT r.program.configuration r.admitted.widths r.program.pub
      r.admitted.lowestAddress.toBitVec r.admitted.protectedWords r.admitted.statement.panic
      ((portGeometry i.frame).occupied .load) (nativeTrace i d) := by
  intro r
  obtain ⟨pub, low, _⟩ := selectedRowsOfFrame i.frame i.base i.source i.sourceProgram
    rfl i.baseChecks.2.2.1 i.selectedLayout i.baseChecks.2.1
  have address : (window i).lowestAddress = i.base.lowestAddress.toBitVec := low
  have selected := replay i d off absent h
  rw [address] at selected
  have move (t : ℕ) (w : ChunkWidths) (p : PublicRows (logKRam w) (logKBytecode w))
      (ht : t = s.logT) (hw : w = i.frame.widths) (hp : HEq p (rows i)) :
      NativeRows t s.configuration w p i.base.lowestAddress.toBitVec i.base.protectedWords
        i.statement.panic ((portGeometry i.frame).occupied .load)
        (fun j => d.2 ⟨0, Nat.two_pow_pos _⟩ (Fin.cast (congrArg (2 ^ ·) ht) j)) := by
    subst t w
    obtain rfl := eq_of_heq hp
    exact selected
  have trace : nativeTrace i d =
      (Original.oracles i.frame r.admitted r.time).trace d.2 :=
    (r.physical d.2).2.2.2.1
  rw [r.config, r.low, r.protection, r.panic, trace]
  exact move _ _ r.program.pub r.time.symm r.widths.symm (r.pub.trans pub.symm)

section Transfer

open Constraints.Run.Epoch1 (CrossingRow DeltasMatch RowsStraddle records laneWitness
  LaneRowsHold RoutedWitnessIdentity StraddleRecordsHold IntegerRecordsHold RamAccess
  OutputsAgree ProtectionHolds crossingCorrection)

variable {t : ℕ} {cfg : Bytecode.Configuration} {w : ChunkWidths}
    {pub : PublicRows (logKRam w) (logKBytecode w)} {low : Rv64i.Word}
    {ws : List (ℕ × ℕ)} {panic load : Bool} {table : Fin (2 ^ t) → Fin 256 → Bool}

abbrev fields {n : ℕ} (B : Fin n → Fin 256 → Bool) :=
  fun j c => (ofBool (B j c) : F128)

/-- The complete replay equations refer to the reconstruction of the actual history.
The record-dependent entries are also given directly in their epoch-1 form. -/
structure TableFacts (t : ℕ) (cfg : Bytecode.Configuration) (w : ChunkWidths)
    (pub : PublicRows (logKRam w) (logKBytecode w)) (low : Rv64i.Word)
    (ws : List (ℕ × ℕ)) (panic load : Bool) (table : Fin (2 ^ t) → Fin 256 → Bool)
    (rs : List CrossingRow) (Z : Fin 448 → Fin (2 ^ t) → F128) : Prop where
  empty : rs = []
  reconstructed : records table w pub rs = []
  equations : ∀ point : Fin t → F128,
    ConstraintEquations cfg w (fields table) (records table w pub rs) pub low
      (Router.Slots.canonicalRoutes cfg w low load) panic point (Run.columnRow (fields table) point)
  bytecodeRow : Protocol.BytecodeRowSelected w (fields table)
  noAdvice : ∀ j, (laneRow cfg table w pub j).variant ≠ some .ADVICE
  noCrossing : ∀ j, crossingBit cfg table w pub j = false
  straddleRecords : StraddleRecordsHold cfg w (fields table) rs pub
  integerRecords : IntegerRecordsHold cfg w (fields table) rs pub
  ramAccess : RamAccess w (fields table) rs pub
  outputs : OutputsAgree w (fields table) rs pub
  protection : ProtectionHolds w (fields table) rs pub ws
  laneRows : LaneRowsHold cfg w (fields table) rs pub low
  routed : RoutedWitnessIdentity cfg w (fields table) rs pub low
    (Router.Slots.canonicalRoutes cfg w low load)
  correction : ∀ j, crossingCorrection (R := F128) cfg table w rs pub j = 0
  columns : ∀ c, Protocol.routedColumn c → ∀ j,
    Z c j = ofBool ((laneWitness rs table w pub cfg low j).column c.val)
  lanes : ∀ row cycle, Protocol.Tables.laneResidual Protocol.Encoding.theta Z row cycle = 0

/-- With no records, parity is the zero crossing bit even when Zicclsm is
enabled. Reconstructing both histories preserves the pre-state and base words. -/
private theorem empty_obligations
    (old : Constraints.Run.StraddleRecordsHold cfg w (fields table) [] pub) :
    StraddleRecordsHold cfg w (fields table) [] pub ∧
    ∀ j, crossingBit cfg table w pub j = false := by
  obtain ⟨_, B, embed, checked⟩ := old
  have same : table = B := Constraints.Run.embedded_unique
    (bits := fields table) (B := table) (C := B) (fun _ _ => rfl) embed
  subst B
  have valid : RowsStraddle [] := by simp [RowsStraddle]
  have updates : DeltasMatch table w pub [] := by simp [DeltasMatch]
  constructor
  · refine ⟨valid, by simp, table, fun _ _ => rfl, updates, ?_⟩
    rw [Constraints.Run.Epoch1.tableState_eq_of_deltasMatch table w pub [] valid updates table,
      Constraints.Run.Epoch1.laneBase_eq_of_deltasMatch table w pub [] valid updates table]
    exact checked
  · intro j
    have parity : 0 = (crossingBit cfg table w pub j).toNat := (checked j).parity
    cases bit : crossingBit cfg table w pub j with
    | false => rfl
    | true => exact (Nat.zero_ne_one (parity.trans (congrArg Bool.toNat bit))).elim

/-- The Variant toggles are still present under Zicclsm. Their two count
sources and the selected row's crossing bit vanish independently.
`crates/binary-jolt-verifier/src/public/routes/builder.rs::Builder::collect` -/
private theorem transfer (rs : List CrossingRow) (Z : Fin 448 → Fin (2 ^ t) → F128)
    (native : NativeRows t cfg w pub low ws panic load table)
    (empty : rs = [])
    (witness : Z = Constraints.Run.Epoch1.routedWitness w (fields table) rs pub
      (Router.Slots.canonicalRoutes cfg w low load)) :
    TableFacts t cfg w pub low ws panic load table rs Z := by
  subst rs
  obtain ⟨eqs, protection, inactive⟩ := native
  have eq := eqs 0
  have valid : RowsStraddle [] := by simp [RowsStraddle]
  have updates : DeltasMatch table w pub [] := by simp [DeltasMatch]
  obtain ⟨checked, clearBit⟩ := empty_obligations (table := table) eq.straddleRecords
  have lanes : LaneRowsHold cfg w (fields table) [] pub low :=
    (Constraints.Run.Epoch1.laneRowsHold_iff table w pub [] valid updates cfg
      (fields table) low).mpr eq.laneRows
  have routing : RoutedWitnessIdentity cfg w (fields table) [] pub low
      (Router.Slots.canonicalRoutes cfg w low load) :=
    (Constraints.Run.Epoch1.routedWitnessIdentity_iff table cfg w (fields table) [] pub low
      (Router.Slots.canonicalRoutes cfg w low load) valid updates).mpr eq.routedWitness
  have correction (j : Fin (2 ^ t)) :
      crossingCorrection (R := F128) cfg table w [] pub j = 0 := by
    simp [crossingCorrection, clearBit j, Constraints.Run.Epoch1.familyCount, ofBool]
  have columns : ∀ c, Protocol.routedColumn c → ∀ j,
      Z c j = ofBool ((laneWitness [] table w pub cfg low j).column c.val) := by
    obtain ⟨B, embed, identity⟩ := routing
    have same : table = B := Constraints.Run.embedded_unique
      (bits := fields table) (B := table) (C := B) (fun _ _ => rfl) embed
    subst B
    intro c hc j
    rw [witness, identity c hc j, correction j, ite_self, add_zero]
  refine ⟨rfl, rfl, eqs, eq.bytecodeRow, inactive, clearBit, checked,
    (Constraints.Run.Epoch1.integerRecordsHold_iff table w pub [] valid updates cfg
      (fields table)).mpr eq.integerRecords,
    (Constraints.Run.Epoch1.ramAccess_iff table w pub [] valid updates
      (fields table)).mpr eq.ramAccess,
    (Constraints.Run.Epoch1.outputsAgree_iff table w pub [] valid updates
      (fields table)).mpr eq.outputs,
    (Constraints.Run.Epoch1.protectionHolds_iff table w pub [] valid updates
      (fields table) ws).mpr protection, lanes, routing, correction, columns, ?_⟩
  obtain ⟨B, embed, holds⟩ := lanes
  have same : table = B := Constraints.Run.embedded_unique
    (bits := fields table) (B := table) (C := B) (fun _ _ => rfl) embed
  subst B
  intro row cycle
  exact (Protocol.laneResidual_eq_residual Z (laneWitness [] table w pub cfg low cycle)
    cycle (fun c hc => columns c hc cycle) row).trans (holds cycle row)

end Transfer

/-- The table facts specialized to the admitted reader, the actual first
message and the very witness used to build the outer polynomial. -/
abbrev Facts :=
  TableFacts (reader i).admitted.logT (reader i).program.configuration
    (reader i).admitted.widths (reader i).program.pub (reader i).admitted.lowestAddress.toBitVec
    (reader i).admitted.protectedWords (reader i).admitted.statement.panic
    ((portGeometry i.frame).occupied .load) (nativeTrace i d) (history i d)
    (IndexedOuter.witness i d)

/-- Both the aligned and Zicclsm configurations use the admitted canonical
routes. Neither a pointer agreement nor an accepting transcript is required. -/
theorem of_committed (off : s.placement.integer = none)
    (absent : ∀ f, i.frame.ranks f = 0) (h : Committed i d) : Facts i d :=
  transfer (history i d) (IndexedOuter.witness i d) (reader_rows i d off absent h)
    (empty_encoding i d off absent h).1 (witness_eq i d)

/-- The pointwise premise of the native outer cube sum on this commitment. -/
theorem lanes (off : s.placement.integer = none)
    (absent : ∀ f, i.frame.ranks f = 0) (h : Committed i d) :
    ∀ row cycle, Protocol.Tables.laneResidual Protocol.Encoding.theta
      (IndexedOuter.witness i d) row cycle = 0 :=
  (of_committed i d off absent h).lanes

/-- Even if the Advice consumer is enabled, the selected row has no such
variant. This follows from record parity and the actual one-hot fetch.
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeConsumer::producer` -/
theorem advice_zero (off : s.placement.integer = none)
    (absent : ∀ f, i.frame.ranks f = 0) (h : Committed i d)
    (j : Fin (2 ^ (reader i).admitted.logT)) :
    Protocol.Tables.fetch (reader i).admitted.widths (bits i d)
      (Memory.Bytecode.adviceRowTable (reader i).program) j = 0 := by
  have facts := of_committed i d off absent h
  refine (variant_fetch (reader i).program (nativeTrace i d) facts.bytecodeRow j
    (fun variant => ofBool (decide (variant = some .ADVICE)))).trans ?_
  simp [facts.noAdvice j, ofBool]

/-- At the cycle handoff, arbitrary fixed pointers and the selections leave
the empty history, native trace, public rows and lane witness unchanged. -/
theorem plan_rows (off : s.placement.integer = none)
    (absent : ∀ f, i.frame.ranks f = 0) (h : Committed i d)
    (route : Straddle.Family → ℕ → ℕ) (xs : Selections i.frame) :
    let p := ResumeCycles.plan off i route xs
    p.rows d.2 = [] ∧ p.trace d.2 = nativeTrace i d ∧
    p.source.routed d.2 = IndexedOuter.witness i d ∧
    Protocol.BytecodeRowSelected (reader i).admitted.widths (fieldTable (p.trace d.2)) ∧
    Constraints.Run.Epoch1.StraddleRecordsHold p.program.configuration (reader i).admitted.widths
      (fieldTable (p.trace d.2)) (p.rows d.2) p.program.pub ∧
    (∀ j, Protocol.Tables.fetch (reader i).admitted.widths (fieldTable (p.trace d.2))
      (Memory.Bytecode.adviceRowTable p.program) j = 0) ∧
    ∀ row cycle, Protocol.Tables.laneResidual Protocol.Encoding.theta
      (p.source.routed d.2) row cycle = 0 := by
  intro p
  have facts := of_committed i d off absent h
  have same : p.source.routed d.2 = IndexedOuter.witness i d := (witness_eq i d).symm
  refine ⟨facts.empty, rfl, same, facts.bytecodeRow, facts.straddleRecords,
    advice_zero i d off absent h, ?_⟩
  rw [same]
  exact facts.lanes

end BinaryJoltQed.Piop.Composition.Epoch1.MachineRows
