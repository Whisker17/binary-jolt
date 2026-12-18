import BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.Encoding
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Integer
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Empty
import BinaryJoltQed.Piop.Composition.Proofs.Position.Ledger

/-!
# Native checks and port projections for the configured batches

These lemmas prove that both routers see the same native checks, that the port reader decodes
each live slot to a committed record, and that an empty plan lets the bytecode verifier use zero
for the missing advice claim.
-/

namespace BinaryJoltQed.Piop.Composition.Configured

section

open Interactive Spec Verifier.Transcript Rv64i Protocol Constraints.Run
open Rv64i.StraddleRecord (recordsAt)
variable {shape : Shape} {inst : Instance shape} {sheets : Witness shape}

open private Machine.Run.honest_records from BinaryJoltQed.Machine.Run.Proofs.Replay

/-- A cycle with a straddle record has no nonzero native RAM increment. -/
private theorem writes_disjoint (input : HonestProverInput inst sheets)
    (scope : shape.configuration.InScope = true) (j : Fin (2 ^ shape.logT))
    (r : StraddleRecord) (member : r ∈ inst.decodeStraddle sheets) (atCycle : r.cycle = j.val)
    (bit : Fin 64) :
    Tables.store inst.admitted.widths (traceBits (shape := shape) sheets) (publicRows inst) j *
      Tables.incTable (traceBits (shape := shape) sheets) bit j = 0 := by
  obtain ⟨_, _, _, state, premises, _⟩ := input.padded
  obtain ⟨table, integer, encoding, agree⟩ := input.projected
  obtain ⟨σ, before⟩ := Run.run_prefix _ _ _ _ premises.runs j.isLt.le
  obtain ⟨τ, after⟩ := Run.run_prefix _ _ _ _ premises.runs j.isLt
  obtain ⟨i, bc, base, parts, fetch, lower, ob, lane, _, row, _, ports⟩ :=
    encoding.cycles j σ before
  obtain ⟨_, _, fetched, executed, _⟩ :=
    (step_eq_some_iff ..).mp (Run.run_step _ _ _ _ _ before after)
  cases Option.some.inj (fetched.symm.trans fetch)
  have enabled : shape.configuration.zicclsm = true := by
    cases flag : shape.configuration.zicclsm with
    | true => rfl
    | false =>
      rw [MachineProof.noCrossingFamily (premises.windowFlag.trans flag)] at ports
      have hit : r ∈ recordsAt (inst.decodeStraddle sheets) j.val :=
        List.mem_filter.mpr ⟨member, beq_iff_eq.mpr atCycle⟩
      change recordsAt (inst.decodeStraddle sheets) j.val = [] at ports
      rw [ports] at hit
      exact False.elim (List.not_mem_nil hit)
  have exclusive := (Machine.Run.honest_records
    ⟨enabled, MachineProof.noExpansion scope⟩ lower ob lane executed ports).2
  have present : r ∈ recordsAt (inst.decodeStraddle sheets) j.val :=
    List.mem_filter.mpr ⟨member, beq_iff_eq.mpr atCycle⟩
  obtain ⟨_, k, stored, read⟩ := encoded_fetch premises fetch lower ob row
  have reads := agree.reads F128
  unfold traceBits
  rw [Tables.store, reads.fetchEq, reads.incEq]
  let bits := fun j c => (Tables.ofBool (table j c) : F128)
  change Tables.store inst.admitted.widths bits (publicRows inst) j * Tables.incTable bits bit j = 0
  unfold bits
  rw [Tables.embed_eq_mapTable, Tables.store_map, Tables.incTable_map, Tables.store, read,
    stored.store, store_digit, read_inc row]
  rcases exclusive with empty | load | idle
  · simp [empty] at present
  · simp [load, Tables.ofBool]
  · simp [idle, Tables.wordBit, Tables.ofBool]

/-- Both routers see the same native checks after reindexing the trace and public rows. -/
theorem nativeChecks (input : HonestProverInput inst sheets)
    (scope : shape.configuration.InScope = true) {admitted : Verifier.Admitted}
    {native : Memory.Bytecode.NativeConfiguration admitted} (rows : NativeRows inst native)
    (table : BitTable admitted) (same : HEq table (sheets ⟨0, Nat.two_pow_pos _⟩)) :
    NativeChecks admitted.logT admitted.widths native.pub native.configuration
      admitted.lowestAddress.toBitVec admitted.protectedWords admitted.statement.panic
      ((Reduce.Ports.PortGeometry.ofAdmitted inst.admitted).occupied .load) table
      (inst.decodeStraddle sheets) := by
  obtain ⟨time, widths, cfg, pub, low, protectedWords, panic⟩ := rows
  have reindex (t : ℕ) (w : Layout.ChunkWidths)
      (p : Tables.PublicRows (Tables.logKRam w) (Tables.logKBytecode w))
      (trace : Fin (2 ^ t) → Fin 256 → Bool) (ht : t = shape.logT)
      (hw : w = inst.admitted.widths) (hp : HEq p (publicRows inst))
      (hh : HEq trace (sheets ⟨0, Nat.two_pow_pos _⟩)) :
      NativeChecks t w p shape.configuration inst.base.lowestAddress.toBitVec
        inst.base.protectedWords inst.statement.panic (decide (0 < inst.header.familySlots .load))
        trace (inst.decodeStraddle sheets) := by
    subst t w
    obtain rfl := eq_of_heq hp
    obtain rfl := eq_of_heq hh
    obtain ⟨checks, protection⟩ := honestEquations input
    have eqs := checks 0
    exact ⟨(MachineProof.residualsIff eqs.routedWitness eqs.straddleRecords).mpr eqs.laneRows,
      checks, protection, writes_disjoint input scope⟩
  rw [cfg, low, protectedWords, panic, load_occupied]
  exact reindex _ _ _ _ time widths (pub.trans (cast_heq _ _).symm) same

end

section

open Interactive Verifier.Transcript Spec Memory Reduce.Ports
open private family_geometry from BinaryJoltQed.Piop.Composition.Proofs.Honest.Segments

variable {bundle : OracleBundle} {admitted : Verifier.Admitted}
  {view : Reduce.Cycles.TableView admitted bundle} {geometry : PortGeometry}
  {native : Bytecode.NativeConfiguration admitted}
  {shape : Shape} {inst : Instance shape} {sheets : Witness shape}

open private committed_stores absent_stores from BinaryJoltQed.Piop.Composition.Proofs.Honest.Ports

/-- The port reader decodes each live slot to a record in the committed family permutation.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::write_straddle_records` -/
theorem portRecords (honest : HonestProverInput inst sheets)
    (scope : shape.configuration.InScope = true) (rows : NativeRows inst native)
    (trace : BitTable admitted) (same : HEq trace (sheets ⟨0, Nat.two_pow_pos _⟩))
    (placement : PortPlacement geometry view) (selected : geometry = PortGeometry.ofAdmitted inst.admitted)
    (size : view.logCommittedSheets = shape.placement.logSheets)
    (rectangles : placement.configured.placement.rects = shape.placement.rects)
    (data : bundle.Data) (reads : ∀ j z, view.cells data j z =
      if cell (shape := shape) sheets j.val z.val then 1 else 0) :
    PortRecords (placement.tables data) (inst.decodeStraddle sheets) ∧
      PortCensus (placement.tables data) (inst.decodeStraddle sheets) ∧
      ∀ k bit j, Read.portWrites (readConfig native) (readHooks native placement) data k bit j =
        Constraints.Run.recordIncrement admitted.widths (inst.decodeStraddle sheets) k bit j := by
  have checks := (nativeChecks honest scope rows trace same).equations 0
  obtain ⟨_, counts, capacities, state, premises, _⟩ := honest.padded
  obtain ⟨table, straddles, integer, encoding, placed⟩ := honest.table.encoding
  obtain ⟨fits, projection⟩ := Constraints.Run.honest_witness_projects _ _ _ _ _ _ _ state _
    table straddles integer _ (Integer.Records.selected_lawful inst)
    (witnessGeometry_lawful shape inst).1 counts capacities premises.runs encoding
  have present (r : Rv64i.StraddleRecord) (member : r ∈ straddles) :
      r.committed ∈ inst.decodeStraddle sheets := by
    rw [placed]
    exact projection.straddle.mem_iff.mpr (List.mem_map_of_mem member)
  have bounds (r : Rv64i.StraddleRecord) (member : r ∈ straddles) :
      r.cycle < 2 ^ geometry.logCycles ∧ r.baseWord + 1 < 2 ^ geometry.logRamWords := by
    obtain ⟨bound, agree⟩ := record_agrees native trace _ checks.straddleRecords r (present r member)
    rw [congrArg PortGeometry.logCycles placement.dimensions, placement.ram]
    exact ⟨bound, agree.inside⟩
  rw [placed] at reads
  refine ⟨?_, ?_, ?_⟩
  · intro family occupied
    have decoded := port_rows_decode inst placement data straddles integer family bounds
      (straddle_segment placement selected rows.1 size rectangles data table straddles integer fits.2
        reads family (List.mem_filter.mp occupied).2)
    refine ⟨_, decoded, fun slot r found => present r ?_⟩
    exact (List.mem_filter.mp (List.mem_iff_getElem?.mpr ⟨_, found⟩)).1
  · refine ⟨straddles, by rw [placed]; exact projection.straddle, ?_⟩
    intro family occupied
    have active := (List.mem_filter.mp occupied).2
    refine ⟨?_, port_rows_decode inst placement data straddles integer family bounds
      (straddle_segment placement selected rows.1 size rectangles data table straddles integer fits.2
        reads family active)⟩
    apply le_trans _ ((family_geometry selected family).2.2 active)
    let tag : Constraints.Run.StraddleFamily := if family = .load then .load else .store
    have equal : (fun r : Rv64i.StraddleRecord =>
        decide (Spec.headerFamily r.family = family.headerFamily)) =
        (fun r => decide (r.family = tag)) := by
      funext r
      cases family <;> cases h : r.family <;> rfl
    rw [equal]
    have capacity := fits.2 tag
    change _ ≤ inst.header.familySlots (Spec.headerFamily tag) at capacity
    have sameFamily : Spec.headerFamily tag = family.headerFamily := by cases family <;> rfl
    rw [sameFamily] at capacity
    exact capacity
  · let stores := straddles.filter fun r => r.kind.isStore
    have test : (fun r : Rv64i.StraddleRecord => decide (r.family = .store)) =
        (fun r => r.kind.isStore) := by
      funext r
      unfold Rv64i.StraddleRecord.family
      cases r.kind.isStore <;> rfl
    have selectedStore : (fun r : Rv64i.StraddleRecord =>
        decide (Spec.headerFamily r.family = Reduce.Ports.StraddleFamily.store.headerFamily)) =
        (fun r => r.kind.isStore) := by
      funext r
      unfold Rv64i.StraddleRecord.family
      cases r.kind.isStore <;> rfl
    have capacity : stores.length ≤ inst.header.familySlots .store := by
      have bound := fits.2 .store
      rw [test] at bound
      exact bound
    apply port_writes_eq native placement data _ stores
    · rw [placed]
      have order := projection.straddle.filter (fun r => r.kind.isStore)
      rw [committed_stores] at order
      exact order.symm
    · intro absent
      rw [absent_stores selected absent] at capacity
      exact List.length_eq_zero_iff.mp (Nat.eq_zero_of_le_zero capacity)
    · intro occupied
      have count := (family_geometry selected .store).2.2 occupied
      have decoded := port_rows_decode inst placement data straddles integer .store bounds
        (straddle_segment placement selected rows.1 size rectangles data table straddles integer fits.2
          reads .store occupied)
      rw [selectedStore] at decoded
      exact ⟨capacity.trans count, decoded⟩

end

section

open Interactive Protocol Verifier.Transcript Memory Integer.Bridge Reduce.Ports

variable {shape : Spec.Shape} {inst : Spec.Instance shape} {sheets : Witness shape}
  {bundle : OracleBundle} {admitted : Verifier.Admitted} {geometry : PortGeometry}
  {view : Reduce.Cycles.TableView admitted bundle}

open private empty_candidate from BinaryJoltQed.Piop.Composition.Proofs.Position.Ledger

/-- When no class is present the padded execution has no active M instruction. -/
private theorem empty_variant (honest : HonestProverInput inst sheets)
    (empty : shape.bitzPlan = none)
    (j : Fin (2 ^ shape.logT)) :
    (Constraints.Run.laneRow shape.configuration (sheets ⟨0, Nat.two_pow_pos _⟩)
      inst.admitted.widths (publicRows inst) j).variant ≠ some .ADVICE := by
  have integer : shape.placement.integer = none := by
    obtain ⟨⟨key, b, r⟩, candidate, place, eq⟩ := empty_candidate inst empty
    simp only [Spec.placeCandidate, Option.bind_eq_bind, Option.bind_eq_some_iff, pure] at place
    obtain ⟨_, _, place⟩ := place
    cases place
    rw [← eq]
  have parity : IntegerIdentities inst sheets :=
    (show RunEncodes .m from m_encodes) shape inst honest.steps sheets
      honest.run honest.header honest.table
  have h := parity.2 j
  intro active
  rw [active] at h
  simp [Spec.Instance.decodeInteger, integer, Constraints.Run.mRecordsAt] at h

/-- An empty plan permits the bytecode verifier to use zero for the missing advice claim. -/
theorem empty_advice (honest : HonestProverInput inst sheets)
    (empty : shape.bitzPlan = none)
    {native : Bytecode.NativeConfiguration admitted} (rows : NativeRows inst native)
    (trace : BitTable admitted) (same : HEq trace (sheets ⟨0, Nat.two_pow_pos _⟩))
    (selected : BytecodeRowSelected admitted.widths (fieldTable trace))
    (j : Fin (2 ^ admitted.logT)) :
    Tables.fetch admitted.widths (fieldTable trace) (Bytecode.adviceRowTable native) j = 0 := by
  have noAdvice (t : ℕ) (w : Layout.ChunkWidths)
      (p : Tables.PublicRows (Tables.logKRam w) (Tables.logKBytecode w))
      (table : Fin (2 ^ t) → Fin 256 → Bool)
      (ht : t = shape.logT) (hw : w = inst.admitted.widths)
      (hp : HEq p (publicRows inst)) (hh : HEq table (sheets ⟨0, Nat.two_pow_pos _⟩)) :
      ∀ i, (Constraints.Run.laneRow shape.configuration table w p i).variant ≠ some .ADVICE := by
    subst t w
    obtain rfl := eq_of_heq hp
    obtain rfl := eq_of_heq hh
    exact empty_variant honest empty
  obtain ⟨time, widths, cfg, pub, _⟩ := rows
  have inactive := noAdvice _ _ _ _ time widths (pub.trans (cast_heq _ _).symm) same j
  refine (variant_fetch native trace selected j
    (fun variant => Tables.ofBool (decide (variant = some .ADVICE)))).trans ?_
  simp [cfg, inactive, Tables.ofBool]

end

end BinaryJoltQed.Piop.Composition.Configured
