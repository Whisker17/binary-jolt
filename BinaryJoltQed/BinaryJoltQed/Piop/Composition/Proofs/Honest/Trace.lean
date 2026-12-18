import BinaryJoltQed.Machine.Run.Proofs.Statements
import BinaryJoltQed.Piop.Composition.Proofs.Machine
import BinaryJoltQed.Piop.Router.Slots.Proofs.Configured
import BinaryJoltQed.Protocol.Constraints.Encoding

/-!
# The native trace of an honest commitment

The selected placement can change both the spare columns and the ordering of the records.
The native checks depend only on the used columns and on the records at each cycle.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Spec Verifier.Transcript

section Honest

open Rv64i Protocol Constraints.Run
open private location from BinaryJoltQed.Spec.Proofs.Cells

variable {shape : Shape} {inst : Instance shape} {sheets : Witness shape}

/-- At the selected widths the padded run has the header's counts and preserves protected RAM. -/
theorem HonestProverInput.padded (input : HonestProverInput inst sheets) :
    let rows := publicRows inst
    let window := machineWindow inst
    let initial := Run.initialState rows
    ValidInstance shape.configuration shape.logT inst.admitted.widths rows
      window.lowestAddress inst.source ∧
    (∀ op, mCount inst.source window initial (2 ^ shape.logT) op =
      inst.witnessGeometry.integerLive op) ∧
    (∀ family, crossingCount inst.source window initial (2 ^ shape.logT) family ≤
      inst.witnessGeometry.straddleCapacity family) ∧
    ∃ state, HonestPremises (logT := shape.logT) shape.configuration inst.admitted.widths
      rows inst.source window inst.statement.panic state ∧
      RunKeeps inst.source window (2 ^ shape.logT) initial
        (ProtectedWord inst.base.protectedWords) := by
  obtain ⟨states, execution, _⟩ := input.run.run
  have final : haltPc inst input.steps = inst.finalPc := by
    obtain ⟨counts, _, header⟩ := Option.map_eq_some_iff.mp input.header
    exact congrArg (fun h : Spec.Header shape.configuration shape.logT => h.finalPc) header
  have bound : input.steps ≤ 2 ^ shape.logT := input.run.withinTrace
  obtain ⟨integer, straddle⟩ :=
    counts_of_honestHeader shape inst input.steps states bound execution input.header
  have reindex (a b : ℕ) (ram : a = inst.base.logKRam) (code : b = inst.base.logKBytecode) :
      let rows := cast (congrArg₂ Tables.PublicRows ram.symm code.symm) inst.base.pub
      let window := cast (congrArg (fun bits => Window (2 ^ bits)) ram.symm)
        (ramWindow shape.configuration inst.base)
      window.lowestAddress = inst.base.lowestAddress.toBitVec ∧
      window.zicclsm = shape.configuration.zicclsm ∧
      Run.CodeProtected window.lowestAddress rows inst.base.protectedWords ∧
      Machine.Run.AdmissibleSailRun inst.source (ramImage inst.base) window rows
        inst.statement.panic (ProtectedWord inst.base.protectedWords) input.steps states ∧
      (∀ op, mCount inst.source window (Run.initialState rows) (2 ^ shape.logT) op =
        inst.witnessGeometry.integerLive op) ∧
      ∀ family, crossingCount inst.source window (Run.initialState rows) (2 ^ shape.logT) family ≤
        inst.witnessGeometry.straddleCapacity family := by
    subst a b
    exact ⟨rfl, rfl, (source_rows_and_code_protected shape inst).2.2.1,
      machineOfPublic execution final, fun op => (integer op).2,
      fun family => (straddle family).2⟩
  obtain ⟨ram, code, rows, same, _, valid⟩ := validInstance_of_admission shape inst
  obtain ⟨low, flag, protectedRows, sail, counts, capacities⟩ := reindex _ _ ram code
  have rowEq : rows = publicRows inst := eq_of_heq (same.trans (cast_heq _ _).symm)
  rw [rowEq, ← low] at valid
  refine ⟨valid, counts, capacities, ?_⟩
  have windowEq : windowOf shape.configuration (Tables.logKRam inst.admitted.widths)
      (machineWindow inst).lowestAddress valid.windowAligned valid.windowFits =
      machineWindow inst := by
    change (machineWindow inst).zicclsm = shape.configuration.zicclsm at flag
    unfold windowOf
    rw [← flag]
  have padded := Machine.Run.honestPremises_of_sailRun shape.configuration shape.logT
    inst.admitted.widths (publicRows inst) (machineWindow inst).lowestAddress inst.source
    valid (ramImage inst.base) inst.statement.panic inst.base.protectedWords input.steps states
  dsimp only at padded
  rw [windowEq] at padded
  exact padded bound protectedRows sail

/-- The selected logical layout reads the exact sheets supplied by the honest prover. -/
theorem LivePlan.honestPlacement (live : LivePlan inst)
    (input : HonestProverInput inst sheets) :
    ∃ execution : Integer.HonestPlacement (live.layout live.valid),
      execution.witness = sheets := by
  obtain ⟨valid, counts, capacities, state, premises, _⟩ := input.padded
  obtain ⟨table, straddles, integer, encoding, placed⟩ := input.table.encoding
  exact ⟨⟨inst.source, machineWindow inst, state, table, straddles, integer,
    valid, premises.windowFlag, premises.runs, encoding, Integer.Records.selected_lawful inst,
    (witnessGeometry_lawful shape inst).1,
    fun op => (counts op).trans (congrFun live.valid.population op), capacities⟩, placed.symm⟩

/-- The writer truncates each opcode's advice before writing any bit above its width. -/
private theorem upper_advice_bit (inst : Instance shape) (straddles : List StraddleRecord)
    (integer : List MRecord) {op : MOp} {rank index bit : ℕ}
    (entry : inst.integerRanks[rank]? = some (op, index)) (high : MOp.width op ≤ bit) :
    inst.recordBit straddles integer (.advice rank bit) = false := by
  simp only [Instance.recordBit, entry, Option.bind_some]
  cases found : (integer.filter fun r => decide (r.op = op))[index]? with
  | none => rfl
  | some record =>
    have member := List.mem_iff_getElem?.mpr ⟨index, found⟩
    have opcode : record.op = op := of_decide_eq_true (List.mem_filter.mp member).2
    have outside : ¬bit < MOp.width record.op := by rw [opcode]; exact not_lt.mpr high
    simp only [Option.any_some, MRecord.committed, BitVec.getLsbD_setWidth,
      decide_eq_false outside, Bool.false_and]

/-- Splitting a physical row between cycle and sheet reads exactly the named record bit. -/
theorem placed_cell (inst : Instance shape)
    (table : Fin (2 ^ shape.logT) → Fin 256 → Bool)
    (straddles : List StraddleRecord) (integer : List MRecord)
    {column row : ℕ} {name : RecordCell}
    (address : ((column, row), name) ∈ inst.recordCells) :
    let T := 2 ^ shape.logT
    column < 256 ∧ row / T < 2 ^ shape.placement.logSheets ∧
      cell (shape := shape) (inst.placeRecords table straddles integer)
        (row % T) (row / T * 256 + column) = inst.recordBit straddles integer name := by
  have fits := blockSizes inst
  rw [← (shapeLayout inst).2.2.2.1] at fits
  obtain ⟨hc, hr, free, unique⟩ := location inst fits address
  intro T
  have pos : 0 < T := Nat.two_pow_pos _
  have sheet : row / T < 2 ^ shape.placement.logSheets := (Nat.div_lt_iff_lt_mul pos).mpr hr
  have spare : ¬(row / T = 0 ∧ column < Instance.nativeColumns shape) := by
    change Instance.nativeColumns shape ≤ column ∨ T ≤ row at free
    rw [Nat.div_eq_zero_iff_lt pos]
    omega
  obtain ⟨⟨p, other⟩, found⟩ := Option.isSome_iff_exists.mp
    ((List.find?_isSome (xs := inst.recordCells) (p := fun e => e.1 == (column, row))).mpr
      ⟨((column, row), name), address, by simp⟩)
  have same : p = (column, row) := by simpa using List.find?_some found
  subst p
  obtain rfl := unique other (List.mem_of_find?_eq_some found)
  refine ⟨hc, sheet, ?_⟩
  change column < 256 at hc
  have divide : (row / T * 256 + column) / 256 = row / T := by
    rw [mul_comm, Nat.mul_add_div (by decide : 0 < 256), Nat.div_eq_of_lt hc, add_zero]
  have low : (row / T * 256 + column) % 256 = column := Nat.mul_add_mod_of_lt hc
  dsimp only [T] at pos sheet divide low spare ⊢
  simp only [cell, Instance.placeRecords, divide, Fin.val_ofNat, low,
    Nat.mod_eq_of_lt sheet, Nat.mod_eq_of_lt (Nat.mod_lt row pos), ite_eq_right spare,
    Nat.div_add_mod' row (2 ^ shape.logT), found, Option.any_some]

/-- A block and its matching rectangle assign the same ordinal to each named cell. -/
theorem block_address {segment index : ℕ} {rect : Rect} {names : List RecordCell}
    {name : RecordCell} (rectangle : shape.placement.rects[segment]? = some rect)
    (block : (blocks inst)[segment]? = some names) (entry : names[index]? = some name) :
    (rect.coordinate index, name) ∈ inst.recordCells := by
  have pair : (rect, names) ∈ shape.placement.rects.zip (blocks inst) :=
    List.mem_iff_getElem?.mpr ⟨segment, List.getElem?_zip_eq_some.mpr ⟨rectangle, block⟩⟩
  exact List.mem_flatMap.mpr ⟨(rect, names), pair, List.mem_map.mpr
    ⟨(name, index), List.mem_zipIdx_iff_getElem?.mpr entry, rfl⟩⟩

/-- Every physical copy of an unused upper bit is zero, including an interleaved odd cell. -/
theorem HonestProverInput.upper_zero (input : HonestProverInput inst sheets)
    {op : MOp} {rank index bit : ℕ} (entry : inst.integerRanks[rank]? = some (op, index))
    (high : MOp.width op ≤ bit) (sheet : Fin (2 ^ shape.placement.logSheets))
    (cycle : Fin (2 ^ shape.logT)) (column : Fin 256)
    (address : ((column.val, sheet.val * 2 ^ shape.logT + cycle.val), .advice rank bit) ∈
      inst.recordCells) : sheets sheet cycle column = false := by
  obtain ⟨table, straddles, integer, _, placed⟩ := input.table.encoding
  have read := (placed_cell inst table straddles integer address).2.2
  rw [← placed, upper_advice_bit inst straddles integer entry high] at read
  have divide {n : ℕ} (i : Fin n) (s : ℕ) : (s * n + i.val) / n = s := by
    rw [mul_comm, Nat.mul_add_div (Nat.zero_le _ |>.trans_lt i.isLt),
      Nat.div_eq_of_lt i.isLt, add_zero]
  have recover {n : ℕ} [NeZero n] (i : Fin n) : Fin.ofNat n i.val = i :=
    Fin.ext (Nat.mod_eq_of_lt i.isLt)
  have last : Fin.ofNat 256 (sheet.val * 256 + column.val) = column :=
    Fin.ext (Nat.mul_add_mod_of_lt column.isLt)
  simpa only [cell, divide, Nat.mul_add_mod_of_lt cycle.isLt, recover, last] using read

end Honest

open Rv64i Protocol Constraints.Run
open Rv64i.StraddleRecord (recordsAt)

variable {shape : Shape} {inst : Instance shape} {sheets : Witness shape}

/-- A load's uncommitted source has no effect on the value linked to the native row. -/
private theorem committed_agrees {K : ℕ} {cfg : Bytecode.Configuration} {state : State K}
    {row : Bytecode.BytecodeRow} {base : Bytecode.BaseWords} {parts : Bytecode.SourceParts}
    {record : StraddleRecord} (checked : record.Agrees cfg state row base parts) :
    record.committed.Agrees cfg state row base parts := by
  unfold StraddleRecord.committed
  split
  · exact checked
  · rename_i load
    exact ⟨checked.kind, checked.baseWord, checked.offset, checked.inside, checked.oldLow,
      checked.oldHigh, fun store => (load store).elim, checked.result⟩

/-- Permuting the committed straddles preserves the empty or singleton list at each cycle. -/
private theorem decoded_encoding {cfg : Bytecode.Configuration} {encode : IntegerEncoder}
    {widths : Layout.ChunkWidths}
    {pub : Tables.PublicRows (Tables.logKRam widths) (Tables.logKBytecode widths)}
    {prog : Program} {w : Window (2 ^ Tables.logKRam widths)}
    {initial : State (2 ^ Tables.logKRam widths)} {T : ℕ}
    {table : Fin T → Fin 256 → Bool} {records decoded : List StraddleRecord}
    {integer : List MRecord}
    (encoding : HonestEncoding cfg encode widths pub prog w initial T table records integer)
    (perm : decoded.Perm (records.map StraddleRecord.committed)) :
    HonestEncoding cfg encode widths pub prog w initial T table decoded integer := by
  have cycle (record : StraddleRecord) : record.committed.cycle = record.cycle := by
    unfold StraddleRecord.committed
    split <;> rfl
  refine ⟨?_, ?_, encoding.integerInTrace⟩
  · intro j state reached
    obtain ⟨i, bc, base, parts, fetch, lower, checks, lane, arithmetic, row, fields, ports⟩ :=
      encoding.cycles j state reached
    refine ⟨i, bc, base, parts, fetch, lower, checks, lane, arithmetic, row, fields, ?_⟩
    have order : (recordsAt decoded j.val).Perm
        ((recordsAt records j.val).map StraddleRecord.committed) := by
      have selected := perm.filter (fun r => r.cycle == j.val)
      rw [List.filter_map] at selected
      simpa only [recordsAt, Function.comp_def, cycle] using selected
    cases crossing : crossingFamily w state i with
    | none =>
      rw [crossing] at ports
      change recordsAt records j.val = [] at ports
      rw [ports, List.map_nil] at order
      exact List.perm_nil.mp order
    | some fam =>
      rw [crossing] at ports
      obtain ⟨record, only, family, agrees⟩ := ports
      rw [only, List.map_singleton] at order
      refine ⟨record.committed, List.perm_singleton.mp order, ?_, committed_agrees agrees⟩
      unfold StraddleRecord.committed
      split <;> exact family
  · intro record member
    obtain ⟨original, earlier, rfl⟩ := List.mem_map.mp (perm.mem_iff.mp member)
    rw [cycle]
    exact encoding.straddleInTrace original earlier

/-- Changing the RAM index type to the selected widths preserves the first byte address. -/
theorem machineWindow_low (inst : Instance shape) :
    (machineWindow inst).lowestAddress = inst.base.lowestAddress.toBitVec := by
  have reindex (a : ℕ) (ram : a = inst.base.logKRam) :
      (cast (congrArg (fun n => Window (2 ^ n)) ram.symm)
        (ramWindow shape.configuration inst.base)).lowestAddress =
          inst.base.lowestAddress.toBitVec := by
    subst a
    rfl
  exact reindex _ (selectedDimensions inst).1

/-- The decoded straddles still encode this execution, and the native prefix is unchanged. -/
theorem HonestProverInput.projected (input : HonestProverInput inst sheets) :
    ∃ table integer,
      HonestEncoding shape.configuration Integer.encodeIntegerFields inst.admitted.widths
        (publicRows inst) inst.source (machineWindow inst) (Run.initialState (publicRows inst))
        (2 ^ shape.logT) table (inst.decodeStraddle sheets) integer ∧
      NativeAgree inst.admitted.widths (sheets ⟨0, Nat.two_pow_pos _⟩) table := by
  obtain ⟨_, counts, capacities, state, premises, _⟩ := input.padded
  obtain ⟨table, records, integer, encoding, placed⟩ := input.table.encoding
  have native := (witnessGeometry_lawful shape inst).1
  obtain ⟨_, projection⟩ := honest_witness_projects _ _ _ _ _ _ _ state _ table records integer _
    (Integer.Records.selected_lawful inst) native counts capacities premises.runs encoding
  rw [placed]
  exact ⟨table, integer, decoded_encoding encoding projection.straddle,
    fun j c used => projection.native j c (used.trans_le native)⟩

/-- The configured equations and protected writes hold on the actual committed sheet zero. -/
theorem HonestProverInput.equations (input : HonestProverInput inst sheets)
    (mask : shape.configuration.mask = 3) :
    let bits := traceBits (shape := shape) sheets
    let records := inst.decodeStraddle sheets
    let widths := inst.admitted.widths
    (∀ point : Fin shape.logT → F128,
      Constraints.Run.ConstraintEquations shape.configuration widths bits records
        (publicRows inst) inst.base.lowestAddress.toBitVec (routes inst) inst.statement.panic
        point (Run.columnRow bits point)) ∧
    Constraints.Run.ProtectionHolds widths bits records (publicRows inst)
      inst.base.protectedWords := by
  obtain ⟨_, _, capacities, state, premises, keeps⟩ := input.padded
  obtain ⟨table, integer, encoding, agree⟩ := input.projected
  have realize : RoutesRealize shape.configuration inst.admitted.widths (publicRows inst)
      (machineWindow inst).lowestAddress (routes inst) := by
    rw [machineWindow_low]
    exact (Router.Slots.canonical_routes_realize_witness _ _ _ _
      inst.admitted.validRegistration.1 _).2
  have absent : (routes inst).straddleLoad = false →
      crossingCount inst.source (machineWindow inst) (Run.initialState (publicRows inst))
        (2 ^ shape.logT) .load = 0 := by
    intro empty
    change decide (0 < inst.header.familySlots .load) = false at empty
    exact Nat.eq_zero_of_le_zero ((capacities .load).trans (Nat.le_of_not_gt
      (of_decide_eq_false empty)))
  obtain ⟨arg, encoder, _⟩ := Integer.integerArgument_exists
  rw [← encoder] at encoding
  obtain ⟨checks, _, _, protection⟩ :=
    (Machine.Run.configured_honest_complete F128 _ mask _ _ _ _ _ _ _ arg _
      premises realize absent).2 table _ integer encoding
  constructor
  · intro point
    have equations := agree.equations (checks point)
    rw [machineWindow_low] at equations
    exact equations
  · obtain ⟨stores, records⟩ := protection _ keeps
    have reads := agree.reads F128
    refine ⟨?_, records⟩
    unfold ProtectedStoresKeep Tables.store traceBits
    rw [reads.ramEq, reads.incEq, reads.fetchEq]
    exact stores

/-- Record parity cancels the crossing correction before the three outer factors are formed. -/
theorem HonestProverInput.lanes (input : HonestProverInput inst sheets)
    (mask : shape.configuration.mask = 3) :
    ∀ row cycle, Tables.laneResidual Encoding.theta
      (Constraints.Run.routedWitness inst.admitted.widths (traceBits (shape := shape) sheets)
        (inst.decodeStraddle sheets) (publicRows inst) (routes inst)) row cycle = 0 := by
  have checks := (input.equations mask).1 0
  obtain ⟨table, embed, lanes⟩ := checks.laneRows
  obtain ⟨other, embed', routed⟩ := routedWitnessMatches_of_identity F128 _ _ _ _ _ _ _
    checks.routedWitness checks.straddleRecords
  cases embedded_unique embed embed'
  intro row cycle
  exact (laneResidual_eq_residual _ _ cycle (fun c hc => routed c hc cycle) row).trans
    (lanes cycle row)

/-- The port occupancy bit agrees with the load selector used in the native routes. -/
theorem load_occupied (inst : Instance shape) :
    (Reduce.Ports.PortGeometry.ofAdmitted inst.admitted).occupied .load =
      decide (0 < inst.header.familySlots .load) := by
  unfold Reduce.Ports.PortGeometry.ofAdmitted
  rw [(acceptedFields inst).1]
  change (inst.header.familySlots .load != 0) = _
  cases inst.header.familySlots .load <;> simp

open private Machine.Run.honest_records from BinaryJoltQed.Machine.Run.Proofs.Replay

/-- A cycle with a straddle record has no nonzero native RAM increment. -/
theorem HonestProverInput.disjoint (input : HonestProverInput inst sheets)
    (mask : shape.configuration.mask = 3) (j : Fin (2 ^ shape.logT))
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
  have exclusive := (Machine.Run.honest_records (lines_of_three mask) lower ob lane executed ports).2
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

/-- The native checks used by the routers, memory batches and column reduction. -/
structure NativeChecks (t : ℕ) (widths : Layout.ChunkWidths)
    (pub : Tables.PublicRows (Tables.logKRam widths) (Tables.logKBytecode widths))
    (cfg : Bytecode.Configuration) (low : Word) (protectedWords : List (ℕ × ℕ))
    (panic load : Bool) (table : Fin (2 ^ t) → Fin 256 → Bool) (records : List StraddleRecord) :
    Prop where
  /-- Every Boolean lane residual vanishes. -/
  lanes : ∀ row cycle, Tables.laneResidual Encoding.theta
    (Constraints.Run.routedWitness widths (fun j c => Tables.ofBool (table j c)) records pub
      (Router.Slots.canonicalRoutes cfg widths low load)) row cycle = 0
  /-- All machine equations hold at every cycle point. -/
  equations : ∀ point : Fin t → F128,
    let bits := fun j c => (Tables.ofBool (table j c) : F128)
    Constraints.Run.ConstraintEquations cfg widths bits records pub low
      (Router.Slots.canonicalRoutes cfg widths low load) panic point (Run.columnRow bits point)
  /-- Native and record writes separately preserve the protected words. -/
  protection : Constraints.Run.ProtectionHolds widths
    (fun j c => (Tables.ofBool (table j c) : F128)) records pub protectedWords
  /-- Straddle cycles leave the native store contribution zero. -/
  disjoint : ∀ j : Fin (2 ^ t), ∀ r ∈ records, r.cycle = j.val → ∀ bit,
    let bits := fun j c => (Tables.ofBool (table j c) : F128)
    Tables.store widths bits pub j * Tables.incTable bits bit j = 0

/-- Both routers see the same native checks after reindexing the trace and public rows. -/
theorem HonestProverInput.nativeChecks (input : HonestProverInput inst sheets)
    (mask : shape.configuration.mask = 3) {admitted : Verifier.Admitted}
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
    exact ⟨input.lanes mask, (input.equations mask).1, (input.equations mask).2,
      input.disjoint mask⟩
  rw [cfg, low, protectedWords, panic, load_occupied]
  exact reindex _ _ _ _ time widths (pub.trans (cast_heq _ _).symm) same

/-- Reading the first sheet with the admitted cycle index changes only its type. -/
theorem original_trace {t : ℕ} (time : t = shape.logT) (sheets : Witness shape) :
    HEq (fun cycle : Fin (2 ^ t) =>
      sheets ⟨0, Nat.two_pow_pos _⟩ (Fin.cast (congrArg (2 ^ ·) time) cycle))
      (sheets ⟨0, Nat.two_pow_pos _⟩) := by
  subst t
  rfl

section Ports

open Reduce.Ports

variable {bundle : OracleBundle} {admitted : Verifier.Admitted}
  {view : Reduce.Cycles.TableView admitted bundle} {geometry : PortGeometry}

/-- The cycle cast used by the port verifier leaves every rectangle unchanged. -/
theorem port_rectangles {native : Memory.Bytecode.NativeConfiguration admitted}
    (rows : NativeRows inst native) (size : view.logCommittedSheets = shape.placement.logSheets)
    (selected : geometry = PortGeometry.ofAdmitted inst.admitted) :
    (portPlacement rows view size geometry selected).configured.placement.rects =
      shape.placement.rects := by
  have reindex {t u : ℕ} (original : Spec.Admitted shape.registration t) (same : u = t) :
      (show Spec.Admitted shape.registration u from same.symm ▸ original).placement =
        original.placement := by
    subst u
    rfl
  exact congrArg Placement.rects ((reindex inst.admitted rows.1).trans (acceptedFields inst).2.1)

/-- The verifier reads the named bit at the local offset of a physical segment piece.
`crates/binary-jolt-arith/src/straddle/geometry.rs::Segment::pieces` -/
theorem placed_segment (placement : PortPlacement geometry view)
    (time : admitted.logT = shape.logT)
    (size : view.logCommittedSheets = shape.placement.logSheets)
    (rectangles : placement.configured.placement.rects = shape.placement.rects)
    (data : bundle.Data) (table : Fin (2 ^ shape.logT) → Fin 256 → Bool)
    (straddles : List StraddleRecord) (integer : List MRecord)
    (reads : ∀ j z, view.cells data j z =
      if cell (shape := shape) (inst.placeRecords table straddles integer) j.val z.val then 1 else 0)
    (family : Reduce.Ports.StraddleFamily) (occupied : geometry.occupied family = true)
    (slot : Vertex (geometry.recordBits family)) (segment index : ℕ)
    {piece position : ℕ} {rect : Rect} {names : List RecordCell} {name : RecordCell}
    (address : segmentAddress geometry family (vertexIndex slot) segment index =
      some (piece, position))
    (located : let first := if family = .store then (segmentSizes geometry .load).length else 0
      shape.placement.rects[first + piece]? = some rect ∧
        (blocks inst)[first + piece]? = some names)
    (entry : names[position]? = some name) :
    placement.segmentBit (fun j z => decide (view.cells data j z = 1)) family slot segment index =
      inst.recordBit straddles integer name := by
  have mapped := block_address located.1 located.2 entry
  obtain ⟨column, sheet, written⟩ := placed_cell inst table straddles integer mapped
  let row := rect.row + position / 2 ^ rect.logColumns
  let col := rect.column + position % 2 ^ rect.logColumns
  change col < 256 at column
  change row / 2 ^ shape.logT < 2 ^ shape.placement.logSheets at sheet
  have inside : row % 2 ^ admitted.logT < 2 ^ admitted.logT ∧
      row / 2 ^ admitted.logT * 256 + rect.column + position % 2 ^ rect.logColumns <
        view.committedColumns := by
    refine ⟨Nat.mod_lt _ (Nat.two_pow_pos _), ?_⟩
    rw [Reduce.Cycles.TableView.committedColumns, size, time, Nat.add_assoc]
    change row / 2 ^ shape.logT * 256 + col < 256 * 2 ^ shape.placement.logSheets
    omega
  simp only [PortPlacement.segmentBit, address, Option.bind_some, rectangles, located.1,
    Option.map_some, occupied, Bool.true_and]
  erw [dite_eq_left inside, reads]
  change decide ((if cell (shape := shape) (inst.placeRecords table straddles integer)
    (row % 2 ^ admitted.logT) (row / 2 ^ admitted.logT * 256 + rect.column +
      position % 2 ^ rect.logColumns) then (1 : F128) else 0) = 1) = _
  rw [time, Nat.add_assoc (_ * 256) rect.column, written]
  cases inst.recordBit straddles integer name <;> simp

end Ports

end BinaryJoltQed.Piop.Composition
