import BinaryJoltQed.Piop.Composition.Proofs.Honest.Bytecode
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Links
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Trace
import BinaryJoltQed.Piop.Integer.Records.Proofs.Witness.Trace
import BinaryJoltQed.Piop.Router.Cycles.Proofs.OpeningValues

/-!
# Bytecode selectors on the honest trace

An empty BitZ plan excludes every active M instruction. A live plan opens the advice
selector in the cycle router. The port families share a single straddle code opening.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Protocol Verifier.Transcript Memory Integer.Bridge Reduce.Ports
open private Integer.Records.acceptedPlan from BinaryJoltQed.Piop.Integer.Records.Proofs.Selected.Packing
open private Integer.Records.lowered_opcode from BinaryJoltQed.Piop.Integer.Records.Proofs.Witness.Trace

variable {shape : Spec.Shape} {inst : Spec.Instance shape} {sheets : Witness shape}
  {bundle : OracleBundle} {admitted : Verifier.Admitted} {geometry : PortGeometry}
  {view : Reduce.Cycles.TableView admitted bundle}

/-- An empty plan excludes all M reservations. Each live count fits its reservation,
so the padded execution has no active M instruction.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected`
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntry::new` -/
private theorem empty_variant (honest : HonestProverInput inst sheets)
    (mask : shape.configuration.mask = 3) (empty : shape.bitzPlan = none)
    (j : Fin (2 ^ shape.logT)) :
    (Constraints.Run.laneRow shape.configuration (sheets ⟨0, Nat.two_pow_pos _⟩)
      inst.admitted.widths (publicRows inst) j).variant ≠ some .ADVICE := by
  have valid := inst.admitted.bitzPlanValid
  rw [(Spec.acceptedFields inst).1, Integer.Records.acceptedPlan inst, empty] at valid
  change (Spec.presentClasses inst.header.integerCapacity).isEmpty = true at valid
  have noClasses := List.isEmpty_iff.mp valid
  have absent (op : Constraints.Run.MOp) : inst.witnessGeometry.integerLive op = 0 := by
    refine Nat.eq_zero_of_le_zero ((Spec.headerLive inst.header (Spec.headerEntries inst)
      (Integer.Records.MOpcode.index op)).trans ?_)
    by_contra nonzero
    have member : Integer.Records.MOpcode.index op ∈ Spec.presentClasses inst.header.integerCapacity :=
      List.mem_filter.mpr ⟨List.mem_finRange _, decide_eq_true (by omega)⟩
    rw [noClasses] at member
    exact List.not_mem_nil member
  obtain ⟨_, counts, _, state, premises, _⟩ := honest.padded
  obtain ⟨table, integer, encoding, agree⟩ := honest.projected
  obtain ⟨σ, τ, instr, bc, base, parts, k, cycle⟩ :=
    Machine.Run.Replay.cycle (Constraints.Run.lines_of_three mask) premises encoding j
  rw [agree.row (publicRows inst) shape.configuration,
    (Machine.Run.Replay.selection premises cycle).1]
  have opcode := Integer.Records.lowered_opcode cycle.lower
  cases active : Constraints.Run.activeMOp instr with
  | none =>
    simpa only [active] using opcode
  | some op =>
    have zero := (counts op).trans (absent op)
    unfold Constraints.Run.mCount at zero
    have emptyList := List.length_eq_zero_iff.mp zero
    have member : j.val ∈ (List.range (2 ^ shape.logT)).filter (fun n =>
        ((Rv64i.run inst.source (machineWindow inst) n (Run.initialState (publicRows inst))).bind
          fun s => (inst.source s.pc).bind Constraints.Run.activeMOp) = some op) := by
      refine List.mem_filter.mpr ⟨List.mem_range.mpr j.isLt, ?_⟩
      simp [cycle.before, cycle.fetch, active]
    rw [emptyList] at member
    exact False.elim (List.not_mem_nil member)

/-- An empty plan permits the bytecode verifier to use zero for the missing advice claim. -/
theorem HonestProverInput.empty_advice (honest : HonestProverInput inst sheets)
    (mask : shape.configuration.mask = 3) (empty : shape.bitzPlan = none)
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
    exact empty_variant honest mask empty
  obtain ⟨time, widths, cfg, pub, _⟩ := rows
  have inactive := noAdvice _ _ _ _ time widths (pub.trans (cast_heq _ _).symm) same j
  refine (variant_fetch native trace selected j
    (fun variant => Tables.ofBool (decide (variant = some .ADVICE)))).trans ?_
  simp [cfg, inactive, Tables.ofBool]

/-- A present bytecode consumer receives the router's reported field element. -/
private theorem added_value (present : Bool) (value : F128) :
    (addedClaim present value).value = if present then value else 0 := by
  cases present <;> rfl

/-- The shared kind code is the multilinear extension of the bytecode straddle tags. -/
private theorem straddle_code (native : Bytecode.NativeConfiguration admitted)
    (trace : bundle.Data → BitTable admitted) (placement : PortPlacement geometry view)
    (input : Router.Cycles.Input admitted) (data : bundle.Data)
    (linked : Router.Cycles.LinkedStatement Unit (linkPhase geometry))
    (point : Fin admitted.logT → F128) (occupied : (occupiedFamilies geometry).isEmpty = false) :
    ((links (bundle := bundle) geometry native trace placement.tables input).openingAt
      linked point data).shared.code =
      EvalContext.mleAt point (Tables.fetch admitted.widths (fieldTable (trace data))
        (Bytecode.straddleRowTable native)) := by
  have present : (geometry.occupied .load || geometry.occupied .store) = true := by
    cases load : geometry.occupied .load <;> cases store : geometry.occupied .store
    · simp [occupiedFamilies, load, store] at occupied
    all_goals rfl
  rw [StraddleOpening.shared, dite_eq_left present]
  exact Router.Cycles.eval_table_eq_mleAt
    (Tables.fetch admitted.widths (fieldTable (trace data)) (Bytecode.straddleRowTable native)) point

/-- Both advice schedules and every straddle occupancy give the required bytecode openings. -/
theorem bytecode_selectors (native : Bytecode.NativeConfiguration admitted)
    (trace : bundle.Data → BitTable admitted) (records : bundle.Data → List Rv64i.StraddleRecord)
    (placement : PortPlacement geometry view) (claims : MemoryClaims native placement)
    (data : bundle.Data) (input : Router.Cycles.Input admitted) (point : Fin admitted.logT → F128)
    (linked : Router.Cycles.LinkedStatement Unit (linkPhase geometry)) (advice : Bool)
    (occupancy : Bytecode.Occupancy)
    (reported : claims.router = routerClaims geometry input point
      (routerValues (bundle := bundle) native trace records input (geometry.occupied .load)
        advice (geometry.occupied .store) point data) linked
      ((links (bundle := bundle) geometry native trace placement.tables input).openingAt
        linked point data))
    (present : occupancy.advice = advice)
    (occupied : occupancy.straddle = !(occupiedFamilies geometry).isEmpty)
    (chunks : ChunksOneHot admitted.widths (fieldTable (trace data)))
    (absent : advice = false → ∀ j, Tables.fetch admitted.widths (fieldTable (trace data))
      (Bytecode.adviceRowTable native) j = 0) :
    Bytecode.BytecodeMirrorsVanish admitted (trace data) claims.router.cycle ∧
    (native.configuration.adv = true →
      (claims.bytecode occupancy).adviceClaim.value = EvalContext.mleAt claims.router.cycle
        (Tables.fetch admitted.widths (fieldTable (trace data)) (Bytecode.adviceRowTable native))) ∧
    (occupancy.straddle = true →
      (claims.bytecode occupancy).straddleValue.value = EvalContext.mleAt claims.router.cycle
        (Tables.fetch admitted.widths (fieldTable (trace data)) (Bytecode.straddleRowTable native))) := by
  refine ⟨?_, ?_, ?_⟩
  · intro chunk _
    rw [Bytecode.mirrorResidualAtCycle, (chunksOneHot_iff_mirrorResidual _ _).mp chunks chunk,
      map_zero]
  · intro enabled
    simp only [MemoryClaims.bytecode, added_value, Bytecode.advicePresent, enabled, present,
      Bool.and_true, reported, routerClaims]
    cases advice with
    | false =>
      have zero := absent rfl
      simp [EvalContext.mleAt, zero]
    | true => rfl
  · intro active
    have nonempty : (occupiedFamilies geometry).isEmpty = false := by
      simpa only [occupied, Bool.not_eq_true'] using active
    simp only [MemoryClaims.bytecode, added_value, active, reported, routerClaims, nonempty,
      Bool.false_eq_true, ↓reduceIte, Option.map_some, Option.getD_some]
    exact straddle_code native trace placement input data linked point nonempty

end BinaryJoltQed.Piop.Composition
