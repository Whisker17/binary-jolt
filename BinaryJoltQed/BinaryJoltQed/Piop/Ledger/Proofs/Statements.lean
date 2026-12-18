import BinaryJoltQed.Piop.Integer.Proofs.Sampler
import BinaryJoltQed.Piop.Ledger.Statements

/-!
# Proofs of the statements about the soundness ledger

## Main definitions

* `Indexed` records uniqueness and the possible identifiers of a list of phases.

## Main results

* `spartanOuterError_eq`: `SpartanOuterErrorEq`.
* `basePathError_eq`: `BasePathErrorEq`.
* `ledger_eq_base` specializes the selected schedule to the base path.
* `schedule_rebind` and `ledger_rebind` preserve the schedule and prices at fixed capacities.
* `primeNodeError_le` and `ideal_prime_sample_le` bound realized and ideal prime draws.
* `ramProtectLoss_eq`: `RamProtectLossEq`.
* `ledger_ids_nodup`: `LedgerIdsNodup`.
* `prime_sample_error_eq`: `PrimeSampleErrorEq`.
* `bridge_path_error_le`: `BridgePathErrorLe`.
* `split_bridge_path_error_le`: `SplitBridgePathErrorLe`.
-/

namespace BinaryJoltQed.Piop.Ledger

open scoped ENNReal
open Interactive Interaction PFunctor FreeM Verifier.Transcript Integer.Bridge

/-- Concatenating phase lists adds their charges. -/
private theorem pathError_append (left right : List Phase) :
    pathError (left ++ right) = pathError left + pathError right := by
  simp [pathError]

/-- With no hosted members, all rounds have the native degree. -/
private theorem native_round_error (batch : Batch) (name : String) (rounds degree : ℕ) :
    pathError (hostedRoundPhases batch name rounds degree []) =
      rounds * nodeError degree := by
  have degrees : hostedDegrees rounds degree [] = List.replicate rounds degree := by
    simp [hostedDegrees, Hosted.paddedDegree, List.ofFn_const]
  rw [hostedRoundPhases, degrees, pathError, roundPhases, List.map_map]
  change (List.map (Price.error ∘ Prod.fst) _).sum = _
  rw [← List.map_map, List.zipIdx_map_fst, List.map_replicate, List.map_replicate,
    List.sum_replicate, nsmul_eq_mul]
  rfl

/-- Numbering the draws preserves the sum of their prices. -/
private theorem draw_error (batch : Batch) (layer : ℕ) (draws : List Draw) (start : ℕ) :
    pathError (drawPhases batch layer draws start) =
      (draws.map fun draw => draw.price.error).sum := by
  induction draws generalizing start with
  | nil => rfl
  | cons draw draws ih =>
    change draw.price.error + pathError (drawPhases batch layer draws (start + 1)) = _
    rw [ih, List.map_cons, List.sum_cons]

/-- Express the field size in the denominator of the published bounds. -/
private theorem fieldSize_eq : fieldSize = (2 : ℝ≥0∞) ^ 128 := by
  have card : Fintype.card F128 = 2 ^ 128 := field_card_eq_two_pow_128
  change (Fintype.card F128 : ℝ≥0∞) = _
  rw [card, Nat.cast_pow, Nat.cast_ofNat]

/-- The Spartan outer term of the ledger is $(4(6+t)+1)/2^{128}$. -/
theorem spartanOuterError_eq : SpartanOuterErrorEq := by
  intro p
  rw [spartanOuterError, spartanOuterPhases, pathError_append, native_round_error, draw_error]
  simp only [binaryDraw, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero,
    Price.error, Price.idealError, nodeError, fieldSize_eq, div_eq_mul_inv]
  push_cast
  ring

/-- The base path sums to $(70 + (16 + D)t + 4a + 2b)/2^{128}$. -/
theorem basePathError_eq : BasePathErrorEq := by
  intro p
  simp only [basePathError, basePhases, spartanOuterPhases, routerSlotsPhases, routerCyclesPhases,
    memoryReadPhases, memoryValuePhases, memoryBytecodePhases, reduceCyclesPhases,
    pathError_append, native_round_error, draw_error, memoryReadDraws, List.isEmpty_nil,
    ite_true, List.nil_append, List.cons_append, List.map_cons, List.map_nil, List.sum_cons,
    List.sum_nil, add_zero, binaryDraw, Price.error, Price.idealError, nodeError,
    fieldSize_eq, div_eq_mul_inv]
  push_cast
  ring

/-- Without a reservation or sheet growth the selected ledger is exactly the base path.
This also covers enabled extensions with no reserved ranks.
`crates/binary-jolt-verifier/src/hosting.rs::Hosting::before_ports`,
`crates/binary-jolt-verifier/src/grinding.rs::PhaseTable::from_statement_schedule` -/
theorem ledger_eq_base (shape : Spec.Shape) (plan : shape.bitzPlan = none)
    (integer : shape.placement.integer = none) (ports : occupiedStraddles shape = [])
    (sheets : shape.placement.logSheets ≤
      shape.placement.nativeLogSheets shape.logKBytecode shape.logKRam.toNat) :
    ledger shape (ScheduleInputs.ofShape shape) = basePhases (BaseParameters.ofShape shape) := by
  simp [ledger, ScheduleInputs.ofShape, plan, integer, ports, not_lt.mpr sheets,
    sparseProloguePhases, sparseLoss, parameterGroups, straddleReads, basePhases]

/-- The header reads the capacity of each M class independently of its live prefix. -/
private theorem integer_capacity_rebind (shape : Spec.Shape) (entries : Full.RecordEntries)
    (caps : entries.capacityOf = shape.records.capacityOf) :
    (Spec.Shape.header { shape with records := entries } 0).integerCapacity =
      (shape.header 0).integerCapacity := by
  funext op
  exact congrFun caps (.m op)

/-- Rebinding the live counts preserves every challenge group and every hosted window.
The sparse checks depend on the reserved opcodes and their heights, even at zero live count.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::bind_m_counts`,
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparseGeometry::bind_counts` -/
theorem schedule_rebind (shape : Spec.Shape) (entries : Full.RecordEntries)
    (caps : entries.capacityOf = shape.records.capacityOf) :
    ScheduleInputs.ofShape { shape with records := entries } = ScheduleInputs.ofShape shape := by
  have occupied : occupiedStraddles { shape with records := entries } = occupiedStraddles shape := by
    simp only [occupiedStraddles, caps]
  simp only [ScheduleInputs.ofShape, occupied, integer_capacity_rebind shape entries caps]
  cases shape.bitzPlan with
  | none => rfl
  | some plan =>
    simp only [Option.map_some, Option.getD_some, Integer.Records.MLayout.classBlocks,
      Spec.BitzPlan.bound_capacities, sparseLoss, bridgePlan, List.map_map, List.any_map,
      List.flatMap_map, Function.comp_def, sparseDegrees, blockEndpoints,
      Integer.Records.SparseShape.comparisonDraws, Integer.Records.SparseShape.signExtensionDraws]
    rfl

/-- At fixed capacities and placement, live counts change neither the ordered identifiers
nor the prices. This includes singleton reservations and partially filled classes.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic` -/
theorem ledger_rebind (shape : Spec.Shape) (entries : Full.RecordEntries)
    (caps : entries.capacityOf = shape.records.capacityOf) :
    let rebound := { shape with records := entries }
    ledger rebound (ScheduleInputs.ofShape rebound) = ledger shape (ScheduleInputs.ofShape shape) := by
  dsimp only
  rw [schedule_rebind shape entries caps]
  simp only [ledger, integer_capacity_rebind shape entries caps]
  rfl

/-- With an occupied writer the `RamProtect` phase has loss $a + 1 + [\mathrm{folds} \ne 0]$. -/
theorem ramProtectLoss_eq : RamProtectLossEq := by
  intro logKRam folds hAddress
  by_cases hFolds : folds = 0 <;>
    simp [ramProtectGroups, group, GroupKind.len, hAddress.ne', hFolds, phaseLoss,
      relationBit, GroupKind.loss]

/-! ### Uniqueness of phase identifiers -/

/-- The identifiers are distinct and all lie in the stated region. -/
private structure Indexed (phases : List Phase) (region : PhaseId → Prop) : Prop where
  nodup : (phases.map Phase.id).Nodup
  within : ∀ id ∈ phases.map Phase.id, region id

/-- Enlarge a region after checking uniqueness inside it. -/
private theorem Indexed.weaken {phases : List Phase} {small large : PhaseId → Prop}
    (h : Indexed phases small) (hSub : ∀ id, small id → large id) :
    Indexed phases large :=
  ⟨h.nodup, fun id hmem => hSub id (h.within id hmem)⟩

/-- Phase lists in disjoint regions can be concatenated without collisions. -/
private theorem Indexed.append {left right : List Phase} {p q : PhaseId → Prop}
    (hl : Indexed left p) (hr : Indexed right q) (disjoint : ∀ id, p id → q id → False) :
    Indexed (left ++ right) (fun id => p id ∨ q id) := by
  constructor
  · rw [List.map_append, List.nodup_append']
    exact ⟨hl.nodup, hr.nodup, fun {id} ha hb => disjoint id (hl.within id ha) (hr.within id hb)⟩
  · intro id hmem
    rw [List.map_append, List.mem_append] at hmem
    exact hmem.imp (hl.within id) (hr.within id)

/-- An absent batch uses no identifiers. -/
private theorem indexed_nil (region : PhaseId → Prop) : Indexed [] region := by
  constructor <;> simp

/-- Draw positions form a consecutive range starting at the given offset. -/
private theorem indexed_draws (batch : Batch) (layer : ℕ) (draws : List Draw) (start : ℕ) :
    Indexed (drawPhases batch layer draws start) (fun id =>
      id.batch = batch ∧ id.layer = layer ∧
        ∃ i, id.position = .draw i ∧ start ≤ i ∧ i < start + draws.length) := by
  have ids : (drawPhases batch layer draws start).map Phase.id =
      (List.range' start draws.length).map (fun i => PhaseId.mk batch layer (.draw i)) := by
    rw [drawPhases, List.map_map, ← List.zipIdx_map_snd start draws, List.map_map]
    rfl
  constructor
  · rw [ids]
    exact (List.nodup_range' 1).map (by intro i j heq; simpa using heq)
  · intro id hmem
    rw [ids] at hmem
    obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hmem
    obtain ⟨offset, hlt, rfl⟩ := List.mem_range'.mp hi
    exact ⟨rfl, rfl, _, rfl, by omega, by omega⟩

/-- Round numbers are unique within their batch and layer. -/
private theorem indexed_rounds (batch : Batch) (layer : ℕ) (name : String) (prices : List Price) :
    Indexed (roundPhases batch layer name prices) (fun id =>
      id.batch = batch ∧ id.layer = layer ∧ ∃ i, id.position = .round i) := by
  have ids : (roundPhases batch layer name prices).map Phase.id =
      (List.range' 0 prices.length).map (fun i => PhaseId.mk batch layer (.round i)) := by
    rw [roundPhases, List.map_map, ← List.zipIdx_map_snd 0 prices, List.map_map]
    rfl
  constructor
  · rw [ids]
    exact (List.nodup_range' 1).map (by intro i j heq; simpa using heq)
  · intro id hmem
    rw [ids] at hmem
    obtain ⟨i, _, rfl⟩ := List.mem_map.mp hmem
    exact ⟨rfl, rfl, i, rfl⟩

/-- Draws and rounds have different position constructors, even at the same index. -/
private theorem indexed_batch (batch : Batch) (layer : ℕ) (draws : List Draw) (name : String)
    (prices : List Price) :
    Indexed (drawPhases batch layer draws ++ roundPhases batch layer name prices)
      (fun id => id.batch = batch ∧ id.layer = layer) := by
  apply ((indexed_draws batch layer draws 0).append (indexed_rounds batch layer name prices)
    (by grind)).weaken
  grind

/-- Different exponent layers use their layer number to separate their rounds and child draw. -/
private theorem indexed_layers (count : ℕ) (prices : ℕ → List Price) (name : String)
    (child : Draw) :
    Indexed ((List.range count).flatMap fun layer =>
      roundPhases .bitzExponentLayer layer name (prices layer) ++
        drawPhases .bitzExponentLayer layer [child])
      (fun id => id.batch = .bitzExponentLayer) := by
  have perLayer (layer : ℕ) :
      Indexed (roundPhases .bitzExponentLayer layer name (prices layer) ++
        drawPhases .bitzExponentLayer layer [child])
        (fun id => id.batch = .bitzExponentLayer ∧ id.layer = layer) := by
    refine Indexed.weaken ((indexed_rounds _ _ _ _).append (indexed_draws _ _ _ _) ?_) ?_ <;>
      grind
  constructor
  · rw [List.map_flatMap, List.nodup_flatMap]
    refine ⟨fun layer _ => (perLayer layer).nodup, List.Pairwise.imp ?_ List.nodup_range⟩
    intro i j hne id hi hj
    exact hne (((perLayer i).within id hi).2.symm.trans ((perLayer j).within id hj).2)
  · intro id hmem
    rw [List.map_flatMap] at hmem
    obtain ⟨layer, _, h⟩ := List.mem_flatMap.mp hmem
    exact ((perLayer layer).within id h).1

/-- At most two initial exponent draws precede the combination at draw index two. -/
private theorem indexed_exponent (plan : Spec.BitzPlan) :
    Indexed (exponentPhases plan)
      (fun id => id.batch = .bitzExponent ∨ id.batch = .bitzExponentLayer) := by
  unfold exponentPhases
  cases plan.toExponentSchedule with
  | none => exact indexed_nil _
  | some schedule =>
    simp only [Option.toList_some, List.flatMap_cons, List.flatMap_nil, List.append_nil]
    refine Indexed.weaken (Indexed.append (Indexed.append (indexed_draws _ _ _ _)
      (indexed_layers _ _ _ _) ?_) (indexed_draws _ _ _ _) ?_) ?_
    · grind
    · simp only [List.length_append]
      split_ifs <;> simp only [List.length_nil, List.length_cons] <;> grind
    · grind

/-- The optional BitZ front separates outer and inner arithmetic by layer. -/
private theorem indexed_front (shape : Spec.Shape) :
    Indexed ((shape.bitzPlan.map fun plan =>
      arithmeticPhases (shape.header 0).integerCapacity plan ++ exponentPhases plan).getD [])
      (fun id => id.batch = .bitzArithmetic ∨ id.batch = .bitzExponent ∨
        id.batch = .bitzExponentLayer) := by
  cases shape.bitzPlan with
  | none => exact indexed_nil _
  | some plan =>
    simp only [Option.map_some, Option.getD_some, arithmeticPhases]
    rw [List.append_assoc _ (drawPhases .bitzArithmetic 1 ..)]
    refine Indexed.weaken ((indexed_batch _ _ _ _ _).append (indexed_batch _ _ _ _ _) ?_
      |>.append (indexed_exponent plan) ?_) ?_ <;> grind

/-- The optional coverage draws belong to separate batches. -/
private theorem indexed_coverage (bridge : Option BridgePlan) :
    Indexed (bridge.toList.flatMap coveragePhases)
      (fun id => id.batch = .membership ∨ id.batch = .gather) := by
  cases bridge with
  | none => exact indexed_nil _
  | some plan =>
    simp only [Option.toList_some, List.flatMap_cons, List.flatMap_nil, List.append_nil,
      coveragePhases]
    split
    · rw [List.nil_append]
      exact (indexed_draws _ _ _ _).weaken (by grind)
    · refine Indexed.weaken ((indexed_draws _ _ _ _).append (indexed_draws _ _ _ _) ?_) ?_ <;>
        grind

/-- Each batch occupies its own region, with no separate column-read batch in the ledger. -/
private theorem indexed_ledger (shape : Spec.Shape) (inputs : ScheduleInputs) :
    Indexed (ledger shape inputs) (fun id => id.batch ≠ .columnReads) := by
  have sparse : Indexed (sparseProloguePhases inputs) (fun id => id.batch = .sparsePrologue) := by
    unfold sparseProloguePhases
    split
    · exact indexed_nil _
    · exact (indexed_draws _ _ _ _).weaken (by grind)
  have pointer : Indexed (inputs.bridge.toList.flatMap pointerCertificatePhases)
      (fun id => id.batch = .pointerCertificate) := by
    cases inputs.bridge with
    | none => exact indexed_nil _
    | some bridge =>
      simp only [Option.toList_some, List.flatMap_cons, List.flatMap_nil, List.append_nil]
      exact (indexed_draws _ _ _ _).weaken (by grind)
  have columns : Indexed ((inputs.openColumnRounds.map openColumnsPhases).getD [])
      (fun id => id.batch = .openColumns) := by
    cases inputs.openColumnRounds with
    | none => exact indexed_nil _
    | some rounds => exact (indexed_batch _ _ _ _ _).weaken (by grind)
  unfold ledger spartanOuterPhases routerSlotsPhases routerCyclesPhases memoryReadPhases
    memoryValuePhases memoryBytecodePhases reduceCyclesPhases hostedRoundPhases
  refine Indexed.weaken ((indexed_front shape).append sparse ?_
    |>.append (indexed_batch .spartanOuter 0 _ _ _) ?_
    |>.append (indexed_coverage inputs.bridge) ?_
    |>.append (indexed_batch .routerSlots 0 _ _ _) ?_
    |>.append (indexed_batch .routerCycles 0 _ _ _) ?_
    |>.append pointer ?_
    |>.append (indexed_batch .memoryRead 0 _ _ _) ?_
    |>.append (indexed_batch .memoryValue 0 _ _ _) ?_
    |>.append (indexed_batch .memoryBytecode 0 _ _ _) ?_
    |>.append (indexed_batch .reduceCycles 0 _ _ _) ?_
    |>.append columns ?_) ?_ <;> grind only

/-- The phases of a ledger have distinct identifiers. -/
theorem ledger_ids_nodup : LedgerIdsNodup := by
  intro shape inputs
  exact (indexed_ledger shape inputs).nodup

/-- The actual prime draw has exactly the price of the integer protocol. -/
theorem prime_sample_error_eq : PrimeSampleErrorEq := by
  intro hCount rank choice logBound work source node
  rfl

/-- The ledger bounds the wide-draw error at the realized modulus for every prime-field
site. The planner uses the realized modulus to choose its grinding difficulty.
`crates/binary-jolt-verifier/src/grinding/coverage.rs::PricedRow::realize`,
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::PrimeSource::fq_grind` -/
theorem primeNodeError_le (lower : ℕ+) (q loss : ℕ) (bound : lower.val ≤ q) :
    (loss : ℝ≥0∞) * Integer.wideDrawAtom q ≤ primeNodeError lower loss := by
  exact mul_le_mul_of_nonneg_left
    (add_le_add (ENNReal.inv_le_inv.mpr (Nat.cast_le.mpr bound)) le_rfl) bot_le

open OracleComp in
/-- The uniform prime draw uses the published price for any interval with the selected
endpoints. In particular the script can store a count of one to witness nonemptiness.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::projection_prime_count`,
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::bad_prime_count` -/
theorem ideal_prime_sample_le (hCount : Integer.PublishedPrimeCountBound)
    (rank : Fin 12) (choice : Fin 5) (interval : Integer.SamplingInterval)
    (low : interval.low = Integer.modulusLowAt rank choice)
    (high : interval.high = Integer.modulusHighAt rank)
    (logBound : ℕ) (residual : ℤ) (nonzero : residual ≠ 0) (small : |residual| < 2 ^ logBound) :
    Pr{let prime ← $ᵗ Integer.AllowedPrime interval}[(prime.val : ℤ) ∣ residual] ≤
      (Price.primeSample rank choice logBound).idealError := by
  cases interval
  dsimp only at low high
  subst_vars
  exact Integer.idealPrime_dvd_le (Integer.publishedInterval hCount rank choice)
    logBound residual nonzero small

/-! ### Bridge dimensions and losses -/

variable {shape : Spec.Shape} {bridge : BridgePlan} {oracle : OracleBundle}
  {view : BridgeView oracle} {certificate : PointerCertificateView view}

/-- Dropping an empty group leaves the total number of coordinates unchanged. -/
private theorem group_length (kind : GroupKind) (relation : ℕ) :
    ((group kind relation).map (·.kind.len)).sum = kind.len := by
  unfold group
  split <;> simp_all

/-- The certificate groups account for the source, coverage, point and mirror draws. -/
private theorem pointer_length (hRecords : view.logRecords = bridge.logRecords)
    (hSources : view.sourceCount = bridge.sourceCount)
    (hMirrors : certificate.mirrorCount = mirrorDraws bridge.widths) :
    pointerDrawCount view certificate = (bridge.pointerGroups.map (·.kind.len)).sum := by
  simp only [pointerDrawCount, BridgePlan.pointerGroups, List.map_append, List.sum_append,
    group_length, hRecords, hSources, hMirrors, add_assoc]
  rfl

/-- The hosted record check is the first bytecode member, before the straddle members. -/
private theorem hosted_record_degrees (hBridge : (ScheduleInputs.ofShape shape).bridge = some bridge)
    (hRecords : view.logRecords = bridge.logRecords)
    (hDigits : certificate.digitCount = bridge.widths.length) :
    ((ScheduleInputs.ofShape shape).hosted .memoryBytecode).head? =
      some (List.ofFn (recordShape view certificate).degrees) := by
  change (((ScheduleInputs.ofShape shape).bridge.toList.map BridgePlan.degrees ++
    (occupiedStraddles shape).flatMap fun family =>
      straddleDegrees shape family.1 family.2).head?) = _
  simp [hBridge, BridgePlan.degrees, recordShape, List.ofFn_const, hRecords, hDigits]

/-- The shape always supplies the five common sources, and each digit has a padding weight. -/
private theorem pointer_nonempty (hBridge : (ScheduleInputs.ofShape shape).bridge = some bridge)
    (hDigits : certificate.digitCount = bridge.widths.length) :
    bridge.sourceCount ≠ 0 ∧ mirrorDraws bridge.widths ≠ 0 := by
  constructor
  · simp only [ScheduleInputs.ofShape, Option.map_eq_some_iff] at hBridge
    obtain ⟨integer, _, rfl⟩ := hBridge
    simp only [bridgePlan]
    omega
  · have hPos : 1 ≤ certificate.digitCount := (Finset.mem_Icc.mp view.pointer.digitCount_mem).1
    simp only [mirrorDraws, Reduce.Ports.mirrorDrawCount, Finset.sum_add_distrib,
      Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul, mul_one]
    omega

/-- A nonempty vector of coefficients tests one linear identity. -/
private theorem linear_loss {count : ℕ} (hCount : count ≠ 0) :
    phaseLoss (group (.linear count) 0) = 1 := by
  simp [group, GroupKind.len, hCount, phaseLoss, relationBit, GroupKind.loss]

/-- The point and three linear groups share relation zero. Reads use relation one. -/
private theorem pointer_losses (hSources : bridge.sourceCount ≠ 0)
    (hMirrors : mirrorDraws bridge.widths ≠ 0) :
    phaseLoss bridge.pointerGroups = bridge.logRecords + 3 ∧
    phaseLoss bridge.sharedGroups = bridge.logRecords + 3 := by
  simp only [BridgePlan.sharedGroups, BridgePlan.pointerGroups, group, GroupKind.len,
    hSources, hMirrors, Nat.one_ne_zero, ↓reduceIte]
  by_cases hPoint : bridge.logRecords = 0 <;> by_cases hReads : bridge.readCount = 0 <;>
    simp only [hPoint, hReads, ↓reduceIte, List.cons_append, List.nil_append, List.append_nil]
  · exact ⟨rfl, rfl⟩
  · exact ⟨rfl, rfl⟩
  · rw [and_self]
    change max (1 + (1 + (bridge.logRecords + 1))) 0 = _
    omega
  · change max (1 + (1 + (bridge.logRecords + 1))) 0 = _ ∧
      max (1 + (1 + (bridge.logRecords + 1))) 1 = _
    omega

/-! ### Looking up bridge charges -/

/-- A phase's identifier retrieves its price because identifiers are unique. -/
private theorem phasePrice_of_mem {inputs : ScheduleInputs} {phase : Phase}
    (hmem : phase ∈ ledger shape inputs) :
    phasePrice shape inputs phase.id = some phase.price := by
  unfold phasePrice
  cases hFind : (ledger shape inputs).find? (·.id = phase.id) with
  | none => exact False.elim ((List.find?_eq_none.mp hFind phase hmem) (by simp))
  | some found =>
    have heq : found.id = phase.id := by simpa using List.find?_some hFind
    have hUnique := List.inj_on_of_nodup_map (ledger_ids_nodup shape inputs)
      (List.mem_of_find?_eq_some hFind) hmem heq
    rw [hUnique]
    rfl

/-- A phase of either bridge list occurs in the full ledger at the same price. -/
private theorem bridgeCharge_of_mem (hBridge : (ScheduleInputs.ofShape shape).bridge = some bridge)
    {phase : Phase} (hmem : phase ∈ coveragePhases bridge ++ pointerCertificatePhases bridge) :
    bridgeCharge shape (some phase.id) = phase.error := by
  have inLedger : phase ∈ ledger shape (ScheduleInputs.ofShape shape) := by
    simp only [ledger, List.mem_append, hBridge, Option.toList_some, List.flatMap_cons,
      List.flatMap_nil, List.append_nil] at *
    tauto
  simp [bridgeCharge, phasePrice_of_mem inLedger, Phase.error]

/-- Column reads have no separate identifier in the shared schedule. -/
private theorem no_column_price (shape : Spec.Shape) (inputs : ScheduleInputs) :
    phasePrice shape inputs (bridgeId .columnReads) = none := by
  have absent : (ledger shape inputs).find? (·.id = bridgeId .columnReads) = none := by
    apply List.find?_eq_none.mpr
    intro phase hmem hMatch
    have heq : phase.id = bridgeId .columnReads := of_decide_eq_true hMatch
    exact (indexed_ledger shape inputs).within _ (List.mem_map.mpr ⟨phase, hmem, heq⟩) rfl
  rw [phasePrice, absent]
  rfl

/-- A unit loss costs one inverse field size. -/
private theorem nodeError_one : nodeError 1 = (Fintype.card F128 : ℝ≥0∞)⁻¹ := by
  change ((1 : ℕ) : ℝ≥0∞) / (Fintype.card F128 : ℝ≥0∞) = _
  rw [Nat.cast_one, one_div]

/-- Membership costs the dimension of the point and the gather always costs one. -/
private theorem coverage_charges (hBridge : (ScheduleInputs.ofShape shape).bridge = some bridge)
    (node : ChallengeNode oracleRoles (coverageProtocolSpec bridge.logRecords bridge.endpointCount)) :
    coverageRbrError bridge.logRecords bridge.endpointCount node =
      bridgeCharge shape (coveragePhaseId bridge.logRecords bridge.endpointCount node) := by
  rcases node with ⟨_ | ⟨_, _ | ⟨_, empty⟩⟩, _⟩
  · change nodeError bridge.logRecords =
      bridgeCharge shape (if bridge.logRecords = 0 then none else some (bridgeId .membership))
    split
    · rename_i hZero
      simp [hZero, nodeError, bridgeCharge]
    · rename_i hPos
      symm
      apply bridgeCharge_of_mem hBridge
        (phase := ⟨bridgeId .membership, "bridge.membership", .binary bridge.logRecords⟩)
      simp [coveragePhases, hPos, drawPhases, bridgeId, binaryDraw]
  · change (Fintype.card F128 : ℝ≥0∞)⁻¹ = bridgeCharge shape (some (bridgeId .gather))
    rw [← nodeError_one]
    symm
    apply bridgeCharge_of_mem hBridge (phase := ⟨bridgeId .gather, "bridge.gather", .binary 1⟩)
    simp [coveragePhases, drawPhases, bridgeId, groupDraw, binaryDraw, linear_loss]
  · cases empty

/-- Both coverage challenges occur once per path, including the empty membership point. -/
private theorem coverage_path (bridge : BridgePlan)
    (path : Path (coverageProtocolSpec bridge.logRecords bridge.endpointCount)) :
    (∑ node ∈ challengeNodesOn oracleRoles
        (coverageProtocolSpec bridge.logRecords bridge.endpointCount) path,
      coverageRbrError bridge.logRecords bridge.endpointCount node) =
      pathError (coveragePhases bridge) := by
  obtain ⟨_, _, ⟨⟩⟩ := path
  erw [sum_challengeNodesOn_receiver (h := rfl), sum_challengeNodesOn_receiver (h := rfl),
    challengeNodesOn_pure, Finset.sum_empty, add_zero]
  change nodeError bridge.logRecords + (Fintype.card F128 : ℝ≥0∞)⁻¹ = _
  rw [← nodeError_one, coveragePhases, pathError_append]
  have hGather : phaseLoss (group (.linear (bridge.endpointCount + 2)) 0) = 1 :=
    linear_loss (by omega)
  have empty : pathError [] = 0 := rfl
  by_cases hZero : bridge.logRecords = 0 <;>
    simp [hZero, draw_error, binaryDraw, groupDraw, hGather, Price.error, Price.idealError,
      empty, nodeError]

/-- The shared pointer challenge has one ledger entry, regardless of the number of reads. -/
private theorem shared_charge (hBridge : (ScheduleInputs.ofShape shape).bridge = some bridge)
    (hLoss : phaseLoss bridge.sharedGroups = bridge.logRecords + 3) :
    bridgeCharge shape (some (bridgeId .pointerCertificate)) = nodeError (bridge.logRecords + 3) := by
  apply bridgeCharge_of_mem hBridge
    (phase := ⟨bridgeId .pointerCertificate, "bridge.pointer certificate",
      .binary (bridge.logRecords + 3)⟩)
  simp [pointerCertificatePhases, drawPhases, groupDraw, binaryDraw, bridgeId, hLoss]

/-- The shared challenge follows one prover message, which incurs no charge. -/
private theorem shared_path (hRecords : view.logRecords = bridge.logRecords)
    (hLoss : phaseLoss bridge.sharedGroups = bridge.logRecords + 3)
    (path : Path (sharedRecordProtocolSpec view certificate bridge.readCount)) :
    (∑ node ∈ challengeNodesOn oracleRoles
        (sharedRecordProtocolSpec view certificate bridge.readCount) path,
      sharedRecordRbrError view certificate bridge.readCount node) =
      pathError (pointerCertificatePhases bridge) := by
  obtain ⟨_, _, ⟨⟩⟩ := path
  rw [sum_challengeNodesOn_sender (h := rfl), sum_challengeNodesOn_receiver (h := rfl),
    challengeNodesOn_pure, Finset.sum_empty, add_zero]
  change nodeError (view.logRecords + 3) = _
  rw [hRecords, pointerCertificatePhases, draw_error]
  simp [groupDraw, binaryDraw, hLoss, Price.error, Price.idealError]

/-- The certificate phase covers the single challenge of record preparation. -/
private theorem split_charges (hRecords : view.logRecords = bridge.logRecords)
    (hLoss : phaseLoss bridge.pointerGroups = bridge.logRecords + 3)
    (node : ChallengeNode oracleRoles
      (recordPreparationProtocolSpec view certificate bridge.readCount)) :
    recordPreparationRbrError view certificate bridge.readCount node =
      splitRecordCharge bridge (splitRecordPhaseId view certificate bridge.readCount node) := by
  change nodeError (view.logRecords + 3) =
    splitRecordCharge bridge (some (bridgeId .pointerCertificate))
  rw [hRecords, ← hLoss]
  rfl

/-- The preparation error is exactly the first charge in the split bound. -/
private theorem split_path (hRecords : view.logRecords = bridge.logRecords)
    (hLoss : phaseLoss bridge.pointerGroups = bridge.logRecords + 3)
    (path : Path (recordPreparationProtocolSpec view certificate bridge.readCount)) :
    (∑ node ∈ challengeNodesOn oracleRoles
        (recordPreparationProtocolSpec view certificate bridge.readCount) path,
      recordPreparationRbrError view certificate bridge.readCount node) =
      pathError (drawPhases .pointerCertificate 0
        [groupDraw "bridge.pointer certificate" bridge.pointerGroups]) := by
  obtain ⟨_, _, ⟨⟩⟩ := path
  rw [sum_challengeNodesOn_sender (h := rfl), sum_challengeNodesOn_receiver (h := rfl),
    challengeNodesOn_pure, Finset.sum_empty, add_zero]
  change nodeError (view.logRecords + 3) = _
  rw [hRecords, draw_error]
  simp [groupDraw, binaryDraw, hLoss, Price.error, Price.idealError]

/-- The bridge entries cover the registration and record-preparation errors on every path. -/
theorem bridge_path_error_le : BridgePathErrorLe := by
  intro shape bridge hBridge oracle view certificate hRecords hSources hDigits hMirrors
  have hLength := pointer_length hRecords hSources hMirrors
  obtain ⟨hSourceGroup, hMirrorGroup⟩ := pointer_nonempty hBridge hDigits
  have hLoss := (pointer_losses hSourceGroup hMirrorGroup).2
  refine ⟨?_, no_column_price _ _, hosted_record_degrees hBridge hRecords hDigits, ?_, ?_, ?_⟩
  · rw [BridgePlan.sharedGroups, List.map_append, List.sum_append, group_length, hLength]
    rfl
  · rw [hRecords]
    exact coverage_charges hBridge
  · intro node
    change nodeError (view.logRecords + 3) = bridgeCharge shape (some (bridgeId .pointerCertificate))
    rw [hRecords, shared_charge hBridge hLoss]
  · rw [hRecords]
    intro registration preparation
    rw [pathError_append, coverage_path, shared_path hRecords hLoss]

/-- The two separate prices bound the shared challenge's error. -/
theorem split_bridge_path_error_le : SplitBridgePathErrorLe := by
  intro shape bridge hBridge oracle view certificate hRecords hSources hDigits hMirrors
  obtain ⟨hSourceGroup, hMirrorGroup⟩ := pointer_nonempty hBridge hDigits
  have hLoss := (pointer_losses hSourceGroup hMirrorGroup).1
  refine ⟨pointer_length hRecords hSources hMirrors, hosted_record_degrees hBridge hRecords hDigits,
    ?_, split_charges hRecords hLoss, ?_⟩
  · rw [hRecords]
    exact coverage_charges hBridge
  · rw [hRecords]
    intro registration preparation
    rw [pathError_append, coverage_path, split_path hRecords hLoss, splitRecordPhases,
      pathError_append]
    exact add_le_add le_rfl (le_add_of_nonneg_right bot_le)

end BinaryJoltQed.Piop.Ledger
