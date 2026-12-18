import BinaryJoltQed.Piop.Composition.Proofs.Position.Trace

/-!
# Phase identifiers of the BitZ front

Every sampled interval has two distinct primes. The modular argument therefore
starts one draw later for a sampled prime. The exponent schedule fixes the point
dimensions, layer lengths and auxiliary capacity before the prover sends any claims.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction PFunctor FreeM Integer Integer.Records Ledger
open Mathlib.Tactic.Primality
open private prime_of_proth_witness from BinaryJoltQed.Piop.Integer.Proofs.Proth
open private acceptedPlan from BinaryJoltQed.Piop.Integer.Records.Proofs.Selected.Packing

/-- Offsets from seven eighths of each interval ceiling give a second Proth prime. -/
private def secondMultiplier (rank : Fin 12) : ℕ :=
  7 * 2 ^ (60 - rank.val) + ![60, 29, 18, 23, 0, 125, 228, 158, 39, 29, 78, 131] rank

/-- A prime distinct from the fixed modulus and common to all five intervals. -/
private def secondPrime (rank : Fin 12) : ℕ := secondMultiplier rank * 2 ^ 64 + 1

/-- The base 3 certifies the second modulus in each row of the table. -/
private theorem secondPrime_prime (rank : Fin 12) : (secondPrime rank).Prime := by
  have bounds : ∀ r, 1 < secondPrime r ∧ secondPrime r % 2 = 1 ∧
      secondPrime r < (2 ^ (63 + 1)) ^ 2 := by decide
  have witness : ∀ r, powMod 3 (secondMultiplier r * 2 ^ 63) (secondPrime r) =
      secondPrime r - 1 := by decide +kernel
  obtain ⟨large, odd, size⟩ := bounds rank
  exact prime_of_proth_witness large odd size (witness rank)

/-- Two explicit primes make the ideal draw nontrivial without a density hypothesis. -/
private theorem ideal_nontrivial (rank : Fin 12) (choice : Fin 5) :
    Nontrivial (AllowedPrime (idealInterval rank choice)) := by
  have bounds : ∀ r c, (modulusLowAt r c ≤ fixedPrimeAt r ∧ fixedPrimeAt r < modulusHighAt r) ∧
      (modulusLowAt r c ≤ secondPrime r ∧ secondPrime r < modulusHighAt r) ∧
      fixedPrimeAt r ≠ secondPrime r := by decide
  obtain ⟨fixed, second, different⟩ := bounds rank choice
  exact ⟨⟨⟨_, prothPrimes_prime rank, fixed⟩, ⟨_, secondPrime_prime rank, second⟩,
    fun same => different (congrArg Subtype.val same)⟩⟩

namespace LivePlan

variable {shape : Spec.Shape} {inst : Spec.Instance shape} (live : LivePlan inst)

/-- The selected sparse layout and level chain are exactly those of the header.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::bind_bigint_counts` -/
private theorem layout_plan :
    live.sparse.UsesPlan live.plan inst.header.integerCapacity inst.header.integerCount := by
  have valid := inst.admitted.bitzPlanValid
  rw [(Spec.acceptedFields inst).1, acceptedPlan inst, live.selected] at valid
  obtain ⟨sparse, recovered, _, _, _, uses⟩ :=
    selected_sparse valid inst.header.integerCount (Spec.headerLive _ (Spec.headerEntries inst))
  obtain rfl := Option.some.inj (live.recovered.symm.trans recovered)
  exact uses

/-- The ledger and sparse script scan the same blocks in the same order.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::bind_bigint_counts` -/
theorem layout_eq :
    live.sparse.layout = live.plan.boundLayout inst.header.integerCapacity inst.header.integerCount :=
  live.layout_plan.1

/-- The second level fixes the payload size, with another bit for any later tables. -/
theorem auxiliary_variables :
    auxiliaryVariables live.plan = live.sparse.shape.auxiliary.map AuxiliaryGeometry.variableCount := by
  unfold auxiliaryVariables
  rw [live.layout_plan.2.2.2.2]
  simp only [SparsePlan.shape, SparsePlan.variableCount, SparsePlan.capacity,
    ExponentSchedule.levelCount]
  cases live.sparse.schedule.nonterminalCount with
  | zero => rfl
  | succ n =>
    cases n <;> simp only [List.range_succ_eq_map, List.map_cons, List.map_nil,
      List.range_zero, List.isEmpty_cons, List.isEmpty_nil, Bool.false_eq_true, Nat.succ_ne_zero,
      show Nat.succ 0 = 1 from rfl,
      Nat.succ.injEq, ↓reduceIte, Option.map_some, Option.getD_some, Option.some.injEq] <;>
      omega

end LivePlan

/-- A zero ledger loss excludes every decoder, comparison and sign check. -/
private theorem sparseLoss_zero (blocks : List Block) (auxiliary : Option ℕ) :
    sparseLoss blocks auxiliary = 0 ↔ auxiliary = none ∧
      ∀ b ∈ blocks, SparseShape.hasDecoder b.opcode = false ∧
        SparseShape.comparisonDraws b = 0 ∧ SparseShape.signExtensionDraws b = 0 := by
  have fold (xs : List ℕ) (start : ℕ) :
      xs.foldr max start = 0 ↔ start = 0 ∧ ∀ x ∈ xs, x = 0 := by
    induction xs with
    | nil => simp
    | cons x xs ih =>
      rw [List.foldr_cons, show max x (xs.foldr max start) = 0 ↔
        x = 0 ∧ xs.foldr max start = 0 by omega, ih]
      simp only [List.forall_mem_cons]
      tauto
  have test (b : Block) :
      max (SparseShape.comparisonDraws b - 1) (SparseShape.signExtensionDraws b) = 0 ↔
        SparseShape.comparisonDraws b = 0 ∧ SparseShape.signExtensionDraws b = 0 := by
    unfold SparseShape.comparisonDraws
    split <;> omega
  have linear : (auxiliary.isSome ||
      blocks.any fun b => SparseShape.hasDecoder b.opcode).toNat = 0 ↔
      auxiliary = none ∧ ∀ b ∈ blocks, SparseShape.hasDecoder b.opcode = false := by
    have noDecoder : (blocks.any fun b => SparseShape.hasDecoder b.opcode) = false ↔
        ∀ b ∈ blocks, SparseShape.hasDecoder b.opcode = false := by
      induction blocks with
      | nil => simp
      | cons b bs ih => simp [ih]
    rw [← noDecoder]
    cases auxiliary <;> cases blocks.any (fun b => SparseShape.hasDecoder b.opcode) <;> simp
  simp only [sparseLoss, fold, linear, List.forall_mem_map, test, forall_and, and_assoc]

/-- The two decoder inputs of each remainder block make its draw count positive.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparseGeometry::new` -/
private theorem sparseDraws_zero (plan : SparsePlan) (valid : plan.Admitted) :
    plan.shape.drawCount = 0 ↔ sparseLoss plan.layout.classBlocks
      (plan.shape.auxiliary.map AuxiliaryGeometry.variableCount) = 0 := by
  have block (b : Block) (hb : b ∈ plan.layout.classBlocks) :
      plan.shape.blockDraws b = 0 ↔ SparseShape.hasDecoder b.opcode = false ∧
        SparseShape.comparisonDraws b = 0 ∧ SparseShape.signExtensionDraws b = 0 := by
    have parts := congrArg List.length (LeafProof.parts valid hb)
    rw [List.length_map] at parts
    cases decoder : SparseShape.hasDecoder b.opcode <;>
      simp [SparseShape.blockDraws, SparseShape.decoderDraws, decoder, parts]
  have draws (bs : List Block) :
      (bs.map plan.shape.blockDraws).sum = 0 ↔ ∀ b ∈ bs, plan.shape.blockDraws b = 0 := by
    induction bs with
    | nil => simp
    | cons b bs ih => simp [ih]
  have auxiliary : plan.shape.auxiliaryClaims = 0 ↔
      plan.shape.auxiliary.map AuxiliaryGeometry.variableCount = none := by
    unfold SparseShape.auxiliaryClaims SparsePlan.shape SparsePlan.capacity
    split <;> rename_i branch <;> simp [branch]
  rw [SparseShape.drawCount, Nat.add_eq_zero_iff, auxiliary, SparseShape.sparseDraws, draws,
    sparseLoss_zero, and_comm]
  exact and_congr_right fun _ => forall_congr' fun b => forall_congr' (block b)

/-- The last iteration precedes the continuation, keeping every earlier index fixed. -/
private theorem spells_loop (p : ℕ → OracleProtocolSpec) (labels : (i : ℕ) → PhaseMap (p i))
    (ids : ℕ → List PhaseId) (step : ∀ i, Spells (labels i) (ids i)) (n : ℕ)
    {tail : OracleProtocolSpec} {later : PhaseMap tail} {rest : List PhaseId}
    (finish : Spells later rest) :
    Spells (spec := Choreo.repeatProtocolSpec p n tail)
      (Choreo.repeatNodes (M := fun _ => Option PhaseId) (roles := oracleRoles)
        (p := p) n tail (fun i => labels i) later) ((List.range n).flatMap ids ++ rest) := by
  induction n generalizing tail rest with
  | zero => exact finish
  | succ n ih =>
    rw [List.range_succ, List.flatMap_append, List.flatMap_singleton, List.append_assoc]
    exact ih ((step n).append finish)

/-- The prices in a round list do not affect the consecutive indices. -/
private theorem round_ids (batch : Batch) (layer : ℕ) (name : String) (prices : List Price) :
    (roundPhases batch layer name prices).map Phase.id =
      (List.range prices.length).map (fun i => ⟨batch, layer, .round i⟩) := by
  rw [roundPhases, List.map_map, List.range_eq_range', ← List.zipIdx_map_snd 0 prices,
    List.map_map]
  rfl

/-- Distinct low words give distinct wide draws. -/
local instance wide_nontrivial : Nontrivial WideDraw :=
  ⟨⟨⟨0, Nat.two_pow_pos _⟩, ⟨1, Nat.one_lt_two_pow (by decide)⟩,
    fun eq => Nat.zero_ne_one (congrArg Fin.val eq)⟩⟩

/-- Each wide-field round sends two words and draws a single challenge. -/
private theorem modular_loop (layer n : ℕ)
    {tail : OracleProtocolSpec} {later : PhaseMap tail} {rest : List PhaseId}
    (finish : Spells later rest) :
    Spells (spec := Choreo.repeatProtocolSpec (fun _ => outerRoundProtocolSpec) n tail)
      (Choreo.repeatNodes (M := fun _ => Option PhaseId) (roles := oracleRoles)
        (p := fun _ => outerRoundProtocolSpec) n tail
        (fun round _ => some ⟨.bitzArithmetic, layer, .round round.val⟩) later)
      (((List.range n).map fun i => ⟨.bitzArithmetic, layer, .round i⟩) ++ rest) := by
  let id := fun i => PhaseId.mk .bitzArithmetic layer (.round i)
  have round : Count outerRoundProtocolSpec 1 :=
    .message fun _ => .message fun _ => .challenge .done
  have singleton (xs : List ℕ) : (xs.flatMap fun i => [id i]) = xs.map id := by
    induction xs with
    | nil => rfl
    | cons i xs ih => rw [List.flatMap_cons, ih, List.singleton_append, List.map_cons]
  rw [← singleton (List.range n)]
  exact spells_loop (fun _ => outerRoundProtocolSpec) (fun i _ => some (id i))
    (fun i => [id i]) (fun i => round.single (id i)) n finish

/-- The joint draw has a slot exactly when the vector is nonempty. -/
private theorem joint_ids (n : ℕ) (id : PhaseId) :
    Spells (spec := jointDrawProtocolSpecOf n) (fun _ => some id)
      (if n = 0 then [] else [id]) := by
  cases n with
  | zero => exact .done _
  | succ n => exact .challenge rfl (.done _)

/-- The two modular Sum-checks restart at round zero and surround the claim weights. -/
private theorem modular_ids (system : IntegerSystem) (sampled : Bool) :
    Spells (PhaseMap.modular system sampled)
      ((if system.jointDrawCount = 0 then [] else
          [⟨.bitzArithmetic, 0, .draw sampled.toNat⟩]) ++
        (((List.range system.logRecords).map fun i => ⟨.bitzArithmetic, 0, .round i⟩) ++
          ([⟨.bitzArithmetic, 1, .draw 0⟩] ++
            ((List.range system.logBits).map fun i => ⟨.bitzArithmetic, 1, .round i⟩)))) := by
  have : Nonempty (Fin (3 * system.equationCount)) :=
    ⟨⟨0, Nat.mul_pos (by decide) system.equationCount_pos⟩⟩
  have value : Spells (spec := bitValueProtocolSpec) (fun _ => none) [] :=
    .message fun _ => .done _
  have claims : Spells (spec := claimValuesProtocolSpec system) (fun _ => none) [] :=
    .message fun _ => .done _
  have weights : Spells (spec := claimWeightsProtocolSpec system)
      (fun _ => some ⟨.bitzArithmetic, 1, .draw 0⟩) [⟨.bitzArithmetic, 1, .draw 0⟩] :=
    .challenge rfl (.done _)
  have inner := modular_loop 1 system.logBits value
  rw [List.append_nil] at inner
  exact (joint_ids system.jointDrawCount ⟨.bitzArithmetic, 0, .draw sampled.toNat⟩).append
    (modular_loop 0 system.logRecords (claims.append (weights.append inner)))

/-- Column and slot points have one phase each when they have coordinates. -/
private theorem point_ids (n index : ℕ) :
    Spells (spec := pointProtocolSpec n) (fun _ => some ⟨.bitzExponent, 0, .draw index⟩)
      (if n = 0 then [] else [⟨.bitzExponent, 0, .draw index⟩]) := by
  cases n with
  | zero => exact .done _
  | succ n => exact .challenge rfl (.done _)

/-- The root message is absent when no nonterminal levels remain. -/
private theorem root_ids (n : ℕ) :
    Spells (spec := fieldValuesProtocolSpec n) (fun _ => none) [] := by
  cases n with
  | zero => exact .done _
  | succ n => exact .message fun _ => .done _

variable {bits : ℕ} (levels : ExponentSchedule bits)

/-- The last equation combination stays at draw two even when both points vanish. -/
private theorem combination_ids (sources : LogicalSources bits) :
    Spells (spec := logicalLeafProtocolSpec levels sources)
      (fun _ => some ⟨.bitzExponent, 0, .draw 2⟩) [⟨.bitzExponent, 0, .draw 2⟩] := by
  have : Nonempty (Fin levels.equationCount) :=
    ⟨⟨0, by unfold ExponentSchedule.equationCount; omega⟩⟩
  have split : Spells (spec := logicalSplitProtocolSpec levels sources)
      (fun _ => some ⟨.bitzExponent, 0, .draw 2⟩) [] := by
    unfold logicalSplitProtocolSpec
    cases logicalSplitArity levels sources with
    | zero => exact .done _
    | succ n => exact .message fun _ => .done _
  exact .message fun _ => .challenge rfl split

/-- A layer draws the selector after the Sum-check on the parent variables. -/
private theorem layer_ids (i : ℕ) :
    Spells (PhaseMap.layer levels i)
      (((List.range (levels.parentVars i)).map fun j => ⟨.bitzExponentLayer, i, .round j⟩) ++
        [⟨.bitzExponentLayer, i, .draw 0⟩]) := by
  have draws : Spells (spec := FreeM.append layerChildrenProtocolSpec fun _ => selectorProtocolSpec)
      (fun _ => some ⟨.bitzExponentLayer, i, .draw 0⟩) [⟨.bitzExponentLayer, i, .draw 0⟩] :=
    .message fun _ => .challenge rfl (.done _)
  exact ((Count.sumcheck layerCodec (levels.parentVars i)).spells
    (fun j => some ⟨.bitzExponentLayer, i, .round j⟩)
    (fun j => ⟨.bitzExponentLayer, i, .round j⟩) (fun _ _ => rfl)).append draws

/-- The identifiers depend on the schedule alone, including the optional point draws. -/
private noncomputable def exponent_ids : List PhaseId :=
  (if levels.maxColumnLog = 0 then [] else [⟨.bitzExponent, 0, .draw 0⟩]) ++
    ((if levels.slotLog = 0 then [] else
      [⟨.bitzExponent, 0, .draw (if levels.maxColumnLog = 0 then 0 else 1)⟩]) ++
    ((List.range levels.layerCount).flatMap (fun i =>
      ((List.range (levels.parentVars i)).map fun j => ⟨.bitzExponentLayer, i, .round j⟩) ++
        [⟨.bitzExponentLayer, i, .draw 0⟩]) ++ [⟨.bitzExponent, 0, .draw 2⟩]))

/-- The exponent script visits each layer in increasing order after its two points. -/
private theorem exponent_spells (sources : LogicalSources bits) :
    Spells (PhaseMap.exponent levels sources) (exponent_ids levels) := by
  have terminal : Spells (spec := terminalPartialsProtocolSpec levels) (fun _ => none) [] :=
    .message fun _ => .done _
  have layers := spells_loop (layerProtocolSpec levels) (PhaseMap.layer levels) _
    (layer_ids levels) levels.layerCount (combination_ids levels sources)
  exact terminal.append ((point_ids levels.maxColumnLog 0).append
    ((root_ids levels.nonterminalCount).append
      ((point_ids levels.slotLog (if levels.maxColumnLog = 0 then 0 else 1)).append layers)))

/-- The optional points occupy consecutive draw numbers, starting at zero. -/
private theorem exponent_points (c s : ℕ) :
    (drawPhases .bitzExponent 0
      ((if c = 0 then [] else [binaryDraw "bitz.exponent column" c]) ++
        (if s = 0 then [] else [binaryDraw "bitz.exponent slot" s]))).map Phase.id =
    (if c = 0 then [] else [⟨.bitzExponent, 0, .draw 0⟩]) ++
      (if s = 0 then [] else [⟨.bitzExponent, 0, .draw (if c = 0 then 0 else 1)⟩]) := by
  split_ifs <;> rfl

/-- Recovering the header schedule preserves all identifiers despite the bit-count cast.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::PhaseTable::append_exponent_rows` -/
private theorem exponent_ledger (plan : Spec.BitzPlan) (counts live : Fin Verifier.mClassCount → ℕ)
    (sparse : SparsePlan) (recovered : arithmeticPlan counts live plan = some sparse) :
    (exponentPhases plan).map Phase.id = exponent_ids sparse.schedule := by
  have covered := arithmeticPlan_covered recovered
  rw [arithmeticPlan, ite_eq_left covered] at recovered
  obtain ⟨schedule, selected, rfl⟩ := Option.map_eq_some_iff.mp recovered
  simp only [exponentPhases, selected, Option.toList_some, List.flatMap_cons, List.flatMap_nil,
    List.append_nil, List.map_append, List.map_flatMap, round_ids, List.length_replicate,
    exponent_points, List.append_assoc]
  rcases plan with ⟨kind, slots, bits, chain, rank, prime, reservation, rate⟩
  cases kind <;> rfl

namespace LivePlan

variable {shape : Spec.Shape} {inst : Spec.Instance shape} (live : LivePlan inst)

/-- At least one equation slot is allocated, so both joint vector formulas agree. -/
private theorem joint_count :
    live.sparse.layout.logSlots + live.sparse.layout.equationCount - 1 =
      live.front.stage.plan.system.jointDrawCount := by
  change _ = live.sparse.layout.logSlots + (live.sparse.layout.equationCount - 1)
  have pos := live.sparse.layout.equationCount_pos
  omega

/-- The arithmetic identifiers before the exponent argument for a fixed modulus.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::equation_slots` -/
private theorem fixed_ids (prime : live.plan.prime = .fixed) :
    Spells (PhaseMap.fixed live.front.stage.plan.system live.plan.rank)
      ((arithmeticPhases inst.header.integerCapacity live.plan).map Phase.id) := by
  have initial : Spells (spec := primeProtocolSpec (fixedSource live.plan.rank))
      (fun _ => none) [] := .done _
  have modular := initial.append (modular_ids live.front.stage.plan.system false)
  have equations := (congrArg MLayout.equationCount live.layout_eq).trans
    (live.plan.bound_equationCount _ _)
  simp only [arithmeticPhases, prime, ← equations, List.map_append, round_ids,
    List.length_replicate, List.append_assoc, live.layout_plan.2.2.1, live.layout_plan.2.2.2.1,
    live.joint_count, List.nil_append]
  by_cases empty : live.front.stage.plan.system.jointDrawCount = 0 <;>
    simp only [empty, ↓reduceIte] at modular ⊢ <;> exact modular

/-- The ideal prime draw precedes the joint modular draw and all record rounds.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::equation_slots` -/
private theorem sampled_ids {choice : Fin 5} (prime : live.plan.prime = .sampled choice) :
    Spells (PhaseMap.sampled live.front.stage.plan.system (idealInterval live.plan.rank choice))
      ((arithmeticPhases inst.header.integerCapacity live.plan).map Phase.id) := by
  have := ideal_nontrivial live.plan.rank choice
  have initial : Spells (spec := idealPrimeProtocolSpec (idealInterval live.plan.rank choice))
      (fun _ => some ⟨.bitzArithmetic, 0, .draw 0⟩) [⟨.bitzArithmetic, 0, .draw 0⟩] :=
    .challenge rfl (.done _)
  have modular := initial.append (modular_ids live.front.stage.plan.system true)
  have equations := (congrArg MLayout.equationCount live.layout_eq).trans
    (live.plan.bound_equationCount _ _)
  simp only [arithmeticPhases, prime, ← equations, List.map_append, round_ids,
    List.length_replicate, List.append_assoc, live.layout_plan.2.2.1, live.layout_plan.2.2.2.1,
    live.joint_count]
  by_cases empty : live.front.stage.plan.system.jointDrawCount = 0 <;>
    simp only [empty, ↓reduceIte] at modular ⊢ <;> exact modular

/-- The selected level chain fixes the exponent phase labels for every split.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::PhaseTable::append_exponent_rows` -/
private theorem exponent :
    Spells (PhaseMap.exponent live.front.stage.levels live.front.stage.sources)
      ((exponentPhases live.plan).map Phase.id) := by
  rw [exponent_ledger _ _ _ _ live.recovered]
  exact exponent_spells _ _

/-- A single level with a fixed modulus starts directly at the modular argument. -/
theorem spells_single_fixed (prime : live.plan.prime = .fixed) :
    Spells (PhaseMap.single live.front.stage (PhaseMap.fixed live.front.stage.plan.system
      live.plan.rank))
      ((arithmeticPhases inst.header.integerCapacity live.plan ++ exponentPhases live.plan).map
        Phase.id) := by
  rw [List.map_append]
  exact (live.fixed_ids prime).append live.exponent

/-- A single level with a sampled modulus starts with the ideal prime draw. -/
theorem spells_single_sampled {choice : Fin 5} (prime : live.plan.prime = .sampled choice) :
    Spells (PhaseMap.single live.front.stage (PhaseMap.sampled live.front.stage.plan.system
      (idealInterval live.plan.rank choice)))
      ((arithmeticPhases inst.header.integerCapacity live.plan ++ exponentPhases live.plan).map
        Phase.id) := by
  rw [List.map_append]
  exact (live.sampled_ids prime).append live.exponent

/-- The auxiliary commitment leaves the exponent labels unchanged. -/
private theorem payload :
    Spells (spec := configuredPayloadProtocolSpec live.front.stage.levels live.front.stage.sources)
      (PhaseMap.append
        (auxiliaryProtocolSpec live.front.stage.levels.Payload live.front.stage.levels.payloadInterface)
        (logicalArgumentProtocolSpec live.front.stage.levels live.front.stage.sources)
        (fun _ => none) (PhaseMap.exponent live.front.stage.levels live.front.stage.sources))
      ((exponentPhases live.plan).map Phase.id) := by
  have initial : Spells (spec := auxiliaryProtocolSpec live.front.stage.levels.Payload
      live.front.stage.levels.payloadInterface) (fun _ => none) [] := .oracle (.done _)
  exact initial.append live.exponent

/-- A multilevel plan with a fixed modulus places the payload after the modular rounds. -/
theorem spells_multiple_fixed (prime : live.plan.prime = .fixed) :
    Spells (PhaseMap.multiple live.front.stage (PhaseMap.fixed live.front.stage.plan.system
      live.plan.rank))
      ((arithmeticPhases inst.header.integerCapacity live.plan ++ exponentPhases live.plan).map
        Phase.id) := by
  rw [List.map_append]
  exact (live.fixed_ids prime).append live.payload

/-- A multilevel plan with a sampled modulus preserves the draw at index zero. -/
theorem spells_multiple_sampled {choice : Fin 5} (prime : live.plan.prime = .sampled choice) :
    Spells (PhaseMap.multiple live.front.stage (PhaseMap.sampled live.front.stage.plan.system
      (idealInterval live.plan.rank choice)))
      ((arithmeticPhases inst.header.integerCapacity live.plan ++ exponentPhases live.plan).map
        Phase.id) := by
  rw [List.map_append]
  exact (live.sampled_ids prime).append live.payload

/-- Exactly a nonempty sparse draw contributes a prologue phase.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparseGeometry::prologue_draws` -/
theorem spells_sparse (split : live.front.stage.Split) :
    Spells (spec := sparseDrawProtocolSpec (live.front.stage.sparseShape split).drawCount)
      (fun _ => some (bridgeId .sparsePrologue))
      ((sparseProloguePhases (ScheduleInputs.ofShape shape)).map Phase.id) := by
  have absent : (ScheduleInputs.ofShape shape).sparsePrologueLoss = 0 ↔
      live.sparse.shape.drawCount = 0 := by
    have layout : live.sparse.layout =
        live.plan.boundLayout (shape.header 0).integerCapacity (shape.header 0).integerCount :=
      live.layout_eq
    simp only [ScheduleInputs.ofShape, live.selected, Option.map_some, Option.getD_some,
      Option.bind_some, live.auxiliary_variables, ← layout]
    exact (sparseDraws_zero live.sparse (admitted_sparse inst _ live.admitted_plan)).symm
  rw [live.split_shape]
  unfold sparseProloguePhases
  simp only [absent]
  cases live.sparse.shape.drawCount with
  | zero => exact .done _
  | succ n => exact .challenge rfl (.done _)

end LivePlan

end BinaryJoltQed.Piop.Composition
