import BinaryJoltQed.Piop.Router.Slots.Proofs.Interpolation
import BinaryJoltQed.Piop.Router.Slots.Proofs.Route.Witness
import BinaryJoltQed.Piop.Router.Slots.Proofs.Carry
import BinaryJoltQed.Piop.Hosted.Proofs.Statements
import ArkLib.Interactive.Choreo.Completeness

/-!
# The configured router slots batch

These statements connect the public routes and the shared slot challenges to the claims
that the cycle and memory batches receive.

## Main definitions

`Defs/Machine.lean`, `Defs/ConfiguredResiduals.lean` and `Defs/Interface.lean` define the
configured tables, residuals and interface maps.

## Main results

* `configured_routing_identity` relates the native claim and final check to the tensor.
* `configured_carries_residuals` accounts for all shared draws.
* `configured_output_iff_cycle_claims` identifies the pending claim at the native bit point.
-/

namespace BinaryJoltQed.Piop.Router.Slots

open Interactive MvPolynomial
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Protocol (Router EvalContext)

/-- The public routes realize the lane witness in both occupancy cases. -/
theorem canonical_routes_realize_witness : CanonicalRoutesRealizeWitness := by
  intro cfg widths pub low scope occupied
  refine ⟨rfl, ?_⟩
  intro F _ _ T B records hot stored loads
  refine ⟨B, fun _ _ => rfl, ?_⟩
  intro c _ j
  obtain ⟨k, row, hk, hs⟩ := stored j
  have hz := Routing.witness_column B widths pub j records cfg occupied low
    (Routing.no_expansion cfg scope) (hot j) hk hs loads c
  rw [Protocol.Tables.embed_eq_mapTable, Routing.witness_map, hz, map_add,
    Protocol.Tables.map_ofBool, Routing.correction_map]

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

/-- The configured routing satisfies the initial identity and the final check. -/
theorem configured_routing_identity : ConfiguredRoutingIdentity := by
  intro domain oracles tables occupied
  exact ⟨configured_initial tables occupied, configured_terminal tables occupied⟩

/-- The two native languages read the configured factor and fold tables. -/
theorem configured_languages_iff_tables : ConfiguredLanguagesIffTables := by
  intro domain oracles tables occupied data
  constructor
  · intro input
    simp only [inputLanguage, Set.mem_ofPred_eq, NativeRouting.configured, Prod.mk.injEq,
      outer_factor_at]
  · intro output
    apply forall_congr'
    intro router
    apply iff_of_eq
    apply congrArg (output.claims.folds router = ·)
    unfold NativeRouting.foldValue
    rw [eval_two_blocks]
    exact fold_product _ _ (cycleWeight output.input.cyclePoint)
      (Constraints.Run.source tables.widths (oracles.bits data) (tables.records data) tables.pub
        tables.configuration.zicclsm occupied router.toLane)
      (Protocol.Tables.select tables.widths (oracles.bits data) tables.pub router.toLane)

/-- The slot draws restrict the whole family of residuals with unchanged errors. -/
theorem configured_carries_residuals : ConfiguredCarriesResiduals := by
  intro domain bundle routing shapes gathers sums check shape Index width residual degree
  let ins : Option Index → Set (ConfiguredInput domain shapes × bundle.Data)
    | none => configuredInputLanguage routing shapes gathers
    | some i => {x | residual i x.2 = 0}
  let outs : Option Index → Set (ConfiguredOutput domain shapes × bundle.Data)
    | none => configuredOutputLanguage routing shapes gathers
    | some i => {y | restrictSlots (residual i y.2)
        (nativeOutput domain shapes y.1).claims.slotPoint = 0}
  apply sound_forall ins outs
  · intro x hx
    by_contra! allTrue
    exact hx ⟨allTrue none, fun i => allTrue (some i)⟩
  · rintro y hy (_ | i)
    · exact hy.1
    · exact hy.2 i
  · rintro (_ | i)
    · exact configured_round_by_round_sound domain bundle routing shapes gathers sums check shape
    · exact track_configured routing shapes gathers (residual i) (degree i)

/-- Both equality factors are multilinear after embedding the word bits into the slots. -/
private theorem word_residual_degree {m : ℕ} (table : Fin (2 ^ 6) → Fin (2 ^ m) → F128)
    (slot : Fin slotCount) : (tableResidual bitSlot table).degreeOf (.inl slot) ≤ 2 := by
  have hinj : Function.Injective (fun i => (Sum.inl (bitSlot i) : Fin slotCount ⊕ Fin m)) :=
    fun _ _ h => Fin.ext (congrArg (Fin.val (n := slotCount)) (Sum.inl.inj h))
  unfold tableResidual
  apply (degreeOf_sum_le _ _ _).trans
  refine Finset.sup_le fun u _ => (degreeOf_sum_le _ _ _).trans ?_
  refine Finset.sup_le fun v _ => (degreeOf_mul_le _ _ _).trans ?_
  exact Nat.add_le_add ((degreeOf_C_mul_le _ _ _).trans
    (degree_rename_le hinj _ (eqPolynomial_degreeOf _) _))
    (degree_rename_le Sum.inr_injective _ (eqPolynomial_degreeOf _) _)

/-- The cycle coordinates and the three digit coordinates have disjoint images. -/
private theorem position_injective {m k : ℕ} (digit : Fin 2) (width : k = 3) :
    Function.Injective (Sum.elim (Sum.inr : Fin m → Fin slotCount ⊕ Fin m)
      fun i => Sum.inl (posSlot digit (Fin.cast width i))) := by
  rintro (i | i) (j | j) h <;> simp only [Sum.elim_inl, Sum.elim_inr] at h
  · exact congrArg Sum.inl (Sum.inr.inj h)
  · contradiction
  · contradiction
  · exact congrArg Sum.inr (Fin.ext (Nat.add_left_cancel (congrArg Fin.val (Sum.inl.inj h))))

/-- The position embedding retains the quadratic bound of the batched mirror. -/
private theorem position_degree {m k : ℕ} (digit : Fin 2) (width : k = 3)
    (family : (Fin m → Fin 2) → (Fin k → Fin 2) → F128) (slot : Fin slotCount) :
    (rename (Sum.elim Sum.inr fun i => Sum.inl (posSlot digit (Fin.cast width i)))
      (OneHotMirror.batchedResidual family)).degreeOf (.inl slot) ≤ 2 := by
  apply degree_rename_le (position_injective digit width)
  rintro (i | i)
  · exact (OneHotMirror.degreeOf_batchedResidual_left_le family i).trans (by decide)
  · exact OneHotMirror.degreeOf_batchedResidual_right_le family i

/-- Each residual of the configured tables has degree at most two per slot. -/
theorem machine_residual_degree_le : MachineResidualDegreeLe := by
  intro domain oracles tables index data slot
  cases index with
  | position digit => exact position_degree digit (posChunk_width _ digit) _ slot
  | _ => exact word_residual_degree _ slot

/-- In characteristic two the evaluated equality polynomial is the protocol weight. -/
private theorem eval_equality {n : ℕ} (x y : Fin n → F128) :
    eval x (eqPolynomial y) = Protocol.eq x y := by
  rw [Protocol.eq_eq_eqTilde, eqPolynomial_symm]
  rfl

/-- Evaluating after slot restriction reads the two blocks of the table extension. -/
private theorem eval_word_residual {m : ℕ} (table : Fin (2 ^ 6) → Fin (2 ^ m) → F128)
    (x : Fin slotCount → F128) (y : Fin m → F128) :
    eval y (restrictSlots (tableResidual bitSlot table) x) =
      Memory.Read.twoPartValue (x ∘ bitSlot) y table := by
  unfold restrictSlots
  rw [← aeval_eq_eval, aeval_bind₁, aeval_eq_eval]
  have hpoint : (fun i => aeval y (Sum.elim (fun j => C (x j)) X i)) = Sum.elim x y := by
    funext i
    cases i <;> simp
  rw [hpoint]
  simp only [tableResidual, map_sum, map_mul, eval_C, eval_rename, eval_equality,
    Memory.Read.twoPartValue]
  refine Finset.sum_congr rfl fun u _ => Finset.sum_congr rfl fun v _ => ?_
  exact mul_rotate _ _ _

/-- Testing all pairs of Boolean indices recovers every entry of a word residual. -/
private theorem word_residual_zero {m : ℕ} (table : Fin (2 ^ 6) → Fin (2 ^ m) → F128) :
    tableResidual bitSlot table = 0 ↔ ∀ u v, table u v = 0 := by
  constructor
  · intro hz u v
    let x : Fin slotCount → F128 := fun i => if hi : i.val < 6 then
      Protocol.bits u ⟨i.val, hi⟩ else 0
    have hx : x ∘ bitSlot = Protocol.bits u := by
      funext i
      simp [x, bitSlot, i.isLt]
    have h := eval_word_residual table x (Protocol.bits v)
    rw [hz, hx, restrictSlots, map_zero, map_zero] at h
    simpa [Memory.Read.twoPartValue, Protocol.eq_bits, ite_mul] using h.symm
  · intro h
    simp [tableResidual, h]

/-- Injectivity of the position embedding reflects the mirror's zero polynomial. -/
private theorem position_zero {m k : ℕ} (digit : Fin 2) (width : k = 3)
    (family : (Fin m → Fin 2) → (Fin k → Fin 2) → F128) :
    rename (Sum.elim Sum.inr fun i => Sum.inl (posSlot digit (Fin.cast width i)))
      (OneHotMirror.batchedResidual family) = 0 ↔
      ∀ cycle, ∃ value, family cycle = OneHotMirror.indicator value := by
  rw [← OneHotMirror.batchedResidual_eq_zero_iff]
  exact map_eq_zero_iff _ (rename_injective _ (position_injective digit width))

/-- The residuals vanish exactly when the configured machine checks hold. -/
theorem machine_residuals_iff_checks : MachineResidualsIffChecks := by
  intro domain oracles tables data
  constructor
  · intro vanish
    refine ⟨fun i => CharTwo.add_eq_zero.mp ((word_residual_zero _).mp (vanish .entry) i 0),
      fun address i => (word_residual_zero _).mp (vanish (.output address)) i 0,
      ⟨(word_residual_zero _).mp (vanish .nativeWrite),
        fun address => (word_residual_zero _).mp (vanish (.portWrite address))⟩,
      fun digit => (position_zero digit (posChunk_width _ digit) _).mp (vanish (.position digit))⟩
  · rintro ⟨entry, output, ⟨native, port⟩, position⟩ index
    cases index with
    | entry => exact (word_residual_zero _).mpr fun i _ => CharTwo.add_eq_zero.mpr (entry i)
    | output address => exact (word_residual_zero _).mpr fun i _ => output address i
    | nativeWrite => exact (word_residual_zero _).mpr native
    | portWrite address => exact (word_residual_zero _).mpr (port address)
    | position digit => exact (position_zero digit (posChunk_width _ digit) _).mpr (position digit)

/-- Agreement on public data and port writes identifies the two families of polynomials. -/
theorem machine_residuals_eq_memory : MachineResidualsEqMemory := by
  intro admitted oracles tables plan hooks data agreement
  obtain ⟨cfg, widths, pub, lowest, protectedWords, records⟩ := tables
  have placement : widths = admitted.widths := agreement.placement
  subst widths
  have pcBase : pub.pcBase = admitted.pub.pcBase := agreement.pcBase
  have entry : pub.entry = admitted.pub.entry := agreement.entry
  have store : pub.store = admitted.pub.store := funext agreement.store
  have protection : protectedWords = admitted.protectedWords := agreement.protection
  have writes : ∀ address bit cycle,
      Constraints.Run.recordIncrement admitted.widths (records data) address bit cycle =
        Memory.Read.portWrites (Memory.Read.ReadConfig.native admitted) hooks data address bit cycle :=
    agreement.writes
  have trace : (MachineOracles.ofCycles oracles).bits data = fieldTable (oracles.trace data) := rfl
  refine ⟨?_, ?_, fun digit => rfl, fun address => ?_⟩
  · simp only [MachineTables.residual, configuredResidual, entryResidual,
      Protocol.Tables.pc, Protocol.Tables.PublicRows.pc, trace, pcBase, entry]
    rfl
  · simp only [MachineTables.residual, configuredResidual, protectedWriteResidual,
      trace, protection, Protocol.Tables.store, store]
    rfl
  · have memory : pub.initialRam address = admitted.pub.initialRam address ∧
        pub.ioMask address = admitted.pub.ioMask address ∧ pub.valIo address = admitted.pub.valIo address :=
      agreement.memory address
    constructor
    · simp only [MachineTables.residual, configuredResidual, Constraints.Run.ramFinal,
        Memory.Read.portRamFinal, Protocol.Tables.ramFinal, Protocol.Tables.initialRam,
        Protocol.Tables.ioMask, Protocol.Tables.valIo, Protocol.Tables.store, trace, store,
        memory.1, memory.2.1, memory.2.2, writes]
      rfl
    · simp only [MachineTables.residual, configuredResidual, protection, writes]
      rfl

/-- Each configured residual has degree at most two per slot. -/
theorem configured_residual_degree_le : ConfiguredResidualDegreeLe := by
  intro admitted oracles plan hooks index data slot
  cases index with
  | position digit => exact position_degree digit (posChunk_width _ digit) _ slot
  | _ => exact word_residual_degree _ slot

/-- The restricted polynomials evaluate to the memory batch's checks. -/
theorem configured_memory_residuals_at_slot_point : ConfiguredMemoryResidualsAtSlotPoint := by
  intro admitted oracles plan hooks data x y
  refine ⟨eval_word_residual _ x y, fun address => ?_⟩
  constructor
  · rw [configuredResidual, eval_word_residual, Memory.Read.portWriteResidual]
    simp only [Memory.Read.twoPartValue, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    ac_rfl
  · rw [configuredResidual, eval_word_residual, Memory.Read.portOutputResidual]
    simp only [Memory.Read.twoPartValue, EvalContext.mleAt, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp [Protocol.eq, mul_left_comm]

/-- With matching public rows and updates, zero residuals express the machine checks. -/
theorem configured_residuals_iff_machine : ConfiguredResidualsIffMachine := by
  intro admitted oracles tables plan hooks data agreement
  obtain ⟨entry, native, position, words⟩ :=
    machine_residuals_eq_memory admitted oracles tables plan hooks data agreement
  have width := congrArg (fun w => 2 ^ Protocol.Tables.logKRam w) agreement.placement
  refine Iff.trans ?_ (machine_residuals_iff_checks _ _ tables data)
  constructor
  · intro vanish index
    cases index with
    | entry => exact entry.trans (vanish _)
    | nativeWrite => exact native.trans (vanish _)
    | position d => exact (position d).trans (vanish _)
    | output k => exact (words k).1.trans (vanish _)
    | portWrite k => exact (words k).2.trans (vanish _)
  · intro vanish index
    cases index with
    | entry => exact entry.symm.trans (vanish _)
    | nativeWrite => exact native.symm.trans (vanish _)
    | position d => exact (position d).symm.trans (vanish _)
    | output k =>
      obtain ⟨address, rfl⟩ := (finCongr width).surjective k
      exact (words address).1.symm.trans (vanish _)
    | portWrite k =>
      obtain ⟨address, rfl⟩ := (finCongr width).surjective k
      exact (words address).2.symm.trans (vanish _)

/-- The configured batch restricts the memory checks and position mirrors. -/
theorem configured_carries_memory_checks : ConfiguredCarriesMemoryChecks := by
  intro domain oracles registration checked ramWidth bytecodeWidth records shapes gathers shape
  let tables := MachineTables.ofAdmission oracles checked ramWidth bytecodeWidth records
  let occupied := decide (0 < checked.header.familySlots .load)
  obtain ⟨initial, terminal⟩ := configured_routing_identity domain oracles tables occupied
  exact configured_carries_residuals domain oracles.bundle (NativeRouting.configured tables occupied)
    shapes gathers initial terminal shape _ MachineCheck.width tables.residual
    (machine_residual_degree_le domain oracles tables)

open Integer.Bridge

/-- The bridge uses the Boolean equality basis of the multilinear extension. -/
private theorem weight_polynomial {n : ℕ} (i : Fin (2 ^ n)) :
    cubeWeightPolynomial n i = eqPolynomial (Protocol.bits i : Fin n → F128) := by
  refine Finset.prod_congr rfl fun j _ => ?_
  unfold Protocol.bits
  cases i.val.testBit j.val <;> simp

/-- The extension of each bridge table is multilinear. -/
private theorem extension_degree {n : ℕ} (table : Fin (2 ^ n) → F128) (i : Fin n) :
    (tableExtension table).degreeOf i ≤ 1 := by
  unfold tableExtension
  refine (degreeOf_sum_le _ _ _).trans (Finset.sup_le fun k _ => ?_)
  rw [weight_polynomial]
  exact (degreeOf_C_mul_le _ _ _).trans (eqPolynomial_degreeOf _ _)

/-- The bridge extension takes the original table values on vertices. -/
private theorem extension_at_vertex {n : ℕ} (table : Fin (2 ^ n) → F128) (v : Fin n → Fin 2) :
    eval ((![0, 1] : Fin 2 → F128) ∘ v) (tableExtension table) = table (finFunctionFinEquiv v) := by
  have hv : ((![0, 1] : Fin 2 → F128) ∘ v) = Protocol.bits (finFunctionFinEquiv v) := by
    rw [index_bits]
    funext i
    simp only [Function.comp_apply, cubePoint]
    generalize v i = b
    fin_cases b <;> simp
  simp only [hv, tableExtension, weight_polynomial, map_sum, map_mul, eval_C, eval_equality,
    Protocol.eq_bits]
  simp [mul_ite]

/-- At a word point the extension interpolates the source of a single cycle. -/
private theorem extension_at_bit {m : ℕ} (point : Fin wordBits → F128)
    (table : Fin (2 ^ wordBits) → Fin (2 ^ m) → F128) (cycle : Fin (2 ^ m)) :
    eval point (tableExtension fun i => table i cycle) = atBitPoint point table cycle := by
  simp only [tableExtension, map_sum, map_mul, eval_C, atBitPoint]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [mul_comm]
  congr 1
  unfold cubeWeightPolynomial Integer.cubeWeight
  rw [map_prod]
  refine Finset.prod_congr rfl fun j _ => ?_
  split <;> simp

variable {bundle : OracleBundle}

/-- Reindexing a replicated shape preserves both the member sum and its polynomial. -/
private theorem gather_member_eq (view : BridgeView bundle)
    (weights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (data : bundle.Data) (i : Fin (gatherShapes view.sourceCount).length) :
    let member := gatherMembers view weights i
    let poly := prefixGatherSummand view weights (Fin.cast List.length_replicate i) data
    Hosted.cubeSum (member.summand data) = Hosted.cubeSum poly ∧
      Hosted.prefixMemberPolynomial wordBits member data = poly := by
  have bound : ∀ j, (prefixGatherSummand view weights (Fin.cast List.length_replicate i) data).degreeOf j ≤ 2 := by
    intro j
    unfold prefixGatherSummand
    refine (degreeOf_sum_le _ _ _).trans (Finset.sup_le fun t _ => ?_)
    exact (degreeOf_mul_le _ _ _).trans (Nat.add_le_add (extension_degree _ j) (extension_degree _ j))
  have transport (shape : Hosted.MemberShape) (h : shape = prefixGatherShape)
      (member : Hosted.HostedMember bundle prefixGatherShape) :
      let mapped : Hosted.HostedMember bundle shape := by rw [h]; exact member
      Hosted.cubeSum (mapped.summand data) = Hosted.cubeSum (member.summand data) ∧
        Hosted.prefixMemberPolynomial wordBits mapped data = member.summand data := by
    subst shape
    refine ⟨rfl, ?_⟩
    rw [Hosted.prefixMemberPolynomial, dite_eq_left (show prefixGatherShape.windowLength = wordBits from rfl)]
    exact rename_id_apply _
  have h := transport ((gatherShapes view.sourceCount).get i)
    (by
      unfold gatherShapes at i ⊢
      change (List.replicate view.sourceCount prefixGatherShape)[i.val]'i.isLt = _
      simp)
    (prefixGatherMember view weights (Fin.cast List.length_replicate i))
  have cut : (prefixGatherMember view weights (Fin.cast List.length_replicate i)).summand data =
      prefixGatherSummand view weights (Fin.cast List.length_replicate i) data :=
    ite_eq_left bound
  rw [cut] at h
  exact h

/-- Registration combines only weights supported on live records. -/
private theorem coverage_live (view : BridgeView bundle)
    (reg : Registration view.logRecords view.sourceCount)
    (out : CoverageOutput view.logRecords view.sourceCount reg.endpointCount)
    (endpoints : ∀ e, WeightsOnLive view.live (reg.endpointWeight e)) (s : Fin view.sourceCount) :
    WeightsOnLive view.live (coverageWeights view reg out s) := by
  intro record bit dead
  have zero (i : Fin (reg.endpointCount + 2)) :
      registeredWeight reg view.live out.membershipPoint i record bit = 0 := by
    unfold registeredWeight
    refine Fin.addCases (fun e => ?_) (fun j => ?_) i
    · rw [Fin.append_left]
      exact endpoints e record bit dead
    · rw [Fin.append_right]
      fin_cases j <;> simp [adviceMembershipWeight, immMembershipWeight, Nat.not_lt.mpr dead]
  simp [coverageWeights, gatherWeight, zero]

/-- Summing a gather over bits pushes each live pointer back to its virtual source. -/
private theorem gather_sum (view : BridgeView bundle)
    (weights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (data : bundle.Data) (s : Fin view.sourceCount)
    (agree : VirtualAgreesWithTrace view data) (live : WeightsOnLive view.live (weights s)) :
    Hosted.cubeSum (prefixGatherSummand view weights s data) =
      virtualClaim (weights s) (view.virtualSource s data) := by
  simp only [Hosted.cubeSum, prefixGatherSummand, map_sum, map_mul, extension_at_vertex,
    virtualClaim]
  conv => rhs; rw [Finset.sum_comm, ← Equiv.sum_comp finFunctionFinEquiv]
  refine Finset.sum_congr rfl fun vertex _ => ?_
  simp only [pushedWeightTable, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun record _ => ?_
  by_cases h : record.val < view.live
  · simp only [h, ite_true, agree s record _ h, Finset.mul_sum, mul_assoc]
  · simp [h, live record _ (Nat.le_of_not_lt h)]

/-- A nonempty list of shapes exposes exactly the native and member inputs. -/
private theorem projected_inputs (adm : Admitted) (routing : NativeRouting adm bundle)
    {Record : Type} (outer : Record → OuterClaims adm) (record : Record)
    (shapes : List Hosted.MemberShape) (gathers : Gathers bundle shapes)
    (values : Fin shapes.length → F128) (data : bundle.Data) (pos : 0 < shapes.length) :
    (projectConfiguredInput adm outer record shapes values, data) ∈
      configuredInputLanguage routing shapes gathers ↔
    (projectInput adm outer record, data) ∈ inputLanguage routing ∧
      ∀ i, values i = Hosted.cubeSum ((gathers i).summand data) := by
  cases shapes with
  | nil => contradiction
  | cons => rfl

/-- The slot input agrees with the outer and coverage claims. -/
theorem configured_input_iff_coverage : ConfiguredInputIffCoverage := by
  intro adm bundle routing view Record outer coverage record data agree endpoints
  let reg := view.registration
  have pos : 0 < (gatherShapes view.sourceCount).length := by
    simpa [gatherShapes] using reg.adviceSource.pos
  rw [inputOfCoverage, projected_inputs _ _ _ _ _ _ _ _ pos]
  apply and_congr_right'
  let weights := coverageWeights view reg (coverage record)
  have sums (i : Fin (gatherShapes view.sourceCount).length) :=
    (gather_member_eq view weights data i).1.trans
      (gather_sum view weights data _ agree (coverage_live view reg _ endpoints _))
  constructor
  · intro h source
    obtain ⟨i, rfl⟩ := (finCongr (show (gatherShapes view.sourceCount).length =
      view.sourceCount from List.length_replicate)).surjective source
    exact (h i).trans (sums i)
  · intro h i
    exact (h (Fin.cast List.length_replicate i)).trans (sums i).symm

/-- Evaluating the bit gather and then summing over sources gives the pending cycle sum. -/
private theorem cycle_sum (view : BridgeView bundle)
    (weights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (pending : PendingCycleClaim view.sourceCount) (data : bundle.Data) :
    Hosted.cubeSum (cycleGatherSummand view weights pending data) =
      ∑ s, pending.alphas s * eval pending.bitPoint (prefixGatherSummand view weights s data) := by
  simp only [Hosted.cubeSum, cycleGatherSummand, map_sum, map_mul, eval_C, extension_at_vertex]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun s _ => ?_
  simp only [prefixGatherSummand, map_sum, map_mul, extension_at_bit, Finset.mul_sum]
  conv => rhs; rw [← Equiv.sum_comp finFunctionFinEquiv]
  simp only [mul_assoc]

/-- A nonempty prefix projects its weighted residual at the native bit point. -/
private theorem projected_outputs (adm : Admitted) (routing : NativeRouting adm bundle)
    (shapes : List Hosted.MemberShape) (gathers : Gathers bundle shapes)
    (output : ConfiguredOutput adm shapes) (data : bundle.Data) (pos : 0 < shapes.length) :
    let cycles := cycleInput adm shapes output
    (output, data) ∈ configuredOutputLanguage routing shapes gathers ↔
      (∀ i, cycles.folds i =
        routing.foldValue data cycles.outerCyclePoint cycles.slotPoint (routerAt i)) ∧
      ∃ pending, pendingClaim adm shapes output = some pending ∧
        pending.bitPoint = (fun bit => cycles.slotPoint (bitSlot bit)) ∧
        pending.residual = ∑ i, pending.alphas i *
          eval pending.bitPoint (Hosted.prefixMemberPolynomial wordBits (gathers i) data) := by
  cases shapes with
  | nil => contradiction
  | cons first rest =>
    constructor
    · rintro ⟨folds, residual⟩
      exact ⟨fun i => folds (routerAt i), output.pending, rfl, rfl, residual⟩
    · rintro ⟨folds, pending, hp, _, residual⟩
      have eq : output.pending = pending := Option.some.inj hp
      subst pending
      refine ⟨?_, residual⟩
      intro router
      have hr : routerAt (routerIndex router) = router := by cases router <;> rfl
      have atIndex := folds (routerIndex router)
      change output.claims.folds (routerAt (routerIndex router)) = _ at atIndex
      rw [hr] at atIndex
      exact atIndex

/-- The projected output agrees with the cycle folds and pending claim. -/
theorem configured_output_iff_cycle_claims : ConfiguredOutputIffCycleClaims := by
  intro adm bundle routing view reg Record coverage record output data
  let shapes := gatherShapes view.sourceCount
  let weights := coverageWeights view reg (coverage record)
  have pos : 0 < shapes.length := by simpa [shapes, gatherShapes] using reg.adviceSource.pos
  have lengthEq : shapes.length = view.sourceCount := List.length_replicate
  refine (projected_outputs adm routing (gatherShapes view.sourceCount)
    (coverageGathers view reg (coverage record)) output data pos).trans ?_
  apply and_congr_right'
  dsimp only [pendingOfCoverage, updateConfiguredOutput]
  cases hp : pendingClaim adm (gatherShapes view.sourceCount) output with
  | none => simp
  | some p =>
    simp only [Option.map_some, Option.some.injEq, exists_eq_left', pendingLanguage, Set.mem_ofPred_eq]
    apply and_congr_right'
    rw [cycle_sum, ← (finCongr lengthEq).sum_comp]
    apply iff_of_eq
    apply congrArg (p.residual = ·)
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [show Hosted.prefixMemberPolynomial wordBits
          (coverageGathers view reg (coverage record) i) data =
        prefixGatherSummand view weights (Fin.cast lengthEq i) data from
      (gather_member_eq view weights data i).2]
    rfl

/-- With no gather the native maps suffice and no cycle claim is pending. -/
theorem empty_interface_agrees : EmptyInterfaceAgrees := by
  intro admitted Record outer record output
  exact ⟨rfl, rfl, rfl⟩

/-- Reading all five folds by name is equivalent to equality in the native ordering. -/
private theorem folds_by_name (values : Fin 5 → F128) (folds : Router → F128) :
    values = folds ∘ routerAt ↔ ∀ r, values (routerIndex r) = folds r := by
  constructor
  · rintro rfl r
    cases r <;> rfl
  · intro h
    funext i
    have hi : routerIndex (routerAt i) = i := by fin_cases i <;> rfl
    simpa only [hi, Function.comp_apply] using h (routerAt i)

/-- The hosted prefix takes exactly the six word-bit slots. -/
private theorem head_eq_bits (x : Fin slotCount → F128) :
    Hosted.prefixHead wordBits x = fun i => x (bitSlot i) := by
  funext i
  exact dite_eq_left (show i.val < slotCount from i.isLt.trans_le (by decide))

/-- Reassembling the single native coefficient and the member coefficients preserves order. -/
private theorem append_weights {n : ℕ} (weights : Fin (1 + n) → F128) :
    Fin.append (fun _ : Fin 1 => weights (Fin.castAdd n (0 : Fin 1)))
      (fun i : Fin n => weights (Fin.natAdd 1 i)) = weights := by
  funext i
  refine Fin.addCases (fun j => ?_) (fun j => ?_) i
  · rw [Fin.append_left, Fin.eq_zero j]
  · rw [Fin.append_right]

/-- The full prefix language includes the native exit equation. -/
theorem prefix_output_iff_honest_claims : PrefixOutputIffHonestClaims := by
  intro domain bundle routing shapes gathers input coefficients result data
  obtain ⟨x, weights, values, exit, pending⟩ := result
  change Fin slotCount → F128 at x
  change Fin (1 + shapes.length) → F128 at weights
  change Fin 5 → F128 at values
  let native := slotsNative routing input.input coefficients
  let bits := fun i => x (bitSlot i)
  let residual := fun p => ∑ i : Fin shapes.length, weights (Fin.natAdd 1 i) *
    eval p (Hosted.prefixMemberPolynomial wordBits (gathers i) data)
  let tail := fun (w : Fin (1 + shapes.length) → F128) p => Hosted.cubeSum (Hosted.prefixTailPolynomial native shapes wordBits w p data)
  change ((values = nativeValues routing input.input data x ∧
    pending = residual (Hosted.prefixHead wordBits x)) ∧
    exit = tail weights (Hosted.prefixHead wordBits x)) ↔
    ((∀ r, values (routerIndex r) = routing.foldValue data input.input.cyclePoint x r) ∧
      pending = residual bits) ∧
    exit = tail (Fin.append (fun _ : Fin 1 => weights (Fin.castAdd shapes.length (0 : Fin 1)))
      (fun i : Fin shapes.length => weights (Fin.natAdd 1 i))) bits
  have hv : nativeValues routing input.input data x =
      routing.foldsAt data input.input.cyclePoint x ∘ routerAt := by
    exact funext fun i => nativeValues_def routing input.input data x i
  rw [hv, folds_by_name, head_eq_bits, append_weights weights] <;> rfl

open Interaction OracleComp

/-- Each uniform challenge draw supports every answer of its challenge type. -/
private theorem support_uniform : {p : OracleProtocolSpec} → (u : Choreo.UniformChallenges p) →
    ∀ c, support (u.draw c) = Set.univ
  | _, .done, c => c.val.elim
  | _, .message _ _, ⟨.inl _, h⟩ => nomatch h
  | _, .message _ next, ⟨.inr ⟨x, n⟩, h⟩ => support_uniform (next x) ⟨n, h⟩
  | _, .oracle _ _ _, ⟨.inl _, h⟩ => nomatch h
  | _, .oracle _ _ next, ⟨.inr ⟨⟨⟩, n⟩, h⟩ => support_uniform next ⟨n, h⟩
  | _, @Choreo.UniformChallenges.challenge C inst _ _, ⟨.inl ⟨⟩, _⟩ => by
      change support (@uniformSample C inst) = Set.univ
      simp
  | _, @Choreo.UniformChallenges.challenge _ _ _ next, ⟨.inr ⟨⟨⟩, n⟩, h⟩ => support_uniform next ⟨n, h⟩

/-- Zero error for a full-support uniform oracle implies pointwise honest acceptance. -/
private theorem perfect_of_uniform {In Out : OracleBundle} {A B P Q : Type}
    {p : OracleProtocolSpec} [u : Choreo.HasUniformChallenges p]
    {s : Choreo.OracleScript A In B Out p P Q}
    {relIn : Set ((A × In.Data) × P)} {relOut : Set ((B × Out.Data) × Q)}
    (hc : (Choreo.oracleReduction s).completeness
      (.ofStateless ⟨Choreo.uniformDraw p⟩) relIn relOut 0) :
    Choreo.PerfectlyComplete s relIn relOut := by
  let : MeasurableSpace (Outcome oracleRoles p (fun _ => OracleVerifier.Output B Out × Q)
    (OracleVerifier.Output B Out)) := ⊤
  intro stmt w hrel obs hobs
  specialize hc stmt w hrel
  change 1 - 0 ≤ 𝒟[(StatefulOracle.ofStateless ⟨Choreo.uniformDraw p⟩).experiment
    ((Choreo.oracleReduction s).runOutcome stmt.1 stmt.2 w)] _ at hc
  rw [tsub_zero, Choreo.oracleReduction_runOutcome_eq_jointRun,
    experiment_ofStateless, ← prEvent_eq_evalDist_of_discrete] at hc
  have hs := (prEvent_eq_one_iff _ _).mp (le_antisymm (prEvent_le_one _) hc)
  have hm : obs ∈ support (simulateQ (QueryImpl.id' unifSpec +
      (⟨Choreo.uniformDraw p⟩ : QueryImpl (challengeSpec oracleRoles p) ProbComp))
      (Choreo.jointRun s stmt.1 stmt.2 w)) := by
    rw [support_simulateQ_of_support_eq_univ]
    · exact hobs
    · rintro (q | q)
      · exact support_query _
      · exact support_uniform u.uniform q
  obtain ⟨v, hv, rfl, hout⟩ := OutputJudgement.ofPair_honest_iff.mp (hs obs hm)
  exact ⟨hv, hout⟩

/-- The honest prefix produces the true native exit value with zero error. -/
theorem prefixed_complete_with_exit : PrefixedCompleteWithExit := by
  intro domain bundle routing first rest gathers sums matchesFinal shape oracle
  apply Choreo.oracleReduction_completeness_of_jointRun
  rintro ⟨input, data⟩ ⟨⟩ truth obs hobs
  have hp : Hosted.PrefixShape slotsShape (first :: rest) wordBits :=
    ⟨Nat.succ_pos _, fun m hm => (shape m hm).1, by decide, by decide⟩
  simp only [Choreo.jointRun, prefixedProtocol, Choreo.jointRunAux, mem_support_bind_iff,
    Choreo.support_simulateQ_liftChalChallenge, mem_support_pure_iff] at hobs
  obtain ⟨c, _, o, ho, rfl⟩ := hobs
  have hi : (prefixClaims input c, data) ∈ Hosted.hostInputLanguage
      (slotsNative routing input.input c) gathers := by
    constructor
    · intro claim
      change Fin 1 at claim
      change prefixClaims input c (Fin.castAdd (first :: rest).length claim) = _
      rw [prefixClaims, Fin.addCases_left]
      exact slotsNative_sums_to_claim domain bundle routing sums matchesFinal _ data c truth.1
    · intro j
      change prefixClaims input c (Fin.natAdd 1 j) = _
      rw [prefixClaims, Fin.addCases_right]
      exact truth.2 j
  have complete := perfect_of_uniform (Hosted.prefix_complete _ gathers wordBits hp
    (slotsNative_terms_agree domain bundle routing matchesFinal input.input c) _)
  obtain ⟨mid, hmid, tail, htail, heq⟩ := Choreo.support_jointRunAux_bindPath _ _ _ _ _ o ho
  have hm := complete (prefixClaims input c, data) () hi mid hmid
  rw [hm.1] at htail
  simp only [Choreo.jointRunAux, mem_support_pure_iff] at htail
  subst tail
  dsimp only
  rw [heq]
  exact ⟨rfl, (prefix_output_iff_honest_claims domain bundle routing _ gathers input c
    mid.2.1.1.1 mid.2.1.1.2).mp hm.2⟩

end BinaryJoltQed.Piop.Router.Slots
