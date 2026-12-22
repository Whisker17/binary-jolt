import BinaryJoltQed.Piop.Integer.Bridge.Defs.Configured.Join
import BinaryJoltQed.Piop.Integer.Bridge.Defs.Coverage.Sum
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Statements
import BinaryJoltQed.Piop.Router.Cycles.Proofs.Join
import BinaryJoltQed.Piop.VirtualOperands.Weight

/-!
# Statements about M's part of the epoch-1 cycle join

M's registered gathers push its gather weights through the registered record table. Where the
committed pointers name the registered cycles, that push is the bridge's pushed weight
(`tableWeight_pushedWeightTable`), so each gather pairs to the source's gather claim
(`pair_mGather`) and M's gather residuals sum to zero whenever coverage registration's summed
output is true (`mGathers_residual_sum`). M's terminal reads true sources from the native
openings and the read plan (`mProvider_sourcesAgree`). Its block of the joined outputs is the
input that record preparation checks (`mRecordInput_honest`, `MJoin.mInput_record`).

The configured batch with the join has true input claims exactly when the joined claim is the
join summand's cube sum, its terminal values read the members, and its honest openings are true
(`JoinHost.gatherBatch_inputLanguage_iff`, `JoinHost.gatherBatch_terminalAgrees`,
`JoinHost.gatherBatch_honestOpenings`). Without a joined member the batch is the native and port
claims alone (`JoinHost.portBatch_inputLanguage_iff`).

A true output is fixed by its linked statement and cycle point. Its Advice cell and port flag
counts are functions of its openings, so they are the true ones too
(`JoinHost.outputClaims_unique`). The phase after the batch keeps a true output
(`JoinHost.afterBatch_rbrSoundness`), a true output attaches true crossings to the port prefix
that `reduce.ports` consumes (`JoinHost.crossingPrefix_attached`), and its coverage check
ensures that without M no accepted run leaves a coverage mismatch
(`JoinHost.afterBatch_coverage`). That is all this stage establishes: it checks only the sum of
the product counts, and Rust authenticates each count later.

The checked batch with M carries the pointer certificate and the coverage identity to $r_3$
(`MJoin.run_carriesPointers`). There, when the other counts are true, record preparation's advice
coverage check passes with the true M count (`MJoin.mInput_coverage`). With no other advice
family and a zero Advice opening, it rejects the M count one.

## Main statements

* `atBit_tableWeight`, `tableWeight_pushedWeightTable`, `pair_mGather`, `mGathers_residual_sum`:
  M's gathers and its registration.
* `mProvider_sourcesAgree`: M's source values are true at the native points.
* `mRecordInput_honest`, `MJoin.mInput_record`: M's record obligation from the joined outputs.
* `JoinHost.gatherBatch_inputLanguage_iff`, `JoinHost.gatherBatch_terminalAgrees`,
  `JoinHost.gatherBatch_honestOpenings`, `JoinHost.portBatch_inputLanguage_iff`,
  `JoinHost.configured_of_joins`, `MJoin.joins`: the configured batch with and without the join.
* `ProductOutcome.counts_length`: one count per binary product.
* An `example` that the coverage count enters Xbigint's record input.
* `JoinHost.outputClaims_unique`, `JoinHost.afterBatch_rbrSoundness`,
  `JoinHost.crossingPrefix_attached`, `JoinHost.afterBatch_coverage`: true outputs, the phase
  after the batch and the crossings it attaches to the port prefix.
* An `example` that the attached-crossing contract holds for the zero pair and rejects a forged
  value.
* `MJoin.run_carriesPointers`, `MJoin.mInput_coverage`: the soundness of the checked batch with M
  and the coverage check at its outputs.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge

open scoped ENNReal
open Interactive Verifier Verifier.Transcript Piop.Hosted Piop.Router.Cycles
open VirtualOperands (pair)
open Router.Slots.Virtual (Product RoutedGather)
open AdapterProofs HostProofs
open private forall_append from BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Adapter

variable {O : OracleBundle}

/-! ### M's gathers -/

/-- Restricting a table's weight to the word-bit point gives the table's restriction there. -/
theorem atBit_tableWeight {logT : ℕ} (bitPoint : Fin wordBits → F128)
    (table : Fin (2 ^ wordBits) → Fin (2 ^ logT) → F128) :
    Join.atBit logT bitPoint (tableWeight table) = atBitPoint bitPoint table := by
  funext cycle
  simp [Join.atBit, tableWeight, atBitPoint]

/-- **The registered push is the bridge's pushed weight.** When the committed pointers name the
registered cycles, pushing a record weight through M's registered table gives the bridge's pushed
weight table, read as a weight. -/
theorem tableWeight_pushedWeightTable (view : BridgeView O)
    (weight : Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128) (data : O.Data)
    (pointer : ℕ → ℕ) (hPointers : PointersAgree view data pointer) :
    tableWeight (pushedWeightTable view weight data) =
      (mTable view pointer).push (recordWeight weight) := by
  funext cycle bit
  have live : Finset.range view.live =
      (Finset.range (2 ^ view.logRecords)).filter (· < view.live) := by
    ext i
    simp only [Finset.mem_filter, Finset.mem_range]
    exact ⟨fun h => ⟨h.trans_le view.live_le, h⟩, And.right⟩
  simp only [VirtualOperands.RecordTable.push, mTable, live, Finset.sum_filter, Finset.sum_range]
  unfold tableWeight
  split
  · rename_i h
    refine Finset.sum_congr rfl fun i _ => ?_
    by_cases hi : i.val < view.live
    · obtain ⟨j, hj, hPoint⟩ := hPointers i hi
      unfold PointsTo at hPoint
      simp [hi, hPoint, recordWeight, h.2, ← hj, Fin.ext_iff, eq_comm]
    · simp [hi]
  · rename_i h
    symm
    refine Finset.sum_eq_zero fun i _ => ?_
    split
    · rename_i hi
      obtain ⟨j, hj, _⟩ := hPointers i hi
      by_cases he : pointer i = cycle
      · have hc : cycle < 2 ^ view.logT := (hj.trans he) ▸ j.isLt
        simp [recordWeight, show ¬ bit < 2 ^ wordBits from fun hb => h ⟨hc, hb⟩]
      · exact ite_eq_right he
    · rfl

/-- **M's gather pairs to its gather claim.** When the committed pointers name the registered
cycles, the virtual sources agree with the trace and the gather weight vanishes off the live
records, the registered push paired with the native source is the gather weight's claim on the
virtual source. -/
theorem pair_mGather (view : BridgeView O)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (pointer : ℕ → ℕ) (source : Fin view.sourceCount) (data : O.Data)
    (hPointers : PointersAgree view data pointer) (hVirtual : VirtualAgreesWithTrace view data)
    (hLive : WeightsOnLive view.live (gatherWeights source)) :
    pair view.logT ((mTable view pointer).push (recordWeight (gatherWeights source)))
        (tableWeight (view.sourceTable source data)) =
      virtualClaim (gatherWeights source) (view.virtualSource source data) := by
  rw [← tableWeight_pushedWeightTable view _ data pointer hPointers,
    ← gather_claim_identity view gatherWeights source data hVirtual hLive, cubeSum_eq_sum,
    pair, show 64 = 2 ^ wordBits from rfl]
  simp only [Finset.sum_range, tableWeight, Fin.isLt, and_self, ↓reduceDIte,
    prefixGatherSummand, map_sum, map_mul, eval_tableExtension_vertex]
  exact Finset.sum_comm

/-- **M's gather residuals sum to zero.** With the summed output of coverage registration true
and the committed pointers naming the registered cycles, M's registered gathers have residuals
that sum to zero: their pairings sum to the sum of the gather values. No single gather value is
claimed. -/
theorem mGathers_residual_sum (view : BridgeView O)
    (output : CoverageOutput view.logRecords view.sourceCount view.registration.endpointCount)
    (pointer : ℕ → ℕ) (data : O.Data) (hPointers : PointersAgree view data pointer)
    (hVirtual : VirtualAgreesWithTrace view data)
    (hLive : ∀ source, WeightsOnLive view.live
      (gatherWeight view.registration view.live output.membershipPoint output.coefficients source))
    (hCoverage : (output, data) ∈ coverageSumLanguage view) :
    ((mGathers view (gatherWeight view.registration view.live output.membershipPoint
        output.coefficients) output.gatherValues pointer).map fun g =>
        g.residual view.logT data).sum = 0 := by
  change coverageResidual view output data = 0 at hCoverage
  rw [coverageResidual, Finset.sum_sub_distrib, sub_eq_zero] at hCoverage
  rw [mGathers, List.map_ofFn, List.sum_ofFn]
  simp only [Function.comp_apply, RoutedGather.residual, List.map_cons, List.map_nil,
    List.sum_cons, List.sum_nil, add_zero, Finset.sum_sub_distrib, sub_eq_zero]
  rw [hCoverage]
  exact Finset.sum_congr rfl fun source _ =>
    pair_mGather view _ pointer source data hPointers hVirtual (hLive source)

/-- Each M gather contributes its single trace product in source order. -/
private theorem mProducts (view : BridgeView O)
    (weights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (values : Fin view.sourceCount → F128) (pointer : ℕ → ℕ) :
    (mGathers view weights values pointer).flatMap Join.traceProducts =
      List.ofFn fun source => (⟨.trace, mTable view pointer, recordWeight (weights source),
        fun data => tableWeight (view.sourceTable source data), .cycles⟩ : Product O) := by
  rw [mGathers, List.ofFn_eq_map, List.flatMap_map, List.ofFn_eq_map, List.map_eq_flatMap]
  rfl

/-- **M's source values are true.** With native openings that are the expansion of true cells,
every source value of M's provider is the source's native table at the word-bit and cycle points.
M's read plan is that of its registered sources, so no plan hypothesis is needed. -/
theorem mProvider_sourcesAgree (view : BridgeView O)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (gatherValues : Fin view.sourceCount → F128) (pointer : ℕ → ℕ) (data : O.Data)
    (bitPoint : Fin wordBits → F128) (cyclePoint : Fin view.logT → F128) (native : List F128)
    (hNative : NativeValuesAgree view data bitPoint cyclePoint native) :
    (mProvider view gatherWeights gatherValues pointer).SourcesAgree data bitPoint
      cyclePoint native := by
  intro term
  have ht : term.val < view.sourceCount := by
    simpa only [mProvider, mProducts, List.length_ofFn] using term.isLt
  let source : Fin view.sourceCount := ⟨term.val, ht⟩
  dsimp only [Join.Provider.products, mProvider]
  erw [dite_eq_left ht, List.get_eq_getElem,
    getElem_congr_coll (mProducts view gatherWeights gatherValues pointer),
    List.getElem_ofFn, atBit_tableWeight]
  exact eval_source view data bitPoint cyclePoint native hNative (view.registration.source source) _
    (read_at_offset view (readPlan view).get (by rw [ReadPlanMatches, List.ofFn_get]) source
      (readValue view data bitPoint cyclePoint))

/-! ### The record obligation -/

/-- **M's block of the joined outputs is the record input.** When M's provider comes first and
the committed pointers name the registered cycles, the record preparation input read from the
true joined outputs is in `recordTraceLanguage` exactly when the advice values are true, the
coverage identity holds at every cycle, the digits are one-hot and the gather weights vanish off
the live records. -/
theorem mRecordInput_honest (view : BridgeView O)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (gatherValues : Fin view.sourceCount → F128) (pointer : ℕ → ℕ) (rest : List F128)
    (data : O.Data) (bitPoint : Fin wordBits → F128) (cyclePoint : Fin view.logT → F128)
    (advice otherCounts : F128) (hPointers : PointersAgree view data pointer) :
    (mRecordInput view (readPlan view).length
        ((mProvider view gatherWeights gatherValues pointer).honestOutputs data bitPoint
          cyclePoint ++ rest) advice otherCounts, data) ∈
        recordTraceLanguage view gatherWeights bitPoint cyclePoint (readPlan view).get ↔
      advice = multilinearAt cyclePoint (view.adviceTable data) ∧
        otherCounts = multilinearAt cyclePoint (view.otherCountTable data) ∧
        (∀ cycle, liveCountTable view data cycle + view.otherCountTable data cycle =
          view.adviceTable data cycle) ∧
        view.pointer.OneHot view.live data ∧
        ∀ source, WeightsOnLive view.live (gatherWeights source) := by
  refine ⟨fun h => h.2.2, fun h => ⟨?_, ?_, h⟩⟩
  · intro source
    dsimp only [mRecordInput, Join.Provider.honestOutputs, Join.Provider.products, mProvider]
    rw [List.append_assoc]
    rw [List.getD_append _ _ _ _ (by simp [mProducts]),
      List.getD_eq_getElem _ _ (by simp [mProducts]), List.getElem_ofFn, List.get_eq_getElem,
      getElem_congr_coll (mProducts view gatherWeights gatherValues pointer), List.getElem_ofFn]
    erw [← tableWeight_pushedWeightTable view (gatherWeights source) data pointer hPointers,
      atBit_tableWeight]
  · intro read
    dsimp only [mRecordInput, Join.Provider.honestOutputs, Join.Provider.products, mProvider]
    rw [List.append_assoc]
    rw [List.getD_append_right _ _ _ _ (by simp [mProducts]), List.length_ofFn,
      mProducts, List.length_ofFn, Nat.add_sub_cancel_left,
      List.getD_append _ _ _ _ (by rw [List.length_ofFn]; exact read.isLt),
      List.getD_eq_getElem _ _ (by rw [List.length_ofFn]; exact read.isLt), List.getElem_ofFn]
    rfl

/-! ### The configured batch -/

namespace JoinHost

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
variable (host : JoinHost admitted oracles)

/-- A true output lists the registered providers' outputs at the native points. -/
private theorem output_values (output : host.Output) (data : oracles.bundle.Data)
    (hOutput : (output, data) ∈ host.outputClaims) :
    List.ofFn output.values =
      host.registered.honestOutputs data (host.bitPoint output) (host.cyclePoint output) := by
  apply List.ext_getElem
  · rw [Join.Registered.honestOutputs, Join.providerOutputs_length]
    exact List.length_ofFn (f := output.values)
  · intro i hi hj
    rw [List.getElem_ofFn, ← List.getD_eq_getElem _ 0 hj]
    exact hOutput.2 _

/-- The join uses the native slot prefix and the cycle point of the batch. -/
private theorem gather_points (hContract : host.native.OutputContract)
    (linked : LinkedStatement host.Statement host.phase) (point : Fin admitted.logT → F128)
    (opening : host.gatherBatch.Opening) :
    let output := host.gatherBatch.output linked point opening
    host.bitPoint output = prefixHead wordBits (host.native.view linked.statement).slotPoint ∧
      host.cyclePoint output = point := by
  have h := hContract linked point opening.1
  refine ⟨?_, h.2.1⟩
  dsimp only [bitPoint, nativeOut, gatherBatch]
  rw [h.1]

/-- **The true inputs of the batch with the join**: the native and port claims are true
(`portPair`), and the joined claim, the sum of the split's shares, is the join summand's cube
sum. -/
theorem gatherBatch_inputLanguage_iff (linked : LinkedStatement host.Statement host.phase)
    (data : oracles.bundle.Data) :
    (linked, data) ∈ host.gatherBatch.inputLanguage ↔
      (linked, data) ∈ host.portPair.inputLanguage ∧
        Join.claimValue (host.joined linked.statement) =
          Hosted.cubeSum (Join.joinSummand admitted.logT (host.joined linked.statement) data) := by
  let P (a : F128) (m : CycleMember admitted oracles.bundle) :=
    ((a, FixedCycleCoordinates.initial admitted), data) ∈ m.toSummand.language ![0, 1] admitted.logT
  change (∀ i, P (host.gatherBatch.claim linked i) (host.gatherBatch.member linked i)) ↔ _
  dsimp only [gatherBatch]
  erw [forall_append P, forall_append P, Fin.forall_fin_one]
  rw [← and_assoc]
  exact and_congr (forall_append P (host.native.batch.claim linked) (host.ports.claim linked)
    (host.native.batch.member linked) (host.ports.member linked)).symm
    (Join.joinCycleMember_language_iff admitted _ _ data)

/-- If the configured slots ran a prefix, its point is the first six native coordinates. -/
private theorem prefix_point {exit : VirtualOperands.ExitShape}
    (gathers : List (RoutedGather oracles.bundle))
    (slots : Router.Slots.Virtual.ConfiguredOutput ⟨admitted.logT⟩ exit gathers)
    (part : Router.Slots.Virtual.VirtualOutput ⟨admitted.logT⟩ exit)
    (h : Join.prefixOf gathers slots = some part) :
    prefixHead wordBits (Join.cycleInput admitted (Join.slotOutput gathers slots)).slotPoint =
      part.prefixPoint := by
  cases gathers with
  | nil => simp [Join.prefixOf] at h
  | cons g gs =>
    simp only [Join.prefixOf, Option.some.injEq] at h
    subst part
    funext i
    rw [prefixHead, dite_eq_left (show i.val < 17 from i.isLt.trans_le (by decide))]
    rfl

/-- A successful split preserves the provider order and the common word-bit point.
A failed split leaves an empty sum on both sides. -/
private theorem terminal_join (statement : host.Statement) (point : Fin admitted.logT → F128)
    (data : oracles.bundle.Data) (native : List F128)
    (hSources : ∀ pair ∈ host.joined statement,
      pair.1.SourcesAgree data pair.2.bitPoint point native) :
    Join.terminalFrom native (host.joined statement)
        (host.registered.honestOutputs data
          (prefixHead wordBits (host.native.view statement).slotPoint) point) =
      MvPolynomial.eval point (Join.joinSummand admitted.logT (host.joined statement) data) := by
  unfold joined Join.Registered.joinedOf at hSources ⊢
  cases hp : Join.prefixOf host.registered.gathers (host.slots statement) with
  | none => simp [Join.terminalFrom, Join.joinSummand, Join.joinTerms]
  | some part =>
    simp only [hp] at hSources ⊢
    rw [host.sharedInput,
      prefix_point (oracles := oracles) host.registered.gathers (host.slots statement) part hp]
    cases h : host.registered.ofOutput part with
    | none => simp [Join.terminalFrom, Join.joinSummand, Join.joinTerms]
    | some parts =>
      rw [h] at hSources
      have split := Join.split_parts host.registered _ _ h
      have outputs : host.registered.honestOutputs data part.prefixPoint
          point = Join.honestOutputs parts data point := by
        rw [Join.Registered.honestOutputs, ← Join.split_providers host.registered _ _ h,
          List.flatMap_map, Join.honestOutputs, List.flatMap_def, List.flatMap_def]
        apply congrArg List.flatten
        exact List.map_congr_left fun pair hp => by rw [(split pair hp).2.2]; rfl
      rw [Option.getD_some, outputs, Join.terminalFrom_honest parts data point native
        (fun pair hp => (split pair hp).1) hSources]
      simp only [Join.joinSummand, map_list_sum, List.map_map, Function.comp_def, map_mul,
        MvPolynomial.eval_C, Join.eval_productPolynomial, mul_assoc]

/-- **The terminal values of the batch with the join read its members.** If the native output
keeps the shared points, the native terminals and the port terminals, which read the shared
native cells, read their members, and every joined provider reads true sources, then every
terminal value of the batch is its member's polynomial at the cycle point. -/
theorem gatherBatch_terminalAgrees (hContract : host.native.OutputContract)
    (hRouters : host.portPair.TerminalAgrees) (hSources : host.SourcesAgree) :
    host.gatherBatch.TerminalAgrees := by
  intro linked point opening data hOutput
  have values := host.output_values _ data hOutput
  obtain ⟨hBit, hCycle⟩ := host.gather_points hContract linked point opening
  rw [hBit, hCycle] at values
  obtain ⟨⟨_, _, native, ports⟩, _⟩ := hOutput
  let P (a : F128) (m : CycleMember admitted oracles.bundle) :=
    a = (m.poly (FixedCycleCoordinates.initial admitted) data).eval point
  have routers := hRouters linked point (opening.1, opening.2.1) data ⟨native, ports⟩
  have right := (forall_append P (host.native.batch.terminal linked point opening.1)
    (host.portLinks.terminal linked point opening.1 opening.2.1)
    (host.native.batch.member linked) (host.ports.member linked)).mp routers
  dsimp only [gatherBatch]
  apply (forall_append P _ _ _ _).mpr
  refine ⟨right.1, (forall_append P _ _ _ _).mpr ⟨right.2, ?_⟩⟩
  intro i
  rw [Fin.eq_zero i]
  change Join.terminalFrom (host.values opening.1).expanded (host.joined linked.statement)
    (List.ofFn opening.2.2) =
      ((Join.joinCycleMember admitted (host.joined linked.statement)).poly
        (FixedCycleCoordinates.initial admitted) data).eval point
  change List.ofFn opening.2.2 = _ at values
  rw [values, Join.eval_joinCycleMember]
  exact host.terminal_join _ _ _ _ (hSources linked point opening.1 data native)

/-- **The honest openings of the batch with the join are true**, when the native output keeps
the shared points and the native and port openings are true. -/
theorem gatherBatch_honestOpenings (hContract : host.native.OutputContract)
    (hRouters : host.portPair.HonestOpenings) :
    host.gatherBatch.HonestOpenings := by
  intro linked point data
  obtain ⟨hBit, hCycle⟩ := host.gather_points hContract linked point
    (host.gatherBatch.openingAt linked point data)
  obtain ⟨native, ports⟩ := hRouters linked point data
  refine ⟨⟨rfl, rfl, native, ports⟩, ?_⟩
  intro index
  erw [hBit, hCycle]
  rfl

/-- **The true inputs of the batch without a joined member** are the true native and port
claims. -/
theorem portBatch_inputLanguage_iff (linked : LinkedStatement host.Statement host.phase)
    (data : oracles.bundle.Data) :
    (linked, data) ∈ host.portBatch.inputLanguage ↔
      (linked, data) ∈ host.portPair.inputLanguage := by
  exact Iff.rfl

/-- The configured batch hosts the join exactly when some provider joins. -/
theorem configured_of_joins :
    (host.registered.joins = true → host.configured = host.withJoin) ∧
      (host.registered.joins = false → host.configured = host.withoutJoin) := by
  constructor <;> intro h <;> simp [configured, h]

/-- On the same transcript, the checked script keeps every check and returns the same result. -/
private def KeepsChecks {A B : OracleBundle} {X : Type} {p : OracleProtocolSpec}
    (checked original : Choreo .oracle (.base A) B Unit Unit X p) : Prop :=
  ∀ data tr, (checked.eval data tr).2 = (original.eval data tr).2 ∧
    ∀ check ∈ (original.eval data tr).1, check ∈ (checked.eval data tr).1

/-- A shared prefix leaves the comparison of the checks to the remaining scripts. -/
private theorem keepsChecks_bind {A B C : OracleBundle} {X Y : Type} {p q : OracleProtocolSpec}
    {first : Choreo .oracle (.base A) B Unit Unit X p}
    {checked original : X → Choreo .oracle (.base B) C Unit Unit Y q}
    (tail : ∀ x, KeepsChecks (checked x) (original x)) :
    KeepsChecks (first.bind checked) (first.bind original) := by
  intro data tr
  rw [← Generic.Transcript.append_split p (fun _ => q) tr, Choreo.eval_bind, Choreo.eval_bind]
  dsimp only
  refine ⟨(tail _ _ _).1, fun check h => ?_⟩
  exact List.mem_append.mpr ((List.mem_append.mp h).imp_right ((tail _ _ _).2 check))

/-- The extra checks after the opening leave the cycle terminal and its output unchanged. -/
private theorem checkedCore_keeps {B : OracleBundle} {S : Type}
    (batch : MemberBatch admitted B S) (lead : Fin batch.count) (fits members : Bool) (stmt : S) :
    KeepsChecks (checkedCore admitted batch lead fits members stmt)
      (configuredCore admitted batch lead stmt) := by
  unfold checkedCore configuredCore
  apply keepsChecks_bind
  intro claim
  apply keepsChecks_bind
  rintro ⟨sum, coefficients, fixed⟩ data ⟨opening, _⟩
  exact ⟨rfl, fun check h => List.mem_cons_of_mem _ (List.mem_cons_of_mem _ h)⟩

/-- The link phase precedes the same comparison of the two cores. -/
private theorem checkedProtocol_keeps {S : Type} {phase : Option LinkPhase}
    (native : NativeConfiguration admitted oracles S phase)
    (fits members : Bool) (stmt : S) :
    KeepsChecks (checkedProtocol admitted fits members phase native none stmt)
      (configuredProtocol admitted phase native none stmt) := by
  cases phase with
  | none => exact checkedCore_keeps _ _ _ _ _
  | some phase =>
    dsimp only [checkedProtocol, configuredProtocol]
    apply keepsChecks_bind
    exact fun linked => checkedCore_keeps _ _ _ _ linked

/-- The split and opening checks only add rejections. Returning the output adds no challenge. -/
private theorem runWith_sound (batch : host.Batch)
    (linkError : ℝ≥0∞) {input : Set (host.Statement × oracles.bundle.Data)}
    {output : Set ((batch.batch.withHosted admitted none).Out × oracles.bundle.Data)}
    (sound : (Choreo.oracleVerifier
      (configuredProtocol admitted host.phase batch.toNativeConfiguration none)).rbrSoundness
      input output (configuredRoundError admitted.logT linkError host.phase
        (batch.batch.withHosted admitted none).count (batch.batch.withHosted admitted none).Opening)) :
    (Choreo.oracleVerifier (host.runWith batch)).rbrSoundness input output
      (host.runRoundError linkError batch) := by
  have checked : (Choreo.oracleVerifier (checkedProtocol admitted host.registered.bigintFits
      host.membersOpen host.phase batch.toNativeConfiguration none)).rbrSoundness
      input output (configuredRoundError admitted.logT linkError host.phase
        (batch.batch.withHosted admitted none).count (batch.batch.withHosted admitted none).Opening) := by
    refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨stmt, data⟩ hx =>
      (soundnessTree sound hx).weaken (fun h => h) ?_
    intro tr ha
    rw [Choreo.oracleVerifier_validAcceptance_iff] at ha ⊢
    obtain ⟨same, kept⟩ := checkedProtocol_keeps batch.toNativeConfiguration
      host.registered.bigintFits host.membersOpen stmt data tr
    rw [← same]
    exact ⟨fun check h => ha.1 check (kept check h), ha.2⟩
  let returnOutput : Choreo.OracleScript (batch.batch.withHosted admitted none).Out oracles.bundle
      (batch.batch.withHosted admitted none).Out oracles.bundle OracleProtocolSpec.done :=
    fun result => Choreo.done result (OracleMap.id oracles.bundle)
  have tail : (Choreo.oracleVerifier returnOutput).rbrSoundnessUsing output output
      ⟨Choreo.uniformDraw _⟩ (fun _ => 0) := by
    refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨out, data⟩ hx =>
      .done fun _ ha => hx ?_
    rw [Choreo.oracleVerifier_validAcceptance_iff] at ha
    exact ha.2
  have full := Choreo.rbrSoundnessUsing_bind
    (checkedProtocol admitted host.registered.bigintFits host.membersOpen host.phase
      batch.toNativeConfiguration none) returnOutput checked tail
  change (Choreo.oracleVerifier (host.runWith batch)).rbrSoundnessUsing input output
    ⟨Choreo.uniformDraw (host.runSpec batch)⟩ _
  unfold runSpec
  rw [Choreo.uniformDraw_append]
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨stmt, data⟩ hx =>
    (soundnessTree full hx).weaken (fun h => h) ?_
  intro tr ha
  rw [Choreo.oracleVerifier_validAcceptance_iff] at ha ⊢
  exact ⟨fun check h => ha.1 check (List.mem_cons_of_mem _ h), ha.2⟩

/-- **A true output is fixed by its statement and point.** Two true outputs with the same linked
statement and cycle point are equal. The Advice cell and the port flag counts are functions of
the openings, so the two outputs agree on them and on the joined outputs. -/
theorem outputClaims_unique {first second : host.Output} {data : oracles.bundle.Data}
    (hFirst : (first, data) ∈ host.outputClaims) (hSecond : (second, data) ∈ host.outputClaims)
    (hLinked : first.linked = second.linked) (hPoint : first.point = second.point) :
    first = second := by
  rcases first with ⟨linked, point, nativeOpening, portOpening, values⟩
  rcases second with ⟨linked', point', nativeOpening', portOpening', values'⟩
  simp only at hLinked hPoint
  subst hLinked hPoint
  obtain ⟨⟨hNative, hPorts, -, -⟩, hValues⟩ := hFirst
  obtain ⟨⟨hNative', hPorts', -, -⟩, hValues'⟩ := hSecond
  simp only at hNative hPorts hNative' hPorts'
  subst hNative hPorts hNative' hPorts'
  congr 1
  funext index
  exact (hValues index).trans (hValues' index).symm

/-- Two scripts that preserve the oracle data still do so when sequenced. -/
private theorem bind_data {X Y : Type} {p q : OracleProtocolSpec}
    {first : Choreo .oracle (.base O) O Unit Unit X p}
    {next : X → Choreo .oracle (.base O) O Unit Unit Y q}
    {data : O.Data} {tr : OracleTranscript (PFunctor.FreeM.append p fun _ => q)}
    (hFirst : ∀ t, (first.eval data t).2.2 = data)
    (hNext : ∀ x t, ((next x).eval data t).2.2 = data) :
    ((first.bind next).eval data tr).2.2 = data := by
  rw [← Generic.Transcript.append_split p (fun _ => q) tr, Choreo.eval_bind]
  simp only [hFirst, hNext]

private theorem drawVector_data (n : ℕ) (data : O.Data) (tr : OracleTranscript (drawSpec n)) :
    ((drawVector O n ()).eval data tr).2.2 = data := by
  cases n with
  | zero => rfl
  | succ n => obtain ⟨_, _⟩ := tr; rfl

private theorem bigintPrepare_data {Prepared : Type} (prepare : List F128 → F128 → Option Prepared)
    (n : Option ℕ) (data : O.Data) (tr : OracleTranscript (bigintSpec n)) :
    ((bigintPrepare O prepare n ()).eval data tr).2.2 = data := by
  cases n with
  | none => rfl
  | some n =>
    dsimp only [bigintPrepare, Choreo.withInputOracles]
    refine bind_data (first := drawVector O n ()) (drawVector_data n data) ?_
    rintro record ⟨increment, _⟩
    rfl

/-- The product messages and column draws leave the underlying tables unchanged. -/
private theorem productRounds_data (present : Bool) (count : ℕ → O.Data → F128)
    (offset : ℕ) (shape : List ℕ) (data : O.Data) (tr : OracleTranscript (productRoundsSpec shape)) :
    ((productRounds O present count offset shape ()).eval data tr).2.2 = data := by
  induction shape generalizing offset with
  | nil => rfl
  | cons reads rest ih =>
    rcases tr with ⟨advice, tr⟩
    dsimp only [productRounds, Choreo.withInputOracles]
    erw [Choreo.eval.eq_3, Choreo.eval_check]
    refine bind_data (first := drawVector O reads ()) (drawVector_data reads data) ?_
    intro coefficients t
    refine bind_data (first := productRounds O present count (offset + 1) rest ())
      (ih (offset + 1)) ?_
    intros
    rfl

/-- Every accepting transcript returns an output and data satisfying the given predicate. -/
private def Ensures {Y : Type} {p : OracleProtocolSpec}
    (script : Choreo .oracle (.base O) O Unit Unit Y p)
    (data : O.Data) (post : Y → O.Data → Prop) : Prop :=
  ∀ tr, (∀ check ∈ (script.eval data tr).1, check.holds = true) →
    post (script.eval data tr).2.1 (script.eval data tr).2.2

/-- A prefix that preserves the tables may add checks but cannot bypass the final check. -/
private theorem bind_ensures {X Y : Type} {p q : OracleProtocolSpec}
    {first : Choreo .oracle (.base O) O Unit Unit X p}
    {next : X → Choreo .oracle (.base O) O Unit Unit Y q}
    {data : O.Data} {post : Y → O.Data → Prop}
    (hFirst : ∀ t, (first.eval data t).2.2 = data)
    (hNext : ∀ x, Ensures (next x) data post) :
    Ensures (first.bind next) data post := by
  intro tr checks
  rw [← Generic.Transcript.append_split p (fun _ => q) tr, Choreo.eval_bind] at checks ⊢
  simp only [hFirst, List.forall_mem_append] at checks ⊢
  exact hNext _ _ checks.2

/-- The crossing and Xbigint draws and the product rounds preserve the batch output and tables.
The final check compares the aggregate count whenever M is absent. -/
private theorem afterBatch_result (out : host.Output) (data : oracles.bundle.Data) :
    Ensures (host.afterBatch out) data fun result tables =>
      result.output = out ∧ tables = data ∧
        (host.registered.integer = none →
          host.otherCounts result.output result.outcome = host.advice result.output) := by
  unfold afterBatch
  refine bind_ensures (first := drawVector oracles.bundle host.families.crossingCount ())
    (drawVector_data _ data) ?_
  intro betas
  refine bind_ensures (first := bigintPrepare oracles.bundle (host.prepareBigint out)
    host.registered.bigintDrawCount ()) (bigintPrepare_data _ _ data) ?_
  intro bigint
  refine bind_ensures (first := productRounds oracles.bundle host.advicePresent
    (fun index tables => (host.honestCounts out tables).getD index 0) 0 host.productShape ())
    (productRounds_data _ _ _ _ data) ?_
  intro outcome tr checks
  refine ⟨rfl, rfl, fun absent => ?_⟩
  have h : host.registered.integer.isSome = true ∨ host.otherCounts out outcome = host.advice out :=
    of_decide_eq_true (checks _ List.mem_cons_self)
  exact h.resolve_left (by simp [absent])

/-- **The phase after the batch keeps a true output.** It outputs the batch output unchanged, so
from a false one no run outputs a true one. -/
theorem afterBatch_rbrSoundness :
    (Choreo.oracleVerifier host.afterBatch).rbrSoundness host.outputClaims
      {result | (result.1.output, result.2) ∈ host.outputClaims}
      host.afterBatchRoundError := by
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨out, data⟩ bad =>
    staticTree fun tr ha => bad ?_
  rw [Choreo.oracleVerifier_validAcceptance_iff] at ha
  obtain ⟨outEq, tablesEq, _⟩ := host.afterBatch_result out data tr ha.1
  have accepted := ha.2
  change (((host.afterBatch out).eval data tr).2.1.output,
    ((host.afterBatch out).eval data tr).2.2) ∈ host.outputClaims at accepted
  rwa [outEq, tablesEq] at accepted

/-- Projecting the record inputs recovers all registrations and every draw and reported
weight in order. In particular a store-only input uses the first draw, with no load placeholder. -/
theorem crossingInputs_order (after : host.AfterBatch) :
    (host.crossingInputs after.output after.betas).map CrossingInput.crossing =
      host.registered.crossings ∧
    (host.crossingInputs after.output after.betas).map
        (fun input => (input.traceScale, input.pushedTrace)) =
      (List.ofFn after.betas).zip (host.registered.crossingWeights (List.ofFn after.output.values)) ∧
    (host.crossingInputs after.output after.betas).length = host.families.crossingCount := by
  have h : ((List.ofFn after.betas).zip
      (host.registered.crossingWeights (List.ofFn after.output.values))).length =
      host.registered.crossings.length := by
    rw [List.length_zip, List.length_ofFn, host.registered.crossingWeights_length,
      host.registered.crossings_length, min_self]
  simp only [crossingInputs, List.map_map, List.length_map]
  exact ⟨List.map_fst_zip h.ge, List.map_snd_zip h.le, by
    rw [List.length_zip, h, min_self, host.registered.crossings_length]⟩

/-- Every attached RAM gather comes from its registration, with the common slot coefficient. -/
theorem crossingPrefix_ram (after : host.AfterBatch) :
    (host.crossingPrefix after).map (fun e => (e.ram, e.alpha)) =
      host.registered.ram.map (fun g => (g, host.scalarAlpha after.output.linked.statement)) := by
  have h := (host.crossingInputs_order after).1
  unfold Join.Registered.ram
  rw [← h]
  simp only [crossingPrefix, crossingInputs, List.map_map]
  rfl

/-- Restricting the scaled trace to a live rank applies exactly the record member's one
coefficient. This identity also covers a zero draw and all padding ranks. -/
theorem CrossingInput.traceScale_once {B : OracleBundle} (input : CrossingInput B) (rank : ℕ) :
    input.traceScale * input.traceWeight rank =
      (if rank < input.crossing.table.live then
        ∑ b : Fin (2 ^ wordBits), cubeWeight input.bitPoint b.val * input.scaled.weight rank b.val
      else 0) ∧
    input.traceScale * input.pushedTrace = input.scaled.value := by
  refine ⟨?_, rfl⟩
  unfold CrossingInput.traceWeight CrossingInput.scaled
  split
  · rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun _ _ => mul_left_comm _ _ _
  · exact mul_zero _

/-- The slot coefficient applies once to each of the two old-word terms. The trace scale
cannot erase the RAM terms, even if it vanishes. -/
theorem CrossingInput.pushed_lanes {B : OracleBundle} (input : CrossingInput B) (rank : ℕ) :
    input.pushed rank 0 0 = input.lane 0 rank ∧
    input.pushed rank 0 1 = input.lane 1 rank ∧
    (∀ port offset, port ≠ 0 → input.pushed rank port offset = 0) ∧
    (∀ offset, 2 ≤ offset → input.pushed rank 0 offset = 0) := by
  refine ⟨by simp [CrossingInput.pushed], by simp [CrossingInput.pushed], ?_, ?_⟩
  · intro port offset hp
    simp [CrossingInput.pushed, hp]
  · intro offset ho
    simp [CrossingInput.pushed, show offset ≠ 0 by omega, show offset ≠ 1 by omega]

/-- Restricting the actual RAM products in prefix order gives exactly the two inputs of
the crossing's memory read, before its live selector. -/
theorem CrossingInput.pushed_reads {B : OracleBundle} {logT : ℕ} (input : CrossingInput B)
    (point : Fin logT → F128) (rank : ℕ) :
    ((input.toPrefix point).ram.products.map fun p =>
      (input.toPrefix point).alpha * ∑ b : Fin (2 ^ wordBits),
        cubeWeight input.bitPoint b.val * p.weight rank b.val) =
      [input.pushed rank 0 0, input.pushed rank 0 1] := by
  rw [(input.pushed_lanes rank).1, (input.pushed_lanes rank).2.1]
  rfl

/-- A zero draw leaves both RAM lanes unchanged and annihilates both attached trace terms. -/
theorem CrossingInput.zero_scale {B : OracleBundle} (input : CrossingInput B) :
    let zero := { input with traceScale := 0 }
    zero.pushed = input.pushed ∧ zero.scaled.weight = (fun _ _ => 0) ∧ zero.scaled.value = 0 := by
  refine ⟨rfl, ?_, ?_⟩ <;> simp [CrossingInput.scaled]

/-- Before scaling, the reported value of every occupied family in a true output is the
actual push of its registered weight. This statement still has content for a zero draw. -/
theorem crossingInputs_honest (after : host.AfterBatch) (data : oracles.bundle.Data)
    (hOutput : (after.output, data) ∈ host.outputClaims) :
    ∀ input ∈ host.crossingInputs after.output after.betas,
      input.pushedTrace = multilinearAt (host.cyclePoint after.output)
        (Join.atBit admitted.logT input.bitPoint (input.crossing.table.push input.crossing.weight)) := by
  have values := host.output_values after.output data hOutput
  obtain ⟨hc, hp, -⟩ := host.crossingInputs_order after
  have reported := congrArg (List.map Prod.snd) hp
  have bound : (host.registered.crossingWeights (List.ofFn after.output.values)).length ≤
      (List.ofFn after.betas).length := by
    simp only [host.registered.crossingWeights_length, List.length_ofFn,
      host.registered.crossings_length, le_refl]
  rw [List.map_map, List.map_snd_zip bound, values, host.registered.crossingWeights_honest,
    ← hc, List.map_map] at reported
  intro input hi
  have bit : input.bitPoint = host.bitPoint after.output := by
    obtain ⟨_, _, rfl⟩ := List.mem_map.mp hi
    rfl
  rw [bit]
  exact List.map_inj_left.mp reported input hi

/-- Linearity of the actual cycle push for any scale. No division by the draw is needed. -/
theorem CrossingInput.attached_of_push {B : OracleBundle} {logT : ℕ} (input : CrossingInput B)
    (point : Fin logT → F128)
    (h : input.pushedTrace = multilinearAt point
      (Join.atBit logT input.bitPoint (input.crossing.table.push input.crossing.weight))) :
    (input.toPrefix point).Attached := by
  change input.traceScale * input.pushedTrace = multilinearAt point
    (Join.atBit logT input.bitPoint (input.crossing.table.push
      (fun r b => input.traceScale * input.crossing.weight r b)))
  rw [h]
  unfold multilinearAt
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun cycle _ => ?_
  rw [mul_left_comm]
  unfold Join.atBit
  rw [Finset.mul_sum]
  refine congrArg (_ * ·) (Finset.sum_congr rfl fun b _ => ?_)
  rw [mul_left_comm]
  unfold VirtualOperands.RecordTable.push
  rw [Finset.mul_sum]
  refine congrArg (_ * ·) (Finset.sum_congr rfl fun r _ => ?_)
  split <;> simp

/-- A true output attaches a true pair to each occupied family's port prefix. -/
theorem crossingPrefix_attached (after : host.AfterBatch) (data : oracles.bundle.Data)
    (hOutput : (after.output, data) ∈ host.outputClaims) :
    ∀ entry ∈ host.crossingPrefix after, entry.Attached := by
  intro entry h
  obtain ⟨input, hi, rfl⟩ := List.mem_map.mp h
  exact input.attached_of_push _ (host.crossingInputs_honest after data hOutput input hi)

/-- **Without M, no accepted run leaves an advice coverage mismatch.** This is round-by-round
soundness from the empty input language, so every input counts as false, to the outputs without M
whose product counts violate the coverage equation, with error zero. The verifier's coverage check
does this work: without it, a prover that sends a count of one where the coverage equation needs
zero would be accepted.

This stage checks only the sum. It does not claim that each count is honest: with Advice zero,
two products whose honest counts are $0, 0$ pass with counts $1, 1$. Rust authenticates each count
later, in `crates/binary-jolt-verifier/src/bitz/bridge/coverage/gf.rs::RegisteredProduct::prepare`.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
theorem afterBatch_coverage :
    (Choreo.oracleVerifier host.afterBatch).rbrSoundness ∅
      {result | host.registered.integer = none ∧
        host.otherCounts result.1.output result.1.outcome ≠ host.advice result.1.output}
      host.afterBatchRoundError := by
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨out, data⟩ _ =>
    staticTree fun tr ha => ?_
  rw [Choreo.oracleVerifier_validAcceptance_iff] at ha
  exact ha.2.2 ((host.afterBatch_result out data tr ha.1).2.2 ha.2.1)

end JoinHost

/-- One count per binary product. -/
theorem ProductOutcome.counts_length :
    {shape : List ℕ} → (outcome : ProductOutcome shape) → outcome.counts.length = shape.length
  | [], _ => rfl
  | _ :: _, outcome => congrArg Nat.succ (ProductOutcome.counts_length outcome.2)

/-- **The coverage count enters Xbigint's record input.** With one class, pushed coefficients zero
and coverage coefficient one, changing the coverage count from zero to one changes the record
input from zero to one. -/
example {logT : ℕ} (entry : Join.BigintClass) (weights : List (VirtualOperands.Weight F128))
    (pushed : List F128) (inc : F128) (bitPoint : Fin wordBits → F128)
    (cyclePoint : Fin logT → F128) (rest : List F128) :
    (bigintRecords bitPoint cyclePoint weights ⟨pushed, inc, [0]⟩ [0, 0] 1 0 (1 :: rest)
        [entry]).map (·.input) = [0] ∧
      (bigintRecords bitPoint cyclePoint weights ⟨pushed, inc, [1]⟩ [0, 0] 1 0 (1 :: rest)
        [entry]).map (·.input) = [1] := by
  simp [bigintRecords]

/-- **The crossing contract constrains the attached pair.** The reviewer's counterexample:
`crossingClaims` sat only in the output language of `afterBatch_rbrSoundness`, which a true input
already forces, so that theorem stayed true with `False` in its place. The contract now sits in
the input of `reduce.ports`, which consumes the attached pair. It holds for the honest zero pair,
so `False` in its place would reject an honest run, and it rejects a forged value one on a zero
weight. -/
example {B : OracleBundle} {logT : ℕ} (ram : Router.Slots.Virtual.RoutedGather B) (alpha : F128)
    (table : VirtualOperands.RecordTable) (bitPoint : Fin wordBits → F128)
    (cyclePoint : Fin logT → F128) :
    (⟨ram, alpha, table, ⟨fun _ _ => 0, 0⟩, bitPoint, cyclePoint⟩ :
        JoinHost.CrossingPrefix B logT).Attached ∧
      ¬ (⟨ram, alpha, table, ⟨fun _ _ => 0, 1⟩, bitPoint, cyclePoint⟩ :
        JoinHost.CrossingPrefix B logT).Attached := by
  simp [JoinHost.CrossingPrefix.Attached, Join.atBit, VirtualOperands.RecordTable.push,
    multilinearAt]

/-! ### The host with M -/

namespace MJoin

variable {view : BridgeView O} (host : MJoin view)

/-- M joins, so the host with M hosts the joined member. -/
theorem joins : host.registered.joins = true := by
  rw [Join.Registered.joins, Join.Registered.joinProviders, host.integer_eq]
  rfl

/-- **The record obligation of a true output.** For a true output of the batch with the join, if
the committed pointers name the registered cycles, the Advice opening and the other counts with
the product counts are true at $r_3$, the coverage identity holds, the digits are
one-hot and the gather weights vanish off the live records, then record preparation receives a
true input at the output's points. -/
theorem mInput_record (output : host.toJoinHost.Output) (data : O.Data)
    (outcome : ProductOutcome host.toJoinHost.productShape)
    (hOutput : (output, data) ∈ host.toJoinHost.outputClaims)
    (hPointers : PointersAgree view data host.pointer)
    (hAdvice : host.toJoinHost.advice output =
      multilinearAt (host.toJoinHost.cyclePoint output) (view.adviceTable data))
    (hOther : host.toJoinHost.otherCounts output outcome =
      multilinearAt (host.toJoinHost.cyclePoint output) (view.otherCountTable data))
    (hCoverage : ∀ cycle, liveCountTable view data cycle + view.otherCountTable data cycle =
      view.adviceTable data cycle)
    (hOneHot : view.pointer.OneHot view.live data)
    (hLive : ∀ source, WeightsOnLive view.live (host.weights source)) :
    (host.mInput output outcome, data) ∈
      recordTraceLanguage view host.weights (host.toJoinHost.bitPoint output)
        (host.toJoinHost.cyclePoint output) (readPlan view).get := by
  unfold mInput
  have values := host.toJoinHost.output_values output data hOutput
  unfold Join.Registered.honestOutputs Join.Registered.joinProviders at values
  erw [host.integer_eq, List.flatMap_cons] at values
  rw [values]
  exact (mRecordInput_honest view host.weights host.coverage.gatherValues host.pointer
    _ data _ _ _ _ hPointers).mpr ⟨hAdvice, hOther, hCoverage, hOneHot, hLive⟩

open private configured_tree from BinaryJoltQed.Piop.Integer.Bridge.Proofs.CycleResidual

open MvPolynomial in
/-- A failed pointer or coverage identity gives a nonzero polynomial on the cycle draws.
The residuals at a true output force it to vanish there. -/
private theorem failed_identity (c : PointerCertificateView view) (data : O.Data)
    (h : ¬ (view.pointer.OneHot view.live data ∧ ParityCoverage view data)) :
    ∃ p : MvPolynomial (Fin view.logT) F128, (∀ i, p.degreeOf i ≤ 5) ∧ p ≠ 0 ∧
      ∀ out, host.residualsAt c out data → eval (host.toJoinHost.cyclePoint out) p = 0 := by
  by_cases hot : view.pointer.OneHot view.live data
  · let p := tableExtension (liveCountTable view data) +
      tableExtension (view.otherCountTable data) - tableExtension (view.adviceTable data)
    refine ⟨p, fun i => ?_, ?_, fun out ho => ?_⟩
    · refine (degreeOf_sub_le i _ _).trans (max_le ?_ ((degreeOf_tableExtension _ _).trans
        (by decide)))
      exact (degreeOf_add_le i _ _).trans ((max_le (degreeOf_tableExtension _ _)
        (degreeOf_tableExtension _ _)).trans (by decide))
    · intro hz
      refine h ⟨hot, fun i => ?_⟩
      have he := congrArg (eval (bitVertex i)) hz
      simpa only [p, map_sub, map_add, map_zero, eval_tableExtension_vertex, sub_eq_zero] using he
    · simpa only [p, map_sub, map_add, eval_tableExtension, sub_eq_zero] using ho.2
  · rw [← (CertificateProofs.pointer_identities_iff view c data).1] at hot
    unfold PointerCertified at hot
    push Not at hot
    obtain ⟨x, m, r, hbad⟩ := hot
    obtain ⟨p, hd, he⟩ := ((CertificateProofs.pointer_residual_degrees view c data).2 r).1 m
    refine ⟨p, fun i => (hd i).trans (by decide), ?_, fun out ho => (he _).trans (ho.1 m r)⟩
    intro hz
    exact hbad ((he x).symm.trans (by rw [hz, map_zero]))

/-- The configured batch carries the pointer and coverage residuals to its cycle point.
A failed identity costs at most the existing per-round degree bound. -/
private theorem batch_carries (certificate : PointerCertificateView view) (linkError : ℝ≥0∞)
    (carried : (Fin 17 → F128) → O.Data → Prop)
    (hContract : host.toJoinHost.withJoin.OutputContract)
    (hTerminal : (host.toJoinHost.withJoin.batch.withHosted view.admitted none).TerminalAgrees)
    (hLink : LinkPhaseSound linkError host.phase host.toJoinHost.withJoin.toNativeConfiguration
      none) :
    let batch := host.toJoinHost.withJoin.toNativeConfiguration
    (Choreo.oracleVerifier
      (configuredProtocol view.admitted host.phase batch none)).rbrSoundness
      {input | input ∈ configuredInputLanguage host.phase batch none ∧
        carried (host.native.view input.1).slotPoint input.2 ∧
        view.pointer.OneHot view.live input.2 ∧ ParityCoverage view input.2}
      {output | output ∈ configuredOutputLanguage batch none ∧
        carried (batch.batch.outputSlotPoint output.1) output.2 ∧
        host.residualsAt certificate output.1.1 output.2}
      (configuredRoundError view.admitted.logT linkError host.phase
        (batch.batch.withHosted view.admitted none).count
        (batch.batch.withHosted view.admitted none).Opening) := by
  intro batch
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨stmt, data⟩ hx => ?_
  by_cases h : (stmt, data) ∈ configuredInputLanguage host.phase batch none ∧
      carried (host.native.view stmt).slotPoint data
  · apply Classical.choice
    obtain ⟨p, hd, hp, kill⟩ := host.failed_identity certificate data (fun he => hx ⟨h.1, h.2, he⟩)
    constructor
    refine (configured_tree batch stmt data linkError hContract p hd hp).weaken (fun h => h) ?_
    intro tr ha
    rw [Choreo.oracleVerifier_validAcceptance_iff] at ha
    intro result same
    refine kill result.1.1 ?_
    rw [← same]
    exact ha.2.2.2
  · let empty : Empty → (Fin 17 → F128) → O.Data → Fin (2 ^ view.logT) → F128 := Empty.elim
    have hs := configured_carries_deferred_claims view.admitted (cycleOracles view)
      host.Statement host.phase batch none linkError empty carried hTerminal hContract hLink
    have bad : (stmt, data) ∉ configuredCarriedInputLanguage host.phase batch none empty carried :=
      fun hi => h ⟨hi.1, hi.2.1⟩
    refine (soundnessTree hs bad).weaken (fun hh => hh) ?_
    intro tr ha
    rw [Choreo.oracleVerifier_validAcceptance_iff] at ha ⊢
    exact ⟨ha.1, ha.2.1, ha.2.2.1, fun i => i.elim⟩

/-- **The checked batch with M carries the pointers.** Assume the native output keeps the shared
points, the batch's terminal values read its members, and the link phase reduces the family claims
or there is none. M's read plan is that of its registered sources. Then the checked batch is
round-by-round sound from inputs with one-hot digits and parity coverage to outputs that carry
the pointer certificate and the coverage identity to $r_3$. The predicate `carried` keeps any
other obligations on the shared slot point. -/
theorem run_carriesPointers (certificate : PointerCertificateView view) (linkError : ℝ≥0∞)
    (carried : (Fin 17 → F128) → O.Data → Prop)
    (hContract : host.toJoinHost.withJoin.OutputContract)
    (hTerminal : (host.toJoinHost.withJoin.batch.withHosted view.admitted none).TerminalAgrees)
    (hLink : LinkPhaseSound linkError host.phase host.toJoinHost.withJoin.toNativeConfiguration
      none)
    (hFamily : host.phase = none → ∀ statement data, host.native.familyHolds statement data) :
    (Choreo.oracleVerifier (host.toJoinHost.runWith host.toJoinHost.withJoin)).rbrSoundness
      {input | input ∈ configuredInputLanguage host.phase
          host.toJoinHost.withJoin.toNativeConfiguration none ∧
        carried (host.native.view input.1).slotPoint input.2 ∧
        view.pointer.OneHot view.live input.2 ∧ ParityCoverage view input.2}
      {output | output ∈ configuredOutputLanguage
          host.toJoinHost.withJoin.toNativeConfiguration none ∧
        carried (host.toJoinHost.withJoin.batch.outputSlotPoint output.1) output.2 ∧
        host.residualsAt certificate (host.toJoinHost.withJoin.result output.1) output.2}
      (host.toJoinHost.runRoundError linkError host.toJoinHost.withJoin) := by
  exact host.toJoinHost.runWith_sound host.toJoinHost.withJoin linkError
    (host.batch_carries certificate linkError carried hContract hTerminal hLink)

/-- **Record preparation's coverage check passes at every count list with the true aggregate.** At
a true output whose residuals hold, if the Advice opening is $\mathrm{Advice}(r_3)$, then for
every product count list the prover sent whose other counts are the other-count table at $r_3$,
the live records' digit products plus the other counts equal the Advice opening, so the check
passes with the true M count. The counts need not be the honest ones.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage` -/
theorem mInput_coverage (certificate : PointerCertificateView view)
    (output : host.toJoinHost.Output) (data : O.Data)
    (outcome : ProductOutcome host.toJoinHost.productShape)
    (hOutput : (output, data) ∈ host.toJoinHost.outputClaims)
    (hResiduals : host.residualsAt certificate output data)
    (hAdvice : host.toJoinHost.advice output =
      multilinearAt (host.toJoinHost.cyclePoint output) (view.adviceTable data))
    (hOther : host.toJoinHost.otherCounts output outcome =
      multilinearAt (host.toJoinHost.cyclePoint output) (view.otherCountTable data)) :
    (∑ record : Fin (2 ^ view.logRecords), if (record : ℕ) < view.live then
        digitProduct certificate data (host.toJoinHost.cyclePoint output) record else 0) +
      (host.mInput output outcome).otherCounts = (host.mInput output outcome).advice := by
  rw [← CertificateProofs.count_eq certificate data]
  exact (congrArg (_ + ·) hOther).trans (hResiduals.2.trans hAdvice.symm)

/-- **An M-only host rejects the M count one when nothing else covers it.** With no binary
product, no Xbigint, no port flag family and a zero Advice opening, the other counts are zero, so
record preparation's coverage check fails for the M count one. Rust raises
`StageClaimSumcheckFailed` for `router.cycles` before it absorbs that count.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage` -/
example (output : host.toJoinHost.Output)
    (outcome : ProductOutcome host.toJoinHost.productShape)
    (hProducts : host.registered.products = []) (hBigint : host.registered.bigint = none)
    (hFlags : portFlagsOf host.phase = 0) (hAdvice : host.toJoinHost.advice output = 0) :
    1 + (host.mInput output outcome).otherCounts ≠ (host.mInput output outcome).advice := by
  have : IsEmpty (Fin (portFlagsOf host.phase)) := by rw [hFlags]; infer_instance
  have hCounts : outcome.counts = [] := by
    apply List.eq_nil_of_length_eq_zero
    rw [ProductOutcome.counts_length]
    simp [JoinHost.productShape, hProducts]
  simp [MJoin.mInput, mRecordInput, JoinHost.otherCounts, Join.Registered.classCounts,
    Join.Registered.bigintCycle, hBigint, hCounts, hAdvice]

end MJoin

end BinaryJoltQed.Piop.Integer.Bridge
