import BinaryJoltQed.Constraints.Run.Defs.Tables.Epoch1
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Slots
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Links
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.Native
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.SlotTransfer
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Composition
import BinaryJoltQed.Piop.Router.Slots.Proofs.Interpolation
import BinaryJoltQed.Piop.Router.Slots.Proofs.Virtual.Security
import BinaryJoltQed.Records.PublicTiles.Proofs.Rank

/-!
# Honest execution of the placed slot batch

The evaluator fixes the number of gathers on every transcript. The outer report and
the sum of the registered residuals give the slot input. Interpolation uses the same
live rows in the routed witness and the fold tables, including the store increments.
The epoch-1 machine checks the reconstructed record at each decoded cycle. The
selected bytecode row and its relative address determine both key fields.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.Native

open Interactive Interaction OracleComp Verifier Verifier.Transcript
open VirtualOperands (ExitShape)
open Router.Cycles (ConfiguredOracles)
open Reduce.Cycles (TableView)

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

section Configured

open Router.Slots.Virtual PFunctor

variable {bundle : OracleBundle} {domain : Router.Slots.TraceDomain}

open Sumcheck
open Router.Slots (slotsShape routerSlotsProtocolSpec)
open Hosted (boundedInput prefixHeadPolynomial prefixTailPolynomial pointOfChallenges
  prefixHeadProtocolSpec prefixTailProtocolSpec)
open Integer.Bridge (wordBits)
open private Integer.Bridge.SlotProofs.scheduled from
  BinaryJoltQed.Piop.Integer.Bridge.Proofs.SlotTransfer
open private Configured.LinkProof.native_keeps from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Slots

-- Splitting the two dependent schedules exposes all seventeen rounds.
set_option maxHeartbeats 600000 in
/-- The prefix reads both the exit claim and the port vector between the schedules.
The two loops preserve the original oracle data across those messages. -/
private theorem prefix_data (native : Hosted.NativePart bundle slotsShape)
    (logT : ℕ) (gs : List (RoutedGather bundle)) (exit : ExitShape)
    (claims : Weights) (data : bundle.Data) (tr : OracleTranscript (prefixProtocolSpec exit)) :
    ((prefixProtocol native logT gs exit claims).eval data tr).2.2 = data := by
  let tail := FreeM.append (prefixTailProtocolSpec slotsShape wordBits) fun _ => valuesSpec
  let messages := OracleProtocolSpec.message F128 fun _ =>
    OracleProtocolSpec.message (Fin exit.fieldCount → F128) fun _ => tail
  let body := FreeM.append (prefixHeadProtocolSpec slotsShape [jointShape] wordBits)
    fun _ => messages
  rw [← Generic.Transcript.append_split (Batching.combineClaimsProtocolSpec Weights)
    (fun _ => body) tr]
  generalize Generic.Transcript.split _ _ tr = parts
  rcases parts with ⟨⟨w, ⟨⟩⟩, rest⟩
  rw [← Generic.Transcript.append_split (prefixHeadProtocolSpec slotsShape [jointShape] wordBits)
    (fun _ => messages) rest]
  generalize Generic.Transcript.split _ _ rest = parts
  rcases parts with ⟨head, val, fields, rest⟩
  rw [← Generic.Transcript.append_split (prefixTailProtocolSpec slotsShape wordBits)
    (fun _ => valuesSpec) rest]
  generalize Generic.Transcript.split _ _ rest = parts
  rcases parts with ⟨tailTr, values, ⟨⟩⟩
  obtain ⟨_, _, xs, hh⟩ := Integer.Bridge.SlotProofs.scheduled (w ⬝ᵥ claims) [] head
  obtain ⟨_, _, _, ht⟩ := Integer.Bridge.SlotProofs.scheduled val [] tailTr
  obtain ⟨_, h₁⟩ := hh bundle data (fun d => boundedInput _
    (prefixHeadPolynomial native (jointMembers logT gs) wordBits w d))
  obtain ⟨_, h₂⟩ := ht bundle data (fun d => boundedInput _
    (prefixTailPolynomial native [jointShape] wordBits w (pointOfChallenges wordBits xs) d))
  unfold prefixProtocol
  erw [Choreo.eval_bind, Batching.eval_combineClaims]
  dsimp only [CoreDefinitions.independentGenerator]
  erw [Choreo.eval_check, Choreo.eval_bind, h₁]
  dsimp only [Choreo.withInputOracles]
  conv_lhs => erw [Choreo.eval.eq_3, Choreo.eval.eq_3, Choreo.eval_bind, h₂]
  rfl

private theorem eval_bind_output {X Y : Type} {p : OracleProtocolSpec}
    (first : Choreo .oracle (.base bundle) bundle Unit Unit X p)
    {last : Choreo.OracleScript X bundle Y bundle OracleProtocolSpec.done Unit Unit}
    (post : Y → Prop) (data : bundle.Data)
    (tr : OracleTranscript (FreeM.append p fun _ => OracleProtocolSpec.done))
    (kept : ∀ t, (first.eval data t).2.2 = data)
    (output : ∀ x t, ((last x).eval data t).2.2 = data ∧ post ((last x).eval data t).2.1) :
    ((first.bind last).eval data tr).2.2 = data ∧ post ((first.bind last).eval data tr).2.1 := by
  rw [← Generic.Transcript.append_split p (fun _ => OracleProtocolSpec.done) tr, Choreo.eval_bind]
  simp only [kept]
  exact output _ _

private theorem ensures_draw {Y : Type} {p : OracleProtocolSpec}
    {next : (Fin 2 → F128) → Choreo .oracle (.base bundle) bundle Unit Unit Y p}
    {post : Y → Prop} (branches : ∀ c, Integer.FullFront.Ensures (next c) post) :
    Integer.FullFront.Ensures (Choreo.challenge (Fin 2 → F128) next) post := by
  rintro data ⟨c, rest⟩
  exact branches c data rest

private theorem claim_of_ensures {Y : Type} {p : OracleProtocolSpec}
    (script : Choreo .oracle (.base bundle) bundle Unit Unit Y p)
    (post : Y → Prop) (data : bundle.Data) (tr : OracleTranscript p)
    (h : Integer.FullFront.Ensures script post) :
    (script.evalClaim data tr).2 = data ∧ post (script.evalClaim data tr).1 :=
  h data tr

-- Project the result while the transcript specification is still a variable.
private theorem ensures_return {X Y : Type} {p : OracleProtocolSpec}
    (first : Choreo .oracle (.base bundle) bundle Unit Unit X p)
    {last : Choreo.OracleScript X bundle Y bundle OracleProtocolSpec.done Unit Unit}
    (post : Y → Prop)
    (kept : ∀ (d : bundle.Data) (t : OracleTranscript p), (first.eval d t).2.2 = d)
    (output : ∀ x, Integer.FullFront.Ensures (last x) post) :
    Integer.FullFront.Ensures (first.bind last) post := by
  intro data tr
  exact eval_bind_output first (last := last) post data tr (kept data) fun x => output x data

private theorem ensures_native {p : OracleProtocolSpec} {name : String} {flag : Bool}
    (input : Router.Slots.Input domain)
    (first : Choreo .oracle (.base bundle) bundle Unit Unit (Router.Slots.Output domain) p)
    {last : Hosted.Step bundle (Router.Slots.Output domain) (Router.Slots.Output domain)
      OracleProtocolSpec.done}
    (post : Router.Slots.Output domain → Prop)
    (kept : ∀ (d : bundle.Data) (t : OracleTranscript p), ∃ out : Router.Slots.Output domain,
      out.input = input ∧ (first.eval d t).2 = (out, d))
    (output : ∀ x, Integer.FullFront.Ensures (last x) post) :
    Integer.FullFront.Ensures (Choreo.check name flag (first.bind last)) post := by
  have same (d : bundle.Data) (t : OracleTranscript p) : (first.eval d t).2.2 = d := by
    obtain ⟨_, _, result⟩ := kept d t
    rw [result]
  intro data tr
  simp only [Choreo.eval_check]
  exact ensures_return first (last := last) post same output data tr

-- Specialize the two dependent protocol specifications in separate kernel checks.
set_option maxRecDepth 32768 in
set_option maxHeartbeats 1200000 in
private theorem ensures_slots_nil (routing : Router.Slots.NativeRouting domain bundle)
    (exit : ExitShape) (input : Router.Slots.Input domain) :
    Integer.FullFront.Ensures (configuredProtocol domain routing exit [] input)
      (Counted (domain := domain) (bundle := bundle) (exit := exit) []) := by
  dsimp only [configuredProtocol, nilProtocol]
  refine ensures_native (p := routerSlotsProtocolSpec) input
    (Router.Slots.nativeProtocol domain routing input)
    (Counted (domain := domain) (bundle := bundle) (exit := exit) [])
    (Configured.LinkProof.native_keeps routing input) ?_
  rintro out data ⟨⟩
  exact ⟨rfl, counted_nil out⟩

set_option maxRecDepth 32768 in
set_option maxHeartbeats 1200000 in
private theorem ensures_slots_cons (routing : Router.Slots.NativeRouting domain bundle)
    (exit : ExitShape) (g : RoutedGather bundle) (gs : List (RoutedGather bundle))
    (input : Router.Slots.Input domain) :
    Integer.FullFront.Ensures (configuredProtocol domain routing exit (g :: gs) input)
      (Counted (domain := domain) (exit := exit) (g :: gs)) := by
  dsimp only [configuredProtocol, batchProtocol]
  refine ensures_draw (p := FreeM.append (prefixProtocolSpec exit)
    fun _ => OracleProtocolSpec.done) ?_
  intro c
  refine ensures_return (prefixProtocol (Router.Slots.slotsNative routing input c)
    domain.logT (g :: gs) exit (prefixClaims input c (g :: gs)))
    (Counted (domain := domain) (exit := exit) (g :: gs))
    (prefix_data (Router.Slots.slotsNative routing input c) domain.logT
      (g :: gs) exit (prefixClaims input c (g :: gs))) ?_
  rintro result data ⟨⟩
  exact ⟨rfl, counted_cons g gs input c result⟩

set_option maxRecDepth 32768 in
set_option maxHeartbeats 1200000 in
/-- The verifier retains the attached data and uses one coefficient per registered
gather, even on transcripts with a failed check. -/
theorem eval_slots (routing : Router.Slots.NativeRouting domain bundle) (exit : ExitShape)
    (gs : List (RoutedGather bundle)) (input : Router.Slots.Input domain) (data : bundle.Data)
    (tr : OracleTranscript (configuredProtocolSpec exit gs)) :
    ((configuredProtocol domain routing exit gs input).evalClaim data tr).2 = data ∧
      Counted (domain := domain) (exit := exit) gs
        ((configuredProtocol domain routing exit gs input).evalClaim data tr).1 := by
  refine claim_of_ensures (configuredProtocol domain routing exit gs input)
    (Counted (domain := domain) (exit := exit) gs) data tr ?_
  clear tr data
  cases gs with
  | nil => exact ensures_slots_nil routing exit input
  | cons g gs => exact ensures_slots_cons routing exit g gs input

/-- The gather count follows from evaluation alone. -/
theorem counted_eval (routing : Router.Slots.NativeRouting domain bundle) (exit : ExitShape)
    (gs : List (RoutedGather bundle)) (input : Router.Slots.Input domain) (data : bundle.Data)
    (tr : OracleTranscript (configuredProtocolSpec exit gs)) :
    Counted (domain := domain) (exit := exit) gs
      ((configuredProtocol domain routing exit gs input).evalClaim data tr).1 :=
  (eval_slots routing exit gs input data tr).2

/-- Any supported honest run returns the exact fields of the configured batch, including
the port fields and residual when the prefix ran. -/
theorem slot_run (routing : Router.Slots.NativeRouting domain bundle) (exit : ExitShape)
    (gs : List (RoutedGather bundle)) (input : Router.Slots.Input domain) (data : bundle.Data)
    (sums : routing.SumsToClaim) (terminal : routing.FinalValueMatches)
    (shape : exitAdmitted gs exit = true)
    (truth : (input, data) ∈ configuredInputLanguage routing gs) :
    ∀ o ∈ support ((configuredProtocol domain routing exit gs input).jointRunAux () data true),
      o.2.2 = some o.2.1.1 ∧ o.2.1.1 ∈ configuredHonestOutputLanguage routing exit gs ∧
        Counted (domain := domain) (exit := exit) gs o.2.1.1.1 := by
  intro o ho
  have perfect := Reduce.Cycles.perfect_of_complete
    (configured_complete domain bundle routing exit gs sums terminal shape)
  obtain ⟨accepted, reported⟩ := perfect (input, data) () truth o ho
  refine ⟨accepted, reported, ?_⟩
  rw [Choreo.jointRunAux_claim_eq_evalClaim (configuredProtocol domain routing exit gs input)
    () data true o ho]
  exact counted_eval routing exit gs input data o.1

/-- Registration checks the sum across all providers, allowing the trace and RAM
contributions of a crossing to cancel. -/
theorem configured_input (routing : Router.Slots.NativeRouting domain bundle)
    (gs : List (RoutedGather bundle)) (input : Router.Slots.Input domain) (data : bundle.Data) :
    (input, data) ∈ configuredInputLanguage routing gs ↔
      (input, data) ∈ Router.Slots.inputLanguage routing ∧
        (gs.map fun g => g.residual domain.logT data).sum = 0 := by
  cases gs with
  | nil => simp [configuredInputLanguage]
  | cons g gs =>
    simp only [configuredInputLanguage, inputLanguage, Set.mem_ofPred_eq, registeredSum_iff]

end Configured

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {view : TableView admitted oracles.bundle} {placement : Placement view}
    {host : Integer.Bridge.JoinHost admitted oracles} (source : CycleSource host placement)

section Interpolation

open Router.Slots MvPolynomial
open Protocol (Router EvalContext)
open Protocol.Encoding (theta)
open private eval_last interpolate_fold interpolate_weight sum_weight transpose_routes
  fold_padded combine_factors control_weight remove_control sum_lanes from
  BinaryJoltQed.Piop.Router.Slots.Proofs.Interpolation

/-- The router weights and the five folds interpolate at the verifier's slot point. -/
theorem placed_terminal : source.routing.FinalValueMatches := by
  intro data st
  let routing := source.routing
  have weights (r : Router) : eval st.point (MLE' (weightCube routing st r)) =
      st.batchingCoefficient * routing.routeWeight st.input.rowPoint st.laneCoefficients st.point r := by
    simp only [MLE', Function.comp_def, weightCube, Equiv.symm_apply_apply]
    exact interpolate_weight source.routes _ _ r st.point _
  change (slotResidual routing data st).eval Fin.elim0 = _
  simp only [slotResidual, sumRouters, CPoly.CMvPolynomial.eval_add, CPoly.CMvPolynomial.eval_mul,
    eval_last, weights, interpolate_fold, mul_add, mul_assoc]
  rfl

/-- A single router's cube sum is the cycle-weighted contribution of its tensor. -/
private theorem router_contribution (input : Input ⟨admitted.logT⟩)
    (data : oracles.bundle.Data) (coeff : Fin 2 → F128) (r : Router) :
    let routing := source.routing
    let routes := source.routes
    (∑ v, routing.routeWeight input.rowPoint coeff (cubePoint v) r *
      routing.foldValue data input.cyclePoint (cubePoint v) r) =
      ∑ t, cycleWeight input.cyclePoint t * ∑ c, EvalContext.laneWeight input.rowPoint
        (coeff 0) (coeff 1) theta c.val * ∑ s, ∑ h,
          Protocol.Tables.ofBool (routes.route r.toLane c s h) *
            Constraints.Run.Epoch1.source admitted.widths (fieldTable (source.trace data))
              (source.rows data) source.native.pub source.native.configuration.zicclsm
              routes.straddleLoad r.toLane s t *
            Protocol.Tables.select admitted.widths (fieldTable (source.trace data))
              source.native.pub r.toLane h t := by
  intro routing routes
  refine (sum_weight routes input.rowPoint coeff r
    (fun v => routing.foldValue data input.cyclePoint (cubePoint v) r)).trans ?_
  rw [transpose_routes]
  refine Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun s _ =>
    Finset.sum_congr rfl fun h _ => ?_
  exact congrArg (_ * ·) (fold_padded routing data input.cyclePoint r s h)

/-- Combine the column expansion with the five transposed route sums. -/
theorem placed_initial :
    source.routing.SumsToClaim := by
  intro input data coeff truth
  let Z := source.routed data
  let w := fun c : Fin 448 => EvalContext.laneWeight input.rowPoint (coeff 0) (coeff 1) theta c.val
  let routes := source.routes
  let part := fun (r : Protocol.Tables.LaneRouter) (c : Fin 448) (t : Fin (2 ^ admitted.logT)) =>
    ∑ s, ∑ h, Protocol.Tables.ofBool (routes.route r c s h) *
      Constraints.Run.Epoch1.source admitted.widths (fieldTable (source.trace data))
        (source.rows data) source.native.pub source.native.configuration.zicclsm
        routes.straddleLoad r s t *
      Protocol.Tables.select admitted.widths (fieldTable (source.trace data)) source.native.pub r h t
  have factors : input.valueA = factorAt input (Protocol.Tables.laneA Z) ∧
      input.valueB = factorAt input (Protocol.Tables.laneB theta Z) ∧
      input.valueC = factorAt input (Protocol.Tables.laneC theta Z) := by
    simpa only [inputLanguage, Set.mem_ofPred_eq, CycleSource.routing, Prod.mk.injEq,
      outer_factor_at, Z] using truth
  have initial : slotClaim input coeff = ∑ t, cycleWeight input.cyclePoint t *
      ∑ c, w c * ∑ r, part r c t := by
    unfold slotClaim Verifier.Stages.Router.Slots.inputClaim
    simp only [Input.values, factors.1, factors.2.1, factors.2.2]
    rw [combine_factors, control_weight _ (coeff 0) (coeff 1)]
    exact remove_control input.cyclePoint w (fun c t => ∑ r, part r c t)
  rw [initial]
  simp only [sum_lanes, sumRouters, mul_add, Finset.sum_add_distrib]
  exact congrArg₂ (· + ·) (congrArg₂ (· + ·) (congrArg₂ (· + ·) (congrArg₂ (· + ·)
    (router_contribution source input data coeff .variant).symm
    (router_contribution source input data coeff .shift).symm)
    (router_contribution source input data coeff .memory).symm)
    (router_contribution source input data coeff .compare).symm)
    (router_contribution source input data coeff .branch).symm

end Interpolation

open Router.Slots.Virtual

include source in
/-- The placed layout cannot request memory fields in the branch without a prefix. -/
theorem exit_admitted : exitAdmitted host.registered.gathers host.exit = true := by
  by_cases h : host.registered.gathers = []
  · have zero := source.empty h
    cases hm : host.exit.memory
    · simp [exitAdmitted, hm]
    · simp [ExitShape.fieldCount, hm] at zero
  · simp [exitAdmitted, h]

section Outer

open Hosted

/-- The outer report fixes the three native numbers, even when a sparse member sets
a longer window. Only the joint value of the registered gathers remains to check. -/
theorem slots_of_outer (tau : Fin (6 + admitted.logT) → F128) {shapes : List MemberShape}
    (members : HostedMembers oracles.bundle shapes)
    (result : HostOutput (outerShape admitted.logT) shapes) (data : oracles.bundle.Data)
    (reported : (result, data) ∈ hostOutputLanguage
      (routedPart (bundle := oracles.bundle) source.routed tau) members) :
    (slotInput (domain := ⟨admitted.logT⟩) (shapes := shapes) result, data) ∈
      configuredInputLanguage source.routing host.registered.gathers ↔
      (host.registered.gathers.map fun g => g.residual admitted.logT data).sum = 0 := by
  rw [configured_input]
  refine and_iff_right ?_
  let point := tailPoint (6 + admitted.logT) result.1
  let input := slotInput (domain := ⟨admitted.logT⟩) (shapes := shapes) result
  have fixed : input.outerPoint = ⟨List.ofFn point, by simp [point]⟩ := by
    apply Subtype.ext
    change List.ofFn (fun i : Fin 6 => point (Fin.castAdd admitted.logT i)) ++
      List.ofFn (fun i => point (Fin.natAdd 6 i)) = _
    rw [← List.ofFn_fin_append, Fin.append_castAdd_natAdd]
  have values : result.2.2.1 =
      (routedPart (bundle := oracles.bundle) source.routed tau).values data point := reported.1
  change (result.2.2.1 0, result.2.2.1 1, result.2.2.1 2) =
    source.routing.factorTriple input.outerPoint data
  rw [fixed, values]
  rfl

end Outer

/-- Every supported run on a true placed input accepts and recovers both the honest
port fields and the number of registered gathers. -/
theorem placed_run (input : Router.Slots.Input ⟨admitted.logT⟩) (data : oracles.bundle.Data)
    (truth : (input, data) ∈ configuredInputLanguage source.routing host.registered.gathers) :
    ∀ o ∈ support ((configuredProtocol ⟨admitted.logT⟩ source.routing host.exit
      host.registered.gathers input).jointRunAux () data true),
      o.2.2 = some o.2.1.1 ∧
        o.2.1.1 ∈ configuredHonestOutputLanguage source.routing host.exit host.registered.gathers ∧
        Counted (domain := ⟨admitted.logT⟩) (exit := host.exit) host.registered.gathers o.2.1.1.1 :=
  slot_run source.routing host.exit host.registered.gathers input data
    (placed_initial source) (placed_terminal source) (exit_admitted source) truth

/-- The honest slot batch supplies all slot-side hypotheses of the checked cycle input.
The live key comparisons concern the same output and oracle data as the continuation. -/
theorem input_of_slot_run (plan : Native oracles placement)
    (input : Router.Slots.Input ⟨admitted.logT⟩) (data : oracles.bundle.Data)
    (truth : (input, data) ∈ configuredInputLanguage plan.source.routing plan.registered.gathers) :
    ∀ o ∈ support ((configuredProtocol ⟨admitted.logT⟩ plan.source.routing plan.host.exit
      plan.registered.gathers input).jointRunAux () data true),
      o.2.2 = some o.2.1.1 ∧ (plan.KeysAgree o.2.1.1.1 o.2.1.1.2 →
        plan.registered.splits o.2.1.1.1 = true ∧
          (plan.binding.statement o.2.1.1.1, o.2.1.1.2) ∈
            Router.Cycles.configuredInputLanguage plan.host.phase
              plan.source.checkedBatch.toNativeConfiguration none) := by
  intro o ho
  obtain ⟨accepted, honest, count⟩ := placed_run plan.source input data truth o ho
  exact ⟨accepted, plan.input_of_slots o.2.1.1.1 o.2.1.1.2 honest count⟩

section Keys

open Protocol Reduce.Ports
open Constraints.Run.Epoch1 (CrossingRow StraddleRecordsHold reconstruct records)
open private relative_address from BinaryJoltQed.Piop.Composition.Proofs.Honest.Links

/-- The public class used by the key claim is the class in the live row list. -/
private theorem live_row {family : Straddle.Family} (table : Straddle.Table family)
    (i : ℕ) (hi : i < table.census.live) :
    ∃ pair, table.pairAt i = some pair ∧ (pair, table.row i) ∈ table.live := by
  obtain ⟨⟨flag, _⟩, hit⟩ := Option.isSome_iff_exists.mp
    ((table.census.unrank_isSome_iff i).mpr hi)
  refine ⟨family.pair flag, ?_, ?_⟩
  · simp only [Straddle.Table.pairAt, hit, Option.map_some]
  · unfold Straddle.Table.live
    refine List.mem_filterMap.mpr ⟨i, List.mem_range.mpr hi, ?_⟩
    simp only [hit, Option.map_some]

/-- The machine checks each reconstructed record, including distinct rows with a
common cycle. Neither uniqueness of the pointer nor the word values enter the key. -/
private theorem row_keys (native : Memory.Bytecode.NativeConfiguration admitted)
    (trace : BitTable admitted) (rows : List CrossingRow)
    (selected : BytecodeRowSelected admitted.widths (fieldTable trace))
    (valid : StraddleRecordsHold native.configuration admitted.widths
      (fieldTable trace) rows native.pub)
    (row : CrossingRow) (mem : row ∈ rows) (j : Fin (2 ^ admitted.logT))
    (time : row.2.cycle = j.val) (b : Fin 6 → F128) :
    Tables.fetch admitted.widths (fieldTable trace) (Memory.Bytecode.straddleRowTable native) j =
        Straddle.kindCodeField row.1.kind ∧
      addressValue admitted.widths b (trace j) =
        lift (BitVec.ofNat 64 (8 * row.2.baseWord)) b + lift (BitVec.ofNat 64 row.1.offset) b := by
  obtain ⟨straddling, _, bits, embed, _, cycle⟩ := valid
  have same : bits = trace := Constraints.Run.embedded_unique embed (fun _ _ => rfl)
  subst bits
  obtain ⟨r, hr, whenAt, kind, base, offset⟩ :
      ∃ r, reconstruct trace admitted.widths native.pub rows row = some r ∧
        r.cycle = row.2.cycle ∧ r.kind = row.1.kind ∧
          r.baseWord = row.2.baseWord ∧ r.offset = row.1.offset := by
    rw [reconstruct, dite_eq_left (straddling row mem)]
    exact ⟨_, rfl, rfl, rfl, rfl, rfl⟩
  have present : r ∈ records trace admitted.widths native.pub rows :=
    List.mem_filterMap.mpr ⟨row, mem, hr⟩
  have agree := (cycle j).agrees r
    (List.mem_filter.mpr ⟨present, beq_iff_eq.mpr (whenAt.trans time)⟩)
  constructor
  · rw [← kind]
    refine (variant_fetch native trace selected j
      (Memory.Bytecode.straddleTag native.configuration)).trans ?_
    have access := agree.kind
    unfold Bytecode.BytecodeRow.accessKind at access
    unfold Memory.Bytecode.straddleTag
    rw [access]
  · rw [relative_address, ← agree.baseWord, ← agree.offset, ← base, ← offset]
    exact lift_address b r

variable (plan : Native oracles placement)

/-- The selected bytecode and the epoch-1 crossing entry on the placed sheets imply
both key equalities for any slot transcript. -/
theorem keys_of_machine (data : oracles.bundle.Data)
    (selected : BytecodeRowSelected admitted.widths (fieldTable (plan.trace data)))
    (valid : StraddleRecordsHold plan.program.configuration admitted.widths
      (fieldTable (plan.trace data)) (plan.rows data) plan.program.pub)
    (output : plan.Statement) : plan.KeysAgree output data := by
  intro family _ table b i hi j
  obtain ⟨pair, hit, mem⟩ := live_row table i hi
  have present : (pair, table.row i) ∈ plan.rows data := by
    cases family
    · exact List.mem_append_left _ mem
    · exact List.mem_append_right _ mem
  simp only [Straddle.Table.recordCode, Straddle.Table.recordAddress, hit,
    Option.map_some, Option.getD_some]
  exact row_keys plan.program (plan.trace data) (plan.rows data) selected valid
    (pair, table.row i) present j rfl b

/-- A true slot input and the two machine entries on the original sheets suffice for
the checked cycle input on every honest run. The continuation receives those sheets. -/
theorem input_of_machine_run (input : Router.Slots.Input ⟨admitted.logT⟩)
    (data : oracles.bundle.Data)
    (truth : (input, data) ∈ configuredInputLanguage plan.source.routing plan.registered.gathers)
    (selected : BytecodeRowSelected admitted.widths (fieldTable (plan.trace data)))
    (valid : StraddleRecordsHold plan.program.configuration admitted.widths
      (fieldTable (plan.trace data)) (plan.rows data) plan.program.pub) :
    ∀ o ∈ support ((configuredProtocol ⟨admitted.logT⟩ plan.source.routing plan.host.exit
      plan.registered.gathers input).jointRunAux () data true),
      o.2.2 = some o.2.1.1 ∧ o.2.1.1.2 = data ∧ plan.registered.splits o.2.1.1.1 = true ∧
        (plan.binding.statement o.2.1.1.1, data) ∈ Router.Cycles.configuredInputLanguage
          plan.host.phase plan.source.checkedBatch.toNativeConfiguration none := by
  intro o ho
  obtain ⟨accepted, checked⟩ := plan.input_of_slot_run input data truth o ho
  have kept : o.2.1.1.2 = data := by
    rw [Choreo.jointRunAux_claim_eq_evalClaim (configuredProtocol ⟨admitted.logT⟩
      plan.source.routing plan.host.exit plan.registered.gathers input) () data true o ho]
    exact (eval_slots plan.source.routing plan.host.exit plan.registered.gathers input data o.1).1
  rw [kept] at checked
  exact ⟨accepted, kept, checked (plan.keys_of_machine data selected valid _)⟩

end Keys

end BinaryJoltQed.Piop.Composition.Epoch1.Native
