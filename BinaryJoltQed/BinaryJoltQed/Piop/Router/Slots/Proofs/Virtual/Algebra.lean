import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Cube
import BinaryJoltQed.Piop.Router.Slots.Defs.Virtual
import BinaryJoltQed.Piop.Router.Slots.Proofs.Gathers
import BinaryJoltQed.Piop.VirtualOperands.Proofs.Exit

/-!
# The algebra of the epoch-1 slot prefix

The joint gather sums over the word-bit cube to the paired products, and its value is the sum of
the registered shares exactly when the residuals cancel. RAM products sum record by record. A
post-state RAM weight pairs with the old word and the increment, so it contributes to the memory
and the increment targets. The six word-bit rounds sum to $a_0$ times the native claim plus
$\alpha$ times the registered target. At the word-bit point the head splits into the native exit value and $\alpha$ times the joint gather. The remaining rounds
run on the native part alone, independent of $\alpha$. The port fields come in absorb order, and
the trace input of the cycle join is $\alpha$ times the trace part.

## Main results

* `cubeSum_bitPolynomial`, `cubeSum_jointPolynomial`, `registeredSum_iff`, `residual_ofTrace`,
  `Product.pairing_records`, `pairing_ofRam`: the joint gather and the registrations.
* `combined_target`, `head_sum`, `head_sum_of_true`: the six-round sum identity.
* `head_eval`, `tail_native`, `tail_eval`: the exit split and the continuation on native alone.
* `portExit_honest`, `trace_of_honest`: exit order and the trace input.
* `pending_alphas_length`: one copy of $\alpha$ per gather.
* `head_zero_alpha`, `honestPortFields_zero_alpha`: the case $\alpha = 0$.
* `honestPortFields_ramOnly`, `exitAdmitted_nil_ramOnly`: the RAM-only exit.
* `configuredProtocol_nil`, `configuredRoundError_nil`, `trace_none`: the empty cases.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Router.Slots.Virtual

open Interactive Interaction Sumcheck
open Integer.Bridge (wordBits cubeSum_eq_sum degreeOf_tableExtension eval_tableExtension_vertex)
open VirtualOperands (Route ExitShape PortExit RecordTable Gather Weight SourceId pair routedSum
  honestExit)
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

variable {bundle : OracleBundle}

/-! ## The joint gather -/

/-- A bit polynomial sums over the word-bit cube to the pairing of its two tables. -/
theorem cubeSum_bitPolynomial (logT : ℕ) (W S : Weight F128) :
    Hosted.cubeSum (bitPolynomial logT W S) = pair logT W S := by
  rw [cubeSum_eq_sum, bitPolynomial, pair, ← Fin.sum_univ_eq_sum_range]
  simp only [map_sum, map_mul, eval_tableExtension_vertex]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun cycle _ => ?_
  exact Fin.sum_univ_eq_sum_range (fun bit => W cycle bit * S cycle bit) 64

/-- A bit polynomial has degree at most two in each word bit. -/
theorem degreeOf_bitPolynomial_le (logT : ℕ) (W S : Weight F128) (bit : Fin wordBits) :
    (bitPolynomial logT W S).degreeOf bit ≤ 2 := by
  unfold bitPolynomial
  refine (MvPolynomial.degreeOf_sum_le _ _ _).trans (Finset.sup_le fun cycle _ => ?_)
  exact (MvPolynomial.degreeOf_mul_le _ _ _).trans
    (Nat.add_le_add (degreeOf_tableExtension _ _) (degreeOf_tableExtension _ _))

/-- Summing a list of quadratic polynomials preserves the coordinate bound. -/
private theorem degreeOf_list_sum {ι : Type} (bit : Fin wordBits) (xs : List ι)
    (f : ι → MvPolynomial (Fin wordBits) F128) (bound : ∀ x, (f x).degreeOf bit ≤ 2) :
    (xs.map f).sum.degreeOf bit ≤ 2 := by
  rw [← List.ofFn_get xs, List.map_ofFn, List.sum_ofFn]
  exact (MvPolynomial.degreeOf_sum_le _ _ _).trans (Finset.sup_le fun i _ => bound (xs.get i))

/-- The degree cut never applies to the joint summand. -/
theorem jointPolynomial_eq (logT : ℕ) (gathers : List (RoutedGather bundle))
    (data : bundle.Data) : jointPolynomial logT gathers data = jointSummand logT gathers data := by
  unfold jointPolynomial Integer.Bridge.boundedPolynomial
  refine ite_eq_left fun bit => ?_
  unfold jointSummand
  refine degreeOf_list_sum bit _ _ fun g => ?_
  unfold RoutedGather.polynomial
  refine degreeOf_list_sum bit _ _ fun p => ?_
  exact degreeOf_bitPolynomial_le (p.logLength logT) p.indexedWeight (p.source data) bit

/-- The Boolean cube sum distributes over the products and over the gathers. -/
private theorem cubeSum_list_sum {ι : Type} (xs : List ι)
    (f : ι → MvPolynomial (Fin wordBits) F128) :
    Hosted.cubeSum (xs.map f).sum = (xs.map fun x => Hosted.cubeSum (f x)).sum := by
  rw [← List.ofFn_get xs]
  simp only [List.map_ofFn, List.sum_ofFn, Function.comp_def, Hosted.cubeSum, map_sum]
  rw [Finset.sum_comm]

/-- The joint gather sums over the word-bit cube to the sum of the paired products. -/
theorem cubeSum_jointPolynomial (logT : ℕ) (gathers : List (RoutedGather bundle))
    (data : bundle.Data) :
    Hosted.cubeSum (jointPolynomial logT gathers data) =
      (gathers.map fun g => (g.products.map fun p => p.pairing logT data).sum).sum := by
  rw [jointPolynomial_eq]
  simp only [jointSummand, RoutedGather.polynomial, cubeSum_list_sum, Product.polynomial,
    cubeSum_bitPolynomial, Product.pairing]

/-- **The registered target is the joint sum exactly when the residuals cancel.** -/
theorem registeredSum_iff (logT : ℕ) (gathers : List (RoutedGather bundle))
    (data : bundle.Data) :
    RegisteredSum logT gathers (jointValue gathers) data ↔
      (gathers.map fun g => g.residual logT data).sum = 0 := by
  rw [RegisteredSum, cubeSum_jointPolynomial, jointValue, eq_comm, ← sub_eq_zero,
    ← List.ofFn_get gathers]
  simp only [List.map_ofFn, List.sum_ofFn, Function.comp_def, RoutedGather.residual,
    Finset.sum_sub_distrib]

/-- The residuals of trace gathers built from registrations are the registrations' residual. -/
theorem residual_ofTrace (logT : ℕ) (S : bundle.Data → SourceId → Weight F128)
    (gs : List (RecordTable × Gather F128)) (data : bundle.Data) :
    ((gs.map fun p => RoutedGather.ofTrace p.1 S p.2).map fun g => g.residual logT data).sum =
      VirtualOperands.residual logT (S data) gs := by
  simp only [List.map_map, Function.comp_def, VirtualOperands.residual, Gather.residual,
    RoutedGather.ofTrace, RoutedGather.residual, List.map_cons, List.map_nil,
    List.sum_singleton, Product.pairing, Product.logLength, Product.indexedWeight]

/-- **A record product sums per record.** On a valid table, a product on the records pairs each
live record's weight with that record's source, without merging records that share a cycle. -/
theorem Product.pairing_records (logT : ℕ) (p : Product bundle) (records : p.indexing = .records)
    (live : p.table.live ≤ 2 ^ p.table.logRecords) (data : bundle.Data) :
    p.pairing logT data = ∑ record ∈ Finset.range p.table.live, ∑ bit ∈ Finset.range 64,
      p.weight record bit * p.source data record bit := by
  simp only [Product.pairing, Product.logLength, Product.indexedWeight, records, pair]
  rw [← Finset.sum_subset (Finset.range_mono live)]
  · refine Finset.sum_congr rfl fun record within => ?_
    simp only [liveWeight, ite_eq_left (Finset.mem_range.mp within)]
  · intro record _ outside
    simp [liveWeight, show ¬record < p.table.live by simpa using outside]

/-- **A RAM weight reaches both targets.** The pairings of a RAM gather sum, per weight and
record by record, to the pairing with the old word, plus the pairing with the provider's increment
on the post side: the post-state word is the old word plus the increment. -/
theorem pairing_ofRam (logT : ℕ) (side : RamSide) (sources : RamSources bundle) (value : F128)
    (weights : List OffsetWeight) (data : bundle.Data) :
    ((RoutedGather.ofRam side sources value weights).products.map fun p =>
        p.pairing logT data).sum =
      (weights.map fun w => pair w.table.logRecords (liveWeight w.table w.weight)
        (sources.old data w.provider w.offset +
          if side = .post then sources.increment data w.provider w.offset else 0)).sum := by
  unfold RoutedGather.ofRam
  rw [List.map_flatMap, List.flatMap_def, List.sum_flatten, List.map_map]
  cases side <;>
    simp [Function.comp_def, OffsetWeight.products, Product.pairing, Product.logLength,
      Product.indexedWeight, pair, mul_add, Finset.sum_add_distrib]

/-- $\alpha$ times the joint gather at a point is the sum of the scaled gather parts. -/
theorem eval_jointPolynomial (logT : ℕ) (gathers : List (RoutedGather bundle)) (alpha : F128)
    (head : Fin wordBits → F128) (data : bundle.Data) :
    alpha * MvPolynomial.eval head (jointPolynomial logT gathers data) =
      ((gatherParts logT gathers alpha head data).map (·.2)).sum := by
  rw [jointPolynomial_eq, jointSummand, gatherParts, List.map_flatMap, List.flatMap_def,
    List.sum_flatten]
  simp only [RoutedGather.polynomial, map_list_sum, List.map_map, Function.comp_def,
    List.sum_map_mul_left]

/-! ## The six-round sum identity -/

/-- The joint member already uses exactly the variables of the prefix. -/
private theorem prefixMember_joint (logT : ℕ) (gathers : List (RoutedGather bundle))
    (data : bundle.Data) :
    Hosted.prefixMemberPolynomial wordBits (jointMembers logT gathers jointIndex) data =
      jointPolynomial logT gathers data := by
  change Hosted.prefixMemberPolynomial wordBits (jointMember logT gathers) data = _
  rw [Hosted.prefixMemberPolynomial, dite_eq_left (show jointShape.windowLength = wordBits from rfl)]
  exact MvPolynomial.rename_id_apply _

/-- The native part of the prefix has one claim. -/
private theorem sum_native (f : Fin slotsShape.claimCount → F128) :
    ∑ i, f i = f ⟨0, by decide⟩ :=
  Fin.sum_univ_one f

/-- The joint gather is the only hosted member. -/
private theorem sum_joint (f : Fin [jointShape].length → F128) :
    ∑ i, f i = f jointIndex :=
  Fin.sum_univ_one f

/-- The common coefficient of the mix weights is $\alpha$. -/
theorem gatherAlpha_mixWeights (coefficient alpha : F128) :
    gatherAlpha (mixWeights coefficient alpha) = alpha := by
  rw [gatherAlpha, Hosted.memberWeight, mixWeights, Fin.addCases_right]

/-- **The combined target is Rust's mix.** The weighted input claims of the prefix are $a_0$ times
the native claim plus $\alpha$ times each registered share. -/
theorem combined_target {domain : TraceDomain} (coefficient alpha : F128)
    (input : Input domain) (laneCoefficients : Fin 2 → F128)
    (gathers : List (RoutedGather bundle)) :
    ∑ index, mixWeights coefficient alpha index *
        prefixClaims input laneCoefficients gathers index =
      mixClaim coefficient alpha (slotClaim input laneCoefficients)
        (gathers.map (·.value)) := by
  rw [Fin.sum_univ_add, sum_native, sum_joint]
  simp only [mixWeights, prefixClaims, Fin.addCases_left, Fin.addCases_right,
    jointValue, mixClaim, List.map_map, Function.comp_def, List.sum_map_mul_left]

/-- **The six-round sum identity.** The head of the prefix sums over the word-bit cube to $a_0$
times the native sum plus $\alpha$ times the joint sum. -/
theorem head_sum {domain : TraceDomain} (routing : NativeRouting domain bundle)
    (input : Input domain) (laneCoefficients : Fin 2 → F128) (logT : ℕ)
    (gathers : List (RoutedGather bundle)) (coefficient alpha : F128) (data : bundle.Data) :
    Hosted.cubeSum (Hosted.prefixHeadPolynomial (slotsNative routing input laneCoefficients)
        (jointMembers logT gathers) wordBits (mixWeights coefficient alpha) data) =
      coefficient * Hosted.cubeSum (nativePolynomial routing input laneCoefficients data) +
        alpha * Hosted.cubeSum (jointPolynomial logT gathers data) := by
  rw [(Hosted.prefix_sum_identity (slotsNative routing input laneCoefficients)
    (jointMembers logT gathers) wordBits (by decide) (mixWeights coefficient alpha) data).1,
    sum_native, sum_joint]
  change coefficient * Hosted.cubeSum (nativePolynomial routing input laneCoefficients data) +
    alpha * Hosted.cubeSum (Hosted.prefixMemberPolynomial wordBits
      (jointMembers logT gathers jointIndex) data) = _
  rw [prefixMember_joint]

/-- On a true input the head sums to $a_0$ times the native claim plus $\alpha$ times the
registered target. -/
theorem head_sum_of_true {domain : TraceDomain} (routing : NativeRouting domain bundle)
    (sums : routing.SumsToClaim) (finalMatches : routing.FinalValueMatches)
    (gathers : List (RoutedGather bundle)) (input : Input domain) (data : bundle.Data)
    (claim : (input, data) ∈ inputLanguage routing gathers)
    (laneCoefficients : Fin 2 → F128) (coefficient alpha : F128) :
    Hosted.cubeSum (Hosted.prefixHeadPolynomial (slotsNative routing input laneCoefficients)
        (jointMembers domain.logT gathers) wordBits (mixWeights coefficient alpha) data) =
      coefficient * slotClaim input laneCoefficients + alpha * jointValue gathers := by
  have registered : jointValue gathers = Hosted.cubeSum (jointPolynomial domain.logT gathers data) :=
    claim.2
  rw [head_sum, slotsNative_sums_to_claim domain bundle routing sums finalMatches
    input data laneCoefficients claim.1, registered]

/-! ## The exit split and the continuation -/

/-- **The exit split.** At the word-bit point the head is the native exit value plus $\alpha$
times the joint gather, so the honest residual is $\alpha$ times the joint gather. -/
theorem head_eval {domain : TraceDomain} (routing : NativeRouting domain bundle)
    (input : Input domain) (laneCoefficients : Fin 2 → F128) (logT : ℕ)
    (gathers : List (RoutedGather bundle)) (coefficient alpha : F128) (data : bundle.Data)
    (head : Fin wordBits → F128) :
    MvPolynomial.eval head (Hosted.prefixHeadPolynomial
        (slotsNative routing input laneCoefficients) (jointMembers logT gathers) wordBits
        (mixWeights coefficient alpha) data) =
      Hosted.cubeSum (Hosted.prefixTailPolynomial (slotsNative routing input laneCoefficients)
          [jointShape] wordBits (mixWeights coefficient alpha) head data) +
        alpha * MvPolynomial.eval head (jointPolynomial logT gathers data) := by
  rw [((Hosted.prefix_sum_identity (slotsNative routing input laneCoefficients)
    (jointMembers logT gathers) wordBits (by decide) (mixWeights coefficient alpha) data).2 head).1,
    sum_joint, prefixMember_joint]
  rfl

/-- **The continuation runs on the native part alone.** After the exit the rounds do not see the
gathers or $\alpha$: the tail is the tail of the prefix without members. -/
theorem tail_native (native : Hosted.NativePart bundle slotsShape) (coefficient alpha : F128)
    (head : Fin wordBits → F128) (data : bundle.Data) :
    Hosted.prefixTailPolynomial native [jointShape] wordBits (mixWeights coefficient alpha) head
        data =
      Hosted.prefixTailPolynomial native [] wordBits (fun _ => coefficient) head data := by
  simp only [Hosted.prefixTailPolynomial, Hosted.nativeWeight, mixWeights, Fin.addCases_left]

/-- The tail at the remaining point is $a_0$ times the native summand at the slot point. -/
theorem tail_eval {domain : TraceDomain} (routing : NativeRouting domain bundle)
    (input : Input domain) (laneCoefficients : Fin 2 → F128) (coefficient alpha : F128)
    (head : Fin wordBits → F128) (tail : Fin (slotsShape.rounds - wordBits) → F128)
    (data : bundle.Data) :
    MvPolynomial.eval tail (Hosted.prefixTailPolynomial
        (slotsNative routing input laneCoefficients) [jointShape] wordBits
        (mixWeights coefficient alpha) head data) =
      coefficient * MvPolynomial.eval (Hosted.prefixPoint wordBits head tail)
        (nativePolynomial routing input laneCoefficients data) := by
  rw [tail_native, ((Hosted.prefix_sum_identity (slotsNative routing input laneCoefficients)
    Hosted.noMembers wordBits (by decide) (fun _ => coefficient) data).2 head).2 tail,
    sum_native]
  rfl

/-- The prefix shape check passes for the joint gather. -/
theorem prefixShape_joint : Hosted.PrefixShape slotsShape [jointShape] wordBits := by
  decide

/-! ## Exit order and the trace input -/

/-- **Exit order.** The honest port fields, read in absorb order, are the honest exit: the memory
target first, then the increment targets in provider order. -/
theorem portExit_honest (logT : ℕ) (gathers : List (RoutedGather bundle)) (exit : ExitShape)
    (alpha : F128) (head : Fin wordBits → F128) (data : bundle.Data) :
    PortExit.ofFields exit (List.ofFn (honestPortFields logT gathers exit alpha head data)) =
      honestExit exit (gatherParts logT gathers alpha head data) := by
  by_cases memory : exit.memory = true
  · have valid : exit.Valid := by simp [ExitShape.Valid, memory]
    have fits := VirtualOperands.honestExit_fits valid (gatherParts logT gathers alpha head data)
    refine Eq.trans (congrArg (PortExit.ofFields exit) ?_) (PortExit.ofFields_fields fits)
    refine List.ext_getElem ((List.length_ofFn).trans (PortExit.fields_length fits).symm)
      fun i _ hi => ?_
    rw [List.getElem_ofFn, honestPortFields, List.getD_eq_getElem _ 0 hi]
  · simp [PortExit.ofFields, honestExit, memory]

/-- **The trace input of the cycle join.** When every product's route has a field in the exit,
the residual is $\alpha$ times the joint gather and the port fields are honest, the trace input
is the trace part of the scaled gathers. -/
theorem trace_of_honest {domain : TraceDomain} {exit : ExitShape}
    (output : VirtualOutput domain exit) (logT : ℕ) (gathers : List (RoutedGather bundle))
    (data : bundle.Data) (fits : ∀ g ∈ gathers, g.Fits exit)
    (residual : output.residual =
      output.alpha * MvPolynomial.eval output.prefixPoint (jointPolynomial logT gathers data))
    (port : output.port =
      honestPortFields logT gathers exit output.alpha output.prefixPoint data) :
    output.trace =
      routedSum (gatherParts logT gathers output.alpha output.prefixPoint data) .trace := by
  change output.portExit.trace output.residual = _
  rw [VirtualOutput.portExit, port, portExit_honest, residual, eval_jointPolynomial]
  apply VirtualOperands.honestExit_trace BF128Ghash.add_self_cancel
  intro part mem
  obtain ⟨g, hg, part_mem⟩ := List.mem_flatMap.mp mem
  obtain ⟨p, hp, rfl⟩ := List.mem_map.mp part_mem
  exact fits g hg p hp

/-- The pending claim carries one copy of $\alpha$ per gather, so the split sees one coefficient
per registered gather. -/
theorem pending_alphas_length {domain : TraceDomain} {exit : ExitShape} (input : Input domain)
    (laneCoefficients : Fin 2 → F128) (gathers : List (RoutedGather bundle))
    (result : PrefixOutput exit) :
    (virtualOutput input laneCoefficients gathers result).pending.alphas.length =
      gathers.length := by
  simp [VirtualOutput.pending, virtualOutput]

/-! ## Zero α, RAM-only and empty cases -/

/-- With $\alpha = 0$ the head is the head of the prefix without members. -/
theorem head_zero_alpha (native : Hosted.NativePart bundle slotsShape) (logT : ℕ)
    (gathers : List (RoutedGather bundle)) (coefficient : F128) (data : bundle.Data) :
    Hosted.prefixHeadPolynomial native (jointMembers logT gathers) wordBits
        (mixWeights coefficient 0) data =
      Hosted.prefixHeadPolynomial native Hosted.noMembers wordBits (fun _ => coefficient) data := by
  simp only [Hosted.prefixHeadPolynomial, Hosted.nativeWeight, Hosted.memberWeight,
    mixWeights, Fin.addCases_left, Fin.addCases_right, map_zero, zero_mul,
    Finset.sum_const_zero, List.length_nil, Fin.sum_univ_zero, add_zero]

/-- With $\alpha = 0$ every honest port field is zero. The fields stay present. -/
theorem honestPortFields_zero_alpha (logT : ℕ) (gathers : List (RoutedGather bundle))
    (exit : ExitShape) (head : Fin wordBits → F128) (data : bundle.Data) :
    honestPortFields logT gathers exit 0 head data = 0 := by
  have zero (route : Route) :
      routedSum (gatherParts logT gathers 0 head data) route = 0 := by
    refine List.sum_eq_zero fun x hx => ?_
    obtain ⟨part, mem, rfl⟩ := List.mem_map.mp hx
    obtain ⟨g, _, hp⟩ := List.mem_flatMap.mp (List.mem_filter.mp mem).1
    obtain ⟨p, _, rfl⟩ := List.mem_map.mp hp
    exact zero_mul _
  funext field
  simp only [honestPortFields, honestExit, Pi.zero_apply]
  split
  · cases field.val with
    | zero => exact zero .memory
    | succ i => simp [PortExit.fields, List.getD_eq_getElem?_getD, zero]
  · simp [PortExit.empty, PortExit.fields]

/-- In the RAM-only exit the one port field is the memory part of the scaled gathers. -/
theorem honestPortFields_ramOnly (logT : ℕ) (gathers : List (RoutedGather bundle))
    (alpha : F128) (head : Fin wordBits → F128) (data : bundle.Data) :
    honestPortFields logT gathers (ExitShape.slots 0 true) alpha head data ⟨0, by decide⟩ =
      routedSum (gatherParts logT gathers alpha head data) .memory := by
  rfl

/-- A RAM-only exit without gathers is rejected. -/
theorem exitAdmitted_nil_ramOnly :
    exitAdmitted ([] : List (RoutedGather bundle)) (ExitShape.slots 0 true) = false :=
  rfl

/-- Without gathers the configured batch is the native batch behind the exit check. -/
theorem configuredProtocol_nil (domain : TraceDomain) (routing : NativeRouting domain bundle)
    (exit : ExitShape) :
    configuredProtocol domain routing exit [] = nilProtocol domain routing exit :=
  rfl

/-- Without gathers the configured errors are those of the native batch. -/
theorem configuredRoundError_nil (exit : ExitShape) :
    configuredRoundError (bundle := bundle) exit [] = nilRoundError :=
  rfl

/-- With no port exit the trace input is the gather residual. -/
theorem trace_none {domain : TraceDomain} (output : VirtualOutput domain ExitShape.none) :
    output.trace = output.residual := by
  rfl

end BinaryJoltQed.Piop.Router.Slots.Virtual
