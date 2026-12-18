import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Flow
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Reduction

/-!
# Authenticating the last reduction on arbitrary sheets

The two opening variants check the same cycle reports. The reduction then authenticates
the native claims, each added column, and every tensor in the concatenated integer and
port lists. The proof keeps the mirror evaluations at the actual sampled points.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Interaction PFunctor FreeM Ledger Reduce.Cycles Openings Hosted Verifier.Transcript
open scoped ENNReal NNReal

open private nodeError_one from BinaryJoltQed.Piop.Ledger.Proofs.Statements
open private cycle_host_rounds cycle_degree_schedule from
  BinaryJoltQed.Piop.Reduce.Cycles.Proofs.PathError

variable {s : Spec.Shape} {B : OracleBundle} {a : Verifier.Admitted}
  {v : TableView a B} {b : BatchShape a}

theorem priced_done {p : OracleProtocolSpec}
    (e : ChallengeNode oracleRoles p → ℝ≥0∞) (f : ℕ → ℝ≥0∞)
    (h : ∀ n, e n = f (PhaseMap.localIndex n))
    (n : ChallengeNode oracleRoles (p.append fun _ => OracleProtocolSpec.done)) :
    combineDraw (m := fun _ => ℝ≥0∞) oracleRoles p (fun _ => OracleProtocolSpec.done)
      e (fun _ _ => 0) n = f (PhaseMap.localIndex n) := by
  induction p generalizing f with
  | pure => exact n.val.elim
  | liftBind m k ih =>
    rcases n with ⟨x | ⟨x, n⟩, hn⟩
    · exact h ⟨.inl x, hn⟩
    · exact ih x (fun c => e ⟨.inr ⟨x,c.val⟩,c.property⟩)
        (fun i => f ((match TwoParty.Lens.owner oracleRoles m with
          | .sender => 0 | .receiver => 1) + i))
        (fun c => h ⟨.inr ⟨x,c.val⟩,c.property⟩) ⟨n,hn⟩

theorem round_mem (batch : Ledger.Batch) (label : String) (d : ℕ) {i n : ℕ} (hi : i < n) :
    (⟨⟨batch, 0, .round i⟩, label, .binary d⟩ : Phase) ∈
      roundPhases batch 0 label (List.replicate n (.binary d)) := by
  apply List.mem_map.mpr
  refine ⟨(.binary d, i), ?_, rfl⟩
  apply List.mem_zipIdx_iff_getElem?.mpr
  rw [List.getElem?_eq_getElem (by simpa using hi), List.getElem_replicate]

private theorem column_cost (n : ℕ) (c : ChallengeNode oracleRoles
    (FreeM.append (columnCodec.sumcheckProtocolSpec n) fun _ => OracleProtocolSpec.done)) :
    PhaseMap.localIndex c < n ∧
      combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (columnCodec.sumcheckProtocolSpec n)
        (fun _ => OracleProtocolSpec.done)
        (columnCodec.sumcheckRbrError n) (fun _ _ => 0) c = nodeError 2 := by
  induction n with
  | zero => exact c.val.elim
  | succ n ih =>
    rcases c with ⟨_ | ⟨_, _ | ⟨⟨⟩, child⟩⟩, h⟩
    · exact nomatch h
    · refine ⟨Nat.zero_lt_succ _, ?_⟩
      change ((((2 : ℕ) : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞) = _
      rw [ENNReal.coe_div (by simp : (Fintype.card F128 : ℝ≥0) ≠ 0), ENNReal.coe_natCast,
        ENNReal.coe_natCast]
      rfl
    · obtain ⟨lt, eq⟩ := ih ⟨child,h⟩
      refine ⟨?_, eq⟩
      change 0 + (1 + _) < _
      rw [Nat.zero_add]
      exact (Nat.add_lt_add_left lt 1).trans_eq (Nat.one_add n)

def price (s : Spec.Shape) (b : Ledger.Batch) (k i : ℕ) : ℝ≥0∞ :=
  bridgeCharge s (some ⟨b, 0, if i < k then .draw i else .round (i - k)⟩)

private theorem opening_cost (defer : Bool)
    (size : defer = true → (ScheduleInputs.ofShape s).openColumnRounds = some (columnRounds v))
    (c : ChallengeNode oracleRoles (openingProtocolSpec v defer)) :
    openingRoundError v defer c = price s .openColumns 2 (PhaseMap.localIndex c) := by
  cases defer with
  | false => exact c.val.elim
  | true =>
    have mem {p : Phase} (h : p ∈ openColumnsPhases (columnRounds v)) :
        bridgeCharge s (some p.id) = p.error := by
      apply charge_of_mem
      exact List.mem_append_right _ (by rw [size rfl]; exact h)
    rcases c with ⟨_ | ⟨⟨⟩, _ | ⟨⟨⟩, n⟩⟩, h⟩
    · exact nodeError_one.symm.trans (mem (p :=
        ⟨⟨.openColumns,0,.draw 0⟩, "openColumns delta", .binary 1⟩)
        (List.mem_append_left _ (.head _))).symm
    · exact nodeError_one.symm.trans (mem (p :=
        ⟨⟨.openColumns,0,.draw 1⟩, "openColumns alpha", .binary 1⟩)
        (List.mem_append_left _ (.tail _ (.head _)))).symm
    · let node : ChallengeNode oracleRoles (FreeM.append
        (columnCodec.sumcheckProtocolSpec (columnRounds v)) fun _ => OracleProtocolSpec.done) :=
        ⟨n,h⟩
      have hc := column_cost (columnRounds v) node
      change _ = price s _ 2 (1 + (1 + PhaseMap.localIndex node))
      rw [price, ite_eq_right (by omega), show 1 + (1 + PhaseMap.localIndex node) - 2 =
        PhaseMap.localIndex node by omega]
      exact hc.2.trans (mem (List.mem_append_right _
        (round_mem .openColumns "openColumns round" 2 hc.1))).symm

private theorem scheduled_cost (bound : ℕ) (left : ℕ → ℕ) (n d : ℕ) (hn : ∀ i < n, left i = d)
    (shape : NativeShape) (ss : List MemberShape)
    (c : ChallengeNode oracleRoles (FreeM.append (scheduledSumcheckProtocolSpec bound left n)
      fun _ => hostTerminalProtocolSpec shape ss)) :
    PhaseMap.localIndex c < n ∧
    combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (scheduledSumcheckProtocolSpec bound left n)
      (fun _ => hostTerminalProtocolSpec shape ss)
      (scheduledRbrError bound left n) (fun _ _ => 0) c = nodeError d := by
  induction n with
  | zero =>
    rcases c with ⟨_ | ⟨_, _ | ⟨_,e⟩⟩, h⟩
    · exact nomatch h
    · exact nomatch h
    · cases e
  | succ n ih =>
    rcases c with ⟨_ | ⟨_, _ | ⟨⟨⟩, child⟩⟩, h⟩
    · exact nomatch h
    · refine ⟨Nat.zero_lt_succ _, ?_⟩
      change (((left n : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞) = _
      rw [hn n (by omega), ENNReal.coe_div (by simp : (Fintype.card F128 : ℝ≥0) ≠ 0),
        ENNReal.coe_natCast, ENNReal.coe_natCast]
      rfl
    · obtain ⟨lt, eq⟩ := ih (fun i hi => hn i (by omega)) ⟨child,h⟩
      refine ⟨?_, eq⟩
      change 0 + (1 + _) < _
      rw [Nat.zero_add]
      exact (Nat.add_lt_add_left lt 1).trans_eq (Nat.one_add n)

theorem host_cost (shape : NativeShape) (ss : List MemberShape) (d : ℕ)
    (degree : ∀ r, degreeSchedule shape ss r = d) (f : ℕ → ℝ≥0∞)
    (first : f 0 = nodeError 1) (later : ∀ i < hostRounds shape ss, f (1 + i) = nodeError d)
    (c : ChallengeNode oracleRoles (hostProtocolSpec shape ss)) :
    hostRbrError shape ss c = f (PhaseMap.localIndex c) := by
  rcases c with ⟨_ | ⟨⟨⟩, n⟩, h⟩
  · exact nodeError_one.symm.trans first.symm
  · obtain ⟨hi, eq⟩ := scheduled_cost (hostDegreeBound shape ss)
      (degreeLeftOf (degreeSchedule shape ss)) (hostRounds shape ss) d
      (fun i hi => by rw [degreeLeftOf, dite_eq_left hi, degree]) shape ss ⟨n,h⟩
    exact eq.trans (later _ hi).symm

private theorem reduce_degrees (s : Spec.Shape) :
    hostedDegrees s.logT (BaseParameters.ofShape s).reduceDegree
      ((ScheduleInputs.ofShape s).hosted .reduceCycles) =
      List.replicate s.logT (BaseParameters.ofShape s).reduceDegree := by
  let D := (BaseParameters.ofShape s).reduceDegree
  have hd : 2 ≤ D := le_trans (by decide : 2 ≤ 3) (le_max_left _ _)
  have base (i : Fin s.logT) : paddedDegree s.logT s.logT (fun _ => D) i = D := by
    simp [paddedDegree, i.isLt]
  have family (i : Fin s.logT) :
      paddedDegree s.logT (List.replicate s.logT 2).length (List.replicate s.logT 2).get i ≤ D := by
    unfold paddedDegree
    split
    · simpa using hd
    · omega
  simp only [ScheduleInputs.ofShape]
  split
  · exact (congrArg List.ofFn (funext base)).trans (List.ofFn_const _ _)
  · unfold hostedDegrees
    simp only [List.foldr_cons, List.foldr_nil, List.length_replicate, max_self]
    exact (congrArg List.ofFn (funext fun i => (congrArg (max _) (base i)).trans
      (max_eq_right (family i)))).trans (List.ofFn_const _ _)

private theorem reduction_cost (ht : a.logT = s.logT)
    (hw : a.widths = (BaseParameters.ofShape s).widths)
    (c : ChallengeNode oracleRoles (reduceCyclesProtocolSpec v b)) :
    reduceCyclesRoundError v b c = price s .reduceCycles 2 (PhaseMap.localIndex c) := by
  have mem {p : Phase} (h : p ∈ reduceCyclesPhases (BaseParameters.ofShape s)
      ((ScheduleInputs.ofShape s).hosted .reduceCycles)) : bridgeCharge s (some p.id) = p.error :=
    charge_of_mem (List.mem_append_left _ (List.mem_append_right _ h))
  rcases c with ⟨_ | ⟨⟨⟩, n⟩, h⟩
  · exact nodeError_one.symm.trans (mem (p :=
      ⟨⟨.reduceCycles,0,.draw 0⟩, "reduce.cycles folding", .binary 1⟩)
      (List.mem_append_left _ (.head _))).symm
  refine priced_done (hostRbrError (nativeShape v b) (familyShapes v b))
    (fun i => price s .reduceCycles 2 (1 + i)) ?_ ⟨n,h⟩
  refine host_cost _ _ _ (cycle_degree_schedule v b) (fun i => price s .reduceCycles 2 (1 + i)) ?_ ?_
  · exact mem (p := ⟨⟨.reduceCycles,0,.draw 1⟩, "reduce.cycles batching", .binary 1⟩)
      (List.mem_append_left _ (.tail _ (.head _)))
  intro i hi
  rw [cycle_host_rounds, ht] at hi
  change price s .reduceCycles 2 (1 + (1 + i)) =
    nodeError (Verifier.Stages.Reduce.Cycles.degreeFor a.widths)
  rw [price, ite_eq_right (by omega), show 1 + (1 + i) - 2 = i by omega, hw]
  apply mem (p := ⟨⟨.reduceCycles,0,.round i⟩, "reduce.cycles round",
    .binary (BaseParameters.ofShape s).reduceDegree⟩)
  apply List.mem_append_right
  unfold hostedRoundPhases
  rw [show (BaseParameters.ofShape s).logT = s.logT from rfl, reduce_degrees, List.map_replicate]
  exact round_mem _ _ _ hi

def AccessCorrect : LastOpening v → Prop
  | .original access => access.Agrees
  | .both access _ _ => access.Agrees

theorem opening_sound {opening : LastOpening v} (ok : AccessCorrect opening)
    (size : v.grows = true → (ScheduleInputs.ofShape s).openColumnRounds = some (columnRounds v))
    (out : CyclesOutput v b) (d : B.Data) :
    (opening.run b out).Proves s d ((out,d) ∈ outputLanguage v b ∧ opening.Holds d) := by
  have rounds (h : familyDeferred v b = true) := size (Bool.and_eq_true_iff.mp h).2
  cases opening with
  | original access =>
    refine (Batches.proves_apply (configured_opening_round_by_round_sound v b access ok)
      (x := out) (rest := fun _ => .finish) (a := PhaseMap.hosted .openColumns 2)
      (fun c => (opening_cost _ rounds c).le) (fun _ => Batches.proves_finish trivial)).mono ?_
    exact fun h => ⟨h,ok⟩
  | both access claim aux =>
    refine (Batches.proves_apply (opening_with_auxiliary_round_by_round_sound v b access id aux ok)
      (x := (claim,out)) (rest := fun _ => .finish) (a := PhaseMap.hosted .openColumns 2)
      (fun c => (priced_done (openingRoundError v _) (price s .openColumns 2)
        (opening_cost _ rounds) c).le) (fun _ => Batches.proves_finish trivial)).mono ?_
    exact fun h => ⟨h.1,ok,h.2⟩

open private cycleUpstream column_sum from BinaryJoltQed.Piop.Composition.Proofs.Honest.Reduction
open private runHost projectHost from BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Security

private theorem reduce_keeps (i : ConfiguredInput v b) (d : B.Data)
    (tr : OracleTranscript (reduceCyclesProtocolSpec v b)) :
    ((reduceCycles v b i).eval d tr).2.2 = d := by
  rcases tr with ⟨c, rest⟩
  rw [← Generic.Transcript.append_split
    (hostProtocolSpec (nativeShape v b) (familyShapes v b)) (fun _ => OracleProtocolSpec.done) rest]
  generalize Generic.Transcript.split _ _ rest = parts
  rcases parts with ⟨host, ⟨⟩⟩
  have step := Choreo.eval_bind (runHost i c) (projectHost i c) d host ⟨⟩
  unfold runHost at step
  rw [Choreo.eval_mapBundle] at step
  erw [step]
  exact congrArg Prod.fst (host_data (nativePart v b i c) (familyMembers v b)
    (hostClaims v b i c) (d, i.family, c.2.2.2.2) host)

/-- The geometry facts needed to identify the last two phase prices. -/
structure FinalGeometry (s : Spec.Shape) (v : TableView a B) : Prop where
  cycles : a.logT = s.logT
  widths : a.widths = (BaseParameters.ofShape s).widths
  single : v.logTraceSheets = 0
  columns : v.grows = true → (ScheduleInputs.ofShape s).openColumnRounds = some (columnRounds v)

theorem reduction_sound (geom : FinalGeometry s v) {opening : LastOpening v}
    (ok : AccessCorrect opening) (i : ConfiguredInput v b) (d : B.Data) :
    (Batches.applyBatch (reduceCycles v b) i (PhaseMap.hosted .reduceCycles 2)
      (fun out => opening.run b out)).Proves s d
      (InputClaimsHold v b i d ∧ opening.Holds d) := by
  refine Batches.Proves.and ?_ ?_
  · refine Batches.proves_apply (reduceCycles_round_by_round_sound v b)
      (fun n => (reduction_cost geom.cycles geom.widths n).le) ?_
    exact fun tr => (opening_sound ok geom.columns _ _).mono And.left
  · refine Batches.proves_step (M := fun _ => opening.Holds d)
      (Memory.Bytecode.HostComposition.SoundAt.direct fun _ h => h.2) ?_
    intro tr
    dsimp only
    rw [reduce_keeps]
    exact (opening_sound ok geom.columns _ _).mono And.right

open Memory Reduce.Ports

def Mirrors (i : StageInput a)
    (bits : Fin (2 ^ a.logT) → Fin 256 → F128) :=
  ∀ c, Reduce.Cycles.digitWidth a.widths c ≠ 1 →
    MvPolynomial.eval (Sum.elim (pointOf i.r₃) (digitPoint i c))
      (OneHotMirror.batchedResidual (Protocol.mirrorFamily a.widths bits c)) = 0

variable {g : PortGeometry} {placement : PortPlacement g v}
  {native : Bytecode.NativeConfiguration a} {occ : Bytecode.Occupancy}

structure Reduced (claims : MemoryClaims native placement)
    (out : Bytecode.ConfiguredOutput a native occ)
    (bridge : Option (AddedColumnClaim 256)) (integer ports : List (TensorClaim v))
    (opening : LastOpening v) (d : B.Data) : Prop where
  canonical : CanonicalClaimsHold (claims.nativeInput out) (fun j => sheetZero (v.traceRow d j))
  mirrors : Mirrors (claims.nativeInput out) (fun j => sheetZero (v.traceRow d j))
  columns : ∀ c ∈ addedColumns claims.router bridge, c.value =
    ∑ j, Protocol.eq claims.router.cycle (Protocol.bits j) *
      ∑ y, c.columnWeight y * sheetZero (v.traceRow d j) y
  integerClaims : PortClaimsHold v d integer
  portClaims : PortClaimsHold v d ports
  holds : opening.Holds d

theorem proves_reduction (geom : FinalGeometry s v)
    (claims : MemoryClaims native placement) (out : Bytecode.ConfiguredOutput a native occ)
    (bridge : Option (AddedColumnClaim 256)) (integer ports : List (TensorClaim v))
    {opening : LastOpening v} (ok : AccessCorrect opening) (d : B.Data) :
    (claims.reduction out bridge integer ports opening).Proves s d
      (Reduced claims out bridge integer ports opening d) := by
  unfold MemoryClaims.reduction
  extract_lets added families shape input
  apply (reduction_sound geom ok input d).mono
  rintro ⟨claimsHold, holds⟩
  obtain ⟨canonical, columns, tensors, mirrors⟩ :=
    (reduceCycles_input_claims_iff v shape cycleUpstream input d).mp claimsHold
  have family : PortClaimsHold v d families := by
    intro c hc
    obtain ⟨i, rfl⟩ := List.mem_iff_get.mp hc
    have count : familySize shape = families.length := by
      simp only [shape, reductionShape, familySize]
      split <;> simp_all only [Option.getD_none, Option.getD_some]
    exact (tensors (Fin.cast count.symm i)).symm
  refine ⟨canonical, ?_, ?_, fun c hc => family c (List.mem_append_left _ hc),
    fun c hc => family c (List.mem_append_right _ hc), holds⟩
  · intro c hc
    let M := certifiedMirrorSet a.widths
    have mem : c ∈ M.chunks := Finset.mem_filter.mpr ⟨Finset.mem_univ _,hc⟩
    have existsIndex : c ∈ Set.range (mirrorIndex M) := by
      rw [mirrorIndex, Finset.range_orderEmbOfFin]
      exact mem
    obtain ⟨k, rfl⟩ := existsIndex
    exact mirrors k
  · intro c hc
    obtain ⟨i, rfl⟩ := List.mem_iff_get.mp hc
    have width : v.traceColumns = 256 := by simp [TableView.traceColumns, geom.single]
    have cycle : pointOf input.base.r₃ = claims.router.cycle := by
      funext j
      change (Vector.ofFn claims.router.cycle)[j] = _
      simp
    refine (columns i).trans ?_
    change (∑ j, Protocol.eq (pointOf input.base.r₃) (Protocol.bits j) *
      ∑ y, (input.added i).columnWeight y * v.traceRow d j y) = _
    rw [cycle]
    refine Finset.sum_congr rfl fun j _ => congrArg (_ * ·) ?_
    exact column_sum width (added.get i) (v.traceRow d j)

end BinaryJoltQed.Piop.Composition.Configured
