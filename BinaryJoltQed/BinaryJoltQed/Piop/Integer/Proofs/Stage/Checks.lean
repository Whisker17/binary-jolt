import BinaryJoltQed.Piop.Integer.Proofs.Stage.Forest

/-!
# Exponent argument on the configured source split

The original bits are fixed by the configured witness. The soundness argument ranges over
all auxiliary tables. Only completeness uses the recurrence for the honest table entries.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.StageChecks

open Interactive Interaction OracleComp Choreo ExponentModel StageProof StageForest
open scoped ENNReal Interactive.Choreo.ProtocolNotation
open private splitTree send_keeps from BinaryJoltQed.Piop.Integer.Exponent.Proofs.Leaf.Security
open private payload_read from BinaryJoltQed.Piop.Integer.Exponent.Proofs.Payload

local notation "F" => BF128Ghash.ConcreteBF128Ghash

variable (s : IntegerStage) (data : s.bundle.Data) (z : BitQuery s.plan.system)

local notation "B" => logicalOracles s.plan.system s.levels
local notation "D" => OracleBundle.Data B
local notation "T" => LayerState s.levels s.levels.layerCount

/-- The configured split is evaluated on the original bits and the actual partial tables. -/
def result : Set (s.Split × D) :=
  {o | o.2.1 = s.bits data ∧ SplitCorrect s data o.2.2 o.1}

variable (state : LayerState s.levels s.levels.layerCount) (c : Fin s.levels.equationCount → F) (value : F)

/-- Partitioning the original table and enumerating the successor tables counts each bit once. -/
private theorem total (d : D) :
    let pieces := (logicalBinding s.sources).splits s.levels z.point state.point c d.1 d.2
    (∑ i, pieces.1 i) + (∑ i, pieces.2 i) =
      weightedTotal s.levels (values s.plan.system s.levels d)
        (s.levels.tableWeight z.point state.point c) := by
  dsimp only [LeafBinding.splits, logicalBinding, weightedTotal, ExponentSchedule.levelCount]
  rw [Finset.sum_range_succ', add_comm (∑ _ ∈ Finset.range s.levels.nonterminalCount, _)]
  congr 1
  · rw [Finset.sum_comm, ← Fin.sum_univ_eq_sum_range]
    change (∑ i : Fin (2 ^ s.plan.system.logBits), _) =
      ∑ i : Fin (2 ^ s.plan.system.logBits), _
    simp [ite_mul, values, tables, ExponentSchedule.logicalBits, boundedBits]
  · rw [← Fin.sum_univ_eq_sum_range]
    refine Finset.sum_congr rfl fun level _ => ?_
    rw [← Fin.sum_univ_eq_sum_range]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp [values, tables, ExponentSchedule.logicalBits, level.isLt, boundedBits, i.isLt]

/-- The last message uses the catalogue target after removing the public padding. -/
private def split :=
  IntegerStage.recordSplits s.plan.system s.levels s.catalogue.binding z state.point c
    (s.catalogue.binding.target s.levels z.point state.point c value)

/-- A checked sum of true configured pieces gives the unadjusted batched equation. -/
private theorem split_sound (d : D) (tr : OracleTranscript (logicalSplitProtocolSpec s.levels s.sources)) :
    let ev := (split s z state c value state).eval d tr
    (∀ check ∈ ev.1, check.holds = true) → ev.2 ∈ result s data →
      weightedTotal s.levels (values s.plan.system s.levels d)
        (s.levels.tableWeight z.point state.point c) = value := by
  obtain ⟨bits, aux⟩ := d
  unfold split IntegerStage.recordSplits
  rw [← Generic.Transcript.append_split (fieldValuesProtocolSpec (logicalSplitArity s.levels s.sources))
    (fun _ => OracleProtocolSpec.done) tr, eval_bind]
  dsimp only
  rw [(send_keeps _ _ _ _ _).1, (send_keeps _ _ _ _ _).2, List.nil_append]
  intro checks out
  have original : bits = s.bits data := out.1
  subst bits
  apply (total s z state c (s.bits data, aux)).symm.trans
  apply (split_eq s data aux z state.point c value).mp
  have correct := out.2
  unfold SplitCorrect at correct
  erw [← correct]
  exact of_decide_eq_true (checks _ List.mem_cons_self)

/-- Honest weights reconstruct every piece, even if the vector message is omitted. -/
private theorem split_complete :
    PerfectlyComplete (split s z state c value)
      {i | i.1.2.1 = s.bits data ∧ weightedTotal s.levels (values s.plan.system s.levels i.1.2)
        (s.levels.tableWeight z.point state.point c) = value}
      {o | o.1 ∈ result s data} := by
  unfold split IntegerStage.recordSplits
  apply PerfectlyComplete.bind (send_complete («B» := B) _ _ (fun d =>
    d.1 = s.bits data ∧ weightedTotal s.levels (values s.plan.system s.levels d)
      (s.levels.tableWeight z.point state.point c) = value))
  rintro ⟨sent, bits, aux⟩ u ⟨⟨original, equation⟩, msg⟩ obs ho
  change bits = s.bits data at original
  subst bits
  have sum := (total s z state c (s.bits data, aux)).trans equation
  have decode := honest_split s data aux z state.point c value sum
  have checked := (split_eq s data aux z state.point c value).mpr sum
  simp only [jointRun, withInputOracles, jointRunAux_finish, support_pure, Set.mem_singleton_iff] at ho
  subst obs
  dsimp only at msg
  simp only [msg, decode, checked, decide_true]
  exact ⟨rfl, rfl, rfl⟩

variable (v : Fin (2 ^ s.levels.columnLog s.levels.terminal) → Word)

/-- The leaf opening and the final random linear combination on the logical bundle. -/
private def leafScript : OracleScript T B s.Split B (logicalLeafProtocolSpec s.levels s.sources) :=
  protocol
    input leafState, oracles leafTables
    prover sends leaves : Fin s.levels.slotCount → F := fun slot =>
      s.levels.honestLeafValue z.point (tables s.plan.system s.levels leafTables) leafState.point slot
    verifier checks "leaf claim" : s.levels.leafClaim leafState.point leaves = leafState.claim
    verifier sends challenge coefficients : Fin s.levels.equationCount → F
    run split s z leafState coefficients (s.levels.combinedValue leafState.point coefficients leaves v)

/-- A checked false leaf state produces a nonzero error vector before the draw. -/
private theorem vector_ne (x : T) (d : D)
    (leaves : Fin s.levels.slotCount → F)
    (hfalse : (x, d) ∉ StageForest.leafLanguage s.plan.system s.levels z.point v)
    (hcheck : s.levels.leafClaim x.point leaves = x.claim) :
    discrepancyVector s.levels (fun k =>
      honestLeafValue s.levels z.point (values s.plan.system s.levels d) x.point k + pointAt leaves k)
      (parityError s.levels z.point (values s.plan.system s.levels d) v x.point) ≠ 0 := by
  intro hz
  have he := discrepancyVector_zero s.levels _ _ hz
  apply hfalse
  refine ⟨hcheck.symm.trans (congrArg (s.levels.leafClaim x.point) ?_), he.2⟩
  funext i
  have h := he.1 i i.isLt
  simp only [pointAt, i.isLt, ↓reduceDIte] at h
  exact add_left_cancel ((BF128Ghash.add_self_cancel _).trans h.symm).symm

/-- Once the leaf check holds, acceptance requires a collision in the linear combination. -/
private def leaf_tree (x : T) (d : D)

    (hfalse : (x, d) ∉ StageForest.leafLanguage s.plan.system s.levels z.point v) :
    RBRSoundnessTree oracleRoles (logicalLeafProtocolSpec s.levels s.sources) False
      (fun tr => (oracleVerifier (leafScript s z v)).validAcceptance (x, d) tr
        (result s data))
      ⟨uniformDraw (logicalLeafProtocolSpec s.levels s.sources)⟩
      (logicalLeafError s.levels s.sources) := by
  refine .messageKeep fun leaves => ?_
  let t := values s.plan.system s.levels d
  let err := discrepancyVector s.levels (fun k =>
    honestLeafValue s.levels z.point t x.point k + pointAt leaves k) (parityError s.levels z.point t v x.point)
  let event := fun c : Fin s.levels.equationCount → F =>
    s.levels.leafClaim x.point leaves = x.claim ∧ (∑ i, err i * c i) = 0
  refine .oracleChallenge event (fun _ => ?_) fun c =>
    splitTree (logicalSplitArity s.levels s.sources) _ _ _ _ ?_
  · change Pr{let c ← $ᵗ (Fin s.levels.equationCount → F)}[event c] ≤ fieldAtom
    by_cases hcheck : s.levels.leafClaim x.point leaves = x.claim
    · have hn := vector_ne s z v x d leaves hfalse hcheck
      exact (prEvent_mono _ _ _ (fun _ h => h.2)).trans (discrepancyVector_collision s.levels err hn).le
    · simp [event, hcheck]
  · intro tr ha
    have h := (oracleVerifier_validAcceptance_iff (leafScript s z v) x d
      ⟨leaves, c, tr⟩ (result s data)).mp ha
    refine ⟨of_decide_eq_true (h.1 _ List.mem_cons_self), ?_⟩
    have he := split_sound s data z x c
      (s.levels.combinedValue x.point c leaves v) d tr (fun chk hm =>
        h.1 chk (List.mem_cons_of_mem _ hm)) h.2
    exact (combined_discrepancy s.levels z.point t v x.point c leaves).trans
      (by rw [he, BF128Ghash.add_self_cancel])

/-- Each coefficient draw costs one field atom on the projected tables. -/
private theorem leaf_sound :
    (oracleVerifier (leafScript s z v)).rbrSoundnessUsing (StageForest.leafLanguage s.plan.system s.levels z.point v)
      (result s data) ⟨uniformDraw (logicalLeafProtocolSpec s.levels s.sources)⟩
      (logicalLeafError s.levels s.sources) :=
  RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨x, d⟩ =>
    leaf_tree s data z v x d

/-- The honest leaf opening and parity equations give true claims for every coefficient draw. -/
private theorem leaf_complete :
    PerfectlyComplete (leafScript s z v)
      {input | input.1.2.1 = s.bits data ∧
        input.1 ∈ StageForest.leafLanguage s.plan.system s.levels z.point v}
      {output | output.1 ∈ result s data} := by
  rintro ⟨x, d⟩ u ⟨original, hclaim, hpar⟩ obs ho
  let leaves : Fin s.levels.slotCount → F :=
    fun k => s.levels.honestLeafValue z.point (tables s.plan.system s.levels d) x.point k
  have hc : s.levels.leafClaim x.point leaves = x.claim := hclaim.symm
  simp only [jointRun, leafScript, withInputOracles] at ho
  rw [jointRunAux_send, liftUnif_pure, pure_bind] at ho
  dsimp only at ho
  rw [jointRunAux_check, jointRunAux_challenge] at ho
  simp only [support_bind, support_simulateQ_liftChalMessage, support_simulateQ_liftChalChallenge,
    support_pure, Set.mem_iUnion, Set.mem_singleton_iff, exists_prop] at ho
  obtain ⟨_, ⟨c, -, tail, htail, rfl⟩, rfl⟩ := ho
  have hw := combined_honest s.levels z.point (values s.plan.system s.levels d) v x.point c hpar
  have hdec : decide (s.levels.leafClaim x.point leaves = x.claim) = true := decide_eq_true hc
  erw [hdec] at htail
  exact split_complete s data z x c
    (s.levels.combinedValue x.point c leaves v) (x, d) u ⟨original, hw⟩ tail htail

/-- The layer loop ends with the configured leaf binding. -/
private def loop : OracleScript (LayerState s.levels 0) B s.Split B
    (repeatProtocolSpec (layerProtocolSpec s.levels) s.levels.layerCount
      (logicalLeafProtocolSpec s.levels s.sources)) :=
  repeatUp («T» := LayerState s.levels) («B» := fun _ => B) (W := fun _ => Unit)
    (p := layerProtocolSpec s.levels) s.levels.layerCount
    (fun i => IntegerStage.logicalLayer s.plan.system s.levels z.point i) (leafScript s z v)

/-- The layer invariant starts with the root claim and all pointwise parity equations. -/
private def rootLanguage : Set (LayerState s.levels 0 × D) :=
  {i | i ∈ correct s.plan.system s.levels z.point (values s.plan.system s.levels) 0 ∧
    Parities s.levels z.point (values s.plan.system s.levels i.2) v}

/-- ArkLib composes each layer with the leaf check using the scheduled costs. -/
private theorem loop_sound :
    (oracleVerifier (loop s z v)).rbrSoundnessUsing (rootLanguage s z v) (result s data)
      ⟨uniformDraw (repeatProtocolSpec (layerProtocolSpec s.levels) s.levels.layerCount
        (logicalLeafProtocolSpec s.levels s.sources))⟩
      (repeatNodes (M := fun _ => ℝ≥0∞) (roles := oracleRoles) (p := layerProtocolSpec s.levels)
        s.levels.layerCount (logicalLeafProtocolSpec s.levels s.sources)
        (fun i => layerRoundError s.levels i) (logicalLeafError s.levels s.sources)) := by
  unfold rootLanguage
  rw [← invariant_root]
  refine rbrSoundness_repeatUp («T» := LayerState s.levels) («B» := fun _ => B)
    (W := fun _ => Unit) (p := layerProtocolSpec s.levels) s.levels.layerCount
    (fun i => IntegerStage.logicalLayer s.plan.system s.levels z.point i) (leafScript s z v)
    (invariant s.plan.system s.levels z.point v) (fun i => layerRoundError s.levels i)
    (invariant_sound s.plan.system s.levels z.point v) ?_
  rw [invariant_leaf]
  exact leaf_sound s data z v

/-- Honest layers carry the original bits and all pointwise parities through to the leaves. -/
private theorem loop_complete :
    PerfectlyComplete (loop s z v)
      {i | i.1.2.1 = s.bits data ∧ i.1 ∈ rootLanguage s z v}
      {o | o.1 ∈ result s data} := by
  let P := fun d : D => d.1 = s.bits data ∧ Parities s.levels z.point (values s.plan.system s.levels d) v
  have he (l : ℕ) (x : LayerState s.levels l × D) :
      x ∈ correct s.plan.system s.levels z.point (values s.plan.system s.levels) l ↔
      x.1.claim = multilinearAt x.1.point (s.levels.nodeTable z.point (tables s.plan.system s.levels x.2) l) := by
    rw [← nodeTable_bits]
    rfl
  have hi : {i : (LayerState s.levels 0 × D) × Unit | i.1.2.1 = s.bits data ∧ i.1 ∈ rootLanguage s z v} =
      honest s.plan.system s.levels z.point P 0 := by
    apply Set.ext
    intro i
    exact ⟨fun h => ⟨⟨h.1, h.2.2⟩, (he 0 _).mp h.2.1⟩,
      fun h => ⟨h.1.1, (he 0 _).mpr h.2, h.1.2⟩⟩
  rw [hi]
  refine PerfectlyComplete.repeatUp («T» := LayerState s.levels) («B» := fun _ => B)
    (W := fun _ => Unit) (p := layerProtocolSpec s.levels) s.levels.layerCount
    (body := fun i => IntegerStage.logicalLayer s.plan.system s.levels z.point i)
    (tail := leafScript s z v) (honest s.plan.system s.levels z.point P)
    (fun i => layer_complete s.plan.system s.levels z.point i i.isLt P) ?_
  rintro ⟨x,d⟩ w ⟨⟨original, hp⟩, hx⟩
  apply leaf_complete s data z v (x,d) w
  have hc := (he s.levels.layerCount (x,d)).mpr hx
  refine ⟨original, ?_, parities_eval s.levels z.point _ v hp x.point⟩
  exact hc.trans (interpolate_leaves s.levels z.point (values s.plan.system s.levels d) x.point)

/-- The product and parity identities are fixed before the first point draw. -/
private def forest (d : D) : Prop :=
  RootsHold s.levels z.point (values s.plan.system s.levels d) v ∧
    Parities s.levels z.point (values s.plan.system s.levels d) v

/-- Every disclosed or committed word is the actual partial of its input column. -/
private def exactWords (d : D) : Prop :=
  d.1 = s.bits data ∧ ∀ l ≤ s.levels.nonterminalCount, ∀ j < 2 ^ s.levels.columnLog l,
    (word s.levels (tables s.plan.system s.levels d) v l j).val =
      s.levels.partialSum z.point l (tables s.plan.system s.levels d l) j

open PFunctor
local notation "V" => Fin (2 ^ s.levels.columnLog s.levels.terminal) → Word
local notation "X" => Fin s.levels.maxColumnLog → F
local notation "U" => Fin s.levels.nonterminalCount → F
local notation "Y" => Fin s.levels.slotLog → F

variable (x : Fin s.levels.maxColumnLog → F) (u : Fin s.levels.nonterminalCount → F)

/-- The layer claim obtained from the two random points and the root message. -/
private def start (y : Y) : LayerState s.levels 0 := ⟨s.levels.rootPoint x y, s.levels.rootClaim x y u v⟩

/-- The column equations after the first draw, with the original parities still pending. -/
private def AtColumn (d : D) : Prop :=
  ColumnHolds s.levels z.point (values s.plan.system s.levels d) v x ∧
    Parities s.levels z.point (values s.plan.system s.levels d) v

/-- The input invariant of the loop at the slot challenge. -/
private def AtSlot (y : Y) (d : D) : Prop :=
  (start s v x u y, d) ∈ rootLanguage s z v

/-- Interpolate the asserted roots and reduce the resulting claim through the layers. -/
private def fromSlots : OracleScript U B s.Split B
    (FreeM.append (slotPointProtocolSpec s.levels) fun _ =>
      repeatProtocolSpec (layerProtocolSpec s.levels) s.levels.layerCount
        (logicalLeafProtocolSpec s.levels s.sources)) :=
  fun roots => (drawPoint U B s.levels.slotLog roots).bind fun y =>
    loop s z v (start s v x roots y)

/-- The honest nonterminal root vector at the column point. -/
private def rootVector (d : D) : U :=
  fun l => s.levels.honestRoot z.point (tables s.plan.system s.levels d) x l

/-- Send the nonterminal roots only after seeing the column point. -/
private def fromColumns : OracleScript X B s.Split B
    (FreeM.append (assertedRootsProtocolSpec s.levels) fun _ =>
      FreeM.append (slotPointProtocolSpec s.levels) fun _ =>
        repeatProtocolSpec (layerProtocolSpec s.levels) s.levels.layerCount
          (logicalLeafProtocolSpec s.levels s.sources)) :=
  fun point => (sendFieldValues X B s.levels.nonterminalCount (rootVector s z point) point).bind
    (fromSlots s z v point)

/-- The forest reduction after disclosure, starting with the column draw. -/
private def fromWords : OracleScript V B s.Split B
    (FreeM.append (columnPointProtocolSpec s.levels) fun _ =>
      FreeM.append (assertedRootsProtocolSpec s.levels) fun _ =>
        FreeM.append (slotPointProtocolSpec s.levels) fun _ =>
          repeatProtocolSpec (layerProtocolSpec s.levels) s.levels.layerCount
            (logicalLeafProtocolSpec s.levels s.sources)) :=
  fun words => (drawPoint V B s.levels.maxColumnLog words).bind (fromColumns s z words)

/-- The column challenge must hide a fixed false product identity unless parity already fails. -/
private theorem column_step (d : D) (h : ¬ forest s z v d) :
    Pr{let r ← $ᵗ (Fin s.levels.maxColumnLog → F)}[AtColumn s z v r d] ≤
      (s.levels.maxColumnLog : ℝ≥0∞) * fieldAtom := by
  by_cases hp : Parities s.levels z.point (values s.plan.system s.levels d) v
  · exact (prEvent_mono _ _ _ fun _ ht => ht.1).trans
      (column_bad s.levels z.point _ v (fun hr => h ⟨hr, hp⟩))
  · exact (prEvent_eq_zero_of_forall_not _ _ fun _ ht => hp ht.2).trans_le bot_le

/-- The fresh slot draw tests the whole vector of roots, for any prover message. -/
private theorem slot_step (d : D) (h : ¬ AtColumn s z v x d) :
    Pr{let r ← $ᵗ (Fin s.levels.slotLog → F)}[AtSlot s z v x u r d] ≤
      (s.levels.slotLog : ℝ≥0∞) * fieldAtom := by
  by_cases hp : Parities s.levels z.point (values s.plan.system s.levels d) v
  · exact (prEvent_mono _ _ _ fun _ ht => ht.1).trans
      (slot_bad s.levels z.point _ v x u (fun hr => h ⟨hr, hp⟩))
  · exact (prEvent_eq_zero_of_forall_not _ _ fun _ ht => hp ht.2).trans_le bot_le

/-- Slot testing followed by the layer and leaf reductions. -/
private theorem slots_sound :
    (oracleVerifier (fromSlots s z v x)).rbrSoundnessUsing
      {i | AtColumn s z v x i.2} (result s data) ⟨uniformDraw _⟩
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (slotPointProtocolSpec s.levels)
        (fun _ => repeatProtocolSpec (layerProtocolSpec s.levels) s.levels.layerCount
          (logicalLeafProtocolSpec s.levels s.sources))
        (fun _ => (s.levels.slotLog : ℝ≥0∞) * fieldAtom) fun _ =>
          repeatNodes (M := fun _ => ℝ≥0∞) (roles := oracleRoles) (p := layerProtocolSpec s.levels)
            s.levels.layerCount (logicalLeafProtocolSpec s.levels s.sources)
            (fun i => layerRoundError s.levels i) (logicalLeafError s.levels s.sources)) := by
  refine local_sound _ _ _ _ fun roots d hn => ?_
  have hd := draw_sound («B» := B) («X» := U) s.levels.slotLog (AtColumn s z v x)
    (AtSlot s z v x roots) (slot_step s z v x roots)
  have ht := specialize_sound (L := {i | AtSlot s z v x roots i.1 i.2})
    (fun _ => loop s z v) (start s v x roots)
    (fun _ => rootLanguage s z v)
    (fun _ _ h => h) (fun _ => loop_sound s data z v)
  refine ⟨_,_,_,_,_,_,_,roots,d,hn,uniform_bind hd ht,?_⟩
  intro tr ha
  rw [oracleVerifier_validAcceptance_iff] at ha ⊢
  exact ha

/-- Honest roots and the true terminal powers give the loop invariant for every slot point. -/
private theorem honest_start (d : D) (he : exactWords s data z v d) (hu : u = rootVector s z x d)
    (y : Y) : AtSlot s z v x u y d := by
  let b := tables s.plan.system s.levels d
  have hc := true_column s.levels z.point b v x he.2
  refine ⟨initial_claim s.levels z.point _ v x u y hc ?_, true_parities s.levels z.point b v he.2⟩
  intro l
  rw [hu]
  exact (true_left s.levels z.point b x l l.isLt.le).symm

/-- Honest root messages suffice for every column and slot challenge. -/
private theorem slots_complete :
    PerfectlyComplete (fromSlots s z v x)
      {i | exactWords s data z v i.1.2 ∧ i.1.1 = rootVector s z x i.1.2}
      {o | o.1 ∈ result s data} := by
  refine specialize_complete
    (fun roots => fun r : U => (drawPoint U B s.levels.slotLog r).bind fun y =>
      loop s z v (start s v x roots y)) (fun r : U => r)
    (fun roots => {j | exactWords s data z v j.1.2 ∧ roots = rootVector s z x j.1.2})
    (fun _ _ _ h => h) fun roots => ?_
  have hd := draw_complete («B» := B) («X» := U) s.levels.slotLog
    (fun d => exactWords s data z v d ∧ roots = rootVector s z x d)
    (fun y d => d.1 = s.bits data ∧ AtSlot s z v x roots y d)
    (fun d h y => ⟨h.1.1, honest_start s data z v x roots d h.1 h.2 y⟩)
  have ht : PerfectlyComplete (fun y : Y => loop s z v (start s v x roots y))
      {i | i.1.2.1 = s.bits data ∧ AtSlot s z v x roots i.1.1 i.1.2}
      {o | o.1 ∈ result s data} := by
    exact specialize_complete (fun _ => loop s z v) (start s v x roots)
      (fun _ => {i | i.1.2.1 = s.bits data ∧ i.1 ∈ rootLanguage s z v})
      (fun _ _ _ h => h) (fun _ => loop_complete s data z v)
  exact PerfectlyComplete.bind hd ht

/-- The honest vector agrees with the table even when the message is empty. -/
private theorem columns_complete :
    PerfectlyComplete (fromColumns s z v)
      {i | exactWords s data z v i.1.2} {o | o.1 ∈ result s data} := by
  refine specialize_complete (fun point => fun r : X =>
    (sendFieldValues X B s.levels.nonterminalCount (rootVector s z point) r).bind (fromSlots s z v point))
    (fun r : X => r) (fun _ => {j | exactWords s data z v j.1.2})
    (fun _ _ _ h => h) fun point => ?_
  have hs := send_complete («B» := B) («X» := X) s.levels.nonterminalCount
    (rootVector s z point) (exactWords s data z v)
  exact PerfectlyComplete.bind hs (slots_complete s data z v point)

/-- Exact disclosed and committed words suffice for every column challenge. -/
private theorem words_complete :
    PerfectlyComplete (fromWords s z)
      {i | exactWords s data z i.1.1 i.1.2} {o | o.1 ∈ result s data} := by
  refine specialize_complete (fun words => fun r : V =>
    (drawPoint V B s.levels.maxColumnLog r).bind (fromColumns s z words))
    (fun r : V => r) (fun words => {j | exactWords s data z words j.1.2})
    (fun _ _ _ h => h) fun words => ?_
  have hd := draw_complete («B» := B) («X» := V) s.levels.maxColumnLog
    (exactWords s data z words) (fun _ => exactWords s data z words) (fun _ h _ => h)
  exact PerfectlyComplete.bind hd (columns_complete s data z words)

/-- Exact partials transport the terminal evaluation to the input table. -/
private theorem target_eq (d : D) (pos : 0 < z.prime)
    (exactRows : ∀ l ≤ s.levels.nonterminalCount, ∀ j < 2 ^ s.levels.columnLog l,
      (word s.levels (tables s.plan.system s.levels d) v l j).val =
        s.levels.partialSum z.point l (tables s.plan.system s.levels d l) j) :
    s.levels.terminalTarget z.point v =
      multilinearAt z.point (s.plan.system.bitTable z.prime d.1) := by
  let b := tables s.plan.system s.levels d
  rw [terminal_value s.levels z.point b v pos (fun l _ => exactRows l),
    exact_value s.levels z.point b v pos 0 (Nat.zero_le _) (exactRows 0 (Nat.zero_le _))]
  exact inputLevelValue_eq s.plan.system s.levels _ z.point d.1

/-- The honest logical tables agree with every live bit of the standalone packed payload. -/
private theorem packed (bits : s.plan.system.Bits) :
    s.levels.logicalBits bits (s.levels.honestAuxiliaryTables z.point bits) =
      s.levels.levelBits bits (s.levels.honestPayload z.point bits) := by
  funext l i
  cases l with
  | zero => rfl
  | succ l =>
    by_cases live : l < s.levels.nonterminalCount
    · by_cases inside : i < 2 ^ s.levels.logBits (l + 1)
      · rw [payload_read s.levels z.point bits l live i inside]
        simp [ExponentSchedule.logicalBits, live, boundedBits, inside,
          ExponentSchedule.honestAuxiliaryTables]
      · simp [ExponentSchedule.logicalBits, ExponentSchedule.levelBits, live, boundedBits, inside]
    · simp [ExponentSchedule.logicalBits, ExponentSchedule.levelBits, live]

/-- The terminal disclosure on the honest tables passes and leaves all words exact. -/
private theorem terminal_complete (pos : 0 < z.prime) (fit : s.levels.AdmitsModulus z.prime)
    (valid : (z, s.bits data) ∈ bitQueryLanguage s.plan.system) :
    PerfectlyComplete (fun _ : Unit => IntegerStage.logicalTerminalCheck s.plan.system s.levels z)
      {i | i.1.2 = (s.bits data, s.levels.honestAuxiliaryTables z.point (s.bits data))}
      {o | exactWords s data z o.1.1 o.1.2} := by
  rintro ⟨_, d⟩ w original obs run
  change d = _ at original
  subst d
  let b := s.levels.logicalBits (s.bits data) (s.levels.honestAuxiliaryTables z.point (s.bits data))
  have rows := honest_words s.levels z.point b pos fit (by
    unfold b
    rw [packed]
    exact honest_chain s.levels z.point _ _ (fun _ => rfl))
  have target : s.levels.terminalTarget z.point (s.levels.honestTerminalPartials z.point b) =
      z.value := (target_eq s z _ (s.bits data, s.levels.honestAuxiliaryTables z.point (s.bits data))
        pos rows).trans (Eq.symm valid)
  simp only [jointRun, IntegerStage.logicalTerminalCheck, withInputOracles, jointRunAux_send,
    liftUnif_pure, pure_bind, jointRunAux_finish, simulateQ_pure] at run
  obtain rfl := OracleComp.eq_of_mem_support_pure _ run
  refine ⟨?_, rfl, rows⟩
  erw [decide_eq_true fit, decide_eq_true target]
  rfl

/-- Composing the disclosure and all point draws gives the true configured pieces. -/
theorem complete (pos : 0 < z.prime) (fit : s.levels.AdmitsModulus z.prime)
    (valid : (z, s.bits data) ∈ bitQueryLanguage s.plan.system) :
    PerfectlyComplete (fun _ : Unit =>
      IntegerStage.bindRecordLeaves s.plan.system s.levels s.catalogue.binding z)
      {i | i.1.2 = (s.bits data, s.levels.honestAuxiliaryTables z.point (s.bits data))}
      {o | o.1 ∈ result s data} := by
  exact PerfectlyComplete.bind (terminal_complete s data z pos fit valid) (words_complete s data z)

/-- True root and parity equations recover the input even on arbitrary successor tables. -/
private theorem terminal_sound (pos : 0 < z.prime) (fit : s.levels.AdmitsModulus z.prime) :
    (oracleVerifier (fun _ : Unit =>
      IntegerStage.logicalTerminalCheck s.plan.system s.levels z)).rbrSoundnessUsing
      {i | (z, i.2.1) ∈ bitQueryLanguage s.plan.system} {o | forest s z o.1 o.2}
      ⟨uniformDraw (terminalPartialsProtocolSpec s.levels)⟩ (fun _ => 0) := by
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨_,d⟩ outside =>
    .messageKeep fun words => .done fun _ accepted => outside ?_
  obtain ⟨checks, roots, parities⟩ := (oracleVerifier_validAcceptance_iff
    (fun _ : Unit => IntegerStage.logicalTerminalCheck s.plan.system s.levels z)
      () d ⟨words, ⟨⟩⟩ _).mp accepted
  have target : s.levels.terminalTarget z.point words = z.value :=
    of_decide_eq_true (checks _ (List.mem_cons_of_mem _ List.mem_cons_self))
  let b := tables s.plan.system s.levels d
  let t := values s.plan.system s.levels d
  have equations := checks_of_roots s.levels z.point t b words (fun _ _ => rfl) roots parities
  refine target.symm.trans (target_eq s z words d pos ?_)
  intro l live j inside
  exact (checks_bits s.levels z.point t b words pos fit l j live (fun _ => rfl)).mp
    (equations l j live inside)

/-- The two point draws, the layer loop and the leaf combination use the configured ledger. -/
theorem sound (pos : 0 < z.prime) (fit : s.levels.AdmitsModulus z.prime) :
    (oracleVerifier (fun _ : Unit =>
      IntegerStage.bindRecordLeaves s.plan.system s.levels s.catalogue.binding z)).rbrSoundnessUsing
      {i | (z, i.2.1) ∈ bitQueryLanguage s.plan.system} (result s data)
      ⟨uniformDraw (logicalArgumentProtocolSpec s.levels s.sources)⟩ s.openingError := by
  have roots := fun (words : V) =>
    specialize_sound (L := {i | AtColumn s z words i.1 i.2})
      (fun point => fun r : X =>
        (sendFieldValues X B s.levels.nonterminalCount (rootVector s z point) r).bind
          (fromSlots s z words point))
      (fun point : X => point) (fun point => {i | AtColumn s z words point i.2})
      (fun _ _ h => h) (fun point => uniform_bind
        (send_sound s.levels.nonterminalCount (rootVector s z point)
          (AtColumn s z words point)) (slots_sound s data z words point))
  have columns := specialize_sound (L := {i | forest s z i.1 i.2})
      (fun words => fun r : V =>
        (drawPoint V B s.levels.maxColumnLog r).bind (fromColumns s z words))
      (fun words : V => words) (fun words => {i | forest s z words i.2})
      (fun _ _ h => h) (fun words => uniform_bind
        (draw_sound s.levels.maxColumnLog (forest s z words)
          (AtColumn s z words) (column_step s z words)) (roots words))
  exact uniform_bind (terminal_sound s z pos fit) columns

end BinaryJoltQed.Piop.Integer.StageChecks
