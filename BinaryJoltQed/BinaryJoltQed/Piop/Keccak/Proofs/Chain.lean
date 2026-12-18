import BinaryJoltQed.Piop.Keccak.Defs.Chain
import BinaryJoltQed.Piop.Keccak.Proofs.Opening

/-!
# Completeness and soundness of the Keccak GKR chain and reduction

The chain composes `depth` layers, and the reduction adds the head and the tail. Together with
`instance_lift`, `reduction_sound` bounds the chance that a false chain passes the reduction and
its openings. `reduction_sound_boundary` needs only the boundary openings. Its relation leaves out
the output table, which `output_opening_sound` covers.

## Main statements

* `firstClaim_holds_iff`: the first claim in terms of lane words.
* `chain_complete`, `chain_sound`: the chain of layers.
* `reduction_complete`, `reduction_sound`, `reduction_sound_boundary`: the whole reduction.
-/

namespace BinaryJoltQed.Piop.Keccak

open scoped ENNReal

variable {F : Type} [Field F]

/-- The first claim holds on the segment ends iff its value is a head-weighted sum. The sum runs
over the lane words of the segment ends at the caller's instance point
(`crates/binary-jolt-keccak-gkr/src/verify.rs::verify_head`). -/
theorem firstClaim_holds_iff (params : Params F) {shape : Shape} (output : OutputClaim shape F)
    (committed : F) (head : HeadChallenges shape F) (start : States) :
    (firstClaim params output committed head).Holds (levelStates shape start 0) ↔
      committed +
          eqAt head.1 (shape.segments - 1) *
            ∑ lane : Fin 25, eqAt head.2 lane.val * output.lanes lane =
        ∑ m : Fin shape.segments, eqAt head.1 m.val * ∑ lane : Fin 25,
          eqAt head.2 lane.val * laneValue params.wordBasis output.point
            (fun inst => levelStates shape start 0 inst m.val) lane := by
  have hpoint : joinInstance (shape := shape) (lowPart output.point) (packPart output.point) =
      output.point := by
    funext i
    unfold joinInstance
    split
    · rfl
    · simp [packPart, Nat.sub_add_cancel (show 4 ≤ i.val by omega)]
  have hweight (i : ℕ) :
      eqAt output.point i = eqAt (lowPart output.point) (i % 16) *
        eqAt (packPart output.point) (i / 16) := by
    rw [← eqAt_joinInstance, hpoint]
  unfold Claim.Holds
  simp only [firstClaim]
  apply iff_of_eq
  congr 1
  rw [Finset.sum_comm, ← sum_pad shape.segments_le]
  refine Finset.sum_congr rfl fun m _ => ?_
  split
  · simp only [laneValue, Finset.mul_sum]
    conv_rhs => rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => ?_
    have hi := shape.packIndex_lt i
    rw [sum_position]
    simp only [word, Finset.mul_sum, eqAt_append _ _ hi, hweight]
    refine Finset.sum_congr rfl fun lane _ => Finset.sum_congr rfl fun z _ => ?_
    have hz : (position lane z).val % 64 = z.val := by
      simp [position, Nat.mod_eq_of_lt z.isLt]
    have hl : (position lane z).val / 64 = lane.val := by
      change (64 * lane.val + z.val) / 64 = lane.val
      omega
    rw [outputWeights, hz, hl]
    ac_rfl
  · simp [levelStates, ‹¬_›, bitValue, show (0 : ZMod 2) ≠ 1 by decide]

section Prefix

variable [DecidableEq F] (params : Params F) {shape : Shape} (claim : Claim shape F)

/-- Verifier state after the first `k` layers, retaining failure as `none`. -/
private def chainPrefix (prover : ChainProver shape F params.rmfe.productBits)
    (r : Fin shape.depth → LayerChallenges shape F) (k : ℕ) : Option (Claim shape F) :=
  ((List.finRange shape.depth).take k).foldlM
    (fun c j => verifyLayer params j c (prover.messages r j) (r j)) claim

/-- At full depth the prefix is exactly the chain verifier. -/
private theorem chainPrefix_depth (prover : ChainProver shape F params.rmfe.productBits)
    (r : Fin shape.depth → LayerChallenges shape F) :
    chainPrefix params claim prover r shape.depth =
      verifyChain params claim (prover.messages r) r := by
  unfold chainPrefix verifyChain
  rw [List.take_of_length_le (by simp)]

/-- A new layer runs only if the preceding prefix has not rejected. -/
private theorem chainPrefix_succ (prover : ChainProver shape F params.rmfe.productBits)
    (r : Fin shape.depth → LayerChallenges shape F) (k : ℕ) (hk : k < shape.depth) :
    chainPrefix params claim prover r (k + 1) =
      (chainPrefix params claim prover r k).bind fun c =>
        verifyLayer params ⟨k, hk⟩ c (prover.messages r ⟨k, hk⟩) (r ⟨k, hk⟩) := by
  have hl : k < (List.finRange shape.depth).length := by simpa using hk
  unfold chainPrefix
  rw [List.take_succ_eq_append_getElem hl, List.foldlM_append, List.getElem_finRange]
  simp

omit [DecidableEq F] in
/-- A prefix of draws is invariant under changes at later indices. -/
private theorem layersBefore_congr {r t : Fin shape.depth → LayerChallenges shape F}
    {k : ℕ} (hr : ∀ i : Fin shape.depth, i.val < k → r i = t i) :
    layersBefore r k = layersBefore t k := by
  funext i
  unfold layersBefore
  split
  · exact hr _ ‹_›
  · rfl

/-- Changing either strategies or challenges beyond a prefix leaves the prefix state intact. -/
private theorem chainPrefix_congr {p q : ChainProver shape F params.rmfe.productBits}
    {r t : Fin shape.depth → LayerChallenges shape F} (k : ℕ) (hk : k ≤ shape.depth)
    (hp : ∀ i : Fin shape.depth, i.val < k → p i = q i)
    (hr : ∀ i : Fin shape.depth, i.val < k → r i = t i) :
    chainPrefix params claim p r k = chainPrefix params claim q t k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    have hr' : ∀ i : Fin shape.depth, i.val < k → r i = t i :=
      fun i hi => hr i (Nat.lt_succ_of_lt hi)
    rw [chainPrefix_succ _ _ _ _ k hk, chainPrefix_succ _ _ _ _ k hk,
      ih (Nat.le_of_succ_le hk) (fun i hi => hp i (Nat.lt_succ_of_lt hi)) hr']
    simp only [ChainProver.messages, hp ⟨k, hk⟩ (Nat.lt_succ_self k),
      hr ⟨k, hk⟩ (Nat.lt_succ_self k), layersBefore_congr hr']

end Prefix

/-- An honest prover makes the chain accept against every challenge, and the last claim holds on
the segment starts. The first claim must hold on the segment ends
(`crates/binary-jolt-keccak-gkr/src/backend.rs::ProvingClaim::prove_layer`). -/
theorem chain_complete [DecidableEq F] [CharP F 2] (params : Params F)
    (hcorrect : params.rmfe.Correct) {shape : Shape} (claim : Claim shape F) (start : States)
    (hholds : claim.Holds (levelStates shape start 0)) :
    ∃ prover : ChainProver shape F params.rmfe.productBits,
      ∀ challenges : Fin shape.depth → LayerChallenges shape F,
        ∃ last, verifyChain params claim (prover.messages challenges) challenges = some last ∧
          last.Holds (levelStates shape start shape.depth) := by
  classical
  have honest (k : ℕ) (hk : k ≤ shape.depth) :
      ∃ p : ChainProver shape F params.rmfe.productBits,
        ∀ r, ∃ c, chainPrefix params claim p r k = some c ∧
          c.Holds (levelStates shape start k) := by
    induction k with
    | zero =>
      exact ⟨fun _ _ => ⟨0, 0, 0, 0⟩, fun _ => ⟨claim, rfl, hholds⟩⟩
    | succ k ih =>
      obtain ⟨p, hp⟩ := ih (Nat.le_of_succ_le hk)
      choose c hc htrue using hp
      let step : Fin shape.depth := ⟨k, hk⟩
      have hnext (r) := layer_complete params hcorrect step (c r)
        (levelStates shape start (k + 1)) (by
          rw [levelStates_succ shape start step.isLt]
          exact htrue r)
      choose next hnext using hnext
      let q := Function.update p step next
      refine ⟨q, fun r => ?_⟩
      have hprefix : chainPrefix params claim q r k =
          chainPrefix params claim p (layersBefore r k) k := by
        apply chainPrefix_congr _ _ _ (Nat.le_of_succ_le hk)
        · exact fun i hi => Function.update_of_ne (Fin.ne_of_lt hi) _ _
        · intro i hi
          simp [layersBefore, hi]
      rw [chainPrefix_succ _ _ _ _ k hk, hprefix, hc]
      simpa only [Option.bind_some, ChainProver.messages, q, step, Function.update_self] using
        hnext (layersBefore r k) (r step)
  simpa only [chainPrefix_depth] using honest shape.depth le_rfl

/-- Suppose the first claim is false on the segment ends. Then against challenges from
`chainSpace`, any adaptive prover rarely gets an accepted last claim that holds on the segment
starts. The probability is at most `chainError`, the union of the errors in `chain_rbr`
(`crates/binary-jolt-keccak-gkr/src/verify.rs::verify`). -/
theorem chain_sound [Fintype F] [DecidableEq F] [CharP F 2] (params : Params F)
    (hcorrect : params.rmfe.Correct) {shape : Shape} (claim : Claim shape F) (start : States)
    (prover : ChainProver shape F params.rmfe.productBits)
    (hfalse : ¬ claim.Holds (levelStates shape start 0)) :
    uniformProb (chainSpace params shape)
        (fun challenges => ∃ last,
          verifyChain params claim (prover.messages challenges) challenges = some last ∧
            last.Holds (levelStates shape start shape.depth)) ≤
      chainError params shape := by
  classical
  let good (r : Fin shape.depth → LayerChallenges shape F) (k : ℕ) :=
    ∃ c, chainPrefix params claim prover r k = some c ∧ c.Holds (levelStates shape start k)
  let transition (i : Fin shape.depth) (r) := ¬good r i.val ∧ good r (i.val + 1)
  refine (uniformProb_mono (Q := fun r => ∃ i, transition i r) ?_).trans
    (uniformProb_exists _ transition ?_)
  · intro r hr
    have hend : good r shape.depth := by simpa only [good, chainPrefix_depth] using hr
    by_contra hnone
    have hbad (k : ℕ) (hk : k ≤ shape.depth) : ¬good r k := by
      induction k with
      | zero =>
        rintro ⟨c, hc, htrue⟩
        have : claim = c := Option.some.inj hc
        exact hfalse (this.symm ▸ htrue)
      | succ k ih =>
        exact fun h => hnone ⟨⟨k, hk⟩, ih (Nat.le_of_succ_le hk), h⟩
    exact hbad shape.depth le_rfl hend
  · intro i
    apply uniformProb_update _ i
    intro r
    let p := prover i (layersBefore r i.val)
    have hprefix (y) : chainPrefix params claim prover (Function.update r i y) i.val =
        chainPrefix params claim prover r i.val :=
      chainPrefix_congr _ _ _ i.isLt.le (fun _ _ => rfl)
        (fun _ hj => Function.update_of_ne (Fin.ne_of_lt hj) _ _)
    have hbefore (y) : layersBefore (Function.update r i y) i.val = layersBefore r i.val :=
      layersBefore_congr (fun _ hj => Function.update_of_ne (Fin.ne_of_lt hj) _ _)
    have hstep (y) (hy : transition i (Function.update r i y)) :
        ∃ c, chainPrefix params claim prover r i.val = some c ∧
          ¬c.Holds (levelStates shape start i.val) ∧
          ∃ next, verifyLayer params i c (p.messages y) y = some next ∧
            next.Holds (levelStates shape start (i.val + 1)) := by
      obtain ⟨hbad, next, hn, htrue⟩ := hy
      rw [chainPrefix_succ _ _ _ _ _ i.isLt, hprefix] at hn
      simp only [ChainProver.messages, hbefore, Function.update_self] at hn
      cases he : chainPrefix params claim prover r i.val with
      | none => simp [he] at hn
      | some c =>
        refine ⟨c, rfl, fun h => hbad ⟨c, (hprefix _).trans he, h⟩, next, ?_, htrue⟩
        simpa only [he, Option.bind_some] using hn
    by_cases hex : ∃ y, transition i (Function.update r i y)
    · obtain ⟨y, hy⟩ := hex
      obtain ⟨c, hc, hbad, _⟩ := hstep y hy
      refine (uniformProb_mono ?_).trans (layer_sound params hcorrect i c
        (levelStates shape start (i.val + 1)) p (by rwa [levelStates_succ _ _ i.isLt]))
      intro z hz
      obtain ⟨d, hd, _, hnext⟩ := hstep z hz
      rwa [Option.some.inj (hc.symm.trans hd)]
    · simp [uniformProb, fun y => show ¬transition i (Function.update r i y) from
        fun hy => hex ⟨y, hy⟩]

/-- The table of expected segment ends uses the next start, then the caller's final lanes. -/
private def expectedLanes (params : Params F) {shape : Shape} (output : OutputClaim shape F)
    (start : States) (m : ℕ) (lane : Fin 25) : F :=
  if m + 1 < shape.segments then
    laneValue params.wordBasis output.point (fun inst => start inst (m + 1)) lane
  else output.lanes lane

/-- A true middle scalar makes the first claim exactly the batched table equality. -/
private theorem head_iff (params : Params F) {shape : Shape} (output : OutputClaim shape F)
    (start : States) (head : HeadChallenges shape F) :
    (firstClaim params output (middleValue params output start head) head).Holds
        (levelStates shape start 0) ↔
      (∑ m : Fin shape.segments, eqAt head.1 m.val * ∑ lane : Fin 25,
        eqAt head.2 lane.val * expectedLanes params output start m.val lane) =
      ∑ m : Fin shape.segments, eqAt head.1 m.val * ∑ lane : Fin 25,
        eqAt head.2 lane.val * laneValue params.wordBasis output.point
          (fun inst => levelStates shape start 0 inst m.val) lane := by
  rw [firstClaim_holds_iff]
  apply iff_of_eq
  congr 1
  let f (m : ℕ) := eqAt head.1 m * ∑ lane : Fin 25,
    eqAt head.2 lane.val * expectedLanes params output start m lane
  rw [Fin.sum_univ_eq_sum_range f]
  have hp := shape.segments_pos
  have hsplit : ∑ m ∈ Finset.range shape.segments, f m =
      (∑ m ∈ Finset.range (shape.segments - 1), f m) + f (shape.segments - 1) := by
    rw [← Finset.sum_range_succ, Nat.sub_add_cancel hp]
  rw [hsplit, ← Fin.sum_univ_eq_sum_range]
  congr 1
  · refine Finset.sum_congr rfl fun m _ => ?_
    simp [f, expectedLanes, show m.val + 1 < shape.segments by omega]
  · simp [f, expectedLanes, Nat.sub_add_cancel hp]

/-- With one segment both the verifier scalar and the true middle sum vanish. -/
private theorem committed_eq_middle (params : Params F) {shape : Shape}
    (output : OutputClaim shape F) (start : States) (head : HeadChallenges shape F)
    (message : Fin shape.middleCount → F)
    (h : 1 < shape.segments →
      committedScalar shape message = middleValue params output start head) :
    committedScalar shape message = middleValue params output start head := by
  by_cases hm : 1 < shape.segments
  · exact h hm
  · simp [committedScalar, hm, middleValue, show shape.segments - 1 = 0 by omega]

/-- The output opening is fixed by the head and the caller on every successful tail. -/
private theorem tail_output [DecidableEq F] (params : Params F) {shape : Shape}
    (output : OutputClaim shape F) (head : HeadChallenges shape F) (committed : F)
    (claim : Claim shape F) (messages : TailMessages shape F) (challenges : TailChallenges shape F)
    {claims : Claims shape F}
    (h : verifyTail params output head committed claim messages challenges = some claims) :
    claims.output = wordClaim params.wordBasis (Fin.append output.point head.2)
      (∑ lane : Fin 25, eqAt head.2 lane.val * output.lanes lane) := by
  obtain ⟨middle, low, slot, rho⟩ := challenges
  dsimp only [verifyTail] at h
  split at h
  · contradiction
  · split at h
    · cases h
      rfl
    · contradiction

/-- An honest prover makes the reduction accept against every challenge with true openings. The
output claim must hold, the field has characteristic two, the packing is correct and the word
tail is defined (`crates/binary-jolt-keccak-gkr/src/backend.rs::GkrSchedule::prove_head`). -/
theorem reduction_complete [DecidableEq F] [CharP F 2] (params : Params F)
    (hcorrect : params.rmfe.Correct) (htail : params.WordTailDefined) {shape : Shape}
    (output : OutputClaim shape F) (start : States) (outputs : ℕ → BitState)
    (hholds : output.Holds params start outputs) :
    ∃ prover : ReductionProver shape F params.rmfe.productBits,
      ∀ challenges : ReductionChallenges shape F,
        ∃ claims, verifyReduction params output (prover.messages challenges) challenges =
            some claims ∧
          claims.Holds start outputs := by
  classical
  let message (head : HeadChallenges shape F) (_ : Fin shape.middleCount) :=
    middleValue params output start head
  have hmiddle (head) : committedScalar shape (message head) =
      middleValue params output start head :=
    committed_eq_middle _ _ _ _ _ (fun h => by simp [committedScalar, message, h])
  let first (head) := firstClaim params output (committedScalar shape (message head)) head
  have hfirst (head) : (first head).Holds (levelStates shape start 0) := by
    unfold first
    rw [hmiddle, head_iff]
    refine Finset.sum_congr rfl fun m _ => congrArg (_ * ·) (Finset.sum_congr rfl fun lane _ => ?_)
    unfold expectedLanes
    split
    · rw [hholds.1.1 m.val ‹_› lane]
    · rw [show m.val = shape.segments - 1 by omega, hholds.1.2 lane]
  choose chain hchain using fun head =>
    chain_complete params hcorrect (first head) start (hfirst head)
  choose last hlast htrue using hchain
  choose tail htail' using fun head r =>
    tail_complete params (fun _ => htail) output head (committedScalar shape (message head))
      (last head r) start (htrue head r) (fun _ => hmiddle head)
  refine ⟨⟨message, chain, tail⟩, ?_⟩
  rintro ⟨head, r, t⟩
  obtain ⟨claims, hv, hb⟩ := htail' head r t
  refine ⟨claims, ?_, hb, ?_⟩
  · have hrun := hlast head r
    unfold first at hrun
    simpa only [verifyReduction, ReductionProver.messages, hrun] using hv
  · rw [tail_output _ _ _ _ _ _ _ hv]
    exact output_opening_complete params htail output outputs hholds.2 head.2

/-- Two different rectangular tables can collide only in the segment batch of a
differing lane, or in the final lane batch. -/
private theorem head_collision [Fintype F] [DecidableEq F] {shape : Shape}
    (a b : Fin shape.segments → Fin 25 → F) (hne : a ≠ b) :
    uniformProb Finset.univ (fun head : HeadChallenges shape F =>
      (∑ m, eqAt head.1 m.val * ∑ l, eqAt head.2 l.val * a m l) =
        ∑ m, eqAt head.1 m.val * ∑ l, eqAt head.2 l.val * b m l) ≤
      ((shape.segLog + 5 : ℕ) : ℝ≥0∞) / (Fintype.card F : ℝ≥0∞) := by
  classical
  obtain ⟨m, hm⟩ := Function.ne_iff.mp hne
  obtain ⟨l, hl⟩ := Function.ne_iff.mp hm
  let col (x : Fin shape.segLog → F) (u : Fin shape.segments → Fin 25 → F) (i : Fin 25) :=
    ∑ j, eqAt x j.val * u j i
  rw [← Finset.univ_product_univ, Nat.cast_add, ENNReal.add_div]
  apply uniformProb_prod (fun x => col x a l = col x b l)
  · exact eqAt_collision shape.segments_le (fun j => a j l) (fun j => b j l)
      (fun h => hl (congrFun h m))
  · intro x hx
    refine (uniformProb_mono ?_).trans
      (eqAt_collision (n := 5) (by decide) (col x a) (col x b) (fun h => hx (congrFun h l)))
    intro y hy
    have hsum (u : Fin shape.segments → Fin 25 → F) :
        (∑ j, eqAt x j.val * ∑ i, eqAt y i.val * u j i) = ∑ i, eqAt y i.val * col x u i := by
      simp only [col, Finset.mul_sum]
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => mul_left_comm _ _ _
    exact (hsum a).symm.trans (hy.trans (hsum b))

/-- Honest committed scalars bind the head to the segment relation. -/
private theorem head_sound [Fintype F] [DecidableEq F] (params : Params F) {shape : Shape}
    (output : OutputClaim shape F) (start : States) (hfalse : ¬ output.SegmentsHold params start) :
    uniformProb Finset.univ (fun head : HeadChallenges shape F =>
      (firstClaim params output (middleValue params output start head) head).Holds
        (levelStates shape start 0)) ≤
      ((shape.segLog + 5 : ℕ) : ℝ≥0∞) / (Fintype.card F : ℝ≥0∞) := by
  let a (m : Fin shape.segments) := expectedLanes params output start m.val
  let b (m : Fin shape.segments) := laneValue params.wordBasis output.point
    (fun inst => levelStates shape start 0 inst m.val)
  have hne : a ≠ b := by
    intro h
    apply hfalse
    constructor
    · intro m hm lane
      have he := congrFun (congrFun h ⟨m, by omega⟩) lane
      simpa [a, b, expectedLanes, hm] using he.symm
    · intro lane
      have hp := shape.segments_pos
      have he := congrFun (congrFun h ⟨shape.segments - 1, by omega⟩) lane
      simpa [a, b, expectedLanes, Nat.sub_add_cancel hp] using he.symm
  exact (uniformProb_mono (fun head => (head_iff params output start head).mp)).trans
    (head_collision (shape := shape) a b hne)

/-- Suppose the segment part of the output claim is false. Then against challenges from
`reductionSpace` any adaptive prover gets accepted true boundary openings with probability at
most `(segLog + 5) / |F|` plus the chain and tail errors. The output table plays no part. The
field has characteristic two and the packing is correct. The word tail must be defined only for
more than one segment (`crates/binary-jolt-keccak-gkr/src/verify.rs::verify`). -/
theorem reduction_sound_boundary [Fintype F] [DecidableEq F] [CharP F 2] (params : Params F)
    (hcorrect : params.rmfe.Correct) {shape : Shape}
    (htail : 1 < shape.segments → params.WordTailDefined)
    (output : OutputClaim shape F) (start : States)
    (prover : ReductionProver shape F params.rmfe.productBits)
    (hfalse : ¬ output.SegmentsHold params start) :
    uniformProb (reductionSpace params shape)
        (fun challenges => ∃ claims,
          verifyReduction params output (prover.messages challenges) challenges = some claims ∧
            claims.BoundaryHolds start) ≤
      ((shape.segLog + 5 : ℕ) : ℝ≥0∞) / (Fintype.card F : ℝ≥0∞) + chainError params shape +
        tailError F shape := by
  classical
  unfold reductionSpace
  rw [add_assoc]
  refine uniformProb_prod _ (head_sound params output start hfalse) ?_
  intro head hhead
  let committed := committedScalar shape (prover.committed head)
  let first := firstClaim params output committed head
  let run := fun r => verifyChain params first ((prover.chain head).messages r) r
  let good (r) := ∃ last, run r = some last ∧ last.Holds (levelStates shape start shape.depth)
  refine uniformProb_prod
    (fun r => committed = middleValue params output start head ∧ good r) ?_ ?_
  · by_cases h : committed = middleValue params output start head
    · have hf : ¬ first.Holds (levelStates shape start 0) := by
        unfold first
        rwa [h]
      exact (uniformProb_mono fun _ hgood => hgood.2).trans
        (chain_sound params hcorrect first start (prover.chain head) hf)
    · simp [h, uniformProb]
  · intro r hbad
    cases hr : run r with
    | none =>
      have hreject (t : TailChallenges shape F) :
          verifyReduction params output (prover.messages (head, r, t)) (head, r, t) = none := by
        unfold run first committed at hr
        simp only [verifyReduction, ReductionProver.messages, hr]
      simp [uniformProb, hreject]
    | some last =>
      have hf : ¬ last.Holds (levelStates shape start shape.depth) ∨
          (1 < shape.segments ∧ committed ≠ middleValue params output start head) := by
        by_cases ht : last.Holds (levelStates shape start shape.depth)
        · have hne : committed ≠ middleValue params output start head :=
            fun he => hbad ⟨he, last, hr, ht⟩
          exact Or.inr ⟨by
            by_contra hn
            exact hne (committed_eq_middle params output start head (prover.committed head)
              (fun h => (hn h).elim)), hne⟩
        · exact Or.inl ht
      unfold run first committed at hr
      simp only [verifyReduction, ReductionProver.messages, hr]
      exact tail_sound params htail output head committed last start (prover.tail head r) hf

/-- If the output claim is false, then against challenges from `reductionSpace` any adaptive
prover gets accepted true openings with probability at most `reductionError`. The openings
include the output opening on the output table. The field has characteristic two, the packing is
correct and the word tail is defined (`crates/binary-jolt-keccak-gkr/src/verify.rs::verify`). -/
theorem reduction_sound [Fintype F] [DecidableEq F] [CharP F 2] (params : Params F)
    (hcorrect : params.rmfe.Correct) (htail : params.WordTailDefined) {shape : Shape}
    (output : OutputClaim shape F) (start : States) (outputs : ℕ → BitState)
    (prover : ReductionProver shape F params.rmfe.productBits)
    (hfalse : ¬ output.Holds params start outputs) :
    uniformProb (reductionSpace params shape)
        (fun challenges => ∃ claims,
          verifyReduction params output (prover.messages challenges) challenges = some claims ∧
            claims.Holds start outputs) ≤
      reductionError params shape := by
  classical
  by_cases hs : output.SegmentsHold params start
  · have hm : ¬ output.OutputsMatch params outputs := fun h => hfalse ⟨hs, h⟩
    let matchesLane (y : Fin 5 → F) :=
      (wordClaim params.wordBasis (Fin.append output.point y)
        (∑ l, eqAt y l.val * output.lanes l)).Holds (outputTable shape.nLog outputs)
    have hhead :
        uniformProb Finset.univ (fun head : HeadChallenges shape F => matchesLane head.2) ≤
        5 / (Fintype.card F : ℝ≥0∞) := by
      rw [← Finset.univ_product_univ, ← zero_add (5 / _ : ℝ≥0∞)]
      exact uniformProb_prod (fun _ => False) (by simp [uniformProb])
        (fun _ _ => output_opening_sound params htail output outputs hm)
    have hbound : 5 / (Fintype.card F : ℝ≥0∞) + 0 ≤ reductionError params shape := by
      rw [add_zero]
      refine (ENNReal.div_le_div_right ?_ _).trans (le_self_add.trans le_self_add)
      exact_mod_cast (show 5 ≤ shape.segLog + 10 by omega)
    refine le_trans ?_ hbound
    unfold reductionSpace
    refine uniformProb_prod _ hhead ?_
    intro head hbad
    have hfail (rt : (Fin shape.depth → LayerChallenges shape F) × TailChallenges shape F) :
        ¬ ∃ claims, verifyReduction params output (prover.messages (head, rt)) (head, rt) =
          some claims ∧ claims.Holds start outputs := by
      obtain ⟨r, t⟩ := rt
      rintro ⟨claims, hv, _, hout⟩
      dsimp only [verifyReduction, ReductionProver.messages] at hv
      split at hv
      · contradiction
      · rw [tail_output _ _ _ _ _ _ _ hv] at hout
        exact hbad hout
    simp [uniformProb, hfail]
  · refine (uniformProb_mono ?_).trans
      ((reduction_sound_boundary params hcorrect (fun _ => htail) output start prover hs).trans ?_)
    · rintro r ⟨claims, hv, hb, _⟩
      exact ⟨claims, hv, hb⟩
    · unfold reductionError
      exact add_le_add (add_le_add (ENNReal.div_le_div_right (Nat.cast_le.mpr (by omega)) _)
        le_rfl) le_rfl

end BinaryJoltQed.Piop.Keccak
