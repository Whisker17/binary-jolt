import BinaryJoltQed.Piop.Integer.Exponent.Defs.Ledger

/-!
# Ordered challenge errors of the exponent transcript

The exponent transcript and the ledger assign the same error to each challenge in draw order.
-/

namespace BinaryJoltQed.Piop.Integer

open scoped ENNReal NNReal
open Interactive Interaction PFunctor FreeM
open BF128Ghash (ConcreteBF128Ghash)
open Generic.Transcript (challengeEntries)

/-- Prices in transcript order, keeping only challenge nodes. -/
private def prices {p : OracleProtocolSpec} (f : ChallengeNode oracleRoles p → ℝ≥0∞)
    (tr : OracleTranscript p) : List ℝ≥0∞ :=
  (challengeEntries tr).map fun e => f e.1

/-- Appending transcripts concatenates the prices assigned by the combined node function. -/
private theorem prices_append (p q : OracleProtocolSpec) (f : ChallengeNode oracleRoles p → ℝ≥0∞)
    (g : ChallengeNode oracleRoles q → ℝ≥0∞) (t : OracleTranscript p) (u : OracleTranscript q) :
    prices (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles p (fun _ => q) f (fun _ => g))
      (Generic.Transcript.append p (fun _ => q) t u) = prices f t ++ prices g u := by
  induction p using FreeM.rec with
  | pure a => rfl
  | liftBind a next ih =>
    obtain ⟨x, t⟩ := t
    let b := oracleRoles.toFunB a x
    have h := ih b (fun c => f (ChallengeNode.child b c)) t
    unfold prices at h ⊢
    simp only [Generic.Transcript.append, PathAlong.append, FreeM.append, challengeEntries] at h ⊢
    split <;> simp only [List.map_cons, List.cons_append, List.map_map, Function.comp_def]
    · exact congrArg (List.cons _) h
    · exact h

/-- A fixed sequence of prices on every transcript. -/
private def Priced (p : OracleProtocolSpec) (f : ChallengeNode oracleRoles p → ℝ≥0∞)
    (l : List ℝ≥0∞) : Prop := ∀ t : OracleTranscript p, prices f t = l

/-- Combine two transcript-independent price sequences. -/
private theorem Priced.append {p q : OracleProtocolSpec} {f : ChallengeNode oracleRoles p → ℝ≥0∞}
    {g : ChallengeNode oracleRoles q → ℝ≥0∞} {l r : List ℝ≥0∞}
    (hp : Priced p f l) (hq : Priced q g r) :
    Priced (FreeM.append p (fun _ => q))
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles p (fun _ => q) f (fun _ => g)) (l ++ r) := by
  intro t
  rw [← Generic.Transcript.append_split p (fun _ => q) t, prices_append, hp, hq]

/-- A loop appends each iteration's errors in increasing index order, then the tail. -/
private theorem priced_loop (p : ℕ → OracleProtocolSpec)
    (f : (i : ℕ) → ChallengeNode oracleRoles (p i) → ℝ≥0∞)
    (l : ℕ → List ℝ≥0∞) (hp : ∀ i, Priced (p i) (f i) (l i)) (n : ℕ)
    {q : OracleProtocolSpec} {g : ChallengeNode oracleRoles q → ℝ≥0∞} {r : List ℝ≥0∞}
    (hq : Priced q g r) :
    Priced (Choreo.repeatProtocolSpec p n q)
      (Choreo.repeatNodes (M := fun _ => ℝ≥0∞) (roles := oracleRoles)
        (p := p) n q (fun i => f i) g) ((List.range n).flatMap l ++ r) := by
  induction n generalizing q r with
  | zero => exact hq
  | succ n ih =>
    rw [List.range_succ, List.flatMap_append, List.flatMap_singleton, List.append_assoc]
    exact ih ((hp n).append hq)

/-- Each codec round contributes exactly its degree divided by the field size. -/
private theorem priced_rounds (n : ℕ) :
    Priced (layerCodec.sumcheckProtocolSpec n) (layerCodec.sumcheckRbrError n)
      (List.replicate n (((4 : ℝ≥0) / Fintype.card ConcreteBF128Ghash : ℝ≥0) : ℝ≥0∞)) := by
  induction n with
  | zero => intro t; rfl
  | succ n ih =>
    have h : Priced layerCodec.roundProtocolSpec
        (fun _ => (((4 : ℝ≥0) / Fintype.card ConcreteBF128Ghash : ℝ≥0) : ℝ≥0∞))
        [(((4 : ℝ≥0) / Fintype.card ConcreteBF128Ghash : ℝ≥0) : ℝ≥0∞)] := by
      rintro ⟨_, _, _⟩
      rfl
    rw [List.replicate_succ]
    exact h.append ih

/-- The error of a binary draw in the ledger's units. -/
private theorem node_price (n : ℕ) : Ledger.nodeError n = (n : ℝ≥0∞) * fieldAtom := by
  have h : Fintype.card ConcreteBF128Ghash = 2 ^ 128 := field_card_eq_two_pow_128
  simp only [Ledger.nodeError, Ledger.fieldSize, fieldAtom, h, div_eq_mul_inv, Nat.cast_pow,
    Nat.cast_ofNat]

/-- A zero-dimensional point is omitted. -/
private noncomputable def pointPrices (n : ℕ) : List ℝ≥0∞ :=
  if n = 0 then [] else [Ledger.nodeError n]

/-- Each positive-dimensional point is one verifier move. -/
private theorem priced_point (n : ℕ) :
    Priced (pointProtocolSpec n) (fun _ => (n : ℝ≥0∞) * fieldAtom) (pointPrices n) := by
  cases n with
  | zero => intro t; rfl
  | succ n =>
    simp only [pointPrices, Nat.succ_ne_zero, ↓reduceIte, node_price]
    rintro ⟨_, _⟩
    rfl

/-- A vector of prover values has no price, including the empty case. -/
private theorem priced_values (n : ℕ) : Priced (fieldValuesProtocolSpec n) (fun _ => 0) [] := by
  cases n <;> intro t <;> rfl

variable {n : ℕ} (s : ExponentSchedule n) (src : LeafSources)

/-- The layer's round prices precede the selector. -/
private noncomputable def layerPrices (i : ℕ) : List ℝ≥0∞ :=
  List.replicate (s.parentVars i) (Ledger.nodeError 4) ++ [Ledger.nodeError 2]

/-- The arity-four codec and the two-coordinate selector give the ledger losses. -/
private theorem priced_layer (i : ℕ) :
    Priced (layerProtocolSpec s i) (layerRoundError s i) (layerPrices s i) := by
  have hr := priced_rounds (s.parentVars i)
  have hcard : (Fintype.card ConcreteBF128Ghash : ℝ≥0) ≠ 0 := by simp
  rw [ENNReal.coe_div hcard, ENNReal.coe_natCast] at hr
  have he : ((4 : ℝ≥0) : ℝ≥0∞) / Fintype.card ConcreteBF128Ghash = Ledger.nodeError 4 := by
    norm_num [Ledger.nodeError, Ledger.fieldSize]
  rw [he] at hr
  have hc : Priced layerChildrenProtocolSpec (fun _ => 0) [] := by intro t; rfl
  have hs : Priced selectorProtocolSpec (fun _ => 2 * fieldAtom) [Ledger.nodeError 2] := by
    rw [node_price, Nat.cast_ofNat]
    intro t
    rfl
  exact hr.append (hc.append hs)

/-- Only the combination challenge contributes after the layers. -/
private theorem priced_leaf :
    Priced (leafProtocolSpec s src) (leafRoundError s src) [Ledger.nodeError 1] := by
  have hv : Priced (leafValuesProtocolSpec s) (fun _ => 0) [] := by intro t; rfl
  have hc : Priced (combinationProtocolSpec s) (fun _ => fieldAtom) [Ledger.nodeError 1] := by
    rw [node_price, Nat.cast_one, one_mul]
    intro t
    rfl
  have hs : Priced (splitValuesProtocolSpec s src) (fun _ => 0) [] := by
    unfold splitValuesProtocolSpec
    cases splitArity s src <;> intro t <;> rfl
  exact hv.append (hc.append hs)

/-- The ordered errors consist of the two optional points, the layers and combination. -/
private theorem priced_exponent :
    Priced (exponentFrontProtocolSpec s src) (exponentFrontRoundError s src)
      (pointPrices s.maxColumnLog ++ (pointPrices s.slotLog ++
        ((List.range s.layerCount).flatMap (layerPrices s) ++ [Ledger.nodeError 1]))) := by
  have hp : Priced (payloadProtocolSpec s s.hasAuxiliary) (fun _ => 0) [] := by
    cases s.hasAuxiliary <;> intro t <;> rfl
  have ht : Priced (terminalPartialsProtocolSpec s) (fun _ => 0) [] := by intro t; rfl
  have hl := priced_loop _ _ _ (priced_layer s) s.layerCount (priced_leaf s src)
  exact hp.append (ht.append ((priced_point s.maxColumnLog).append
    ((priced_values s.nonterminalCount).append ((priced_point s.slotLog).append hl))))

/-- Round numbering leaves the price list unchanged. -/
private theorem round_errors (batch : Ledger.Batch) (layer : ℕ) (name : String)
    (ps : List Ledger.Price) :
    (Ledger.roundPhases batch layer name ps).map Ledger.Phase.error = ps.map Ledger.Price.error := by
  unfold Ledger.roundPhases
  rw [List.map_map]
  have h := congrArg (List.map Ledger.Price.error) (List.zipIdx_map_fst 0 ps)
  rw [List.map_map] at h
  exact h

/-- The plan charges the two optional points in column-then-slot order. -/
private theorem point_errors (c t : ℕ) :
    (Ledger.drawPhases .bitzExponent 0
      ((if c = 0 then [] else [Ledger.binaryDraw "bitz.exponent column" c]) ++
        (if t = 0 then [] else [Ledger.binaryDraw "bitz.exponent slot" t]))).map
          Ledger.Phase.error = pointPrices c ++ pointPrices t := by
  unfold pointPrices
  split_ifs <;> rfl

/-- Translating the schedule to ledger phases preserves every challenge price in order.
The successful conversion identifies the schedule whose phases the ledger lists. -/
theorem prices_ledger (plan : Spec.BitzPlan) (schedule : ExponentSchedule plan.logBits)
    (sources : LeafSources) (parsed : plan.toExponentSchedule = some schedule)
    (transcript : OracleTranscript (exponentFrontProtocolSpec schedule sources)) :
    exponentChallengeErrors schedule sources transcript =
      (Ledger.exponentPhases plan).map Ledger.Phase.error := by
  refine (priced_exponent schedule sources transcript).trans ?_
  simp only [Ledger.exponentPhases, parsed, Option.toList_some, List.flatMap_cons,
    List.flatMap_nil, List.append_nil, List.map_append, point_errors, List.map_flatMap,
    round_errors, List.map_replicate, List.append_assoc]
  rfl

end BinaryJoltQed.Piop.Integer
