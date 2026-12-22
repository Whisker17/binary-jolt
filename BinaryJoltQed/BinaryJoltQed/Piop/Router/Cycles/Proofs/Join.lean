import BinaryJoltQed.Piop.Integer.Bridge.Defs.Gather
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Cube
import BinaryJoltQed.Piop.Router.Cycles.Defs.Join
import BinaryJoltQed.Piop.Router.Slots.Proofs.Virtual.Algebra
import BinaryJoltQed.Piop.VirtualOperands.Proofs.Pending
import Mathlib.Data.List.GetD

/-!
# Statements of the epoch-1 cycle join

The join's input claim is a single sum, so its soundness rests on four facts. The join summand
sums over the cycle cube to the coefficient-weighted sum of the trace products' bit polynomials
at $r_{\mathrm{bit}}$ (`cubeSum_joinSummand`, `eval_bitPolynomial`). At the native point its
terminal is the summand whenever every provider's source values are true (`join_terms_agree`).
A successful split gives each joining provider a part with one coefficient per gather and the
prefix's word-bit point, and its shares sum to the trace residual (`split_parts`,
`split_claimValue`); an honest prefix output always splits (`ofOutput_isSome`). Finally, in
characteristic two with honest port fields, the joined claim is true exactly when the prefix
output's gather residual is $\alpha$ times the joint polynomial of all registered gathers
(`join_claim_iff`). No step divides by $\alpha$ or infers a single term.

## Main statements

* `joinSummand_bounded`, `eval_productPolynomial`, `eval_bitPolynomial`, `cubeSum_joinSummand`:
  the join summand and its cube sum.
* `honestOutputs_length`, `terminalFrom_honest`, `join_terms_agree`: the terminal reads the
  summand.
* `eval_joinCycleMember`, `joinCycleMember_language_iff`: the router form of the join.
* `gathers_length`, `split_providers`, `split_parts`, `split_claimValue`, `ofOutput_isSome`,
  `crossingOnly_joinProviders`: the split of the pending claim into joined parts.
* `join_trace_iff`, `join_claim_iff`: the joined claim against the slot prefix's output.
* `phase_eq_none_iff`, `phase_targetCount`, `phase_draws`: the epoch-1 link phase.
* Three `example`s that the admitted families fix the port groups, the exit and Xgf128's trace
  products.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Router.Cycles.Join

open Interactive Verifier.Transcript
open Integer (cubeWeight multilinearAt)
open Integer.Bridge (wordBits boundedPolynomial singleMember degreeOf_tableExtension
  eval_tableExtension eval_tableExtension_vertex cubeSum_eq_sum sum_cubeWeight
  tableExtension_eq_MLE)
open Hosted (cubeSum MemberTermsAgree NativePart NativeShape)
open VirtualOperands (Weight PendingClaim PortExit ExitShape)
open Slots.Virtual (bitPolynomial RoutedGather VirtualOutput jointPolynomial honestPortFields
  outputLanguage)

variable {bundle : OracleBundle} {families : Families}

/-! ### The join summand -/

private theorem sum_map_fin {α β : Type} [AddCommMonoid β] (xs : List α) (f : α → β) :
    (xs.map f).sum = ∑ i : Fin xs.length, f (xs.get i) := by
  conv_lhs => rw [← List.ofFn_get xs, List.map_ofFn, List.sum_ofFn]
  rfl

private def pairTerms {logT : ℕ} (p : Provider bundle logT) (part : VirtualOperands.Part F128) :
    List (JoinTerm bundle) :=
  (p.gathers.zip part.alphas).flatMap fun ga =>
    (traceProducts ga.1).map fun product => ⟨ga.2, part.bitPoint, product⟩

private theorem term_onCycles {logT : ℕ} {joined : Joined bundle logT}
    {t : JoinTerm bundle} (ht : t ∈ joinTerms joined) : t.product.indexing = .cycles := by
  obtain ⟨⟨p, part⟩, _, h⟩ := List.mem_flatMap.mp ht
  obtain ⟨⟨g, a⟩, hga, hg⟩ := List.mem_flatMap.mp h
  obtain ⟨prod, hp, rfl⟩ := List.mem_map.mp hg
  exact p.onCycles prod (List.mem_flatMap.mpr ⟨g, (List.of_mem_zip hga).1, hp⟩)

/-- The cap of the join polynomial is never taken: the join summand has degree at most two in
each cycle variable. -/
theorem joinSummand_bounded (logT : ℕ) (joined : Joined bundle logT) (data : bundle.Data) :
    boundedPolynomial 2 (joinSummand logT joined data) = joinSummand logT joined data := by
  unfold boundedPolynomial
  refine ite_eq_left fun i => ?_
  rw [joinSummand, sum_map_fin]
  refine (MvPolynomial.degreeOf_sum_le _ _ _).trans (Finset.sup_le fun j _ => ?_)
  refine (MvPolynomial.degreeOf_mul_le i _ _).trans ?_
  rw [MvPolynomial.degreeOf_C, zero_add, productPolynomial]
  exact (MvPolynomial.degreeOf_mul_le i _ _).trans
    (Nat.add_le_add (degreeOf_tableExtension _ _) (degreeOf_tableExtension _ _))

/-- A trace product's cycle polynomial at a cycle point is the product of the restricted
tables' extensions there. -/
theorem eval_productPolynomial (logT : ℕ) (bitPoint : Fin wordBits → F128)
    (p : Slots.Virtual.Product bundle) (data : bundle.Data) (point : Fin logT → F128) :
    MvPolynomial.eval point (productPolynomial logT bitPoint p data) =
      multilinearAt point (atBit logT bitPoint (p.table.push p.weight)) *
        multilinearAt point (atBit logT bitPoint (p.source data)) := by
  rw [productPolynomial, map_mul, eval_tableExtension, eval_tableExtension]

/-- A bit polynomial at the word-bit point is the cycle sum of the restricted tables' products,
the value that the cycle join proves for that product. -/
theorem eval_bitPolynomial (logT : ℕ) (bitPoint : Fin wordBits → F128) (W S : Weight F128) :
    MvPolynomial.eval bitPoint (bitPolynomial logT W S) =
      ∑ cycle : Fin (2 ^ logT), atBit logT bitPoint W cycle * atBit logT bitPoint S cycle := by
  simp only [bitPolynomial, map_sum, map_mul, eval_tableExtension, multilinearAt, atBit]

/-- **The join summand sums to the weighted bit polynomials**: over the cycle cube it sums to
$\sum_j \alpha_j \sum_c W_j(r_{\mathrm{bit}}, c)\, S_j(r_{\mathrm{bit}}, c)$, which is the
coefficient-weighted sum of the trace products' bit polynomials at their word-bit points
(`eval_bitPolynomial`). -/
theorem cubeSum_joinSummand (logT : ℕ) (joined : Joined bundle logT) (data : bundle.Data) :
    cubeSum (joinSummand logT joined data) = ((joinTerms joined).map fun term =>
      term.alpha * MvPolynomial.eval term.bitPoint
        (term.product.polynomial logT data)).sum := by
  rw [cubeSum_eq_sum, joinSummand, sum_map_fin, sum_map_fin]
  simp only [map_mul, MvPolynomial.eval_C, map_sum, productPolynomial, eval_tableExtension_vertex]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  have hc := term_onCycles (List.get_mem (joinTerms joined) i)
  simp only [Slots.Virtual.Product.polynomial, Slots.Virtual.Product.logLength,
    Slots.Virtual.Product.indexedWeight, hc, eval_bitPolynomial, Finset.mul_sum]

/-! ### The terminal -/

/-- The joined honest outputs have exactly the join's output count. -/
theorem honestOutputs_length {logT : ℕ} (joined : Joined bundle logT) (data : bundle.Data)
    (cyclePoint : Fin logT → F128) :
    (honestOutputs joined data cyclePoint).length = outputCount joined := by
  simp only [honestOutputs, List.length_flatMap, Provider.honestOutputs, List.length_append,
    List.length_ofFn, outputCount, Provider.outputCount]

private theorem pair_products {logT : ℕ} (p : Provider bundle logT)
    (part : VirtualOperands.Part F128)
    (h : part.alphas.length = p.gathers.length) :
    (pairTerms p part).map JoinTerm.product = p.products := by
  simp only [pairTerms, List.map_flatMap, List.map_map, Function.comp_def,
    List.map_id_fun', id_eq]
  conv_rhs => rw [Provider.products, ← List.map_fst_zip h.ge, List.flatMap_map]

private theorem weighted_sum (ts : List (JoinTerm bundle))
    (ps : List (Slots.Virtual.Product bundle))
    (v : Slots.Virtual.Product bundle → F128) (hp : ts.map JoinTerm.product = ps) :
    (∑ i : Fin ps.length, (ts.map JoinTerm.alpha).getD i 0 * v (ps.get i)) =
      (ts.map fun t => t.alpha * v t.product).sum := by
  subst ps
  rw [sum_map_fin]
  have len := List.length_map (as := ts) JoinTerm.product
  refine Fintype.sum_equiv (finCongr len) _ _ fun i => ?_
  rw [List.getD_eq_getElem _ _ (by simpa using i.isLt), List.getElem_map,
    List.get_eq_getElem, List.getElem_map]
  rfl

private theorem provider_terminal {logT : ℕ} (p : Provider bundle logT)
    (part : VirtualOperands.Part F128) (data : bundle.Data) (x : Fin logT → F128)
    (native : List F128) (h : part.alphas.length = p.gathers.length)
    (hs : p.SourcesAgree data part.bitPoint x native) :
    p.terminal part native (p.honestOutputs data part.bitPoint x) =
      ((pairTerms p part).map fun t => t.alpha *
        multilinearAt x (atBit logT t.bitPoint (t.product.table.push t.product.weight)) *
        multilinearAt x (atBit logT t.bitPoint (t.product.source data))).sum := by
  have reads : (fun i : Fin p.readCount =>
      (p.honestOutputs data part.bitPoint x).getD (p.products.length + i) 0) =
      p.reads data part.bitPoint x := by
    funext i
    rw [Provider.honestOutputs, List.getD_append_right _ _ _ _ (by simp), List.length_ofFn,
      Nat.add_sub_cancel_left, List.getD_eq_getElem _ _ (by simp), List.getElem_ofFn]
  have ha : (pairTerms p part).map JoinTerm.alpha = p.termAlphas part.alphas := by
    simp only [pairTerms, Provider.termAlphas, List.map_flatMap, List.map_map, Function.comp_def]
  let v := fun prod : Slots.Virtual.Product bundle =>
    multilinearAt x (atBit logT part.bitPoint (prod.table.push prod.weight)) *
    multilinearAt x (atBit logT part.bitPoint (prod.source data))
  rw [Provider.terminal, reads, ← ha]
  refine Eq.trans ?_ ((weighted_sum _ _ v (pair_products p part h)).trans ?_)
  · refine Finset.sum_congr rfl fun i _ => ?_
    rw [hs i, Provider.honestOutputs, List.getD_append _ _ _ _ (by simp),
      List.getD_eq_getElem (List.ofFn _) _ (by simp), List.getElem_ofFn, mul_assoc]
  · simp only [pairTerms, List.map_flatMap, List.map_map, Function.comp_def, v, mul_assoc]

/-- **The terminal of honest outputs.** When every part has one coefficient per gather of its
provider and every provider's source values are true at the cycle point, the join's terminal on
the honest outputs is the sum over all terms of the coefficient times the restricted pushed
weight and the restricted source at that point. -/
theorem terminalFrom_honest {logT : ℕ} (joined : Joined bundle logT) (data : bundle.Data)
    (cyclePoint : Fin logT → F128) (native : List F128)
    (hAlphas : ∀ pair ∈ joined, pair.2.alphas.length = pair.1.gathers.length)
    (hSources : ∀ pair ∈ joined, pair.1.SourcesAgree data pair.2.bitPoint cyclePoint native) :
    terminalFrom native joined (honestOutputs joined data cyclePoint) =
      ((joinTerms joined).map fun term => term.alpha *
        multilinearAt cyclePoint (atBit logT term.bitPoint
          (term.product.table.push term.product.weight)) *
        multilinearAt cyclePoint (atBit logT term.bitPoint (term.product.source data))).sum := by
  induction joined with
  | nil => simp [terminalFrom, joinTerms]
  | cons pair rest ih =>
    have len : (pair.1.honestOutputs data pair.2.bitPoint cyclePoint).length =
        pair.1.outputCount := by simp [Provider.honestOutputs, Provider.outputCount]
    unfold honestOutputs at ih
    rw [terminalFrom, honestOutputs, List.flatMap_cons, List.take_left' len, List.drop_left' len,
      provider_terminal _ _ _ _ _ (hAlphas pair (by simp)) (hSources pair (by simp)),
      ih (fun p hp => hAlphas p (List.mem_cons_of_mem _ hp))
        (fun p hp => hSources p (List.mem_cons_of_mem _ hp))]
    conv_rhs => rw [joinTerms, List.flatMap_cons, List.map_append, List.sum_append]
    rfl

private theorem ofFn_getD {n : ℕ} (xs : List F128) (h : xs.length = n) :
    (List.ofFn fun i : Fin n => xs.getD i 0) = xs := by
  subst n
  simp only [List.getD_eq_get, List.ofFn_get]

/-- **The joined terminal reads the join summand.** In a host whose native values satisfy the
join's native interface, and with one coefficient per gather in every part, the joined member's
terminal on honest reports is its summand at its point. -/
theorem join_terms_agree {shape : NativeShape} (native : NativePart bundle shape) {logT : ℕ}
    (joined : Joined bundle logT)
    (hAlphas : ∀ pair ∈ joined, pair.2.alphas.length = pair.1.gathers.length)
    (hNative : NativeInterface native joined) :
    MemberTermsAgree native (singleMember (joinMember joined)) := by
  obtain ⟨hRounds, hSources⟩ := hNative
  subst logT
  intro member _ data point
  have hMember : member = (0 : Fin 1) := Fin.eq_zero member
  subst member
  let r := Hosted.tailPoint shape.rounds point
  change terminalFrom (List.ofFn (native.values data r)) joined
      (List.ofFn fun i : Fin (outputCount joined) =>
        (honestOutputs joined data r).getD i 0) =
    MvPolynomial.eval r (joinPolynomial shape.rounds joined data)
  rw [ofFn_getD _ (honestOutputs_length _ _ _),
    terminalFrom_honest joined data r _ hAlphas (hSources data r),
    joinPolynomial, joinSummand_bounded]
  simp only [joinSummand, map_mul, MvPolynomial.eval_C, map_list_sum, List.map_map,
    Function.comp_def, eval_productPolynomial, mul_assoc]

/-! ### The router form -/

section

open CPoly Protocol

attribute [local instance] Memory.Read.fieldComparison Memory.Read.lawfulFieldComparison

private theorem initial_table {n : ℕ} (t : Fin (2 ^ n) → F128) (x : Fin n → F128) :
    (Spartan.restrictTable t [] n (Nat.zero_add n)).eval x = multilinearAt x t := by
  simp only [Spartan.restrictTable_eq_MLE, Spartan.columnPoint_nil,
    CompPoly.CMlPolynomialEval.eval_ofFn_boolean]
  rw [eval_equiv, CMvPolynomial.fromCMvPolynomial_MLE, ← eval_tableExtension,
    tableExtension_eq_MLE]
  rfl

private theorem eval_products {n : ℕ} (x : Fin n → F128) (count : ℕ)
    (tables : Fin (count + 1) → Fin 3 → (Fin n → Fin 2) → F128) :
    (Memory.Read.productSumPolynomial (count := n) (remaining := n) ⟨[], Nat.zero_add n⟩
      count tables).eval x = ∑ i, (Memory.Read.productPolynomial (count := n) (remaining := n)
        ⟨[], Nat.zero_add n⟩ (tables i)).eval x := by
  induction count with
  | zero => rw [Memory.Read.productSumPolynomial, Fin.sum_univ_one]
  | succ n ih =>
    rw [Memory.Read.productSumPolynomial, CMvPolynomial.eval_add, Fin.sum_univ_succ, ih]

/-- The router form of the join, before any round, is the join summand. -/
theorem eval_joinCycleMember (admitted : Verifier.Admitted) (joined : Joined bundle admitted.logT)
    (data : bundle.Data) (point : Fin admitted.logT → F128) :
    ((joinCycleMember admitted joined).poly (FixedCycleCoordinates.initial admitted)
        data).eval point =
      MvPolynomial.eval point (joinSummand admitted.logT joined data) := by
  have constant (a : F128) : multilinearAt point (fun _ => a) = a := by
    rw [multilinearAt, ← Finset.sum_mul, sum_cubeWeight, one_mul]
  dsimp only [joinCycleMember, Memory.Read.productSumSummand, FixedCycleCoordinates.initial]
  rw [eval_products, Fin.sum_univ_succ, joinSummand, sum_map_fin, map_sum]
  simp only [Fin.cons_zero, Fin.cons_succ, Memory.Read.productPolynomial,
    Memory.Read.restrictedTable, CMvPolynomial.eval_mul, initial_table, constant,
    Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two, Matrix.head_cons,
    Matrix.tail_cons, Equiv.apply_symm_apply, zero_mul, zero_add, _root_.map_mul,
    MvPolynomial.eval_C, eval_productPolynomial, mul_assoc]

/-- **The router's input claim for the join** is true exactly when it is the join summand's cube
sum. -/
theorem joinCycleMember_language_iff (admitted : Verifier.Admitted)
    (joined : Joined bundle admitted.logT) (value : F128) (data : bundle.Data) :
    ((value, FixedCycleCoordinates.initial admitted), data) ∈
        (joinCycleMember admitted joined).toSummand.language ![0, 1] admitted.logT ↔
      value = cubeSum (joinSummand admitted.logT joined data) := by
  erw [Sumcheck.Summand.mem_language]
  simp only [CycleMember.toSummand, eval_joinCycleMember, cubeSum]
  exact eq_comm

end

/-! ### The split -/

open VirtualOperands (Part Providers Split part slices everyOther)

private theorem count_eq {logT : ℕ} (p : Option (Provider bundle logT)) :
    (p.toList.flatMap Provider.gathers).length = Registered.countOf p := by
  cases p <;> simp [Registered.countOf]

private theorem ram_count {logT : ℕ} (r : Registered bundle logT families) :
    r.ram.length = (r.scalar.toList.flatMap Provider.gathers).length := by
  rw [count_eq, Registered.ram, List.length_map, Registered.crossings, Registered.scalar]
  have count (lo st : Option (CrossingGather bundle)) :
      Registered.countOf (some (crossingProvider (logT := logT) lo st)) =
        (lo.toList ++ st.toList).length := by
    exact List.length_map CrossingGather.gather
  cases r.load <;> cases r.store <;> simp only [crossingScalar, count]
  rfl

/-- The split reads one coefficient per registered gather: the providers' gather count is the
length of the prefix's gather list. -/
theorem gathers_length {logT : ℕ} (r : Registered bundle logT families) :
    r.gathers.length = r.providers.gatherCount := by
  have pairs (xs : List (RoutedGather bundle × RoutedGather bundle)) :
      (xs.flatMap fun tm => [tm.1, tm.2]).length = 2 * xs.length := by
    simp only [List.length_flatMap, List.length_cons, List.length_nil, List.map_const',
      List.sum_replicate_nat, Nat.mul_comm]
  rw [Registered.gathers, List.length_append, List.length_append, pairs, List.length_zip,
    ram_count, min_self, count_eq, List.flatMap_append, List.flatMap_append, List.length_append,
    List.length_append, count_eq, count_eq, List.length_flatMap]
  rfl

private def partFits (pending : PendingClaim F128) (n : ℕ) (q : VirtualOperands.Part F128) : Prop :=
  q.alphas.length = n ∧ (∀ a ∈ q.alphas, a ∈ pending.alphas) ∧ q.bitPoint = pending.bitPoint

private def optionalFits (pending : PendingClaim F128) (n : ℕ)
    (q : Option (VirtualOperands.Part F128)) : Prop :=
  (q = none ↔ n = 0) ∧ ∀ a, q = some a → partFits pending n a

private theorem optional_slice (pending : PendingClaim F128) (n : ℕ) (xs : List F128)
    (residual : F128) (len : xs.length = n) (sub : ∀ a ∈ xs, a ∈ pending.alphas) :
    optionalFits pending n (part pending.bitPoint xs residual) := by
  subst n
  cases xs with
  | nil => simp [optionalFits, part]
  | cons a xs =>
    refine ⟨by simp [part], ?_⟩
    intro q h
    cases h
    exact ⟨rfl, sub, rfl⟩

private theorem product_slices {logT : ℕ} (pending : PendingClaim F128)
    (ps : List (Provider bundle logT)) (xs : List F128) (share : ℕ → F128)
    (len : xs.length = (ps.map fun p => p.gathers.length).sum)
    (sub : ∀ a ∈ xs, a ∈ pending.alphas) :
    let qs := (slices (ps.map fun p => p.gathers.length) xs).mapIdx fun i ys =>
      (⟨pending.bitPoint, ys, share i⟩ : VirtualOperands.Part F128)
    ps.length = qs.length ∧
      ∀ pair ∈ ps.zip qs, partFits pending pair.1.gathers.length pair.2 := by
  induction ps generalizing xs share with
  | nil => simp [slices]
  | cons p ps ih =>
    simp only [List.map_cons, List.sum_cons] at len
    obtain ⟨hl, hf⟩ := ih (xs.drop p.gathers.length) (fun i => share (i + 1))
      (by rw [List.length_drop, len, Nat.add_sub_cancel_left])
      (fun a ha => sub a (List.mem_of_mem_drop ha))
    simp only [List.map_cons, slices, List.mapIdx_cons, List.zip_cons_cons, List.length_cons,
      List.forall_mem_cons]
    exact ⟨congrArg Nat.succ hl, ⟨by simp [len], fun a ha => sub a (List.mem_of_mem_take ha),
      rfl⟩, hf⟩

private theorem crossing_slice (xs : List F128) (n : ℕ) (h : xs.length = 2 * n) :
    (everyOther xs).length = n ∧ ∀ a ∈ everyOther xs, a ∈ xs := by
  induction n generalizing xs with
  | zero =>
    have : xs = [] := List.eq_nil_of_length_eq_zero (by omega)
    simp [this, everyOther]
  | succ n ih =>
    match xs with
    | [] | [_] => simp only [List.length_cons, List.length_nil] at h; omega
    | x :: y :: ys =>
      simp only [List.length_cons] at h
      obtain ⟨len, sub⟩ := ih ys (by omega)
      rw [everyOther, List.length_cons, len]
      refine ⟨rfl, ?_⟩
      intro a ha
      rcases List.mem_cons.mp ha with rfl | ha
      · exact List.mem_cons_self
      · exact List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (sub a ha))

private theorem split_shape {logT : ℕ} (r : Registered bundle logT families)
    {pending : PendingClaim F128} {exit : PortExit F128} {s : Split F128}
    (hs : r.providers.split pending exit = some s) :
    optionalFits pending (Registered.countOf r.integer) s.integer ∧
    r.products.length = s.products.length ∧
    (∀ pair ∈ r.products.zip s.products, partFits pending pair.1.gathers.length pair.2) ∧
    optionalFits pending (Registered.countOf r.bigint) s.bigint ∧
    optionalFits pending (Registered.countOf r.scalar) s.scalar ∧ Part.share s.hash = 0 := by
  unfold Providers.split at hs
  dsimp only [Registered.providers] at hs
  obtain ⟨hlen, hs⟩ := Option.ite_none_left_eq_some.mp hs
  obtain ⟨hrest, hs⟩ := Option.ite_none_left_eq_some.mp hs
  obtain ⟨_, hs⟩ := Option.ite_none_left_eq_some.mp hs
  cases hs
  have hc := crossing_slice _ _ (not_not.mp (not_or.mp hrest).1)
  refine ⟨optional_slice _ _ _ _ (by rw [List.length_take, min_eq_left (by omega)])
    (fun _ h => List.mem_of_mem_take h), ?_⟩
  have hp := product_slices pending r.products
    ((pending.alphas.drop r.providers.integer).take r.providers.products.sum)
    (fun i => if r.providers.bigint = 0 ∧ i + 1 = r.providers.products.length then
      pending.trace exit else 0)
    (by
      simp only [Registered.providers, List.length_take, List.length_drop]
      exact min_eq_left (by omega))
    (fun _ h => List.mem_of_mem_drop (List.mem_of_mem_take h))
  refine ⟨hp.1, hp.2, optional_slice _ _ _ _ ?_ ?_, optional_slice _ _ _ _ hc.1 ?_, ?_⟩
  · rw [List.length_take, List.length_drop, min_eq_left (by omega)]
  · exact fun _ h => List.mem_of_mem_drop (List.mem_of_mem_take h)
  · exact fun a h => List.mem_of_mem_drop (hc.2 a h)
  · have zero_share (xs : List F128) : Part.share (part pending.bitPoint xs 0) = 0 := by
      unfold part
      split <;> rfl
    exact zero_share _

private theorem join_eq {logT : ℕ} (r : Registered bundle logT families) (s : Split F128)
    (len : r.products.length = s.products.length) {joined : Joined bundle logT} :
    r.join s = some joined ↔ ∃ m b c,
      Registered.pairPart r.integer s.integer = some m ∧
      Registered.pairPart r.bigint s.bigint = some b ∧
      Registered.pairPart r.scalar s.scalar = some c ∧
      m ++ r.products.zip s.products ++ b ++ c = joined := by
  simp only [Registered.join, ite_eq_left len, Option.bind_eq_bind, Option.bind_some,
    Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq]
  constructor
  · rintro ⟨m, hm, b, hb, c, hc, h⟩
    exact ⟨m, b, c, hm, hb, hc, h⟩
  · rintro ⟨m, b, c, hm, hb, hc, h⟩
    exact ⟨m, hm, b, hb, c, hc, h⟩

private theorem pair_info {logT : ℕ} {p : Option (Provider bundle logT)}
    {q : Option (VirtualOperands.Part F128)} {joined : Joined bundle logT}
    {pending : PendingClaim F128}
    (hf : optionalFits pending (Registered.countOf p) q)
    (h : Registered.pairPart p q = some joined) :
    joined.map Prod.fst = p.toList ∧ claimValue joined = Part.share q ∧
    ∀ pair ∈ joined, partFits pending pair.1.gathers.length pair.2 := by
  cases p <;> cases q <;> cases h
  · simp [claimValue, Part.share]
  · refine ⟨rfl, by simp [claimValue, Part.share], ?_⟩
    exact List.forall_mem_singleton.mpr (hf.2 _ rfl)

private theorem split_info {logT : ℕ} (r : Registered bundle logT families) (pending : PendingClaim F128)
    (exit : PortExit F128) {joined : Joined bundle logT} (h : r.split pending exit = some joined) :
    joined.map Prod.fst = r.joinProviders ∧ claimValue joined = pending.trace exit ∧
    ∀ pair ∈ joined, partFits pending pair.1.gathers.length pair.2 := by
  obtain ⟨s, hs, hj⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨hm, len, hp, hb, hc, hz⟩ := split_shape r hs
  obtain ⟨m, b, c, hm', hb', hc', rfl⟩ := (join_eq r s len).mp hj
  obtain ⟨mf, mv, ma⟩ := pair_info hm hm'
  obtain ⟨bf, bv, bigintPartsFit⟩ := pair_info hb hb'
  obtain ⟨cf, cv, ca⟩ := pair_info hc hc'
  refine ⟨by simp only [List.map_append, mf, bf, cf, List.map_fst_zip len.le,
    Registered.joinProviders], ?_, ?_⟩
  · have hprod : claimValue (r.products.zip s.products) = (s.products.map Part.residual).sum := by
      conv_rhs => rw [← List.map_snd_zip len.ge, List.map_map]
      rfl
    rw [← Providers.split_total hs, Split.total, hz, add_zero, ← mv, ← bv, ← cv, ← hprod]
    simp only [claimValue, List.map_append, List.sum_append]
  · simp only [List.forall_mem_append]
    exact ⟨⟨⟨ma, hp⟩, bigintPartsFit⟩, ca⟩

/-- A successful split pairs every joining provider with a part, in join order. -/
theorem split_providers {logT : ℕ} (r : Registered bundle logT families)
    (pending : PendingClaim F128)
    (exit : PortExit F128) {joined : Joined bundle logT} (hSplit : r.split pending exit = some joined) :
    joined.map Prod.fst = r.joinProviders := by
  exact (split_info r pending exit hSplit).1

/-- **The parts of a successful split**: each joined part has one coefficient per gather of its
provider, taken from the pending coefficient vector, and the pending word-bit point. -/
theorem split_parts {logT : ℕ} (r : Registered bundle logT families) (pending : PendingClaim F128)
    (exit : PortExit F128) {joined : Joined bundle logT} (hSplit : r.split pending exit = some joined) :
    ∀ pair ∈ joined, pair.2.alphas.length = pair.1.gathers.length ∧
      (∀ alpha ∈ pair.2.alphas, alpha ∈ pending.alphas) ∧ pair.2.bitPoint = pending.bitPoint := by
  exact (split_info r pending exit hSplit).2.2

/-- **The joined claim of a successful split is the trace residual**: the joined parts' shares
sum to the gather residual plus the port fields. Keccak's share is zero. -/
theorem split_claimValue {logT : ℕ} (r : Registered bundle logT families)
    (pending : PendingClaim F128)
    (exit : PortExit F128) {joined : Joined bundle logT} (hSplit : r.split pending exit = some joined) :
    claimValue joined = pending.trace exit := by
  exact (split_info r pending exit hSplit).2.1

private theorem pair_exists {logT : ℕ} {p : Option (Provider bundle logT)}
    {q : Option (VirtualOperands.Part F128)} {pending : PendingClaim F128}
    (hf : optionalFits pending (Registered.countOf p) q)
    (hg : ∀ provider ∈ p.toList, provider.gathers ≠ []) :
    ∃ pairs, Registered.pairPart p q = some pairs := by
  have h := hf.1
  cases p <;> cases q <;> simp_all [Registered.countOf, Registered.pairPart]

/-- **An honest prefix output splits.** When the output has one copy of $\alpha$ per registered
gather, every joining provider has a gather, and either some provider can take the residual or
the trace residual is zero, the split succeeds; Rust raises no `ProofShape`. -/
theorem ofOutput_isSome {logT : ℕ} (r : Registered bundle logT families)
    {domain : Slots.TraceDomain}
    {exit : ExitShape} (output : VirtualOutput domain exit)
    (hCount : output.count = r.gathers.length)
    (hGathers : ∀ provider ∈ r.joinProviders, provider.gathers ≠ [])
    (hOwner : r.providers.HasOwner ∨ output.trace = 0) :
    (r.ofOutput output).isSome := by
  simp only [Registered.joinProviders, List.forall_mem_append] at hGathers
  have hprod : 0 ∉ r.providers.products := by
    intro h
    obtain ⟨p, hp, he⟩ := List.mem_map.mp h
    exact hGathers.1.1.2 p hp (List.eq_nil_of_length_eq_zero he)
  have hs := (Providers.split_isSome_iff r.providers output.pending output.portExit).mpr
    ⟨by simp [VirtualOutput.pending, hCount, gathers_length], hprod, hOwner⟩
  obtain ⟨s, hs⟩ := Option.isSome_iff_exists.mp hs
  obtain ⟨hm, len, _, hb, hc, _⟩ := split_shape r hs
  obtain ⟨m, hm⟩ := pair_exists hm hGathers.1.1.1
  obtain ⟨b, hb⟩ := pair_exists hb hGathers.1.2
  obtain ⟨c, hc⟩ := pair_exists hc hGathers.2
  rw [Registered.ofOutput, Registered.split, hs, Option.bind_some]
  exact Option.isSome_iff_exists.mpr ⟨_, (join_eq r s len).mpr ⟨m, b, c, hm, hb, hc, rfl⟩⟩

/-- The occupied families determine the number of crossing records in the prefix. -/
theorem Registered.crossings_length {logT : ℕ} (r : Registered bundle logT families) :
    r.crossings.length = families.crossingCount := by
  unfold Registered.crossings Families.crossingCount
  rw [← r.load_records, ← r.store_records]
  cases r.load <;> cases r.store <;> rfl

/-- Each occupied family contributes one RAM gather. -/
theorem Registered.ram_length {logT : ℕ} (r : Registered bundle logT families) :
    r.ram.length = (r.load.toList ++ r.store.toList).length := by
  exact List.length_map CrossingGather.ram

/-- Both old-word products route to memory. -/
theorem Registered.offTrace {logT : ℕ} (r : Registered bundle logT families) :
    ∀ g ∈ r.hash ++ r.ram, traceProducts g = [] := by
  intro g hg
  rcases List.mem_append.mp hg with h | h
  · exact r.hash_offTrace g h
  · obtain ⟨c, _, rfl⟩ := List.mem_map.mp h
    rfl

/-- The occupied scalar terms occupy the last block of the joined output. -/
theorem Registered.outputCount_crossings {logT : ℕ} (r : Registered bundle logT families) :
    r.outputCount =
      ((r.integer.toList ++ r.products ++ r.bigint.toList).map Provider.outputCount).sum +
        r.crossings.length := by
  unfold Registered.outputCount Registered.joinProviders
  rw [List.map_append, List.sum_append]
  congr 1
  unfold Registered.crossings Registered.scalar
  cases r.load <;> cases r.store <;> rfl

/-- No occupied family loses its reported weight when slicing the joined output. -/
theorem Registered.crossingWeights_length {logT : ℕ} (r : Registered bundle logT families)
    (values : Fin r.outputCount → F128) :
    (r.crossingWeights (List.ofFn values)).length = r.crossings.length := by
  simp only [Registered.crossingWeights, List.length_take, List.length_drop, List.length_ofFn]
  rw [r.outputCount_crossings, Nat.add_sub_cancel_left, min_self]

/-- The block sizes count the products and trailing reads of every provider. -/
theorem providerOutputs_length {logT : ℕ} (providers : List (Provider bundle logT))
    (data : bundle.Data) (bitPoint : Fin wordBits → F128) (cyclePoint : Fin logT → F128) :
    (providers.flatMap fun p => p.honestOutputs data bitPoint cyclePoint).length =
      (providers.map Provider.outputCount).sum := by
  simp only [List.length_flatMap, Provider.honestOutputs, List.length_append, List.length_ofFn]
  rfl

/-- The honest scalar block contains exactly the pushed trace weights, with no trailing reads. -/
theorem Registered.crossingWeights_honest {logT : ℕ} (r : Registered bundle logT families)
    (data : bundle.Data) (bitPoint : Fin wordBits → F128) (cyclePoint : Fin logT → F128) :
    r.crossingWeights (r.honestOutputs data bitPoint cyclePoint) =
      r.crossings.map fun c =>
        multilinearAt cyclePoint (atBit logT bitPoint (c.table.push c.weight)) := by
  simp only [Registered.crossingWeights, Registered.honestOutputs, Registered.joinProviders]
  rw [List.flatMap_append, List.drop_left' (providerOutputs_length _ _ _ _)]
  unfold Registered.crossings Registered.scalar
  cases r.load <;> cases r.store <;> rfl

/-- A load-only registration cannot substitute an empty RAM gather. -/
example (c : CrossingGather bundle) (h : c.family = .load) :
    (Registered.crossingOnly (logT := 0) (some c) none (by simpa using h) (by simp)).ram.map
      (fun g => g.products.length) = [2] := by rfl

/-- Store-only occupancy also preserves the two old-word products. -/
example (c : CrossingGather bundle) (h : c.family = .store) :
    (Registered.crossingOnly (logT := 0) none (some c) (by simp) (by simpa using h)).ram.map
      (fun g => g.products.length) = [2] := by rfl

/-- **The crossing-only providers join exactly the scalar crossings**: no provider when no
family is occupied, otherwise the one scalar provider with one trace gather per occupied family,
each with one trace product, and no column reads. -/
theorem crossingOnly_joinProviders {logT : ℕ} (load store : Option (CrossingGather bundle))
    (hLoad : ∀ c ∈ load, c.family = .load)
    (hStore : ∀ c ∈ store, c.family = .store) :
    (Registered.crossingOnly (logT := logT) load store hLoad hStore).joinProviders =
      (crossingScalar load store).toList ∧
      ∀ provider ∈ (crossingScalar (logT := logT) load store).toList,
        provider.readCount = 0 ∧
        provider.gathers.length = (load.toList ++ store.toList).length ∧
        ∀ g ∈ provider.gathers, (traceProducts g).length = 1 := by
  refine ⟨rfl, ?_⟩
  intro provider hp
  have gather : ∀ c : CrossingGather bundle, (traceProducts c.gather).length = 1 :=
    fun _ => rfl
  cases load <;> cases store <;>
    simp only [crossingScalar, Option.toList_none, Option.toList_some] at hp
  · exact False.elim (List.not_mem_nil hp)
  all_goals
    obtain rfl := List.mem_singleton.mp hp
    refine ⟨rfl, rfl, ?_⟩
    intro g hg
    obtain ⟨c, _, rfl⟩ := List.mem_map.mp hg
    exact gather c

/-! ### The joined claim and the slot prefix -/

/-- **The trace residual against the whole residual**, in characteristic two. The slot prefix
gives the trace residual as the gather residual plus the port fields; when the port fields are
$\alpha$ times the routed sums, the trace residual is $\alpha$ times the trace sum exactly when the
gather residual is $\alpha$ times the whole sum. Nothing is divided by $\alpha$. -/
theorem join_trace_iff (two : ∀ x : F128, x + x = 0)
    {alpha residual ports trace traceSum routedSum : F128}
    (hTrace : trace = residual + ports) (hPorts : ports = alpha * routedSum) :
    trace = alpha * traceSum ↔ residual = alpha * (traceSum + routedSum) := by
  rw [hTrace, hPorts, mul_add]
  constructor
  · intro h
    rw [← h, add_assoc, two, add_zero]
  · intro h
    rw [h, add_assoc, two, add_zero]

open Slots.Virtual (gatherParts eval_jointPolynomial portExit_honest)
open VirtualOperands (routedSum trace_iff_of_honest)

private theorem registered_products {logT : ℕ} (r : Registered bundle logT families) :
    r.gathers.flatMap traceProducts = r.joinProviders.flatMap Provider.products := by
  have hh : r.hash.flatMap traceProducts = [] :=
    List.flatMap_eq_nil_iff.mpr fun g h => r.offTrace g (List.mem_append_left _ h)
  let gs := r.scalar.toList.flatMap Provider.gathers
  have hc : ((gs.zip r.ram).flatMap fun tm => [tm.1, tm.2]).flatMap traceProducts =
      gs.flatMap traceProducts := by
    conv_rhs => rw [← List.map_fst_zip (show gs.length ≤ r.ram.length from (ram_count r).ge),
      List.flatMap_map]
    rw [List.flatMap_assoc]
    refine List.flatMap_congr ?_
    rintro ⟨g, ram⟩ h
    have hr := r.offTrace ram (List.mem_append_right _ (List.of_mem_zip h).2)
    simp [hr]
  rw [Registered.gathers, List.flatMap_append, List.flatMap_append, hh, List.append_nil, hc]
  conv_rhs => rw [Registered.joinProviders, List.flatMap_append]
  simp only [gs, List.flatMap_assoc]
  rfl

private theorem joined_products {logT : ℕ} (r : Registered bundle logT families)
    (pending : PendingClaim F128) (exit : PortExit F128) {joined : Joined bundle logT}
    (h : r.split pending exit = some joined) :
    (joinTerms joined).map JoinTerm.product = r.gathers.flatMap traceProducts := by
  rw [registered_products, ← split_providers r pending exit h, List.flatMap_map, joinTerms,
    List.map_flatMap]
  exact List.flatMap_congr fun pair hp =>
    pair_products pair.1 pair.2 (split_parts r pending exit h pair hp).1

private theorem joined_trace {domain : Slots.TraceDomain} {exit : ExitShape}
    (r : Registered bundle domain.logT families) (output : VirtualOutput domain exit)
    (data : bundle.Data) {joined : Joined bundle domain.logT}
    (h : r.ofOutput output = some joined) :
    cubeSum (joinSummand domain.logT joined data) =
      routedSum (gatherParts domain.logT r.gathers output.alpha output.prefixPoint data)
        .trace := by
  let value := fun p : Slots.Virtual.Product bundle =>
    output.alpha * MvPolynomial.eval output.prefixPoint (p.polynomial domain.logT data)
  have hr : routedSum (gatherParts domain.logT r.gathers output.alpha output.prefixPoint data)
      .trace = ((r.gathers.flatMap traceProducts).map value).sum := by
    simp only [routedSum, gatherParts, List.filter_flatMap, List.filter_map, List.map_flatMap,
      List.map_map, Function.comp_def, Bool.beq_eq_decide_eq, traceProducts, value]
  rw [hr, ← joined_products r output.pending output.portExit h, List.map_map, cubeSum_joinSummand]
  apply congrArg List.sum
  refine List.map_congr_left ?_
  intro t ht
  obtain ⟨pair, hp, ht⟩ := List.mem_flatMap.mp ht
  obtain ⟨⟨g, a⟩, hga, ht⟩ := List.mem_flatMap.mp ht
  obtain ⟨p, _, rfl⟩ := List.mem_map.mp ht
  obtain ⟨_, sub, bit⟩ := split_parts r output.pending output.portExit h pair hp
  have ha : a = output.alpha := List.eq_of_mem_replicate (sub a (List.of_mem_zip hga).2)
  simp only [ha, bit, Function.comp_def, value, VirtualOutput.pending]

/-- **The joined claim is the slot prefix's claim.** Let the registered providers split a prefix
output into `joined` on the prefix's trace domain, let every registered gather's routes fit the
exit shape, and let the port fields be honest at the prefix point. Then, in characteristic two,
the joined claim is the join summand's cube sum exactly when the output's gather residual is
$\alpha$ times the joint polynomial of all registered gathers at $r_{\mathrm{bit}}$, the claim of
V2's `outputLanguage`. -/
theorem join_claim_iff (two : ∀ x : F128, x + x = 0) {domain : Slots.TraceDomain}
    (r : Registered bundle domain.logT families) {exit : ExitShape}
    (output : VirtualOutput domain exit)
    (data : bundle.Data) {joined : Joined bundle domain.logT}
    (hSplit : r.ofOutput output = some joined) (hFits : ∀ g ∈ r.gathers, g.Fits exit)
    (hPort : output.port =
      honestPortFields domain.logT r.gathers exit output.alpha output.prefixPoint data) :
    claimValue joined = cubeSum (joinSummand domain.logT joined data) ↔
      output.residual = output.alpha *
        MvPolynomial.eval output.prefixPoint (jointPolynomial domain.logT r.gathers data) := by
  rw [split_claimValue r output.pending output.portExit hSplit, joined_trace r output data hSplit,
    eval_jointPolynomial]
  change output.portExit.trace output.residual = _ ↔ _
  rw [VirtualOutput.portExit, hPort, portExit_honest]
  apply trace_iff_of_honest two
  intro part hp
  obtain ⟨g, hg, hp⟩ := List.mem_flatMap.mp hp
  obtain ⟨p, hprod, rfl⟩ := List.mem_map.mp hp
  exact hFits g hg p hprod

/-! ### The link phase -/

/-- The epoch-1 link phase is absent exactly when there is no port group and no occupied
crossing family. -/
theorem phase_eq_none_iff (links : CrossingLinks) :
    links.phase = none ↔ links.portGroups = [] ∧ links.load = none ∧ links.store = none := by
  simp [CrossingLinks.phase, CrossingLinks.present, and_assoc]

/-- A present epoch-1 link phase has no binary link and sends one target per port flag family,
per port class and per occupied crossing family. -/
theorem phase_targetCount {links : CrossingLinks} {phase : LinkPhase}
    (hPhase : links.phase = some phase) :
    phase.gf = false ∧ phase.cl = false ∧ phase.targetCount =
      links.portFlags + links.portClasses + links.load.isSome.toNat + links.store.isSome.toNat := by
  unfold CrossingLinks.phase at hPhase
  split at hPhase
  · cases hPhase
    simp [LinkPhase.targetCount]
  · contradiction

/-- A present epoch-1 link phase draws the port groups and then $2 + m$ coordinates per occupied
crossing family. -/
theorem phase_draws {links : CrossingLinks} {phase : LinkPhase}
    (hPhase : links.phase = some phase) :
    phase.draws = links.portGroups.sum + (links.load.map crossingDraws).getD 0 +
      (links.store.map crossingDraws).getD 0 := by
  unfold CrossingLinks.phase at hPhase
  split at hPhase
  · cases hPhase
    unfold CrossingLinks.drawCount
    cases links.load <;> cases links.store <;> simp [add_assoc]
  · contradiction

/-! ### The admitted families fix the host -/

/-- **A flag family draws its port link.** The reviewer's counterexample: with one flag family,
no crossing and no port groups chosen by the host, the link phase was absent and the flag count
read zero, so Advice zero with flag count one passed. The port groups now follow from the flag
family, so the phase is present with one port flag. -/
example (flag : FlagFamily) (exit : Bool) :
    (Families.phase ⟨false, false, false, [flag], [], none, none, exit⟩).map LinkPhase.portFlags =
      some 1 :=
  rfl

/-- **A load-only batch opens the memory target.** The reviewer's counterexample: a load-only
host chose the empty exit. The exit now follows from the families, and an occupied crossing family
opens the memory target. -/
example (records : ℕ) (exit : Bool) :
    (Families.exitShape ⟨false, false, false, [], [], some records, none, exit⟩).memory = true :=
  rfl

/-- **Xgf128 pushes one weight per fixed source.** The reviewer's counterexample: an Xgf128
provider with one trace product passed. Its gathers now follow `SOURCES`, so it has nine trace
products, and each one's source value is its gather's fixed source (`Provider.Fixed`). -/
example {logT : ℕ} (r : Registered bundle logT families) (hGf : families.gf = true)
    (hClmul : families.clmul = false) : ∀ p ∈ r.products, p.products.length = 9 := by
  intro p hp
  have hKinds := r.products_kind
  simp only [Families.binaryKinds, hGf, hClmul] at hKinds
  have hKind : p.kind = .gf := by
    simpa [hKinds] using List.mem_map_of_mem (f := Provider.kind) hp
  have hCounts := (r.fixed p (List.mem_append_left _ hp)).1
  rw [hKind] at hCounts
  simp only [Provider.products, List.length_flatMap, hCounts]
  rfl

end BinaryJoltQed.Piop.Router.Cycles.Join
