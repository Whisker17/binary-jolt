import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Reduction
import BinaryJoltQed.Piop.Memory.Read.Proofs.Projection

/-!
# Prices of the memory read challenges

The comparison prefix contributes one challenge per occupied family and separates
the register coefficients from the output point. The protection price counts the folds
together with the address when a store is present. The remaining rounds are cubic.
-/

noncomputable section
namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Interaction PFunctor FreeM Ledger Memory.Read Reduce.Ports Verifier.Transcript
open scoped ENNReal NNReal
open private nodeError_one from BinaryJoltQed.Piop.Ledger.Proofs.Statements
open private occupied_eq from BinaryJoltQed.Piop.Composition.Proofs.Position.Ledger
open private countComparisons countReadMessages from
  BinaryJoltQed.Piop.Composition.Proofs.Position.Native

private theorem charge_append {p q : OracleProtocolSpec} {k : ℕ} (count : Count p k)
    (e : ChallengeNode oracleRoles p → ℝ≥0∞) (l : ChallengeNode oracleRoles q → ℝ≥0∞)
    (f : ℕ → ℝ≥0∞) (a : ∀ n, e n = f (PhaseMap.localIndex n))
    (b : ∀ n, l n = f (k + PhaseMap.localIndex n))
    (n : ChallengeNode oracleRoles (p.append fun _ => q)) :
    combineDraw (m := fun _ => ℝ≥0∞) oracleRoles p (fun _ => q) e (fun _ => l)
      n = f (PhaseMap.localIndex n) := by
  induction count generalizing f with
  | done => exact (b n).trans (congrArg f (Nat.zero_add _))
  | message _ ih =>
    rcases n with ⟨x | ⟨x,c⟩, h⟩
    · exact nomatch h
    · change _ = f (0 + _)
      rw [Nat.zero_add]
      exact ih x (fun i => e ⟨.inr ⟨x,i.val⟩,i.property⟩) f
        (fun i => (a ⟨.inr ⟨x,i.val⟩,i.property⟩).trans (congrArg f (Nat.zero_add _))) b ⟨c,h⟩
  | oracle _ ih =>
    rcases n with ⟨x | ⟨⟨⟩,c⟩, h⟩
    · exact nomatch h
    · change _ = f (0 + _)
      rw [Nat.zero_add]
      exact ih (fun i => e ⟨.inr ⟨⟨⟩,i.val⟩,i.property⟩) f
        (fun i => (a ⟨.inr ⟨⟨⟩,i.val⟩,i.property⟩).trans (congrArg f (Nat.zero_add _))) b ⟨c,h⟩
  | challenge _ ih =>
    rcases n with ⟨x | ⟨⟨⟩,c⟩, h⟩
    · exact a ⟨.inl x,h⟩
    · exact ih (fun i => e ⟨.inr ⟨⟨⟩,i.val⟩,i.property⟩) (fun j => f (1 + j))
        (fun i => a ⟨.inr ⟨⟨⟩,i.val⟩,i.property⟩)
        (fun i => (b i).trans (congrArg f (Nat.add_assoc ..))) ⟨c,h⟩

private theorem no_node {p : OracleProtocolSpec} {k : ℕ} (h : Count p k) (z : k = 0)
    (n : ChallengeNode oracleRoles p) : False := by
  induction h with
  | done => exact n.val.elim
  | message _ ih =>
    rcases n with ⟨_ | ⟨x,c⟩, h⟩
    · exact nomatch h
    · exact ih x z ⟨c,h⟩
  | oracle _ ih =>
    rcases n with ⟨_ | ⟨⟨⟩,c⟩, h⟩
    · exact nomatch h
    · exact ih z ⟨c,h⟩
  | challenge => omega

private theorem read_rounds (m : ℕ) (plan : PortPlan)
    (n : ChallengeNode oracleRoles (FreeM.append (cubicCodec.sumcheckProtocolSpec m)
      fun _ => readValuesProtocolSpec plan)) :
    PhaseMap.localIndex n < m ∧
      combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (cubicCodec.sumcheckProtocolSpec m)
        (fun _ => readValuesProtocolSpec plan) (cubicCodec.sumcheckRbrError m)
        (fun _ _ => 0) n = nodeError 3 := by
  induction m with
  | zero =>
    have count : Count (readValuesProtocolSpec plan) 0 := by
      iterate 7 refine Count.message fun _ => ?_
      exact (countReadMessages _).append Count.done
    exact (no_node count rfl n).elim
  | succ m ih =>
    rcases n with ⟨_ | ⟨_, _ | ⟨⟨⟩, child⟩⟩, h⟩
    · exact nomatch h
    · refine ⟨Nat.zero_lt_succ _, ?_⟩
      change ((((3 : ℕ) : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞) = _
      rw [ENNReal.coe_div (by simp : (Fintype.card F128 : ℝ≥0) ≠ 0), ENNReal.coe_natCast,
        ENNReal.coe_natCast]
      rfl
    · obtain ⟨lt, eq⟩ := ih ⟨child,h⟩
      refine ⟨?_, eq⟩
      change 0 + (1 + _) < _
      rw [Nat.zero_add]
      exact (Nat.add_lt_add_left lt 1).trans_eq (Nat.one_add m)

private theorem cmp_cost (cs : List ComparisonShape) (f : ℕ → ℝ≥0∞)
    (charges : ∀ i : Fin cs.length, f i = nodeError ((cs.get i).pointBits + 1))
    (reg : f cs.length = nodeError 1)
    (c : ChallengeNode oracleRoles (comparisonPhasesProtocolSpec cs)) :
    phasesError cs c = f (PhaseMap.localIndex c) := by
  induction cs generalizing f with
  | nil =>
    rcases c with ⟨_ | ⟨_,e⟩,h⟩
    · exact nodeError_one.symm.trans reg.symm
    · cases e
  | cons x xs ih =>
    rcases c with ⟨_ | ⟨⟨⟩, _ | ⟨_,n⟩⟩,h⟩
    · exact (charges ⟨0, Nat.zero_lt_succ _⟩).symm
    · exact nomatch h
    · change _ = f (1 + (0 + _))
      rw [Nat.zero_add]
      refine priced_done (phasesError xs) (fun j => f (1 + j)) (ih (fun j => f (1 + j)) ?_ ?_) ⟨n,h⟩
      · intro i
        rw [Nat.one_add]
        exact charges i.succ
      · rw [Nat.one_add]; exact reg

private theorem read_cost (plan : PortPlan) (a t : ℕ) (f : ℕ → ℝ≥0∞)
    (ports : ∀ x ∈ portComparisons plan, 0 < x.ports)
    (out : f 0 = nodeError a)
    (cmp : ∀ i : Fin (portComparisons plan).length,
      f (1 + i.val) = nodeError (((portComparisons plan).get i).pointBits + 1))
    (reg : (portComparisons plan).isEmpty = false →
      f (1 + (portComparisons plan).length) = nodeError 1)
    (k : ℕ) (hk : k = if (portComparisons plan).isEmpty then 3 else
      4 + (portComparisons plan).length)
    (protect : f (k-2) = protectionError a plan)
    (batch : f (k-1) = nodeError 1)
    (rounds : ∀ i < a+t, f (k + i) = nodeError 3)
    (c : ChallengeNode oracleRoles (configuredProtocolSpec plan a t)) :
    configuredRoundError plan a t c = f (PhaseMap.localIndex c) := by
  rcases c with ⟨_ | ⟨⟨⟩, n⟩, h⟩
  · exact out.symm
  let cs := portComparisons plan
  let m := if cs.isEmpty then 0 else cs.length + 1
  have eq : k = 1 + (m + 2) := by
    dsimp only [m, cs]
    rw [hk]
    split <;> omega
  have count : Count (comparisonsProtocolSpec cs) m := by
    have all (l : List ComparisonShape) (ok : ∀ x ∈ l, 0 < x.ports) :
        Count (comparisonsProtocolSpec l) (if l.isEmpty then 0 else l.length + 1) := by
      cases l with
      | nil => exact .done
      | cons x xs => exact countComparisons (x :: xs) ok
    exact all cs ports
  have prefixCost (n : ChallengeNode oracleRoles (comparisonsProtocolSpec cs)) :
      comparisonsError cs n = f (1 + PhaseMap.localIndex n) := by
    have all (l : List ComparisonShape)
        (cost : ∀ i : Fin l.length, f (1 + i.val) = nodeError ((l.get i).pointBits + 1))
        (rc : l.isEmpty = false → f (1 + l.length) = nodeError 1)
        (node : ChallengeNode oracleRoles (comparisonsProtocolSpec l)) :
        comparisonsError l node = f (1 + PhaseMap.localIndex node) := by
      cases l with
      | nil => exact node.val.elim
      | cons x xs => exact cmp_cost (x :: xs) (fun i => f (1 + i)) cost (rc rfl) node
    exact all cs cmp reg n
  unfold configuredRoundError
  refine charge_append count (comparisonsError cs) _ (fun i => f (1 + i)) prefixCost ?_ ⟨n,h⟩
  rintro ⟨_ | ⟨⟨⟩, _ | ⟨⟨⟩, r⟩⟩, hr⟩
  · change protectionError a plan = f (1 + (m + 0))
    rw [← protect, show k - 2 = 1 + (m + 0) by omega]
  · change (Fintype.card F128 : ℝ≥0∞)⁻¹ = f (1 + (m + (1 + 0)))
    rw [← nodeError_one, ← batch, show k - 1 = 1 + (m + (1 + 0)) by omega]
  · let node : ChallengeNode oracleRoles (FreeM.append (cubicCodec.sumcheckProtocolSpec (a+t))
        fun _ => readValuesProtocolSpec plan) := ⟨r,hr⟩
    have cost := read_rounds (a+t) plan node
    change _ = f (1 + (m + (1 + (1 + PhaseMap.localIndex node))))
    rw [show 1 + (m + (1 + (1 + PhaseMap.localIndex node))) = k + PhaseMap.localIndex node by
      omega, rounds _ cost.1]
    exact cost.2

private theorem cmp_loss (r : ℕ) : phaseLoss (comparisonGroups 1 r 1) = r + 1 + 1 := by
  rw [show comparisonGroups 1 r 1 = [⟨.point (r+1),[0]⟩, ⟨.linear 1,[0]⟩] by
    simp [comparisonGroups, group, GroupKind.len, Nat.add_comm]]
  change max (r + (1 + 1)) 0 = _
  omega

private theorem protect_loss (w : Bool) (a n : ℕ) (hn : 0 < n) :
    phaseLoss (ramProtectGroups w a n) = (if w then a + 1 else 0) + 1 := by
  cases w
  · have groups : ramProtectGroups false a n = [⟨.linear 1,[0]⟩,⟨.linear n,[1]⟩] := by
      simp [ramProtectGroups, group, GroupKind.len, hn.ne']
    rw [groups]
    rfl
  · cases a with
    | zero =>
      have groups : ramProtectGroups true 0 n = [⟨.linear 1,[0]⟩,⟨.linear n,[0]⟩] := by
        simp [ramProtectGroups, group, GroupKind.len, hn.ne']
      rw [groups]
      rfl
    | succ a =>
      have groups : ramProtectGroups true (a+1) n =
          [⟨.point (a+1),[0]⟩,⟨.linear 1,[0]⟩,⟨.linear n,[0]⟩] := by
        simp [ramProtectGroups, group, GroupKind.len, hn.ne']
      rw [groups]
      change max ((a+1) + (1 + (1+0))) 0 = (a+1) + 1 + 1
      omega

private def costs (a : ℕ) (plan : PortPlan) : List ℝ≥0∞ :=
  [nodeError a] ++ ((portComparisons plan).map (fun c => nodeError (c.pointBits+1)) ++
    (if (portComparisons plan).isEmpty then [] else [nodeError 1]) ++
    [protectionError a plan, nodeError 1])

private theorem read_draw_costs (s : Spec.Shape) :
    (memoryReadDraws (BaseParameters.ofShape s) (ScheduleInputs.ofShape s).reads ++
      [binaryDraw "memory.read batching" 1]).map (fun d => d.price.error) =
        costs s.logKRam.toNat (memoryPlan (headerPorts s)) := by
  let g := headerPorts s
  let a := s.logKRam.toNat
  let plan := fun fs : List StraddleFamily =>
    fs.map fun f => PortFamily.mk (some ⟨g.recordBits f + 1, 1⟩) false (f == .store)
  have comp (fs : List StraddleFamily) :
      portComparisons (plan fs) = fs.map fun f => ⟨g.recordBits f + 1, 1⟩ := by
    induction fs with
    | nil => rfl
    | cons f fs ih => exact congrArg (List.cons _) ih
  have same (fs : List StraddleFamily) :
      (fs.any fun f => f.headerFamily == .store) = (plan fs).any PortFamily.writes := by
    induction fs with
    | nil => rfl
    | cons f fs ih =>
      simp only [plan, List.map_cons, List.any_cons] at ih ⊢
      cases f <;> rw [ih] <;> rfl
  have protect (f : StraddleFamily) (fs : List StraddleFamily) :
      nodeError (phaseLoss (ramProtectGroups ((f :: fs).any fun i => i.headerFamily == .store)
        a (f :: fs).length)) = protectionError a (plan (f :: fs)) := by
    have pos : foldCount (plan (f :: fs)) ≠ 0 := by
      rw [foldCount, comp, List.length_map, List.length_cons]
      omega
    rw [protect_loss _ _ _ (by simp), same]
    change _ = nodeError (extraProtectionLoss (plan (f :: fs)) a + 1)
    simp only [extraProtectionLoss, pos, ↓reduceIte]
  simp only [ScheduleInputs.ofShape, occupied_eq]
  change (memoryReadDraws (BaseParameters.ofShape s)
    (straddleReads s ((occupiedFamilies g).map fun f => (f.headerFamily, g.recordBits f))) ++
    _).map _ = costs a (plan (occupiedFamilies g))
  cases occupiedFamilies g with
  | nil =>
    change [nodeError a, nodeError 1, nodeError 1] =
      [nodeError a, (Fintype.card F128 : ℝ≥0∞)⁻¹, nodeError 1]
    rw [nodeError_one]
  | cons f fs =>
    have nz (w : Bool) : (ramProtectGroups w a (f :: fs).length).isEmpty = false := by
      simp [ramProtectGroups, group, GroupKind.len]
    have loss (r : ℕ) :
        (groupDraw "memory.read comparison" (comparisonGroups 1 r 1)).price.error =
          nodeError (r + 1 + 1) := congrArg nodeError (cmp_loss r)
    have priceProtect (w : Bool) : (groupDraw "memory.read RamProtect"
        (ramProtectGroups w a (f :: fs).length)).price.error =
        nodeError (phaseLoss (ramProtectGroups w a (f :: fs).length)) := rfl
    simp only [straddleReads, List.isEmpty_cons, Bool.false_eq_true, ↓reduceIte, memoryReadDraws,
      List.isEmpty_map, List.length_map, List.any_map, Function.comp_def, costs, comp,
      List.map_append, List.map_map, List.append_assoc]
    simp only [← show a = s.logKRam.toNat from rfl, nz, Bool.false_eq_true, ↓reduceIte,
      List.map_cons, List.map_nil, loss, priceProtect, protect]
    rfl

theorem read_charge (s : Spec.Shape) (a t : ℕ) (plan : PortPlan)
    (ha : a = s.logKRam.toNat) (ht : t = s.logT) (hp : plan = memoryPlan (headerPorts s)) :
    configuredRoundError plan a t = bridgeCharge s ∘ PhaseMap.hosted .memoryRead
      (if (portComparisons plan).isEmpty then 3 else 4 + (portComparisons plan).length) := by
  let cs := portComparisons plan
  let k := if cs.isEmpty then 3 else 4 + cs.length
  let ds := memoryReadDraws (BaseParameters.ofShape s) (ScheduleInputs.ofShape s).reads ++
    [binaryDraw "memory.read batching" 1]
  have prices : ds.map (fun d => d.price.error) = costs a plan := by
    rw [ha, hp]
    exact read_draw_costs s
  have mem {p : Phase} (h : p ∈ memoryReadPhases (BaseParameters.ofShape s)
      (ScheduleInputs.ofShape s).reads []) : bridgeCharge s (some p.id) = p.error :=
    charge_of_mem (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _
      (List.mem_append_left _ (List.mem_append_right _ h)))))
  have draw (i : ℕ) (e : ℝ≥0∞) (hi : i < k) (he : (costs a plan)[i]? = some e) :
      price s .memoryRead k i = e := by
    rw [← prices, List.getElem?_map] at he
    obtain ⟨d,hd,rfl⟩ := Option.map_eq_some_iff.mp he
    rw [price, ite_eq_left hi]
    apply mem (p := ⟨⟨.memoryRead,0,.draw i⟩,d.name,d.price⟩)
    apply List.mem_append_left
    exact List.mem_map.mpr ⟨(d,i), List.mem_zipIdx_iff_getElem?.mpr hd, rfl⟩
  have ports : ∀ x ∈ cs, 0 < x.ports := by
    intro x hx
    obtain ⟨f,hf,hx⟩ := List.mem_filterMap.mp hx
    rw [hp] at hf
    obtain ⟨i,_,rfl⟩ := List.mem_map.mp hf
    cases hx
    exact Nat.zero_lt_succ _
  have last : costs a plan = ([nodeError a] ++ cs.map (fun c => nodeError (c.pointBits+1)) ++
      (if cs.isEmpty then [] else [nodeError 1])) ++ [protectionError a plan, nodeError 1] := by
    simp only [costs, cs, List.append_assoc]
  have len : ([nodeError a] ++ cs.map (fun c => nodeError (c.pointBits+1)) ++
      (if cs.isEmpty then [] else [nodeError 1])).length = k - 2 := by
    unfold k
    cases cs <;> simp
    omega
  have enough : 3 ≤ k := by unfold k; split <;> omega
  funext c
  refine read_cost plan a t (price s .memoryRead k) ports (draw 0 _ (by omega) rfl)
    ?_ ?_ k rfl (draw _ _ (by omega) ?_) (draw _ _ (by omega) ?_) ?_ c
  · intro i
    apply draw
    · have positive : cs.isEmpty = false := List.isEmpty_eq_false_iff.mpr
        (List.ne_nil_of_length_pos (Nat.zero_lt_of_lt i.isLt))
      rw [show k = 4 + cs.length by simp [k,positive]]
      change 1 + i.val < 4 + (portComparisons plan).length
      omega
    · simp only [costs, List.singleton_append, Nat.one_add, List.getElem?_cons_succ]
      rw [List.getElem?_append_left (by simp only [List.length_append,List.length_map]; omega),
        List.getElem?_append_left (by simp)]
      simp [i.isLt]
  · intro active
    have hk : k = 4 + (portComparisons plan).length := by simp [k, cs, active]
    apply draw _ _ (by omega)
    simp only [costs, active, Bool.false_eq_true, ↓reduceIte, List.append_assoc,
      List.singleton_append, Nat.one_add, List.getElem?_cons_succ]
    rw [List.getElem?_append_right (by simp), List.length_map, Nat.sub_self]
    rfl
  · rw [last, List.getElem?_append_right (by omega), len, Nat.sub_self]
    rfl
  · rw [last, List.getElem?_append_right (by omega), len,
      show k - 1 - (k - 2) = 1 by omega]
    rfl
  · intro i hi
    rw [price, ite_eq_right (by omega), Nat.add_sub_cancel_left]
    apply mem (p := ⟨⟨.memoryRead,0,.round i⟩, "memory.read round", .binary 3⟩)
    apply List.mem_append_right
    have base (j : Fin (a+t)) : Hosted.paddedDegree (a+t) (a+t) (fun _ => 3) j = 3 := by
      simp [Hosted.paddedDegree, j.isLt]
    have deg : hostedDegrees (a+t) 3 [] = List.replicate (a+t) 3 :=
      (congrArg List.ofFn (funext base)).trans (List.ofFn_const _ _)
    unfold hostedRoundPhases
    rw [show (BaseParameters.ofShape s).logT = t from ht.symm,
      show (BaseParameters.ofShape s).logKRam = a from ha.symm, deg, List.map_replicate]
    exact round_mem _ _ _ hi

end BinaryJoltQed.Piop.Composition.Configured
