import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Step

/-!
# The RAM member before proving disjointness

A single overlap coefficient, fixed by the slot point, multiplies the protected
word table. Subtracting this term from the source column changes just the memory
member of the five routers. Its degree and its terminal formula are unchanged.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured.LinkProof

open Interactive Router Reduce.Ports Verifier.Transcript Integer.Bridge Protocol
open EvalContext (mleAt slice eqAt)
open private extend_eq extend_constant from BinaryJoltQed.Piop.Router.Cycles.Proofs.OpeningValues
open private initial_table from BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Adapter
open private bridge_mle from BinaryJoltQed.Piop.Composition.Proofs.Interfaces
open private zeroStatement from BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link
open private shared_eq from BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Router

variable {shape : Spec.Shape} {a : Verifier.Admitted} {B : OracleBundle}
  {view : Reduce.Cycles.TableView a B} {g : PortGeometry}
  (n : Memory.Bytecode.NativeConfiguration a) (p : PortPlacement g view)
  (trace : B.Data → BitTable a) (records : B.Data → List Rv64i.StraddleRecord)
  (x : Cycles.Input a) (d : B.Data)

def overlap (point : Fin a.logT → F128) : F128 :=
  let bit := slice x.slotPoint 0 6
  Memory.Read.correction (readConfig n) (readHooks n p) (trace d) d bit *
    Cycles.tableAt a (Memory.Read.protectedResidual (readConfig n) (trace d)) bit point

def adjust {advice load store : Bool} (values : CycleValues advice load store) (z : F128) :=
  {values with base := {values.base with ramRead := values.base.ramRead - z}}

variable (point : Fin a.logT → F128)
  (linked : Cycles.LinkedStatement Unit (linkPhase g)) (advice : Bool)
  (values : CycleValues advice (g.occupied .load) (g.occupied .store))
  (opening : StraddleOpening (g.occupied .load) (g.occupied .store))

theorem adjusted_output
    (count : CountCorrect p records d)
    (present : advice = true → n.configuration.adv = true)
    (hot : ChunksOneHot a.widths (fieldTable (trace d))) (decoded : Configured.Decodes p d)
    (facts : MemoryFacts n p (trace d) (records d) d
      (routerClaims g x point values linked opening)) :
    values = adjust (routerValues n trace records x (g.occupied .load) advice (g.occupied .store)
        point d) (overlap n p trace x d point) ∧
      opening = (links (bundle := B) g n trace p.tables x).openingAt linked point d ∧
      (Composition.nativeRouter (bundle := B) g n trace records p.tables x advice).pendingLinks
        x.slotPoint linked.links d := by
  obtain ⟨m, reported, bits, valid⟩ := facts.param
  rw [← reported] at bits
  obtain ⟨pending, weights⟩ := StraddlePlacement.port_links n p m d trace records x point
    linked advice values opening reported bits valid
  refine ⟨?_, StraddlePlacement.link_opening n p d trace x point linked opening
      (shared_eq n p trace records d x point linked advice values opening hot facts)
      (fun f hf => (weights f hf).1), pending⟩
  let restored := {values with base := nativeValues n (records d) x.slotPoint point (trace d)}
  have truth := values_of_router (bundle := B) n trace records x d point linked advice restored opening
    _ rfl rfl (fun h => facts.advice (present h)) facts.increment (by
      intro f hf
      change (routerClaims g x point values linked opening).count f = _
      rw [← reported]
      exact (weights f hf).2.trans (count decoded f hf point))
  rw [← truth]
  exact congrArg (fun b => {values with base := b}) (facts.corrected decoded)

def wordCoefficient (wide : Bool) (s : Fin 17 → F128) : F128 :=
  if wide then eqAt (slice s 9 2) 0 else Cycles.memoryWordWeight s 0

private theorem adjusted_term {adv load store : Bool} (wide : Bool) (s : Fin 17 → F128)
    (v : CycleValues adv load store) (z : F128) :
    routerTerm wide s (adjust v z) 2 =
      routerTerm wide s v 2 - wordCoefficient wide s * z * v.base.pos0 * v.base.accessKind := by
  have narrow (c a b r s : F128) :
      (c * (a - z) + b) * r * s = (c * a + b) * r * s - c * z * r * s := by ring
  have full (c a b t r s : F128) :
      (c * (a - z) + b + t) * r * s = (c * a + b + t) * r * s - c * z * r * s := by ring
  cases wide
  · exact narrow (Cycles.memoryWordWeight s 0) v.base.ramRead
      (Cycles.memoryWordWeight s 1 * v.base.rdPre) v.base.pos0 v.base.accessKind
  · let w := eqAt (slice s 9 2)
    exact full (w 0) v.base.ramRead (w 1 * v.base.rdPre) (w 2 * v.incrementValue)
      v.base.pos0 v.base.accessKind

theorem unchanged_term {adv load store : Bool} (wide : Bool) (s : Fin 17 → F128)
    (v : CycleValues adv load store) (z : F128) (i : Fin 5) (other : i ≠ 2) :
    routerTerm wide s (adjust v z) i = routerTerm wide s v i := by
  have same : Cycles.variantWordValues (adjust v z).base = Cycles.variantWordValues v.base := rfl
  have output : Cycles.memberOutput s (adjust v z).base i = Cycles.memberOutput s v.base i := by
    unfold Cycles.memberOutput
    rw [same]
    have swap (a b c d e w : F128) : ![a,b,c,d,e] i = ![a,b,w,d,e] i := by
      fin_cases i
      · rfl
      · rfl
      · exact (other rfl).elim
      · rfl
      · rfl
    apply swap
  simp only [routerTerm, Composition.routerTerm, other, and_false, ↓reduceIte, output]
  rfl

private def modified : Fin 5 → Fin (2 ^ a.logT) → F128 :=
  let f := factors n trace records x (g.occupied .load) 2 d
  let bit := slice x.slotPoint 0 6
  let c := Memory.Read.correction (readConfig n) (readHooks n p) (trace d) d bit
  let protectedWord := Cycles.cycleFactor a (Memory.Read.protectedResidual (readConfig n) (trace d)) bit
  fun i => if i = 1 then
    fun j => f 1 j - wordCoefficient n.configuration.zicclsm x.slotPoint * (c * protectedWord j)
    else f i

def adjustedMember : Cycles.CycleMember a B where
  poly fixed d := Cycles.cycleProduct fixed (modified n p trace records x d)
  degreeOf_le fixed d := Cycles.cycleProduct_degreeOf_le fixed (modified n p trace records x d)
  partialEvalFirst_poly fixed d :=
    Cycles.partialEvalFirst_cycleProduct fixed (modified n p trace records x d)

private theorem product_initial (f : Fin 5 → Fin (2 ^ a.logT) → F128) :
    (Cycles.cycleProduct (Cycles.FixedCycleCoordinates.initial a) f).eval point =
    mleAt point (f 0) * mleAt point (f 1) * mleAt point (f 2) * mleAt point (f 3) *
      mleAt point (f 4) := by
  simp only [Cycles.cycleProduct, Cycles.restrictedCycleTable, Cycles.FixedCycleCoordinates.initial,
    CPoly.CMvPolynomial.eval_mul, initial_table, bridge_mle]

set_option maxHeartbeats 600000 in
theorem adjusted_eval
    (v : CycleValues advice (g.occupied .load) (g.occupied .store))
    (hv : v = routerValues n trace records x (g.occupied .load) advice (g.occupied .store) point d)
    (truth : Protocol.eq x.outerCyclePoint point * routerTerm n.configuration.zicclsm x.slotPoint v 2 =
      ((cycleMember n trace records x (g.occupied .load) 2).poly
        (Cycles.FixedCycleCoordinates.initial a) d).eval point) :
    Protocol.eq x.outerCyclePoint point * routerTerm n.configuration.zicclsm x.slotPoint
      (adjust v (overlap n p trace x d point)) 2 =
      ((adjustedMember n p trace records x).poly (Cycles.FixedCycleCoordinates.initial a) d).eval point := by
  let f := factors n trace records x (g.occupied .load) 2 d
  let m := modified n p trace records x d
  have diff : mleAt point (m 1) = mleAt point (f 1) -
      wordCoefficient n.configuration.zicclsm x.slotPoint * overlap n p trace x d point := by
    have dist (u b : Fin (2 ^ a.logT) → F128) (w c : F128) :
        mleAt point (fun i => u i - w * (c * b i)) =
          mleAt point u - w * (c * mleAt point b) := by
      simp only [mleAt, mul_sub, Finset.sum_sub_distrib, Finset.mul_sum]
      apply congrArg (fun r => mleAt point u - r)
      exact Finset.sum_congr rfl (fun _ _ => by ring)
    simp only [m, modified, ite_true, f, overlap, Cycles.tableAt]
    apply dist
  have eq : mleAt point (f 0) = Protocol.eq x.outerCyclePoint point := extend_eq _ _
  have pos : mleAt point (f 2) = v.base.pos0 := by rw [hv]; rfl
  have access : mleAt point (f 3) = v.base.accessKind := by rw [hv]; rfl
  have one : mleAt point (f 4) = 1 := extend_constant _ _
  change _ = (Cycles.cycleProduct (Cycles.FixedCycleCoordinates.initial a) f).eval point at truth
  change _ = (Cycles.cycleProduct (Cycles.FixedCycleCoordinates.initial a) m).eval point
  rw [adjusted_term, mul_sub, truth, product_initial, product_initial, diff]
  have same (j : Fin 5) (hj : j ≠ 1) : m j = f j := by simp only [m, modified, hj, ite_false, f]
  rw [same 0 (by decide), same 2 (by decide), same 3 (by decide), same 4 (by decide),
    eq, pos, access, one]
  ring


def revised (index : Fin 5) : Cycles.CycleMember a B :=
  if index = 2 then adjustedMember n p trace records x
  else cycleMember n trace records x (g.occupied .load) index

theorem revised_terminal
    (original : (routers n trace records x (g.occupied .load) advice (g.occupied .store)
      (linkPhase g)).toMemberBatch.TerminalAgrees)
    (valid : values = adjust (routerValues n trace records x (g.occupied .load) advice
      (g.occupied .store) point d) (overlap n p trace x d point)) :
    ∀ i, Protocol.eq x.outerCyclePoint point * routerTerm n.configuration.zicclsm x.slotPoint values i =
      ((revised n p trace records x i).poly (Cycles.FixedCycleCoordinates.initial a) d).eval point := by
  intro i
  let v := routerValues n trace records x (g.occupied .load) advice (g.occupied .store) point d
  have same (k : Fin 5) :
      Protocol.eq x.outerCyclePoint point * routerTerm n.configuration.zicclsm x.slotPoint v k =
      ((cycleMember n trace records x (g.occupied .load) k).poly
        (Cycles.FixedCycleCoordinates.initial a) d).eval point :=
    original (zeroStatement (linkPhase g)) point v d rfl k
  rw [valid, revised]
  split
  · rename_i h
    subst i
    exact adjusted_eval n p trace records x d point advice v rfl (same 2)
  · rename_i h
    rw [unchanged_term _ _ _ _ i h]
    exact same i

end BinaryJoltQed.Piop.Composition.Configured.LinkProof
