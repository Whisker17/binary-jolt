import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Dispatch
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Residual
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Memory
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Mirror

/-!
# Router claims from the two memory checks

The link tables determine the straddle weights, targets and multiplicities.
Together with the native word, selector and increment claims they determine
the cycle openings at the point returned by the configured script.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured.LinkProof

open Interactive Router Reduce.Ports Verifier.Transcript Integer.Bridge Protocol
open MvPolynomial

variable {shape : Spec.Shape} {a : Verifier.Admitted} {B : OracleBundle}
  {view : Reduce.Cycles.TableView a B} {g : PortGeometry}
  (n : Memory.Bytecode.NativeConfiguration a) (p : PortPlacement g view)
  (trace : B.Data → BitTable a) (records : B.Data → List Rv64i.StraddleRecord)
  (d : B.Data)

def AddressFailure : Prop :=
  ∃ poly : MvPolynomial (Fin (readConfig n).logKRam) F128, poly ≠ 0 ∧
    (∀ j, poly.degreeOf j ≤ 2) ∧ ∀ claims : MemoryClaims n p,
      (claims.ports, d) ∈ parameterInputLanguage g (pointerReads g) (O := B) p.tables →
        eval claims.reads.aRam poly = 0

def CountCorrect : Prop :=
  Configured.Decodes p d → ∀ f ∈ occupiedFamilies g, ∀ point : Fin a.logT → F128,
    (∑ s, (p.tables d f s).selectorSum * cycleProduct (pointerReads g f)
      (point ∘ Fin.cast (congrArg PortGeometry.logCycles p.dimensions)) (p.tables d f s)) =
    EvalContext.mleAt point (Constraints.Run.familyCount (records d) (f == .store))

def Linked : Prop :=
  ∀ x : Cycles.Input a, (Composition.nativeRouter (bundle := B) g n trace records p.tables x false).familyHolds () d

def Safe : Prop :=
  ChunksOneHot a.widths (fieldTable (trace d)) → Configured.Decodes p d → Linked n p trace records d →
    Required n p (trace d) d

structure Routed : Prop where
  decoded : Configured.Decodes p d
  hot : ChunksOneHot a.widths (fieldTable (trace d))
  links : Linked n p trace records d
  compared : Memory.Read.ComparisonsAgree (readConfig n) (readHooks n p) (trace d) d

variable (input : Cycles.Input a) (point : Fin a.logT → F128)
  (linked : Cycles.LinkedStatement Unit (linkPhase g)) (advice : Bool)
  (values : CycleValues advice (g.occupied .load) (g.occupied .store))
  (opening : StraddleOpening (g.occupied .load) (g.occupied .store))

private theorem shared_eq
    (hot : ChunksOneHot a.widths (fieldTable (trace d)))
    (facts : MemoryFacts n p (trace d) (records d) d
      (routerClaims g input point values linked opening)) :
    opening.shared = ((links (bundle := B) g n trace p.tables input).openingAt linked point d).shared := by
  by_cases present : (g.occupied .load || g.occupied .store) = true
  · have occ : (occupiedFamilies g).isEmpty ≠ true := by
      cases h : g.occupied .load <;> cases k : g.occupied .store <;>
        simp [occupiedFamilies, h, k] at present ⊢
    obtain ⟨code, addr⟩ := facts.shared hot opening.shared
      (by simp only [routerClaims, ite_eq_right occ])
    have ext (x y : Straddle.RouterCells) (hc : x.code = y.code)
        (ha : x.address = y.address) : x = y := by
      cases x
      cases y
      congr 1
    refine ext _ _ ?_ ?_
    · rw [StraddleOpening.shared, dite_eq_left present] at code
      simp only [StraddleOpening.shared, dite_eq_left present, StraddleLinks.openingAt,
        Straddle.tableValue, Cycles.eval_table_eq_mleAt]
      exact code
    · rw [StraddleOpening.shared, dite_eq_left present] at addr
      simp only [StraddleOpening.shared, dite_eq_left present, StraddleLinks.openingAt,
        Straddle.tableValue, Cycles.eval_table_eq_mleAt]
      exact addr
  · simp only [StraddleOpening.shared, dite_eq_right present]

/-- All the claims used by the native and straddle members at a correctly reported RAM word. -/
theorem router_output
    (count : CountCorrect p records d)
    (present : advice = true → n.configuration.adv = true)
    (hot : ChunksOneHot a.widths (fieldTable (trace d))) (decoded : Configured.Decodes p d)
    (required : Required n p (trace d) d)
    (facts : MemoryFacts n p (trace d) (records d) d
      (routerClaims g input point values linked opening)) :
    values = routerValues n trace records input (g.occupied .load) advice (g.occupied .store)
        point d ∧
      opening = (links (bundle := B) g n trace p.tables input).openingAt linked point d ∧
      (Composition.nativeRouter (bundle := B) g n trace records p.tables input advice).pendingLinks
        input.slotPoint linked.links d := by
  obtain ⟨m, reported, bits, valid⟩ := facts.param
  rw [← reported] at bits
  obtain ⟨pending, weights⟩ := StraddlePlacement.port_links n p m d trace records input point
    linked advice values opening reported bits valid
  refine ⟨values_of_router (bundle := B) n trace records input d point linked advice values opening
    _ rfl (facts.base decoded required) (fun h => facts.advice (present h)) facts.increment ?_,
    StraddlePlacement.link_opening n p d trace input point linked opening
      (shared_eq n p trace records d input point linked advice values opening hot facts)
      (fun f hf => (weights f hf).1), pending⟩
  intro f hf
  rw [← reported]
  exact (weights f hf).2.trans (count decoded f hf point)

end BinaryJoltQed.Piop.Composition.Configured.LinkProof
