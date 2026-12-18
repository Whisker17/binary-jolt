import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Pipeline
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Slots

/-!
# Applying the router reductions at a cycle batch

The cycle stage checks either the polynomial selected by a failed decoding or
mirror, or the member equations and links. Its input supplies the folds of the
slot batch, and a separate test recovers links before disjointness is known.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured.LinkProof

open Interactive Router Reduce.Ports Verifier.Transcript Integer.Bridge Protocol MvPolynomial

variable {shape : Spec.Shape} {a : Verifier.Admitted} {B : OracleBundle}
  {view : Reduce.Cycles.TableView a B} {g : PortGeometry}
  (n : Memory.Bytecode.NativeConfiguration a) (p : PortPlacement g view)
  (trace : B.Data → BitTable a) (records : B.Data → List Rv64i.StraddleRecord)
  (d : B.Data)

def cycleRun (batch : Cycles.NativeConfiguration a ⟨B,trace⟩ Unit (linkPhase g))
    (rest : batch.batch.Out → Batches B) :=
  Batches.applyBatch (Cycles.configuredProtocol a (linkPhase g) batch none) ()
    (PhaseMap.hosted .routerCycles (1 + (linkPhase g).isSome.toNat)) rest

theorem make_step (x : Cycles.Input a)
    (batch : Cycles.NativeConfiguration a ⟨B,trace⟩ Unit (linkPhase g))
    (checked : Stage batch (straddleLinkLoss g))
    (ht : a.logT = shape.logT) (hg : g = headerPorts shape)
    (rest : batch.batch.Out → Batches B)
    (P : Prop)
    (project : ((), d) ∈ Cycles.configuredInputLanguage (linkPhase g) batch none → P)
    (tail : ∀ linked point opening,
      let y := batch.batch.output linked point opening
      (rest y).Proves shape d (Reports n p trace records d x linked point ∧
        (ChunksOneHot a.widths (fieldTable (trace d)) → Configured.Decodes p d →
        Required n p (trace d) d → (y,d) ∈ batch.batch.outputClaims ∧
          batch.pendingLinks (batch.view ()).slotPoint linked.links d)))
    (address : AddressFailure n p d → ∀ linked point opening,
      (rest (batch.batch.output linked point opening)).Proves shape d False)
    (early : ChunksOneHot a.widths (fieldTable (trace d)) → Configured.Decodes p d →
      (cycleRun trace batch rest).Proves shape d
        ((Composition.nativeRouter (bundle := B) g n trace records p.tables x false).familyHolds () d)) :
    CycleStep n p trace records d shape x (cycleRun trace batch rest) P := by
  refine ⟨?_, ?_, early, ?_⟩
  · intro poly deg budget vanish
    apply cycle_restrict batch checked.contract ht hg d poly deg budget rest
    exact fun l y o => (tail l y o).mono (fun h => vanish l y h.1)
  · intro bad
    refine (cycle_restrict batch checked.contract ht hg d 1 (fun _ => by simp) (by simp)
      rest (fun l y o => (address bad l y o).mono False.elim)).mono one_ne_zero
  · intro hot decoded req
    refine (Stage.run batch checked ht hg d (ι := Empty) (fun _ _ _ => 0) (fun _ _ => True) rest
      ?_).mono (fun h => project h.1)
    intro l y o
    apply (tail l y o).mono
    intro h
    obtain ⟨values, pending⟩ := h.2 hot decoded req
    exact ⟨values, pending, trivial, fun i => nomatch i⟩

theorem reports_of_output (x : Cycles.Input a) (linked : Cycles.LinkedStatement Unit (linkPhase g))
    (point : Fin a.logT → F128) {advice : Bool}
    (values : CycleValues advice (g.occupied .load) (g.occupied .store))
    (opening : StraddleOpening (g.occupied .load) (g.occupied .store))
    (facts : MemoryFacts n p (trace d) (records d) d (routerClaims g x point values linked opening))
    (mirror : RouterMirrors (trace d) x.slotPoint point) :
    Reports n p trace records d x linked point :=
  ⟨routerClaims g x point values linked opening, rfl, rfl, rfl, facts, mirror⟩

end BinaryJoltQed.Piop.Composition.Configured.LinkProof
