import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Correction
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Sparse.Cycles

/-!
# Recovering links before the disjointness check

The corrected RAM member determines a second family of cycle summands on the
same witness. Its protocol has the same verifier on every transcript. The
modified family proves the straddle links without claiming that the modified
RAM sum already equals the native fold required by the slot verifier.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured.LinkProof

open Interactive Interaction Router Reduce.Ports Verifier.Transcript Integer.Bridge
open Integer.Bridge.AdapterProofs
open private forall_append link_terminal from BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Adapter
open private sound_attached from BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link
open private core_input absent from BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Claims
open private link_terminal_without_advice from BinaryJoltQed.Piop.Composition.Proofs.Honest.Slots

set_option maxRecDepth 4096

variable {shape : Spec.Shape} {a : Verifier.Admitted} {B : OracleBundle}
  {view : Reduce.Cycles.TableView a B} {g : PortGeometry}
  (n : Memory.Bytecode.NativeConfiguration a) (p : PortPlacement g view)
  (trace : B.Data → BitTable a) (records : B.Data → List Rv64i.StraddleRecord)
  (x : Cycles.Input a) (d : B.Data) (advice : Bool)
  (pre : Cycles.NativeBatch a ⟨B,trace⟩ Unit (linkPhase g))
  (project : pre.Opening → CycleValues advice (g.occupied .load) (g.occupied .store))

def attached : Cycles.NativeConfiguration a ⟨B,trace⟩ Unit (linkPhase g) :=
  {nativeRouter (bundle := B) n trace records x g p.tables advice with
    batch := attachStraddles pre project (links (bundle := B) g n trace p.tables x)}

private theorem revised_agree
    (terminal : pre.toMemberBatch.TerminalAgrees)
    (words : ∀ linked point opening data,
      (pre.output linked point opening,data) ∈ pre.outputClaims →
      project opening = adjust (routerValues n trace records x (g.occupied .load) advice
        (g.occupied .store) point data) (overlap n p trace x data point)) :
    (attached n p trace records x advice pre project).batch.toMemberBatch.TerminalAgrees := by
  let s := links (bundle := B) g n trace p.tables x
  intro l y op data valid
  obtain ⟨hn, hs⟩ := valid
  let P (z : F128) (m : Cycles.CycleMember a B) :=
    z = (m.poly (Cycles.FixedCycleCoordinates.initial a) data).eval y
  change ∀ i, P (Fin.append (pre.terminal l y op.1) (s.terminal l (project op.1) op.2) i)
    (Fin.append (pre.member l) (s.member l) i)
  apply (forall_append P _ _ _ _).mpr
  refine ⟨terminal l y op.1 data hn, ?_⟩
  change op.2 = s.openingAt l y data at hs
  rw [hs]
  have shared : s.NativeWordsAgree l y (project op.1) data := by
    rw [words _ _ _ _ hn]
    exact shared_words n trace records p x advice l y data
  cases advice
  · exact link_terminal_without_advice s l y _ data shared
  · exact link_terminal s l y _ data shared

variable (other : Fin pre.count → Cycles.CycleMember a B) (claims : Set (pre.Out × B.Data))

def revisedBatch : Cycles.NativeBatch a ⟨B,trace⟩ Unit (linkPhase g) :=
  {pre with member := fun _ => other, outputClaims := claims}

set_option maxHeartbeats 600000 in
theorem early_links
    (ht : a.logT = shape.logT) (hg : g = headerPorts shape)
    (contract : (attached n p trace records x advice pre project).OutputContract)
    (static : ∀ l l', pre.claim l = pre.claim l')
    (terminal : (revisedBatch trace pre other claims).toMemberBatch.TerminalAgrees)
    (words : ∀ linked point opening data,
      (pre.output linked point opening,data) ∈ claims →
      project opening = adjust (routerValues n trace records x (g.occupied .load) advice
        (g.occupied .store) point data) (overlap n p trace x data point))
    (rest : (attached n p trace records x advice pre project).batch.Out → Batches B)
    (tail : ∀ l y op,
      let z := (attached n p trace records x advice pre project).batch.output l y op
      (rest z).Proves shape d ((pre.output l y op.1,d) ∈ claims ∧
        op.2 = (links (bundle := B) g n trace p.tables x).openingAt l y d ∧
        (Composition.nativeRouter (bundle := B) g n trace records p.tables x advice).pendingLinks
          x.slotPoint l.links d)) :
    (cycleRun trace (attached n p trace records x advice pre project) rest).Proves shape d
      ((Composition.nativeRouter (bundle := B) g n trace records p.tables x false).familyHolds () d) := by
  let old := attached n p trace records x advice pre project
  let next := revisedBatch trace pre other claims
  let alt := attached n p trace records x advice next project
  have checked : Stage alt (straddleLinkLoss g) := by
    refine ⟨revised_agree n p trace records x advice next project terminal words, contract, ?_⟩
    apply sound_attached (bundle := B) n trace records x p.tables advice next project
    intro l l' data before i
    have eq : next.claim l' i = next.claim l i := congrFun (static l' l) i
    rw [eq]
    exact before i
  have sound := Cycles.configured_round_by_round_sound a _ _ (linkPhase g) alt none
    (Ledger.nodeError (straddleLinkLoss g)) checked.terminal checked.contract checked.link
  have transfer : (Choreo.oracleVerifier (Cycles.configuredProtocol a (linkPhase g) old none)).rbrSoundnessUsing
      (Cycles.configuredInputLanguage (linkPhase g) alt none)
      (Cycles.configuredOutputLanguage alt none)
      ⟨Choreo.uniformDraw (Cycles.configuredProtocolSpec a.logT (linkPhase g) old.batch.count old.batch.Opening)⟩
      (Cycles.configuredRoundError a.logT (Ledger.nodeError (straddleLinkLoss g)) (linkPhase g)
        old.batch.count old.batch.Opening) := by
    refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨⟨⟩,u⟩ bad => ?_
    refine (HostProofs.soundnessTree sound (x := ((),u)) bad).weaken (fun h => h) ?_
    intro tr acc
    erw [Choreo.oracleVerifier_validAcceptance_iff] at acc ⊢
    have eq : (Cycles.configuredProtocol a (linkPhase g) alt none ()).eval u tr =
        (Cycles.configuredProtocol a (linkPhase g) old none ()).eval u tr :=
      configured_eval_eq old alt.batch.member alt.batch.outputClaims u tr
    erw [eq]
    exact acc
  refine (Batches.proves_apply (x := ()) (rest := rest) (a := PhaseMap.hosted .routerCycles
      (1 + (linkPhase g).isSome.toNat)) (d := d) transfer
      (fun i => (congrFun (cycle_charge shape _ _ _ _ ht hg) i).le) ?_).mono ?_
  · intro tr
    obtain ⟨l, y, op, eq⟩ := cycle_output old d tr
    erw [eq]
    apply (tail l y op).mono
    rintro ⟨valid, opened, pending⟩
    refine ⟨⟨valid, opened⟩, ?_⟩
    obtain ⟨slot, _, links⟩ := contract l y op
    change old.pendingLinks (old.batch.outputSlotPoint (old.batch.output l y op))
      (old.batch.outputLinks (old.batch.output l y op)) d
    rw [show old.batch.outputSlotPoint (old.batch.output l y op) = _ from slot,
      show old.batch.outputLinks (old.batch.output l y op) = _ from links]
    exact pending
  · intro good
    exact (core_input alt d good (fun h f mem => by
      rw [absent (g := g) h] at mem
      contradiction)).1

end BinaryJoltQed.Piop.Composition.Configured.LinkProof
