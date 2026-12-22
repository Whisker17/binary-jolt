import BinaryJoltQed.Piop.Composition.Proofs.Reduction.GroupedDraw

/-!
# The grouped closing draw through the virtual slot check

The verifier uses a fixed record route. Agreement on live ranks at the given datum
transfers the hosted input test to the placed sources used in the closing bound.
The child starts at the independent native and joint weights. The slot check leaves
the folds and the scaled residual for the continuation, with no port truth required.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open scoped ENNReal
open Interactive Interaction OracleComp PFunctor FreeM Verifier Verifier.Transcript
open Router.Slots (Checked Errors slotsNative slotsNative_terms_agree)
open Router.Slots.Virtual
open VirtualOperands (ExitShape pair)
open private Placed.push_live from BinaryJoltQed.Piop.Composition.Proofs.Reduction.LiveRouting
open private prefixClaims_iff prefixSecure checkedAt prefix_of_output from
  BinaryJoltQed.Piop.Router.Slots.Proofs.Virtual.Security

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

private theorem fixed_claims {a : Admitted} {B : OracleBundle} {view : Reduce.Cycles.TableView a B}
    (p : Placement view) (prog : Memory.Bytecode.NativeConfiguration a) (data : B.Data)
    {f : Straddle.Family} (sample : Sample p.frame f) (pre : List (RoutedGather B))
    (route : Straddle.Family → ℕ → ℕ)
    (live : ∀ i < (p.frame.census f).live, route f i = ((Placed.table p data f).row i).cycle)
    (routing : Router.Slots.NativeRouting ⟨a.logT⟩ B)
    (input : Router.Slots.Input ⟨a.logT⟩) (lanes : Fin 2 → F128) :
    let fixed := sample.gather (Placed.fixed p prog route)
    let placed := sample.gather (Placed.sources p prog data)
    let holds := fun gs : List (RoutedGather B) =>
      (prefixClaims input lanes gs, data) ∈ Hosted.hostInputLanguage
        (slotsNative routing input lanes) (jointMembers a.logT gs)
    holds (pre ++ [fixed.gather, fixed.ram]) → holds (pre ++ [placed.gather, placed.ram]) := by
  intro fixed placed holds h
  have push : fixed.table.push fixed.weight = placed.table.push placed.weight :=
    Placed.push_live fixed.table placed.table rfl live fixed.weight
  have trace : fixed.gather.residual a.logT data = placed.gather.residual a.logT data :=
    congrArg (fun w => [pair a.logT w (fixed.source data)].sum - fixed.value) push
  have ram : fixed.ram.residual a.logT data = placed.ram.residual a.logT data := rfl
  let left := pre ++ [fixed.gather, fixed.ram]
  let right := pre ++ [placed.gather, placed.ram]
  have same : (left.map fun g => g.residual a.logT data) =
      (right.map fun g => g.residual a.logT data) := by
    simp only [left, right, List.map_append, List.map_cons, List.map_nil]
    exact congrArg (fun rest => (pre.map fun g => g.residual a.logT data) ++ rest)
      (congrArg₂ (fun u v : F128 => [u, v]) trace ram)
  obtain ⟨native, joint⟩ := (prefixClaims_iff routing left input lanes data).mp h
  refine (prefixClaims_iff routing right input lanes data).mpr ⟨native, ?_⟩
  apply (registeredSum_iff a.logT right data).mpr
  rw [← same]
  exact (registeredSum_iff a.logT left data).mp joint

private theorem mix_checked {B : OracleBundle} {domain : Router.Slots.TraceDomain}
    (routing : Router.Slots.NativeRouting domain B) (terms : routing.FinalValueMatches)
    (input : Router.Slots.Input domain) (lanes : Fin 2 → F128) (data : B.Data)
    (gs : List (RoutedGather B)) (exit : ExitShape) :
    Checked (prefixProtocol (slotsNative routing input lanes) domain.logT gs exit
        (prefixClaims input lanes gs)) data
      ((prefixClaims input lanes gs, data) ∈ Hosted.hostInputLanguage
        (slotsNative routing input lanes) (jointMembers domain.logT gs))
      (fun result d => (virtualOutput input lanes gs result, d) ∈ outputLanguage routing gs exit)
      (prefixRoundError exit) := by
  have sound := (prefixSecure _ (slotsNative_terms_agree domain B routing terms input lanes)
    domain.logT gs exit).sound
  have cert := checkedAt (prefixClaims input lanes gs) data sound id
  exact cert.weaken id (prefix_of_output routing gs exit input lanes)

/-- A single grouped challenge followed by the actual slot prefix, including the mix,
the six joint rounds, the exit messages, the eleven native rounds and the fold check.
The root costs one field share. The child uses exactly `prefixRoundError`, starting
with one share for the two weights.

`retain` only selects the local return value. It can return the unchanged virtual
output or keep the sampled vector with it for a subsequent bind. In the latter case
the exact virtual output language on that branch supplies `terminal` by identity.
The oracle map is unchanged.
`crates/binary-jolt-verifier/src/grinding/phase.rs::PhaseGroups::straddle_gather`,
`crates/binary-jolt-verifier/src/bitz/bridge/slots.rs::draw_mix`,
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_inputs` -/
theorem grouped_mix_checked
    {a : Admitted} {B : OracleBundle} {view : Reduce.Cycles.TableView a B}
    (p : Placement view) (prog : Memory.Bytecode.NativeConfiguration a)
    (data : B.Data) (f : Straddle.Family) (x : Point p.frame f)
    (msg : Message f) (sent : Straddle.ValueFields F128)
    (checked : decode f msg = some sent)
    (pre : List (RoutedGather B))
    (route : Straddle.Family → ℕ → ℕ)
    (live : ∀ i < (p.frame.census f).live, route f i = ((Placed.table p data f).row i).cycle)
    (routing : Router.Slots.NativeRouting ⟨a.logT⟩ B)
    (input : Router.Slots.Input ⟨a.logT⟩)
    (sums : routing.SumsToClaim) (terms : routing.FinalValueMatches)
    (exit : ExitShape) {Result : Type}
    (retain : (Fin 5 → F128) → VirtualOutput ⟨a.logT⟩ exit → Result)
    (post : Result → B.Data → Prop)
    {err : Errors (OracleProtocolSpec.challenge (Fin 5 → F128)
      (FreeM.append (prefixProtocolSpec exit) fun _ => OracleProtocolSpec.done))}
    (price : err ⟨.inl ⟨⟩, rfl⟩ = Ledger.nodeError 1)
    (prices : ∀ z, errChild oracleRoles err z =
      combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (prefixProtocolSpec exit)
        (fun _ => OracleProtocolSpec.done) (prefixRoundError exit) fun _ _ => 0) :
    let truth := Straddle.trueFields a.logT (shape p.frame f)
      (Placed.witness p prog data f) (records x) (theta x)
    let δ := sent.discrepancy truth
    let prior := (pre.map fun g => g.residual a.logT data).sum
    let sample := fun z : Fin 5 → F128 =>
      (⟨x, msg, sent, checked, ![z 0, z 1, z 2]⟩ : Sample p.frame f)
    let gs := fun z =>
      let g := (sample z).gather (Placed.fixed p prog route)
      pre ++ [g.gather, g.ram]
    let lanes := fun z : Fin 5 → F128 => ![z 3, z 4]
    let output := fun z (result : PrefixOutput exit) => virtualOutput input (lanes z) (gs z) result
    let child : (Fin 5 → F128) → Script B B Result
        (FreeM.append (prefixProtocolSpec exit) fun _ => OracleProtocolSpec.done) :=
      fun z => (prefixProtocol (slotsNative routing input (lanes z)) a.logT (gs z) exit
        (prefixClaims input (lanes z) (gs z))).bind fun result =>
          Choreo.done (retain z (output z result)) (OracleMap.id B)
    (∀ z result d, post (retain z (output z result)) d →
      (output z result, d) ∈ outputLanguage routing (gs z) exit) →
    Checked (Choreo.challenge (Fin 5 → F128) child) data
      ((input, data) ∈ Router.Slots.inputLanguage routing ∧ prior = 0 ∧ δ = 0) post err := by
  intro truth δ prior sample gs lanes output child terminal
  refine closing_checked (k := child) (post := post) (err := err)
    p prog data f x msg sent checked pre routing input sums terms price ?_
  intro z
  rw [prices z]
  unfold child
  have mixed := mix_checked routing terms input (lanes z) data (gs z) exit
  have start := fixed_claims p prog data (sample z) pre route live routing input (lanes z)
  refine Router.Slots.Checked.bind (q := OracleProtocolSpec.done)
    (mid := fun result d => (output z result, d) ∈ outputLanguage routing (gs z) exit)
    (cost := fun _ => 0) (mixed.weaken start (fun _ _ h => h)) ?_
  exact fun result d => ⟨.done fun hn ha => hn (terminal z result d ha.2)⟩

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
