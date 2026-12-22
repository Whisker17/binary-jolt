import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Carry
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.Original
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule
import BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Host.Composition
import BinaryJoltQed.Piop.Openings.Proofs.Security
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Security
import BinaryJoltQed.Piop.Router.Slots.Proofs.GatherSoundness

/-!
# Closing the reduction on the original sheets

The cycle reduction returns the very claim and table checked by the opening.
The direct branch queries the columns without further draws. A deferred family
endpoint uses the column coefficients, scale and quadratic rounds. The final
discard has no challenge and leaves no claim for a later batch. These are
ideal-oracle errors. Rust's sheet fold and column-point draw on the direct
branch belong to the commitment opening.

* `checked_reduce_original` works at every configured input.
* `checked_finish_original` uses the fixed no-M windows and the actual packet.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript
open Reduce.Cycles Openings
open Router.Slots (Checked Errors)
open Memory.Bytecode.HostComposition (errors)
open private run_applyBatch from BinaryJoltQed.Piop.Composition.Proofs.Carry
open private Router.Slots.Checked.rejected from
  BinaryJoltQed.Piop.Router.Slots.Proofs.GatherSoundness
open private lastMoves finishMoves columnCount column_count finish_follows from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule

variable {a : Admitted} {O : OracleBundle} {view : TableView a O} {sh : BatchShape a}

/-- Identify the continuation chosen by `run` on an inhabited wire. The bind
keeps prefix failures even when the rest of the transcript is well formed. -/
private theorem checked_append {X : Type} {p q : OracleProtocolSpec}
    [Choreo.HasUniformChallenges p] [Choreo.HasUniformChallenges q]
    (batch : Script O O X p) (phases : PhaseMap p) (rest : X → Batches O)
    (runs : ∀ x, (rest x).Follows q) {d : O.Data} {state : Prop}
    {mid : X → O.Data → Prop} {err : Errors p} {cost : Errors q}
    (first : Checked batch d state mid err)
    (next : ∀ x data, Checked ((rest x).run q (runs x)) data (mid x data)
      (fun _ _ => True) cost) :
    Checked ((Batches.step batch phases rest).run (FreeM.append p fun _ => q)
      ⟨q, rfl, runs⟩) d state (fun _ _ => True) (errors err cost) := by
  by_cases available : Nonempty (OracleTranscript (FreeM.append p fun _ => q))
  · obtain ⟨tr⟩ := available
    have bind : (Batches.step batch phases rest).run (FreeM.append p fun _ => q)
        ⟨q, rfl, runs⟩ = batch.bind (fun x => (rest x).run q (runs x)) :=
      run_applyBatch (fun _ : Unit => batch) id phases (fun _ : Unit => rest)
        (fun _ => runs) (fun _ => ⟨q, rfl, runs⟩) () tr
    rw [bind]
    exact Router.Slots.Checked.bind (k := fun x => (rest x).run q (runs x))
      (post := fun _ _ => True) (cost := cost) first next
  · exact ⟨Router.Slots.Checked.rejected fun tr _ => available ⟨tr⟩⟩

private theorem opening_follows (access : ColumnAccess view) (out : CyclesOutput view sh) :
    (LastOpening.run sh out (.original access)).Follows
      (FreeM.append (openingProtocolSpec view (familyDeferred view sh)) fun _ =>
        OracleProtocolSpec.done) :=
  ⟨OracleProtocolSpec.done, rfl, fun _ => rfl⟩

private theorem checked_opening {access : ColumnAccess view} (agree : access.Agrees)
    (out : CyclesOutput view sh) (data : O.Data) :
    Checked ((LastOpening.run sh out (.original access)).run _ (opening_follows access out))
      data ((out, data) ∈ outputLanguage view sh) (fun _ _ => True)
      (errors (q := OracleProtocolSpec.done)
        (openingRoundError view (familyDeferred view sh)) (fun _ => 0)) := by
  have sound := configured_opening_round_by_round_sound view sh access agree
  rw [Choreo.rbrSoundness_iff_uniformDraw] at sound
  have first : Checked (configuredOpening view sh access out) data
      ((out, data) ∈ outputLanguage view sh) (fun _ _ => True)
      (openingRoundError view (familyDeferred view sh)) :=
    Router.Slots.Checked.of_sound (s := configuredOpening view sh access) (a := out) (d := data)
      (post := fun _ _ => True) sound id (fun _ _ => Set.mem_univ _)
  exact checked_append (p := openingProtocolSpec view (familyDeferred view sh))
    (q := OracleProtocolSpec.done) (cost := fun _ => 0)
    (configuredOpening view sh access out) (PhaseMap.hosted .openColumns 2)
    (fun _ => .finish) (fun _ => rfl) first
    (fun _ _ => ⟨.done fun hn _ => hn trivial⟩)

/-- The two batch windows and the deterministic discard, in bind order. -/
def originalFinishMoves (view : TableView a O) (sh : BatchShape a) : Moves :=
  (Moves.batch (reduceCyclesProtocolSpec view sh)).followedBy
    ((Moves.batch (openingProtocolSpec view (familyDeferred view sh))).followedBy .done)

/-- The coefficient and host errors precede the conditional column errors. -/
def originalFinishErrors (view : TableView a O) (sh : BatchShape a) :
    Errors (originalFinishMoves view sh).spec :=
  errors (reduceCyclesRoundError view sh)
    (errors (q := OracleProtocolSpec.done)
      (openingRoundError view (familyDeferred view sh)) (fun _ => 0))

private theorem reduce_follows (access : ColumnAccess view) (i : ConfiguredInput view sh) :
    (Batches.applyBatch (reduceCycles view sh) i (PhaseMap.hosted .reduceCycles 2)
      (fun out => LastOpening.run sh out (.original access))).Follows
        (originalFinishMoves view sh).spec :=
  ⟨FreeM.append (openingProtocolSpec view (familyDeferred view sh)) (fun _ =>
    OracleProtocolSpec.done), rfl, fun out => opening_follows access out⟩

set_option maxHeartbeats 800000 in
/-- Authenticate all input claims on the supplied table. The reduction's
output language is the opening's root at the returned datum, including the
conditional residual. No endpoint or coefficient is assumed correct.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream`,
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
theorem checked_reduce_original {access : ColumnAccess view} (agree : access.Agrees)
    (i : ConfiguredInput view sh) (d : O.Data) :
    let moves := originalFinishMoves view sh
    let batches := Batches.applyBatch (reduceCycles view sh) i (PhaseMap.hosted .reduceCycles 2)
      (fun out => LastOpening.run sh out (.original access))
    @Checked O .empty Unit moves.spec ⟨moves.uniform⟩
      (batches.run moves.spec (reduce_follows access i)) d
      (InputClaimsHold view sh i d) (fun _ _ => True) (originalFinishErrors view sh) := by
  intro moves batches
  have sound := reduceCycles_round_by_round_sound view sh
  rw [Choreo.rbrSoundness_iff_uniformDraw] at sound
  have first : Checked (reduceCycles view sh i) d (InputClaimsHold view sh i d)
      (fun out data => (out, data) ∈ outputLanguage view sh) (reduceCyclesRoundError view sh) :=
    Router.Slots.Checked.of_sound (s := reduceCycles view sh) (a := i) (d := d)
      (state := InputClaimsHold view sh i d)
      (post := fun out data => (out, data) ∈ outputLanguage view sh)
      sound (fun h => h) (fun _ h => h)
  exact checked_append (p := reduceCyclesProtocolSpec view sh)
    (q := FreeM.append (openingProtocolSpec view (familyDeferred view sh))
      (fun _ => OracleProtocolSpec.done))
    (reduceCycles view sh i) (PhaseMap.hosted .reduceCycles 2)
    (fun out => LastOpening.run sh out (.original access)) (opening_follows access)
    (cost := errors (q := OracleProtocolSpec.done)
      (openingRoundError view (familyDeferred view sh)) (fun _ => 0))
    first (fun out data => checked_opening agree out data)

open Router.Cycles (ConfiguredOracles)
open Integer.Bridge (JoinHost)
open Reduce.Ports.Epoch1 (crossingClaimCount)

/-- Identify the sampler along with the schedule, including the empty window. -/
private theorem column_moves (prog : Memory.Bytecode.NativeConfiguration a)
    (v : TableView a O) (g : Reduce.Ports.PortGeometry) (deferred : Bool) :
    Moves.batch (openingProtocolSpec v deferred) = (tableWindows prog v g).columns deferred := by
  cases deferred <;> rfl

private theorem last_moves (prog : Memory.Bytecode.NativeConfiguration a)
    (v : TableView a O) (g : Reduce.Ports.PortGeometry) (columns tensors : ℕ) :
    originalFinishMoves v (reductionShape a columns tensors) =
      lastMoves (tableWindows prog v g) columns tensors := by
  let windows := tableWindows prog v g
  exact congrArg (fun m : Moves =>
    (windows.reduction columns tensors).followedBy (m.followedBy .done))
    (column_moves prog v g (windows.deferred tensors))

private theorem move_checked (b : Batches O) {m n : Moves} (eq : m = n)
    (before : b.Follows m.spec) (after : b.Follows n.spec) (d : O.Data)
    (state : Prop) (err : Errors m.spec)
    (cert : @Checked O .empty Unit m.spec ⟨m.uniform⟩
      (b.run m.spec before) d state (fun _ _ => True) err) :
    @Checked O .empty Unit n.spec ⟨n.uniform⟩ (b.run n.spec after) d state
      (fun _ _ => True) (cast (congrArg (fun w : Moves => Errors w.spec) eq) err) := by
  subst n
  exact cert

section Placed

variable {o : ConfiguredOracles a} {v : TableView a o.bundle}
    (prog : Memory.Bytecode.NativeConfiguration a) (p : Placement v)

/-- One price assignment before any reports. The same transport carries the
reduction, conditional opening and zero-cost return to the public windows. -/
def placedFinishErrors : Errors (finishMoves (oracles := o) prog p).spec :=
  let columns := columnCount p.frame
  let tensors := crossingClaimCount (.ofPlaced p.frame)
  let eq := last_moves prog v (portGeometry p.frame) columns tensors
  cast (congrArg (fun w : Moves => Errors w.spec) eq)
    (originalFinishErrors v (reductionShape a columns tensors))

private theorem checked_placed {access : ColumnAccess v} (agree : access.Agrees)
    {shape : BatchShape a}
    (size : shape = reductionShape a (columnCount p.frame)
      (crossingClaimCount (.ofPlaced p.frame)))
    (i : ConfiguredInput v shape) (d : o.bundle.Data)
    (runs : (Batches.applyBatch (reduceCycles v shape) i (PhaseMap.hosted .reduceCycles 2)
      (fun out => LastOpening.run shape out (.original access))).Follows
        (finishMoves (oracles := o) prog p).spec) :
    let moves := finishMoves (oracles := o) prog p
    let batches := Batches.applyBatch (reduceCycles v shape) i (PhaseMap.hosted .reduceCycles 2)
      (fun out => LastOpening.run shape out (.original access))
    @Checked o.bundle .empty Unit moves.spec ⟨moves.uniform⟩
      (batches.run moves.spec runs) d (InputClaimsHold v shape i d)
      (fun _ _ => True) (placedFinishErrors (o := o) prog p) := by
  subst shape
  intro moves batches
  let actual := reductionShape a (columnCount p.frame) (crossingClaimCount (.ofPlaced p.frame))
  exact move_checked batches
    (last_moves prog v (portGeometry p.frame) (columnCount p.frame)
      (crossingClaimCount (.ofPlaced p.frame)))
    (reduce_follows access i) runs d (InputClaimsHold v actual i d)
    (originalFinishErrors v actual) (checked_reduce_original agree i d)

end Placed

private theorem family_index (a : Admitted) (columns tensors : ℕ) :
    familySize (reductionShape a columns tensors) = tensors := by
  simp only [reductionShape, familySize]
  split <;> simp_all

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1000000 in
/-- The actual final call in `withoutInteger`, for any returned bytecode and
port reports. The original query reads the placed sheets. Only the lengths
are transported to public counts, leaving all claims at their reported points.
`crates/binary-jolt-verifier/src/verifier/reduce.rs::verify_stream`,
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
theorem checked_finish_original {f : Spec.Epoch1.PlacedHeader}
    {ht : f.logT = a.logT} {hr : f.logKRam = a.logKRam} {hw : f.widths = a.widths}
    {host : JoinHost a (Original.oracles f a ht)}
    (s : CycleSource host (Original.placement f a ht hr hw))
    (off : f.placement.integer.isSome = false)
    (y : CycleResult host s.links (Original.placement f a ht hr hw))
    (claims : MemoryClaims (geometry := portGeometry f) s.native (Original.table f a)
      ((Crossings.fromRouter y.after).sources s.records))
    (output : s.BytecodeResult []) (d : f.Sheets) :
    let o := Original.oracles f a ht
    let p := Original.placement f a ht hr hw
    let access := Original.access f a
    let integer : f.placement.integer.isSome = true → IntegerClaims (Original.table f a) :=
      fun present => False.elim (Bool.false_ne_true (off.symm.trans present))
    let packet := s.packet y claims output.ports.draws output.ports.point output.ports.fields
    let added := s.addedColumns y (fun h => (integer h).bridge)
    let first := if h : f.placement.integer.isSome then (integer h).tensors else []
    let families := first ++ packet.tensors p
    let sh := reductionShape a added.length families.length
    let i : ConfiguredInput (Original.table f a) sh :=
      { base := s.nativeInput y claims output.address
        added := fun index =>
          let claim := added.get index
          ⟨fun column => if within : column.val < 256 then claim.columnWeight ⟨column, within⟩
            else 0, claim.value⟩
        family := fun index => families.get (Fin.cast
          (family_index a added.length families.length) index) }
    let tail := s.finish y claims output.address integer output.ports.draws output.ports.point
      output.ports.fields (.original access)
    let moves := finishMoves (oracles := o) s.native p
    let runs : tail.Follows moves.spec :=
      finish_follows (source := s) (absent := off) (access := access) (cycle := y)
        claims output integer
    @Checked o.bundle .empty Unit moves.spec ⟨moves.uniform⟩ (tail.run moves.spec runs) d
      (InputClaimsHold (Original.table f a) sh i d) (fun _ _ => True)
      (placedFinishErrors (o := o) s.native p) := by
  intro o p access integer packet added first families sh i tail moves runs
  have cols : added.length = columnCount f :=
    column_count (source := s) (absent := off) (cycle := y) integer
  have count : families.length = crossingClaimCount (.ofPlaced f) := by
    have absent : ¬ f.placement.integer.isSome = true := Bool.eq_false_iff.mp off
    simp only [families, first, dite_eq_right absent, List.nil_append, Packet.tensors_length]
    rfl
  have size : sh = reductionShape a (columnCount p.frame)
      (crossingClaimCount (.ofPlaced p.frame)) :=
    congrArg₂ (reductionShape a) cols count
  exact checked_placed (o := o) s.native p (Original.agrees f a ht) size i d runs

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
