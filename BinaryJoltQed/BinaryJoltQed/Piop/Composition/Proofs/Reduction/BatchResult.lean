import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CheckedOuter
import BinaryJoltQed.Piop.Router.Cycles.Proofs.ConfiguredCore

/-!
# The evaluated result of the checked cycle batch

The typed evaluator returns a result even on a failed check. Its two copies of
the linked statement and cycle point come from one application of the batch
output function. This lets us characterize the claims on that result before
the crossing draw. Truth of the claims is a separate obligation.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript
open Integer.Bridge Router.Cycles
open Reduce.Cycles (TableView)
open private Integer.Bridge.JoinHost.checkedProtocol_keeps from
  BinaryJoltQed.Piop.Integer.Bridge.Proofs.Statements.Join
open private CrossingRegistration.batch_data from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.CheckedOuter

variable {a : Admitted} {oracles : ConfiguredOracles a}
    {host : JoinHost a oracles} {view : TableView a oracles.bundle} {p : Placement view}

/-- The optional phase uses the transcript's draws and sent targets. The core
returns the opening it read, without testing its truth here. -/
theorem configured_shape {S : Type} {phase : Option LinkPhase}
    (native : NativeConfiguration a oracles S phase) (stmt : S) (data : oracles.bundle.Data)
    (tr : OracleTranscript (configuredProtocolSpec a.logT phase
      (native.batch.withHosted a none).count (native.batch.withHosted a none).Opening)) :
    ∃ (linked : LinkedStatement S phase) (point : Fin a.logT → F128)
      (opening : native.batch.Opening), linked.statement = stmt ∧
      ((configuredProtocol a phase native none stmt).eval data tr).2.1 =
        native.batch.output linked point opening := by
  cases phase with
  | none =>
    obtain ⟨point, opening, eq⟩ := Router.Cycles.Core.eval_output
      (native.batch.withHosted a none) (native.batch.firstRouter a none) stmt data tr
    exact ⟨stmt, point, opening, rfl, eq⟩
  | some phase =>
    let tail := fun _ : Path (linkPhaseSpec phase) =>
      configuredCoreSpec a.logT (native.batch.withHosted a none).count
        (native.batch.withHosted a none).Opening
    rw [configuredProtocol, ← Generic.Transcript.append_split _ tail tr]
    dsimp only [Choreo.withInputOracles]
    generalize Generic.Transcript.split _ tail tr = parts
    rcases parts with ⟨⟨draws, targets, ⟨⟩⟩, body⟩
    erw [Choreo.eval_bind]
    let linked : LinkedStatement S (some phase) := LinkedInput.mk stmt draws targets
    obtain ⟨point, opening, eq⟩ := Router.Cycles.Core.eval_output
      (native.batch.withHosted a none) (native.batch.firstRouter a none) linked data body
    exact ⟨linked, point, opening, rfl, eq⟩

private theorem batch_shape (batch : host.Batch) (stmt : host.Statement)
    (data : oracles.bundle.Data) (tr : OracleTranscript (host.runSpec batch)) :
    ∃ (linked : LinkedStatement host.Statement host.phase) (point : Fin a.logT → F128)
      (opening : batch.batch.Opening), linked.statement = stmt ∧
      ((host.runWith batch stmt).eval data tr).2.1 = batch.batch.output linked point opening := by
  let spec := configuredProtocolSpec a.logT host.phase
    (batch.batch.withHosted a none).count (batch.batch.withHosted a none).Opening
  rw [← Generic.Transcript.append_split spec (fun _ => OracleProtocolSpec.done) tr]
  generalize Generic.Transcript.split spec (fun _ => OracleProtocolSpec.done) tr = parts
  rcases parts with ⟨body, ⟨⟩⟩
  obtain ⟨linked, point, opening, same, eq⟩ :=
    configured_shape batch.toNativeConfiguration stmt data body
  have kept := (Integer.Bridge.JoinHost.checkedProtocol_keeps batch.toNativeConfiguration
    host.registered.bigintFits host.membersOpen stmt data body).1
  refine ⟨linked, point, opening, same, ?_⟩
  unfold JoinHost.runWith
  erw [Choreo.eval_check, Choreo.eval_bind]
  exact (congrArg Prod.fst kept).trans eq

private theorem opening_iff {load store : Bool} (x y : StraddleOpening load store) :
    x = y ↔ x.cells = y.cells ∧ x.weights = y.weights := by
  cases x
  cases y
  simp only [StraddleOpening.mk.injEq]

-- Quantify the opening inside the choice of batch. Its type includes joined
-- values precisely in the branch with a joined member.
private theorem key_fields (keys : CycleKeys host)
    (linked : LinkedStatement host.Statement host.phase) (point : Fin a.logT → F128)
    (data : oracles.bundle.Data) :
    let k := keyBatch host keys
    ∀ opening : k.batch.Opening,
    let r := k.batch.output linked point opening
    let out := k.joinOutput r
    out.linked = linked ∧ out.point = point ∧
      k.batch.outputSlotPoint r = host.native.batch.outputSlotPoint (host.nativeOut out) ∧
      k.batch.outputCyclePoint r = host.cyclePoint out ∧
      k.batch.outputLinks r = host.native.batch.outputLinks (host.nativeOut out) ∧
      ((r, data) ∈ k.batch.outputClaims ↔
        (out, data) ∈ host.openingClaims ∧
        (host.registered.joins = true → ∀ j : Fin host.registered.outputCount,
          out.values j =
            (host.registered.honestOutputs data (host.bitPoint out) (host.cyclePoint out)).getD j 0) ∧
        k.crossing r = keys.openingAt out.linked out.point data) := by
  by_cases joins : host.registered.joins = true
  · rw [keyBatch, ite_eq_left joins]
    intro k opening r out
    refine ⟨rfl, rfl, rfl, rfl, rfl, ?_⟩
    constructor
    · intro h
      exact ⟨h.1.1, fun _ => h.1.2, h.2⟩
    · rintro ⟨base, values, keysEq⟩
      exact ⟨⟨base, values joins⟩, keysEq⟩
  · rw [keyBatch, ite_eq_right joins]
    intro k opening r out
    refine ⟨rfl, rfl, rfl, rfl, rfl, ?_⟩
    constructor
    · intro h
      exact ⟨h.1, fun hjoin => (joins hjoin).elim, h.2⟩
    · rintro ⟨base, _, keysEq⟩
      exact ⟨base, keysEq⟩

namespace CycleSource

variable (source : CycleSource host p)

/-- On any complete transcript, the retained native output and key links use
the same statement, slot, cycle point and data. The pending split and terminal
may still reject.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` -/
theorem runWith_shape (stmt : host.Statement) (data : oracles.bundle.Data)
    (tr : OracleTranscript (host.runSpec source.checkedBatch)) :
    let result := ((host.runWith source.checkedBatch stmt).eval data tr).2
    let k := keyBatch host source.links
    let r := k.batch.nativeOut a none result.1
    let out := k.joinOutput r
    result.2 = data ∧
      ∃ (linked : LinkedStatement host.Statement host.phase) (point : Fin a.logT → F128)
        (opening : k.batch.Opening), linked.statement = stmt ∧
        r = k.batch.output linked point opening ∧ out.linked = linked ∧ out.point = point ∧
        k.batch.outputSlotPoint r = (host.native.view stmt).slotPoint ∧
        k.batch.outputCyclePoint r = point ∧ k.batch.outputLinks r = linked.links := by
  intro result k r out
  have datum := CrossingRegistration.batch_data (host := host) source.checkedBatch stmt data tr
  obtain ⟨linked, point, opening, same, eq⟩ :=
    batch_shape (host := host) source.checkedBatch stmt data tr
  have built : r = k.batch.output linked point opening := eq
  refine ⟨datum, linked, point, opening, same, built, ?_⟩
  clear_value r
  dsimp only [out]
  rw [built]
  obtain ⟨link, cycle, slot, nativePoint, draws, _⟩ :=
    key_fields (host := host) source.links linked point data opening
  obtain ⟨keepSlot, keepPoint, keepLinks⟩ :=
    source.output_points (k.joinOutput (k.batch.output linked point opening))
  refine ⟨link, cycle, slot.trans ?_, nativePoint.trans (keepPoint.trans cycle),
    draws.trans (keepLinks.trans (congrArg LinkedStatement.links link))⟩
  exact keepSlot.trans (congrArg (fun s => (host.native.view s).slotPoint)
    ((congrArg LinkedStatement.statement link).trans same))

/-- A constructed key output satisfies the configured relation exactly when
the native and port claims, optional joined values, shared key cells, individual
weights and pending targets hold together. No condition on a sampled scale is used. -/
theorem key_output_iff (r : (keyBatch host source.links).batch.Out)
    (data : oracles.bundle.Data) (linked : LinkedStatement host.Statement host.phase)
    (point : Fin a.logT → F128) (opening : (keyBatch host source.links).batch.Opening)
    (built : r = (keyBatch host source.links).batch.output linked point opening) :
    let k := keyBatch host source.links
    let out := k.joinOutput r
    let z := k.crossing r
    let want := source.links.openingAt out.linked out.point data
    (r, data) ∈ configuredOutputLanguage source.checkedBatch.toNativeConfiguration none ↔
      (out, data) ∈ host.openingClaims ∧
      (host.registered.joins = true → ∀ j : Fin host.registered.outputCount,
        out.values j =
          (host.registered.honestOutputs data (host.bitPoint out) (host.cyclePoint out)).getD j 0) ∧
      z.cells = want.cells ∧ z.weights = want.weights ∧
      source.pending (host.native.batch.outputSlotPoint (host.nativeOut out)) out.linked.links data := by
  subst r
  intro k out z want
  let result := k.batch.output linked point opening
  obtain ⟨_, _, slot, _, draws, claims⟩ :=
    key_fields (host := host) source.links linked point data opening
  change (result, data) ∈ k.batch.outputClaims ∧
    source.pending (k.batch.outputSlotPoint result) (k.batch.outputLinks result) data ↔ _
  have pending : source.pending (k.batch.outputSlotPoint result) (k.batch.outputLinks result) data ↔
      source.pending (host.native.batch.outputSlotPoint (host.nativeOut out)) out.linked.links data := by
    exact iff_of_eq (congrArg₂ (fun s l => source.pending s l data)
      slot (draws.trans (source.output_points out).2.2))
  constructor
  · rintro ⟨valid, targets⟩
    obtain ⟨base, values, keysEq⟩ := claims.mp valid
    obtain ⟨cells, weights⟩ := (opening_iff z want).mp keysEq
    exact ⟨base, values, cells, weights, pending.mp targets⟩
  · rintro ⟨base, values, cells, weights, targets⟩
    exact ⟨claims.mpr ⟨base, values, (opening_iff z want).mpr ⟨cells, weights⟩⟩,
      pending.mpr targets⟩

/-- At the input to the crossing draw, use the reverse implication to recover
configured membership from the retained openings and the separate weight claims.
The equivalence also holds on a rejected transcript. -/
theorem runWith_output_iff (stmt : host.Statement) (data : oracles.bundle.Data)
    (tr : OracleTranscript (host.runSpec source.checkedBatch)) :
    let result := ((host.runWith source.checkedBatch stmt).eval data tr).2
    let k := keyBatch host source.links
    let r := k.batch.nativeOut a none result.1
    let out := k.joinOutput r
    let z := k.crossing r
    let want := source.links.openingAt out.linked out.point result.2
    result ∈ configuredOutputLanguage source.checkedBatch.toNativeConfiguration none ↔
      (out, result.2) ∈ host.openingClaims ∧
      (host.registered.joins = true → ∀ j : Fin host.registered.outputCount,
        out.values j =
          (host.registered.honestOutputs result.2 (host.bitPoint out)
            (host.cyclePoint out)).getD j 0) ∧
      z.cells = want.cells ∧ z.weights = want.weights ∧
      source.pending (host.native.batch.outputSlotPoint (host.nativeOut out))
        out.linked.links result.2 := by
  intro result k r out z want
  obtain ⟨_, linked, point, opening, _, built, _⟩ := source.runWith_shape stmt data tr
  have actual : r = k.batch.output linked point opening := built
  clear_value result
  exact source.key_output_iff r result.2 linked point opening actual

/-- Only a passing run lets the continuation rely on the pending split and
the configured checks. Even these checks do not supply the opening claims.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
theorem runWith_pass (stmt : host.Statement) (data : oracles.bundle.Data)
    (tr : OracleTranscript (host.runSpec source.checkedBatch))
    (passed : ∀ check ∈ ((host.runWith source.checkedBatch stmt).eval data tr).1,
      check.holds = true) :
    let batch := source.checkedBatch
    let spec := configuredProtocolSpec a.logT host.phase
      (batch.batch.withHosted a none).count (batch.batch.withHosted a none).Opening
    let body := (Generic.Transcript.split spec (fun _ => OracleProtocolSpec.done) tr).1
    host.registered.splits (host.slots stmt) = true ∧
      ∀ check ∈ ((configuredProtocol a host.phase batch.toNativeConfiguration none stmt).eval
        data body).1, check.holds = true := by
  intro batch spec body
  have kept := (Integer.Bridge.JoinHost.checkedProtocol_keeps batch.toNativeConfiguration
    host.registered.bigintFits host.membersOpen stmt data body).2
  rw [← Generic.Transcript.append_split spec (fun _ => OracleProtocolSpec.done) tr] at passed
  unfold JoinHost.runWith at passed
  erw [Choreo.eval_check, Choreo.eval_bind] at passed
  refine ⟨of_decide_eq_true (passed _ List.mem_cons_self), ?_⟩
  intro check h
  exact passed check (List.mem_cons_of_mem _ (List.mem_append_left _ (kept check h)))

end CycleSource

end BinaryJoltQed.Piop.Composition.Epoch1
