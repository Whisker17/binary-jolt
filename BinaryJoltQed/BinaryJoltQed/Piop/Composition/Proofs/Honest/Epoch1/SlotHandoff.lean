import BinaryJoltQed.Piop.Composition.Proofs.Reduction.NativeSlots
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ReportedShares
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.RunSlots

/-!
# From supported slots to the checked crossing cycle batch

The selected samples determine the ordered residuals. The change of indices
to the native host transports the observed transcript and return together.
Only the live cycle keys need machine facts beyond the slot interaction.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration.SlotHandoff

open Interactive Interaction OracleComp PFunctor Verifier Verifier.Transcript
open Spec.Epoch1 (Shape Instance)
open Commitment (LiveReads liveMessage reader replyFields)
open Straddle (Family)
open Router.Cycles (ConfiguredOracles)
open Router.Slots.Virtual (RoutedGather ConfiguredOutput configuredProtocolSpec configuredProtocol
  configuredInputLanguage configuredHonestOutputLanguage honestOutputLanguage)
open VirtualOperands (ExitShape)
open Protocol (BytecodeRowSelected)
open Constraints.Run.Epoch1 (StraddleRecordsHold)
open private Native.honest_parts from BinaryJoltQed.Piop.Composition.Proofs.Reduction.NativeJoin

section Transport

variable {B : OracleBundle} {domain : Router.Slots.TraceDomain}
    {r r' : Router.Slots.NativeRouting domain B} {e e' : ExitShape}
    {gs gs' : List (RoutedGather B)}

/- The verdict comparison includes rejection. The transported transcript
and return refer to the same draw even when the gather list is empty. -/
private theorem reindex (routing : r' = r) (exit : e' = e) (entries : gs' = gs)
    (wire : configuredProtocolSpec e gs = configuredProtocolSpec e' gs')
    (result : ConfiguredOutput domain e gs = ConfiguredOutput domain e' gs')
    (input : Router.Slots.Input domain) (data : B.Data) :
    ∀ m ∈ support ((configuredProtocol domain r e gs input).jointRunAux () data true),
      ∃ o ∈ support ((configuredProtocol domain r' e' gs' input).jointRunAux () data true),
        o.1 = GroupedSlots.pull wire m.1 ∧ o.2.1.1.1 = cast result m.2.1.1.1 ∧
        o.2.1.1.2 = m.2.1.1.2 ∧ (o.2.2 = some o.2.1.1 ↔ m.2.2 = some m.2.1.1) := by
  subst r' e' gs'
  exact fun m hm => ⟨m, hm, rfl, rfl, rfl, Iff.rfl⟩

end Transport

section NativeReturn

variable {a : Admitted} {oracles : ConfiguredOracles a}
    {v : Reduce.Cycles.TableView a oracles.bundle} {p : Placement v}
    (plan : Native oracles p) (w : oracles.bundle.Data)

/-- The honest language keeps the native exit and honest port fields whenever
there is a prefix. The cycle input uses the checked batch of this host. -/
structure Returned (out : plan.Statement) : Prop where
  honest : (out, w) ∈ configuredHonestOutputLanguage plan.source.routing plan.host.exit
    plan.registered.gathers
  counted : Native.Counted (domain := ⟨a.logT⟩) (exit := plan.host.exit)
    plan.registered.gathers out
  split : plan.registered.splits (domain := ⟨a.logT⟩) (exit := plan.host.exit) out = true
  cycle : BytecodeRowSelected a.widths (fieldTable (plan.trace w)) →
    StraddleRecordsHold plan.program.configuration a.widths (fieldTable (plan.trace w))
      (plan.rows w) plan.program.pub →
    (plan.binding.statement out, w) ∈ Router.Cycles.configuredInputLanguage
      plan.host.phase plan.source.checkedBatch.toNativeConfiguration none

/-- The pending vector repeats the one slot multiplier, including on idle
reservations. With no gathers the prefix projection is absent. -/
theorem prefix_truth (out : plan.Statement) (h : Returned plan w out) :
    ∀ slot, Router.Cycles.Join.prefixOf (domain := ⟨a.logT⟩) (exit := plan.host.exit)
      plan.registered.gathers out = some slot →
      (slot, w) ∈ honestOutputLanguage plan.source.routing plan.registered.gathers
        plan.host.exit ∧
      slot.pending.alphas = List.replicate plan.registered.gathers.length slot.alpha := by
  intro slot present
  exact ⟨(Native.honest_parts (exit := plan.host.exit) plan.source.routing
    plan.registered.gathers out w h.honest).2 slot present,
    congrArg (fun n => List.replicate n slot.alpha) (h.counted slot present)⟩

private theorem native_return (input : Router.Slots.Input ⟨a.logT⟩)
    (truth : (input, w) ∈ configuredInputLanguage plan.source.routing plan.registered.gathers) :
    ∀ o ∈ support ((configuredProtocol ⟨a.logT⟩ plan.source.routing plan.host.exit
      plan.registered.gathers input).jointRunAux () w true),
      o.2.2 = some o.2.1.1 ∧ o.2.1.1.2 = w ∧ Returned plan w o.2.1.1.1 := by
  intro o ho
  obtain ⟨accepted, honest, count⟩ := Native.placed_run plan.source input w truth o ho
  have kept : o.2.1.1.2 = w := by
    rw [Choreo.jointRunAux_claim_eq_evalClaim (configuredProtocol ⟨a.logT⟩
      plan.source.routing plan.host.exit plan.registered.gathers input) () w true o ho]
    exact (Native.eval_slots plan.source.routing plan.host.exit plan.registered.gathers
      input w o.1).1
  have actual : (o.2.1.1.1, w) ∈ configuredHonestOutputLanguage plan.source.routing
      plan.host.exit plan.registered.gathers := by
    rw [← kept]
    exact honest
  have split := (plan.slot_claims plan.source.routing o.2.1.1.1 w actual count).2.1
  refine ⟨accepted, kept, ⟨actual, count, split, ?_⟩⟩
  intro selected valid
  exact (plan.input_of_machine_run input w truth selected valid o ho).2.2.2

end NativeReturn

variable {s : Shape} (off : s.placement.integer = none) (i : Instance s)
    (route : Family → ℕ → ℕ) (xs : Selections i.frame) (w : i.frame.Sheets)

/-- The two reply equalities also identify the fields decoded at the
selected point and the message computed with the fixed live pointers. -/
theorem fixed_reply {rs : List Rv64i.StraddleRecord}
    (reads : LiveReads (ResumeCycles.placement i) (reader i).program w rs)
    (live : ∀ f, ∀ g < (i.frame.census f).live, route f g = RunSlots.routeAt i w f g)
    {f : Family} (x : Sample i.frame f)
    (msg : x.message = liveMessage (ResumeCycles.placement i) (reader i).program f x.point w) :
    x.message = honest (ResumeCycles.placement i) (ResumeCycles.sources i route) f x.point w ∧
      x.sent = replyFields (ResumeCycles.placement i) (reader i).program f x.point w := by
  obtain ⟨decoded, fixed⟩ := reads.response f x.point
  have agree := fixed route fun g hg =>
    (live f g hg).trans (congrArg Straddle.Projected.cycle (reads.rows f g))
  refine ⟨msg.trans agree.symm, Option.some.inj ?_⟩
  exact x.checked.symm.trans ((congrArg (decode f) msg).trans decoded)

variable (live : ∀ f, ∀ g < (i.frame.census f).live, route f g = RunSlots.routeAt i w f g)
    (load : ∀ x ∈ xs.load.sample.toList,
      x.message = liveMessage (ResumeCycles.placement i) (reader i).program .load x.point w)
    (store : ∀ x ∈ xs.store.sample.toList,
      x.message = liveMessage (ResumeCycles.placement i) (reader i).program .store x.point w)

include live load store in
/-- Trace then RAM for each actual sample, with no M prefix. Absence contributes
no entries and a reserved idle family still contributes both entries.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
theorem gathered_shares :
    ((ResumeCycles.gathers off i route xs).map fun g => g.residual (reader i).admitted.logT w) =
      xs.load.sample.toList.flatMap (fun _ => [0, 0]) ++
      xs.store.sample.toList.flatMap (fun _ => [0, 0]) := by
  have shares := reported_gathers (ResumeCycles.placement i) (reader i).program w
    (ResumeCycles.first off i) xs
  exact (shares.2.1 route live).trans (shares.2.2 load store)

private theorem zero_block {X : Type} (sample : Option X) :
    (sample.toList.flatMap fun _ => [(0 : F128), 0]).sum = 0 := by
  cases sample <;> simp

include live load store in
/-- Outer membership and the two selected replies suffice for slot truth. -/
theorem configured_input (input : RunSlots.Input i)
    (outer : (input, w) ∈ Router.Slots.inputLanguage (ResumeCycles.routing i)) :
    let plan := ResumeCycles.plan off i route xs
    (input, w) ∈ configuredInputLanguage plan.source.routing plan.registered.gathers := by
  intro plan
  refine (Native.configured_input plan.source.routing plan.registered.gathers input w).mpr
    ⟨outer, ?_⟩
  have shares := gathered_shares off i route xs w live load store
  have entries : plan.registered.gathers = ResumeCycles.gathers off i route xs :=
    ResumeCycles.gathers_eq off i route xs
  let residual := fun g : RoutedGather (Original.bundle i.frame) =>
    g.residual (reader i).admitted.logT w
  have ordered := (congrArg (fun gs => List.map residual gs) entries).trans shares
  refine (congrArg (fun values : List F128 => values.sum) ordered).trans ?_
  rw [List.sum_append, zero_block, zero_block, add_zero]

/-- The native observation retains the transported transcript, slot return,
datum and cumulative verdict. -/
theorem aligned_support (input : RunSlots.Input i) :
    let plan := ResumeCycles.plan off i route xs
    let wire := congrArg₂ (configuredProtocolSpec (bundle := Original.bundle i.frame))
      (ResumeCycles.exit_eq off i route xs).symm (ResumeCycles.gathers_eq off i route xs).symm
    ∀ m ∈ support ((GroupedSlots.slots (ResumeCycles.placement i) (reader i).program
      (RunSlots.closing off i route input) xs).jointRunAux () w true),
      ∃ o ∈ support ((configuredProtocol ⟨(reader i).admitted.logT⟩ plan.source.routing
        plan.host.exit plan.registered.gathers input).jointRunAux () w true),
        o.1 = GroupedSlots.pull wire m.1 ∧
        o.2.1.1.1 = cast (ResumeCycles.result_eq off i route xs) m.2.1.1.1 ∧
        o.2.1.1.2 = m.2.1.1.2 ∧ (o.2.2 = some o.2.1.1 ↔ m.2.2 = some m.2.1.1) := by
  intro plan wire
  obtain ⟨routing, exit, entries⟩ := RunSlots.alignment off i route input xs
  exact reindex routing exit entries wire (ResumeCycles.result_eq off i route xs) input w

/-- The actual continuation receives the whole native return. The split is
already true at its first check, before any cycle challenge. -/
theorem resumed (out : ResumeCycles.Result off i route xs)
    (facts : Returned (ResumeCycles.plan off i route xs) w
      (cast (ResumeCycles.result_eq off i route xs) out))
    (tr : OracleTranscript (ResumeCycles.localTail i).spec) :
    RunSlots.Resumed off i route xs out w tr := by
  refine ⟨ResumeCycles.keeps off i route xs out, ResumeCycles.input_eq off i route xs out, ?_⟩
  exact (ResumeCycles.pending_split off i route xs out w tr).trans
    (congrArg (fun b => some (⟨"ProofShape: pending split", b⟩ : Choreo.VerifierCheck))
      facts.split)

/-- Each selected sample retains its own fields and agrees with the fixed route
on these sheets. The honest output language is indexed by the selected host. -/
structure Handoff (out : ResumeCycles.Result off i route xs) : Prop where
  returned : Returned (ResumeCycles.plan off i route xs) w
    (cast (ResumeCycles.result_eq off i route xs) out)
  resumed : ∀ tr, RunSlots.Resumed off i route xs out w tr
  loadReply : ∀ x ∈ xs.load.sample.toList,
    x.message = honest (ResumeCycles.placement i) (ResumeCycles.sources i route) .load x.point w ∧
    x.sent = replyFields (ResumeCycles.placement i) (reader i).program .load x.point w
  storeReply : ∀ x ∈ xs.store.sample.toList,
    x.message = honest (ResumeCycles.placement i) (ResumeCycles.sources i route)
      .store x.point w ∧
    x.sent = replyFields (ResumeCycles.placement i) (reader i).program .store x.point w

include live load store in
/-- Use the observed slot branch with its true incoming flag. Only message
equalities are needed from the replies, since the samples keep their decoder
checks. The slot verdict and returned datum are conclusions.
`crates/binary-jolt-prover/src/bitz/bridge/straddle.rs::Run::cycles`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::Pending::split` -/
theorem handoff {rs : List Rv64i.StraddleRecord}
    (reads : LiveReads (ResumeCycles.placement i) (reader i).program w rs)
    (input : RunSlots.Input i)
    (outer : (input, w) ∈ Router.Slots.inputLanguage (ResumeCycles.routing i)) :
    ∀ m ∈ support ((GroupedSlots.slots (ResumeCycles.placement i) (reader i).program
      (RunSlots.closing off i route input) xs).jointRunAux () w true),
      m.2.2 = some m.2.1.1 ∧ m.2.1.1.2 = w ∧ Handoff off i route xs w m.2.1.1.1 := by
  intro m hm
  have truth := configured_input off i route xs w live load store input outer
  obtain ⟨o, ho, _, value, data, verdict⟩ := aligned_support off i route xs w input m hm
  obtain ⟨accepted, kept, facts⟩ :=
    native_return (ResumeCycles.plan off i route xs) w input truth o ho
  rw [value] at facts
  exact ⟨verdict.mp accepted, data.symm.trans kept, ⟨facts,
    resumed off i route xs w m.2.1.1.1 facts,
    fun x hx => fixed_reply i route w reads live x (load x hx),
    fun x hx => fixed_reply i route w reads live x (store x hx)⟩⟩

/-- The two machine entries are needed only for the key comparisons.
The batch is the checked batch of the resumed statement, with no hosted tail.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::from_upstream` -/
theorem cycle_input (out : ResumeCycles.Result off i route xs)
    (h : Handoff off i route xs w out)
    (selected : BytecodeRowSelected (reader i).admitted.widths
      (fieldTable (Placed.trace (ResumeCycles.placement i) w)))
    (valid : StraddleRecordsHold (reader i).program.configuration (reader i).admitted.widths
      (fieldTable (Placed.trace (ResumeCycles.placement i) w))
      (Placed.rows (ResumeCycles.placement i) w) (reader i).program.pub) :
    let plan := ResumeCycles.plan off i route xs
    (ResumeCycles.statement off i route xs out, w) ∈ Router.Cycles.configuredInputLanguage
      plan.host.phase plan.source.checkedBatch.toNativeConfiguration none :=
  h.returned.cycle selected valid

/-- If both live prefixes are empty, key agreement is vacuous even when
the placement called for a nonempty slot prefix. -/
theorem idle_cycle_input (out : ResumeCycles.Result off i route xs)
    (h : Handoff off i route xs w out) (idle : ∀ f, (i.frame.census f).live = 0) :
    let plan := ResumeCycles.plan off i route xs
    (ResumeCycles.statement off i route xs out, w) ∈ Router.Cycles.configuredInputLanguage
      plan.host.phase plan.source.checkedBatch.toNativeConfiguration none := by
  intro plan
  let value := cast (ResumeCycles.result_eq off i route xs) out
  have keys : plan.KeysAgree value w := by
    intro f _ table b g hg
    have bound : g < (i.frame.census f).live := hg
    exact (Nat.not_lt_zero g (lt_of_lt_of_eq bound (idle f))).elim
  exact (plan.input_of_slots value w h.returned.honest h.returned.counted keys).2

include live load store in
/-- Normalize the given continuation support only after proving the slot
verdict. Both the dependent statement and the rest of the observation stay fixed. -/
theorem supported_tail {rs : List Rv64i.StraddleRecord}
    (reads : LiveReads (ResumeCycles.placement i) (reader i).program w rs)
    (input : RunSlots.Input i)
    (outer : (input, w) ∈ Router.Slots.inputLanguage (ResumeCycles.routing i)) :
    ∀ m ∈ support ((GroupedSlots.slots (ResumeCycles.placement i) (reader i).program
      (RunSlots.closing off i route input) xs).jointRunAux () w true),
      ∀ tail ∈ support ((ResumeCycles.run off i route xs m.2.1.1.1).jointRunAux
        () m.2.1.1.2 m.2.2.isSome),
        Handoff off i route xs w m.2.1.1.1 ∧
        tail ∈ support ((ResumeCycles.run off i route xs m.2.1.1.1).jointRunAux () w true) := by
  intro m hm tail ht
  obtain ⟨accepted, kept, facts⟩ :=
    handoff off i route xs w live load store reads input outer m hm
  rw [accepted, Option.isSome_some, kept] at ht
  exact ⟨facts, ht⟩

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration.SlotHandoff
