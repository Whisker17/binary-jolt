import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ConcreteInteger

/-!
# Changing the M record pointer at a fixed crossing registration

The record table occurs in the pushed polynomial. The verifier instead consumes
the reported weights, followed by the reads of the registered sources. Compare
those projections on the two actual scripts without identifying the tables.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction Verifier Verifier.Transcript Router.Cycles Integer.Bridge Hosted
open Router.Slots.Virtual (RoutedGather jointValue configured_eval_of_length_jointValue)
open VirtualOperands (PendingClaim PortExit)
open Straddle (Family)
open Reduce.Ports (claimShapes)
open private mProducts from BinaryJoltQed.Piop.Integer.Bridge.Proofs.Statements.Join
open private slot_cases optional_checks bind_projection from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.GatherObservables
open private project_result from BinaryJoltQed.Piop.Composition.Proofs.Reduction.RouteTransport
open private projectEval checkedRead common_checked cast_input run_read compare_reads memoryReads from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.TransportedCycle
open private input_of_report CrossingRegistration.prepared_claims from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.PreparedReads

namespace IntegerHost

open private registration_sizes from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.EnclosingInteger
open private m_first transport_gathers from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.ConcreteInteger

namespace ProviderTransport

variable {B : OracleBundle} {b : BridgeView B} {p : Placement (committedTable b)}

/-- The first provider of the registration, with its own record table. -/
def provider (b : BridgeView B) (cov : Coverage b) (π : ℕ → ℕ) : Join.Provider B b.logT :=
  mProvider b (gatherWeight b.registration b.live cov.membershipPoint cov.coefficients)
    cov.gatherValues π

private theorem products (b : BridgeView B) (cov : Coverage b) (π : ℕ → ℕ) :
    (provider b cov π).products.length = b.sourceCount := by
  unfold Join.Provider.products
  dsimp only [provider, mProvider]
  rw [mProducts, List.length_ofFn]

-- The zip can truncate on either side, including for malformed pending claims.
private theorem zip_singletons {I : Type} (f : I → RoutedGather B)
    (one : ∀ i (a : F128), (Join.traceProducts (f i)).map (fun _ => a) = [a])
    (indices : List I) (alphas : List F128) :
    ((indices.map f).zip alphas).flatMap (fun ga =>
      (Join.traceProducts ga.1).map fun _ => ga.2) = (indices.zip alphas).map Prod.snd := by
  induction indices generalizing alphas with
  | nil => simp
  | cons i indices ih =>
    cases alphas with
    | nil => simp
    | cons a rest =>
      simp only [List.map_cons, List.zip_cons_cons, List.flatMap_cons, one, ih,
        List.singleton_append]

private theorem alphas (b : BridgeView B) (cov : Coverage b) (π : ℕ → ℕ) (coeffs : List F128) :
    (provider b cov π).termAlphas coeffs = ((List.finRange b.sourceCount).zip coeffs).map Prod.snd := by
  unfold Join.Provider.termAlphas
  dsimp only [provider, mProvider, mGathers]
  rw [List.ofFn_eq_map]
  apply zip_singletons
  intro i a
  rfl

set_option maxHeartbeats 600000 in
/-- The same terminal on every reported vector, including short vectors.
The read offset is the number of sources, regardless of the number of live rows.
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::CycleGather::expected_final_claim` -/
theorem provider_fields (b : BridgeView B) (cov : Coverage b) (π π' : ℕ → ℕ) :
    let l := provider b cov π
    let r := provider b cov π'
    l.gathers.map (·.value) = List.ofFn cov.gatherValues ∧
    r.gathers.map (·.value) = List.ofFn cov.gatherValues ∧
    l.kind.plan = Integer.Bridge.readPlan b ∧ r.kind.plan = Integer.Bridge.readPlan b ∧
    l.products.length = b.sourceCount ∧ r.products.length = b.sourceCount ∧
    l.outputCount = b.sourceCount + (Integer.Bridge.readPlan b).length ∧
    r.outputCount = b.sourceCount + (Integer.Bridge.readPlan b).length ∧
    (∀ coeffs, l.termAlphas coeffs = r.termAlphas coeffs) ∧ l.terminal = r.terminal := by
  intro l r
  have len : l.products.length = r.products.length :=
    (products b cov π).trans (products b cov π').symm
  have same : ∀ coeffs, l.termAlphas coeffs = r.termAlphas coeffs :=
    fun coeffs => (alphas b cov π coeffs).trans (alphas b cov π' coeffs).symm
  refine ⟨?_, ?_, rfl, rfl, products b cov π, products b cov π',
    congrArg (· + (Integer.Bridge.readPlan b).length) (products b cov π),
    congrArg (· + (Integer.Bridge.readPlan b).length) (products b cov π'), same, ?_⟩
  · dsimp only [l, provider, mProvider, mGathers]
    rewrite [List.map_ofFn]
    rfl
  · dsimp only [r, provider, mProvider, mGathers]
    rewrite [List.map_ofFn]
    rfl
  · funext part native outputs
    have offset :
        (fun i : Fin l.readCount => outputs.getD (l.products.length + i) 0) =
        (fun i : Fin l.readCount => outputs.getD (r.products.length + i) 0) := by rw [len]
    unfold Join.Provider.terminal
    refine Fintype.sum_equiv (finCongr len) _ _ fun i => ?_
    rewrite [same, offset]
    rfl

section Registration

variable (front : IntegerLayout p) (cov : Coverage b) (xs : Selections p.frame)
    (src : Sources B) (π π' : ℕ → ℕ)

set_option maxHeartbeats 600000 in
/-- The M block is followed by the very same crossing pairs. Project the
crossing weights after both the pushed weights and the complete M read plan. -/
theorem registration :
    let l := register (fromM front π cov) src xs
    let r := register (fromM front π' cov) src xs
    let n := b.sourceCount + (Integer.Bridge.readPlan b).length
    l.gathers.map (·.value) = r.gathers.map (·.value) ∧
    l.gathers.length = r.gathers.length ∧ jointValue l.gathers = jointValue r.gathers ∧
    l.gathers ≠ [] ∧ r.gathers ≠ [] ∧ l.crossings = r.crossings ∧
    l.providers = r.providers ∧ l.joins = r.joins ∧ l.outputCount = r.outputCount ∧
    l.outputCount = n + (families p.frame).crossingCount ∧
    l.crossingWeights = r.crossingWeights ∧
    ∀ values, l.crossingWeights values = (values.drop n).take l.crossings.length := by
  intro l r n
  obtain ⟨lv, rv, _, _, _, _, lo, ro, _⟩ := provider_fields b cov π π'
  have shares : l.gathers.map (·.value) = r.gathers.map (·.value) := by
    unfold l r
    rw [m_first front π cov src xs, m_first front π' cov src xs, List.map_append, List.map_append]
    exact congrArg (fun head : List F128 => head ++
      (((xs.load.entry src).toList ++ (xs.store.entry src).toList).flatMap
        (fun c => [c.gather, c.ram])).map (·.value)) (lv.trans rv.symm)
  have counts : l.providers = r.providers := by
    have size : (provider b cov π).gathers.length = (provider b cov π').gathers.length := by
      simpa only [List.length_map] using congrArg List.length (lv.trans rv.symm)
    exact congrArg (fun k => VirtualOperands.Providers.mk k [] 0 0
      (Join.Registered.countOf l.scalar)) size
  obtain ⟨hl, jl, wl⟩ := registration_sizes front π src cov xs
  obtain ⟨hr, jr, wr⟩ := registration_sizes front π' src cov xs
  have offset (u : ℕ → ℕ) (width : (provider b cov u).outputCount = n) :
      (register (fromM front u cov) src xs).crossingWeights =
        fun values => (values.drop n).take l.crossings.length := by
    funext values
    change (values.drop ([(provider b cov u).outputCount].sum)).take l.crossings.length = _
    rw [List.sum_cons, List.sum_nil, Nat.add_zero, width]
  refine ⟨shares, ?_, ?_, hl, hr, rfl, counts, jl.trans jr.symm, wl.trans wr.symm, wl,
    (offset π lo).trans (offset π' ro).symm, congrFun (offset π lo)⟩
  · simpa only [List.length_map] using congrArg List.length shares
  · unfold jointValue
    rw [shares]

set_option maxHeartbeats 600000 in
/-- Compare the option itself after projection. Missing M, extra product
parts and inconsistent scalar occupancy all remain failures. -/
theorem pending (pending : PendingClaim F128) (ports : PortExit F128) :
    let l := register (fromM front π cov) src xs
    let r := register (fromM front π' cov) src xs
    let project := fun js : Join.Joined B b.logT =>
      js.map fun x => ((x.1.outputCount, x.1.terminal), x.2)
    l.providers.split pending ports = r.providers.split pending ports ∧
      (l.split pending ports).map project = (r.split pending ports).map project := by
  intro l r project
  obtain ⟨_, _, _, _, _, _, counts, _⟩ := registration front cov xs src π π'
  obtain ⟨_, _, _, _, _, _, lo, ro, _, term⟩ := provider_fields b cov π π'
  have size := lo.trans ro.symm
  refine ⟨congrArg (fun ps : VirtualOperands.Providers => ps.split pending ports) counts, ?_⟩
  unfold Join.Registered.split
  rw [counts]
  refine bind_projection ?_
  intro split
  have left : l.integer = some (provider b cov π) := rfl
  have right : r.integer = some (provider b cov π') := rfl
  have prod : l.products = r.products := rfl
  have big : l.bigint = r.bigint := rfl
  have scalar : l.scalar = r.scalar := rfl
  unfold Join.Registered.join
  rw [left, right, prod, big, scalar]
  cases split.integer with
  | none => rfl
  | some part =>
    simp only [Option.bind_eq_bind, Option.pure_def, Join.Registered.pairPart, Option.bind_some]
    by_cases len : r.products.length = split.products.length
    · rw [ite_eq_left len, ite_eq_left len]
      refine bind_projection ?_
      intro bs
      refine bind_projection ?_
      intro cs
      simp only [Option.map_some, project, List.map_append, List.map_cons, List.map_nil,
        size, term]
    · simp [len]

set_option maxRecDepth 16384 in
set_option maxHeartbeats 1000000 in
/-- Also available at the carried statement of the linked cycle output. -/
theorem slot_views :
    let l := register (fromM front π cov) src xs
    let r := register (fromM front π' cov) src xs
    ∃ out : SlotResult b.admitted p.frame l.gathers = SlotResult b.admitted p.frame r.gathers,
      ∀ x, SlotProjections b.admitted p.frame l r x (cast out x) := by
  intro l r
  obtain ⟨_, len, _⟩ := registration front cov xs src π π'
  let exit := (families p.frame).exitShape
  obtain ⟨_, out, keep⟩ := slot_cases l.gathers r.gathers len ⟨b.logT⟩ exit
  refine ⟨out, ?_⟩
  intro x
  obtain ⟨slot, pre⟩ := keep x
  let y := cast out x
  have projected :
      l.splits x = r.splits y ∧ (l.joinedOf x).map Prod.snd = (r.joinedOf y).map Prod.snd ∧
      Join.claimValue (l.joinedOf x) = Join.claimValue (r.joinedOf y) ∧
      Join.outputCount (l.joinedOf x) = Join.outputCount (r.joinedOf y) ∧
      ∀ n z, Join.terminalFrom n (l.joinedOf x) z = Join.terminalFrom n (r.joinedOf y) z := by
    change Join.prefixOf l.gathers x = Join.prefixOf r.gathers y at pre
    unfold Join.Registered.splits Join.Registered.joinedOf
    rw [pre]
    cases Join.prefixOf r.gathers y with
    | none => exact ⟨rfl, rfl, rfl, rfl, fun _ _ => rfl⟩
    | some q =>
      exact optional_checks (l.ofOutput q) (r.ofOutput q)
        (pending front cov xs src π π' q.pending q.portExit).2
  obtain ⟨split, parts, claim, count, terminal⟩ := projected
  exact ⟨slot, congrArg (Join.cycleInput b.admitted) slot, pre, split, parts, claim, count, terminal⟩

set_option maxRecDepth 16384 in
set_option maxHeartbeats 1000000 in
/-- The cast between slot statements preserves both the pending decision and
the joined claim, width and terminal on the results of the slot evaluations. -/
theorem slots (routing : Router.Slots.NativeRouting ⟨b.logT⟩ B) :
    let l := register (fromM front π cov) src xs
    let r := register (fromM front π' cov) src xs
    SlotTransport b.admitted p.frame l r routing routing := by
  intro l r
  obtain ⟨_, len, total, _⟩ := registration front cov xs src π π'
  obtain ⟨out, keep⟩ := slot_views front cov xs src π π'
  obtain ⟨spec, _, run⟩ := configured_eval_of_length_jointValue ⟨b.logT⟩ routing
    (families p.frame).exitShape l.gathers r.gathers len total
  refine ⟨spec, out, ?_⟩
  intro input data tr a a'
  exact project_result out a a' (run input data tr) (SlotProjections b.admitted p.frame l r) keep

end Registration

-- After the checked batch only presence and the crossing slice are needed
-- from the M provider. Equality of the registered providers would be stronger.
set_option maxHeartbeats 1200000 in
private theorem run_agreement {a : Admitted} {o : ConfiguredOracles a}
    {v : Reduce.Cycles.TableView a o.bundle} {placed : Placement v} {h g : JoinHost a o}
    (s : CycleSource h placed) (t : CycleSource g placed)
    (x : h.Statement) (y : g.Statement) (d e : o.bundle.Data) (data : d = e)
    (prod : h.registered.products = []) (prod' : g.registered.products = [])
    (big : h.registered.bigint = none) (big' : g.registered.bigint = none)
    (count : h.families.crossingCount = g.families.crossingCount)
    (present : h.registered.integer.isSome = g.registered.integer.isSome)
    (weights : h.registered.crossingWeights = g.registered.crossingWeights)
    (checked : checkedRead s x = checkedRead t y) : RunAgreement s t x y d e := by
  have run : projectEval (s.run x) (continuationReport s) =
      projectEval (t.run y) (continuationReport t) := by
    rw [run_read s x prod big, run_read t y prod' big', checked, count, present, weights]
  obtain ⟨spec, eq⟩ := compare_reads _ _ run d e data
  refine ⟨spec, ?_⟩
  intro tr l r
  obtain ⟨checks, returned, report⟩ := eq tr
  exact ⟨checks, returned, report,
    congrArg (fun z : ContinuationReport a => z.batch.cyclePoint) report,
    fun prog => congrArg (memoryReads prog) report⟩

section Runtime

variable (front : IntegerLayout p) (fit : BridgeShape p) (cov : Coverage b)
    (xs : Selections p.frame) (ρ : Family → ℕ → ℕ) (π π' : ℕ → ℕ)

section

-- Both registrations use the bridge oracles. Their underlying bundle alone
-- does not determine the trace projection needed by the slot binding.
local notation "binding" => CrossingRegistration.binding (oracles := cycleOracles b)

set_option maxRecDepth 32768 in
set_option maxHeartbeats 2000000 in
/-- Run each concrete builder on its own gathers. The same sampled crossing
entries follow both M blocks. A failed pending check stays in the check list.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
theorem cycles :
    let src := Placed.fixed p b.bytecode ρ
    let l := fromM front π cov
    let r := fromM front π' cov
    let a := parts front π ρ cov xs
    let a' := parts front π' ρ cov xs
    let left := cycleHost (oracles := cycleOracles b) l src xs a
    let right := cycleHost (oracles := cycleOracles b) r src xs a'
    let m : MJoin b := ⟨left, cov, π, rfl, ⟨fit.load, fit.store⟩⟩
    let n : MJoin b := ⟨right, cov, π', rfl, ⟨fit.load, fit.store⟩⟩
    let i : IntegerSource m p := ⟨a.contract, fit.configuration, rfl, layout l src xs⟩
    let j : IntegerSource n p := ⟨a'.contract, fit.configuration, rfl, layout r src xs⟩
    SlotCycleAgreement p.frame (register l src xs) (register r src xs) i.checked j.checked
      (binding l src xs a).statement (binding r src xs a').statement := by
  intro src l r a a' left right m n i j
  obtain ⟨_, len, _, _, _, _, _, joins, width, _, weights, _⟩ :=
    registration front cov xs src π π'
  have same : a.transport len = a' := transport_gathers b p len
  have kept := a.transport_keeps len
  dsimp only at kept
  rw [same] at kept
  obtain ⟨_, ports, _, native, _⟩ := kept
  obtain ⟨spec, out, run⟩ := slots front cov xs src π π' i.checked.routing
  refine ⟨spec, out, ?_⟩
  intro input data tr u w
  obtain ⟨checks, eq, returned, projections⟩ := run input data tr
  refine ⟨checks, eq, returned, projections, ?_⟩
  have checked := common_checked i.checked j.checked u.2.1 w.2.1 rfl out
    (cast_input out u.2.1 w.2.1 eq) native ports rfl joins width
    projections.splits projections.claim projections.terminal
  exact run_agreement i.checked j.checked u.2.1 w.2.1 u.2.2 w.2.2 returned
    rfl rfl rfl rfl rfl rfl weights checked

end

set_option maxRecDepth 32768 in
set_option maxHeartbeats 2000000 in
/-- Compare the records prepared from the actual slot and checked cycle results.
The sent contribution is checked before the shared draw, also at zero read width.
Tensor equality here takes a common hosted output as argument.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare`,
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::column_claim` -/
theorem prepared :
    let src := Placed.fixed p b.bytecode ρ
    let l := fromM front π cov
    let r := fromM front π' cov
    let a := parts front π ρ cov xs
    let a' := parts front π' ρ cov xs
    let left := cycleHost (oracles := cycleOracles b) l src xs a
    let right := cycleHost (oracles := cycleOracles b) r src xs a'
    let m : MJoin b := ⟨left, cov, π, rfl, ⟨fit.load, fit.store⟩⟩
    let n : MJoin b := ⟨right, cov, π', rfl, ⟨fit.load, fit.store⟩⟩
    let i : IntegerSource m p := ⟨a.contract, fit.configuration, rfl, layout l src xs⟩
    let j : IntegerSource n p := ⟨a'.contract, fit.configuration, rfl, layout r src xs⟩
    let s := i.checked
    let t := j.checked
    let spec := fun h : JoinHost b.admitted (cycleOracles b) =>
      Router.Slots.Virtual.configuredProtocolSpec h.exit h.registered.gathers
    let reads := Integer.Bridge.readPlan b
    m.weights = n.weights ∧
    ∃ es : spec left = spec right, ∀ (d : B.Data) (ts : OracleTranscript (spec left)),
      let q := (Router.Slots.Virtual.configuredProtocol ⟨b.logT⟩ s.routing left.exit
        left.registered.gathers front.front.slots).eval d ts
      let q' := (Router.Slots.Virtual.configuredProtocol ⟨b.logT⟩ t.routing right.exit
        right.registered.gathers front.front.slots).eval d
          (cast (congrArg (fun w => OracleTranscript w) es) ts)
      ∃ ec : s.checkedSpec = t.checkedSpec, ∀ tc : OracleTranscript s.checkedSpec,
        let u := (s.run q.2.1).eval q.2.2 tc
        let w := (t.run q'.2.1).eval q'.2.2 (cast (congrArg (fun v => OracleTranscript v) ec) tc)
        let y := u.2.1
        let z := w.2.1
        let input := m.mInput y.after.output y.after.outcome
        let input' := n.mInput z.after.output z.after.outcome
        q.1 = q'.1 ∧ q.2.2 = q'.2.2 ∧ u.1 = w.1 ∧ u.2.2 = w.2.2 ∧
        continuationReport s y = continuationReport t z ∧
        left.bitPoint y.after.output = right.bitPoint z.after.output ∧
        left.cyclePoint y.after.output = right.cyclePoint z.after.output ∧
        input = input' ∧
        (∀ k, input.pushed k = (List.ofFn y.after.output.values).getD k 0) ∧
        (∀ k, input.reads k = (List.ofFn y.after.output.values).getD (b.sourceCount + k) 0) ∧
        ∀ certificate : PointerCertificateView b,
          let prepare := Ledger.prepareSharedRecords b certificate
            (left.cyclePoint y.after.output) reads.length input
          let prepare' := Ledger.prepareSharedRecords b certificate
            (right.cyclePoint z.after.output) reads.length input'
          prepare = prepare' ∧
          ∀ (contribution : F128)
              (draws : Fin (pointerDrawCount b certificate + reads.length) → F128),
            let tr : OracleTranscript (Ledger.sharedRecordProtocolSpec b certificate reads.length) :=
              ⟨contribution, draws, ⟨⟩⟩
            let x := prepare.eval u.2.2 tr
            let x' := prepare'.eval w.2.2 tr
            let v := x.2.1.2
            let v' := x'.2.1.2
            x = x' ∧ (q.1 ++ u.1) ++ x.1 = (q'.1 ++ w.1) ++ x'.1 ∧
            x.1 = [⟨"advice coverage", decide (contribution + input.otherCounts = input.advice)⟩] ∧
            x.2.2 = u.2.2 ∧ x'.2.2 = w.2.2 ∧ v = v' ∧ v.contribution = contribution ∧
            v.pointerDraws = (fun k => draws (Fin.castAdd reads.length k)) ∧
            v.readCoefficients = (fun k => draws (Fin.natAdd (pointerDrawCount b certificate) k)) ∧
            integerRecord m y.after v = integerRecord n z.after v' ∧
            claimShapes [integerRecord m y.after v] = [recordShape b certificate] ∧
            integerColumn m y.after v = integerColumn n z.after v' ∧
            (integerColumn m y.after v = none ↔ reads.length = 0) ∧
            ∀ (shapes : List MemberShape)
                (out : HostOutput (addressShape b.admitted) (recordShape b certificate :: shapes)),
              integerTensors m y.after v (shapes := shapes) out =
                integerTensors n z.after v' (shapes := shapes) out := by
  intro src l r a a' left right m n i j s t spec reads
  obtain ⟨es, _, run⟩ := cycles front fit cov xs ρ π π'
  have weights : m.weights = n.weights := rfl
  refine ⟨weights, es, ?_⟩
  intro d ts q q'
  obtain ⟨slotsEq, _, data, _, ec, compare⟩ := run front.front.slots d ts
  refine ⟨ec, ?_⟩
  intro tc u w y z input input'
  obtain ⟨checks, returned, report, _⟩ := compare tc
  obtain ⟨bit, point, same⟩ := input_of_report m n i j y z report
  refine ⟨slotsEq, data, checks, returned, report, bit, point, same, fun _ => rfl, fun _ => rfl, ?_⟩
  intro certificate prepare prepare'
  have scripts : prepare = prepare' :=
    congrArg₂ (fun (pt : Fin b.logT → F128) (arg : RecordPreparationInput b.sourceCount reads.length) =>
      Ledger.prepareSharedRecords b certificate pt reads.length arg) point same
  refine ⟨scripts, ?_⟩
  intro contribution draws tr x x' v v'
  have evaluated : x = x' := by
    have data_eq : u.2.2 = w.2.2 := returned
    unfold x x'
    rw [scripts, data_eq]
  have values : v = v' := congrArg Prod.snd (congrArg Prod.fst (congrArg Prod.snd evaluated))
  exact ⟨evaluated, congrArg₂ List.append (congrArg₂ List.append slotsEq checks)
    (congrArg Prod.fst evaluated), rfl, rfl, rfl, values, rfl, rfl, rfl,
    CrossingRegistration.prepared_claims m n y.after z.after certificate v v'
      weights bit point same values⟩

end Runtime

end ProviderTransport

end IntegerHost

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
