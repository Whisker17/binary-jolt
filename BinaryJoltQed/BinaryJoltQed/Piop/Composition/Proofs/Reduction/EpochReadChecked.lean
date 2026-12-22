import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Defs.Memory.Epoch1
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.SoundnessTree
import BinaryJoltQed.Piop.Memory.Read.Proofs.Assembly
import BinaryJoltQed.Piop.Memory.Read.Proofs.Epoch1.Plan
import BinaryJoltQed.Piop.Router.Slots.Proofs.GatherSoundness

/-!
# Checked epoch-1 memory reads

The presence check adds one decision to the configured verifier on the same transcript.
The full read certificate carries a restriction predicate together with the read claims.
A second tree carries just the predicate through the cubic rounds, including on inputs
where decoding has failed and there is no justification for honest endpoint values.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.EpochReadChecked

open Interactive Interaction PFunctor FreeM Sumcheck Matrix OracleComp
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open Memory.Read Memory.Read.Epoch1
open Router.Slots (Checked Errors)
open Integer.Bridge.HostProofs (staticTree)
open Choreo (VerifierCheck)
open scoped ENNReal NNReal

attribute [local instance] fieldComparison lawfulFieldComparison

section Transport

variable {I J O : OracleBundle} {X Y : Type} {p q : OracleProtocolSpec}

/-- The two terminal checks have different diagnostic labels. Compare their decisions. -/
private def Aligned (extra : List Bool) (s t : Choreo .oracle (.base I) O Unit Unit X p) :
    Prop :=
  ∀ d tr, (s.eval d tr).2 = (t.eval d tr).2 ∧
    (s.eval d tr).1.map VerifierCheck.holds = extra ++ (t.eval d tr).1.map VerifierCheck.holds

variable {extra : List Bool}

private theorem draw {C : Type} {s t : C → Choreo .oracle (.base I) O Unit Unit X p}
    (next : ∀ x, Aligned extra (s x) (t x)) :
    Aligned extra (.challenge C s) (.challenge C t) := by
  rintro d ⟨x, tr⟩
  exact next x d tr

private theorem send {C : Type} {s t : C → Choreo .oracle (.base I) O Unit Unit X p}
    {u v : Unit → I.Data → ProbComp ((_ : C) × Unit)}
    (next : ∀ x, Aligned extra (s x) (t x)) :
    Aligned extra (.send C u s) (.send C v t) := by
  rintro d ⟨x, tr⟩
  exact next x d tr

private theorem presence {name : String} {b : Bool}
    {s t : Choreo .oracle (.base I) O Unit Unit X p} (next : Aligned [] s t) :
    Aligned [b] (Choreo.check name (decide (b = true)) s) t := by
  intro d tr
  obtain ⟨same, checks⟩ := next d tr
  have test : decide (b = true) = b := by cases b <;> rfl
  rw [Choreo.eval_check]
  exact ⟨same, congrArg₂ List.cons test checks⟩

private theorem shared {s : Choreo .oracle (.base I) J Unit Unit X p}
    {u v : X → Choreo .oracle (.base J) O Unit Unit Y q}
    (clear : extra = [] ∨ ∀ d tr, (s.eval d tr).1 = [])
    (next : ∀ x, Aligned extra (u x) (v x)) :
    Aligned extra (s.bind u) (s.bind v) := by
  intro d tr
  obtain ⟨l, r, rfl⟩ : ∃ l r, Generic.Transcript.append p (fun _ => q) l r = tr :=
    ⟨_, _, Generic.Transcript.append_split _ _ tr⟩
  rw [Choreo.eval_bind, Choreo.eval_bind]
  dsimp only
  obtain ⟨same, checks⟩ := next (s.eval d l).2.1 (s.eval d l).2.2 r
  refine ⟨same, ?_⟩
  rw [List.map_append, List.map_append, checks]
  rcases clear with rfl | empty
  · rfl
  · simp only [empty, List.map_nil, List.nil_append]

end Transport

variable (c : ReadConfig) (O : OracleBundle) (bits : O.Data → ReadBits c)

private theorem no_checks {plan : PortPlan} (hooks : PortHooks c O plan) (r : ReadInput c)
    (shapes : List ComparisonShape) (empty : shapes = []) :
    ∀ d tr, ((comparisonsProtocol O hooks.target r.p shapes ()).eval d tr).1 = [] := by
  subst shapes
  rintro d ⟨⟩
  rfl

set_option maxHeartbeats 600000 in
private theorem port_aligned (f : PortFamily) (fs : PortPlan)
    (empty : portComparisons (f :: fs) = []) (hooks : PortHooks c O (f :: fs))
    (r : ReadInput c) (target : Option F128) :
    Aligned [targetPresent (f :: fs) target]
      (checkedPortProtocol c O bits f fs hooks (r, target))
      (portProtocol c O bits (f :: fs) hooks (r, fun _ => target.getD 0)) := by
  let plan := f :: fs
  refine draw fun τ => ?_
  refine shared (I := O) (J := O) (X := ComparisonOutcome (portComparisons plan))
    (p := comparisonsProtocolSpec (portComparisons plan))
    (q := afterComparisonsProtocolSpec plan c.logKRam c.logT)
    (.inr (no_checks c O hooks r _ empty)) fun out => ?_
  refine draw fun z => ?_
  refine presence ?_
  refine draw fun β => ?_
  refine shared (I := O) (J := MemberTables O) (X := F128 × (Fin 3 → F128) × RoundPoints c)
    (p := cubicCodec.sumcheckProtocolSpec (c.logKRam + c.logT))
    (q := readValuesProtocolSpec plan) (.inl rfl) ?_
  rintro ⟨s, weights, fixed⟩
  refine send fun a => send fun b => send fun e => send fun g => send fun h =>
    send fun i => send fun j => ?_
  refine shared (I := MemberTables O) (J := O) (X := Fin (endpointCount plan) → F128)
    (p := messagesProtocolSpec (endpointCount plan)) (q := OracleProtocolSpec.done)
    (.inl rfl) ?_
  rintro values final ⟨⟩
  exact ⟨rfl, rfl⟩

/-- The numerical input to the configured script. Presence is tested separately. -/
def configuredClaims (r : ReadInput c) (target : Option F128) :
    (plan : PortPlan) → ConfiguredInput c plan
  | [] => r
  | _ :: _ => (r, fun _ => target.getD 0)

variable (rp : ReadPlan) (hooks : PortHooks c O rp.toPortPlan)
  (r : ReadInput c) (target : Option F128) (d : O.Data)

set_option maxHeartbeats 600000 in
/-- Same result and data on every transcript, with exactly one additional Boolean decision.
The comparison block preceding that decision is empty at every epoch-1 plan. -/
theorem read_eval (tr : OracleTranscript (configuredProtocolSpec rp.toPortPlan c.logKRam c.logT)) :
    let actual := (readProtocol c O bits rp hooks (r, target)).eval d tr
    let base := (configuredProtocol c O bits rp.toPortPlan hooks
      (configuredClaims c r target rp.toPortPlan)).eval d tr
    actual.2 = base.2 ∧ actual.1.map VerifierCheck.holds =
      targetPresent rp.toPortPlan target :: base.1.map VerifierCheck.holds := by
  suffices Aligned [targetPresent rp.toPortPlan target]
      (readProtocol c O bits rp hooks (r, target))
      (configuredProtocol c O bits rp.toPortPlan hooks
        (configuredClaims c r target rp.toPortPlan)) from this d tr
  cases rp with
  | nil =>
    refine draw fun τγ => ?_
    refine draw fun γp => ?_
    refine presence ?_
    refine draw fun β => ?_
    refine shared (I := O) (J := MemberTables O) (X := F128 × (Fin 3 → F128) × RoundPoints c)
      (p := cubicCodec.sumcheckProtocolSpec (c.logKRam + c.logT))
      (q := valuesProtocolSpec) (.inl rfl) ?_
    rintro ⟨s, weights, fixed⟩ tables ⟨a, b, e, f, g, h, i, ⟨⟩⟩
    exact ⟨rfl, rfl⟩
  | cons f fs =>
    exact port_aligned c O bits f.toPort (ReadPlan.toPortPlan fs)
      (portComparisons_toPortPlan (f :: fs)) hooks r target

private theorem passed (xs : List VerifierCheck) :
    (∀ chk ∈ xs, chk.holds = true) ↔ ∀ b ∈ xs.map VerifierCheck.holds, b = true := by
  constructor
  · intro ok b hb
    obtain ⟨chk, mem, rfl⟩ := List.mem_map.mp hb
    exact ok chk mem
  · exact fun ok chk mem => ok _ (List.mem_map_of_mem mem)

/-- A missing required target and a spurious zero both reject, independently of the sum. -/
theorem read_checks (tr : OracleTranscript (configuredProtocolSpec rp.toPortPlan c.logKRam c.logT)) :
    (∀ chk ∈ ((readProtocol c O bits rp hooks (r, target)).eval d tr).1, chk.holds = true) ↔
      targetPresent rp.toPortPlan target = true ∧
      ∀ chk ∈ ((configuredProtocol c O bits rp.toPortPlan hooks
        (configuredClaims c r target rp.toPortPlan)).eval d tr).1, chk.holds = true := by
  rw [passed, passed, (read_eval c O bits rp hooks r target d tr).2, List.forall_mem_cons]

/-- The verifier returns its original oracle data even if a check fails. -/
theorem read_stable (tr : OracleTranscript (configuredProtocolSpec rp.toPortPlan c.logKRam c.logT)) :
    ((readProtocol c O bits rp hooks (r, target)).eval d tr).2.2 = d := by
  have carry : CarriesThroughRounds (fun _ => True) :=
    ⟨fun _ _ _ => trivial, fun _ bad => (bad trivial).elim⟩
  exact (congrArg Prod.snd (read_eval c O bits rp hooks r target d tr).1).trans
    ((configured_certificate c O bits d _ rp.toPortPlan hooks
      (configuredClaims c r target rp.toPortPlan) carry).stable tr)

private theorem transport {state : Prop} {post : ConfiguredOutput c rp.toPortPlan → O.Data → Prop}
    (base : Checked (configuredProtocol c O bits rp.toPortPlan hooks
      (configuredClaims c r target rp.toPortPlan)) d state post
      (configuredRoundError rp.toPortPlan c.logKRam c.logT)) :
    Checked (readProtocol c O bits rp hooks (r, target)) d state post
      (configuredRoundError rp.toPortPlan c.logKRam c.logT) := by
  obtain ⟨tree⟩ := base
  refine ⟨tree.weaken (fun hn => hn) ?_⟩
  intro tr h
  refine ⟨((read_checks c O bits rp hooks r target d tr).mp h.1).2, ?_⟩
  rw [← (read_eval c O bits rp hooks r target d tr).1]
  exact h.2

/-- Full read reduction at the configured node prices. For a nonempty plan the input
contains the constant vector of copies of the slot target, including for reserved idle rows. -/
theorem checked_read {P : List F128 → Prop} (carry : CarriesThroughRounds P) :
    Checked (readProtocol c O bits rp hooks (r, target)) d
      (((configuredClaims c r target rp.toPortPlan, d) ∈
        configuredInputLanguage c O bits rp.toPortPlan hooks) ∧ P [])
      (fun u e => e = d ∧ (u, d) ∈ configuredOutputLanguage c O bits rp.toPortPlan hooks ∧
        P (List.ofFn (Fin.append (ConfiguredOutput.native rp.toPortPlan u).aRam
          (ConfiguredOutput.native rp.toPortPlan u).r₄)))
      (configuredRoundError rp.toPortPlan c.logKRam c.logT) := by
  apply transport c O bits rp hooks r target d
  have cert := configured_certificate c O bits d P rp.toPortPlan hooks
    (configuredClaims c r target rp.toPortPlan) carry
  exact ⟨cert.sound.some.weaken (fun hn => hn) fun _ h => ⟨h.1, h.2.2⟩⟩

/-- At the actual slot exit, presence is automatic even for dishonest field values. -/
theorem slot_checks (g : Reduce.Ports.PortGeometry)
    (fields : Fin (memoryExitShape g).fieldCount → F128)
    (h : PortHooks c O (readPlan g).toPortPlan)
    (tr : OracleTranscript (configuredProtocolSpec (readPlan g).toPortPlan c.logKRam c.logT)) :
    (∀ chk ∈ ((readProtocol c O bits (readPlan g) h
        (r, slotTarget g fields)).eval d tr).1, chk.holds = true) ↔
      ∀ chk ∈ ((configuredProtocol c O bits (readPlan g).toPortPlan h
        (configuredClaims c r (slotTarget g fields) (readPlan g).toPortPlan)).eval d tr).1,
          chk.holds = true := by
  rw [read_checks, and_iff_right (slotTarget_present g fields)]

section Restriction

open private cubic_bound from BinaryJoltQed.Piop.Memory.Read.Proofs.Rounds

variable (S : Summand F128 3) (coords : ∀ k, S.Stmt k → List F128)
  (step : ∀ k z (x : S.Stmt (k + 1)), coords k (S.fixStmt z x) = coords (k + 1) x ++ [z])
  (P : List F128 → Prop) (carry : CarriesThroughRounds P)

include step carry in
private theorem restrict_round (k : ℕ) (x : F128 × S.Stmt (k + 1))
    (data : (S.Oracle (k + 1)).Data) :
    Checked (S.roundWith ![0, 1] cubicCodec k Unit x) data (P (coords (k + 1) x.2))
      (fun y _ => P (coords k y.2))
      (fun _ => (((3 : ℕ) : ℝ≥0) / Fintype.card F128 : ℝ≥0)) := by
  rcases x with ⟨t, x⟩
  refine ⟨.messageKeep fun _ => ?_⟩
  refine .oracleChallenge (fun z => P (coords k (S.fixStmt z x))) (fun bad => ?_)
    fun _ => .done fun hn h => hn h.2
  apply cubic_bound
  simp only [step]
  exact carry.bound _ bad

include step carry in
private theorem restrict_rounds (k : ℕ) (x : F128 × S.Stmt k) (data : (S.Oracle k).Data) :
    Checked (S.sumcheckWith ![0, 1] cubicCodec k Unit x) data (P (coords k x.2))
      (fun y _ => P (coords 0 y.2)) (cubicCodec.sumcheckRbrError k) := by
  induction k with
  | zero => exact ⟨.done fun hn h => hn h.2⟩
  | succ k ih =>
    exact Checked.bind (k := S.sumcheckWith ![0, 1] cubicCodec k Unit)
      (cost := cubicCodec.sumcheckRbrError k)
      (restrict_round S coords step P carry k x data) (fun y e => ih y e)

private theorem mapped {I J B : OracleBundle} {X : Type} {p : OracleProtocolSpec}
    [Choreo.HasUniformChallenges p] {s : Choreo .oracle (.base J) B Unit Unit X p}
    {data : I.Data} {state : Prop} {post : X → B.Data → Prop} {err : Errors p}
    (f : OracleMap I J) (cert : Checked s (f.f data) state post err) :
    Checked (s.mapBundle (c' := .base I) f) data state post err := by
  unfold Checked
  simp only [Choreo.eval_mapBundle]
  exact cert

/-- A draw outside the restriction rounds leaves the state unchanged, at its actual cost. -/
private theorem keep_draw {I B : OracleBundle} {X C : Type} [SampleableType C]
    {p : OracleProtocolSpec} [Choreo.HasUniformChallenges p]
    {k : C → Choreo .oracle (.base I) B Unit Unit X p} {data : I.Data}
    {state : Prop} {post : X → B.Data → Prop} {err : Errors (OracleProtocolSpec.challenge C p)}
    (branches : ∀ z, Checked (k z) data state post (errChild oracleRoles err z)) :
    Checked (.challenge C k) data state post err :=
  Checked.draw (fun _ => state)
    (fun bad => (prEvent_eq_zero_of_forall_not _ _ (fun _ => bad)).trans_le bot_le) branches

end Restriction

section Reports

/-- Inspect the returned statement without invoking the honest prover. -/
private theorem at_bind {I J B : OracleBundle} {X Y : Type} {p q : OracleProtocolSpec}
    {first : Choreo .oracle (.base I) J Unit Unit X p}
    {next : X → Choreo .oracle (.base J) B Unit Unit Y q}
    {data : I.Data} {tr : OracleTranscript (FreeM.append p fun _ => q)}
    (post : Y → Prop) (last : ∀ x e t, post ((next x).eval e t).2.1) :
    post ((first.bind next).eval data tr).2.1 := by
  rw [← Generic.Transcript.append_split p (fun _ => q) tr, Choreo.eval_bind]
  exact last _ _ _

variable {plan : PortPlan} (h : PortHooks c O plan)
  (τ : Fin c.logKRam → F128) (γ : Fin 3 → F128) (z : PortDraws c.logKRam plan)
  (β : Fin 3 → F128)

private theorem report_eval (y : F128 × (Fin 3 → F128) × RoundPoints c)
    (tables : (MemberTables O).Data) (tr : OracleTranscript (readValuesProtocolSpec plan)) :
    let u := ((portReport c O bits h r τ γ z β y).eval tables tr).2.1
    u.1.p = r.p ∧ u.1.aRam = pointAddress (config := c) (y.2.2 0) ∧
      u.1.r₄ = pointCycle (config := c) (y.2.2 0) ∧
      u.1.γp = protectionCoefficient plan z.2 ∧ u.2.draws = z := by
  let post := fun u : ReadOutput c × PortOutput c plan =>
    u.1.p = r.p ∧ u.1.aRam = pointAddress (config := c) (y.2.2 0) ∧
      u.1.r₄ = pointCycle (config := c) (y.2.2 0) ∧
      u.1.γp = protectionCoefficient plan z.2 ∧ u.2.draws = z
  obtain ⟨a, b, e, f, g, i, j, endpoints⟩ := tr
  change post ((portReport c O bits h r τ γ z β y).eval tables
    ⟨a, b, e, f, g, i, j, endpoints⟩).2.1
  unfold portReport
  erw [Choreo.eval.eq_3, Choreo.eval.eq_3, Choreo.eval.eq_3, Choreo.eval.eq_3,
    Choreo.eval.eq_3, Choreo.eval.eq_3, Choreo.eval.eq_3]
  refine at_bind (I := MemberTables O) (J := O) (B := O) (data := tables) (tr := endpoints)
    (X := Fin (endpointCount plan) → F128) (p := messagesProtocolSpec (endpointCount plan))
    (q := OracleProtocolSpec.done) post ?_
  rintro values final ⟨⟩
  exact ⟨rfl, rfl, rfl, rfl, rfl⟩

private theorem restrict_report (y : F128 × (Fin 3 → F128) × RoundPoints c)
    (tables : (MemberTables O).Data) (P : List F128 → Prop) :
    Checked (portReport c O bits h r τ γ z β y) tables (P (y.2.2 0).val)
      (fun u _ => P (List.ofFn (Fin.append u.1.aRam u.1.r₄))) (fun _ => 0) := by
  refine ⟨staticTree fun tr ok => ?_⟩
  obtain ⟨_, addr, cycle, _⟩ := report_eval c O bits r h τ γ z β y tables tr
  let u := ((portReport c O bits h r τ γ z β y).eval tables tr).2.1
  have point : List.ofFn (Fin.append u.1.aRam u.1.r₄) = (y.2.2 0).val :=
    (congrArg₂ (fun a t => List.ofFn (Fin.append a t)) addr cycle).trans
      (report_point c (y.2.2 0))
  rw [← point]
  exact ok.2

private theorem restrict_native_report (γp : F128) (y : F128 × (Fin 3 → F128) × RoundPoints c)
    (tables : (MemberTables O).Data) (P : List F128 → Prop) :
    Checked (nativeReport c O bits r τ γ γp β y) tables (P (y.2.2 0).val)
      (fun u _ => P (List.ofFn (Fin.append u.aRam u.r₄))) (fun _ => 0) := by
  refine ⟨staticTree ?_⟩
  rintro ⟨a, b, e, f, g, i, j, ⟨⟩⟩ ok
  rw [← report_point c (y.2.2 0)]
  exact ok.2

end Reports

set_option maxHeartbeats 600000 in
private theorem restrict_port (plan : PortPlan) (h : PortHooks c O plan)
    (m : Fin (memoryReads plan) → F128) (P : List F128 → Prop) (carry : CarriesThroughRounds P) :
    Checked (portProtocol c O bits plan h (r, m)) d (P [])
      (fun u _ => P (List.ofFn (Fin.append u.1.aRam u.1.r₄)))
      (configuredRoundError plan c.logKRam c.logT) := by
  let _ := outputDrawSampleable c.logKRam (portComparisons plan)
  let _ := protectionDrawSampleable c.logKRam plan
  let _ := comparisonsUniformChallenges (portComparisons plan)
  refine keep_draw fun τ => ?_
  refine Checked.bind (s := comparisonsProtocol O h.target r.p (portComparisons plan) ())
    (q := afterComparisonsProtocolSpec plan c.logKRam c.logT)
    (err := comparisonsError (portComparisons plan)) (mid := fun _ _ => P [])
    ⟨staticTree fun _ ok => ok.2⟩ ?_
  intro out e
  refine keep_draw fun z => ?_
  refine keep_draw fun β => ?_
  let x := outputPoint (portComparisons plan) τ
  let γ := registerCoefficients (portComparisons plan) τ out
  let S := readBatch c O bits h r.p r.r₃ x γ (out, z)
  let s := β ⬝ᵥ portTargets γ r.rs1Value r.rs2Value r.rdPreValue r.ramReadValue (out, z) m
  have rounds := restrict_rounds S (fun _ y => (y.2 0).val) (fun _ _ _ => rfl)
    P carry (c.logKRam + c.logT) (s, β, fun _ => initialStatement c) (fun _ => e)
  exact Checked.bind (k := portReport c O bits h r x γ (out, z) β) (cost := fun _ => 0)
    (mapped (data := e) (OracleMap.tuple fun _ => OracleMap.id O) rounds)
    (fun y tables => restrict_report c O bits r h x γ (out, z) β y tables P)

set_option maxHeartbeats 600000 in
private theorem restrict_native (P : List F128 → Prop) (carry : CarriesThroughRounds P) :
    Checked (nativeProtocol c O bits r) d (P [])
      (fun u _ => P (List.ofFn (Fin.append u.aRam u.r₄)))
      (memoryReadRoundError c.logKRam c.logT) := by
  refine keep_draw fun τγ => ?_
  refine keep_draw fun γp => ?_
  refine keep_draw fun β => ?_
  let S := Summand.sumOf (members c O bits r.p r.r₃ τγ.1 τγ.2 γp)
  let s := β ⬝ᵥ memberTargets τγ.2 r.rs1Value r.rs2Value r.rdPreValue r.ramReadValue
  have rounds := restrict_rounds S (fun _ y => (y.2 0).val) (fun _ _ _ => rfl)
    P carry (c.logKRam + c.logT) (s, β, fun _ => initialStatement c) (fun _ => d)
  exact Checked.bind (k := nativeReport c O bits r τγ.1 τγ.2 γp β) (cost := fun _ => 0)
    (mapped (data := d) (OracleMap.tuple fun _ => OracleMap.id O) rounds)
    (fun y tables => restrict_native_report c O bits r τγ.1 τγ.2 β γp y tables P)

/-- Protect only the restriction predicate. No read claim, origin constraint, reported
value or endpoint is a premise of this tree or part of its output test. The verifier's
checks remain in the acceptance predicate. The address coordinates precede the cycles. -/
theorem checked_restriction {P : List F128 → Prop} (carry : CarriesThroughRounds P) :
    Checked (readProtocol c O bits rp hooks (r, target)) d (P [])
      (fun u _ => P (List.ofFn (Fin.append (ConfiguredOutput.native rp.toPortPlan u).aRam
        (ConfiguredOutput.native rp.toPortPlan u).r₄)))
      (configuredRoundError rp.toPortPlan c.logKRam c.logT) := by
  apply transport c O bits rp hooks r target d
  cases rp with
  | nil => exact restrict_native c O bits r d P carry
  | cons f fs =>
    exact restrict_port c O bits r d (f.toPort :: ReadPlan.toPortPlan fs) hooks
      (fun _ => target.getD 0) P carry

section Points

/-- The verifier coordinates in a cubic transcript, skipping each compressed message. -/
def roundDraws : (n : ℕ) → OracleTranscript (cubicCodec.sumcheckProtocolSpec n) → List F128
  | 0, _ => []
  | n + 1, t => t.2.1 :: roundDraws n t.2.2

private theorem fixed_rounds (S : Summand F128 3) (coords : ∀ k, S.Stmt k → List F128)
    (step : ∀ k z (x : S.Stmt (k + 1)), coords k (S.fixStmt z x) = coords (k + 1) x ++ [z])
    (n : ℕ) (x : F128 × S.Stmt n) (e : (S.Oracle n).Data)
    (t : OracleTranscript (cubicCodec.sumcheckProtocolSpec n)) :
    coords 0 (((S.sumcheckWith ![0, 1] cubicCodec n Unit x).eval e t).2.1.2) =
      coords n x.2 ++ roundDraws n t := by
  induction n with
  | zero =>
    cases t
    exact (List.append_nil (coords 0 x.2)).symm
  | succ n ih =>
    obtain ⟨msg, z, rest⟩ := t
    change F128 at z
    let first : OracleTranscript cubicCodec.roundProtocolSpec := ⟨msg, z, ⟨⟩⟩
    let round := S.roundWith ![0, 1] cubicCodec n Unit x
    let mid := (round.eval e first).2
    have run := Choreo.eval_bind round (S.sumcheckWith ![0, 1] cubicCodec n Unit) e first rest
    erw [run]
    refine (ih mid.1 mid.2 rest).trans ?_
    have fixed : coords n mid.1.2 = coords (n + 1) x.2 ++ [z] := step n z x.2
    exact (congrArg (· ++ roundDraws n rest) fixed).trans
      (List.append_assoc (coords (n + 1) x.2) [z] (roundDraws n rest))

private theorem bind_value {I J B : OracleBundle} {X Y : Type} {p q : OracleProtocolSpec}
    (first : Choreo .oracle (.base I) J Unit Unit X p)
    (next : X → Choreo .oracle (.base J) B Unit Unit Y q)
    (data : I.Data) (tr : OracleTranscript (FreeM.append p fun _ => q)) :
    let parts := Generic.Transcript.split p (fun _ => q) tr
    let mid := (first.eval data parts.1).2
    ((first.bind next).eval data tr).2.1 = ((next mid.1).eval mid.2 parts.2).2.1 := by
  intro parts mid
  conv_lhs => rw [← Generic.Transcript.append_split p (fun _ => q) tr]
  rw [Choreo.eval_bind]

variable {plan : PortPlan} (h : PortHooks c O plan)

private theorem body_points (τ : Fin c.logKRam → F128) (γ : Fin 3 → F128)
    (z : PortDraws c.logKRam plan) (β : Fin 3 → F128) (s : F128)
    (t : OracleTranscript (FreeM.append (cubicCodec.sumcheckProtocolSpec (c.logKRam + c.logT))
      fun _ => readValuesProtocolSpec plan)) :
    let n := c.logKRam + c.logT
    let S := readBatch c O bits h r.p r.r₃ τ γ z
    let loop := (S.sumcheckWith ![0, 1] cubicCodec n Unit
      (s, β, fun _ => initialStatement c)).mapBundle (c' := .base O)
        (OracleMap.tuple fun _ => OracleMap.id O)
    let parts := Generic.Transcript.split (cubicCodec.sumcheckProtocolSpec n)
      (fun _ => readValuesProtocolSpec plan) t
    let u := ((loop.bind (portReport c O bits h r τ γ z β)).eval d t).2.1
    u.1.p = r.p ∧ u.2.draws = z ∧ u.1.γp = protectionCoefficient plan u.2.draws.2 ∧
      List.ofFn (Fin.append u.1.aRam u.1.r₄) = roundDraws n parts.1 := by
  intro n S loop parts u
  let mid := (loop.eval d parts.1).2
  have coords : (mid.1.2.2 0).val = roundDraws n parts.1 := by
    dsimp only [mid, loop]
    erw [Choreo.eval_mapBundle]
    exact fixed_rounds S (fun _ x => (x.2 0).val) (fun _ _ _ => rfl)
      n (s, β, fun _ => initialStatement c) (fun _ => d) parts.1
  have run : u = ((portReport c O bits h r τ γ z β mid.1).eval mid.2 parts.2).2.1 :=
    bind_value loop (portReport c O bits h r τ γ z β) d t
  obtain ⟨bit, addr, cycle, coeff, draws⟩ :=
    report_eval c O bits r h τ γ z β mid.1 mid.2 parts.2
  rw [run]
  refine ⟨bit, draws, ?_, ?_⟩
  · rw [draws]
    exact coeff
  · rw [addr, cycle, report_point c]
    exact coords

set_option maxHeartbeats 600000 in
private theorem port_points (m : Fin (memoryReads plan) → F128)
    (tr : OracleTranscript (configuredProtocolSpec plan c.logKRam c.logT)) :
    let tail := (Generic.Transcript.split (comparisonsProtocolSpec (portComparisons plan))
      (fun _ => afterComparisonsProtocolSpec plan c.logKRam c.logT) tr.2).2
    let rounds := (Generic.Transcript.split (cubicCodec.sumcheckProtocolSpec (c.logKRam + c.logT))
      (fun _ => readValuesProtocolSpec plan) tail.2.2).1
    let u := ((portProtocol c O bits plan h (r, m)).eval d tr).2.1
    u.1.p = r.p ∧ u.2.draws.2 = tail.1 ∧ u.1.γp = protectionCoefficient plan u.2.draws.2 ∧
      List.ofFn (Fin.append u.1.aRam u.1.r₄) = roundDraws (c.logKRam + c.logT) rounds := by
  obtain ⟨τ, rest⟩ := tr
  intro tail rounds u
  let cmp := comparisonsProtocol O h.target r.p (portComparisons plan) ()
  let parts := Generic.Transcript.split (comparisonsProtocolSpec (portComparisons plan))
    (fun _ => afterComparisonsProtocolSpec plan c.logKRam c.logT) rest
  let mid := (cmp.eval d parts.1).2
  let x := outputPoint (portComparisons plan) τ
  let weight := registerCoefficients (portComparisons plan) τ
  let start := fun (out : ComparisonOutcome (portComparisons plan))
      (z : ProtectionDraw c.logKRam plan) (β : Fin 3 → F128) =>
    β ⬝ᵥ portTargets (weight out) r.rs1Value r.rs2Value r.rdPreValue r.ramReadValue (out, z) m
  let next : ComparisonOutcome (portComparisons plan) →
      Choreo .oracle (.base O) O Unit Unit (ReadOutput c × PortOutput c plan)
        (afterComparisonsProtocolSpec plan c.logKRam c.logT) :=
    fun out => .challenge (ProtectionDraw c.logKRam plan) fun z =>
      .challenge (Fin 3 → F128) fun β =>
        let S := readBatch c O bits h r.p r.r₃ x (weight out) (out, z)
        ((S.sumcheckWith ![0, 1] cubicCodec (c.logKRam + c.logT) Unit
          (start out z β, β, fun _ => initialStatement c)).mapBundle
            (c' := .base O) (OracleMap.tuple fun _ => OracleMap.id O)).bind
              (portReport c O bits h r x (weight out) (out, z) β)
  have run : u = ((next mid.1).eval mid.2 tail).2.1 := bind_value cmp next d rest
  rw [run]
  obtain ⟨bit, draws, coeff, point⟩ :=
    body_points c O bits r mid.2 h x (weight mid.1) (mid.1, tail.1) tail.2.1
      (start mid.1 tail.1 tail.2.1) tail.2.2
  exact ⟨bit, congrArg Prod.snd draws, coeff, point⟩

private theorem empty_targets (p : Fin 6 → F128) (shapes : List ComparisonShape)
    (empty : shapes = []) (out : ComparisonOutcome shapes) :
    ComparisonsHonest h d p shapes out := by
  subst shapes
  trivial

end Points

section Occupied

variable (f : ReadFamily) (fs : ReadPlan)
  (h : PortHooks c O (ReadPlan.toPortPlan (f :: fs)))

set_option maxHeartbeats 600000 in
/-- Read back the entire protection draw, including its plan-dependent writer address
and folds, and the round coordinates from the same transcript. No checks are assumed. -/
theorem read_points
    (tr : OracleTranscript (configuredProtocolSpec (ReadPlan.toPortPlan (f :: fs))
      c.logKRam c.logT)) :
    let plan := ReadPlan.toPortPlan (f :: fs)
    let tail := (Generic.Transcript.split (comparisonsProtocolSpec (portComparisons plan))
      (fun _ => afterComparisonsProtocolSpec plan c.logKRam c.logT) tr.2).2
    let rounds := (Generic.Transcript.split (cubicCodec.sumcheckProtocolSpec (c.logKRam + c.logT))
      (fun _ => readValuesProtocolSpec plan) tail.2.2).1
    let u : ReadOutput c × PortOutput c plan :=
      ((readProtocol c O bits (f :: fs) h (r, target)).eval d tr).2.1
    u.1.p = r.p ∧ u.2.draws.2 = tail.1 ∧ u.1.γp = protectionCoefficient plan u.2.draws.2 ∧
      List.ofFn (Fin.append u.1.aRam u.1.r₄) = roundDraws (c.logKRam + c.logT) rounds ∧
      ComparisonsHonest h d u.1.p _ u.2.draws.1 := by
  intro plan tail rounds u
  have same : u = ((portProtocol c O bits plan h (r, fun _ => target.getD 0)).eval d tr).2.1 :=
    congrArg Prod.fst (read_eval c O bits (f :: fs) h r target d tr).1
  obtain ⟨bit, draws, coeff, point⟩ :=
    port_points c O bits r d h (fun _ => target.getD 0) tr
  have honest := empty_targets c O d h u.1.p (portComparisons plan)
    (portComparisons_toPortPlan (f :: fs)) u.2.draws.1
  rw [same] at honest ⊢
  exact ⟨bit, draws, coeff, point, honest⟩

/-- On an evaluated nonempty read the remaining output obligations are precisely the
independent origin constraint, the seven values and the endpoint vector. -/
theorem read_output_iff
    (tr : OracleTranscript (configuredProtocolSpec (ReadPlan.toPortPlan (f :: fs))
      c.logKRam c.logT)) :
    let plan := ReadPlan.toPortPlan (f :: fs)
    let u : ReadOutput c × PortOutput c plan :=
      ((readProtocol c O bits (f :: fs) h (r, target)).eval d tr).2.1
    (u, d) ∈ configuredOutputLanguage c O bits plan h ↔
      PortReadsDisjoint c h (bits d) d ∧
      u.1.values = portTrueValues c h (bits d) d r.p u.1.γp u.1.aRam u.1.r₄ ∧
      u.2.endpoints = portEndpoints c h d r.p u.2.draws u.1.aRam u.1.r₄ := by
  intro plan u
  obtain ⟨bit, _, coeff, _, honest⟩ := read_points c O bits r target d f fs h tr
  change PortOutputHolds c bits h u.1 u.2 d ↔ _
  have atBit : u.1.p = r.p := bit
  rw [← atBit]
  exact ⟨fun valid => ⟨valid.activeReads, valid.values, valid.endpoints⟩,
    fun ⟨disjoint, values, endpoints⟩ => ⟨disjoint, values, coeff, honest, endpoints⟩⟩

/-- The suffix may discharge the origin condition independently and pass just the opening
obligations down the tree. The input still includes every configured claim. -/
theorem checked_openings {P : List F128 → Prop} (carry : CarriesThroughRounds P)
    (disjoint : PortReadsDisjoint c h (bits d) d) :
    let plan := ReadPlan.toPortPlan (f :: fs)
    Checked (readProtocol c O bits (f :: fs) h (r, target)) d
      ((((r, fun _ => target.getD 0), d) ∈ configuredInputLanguage c O bits plan h) ∧ P [])
      (fun u e => e = d ∧
        u.1.values = portTrueValues c h (bits d) d r.p u.1.γp u.1.aRam u.1.r₄ ∧
        u.2.endpoints = portEndpoints c h d r.p u.2.draws u.1.aRam u.1.r₄ ∧
        P (List.ofFn (Fin.append u.1.aRam u.1.r₄)))
      (configuredRoundError plan c.logKRam c.logT) := by
  intro plan
  obtain ⟨tree⟩ := checked_read c O bits (f :: fs) h r target d carry
  refine ⟨tree.weaken (fun hn => hn) ?_⟩
  rintro tr ⟨checks, same, values, endpoints, side⟩
  exact ⟨checks, same, (read_output_iff c O bits r target d f fs h tr).mpr
    ⟨disjoint, values, endpoints⟩, side⟩

end Occupied

end BinaryJoltQed.Piop.Composition.Epoch1.EpochReadChecked
