import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Sparse.Cycles
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.RouteTransport

/-!
# Checked cycles at transported slot outputs

One placement and builder determine both hosts. The transcript supplies the link
targets and openings, including the joined reports. The verification argument
uses the public claims and terminals even when the pending split fails. It does
not identify the polynomials used to produce the messages.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction PFunctor Sumcheck Verifier Verifier.Transcript
open Router.Cycles Integer.Bridge
open Choreo (VerifierCheck)
open Reduce.Cycles (TableView)
open Straddle (Family)
open Spec.Epoch1 (PlacedHeader)
open private Configured.LinkProof.same_rounds from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Sparse.Cycles

variable {a : Admitted} {B : OracleBundle} {o : ConfiguredOracles a}
    {phase : Option LinkPhase} {S : Type}

/-- Retain each payload with its type, without choosing a new wire representation. -/
private def typed {X : Type} (x : X) : Σ T : Type, T := ⟨X, x⟩

/-- The reported cycle fields used by the continuation. The point in the message
and the point obtained through the native projection are both retained. -/
structure CycleReport (a : Admitted) where
  linked : Σ T : Type, T
  links : Σ T : Type, T
  point : Fin a.logT → F128
  slotPoint : Fin 17 → F128
  cyclePoint : Fin a.logT → F128
  bitPoint : Fin wordBits → F128
  base : Verifier.Stages.Router.Cycles.Values
  nativeOpening : Σ T : Type, T
  portOpening : Σ T : Type, T
  keys : Σ T : Type, T
  values : List F128
  cells : Σ T : Type, T
  advice : F128
  flags : F128

/-- A projected evaluation includes the dependent transcript domain. -/
private structure Evaluation (B : OracleBundle) (Z : Type 1) where
  spec : OracleProtocolSpec
  read : B.Data → OracleTranscript spec → List VerifierCheck × Z × B.Data

private def projectResult {X D : Type} {Z : Type 1} (f : X → Z)
    (y : List VerifierCheck × X × D) : List VerifierCheck × Z × D :=
  (y.1, f y.2.1, y.2.2)

private def projectEval {p : OracleProtocolSpec} {X : Type} {Z : Type 1}
    (script : Choreo .oracle (.base B) B Unit Unit X p) (f : X → Z) :
    Evaluation B Z :=
  ⟨p, fun d t => projectResult f (script.eval d t)⟩

private def linkedAt (x : S) : (φ : Option LinkPhase) → LinkData φ → LinkedStatement S φ
  | none, _ => x
  | some _, d => LinkedInput.mk x d.1 d.2

private theorem linked_statement (x : S) (d : LinkData phase) :
    (linkedAt x phase d).statement = x := by cases phase <;> rfl

-- Exactly the batch fields inspected at a fixed statement, for every link message.
private structure Plan (a : Admitted) (φ : Option LinkPhase) where
  n : ℕ
  lead : Fin n
  Opening : Type
  claims : LinkData φ → Fin n → F128
  terminal : LinkData φ → (Fin a.logT → F128) → Opening → Fin n → F128
  report : LinkData φ → (Fin a.logT → F128) → Opening → CycleReport a

private def plan (b : NativeBatch a o S phase) (x : S) (f : b.Out → CycleReport a) :
    Plan a phase where
  n := b.count
  lead := b.firstRouter a none
  Opening := b.Opening
  claims l := b.claim (linkedAt x phase l)
  terminal l := b.terminal (linkedAt x phase l)
  report l p v := f (b.output (linkedAt x phase l) p v)

-- An arbitrary common member family suffices to evaluate the verifier's rounds.
private def common (a : Admitted) (B : OracleBundle) (n : ℕ) : Fin n → CycleMember a B :=
  fun _ => Join.joinCycleMember a ([] : Join.Joined B a.logT)

private def coreRead (v : Plan a phase) (fits members : Bool) (l : LinkData phase)
    (d : B.Data) (tr : OracleTranscript (configuredCoreSpec a.logT v.n v.Opening)) :
    List VerifierCheck × CycleReport a × B.Data :=
  let rounds := quinticCodec.sumcheckProtocolSpec a.logT
  let last := OracleProtocolSpec.message v.Opening fun _ => OracleProtocolSpec.done
  let head := Generic.Transcript.split (Batching.combineClaimsProtocolSpec (Fin v.n → F128))
    (fun _ => FreeM.append rounds fun _ => last) tr
  let w := head.1.1
  let tail := Generic.Transcript.split rounds (fun _ => last) head.2
  let opening := tail.2.1
  let s := Summand.sumOf fun i => (common a B v.n i).toSummand
  let result := (s.sumcheckWith ![0,1] quinticCodec a.logT Unit
    (w ⬝ᵥ v.claims l, w, fun _ => FixedCycleCoordinates.initial a)).eval (fun _ => d) tail.1
  let point := FixedCycleCoordinates.toPoint (result.2.1.2.2 v.lead)
  (result.1 ++ [⟨"ProofShape: bigint coverage tail", decide (fits = true)⟩,
    ⟨"router.cycles:ports: a port link needs inc_link and Advice(r_3)", decide (members = true)⟩,
    ⟨"router cycles", decide (result.2.1.1 =
      ∑ k, result.2.1.2.1 k * v.terminal l point opening k)⟩],
    v.report l point opening, result.2.2 v.lead)

-- Use the very same pieces for the script's append and the reader's split.
-- The second specification is constant even when the first path is dependent.
private theorem cutTranscript (u v : OracleProtocolSpec)
    (tr : OracleTranscript (FreeM.append u fun _ => v)) :
    ∃ (left : OracleTranscript u) (right : OracleTranscript v),
      tr = Generic.Transcript.append u (fun _ => v) left right ∧
      Generic.Transcript.split u (fun _ => v) tr = ⟨left, right⟩ := by
  let pieces := Generic.Transcript.split u (fun _ => v) tr
  exact ⟨pieces.1, pieces.2, (Generic.Transcript.append_split u (fun _ => v) tr).symm, rfl⟩

private theorem resultParts {X D : Type} (r : List VerifierCheck × X × D) :
    ∃ cs x d, r = (cs, x, d) :=
  ⟨r.1, r.2.1, r.2.2, rfl⟩

-- Reduce the two binds with a concrete transcript. Keep the loop result abstract
-- while projecting the opening and selecting the lead oracle.
set_option maxHeartbeats 1200000 in
private theorem core_at (b : MemberBatch a B S) (lead : Fin b.count) (x : S)
    (fits members : Bool) (d : B.Data) (w : Fin b.count → F128)
    (body : OracleTranscript (quinticCodec.sumcheckProtocolSpec a.logT))
    (opening : b.Opening) :
    let rounds := quinticCodec.sumcheckProtocolSpec a.logT
    let last := OracleProtocolSpec.message b.Opening fun _ => OracleProtocolSpec.done
    let tr : OracleTranscript (configuredCoreSpec a.logT b.count b.Opening) :=
      Generic.Transcript.append (Batching.combineClaimsProtocolSpec (Fin b.count → F128))
        (fun _ => FreeM.append rounds fun _ => last) ⟨w, ⟨⟩⟩
        (Generic.Transcript.append rounds (fun _ => last) body ⟨opening, ⟨⟩⟩)
    let s := Summand.sumOf fun i => (common a B b.count i).toSummand
    let result := (s.sumcheckWith ![0,1] quinticCodec a.logT Unit
      (w ⬝ᵥ b.claim x, w, fun _ => FixedCycleCoordinates.initial a)).eval (fun _ => d) body
    let point := FixedCycleCoordinates.toPoint (result.2.1.2.2 lead)
    (checkedCore a b lead fits members x).eval d tr =
      (result.1 ++ [⟨"ProofShape: bigint coverage tail", decide (fits = true)⟩,
        ⟨"router.cycles:ports: a port link needs inc_link and Advice(r_3)", decide (members = true)⟩,
        ⟨"router cycles", decide (result.2.1.1 =
          ∑ k, result.2.1.2.1 k * b.terminal x point opening k)⟩],
        b.output x point opening, result.2.2 lead) := by
  intro rounds last tr s result point
  have run := Configured.LinkProof.same_rounds (b.member x) (common a B b.count) a.logT
    (w ⬝ᵥ b.claim x) w (fun _ => FixedCycleCoordinates.initial a) (fun _ => d) body
  obtain ⟨cs, ⟨val, coeff, fixed⟩, tables, eq⟩ := resultParts result
  have actual := run.trans eq
  unfold point
  rw [eq]
  unfold tr checkedCore
  erw [Choreo.eval_bind, Batching.eval_combineClaims]
  dsimp only [CoreDefinitions.independentGenerator]
  erw [Choreo.eval_bind, Choreo.eval_mapBundle, actual]
  rfl

set_option maxHeartbeats 1200000 in
private theorem core_read (b : NativeBatch a o S phase) (x : S) (f : b.Out → CycleReport a)
    (fits members : Bool) (l : LinkData phase) (d : o.bundle.Data)
    (tr : OracleTranscript (configuredCoreSpec a.logT b.count b.Opening)) :
    (projectEval (checkedCore a b.toMemberBatch (b.firstRouter a none) fits members
      (linkedAt x phase l)) f).read d tr =
      coreRead (B := o.bundle) (plan b x f) fits members l d tr := by
  let batching := Batching.combineClaimsProtocolSpec (Fin b.count → F128)
  let rounds := quinticCodec.sumcheckProtocolSpec a.logT
  let last := OracleProtocolSpec.message b.Opening fun _ => OracleProtocolSpec.done
  let rest := FreeM.append rounds fun _ => last
  obtain ⟨⟨w, ⟨⟩⟩, restTr, first, head⟩ := cutTranscript batching rest tr
  obtain ⟨body, ⟨values, ⟨⟩⟩, second, tail⟩ := cutTranscript rounds last restTr
  conv_lhs => rw [first, second]
  conv_rhs =>
    dsimp only [coreRead, plan]
    erw [head]
    dsimp only
    erw [tail]
  exact congrArg (projectResult f) (core_at b.toMemberBatch (b.firstRouter a none)
    (linkedAt x phase l) fits members d w body values)

private def protocolRead (B : OracleBundle) (fits members : Bool) :
    (φ : Option LinkPhase) → Plan a φ → Evaluation B (CycleReport a)
  | none, v =>
    ⟨configuredCoreSpec a.logT v.n v.Opening, coreRead (B := B) v fits members ()⟩
  | some φ, v =>
    ⟨configuredProtocolSpec a.logT (some φ) v.n v.Opening, fun d tr =>
      let t := Generic.Transcript.split (linkPhaseSpec φ)
        (fun _ => configuredCoreSpec a.logT v.n v.Opening) tr
      coreRead (B := B) v fits members (t.1.1, t.1.2.1) d t.2⟩

set_option maxHeartbeats 800000 in
private theorem protocol_read (c : NativeConfiguration a o S phase) (x : S)
    (f : c.batch.Out → CycleReport a) (fits members : Bool) :
    projectEval (checkedProtocol a fits members phase c none x) f =
      protocolRead o.bundle fits members phase (plan c.batch x f) := by
  cases phase with
  | none =>
    refine congrArg (Evaluation.mk (B := o.bundle) (Z := CycleReport a)
      (configuredCoreSpec a.logT c.batch.count c.batch.Opening)) ?_
    funext d tr
    exact core_read c.batch x f fits members () d tr
  | some φ =>
    refine congrArg (Evaluation.mk (B := o.bundle) (Z := CycleReport a)
      (configuredProtocolSpec a.logT (some φ) c.batch.count c.batch.Opening)) ?_
    funext d tr
    let rest := configuredCoreSpec a.logT c.batch.count c.batch.Opening
    obtain ⟨⟨draws, targets, ⟨⟩⟩, body, whole, pieces⟩ :=
      cutTranscript (linkPhaseSpec φ) rest tr
    conv_rhs => erw [pieces]
    conv_lhs =>
      rw [whole]
      dsimp only [checkedProtocol, Choreo.withInputOracles]
      erw [Choreo.eval_bind]
      dsimp only [linkPhase, Choreo.eval, Choreo.withInputOracles]
    exact core_read c.batch x f fits members (draws, targets) d body

variable {h : JoinHost a o} {v : TableView a o.bundle} {p : Placement v}

private def fieldsOf (h : JoinHost a o) (l : LinkedStatement h.Statement h.phase)
    (point : Fin a.logT → F128) (native : h.native.batch.Opening) (port : h.ports.Opening)
    (keys : StraddleOpening h.load h.store) (values : List F128) : CycleReport a :=
  let output := h.native.batch.output l point native
  ⟨typed l, typed l.links, point, h.native.batch.outputSlotPoint output,
    h.native.batch.outputCyclePoint output, Hosted.prefixHead wordBits
      (h.native.batch.outputSlotPoint output), (h.values native).base,
    typed native, typed port, typed keys, values,
    typed (h.values native), (h.values native).adviceValue, ∑ i, h.ports.flagCount port i⟩

/-- Read the native, port and key cells and the ordered joined values from this output. -/
private def cycleReport (h : JoinHost a o) (b : KeyBatch h) (r : b.batch.Out) : CycleReport a :=
  let y := b.joinOutput r
  fieldsOf h y.linked y.point y.nativeOpening y.portOpening (b.crossing r) (List.ofFn y.values)

private def keyPlan (h : JoinHost a o) (x : h.Statement) (b : KeyBatch h) :=
  plan b.batch x (cycleReport h b)

-- Expose the joined width as a parameter before comparing opening types. The
-- two remaining join parameters are scalar functions of public reports.
private def wirePlan (h : JoinHost a o) (k : CycleKeys h) (x : h.Statement)
    (joins : Bool) (width : ℕ) (claim : LinkData h.phase → F128)
    (terminal : LinkData h.phase → List F128 → List F128 → F128) : Plan a h.phase :=
  if joins then
    let n := h.native.batch.count + (h.ports.count + 1)
    let size := (straddleFamilies h.load h.store).length
    { n := n + size
      lead := ⟨0, Nat.lt_of_lt_of_le (by decide : 0 < 5)
        ((h.native.batch.routers_le.trans (Nat.le_add_right _ (h.ports.count + 1))).trans
          (Nat.le_add_right _ size))⟩
      Opening := (h.native.batch.Opening × h.ports.Opening × (Fin width → F128)) ×
        StraddleOpening h.load h.store
      claims := fun d =>
        let l := linkedAt x h.phase d
        Fin.append (Fin.append (h.native.batch.claim l)
          (Fin.append (h.ports.claim l) ![claim d])) (k.claim l)
      terminal := fun d point msg =>
        let l := linkedAt x h.phase d
        let opening := msg.1
        Fin.append (Fin.append (h.native.batch.terminal l point opening.1)
          (Fin.append (h.portLinks.terminal l point opening.1 opening.2.1)
            ![terminal d (h.values opening.1).expanded (List.ofFn opening.2.2)]))
          (k.terminal l msg.2)
      report := fun d point msg =>
        fieldsOf h (linkedAt x h.phase d) point msg.1.1 msg.1.2.1 msg.2 (List.ofFn msg.1.2.2) }
  else
    plan (attachKeyLinks h.portBatch k) x fun y =>
      fieldsOf h y.1.linked y.1.point y.1.nativeOpening y.1.portOpening y.2.2.2
        (List.ofFn fun _ : Fin width => 0)

private theorem key_plan (h : JoinHost a o) (k : CycleKeys h) (x : h.Statement) :
    keyPlan h x (keyBatch h k) =
      wirePlan h k x h.registered.joins h.registered.outputCount
        (fun _ => Join.claimValue (h.joined x))
        (fun _ native => Join.terminalFrom native (h.joined x)) := by
  let js := fun d : LinkData h.phase => h.joined (linkedAt x h.phase d).statement
  have keep : js = fun _ => h.joined x := by
    funext d
    exact congrArg h.joined (linked_statement x d)
  have step : keyPlan h x (keyBatch h k) =
      wirePlan h k x h.registered.joins h.registered.outputCount
        (fun d => Join.claimValue (js d)) (fun d native => Join.terminalFrom native (js d)) := by
    unfold keyBatch wirePlan
    split <;> rfl
  rw [keep] at step
  exact step

-- Equality here compares schedules as well as their typed evaluators.
private def withSplit (pending : Bool) (e : Evaluation B (CycleReport a)) :
    Evaluation B (CycleReport a) :=
  ⟨FreeM.append e.spec fun _ => OracleProtocolSpec.done, fun d tr =>
    let t := Generic.Transcript.split e.spec (fun _ => OracleProtocolSpec.done) tr
    let y := e.read d t.1
    (⟨"ProofShape: pending split", decide (pending = true)⟩ :: (y.1 ++ []), y.2)⟩

private def checkedRead (s : CycleSource h p) (x : h.Statement) :=
  projectEval (h.runWith s.checkedBatch x) (cycleReport h (keyBatch h s.links))

set_option maxHeartbeats 1200000 in
private theorem checked_read (s : CycleSource h p) (x : h.Statement) :
    checkedRead s x =
      withSplit (h.registered.splits (h.slots x))
        (protocolRead o.bundle h.registered.bigintFits h.membersOpen h.phase
          (wirePlan h s.links x h.registered.joins h.registered.outputCount
            (fun _ => Join.claimValue (h.joined x))
            (fun _ native => Join.terminalFrom native (h.joined x)))) := by
  rw [← key_plan]
  let c := s.checkedBatch.toNativeConfiguration
  let f := cycleReport h (keyBatch h s.links)
  have step := protocol_read c x f h.registered.bigintFits h.membersOpen
  change checkedRead s x = withSplit _
    (protocolRead o.bundle _ _ _ (plan c.batch x f))
  rw [← step]
  let spec := configuredProtocolSpec a.logT h.phase c.batch.count c.batch.Opening
  refine congrArg (Evaluation.mk (B := o.bundle) (Z := CycleReport a)
    (FreeM.append spec fun _ => OracleProtocolSpec.done)) ?_
  funext d tr
  obtain ⟨body, ⟨⟩, whole, pieces⟩ := cutTranscript spec OracleProtocolSpec.done tr
  obtain ⟨cs, y, next, result⟩ := resultParts
    ((checkedProtocol a h.registered.bigintFits h.membersOpen h.phase c none x).eval d body)
  conv_rhs =>
    erw [pieces]
    dsimp only [projectEval]
    erw [result]
  conv_lhs =>
    rw [whole]
    dsimp only [JoinHost.runWith]
    erw [Choreo.eval_check, Choreo.eval_bind]
    dsimp only
    erw [result]
  rfl

-- Keep the dependent widths and opening types together. Neither the registered
-- providers nor the functions for computing honest openings occur in these fields.
private structure WireInputs (a : Admitted) where
  phase : Option LinkPhase
  members : Bool
  n : ℕ
  nonempty : 0 < n
  m : ℕ
  k : ℕ
  Native : Type
  Port : Type
  Key : Type
  nativeClaim : LinkData phase → Fin n → F128
  portClaim : LinkData phase → Fin m → F128
  keyClaim : LinkData phase → Fin k → F128
  nativeTerm : LinkData phase → (Fin a.logT → F128) → Native → Fin n → F128
  portTerm : LinkData phase → (Fin a.logT → F128) → Native → Port → Fin m → F128
  keyTerm : LinkData phase → Key → Fin k → F128
  expanded : Native → List F128
  report : LinkData phase → (Fin a.logT → F128) → Native → Port → Key → List F128 → CycleReport a

private def wireInputs (h : JoinHost a o) (k : CycleKeys h) (x : h.Statement) :
    WireInputs a where
  phase := h.phase
  members := h.membersOpen
  n := h.native.batch.count
  nonempty := Nat.lt_of_lt_of_le (by decide : 0 < 5) h.native.batch.routers_le
  m := h.ports.count
  k := (straddleFamilies h.load h.store).length
  Native := h.native.batch.Opening
  Port := h.ports.Opening
  Key := StraddleOpening h.load h.store
  nativeClaim d := h.native.batch.claim (linkedAt x h.phase d)
  portClaim d := h.ports.claim (linkedAt x h.phase d)
  keyClaim d i := k.claim (linkedAt x h.phase d) i
  nativeTerm d := h.native.batch.terminal (linkedAt x h.phase d)
  portTerm d point native port i :=
    h.portLinks.terminal (linkedAt x h.phase d) point native port i
  keyTerm d opening i := k.terminal (linkedAt x h.phase d) opening i
  expanded v := (h.values v).expanded
  report d point native port keys values :=
    fieldsOf h (linkedAt x h.phase d) point native port keys values

-- Factor each branch once for an abstract host, before transporting its inputs.
private def assembleWire (w : WireInputs a) (joins : Bool) (width : ℕ)
    (claim : F128) (term : List F128 → List F128 → F128) : Plan a w.phase :=
  if joins then
    { n := w.n + (w.m + 1) + w.k
      lead := ⟨0, Nat.lt_of_lt_of_le w.nonempty
        ((Nat.le_add_right w.n (w.m + 1)).trans (Nat.le_add_right _ w.k))⟩
      Opening := (w.Native × w.Port × (Fin width → F128)) × w.Key
      claims := fun d => Fin.append (Fin.append (w.nativeClaim d)
        (Fin.append (w.portClaim d) ![claim])) (w.keyClaim d)
      terminal := fun d point z => Fin.append (Fin.append (w.nativeTerm d point z.1.1)
        (Fin.append (w.portTerm d point z.1.1 z.1.2.1)
          ![term (w.expanded z.1.1) (List.ofFn z.1.2.2)])) (w.keyTerm d z.2)
      report := fun d point z => w.report d point z.1.1 z.1.2.1 z.2 (List.ofFn z.1.2.2) }
  else
    { n := w.n + w.m + w.k
      lead := ⟨0, Nat.lt_of_lt_of_le w.nonempty
        ((Nat.le_add_right w.n w.m).trans (Nat.le_add_right _ w.k))⟩
      Opening := (w.Native × w.Port) × w.Key
      claims := fun d => Fin.append (Fin.append (w.nativeClaim d) (w.portClaim d)) (w.keyClaim d)
      terminal := fun d point z => Fin.append (Fin.append (w.nativeTerm d point z.1.1)
        (w.portTerm d point z.1.1 z.1.2)) (w.keyTerm d z.2)
      report := fun d point z => w.report d point z.1.1 z.1.2 z.2
        (List.ofFn fun _ : Fin width => 0) }

set_option maxHeartbeats 800000 in
private theorem wire_factor (h : JoinHost a o) (k : CycleKeys h) (x : h.Statement)
    (joins : Bool) (width : ℕ) (claim : F128) (term : List F128 → List F128 → F128) :
    wirePlan h k x joins width (fun _ => claim) (fun _ => term) =
      assembleWire (wireInputs h k x) joins width claim term := by
  cases joins <;> rfl

set_option maxHeartbeats 1600000 in
set_option maxRecDepth 16384 in
private theorem common_inputs {g : JoinHost a o} (s : CycleSource h p) (t : CycleSource g p)
    (x : h.Statement) (y : g.Statement) (fam : h.families = g.families)
    (stmt : h.Statement = g.Statement) (input : HEq x y)
    (native : HEq h.native g.native) (ports : HEq h.ports g.ports) :
    wireInputs h s.links x = wireInputs g t.links y := by
  cases h with
  | mk f X u w r reg slots shared wire tables =>
    cases g with
    | mk f' X' u' w' r' reg' slots' shared' wire' tables' =>
      change f = f' at fam
      change X = X' at stmt
      subst f' X'
      change HEq u u' at native
      change HEq w w' at ports
      have hu : u = u' := eq_of_heq native
      have hw : w = w' := eq_of_heq ports
      have hy : x = y := eq_of_heq input
      subst u' w' y
      dsimp only [wireInputs, JoinHost.membersOpen, JoinHost.phase, JoinHost.load,
        JoinHost.store, JoinHost.advicePresent, fieldsOf, JoinHost.portLinks,
        JoinHost.portCells, JoinHost.values, JoinHost.nativeCells, KeyLinks.terminal,
        CycleSource.links]

set_option maxHeartbeats 1600000 in
set_option maxRecDepth 16384 in
private theorem common_wire {g : JoinHost a o} (s : CycleSource h p) (t : CycleSource g p)
    (x : h.Statement) (y : g.Statement) (fam : h.families = g.families)
    (stmt : h.Statement = g.Statement) (input : HEq x y)
    (native : HEq h.native g.native) (ports : HEq h.ports g.ports)
    (fits joins : Bool) (width : ℕ) (claim : F128) (term : List F128 → List F128 → F128) :
    protocolRead o.bundle fits h.membersOpen h.phase
      (wirePlan h s.links x joins width (fun _ => claim) (fun _ => term)) =
    protocolRead o.bundle fits g.membersOpen g.phase
      (wirePlan g t.links y joins width (fun _ => claim) (fun _ => term)) := by
  have same := common_inputs s t x y fam stmt input native ports
  have left := congrArg (protocolRead (a := a) o.bundle fits h.membersOpen h.phase)
    (wire_factor h s.links x joins width claim term)
  have right := congrArg (protocolRead (a := a) o.bundle fits g.membersOpen g.phase)
    (wire_factor g t.links y joins width claim term)
  have middle := congrArg (fun w : WireInputs a =>
    protocolRead o.bundle fits w.members w.phase (assembleWire w joins width claim term)) same
  exact left.trans (middle.trans right.symm)

set_option maxHeartbeats 1600000 in
set_option maxRecDepth 16384 in
private theorem common_checked {g : JoinHost a o} (s : CycleSource h p) (t : CycleSource g p)
    (x : h.Statement) (y : g.Statement) (fam : h.families = g.families)
    (stmt : h.Statement = g.Statement) (input : HEq x y)
    (native : HEq h.native g.native) (ports : HEq h.ports g.ports)
    (fits : h.registered.bigintFits = g.registered.bigintFits)
    (joins : h.registered.joins = g.registered.joins)
    (width : h.registered.outputCount = g.registered.outputCount)
    (pending : h.registered.splits (h.slots x) = g.registered.splits (g.slots y))
    (claim : Join.claimValue (h.joined x) = Join.claimValue (g.joined y))
    (terminal : ∀ n z, Join.terminalFrom n (h.joined x) z =
      Join.terminalFrom n (g.joined y) z) :
    checkedRead s x = checkedRead t y := by
  rw [checked_read, checked_read, pending, fits, joins, width, claim]
  have terms : (fun (_ : LinkData h.phase) n => Join.terminalFrom n (h.joined x)) =
      fun _ n => Join.terminalFrom n (g.joined y) :=
    funext fun _ => funext fun n => funext (terminal n)
  rw [terms]
  exact congrArg (withSplit (g.registered.splits (g.slots y)))
    (common_wire s t x y fam stmt input native ports g.registered.bigintFits
      g.registered.joins g.registered.outputCount (Join.claimValue (g.joined y))
      (fun n => Join.terminalFrom n (g.joined y)))

/-- Fields at the boundary of the memory continuation. The crossing weights are
the reported entries in the joined vector, before multiplying by the fresh draws. -/
structure ContinuationReport (a : Admitted) where
  batch : CycleReport a
  betas : List F128
  pushed : List F128
  bigint : Option (BigintPrepared a.logT)
  outcome : Σ T : Type, T

def continuationReport (s : CycleSource h p) (r : CycleResult h s.links p) :
    ContinuationReport a :=
  let y := r.after.output
  let keys := (keyBatch h s.links).crossing r.result
  ⟨fieldsOf h y.linked y.point y.nativeOpening y.portOpening keys (List.ofFn y.values),
    List.ofFn r.after.betas, h.registered.crossingWeights (List.ofFn y.values),
    r.after.bigint, typed r.after.outcome⟩

-- On this lane the bigint and product stages have empty scripts. Keep the
-- draw and the check, even when an earlier check already failed.
private abbrev postSpec (n : ℕ) :=
  FreeM.append (drawSpec n) fun _ => OracleProtocolSpec.done

private def finishRead (n : ℕ) (integer : Bool) (weights : List F128 → List F128)
    (e : Evaluation B (CycleReport a)) : Evaluation B (ContinuationReport a) :=
  let tail := FreeM.append (postSpec n) fun _ => OracleProtocolSpec.done
  ⟨FreeM.append e.spec fun _ => tail, fun d tr =>
    let batch := Generic.Transcript.split e.spec (fun _ => tail) tr
    let post := Generic.Transcript.split (postSpec n) (fun _ => OracleProtocolSpec.done) batch.2
    let draw := Generic.Transcript.split (drawSpec n) (fun _ => OracleProtocolSpec.done) post.1
    let result := e.read d batch.1
    let r := result.2.1
    let bs := (drawVector B n ()).eval result.2.2 draw.1
    let ok := decide (integer = true ∨ r.flags + 0 + ([] : List F128).sum = r.advice)
    let checks := bs.1 ++ [⟨"router.cycles: advice coverage without M", ok⟩]
    (result.1 ++ (checks ++ []),
      ⟨r, List.ofFn bs.2.1, weights r.values, none, typed ()⟩, bs.2.2)⟩

-- Isolate the two script binds before specializing the optional post-batch stages.
set_option maxHeartbeats 1200000 in
private theorem run_at (s : CycleSource h p) (x : h.Statement) (d : o.bundle.Data)
    (body : OracleTranscript (h.runSpec s.checkedBatch)) (post : OracleTranscript h.afterBatchSpec) :
    let tail := FreeM.append h.afterBatchSpec fun _ => OracleProtocolSpec.done
    let tr := Generic.Transcript.append (h.runSpec s.checkedBatch) (fun _ => tail) body
      (Generic.Transcript.append h.afterBatchSpec (fun _ => OracleProtocolSpec.done) post ⟨⟩)
    let batch := (h.runWith s.checkedBatch x).eval d body
    let y := (keyBatch h s.links).toBatch.result batch.2.1
    let r := (h.afterBatch y).eval batch.2.2 post
    let z := cycleReport h (keyBatch h s.links) batch.2.1
    projectResult (continuationReport s) ((s.run x).eval d tr) =
      (batch.1 ++ (r.1 ++ []), ⟨z, List.ofFn r.2.1.betas, h.registered.crossingWeights z.values,
        r.2.1.bigint, typed r.2.1.outcome⟩, r.2.2) := by
  intro tail tr batch y r z
  obtain ⟨cs, checked, mid, first⟩ := resultParts batch
  obtain ⟨checks, after, next, second⟩ := resultParts r
  conv_rhs =>
    rw [second]
    dsimp only [z]
    rw [first]
  unfold r y at second
  rw [first] at second
  unfold batch at first
  unfold tr CycleSource.run
  erw [Choreo.eval_bind, first]
  dsimp only
  erw [Choreo.eval_bind, second]
  rfl

set_option maxRecDepth 16384 in
set_option maxHeartbeats 1600000 in
private theorem run_read (s : CycleSource h p) (x : h.Statement)
    (prod : h.registered.products = []) (big : h.registered.bigint = none) :
    projectEval (s.run x) (continuationReport s) =
      finishRead h.families.crossingCount h.registered.integer.isSome
        h.registered.crossingWeights (checkedRead s x) := by
  rcases h with ⟨fam, X, native, ports, straddles, reg, slots, shared, wire, tables⟩
  rcases reg with ⟨m, present, kind, products, kinds, bigint, _, _, _, _, _, _, _, _, _, _, _, _⟩
  change products = [] at prod
  change bigint = none at big
  subst products bigint
  let n := fam.crossingCount
  let tail := FreeM.append (postSpec n) fun _ => OracleProtocolSpec.done
  let spec := (checkedRead s x).spec
  refine congrArg (Evaluation.mk (B := o.bundle) (Z := ContinuationReport a)
    (FreeM.append spec fun _ => tail)) ?_
  funext d tr
  obtain ⟨body, t, whole, batch⟩ := cutTranscript spec tail tr
  obtain ⟨post, ⟨⟩, outer, inner⟩ := cutTranscript (postSpec n) OracleProtocolSpec.done t
  obtain ⟨draw, ⟨⟩, path, pieces⟩ := cutTranscript (drawSpec n) OracleProtocolSpec.done post
  conv_rhs =>
    erw [batch]
    dsimp only
    erw [inner]
    dsimp only
    erw [pieces]
  conv_lhs =>
    rw [whole, outer]
    erw [run_at s x d body post]
    rw [path]
    dsimp only [JoinHost.afterBatch]
    erw [Choreo.eval_bind]
  rfl

private theorem compare_reads {Z : Type 1} (l r : Evaluation B Z) (same : l = r)
    (d e : B.Data) (data : d = e) :
    ∃ spec : l.spec = r.spec, ∀ tr : OracleTranscript l.spec,
      let x := l.read d tr
      let y := r.read e (cast (congrArg (fun t => OracleTranscript t) spec) tr)
      x.1 = y.1 ∧ x.2.2 = y.2.2 ∧ x.2.1 = y.2.1 := by
  subst r e
  exact ⟨rfl, fun _ => ⟨rfl, rfl, rfl⟩⟩

private def memoryReads (prog : Memory.Bytecode.NativeConfiguration a) (r : ContinuationReport a) :
    Memory.Read.ReadSources (readConfig prog) :=
  let b := r.batch
  ⟨b.slotPoint, b.cyclePoint, b.base.rs1, b.base.rs2, b.base.rdPre, b.base.ramRead⟩

/-- The complete cycle transcript includes the crossing draws after the shared
opening. No acceptance hypothesis is imposed on either evaluation. -/
def RunAgreement {g : JoinHost a o} (s : CycleSource h p) (t : CycleSource g p)
    (x : h.Statement) (y : g.Statement) (d e : o.bundle.Data) : Prop :=
  let spec := fun (host : JoinHost a o) (keys : CycleKeys host) =>
    FreeM.append (host.runSpec (keyBatch host keys).toBatch) fun _ =>
      FreeM.append host.afterBatchSpec fun _ => OracleProtocolSpec.done
  ∃ same : spec h s.links = spec g t.links, ∀ tr : OracleTranscript (spec h s.links),
    let l := (s.run x).eval d tr
    let r := (t.run y).eval e (cast (congrArg (fun z => OracleTranscript z) same) tr)
    l.1 = r.1 ∧ l.2.2 = r.2.2 ∧
      continuationReport s l.2.1 = continuationReport t r.2.1 ∧
      h.cyclePoint l.2.1.after.output = g.cyclePoint r.2.1.after.output ∧
      ∀ prog : Memory.Bytecode.NativeConfiguration a, l.2.1.reads prog = r.2.1.reads prog

private theorem cast_input {X Y : Type} (same : X = Y) (x : X) (y : Y)
    (eq : cast same x = y) : HEq x y := by
  subst Y
  exact heq_of_eq eq

set_option maxHeartbeats 1200000 in
private theorem common_run {g : JoinHost a o} (s : CycleSource h p) (t : CycleSource g p)
    (x : h.Statement) (y : g.Statement) (d e : o.bundle.Data) (data : d = e)
    (prod : h.registered.products = []) (prod' : g.registered.products = [])
    (big : h.registered.bigint = none) (big' : g.registered.bigint = none)
    (count : h.families.crossingCount = g.families.crossingCount)
    (integer : h.registered.integer = g.registered.integer)
    (length : h.registered.crossings.length = g.registered.crossings.length)
    (checked : checkedRead s x = checkedRead t y) : RunAgreement s t x y d e := by
  have weights : h.registered.crossingWeights = g.registered.crossingWeights := by
    funext values
    simp only [Join.Registered.crossingWeights, integer, prod, prod', big, big', length]
  have run : projectEval (s.run x) (continuationReport s) =
      projectEval (t.run y) (continuationReport t) := by
    rw [run_read s x prod big, run_read t y prod' big', checked, count, integer, weights]
  obtain ⟨spec, eq⟩ := compare_reads _ _ run d e data
  refine ⟨spec, ?_⟩
  intro tr l r
  obtain ⟨checks, returned, report⟩ := eq tr
  refine ⟨checks, returned, report, ?_, ?_⟩
  · exact congrArg (fun z : ContinuationReport a => z.batch.cyclePoint) report
  · exact fun prog => congrArg (memoryReads prog) report

/-- Actual slot checks, returned data and cycle observations for one typed
slot transcript followed by any typed cycle transcript. -/
def SlotCycleAgreement {g : JoinHost a o} (frame : PlacedHeader)
    (l r : Join.Registered o.bundle a.logT (families frame))
    (s : CycleSource h p) (t : CycleSource g p)
    (left : SlotResult a frame l.gathers → h.Statement)
    (right : SlotResult a frame r.gathers → g.Statement) : Prop :=
  let exit := (families frame).exitShape
  ∃ (spec : Router.Slots.Virtual.configuredProtocolSpec exit l.gathers =
      Router.Slots.Virtual.configuredProtocolSpec exit r.gathers)
    (out : SlotResult a frame l.gathers = SlotResult a frame r.gathers),
    ∀ (input : Router.Slots.Input ⟨a.logT⟩) (data : o.bundle.Data)
      (tr : OracleTranscript (Router.Slots.Virtual.configuredProtocolSpec exit l.gathers)),
      let u := (Router.Slots.Virtual.configuredProtocol ⟨a.logT⟩ s.routing exit
        l.gathers input).eval data tr
      let w := (Router.Slots.Virtual.configuredProtocol ⟨a.logT⟩ t.routing exit
        r.gathers input).eval data (cast (congrArg (fun z => OracleTranscript z) spec) tr)
      u.1 = w.1 ∧ cast out u.2.1 = w.2.1 ∧ u.2.2 = w.2.2 ∧
        SlotProjections a frame l r u.2.1 w.2.1 ∧
        RunAgreement s t (left u.2.1) (right w.2.1) u.2.2 w.2.2

set_option maxRecDepth 32768 in
set_option maxHeartbeats 2000000 in
/-- One builder at the fixed placement, earlier provider (including the M pointer)
and checked selections suffices for any two crossing routes. The slot evaluation
supplies both the statement and the data to the checked run, with or without a
prefix, including reserved families with no live rows. Equality covers the ordered
checks and reported continuation fields. It stops before memory and the suffix.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`,
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::CycleGather::expected_final_claim`,
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::Straddles::bind` -/
theorem transported_cycle (p : Placement v) (prog : Memory.Bytecode.NativeConfiguration a)
    (e : Earlier p.frame o.bundle a.logT) (xs : Selections p.frame)
    (ρ σ : Family → ℕ → ℕ)
    (parts : CycleParts o p.frame (register e (Placed.fixed p prog ρ) xs).gathers)
    (configuration : prog.configuration = p.frame.registration.configuration) :
    let l := Placed.fixed p prog ρ
    let r := Placed.fixed p prog σ
    let moved := transportParts (oracles := o) p prog e xs ρ σ parts
    let left := cycleHost (oracles := o) e l xs parts
    let right := cycleHost (oracles := o) e r xs moved
    let s : CycleSource left p := ⟨parts.contract, prog, configuration, rfl, layout e l xs⟩
    let t : CycleSource right p := ⟨moved.contract, prog, configuration, rfl, layout e r xs⟩
    SlotCycleAgreement p.frame (register e l xs) (register e r xs) s t
      (binding e l xs parts).statement (binding e r xs moved).statement := by
  intro l r moved left right s t
  obtain ⟨_, native, ports, _, _, spec, out, run⟩ :=
    transported_slots (oracles := o) p prog e xs ρ σ parts configuration
  obtain ⟨_, _, len, _, _, _, _, joins, width, _⟩ := register_observables p prog e xs ρ σ
  refine ⟨spec, out, ?_⟩
  intro input data tr u w
  obtain ⟨checks, eq, returned, projections⟩ := run input data tr
  refine ⟨checks, eq, returned, projections, ?_⟩
  have same := common_checked s t u.2.1 w.2.1 rfl out (cast_input out u.2.1 w.2.1 eq)
    native ports rfl joins width projections.splits projections.claim projections.terminal
  exact common_run s t u.2.1 w.2.1 u.2.2 w.2.2 returned rfl rfl rfl rfl rfl rfl len same

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
