import BinaryJoltQed.Piop.Composition.Proofs.Reduction.Prices
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.TransportedCycle

/-!
# Memory at transported cycle outputs

The selected RAM lanes, key inputs and store increment do not inspect a
registered cycle pointer. The live records used by memory are decoded from
the common placed sheets. The joint bytecode host itself is outside this result.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction Verifier Verifier.Transcript Router.Cycles Integer.Bridge
open Router.Slots.Virtual (VirtualOutput)
open Reduce.Cycles (TableView)
open Reduce.Ports.Epoch1 (Geometry)
open JoinHost (CrossingInput)
open Straddle (Family)
open private CycleResult.vacant from BinaryJoltQed.Piop.Composition.Defs.Reduction.FromMemory

variable {a : Admitted} {B : OracleBundle} {o : ConfiguredOracles a}
    {v : TableView a o.bundle} {p : Placement v} {h g : JoinHost a o}

-- A comparison projection only. Neither registration nor the memory record
-- decoder uses this placeholder.
private def eraseRoute (c : Join.CrossingGather B) : Join.CrossingGather B :=
  { c with pointer := fun _ => 0 }

private def eraseInput (c : CrossingInput B) : CrossingInput B :=
  { c with crossing := eraseRoute c.crossing }

private def eraseRoutes (xs : Crossings B) : Crossings B :=
  fun f => (xs f).map eraseInput

private theorem erase_entry {view : TableView a B} (placed : Placement view)
    (prog : Memory.Bytecode.NativeConfiguration a) (ρ σ : Family → ℕ → ℕ)
    {f : Family} (sel : Selection placed.frame f) :
    (sel.entry (Placed.fixed placed prog ρ)).toList.map eraseRoute =
      (sel.entry (Placed.fixed placed prog σ)).toList.map eraseRoute := by
  unfold Selection.entry
  cases sel.sample <;> rfl

private theorem erase_registration {view : TableView a B} (placed : Placement view)
    (prog : Memory.Bytecode.NativeConfiguration a) (e : Earlier placed.frame B a.logT)
    (xs : Selections placed.frame) (ρ σ : Family → ℕ → ℕ) :
    (register e (Placed.fixed placed prog ρ) xs).crossings.map eraseRoute =
      (register e (Placed.fixed placed prog σ) xs).crossings.map eraseRoute := by
  let entries := fun s : Sources B => (xs.load.entry s).toList ++ (xs.store.entry s).toList
  change (entries (Placed.fixed placed prog ρ)).map eraseRoute =
    (entries (Placed.fixed placed prog σ)).map eraseRoute
  unfold entries
  rw [List.map_append, List.map_append, erase_entry placed prog ρ σ xs.load,
    erase_entry placed prog ρ σ xs.store]

private def selectInputs (cs : List (Join.CrossingGather B)) (pairs : List (F128 × F128))
    (alpha : F128) (bit : Fin wordBits → F128) : Crossings B :=
  fun f => ((cs.zip pairs).map fun e =>
    (⟨e.1, e.2.1, e.2.2, alpha, bit⟩ : CrossingInput B)).find?
      (fun i => i.crossing.family == f)

-- Zip before selecting. This covers the singleton store, including a zero
-- weight, and does not require a claim about the length of a sent report.
private theorem erase_selection (cs : List (Join.CrossingGather B))
    (pairs : List (F128 × F128)) (alpha : F128) (bit : Fin wordBits → F128) :
    eraseRoutes (selectInputs cs pairs alpha bit) =
      selectInputs (cs.map eraseRoute) pairs alpha bit := by
  funext f
  induction cs generalizing pairs with
  | nil => rfl
  | cons c cs ih =>
    cases pairs with
    | nil => rfl
    | cons q qs =>
      cases test : c.family == f with
      | false =>
        simpa [eraseRoutes, selectInputs, List.find?_cons, eraseRoute, test] using ih qs
      | true =>
        simp [eraseRoutes, selectInputs, eraseInput, eraseRoute, test]

private theorem erase_sources (xs : Crossings B)
    (records : Family → B.Data → List Ports.Epoch1.CommittedRecord) :
    (eraseRoutes xs).sources records = xs.sources records := by
  unfold Crossings.sources
  refine congrArg (MemorySources.mk records) ?_
  funext f
  unfold eraseRoutes
  cases xs f <;> rfl

private theorem erase_increment (xs : Crossings B) :
    increment (eraseRoutes xs) = increment xs := by
  unfold increment eraseRoutes
  cases xs .store <;> rfl

private theorem last_alpha {n : ℕ} (l r : Join.Joined B n)
    (parts : l.map Prod.snd = r.map Prod.snd) :
    (l.getLast?.map fun pair => pair.2.alphas.headD 0) =
      (r.getLast?.map fun pair => pair.2.alphas.headD 0) := by
  have eq := congrArg (fun ps : List (VirtualOperands.Part F128) =>
    ps.getLast?.map fun part => part.alphas.headD 0) parts
  simpa only [List.getLast?_map, Option.map_map, Function.comp_def] using eq

private theorem same_alpha (x : h.Statement) (y : g.Statement)
    (len : h.registered.crossings.length = g.registered.crossings.length)
    (parts : (h.joined x).map Prod.snd = (g.joined y).map Prod.snd) :
    h.scalarAlpha x = g.scalarAlpha y := by
  have empty : h.registered.crossings.isEmpty = g.registered.crossings.isEmpty := by
    generalize h.registered.crossings = l at len ⊢
    generalize g.registered.crossings = r at len ⊢
    cases l <;> cases r
    · rfl
    · simp at len
    · simp at len
    · rfl
  unfold JoinHost.scalarAlpha
  rw [empty, last_alpha _ _ parts]

private theorem same_selection (s : CycleSource h p) (t : CycleSource g p)
    (y : CycleResult h s.links p) (z : CycleResult g t.links p)
    (hr : continuationReport s y = continuationReport t z)
    (cs : h.registered.crossings.map eraseRoute = g.registered.crossings.map eraseRoute)
    (alpha : h.scalarAlpha y.after.output.linked.statement =
      g.scalarAlpha z.after.output.linked.statement) :
    eraseRoutes (Crossings.fromRouter y.after) = eraseRoutes (Crossings.fromRouter z.after) := by
  let select := fun (ls : List (Join.CrossingGather o.bundle)) (b : F128)
      (r : ContinuationReport a) => selectInputs ls (r.betas.zip r.pushed) b r.batch.bitPoint
  change eraseRoutes (select h.registered.crossings
      (h.scalarAlpha y.after.output.linked.statement) (continuationReport s y)) =
    eraseRoutes (select g.registered.crossings
      (g.scalarAlpha z.after.output.linked.statement) (continuationReport t z))
  unfold select
  rw [erase_selection, erase_selection, cs, alpha, hr]

-- Unpack only the carried statement. The linked type varies with the slot
-- branch, even when both sides use the same phase.
private theorem carried {X Y : Type} {φ : Option LinkPhase} (out : X = Y)
    (l : LinkedStatement X φ) (r : LinkedStatement Y φ)
    (eq : (⟨_, l⟩ : Σ T : Type, T) = ⟨_, r⟩) :
    cast out l.statement = r.statement := by
  subst Y
  exact congrArg (fun q : LinkedStatement X φ => q.statement) (eq_of_heq (Sigma.mk.inj eq).2)

private theorem field_at (host : JoinHost a o) (y : host.Output)
    (empty : host.registered.gathers = [] → host.exit.fieldCount = 0)
    (i : Fin host.exit.fieldCount) :
    slotFields host y empty i =
      ((Join.prefixOf host.registered.gathers (host.slots y.linked.statement)).map
        (fun pre => pre.port i)).getD 0 := by
  unfold slotFields
  generalize host.slots y.linked.statement = x
  revert x
  revert empty
  generalize host.registered.gathers = gs
  cases gs with
  | nil =>
    intro zero _
    exact Fin.elim0 (Fin.cast (zero rfl) i)
  | cons => intro _ _; rfl

private theorem port_at {domain : Router.Slots.TraceDomain}
    {l r exit : VirtualOperands.ExitShape} (hl : l = exit) (hr : r = exit)
    (x : Option (VirtualOutput domain l)) (y : Option (VirtualOutput domain r))
    (eq : HEq x y) (i : Fin exit.fieldCount) :
    (x.map fun pre => pre.port
      (Fin.cast (congrArg VirtualOperands.ExitShape.fieldCount hl.symm) i)).getD 0 =
    (y.map fun pre => pre.port
      (Fin.cast (congrArg VirtualOperands.ExitShape.fieldCount hr.symm) i)).getD 0 := by
  subst l r
  rw [eq_of_heq eq]

private theorem same_fields {k : CycleKeys h} {j : CycleKeys g}
    (y : CycleResult h k p) (z : CycleResult g j p)
    (pre : HEq (Join.prefixOf h.registered.gathers (h.slots y.after.output.linked.statement))
      (Join.prefixOf g.registered.gathers (g.slots z.after.output.linked.statement))) :
    y.fields = z.fields := by
  funext i
  dsimp only [CycleResult.fields, Function.comp_apply]
  rw [field_at, field_at]
  exact port_at ((congrArg Join.Families.exitShape y.families).trans (cycleFamilies_exit _ _))
    ((congrArg Join.Families.exitShape z.families).trans (cycleFamilies_exit _ _)) _ _ pre i

-- Geometry casts on the key opening preserve its typed payload. The native
-- cells and link targets are taken from the joined output of this very result.
private def pack {X : Type} (x : X) : Σ T : Type, T := ⟨X, x⟩

private theorem pack_cast {X Y : Type} (e : X = Y) (x : X) :
    pack (cast e x) = pack x := by
  subst Y
  rfl

private theorem pack_inj {X : Type} {x y : X} (eq : pack x = pack y) : x = y :=
  eq_of_heq (Sigma.mk.inj eq).2

private def keyData {geo : Geometry} {adv : Bool} (k : KeyOutput geo adv) :=
  (pack k.links, pack k.values, pack k.cells)

private theorem key_inj {geo : Geometry} {adv : Bool} {x y : KeyOutput geo adv}
    (eq : keyData x = keyData y) : x = y := by
  cases x with
  | mk l u c =>
    cases y with
    | mk r w d =>
      change (pack l, pack u, pack c) = (pack r, pack w, pack d) at eq
      obtain ⟨links, rest⟩ := Prod.mk.inj eq
      obtain ⟨values, cells⟩ := Prod.mk.inj rest
      rw [pack_inj links, pack_inj values, pack_inj cells]

private def reportKeys (b : CycleReport a) := (b.links, b.cells, b.keys)

private theorem key_data (s : CycleSource h p) (y : CycleResult h s.links p) :
    keyData (s.keyOpenings y) = reportKeys (continuationReport s y).batch := by
  change keyData (s.keyOpenings y) = (pack y.after.output.linked.links,
    pack (h.cells y.after.output), pack ((keyBatch h s.links).crossing y.result))
  dsimp only [keyData, CycleSource.keyOpenings, keyOutput]
  rw [← y.same, pack_cast, pack_cast, pack_cast]

section Memory

variable {view : TableView a B} (placed : Placement view)
    (prog : Memory.Bytecode.NativeConfiguration a)

private abbrev Claims (Z : MemorySources B) :=
  MemoryClaims (geometry := portGeometry placed.frame) prog view Z

private abbrev PortInput := Reduce.Ports.Epoch1.Input (.ofPlaced placed.frame)

-- Factor the two clients of the indexed claims before eliminating the source
-- equality. This keeps the proof independent of either host's result type.
private def portInputs {adv : Bool} (keys : KeyOutput (.ofPlaced placed.frame) adv)
    (xs : Crossings B) (point : Fin a.logT → F128) {Z : MemorySources B}
    (c : Claims placed prog Z) : PortInput placed :=
  let read := Memory.Read.ConfiguredOutput.native
    (Epoch1.readPlan (portGeometry placed.frame)).toPortPlan c.read
  { shared := ⟨point ∘ Fin.cast placed.trace,
      read.r₄ ∘ Fin.cast placed.trace, c.value.r₅ ∘ Fin.cast placed.trace,
      read.aRam ∘ Fin.cast placed.ram, read.p⟩
    family := fun f =>
      match xs f, c.familyMemory f with
      | some entry, some m => keys.familyInput f entry m
      | _, _ => CycleResult.vacant _ f }

private theorem ports_erased {adv : Bool} (keys : KeyOutput (.ofPlaced placed.frame) adv)
    (xs : Crossings B) (point : Fin a.logT → F128) {Z : MemorySources B}
    (c : Claims placed prog Z) :
    portInputs placed prog keys (eraseRoutes xs) point c =
      portInputs placed prog keys xs point c := by
  unfold portInputs
  refine congrArg (Reduce.Ports.Epoch1.Input.mk _) ?_
  funext f
  unfold eraseRoutes
  cases xs f <;> cases c.familyMemory f <;> rfl

private def addressInput {adv : Bool} (keys : KeyOutput (.ofPlaced placed.frame) adv)
    (b : CycleReport a) {Z : MemorySources B} (c : Claims placed prog Z) :
    Memory.Bytecode.ConfiguredInput a prog (bytecodeOccupancy placed.frame) :=
  let router := b.base
  let read := Memory.Read.ConfiguredOutput.native
    (Epoch1.readPlan (portGeometry placed.frame)).toPortPlan c.read
  let value := c.value.values
  { base := {
      points := {
        x := b.slotPoint, r₃ := b.cyclePoint, r₄ := read.r₄,
        r₅ := c.value.r₅, aRam := read.aRam }
      claims := {
        imm := router.imm, fallThroughPC := router.fallThroughPC,
        pcPlusImm := router.pcPlusImm, pc := router.pc, nextPC := router.nextPC,
        variant := router.variant, shiftKind := router.shiftKind, accessKind := router.accessKind,
        keyKind := router.keyKind, branch := router.branch, rs1Ra := read.values.rs1Ra,
        rs2Ra := read.values.rs2Ra, rdWaRead := read.values.rdWa, rdWaWrite := value.rdWa,
        store := value.store } }
    adviceClaim := addedClaim _ b.advice
    straddleValue := addedClaim _ keys.cells.shared.code }

private theorem claims_congr {adv : Bool} (k k' : KeyOutput (.ofPlaced placed.frame) adv)
    (xs ys : Crossings B) (b b' : CycleReport a)
    (hk : keyData k = keyData k') (hx : eraseRoutes xs = eraseRoutes ys) (hb : b = b')
    {Z Z' : MemorySources B} (hz : Z = Z') (c : Claims placed prog Z) :
    let c' := cast (congrArg (Claims placed prog) hz) c
    portInputs placed prog k xs b.cyclePoint c = portInputs placed prog k' ys b'.cyclePoint c' ∧
      addressInput placed prog k b c = addressInput placed prog k' b' c' := by
  have keys := key_inj hk
  subst Z' k' b'
  refine ⟨?_, rfl⟩
  exact (ports_erased placed prog k xs b.cyclePoint c).symm.trans
    ((congrArg (fun ws => portInputs placed prog k ws b.cyclePoint c) hx).trans
      (ports_erased placed prog k ys b.cyclePoint c))

private theorem memory_congr {Z Z' : MemorySources B} (hz : Z = Z')
    (trace : B.Data → BitTable a) (u u' : Memory.Read.ReadSources (readConfig prog))
    (w w' : Fin (memoryExitShape (portGeometry placed.frame)).fieldCount → F128)
    (hu : u = u') (hw : w = w')
    (ps : Claims placed prog Z → PortInput placed)
    (pt : Claims placed prog Z' → PortInput placed)
    (hp : ∀ c, ps c = pt (cast (congrArg (Claims placed prog) hz) c))
    (K : (A : MemorySources B) → Claims placed prog A → PortInput placed → Batches B) :
    memory prog view Z placed trace u w (fun c => K Z c (ps c)) =
      memory prog view Z' placed trace u' w' (fun c => K Z' c (pt c)) := by
  subst Z' u' w'
  have same : ps = pt := funext hp
  rw [same]

end Memory

private theorem port_inputs_eq (s : CycleSource h p) (y : CycleResult h s.links p)
    (c : Claims p s.native ((Crossings.fromRouter y.after).sources s.records)) :
    y.ports s.records (native := s.native) c = portInputs p s.native (s.keyOpenings y)
      (Crossings.fromRouter y.after) (continuationReport s y).batch.cyclePoint c := by
  unfold CycleResult.ports portInputs
  refine congrArg (Reduce.Ports.Epoch1.Input.mk _) ?_
  funext f
  cases Crossings.fromRouter y.after f <;> cases c.familyMemory f <;> rfl

private theorem address_input_eq (s : CycleSource h p) (y : CycleResult h s.links p)
    (c : Claims p s.native ((Crossings.fromRouter y.after).sources s.records)) :
    s.bytecode y c = addressInput p s.native (s.keyOpenings y) (continuationReport s y).batch c := by
  rfl

-- The statement projected from the linked message suffices. No assumption
-- about the origin of this particular pair of cycle outputs is needed.
set_option maxHeartbeats 1200000 in
set_option maxRecDepth 16384 in
private theorem memory_inputs_of_report (p : Placement v)
    (prog : Memory.Bytecode.NativeConfiguration a)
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
    ∀ (y : CycleResult left s.links p) (z : CycleResult right t.links p),
      continuationReport s y = continuationReport t z →
      y.fields = z.fields ∧
      increment (Crossings.fromRouter y.after) = increment (Crossings.fromRouter z.after) ∧
      ∃ hz : (Crossings.fromRouter y.after).sources s.records =
          (Crossings.fromRouter z.after).sources t.records,
        ∀ c : Claims p prog ((Crossings.fromRouter y.after).sources s.records),
          let c' := cast (congrArg (Claims p prog) hz) c
          y.ports s.records (native := prog) c = z.ports t.records (native := prog) c' ∧
            s.bytecode y c = t.bytecode z c' := by
  intro l r moved left right s t y z hr
  obtain ⟨_, _, len, _, _, _, _, _, _, _, _, _, _, views⟩ :=
    register_observables p prog e xs ρ σ
  obtain ⟨_, out, keep⟩ := views ⟨a.logT⟩ (families p.frame).exitShape
  have linked := congrArg (fun q : ContinuationReport a => q.batch.linked) hr
  have input := carried (φ := (families p.frame).phase) out
    y.after.output.linked z.after.output.linked linked
  obtain ⟨_, prefixEq, _, partsEq, _⟩ := keep y.after.output.linked.statement
  have pre := prefixEq.trans (congrArg (fun x : right.Statement =>
    Join.prefixOf right.registered.gathers (right.slots x)) input)
  have joined := partsEq.trans (congrArg (fun x : right.Statement =>
    (right.joined x).map Prod.snd) input)
  have alpha := same_alpha (h := left) (g := right)
    y.after.output.linked.statement z.after.output.linked.statement len joined
  have entries := same_selection s t y z hr (erase_registration p prog e xs ρ σ) alpha
  have delta := (erase_increment (Crossings.fromRouter y.after)).symm.trans
    ((congrArg increment entries).trans (erase_increment (Crossings.fromRouter z.after)))
  have hz : (Crossings.fromRouter y.after).sources s.records =
      (Crossings.fromRouter z.after).sources t.records :=
    (erase_sources (Crossings.fromRouter y.after) s.records).symm.trans
      ((congrArg (fun cs : Crossings o.bundle => cs.sources s.records) entries).trans
        (erase_sources (Crossings.fromRouter z.after) t.records))
  refine ⟨same_fields y z (heq_of_eq pre), delta, hz, ?_⟩
  intro c c'
  have hb := congrArg (fun q : ContinuationReport a => q.batch) hr
  have hk := (key_data s y).trans ((congrArg reportKeys hb).trans (key_data t z).symm)
  have paired := claims_congr p prog (adv := (families p.frame).advice)
    (s.keyOpenings y) (t.keyOpenings z) (Crossings.fromRouter y.after)
    (Crossings.fromRouter z.after) (continuationReport s y).batch (continuationReport t z).batch
    hk entries hb hz c
  exact ⟨(port_inputs_eq s y c).trans (paired.1.trans (port_inputs_eq t z c').symm),
    (address_input_eq s y c).trans (paired.2.trans (address_input_eq t z c').symm)⟩

set_option maxRecDepth 32768 in
set_option maxHeartbeats 2000000 in
/-- Transport the actual slot and checked cycle evaluations through the memory
read and value batches. The caller may use any one continuation indexed by
the memory sources, claims and port input. The bytecode input and unscaled
store increment agree separately. The earlier provider (including any M
pointer) stays fixed. Failed checks need no special acceptance hypothesis.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify`,
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::delta_claim`,
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::MixedClaim::register_with`,
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::Straddles::bind`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::PortBatchInputs::new`,
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::from_upstream` -/
theorem transported_memory (p : Placement v) (prog : Memory.Bytecode.NativeConfiguration a)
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
    let spec := fun host : JoinHost a o =>
      Router.Slots.Virtual.configuredProtocolSpec host.exit host.registered.gathers
    let mc := MemoryClaims (geometry := portGeometry p.frame) prog v
    ∃ es : spec left = spec right,
      ∀ (i : Router.Slots.Input ⟨a.logT⟩) (d : o.bundle.Data) (ts : OracleTranscript (spec left)),
        let q := (Router.Slots.Virtual.configuredProtocol ⟨a.logT⟩ s.routing left.exit
          left.registered.gathers i).eval d ts
        let q' := (Router.Slots.Virtual.configuredProtocol ⟨a.logT⟩ t.routing right.exit
          right.registered.gathers i).eval d (cast (congrArg (fun w => OracleTranscript w) es) ts)
        ∃ ec : s.checkedSpec = t.checkedSpec, ∀ tc : OracleTranscript s.checkedSpec,
          let u := (s.run q.2.1).eval q.2.2 tc
          let w := (t.run q'.2.1).eval q'.2.2 (cast (congrArg (fun j => OracleTranscript j) ec) tc)
          let y := u.2.1
          let z := w.2.1
          let A := (Crossings.fromRouter y.after).sources s.records
          let A' := (Crossings.fromRouter z.after).sources t.records
          q.1 = q'.1 ∧ q.2.2 = q'.2.2 ∧ u.1 = w.1 ∧ u.2.2 = w.2.2 ∧
          continuationReport s y = continuationReport t z ∧
          y.fields = z.fields ∧ y.reads prog = z.reads prog ∧
          increment (Crossings.fromRouter y.after) = increment (Crossings.fromRouter z.after) ∧
          (∃ hz : A = A', ∀ c : mc A,
            let c' := cast (congrArg mc hz) c
            y.ports s.records (native := prog) c = z.ports t.records (native := prog) c' ∧
              s.bytecode y c = t.bytecode z c') ∧
          ∀ K : (Z : MemorySources o.bundle) → mc Z →
              Reduce.Ports.Epoch1.Input (.ofPlaced p.frame) → Batches o.bundle,
            s.withMemory y (K A) = t.withMemory z (K A') := by
  intro l r moved left right s t spec mc
  obtain ⟨es, _, slots⟩ := transported_cycle (o := o) p prog e xs ρ σ parts configuration
  refine ⟨es, ?_⟩
  intro i d ts q q'
  obtain ⟨checks, _, data, _, ec, cycles⟩ := slots i d ts
  refine ⟨ec, ?_⟩
  intro tc u w y z A A'
  obtain ⟨checked, returned, report, _, reads⟩ := cycles tc
  obtain ⟨fields, delta, hz, inputs⟩ :=
    memory_inputs_of_report (o := o) p prog e xs ρ σ parts configuration y z report
  refine ⟨checks, data, checked, returned, report, fields, reads prog, delta, ⟨hz, inputs⟩, ?_⟩
  intro K
  exact memory_congr p prog hz s.trace (y.reads prog) (z.reads prog) y.fields z.fields
    (reads prog) fields (y.ports s.records (native := prog)) (z.ports t.records (native := prog))
    (fun c => (inputs c).1) K

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
