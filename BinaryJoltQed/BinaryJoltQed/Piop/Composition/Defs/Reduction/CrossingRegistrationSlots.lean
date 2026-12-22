import BinaryJoltQed.Piop.Composition.Defs.Reduction.CrossingRegistration

/-!
# From crossing messages to the registered slot and cycle batches

The slot statement is the result of the actual slot batch. The cycle host uses the
registration constructed from the two optional samples and, on the M branch, the
coverage output. The native cycle members and their opening contract remain parameters.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction Verifier Verifier.Transcript Integer.Bridge Hosted Router.Cycles
open Spec.Epoch1 (PlacedHeader)
open Straddle (Family)
open Reduce.Cycles (TableView)
open Reduce.Ports (occupiedFamilies)
open Router.Slots.Virtual (ConfiguredOutput RoutedGather)

variable {bundle : OracleBundle} {frame : PlacedHeader} {family : Family} {logT : ℕ}

/-- Map a sample to its two slot products without changing occupancy. -/
def Selection.entry (s : Selection frame family) (sources : Sources bundle) :=
  s.sample.map fun sample => sample.gather sources

theorem Selection.dimension (s : Selection frame family) (sources : Sources bundle) :
    (s.entry sources).map (·.table.logRecords) =
      if (portGeometry frame).occupied family then some (frame.logRecords family) else none := by
  rw [← s.present]
  unfold entry
  cases s.sample <;> rfl

theorem Selection.kind (s : Selection frame family) (sources : Sources bundle) :
    ∀ c ∈ s.entry sources, c.family = family := by
  unfold entry
  cases s.sample <;> simp [Option.mem_def, Sample.gather]

theorem Selection.order (s : Selection frame family) (sources : Sources bundle) :
    (s.entry sources).toList.map (·.family) =
      if (portGeometry frame).occupied family then [family] else [] := by
  rw [← s.present]
  unfold entry
  cases s.sample <;> rfl

theorem Selection.geometry (s : Selection frame family) (sources : Sources bundle) :
    ∀ c ∈ (s.entry sources).toList, c.shape.census = frame.census c.family ∧
      c.shape.ranks = frame.ranks c.family ∧ c.table.logRecords = frame.logRecords c.family := by
  unfold entry
  cases s.sample <;> simp [Sample.gather, shape, Join.CrossingGather.table]

/-- The only earlier provider on the RV64IM path is M. -/
structure Earlier (frame : PlacedHeader) (bundle : OracleBundle) (logT : ℕ) where
  provider : Option (Join.Provider bundle logT)
  present : provider.isSome = frame.placement.integer.isSome
  kind : ∀ p ∈ provider, ∃ plan, p.kind = .integer plan

abbrev families (frame : PlacedHeader) :=
  cycleFamilies (portGeometry frame) frame.placement.integer.isSome

/-- Construct the registration itself. A caller cannot substitute a gather or choose
a different response when constructing the cycle host. -/
def register (earlier : Earlier frame bundle logT) (sources : Sources bundle)
    (samples : Selections frame) : Join.Registered bundle logT (families frame) where
  integer := earlier.provider
  integer_present := earlier.present
  integer_kind := earlier.kind
  products := []
  products_kind := rfl
  bigint := none
  bigint_kind := rfl
  fixed := by simp
  bigint_classes := by simp
  hash := []
  hash_length := rfl
  load := samples.load.entry sources
  store := samples.store.entry sources
  load_records := samples.load.dimension sources
  store_records := samples.store.dimension sources
  load_kind := samples.load.kind sources
  store_kind := samples.store.kind sources
  hash_offTrace := by simp

/-- Registration preserves the placed census and dimensions, including a store alone. -/
theorem layout (earlier : Earlier frame bundle logT) (sources : Sources bundle)
    (samples : Selections frame) :
    registrationLayout (.ofPlaced frame) (register earlier sources samples).crossings := by
  constructor
  · change ((samples.load.entry sources).toList ++ (samples.store.entry sources).toList).map
      (·.family) = occupiedFamilies (portGeometry frame)
    rw [List.map_append, samples.load.order, samples.store.order]
    cases hl : (portGeometry frame).occupied .load <;>
      cases hs : (portGeometry frame).occupied .store <;>
      simp [occupiedFamilies, List.filter_cons, hl, hs]
  · intro c hc
    change c ∈ (samples.load.entry sources).toList ++ (samples.store.entry sources).toList at hc
    rcases List.mem_append.mp hc with h | h
    · exact samples.load.geometry sources c h
    · exact samples.store.geometry sources c h

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}

abbrev SlotResult (admitted : Admitted) (frame : PlacedHeader)
    (gathers : List (RoutedGather bundle)) :=
  ConfiguredOutput ⟨admitted.logT⟩ (families frame).exitShape gathers

/-- The native router sees the point and folds of the slot result. -/
def inputOf (admitted : Admitted) (frame : PlacedHeader) (gathers : List (RoutedGather bundle))
    (output : SlotResult admitted frame gathers) :=
  Join.cycleInput admitted (Join.slotOutput (exit := (families frame).exitShape) gathers output)

/-- The remaining components of the existing cycle host interface, specialized to
a slot result as statement. The caller supplies neither a registration nor a slot binding. -/
structure CycleParts {admitted : Admitted} (oracles : ConfiguredOracles admitted)
    (frame : PlacedHeader) (gathers : List (RoutedGather oracles.bundle)) where
  native : NativeConfiguration admitted oracles (SlotResult admitted frame gathers)
    (families frame).phase
  contract : ({ native with view := inputOf admitted frame gathers } :
    NativeConfiguration admitted oracles (SlotResult admitted frame gathers)
      (families frame).phase).OutputContract
  wire : native.batch.Opening = NativeCells (families frame).advice
    (families frame).load.isSome (families frame).store.isSome (families frame).exit
  ports : PortLinks admitted oracles.bundle
    (LinkedStatement (SlotResult admitted frame gathers) (families frame).phase)
    (portFlagsOf (families frame).phase) (portClassesOf (families frame).phase)
    (flavoursOf (families frame)) (incOwnedOf (families frame).load.isSome (families frame).phase)
  straddles : StraddleLinks admitted oracles.bundle
    (LinkedStatement (SlotResult admitted frame gathers) (families frame).phase)
    (families frame).load.isSome (families frame).store.isSome

section Host

variable (earlier : Earlier frame oracles.bundle admitted.logT)
    (sources : Sources oracles.bundle) (samples : Selections frame)
    (parts : CycleParts oracles frame (register earlier sources samples).gathers)

/-- Construct the host with the sampled registration and the identity slot projection. -/
def cycleHost : JoinHost admitted oracles where
  families := families frame
  Statement := SlotResult admitted frame (register earlier sources samples).gathers
  native :=
    { parts.native with view := inputOf admitted frame (register earlier sources samples).gathers }
  ports := parts.ports
  straddles := parts.straddles
  registered := register earlier sources samples
  slots := id
  sharedInput _ := rfl
  nativeWire := parts.wire
  productCountTables := Fin.elim0

/-- The slot output itself is the next statement, including any pending split. -/
def binding : SlotBinding (cycleHost earlier sources samples parts) where
  statement := id
  keeps _ := rfl

end Host

section WithoutM

variable {view : TableView admitted oracles.bundle} (placed : Placement view)
    (absent : placed.frame.placement.integer.isSome = false)
    (native : Memory.Bytecode.NativeConfiguration admitted)
    (configuration : native.configuration = placed.frame.registration.configuration)
    (access : Openings.ColumnAccess view)

def noM (placed : Placement view) (absent : placed.frame.placement.integer.isSome = false) :
    Earlier placed.frame oracles.bundle admitted.logT :=
  ⟨none, absent.symm, by simp⟩

/-- Specialize the checked cycle batch to the actual registration with no M provider. -/
def withoutM (sources : Sources oracles.bundle) (samples : Selections placed.frame)
    (parts : CycleParts oracles placed.frame
      (register (noM (oracles := oracles) placed absent) sources samples).gathers)
    (input : Router.Slots.Input ⟨admitted.logT⟩) : Batches oracles.bundle :=
  let first := noM (oracles := oracles) placed absent
  let host := cycleHost first sources samples parts
  let source : CycleSource host placed :=
    ⟨parts.contract, native, configuration, rfl, layout first sources samples⟩
  source.withSlots (binding first sources samples parts) input (source.noIntegerScript absent access)

/-- Compute the outer witness from the placed rows before sampling any crossing.
The slot routing uses these same projections in `CycleSource.routed`. -/
def outerWitness (data : oracles.bundle.Data) : Fin 448 → Fin (2 ^ admitted.logT) → F128 :=
  let rows := fun family => (placed.frame.decodeTable (placed.witness data) family).live
  let trace : BitTable admitted := fun cycle column =>
    placed.witness data ⟨0, Nat.two_pow_pos _⟩
      (Fin.cast (congrArg (2 ^ ·) placed.trace.symm) cycle) column
  let routes := Router.Slots.canonicalRoutes native.configuration admitted.widths
    admitted.lowestAddress.toBitVec ((portGeometry placed.frame).occupied .load)
  Constraints.Run.Epoch1.routedWitness admitted.widths (fieldTable trace)
    (rows .load ++ rows .store) native.pub routes

/-- Bind the zero-claim outer batch to registration and then to the existing slot-to-opening
script. The schedule obligation concerns only the suffix after successful registration. -/
def fromOuter (sources : Sources oracles.bundle)
    (build : ∀ samples : Selections placed.frame, CycleParts oracles placed.frame
      (register (noM (oracles := oracles) placed absent) sources samples).gathers)
    (tail : OracleProtocolSpec)
    (follows : ∀ samples input,
      (withoutM placed absent native configuration access sources samples (build samples) input).Follows
        tail) :
    Script oracles.bundle .empty Unit
      (PFunctor.FreeM.append (OracleProtocolSpec.challenge (Fin (6 + admitted.logT) → F128)
        (hostProtocolSpec (outerShape admitted.logT) [])) fun _ => bothSpec placed.frame tail) :=
  let outer : Script oracles.bundle oracles.bundle (HostOutput (outerShape admitted.logT) [])
      (OracleProtocolSpec.challenge (Fin (6 + admitted.logT) → F128)
        (hostProtocolSpec (outerShape admitted.logT) [])) :=
    Choreo.challenge (Fin (6 + admitted.logT) → F128) fun tau =>
      hostProtocol (routedPart (bundle := oracles.bundle) (outerWitness placed native) tau)
        (shapes := []) noMembers ![0]
  outer.bind fun output =>
    both placed sources (Batches.discard oracles.bundle ()) fun samples =>
      let input := slotInput (domain := ⟨admitted.logT⟩) (shapes := []) output
      (withoutM placed absent native configuration access sources samples (build samples) input).run
        tail (follows samples input)

end WithoutM

section WithM

variable {bridge : BridgeView bundle} {placed : Placement (committedTable bridge)}
    (front : IntegerLayout placed) (pointer : ℕ → ℕ)

abbrev Coverage (bridge : BridgeView bundle) :=
  CoverageOutput bridge.logRecords bridge.sourceCount bridge.registration.endpointCount

/-- M registers first, using the membership point, coefficients and values of the
preceding coverage batch. -/
def fromM (coverage : Coverage bridge) : Earlier placed.frame bundle bridge.logT where
  provider := some (mProvider bridge
    (gatherWeight bridge.registration bridge.live coverage.membershipPoint coverage.coefficients)
    coverage.gatherValues pointer)
  present := (congrArg Option.isSome front.selected).symm
  kind := by
    intro p hp
    obtain rfl := Option.some.inj (Option.mem_def.mp hp)
    exact ⟨Integer.Bridge.readPlan bridge, rfl⟩

/-- The bridge and the placed cycle batch use the same configured program and
reservation flags. Neither condition involves a transcript value. -/
structure BridgeShape {bundle : OracleBundle} {bridge : BridgeView bundle}
    (placed : Placement (committedTable bridge)) : Prop where
  configuration : bridge.bytecode.configuration = placed.frame.registration.configuration
  load : bridge.straddleLoad = (families placed.frame).load.isSome
  store : bridge.straddleStore = (families placed.frame).store.isSome

/-- M's input and the suffix both use this very coverage response. -/
def withM (fit : BridgeShape placed) (certificate : PointerCertificateView bridge)
    (access : FrontAccess front) (sources : Sources bundle) (coverage : Coverage bridge)
    (samples : Selections placed.frame)
    (parts : CycleParts (cycleOracles bridge) placed.frame
      (register (fromM front pointer coverage) sources samples).gathers) : Batches bundle :=
  let first := fromM front pointer coverage
  let m : MJoin bridge :=
    { toJoinHost := cycleHost (oracles := cycleOracles bridge) first sources samples parts
      coverage := coverage
      pointer := pointer
      integer_eq := rfl
      straddle_eq := ⟨fit.load, fit.store⟩ }
  let integer : IntegerSource m placed :=
    ⟨parts.contract, fit.configuration, rfl, layout first sources samples⟩
  let slots := binding (oracles := cycleOracles bridge) first sources samples parts
  IntegerSource.fromSlots m integer slots certificate front access

/-- After the joint outer output has fixed the endpoints, run coverage, both crossing
registrations and the registered slot-to-opening script in order. -/
def fromCoverage (fit : BridgeShape placed) (certificate : PointerCertificateView bridge)
    (access : FrontAccess front) (sources : Sources bundle)
    (build : ∀ (coverage : Coverage bridge) (samples : Selections placed.frame),
      CycleParts (cycleOracles bridge) placed.frame
        (register (fromM front pointer coverage) sources samples).gathers)
    (tail : OracleProtocolSpec)
    (follows : ∀ coverage samples,
      (withM front pointer fit certificate access sources coverage samples
        (build coverage samples)).Follows tail) :
    Script bundle .empty Unit
      (PFunctor.FreeM.append (coverageProtocolSpec bridge.logRecords bridge.registration.endpointCount)
        fun _ => bothSpec placed.frame tail) :=
  (coverageProtocol bridge bridge.registration.endpointValues).bind fun coverage =>
    both placed sources (Batches.discard bundle ()) fun samples =>
      (withM front pointer fit certificate access sources coverage samples
        (build coverage samples)).run tail (follows coverage samples)

end WithM

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
