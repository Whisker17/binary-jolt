import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CheckedOuter
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ReservedPath
import BinaryJoltQed.Piop.Ports.Proofs.Run.Selected.PublicRun
import BinaryJoltQed.Piop.Ports.Proofs.Run.Selected.Reserved

/-!
# Reserved M registration, checked cycles and replay on one commitment

The M sources fix a nonempty slot prefix even with no live ranks. One schedule
serves every coverage draw and crossing response. On successful registration
the cycle result carries the original datum into record preparation and replay.
The replay identities are separate obligations on that datum.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration.IntegerHost

open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript Router.Cycles
open Integer.Bridge Ledger Ledger.Epoch1
open Choreo (VerifierCheck)
open Reduce.Ports (occupiedFamilies)
open Integer (IntegerEquationsHold packedAuxiliary)
open Integer.Records (mLayout_residualBounded)
open Straddle (LinkCycle linkCycleOf TableKeyLinkAt ValueReads ValueHolds CoverageHolds)
open Constraints.Run (FinalRowHalts laneRow)
open Constraints.Run.Epoch1 (decodedReservedReplay_of_checks integerRanks_of_placed stepsOfSheets
  OutputsAgree ProtectionHolds LaneRowsHold laneBase scanPairs)
open Protocol (laneParts)
open Protocol.Tables (PublicRows logKRam ofBool)
open Rv64i (Window)
open Spec (ramWindow)
open Spec.Epoch1 (DecodedExecution Header PlacedHeader PublicRun publicRun_of_selected
  selectedPlacement)
open Spec.ProgramCheck (Listing checkEpochOne epochOnePublic)
open VCVio.Algorithms.Keccak (sha3Digest256)
open private Constraints.Run.Epoch1.initial_eq_baseSailInit from
  BinaryJoltQed.Piop.Ports.Proofs.Run.Selected.PublicRun
open private Constraints.Run.Epoch1.bridgeLength from
  BinaryJoltQed.Piop.Ports.Proofs.Run.CapacityReplay
open private Constraints.Run.Epoch1.placedCells from
  BinaryJoltQed.Piop.Ports.Proofs.Run.PhysicalReplay
open private IntegerLayout.rankDimensions from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.PointerSpans
open private Integer.Bridge.mProducts from BinaryJoltQed.Piop.Integer.Bridge.Proofs.Statements.Join
open private readBoth both_checks from BinaryJoltQed.Piop.Composition.Proofs.Reduction.OuterRegistration
open private coreMoves postMoves from BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule
open private integerMoves from BinaryJoltQed.Piop.Composition.Proofs.Reduction.IntegerSchedule
open private passed cycleCut rejected stages at_cycle local_cut two_lists from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.OuterCycles
open private cycle_data from BinaryJoltQed.Piop.Composition.Proofs.Reduction.CheckedOuter

variable {bundle : OracleBundle} {bridge : BridgeView bundle}
  {placed : Placement (committedTable bridge)}

/-- The scalar provider contributes one output per occupied crossing family. -/
private theorem scalar_outputs (n : ℕ) (lo st : Option (Join.CrossingGather bundle)) :
    ((Join.crossingScalar (logT := n) lo st).toList.map Join.Provider.outputCount).sum =
      (lo.toList ++ st.toList).length := by
  cases lo <;> cases st <;> rfl

/-- The registered M provider contributes one pushed weight per source and one
value per read. Its Advice source forces the nonempty slot protocol. -/
private theorem provider_sizes (front : IntegerLayout placed) (pointer : ℕ → ℕ)
    (cov : Coverage bridge) (s : Sources bundle) (samples : Selections placed.frame) :
    let first := fromM front pointer cov
    let reg := register first s samples
    Router.Slots.Virtual.configuredProtocolSpec (families placed.frame).exitShape reg.gathers =
      Router.Slots.Virtual.batchProtocolSpec (families placed.frame).exitShape ∧
    reg.outputCount = bridge.sourceCount + (Integer.Bridge.readPlan bridge).length +
      (occupiedFamilies (portGeometry placed.frame)).length := by
  intro first reg
  let weights := gatherWeight bridge.registration bridge.live cov.membershipPoint cov.coefficients
  let provider := mProvider bridge weights cov.gatherValues pointer
  have count : provider.gathers.length = bridge.sourceCount := by
    simp only [provider, mProvider, mGathers, List.length_ofFn]
  have size : provider.outputCount = bridge.sourceCount + (Integer.Bridge.readPlan bridge).length := by
    change ((mGathers bridge weights cov.gatherValues pointer).flatMap Join.traceProducts).length +
      (Integer.Bridge.readPlan bridge).length = _
    rw [Integer.Bridge.mProducts, List.length_ofFn]
  have crossings : reg.crossings.length = (occupiedFamilies (portGeometry placed.frame)).length := by
    have h := congrArg List.length (layout first s samples).1
    rw [List.length_map] at h
    exact h
  constructor
  · have nonempty : reg.gathers ≠ [] := by
      have order := gather_order s first samples
      change reg.gathers = (provider.gathers ++ []) ++ _ at order
      intro empty
      rw [empty] at order
      have zero := (List.append_eq_nil_iff.mp (List.append_eq_nil_iff.mp order.symm).1).1
      have positive : 0 < bridge.sourceCount :=
        Nat.lt_of_le_of_lt (Nat.zero_le _) bridge.registration.adviceSource.isLt
      exact positive.ne ((congrArg List.length zero).symm.trans count)
    cases h : reg.gathers with
    | nil => exact (nonempty h).elim
    | cons => rfl
  · change ((provider :: reg.scalar.toList).map Join.Provider.outputCount).sum = _
    rw [List.map_cons, List.sum_cons, size, Join.Registered.scalar, scalar_outputs]
    exact congrArg ((bridge.sourceCount + (Integer.Bridge.readPlan bridge).length) + ·) crossings

set_option maxHeartbeats 1600000 in
/-- The opening type is determined before the two coverage challenges and
the crossing responses. The datum witnesses the sparse report dimensions. -/
private theorem common_tail (front : IntegerLayout placed) (fit : BridgeShape placed)
    (pointer : ℕ → ℕ) (route : Straddle.Family → ℕ → ℕ)
    (certificate : PointerCertificateView bridge) (access : FrontAccess front) :
    let s := Placed.fixed placed bridge.bytecode route
    ∃ tail : Moves, ∀ (_data : bundle.Data) (cov : Coverage bridge) (samples : Selections placed.frame),
      (withM front pointer fit certificate access s cov samples
        (parts front pointer route cov samples)).Follows tail.spec := by
  intro s
  let fs := families placed.frame
  let outputs := bridge.sourceCount + (Integer.Bridge.readPlan bridge).length +
    (occupiedFamilies (portGeometry placed.frame)).length
  let slots := Moves.batch (Router.Slots.Virtual.batchProtocolSpec fs.exitShape)
  let cycles := (coreMoves bridge.logT fs true outputs).followedBy ((postMoves fs).followedBy .done)
  let suffix := integerMoves bridge.admitted placed.frame front.reservation
    front.front.stage.plan.layout front.front.stage.levels.nonterminalCount
  refine ⟨slots.followedBy (cycles.followedBy suffix), ?_⟩
  intro data cov samples
  let first := fromM front pointer cov
  let pieces := parts front pointer route cov samples
  let host := cycleHost (oracles := cycleOracles bridge) first s samples pieces
  let m : MJoin bridge := ⟨host, cov, pointer, rfl, ⟨fit.load, fit.store⟩⟩
  let integer : IntegerSource m placed :=
    ⟨pieces.contract, fit.configuration, rfl, layout first s samples⟩
  obtain ⟨slotSpec, size⟩ := provider_sizes front pointer cov s samples
  have cycleSpec : integer.checked.checkedSpec = cycles.spec := by
    have width : host.registered.outputCount = outputs := size
    exact congrArg (fun n =>
      ((coreMoves bridge.logT fs true n).followedBy ((postMoves fs).followedBy .done)).spec) width
  refine Batches.follows_step (first := slots) (later := cycles.followedBy suffix) slotSpec
    fun _ => Batches.follows_step (first := cycles) (later := suffix) cycleSpec ?_
  exact (integer_schedule_of_data front data fit pointer route cov samples certificate access).1

/-- The fixed public route needs agreement only on decoded live ranks. The
unregistered padding positions make no contribution to any pushed weight. -/
private theorem live_pointers (front : IntegerLayout placed) (data : bundle.Data)
    (pointer : ℕ → ℕ) (hot : bridge.pointer.OneHot bridge.live data) :
    let rs := placed.frame.decodeInteger (placed.witness data)
    rs.length = bridge.live ∧
      ((∀ i : Fin rs.length, pointer i.val = (rs.get i).cycle) →
        PointersAgree bridge data pointer) := by
  intro rs
  obtain ⟨time, depth, counts, ranks, digits⟩ := IntegerLayout.rankDimensions front
  have size : rs.length = bridge.live :=
    Constraints.Run.Epoch1.bridgeLength placed.frame (placed.witness data)
      (congrArg Option.isSome front.selected) bridge counts
  have reads := integerRanks_of_placed placed.frame (placed.witness data) front.selected
    bridge data time depth (Constraints.Run.Epoch1.placedCells placed data) counts ranks digits
    hot front.pointer_spans_suffix
  refine ⟨size, ?_⟩
  intro route rank live
  let i : Fin rs.length := ⟨rank.val, live.trans_eq size.symm⟩
  obtain ⟨cycle, _, found, points, _⟩ := reads.2.1 i rank rfl
  exact ⟨cycle, found.trans (route i).symm, points⟩

/-- The two M challenges preserve the input, including on a failed load or store. -/
private theorem registration_checks (front : IntegerLayout placed) (fit : BridgeShape placed)
    (pointer : ℕ → ℕ) (route : Straddle.Family → ℕ → ℕ)
    (certificate : PointerCertificateView bridge) (access : FrontAccess front)
    (tail : OracleProtocolSpec) (data : bundle.Data)
    (point : Fin bridge.logRecords → F128)
    (coeffs : Fin (bridge.registration.endpointCount + 2) → F128)
    (packet : OracleTranscript (bothSpec placed.frame tail)) :
    let s := Placed.fixed placed bridge.bytecode route
    let build := parts front pointer route
    let pre := coverageProtocolSpec bridge.logRecords bridge.registration.endpointCount
    let tr := Generic.Transcript.append pre (fun _ => bothSpec placed.frame tail)
      (⟨point, coeffs, ⟨⟩⟩ : OracleTranscript pre) packet
    let cov : Coverage bridge := ⟨point, coeffs,
      gatherValue bridge.registration bridge.live point coeffs bridge.registration.endpointValues⟩
    ∀ h : ∀ c xs, (withM front pointer fit certificate access s c xs (build c xs)).Follows tail,
      ((fromCoverage front pointer fit certificate access s build tail h).eval data tr).1 =
        (readBoth placed.frame tail packet).toOption.elim
          [(⟨"misaligned value identity", false⟩ : VerifierCheck)]
          (fun path => (((withM front pointer fit certificate access s cov path.1
            (build cov path.1)).run tail (h cov path.1)).eval data path.2).1) := by
  intro s build pre tr cov h
  unfold fromCoverage tr
  rw [Choreo.eval_bind]
  exact both_checks placed s (fun xs => (withM front pointer fit certificate access s cov xs
    (build cov xs)).run tail (h cov xs)) data packet

/-- Restrict the cycle ledger to the prefix actually reached by the slot checks. -/
private theorem prefix_price {spec : OracleProtocolSpec} (phase : PhaseMap spec)
    (tc : OracleTranscript spec) (sh : ReplayShape) (n k batch total stop : ℕ)
    (ok reached : Bool) (paid : List Ledger.Epoch1.Node)
    (pos : k = if ok then n + 5 else n + 3)
    (cut : stop = if reached then (if ok then total else batch) else 0) :
    let nodes := challengeNodesOn oracleRoles spec (Generic.Transcript.path tc)
    let priced := fun (limit : ℕ) (xs : List Ledger.Epoch1.Node) =>
      (sh.cycleEvents.flatMap Event.nodes).take limit = xs ∧
      (∑ c ∈ nodes.filter (fun c => before c < limit ∧ phase c ≠ none),
        (((cycleRows (checkedCycleEvents sh))[before c]?).map
          fun row => row.2.price.error).getD 0) =
        (xs.map fun node => node.price.error).sum ∧
      (xs.map fun node => node.price.error).sum ≤
        (((checkedCycleEvents sh).flatMap Event.nodes).map fun node => node.price.error).sum
    priced (if k = 0 then 0 else if k = n + 3 then batch else total) paid →
      priced stop (if reached then paid else []) := by
  intro nodes priced raw
  rw [local_cut n k batch total ok pos] at raw
  rw [cut]
  cases reached with
  | false => simp [priced]
  | true => exact raw

variable {dimensions : Dims} {scheme : CommitmentScheme}

set_option maxRecDepth 8000 in
set_option maxHeartbeats 4000000 in
/-- Run the M coverage protocol, both crossing registrations, slots, cycles and
the integer continuation. A registration failure has no slot suffix. On the
returned suffix the first failure fixes the charged cycle prefix. The physical
reader identifies the Advice and live pointer sources of this registration,
and the full identities give a public Sail run on the returned commitment.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`,
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage` -/
theorem reserved_replay (registration : Full.Epoch1.Registration)
    (proof : DecodedExecution registration.configuration dimensions scheme)
    (statement : Spec.ConfiguredStatement registration.configuration)
    (base : Spec.BaseAdmitted registration.configuration) (text : Listing)
    (placement : Spec.Placement)
    (scope : registration.configuration.InScope = true)
    (valid : registration.Valid) (mode : registration.programMode = .publicProgram)
    (publicProgram : dimensions.program = .publicProgram) (single : dimensions.role = .single)
    (traceMask : Full.maskWithin registration.sizes.traceBits (Full.exponentMask 1 28) = true)
    (ramMask : Full.maskWithin registration.sizes.ramBits (Full.exponentMask 5 31) = true)
    (ramChecked : Full.maskContains registration.sizes.ramBits dimensions.logKRam = true)
    (capacities : registration.capacitiesAdmitted dimensions.logT proof.records = true)
    (accepted : Spec.admitBase statement dimensions.logT dimensions.logKRam proof.finalPc =
      .ok base)
    (program : checkEpochOne dimensions.logKBytecode statement.program text
      (Spec.ramImage base) = true)
    (selected : selectedPlacement (Header.ofProof proof) dimensions.logKBytecode = some placement)
    (sheetCount : placement.logSheets = dimensions.logCommittedSheets) :
    ∃ (f : PlacedHeader) (cfg : f.registration.configuration = registration.configuration)
        (time : f.logT = dimensions.logT)
        (facts : LayoutFacts base.logKBytecode base.logKRam f.widths),
      f.registration = registration ∧ f.registration.configuration.InScope = true ∧
      f.registration.route = some .single ∧ dimensions.role = .single ∧ dimensions.advice = .none ∧
      cast (congrArg₂ Header cfg time) f.header = Header.ofProof proof ∧
      f.header.records = proof.records ∧ f.header.finalPc = proof.finalPc ∧
      f.logKRam = dimensions.logKRam ∧ f.logKBytecode = dimensions.logKBytecode ∧
      f.placement = placement ∧ f.placement.logSheets = dimensions.logCommittedSheets ∧
      selectedPlacement (Header.ofProof proof) statement.program.logKBytecode = some f.placement ∧
      f.placement.integerCapacity = (Header.ofProof proof).integerCapacity ∧
      f.widths = placement.widths dimensions.logKBytecode dimensions.logKRam ∧
      base.statement = statement ∧ base.traceExponent = f.logT ∧
      base.logKRam = f.logKRam ∧ base.logKBytecode = f.logKBytecode ∧
      base.finalPc = f.header.finalPc ∧ base.widths = dimensions.widths ∧
      FinalPcChecked statement.program.pcBase dimensions.logKBytecode proof.finalPc ∧
      Spec.checkMemoryBounds statement dimensions.logKRam = .ok () ∧
      Spec.SourceProgram registration.configuration base (Spec.ProgramCheck.source text) ∧
      statement.program.digest.toArray =
        (sha3Digest256 (epochOnePublic statement.program text)).data ∧
      ∀ (O : OracleBundle) (v : BridgeView O) (p : Placement (committedTable v))
          (sameFrame : p.frame = f) (front : IntegerLayout p) (fit : BridgeShape p)
          (pointer : ℕ → ℕ) (route : Straddle.Family → ℕ → ℕ)
          (certificate : PointerCertificateView v) (access : FrontAccess front)
          (metadata : Ledger.Epoch1.FrontShape),
        let s := Placed.fixed p v.bytecode route
        let build := parts front pointer route
        let moves := integerMoves v.admitted p.frame front.reservation
          front.front.stage.plan.layout front.front.stage.levels.nonterminalCount
        let sh := cycleReplay front metadata
        p.frame.placement.integer = some front.reservation ∧
        0 < front.reservation.ranks ∧ v.admitted.widths = f.widths ∧
        v.bytecode.configuration = registration.configuration ∧
        ∃ (tail : Moves) (follows : ∀ (_data : O.Data) (c : Coverage v) (xs : Selections p.frame),
            (withM front pointer fit certificate access s c xs (build c xs)).Follows tail.spec),
          ∀ (data : O.Data) (point : Fin v.logRecords → F128)
              (coeffs : Fin (v.registration.endpointCount + 2) → F128)
              (packet : OracleTranscript (bothSpec p.frame tail.spec)),
            let pre := coverageProtocolSpec v.logRecords v.registration.endpointCount
            let tr := Generic.Transcript.append pre (fun _ => bothSpec p.frame tail.spec)
              (⟨point, coeffs, ⟨⟩⟩ : OracleTranscript pre) packet
            let script := fromCoverage front pointer fit certificate access s build tail.spec
              (follows data)
            let full := (script.eval data tr).1
            let response := readBoth p.frame tail.spec packet
            let cov : Coverage v := ⟨point, coeffs,
              gatherValue v.registration v.live point coeffs v.registration.endpointValues⟩
            let first := fromM front pointer cov
            let weights := gatherWeight v.registration v.live point coeffs
            let provider := mProvider v weights cov.gatherValues pointer
            (coverageProtocol v v.registration.endpointValues).eval data ⟨point, coeffs, ⟨⟩⟩ =
              ([], cov, data) ∧
            (∀ bad, response = .error bad →
              full = [⟨"misaligned value identity", false⟩] ∧
              full.all VerifierCheck.holds = false ∧ passed full = 0 ∧
              ∀ batch total, cycleCut v.logT (passed full) 0 batch total = 0) ∧
            ∀ (xs : Selections p.frame) (rest : OracleTranscript tail.spec),
              response = .ok (xs, rest) →
              let reg := register first s xs
              let pieces := build cov xs
              let host := cycleHost (oracles := cycleOracles v) first s xs pieces
              let bind := binding (oracles := cycleOracles v) first s xs pieces
              let m : MJoin v := ⟨host, cov, pointer, rfl, ⟨fit.load, fit.store⟩⟩
              let integer : IntegerSource m p :=
                ⟨pieces.contract, fit.configuration, rfl, layout first s xs⟩
              let source := integer.checked
              let spec := Router.Slots.Virtual.configuredProtocolSpec host.exit reg.gathers
              let slots := Router.Slots.Virtual.configuredProtocol ⟨v.logT⟩ source.routing
                host.exit reg.gathers front.front.slots
              let later := FreeM.append source.checkedSpec fun _ => moves.spec
              reg.integer = some provider ∧ host.advicePresent = true ∧
              reg.gathers = first.provider.toList.flatMap Join.Provider.gathers ++
                reg.crossings.flatMap (fun c => [c.gather, c.ram]) ∧
              reg.crossings.length = sh.crossings.length ∧
              (keyBatch host source.links).batch.count = 6 + sh.crossings.length ∧
              ∃ (runs : ∀ result, (withInteger m integer certificate front access result).Follows
                    moves.spec)
                (eq : tail.spec = FreeM.append spec (fun _ => later)),
                let a := Generic.Transcript.split spec (fun _ => later) (eq ▸ rest)
                let b := Generic.Transcript.split source.checkedSpec (fun _ => moves.spec) a.2
                let q := slots.eval data a.1
                let y := (source.run (bind.statement q.2.1)).eval q.2.2 b.1
                let suffix := (((withInteger m integer certificate front access y.2.1).run
                  moves.spec (runs y.2.1)).eval y.2.2 b.2).1
                let contribution : F128 := b.2.1
                let covered := contribution + host.otherCounts y.2.1.after.output y.2.1.after.outcome =
                    host.advice y.2.1.after.output
                let start := q.1.length
                let ok := y.1.all VerifierCheck.holds
                let reached := q.1.all VerifierCheck.holds
                let batch := (Generic.Transcript.split (host.runSpec source.checkedBatch)
                  (fun _ => FreeM.append host.afterBatchSpec fun _ => OracleProtocolSpec.done) b.1).1
                let batchCount :=
                  (challengeNodesOn oracleRoles (host.runSpec source.checkedBatch) batch.path).card
                let nodes := challengeNodesOn oracleRoles source.checkedSpec (Generic.Transcript.path b.1)
                let stop := cycleCut v.logT (passed full) start batchCount nodes.card
                let paid := if reached then
                    (if ok then checkedCycleEvents sh else cycleBatchEvents sh).flatMap Event.nodes
                  else []
                full = q.1 ++ (y.1 ++ suffix) ∧
                host.slots (bind.statement q.2.1) = q.2.1 ∧
                y.2.1.after.output = (keyBatch host source.links).joinOutput y.2.1.result ∧
                reg.splits (domain := ⟨v.logT⟩) (exit := host.exit) q.2.1 = true ∧
                (∃ slot, Join.prefixOf (domain := ⟨v.logT⟩) (exit := host.exit) reg.gathers q.2.1 =
                    some slot ∧ slot.count = v.sourceCount + 2 * reg.crossings.length ∧
                  (reg.joinedOf (domain := ⟨v.logT⟩) (exit := host.exit) q.2.1).map Prod.fst =
                    reg.joinProviders ∧
                  Join.claimValue (reg.joinedOf (domain := ⟨v.logT⟩) (exit := host.exit) q.2.1) =
                    slot.trace) ∧
                (full.all VerifierCheck.holds = true ↔ reached = true ∧ ok = true ∧
                  suffix.all VerifierCheck.holds = true) ∧
                (suffix.all VerifierCheck.holds = true → covered) ∧
                (full.all VerifierCheck.holds = true → covered) ∧
                (¬ covered → full.all VerifierCheck.holds = false) ∧
                passed full = (if reached then
                    if ok then start + (v.logT + 5) + passed suffix else start + (v.logT + 3)
                  else passed q.1) ∧
                full[start]? = some ⟨"ProofShape: pending split", true⟩ ∧
                full[start + (v.logT + 3)]? = some ⟨"router cycles", ok⟩ ∧
                stop = (if reached then (if ok then nodes.card else batchCount) else 0) ∧
                (sh.cycleEvents.flatMap Event.nodes).take stop = paid ∧
                (∑ c ∈ nodes.filter (fun c => before c < stop ∧ source.checkedPhases c ≠ none),
                  (((cycleRows (checkedCycleEvents sh))[before c]?).map
                    fun row => row.2.price.error).getD 0) =
                  (paid.map fun node => node.price.error).sum ∧
                (paid.map fun node => node.price.error).sum ≤
                  (((checkedCycleEvents sh).flatMap Event.nodes).map fun node => node.price.error).sum ∧
                q.2.2 = data ∧ y.2.2 = q.2.2 ∧ y.2.2 = data ∧
                source.trace y.2.2 = v.trace data ∧
                (∀ family, (source.tables y.2.2 family).table =
                  p.frame.decodeTable (p.witness data) family) ∧
                Protocol.Tables.fetch v.admitted.widths (fieldTable (source.trace y.2.2))
                  (Memory.Bytecode.adviceRowTable source.native) = v.adviceTable data ∧
                ∀ (F : Type) [Field F] [CharP F 2] [DecidableEq F]
                    (cycles : ℕ → LinkCycle) (selector : ℕ → Bool),
                  let src := Spec.ProgramCheck.source text
                  let P := cast (congrArg₂ PublicRows facts.2.2.1.symm facts.2.2.2.symm) base.pub
                  let W := cast (congrArg (fun a => Window (2 ^ a)) facts.2.2.1.symm)
                    (ramWindow registration.configuration base)
                  let sheets := cast (congrArg PlacedHeader.Sheets sameFrame) (p.witness data)
                  let B := sheets ⟨0, Nat.two_pow_pos _⟩
                  let bits := fun j c => (ofBool (B j c) : F)
                  let tables := f.decodeTable sheets
                  let rows := (tables .load).live ++ (tables .store).live
                  Protocol.ChunksOneHot f.widths bits →
                  Protocol.EntryPc f.widths bits P →
                  FinalRowHalts f.registration.configuration f.widths P statement.panic →
                  OutputsAgree f.widths bits rows P →
                  ProtectionHolds f.widths bits rows P base.protectedWords →
                  LaneRowsHold f.registration.configuration f.widths bits rows P W.lowestAddress →
                  (∀ j : Fin (2 ^ f.logT), cycles j.val =
                    linkCycleOf f.registration.configuration
                      (laneRow f.registration.configuration B f.widths P j)
                      (laneBase rows B f.widths P j) (laneParts B f.widths j)) →
                  (∀ family, (tables family).Valid) →
                  (∀ family, ∀ g < (tables family).census.live,
                    ((tables family).row g).baseWord + 1 < 2 ^ logKRam f.widths) →
                  (∀ family α x u, TableKeyLinkAt f.logT (tables family) (fun n => (cycles n).key) α x u) →
                  (∀ family, ∃ view v,
                    ValueReads (tables family) view cycles (scanPairs B f.widths P rows (tables family)) v ∧
                    ValueHolds (tables family) view v) →
                  (∀ j : Fin (2 ^ f.logT), selector j.val =
                    (laneRow f.registration.configuration B f.widths P j).crossesWord
                      f.registration.configuration ((laneParts B f.widths j).pos.toNat % 8)) →
                  CoverageHolds F128 f.logT selector [(tables .load).records, (tables .store).records] →
                  HEq v.bytecode.pub base.pub →
                  let stage := front.front.stage
                  let split := front.front.split
                  let witness : ArithmeticWitness v :=
                    { layout := stage.plan.layout
                      admitted := stage.plan.admitted
                      counts := front.counts
                      sparse := stage.sparseShape split
                      blocks := rfl
                      advice := fun data op i =>
                        let records := (p.frame.decodeInteger (p.witness data)).filter
                          fun record => decide (record.op = op)
                        (records[i]?.map fun record => record.fields.advice).getD 0
                      auxiliary := fun data => packedAuxiliary stage.levels (front.front.queries.extend data).2 }
                  IntegerEquationsHold (witness.layout.toIntegerSystem
                    (mLayout_residualBounded _ witness.admitted))
                    (witness.layout.logicalVector (witness.live data)) →
                  witness.sparse.SparseRelationsHold (stage.sparseInput split) (witness.sources data) →
                  v.pointer.OneHot v.live data → ParityCoverage v data → MembershipHolds v data →
                  let rs := p.frame.decodeInteger (p.witness data)
                  rs.length = v.live ∧
                  ((∀ i : Fin rs.length, pointer i.val = (rs.get i).cycle) →
                    PointersAgree v y.2.2 pointer ∧
                    ∀ i, tableWeight (pushedWeightTable v (weights i) y.2.2) =
                      (mTable v pointer).push (recordWeight (weights i))) ∧
                  (∀ linked r, (host.values
                    (host.native.batch.openingAt linked r y.2.2)).adviceValue =
                      Integer.multilinearAt r (liveCountTable v data)) ∧
                  (v.live = 0 → ∀ j, v.adviceTable y.2.2 j = 0) ∧
                  PublicRun (Header.ofProof proof) base src
                    (stepsOfSheets f src P
                      (cast (congrArg PlacedHeader.Sheets sameFrame) (p.witness y.2.2))) := by
  obtain ⟨f, cfg, time, facts, registered, inScope, singleRoute, role, bare, header, records, pc,
    ram, bytecode, placedEq, depth, chosen, capacity, widths, same, trace, baseRam, baseCode,
    finish, original, aperture, memory, listed, digest, replay⟩ :=
    decodedReservedReplay_of_checks registration proof statement base text placement scope valid mode
      publicProgram single traceMask ramMask ramChecked capacities accepted program selected sheetCount
  refine ⟨f, cfg, time, facts, registered, inScope, singleRoute, role, bare, header, records, pc,
    ram, bytecode, placedEq, depth, chosen, capacity, widths, same, trace, baseRam, baseCode,
    finish, original, aperture, memory, listed, digest, ?_⟩
  intro O v p sameFrame front fit pointer route certificate access metadata s build moves sh
  have config : v.bytecode.configuration = registration.configuration :=
    fit.configuration.trans ((congrArg (fun g : PlacedHeader => g.registration.configuration)
      sameFrame).trans cfg)
  obtain ⟨tail, follows⟩ := common_tail front fit pointer route certificate access
  refine ⟨front.selected, v.reserved_pos.trans_eq front.ranks,
    p.widths.symm.trans (congrArg PlacedHeader.widths sameFrame), config, tail, follows, ?_⟩
  intro data point coeffs packet pre tr script full response cov first weights provider
  have read := registration_checks front fit pointer route certificate access tail.spec data
    point coeffs packet (follows data)
  change full = response.toOption.elim [(⟨"misaligned value identity", false⟩ : VerifierCheck)]
    (fun pair => (((withM front pointer fit certificate access s cov pair.1
      (build cov pair.1)).run tail.spec (follows data cov pair.1)).eval data pair.2).1) at read
  refine ⟨rfl, ?_, ?_⟩
  · intro bad failure
    rw [failure] at read
    have fail : full = [⟨"misaligned value identity", false⟩] := read
    exact ⟨fail, rejected v.logT [] full fail⟩
  intro xs rest success reg pieces host bind m integer source spec slots later
  rw [success] at read
  obtain ⟨_, order, count, keys, charges⟩ :=
    reserved_charges front fit pointer route point coeffs xs metadata data
  obtain ⟨_, _, _, _, _, advice, _, _, _, opening, _⟩ :=
    reserved_cycle_host front pointer route point coeffs xs metadata
  obtain ⟨runs, _, path⟩ :=
    (reserved_path front fit pointer route point coeffs xs metadata data).2 certificate access
  obtain ⟨eq, lists⟩ := two_lists (s := spec) (t := source.checkedSpec) (u := moves.spec)
    slots (fun out => source.run (bind.statement out)) (PhaseMap.hosted .routerSlots 2)
    source.checkedPhases (withInteger m integer certificate front access) runs data rest
    (follows data cov xs)
  refine ⟨m.integer_eq, advice, order, count, keys, runs, eq, ?_⟩
  intro a b q y suffix contribution covered start ok reached batch batchCount nodes stop paid
  have combined : full = q.1 ++ (y.1 ++ suffix) := Eq.trans read lists
  obtain ⟨kept, splitOK, residual, cycleChecks, _⟩ := charges a.1 b.1
  obtain ⟨checks, pos, site, _, _, taken, price, bound⟩ := cycleChecks
  have continued : suffix.all VerifierCheck.holds = true → covered :=
    (path a.1 b.1 b.2).2.2.2.1
  obtain ⟨allStages, prefixLength, terminal, cuts⟩ :=
    stages v.logT [] q.1 y.1 suffix full combined pos site
  have verdict : full.all VerifierCheck.holds = true ↔
      reached = true ∧ ok = true ∧ suffix.all VerifierCheck.holds = true :=
    ⟨fun pass => (allStages.mp pass).2, fun good => allStages.mpr ⟨rfl, good⟩⟩
  simp only [List.length_nil, Nat.zero_add] at prefixLength terminal cuts
  have cover : full.all VerifierCheck.holds = true → covered :=
    fun pass => continued (verdict.mp pass).2.2
  have pending : y.1[0]? = some ⟨"ProofShape: pending split", true⟩ := by
    change y.1 = _ at checks
    rw [checks]
    rfl
  have splitSite := at_cycle [] q.1 y.1 suffix full combined pending
  simp only [List.length_nil, Nat.zero_add, Nat.add_zero] at splitSite
  have cut : stop = (if reached then (if ok then nodes.card else batchCount) else 0) :=
    cuts batchCount nodes.card
  have chargesHere := prefix_price source.checkedPhases b.1 sh v.logT (passed y.1) batchCount
    nodes.card stop ok reached
    ((if ok then checkedCycleEvents sh else cycleBatchEvents sh).flatMap Event.nodes)
    pos cut ⟨taken, price, bound⟩
  have keptCycle : y.2.2 = q.2.2 := cycle_data source (bind.statement q.2.1) q.2.2 b.1
  have origin : y.2.2 = data := keptCycle.trans kept
  refine ⟨combined, bind.keeps q.2.1, y.2.1.same, splitOK, residual, verdict, continued, cover,
    fun bad => Bool.eq_false_iff.mpr (fun pass => bad (cover pass)), prefixLength, splitSite,
    terminal, cut, chargesHere.1, chargesHere.2.1, chargesHere.2.2, kept, keptCycle, origin,
    (congrArg source.trace origin).trans (integer.same_trace data), ?_, ?_, ?_⟩
  · intro family
    exact congrArg (fun d => (source.tables d family).table) origin
  · exact (integer.same_advice y.2.2).trans (congrArg v.adviceTable origin)
  intro F fieldF charF decF cycles selector src P W sheets B bits tables rows chunks entry final
    outputs protect laneRows decoded tablesValid inside key values control coverage pub stage split
    witness equations sparse hot parity member rs
  obtain ⟨length, aligned⟩ := live_pointers front data pointer hot
  have column : v.adviceTable data = liveCountTable v data := by
    funext j
    simpa only [BridgeView.otherCountTable, add_zero] using (parity j).symm
  refine ⟨length, ?_, ?_, ?_, ?_⟩
  · intro routed
    rw [origin]
    exact ⟨aligned routed, fun i =>
      tableWeight_pushedWeightTable v (weights i) data pointer (aligned routed)⟩
  · intro linked r
    rw [origin]
    exact ((opening linked).2 r data).trans (congrArg (Integer.multilinearAt r) column)
  · intro idle j
    rw [origin, column]
    simp [liveCountTable, idle]
  · obtain ⟨hn, states, initial, run, fits, prefixes, last⟩ :=
      replay O v p sameFrame front data F cycles selector chunks entry final outputs protect
        laneRows decoded tablesValid inside key values control coverage config pub equations sparse
        hot parity member
    rw [← same] at run
    rw [← Constraints.Run.Epoch1.initial_eq_baseSailInit base] at initial prefixes
    rw [origin]
    exact publicRun_of_selected (h := Header.ofProof proof) (b := base) (src := src)
      (st := states) facts.2.2.1 facts.2.2.2 hn initial run fits prefixes last

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration.IntegerHost
