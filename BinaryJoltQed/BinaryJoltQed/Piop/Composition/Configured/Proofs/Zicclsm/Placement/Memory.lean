import BinaryJoltQed.Piop.Composition.Proofs.Honest.Endpoints
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Port.Links
import BinaryJoltQed.Piop.Memory.Read.Proofs.Meaning
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.ZicclsmDecode
import BinaryJoltQed.Piop.Router.Slots.Proofs.Relation

/-!
# Recovering the physical memory and cycle reports

The parameter checks authenticate both memory endpoint vectors and every comparison
target. They also give the link fields used by the cycle router. Any false old-word
comparison determines a nonzero multilinear polynomial in the first six slot coordinates.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured.StraddlePlacement

open Interactive Protocol Verifier.Transcript Reduce.Ports Memory Memory.Read
open private accessor_plan affine_cycle CubeAffine CubeAffine.scale CubeAffine.sum
  CubeAffine.interpolate from BinaryJoltQed.Piop.Reduce.Ports.Proofs.EndpointSums
open private writer_count_one from BinaryJoltQed.Piop.Reduce.Ports.Proofs.MemoryProofs
open private accessor_length listed_endpoint from
  BinaryJoltQed.Piop.Composition.Proofs.Honest.Endpoints
open private reported_weight from
  BinaryJoltQed.Piop.Composition.Proofs.Honest.Port.Links
open private word_bit_slice from BinaryJoltQed.Piop.Composition.Proofs.Honest.ReadInput
open private prefix_full from BinaryJoltQed.Piop.Memory.Read.Proofs.Meaning
open private Router.Slots.mleAt_eq_eval from BinaryJoltQed.Piop.Router.Slots.Proofs.Relation
open private renamed_degree from BinaryJoltQed.Piop.Reduce.Ports.Proofs.ZicclsmDecode

variable {geometry : PortGeometry} {bundle : OracleBundle} {admitted : Verifier.Admitted}
  {view : Reduce.Cycles.TableView admitted bundle}

open MvPolynomial in
/-- A bad old word gives a nonzero polynomial independently of all the virtual read claims. -/
theorem failed_comparison_residual (c : ReadConfig) {O : OracleBundle} {plan : PortPlan}
    (hooks : PortHooks c O plan) (bits : ReadBits c) (data : O.Data)
    (bad : ¬ ComparisonsAgree c hooks bits data) :
    ∃ p : MvPolynomial (Fin 17) F128, p ≠ 0 ∧ (∀ i, p.degreeOf i ≤ 1) ∧
      ∀ (slot : Fin 17 → F128) (memory : Fin (memoryReads plan) → F128),
        FoldedReadsHold c hooks bits data (fun i => slot (Fin.castLE (by decide) i)) memory →
          eval slot p = 0 := by
  unfold ComparisonsAgree at bad
  push Not at bad
  obtain ⟨acc, shape, checked, lane, port, bit, ne⟩ := bad
  let r := comparisonResidual c hooks bits data acc shape lane port
  let table := fun v : Vertex 6 => r (finFunctionFinEquiv v)
  let index : Fin 6 → Fin 17 := Fin.castLE (by decide)
  let poly := rename index (MLE table)
  have inj : Function.Injective index := fun _ _ h => Fin.ext (congrArg (@Fin.val 17) h)
  have value (slot : Fin 17 → F128) :
      eval slot poly = EvalContext.mleAt (slot ∘ index) r := by
    unfold poly
    rw [eval_rename, ← Router.Slots.mleAt_eq_eval]
    simp only [table, Equiv.apply_symm_apply]
  refine ⟨poly, ?_, renamed_degree inj _ (fun _ => 1) (MLE_degreeOf _), ?_⟩
  · intro zero
    have h := value (Function.extend index (Protocol.bits bit) 0)
    rw [Function.extend_comp inj, zero, map_zero] at h
    simp only [EvalContext.mleAt, Protocol.eq_bits, ite_mul, one_mul, zero_mul,
      Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte] at h
    exact ne (sub_eq_zero.mp h.symm)
  · intro slot memory holds
    have van := ((portReads_iff_carried c O plan hooks bits data _ memory).mp holds).1
      acc shape checked lane port 0
    rw [prefix_full] at van
    rw [value]
    exact van

private theorem honest_phases {c : ReadConfig} {plan : PortPlan}
    (hooks : PortHooks c bundle plan) (data : bundle.Data) (point : Fin 6 → F128)
    (start : ℕ) (first : ComparisonShape) (rest : List ComparisonShape)
    (outcome : PhasesOutcome (first :: rest))
    (h : ∀ i < (first :: rest).length, ∃ n,
      (first :: rest)[i]? = some ⟨n, 1⟩ ∧
      let draw := comparisonAt (first :: rest) outcome i
      (phasesTargets (first :: rest) outcome).getD i 0 =
        hooks.target (start + i) ⟨n, 1⟩ ((fun j => draw.1.getD j.val 0), fun _ => draw.2) point data) :
    PhasesHonest hooks data point start (first :: rest) outcome := by
  induction rest generalizing start first with
  | nil | cons next tail ih =>
    rw [PhasesHonest]
    constructor
    · obtain ⟨n, head, target⟩ := h 0 (by simp)
      simp only [List.getElem?_cons_zero, Option.some.injEq] at head
      subst first
      have same : ((fun i : Fin n => (List.ofFn outcome.1.1.1).getD i.val 0),
          fun _ : Fin 1 => (List.ofFn outcome.1.1.2).getD 0 0) = outcome.1.1 := by
        refine Prod.ext (funext fun i => listed_endpoint _ i) (funext fun i => ?_)
        rw [Fin.eq_zero i]
        exact listed_endpoint _ (0 : Fin 1)
      dsimp only [comparisonAt, phasesTargets, List.getD, List.getElem?_cons_zero,
        Option.getD_some, Nat.add_zero] at target
      exact target.trans (congrArg (fun d => hooks.target start ⟨n, 1⟩ d point data) same)
    · first
      | exact trivial
      | apply ih
        intro i hi
        have nextTarget := h (i + 1) (by simpa using hi)
        rw [show start + 1 + i = start + (i + 1) by omega]
        exact nextTarget

private theorem occupied_nodup (g : PortGeometry) : (occupiedFamilies g).Nodup :=
  List.Nodup.filter _ (by decide : [StraddleFamily.load, StraddleFamily.store].Nodup)

variable (native : Bytecode.NativeConfiguration admitted) (placement : PortPlacement geometry view)
  (claims : MemoryClaims native placement) (data : bundle.Data)
  (params : (claims.ports, data) ∈ parameterInputLanguage geometry (pointerReads geometry)
    (O := bundle) placement.tables)

include params

private theorem read_family (acc : Fin (accessorCount (memoryPlan geometry))) :
    let report := MemoryClaims.portReport (config := readConfig native) (memoryPlan geometry) claims.read
    let draws := report.draws
    let hook := readHooks native placement
    let targets := comparisonTargets _ draws.1
    let draw := comparisonAt _ draws.1 acc.val
    (∃ n, (portComparisons (memoryPlan geometry))[acc.val]? = some ⟨n, 1⟩ ∧
      targets.getD acc.val 0 = hook.target acc.val ⟨n, 1⟩
        ((fun j => draw.1.getD j.val 0), fun _ => draw.2) claims.reads.p data) ∧
    report.endpoints (Fin.castAdd (writerCount (memoryPlan geometry)) acc) =
      portEndpoints (readConfig native) hook data claims.reads.p draws claims.reads.aRam
        claims.reads.r₄ (Fin.castAdd (writerCount (memoryPlan geometry)) acc) := by
  intro report draws hook targets draw
  have lt : acc.val < (occupiedFamilies geometry).length := acc.isLt.trans_eq (accessor_length _)
  let f := (occupiedFamilies geometry)[acc.val]
  have occ : f ∈ occupiedFamilies geometry := List.getElem_mem lt
  have found : (occupiedFamilies geometry)[acc.val]? = some f := List.getElem?_eq_getElem lt
  have pos : (occupiedFamilies geometry).idxOf f = acc.val := (occupied_nodup _).idxOf_getElem _ lt
  have checks := (parameter_upstream_checks occ params).2.2.2
  simp only [MemoryClaims.ports, MemoryClaims.familyMemory, pos] at checks
  have sums := port_read_sums_eq placement claims.ports data f draws acc found
    (by simp only [MemoryClaims.ports, MemoryClaims.familyMemory, pos]; rfl)
    (by simp only [MemoryClaims.ports, MemoryClaims.familyMemory, pos]; rfl)
    (by simp only [MemoryClaims.ports, MemoryClaims.familyMemory, pos]; rfl)
  refine ⟨⟨_, (accessor_plan f acc found).2.2, checks.1.trans sums.1⟩, ?_⟩
  have addr : placement.addressPoint claims.ports = claims.reads.aRam :=
    funext fun i => congrArg claims.reads.aRam (Fin.ext rfl)
  have cycle : placement.cyclePoint claims.ports.shared.read = claims.reads.r₄ :=
    funext fun i => congrArg claims.reads.r₄ (Fin.ext rfl)
  rw [addr, cycle] at sums
  refine (listed_endpoint report.endpoints (Fin.castAdd _ acc)).symm.trans ?_
  exact checks.2.trans sums.2

private theorem write_family (writer : Fin (writerCount (memoryPlan geometry))) :
    let report := MemoryClaims.portReport (config := readConfig native) (memoryPlan geometry) claims.read
    let addr := claims.reads.aRam
    let bits := claims.reads.p
    report.endpoints (Fin.natAdd (accessorCount (memoryPlan geometry)) writer) =
      portEndpoints (readConfig native) (readHooks native placement) data bits report.draws addr
        claims.reads.r₄ (Fin.natAdd (accessorCount (memoryPlan geometry)) writer) ∧
    claims.value.portValues writer =
      Value.portValuesAt (valueTables native placement) addr bits claims.value.r₅ data writer := by
  intro report addr bits
  have occ : geometry.occupied .store = true := by
    by_contra! absent
    have zero : writerCount (memoryPlan geometry) = 0 := by
      cases he : geometry.occupied .load <;>
        simp [writerCount, memoryPlan, occupiedFamilies, absent, he,
          StraddleFamily.load, StraddleFamily.store]
    exact Nat.not_lt_zero _ (writer.isLt.trans_eq zero)
  have hw : writer.val = 0 := Nat.eq_zero_of_le_zero
    (Nat.le_of_lt_succ (writer.isLt.trans_eq (writer_count_one occ)))
  have mem : StraddleFamily.store ∈ occupiedFamilies geometry :=
    List.mem_filter.mpr ⟨by decide, occ⟩
  let p := familyParameters geometry 0 .store
  have both := (port_write_claims_iff placement claims.ports data report.draws writer p).mp
    (parameter_store_checks mem params p)
  have address : placement.addressPoint claims.ports = addr :=
    funext fun i => congrArg claims.reads.aRam (Fin.ext rfl)
  have cycle : placement.cyclePoint claims.ports.shared.read = claims.reads.r₄ :=
    funext fun i => congrArg claims.reads.r₄ (Fin.ext rfl)
  have value : placement.cyclePoint claims.ports.shared.value = claims.value.r₅ :=
    funext fun i => congrArg claims.value.r₅ (Fin.ext rfl)
  rw [address, cycle, value] at both
  constructor
  · refine (listed_endpoint report.endpoints (Fin.natAdd _ writer)).symm.trans ?_
    rw [Fin.val_natAdd, hw, Nat.add_zero]
    exact both.1
  · refine (listed_endpoint claims.value.portValues writer).symm.trans ?_
    rw [hw]
    exact both.2

/-- All comparison claims and both endpoint vectors are fixed by the port members. -/
theorem port_endpoints :
    let report := MemoryClaims.portReport (config := readConfig native) (memoryPlan geometry) claims.read
    ComparisonsHonest (readHooks native placement) data claims.reads.p _ report.draws.1 ∧
    report.endpoints = portEndpoints (readConfig native) (readHooks native placement) data
      claims.reads.p report.draws claims.reads.aRam claims.reads.r₄ ∧
    claims.value.portValues = Value.portValuesAt (valueTables native placement)
      claims.reads.aRam claims.reads.p claims.value.r₅ data := by
  intro report
  have read := read_family native placement claims data params
  have write := write_family native placement claims data params
  refine ⟨?_, ?_, funext fun i => (write i).2⟩
  · have len : (portComparisons (memoryPlan geometry)).length =
        accessorCount (memoryPlan geometry) := by
      rw [accessor_length]
      cases h : geometry.occupied .load <;> cases k : geometry.occupied .store <;>
        simp [memoryPlan, occupiedFamilies, h, k, portComparisons]
    let hook := readHooks native placement
    suffices ∀ (shapes : List ComparisonShape) (outcome : ComparisonOutcome shapes),
        (∀ i < shapes.length, ∃ n, shapes[i]? = some ⟨n, 1⟩ ∧
          let draw := comparisonAt shapes outcome i
          (comparisonTargets shapes outcome).getD i 0 = hook.target i ⟨n, 1⟩
            ((fun j => draw.1.getD j.val 0), fun _ => draw.2) claims.reads.p data) →
        ComparisonsHonest hook data claims.reads.p shapes outcome by
      exact this _ report.draws.1 fun i hi => (read ⟨i, hi.trans_eq len⟩).1
    rintro (_ | ⟨first, rest⟩) outcome ht
    · exact trivial
    · apply honest_phases hook data claims.reads.p 0 first rest outcome
      simpa only [Nat.zero_add, comparisonTargets] using ht
  · funext i
    exact Fin.addCases (fun a => (read a).2) (fun b => (write b).1) i

omit params

open Integer.Bridge (CycleValues StraddleOpening straddleFamilies)
open Router.Cycles (Input LinkedStatement)

section Links

variable (trace : bundle.Data → BitTable admitted) (records : bundle.Data → List Rv64i.StraddleRecord)
  (input : Input admitted) (point : Fin admitted.logT → F128)
  (linked : LinkedStatement Unit (linkPhase geometry)) (advice : Bool)
  (values : CycleValues advice (geometry.occupied .load) (geometry.occupied .store))
  (opening : StraddleOpening (geometry.occupied .load) (geometry.occupied .store))

/-- The weight, count, and target in the cycle report are the three corresponding port sums. -/
theorem port_links
    (reported : claims.router = routerClaims geometry input point values linked opening)
    (bits : claims.reads.p = fun i => claims.router.slot (Fin.castLE (by decide) i))
    (valid : (claims.ports, data) ∈ parameterInputLanguage geometry (pointerReads geometry)
      (O := bundle) placement.tables) :
    (nativeRouter (bundle := bundle) geometry native trace records placement.tables input advice).pendingLinks
      input.slotPoint linked.links data ∧
    ∀ f ∈ occupiedFamilies geometry,
      let cycle := point ∘ Fin.cast (congrArg PortGeometry.logCycles placement.dimensions)
      let table := placement.tables data f
      (List.ofFn opening.weights).getD ((occupiedFamilies geometry).idxOf f) 0 =
        (∑ s, equalityWeight (recordPoint geometry (List.ofFn linked.links.draws) f) (vertexPoint s) *
          (table s).selectorSum * cycleProduct (pointerReads geometry f) cycle (table s)) ∧
      claims.router.count f =
        ∑ s, (table s).selectorSum * cycleProduct (pointerReads geometry f) cycle (table s) := by
  have time := congrArg PortGeometry.logCycles placement.dimensions
  have cycle : claims.ports.shared.link = point ∘ Fin.cast time := by
    change claims.router.cycle ∘ _ = _
    rw [reported]
    rfl
  have record (f : StraddleFamily) : (claims.ports.family f).linkPoint =
      recordPoint geometry (List.ofFn linked.links.draws) f := by
    change claims.router.point f = _
    rw [reported]
    rfl
  constructor
  · intro f hf
    have target := (parameter_upstream_checks hf valid).2.2.1
    have word : claims.ports.shared.wordBits = EvalContext.slice input.slotPoint 0 6 := by
      change claims.reads.p = _
      rw [bits, reported, word_bit_slice]
      rfl
    have link : (claims.ports.family f).link =
        coefficients geometry (List.ofFn linked.links.draws) f := by
      change claims.router.link f = _
      rw [reported]
      rfl
    rw [link_table_sum_eq, word, link, record] at target
    change claims.router.target f = _ at target
    rw [reported] at target
    exact target
  · intro f hf
    obtain ⟨weight, count, _⟩ := parameter_upstream_checks hf valid
    rw [weightsSum, cycle, record] at weight
    rw [link_count_sum_eq, cycle] at count
    change claims.router.weight f = _ at weight
    rw [reported] at weight
    exact ⟨weight, count⟩

private theorem opening_ext {load store : Bool} {a b : StraddleOpening load store}
    (shared : a.shared = b.shared) (weights : a.weights = b.weights) : a = b := by
  have cells : a.cells = b.cells := by
    funext live
    simpa only [StraddleOpening.shared, dite_eq_left live] using shared
  cases a
  cases b
  exact congrArg₂ StraddleOpening.mk cells weights

/-- Interpolation of the physical cycle indicators identifies the entire weight vector. -/
theorem link_opening
    (shared : opening.shared = ((links (bundle := bundle) geometry native trace placement.tables input).openingAt
      linked point data).shared)
    (weights : ∀ f ∈ occupiedFamilies geometry,
      (List.ofFn opening.weights).getD ((occupiedFamilies geometry).idxOf f) 0 =
        ∑ s, equalityWeight (recordPoint geometry (List.ofFn linked.links.draws) f) (vertexPoint s) *
          (placement.tables data f s).selectorSum * cycleProduct (pointerReads geometry f)
            (point ∘ Fin.cast (congrArg PortGeometry.logCycles placement.dimensions))
            (placement.tables data f s)) :
    opening = (links (bundle := bundle) geometry native trace placement.tables input).openingAt
      linked point data := by
  refine opening_ext shared ?_
  have order : straddleFamilies (geometry.occupied .load) (geometry.occupied .store) =
      occupiedFamilies geometry := by
    simp only [straddleFamilies, occupiedFamilies, List.filter_cons, List.filter_nil]
    cases geometry.occupied .load <;> cases geometry.occupied .store <;> rfl
  funext i
  have hi : i.val < (occupiedFamilies geometry).length := by rw [← order]; exact i.isLt
  let f := (occupiedFamilies geometry)[i.val]
  have hf : f ∈ occupiedFamilies geometry := List.getElem_mem hi
  have pos : (occupiedFamilies geometry).idxOf f = i.val := (occupied_nodup _).idxOf_getElem _ hi
  have h := reported_weight native trace placement.tables input linked point data f hf
  dsimp only at h
  have hw := weights f hf
  rw [pos, listed_endpoint] at hw h
  refine hw.trans ?_
  rw [h]
  symm
  have time := congrArg PortGeometry.logCycles placement.dimensions
  let table := placement.tables data f
  let weight := fun s => equalityWeight (recordPoint geometry (List.ofFn linked.links.draws) f)
    (vertexPoint s) * (table s).selectorSum
  have affine : CubeAffine (fun x => ∑ s, weight s * cycleProduct (pointerReads geometry f) x
      (table s)) := by
    apply CubeAffine.sum
    intro s
    exact CubeAffine.scale _ (affine_cycle _ _)
  have eq := CubeAffine.interpolate affine (point ∘ Fin.cast time) time
  have idPoint : (point ∘ Fin.cast time) ∘ Fin.cast time.symm = point :=
    funext fun i => congrArg point (Fin.ext rfl)
  rw [idPoint] at eq
  exact eq

end Links

end BinaryJoltQed.Piop.Composition.Configured.StraddlePlacement
