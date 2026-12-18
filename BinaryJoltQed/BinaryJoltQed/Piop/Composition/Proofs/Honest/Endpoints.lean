import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Defs.Memory
import BinaryJoltQed.Piop.Memory.Read.Defs.PortLanguages
import BinaryJoltQed.Piop.Memory.Value.Defs.Languages
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Statements

/-!
# Port endpoints in the two memory reports

The read report lists the accessors in family order and then the store writer.
The value report lists only the writer. Both use the word-bit point of the router.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Verifier.Transcript Memory Reduce.Ports Memory.Read
open Hosted (cubeSum)
open private accessor_plan from BinaryJoltQed.Piop.Reduce.Ports.Proofs.EndpointSums
open private writer_count_one from BinaryJoltQed.Piop.Reduce.Ports.Proofs.MemoryProofs

variable {bundle : OracleBundle} {admitted : Verifier.Admitted}
  {geometry : PortGeometry} {view : Reduce.Cycles.TableView admitted bundle}

/-- Reading a listed endpoint at its finite index never uses the default. -/
private theorem listed_endpoint {n : ℕ} (endpoints : Fin n → F128) (i : Fin n) :
    (List.ofFn endpoints).getD i.val 0 = endpoints i := by
  simp only [List.getD, List.getElem?_ofFn, i.isLt, ↓reduceDIte, Option.getD_some]

/-- A comparison with a single port uses its first coefficient and the entire point. -/
private theorem phase_target {config : ReadConfig} {plan : PortPlan}
    (hooks : PortHooks config bundle plan) (data : bundle.Data) (p : Fin 6 → F128)
    (start : ℕ) (first : ComparisonShape) (rest : List ComparisonShape)
    (outcome : PhasesOutcome (first :: rest)) (position bits : ℕ)
    (found : (first :: rest)[position]? = some ⟨bits, 1⟩)
    (honest : PhasesHonest hooks data p start (first :: rest) outcome) :
    let draw := comparisonAt (first :: rest) outcome position
    (phasesTargets (first :: rest) outcome).getD position 0 =
      hooks.target (start + position) ⟨bits, 1⟩
        ((fun i => draw.1.getD i.val 0), fun _ => draw.2) p data := by
  induction position generalizing start first rest with
  | zero =>
    simp only [List.getElem?_cons_zero, Option.some.injEq] at found
    subst first
    have same : ((fun i : Fin bits => (List.ofFn outcome.1.1.1).getD i.val 0),
        fun _ : Fin 1 => (List.ofFn outcome.1.1.2).getD 0 0) = outcome.1.1 := by
      refine Prod.ext (funext fun i => listed_endpoint _ i) (funext fun i => ?_)
      rw [Fin.eq_zero i]
      exact listed_endpoint _ (0 : Fin 1)
    rw [PhasesHonest] at honest
    dsimp only [comparisonAt, phasesTargets, List.getD, List.getElem?_cons_zero,
      Option.getD_some, Nat.add_zero]
    exact honest.1.trans (congrArg (fun d => hooks.target start ⟨bits, 1⟩ d p data) same.symm)
  | succ position ih =>
    dsimp only
    cases rest with
    | nil => simp at found
    | cons next tail =>
      rw [PhasesHonest] at honest
      rw [show start + position.succ = start + 1 + position by omega]
      exact ih (start + 1) next tail outcome.2 (by simpa using found) honest.2

/-- A nonempty plan returns the comparison targets and all the endpoints it checked. -/
private theorem port_report (config : ReadConfig) (trace : bundle.Data → ReadBits config)
    (plan : PortPlan) (hooks : PortHooks config bundle plan)
    (output : ConfiguredOutput config plan) (data : bundle.Data)
    (reported : (output, data) ∈ configuredOutputLanguage config bundle trace plan hooks)
    (nonempty : plan ≠ []) :
    PortOutputHolds config trace hooks (ConfiguredOutput.native plan output)
      (MemoryClaims.portReport (config := config) plan output) data := by
  cases plan with
  | nil => contradiction
  | cons => exact reported

variable (native : Bytecode.NativeConfiguration admitted)
  (placement : PortPlacement geometry view) (trace : bundle.Data → BitTable admitted)
  (claims : MemoryClaims native placement) (data : bundle.Data)
  (reads : (claims.read, data) ∈ configuredOutputLanguage (readConfig native) bundle trace
    (memoryPlan geometry) (readHooks native placement))

/-- Accessor positions follow the occupied family list because all families compare. -/
private theorem accessor_length (geometry : PortGeometry) :
    accessorCount (memoryPlan geometry) = (occupiedFamilies geometry).length := by
  have all : accessorFamilies (memoryPlan geometry) = memoryPlan geometry := by
    apply List.filter_eq_self.mpr
    intro entry member
    obtain ⟨_, _, rfl⟩ := List.mem_map.mp member
    rfl
  rw [accessorCount, all, memoryPlan, List.length_map]

/-- The read endpoint coordinates return unchanged after passing through the port layout. -/
private theorem port_endpoints
    (reported : PortOutputHolds (readConfig native) trace (readHooks native placement)
      claims.reads (MemoryClaims.portReport (config := readConfig native)
        (memoryPlan geometry) claims.read) data) :
    let report := MemoryClaims.portReport (config := readConfig native)
      (memoryPlan geometry) claims.read
    report.endpoints = portEndpoints (ReadConfig.native admitted) (memoryHooks placement)
      data claims.ports.shared.wordBits report.draws (placement.addressPoint claims.ports)
      (placement.cyclePoint claims.ports.shared.read) := by
  intro report
  have addr : placement.addressPoint claims.ports = claims.reads.aRam := by
    funext i
    exact congrArg claims.reads.aRam (Fin.ext rfl)
  have cycle : placement.cyclePoint claims.ports.shared.read = claims.reads.r₄ := by
    funext i
    exact congrArg claims.reads.r₄ (Fin.ext rfl)
  rw [addr, cycle]
  exact reported.endpoints

include reads in
/-- Each occupied family reports the old-word target and the corresponding read endpoint. -/
theorem honest_port_reads (family : StraddleFamily) (occupied : family ∈ occupiedFamilies geometry) :
    (claims.ports.family family).readTarget =
      cubeSum ((portTableMember geometry family placement.tables claims.ports).summand data) ∧
    (claims.ports.family family).accessClaim =
      cubeSum ((portAccessMember geometry family (pointerReads geometry family) placement.tables
        claims.ports).summand data) := by
  have bound := List.idxOf_lt_length_of_mem occupied
  let accessor : Fin (accessorCount (memoryPlan geometry)) :=
    ⟨(occupiedFamilies geometry).idxOf family, by rw [accessor_length]; exact bound⟩
  have selected : (occupiedFamilies geometry)[accessor.val]? = some family :=
    (List.getElem?_eq_getElem bound).trans (congrArg some (List.getElem_idxOf bound))
  have nonempty : memoryPlan geometry ≠ [] := by
    intro empty
    have zero : accessorCount (memoryPlan geometry) = 0 := by rw [empty]; rfl
    exact Nat.not_lt_zero _ (accessor.isLt.trans_eq zero)
  have reported := port_report (readConfig native) trace (memoryPlan geometry)
    (readHooks native placement) claims.read data reads nonempty
  let report := MemoryClaims.portReport (config := readConfig native) (memoryPlan geometry) claims.read
  obtain ⟨table, access⟩ := port_read_sums_eq placement claims.ports data family
    report.draws accessor selected rfl rfl rfl
  constructor
  · rw [table]
    have found := (accessor_plan family accessor selected).2.2
    have target {shapes : List ComparisonShape} (outcome : ComparisonOutcome shapes)
        (honest : ComparisonsHonest (readHooks native placement) data claims.reads.p shapes outcome)
        (hit : shapes[accessor.val]? = some ⟨geometry.recordBits family + 1, 1⟩) :
        let draw := comparisonAt shapes outcome accessor.val
        (comparisonTargets shapes outcome).getD accessor.val 0 =
          (readHooks native placement).target accessor.val ⟨geometry.recordBits family + 1, 1⟩
            ((fun i => draw.1.getD i.val 0), fun _ => draw.2) claims.reads.p data := by
      cases shapes with
      | nil => simp at hit
      | cons head tail =>
        simpa only [Nat.zero_add, comparisonTargets] using phase_target (readHooks native placement)
          data claims.reads.p 0 head tail outcome accessor.val _ hit honest
    exact target report.draws.1 reported.targets found
  · rw [access, ← port_endpoints native placement trace claims data reported]
    exact listed_endpoint report.endpoints (Fin.castAdd (writerCount (memoryPlan geometry)) accessor)

include reads in
/-- The store write combines its value endpoint and its protected read endpoint. -/
theorem honest_port_writes
    (point : claims.reads.p = fun i => claims.router.slot (Fin.castLE (by decide) i))
    (values : (Value.pendingOutput (valueView native placement claims.router)
      (claims.reads, claims.value), data) ∈ Value.outputLanguage (valueTables native placement))
    (occupied : geometry.occupied .store = true) (parameters : FamilyParameters geometry .store) :
    portWriteTarget (claims.ports.family .store).writeClaims parameters.protectionWeight =
      cubeSum ((portWriteMember geometry (pointerReads geometry .store) placement.tables
        claims.ports parameters).summand data) := by
  have count := writer_count_one occupied
  let writer : Fin (writerCount (memoryPlan geometry)) := ⟨0, by rw [count]; decide⟩
  have nonempty : memoryPlan geometry ≠ [] := by
    intro empty
    rw [empty] at count
    exact Nat.zero_ne_one count
  have reported := port_report (readConfig native) trace (memoryPlan geometry)
    (readHooks native placement) claims.read data reads nonempty
  let report := MemoryClaims.portReport (config := readConfig native) (memoryPlan geometry) claims.read
  let input := Value.projectInput (valueView native placement claims.router) claims.reads
  have addr : input.aRam = placement.addressPoint claims.ports := by
    funext i
    exact (Fin.append_left claims.reads.aRam claims.reads.r₄ i).trans
      (congrArg claims.reads.aRam (Fin.ext rfl))
  have bits : input.p = claims.ports.shared.wordBits := point.symm
  have cycle : claims.value.r₅ = placement.cyclePoint claims.ports.shared.value := by
    funext i
    exact congrArg claims.value.r₅ (Fin.ext rfl)
  have value : claims.value.portValues = Value.portValuesAt (valueTables native placement)
      input.aRam input.p claims.value.r₅ data := values.2
  have endpoints := (port_write_claims_iff placement claims.ports data report.draws
    writer parameters).mpr
  have both : (claims.ports.family .store).writeClaims.protectedShare =
      portEndpoints (ReadConfig.native admitted) (memoryHooks placement) data
        claims.ports.shared.wordBits report.draws (placement.addressPoint claims.ports)
        (placement.cyclePoint claims.ports.shared.read)
        (Fin.natAdd (accessorCount (memoryPlan geometry)) writer) ∧
      (claims.ports.family .store).writeClaims.written =
        Value.portValuesAt (valueConfig placement) (placement.addressPoint claims.ports)
          claims.ports.shared.wordBits (placement.cyclePoint claims.ports.shared.value) data writer := by
    constructor
    · rw [← port_endpoints native placement trace claims data reported]
      exact listed_endpoint report.endpoints (Fin.natAdd (accessorCount (memoryPlan geometry)) writer)
    · refine (listed_endpoint claims.value.portValues writer).trans ?_
      exact (congrFun value writer).trans (by rw [addr, bits, cycle]; rfl)
  have all := endpoints both
  have sum (params : FamilyParameters geometry .store) :=
    port_write_sum_eq (O := bundle) geometry (pointerReads geometry .store) placement.tables
      claims.ports params data
  simp only [sum, portWriteTarget, Option.map_some, Option.getD_some] at all
  simp only [sum, portWriteTarget]
  cases parameters.protectionWeight with
  | none => simpa using all 0
  | some weight => exact all weight

end BinaryJoltQed.Piop.Composition
