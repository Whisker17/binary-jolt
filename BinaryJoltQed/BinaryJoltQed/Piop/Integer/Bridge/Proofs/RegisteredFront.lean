import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Endpoint
import BinaryJoltQed.Piop.Integer.Proofs.PreparedCatalogue
import BinaryJoltQed.Piop.Integer.Records.Proofs.Prepared.Order

/-!
# Registering the claims of a committed front

The verifier prepares the gathers before it knows the split values and sparse
openings. Every reserved class contributes the same sources at registration.

## Main definitions

* `withEndpoints` keeps the bundle and placement when attaching the claims.

## Main results

* `registered_front` registers every split and report in the prepared order.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge.MachineProofs

open Interactive Verifier.Transcript Records

/-- The reported values affect the weights and claims but leave the physical
sources of the original split unchanged. -/
private theorem native_sources (stage : IntegerStage) (split : stage.Split) (source : SourceId) :
    source ∈ (nativeEndpoints stage split).map PrimitiveEndpoint.source ↔
      ∃ block ∈ stage.plan.layout.blocks, source ∈ plannedLeaves block.opcode := by
  rw [← Endpoints.catalogue_sources]
  simp only [nativeEndpoints, List.map_filterMap, List.mem_filterMap, List.mem_finRange, true_and]
  apply exists_congr
  intro piece
  cases (stage.catalogue.entry piece).2.router <;> rfl

/-- The original key of an unsigned remainder is the destination. The signed
comparison additionally reads the divisor sign. -/
private def keys (op : MOpcode) : List SourceId :=
  (if op.shape = .remu then [.rdOut] else []) ++
    [.rs2, .rs2, .keysDiffer, .shouldBranch] ++
    (if (comparisonOf op).target = .signedDivisor then [.rs2] else [])

/-- The comparison supplies its two normalized digits after the keys. -/
private theorem planned_keys (op : MOpcode) (active : SparseShape.hasComparison op) :
    keys op ++ [.positionOneHot 0, .positionOneHot 1] =
      plannedComparison (comparisonOf op) := by
  rcases op with op | op <;> cases op <;> first | rfl | exact (Bool.false_ne_true active).elim

/-- Forgetting the values leaves the two digits in low-to-high order. -/
private theorem position_sources (block : Block) (position : Fin 6 → F128)
    (point : Fin block.logCapacity → F128) (values : Fin 2 → F128) :
    (positionEndpoints block position point values).map PrimitiveEndpoint.source =
      [.positionOneHot 0, .positionOneHot 1] := rfl

variable {shape : SparseShape} (reported : SparseOpenings shape)

/-- A word operation contributes its destination even without a comparison. -/
private theorem sign_sources (i : Fin shape.blocks.length) :
    (signEndpoints shape reported.draws i.val (shape.blocks.get i)).map PrimitiveEndpoint.source =
      plannedSign (shape.blocks.get i).opcode := by
  unfold signEndpoints plannedSign
  cases (shape.blocks.get i).opcode.integerClass.signExtension <;> rfl

/-- The sparse members of one block contribute just the native sources of its plan. -/
private theorem sparse_sources (i : Fin shape.blocks.length) :
    let block := shape.blocks.get i
    (if SparseShape.hasComparison block.opcode then comparisonEndpoints block (reported.block i)
      else []).map PrimitiveEndpoint.source ++
      (reported.positions i).map PrimitiveEndpoint.source = plannedSparse block.opcode := by
  intro block
  have comparison : (comparisonEndpoints block (reported.block i)).map PrimitiveEndpoint.source =
      keys block.opcode := by
    unfold comparisonEndpoints keys
    split_ifs <;> rfl
  unfold SparseOpenings.positions plannedSparse
  dsimp only
  by_cases active : SparseShape.hasComparison block.opcode = true
  · rw [← planned_keys _ active]
    by_cases decoder : SparseShape.hasDecoder block.opcode = true <;>
      simp only [block] at active decoder comparison ⊢ <;>
      simp only [active, decoder, Bool.false_eq_true, ↓reduceIte, comparison, List.map_append,
        position_sources, List.map_nil, List.append_assoc]
  · by_cases decoder : SparseShape.hasDecoder block.opcode = true <;>
      simp only [block] at active decoder ⊢ <;>
      simp only [active, decoder, Bool.false_eq_true, ↓reduceIte,
        position_sources, List.map_nil, List.nil_append]

/-- Gathering all signs first and all position digits last keeps the same sources. -/
private theorem sparse_membership (source : SourceId) :
    source ∈ reported.endpoints.map PrimitiveEndpoint.source ↔
      (∃ block ∈ shape.blocks, source ∈ plannedSign block.opcode) ∨
      ∃ block ∈ shape.blocks, source ∈ plannedSparse block.opcode := by
  have blocks (reads : MOpcode → List SourceId) :
      (∃ block ∈ shape.blocks, source ∈ reads block.opcode) ↔
        ∃ i : Fin shape.blocks.length, source ∈ reads (shape.blocks.get i).opcode := by
    constructor
    · rintro ⟨block, hb, mem⟩
      obtain ⟨i, rfl⟩ := List.mem_iff_get.mp hb
      exact ⟨i, mem⟩
    · rintro ⟨i, mem⟩
      exact ⟨_, shape.blocks.get_mem i, mem⟩
  rw [blocks, blocks]
  simp only [SparseOpenings.endpoints, List.map_append, List.mem_append, List.map_flatMap,
    List.mem_flatMap, List.mem_finRange, true_and, sign_sources, ← sparse_sources reported,
    exists_or, or_assoc]

variable {O : OracleBundle} {view : BridgeView O} (context : FrontOn view)

-- CHECK: crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic
-- fixes the list before the split. `committed_view` supplies that prepared composition.
/-- Every source in the prepared order is used by a membership claim, a normalized
leaf or a sparse endpoint, and those claims require no other sources.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic` -/
theorem prepared_front (split : context.front.stage.Split)
    (openings : SparseOpenings (context.witness split).sparse) (source : SourceId) :
    source ∈ view.composition ↔ source = .advice ∨ source = .imm ∨
      ∃ endpoint ∈ (context.witness split).endpoints context.front.stage split openings,
        endpoint.source = source := by
  rw [context.planned, prepared_mem _ _ context.front.plan.admitted.reserved,
    Prepared.planned_membership context.front.plan.admitted]
  have claims : source ∈ ((context.witness split).endpoints context.front.stage split openings).map
      PrimitiveEndpoint.source ↔ ∃ endpoint ∈
        (context.witness split).endpoints context.front.stage split openings,
          endpoint.source = source := List.mem_map
  rw [← claims, ArithmeticWitness.endpoints, List.map_append, List.mem_append,
    native_sources, sparse_membership]
  rfl

/-- Attaching the endpoints preserves the pointer table and the original commitment. -/
def withEndpoints (order : SourceOrder view.sourceCount)
    (listed : List.ofFn order.source = view.composition) :
    FrontOn ({view with registration := ⟨order, view.registration.placement⟩} : BridgeView O) where
  front := context.front
  bundle := context.bundle
  planned := listed.trans context.planned
  same := ⟨context.same.traceLength, context.same.counts, context.same.ranks,
    context.same.configuration, context.same.widths, context.same.publicRows,
    context.same.trace, context.same.indicators⟩

-- CHECK: crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer
-- verifies the order. `prepared_front` proves agreement for every split and report.
/-- Register the normalized claims without changing the prepared reads or the
projection of the original commitment. -/
theorem registered_front (split : context.front.stage.Split)
    (openings : SparseOpenings (context.witness split).sparse) :
    ∃ order : SourceOrder view.sourceCount, ∃ listed : List.ofFn order.source = view.composition,
      (withEndpoints context order listed).Registered split openings := by
  obtain ⟨order, listed, exactList⟩ := (registration_of_composition view (context.witness split)
    context.front.stage split openings).mp ⟨rfl, prepared_front context split openings⟩
  exact ⟨order, listed, exactList⟩

end BinaryJoltQed.Piop.Integer.Bridge.MachineProofs
