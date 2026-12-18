import BinaryJoltQed.Piop.Integer.Records.Defs.Front
import BinaryJoltQed.Piop.Integer.Records.Defs.Witness

/-!
# The M records in the admitted placement

Admission selects one placement for all the record families and a BitZ plan when the
header reserves M records. The sparse front uses the same public rows, the same rectangles
after the straddle families, and the same exponent levels.

The shared advice stride includes the interleaving bit. When the two halves do
not share a word, the upper segment precedes the pointer rectangles.

## Main definitions

* `SparsePlan.UsesPlan` identifies the layout and levels of the admitted BitZ plan.
* `RecordPlacement.Selected` identifies the native trace and the exact M suffix.
* `RecordPlacement.PreservesPrefix` says that writing M records leaves every earlier
  family's cells unchanged.

## Main results

`SelectedPlacementAdmitted` and `ConfiguredHonestRecords` in `Statements.lean` relate
configured admission to the local placement checks and the honest writer.
-/

namespace BinaryJoltQed.Piop.Integer.Records

/-- Bind the header's live counts without changing the selected dimensions or class domains.
P1 intersects each span with the live prefix. Shared rows retile just the live ranks.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::bind_bigint_counts`,
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic` -/
def _root_.BinaryJoltQed.Spec.BitzPlan.boundLayout (plan : Spec.BitzPlan)
    (caps live : Fin Verifier.mClassCount → ℕ) : MLayout :=
  let capacities := fun op : MOpcode => caps op.index
  let counts := fun op : MOpcode => live op.index
  match plan.layout with
  | .primary =>
    { p1Layout capacities counts (optimalWidenMask capacities) with
      logSlots := plan.logSlots, logBits := plan.logBits }
  | .shared width =>
    let base : MLayout := ⟨counts, [], plan.logSlots, plan.logBits,
      .shared width (canonicalTiles counts), MOpcode.all.map capacities⟩
    { base with blocks := base.classBlocks }

/-- The verifier rebuilds the exact layout from the declared capacities and live counts.
This fixes the P1 spans and rectangles or the shared tiles, as well as the dimensions
and the exponent levels.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic`,
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::bind_bigint_counts` -/
def SparsePlan.UsesPlan (plan : SparsePlan) (selected : Spec.BitzPlan)
    (caps live : Fin Verifier.mClassCount → ℕ) : Prop :=
  let layout : Spec.BitzLayout := match plan.layout.placement with
    | .perClass _ => .primary
    | .shared logWidth _ => .shared logWidth
  let levels : List Spec.BitzLevel := (List.range plan.schedule.levelCount).map fun level =>
    ⟨plan.schedule.logBits level, plan.schedule.logRows level⟩
  plan.layout = selected.boundLayout caps live ∧
    selected.layout = layout ∧ selected.logSlots = plan.layout.logSlots ∧
    selected.logBits = plan.layout.logBits ∧ selected.levels = levels

namespace RecordPlacement

variable (placement : RecordPlacement)
  (admitted : Spec.Admitted placement.registration placement.logT)

/-- The segment exponents of the families before M. In scope these are precisely the two
straddle families that the header declares.
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::prefix_entries` -/
def prefixSegments : List ℕ :=
  Spec.StraddleFamily.all.flatMap fun family =>
    Spec.straddleSegments placement.logT placement.header.logKRam.toNat family
      (placement.header.familySlots family)

/-- The rectangles already assigned to the earlier families, in the order of the joint
placement. Their number is independent of the M allocation.
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::native_prefix_order` -/
def prefixRects : List Spec.Rect :=
  admitted.placement.rects.take placement.prefixSegments.length

-- CHECK: crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::word_log_stride
-- counts the interleaving bit. `selected_suffix` recovers the stride and both rank ranges.
/-- The joint placement has exactly the earlier families' rectangles followed by the M
rectangles. The shared word and pointer widths must agree with the M descriptor whenever
there are records. The span checks fix the dimensions and order of the suffix.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::m_rects`,
`crates/binary-jolt-arith/src/integer/advice.rs::AdviceLayout::word_log_stride` -/
def UsesSuffix : Prop :=
  placement.AllocationValid ∧
  ((placement.prefixRects admitted).map Spec.Rect.logCells).Perm placement.prefixSegments ∧
  admitted.placement.rects = placement.prefixRects admitted ++ placement.rectangles ∧
  (placement.ranks ≠ 0 → ∃ integer, admitted.placement.integer = some integer ∧
    integer.pointerChunks = placement.pointerChunks ∧
    (integer.adviceWidth + if integer.inWord then 1 else 0) = placement.wordLogStride ∧
    integer.ranks = placement.ranks ∧ integer.inWord = placement.interleaved ∧
    integer.upper = (if placement.mixed && !placement.interleaved then
      some (placement.wideCount, 5) else none))

/-- The placement and arithmetic plan are those selected for the admitted header.
Successful admission supplies the scope and count checks. The layout retains the declared
capacities and binds the live prefixes separately. The public rows use the
address exponents of the selected chunks, which may differ from the initial chunking
of the same addresses. Without a plan the M reservation is empty.
`crates/binary-jolt-verifier/src/statement/registration.rs::check_header_records`,
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::bind_bigint_counts`,
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected` -/
def Selected (plan : Option SparsePlan) : Prop :=
  Spec.admitHeader placement.registration admitted.base.statement placement.header
    admitted.placement admitted.bitzPlan = .ok admitted ∧
  placement.header = admitted.header ∧ placement.widths = admitted.widths ∧
  Protocol.Tables.logKRam placement.widths = admitted.base.logKRam ∧
  Protocol.Tables.logKBytecode placement.widths = admitted.base.logKBytecode ∧
  HEq placement.publicRows admitted.base.pub ∧ placement.logSheets = admitted.placement.logSheets ∧
  placement.UsesSuffix admitted ∧
  placement.capacity = (fun op => placement.header.integerCapacity op.index) ∧
  match plan, admitted.bitzPlan with
  | none, none => True
  | some sparse, some selected =>
      sparse.layout.counts = placement.counts ∧ sparse.layout.capacities = placement.capacity ∧
        sparse.UsesPlan selected placement.header.integerCapacity placement.header.integerCount
  | _, _ => False

/-- Every cell of every rectangle preceding the M suffix retains its old value. Rows of
the joint placement count through the stacked sheets of the committed witness.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::m_rects` -/
def PreservesPrefix (witness template : placement.Witness) : Prop :=
  ∀ rect ∈ placement.prefixRects admitted,
    ∀ (sheet : Fin (2 ^ placement.logSheets)) (cycle : Fin (2 ^ placement.logT))
      (column : Fin 256),
      let row := sheet.val * 2 ^ placement.logT + cycle.val
      rect.column ≤ column.val → column.val < rect.column + 2 ^ rect.logColumns →
      rect.row ≤ row → row < rect.row + 2 ^ rect.logRows →
      witness sheet cycle column = template sheet cycle column

end RecordPlacement

end BinaryJoltQed.Piop.Integer.Records
