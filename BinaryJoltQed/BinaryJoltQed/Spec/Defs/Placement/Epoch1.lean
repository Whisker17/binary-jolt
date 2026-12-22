import BinaryJoltQed.Spec.Defs.Placement
import BinaryJoltQed.Spec.Full.Defs.Placement.Epoch1

/-!
# Epoch-1 placement of the committed records

The verifier chooses balanced native addresses, places the crossing tables and then, for
reserved M capacities, selects the addresses again together with the M record pointer. Epoch 1
keeps this search and changes its prefix. A crossing table now holds only the store's Delta
segment and the cycle and base pointer blocks, and its height follows the capacity sum of the
family's public classes. Only the Delta pieces count as packed reads when the M placement scores
word sharing.

The search reads the prefix through `Prefix`, so that it does not depend on which families
supply it. The definitions sit beside the epoch-5 ones of `Spec/Defs/Placement.lean` and reuse
its rectangles, allocator, advice layout, pointer frontier and candidate order.

## Main definitions

* `straddleSegments`, `Header.straddlePrefix`: the crossing tables.
* `Prefix`, `Header.prefix`: the segments in front of the M records and their packed reads.
* `Placement.prefixedSegments`: the exponent at each rectangle index.
* `placeCandidate`, `selectInteger`, `selectPlacement`: the search for a given prefix.
* `selectedPlacement`, `PlacementAdmitted`: the placement of an epoch-1 header.

## Main results

`Spec/Proofs/Selection/Epoch1.lean` states that a selected placement reserves the header's M
capacities and that the search succeeds within the sheet budget.
-/

namespace BinaryJoltQed.Spec

open Verifier Protocol

/-- The exponent at each rectangle index: the prefix, then the M advice and pointer segments.
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::place_native_prefix` -/
def Placement.prefixedSegments (placement : Placement) (logT : ℕ) (pre : List ℕ) : List ℕ :=
  pre ++ placement.integer.toList.flatMap (integerSegments logT)

end BinaryJoltQed.Spec

namespace BinaryJoltQed.Spec.Epoch1

open Bytecode Verifier Protocol
open Layout (ChunkWidths)

/-! ### The crossing prefix -/

/-- The rectangle exponents of a crossing family whose classes reserve `capacity` records in
total: none for an absent family. Otherwise each segment of `Full.Epoch1.straddleOffsets`
contributes one piece per rank span of the capacity, segments outermost and spans largest first.
No piece covers the implicit suffix above the capacity.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor/retained.rs::build_straddles`,
`crates/binary-jolt-arith/src/straddle/geometry.rs::Family::segments` -/
def straddleSegments (logT logKRam : ℕ) (family : StraddleFamily) (capacity : ℕ) : List ℕ :=
  (Full.Epoch1.straddleOffsets (family == .store) logT logKRam).flatMap fun offset =>
    (dyadicSpans capacity).map (· + offset)

/-- The rectangle exponents of one crossing family of the header.
`crates/binary-jolt-verifier/src/statement/straddle.rs::FamilyDescriptor::straddle_table` -/
def Header.straddlePrefix {configuration : Configuration} {logT : ℕ}
    (header : Header configuration logT) (family : StraddleFamily) : List ℕ :=
  straddleSegments logT header.logKRam.toNat family
    (header.familyReserved (Full.Epoch1.straddleKind (family == .store)))

/-- The packed-read flag of each rectangle of a crossing family. Only the pieces of the store's
Delta segment, its first segment, read packed words.
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::prefix_entries` -/
def Header.straddlePackedReads {configuration : Configuration} {logT : ℕ}
    (header : Header configuration logT) (family : StraddleFamily) : List Bool :=
  let spans := dyadicSpans (header.familyReserved (Full.Epoch1.straddleKind (family == .store)))
  (Full.Epoch1.straddleOffsets (family == .store) logT header.logKRam.toNat).zipIdx.flatMap
    fun (_, segment) => spans.map fun _ => family == .store && segment == 0

/-- The segments that precede the M records, with one packed-read flag per segment. A rectangle
index past the flags belongs to the M records.
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::prefix_entries` -/
structure Prefix where
  /-- The segment exponents in rectangle order. -/
  segments : List ℕ
  /-- Whether each segment reads packed words. -/
  packed : List Bool
  deriving DecidableEq, Repr

/-- The crossing prefix of the header: loads, then stores.
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::native_prefix_order` -/
def Header.prefix {configuration : Configuration} {logT : ℕ}
    (header : Header configuration logT) : Prefix where
  segments := StraddleFamily.all.flatMap header.straddlePrefix
  packed := StraddleFamily.all.flatMap header.straddlePackedReads

/-! ### The search -/

/-- Test a choice of native addresses and optional M digits after the prefix `pre`. Retry with
word segments first if this can align the interleaved advice at no extra sheet cost. A rectangle
index beyond the prefix flags counts as a packed read. The steps follow `Spec.placeCandidate`.
`crates/binary-jolt-arith/src/family/unified_layout.rs::PlacementInput::place`,
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::prefix_entries` -/
def placeCandidate (logT : ℕ) (pre : Prefix) (choice : AddressChoice)
    (integer : Option IntegerPlacement) : Option Candidate := do
  let (key, bytecode, ram) := choice
  let used := Layout.fixedColumns + key.2.2.1
  let layout : Placement := ⟨bytecode, ram, 0, integer, []⟩
  let segments := layout.prefixedSegments logT pre.segments
  let first := pre.packed.length
  let word := fun index => integer.any fun advice =>
    advice.inWord && first ≤ index && index < first + advice.adviceSegments.length
  let narrow := fun (rects : List Rect) => rects.zipIdx.any fun (rect, index) =>
    word index && integer.any fun advice => rect.logColumns < advice.adviceWidth + 1
  let largest ← allocate logT used segments (fun _ => false)
  let retry := if narrow largest.2 then allocate logT used segments word else none
  let (sheets, rects) := match retry with
    | some result => if result.1 ≤ largest.1 && !narrow result.2 then result else largest
    | none => largest
  let mixed := integer.isSome && rects.zipIdx.any fun (rect, index) =>
    pre.packed.getD index true && rect.row < 2 ^ logT && rect.column < (used + 63) / 64 * 64
  return ⟨{ layout with logSheets := sheets, rects := rects }, key, mixed, narrow rects⟩

/-- Select native digits and an M pointer jointly after the prefix `pre`. The steps follow
`Spec.selectInteger`.
`crates/binary-jolt-arith/src/family/unified_layout.rs::UnifiedPlan::select_with` -/
def selectInteger (logT : ℕ) (pre : Prefix) (capacities : Fin mClassCount → ℕ)
    (addresses : List AddressChoice) (interleave : Bool) : Option Candidate := do
  let advice := adviceLayout capacities interleave
  let area := fun chunks => ((pre.segments ++ integerSegments logT (advice chunks)).map (2 ^ ·)).sum
  let used := fun (choice : AddressChoice) => Layout.fixedColumns + choice.1.2.2.1
  let minimum ← (addresses.map used).min?
  let start :: upgrades ← baselinePointers logT minimum area | none
  let candidates := addresses.filterMap fun choice => do
    let sheets := fun chunks => sheetsForArea logT (used choice) (area chunks)
    guard (sheets start = sheetsForArea logT minimum (area start))
    let chunks := upgradePointer logT (Nat.clog 2 (advice start).ranks) sheets start upgrades
    placeCandidate logT pre choice (some (advice chunks))
  return ← (candidates.mergeSort Candidate.before).head?

/-- The placement for the prefix `pre` and the declared M capacities `capacities`. Without an M
reservation it keeps the best retained choice. Otherwise the capacities must fit the trace rows,
a narrowed word triggers the separate upper-segment trial, and the verifier pads the physical
ranks to a power of two only when no component of the placement cost increases. The padded rank
count can therefore exceed the declared reservation. The steps follow `Spec.selectedPlacement`.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::with_native_entries`,
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::with_integer_capacities` -/
def selectPlacement (logT : ℕ) (pre : Prefix) (capacities : Fin mClassCount → ℕ)
    (logKBytecode logKRam : ℕ) : Option Placement := do
  let addresses := chunkCandidates logKBytecode logKRam
  let retained ← ((addresses.filterMap fun choice => placeCandidate logT pre choice none).mergeSort
    Candidate.before).head?
  if (∑ opcode, capacities opcode) = 0 then return retained.placement
  guard ((∑ opcode, capacities opcode) ≤ 2 ^ logT)
  let interleaved ← selectInteger logT pre capacities addresses true
  let selected ← if interleaved.narrowed then do
      let separate ← selectInteger logT pre capacities addresses false
      pure (if separate.placement.logSheets ≤ interleaved.placement.logSheets then separate
        else interleaved)
    else pure interleaved
  let some integer := selected.placement.integer | none
  let padded := { integer with ranks := 2 ^ Nat.clog 2 integer.ranks }
  let choice := (selected.nativeKey, selected.placement.bytecodeChunks, selected.placement.ramChunks)
  if let some trial := placeCandidate logT pre choice (some padded) then
    if trial.placement.logSheets ≤ selected.placement.logSheets &&
        (!trial.mixed || selected.mixed) && (!trial.narrowed || selected.narrowed) then
      return trial.placement
  return selected.placement

/-- The placement computed for an epoch-1 header: its crossing prefix and its declared M
capacities. The live counts do not enter.
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::with_integer_capacities` -/
def selectedPlacement {configuration : Configuration} {logT : ℕ}
    (header : Header configuration logT) (logKBytecode : ℕ) : Option Placement :=
  selectPlacement logT header.prefix header.integerCapacity logKBytecode header.logKRam.toNat

/-- The placement is the one selected for the header's declared capacities, and it passes the
execution checks at its own widths. Rectangle index `i` belongs to segment `i` of the prefixed
segments, including when other segments have the same size.
`crates/binary-jolt-arith/src/family/segments.rs::Placement::from_admitted_rects`,
`crates/binary-jolt-arith/src/family/capacity/maps.rs::Reserved::bind` -/
def PlacementAdmitted (registration : Full.Epoch1.Registration) {logT : ℕ}
    (header : Header registration.configuration logT) (logKBytecode : ℕ)
    (placement : Placement) : Prop :=
  selectedPlacement header logKBytecode = some placement ∧
    LayoutFacts logKBytecode header.logKRam.toNat
      (placement.widths logKBytecode header.logKRam.toNat) ∧
    logT + placement.logSheets ≤ maxLogRows ∧
    placement.rects.map Rect.logCells = placement.prefixedSegments logT header.prefix.segments ∧
    (∀ rect ∈ placement.rects, rect.Inside (logT + placement.logSheets) ∧
      (Layout.usedColumns (placement.widths logKBytecode header.logKRam.toNat) ≤ rect.column ∨
        2 ^ logT ≤ rect.row)) ∧
    placement.rects.Pairwise Rect.Disjoint

instance (registration : Full.Epoch1.Registration) {logT : ℕ}
    (header : Header registration.configuration logT) (logKBytecode : ℕ) (placement : Placement) :
    Decidable (PlacementAdmitted registration header logKBytecode placement) := by
  unfold PlacementAdmitted; infer_instance

/-! ### Test cases -/

/-- A header of trace exponent 2 and RAM exponent 9 with one class of crossing stores (capacity 3,
one live record) and one MUL record. -/
def storeAndMul : Header Configuration.rv64imZicclsm 2 :=
  ⟨9, 0, [⟨.straddleStore 0, 3, some 1⟩, ⟨.m 0, 1, some 1⟩]⟩

-- Three store slots split the Delta segment into the spans 2 and 1.
#guard (storeAndMul.straddlePrefix .store).take 2 == [8, 7]
#guard (storeAndMul.straddlePackedReads .store).take 3 == [true, true, false]
#guard storeAndMul.straddlePrefix .load == []
-- Two store classes share one table whose height follows their capacity sum.
#guard (Header.straddlePrefix (configuration := Configuration.rv64imZicclsm) (logT := 2)
    ⟨9, 0, [⟨.straddleStore 0, 1, some 1⟩, ⟨.straddleStore 3, 2, some 0⟩]⟩ .store).take 2 ==
  [8, 7]
#guard (selectedPlacement storeAndMul 5).isSome
#guard ((selectedPlacement storeAndMul 5).bind (·.integer)).map (·.capacities) ==
  some [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]

end BinaryJoltQed.Spec.Epoch1
