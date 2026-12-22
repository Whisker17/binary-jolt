import BinaryJoltQed.Piop.Composition.Defs.Reduction.Front
import BinaryJoltQed.Piop.Integer.Bridge.Defs.Arithmetic.Plan

/-!
# Reading M after the epoch-1 crossing tables

The arithmetic reader still takes a registration and record entries in the earlier
format. Only their M counts and capacities enter the physical layout. The epoch-1
header supplies every rectangle, including the offset of the first advice word.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Integer Integer.Bridge Integer.Records

-- keep: (b) the earlier placement reserves old words and flags before the M words.
#guard (Spec.straddleSegments 8 10 .load 1).length == 45
#guard (Spec.Epoch1.straddleSegments 8 10 .load 1).length == 18
#guard (Spec.straddleSegments 8 10 .store 1).length == 31
#guard (Spec.Epoch1.straddleSegments 8 10 .store 1).length == 19

/-- Public inputs for the M reader. The compatibility conditions on the registration
and entries are separate from placement admission. In particular, no second packing
of the crossing tables is required.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::with_live_counts` -/
structure FrontPacking where
  /-- The admitted epoch-1 placement. -/
  frame : Spec.Epoch1.PlacedHeader
  /-- The selected M reservation, even for an empty live prefix. -/
  integer : Spec.IntegerPlacement
  /-- Selection precedes binding the live counts. -/
  selected : frame.placement.integer = some integer
  /-- Logical layout and public program used by the arithmetic argument. -/
  layout : ConfiguredLayout
  /-- The execution and arithmetic arguments use the same configuration. -/
  configuration : layout.configuration = frame.registration.configuration
  /-- Both readers index cycles in the same trace. -/
  time : layout.logT = frame.logT
  /-- Both readers index the same sheets. -/
  sheets : layout.geometry.logSheets = frame.placement.logSheets
  /-- The native columns end at the same position. -/
  widths : layout.widths = frame.widths
  /-- The logical blocks reserve the header capacities. -/
  capacities : layout.layout.capacities = fun op => frame.header.integerCapacity op.index
  /-- The header fixes the live records within each block. -/
  census : ∀ op, layout.layout.counts op = frame.header.integerCount op.index
  /-- Registration in the format required by the record decoder. -/
  registration : Spec.Registration
  /-- Entries for that registration. -/
  records : Full.RecordEntries
  /-- The decoder sees the same live M entries. -/
  live : ∀ op : MOpcode, records.liveCount (.m op.index) = layout.layout.counts op
  /-- The decoder sees the same reservation of each M class. -/
  reserved : ∀ op : MOpcode, records.capacityOf (.m op.index) = frame.header.integerCapacity op.index

namespace FrontPacking

variable (input : FrontPacking)

/-- Drop exactly the epoch-1 prefix, including every rank span of both families.
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::place_native_prefix`,
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::m_rects` -/
def packing : input.layout.Packing :=
  ⟨input.registration, input.frame.header.logKRam, input.frame.header.finalPc, input.records,
    decide ((∑ i, input.frame.header.integerCapacity i) ≠ input.integer.ranks),
    input.integer.inWord, input.integer.pointerChunks,
    input.frame.placement.rects.drop input.frame.header.prefix.segments.length, input.live⟩

/-- Checks still needed for the older record decoder. These do not assert that a
placement search with the earlier crossing tables would give the same rectangles. -/
structure ReaderValid : Prop where
  /-- The arithmetic configuration is in scope. -/
  scope : input.layout.configuration.InScope
  /-- The registration accepts the supplied entries, including their capacity charge. -/
  entries : Spec.recordsAdmitted input.packing.placement.registration input.layout.logT
    input.records = true
  /-- The trace fits the decoder. -/
  trace : 1 ≤ input.layout.logT ∧ input.layout.logT ≤ 31
  /-- The public row reader accepts the native widths. -/
  native : Protocol.Layout.Admissible input.layout.widths

/-- Physical spans read by the arithmetic projection, in commitment order.
`crates/binary-jolt-verifier/src/bitz/front.rs::advice_claims` -/
def physical : MPlacement (packedPlan input.packing) :=
  let p := input.packing.placement
  let afterWords := p.rectangles.drop p.sharedSpans.length
  { advice := spans p.sharedSpans p.rectangles
    pointers := spans p.pointerSpans (afterWords.drop p.upperSpans.length)
    allowInWord := p.interleaved
    capacities := p.capacity
    upper := spans p.upperSpans afterWords }

/-- The schedule on the configured layout, with the auxiliary capacity computed
from its levels. -/
def sparse (levels : ExponentSchedule input.layout.system.logBits) : SparsePlan :=
  let plan : SparsePlan := ⟨input.layout.layout, levels, none⟩
  { plan with rootCapacity := plan.capacity }

/-- The verifier recomputes the plan from the reservation and binds the live
counts before it chooses the single-level or multilevel verifier.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected` -/
structure Arithmetic where
  /-- The prime source and exponent chain. -/
  plan : Spec.BitzPlan
  /-- Selection uses the entire reservation. -/
  chosen : Spec.selectedPlan input.frame.header.integerCapacity = some plan
  /-- Levels for the configured layout. -/
  levels : ExponentSchedule input.layout.system.logBits
  /-- The logical layout and the levels come from the same plan. -/
  recovered : arithmeticPlan input.frame.header.integerCapacity input.frame.header.integerCount
    plan = some (input.sparse levels)
  /-- The physical sources are ordered by their first primitive reads. -/
  catalogue : SourceCatalogue input.layout (input.sparse levels).leafSources

end FrontPacking

end BinaryJoltQed.Piop.Composition.Epoch1
