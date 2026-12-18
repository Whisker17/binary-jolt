import BinaryJoltQed.Piop.Integer.Bridge.Defs.Endpoints
import BinaryJoltQed.Piop.Integer.Defs.Placement
import BinaryJoltQed.Piop.Integer.Defs.Routing

/-!
# Reading the arithmetic front and the bridge from one commitment

The front visits live records in class order. Coverage visits the same records in
tile order. Both start with the original sheets and the auxiliary payload.

## Main definitions

* `packedPlan` decodes the advice and pointer at each live physical rank.
* `CommittedFront.stage` projects the original sheets to the logical bits.
* `FrontOn.witness` reads the advice and partials of that stage for the bridge.

## Main results

`EndpointRegistrationIff` transfers the registered claims to the front's output language.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge

open Interactive Records

variable {plan : ConfiguredLayout} (packing : plan.Packing)

-- CHECK: crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::tiles
-- assigns the shared rank. `packed_record` identifies the resulting class-local lookup.
/-- The class fixes the width of the advice at a live index. Its pointer names the
cycle that supplies the other fields. -/
def packedRecord (sheets : packing.placement.Witness) (opcode : MOpcode) (index : ℕ) :
    Constraints.Run.CommittedMRecord :=
  ⟨(packing.placement.pointer sheets opcode index).val, opcode,
    (packing.placement.advice sheets opcode index).setWidth (Constraints.Run.MOp.width opcode)⟩

-- CHECK: crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer
-- uses the original commitment. `committed_vector` proves agreement on its live records.
/-- Decode precisely the live prefix of each class. The header, capacity, native
trace and straddle decoder are unchanged.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::with_live_counts` -/
def packedPlan : ConfiguredLayout :=
  let decode := fun sheets => MOpcode.all.flatMap fun opcode =>
    (List.range (plan.layout.counts opcode)).map (packedRecord packing sheets opcode)
  { plan with
    geometry := { plan.geometry with decodeInteger := decode }
    population := plan.population
    reservation := plan.reservation
    capacities := plan.capacities }

-- CHECK: crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream
-- uses the original sheets. `committedFront` constructs the projection by querying their bits.
/-- The configured arithmetic inputs and query map on the selected placement.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream` -/
structure CommittedFront where
  /-- The configured header, records and arithmetic layout. -/
  plan : ConfiguredLayout
  /-- The selected M rectangles. -/
  packing : plan.Packing
  /-- The header and placement have passed admission. -/
  admitted : packing.placement.Admitted
  /-- The exponent schedule of the reserved layout.
  `crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected` -/
  levels : ExponentSchedule plan.system.logBits
  /-- The logical partition at the last layer. -/
  sources : LogicalSources plan.system.logBits
  /-- The corresponding physical sources in split order. -/
  catalogue : SourceCatalogue plan sources
  /-- The public statement of the preceding stage. -/
  Stage : Type
  /-- Earlier identities retained by the front. -/
  carried : Set (Stage × packing.placement.Witness)
  /-- The logical vector is accessible from the committed sheets. -/
  projection : OracleMap (OracleBundle.of packing.placement.Witness (recordInterface packing.placement))
    (integerBitsOracle plan.system)
  /-- Every query uses the physical decoder, including on dishonest commitments. -/
  projection_eq : ∀ sheets, projection.f sheets = (packedPlan packing).witnessBits sheets

/-- The front retains the original sheets and extends them by its auxiliary payload.
`crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::commit_stream` -/
def CommittedFront.stage (front : CommittedFront) : IntegerStage where
  plan := packedPlan front.packing
  levels := front.levels
  sources := front.sources
  catalogue := ⟨front.catalogue.entry, front.catalogue.order, front.catalogue.kind⟩
  Stage := front.Stage
  bundle := OracleBundle.of front.packing.placement.Witness (recordInterface front.packing.placement)
  witness := id
  projection := front.projection
  projection_eq := front.projection_eq
  carried := front.carried

variable {O : OracleBundle} {view : BridgeView O}

-- CHECK: crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer
-- uses the front's placement and original commitment. `committed_view` supplies both equalities.
/-- The bridge reads the original component of the front's output bundle. Equality
of bundles fixes the projection on every input, including malformed prover data.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer` -/
structure FrontOn (view : BridgeView O) where
  /-- The arithmetic front of this verification. -/
  front : CommittedFront
  /-- The preceding stage retained the same oracles. -/
  bundle : O = front.stage.extended
  /-- The verifier prepares gather sources from the declared capacities.
  `crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic` -/
  planned : view.composition = preparedComposition front.plan.layout.capacities
  /-- The trace and pointer reads come from the original sheets. -/
  same : front.packing.placement.SameCommitment
    (fun data => (cast (congrArg OracleBundle.Data bundle) data).1) view

namespace FrontOn

variable (context : FrontOn view)

/-- The original sheets and the partial tables returned by the front. -/
def data (input : O.Data) : context.front.stage.extended.Data :=
  cast (congrArg OracleBundle.Data context.bundle) input

-- CHECK: crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream
-- takes the sparse prologue and partials from this front. `committed_vector` identifies the bits.
/-- The bridge reads the advice on the original sheets and the partials on the
auxiliary commitment. The same split fixes all sparse dimensions. -/
def witness (split : context.front.stage.Split) : ArithmeticWitness view where
  layout := context.front.plan.layout
  admitted := context.front.plan.admitted
  counts := (funext fun opcode => (context.front.packing.live opcode).symm).trans
    context.same.counts.symm
  sparse := context.front.stage.sparseShape split
  blocks := rfl
  advice input := context.front.packing.placement.advice (context.data input).1
  auxiliary input := packedAuxiliary context.front.levels (context.data input).2

end FrontOn

end BinaryJoltQed.Piop.Integer.Bridge
