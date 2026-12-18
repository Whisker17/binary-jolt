import BinaryJoltQed.Piop.Integer.Records.Defs.Prepared

/-!
# Public inputs of the committed M bridge

The public program and straddle families are fixed before the verifier reads any M
rectangle. Registration and the pointer layout come from the selected placement.

## Main definitions

* `BridgeProgram` supplies the public inputs shared by the sparse front and the bridge.
* `RecordPlacement.ReadsDigits` compares the stored bits at each written rank.

## Main results

`RecordPlacement.committed_bridge` constructs the view for all data of the original bundle.
-/

namespace BinaryJoltQed.Piop.Integer.Records

open Interactive

-- CHECK: crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer
-- takes the program from admission. `selected_program` uses `prepared_order` for its source list.
/-- The native program and straddle inputs of the bridge. The reservation determines the
read plan before the verifier binds live counts.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic` -/
structure BridgeProgram (placement : RecordPlacement) (bundle : OracleBundle) where
  /-- Dimensions and address chunks of the native verifier. -/
  admitted : Verifier.Admitted
  /-- Public bytecode in the program's configuration. -/
  bytecode : Memory.Bytecode.NativeConfiguration admitted
  /-- The M bridge is present, with optional misaligned accesses. -/
  configured : bytecode.configuration = { Bytecode.Configuration.rv64i with
    m := true, zicclsm := bytecode.configuration.zicclsm }
  /-- The placement uses the same trace length. -/
  traceLength : admitted.logT = placement.logT
  /-- The row codec uses the descriptor's configuration. -/
  configuration : bytecode.configuration = placement.registration.configuration
  /-- Both decoders use the same chunks. -/
  widths : admitted.widths = placement.widths
  /-- Both decoders use the same public rows. -/
  publicRows : HEq bytecode.pub placement.publicRows
  /-- Number of distinct sources in the prepared read plan. -/
  sourceCount : ℕ
  /-- The original source order, before receiving the pending claims. -/
  order : Bridge.SourceOrder sourceCount
  /-- The pinned catalogue fixes the entire enumeration before any claims arrive. -/
  planned : List.ofFn order.source = preparedComposition placement.capacity
  /-- Whether the load family is present. -/
  load : Bool
  /-- Whether the store family is present. -/
  store : Bool
  /-- Loads crossing a word boundary require Zicclsm. -/
  loadEnabled : load → bytecode.configuration.zicclsm
  /-- Stores crossing a word boundary require Zicclsm. -/
  storeEnabled : store → bytecode.configuration.zicclsm
  /-- The straddle records decoded from the original commitment. -/
  straddles : bundle.Data → List Rv64i.StraddleRecord

-- CHECK: crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer
-- preserves the composition fixed before registration. `committed_bridge` realizes this context.
/-- Packing the M rectangles leaves the program, prepared reads and straddle families unchanged. -/
def BridgeProgram.Matches {p : RecordPlacement} {bundle : OracleBundle}
    (program : BridgeProgram p bundle) (view : Bridge.BridgeView bundle) : Prop :=
  view.admitted = program.admitted ∧ HEq view.bytecode program.bytecode ∧
  view.composition = List.ofFn program.order.source ∧
  view.straddleLoad = program.load ∧ view.straddleStore = program.store ∧
  view.straddles = program.straddles

-- CHECK: crates/binary-jolt-prover/src/bitz/placement.rs::write_blocks writes each nonzero
-- digit at its global rank. `RecordPlacement.committed_bridge` gives the read at that address.
/-- Every written pointer, including a padding pointer, has its original stored digits. -/
def RecordPlacement.ReadsDigits (placement : RecordPlacement) {bundle : OracleBundle}
    (read : bundle.Data → placement.Witness) (view : Bridge.BridgeView bundle) : Prop :=
  ∀ data (rank : Fin (2 ^ view.logRecords)) (cycle : Fin (2 ^ placement.logT)),
    placement.PointsTo (read data) rank.val cycle →
    ∀ digit entry, view.pointer.stored data rank digit entry =
      if cycle.val / 2 ^ view.pointer.start digit % 2 ^ view.pointer.width digit =
        entry.val + 1 then 1 else 0

end BinaryJoltQed.Piop.Integer.Records
