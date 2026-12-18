import BinaryJoltQed.Constraints.Run.Defs.Geometry
import BinaryJoltQed.Piop.Integer.Bridge.Defs.Coverage
import BinaryJoltQed.Piop.Integer.Records.Defs.Sparse
import BinaryJoltQed.Verifier.ProofHeader

/-!
# The M equations on a configured witness

The public census determines the live ranks shared by the pointer and advice tables. The front
may give each class its own padded block or use those shared ranks directly. Both layouts read
the same records, with operands and destination taken from the cycle named by the pointer.

## Main definitions

* `encodeIntegerFields`, `recordChecks`: the encoder and checks for the machine relation.
* `recordTiles`, `sharedMass`, `sharedCoefficientAt`: the shared placement and its query weights.
* `ConfiguredLayout`, `ConfiguredLayout.witnessBits`: the admitted census and the logical bits.
* `ConfiguredLayout.BridgeHolds`: the pointer, membership and coverage identities on the trace.

## Main results

The statements are in `Piop/Integer/ConfiguredStatements.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer

open Interactive Records Verifier.Transcript
open Protocol.Layout (ChunkWidths)
open Protocol.Tables (PublicRows logKRam logKBytecode)

/-- The advice and flags of a division with a comparison. The highest bit where the keys
differ certifies their order. Equal keys have position zero.
`crates/binary-jolt-arith/src/integer/encoding.rs::Recipe::certificate` -/
def comparisonFields (advice leftKey rightKey : ℕ) (zeroDivisor overflow : Bool) :
    Constraints.Run.IntegerFields :=
  let difference := leftKey ^^^ rightKey
  ⟨BitVec.ofNat 64 advice, Fin.ofNat 64 difference.log2, zeroDivisor, overflow,
    decide (difference ≠ 0)⟩

/-- **The honest fields of all thirteen M operations.** Products store the unused half.
Unsigned division and remainder store the other result. Signed division compares the remainder
magnitude with the divisor's complemented key. Signed remainder packs the quotient magnitude
above the gap $|b| - |r| - 1$, using the gap's bit length as the split position.
`crates/binary-jolt-arith/src/integer/encoding.rs::Recipe::encode` -/
def encodeIntegerFields : Constraints.Run.IntegerEncoder := fun opcode first second =>
  let width := MOpcode.width opcode
  let modulus := 2 ^ width
  let left := truncate width first.toNat
  let right := truncate width second.toNat
  let zeroDivisor := decide (right = 0)
  let dividend := if signOf width left then modulus - left else left
  let divisor := if signOf width right then modulus - right else right
  match MOpcode.shape opcode with
  | .mul => ⟨BitVec.ofNat 64 (left * right / modulus), 0, false, false, false⟩
  | .mulhu | .mulh | .mulhsu =>
      ⟨BitVec.ofNat 64 (left * right % modulus), 0, false, false, false⟩
  | .divu | .remu =>
      let quotient := if zeroDivisor then modulus - 1 else left / right
      let remainder := left % right
      let advice := if MOpcode.shape opcode = .divu then remainder else quotient
      comparisonFields advice remainder right zeroDivisor false
  | .div =>
      let key := if signOf width right then modulus - 1 - right else right
      let overflow := decide (left = 2 ^ (width - 1) ∧ right = modulus - 1)
      comparisonFields (dividend % divisor) (dividend % divisor) key zeroDivisor overflow
  | .rem =>
      let gap := divisor - dividend % divisor - 1
      let split := if gap = 0 then 0 else gap.log2 + 1
      let packed := gap + (dividend / divisor) * 2 ^ split
      ⟨BitVec.ofNat 64 packed, Fin.ofNat 64 split, zeroDivisor, false, false⟩

/-- A machine record as the operands, destination, advice and flags that its class reads.
The cycle pointer determines the operands before this conversion.
`crates/binary-jolt-arith/src/integer/rv64m.rs::Record` -/
def classRecord (record : Constraints.Run.MRecord) : MRecord :=
  ⟨record.rs1, record.rs2, record.rd, record.fields.advice, record.fields.position,
    record.fields.zeroDivisor, record.fields.overflow, record.fields.keysDiffer⟩

/-- The integer and sparse checks on a machine record, including the signed guards, the
packed remainder views and the W sign extension.
`crates/binary-jolt-arith/src/integer/rv64m.rs::Shape::class` -/
def recordChecks (record : Constraints.Run.MRecord) : Prop :=
  MRecordChecks record.op (classRecord record)

/-- The M records of a single opcode, in decreasing powers of two. For each set bit $h$ of
its count, the tile begins after the records of the higher set bits.
`crates/binary-jolt-arith/src/family/dyadic_tiles.rs::DyadicTiledTable::from_counts` -/
def classTiles (opcode : MOpcode) (count : ℕ) : List SharedTile :=
  ((List.range 32).reverse.filter fun height => count.testBit height).map fun height =>
    ⟨opcode, count - count % 2 ^ (height + 1), height, 0⟩

/-- Place the sorted tiles consecutively starting at the given global rank.
`crates/binary-jolt-arith/src/family/dyadic_tiles.rs::DyadicTiledTable::from_counts` -/
def placeTiles (start : ℕ) : List SharedTile → List SharedTile
  | [] => []
  | tile :: rest => { tile with offset := start } :: placeTiles (start + 2 ^ tile.logSize) rest

/-- The live tiles in decreasing size, with ties in opcode order. The header counts fit in
32 bits. The bridge uses these ranks even when the prime-field checks use per-class blocks.
`crates/binary-jolt-arith/src/family/dyadic_tiles.rs::DyadicTiledTable::rv64m` -/
def recordTiles (counts : MOpcode → ℕ) : List SharedTile :=
  placeTiles 0 ((MOpcode.all.flatMap fun opcode => classTiles opcode (counts opcode)).mergeSort
    fun first second => decide (second.logSize ≤ first.logSize))

/-- A class's live weight at the record point. Each tile fixes the high coordinates and
sums out the low ones. A second point contributes the equality polynomial on the free
coordinates and a second weight on the fixed coordinates.
`crates/binary-jolt-verifier/src/bitz/piop/query.rs::shared_masses` -/
def sharedMass {R : Type} [CommRing R] {logSlots : ℕ} (tiles : List SharedTile)
    (opcode : MOpcode) (point : Fin logSlots → R) (rows : Option (Fin logSlots → R)) : R :=
  ((tiles.filter fun tile => decide (tile.opcode = opcode)).map fun tile =>
    let height := tile.logSize
    let high := fun coordinates : Fin logSlots → R =>
      cubeWeight (subPoint coordinates height (logSlots - height)) (tile.offset / 2 ^ height)
    high point * match rows with
      | none => 1
      | some other => high other * Records.pointEq (subPoint point 0 height) (subPoint other 0 height)
  ).sum

/-- The weight of the bit point in the shared layout. The low coordinates select a logical
column, with weight zero beyond the class width. The high coordinates supply the second
record point of `sharedMass`.
`crates/binary-jolt-verifier/src/bitz/piop/weight/mod.rs::shared_coefficient` -/
def sharedCoefficientAt {R : Type} [CommRing R] (layout : MLayout) (logWidth : ℕ)
    (tiles : List SharedTile) (recordPoint : Fin layout.logSlots → R)
    (bitPoint : Fin layout.logBits → R) (claimWeight : ℕ → R) : R :=
  let rows := subPoint bitPoint logWidth layout.logSlots
  (layout.blocks.map fun block =>
    sharedMass tiles block.opcode recordPoint (some rows) *
      ∑ column ∈ Finset.range block.opcode.integerClass.logicalBits,
        cubeWeight (subPoint bitPoint 0 logWidth) column *
          classBitWeight block.opcode claimWeight column).sum

/-- **A live M layout for a configured run.** The header counts fix the live population of
the committed sheets and the front. Only M and unaligned loads and stores can be enabled.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout` -/
structure ConfiguredLayout where
  /-- The public trace exponent. -/
  logT : ℕ
  /-- The instruction extensions selected by admission. -/
  configuration : Bytecode.Configuration
  /-- With M present, only Zicclsm can accompany it. -/
  supported : configuration.m = true ∧ configuration.zbc = false ∧
    configuration.xgf128 = false ∧ configuration.xkeccak = false ∧ configuration.xbigint = false
  /-- The counts of the public header. -/
  header : Verifier.ClassCounts configuration logT
  /-- The placement of the original committed sheets. -/
  geometry : Constraints.Run.WitnessGeometry (2 ^ logT)
  /-- The chunk widths of the native table. -/
  widths : ChunkWidths
  /-- The public rows that supply the fetched instruction and register names. -/
  pub : PublicRows (logKRam widths) (logKBytecode widths)
  /-- The logical placement of the front. -/
  layout : MLayout
  /-- The header lists the counts in opcode order. -/
  census : ∀ opcode : MOpcode, layout.counts opcode =
    (header.integer.toOption.map fun counts => (counts.get opcode.index).toNat).getD 0
  /-- The original commitment contains the same live records. -/
  population : geometry.integerLive = layout.counts
  /-- Physical and logical layouts use the same reservation.
  `crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic` -/
  reservation : geometry.integerCapacity = layout.capacities
  /-- The physical capacities suffice for the live records. -/
  capacities : geometry.Admitted
  /-- The front has at least one reserved class and valid block dimensions and positions. -/
  admitted : layout.Admitted
  /-- Shared slots have the same order as the records of the original commitment. -/
  canonical : ∀ logWidth tiles, layout.placement = .shared logWidth tiles →
    tiles = recordTiles layout.counts
  /-- The residual bound for every Boolean assignment, supplied by `MLayoutResidualBounded`. -/
  bounded : layout.ResidualBounded

namespace ConfiguredLayout

variable (plan : ConfiguredLayout)

/-- The class equations and zero forms of the admitted slots, including the guard equations.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::equation_slots` -/
def system : IntegerSystem := plan.layout.toIntegerSystem plan.bounded

/-- The logical vector of a record family, with honest padding in each per-class block.
`crates/binary-jolt-arith/src/integer/rv64m.rs::MOpcode::dummy` -/
def bitsOf (records : MOpcode → ℕ → MRecord) : plan.system.Bits :=
  plan.layout.logicalVector records

/-- The original committed witness, indexed by sheet, cycle and column. -/
abbrev Witness := Fin (2 ^ plan.geometry.logSheets) → Fin (2 ^ plan.logT) → Fin 256 → Bool

/-- Sheet zero contains the native trace that supplies the virtual operands. -/
def native (witness : plan.Witness) : Fin (2 ^ plan.logT) → Fin 256 → Bool :=
  witness ⟨0, Nat.two_pow_pos _⟩

/-- The decoded records of one class in local rank order.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement` -/
def decoded (witness : plan.Witness) (opcode : MOpcode) : List Constraints.Run.CommittedMRecord :=
  (plan.geometry.decodeInteger witness).filter fun record => decide (record.op = opcode)

/-- The committed record supplies the advice. The operands, destination, position and flags
come from the named cycle. A missing record or out-of-range pointer gives a dummy record
but cannot satisfy `BridgeHolds`.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId` -/
def recordsOf (witness : plan.Witness) (opcode : MOpcode) (index : ℕ) : MRecord :=
  match (plan.decoded witness opcode)[index]? with
  | none => dummyRecord opcode
  | some record =>
    if hCycle : record.cycle < 2 ^ plan.logT then
      classRecord (record.virtualize (plan.native witness) plan.widths plan.pub hCycle)
    else dummyRecord opcode

/-- The front reads the views of the decoded and virtualized records at their assigned bits.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout` -/
def witnessBits (witness : plan.Witness) : plan.system.Bits :=
  plan.bitsOf (plan.recordsOf witness)

/-- The sparse checks read the same records as the front, with the public padding record in
every unused position of a block.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparseGeometry` -/
def sparseSources (witness : plan.Witness) (shape : SparseShape)
    (auxiliary : ℕ → SparseField) : SparseSources shape where
  live := plan.recordsOf witness
  auxiliaryTable := auxiliary

/-- The opcode and local index of a global rank of the original commitment.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::tiles` -/
def rankRecord (rank : ℕ) : Option (MOpcode × ℕ) :=
  ((recordTiles plan.layout.counts).find? fun tile =>
    decide (tile.offset ≤ rank ∧ rank < tile.offset + 2 ^ tile.logSize)).map fun tile =>
      (tile.opcode, tile.localStart + (rank - tile.offset))

/-- The public row fetched at the cycle. Its immediate distinguishes the thirteen M operations.
`crates/binary-jolt-arith/src/bytecode/mode.rs::Mode::code` -/
def row (witness : plan.Witness) :=
  Constraints.Run.laneRow plan.configuration (plan.native witness) plan.widths plan.pub

/-- **The bridge obligations before random batching.** The membership claims check the
opcode of every live pointer. The coverage equation in characteristic two forces an odd number
of pointers at each advice row. In this configuration no other family contributes advice.
The native identities specify the two source tables that membership reads.
`crates/binary-jolt-verifier/src/bitz/bridge/classes.rs::membership_at`,
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage` -/
structure BridgeHolds (witness : plan.Witness) {bundle : OracleBundle}
    (view : Bridge.BridgeView bundle) (data : bundle.Data) : Prop where
  /-- The cycle points range over the public trace. -/
  traceLength : view.logT = plan.logT
  /-- The live ranks are the prefix occupied by the header's records. -/
  live : view.live = (MOpcode.all.map plan.layout.counts).sum
  /-- Every class has exactly the advertised number of records. -/
  counts : ∀ opcode, (plan.decoded witness opcode).length = plan.layout.counts opcode
  /-- Each rank has its class code and the one-hot pointer of the decoded record. -/
  pointers : ∀ rank : Fin (2 ^ view.logRecords), rank.val < view.live →
    ∃ (opcode : MOpcode) (index : ℕ) (record : Constraints.Run.CommittedMRecord),
      plan.rankRecord rank = some (opcode, index) ∧ index < plan.layout.counts opcode ∧
      (plan.decoded witness opcode)[index]? = some record ∧
      view.registration.recordCode rank = opcode.index.val ∧ record.cycle < 2 ^ plan.logT ∧
      ∀ cycle, view.pointerIndicator data rank cycle =
        if cycle.val = record.cycle then 1 else 0
  /-- The selector and packed immediate are the ones of the fetched row. -/
  nativeSources : ∀ cycle : Fin (2 ^ view.logT),
    let time := Fin.cast (congrArg (2 ^ ·) traceLength) cycle
    let fetched := plan.row witness time
    view.adviceTable data cycle = (if fetched.variant = some .ADVICE then 1 else 0) ∧
    view.sourceTable view.registration.adviceSource data ⟨0, Nat.two_pow_pos _⟩ cycle =
      view.adviceTable data cycle ∧
    (∑ bit, Bridge.bitPacking bit * view.sourceTable view.registration.immSource data bit cycle) =
      Bridge.rawField fetched.imm.toNat
  /-- The gather and pointer checks bind the virtual sources to native sources. -/
  agreement : Bridge.VirtualAgreesWithTrace view data
  /-- The membership checks bind each live rank to its class. -/
  membership : Bridge.MembershipHolds view data
  /-- The cycle count of live M pointers accounts for every advice row. -/
  coverage : ∀ cycle, Bridge.liveCountTable view data cycle = view.adviceTable data cycle

end ConfiguredLayout

end BinaryJoltQed.Piop.Integer
