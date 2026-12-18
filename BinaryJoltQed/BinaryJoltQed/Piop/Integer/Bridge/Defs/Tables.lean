import BinaryJoltQed.Constraints.Run.Defs.Tables
import BinaryJoltQed.Piop.Integer.Bridge.Defs.Pointer
import BinaryJoltQed.Piop.Integer.Bridge.Defs.Sources
import BinaryJoltQed.Piop.Memory.Bytecode.Defs.Configured
import BinaryJoltQed.Protocol.Constraints.Entries

/-!
# The tables that the bridge reads

The integer argument leaves its claims on *virtual sources*: the operands of the M records, each
record read at the cycle its pointer names. The bridge ties these claims to claims on the trace's
*native sources* (a register word, a lane bit) at the router's points. This file fixes how the
bridge reads the committed data, as functions of the oracle data `O.Data` of a batch, so that
every protocol of the bridge works over the oracle bundle of the batch that runs it.

A word source is a table over the $2^6 = 64$ word bits and the $2^{\log T}$ cycles. Its
multilinear extension has six word-bit variables and then $\log T$ cycle variables, each set
least significant bit first. The records form a space of $2^m$ slots, of which the first `live`
are live.

## Main definitions

* `wordBits`, `bitValue`, `rawField`: the word-bit count and field constants.
* `cubeWeightPolynomial`, `tableExtension`, `wordCycleExtension`: multilinear extensions as
  Mathlib polynomials.
* `boundedPolynomial`: a polynomial, cut to zero when it exceeds a degree bound.
* `liveMass`, `liveMask`: the extension of the live-record indicator.
* `BridgeView`: what the bridge reads of the committed data.
* `virtualClaim`, `weightAtBit`, `pushedWeightTable`, `liveCountTable`: the claims and tables of
  the bridge.
* `VirtualAgreesWithTrace`, `WeightsOnLive`: the conditions that tie the virtual sources to the
  trace.

## Main results

The bridge statements derive `PointedRowsAgree` and `ActiveRowsCovered` from the pointer,
membership and coverage equations.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge

open Interactive Verifier.Transcript BinaryJoltQed.Protocol Records

/-- Bit `k` of `index` as a field element, `0` or `1`. -/
def bitValue (index k : ℕ) : F128 := if index.testBit k then 1 else 0

/-- The field element whose 128-bit coefficient vector is the binary expansion of `value`, the
Rust `F128::from_raw`. -/
def rawField (value : ℕ) : F128 := BF128Ghash.ofBitVec (BitVec.ofNat 128 value)

/-- The equality polynomial of the Boolean index `index` in `count` variables, least significant
bit first: $\prod_k (X_k$ if bit $k$ of the index is set, else $1 - X_k)$. It is $1$ at the
index's vertex and $0$ at every other vertex. -/
def cubeWeightPolynomial (count index : ℕ) : MvPolynomial (Fin count) F128 :=
  ∏ k : Fin count, if index.testBit k then MvPolynomial.X k else 1 - MvPolynomial.X k

/-- The multilinear extension of a table on $\{0,1\}^{count}$ as a polynomial:
$\sum_i t(i) \, \mathrm{eq}(X, i)$. -/
def tableExtension {count : ℕ} (table : Fin (2 ^ count) → F128) :
    MvPolynomial (Fin count) F128 :=
  ∑ index : Fin (2 ^ count), MvPolynomial.C (table index) * cubeWeightPolynomial count index

/-- The multilinear extension of a table over word bits and cycles, a polynomial in the six
word-bit variables (`Sum.inl`) and the $\log T$ cycle variables (`Sum.inr`). -/
def wordCycleExtension {logT : ℕ} (table : Fin (2 ^ wordBits) → Fin (2 ^ logT) → F128) :
    MvPolynomial (Fin wordBits ⊕ Fin logT) F128 :=
  ∑ bit : Fin (2 ^ wordBits), ∑ cycle : Fin (2 ^ logT),
    MvPolynomial.C (table bit cycle) *
      MvPolynomial.rename Sum.inl (cubeWeightPolynomial wordBits bit) *
      MvPolynomial.rename Sum.inr (cubeWeightPolynomial logT cycle)

/-- The polynomial `polynomial` when every variable has degree at most `bound` in it, and `0`
otherwise. A hosted member must respect its degrees; every summand of the bridge does
(`GatherSummandsBounded`, `RecordSummandBounded`), so the cut is never taken. It only lets the
members be defined before that is proved, as `Hosted.boundedInput` does for the host summand. -/
def boundedPolynomial {σ : Type} [DecidableEq σ] (bound : ℕ)
    (polynomial : MvPolynomial σ F128) : MvPolynomial σ F128 :=
  open Classical in
  if ∀ coordinate, polynomial.degreeOf coordinate ≤ bound then polynomial else 0

/-- A bounded polynomial has degree at most its bound in every variable. -/
theorem degreeOf_boundedPolynomial_le {σ : Type} [DecidableEq σ] (bound : ℕ)
    (polynomial : MvPolynomial σ F128) (coordinate : σ) :
    (boundedPolynomial bound polynomial).degreeOf coordinate ≤ bound := by
  unfold boundedPolynomial
  split_ifs with hBound
  · exact hBound coordinate
  · rw [MvPolynomial.degreeOf_zero]; exact Nat.zero_le _

/-- **The live mass** at the record point $\tau$: $\sum_{i < \mathit{live}} \mathrm{eq}(\tau, i)$,
the extension of the live-record indicator $[i < \mathit{live}]$.
`crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::prefix_mass` -/
def liveMass {count : ℕ} (point : Fin count → F128) (live : ℕ) : F128 :=
  ∑ index ∈ Finset.range live, cubeWeight point index

/-- The live-record indicator's extension as a polynomial in the record variables. -/
def liveMask (count live : ℕ) : MvPolynomial (Fin count) F128 :=
  ∑ index ∈ Finset.range live, cubeWeightPolynomial count index

/-- The configured public rows, record placement and pointer columns of a reserved M table.
The pointer layout gives the Boolean commitment. The sources, reads and pointers below all
use that commitment. The machine decodes the mode of the fetched public row.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage` -/
structure BridgeView (O : OracleBundle) where
  /-- The admitted dimensions and address chunks. -/
  admitted : Verifier.Admitted
  /-- The public rows encoded for the native configuration. -/
  bytecode : Memory.Bytecode.NativeConfiguration admitted
  /-- The integer bridge requires M. The only other admitted extension is Zicclsm. -/
  configured : bytecode.configuration = { Bytecode.Configuration.rv64i with
    m := true, zicclsm := bytecode.configuration.zicclsm }
  /-- Whether the straddle load family adds an increment cell to the cycle openings. -/
  straddleLoad : Bool
  /-- Whether the straddle store family adds a count to the Variant openings. -/
  straddleStore : Bool
  /-- A straddle store requires the misaligned-access extension. -/
  store_enabled : straddleStore = true → bytecode.configuration.zicclsm = true
  /-- A straddle load requires the misaligned-access extension. -/
  load_enabled : straddleLoad = true → bytecode.configuration.zicclsm = true
  /-- The live straddle records decoded from the same commitment. Their increments
  contribute to RAM history on configurations with misaligned accesses. -/
  straddles : O.Data → List Rv64i.StraddleRecord
  /-- The logarithm of the number of slots in the common record table. -/
  logRecords : ℕ
  /-- The number of distinct sources, including the two membership sources. -/
  sourceCount : ℕ
  /-- The endpoints and placement that determine the gathers. -/
  registration : Registration logRecords sourceCount
  /-- The number of live records. -/
  live : ℕ
  /-- The pointer exists for every nonempty reservation, even when the live prefix is empty.
  `crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::pointer` -/
  reserved_pos : 0 < registration.placement.ranks
  /-- The opcode counts give the length of the live prefix. -/
  live_eq : live = (MOpcode.all.map registration.placement.counts).sum
  /-- All live records fit in the common table. -/
  live_le : live ≤ 2 ^ logRecords
  /-- The committed Boolean table and its pointer layout. -/
  pointer : PointerLayout O admitted.logT logRecords

variable {O : OracleBundle}

/-- The bridge uses the verifier's admitted cycle dimension. -/
abbrev BridgeView.logT (view : BridgeView O) : ℕ := view.admitted.logT

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceComposition::sources
-- gives the ordered identities used to prepare the reads.
/-- The admitted composition lists each gather once, in the order of the read plan.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceComposition::sources` -/
def BridgeView.composition (view : BridgeView O) : List SourceId :=
  List.ofFn view.registration.source

/-- Registration uses the endpoints and placement of the same commitment as the pointers. -/
abbrev Registration.ofView (view : BridgeView O) : Registration view.logRecords view.sourceCount :=
  view.registration

/-- Sheet zero of the commitment contains the trace columns of the configured witness. -/
def BridgeView.trace (view : BridgeView O) (data : O.Data) : BitTable view.admitted :=
  fun cycle column => view.pointer.cell data cycle
    (Fin.castLE (Nat.mul_le_mul_left 256 (Nat.two_pow_pos view.pointer.committedSheetsLog)) column)

/-- The extension of a trace column at the cycle point. The read plan uses only fixed columns
of sheet zero.
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::column_claim` -/
def BridgeView.bitsColumnAt (view : BridgeView O) (data : O.Data) (column : ℕ)
    (cyclePoint : Fin view.logT → F128) : F128 :=
  multilinearAt cyclePoint fun cycle =>
    Tables.column (fieldTable (view.trace data)) cycle column

/-- The advice selector is the fetch of the configured bytecode consumer's row table. -/
def BridgeView.adviceTable (view : BridgeView O) (data : O.Data) : Fin (2 ^ view.logT) → F128 :=
  Tables.fetch view.admitted.widths (fieldTable (view.trace data))
    (Memory.Bytecode.adviceRowTable view.bytecode)

/-- With only M and Zicclsm enabled no other family contributes to the advice count.
`crates/binary-jolt-verifier/src/stages/router/cycles/ports/coverage.rs::check_port_advice_coverage` -/
def BridgeView.otherCountTable (view : BridgeView O) (_data : O.Data) :
    Fin (2 ^ view.logT) → F128 := fun _ => 0

/-- The native source on the Boolean cube. Scalars are constant across all 64 word bits.
Position digits use the seven stored indicators and the restored indicator of zero.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::shape`,
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::native_claim` -/
def BridgeView.nativeSource (view : BridgeView O) (source : SourceId) (data : O.Data)
    (bit : Fin (2 ^ wordBits)) (cycle : Fin (2 ^ view.logT)) : F128 :=
  let widths := view.admitted.widths
  let bits := fieldTable (view.trace data)
  let rows := view.bytecode.pub
  match source with
  | .rs1 => Tables.rs1 widths bits rows bit cycle
  | .rs2 => Tables.rs2 widths bits rows bit cycle
  | .rdPre => Tables.rdPre widths bits rows bit cycle
  | .branch => Tables.branch widths bits rows cycle
  | .rdOut => Tables.rdPre widths bits rows bit cycle + Tables.incTable bits bit cycle
  | .shouldBranch => Tables.sbTable bits cycle
  | .jalrLowBit => Tables.column bits cycle Layout.jalrLowBitColumn
  | .keysDiffer => Tables.column bits cycle Layout.keysDifferColumn
  | .position chunk => ∑ digit : Fin 8,
      if digit.val.testBit bit.val then Tables.posTable bits chunk digit cycle else 0
  | .advice => view.adviceTable data cycle
  | .imm => Tables.imm widths bits rows bit cycle
  | .positionOneHot chunk =>
      if inRange : bit.val < 8 then Tables.posTable bits chunk ⟨bit.val, inRange⟩ cycle else 0
  | .ramPre => Constraints.Run.ramRead widths bits (view.straddles data) rows bit cycle
  | .ramPost => Constraints.Run.ramRead widths bits (view.straddles data) rows bit cycle + Tables.incTable bits bit cycle

/-- The source at a gather index in the sorted enumeration. -/
def BridgeView.sourceTable (view : BridgeView O) (source : Fin view.sourceCount) :=
  view.nativeSource (view.registration.source source)

/-- The configured machine decodes an advice mode from the fetched immediate. -/
def BridgeView.fetchedRow (view : BridgeView O) (data : O.Data) :=
  Constraints.Run.laneRow view.bytecode.configuration (view.trace data)
    view.admitted.widths view.bytecode.pub

/-- The pointer indicator is the product of the record's committed digit entries. -/
def BridgeView.pointerIndicator (view : BridgeView O) := view.pointer.indicator

/-- Pull a native source back to a record, independently of which claims use the source.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::VirtualBitClaim` -/
def BridgeView.recordBit (view : BridgeView O) (source : SourceId) (data : O.Data)
    (record : Fin (2 ^ view.logRecords)) (bit : Fin (2 ^ wordBits)) : F128 :=
  ∑ cycle, view.pointerIndicator data record cycle * view.nativeSource source data bit cycle

/-- The virtual word supplied to the integer equations, least significant bit first. -/
def BridgeView.recordWord (view : BridgeView O) (source : SourceId) (data : O.Data)
    (record : Fin (2 ^ view.logRecords)) : Rv64i.Word :=
  boolWord fun bit => decide (view.recordBit source data record bit = 1)

/-- A virtual operand is a pullback along the pointer indicator. This sum is defined even
before the verifier establishes that the digits select a single cycle.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::VirtualBitClaim` -/
def BridgeView.virtualSource (view : BridgeView O) (source : Fin view.sourceCount)
    (data : O.Data) (record : Fin (2 ^ view.logRecords)) (bit : Fin (2 ^ wordBits)) : F128 :=
  view.recordBit (view.registration.source source) data record bit

/-- The bytecode argument establishes that each cycle fetches one row. This premise lets
membership identify the selected public immediate and its mode. -/
def BytecodeSelected (view : BridgeView O) (data : O.Data) : Prop :=
  BytecodeRowSelected view.admitted.widths (fieldTable (view.trace data))

/-- The record's digit product selects exactly this cycle. -/
def PointsTo (view : BridgeView O) (data : O.Data) (record : Fin (2 ^ view.logRecords))
    (cycle : Fin (2 ^ view.logT)) : Prop :=
  ∀ index, view.pointerIndicator data record index = if index = cycle then 1 else 0

/-- Every live record points to an actual advice row of its opcode. All registered operand
bits are the native bits at that cycle, including the destination after the increment. -/
def PointedRowsAgree (view : BridgeView O) (data : O.Data) : Prop :=
  ∀ record : Fin (2 ^ view.logRecords), record.val < view.live →
    ∃ (cycle : Fin (2 ^ view.logT)) (index : Fin (2 ^ view.admitted.logKBytecode))
      (opcode : MOpcode) (localIndex : ℕ),
      PointsTo view data record cycle ∧
      view.registration.placement.recordAt record = some (opcode, localIndex) ∧
      Tables.bcRa view.admitted.widths (fieldTable (view.trace data)) index cycle = 1 ∧
      (view.fetchedRow data cycle).variant = some .ADVICE ∧
      (view.fetchedRow data cycle).mode = some (.mul opcode) ∧
      ∀ source bit, view.virtualSource source data record bit =
        view.nativeSource (view.registration.source source) data bit cycle

/-- Every active advice cycle has at least one live record. The parity check need not give
uniqueness, since multiple records may agree on the same cycle. -/
def ActiveRowsCovered (view : BridgeView O) (data : O.Data) : Prop :=
  ∀ cycle, view.adviceTable data cycle = 1 →
    ∃ record : Fin (2 ^ view.logRecords), record.val < view.live ∧ PointsTo view data record cycle

/-- **A weighted claim on a virtual source**: $\sum_{i, b} \omega(i, b) \, V(i, b)$, for the
public weight $\omega$ over record slots and word bits.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::VirtualBitClaim` -/
def virtualClaim {logRecords : ℕ} (weight table : Fin (2 ^ logRecords) → Fin (2 ^ wordBits) → F128) :
    F128 :=
  ∑ record, ∑ bit, weight record bit * table record bit

/-- A record weight $\omega(i, b)$ read at the word-bit point $r_{\mathrm{bit}}$:
$\omega(i, r_{\mathrm{bit}}) = \sum_b \mathrm{eq}(r_{\mathrm{bit}}, b) \, \omega(i, b)$, one value
per record slot.
`crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::Omega::evaluate` -/
def weightAtBit {logRecords : ℕ} (weight : Fin (2 ^ logRecords) → Fin (2 ^ wordBits) → F128)
    (bitPoint : Fin wordBits → F128) : Fin (2 ^ logRecords) → F128 :=
  fun record => ∑ bit : Fin (2 ^ wordBits), cubeWeight bitPoint bit * weight record bit

/-- **The pushed weight** of a record weight $\omega$: the trace table
$W(b, t) = \sum_{i < \mathit{live}} \omega(i, b) \, P_i(t)$, which places each live record's
weight on the cycle its pointer names.
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::CycleGather` -/
def pushedWeightTable (view : BridgeView O)
    (weight : Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128) (data : O.Data) :
    Fin (2 ^ wordBits) → Fin (2 ^ view.logT) → F128 :=
  fun bit cycle => ∑ record : Fin (2 ^ view.logRecords),
    if (record : ℕ) < view.live then weight record bit * view.pointerIndicator data record cycle
    else 0

/-- **The M record count** at each cycle: $\sum_{i < \mathit{live}} P_i(t)$, whose extension at
$r_3$ is the coverage contribution $\mathrm{count}_M$. In characteristic two it is the parity of
the live records that point at the cycle.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage` -/
def liveCountTable (view : BridgeView O) (data : O.Data) : Fin (2 ^ view.logT) → F128 :=
  fun cycle => ∑ record : Fin (2 ^ view.logRecords),
    if (record : ℕ) < view.live then view.pointerIndicator data record cycle else 0

/-- **The virtual sources agree with the trace**: for every live record, virtual source `j` at
word bit `b` is $\sum_t P_i(t) \, S_j(b, t)$, the native source at the cycle that the record's
pointer names. This is what a virtual source means (`docs/book/src/protocol/bitz.md`); the bridge
proves it through the pointer reductions. -/
def VirtualAgreesWithTrace (view : BridgeView O) (data : O.Data) : Prop :=
  ∀ (source : Fin view.sourceCount) (record : Fin (2 ^ view.logRecords))
    (bit : Fin (2 ^ wordBits)), (record : ℕ) < view.live →
    view.virtualSource source data record bit =
      ∑ cycle, view.pointerIndicator data record cycle * view.sourceTable source data bit cycle

/-- **A record weight vanishes off the live records.** Rust maps each endpoint weight onto the
live record tiles and builds the membership weights on the live windows only.
`crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::Omega::on_tiles`,
`crates/binary-jolt-verifier/src/bitz/bridge/classes.rs::membership_weights` -/
def WeightsOnLive {logRecords : ℕ} (live : ℕ)
    (weight : Fin (2 ^ logRecords) → Fin (2 ^ wordBits) → F128) : Prop :=
  ∀ (record : Fin (2 ^ logRecords)) (bit : Fin (2 ^ wordBits)), live ≤ (record : ℕ) →
    weight record bit = 0

end BinaryJoltQed.Piop.Integer.Bridge
