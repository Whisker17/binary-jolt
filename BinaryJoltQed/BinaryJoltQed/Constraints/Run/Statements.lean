import BinaryJoltQed.Constraints.Run.Defs.Geometry
import BinaryJoltQed.Constraints.Run.Defs.Scan

/-!
# Configured whole runs: the statements

The statements that tie the configured whole-run definitions to the cycle layer and to each
other: the record update of a checked cycle, the extraction step, the readback of a stored row,
the RV64I instance of the extractor, the two projections from a valid public instance to the
public parts of the soundness and completeness premises, the cancellation of the crossing term
in the routed witness, the record counts and placement of the honest witness, the transfer of the
configured entries to a table that differs only in spare columns, and the record-aware scan.

## Main statements

* `RecordDeltaOfAgreeing`: the XOR of the updates of agreeing records is one record's update for
  an odd count and zero for an even count.
* `ExtractionStepEq`: on a checked cycle the extraction step is `Configured.postWithRecord` with
  the first record naming the cycle.
* `LaneRowOfStoresRow`: a cycle that selects a stored lowered row fetches that row.
* `ExtractOfRv64i`: at `Configuration.rv64i` with no records the extractor is `Run.extract`.
* `SoundPremisesOfValidInstance`, `HonestPremisesOfValidInstance`: a valid public instance gives
  the public parts of `SoundPremises` and of `HonestPremises`.
* `RecordIncrementEq`: the field table of the record update is the embedded bit of `recordDelta`.
* `CanonicalCrossingControl`: control bit 3 gives the crossing bit plus both record counts.
* `CanonicalLaneRoutesCorrect`: the configured tensor realizes the witness in both occupancy cases.
* `RoutedWitnessMatchesOfIdentity`: the record parity cancels the crossing term of control bit 3.
* `HonestRecordCounts`: the honest witness has the run-derived record counts.
* `HonestRecordsRepresentable`: every cycle pointer and both words of each straddle are in range.
* `HonestMRecordRecovery`: the native table supplies the virtual fields of each honest M record.
* `HonestWitnessProjects`: with the live counts the honest witness fits and projects back.
* `HonestPlacedMRecords`: the reconstructed M records on sheet 0 satisfy the BitZ equations.
* `ConstraintEquationsOfNativeAgree`: the configured entries depend only on the used columns.
* `ScanAgreesWithHistory`: the record-aware scan is the configured RAM history.
* `ScanAgreesWithExtract`: the record-aware scan is the RAM of the configured extractor.
-/

namespace BinaryJoltQed.Constraints.Run

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Rv64i.StraddleRecord (recordsAt)
open BinaryJoltQed.Bytecode (BytecodeRow BaseWords Configuration SourceParts)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)

/-- **The record update of agreeing records.** If every record naming `cycle` agrees with the
cycle (`StraddleRecord.Agrees`), the XOR of their updates (`recordDelta`) at every RAM word is
the update of the first of them when their count is odd, and zero when it is even. Agreeing records
have the same kind, offset, base word and old words, and store records the same source, so their
increments are equal and an even number of them cancels. -/
def RecordDeltaOfAgreeing : Prop :=
  ∀ {memorySize : ℕ} (cfg : Configuration) (state : State memorySize) (row : BytecodeRow)
    (base : BaseWords) (parts : SourceParts) (records : List StraddleRecord) (cycle : ℕ),
    (∀ record ∈ recordsAt records cycle, record.Agrees cfg state row base parts) →
    ∀ index : Fin memorySize, recordDelta records cycle index =
      match (recordsAt records cycle).head? with
      | some record =>
        if (recordsAt records cycle).length % 2 = 1 then record.delta index else 0
      | none => 0

/-- **The extraction step on a checked cycle.** For a configuration without expansion rows, a
fetched instruction whose lowered row, base words and source parts satisfy the state obligations
and the lane relation of `cfg`, and records that satisfy the straddle obligations of the cycle,
the extraction step `stepWithRecords` is `Configured.postWithRecord` with the first record naming
the cycle. This is the derivation of the extraction transition from the configured `post`: the
fold of every live record's increments equals the update of one agreed record. -/
def ExtractionStepEq : Prop :=
  ∀ {memorySize : ℕ} (cfg : Configuration), cfg.ap = false →
    ∀ (prog : Program) (w : Window memorySize) (σ : State memorySize) (instr : Instr),
      prog σ.pc = some instr →
    ∀ row : BytecodeRow, Rv64i.Configured.lower cfg w.lowestAddress σ.pc instr = some row →
    ∀ (base : BaseWords) (parts : SourceParts) (authenticated : Obligations prog w σ row base parts),
      Lane.CycleRelation (Rv64i.Configured.laneWords cfg w.lowestAddress row base parts) →
    ∀ (records : List StraddleRecord) (cycle : ℕ),
      StraddleObligations cfg σ row base parts records cycle →
      stepWithRecords σ row base parts records cycle =
        Rv64i.Configured.postWithRecord σ row base parts authenticated.ramIndex
          (recordsAt records cycle).head?

/-- **A selected stored row is fetched.** If public row `k` has PC `pc` and stores the row that
`Configured.lower cfg lowestAddress pc i` gives (`StoresRow`), and the bytecode chunks of cycle
`j` select row `k` (every fetched field at `j` is the field of row `k`), then the row that cycle
`j` fetches under `cfg` (`laneRow`) is that lowered row. For an active M instruction this
includes the mode, which `laneRow` reads from the `ADVICE` row's immediate (`modeOfCode`). -/
def LaneRowOfStoresRow : Prop :=
  ∀ (cfg : Configuration) {T : ℕ} (boolBits : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (lowestAddress : Word)
    (k : Fin (2 ^ logKBytecode widths)) (i : Instr) (row : BytecodeRow) (j : Fin T),
    Rv64i.Configured.lower cfg lowestAddress (pub.pc k) i = some row → StoresRow cfg pub k row →
    (∀ f : Fin (2 ^ logKBytecode widths) → ZMod 2,
      Protocol.Tables.fetch widths (Protocol.boolTable boolBits) f j = f k) →
    laneRow cfg boolBits widths pub j = row

/-- **The RV64I instance of the extractor.** At `Configuration.rv64i` with no straddle records,
the configured extractor is the RV64I extractor `Run.extract`. The RV64I variant table has no
`ADVICE` row, so the configured fetched row has no mode, and the record update of an empty list
is zero. -/
def ExtractOfRv64i : Prop :=
  ∀ (F : Type) [DecidableEq F] [One F] (logT : ℕ) (widths : ChunkWidths)
    (bits : Fin (2 ^ logT) → Fin 256 → F)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)),
    extract .rv64i widths bits [] pub = BinaryJoltQed.Run.extract widths bits pub

/-- **Soundness premises from a valid instance.** A valid public instance (`ValidInstance`) and
the configured constraint entries at some terminal point and claimed row give `SoundPremises`.
The fields `dims`, `encoded`, `aligned` and `lists` are fields of `ValidInstance`. The field
`admits` follows from `ValidInstance.rows`, since `Configured.lower` rejects an M instruction
when `cfg` lacks M. -/
def SoundPremisesOfValidInstance : Prop :=
  ∀ (F : Type) [Field F] [CharP F 2] (cfg : Configuration) (logT : ℕ) (widths : ChunkWidths)
    (bits : Fin (2 ^ logT) → Fin 256 → F) (records : List StraddleRecord)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (lowestAddress : Word)
    (routes : ConfiguredRoutes cfg) (panic : Bool) (prog : Program),
    ValidInstance cfg logT widths pub lowestAddress prog →
    (∃ (r₆ : Fin logT → F) (claimedRow : Fin Protocol.Layout.width → F),
      ConstraintEquations cfg widths bits records pub lowestAddress routes panic r₆ claimedRow) →
    SoundPremises cfg widths bits records pub lowestAddress routes panic prog

/-- **Completeness premises from a valid instance.** A valid public instance (`ValidInstance`)
and a run of $2^{\mathit{logT}}$ cycles in the window `windowOf cfg` from `Run.initialState pub`
that ends at a state fetching the selected halt, at the declared final PC and with the public
outputs, give `HonestPremises`. The fields `admissible`, `pcRange` and `rows` are fields of
`ValidInstance`, `windowFlag` holds by the definition of `windowOf`, and `admits` follows from
`ValidInstance.rows`. -/
def HonestPremisesOfValidInstance : Prop :=
  ∀ (cfg : Configuration) (logT : ℕ) (widths : ChunkWidths)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (lowestAddress : Word)
    (prog : Program) (h : ValidInstance cfg logT widths pub lowestAddress prog) (panic : Bool)
    (σ : State (2 ^ logKRam widths)),
    let w := windowOf cfg (logKRam widths) lowestAddress h.windowAligned h.windowFits
    run prog w (2 ^ logT) (Run.initialState pub) = some σ →
    prog σ.pc = some (Run.haltInstr panic) → pub.final = σ.pc → Run.OutputsMatch pub σ →
    HonestPremises (logT := logT) cfg widths pub prog w panic σ

/-- **The record update as a field table.** Over a ring of characteristic two, bit `i` of the
record update of RAM word `k` at cycle `j` as a field table (`recordIncrement`) is the 0/1
embedding of bit `i` of the XOR of the record updates (`recordDelta`): the sum of the bits is
their XOR. -/
def RecordIncrementEq : Prop :=
  ∀ (R : Type) [CommRing R] [CharP R 2] {T : ℕ} (widths : ChunkWidths)
    (records : List StraddleRecord) (k : Fin (2 ^ logKRam widths)) (i : Fin 64) (j : Fin T),
    recordIncrement (R := R) widths records k i j =
      Protocol.Tables.ofBool ((recordDelta records j.val k).getLsbD i.val)

/-- **Control bit 3 gives the crossing equation even without the load family.** Under Zicclsm,
one-hot chunks select the offset and a stored row fixes the variant. At that cycle the routed
control bit is the crossing bit plus the two record counts, for either choice of Memory forms.
This equation requires no restriction on crossing loads. When the load family is absent,
soundness can first use parity and the record kinds to exclude such loads.
`crates/binary-jolt-verifier/src/public/routes/builder.rs::Builder::collect` -/
def CanonicalCrossingControl : Prop :=
  ∀ (cfg : Configuration), cfg.mask ≤ 3 → cfg.zicclsm = true →
    ∀ (F : Type) [Field F] [CharP F 2] (widths : ChunkWidths)
      (pub : PublicRows (logKRam widths) (logKBytecode widths)) (lowestAddress : Word)
      (straddleLoad : Bool) (T : ℕ) (table : Fin T → Fin 256 → Bool)
      (records : List StraddleRecord) (cycle : Fin T),
      (∀ chunk ∈ Protocol.Layout.constraintChunks widths,
        Protocol.Tables.OneHot (table cycle) chunk.1 chunk.2) →
      (∃ (index : Fin (2 ^ logKBytecode widths)) (row : BytecodeRow),
        Protocol.Layout.bytecodeIndex widths (table cycle) = index.val ∧
          StoresRow cfg pub index row) →
        routedWitness widths (fun j column => (Protocol.Tables.ofBool (table j column) : F))
            records pub (laneRoute cfg widths lowestAddress straddleLoad)
            ⟨crossingColumn, by decide⟩ cycle =
          crossingCorrection cfg table widths records pub cycle

/-- **The configured lane tensor realizes the witness with or without the load family.** For
masks 0 to 3 the selectors fit the lane domains, and an admissible layout puts all the address
indicators in the native sheet. On one-hot chunks selecting stored rows, `laneRoute` gives the
lane witness plus the crossing correction. Only the unoccupied case requires that no load
cross a word, since only that tensor omits those Memory forms.
`crates/binary-jolt-verifier/src/public/routes.rs::RouteTensors::lane` -/
def CanonicalLaneRoutesCorrect : Prop :=
  ∀ (cfg : Configuration), cfg.mask ≤ 3 →
    ∀ (widths : ChunkWidths) (pub : PublicRows (logKRam widths) (logKBytecode widths))
      (lowestAddress : Word),
      Protocol.Layout.Admissible widths →
        CanonicalRoutesCorrect cfg widths pub lowestAddress (laneRoute cfg widths lowestAddress)

/-- **The record parity cancels the crossing term.** Over a field of characteristic two, if the
configured routed witness is the lane witness plus the crossing term of control bit 3
(`RoutedWitnessIdentity`) and the straddle records satisfy their obligations
(`StraddleRecordsHold`, whose parity entry makes the record count at each cycle congruent to the
crossing bit modulo two), then the routed witness is the lane witness (`RoutedWitnessMatches`). -/
def RoutedWitnessMatchesOfIdentity : Prop :=
  ∀ (F : Type) [Field F] [CharP F 2] {T : ℕ} (cfg : Configuration) (widths : ChunkWidths)
    (bits : Fin T → Fin 256 → F) (records : List StraddleRecord)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (lowestAddress : Word)
    (routes : ConfiguredRoutes cfg),
    RoutedWitnessIdentity cfg widths bits records pub lowestAddress routes →
    StraddleRecordsHold cfg widths bits records pub →
      RoutedWitnessMatches cfg widths bits records pub lowestAddress routes

/-- **The honest witness has the run-derived counts.** If the run of `prog` from `σ₀` lasts `T`
cycles and `table`, `straddle` and `integer` are an honest witness of it (`HonestEncoding`), then
for every M operation the number of M records is `mCount`, for every straddle family the number
of straddle records is `crossingCount`, and no cycle is named by two records of the same list. -/
def HonestRecordCounts : Prop :=
  ∀ (cfg : Configuration) (encode : IntegerEncoder) (widths : ChunkWidths)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (prog : Program)
    (w : Window (2 ^ logKRam widths)) (σ₀ σ : State (2 ^ logKRam widths)) (T : ℕ)
    (table : Fin T → Fin 256 → Bool) (straddle : List StraddleRecord) (integer : List MRecord),
    run prog w T σ₀ = some σ →
    HonestEncoding cfg encode widths pub prog w σ₀ T table straddle integer →
      (∀ op, (integer.filter fun record => record.op = op).length = mCount prog w σ₀ T op) ∧
      (∀ fam, (straddle.filter fun record => record.family = fam).length =
        crossingCount prog w σ₀ T fam) ∧
      ∀ j < T, (recordsAt straddle j).length ≤ 1 ∧ (mRecordsAt integer j).length ≤ 1

/-- **The honest records are representable.** If the run of `prog` from `σ₀` lasts `T` cycles and
`table`, `straddle` and `integer` are an honest witness of it (`HonestEncoding`), then the records
name cycles below `T` and both RAM words of every straddle record lie inside RAM
(`RecordsRepresentable`). These bounds hold for any initial state. -/
def HonestRecordsRepresentable : Prop :=
  ∀ (cfg : Configuration) (encode : IntegerEncoder) (widths : ChunkWidths)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (prog : Program)
    (w : Window (2 ^ logKRam widths)) (σ₀ σ : State (2 ^ logKRam widths)) (T : ℕ)
    (table : Fin T → Fin 256 → Bool) (straddle : List StraddleRecord) (integer : List MRecord),
    run prog w T σ₀ = some σ →
    HonestEncoding cfg encode widths pub prog w σ₀ T table straddle integer →
      RecordsRepresentable T (2 ^ logKRam widths) straddle integer

/-- **The native table recovers the virtual M fields.** For mask 3, reading the honest table at
each M record's pointer recovers both operands, the destination word, the position and all three
flags. Only the high advice bits of a 32-bit operation are lost. The register history starts at
zero, as in `Run.initialState pub`. The layout, PC range and program rows in `HonestPremises`
ensure that the encoded chunks select the register names of the fetched instruction. -/
def HonestMRecordRecovery : Prop :=
  ∀ (cfg : Configuration), cfg.mask = 3 →
    ∀ (encode : IntegerEncoder) (logT : ℕ) (widths : ChunkWidths)
      (pub : PublicRows (logKRam widths) (logKBytecode widths)) (prog : Program)
      (window : Window (2 ^ logKRam widths)) (panic : Bool) (finalState : State (2 ^ logKRam widths))
      (table : Fin (2 ^ logT) → Fin 256 → Bool) (straddle : List StraddleRecord)
      (integer : List MRecord),
      HonestPremises (logT := logT) cfg widths pub prog window panic finalState →
      HonestEncoding cfg encode widths pub prog window (Run.initialState pub) (2 ^ logT)
        table straddle integer →
        ∀ record ∈ integer, ∃ hCycle : record.cycle < 2 ^ logT,
          record.committed.virtualize table widths pub hCycle = record.withCommittedAdvice

/-- **The honest witness fits and projects.** For a lawful witness geometry over `T` cycles and
the RAM words of `widths` (`WitnessGeometry.Lawful`), whose native columns cover the layout
(`Layout.usedColumns`), whose admitted live M counts are the run-derived counts (`mCount`) and
whose straddle capacities hold the run-derived counts (`crossingCount`), an honest witness of a
run of `T` cycles fits (`WitnessGeometry.Fits`), and placing it gives a committed witness whose
native projection is the honest table and whose decoded records are the committed parts of the
honest records (`WitnessGeometry.Projects`). The live counts, capacities and cover are the
conditions the claim writer checks against Rust's placement. -/
def HonestWitnessProjects : Prop :=
  ∀ (cfg : Configuration) (encode : IntegerEncoder) (widths : ChunkWidths)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (prog : Program)
    (w : Window (2 ^ logKRam widths)) (σ₀ σ : State (2 ^ logKRam widths)) (T : ℕ)
    (table : Fin T → Fin 256 → Bool) (straddle : List StraddleRecord) (integer : List MRecord)
    (geo : WitnessGeometry T),
    geo.Lawful (2 ^ logKRam widths) → Protocol.Layout.usedColumns widths ≤ geo.nativeColumns →
    (∀ op, mCount prog w σ₀ T op = geo.integerLive op) →
    (∀ fam, crossingCount prog w σ₀ T fam ≤ geo.straddleCapacity fam) →
    run prog w T σ₀ = some σ →
    HonestEncoding cfg encode widths pub prog w σ₀ T table straddle integer →
      geo.Fits straddle integer ∧
        geo.Projects (geo.place table straddle integer) table straddle integer

/-- **The M records reconstructed after placement satisfy the BitZ equations.** For mask 3,
`HonestMRecordRecovery` recovers the native fields of the run encoded with `arg.encode`.
The projection preserves the family data up to order, and the native columns cover every
column that reconstruction reads on sheet 0. Thus `arg.Holds` applies to each decoded record
with the native fields from that sheet and only the committed advice bits. -/
def HonestPlacedMRecords : Prop :=
  ∀ (cfg : Configuration), cfg.mask = 3 →
    ∀ (arg : IntegerArgument) (logT : ℕ) (widths : ChunkWidths)
      (pub : PublicRows (logKRam widths) (logKBytecode widths)) (prog : Program)
      (window : Window (2 ^ logKRam widths)) (panic : Bool) (finalState : State (2 ^ logKRam widths))
      (table : Fin (2 ^ logT) → Fin 256 → Bool) (straddle : List StraddleRecord)
      (integer : List MRecord) (geo : WitnessGeometry (2 ^ logT))
      (witness : Fin (2 ^ geo.logSheets) → Fin (2 ^ logT) → Fin 256 → Bool),
      HonestPremises (logT := logT) cfg widths pub prog window panic finalState →
      HonestEncoding cfg arg.encode widths pub prog window (Run.initialState pub) (2 ^ logT)
        table straddle integer →
      Protocol.Layout.usedColumns widths ≤ geo.nativeColumns →
      geo.Projects witness table straddle integer →
        ∀ record ∈ geo.decodeInteger witness, ∃ hCycle : record.cycle < 2 ^ logT,
          arg.Holds (record.virtualize (witness ⟨0, Nat.two_pow_pos _⟩) widths pub hCycle)

/-- **The configured entries read only the used columns.** Let `table` and `table'` be Boolean
tables that agree on the columns below `Layout.usedColumns` (for instance an honest table and
sheet 0 of its placed witness, which differ in the spare columns). If every configured entry
holds for `table` at every terminal point `r₆` with its column evaluation as the claimed row,
then the same holds for `table'` with its own column evaluation (`Run.columnRow`), the configured
extractor gives the same states, and the protection entry holds for one exactly when it holds
for the other. This transfers `Machine.Run.ConfiguredHonestComplete` from the native table to
the committed sheet 0. -/
def ConstraintEquationsOfNativeAgree : Prop :=
  ∀ (F : Type) [Field F] [CharP F 2] [DecidableEq F] (cfg : Configuration) (logT : ℕ)
    (widths : ChunkWidths) (table table' : Fin (2 ^ logT) → Fin 256 → Bool)
    (records : List StraddleRecord) (pub : PublicRows (logKRam widths) (logKBytecode widths))
    (lowestAddress : Word) (routes : ConfiguredRoutes cfg) (panic : Bool),
    (∀ j (c : Fin 256), c.val < Protocol.Layout.usedColumns widths → table' j c = table j c) →
    let bits : Fin (2 ^ logT) → Fin 256 → F := fun j c => Protocol.Tables.ofBool (table j c)
    let bits' : Fin (2 ^ logT) → Fin 256 → F := fun j c => Protocol.Tables.ofBool (table' j c)
    (∀ r₆ : Fin logT → F, ConstraintEquations cfg widths bits records pub lowestAddress routes
      panic r₆ (BinaryJoltQed.Run.columnRow bits r₆)) →
      (∀ r₆ : Fin logT → F, ConstraintEquations cfg widths bits' records pub lowestAddress routes
        panic r₆ (BinaryJoltQed.Run.columnRow bits' r₆)) ∧
      extract cfg widths bits' records pub = extract cfg widths bits records pub ∧
      ∀ ws : List (ℕ × ℕ),
        ProtectionHolds widths bits' records pub ws ↔ ProtectionHolds widths bits records pub ws

/-- **The scan is the configured RAM history.** For a Boolean table whose constraint chunks are
one-hot at every cycle, the configured RAM history (`ramVal`) before cycle `j` is `scanRam`, the
configured read word (`ramRead`) at `j` is `scanRead`, and the configured final RAM (`ramFinal`)
is `scanFinal`, each read over $\mathbb F_2$ (`wordOf`). This is the configured counterpart of
the agreement of `Exec.scan` with the RV64I tables. -/
def ScanAgreesWithHistory : Prop :=
  ∀ {T : ℕ} (boolBits : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
    (records : List StraddleRecord) (pub : PublicRows (logKRam widths) (logKBytecode widths)),
    (∀ j, ∀ c ∈ Protocol.Layout.constraintChunks widths,
      Protocol.Tables.OneHot (boolBits j) c.1 c.2) →
    (∀ (k : Fin (2 ^ logKRam widths)) (j : Fin T),
      Protocol.wordOf (fun i => ramVal widths (Protocol.boolTable boolBits) records pub k i j) =
        scanRam boolBits widths records pub j.val k) ∧
    (∀ j : Fin T,
      Protocol.wordOf (fun i => ramRead widths (Protocol.boolTable boolBits) records pub i j) =
        scanRead boolBits widths records pub j) ∧
    ∀ k : Fin (2 ^ logKRam widths),
      Protocol.wordOf
          (fun i => ramFinal (T := T) widths (Protocol.boolTable boolBits) records pub k i) =
        scanFinal boolBits widths records pub k

/-- **The scan is the RAM of the configured extractor.** Under the configured soundness premises,
for a committed table `bits` that embeds the Boolean table `boolBits`, the RAM of the configured
extracted state at every cycle $j\le T$ is `scanRam` before `j`. This is the configured
counterpart of `Exec.stateBefore_eq_extract`. -/
def ScanAgreesWithExtract : Prop :=
  ∀ (F : Type) [Field F] [CharP F 2] [DecidableEq F] (cfg : Configuration) (logT : ℕ)
    (widths : ChunkWidths) (bits : Fin (2 ^ logT) → Fin 256 → F)
    (boolBits : Fin (2 ^ logT) → Fin 256 → Bool) (records : List StraddleRecord)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (lowestAddress : Word)
    (routes : ConfiguredRoutes cfg) (panic : Bool) (prog : Program),
    SoundPremises cfg widths bits records pub lowestAddress routes panic prog →
    (∀ j c, bits j c = Protocol.Tables.ofBool (boolBits j c)) →
    ∀ j : Fin (2 ^ logT + 1),
      (extract cfg widths bits records pub j).ram = scanRam boolBits widths records pub j.val

end BinaryJoltQed.Constraints.Run
