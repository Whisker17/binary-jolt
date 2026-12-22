import BinaryJoltQed.Piop.Integer.Bridge.Defs.Gather
import BinaryJoltQed.Piop.Integer.Bridge.Defs.Records
import BinaryJoltQed.Piop.Router.Cycles.Defs.Join

/-!
# M as a provider of the epoch-1 cycle join

M registers one trace gather per source in the slot prefix: the source's gather weight on M's
record table, pushed to the trace through the record pointers, against the source's native table,
with the source's gather value as its share. In epoch 1 these gathers are the first provider of
the cycle join (`Router.Cycles.Join`). They carry no coefficients of their own, and the join
checks only the sum over all providers.

The registered record table fixes each live record's cycle. The bridge's pushed weight reads the
committed pointer indicators instead; where those indicators point every live record at its
registered cycle (`PointersAgree`), the two pushes agree (`tableWeight_pushedWeightTable` in
`Proofs/Statements/Join.lean`).

The terminal of M's part is unchanged: each pushed weight at $(r_{\mathrm{bit}}, r_3)$ times the
source reconstructed from the native openings and the source's own column reads. Record
preparation reads M's pushed weights and column reads, the first block of the joined outputs.

## Main definitions

* `tableWeight`, `recordWeight`: word-by-cycle and record-by-word tables as weights.
* `mTable`, `PointersAgree`, `mGathers`, `mProvider`: M's record table, the agreement of the
  committed pointers with it, M's registered gathers and its provider.
* `mRecordInput`: the record preparation input read from the joined outputs.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge

open Interactive Verifier.Transcript
open VirtualOperands (Weight RecordTable Route)
open Router.Cycles.Join (Provider)
open Router.Slots.Virtual (RoutedGather)

variable {O : OracleBundle}

/-- A word-by-cycle table as a weight indexed by cycle and then bit, zero outside the table. -/
def tableWeight {logT : ℕ} (table : Fin (2 ^ wordBits) → Fin (2 ^ logT) → F128) : Weight F128 :=
  fun cycle bit =>
    if hIn : cycle < 2 ^ logT ∧ bit < 2 ^ wordBits then table ⟨bit, hIn.2⟩ ⟨cycle, hIn.1⟩ else 0

/-- A record-by-word table as a weight indexed by record and then bit, zero outside the table. -/
def recordWeight {logRecords : ℕ} (weight : Fin (2 ^ logRecords) → Fin (2 ^ wordBits) → F128) :
    Weight F128 :=
  fun record bit =>
    if hIn : record < 2 ^ logRecords ∧ bit < 2 ^ wordBits then weight ⟨record, hIn.1⟩ ⟨bit, hIn.2⟩
    else 0

/-- **M's record table** with the registered cycle of each record: the bridge's record dimension
and live prefix.
`crates/binary-jolt-verifier/src/bitz/bridge/records.rs::RecordShape` -/
def mTable (view : BridgeView O) (pointer : ℕ → ℕ) : RecordTable :=
  ⟨view.logRecords, view.live, pointer⟩

/-- **The committed pointers name the registered cycles**: every live record's pointer indicator
selects the record's registered cycle, which lies in the trace. -/
def PointersAgree (view : BridgeView O) (data : O.Data) (pointer : ℕ → ℕ) : Prop :=
  ∀ record : Fin (2 ^ view.logRecords), (record : ℕ) < view.live →
    ∃ cycle : Fin (2 ^ view.logT), (cycle : ℕ) = pointer record ∧ PointsTo view data record cycle

/-- **M's registered gathers**, one per source in source-code order: the gather value as the
share and one trace product, the gather weight on M's record table pushed to the cycles against
the source's native table.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register`,
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceGather` -/
def mGathers (view : BridgeView O)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (gatherValues : Fin view.sourceCount → F128) (pointer : ℕ → ℕ) : List (RoutedGather O) :=
  List.ofFn fun source => ⟨gatherValues source,
    [⟨Route.trace, mTable view pointer, recordWeight (gatherWeights source),
      fun data => tableWeight (view.sourceTable source data), .cycles⟩]⟩

/-- **M as a provider of the join**: its registered gathers, the read plan of its registered
sources, and the source values of `SourceId.nativeClaim` from the expanded native openings and
each source's range of reads. M has one trace product per source.
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::CycleGather::new`,
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::native_claim` -/
def mProvider (view : BridgeView O)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (gatherValues : Fin view.sourceCount → F128) (pointer : ℕ → ℕ) : Provider O view.logT where
  kind := .integer (readPlan view)
  gathers := mGathers view gatherWeights gatherValues pointer
  reads data bitPoint cyclePoint read :=
    readValue view data bitPoint cyclePoint ((readPlan view).get read)
  sourceValue bitPoint native readValues term :=
    if hSource : term.val < view.sourceCount then
      let source : Fin view.sourceCount := ⟨term.val, hSource⟩
      (view.registration.source source).nativeClaim
        (GatherSources.ofExpanded view.straddleLoad view.straddleStore native)
        (fun offset => (List.ofFn readValues).getD (readStart view source + offset) 0) bitPoint
    else 0
  onCycles p hp := by
    obtain ⟨_, hGather, hp⟩ := List.mem_flatMap.mp hp
    obtain ⟨_, rfl⟩ := List.mem_ofFn.mp hGather
    obtain rfl := List.mem_singleton.mp (List.mem_filter.mp hp).1
    rfl

/-- **The record preparation input read from the joined outputs**: M's part comes first, so its
pushed weights are the first `sourceCount` outputs and its reads follow them. The host projects
the advice opening and the other advice counts from the same batch output.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare` -/
def mRecordInput (view : BridgeView O) (readCount : ℕ) (outputs : List F128)
    (advice otherCounts : F128) : RecordPreparationInput view.sourceCount readCount where
  pushed source := outputs.getD source 0
  reads read := outputs.getD (view.sourceCount + read) 0
  advice := advice
  otherCounts := otherCounts

end BinaryJoltQed.Piop.Integer.Bridge
