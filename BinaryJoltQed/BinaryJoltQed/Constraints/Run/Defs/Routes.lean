import BinaryJoltQed.Constraints.Run.Defs.Tables
import BinaryJoltQed.Protocol.Routes.Configured

/-!
# Configured whole runs: route correctness

The lane routers of a configured proof read the same selector factors as RV64I but more source
words. Rust's source lists
(`crates/binary-jolt-verifier/src/public/routes/source_list.rs::source_words_for`) differ from
the RV64I lists in two places:

* the Variant router reads the counts of the live `StraddleLoad` and `StraddleStore` records naming
  the cycle at source indices $64\cdot13$ and $64\cdot14$
  (`crates/binary-jolt-verifier/src/public/routes/source_list.rs::VARIANT_COUNT_SOURCES`);
* under Zicclsm the Memory router has a third source word after `RamReadValue` and
  `RdPreValue`, so its source index has eight bits instead of seven
  (`crates/binary-jolt-verifier/src/public/routes.rs::word_bits`, which takes the word count from
  the configuration's Zicclsm flag). The third word is `Inc` when the admitted row has the
  `StraddleLoad` family and zero otherwise; without that family Rust also skips the Memory forms
  of crossing loads (`crates/binary-jolt-verifier/src/public/routes/builder.rs::Builder::memory`).
  Rust selects the tensor by the presence bit
  (`crates/binary-jolt-verifier/src/stages/router/slots/verify.rs::from_upstream`).

Under Zicclsm the Variant router also toggles the two record counts and the crossing digits of
the low position into control bit 3 of every variant
(`crates/binary-jolt-verifier/src/public/routes/builder.rs::Builder::collect`). The lane witness
omits that crossing bit (`Bytecode.BytecodeRow.outputs`), so the routed witness equals the lane
witness only after the record parity cancels it. `RoutedWitnessIdentity` states the routed sum
before the cancellation, as an entry; `Constraints/Run/Statements.lean` derives the equality
after it (`RoutedWitnessMatchesOfIdentity`).

The Memory router reads `RamReadValue` from the RAM history with record increments (`ramRead`).
`laneRoute` builds the tensor for either value of the presence bit. When the load family is
present, it adds the Memory forms that `Protocol.Routes.Configured.memoryToggles` omits.

## Main definitions

* `sourceBits`: the configured source bits of a router.
* `familyCount`: the number of live records of one straddle family naming a cycle.
* `source`: the configured source table of a router.
* `ConfiguredRoutes`: the presence bit of the `StraddleLoad` family and a route tensor.
* `crossingLoadToggles`, `laneRoute`: the omitted Memory forms and the configured lane tensor.
* `routedWitness`: the routed witness under a configured route tensor.
* `crossingBit`, `crossingColumn`, `crossingCorrection`: the crossing term of control bit 3.
* `RoutedWitnessIdentity`: the routed witness is the lane witness plus the crossing term.
* `RoutedWitnessMatches`: the routed witness is the configured lane witness.
* `CrossingLoadsAdmitted`: without the `StraddleLoad` family no cycle has a crossing load.
* `RoutesRealize`: a configured route tensor satisfies the identity on every table whose chunks
  are one-hot and whose fetched rows are stored.
* `CanonicalRoutesCorrect`: the route identity for both occupancy cases.

## Main results

`Constraints/Run/Statements.lean` states the identity for `laneRoute` (`CanonicalLaneRoutesCorrect`)
and the control bit equation before ruling out crossing loads (`CanonicalCrossingControl`).
-/

open scoped BigOperators

namespace BinaryJoltQed.Constraints.Run

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Rv64i.StraddleRecord (recordsAt)
open BinaryJoltQed.Bytecode (Configuration)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Routes (Context Entry cancelPairs rdResidual ramResidual)
open BinaryJoltQed.Bytecode (loadFormForTable storeFormForTable)
open BinaryJoltQed.Bytecode (BytecodeRow)
open BinaryJoltQed.Protocol.Tables (LaneRouter PublicRows logKRam logKBytecode)

/-- The source bits of router `r` in a configured proof: the RV64I count, except that the Memory
router has eight under Zicclsm (`zicclsm`), whether or not its third word is occupied. -/
def sourceBits (zicclsm : Bool) : LaneRouter → ℕ
  | .memory => if zicclsm then 8 else 7
  | r => r.sourceBits

section Sources

variable {R : Type*} [CommRing R] [CharP R 2] {T : ℕ} (widths : ChunkWidths)
  (bits : Fin T → Fin 256 → R) (records : List StraddleRecord)
  (pub : PublicRows (logKRam widths) (logKBytecode widths))

/-- The number of live records naming cycle `j` whose kind is a store (`isStore = true`, the
`StraddleStore` family) or a load (`isStore = false`, the `StraddleLoad` family), in `R`. In
characteristic two only its parity survives. -/
def familyCount (isStore : Bool) (j : Fin T) : R :=
  (((recordsAt records j.val).filter fun record => record.kind.isStore == isStore).length : R)

/-- The configured source table $\mathrm{Source}_r[s,j]$ of router `r`:

* Variant: `Tables.source`, plus the `StraddleLoad` count at $s=64\cdot13$ and the
  `StraddleStore` count at $s=64\cdot14$;
* Memory: source word $\lfloor s/64\rfloor$ at bit $s\bmod64$, with words `RamReadValue` (from the
  history with record increments, `ramRead`), `RdPreValue`, and `Inc` when `straddleLoad`; the
  third word is zero without the `StraddleLoad` family;
* Shift, Compare, Branch: `Tables.source`. -/
def source (zicclsm straddleLoad : Bool) :
    (r : LaneRouter) → Fin (2 ^ sourceBits zicclsm r) → Fin T → R
  | .variant, s, j =>
      Protocol.Tables.source widths bits pub .variant s j +
        (if s.val = 64 * 13 then familyCount records false j else 0) +
        (if s.val = 64 * 14 then familyCount records true j else 0)
  | .memory, s, j =>
      let bit : Fin 64 := ⟨s.val % 64, Nat.mod_lt _ (by norm_num)⟩
      if s.val / 64 = 0 then ramRead widths bits records pub bit j
      else if s.val / 64 = 1 then Protocol.Tables.rdPre widths bits pub bit j
      else if s.val / 64 = 2 ∧ straddleLoad = true then Protocol.Tables.incTable bits bit j
      else 0
  | .shift, s, j => Protocol.Tables.source widths bits pub .shift s j
  | .compare, s, j => Protocol.Tables.source widths bits pub .compare s j
  | .branch, s, j => Protocol.Tables.source widths bits pub .branch s j

end Sources

/-- A configured route tensor of configuration `cfg`: whether the admitted row has the
`StraddleLoad` family, and $\mathrm{Route}_r[c,s,h]\in\{0,1\}$ over the source indices of `cfg`
(`sourceBits cfg.zicclsm`). The selector widths are the RV64I ones (`LaneRouter.selectBits`):
mask 3 keeps six Variant bits and four `AccessKind` bits
(`crates/binary-jolt-arith/src/configuration.rs::Configuration::selector_bits`). -/
structure ConfiguredRoutes (cfg : Configuration) where
  /-- The admitted row has the `StraddleLoad` family, so the Memory router reads `Inc`. -/
  straddleLoad : Bool
  /-- The route tensor. -/
  route : (r : LaneRouter) → Fin 448 → Fin (2 ^ sourceBits cfg.zicclsm r) →
    Fin (2 ^ r.selectBits) → Bool

/-- The Memory toggles for the crossing loads that the unoccupied tensor skips. When the
`StraddleLoad` family is present, Rust evaluates both forms at each such selector. The load
form can then read `Inc` as source word 2.
`crates/binary-jolt-verifier/src/public/routes/builder.rs::Builder::memory` -/
def crossingLoadToggles (cfg : Configuration) (context : Context) : List Entry :=
  cfg.accessKinds.flatMap fun kind => (List.range 8).flatMap fun offset =>
    if Protocol.Routes.Configured.skipsLoad cfg kind offset then
      let selector := offset + 8 * cfg.accessKinds.idxOf kind
      Protocol.Routes.Configured.form cfg context .memory rdResidual selector .NOOP
          ((loadFormForTable cfg kind).getD offset []) ++
        Protocol.Routes.Configured.form cfg context .memory ramResidual selector .NOOP
          ((storeFormForTable cfg kind).getD offset [])
    else []

/-- The lane tensor for the given layout and `StraddleLoad` presence bit. Only the occupied
Memory router adds the crossing loads to the configured toggles. Sorting and cancelling equal
pairs leaves exactly the entries of odd multiplicity in each router's source domain.
`crates/binary-jolt-verifier/src/public/routes.rs::RouteTensors::lane` -/
def laneRoute (cfg : Configuration) (widths : ChunkWidths) (lowestAddress : Word)
    (straddleLoad : Bool) : ConfiguredRoutes cfg where
  straddleLoad := straddleLoad
  route router column sourceIndex selector :=
    let context : Context := ⟨widths, lowestAddress.toNat⟩
    let entries :=
      if router = .memory ∧ straddleLoad = true then
        let toggles := Protocol.Routes.Configured.memoryToggles cfg context ++
          crossingLoadToggles cfg context
        cancelPairs (toggles.mergeSort fun left right => left.code ≤ right.code)
      else Protocol.Routes.Configured.canonical cfg context router
    entries.contains ⟨column.val, sourceIndex.val, selector.val⟩

/-- The routed witness $Z[c,j]$ under the configured routes:
$Z[c,j]+[c=1]=\sum_r\sum_{s,h}\mathrm{Route}_r[c,s,h]\mathrm{Source}_r[s,j]\mathrm{Select}_r[h,j]$
with the configured sources (`source`) and the RV64I selectors (`Tables.select`). -/
def routedWitness {R : Type*} [CommRing R] [CharP R 2] {T : ℕ} {cfg : Configuration}
    (widths : ChunkWidths) (bits : Fin T → Fin 256 → R) (records : List StraddleRecord)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (routes : ConfiguredRoutes cfg)
    (c : Fin 448) (j : Fin T) : R :=
  (∑ r, ∑ s, ∑ h, Protocol.Tables.ofBool (routes.route r c s h) *
      source widths bits records pub cfg.zicclsm routes.straddleLoad r s j *
      Protocol.Tables.select widths bits pub r h j) +
    (if c.val = Lane.controlResidualColumn then 1 else 0)

/-- Whether the access of the row that cycle `j` fetches crosses a word at the cycle's byte
offset: the configured crossing bit that `StraddleObligations.parity` compares with the record
count. -/
def crossingBit {T : ℕ} (cfg : Configuration) (boolBits : Fin T → Fin 256 → Bool)
    (widths : ChunkWidths) (pub : PublicRows (logKRam widths) (logKBytecode widths))
    (j : Fin T) : Bool :=
  (laneRow cfg boolBits widths pub j).crossesWord cfg
    ((Protocol.laneParts boolBits widths j).pos.toNat % 8)

/-- The routed column of control bit 3, `CrossingControl::BIT` of the control residual
(`crates/binary-jolt-arith/src/decode.rs::CrossingControl`). -/
def crossingColumn : ℕ := Lane.controlResidualColumn + 3

/-- The crossing term that the Variant router adds to control bit 3 under Zicclsm: the crossing
bit plus both record counts. Without Zicclsm it is zero. -/
def crossingCorrection {R : Type*} [CommRing R] [CharP R 2] {T : ℕ} (cfg : Configuration)
    (boolBits : Fin T → Fin 256 → Bool) (widths : ChunkWidths) (records : List StraddleRecord)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (j : Fin T) : R :=
  if cfg.zicclsm then
    Protocol.Tables.ofBool (crossingBit cfg boolBits widths pub j) +
      familyCount records false j + familyCount records true j
  else 0

/-- **Configured routed witness, before cancellation.** `bits` is the 0/1 embedding of a Boolean
table, and for every routed column `c` and cycle `j` the configured routed witness is column `c`
of the configured lane witness (`laneWitness`), plus the crossing term at control bit 3
(`crossingCorrection`). This is the routed sum the verifier's lane relation reads. -/
def RoutedWitnessIdentity {R : Type*} [CommRing R] [CharP R 2] {T : ℕ} (cfg : Configuration)
    (widths : ChunkWidths) (bits : Fin T → Fin 256 → R) (records : List StraddleRecord)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (lowestAddress : Word)
    (routes : ConfiguredRoutes cfg) : Prop :=
  ∃ boolBits : Fin T → Fin 256 → Bool, (∀ j c, bits j c = Protocol.Tables.ofBool (boolBits j c)) ∧
    ∀ c, Protocol.routedColumn c → ∀ j,
      routedWitness widths bits records pub routes c j =
        Protocol.Tables.ofBool
            ((laneWitness records boolBits widths pub cfg lowestAddress j).column c.val) +
          if c.val = crossingColumn then
            crossingCorrection cfg boolBits widths records pub j
          else 0

/-- **Configured routed witness.** `bits` is the 0/1 embedding of a Boolean table, and for every
routed column `c` and cycle `j` the configured routed witness is column `c` of the configured lane
witness (`laneWitness`). This is `Protocol.RoutedWitnessMatchesWith` with the configured sources
and lane witness; it follows from `RoutedWitnessIdentity` when the record parity holds. -/
def RoutedWitnessMatches {R : Type*} [CommRing R] [CharP R 2] {T : ℕ} (cfg : Configuration)
    (widths : ChunkWidths) (bits : Fin T → Fin 256 → R) (records : List StraddleRecord)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (lowestAddress : Word)
    (routes : ConfiguredRoutes cfg) : Prop :=
  ∃ boolBits : Fin T → Fin 256 → Bool, (∀ j c, bits j c = Protocol.Tables.ofBool (boolBits j c)) ∧
    ∀ c, Protocol.routedColumn c → ∀ j,
      routedWitness widths bits records pub routes c j =
        Protocol.Tables.ofBool
          ((laneWitness records boolBits widths pub cfg lowestAddress j).column c.val)

/-- Without the `StraddleLoad` family (`straddleLoad = false`) no cycle fetches a load whose
access crosses a word. Rust skips the Memory forms of such loads in that case. -/
def CrossingLoadsAdmitted {T : ℕ} (cfg : Configuration) (straddleLoad : Bool)
    (boolBits : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) : Prop :=
  straddleLoad = false → ∀ j, crossingBit cfg boolBits widths pub j = true →
    Bytecode.stores (laneRow cfg boolBits widths pub j) = true

/-- The configured routes `routes` realize the lane witness of `cfg` on public rows `pub`: over
every field of characteristic two, every Boolean table whose constraint chunks are one-hot, whose
fetched row satisfies `StoresRow` at every cycle, and which has a crossing load only
with the `StraddleLoad` family (`CrossingLoadsAdmitted`), satisfies `RoutedWitnessIdentity` for
every record list. This is the configured counterpart of
`Protocol.Routes.routedWitnessMatches_of_rows`. -/
def RoutesRealize (cfg : Configuration) (widths : ChunkWidths)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (lowestAddress : Word)
    (routes : ConfiguredRoutes cfg) : Prop :=
  ∀ (F : Type) [Field F] [CharP F 2] (T : ℕ) (boolBits : Fin T → Fin 256 → Bool)
    (records : List StraddleRecord),
    (∀ j, ∀ c ∈ Protocol.Layout.constraintChunks widths,
      Protocol.Tables.OneHot (boolBits j) c.1 c.2) →
    (∀ j, ∃ (k : Fin (2 ^ logKBytecode widths)) (row : BytecodeRow),
      Protocol.Layout.bytecodeIndex widths (boolBits j) = k.val ∧ StoresRow cfg pub k row) →
    CrossingLoadsAdmitted cfg routes.straddleLoad boolBits widths pub →
      RoutedWitnessIdentity cfg widths (fun j y => (Protocol.Tables.ofBool (boolBits j y) : F))
        records pub lowestAddress routes

/-- For both occupancy cases, the tensor records the presence bit and realizes the lane witness
(`RoutesRealize`). `CanonicalLaneRoutesCorrect` states this for `laneRoute`. -/
def CanonicalRoutesCorrect (cfg : Configuration) (widths : ChunkWidths)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (lowestAddress : Word)
    (routes : Bool → ConfiguredRoutes cfg) : Prop :=
  ∀ straddleLoad : Bool, (routes straddleLoad).straddleLoad = straddleLoad ∧
    RoutesRealize cfg widths pub lowestAddress (routes straddleLoad)

end BinaryJoltQed.Constraints.Run
