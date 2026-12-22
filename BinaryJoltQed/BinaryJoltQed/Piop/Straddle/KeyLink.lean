import BinaryJoltQed.Piop.Straddle.Defs.Executable
import BinaryJoltQed.Piop.Straddle.Defs.Records
import BinaryJoltQed.Piop.Straddle.Projection

/-!
# The epoch-1 crossing key link

For each occupied crossing family $P$ the cycle router draws two coefficients
$\alpha_K, \alpha_A$ and a record point $u_P$ of length $m$. Write $s(g) = [g < L]$ for the live
selector, $e(g) = \mathrm{eq}(u_P, g)\,s(g)$ and $W_P(j) = \sum_g e(g)\,[\sigma(g) = j]$. The
router's member sums the trace side and the record members sum the record side of

$$\sum_j W_P(j)\,\big(\alpha_K C(j) + \alpha_A \mathrm{RamAddress}(b, j)\big)
  = \sum_g e(g)\,\big(\alpha_K c_k + \alpha_A(\mathrm{lift}_b(8A) + \mathrm{lift}_b(o))\big),$$

where $C(j)$ is the kind code of the cycle's access kind, $(k, o)$ is the public class of rank
$g$ and $A$ is its committed base word. The link no longer carries a value coefficient: the value
check (`ValueCheck`) binds the trace and RAM words separately, before slot routing.

The record side is evaluated as Rust does. The public class part is one mass per tile
(`classKeySum`), and the base part reads the committed base word on the live ranks
(`baseKeySum`). The record members also read the joint extension of $e$
(`jointTileMass`) at a point off the cube, which is the extension of the pointwise product of
the selector and the equality weight, not the product of their extensions.

Coverage ties the records to the straddling cycles. Each family's count table
$\mathrm{Cnt}_P(j) = \sum_{g < L} [\sigma(g) = j]$ enters the Variant router, whose constraints
force $\mathrm{Str}(j) + \sum_P \mathrm{Cnt}_P(j) = 0$ at every cycle.

## Main definitions

* `KeyCoefficients`, `KeyCoefficients.combine`, `KeyCoefficients.toLink`: the two coefficients.
* `rankPoint`, `pushWeight`, `countTable`: the Boolean point of a rank, and a record weight and
  the live count pushed to the cycles.
* `keyCycleSum`, `keyRecordSum`, `KeyLinkAt`: the two sides of the key link over a ring.
* `KeyCycle`, `LinkCycle.key`, `KeyAgrees`, `KeyAgreement`: the trace's key words and what
  agreement with them means.
* `keyTerms`, `keySource`: the terms of a key link and the cells they read.
* `Table.records`, `Table.pairAt`, `Table.recordCode`, `Table.recordAddress`, `TableKeyLinkAt`:
  the key link of a decoded crossing table.
* `classKey`, `classKeySum`, `baseKeySum`, `linkTableTarget`, `jointTileMass`: the record side
  as the record members compute it.
* `coverCount`, `CoverageHolds`: the records at a cycle, and the coverage identity on the cycle
  cube.
* `Table.recordAt`, `recordSource`: the semantic record of a live rank, given the words the
  commitment omits.
* `ValueReads`, `ValueHolds`: what the value identity reads, and the identity on the cube.
-/

namespace BinaryJoltQed.Piop.Straddle

open scoped BigOperators
open BinaryJoltQed.Bytecode BinaryJoltQed.Rv64i
open BinaryJoltQed.Protocol (lift)
open BinaryJoltQed.Records.PublicTiles
open BinaryJoltQed.Piop.VirtualOperands (RecordTable)
open BinaryJoltQed.Piop.Reduce.Ports (StraddlePair)
open BinaryJoltQed.Verifier.Transcript (F128)

/-! ## The key link over a ring -/

section Ring

variable {F : Type} [CommRing F]

variable (F) in
/-- The two link coefficients $(\alpha_K, \alpha_A)$ of one crossing family, drawn as one group
of two before the family's record point.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::LinkDraws` -/
structure KeyCoefficients where
  /-- The kind coefficient $\alpha_K$. -/
  kind : F
  /-- The address coefficient $\alpha_A$. -/
  address : F

/-- The coefficients of a drawn group of two, in draw order.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleDraws::draw_groups` -/
def KeyCoefficients.ofVector (v : Fin 2 → F) : KeyCoefficients F :=
  ⟨v 0, v 1⟩

/-- The key value $\alpha_K\,c + \alpha_A\,a$ of a code $c$ and a lifted address $a$.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::LinkDraws::terms` -/
def KeyCoefficients.combine (α : KeyCoefficients F) (code address : F) : F :=
  α.kind * code + α.address * address

/-- The Boolean point of rank `g` with `m` coordinates, low bit first. -/
def rankPoint (m g : ℕ) : Fin m → F :=
  fun k => if g.testBit k then 1 else 0

/-- The scalar push of a record weight to the cycles: cycle `j` receives the weights of the live
records that point at it, $\sum_{g < L} w(g)\,[\sigma(g) = j]$. It is the push of
`RecordTable.push` with a weight that does not depend on the bit. -/
def pushWeight (T : RecordTable) (w : ℕ → F) (j : ℕ) : F :=
  T.push (fun g _ => w g) j 0

/-- The live count table $\mathrm{Cnt}(j) = \sum_{g < L} [\sigma(g) = j]$ of a family. The
record member `LinkCount` reduces its extension at $r_3$ to $\sum_g s(g)\,\Phi_{r_3}(g)$.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs::PortFamily::plan_straddle` -/
def countTable (T : RecordTable) : ℕ → F :=
  pushWeight T fun _ => 1

/-- **The trace side** of the key link:
$\sum_{j < 2^t} W_P(j)\,(\alpha_K C(j) + \alpha_A a(j))$, where $W_P$ pushes
$\mathrm{eq}(u, g)$ and `code`, `address` are the trace's code and lifted address at each cycle.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues::members` -/
def keyCycleSum (logT : ℕ) (T : RecordTable) (code address : ℕ → F) (α : KeyCoefficients F)
    (u : Fin T.logRecords → F) : F :=
  ∑ j ∈ Finset.range (2 ^ logT), pushWeight T (cubeWeight u) j * α.combine (code j) (address j)

/-- **The record side** of the key link: $\sum_{g < L} \mathrm{eq}(u, g)\,(\alpha_K c(g) +
\alpha_A a(g))$, where `code`, `address` are each live rank's code and lifted address. -/
def keyRecordSum (T : RecordTable) (code address : ℕ → F) (α : KeyCoefficients F)
    (u : Fin T.logRecords → F) : F :=
  ∑ g ∈ Finset.range T.live, cubeWeight u g * α.combine (code g) (address g)

/-- **The key link identity** at coefficients $\alpha$ and record point $u$: the trace side equals
the record side. The trace keys are indexed by cycle and the record keys by rank. -/
def KeyLinkAt (logT : ℕ) (T : RecordTable) (traceCode traceAddress recordCode recordAddress : ℕ → F)
    (α : KeyCoefficients F) (u : Fin T.logRecords → F) : Prop :=
  keyCycleSum logT T traceCode traceAddress α u = keyRecordSum T recordCode recordAddress α u

/-- **The joint tile mass** $J(\tau; u) = \sum_{\text{tiles}} \sum_{g \in \text{tile}}
\mathrm{eq}(u, g)\,\mathrm{eq}(\tau, g)$, the extension of $\mathrm{eq}(u, g)\,s(g)$ at $\tau$,
summed over all tiles of the family.
`crates/binary-jolt-verifier/src/stages/reduce/ports/family.rs::TileTable::joint_mass` -/
def jointTileMass {α : Type} {m : ℕ} (census : Census α) (u τ : Fin m → F) : F :=
  (census.tiles.map (Tile.pairMass u τ)).sum

/-- The number of live records of a family that point at cycle `j`. -/
def coverCount (T : RecordTable) (j : ℕ) : ℕ :=
  ((Finset.range T.live).filter fun g => T.pointer g = j).card

variable (F) in
/-- **The coverage identity** on the cycle cube: at every cycle the straddle selector plus the
live counts of the families is zero. The Variant router writes this sum into a control bit that
the constraints force to zero. An absent family has no live record and counts zero.
`docs/book/src/04-families.md` -/
def CoverageHolds (logT : ℕ) (straddling : ℕ → Bool) (tables : List RecordTable) : Prop :=
  ∀ j < 2 ^ logT, boolF (straddling j) + (tables.map fun T => countTable T j).sum = (0 : F)

end Ring

/-! ## The key words -/

/-- The trace words that the key link reads at one cycle: the kind code and the relative RAM byte
address. -/
structure KeyCycle where
  /-- The kind code $C(j)$ as a field element. -/
  code : F128
  /-- The relative RAM byte address. -/
  address : BitVec 64

/-- The key words of a cycle's link words. -/
def LinkCycle.key (cycle : LinkCycle) : KeyCycle :=
  ⟨cycle.code, cycle.address⟩

/-- A record of class `pair` and base word $A$ agrees with the key words of a cycle: the cycle's
kind code is the class's and its relative address is $8A + o$. -/
structure KeyAgrees (cycle : KeyCycle) (pair : StraddlePair) (baseWord : ℕ) : Prop where
  /-- The cycle's kind code is the class's. -/
  code : cycle.code = kindCodeField pair.kind
  /-- The cycle's relative address is $8A + o$. -/
  address : cycle.address = BitVec.ofNat 64 (8 * baseWord + pair.offset)

/-- The part of `StraddleRecord.Agrees` that the key link establishes for a decoded row: the
class's kind is the row's access kind, and the base word and offset are the row's RAM word and
byte offset. The old words and the trace value come from the value check. -/
structure KeyAgreement (config : Configuration) (row : BytecodeRow) (parts : SourceParts)
    (pair : StraddlePair) (baseWord : ℕ) : Prop where
  /-- The class's kind is the access kind of the row. -/
  kind : row.accessKind config = some pair.kind
  /-- The record's base word is the row's RAM word. -/
  baseWord : baseWord = parts.ramIndex.toNat
  /-- The class's byte offset is the row's byte offset. -/
  offset : pair.offset = parts.pos.toNat % 8

/-- The two link coefficients as the epoch-5 link's three, with value coefficient zero. The
epoch-5 link summand under these coefficients is the key link's trace member. -/
def KeyCoefficients.toLink (α : KeyCoefficients F128) : LinkCoefficients :=
  ⟨α.kind, α.address, 0⟩

/-- The two link terms of a crossing family: $\alpha_K$ on the code and $\alpha_A$ on the address,
both on the family's one weight.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::LinkDraws::terms` -/
def keyTerms (α : KeyCoefficients F128) : List (F128 × LinkSource) :=
  [(α.kind, .code), (α.address, .address)]

/-- The source of a key link term among the shared cells: the code and the address. The key
link reads no native word.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues::members` -/
def keySource (cells : RouterCells) : LinkSource → F128
  | .code => cells.code
  | .address => cells.address
  | .rdPre => 0
  | .inc => 0

/-! ## The key link of a decoded table -/

variable {family : Family}

/-- Every class of a family straddles. -/
theorem Family.pair_straddles (family : Family) (h : Fin family.flagCount) :
    straddles (family.pair h).kind.width (family.pair h).offset = true := by
  have mem : family.pair h ∈ family.pairs := List.get_mem _ _
  simp only [Family.pairs, List.mem_flatMap, List.mem_map, List.mem_filter] at mem
  obtain ⟨_, _, _, ⟨_, hs⟩, same⟩ := mem
  rw [← same]
  exact hs

/-- The record table of a decoded crossing table: its record dimension, live prefix and cycle
pointers. -/
def Table.records (table : Table family) : RecordTable :=
  ⟨table.logRecords, table.census.live, fun g => (table.row g).cycle⟩

/-- The public class of rank `g`, absent off the live prefix. -/
def Table.pairAt (table : Table family) (g : ℕ) : Option StraddlePair :=
  (table.census.unrank g).map fun p => family.pair p.1

/-- The record-side code of rank `g`: the kind code of its class, zero off the live prefix. -/
def Table.recordCode (table : Table family) (g : ℕ) : F128 :=
  ((table.pairAt g).map fun pair => kindCodeField pair.kind).getD 0

/-- The record-side lifted address of rank `g` at the bit point `b`:
$\mathrm{lift}_b(8A) + \mathrm{lift}_b(o)$, zero off the live prefix. -/
def Table.recordAddress (table : Table family) (b : Fin 6 → F128) (g : ℕ) : F128 :=
  ((table.pairAt g).map fun pair =>
    lift (BitVec.ofNat 64 (8 * (table.row g).baseWord)) b +
      lift (BitVec.ofNat 64 pair.offset) b).getD 0

/-- **The key link of a decoded table** at coefficients $\alpha$, bit point $b$ and record point
$u$, against the key words of the trace's cycles.
`docs/book/src/04-families.md` -/
def TableKeyLinkAt (logT : ℕ) (table : Table family) (cycles : ℕ → KeyCycle)
    (α : KeyCoefficients F128) (b : Fin 6 → F128) (u : Fin table.logRecords → F128) : Prop :=
  KeyLinkAt logT table.records (fun j => (cycles j).code) (fun j => lift (cycles j).address b)
    table.recordCode (table.recordAddress b) α u

/-- The class key $\alpha_K c_k + \alpha_A \mathrm{lift}_b(o)$ of class `h`.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle.rs::StraddleReads::bind` -/
def classKey (family : Family) (α : KeyCoefficients F128) (b : Fin 6 → F128)
    (h : Fin family.flagCount) : F128 :=
  α.combine (kindCodeField (family.pair h).kind) (lift (BitVec.ofNat 64 (family.pair h).offset) b)

/-- **The public class sum**: each tile's mass at $u$ times the class key of its class.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle.rs::StraddleReads::bind` -/
def classKeySum {m : ℕ} (census : Census (Fin family.flagCount)) (α : KeyCoefficients F128)
    (b : Fin 6 → F128) (u : Fin m → F128) : F128 :=
  census.codeMass u (classKey family α b)

/-- The base sum $\sum_{g < L} \mathrm{eq}(u, g)\,\mathrm{lift}_b(8A(g))$ that the `LinkTable`
member reads from the committed base word on the live ranks.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs::PortFamily::plan_straddle` -/
def baseKeySum (table : Table family) (b : Fin 6 → F128) (u : Fin table.logRecords → F128) :
    F128 :=
  ∑ g ∈ Finset.range table.census.live,
    cubeWeight u g * lift (BitVec.ofNat 64 (8 * (table.row g).baseWord)) b

/-- **The `LinkTable` target** $z_P$ as the record members compute it: the public class sum plus
$\alpha_A$ times the base sum.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs::PortFamily::plan_straddle` -/
def linkTableTarget (table : Table family) (α : KeyCoefficients F128) (b : Fin 6 → F128)
    (u : Fin table.logRecords → F128) : F128 :=
  classKeySum table.census α b u + α.address * baseKeySum table b u

/-- The semantic record of rank `g`, from its decoded row and public class and from the words the
commitment omits: the old pair $B = M_1 \| M_0$ before its cycle and the trace word that a store
reads as its source. It is absent off the live prefix. -/
def Table.recordAt (table : Table family) (old : ℕ → BitVec 128) (source : ℕ → BitVec 64)
    (g : ℕ) : Option StraddleRecord :=
  (table.census.unrank g).map fun p =>
    (table.row g).lift (family.pair p.1) (family.pair_straddles p.1)
      ((old g).extractLsb' 0 64) ((old g).extractLsb' 64 64) (source g)

/-! ## The value identity of a decoded table -/

/-- What the value identity of a family reads, against the decoded table, the trace's link words
and the old pairs: the witness's pointers are the rows' cycles, its trace source at each live
record's cycle holds the cycle's value word, its old words at each live rank are the bits of the
old pair, and, for a store, its committed increment at view `view` agrees with the table's on the
physical ranks and the 128 increment bits. The store's committed claim reads exactly those
entries, and a load registers no committed claim, so a load reads no view.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
structure ValueReads (table : Table family) (view : ℕ) (cycles : ℕ → LinkCycle)
    (old : ℕ → BitVec 128) (w : ValueWitness F128) : Prop where
  /-- The witness's record pointers are the rows' cycles. -/
  pointer : ∀ g, w.pointer g = (table.row g).cycle
  /-- The trace source at each live record's cycle is the cycle's value word. -/
  sources : ∀ g < table.census.live,
    w.sources family.valueSource (table.row g).cycle =
      wordBits (cycleValueWord family (cycles (table.row g).cycle))
  /-- The old words of each live rank are the bits of its old pair. -/
  oldWords : ∀ g < table.census.live, w.oldWords g = pairBits (old g)
  /-- For a store, the committed increment agrees with the table's on the physical ranks and the
  128 increment bits. -/
  committed : family = .store →
    ∀ g < table.ranks, ∀ i < 128, w.committed view g i = table.deltaColumn F128 g i

/-- The value identity on every Boolean rank and output bit. -/
def ValueHolds (table : Table family) (view : ℕ) (w : ValueWitness F128) : Prop :=
  ∀ g < 2 ^ table.logRecords, ∀ i < family.outputWidth,
    w.residual (table.valueShape view) g i = 0

/-- The source word of the record at rank `g`: the old destination value of its row's cycle.
Only a store reads it. -/
def recordSource (table : Table family) (cycles : ℕ → LinkCycle) (g : ℕ) : BitVec 64 :=
  (cycles (table.row g).cycle).rdPre

end BinaryJoltQed.Piop.Straddle
