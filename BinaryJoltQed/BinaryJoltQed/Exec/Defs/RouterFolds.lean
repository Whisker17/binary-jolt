import BinaryJoltQed.Exec.Defs.States
import BinaryJoltQed.Exec.Defs.Routers

/-!
# Router sources, selectors and folds

The runtime side of the five router folds (`Tables.routerFold`, `Protocol/Tables/Lane.lean`), with
no Mathlib: the source and selector tables of each router at one cycle, as 64-bit words and as bits
(sources from the scanned register reads, `nextPcOf` and the fetched row, selectors from the fetched
masks and the restored position chunks); a cycle's selector indices spelled from the digits, as
Rust's `selector_with` does; one pass over the cycles with additions only, which buckets a word
whose upper 32 bits are all set by its complement plus one complement entry, as Rust's `bucket_word`
does; the dense fold table and its occupied entries; a low-first sparse bind over the touched
entries; and the openings `openRouterFold` and `openRouterFolds`. `Exec/RouterFolds.lean` proves
each definition equal to the spec. The one difference from Rust's `selector_bank`, the
$\mathrm{ap}\wedge\mathrm{exit}$ term of the Branch selector, is zero under `RV64I` on the base
path, which the module doc records.

- `sourceWords`: the source table $\mathrm{Source}_r[s,j]$ of cycle `j` as 64-bit words, bit `v`
  of word `n` being source index $s=v+64n$. Variant has sixteen words: the eight source words
  (Rs1, Rs2, RdPre, Imm, FT, PCImm, PC, NextPC), the four committed words masked to the columns
  below `Widths.variantEnd` (`VariantBits`), the word 1 (the constant source at 768) and three
  zero words. Shift has Rs2; Memory RamRead then RdPre; Compare Rs1, Rs2, Imm and the word 1
  (the constant at $s_{6:8}=3$, $s_{0:6}=0$); Branch FT then PCImm. The register words are
  the scanned reads of `scan` (`Exec/Defs/States.lean`), NextPC is `nextPcOf` of the fetched
  rows (`cycleWords` reads it for Variant only), and Imm, FT, PCImm and PC are the fetched words
  of `fetchRow`.
- `sourceBit`, `selectBit`: the Boolean source and selector tables at one cycle. The selectors
  read the fetched masks and the restored position chunks (`chunkBit`), so nothing assumes a
  chunk is one-hot. Step "Routed witness and lane openings" reads both.
- `selected`: the selector indices of one cycle, spelled from the restored digits and the kind
  mask as Rust's `selector_with` does
  (`crates/binary-jolt-kernels/src/router/shape.rs::selector_with`), with no scan of the selector
  domain.
- `foldPass`: one pass over the cycles, with additions only. Each cycle adds its weight $E[j]$
  at the set bits of its source words under each selected index, bucketing a word whose upper
  32 bits are all set by its complement plus one complement entry, as Rust's `bucket_word` does
  (`crates/binary-jolt-kernels/src/router/fold/buckets.rs::bucket_word`). It also marks the set bits and
  the complement entries that some cycle touches.
- `foldTable`: the dense fold table $\mathrm{Fold}_r[s,h]=\sum_j E[j]\,\mathrm{Source}_r[s,j]\,
  \mathrm{Select}_r[h,j]$, for the proofs and the test. `foldEntries`: its occupied entries
  only, the marked set bits, in increasing order. An unmarked entry is zero.
- `sparseMle`: the multilinear extension of a sparse table, bound one variable at a time, low
  first, over the occupied entries only. An empty table costs nothing.
- `openRouterFold inp sc r u`: the opening of `routerFold r` at `u`, the source coordinates
  followed by the selector coordinates. The cycle weights are the `eq` table of $r_1$; they
  build the table, and `sparseMle` evaluates it at `u`. `openRouterFolds` opens several folds
  with one `eq` table and one fetch of the rows.

Rust's verifier never computes a fold. It reads the five values from the proof
(`crates/binary-jolt-verifier/src/proof.rs::RouterFoldValues`), expands them
into the `router.slots` output claims
(`crates/binary-jolt-verifier/src/stages/router/slots/verify.rs::expand`, called from
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream`) and forwards them as the inputs of `router.cycles`
(`slots/verify.rs::values`, read by
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::from_upstream`).
`router.cycles` reduces them; its output expressions are the same factorization per cycle
(`claims/router_cycle.rs::RouterCycleVariantSymbolic::output_expression`,
`claims/router_cycle.rs::RouterCycleShiftSymbolic::output_expression`,
`claims/router_cycle.rs::RouterCycleMemorySymbolic::output_expression`,
`claims/router_cycle.rs::RouterCycleCompareSymbolic::output_expression`,
`claims/router_cycle.rs::RouterCycleBranchSymbolic::output_expression`).
The prover's fold is `crates/binary-jolt-prover/src/state/router.rs::BinaryProofState::fold_with_readout`,
with selectors from `crates/binary-jolt-kernels/src/router/shape.rs::RouterShape::selector_with`.

One difference, verified by reading, not by running: `row_selector` reads the selector from
the cycle's decoded bytecode row (`crates/binary-jolt-kernels/src/router/shape.rs::RouterShape::row_selector`),
not from the fetched tables, and adds the Branch $\mathrm{ap} \wedge \mathrm{exit}$ term when `ap` is set
(`crates/binary-jolt-prover/src/state/router.rs::BinaryProofState::run_fold`). `Configuration::ap` is `capture || xgf128 || port_calls`
(`crates/binary-jolt-arith/src/configuration/port.rs::ap`), and `capture` is false on every
configuration (`configuration/port.rs::capture`). The base path's configuration is
`RV64I`, the zero mask (`pub const RV64I: Self = Self(0);`, `configuration.rs::RV64I`), so all
three terms of `ap` are false and the XOR term is zero there. This module follows the spec's
tables.

Cost, per fold, as upper bounds: the cycle weights are the `eq` table of $r_1$, $T-1$ M and
$T-1$ A. The cycle pass has no multiplications and at most 64 additions per word and selected
index (`foldPass`). The readout adds at most once per occupied entry, at most 64 per word and
selected index (`foldEntries`). The bind of $k$ occupied entries on $n$ variables takes at most
$\min(nk, 2^n-1)$ M and $2\min(nk, 2^n-1)+1$ A (`sparseMle`). An empty fold costs no field
operations after the `eq` table.
-/

namespace BinaryJoltQed.Exec

open Protocol

variable {α : Type}

/-! ## Sources and selectors -/

/-- The mask of the columns `64 k, …, 64 k + 63` below `stop`: bit `v` is set when
$64k+v<\mathrm{stop}$. Cost: O(1) word operations, no field operations. -/
def columnMask (stop k : Nat) : UInt64 :=
  UInt64.ofNat (2 ^ min 64 (stop - 64 * k) - 1)

/-- The source words of router `r` at cycle `j`, from the scanned reads `rd`, the next PC `np`
and the fetched row `f`; `stop` is `Widths.variantEnd`. Cost: O(1) word operations (four
committed-word reads and masks for Variant), no field operations. -/
def sourceWords (stop : Nat) (c : Committed) (j : Nat) (rd : Reads) (np : UInt64)
    (f : FetchedRow) : Router → Array UInt64
  | .variant =>
    #[rd.rs1, rd.rs2, rd.rdPre, f.imm, f.ft, f.pcImm, f.pc, np,
      c.word j 0 &&& columnMask stop 0, c.word j 1 &&& columnMask stop 1,
      c.word j 2 &&& columnMask stop 2, c.word j 3 &&& columnMask stop 3, 1, 0, 0, 0]
  | .shift => #[rd.rs2]
  | .memory => #[rd.ramRead, rd.rdPre]
  | .compare => #[rd.rs1, rd.rs2, f.imm, 1]
  | .branch => #[f.ft, f.pcImm]

/-- $\mathrm{Source}_r[s,j]$: bit `s % 64` of source word `s / 64`. Cost: that of
`sourceWords`. -/
def sourceBit (stop : Nat) (c : Committed) (j : Nat) (rd : Reads) (np : UInt64) (f : FetchedRow)
    (r : Router) (s : Nat) : Bool :=
  bitOf ((sourceWords stop c j rd np f r).getD (s / 64) 0) (s % 64)

/-- The restored entry of digit `v` of position chunk `d` at cycle `j` (`Tables.posTable`).
Cost: at most seven bit reads. -/
def posBit (c : Committed) (j d v : Nat) : Bool := chunkBit c j (66 + 7 * d) 3 v

/-- $\mathrm{Select}_r[h,j]$ from the fetched row `f`: the Variant mask; the two position
digits and the kind mask for Shift and Compare; position digit 0 and the access kind for Memory;
$\mathrm{Branch}\wedge\mathrm{SB}$ for Branch. Cost: at most two `posBit` calls and O(1) word
operations. -/
def selectBit (c : Committed) (j : Nat) (f : FetchedRow) : Router → Nat → Bool
  | .variant, h => bitOf f.variant h
  | .shift, h => posBit c j 0 (h % 8) && posBit c j 1 (h / 8 % 8) && bitOf f.shiftKind (h / 64)
  | .memory, h => posBit c j 0 (h % 8) && bitOf f.accessKind (h / 8)
  | .compare, h => posBit c j 0 (h % 8) && posBit c j 1 (h / 8 % 8) && bitOf f.keyKind (h / 64)
  | .branch, _ => f.branch && c.bit j 64

/-- The set bits of `x` below `N`, increasing. Cost: `N` bit tests. -/
def setBits (x : UInt64) (N : Nat) : List Nat := (List.range N).filter (bitOf x)

/-- The selector indices `h` with $\mathrm{Select}_r[h,j]=1$, increasing, spelled from the digits
as Rust's `selector_with` does (`crates/binary-jolt-kernels/src/router/shape.rs::selector_with`):
the restored digits of the position chunks (`chunkDigits`) and the set bits of the kind mask, and
for Variant the set bits of its mask. It is `(List.range (selectCount r)).filter (selectBit c j f
r)` (`selected_eq`), without the scan of the selector domain, and needs no chunk to be one-hot.
Cost: each position chunk's digit list is computed once, at most 14 committed-bit reads (seven
for digit 0, one for each other digit); at most 64 bit tests of a mask; and one step per
selected index. -/
def selected (c : Committed) (j : Nat) (f : FetchedRow) : Router → List Nat
  | .variant => setBits f.variant 64
  | .shift =>
    let d0s := chunkDigits c j 66 3
    let ps := (chunkDigits c j 73 3).flatMap fun d1 => d0s.map (· + 8 * d1)
    (setBits f.shiftKind 8).flatMap fun m => ps.map (· + 64 * m)
  | .memory =>
    let d0s := chunkDigits c j 66 3
    (setBits f.accessKind 16).flatMap fun m => d0s.map (· + 8 * m)
  | .compare =>
    let d0s := chunkDigits c j 66 3
    let ps := (chunkDigits c j 73 3).flatMap fun d1 => d0s.map (· + 8 * d1)
    (setBits f.keyKind 8).flatMap fun m => ps.map (· + 64 * m)
  | .branch => if f.branch && c.bit j 64 then [0] else []

/-! ## The fold tables -/

/-- Whether Rust buckets the word `x` by its complement: its upper 32 bits are all set
(`bucket_word`, `crates/binary-jolt-kernels/src/router/fold/buckets.rs::bucket_word`). One shift and one
comparison. -/
@[inline] def complemented (x : UInt64) : Bool := x >>> 32 == 0xFFFFFFFF

/-- The number of 64-bit source words of router `r`: $2^{b_s-6}$ (16, 1, 2, 4, 2). Cost: O(1). -/
def wordCount (r : Router) : Nat := 2 ^ ((sourceSlots r).length - 6)

/-- The number of selector indices of router `r`: $2^{b_h}$ (64, 512, 128, 512, 1). Cost: O(1). -/
def selectCount (r : Router) : Nat := 2 ^ (selectSlots r).length

/-- The entries $64n+v+64w\,h$ of a fold table with `w` source words, for each `h` of `hs`, each
word `n` and each set bit `v` of `y` applied to word `n` of `ws`. Cost: 64 bit tests per word and
selected index, no field operations. -/
def wordEntries (w : Nat) (y : UInt64 → UInt64) (ws : Array UInt64) (hs : List Nat) : List Nat :=
  hs.flatMap fun h => (List.range w).flatMap fun n =>
    ((List.range 64).filter (bitOf (y (ws.getD n 0)))).map fun v => 64 * n + v + 64 * w * h

/-- The bit entries that a cycle adds its weight to under the selected indices `hs`: the
`wordEntries` of each word, or of its complement when the word is `complemented`. Cost: that of
`wordEntries`. -/
def bitEntries (w : Nat) (ws : Array UInt64) (hs : List Nat) : List Nat :=
  wordEntries w (fun x => if complemented x then ~~~x else x) ws hs

/-- The entries of the set bits of the words under the selected indices `hs`: the entries where
the cycle's term of the fold is nonzero. Cost: that of `wordEntries`. -/
def setEntries (w : Nat) (ws : Array UInt64) (hs : List Nat) : List Nat :=
  wordEntries w id ws hs

/-- The complement entries that a cycle adds its weight to: entry $n+w\,h$ for each `h` of `hs`
and each `complemented` word `n` of `ws`. That entry stands for every bit of word `n` under
`h`; adding it to the bits of the complement gives the bits of the word, in characteristic 2.
Cost: one test per word and selected index. -/
def complementEntries (w : Nat) (ws : Array UInt64) (hs : List Nat) : List Nat :=
  hs.flatMap fun h => ((List.range w).filter fun n => complemented (ws.getD n 0)).map
    fun n => n + w * h

/-- Add `e` at every entry of `ks`: one addition per entry. -/
def addAll [Add α] (e : α) (ks : List Nat) (a : Array α) : Array α :=
  ks.foldl (fun a k => a.modify k (· + e)) a

/-- Mark every entry of `ks`. Cost: one write per entry, no field operations. -/
def markAll (ks : List Nat) (m : Array Bool) : Array Bool :=
  ks.foldl (fun m k => m.set! k true) m

/-- The next PC of cycle `j` from the fetched rows: the PC of row `j + 1`, and `final` at the
last cycle, read from rows already fetched. One lookup. -/
def nextPcOf (rows : Array FetchedRow) (T : Nat) (final : UInt64) (j : Nat) : UInt64 :=
  if j + 1 < T then rows[j + 1]!.pc else final

/-- The source words of router `r` at cycle `j` (`sourceWords`), from the scan result `sc` and
the fetched rows `rows`, on a trace of length `T`. The next PC is read for Variant only, the one
router that uses it. Cost: that of `sourceWords`, and one lookup for Variant. -/
def cycleWords (inp : Inputs α) (sc : Array Reads × State) (rows : Array FetchedRow) (r : Router)
    (j : Nat) : Array UInt64 :=
  let np := match r with
    | .variant => nextPcOf rows (2 ^ inp.logT) inp.pub.final j
    | _ => 0
  sourceWords inp.widths.variantEnd inp.committed j sc.1[j]! np rows[j]! r

section Fold

variable [Add α] [Mul α] [Zero α] [One α] [Inhabited α]

/-- The pass over the cycles behind `foldTable` and `foldEntries`: the bit table, the
complement table, the marks of the set bits that some cycle touches (`setEntries`), and the
marks of the complement entries that some cycle adds to. Cycle `j` adds `E[j]` to the bit
entries and the complement entries (`bitEntries`, `complementEntries`) of its source words
under its `selected` indices.

Cost, with $w$ words and $m_j$ selected indices at cycle $j$: no multiplications. Per cycle,
`selected` (at most 28 committed-bit reads and 64 bit tests). Per selected index and word $W$,
$\mathrm{popcount}(W)$ additions, or $1+\mathrm{popcount}(\lnot W)$ when $W$ is
`complemented`, at most 64. Also $128w\,m_j$ bit tests and at most as many mark writes, no
field operations. On Rust's runs, $m_j\le1$. -/
def foldPass (inp : Inputs α) (sc : Array Reads × State) (E : Array α) (rows : Array FetchedRow)
    (r : Router) : (Array α × Array α) × (Array Bool × Array Bool) :=
  let w := wordCount r
  let H := selectCount r
  let T := 2 ^ inp.logT
  (List.range T).foldl (fun (P : (Array α × Array α) × (Array Bool × Array Bool)) j =>
      let ws := cycleWords inp sc rows r j
      let hs := selected inp.committed j rows[j]! r
      let be := bitEntries w ws hs
      let ce := complementEntries w ws hs
      ((addAll E[j]! be P.1.1, addAll E[j]! ce P.1.2),
        (markAll (setEntries w ws hs) P.2.1, markAll ce P.2.2)))
    ((Array.replicate (64 * w * H) 0, Array.replicate (w * H) 0),
      (Array.replicate (64 * w * H) false, Array.replicate (w * H) false))

/-- The fold table of router `r` at the cycle weights `E`, as a dense array: entry
$s+2^{b_s}h$ is $\sum_j E[j]\,\mathrm{Source}_r[s,j]\,\mathrm{Select}_r[h,j]$, the table
`Tables.routerFold` on the source variables then the selector variables. The bit entry plus
the complement entry of its word. The openings do not build it: they read the occupied entries
only (`foldEntries`). Cost: `foldPass` and $2^{b_s+b_h}$ additions. -/
def foldTable (inp : Inputs α) (sc : Array Reads × State) (E : Array α) (rows : Array FetchedRow)
    (r : Router) : Array α :=
  let P := foldPass inp sc E rows r
  Array.ofFn (n := 64 * wordCount r * selectCount r) fun k => P.1.1[k.val]! + P.1.2[k.val / 64]!

/-- The occupied entries of the fold table, increasing, as (index, value): the set bits that
some cycle touches (`setEntries`). Every other entry is zero. An entry may still be zero when
the weights cancel; the list keeps it. The value of an entry under a marked complement entry is
the bit entry plus the complement entry. Cost: `foldPass`, at most one addition per listed
entry under a marked complement entry (at most 64 per word and selected index), and a scan of
the $2^{b_s+b_h}$ marks with no field operations. -/
def foldEntries (inp : Inputs α) (sc : Array Reads × State) (E : Array α) (rows : Array FetchedRow)
    (r : Router) : List (Nat × α) :=
  let P := foldPass inp sc E rows r
  ((List.range (64 * wordCount r * selectCount r)).filter fun k => P.2.1[k]!).map fun k =>
    (k, if P.2.2[k / 64]! then P.1.1[k]! + P.1.2[k / 64]! else P.1.1[k]!)

/-- One low-first bind of a sparse table, (index, value) pairs in increasing index order, at
`c`: entries `2i` and `2i+1` become entry `i` with value $x + c\,(x + y)$, a missing one counting
as zero. Cost: per output entry one multiplication and at most two additions. -/
def sparseRound (c : α) : List (Nat × α) → List (Nat × α)
  | [] => []
  | (i, x) :: [] => [(i / 2, if i % 2 = 0 then x + c * x else c * x)]
  | (i, x) :: tl@((j, y) :: rest) =>
    if i % 2 = 0 ∧ j = i + 1 then (i / 2, x + c * (x + y)) :: sparseRound c rest
    else (i / 2, if i % 2 = 0 then x + c * x else c * x) :: sparseRound c tl

/-- The value at index 0 of a sparse table, the sum of its values at index 0 added to zero.
Cost: one addition per entry at index 0. After `sparseMle`'s rounds on a table in increasing
index order there is at most one such entry, so at most one addition. -/
def sparseAt0 (L : List (Nat × α)) : α :=
  ((L.filter fun p => p.1 == 0).map Prod.snd).foldr (· + ·) 0

/-- The multilinear extension of a sparse table at the points `us`, low variable first: one
`sparseRound` per coordinate, then the value at index 0. Cost, with $k$ entries on $n$
variables: round $i$ has at most $\min(k, 2^{n-1-i})$ outputs, so the rounds take at most
$\min(nk, 2^n-1)$ multiplications and twice that in additions, and `sparseAt0` at most one more
addition: at most $2\min(nk, 2^n-1)+1$ additions in all. An empty table costs no field
operations. -/
def sparseMle (us : List α) (L : List (Nat × α)) : α :=
  sparseAt0 (us.foldl (fun L c => sparseRound c L) L)

/-- The opening of `routerFold r` at `u` (the `(sourceSlots r).length` source coordinates, then
the `(selectSlots r).length` selector coordinates), from the scan result `sc` (`scan inp`). The
`eq` weights of $r_1$ build the fold table, and `sparseMle` evaluates its occupied entries
(`foldEntries`) at `u`. `none` for a point of the wrong length. Rust opens the fold at
`restriction_for(r, x)`, the slot point read at the source slots and then the selector slots
(`crates/binary-jolt-verifier/src/public/routes.rs::restriction_for`), for each router
(`crates/binary-jolt-verifier/src/stages/router/slots/lane.rs::derive_opening_points`). That gives
the opening's source-then-selector coordinate order. Rust's prover binds the slots in increasing
slot order (`crates/binary-jolt-kernels/src/router/shape.rs::RouterShape::new`), which
interleaves position and source-word variables for Memory and Compare. The value is the same
multilinear extension.

Cost, as upper bounds: the `eq` table of $r_1$ ($T-1$ M, $T-1$ A), the $T$ fetched rows,
`foldEntries`, and `sparseMle` on its $k$ entries: at most $\min(nk, 2^n-1)$ M and
$2\min(nk, 2^n-1)+1$ A, $n=b_s+b_h$, and no field operations for an empty fold. -/
def openRouterFold (inp : Inputs α) (sc : Array Reads × State) (r : Router) (u : Array α) :
    Option α :=
  if u.size = (sourceSlots r).length + (selectSlots r).length then
    some (sparseMle u.toList (foldEntries inp sc (eqTable inp.points.r₁) (fetchRows inp) r))
  else none

/-- The openings of the folds of the routers `us` at their points, sharing one `eq` table of $r_1$
and one fetch of the $T$ rows: each is `openRouterFold`. Cost: $T-1$ M and $T-1$ A for the `eq`
table, the $T$ fetched rows, and per router `foldEntries` and `sparseMle` as in
`openRouterFold`: at most $\min(nk, 2^n-1)$ M and $2\min(nk, 2^n-1)+1$ A for a fold of $k$
occupied entries on $n$ variables. Each router runs its own pass over the cycles; Rust's prover
runs one per-cycle loop for all five
(`crates/binary-jolt-kernels/src/router/fold.rs::CyclePass::run_digits`, called from
`fold_pass`). -/
def openRouterFolds (inp : Inputs α) (sc : Array Reads × State) (us : List (Router × Array α)) :
    List (Option α) :=
  let E := eqTable inp.points.r₁
  let rows := fetchRows inp
  us.map fun ru =>
    if ru.2.size = (sourceSlots ru.1).length + (selectSlots ru.1).length then
      some (sparseMle ru.2.toList (foldEntries inp sc E rows ru.1))
    else none

end Fold

end BinaryJoltQed.Exec
