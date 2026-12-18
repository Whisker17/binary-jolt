import BinaryJoltQed.Protocol.Routes

/-!
# Router route data that does not depend on the layout

The lane route entries of `Protocol.Routes.laneToggles`, split the way Rust's route asset splits
them (`crates/binary-jolt-verifier/src/public/routes/template.rs::Template`): every source that
does not depend on the layout is fixed, and the two layout-dependent Variant sources stay symbolic
references (`template.rs::Reference`): a RAM address bit at or above 3 and a lowest-address bit.
Rust substitutes them from the layout when it builds the lane routes
(`crates/binary-jolt-verifier/src/public/routes/template.rs::Template::substitute`), and the route
builder reads the same layout values for each of the two
(`crates/binary-jolt-verifier/src/public/routes/builder.rs::Builder::ram_address`,
`crates/binary-jolt-verifier/src/public/routes/builder.rs::Builder::lowest_address`).

This module holds the builder of that data and its packed format. The builder works on parts of a
router's toggles (`part`). The generator (`scripts/RouterTemplateGen.lean`) computes the literals
with the configured builder at `Configuration.rv64i` (`Template.Configured.part` and
`Template.Configured.buildPatterns`) and writes them to `Router/Data/`, where a `decide +kernel`
check proves each part's literals equal to `partData` of this module's `part`
(`Template.Configured.part_rv64i` equates the two builders' parts at `Configuration.rv64i`). A
router's packed groups are the concatenation of its parts' lists, joined by rewriting with
`encode_buildStreams` and the part checks. For the Variant patterns, `buildPatterns_eq` and the part
checks reduce the claim to the parts' literals, and a final `decide +kernel` check merges them. The
verifier reads the generated lists and never runs the builder.

The fixed toggles are sorted by the group key (column block, source block, selector, column
offset, source offset), equal pairs cancel, and runs with the same (column block, source block,
selector) become one group whose cells are (column offset, source offset) pairs. The sort is a
merge sort whose merge and rounds recurse on fuel, so that the kernel can run it: core's
`List.mergeSort` uses well-founded recursion.

The builder runs only in the generator and in the kernel checks of `Router/Data/`; no executable
function of the verifier calls it. Its toggle functions do the work of their counterparts in
`Protocol/Routes.lean`: one `sources` call per wire of each form they walk, whether or not it yields
a toggle, plus the `idxOf` scans and line and form lookups of their counterparts, so their work is
not linear in their output. `part` adds one `zipIdx` and one `slice`. Sorting $n$ keyed toggles
takes $O(n \log n)$ key comparisons (`sortFuel`), and the cancellation, grouping and packing after
it are linear in $n$. Pattern sharing (`addSelector`) is not linear: each selector compares its
group list with those of the patterns before its match and appends to a growing selector list.
-/

namespace BinaryJoltQed.Verifier.Stages.Router.Template

open BinaryJoltQed.Bytecode BinaryJoltQed.Protocol BinaryJoltQed.Protocol.Routes
open Tables (LaneRouter)

/-! ## Symbolic sources -/

/-- A layout-dependent Variant source (Rust `Reference`): RAM address bit `bit ≥ 3`, routed to
the indicator columns of the layout's RAM chunk that holds it, or lowest-address bit `bit`, routed
to the constant source when the layout's lowest address has that bit set. -/
inductive Ref where
  | ram (bit : Nat)
  | lowestAddress (bit : Nat)
  deriving DecidableEq, Repr

/-- The code of a `Ref`, `2 · bit` for a RAM bit and `2 · bit + 1` for a lowest-address bit: one
multiplication and at most one addition. -/
def Ref.code : Ref → Nat
  | .ram bit => 2 * bit
  | .lowestAddress bit => 2 * bit + 1

/-- A symbolic source: a fixed source index, or a `Ref` that the layout resolves. -/
inductive Src where
  | fixed (s : Nat)
  | ref (ρ : Ref)
  deriving DecidableEq, Repr

/-- A context for the source arms that do not read the layout: a constant. -/
def blankContext : Context := ⟨⟨[], []⟩, 0⟩

/-- `Routes.variantSources` with the lowest-address arm and the RAM arm at bits from 3 on left as
references: at most one `Routes.variantSources` or `indicatorSources` call, and one `map` over its
result. -/
def variantSources (v : Variant) (src : Source) (bit : Nat) : List Src :=
  match src with
  | .LowestAddress => [.ref (.lowestAddress bit)]
  | .RamAddress =>
      if bit < 3 then (indicatorSources (Layout.posChunkStart 0) 3 bit).map .fixed
      else [.ref (.ram bit)]
  | src => (Routes.variantSources blankContext v src bit).map .fixed

/-- `Routes.sources` with the layout-dependent Variant arms left as references: one
`variantSources`, or one `Routes.sources` and one `map` over its result. -/
def sources (r : LaneRouter) (v : Variant) (src : Source) (bit : Nat) : List Src :=
  match r with
  | .variant => variantSources v src bit
  | r => (Routes.sources blankContext r v src bit).map .fixed

/-- The sources that a symbolic source stands for in the layout context `ctx`: one list cell for a
fixed source, one `testBit` for a lowest-address bit, and one `ramAddressDigit` and one
`indicatorSources` for a RAM bit. -/
def resolve (ctx : Context) : Src → List Nat
  | .fixed s => [s]
  | .ref (.lowestAddress bit) => if ctx.lowestAddress.testBit bit then [variantOne] else []
  | .ref (.ram bit) =>
      match ramAddressDigit ctx.widths bit with
      | some ((s, k), d) => indicatorSources s k d
      | none => []

/-! ## The builder with symbolic sources

The functions below are those of `Protocol/Routes.lean`, with `wire` toggling symbolic sources.
Each does the list work of its `Routes` counterpart, plus work linear in the sources of each wire
(`sources`). -/

/-- A toggle `(column, source, selector)` with a symbolic source. -/
structure Toggle where
  column : Nat
  src : Src
  selector : Nat
  deriving DecidableEq, Repr

/-- `Routes.wire` with symbolic sources. -/
def wire (r : LaneRouter) (column h : Nat) (v : Variant) (w : Wire) : List Toggle :=
  (sources r v w.source w.bit).map fun s => ⟨column, s, h⟩

/-- `Routes.form` with symbolic sources. -/
def form (r : LaneRouter) (base h : Nat) (v : Variant) (f : Form) : List Toggle :=
  (formWires f).flatMap fun w => wire r (base + w.out) h v w

/-- `Routes.carryStep` with symbolic sources. -/
def carryStep (base h : Nat) (v : Variant) (forms : List Form) : List Toggle :=
  (forms.flatMap formWires).flatMap fun w =>
    (if w.out < 63 then wire .variant (base + w.out) h v w else []) ++
    (if 0 < w.out then wire .variant (base - 1 + w.out) h v w else []) ++
    (if w.out = 0 then wire .variant (base + 63) h v w else [])

/-- `Routes.lessThan` with symbolic sources. -/
def lessThan (h : Nat) (v : Variant) (f : Form) : List Toggle :=
  ((formWires f).filter (·.out = 0)).flatMap (wire .variant Lane.lessThanColumn h v)

/-- `Routes.laneRails` with symbolic sources. -/
def laneRails (h : Nat) (v : Variant) : Rails → List Toggle
  | .none => []
  | .adder left right sum =>
      (([right, sum].flatMap formWires).filter (·.out < 63)).flatMap
          (fun w => wire .variant (laneA + w.out) h v w) ++
        form .variant laneB h v left ++ form .variant laneB h v sum ++
        carryStep laneC h v [left, right, sum]
  | .and left right out =>
      form .variant laneA h v left ++ form .variant laneB h v right ++
        form .variant laneC h v out
  | .compare keys lt =>
      form .variant laneC h v keys.keys.1 ++ form .variant laneC h v keys.keys.2 ++
        (List.range 64).flatMap
          (fun row => wire .variant (laneA + row) h v ⟨0, .KeysDiffer, 0⟩) ++
        lessThan h v lt

/-- `Routes.variantToggles` with symbolic sources. -/
def variantToggles (v : Variant) (h : Nat) : List Toggle :=
  let line := v.lineFor .rv64i
  ⟨Lane.controlResidualColumn, .fixed variantOne, h⟩ :: laneRails h v line.rails ++
    form .variant Lane.controlResidualColumn h v line.control ++
    (List.range 64).flatMap (fun bit =>
      wire .variant (rdResidual + bit) h v ⟨0, .RdWriteValue, bit⟩ ++
      wire .variant (nextPCResidual + bit) h v ⟨0, .NextPC, bit⟩ ++
      if bindsStoreValue v then wire .variant (ramResidual + bit) h v ⟨0, .Inc, bit⟩ else []) ++
    form .variant rdResidual h v line.rdExpected ++
    form .variant nextPCResidual h v line.nextPcExpected

/-- The toggles of `Routes.shiftToggles` for shift kind `k`, with symbolic sources. -/
def shiftKindToggles (k : ShiftKind) : List Toggle :=
  (List.range 64).flatMap fun pos =>
    form .shift rdResidual (pos + 64 * ShiftKind.all.idxOf k) .NOOP
      ((shiftFormTable k).getD pos [])

/-- `Routes.shiftToggles` with symbolic sources. -/
def shiftToggles : List Toggle := shiftKinds.flatMap shiftKindToggles

/-- `Routes.memoryToggles` with symbolic sources. -/
def memoryToggles : List Toggle :=
  Configuration.rv64i.accessKinds.flatMap fun k => (List.range 8).flatMap fun pos =>
    let h := pos + 8 * Configuration.rv64i.accessKinds.idxOf k
    form .memory rdResidual h .NOOP ((loadFormForTable .rv64i k).getD pos []) ++
      form .memory ramResidual h .NOOP ((storeFormTable k).getD pos [])

/-- `Routes.compareBlock` with symbolic sources. -/
def compareBlock (k : KeyKind) (pos : Nat) : List Toggle :=
  ((formWires k.keys.2).filter (·.out = pos)).flatMap
      (wire .compare Lane.rightKeyBitColumn (pos + 64 * KeyKind.all.idxOf k) .NOOP) ++
    ((formWires k.keys.1 ++ formWires k.keys.2).filter (·.out < pos)).flatMap
      (fun w => wire .compare (laneB + w.out) (pos + 64 * KeyKind.all.idxOf k) .NOOP w) ++
    [⟨laneB + pos, .fixed (64 * 3), pos + 64 * KeyKind.all.idxOf k⟩]

/-- The toggles of `Routes.compareToggles` for key kind `k`, with symbolic sources. -/
def compareKindToggles (k : KeyKind) : List Toggle := (List.range 64).flatMap (compareBlock k)

/-- `Routes.compareToggles` with symbolic sources. -/
def compareToggles : List Toggle := keyKinds.flatMap compareKindToggles

/-- `Routes.laneToggles` with symbolic sources. -/
def toggles : LaneRouter → List Toggle
  | .variant => Configuration.rv64i.variants.zipIdx.flatMap fun (v, h) => variantToggles v h
  | .shift => shiftToggles
  | .memory => memoryToggles
  | .compare => compareToggles
  | .branch => form .branch nextPCResidual 0 .NOOP branchForm

/-- The entry of a toggle with a fixed source: one match. -/
def Toggle.fixed? (t : Toggle) : Option Entry :=
  match t.src with
  | .fixed s => some ⟨t.column, s, t.selector⟩
  | .ref _ => none

/-- A Variant toggle with a `Ref` source, as `(selector, column, ref)`: one match. -/
def Toggle.ref? (t : Toggle) : Option (Nat × Nat × Ref) :=
  match t.src with
  | .fixed _ => none
  | .ref ρ => some (t.selector, t.column, ρ)

/-! ## Parts

Each kernel check of `Router/Data/` evaluates one part of a router's toggles, so that no check
holds all the toggles of a large router at once. -/

/-- Items `n · i` to `n · i + n - 1` of a list: one multiplication, then `drop` and `take`, which
visit at most `n · i + n` list cells. -/
def slice {α : Type} (n i : Nat) (l : List α) : List α := (l.drop (n * i)).take n

/-- The number of parts of router `r`'s toggles: a constant. -/
def partCount : LaneRouter → Nat
  | .variant => 6
  | .shift => 3
  | .compare => 5
  | .memory => 1
  | .branch => 1

/-- Part `i` of router `r`'s toggles: those of up to eight Variant variants (parts 0 to 4 hold eight
each and part 5 the last five of the 45 RV64I variants), of two shift kinds or of one key kind, or
all the Memory or Branch toggles. For the Variant router one `zipIdx` of the whole variant list,
which visits its 45 cells; then one `slice` and the toggle functions of the sliced items. -/
def part : LaneRouter → Nat → List Toggle
  | .variant, i =>
      (slice 8 i Configuration.rv64i.variants.zipIdx).flatMap fun (v, h) => variantToggles v h
  | .shift, i => (slice 2 i shiftKinds).flatMap shiftKindToggles
  | .compare, i => (slice 1 i keyKinds).flatMap compareKindToggles
  | .memory, i => if i = 0 then memoryToggles else []
  | .branch, i => if i = 0 then toggles .branch else []

/-- The first `k` slices of `n` items make up the first `n · k` items. -/
theorem flatMap_range_slice {α : Type} (n : Nat) (l : List α) (k : Nat) :
    (List.range k).flatMap (fun i => slice n i l) = l.take (n * k) := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [List.range_succ, List.flatMap_append, ih, Nat.mul_succ, List.take_add]
    simp [slice]

/-- A `flatMap` over a list is the `flatMap` over its slices, when the slices cover it. -/
theorem flatMap_slices {α β : Type} (n k : Nat) (l : List α) (f : α → List β)
    (h : l.length ≤ n * k) :
    (List.range k).flatMap (fun i => (slice n i l).flatMap f) = l.flatMap f := by
  rw [← List.flatMap_assoc, flatMap_range_slice, List.take_of_length_le h]

/-- The parts of router `r` make up its toggles. -/
theorem flatMap_part (r : LaneRouter) :
    (List.range (partCount r)).flatMap (part r) = toggles r := by
  cases r with
  | variant => exact flatMap_slices 8 6 _ _ (by decide)
  | shift => exact flatMap_slices 2 3 _ _ (by decide)
  | compare => exact flatMap_slices 1 5 _ _ (by decide)
  | memory => simp [partCount, part, toggles]
  | branch => simp [partCount, part]

/-! ## Sorting on fuel -/

/-- Merges two lists of keyed items, each sorted by key, taking the left item on equal keys.
Recursion on `fuel`; with `fuel` at least the total length the result is sorted, and it is a
permutation of `xs ++ ys` for every `fuel`. At most `fuel` key comparisons and as many list cells,
and one `++` that copies the rest of `xs` when the fuel runs out. -/
def mergeFuel {α : Type} : Nat → List (Nat × α) → List (Nat × α) → List (Nat × α)
  | 0, xs, ys => xs ++ ys
  | _ + 1, [], ys => ys
  | _ + 1, x :: xs, [] => x :: xs
  | n + 1, x :: xs, y :: ys =>
      if x.1 ≤ y.1 then x :: mergeFuel n xs (y :: ys) else y :: mergeFuel n (x :: xs) ys

/-- One round of a bottom-up merge sort: merges neighbouring runs, each with its length. One
`mergeFuel` per pair, with fuel the pair's stated length, so at most that many comparisons. -/
def mergePairs {α : Type} : List (Nat × List (Nat × α)) → List (Nat × List (Nat × α))
  | (n, a) :: (m, b) :: rest => (n + m, mergeFuel (n + m) a b) :: mergePairs rest
  | runs => runs
termination_by structural runs => runs

/-- Rounds of `mergePairs` until one run is left, at most `fuel` rounds. Each round halves the
number of runs, rounding up, so $k$ runs take $\lceil \log_2 k \rceil$ rounds. If the fuel runs out
first, it concatenates the remaining runs. -/
def mergeRounds {α : Type} : Nat → List (Nat × List (Nat × α)) → List (Nat × α)
  | _, [] => []
  | _, [(_, a)] => a
  | 0, runs => runs.flatMap Prod.snd
  | n + 1, runs => mergeRounds n (mergePairs runs)

/-- Sorts keyed items by key, stably. Sixty-four rounds sort any list shorter than $2^{64}$. For
$n$ items: $\lceil \log_2 n \rceil$ rounds of at most $n$ comparisons, $O(n \log n)$ in all. -/
def sortFuel {α : Type} (xs : List (Nat × α)) : List (Nat × α) :=
  mergeRounds 64 (xs.map fun x => (1, [x]))

/-! ## Kernel checks of sorted blocks -/

/-- Merge two sorted blocks. The outer recursion advances the left block and the inner
recursion advances the right one. Each comparison consumes one entry, taking the left
entry on equal keys, so there are at most as many comparisons as entries. -/
private noncomputable def mergeBlocks {α : Type} :
    List (Nat × α) → List (Nat × α) → List (Nat × α) :=
  List.rec (motive := fun _ => List (Nat × α) → List (Nat × α)) id fun x xs left =>
    List.rec (motive := fun _ => List (Nat × α)) (x :: xs) fun y ys right =>
      bif Nat.ble x.1 y.1 then x :: left (y :: ys) else y :: right

/-- A block merge consumes exactly the two blocks. Their total length suffices for
`mergeFuel` to make the same choices, including when the keys agree. -/
private theorem mergeBlocks_eq {α : Type} (fuel : Nat) (xs ys : List (Nat × α))
    (enough : xs.length + ys.length ≤ fuel) :
    mergeBlocks xs ys = mergeFuel fuel xs ys ∧
      (mergeBlocks xs ys).length = xs.length + ys.length := by
  induction fuel generalizing xs ys with
  | zero =>
    obtain ⟨rfl, rfl⟩ : xs = [] ∧ ys = [] := by simpa using enough
    exact ⟨rfl, rfl⟩
  | succ fuel ih =>
    cases xs with
    | nil => exact ⟨rfl, (Nat.zero_add _).symm⟩
    | cons x xs =>
      cases ys with
      | nil => exact ⟨rfl, rfl⟩
      | cons y ys =>
        have step : mergeBlocks (x :: xs) (y :: ys) =
            (bif Nat.ble x.1 y.1 then x :: mergeBlocks xs (y :: ys)
             else y :: mergeBlocks (x :: xs) ys) := rfl
        rw [step, mergeFuel]
        simp only [List.length_cons] at enough
        by_cases earlier : x.1 ≤ y.1
        · obtain ⟨same, size⟩ := ih xs (y :: ys) (by simp; omega)
          simp only [Nat.ble_eq_true_of_le earlier, Bool.cond_true, earlier, ↓reduceIte,
            List.length_cons, size, ← same, true_and]
          omega
        · obtain ⟨same, size⟩ := ih (x :: xs) ys (by simp; omega)
          have later : Nat.ble x.1 y.1 = false := Bool.eq_false_iff.mpr (by simpa using earlier)
          simp only [later, Bool.cond_false, earlier, ↓reduceIte, List.length_cons,
            size, ← same, true_and]
          exact Nat.add_assoc _ _ _

/-- Start the merge rounds with sorted pairs. An odd last item forms its own block.
One comparison per pair, without building the intermediate list of singleton runs. -/
private noncomputable def initialBlocks {α : Type} : List (Nat × α) → List (Nat × List (Nat × α))
  | [] => []
  | [x] => [(1, [x])]
  | x :: y :: rest =>
    (2, bif Nat.ble x.1 y.1 then [x, y] else [y, x]) :: initialBlocks rest
termination_by structural xs => xs

/-- The first round makes exactly the pairs that the singleton sort would merge. -/
private theorem initialBlocks_eq {α : Type} : ∀ xs : List (Nat × α),
    initialBlocks xs = mergePairs (xs.map fun x => (1, [x]))
  | [] => rfl
  | [_] => rfl
  | x :: y :: rest => by
    rw [initialBlocks, initialBlocks_eq rest, List.map_cons, List.map_cons, mergePairs]
    change (2, _) :: _ = (2, mergeFuel 2 [x] [y]) :: _
    rw [mergeFuel]
    by_cases h : x.1 ≤ y.1
    · simp [h, Nat.ble_eq_true_of_le h, mergeFuel]
    · have gt : Nat.ble x.1 y.1 = false := Bool.eq_false_iff.mpr (by simpa using h)
      simp [h, gt, mergeFuel]

/-- One round joins neighboring sorted blocks. The sum of the two lengths bounds the
number of key comparisons needed for each merge. -/
private noncomputable def joinBlocks {α : Type} :
    List (Nat × List (Nat × α)) → List (Nat × List (Nat × α))
  | (n, a) :: (m, b) :: rest => (n + m, mergeBlocks a b) :: joinBlocks rest
  | blocks => blocks
termination_by structural blocks => blocks

/-- A block records its length so that the original merge has sufficient fuel. -/
private def Sized {α : Type} (blocks : List (Nat × List (Nat × α))) : Prop :=
  ∀ block ∈ blocks, block.2.length = block.1

/-- A pair contains two items and the possible final singleton contains one. -/
private theorem initialBlocks_sized {α : Type} : ∀ xs : List (Nat × α), Sized (initialBlocks xs)
  | [] => by simp [Sized, initialBlocks]
  | [_] => by simp [Sized, initialBlocks]
  | x :: y :: rest => by
    rw [initialBlocks]
    refine List.forall_mem_cons.mpr ⟨?_, initialBlocks_sized rest⟩
    cases Nat.ble x.1 y.1 <;> simp

/-- A merge round preserves block lengths and agrees with the original round. -/
private theorem joinBlocks_eq {α : Type} : ∀ blocks : List (Nat × List (Nat × α)), Sized blocks →
    joinBlocks blocks = mergePairs blocks ∧ Sized (joinBlocks blocks)
  | [], sized => ⟨rfl, sized⟩
  | [_], sized => ⟨rfl, sized⟩
  | (n, a) :: (m, b) :: rest, sized => by
    simp only [Sized, List.forall_mem_cons] at sized
    obtain ⟨left, right, tail⟩ := sized
    obtain ⟨same, size⟩ := mergeBlocks_eq (n + m) a b (by rw [left, right])
    obtain ⟨joined, sizes⟩ := joinBlocks_eq rest tail
    rw [joinBlocks, mergePairs]
    refine ⟨by rw [same, joined], List.forall_mem_cons.mpr ⟨?_, sizes⟩⟩
    exact size.trans (congrArg₂ Nat.add left right)

/-- Each round at least halves the block count, rounding up. As in `mergeRounds`, the
remaining blocks are concatenated if the round budget runs out. -/
private noncomputable def sortedBlocks {α : Type} :
    Nat → List (Nat × List (Nat × α)) → List (Nat × α)
  | _, [] => []
  | _, [(_, a)] => a
  | 0, blocks => blocks.flatMap Prod.snd
  | n + 1, blocks => sortedBlocks n (joinBlocks blocks)

/-- Correct lengths at the start suffice for all subsequent rounds. -/
private theorem sortedBlocks_eq {α : Type} (fuel : Nat) (blocks : List (Nat × List (Nat × α)))
    (sized : Sized blocks) : sortedBlocks fuel blocks = mergeRounds fuel blocks := by
  induction fuel generalizing blocks with
  | zero =>
    match blocks with
    | [] | [(_, _)] | _ :: _ :: _ => rfl
  | succ fuel ih =>
    match blocks with
    | [] | [(_, _)] => rfl
    | a :: b :: rest =>
      obtain ⟨same, sizes⟩ := joinBlocks_eq _ sized
      exact (ih _ sizes).trans (congrArg (mergeRounds fuel) same)

/-- The first round sorts pairs. The remaining rounds merge these smaller sorted blocks. -/
theorem sortFuel_blocks {α : Type} (xs : List (Nat × α)) :
    sortFuel xs = sortedBlocks 63 (initialBlocks xs) := by
  rw [sortedBlocks_eq _ _ (initialBlocks_sized xs), initialBlocks_eq]
  match xs with
  | [] | [_] | _ :: _ :: _ => rfl

/-- Removes adjacent equal pairs, left to right: on a sorted list, a run of `k` equal items leaves
one item when `k` is odd and none when it is even. At most one equality test per item. -/
def cancelAdjacent {α : Type} [DecidableEq α] : List α → List α
  | [] => []
  | a :: t => match t with
    | [] => [a]
    | b :: rest => if a = b then cancelAdjacent rest else a :: cancelAdjacent (b :: rest)
termination_by structural l => l

/-! ## Groups -/

/-- A cell `(column offset, source offset)` of a group. -/
abbrev Cell := Fin 64 × Fin 64

/-- A group of router entries: its column block, source block and selector, and its cells. The
entry of cell `(a, f)` is `(64 · colBlock + a, 64 · srcBlock + f, selector)`. -/
structure Group where
  colBlock : Nat
  srcBlock : Nat
  selector : Nat
  cells : List Cell
  deriving DecidableEq, Repr

/-- The group key of an entry: (column block, source block, selector, column offset, source
offset), as one number whose order is the lexicographic order on in-range entries. A constant
number of `Nat` operations. -/
def entryKey (e : Entry) : Nat :=
  (((e.column / 64) * 16 + e.source / 64) * 512 + e.selector) * 4096 +
    (e.column % 64) * 64 + e.source % 64

/-- The cell of an entry: two remainders. -/
def entryCell (e : Entry) : Cell :=
  (⟨e.column % 64, Nat.mod_lt _ (by decide)⟩, ⟨e.source % 64, Nat.mod_lt _ (by decide)⟩)

/-- The runs of `xs` after the current run, whose key is `k` and whose values so far are `acc`,
last first. A constant number of `key` and `val` calls and key tests per item, and one `reverse`
per run: linear in `acc.length + xs.length`. -/
def runsFrom {α κ β : Type} [DecidableEq κ] (key : α → κ) (val : α → β) (k : κ) (acc : List β) :
    List α → List (κ × List β)
  | [] => [(k, acc.reverse)]
  | x :: xs =>
      if key x = k then runsFrom key val k (val x :: acc) xs
      else (k, acc.reverse) :: runsFrom key val (key x) [val x] xs

/-- Splits a list into runs of consecutive items with the same key, each with the key and the
values of its items. The recursion keeps the current run in an accumulator, so that the kernel
reduces it without nesting a call per item. Linear in the list (`runsFrom`). -/
def runs {α κ β : Type} [DecidableEq κ] (key : α → κ) (val : α → β) : List α → List (κ × List β)
  | [] => []
  | x :: xs => runsFrom key val (key x) [val x] xs

/-- The group of an entry: its column block, source block and selector. Two divisions. -/
def entryGroup (e : Entry) : Nat × Nat × Nat := (e.column / 64, e.source / 64, e.selector)

/-- Splits a list of entries into groups of consecutive entries with the same column block,
source block and selector: one `runs` and one `map`, linear in the entries. -/
def groupEntries (es : List Entry) : List Group :=
  (runs entryGroup entryCell es).map fun (g, cells) => ⟨g.1, g.2.1, g.2.2, cells⟩

/-- The items of a list of keyed items: one `map`. -/
def unkey {α : Type} (es : List (Nat × α)) : List α := es.map Prod.snd

/-- The groups of a list of toggles: its toggles with fixed sources, sorted by the group key, with
equal pairs cancelled, split into groups. For $n$ toggles, one `entryKey` per fixed toggle,
`sortFuel` with $O(n \log n)$ comparisons, and linear passes for the rest. -/
def streamsOf (ts : List Toggle) : List Group :=
  groupEntries (unkey (cancelAdjacent (sortFuel (ts.filterMap fun t =>
    t.fixed?.map fun e => (entryKey e, e)))))

/-- Router `r`'s groups: the groups of its parts, part by part. One `part` and one `streamsOf` per
part. -/
def buildStreams (r : LaneRouter) : List Group :=
  (List.range (partCount r)).flatMap fun i => streamsOf (part r i)

/-! ## Packed format

A packed group stores its column block, source block, selector and cell count as `Nat`s, and its
cells as 12-bit codes `64 · a + f`, five to a `Nat` with the first cell in the lowest bits, so
that every packed `Nat` is below $2^{60}$. -/

/-- The 12-bit code of a cell: one multiplication and one addition. -/
def Cell.code (c : Cell) : Nat := 64 * c.1.val + c.2.val

/-- Packs up to five 12-bit codes into one `Nat`, the first in the lowest bits: one multiplication
and one addition per code. -/
def packWord (cs : List Nat) : Nat := cs.foldr (fun c w => c + 4096 * w) 0

/-- Packs 12-bit codes five to a `Nat`: one `packWord` per block of at most five codes. -/
def packCodes : List Nat → List Nat
  | [] => []
  | c₁ :: c₂ :: c₃ :: c₄ :: c₅ :: rest => packWord [c₁, c₂, c₃, c₄, c₅] :: packCodes rest
  | cs => [packWord cs]
termination_by structural cs => cs

/-- A packed group. -/
structure Packed where
  colBlock : Nat
  srcBlock : Nat
  selector : Nat
  count : Nat
  words : List Nat
  deriving DecidableEq, Repr

/-- Packs groups: per group one `length`, one `Cell.code` per cell and one `packCodes`, linear in
the groups plus the cells. -/
def encode (gs : List Group) : List Packed :=
  gs.map fun g => ⟨g.colBlock, g.srcBlock, g.selector, g.cells.length,
    packCodes (g.cells.map Cell.code)⟩

/-! ## Patterns -/

/-- A group of a pattern: a column block and a `Ref`, and the column offsets in that block
whose entry reads the `Ref`. -/
structure PatternGroup where
  colBlock : Nat
  ref : Ref
  offsets : List (Fin 64)
  deriving DecidableEq, Repr

/-- The key of a `Ref` toggle `(selector, column, ref)`: (selector, column block,
`Ref` code, column offset). A constant number of `Nat` operations. -/
def refKey (t : Nat × Nat × Ref) : Nat :=
  ((t.1 * 8 + t.2.1 / 64) * 256 + t.2.2.code) * 64 + t.2.1 % 64

/-- The column offset of a `Ref` toggle: one remainder. -/
def refOffset (t : Nat × Nat × Ref) : Fin 64 := ⟨t.2.1 % 64, Nat.mod_lt _ (by decide)⟩

/-- Per selector, the pattern groups of sorted `Ref` toggles: two `runs`, linear in the toggles. -/
def refGroups (ts : List (Nat × Nat × Ref)) : List (Nat × List PatternGroup) :=
  runs (fun g : (Nat × Nat × Ref) × List (Fin 64) => g.1.1)
    (fun g => ⟨g.1.2.1, g.1.2.2, g.2⟩)
    (runs (fun t : Nat × Nat × Ref => (t.1, t.2.1 / 64, t.2.2)) refOffset ts)

/-- A packed pattern group: column block, `Ref` code, offset count, and the offsets five to a
`Nat`. -/
structure PackedPatternGroup where
  colBlock : Nat
  ref : Nat
  count : Nat
  words : List Nat
  deriving DecidableEq, Repr

/-- Packs a pattern group: one `length`, one `map` and one `packCodes`, linear in the offsets. -/
def PatternGroup.encode (g : PatternGroup) : PackedPatternGroup :=
  ⟨g.colBlock, g.ref.code, g.offsets.length, packCodes (g.offsets.map Fin.val)⟩

/-- A packed pattern: the selectors that share it and its packed groups. -/
structure PackedPattern where
  selectors : List Nat
  groups : List PackedPatternGroup
  deriving DecidableEq, Repr

/-- The packed pattern groups, per selector, of the toggles with `Ref` sources in a list of
toggles: sorted, with equal pairs cancelled, grouped by (column block, `Ref`). For $n$ toggles,
one `refKey` per `Ref` toggle, `sortFuel` with $O(n \log n)$ comparisons, and linear passes for the
rest. -/
def refSelectors (ts : List Toggle) : List (Nat × List PackedPatternGroup) :=
  (refGroups (unkey (cancelAdjacent (sortFuel (ts.filterMap fun t =>
    t.ref?.map fun x => (refKey x, x)))))).map fun (h, gs) => (h, gs.map PatternGroup.encode)

/-- Adds selector `h` with its groups `gs` to a list of patterns: to the pattern with the same
groups, or as a new pattern. At most one comparison of group lists per pattern, and one `++` over
the selectors of the pattern that matches. -/
def addSelector (h : Nat) (gs : List PackedPatternGroup) : List PackedPattern → List PackedPattern
  | p :: ps => if p.groups = gs then { p with selectors := p.selectors ++ [h] } :: ps
      else p :: addSelector h gs ps
  | [] => [⟨[h], gs⟩]
termination_by structural ps => ps

/-- Merges selectors with equal groups into patterns, in order of first appearance: one
`addSelector` per selector. -/
def sharePatterns (xs : List (Nat × List PackedPatternGroup)) : List PackedPattern :=
  xs.foldl (fun ps (h, gs) => addSelector h gs ps) []

/-- Adds the selectors of pattern `p` to a list of patterns, one by one: one `addSelector` per
selector. -/
def addPattern (ps : List PackedPattern) (p : PackedPattern) : List PackedPattern :=
  p.selectors.foldl (fun ps h => addSelector h p.groups ps) ps

/-- The packed patterns of a list of toggles: one `refSelectors` and one `sharePatterns`. -/
def patternsOf (ts : List Toggle) : List PackedPattern := sharePatterns (refSelectors ts)

/-- The Variant router's packed patterns: the patterns of its parts, merged so that
selectors with equal groups share one pattern. One `part` and one `patternsOf` per part, and one
`addPattern` per pattern of the parts. -/
def buildPatterns : List PackedPattern :=
  ((List.range (partCount .variant)).flatMap fun i => patternsOf (part .variant i)).foldl
    addPattern []

/-! ## The checked data of a part -/

/-- What the kernel check of one part covers: its packed groups and its packed
patterns. One `streamsOf` with `encode`, and one `patternsOf`. -/
def partData (ts : List Toggle) : List Packed × List PackedPattern :=
  (encode (streamsOf ts), patternsOf ts)

/-- Check fixed entries and symbolic references by merging sorted blocks of two.
Both lists use the original stable sort, so cancellation sees exactly the same neighbors. -/
theorem partData_blocks (ts : List Toggle) :
    partData ts =
      (encode (groupEntries (unkey (cancelAdjacent (sortedBlocks 63 (initialBlocks
        (ts.filterMap fun t => t.fixed?.map fun e => (entryKey e, e))))))),
       sharePatterns ((refGroups (unkey (cancelAdjacent (sortedBlocks 63 (initialBlocks
         (ts.filterMap fun t => t.ref?.map fun x => (refKey x, x))))))).map
           fun (h, gs) => (h, gs.map PatternGroup.encode))) := by
  rw [← sortFuel_blocks, ← sortFuel_blocks]
  rfl

/-- Router `r`'s packed groups are those of the checked data of its parts. -/
theorem encode_buildStreams (r : LaneRouter) :
    encode (buildStreams r) =
      (List.range (partCount r)).flatMap fun i => (partData (part r i)).1 := by
  simp only [buildStreams, encode, partData, List.map_flatMap]

/-- The Variant patterns merge those of the checked data of its parts. -/
theorem buildPatterns_eq :
    buildPatterns = ((List.range (partCount .variant)).flatMap fun i =>
      (partData (part .variant i)).2).foldl addPattern [] := rfl

end BinaryJoltQed.Verifier.Stages.Router.Template
