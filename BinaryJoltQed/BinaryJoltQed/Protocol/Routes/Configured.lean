import BinaryJoltQed.Protocol.Routes
import BinaryJoltQed.Bytecode.Flags

/-!
# Lane route toggles of every configuration

`Protocol/Routes.lean` builds the lane route toggles of `Configuration.rv64i`. `Configured` threads
the configuration through each of these places where Rust's `Builder::collect(RouteDomain::Lane)`
(`crates/binary-jolt-verifier/src/public/routes/builder.rs::Builder::collect`) reads it:

- the Variant router walks `cfg.variants` at their dense selectors, with the lines
  `Variant.lineFor cfg` (`Configured.variantToggles`, `Configured.laneToggles`), and under `zicclsm`
  also toggles control bit 3 (`Configured.crossingToggles`);
- the Shift and Compare routers take their kinds from `cfg.variants` (`builder.rs::Builder::shift`,
  `builder.rs::Builder::compare_keys`; `Configured.shiftKinds`, `Configured.keyKinds`);
- the Memory router walks `cfg.accessKinds` with the configured load and store forms
  (`builder.rs::Builder::memory`, `Configured.memoryToggles`);
- the Memory router's source list reads `Inc`, as word 2, when `zicclsm` holds
  (`public/routes/source_list.rs::source_words_for`, `Configured.routerWord`).

These are the lane routes of a proof without StraddleLoad records, which the Lean fixtures compare
with `RouteTensors::lane(layout, false)`. Rust then omits each straddling load position of the
Memory router (`Configured.skipsLoad`) and drops `Inc` from the Memory source list. The load forms
at those positions are the only Memory forms that read `Inc`, so `routerWord` keeps the source list
of an occupied load family and no Memory toggle reads word 2.

The other routers' source lists do not depend on the configuration (`routerWord_of_ne_memory`), and
the Variant router reads its sources through `variantSources`, which does not either. Rust's
capture branch of the Memory router is unreachable, since no configuration sets `hid`
(`Configuration.hid_eq_false`).

The route tensor `laneRoute` and the index ranges of `Entry.inRange` stay those of RV64I: they are
indexed by `Tables.LaneRouter`, whose source widths are RV64I's. At `Configuration.rv64i` every
configured builder is the RV64I one (`canonical_rv64i`).

Cost. A builder's work is not linear in the toggles it returns. Each `form` walks the wires of its
form (`formWires`) and makes one `sources` call per wire, which can return no source, and
`compareBlock` filters the wires of both key forms once per position. So a builder costs one
`sources` per wire it walks, plus the catalogue scans and table lookups its docstring names. The
wires walked and the number $N$ of toggles of one router depend only on the configuration's
catalogues (at most 46 variants and 14 access kinds), the fixed line and form tables, and the
layout's chunk widths, not on the trace length, the RAM size or the bytecode size. `canonical` sorts
its $N$ toggles in $O(N\log N)$ comparisons and then cancels pairs in one linear pass.
-/

namespace BinaryJoltQed.Protocol.Routes

open BinaryJoltQed.Bytecode
open Tables (LaneRouter)

namespace Configured

/-- The word of a source in the source list of a router other than Variant, for configuration `cfg`
(`public/routes/source_list.rs::source_words_for`): Memory reads `Inc` as word 2 when `cfg.zicclsm`
holds, and otherwise the source lists are those of `routerWord`. Cost: constant. -/
def routerWord (cfg : Configuration) : LaneRouter → Source → Option Nat
  | .memory, .Inc => if cfg.zicclsm then some 2 else none
  | r, src => Routes.routerWord r src

/-- Only the Memory router's source list depends on the configuration. -/
theorem routerWord_of_ne_memory (cfg : Configuration) {r : LaneRouter} (h : r ≠ .memory)
    (src : Source) : routerWord cfg r src = Routes.routerWord r src := by
  cases r <;> cases src <;> first | rfl | exact absurd rfl h

theorem routerWord_rv64i : routerWord .rv64i = Routes.routerWord := by
  funext r src
  cases r <;> cases src <;> rfl

/-- `AccessKind::width` (`crates/binary-jolt-arith/src/variant.rs::AccessKind::width`). Cost:
constant. -/
def accessWidth : AccessKind → Nat
  | .LB | .LBU | .SB => 1
  | .LH | .LHU | .SH | .LOAD2_X0 => 2
  | .LW | .LWU | .SW | .LOAD4_X0 => 4
  | .LD | .SD | .LOAD8_X0 => 8

/-- `AccessKind::is_store` (`crates/binary-jolt-arith/src/variant.rs::AccessKind::is_store`). Cost:
constant. -/
def storeKind : AccessKind → Bool
  | .SB | .SH | .SW | .SD => true
  | _ => false

/-- Whether the Memory router omits the load of kind `k` at byte offset `pos`: under `zicclsm`, a
straddling load when the proof has no StraddleLoad records
(`public/routes/builder.rs::Builder::memory`). Cost: constant. -/
def skipsLoad (cfg : Configuration) (k : AccessKind) (pos : Nat) : Bool :=
  cfg.zicclsm && !storeKind k && straddles (accessWidth k) pos

theorem skipsLoad_rv64i (k : AccessKind) (pos : Nat) : skipsLoad .rv64i k pos = false := rfl

/-- The Variant sources of the StraddleLoad and StraddleStore record counts
(`public/routes/source_list.rs::VARIANT_COUNT_SOURCES`). -/
def countSources : List Nat := [64 * 13, 64 * 14]

/-- The low Pos digits at which an access of `width` bytes crosses a word boundary
(`crates/binary-jolt-arith/src/straddle.rs::crossing_digits`). Cost: eight `straddles` tests. -/
def crossingDigits (width : Nat) : List Nat := (List.range 8).filter (straddles width)

/-- The toggles of control bit 3 for variant `v` at selector `h` under `zicclsm`
(`public/routes/builder.rs::Builder::collect`,
`crates/binary-jolt-arith/src/decode.rs::CrossingControl`): both record counts, and on an access
line of at least two bytes the stored indicators of the low Pos digits at which the access crosses a
word. The width is that of the decoded line `v.line`, as in `decode.rs::line`. Cost: one line lookup
and at most nine entries. -/
def crossingToggles (cfg : Configuration) (v : Variant) (h : Nat) : List Entry :=
  if cfg.zicclsm then
    let column := Lane.controlResidualColumn + 3
    countSources.map (fun s => (⟨column, s, h⟩ : Entry)) ++
      match v.line.access with
      | some a =>
          if 2 ≤ a.width then
            (crossingDigits a.width).map fun d =>
              (⟨column, committedSource (Layout.posChunkStart 0 + d - 1), h⟩ : Entry)
          else []
      | none => []
  else []

theorem crossingToggles_rv64i (v : Variant) (h : Nat) : crossingToggles .rv64i v h = [] := rfl

/-- The sources that one wire toggles in router `r` under configuration `cfg`
(`crates/binary-jolt-verifier/src/public/routes/builder.rs::Builder::wire`). Cost: for the Variant
router one `variantSources`. A `Pos` bit, or a `RamAddress` bit below 3, reads one of the two fixed
position chunks; a `RamAddress` bit from 3 up walks the layout's RAM chunks (`ramAddressDigit`).
Either then filters the at most $2^k - 1$ indicator columns of one chunk of $k$ bits
(`indicatorSources`). For the other routers, one `routerWord` and a constant number of
comparisons. -/
def sources (cfg : Configuration) (ctx : Context) (r : LaneRouter) (v : Variant) (src : Source)
    (bit : Nat) : List Nat :=
  match r with
  | .variant => variantSources ctx v src bit
  | r => match routerWord cfg r src with
    | some n => if src = .One ∧ bit ≠ 0 then [] else [64 * n + bit]
    | none => []

/-- The toggles of one wire under configuration `cfg`. Cost: one `sources` and one `map` over its
result. -/
def wire (cfg : Configuration) (ctx : Context) (r : LaneRouter) (column h : Nat) (v : Variant)
    (w : Wire) : List Entry :=
  (sources cfg ctx r v w.source w.bit).map fun s => ⟨column, s, h⟩

/-- The toggles of a form placed from column `base` under configuration `cfg`
(`public/routes/builder.rs::Builder::form`). Cost: one `formWires`, which walks the form's terms,
and one `wire` per wire of the form; the fixed form tables bound the wires. -/
def form (cfg : Configuration) (ctx : Context) (r : LaneRouter) (base h : Nat) (v : Variant)
    (f : Form) : List Entry :=
  (formWires f).flatMap fun w => wire cfg ctx r (base + w.out) h v w

/-- The Variant router's toggles for variant `v` at selector index `h`, with the line of `v` in
`cfg` (the loop body of `public/routes/builder.rs::Builder::collect`). Cost: one line lookup, the
rails, three forms, 64 `bindsStoreValue` tests, up to $3\cdot 64$ wires and one
`crossingToggles`. -/
def variantToggles (cfg : Configuration) (ctx : Context) (v : Variant) (h : Nat) : List Entry :=
  let line := v.lineFor cfg
  ⟨Lane.controlResidualColumn, variantOne, h⟩ :: laneRails ctx h v line.rails ++
    form cfg ctx .variant Lane.controlResidualColumn h v line.control ++
    (List.range 64).flatMap (fun bit =>
      wire cfg ctx .variant (rdResidual + bit) h v ⟨0, .RdWriteValue, bit⟩ ++
      wire cfg ctx .variant (nextPCResidual + bit) h v ⟨0, .NextPC, bit⟩ ++
      if bindsStoreValue v then wire cfg ctx .variant (ramResidual + bit) h v ⟨0, .Inc, bit⟩
      else []) ++
    form cfg ctx .variant rdResidual h v line.rdExpected ++
    form cfg ctx .variant nextPCResidual h v line.nextPcExpected ++
    crossingToggles cfg v h

/-- The shift kinds of the variants of `cfg`, each once, in catalogue order (the set that
`public/routes/builder.rs::Builder::shift` collects). Cost: for each kind of the shift-kind
catalogue, one lookup of `cfg.variants` in its 64-entry mask list and one scan of the at most 46
variants, each a line lookup and one comparison. -/
def shiftKinds (cfg : Configuration) : List ShiftKind :=
  ShiftKind.all.filter fun k => cfg.variants.any fun v => v.line.shift.map (·.kind) == some k

/-- The comparison-key kinds of the variants of `cfg`, each once, in catalogue order (the set that
`public/routes/builder.rs::Builder::compare_keys` collects from
`crates/binary-jolt-arith/src/variant.rs::Variant::key_kind`). Cost: for each kind of the key-kind
catalogue, one lookup of `cfg.variants` in its 64-entry mask list and one scan of the at most 46
variants, each a line lookup and one comparison. -/
def keyKinds (cfg : Configuration) : List KeyKind :=
  KeyKind.all.filter fun k => cfg.variants.any fun v =>
    match v.line.rails with
    | .compare keys _ => keys == k
    | _ => false

/-- Every configuration has the shift kinds of RV64I: `ADVICE`, the one variant outside RV64I, does
not shift. -/
theorem shiftKinds_eq (cfg : Configuration) : shiftKinds cfg = Routes.shiftKinds := by
  unfold shiftKinds Routes.shiftKinds
  rw [Configuration.variants_eq, Configuration.variants_eq Configuration.rv64i]
  cases cfg.adv <;> decide

/-- Every configuration has the comparison-key kinds of RV64I: `ADVICE` compares no keys. -/
theorem keyKinds_eq (cfg : Configuration) : keyKinds cfg = Routes.keyKinds := by
  unfold keyKinds Routes.keyKinds
  rw [Configuration.variants_eq, Configuration.variants_eq Configuration.rv64i]
  cases cfg.adv <;> decide

/-- The Shift router's toggles for the shift kinds of `cfg`
(`public/routes/builder.rs::Builder::shift`). Cost: one `shiftKinds`, and per kind 64 positions,
each a scan of the shift-kind catalogue (`idxOf`), one `shiftFormTable` lookup, a `getD` that
walks at most 64 cells, and one `form`. -/
def shiftToggles (cfg : Configuration) (ctx : Context) : List Entry :=
  (shiftKinds cfg).flatMap fun k => (List.range 64).flatMap fun pos =>
    form cfg ctx .shift rdResidual (pos + 64 * ShiftKind.all.idxOf k) .NOOP
      ((shiftFormTable k).getD pos [])

/-- The Memory router's toggles: for each access kind of `cfg` and byte position, the configured
load form into RdRes and the configured store form into RamRes under the selector `pos + 8 · index`
(`public/routes/builder.rs::Builder::memory`), except at the positions that `skipsLoad` omits. Cost:
one lookup of `cfg.accessKinds` in its 64-entry mask list; then per access kind (at most 14) and
position (8), one `skipsLoad`, another such lookup, one scan of the at most 14 access kinds
(`idxOf`), two form-table lookups (each a flag test and a `getD` that walks at most 8 cells) and two
`form`s. -/
def memoryToggles (cfg : Configuration) (ctx : Context) : List Entry :=
  cfg.accessKinds.flatMap fun k => (List.range 8).flatMap fun pos =>
    if skipsLoad cfg k pos then [] else
    let h := pos + 8 * cfg.accessKinds.idxOf k
    form cfg ctx .memory rdResidual h .NOOP ((loadFormForTable cfg k).getD pos []) ++
      form cfg ctx .memory ramResidual h .NOOP ((storeFormForTable cfg k).getD pos [])

/-- The Compare router's toggles for the key kinds of `cfg`
(`public/routes/lane.rs::Builder::lane_compare`). Cost: one `keyKinds`, and per kind 64
`compareBlock`s. Each walks the wires of the kind's key forms twice (two `filter`s), scans the
key-kind catalogue (`idxOf`) twice plus once per wire it keeps, builds one `wire` (a `sources`
lookup and one entry per source) per wire it keeps, and appends the constant entry at LaneB row
`pos`. -/
def compareToggles (cfg : Configuration) (ctx : Context) : List Entry :=
  (keyKinds cfg).flatMap fun k => (List.range 64).flatMap fun pos => compareBlock ctx k pos

/-- The toggles of router `r` under configuration `cfg`
(`public/routes/builder.rs::Builder::collect` with `RouteDomain::Lane`). Cost: one of the builders
above; for Variant, one lookup of `cfg.variants`, one `zipIdx` and one `variantToggles` per variant
of `cfg` (at most 46). -/
def laneToggles (cfg : Configuration) (ctx : Context) : LaneRouter → List Entry
  | .variant => cfg.variants.zipIdx.flatMap fun (v, h) => variantToggles cfg ctx v h
  | .shift => shiftToggles cfg ctx
  | .memory => memoryToggles cfg ctx
  | .compare => compareToggles cfg ctx
  | .branch => form cfg ctx .branch nextPCResidual 0 .NOOP branchForm

/-- The entries of router `r` under configuration `cfg` that its toggles set an odd number of times,
sorted by code (`crates/binary-jolt-verifier/src/public/routes.rs::cancel_even_runs`). Cost: one
`laneToggles` of $N$ toggles, a merge sort in $O(N\log N)$ comparisons, and one linear
`cancelPairs`. -/
def canonical (cfg : Configuration) (ctx : Context) (r : LaneRouter) : List Entry :=
  cancelPairs ((laneToggles cfg ctx r).mergeSort fun a b => a.code ≤ b.code)

/-! ## The RV64I builder -/

theorem sources_rv64i : sources .rv64i = Routes.sources := by
  funext ctx r v src bit
  unfold sources Routes.sources
  rw [routerWord_rv64i]
  cases r <;> rfl

theorem wire_rv64i : wire .rv64i = Routes.wire := by
  funext ctx r column h v w
  unfold wire Routes.wire
  rw [sources_rv64i]

theorem form_rv64i : form .rv64i = Routes.form := by
  funext ctx r base h v f
  unfold form Routes.form
  rw [wire_rv64i]

theorem variantToggles_rv64i : variantToggles .rv64i = Routes.variantToggles := by
  funext ctx v h
  unfold variantToggles Routes.variantToggles
  rw [form_rv64i, wire_rv64i, crossingToggles_rv64i, List.append_nil]

theorem shiftKinds_rv64i : shiftKinds .rv64i = Routes.shiftKinds := rfl

theorem keyKinds_rv64i : keyKinds .rv64i = Routes.keyKinds := rfl

theorem memoryToggles_rv64i : memoryToggles .rv64i = Routes.memoryToggles := by
  funext ctx
  unfold memoryToggles Routes.memoryToggles
  rw [form_rv64i, storeFormForTable_of_zicclsm rfl]
  simp only [skipsLoad_rv64i, Bool.false_eq_true, ite_false]

theorem laneToggles_rv64i : laneToggles .rv64i = Routes.laneToggles := by
  funext ctx r
  cases r
  · simp only [laneToggles, Routes.laneToggles, variantToggles_rv64i]
  · simp only [laneToggles, Routes.laneToggles, shiftToggles, Routes.shiftToggles, form_rv64i,
      shiftKinds_rv64i]
  · simp only [laneToggles, Routes.laneToggles, memoryToggles_rv64i]
  · rfl
  · simp only [laneToggles, Routes.laneToggles, form_rv64i]

/-- At `Configuration.rv64i` the configured route entries are `Routes.canonical`. -/
theorem canonical_rv64i : canonical .rv64i = Routes.canonical := by
  funext ctx r
  unfold canonical Routes.canonical
  rw [laneToggles_rv64i]

end Configured

end BinaryJoltQed.Protocol.Routes
