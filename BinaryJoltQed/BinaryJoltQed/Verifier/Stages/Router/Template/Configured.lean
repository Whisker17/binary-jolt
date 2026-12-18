import BinaryJoltQed.Verifier.Stages.Router.Template
import BinaryJoltQed.Protocol.Routes.Configured

/-!
# Router route template of every configuration

`Router/Template.lean` builds the layout-independent route template of `Configuration.rv64i`.
`scripts/RouterTemplateGen.lean` computes the literals of `Router/Data/` with this module's `part`
and `buildPatterns` at `Configuration.rv64i`, and the checks it emits prove them equal to the
results of the RV64I `Template.part` and `Template.buildPatterns`, which `part_rv64i` and
`buildPatterns_rv64i` link to this module's. `Configured` builds the template of any configuration
the same way, from the configured builder of `Protocol/Routes/Configured.lean`: the Variant toggles
take the variants and lines of `cfg`, and the Memory toggles its access kinds, its load and store
forms and its Memory source list. The Shift and Compare toggles are those of RV64I in every
configuration (`Routes.Configured.shiftKinds_eq`, `Routes.Configured.keyKinds_eq`), and so are the
Branch toggles. At `Configuration.rv64i` the configured template is the RV64I one (`toggles_rv64i`,
`part_rv64i`).

`Router/Data/` holds the generated data of RV64I only. For another configuration, the generator's
`cfg` would be set to it, and the emitted checks would have to compare with the configured builder,
since `Template.part` and `Template.buildPatterns` are those of RV64I.

Cost. A builder's work is not linear in the toggles it returns. Each `form` walks the wires of its
form (`formWires`), and each wire makes one `sources` call, which can return no source, so a builder
costs one `sources` per wire it walks, plus the catalogue scans its docstring names. For one router
the wires walked are bounded by the configuration's catalogues (at most 46 variants and 14 access
kinds) and the fixed line and form tables, not by the trace, the RAM or the bytecode. `part` adds
one `zipIdx` of the at most 46 variants and one `slice`. `buildPatterns` adds, per Variant part of
$n$ toggles, one `patternsOf`, which sorts the part's `Ref` toggles in $O(n \log n)$ key
comparisons (`sortFuel`) and adds each selector with one `addSelector`; the merge then makes one
`addSelector` per selector of the parts' patterns. Each `addSelector` compares the selector's group
list with the group list of each pattern before the match and appends to the matching pattern's
selector list, so with at most 46 selectors and 46 patterns the pattern work is $O(46^2 \cdot G)$
for group lists of length at most $G$.
-/

namespace BinaryJoltQed.Verifier.Stages.Router.Template

open BinaryJoltQed.Bytecode BinaryJoltQed.Protocol BinaryJoltQed.Protocol.Routes
open Tables (LaneRouter)

namespace Configured

/-- `Routes.Configured.sources` with the layout-dependent Variant arms left as references. Cost: one
`variantSources` or one `Routes.Configured.sources`, and one `map` over its result. -/
def sources (cfg : Configuration) (r : LaneRouter) (v : Variant) (src : Source) (bit : Nat) :
    List Src :=
  match r with
  | .variant => variantSources v src bit
  | r => (Routes.Configured.sources cfg blankContext r v src bit).map .fixed

/-- `Routes.Configured.wire` with symbolic sources. Cost: one `sources` and one `map`. -/
def wire (cfg : Configuration) (r : LaneRouter) (column h : Nat) (v : Variant) (w : Wire) :
    List Toggle :=
  (sources cfg r v w.source w.bit).map fun s => ⟨column, s, h⟩

/-- `Routes.Configured.form` with symbolic sources. Cost: one `formWires`, which walks the form's
terms, and one `wire` per wire of the form. -/
def form (cfg : Configuration) (r : LaneRouter) (base h : Nat) (v : Variant) (f : Form) :
    List Toggle :=
  (formWires f).flatMap fun w => wire cfg r (base + w.out) h v w

/-- `Routes.Configured.variantToggles` with symbolic sources; the control-bit toggles read no
layout-dependent source. Cost: one line lookup, the rails, three forms, 64 `bindsStoreValue` tests,
up to $3\cdot 64$ wires and one `crossingToggles`. -/
def variantToggles (cfg : Configuration) (v : Variant) (h : Nat) : List Toggle :=
  let line := v.lineFor cfg
  ⟨Lane.controlResidualColumn, .fixed variantOne, h⟩ :: laneRails h v line.rails ++
    form cfg .variant Lane.controlResidualColumn h v line.control ++
    (List.range 64).flatMap (fun bit =>
      wire cfg .variant (rdResidual + bit) h v ⟨0, .RdWriteValue, bit⟩ ++
      wire cfg .variant (nextPCResidual + bit) h v ⟨0, .NextPC, bit⟩ ++
      if bindsStoreValue v then wire cfg .variant (ramResidual + bit) h v ⟨0, .Inc, bit⟩
      else []) ++
    form cfg .variant rdResidual h v line.rdExpected ++
    form cfg .variant nextPCResidual h v line.nextPcExpected ++
    (Routes.Configured.crossingToggles cfg v h).map fun e =>
      (⟨e.column, .fixed e.source, e.selector⟩ : Toggle)

/-- `Routes.Configured.memoryToggles` with symbolic sources. Cost: one lookup of `cfg.accessKinds`
in its 64-entry mask list; then per access kind (at most 14) and position (8), one `skipsLoad`,
another such lookup, one scan of the at most 14 access kinds (`idxOf`), two form-table lookups
(each a flag test and a `getD` that walks at most 8 cells) and two `form`s. -/
def memoryToggles (cfg : Configuration) : List Toggle :=
  cfg.accessKinds.flatMap fun k => (List.range 8).flatMap fun pos =>
    if Routes.Configured.skipsLoad cfg k pos then [] else
    let h := pos + 8 * cfg.accessKinds.idxOf k
    form cfg .memory rdResidual h .NOOP ((loadFormForTable cfg k).getD pos []) ++
      form cfg .memory ramResidual h .NOOP ((storeFormForTable cfg k).getD pos [])

/-- `Routes.Configured.laneToggles` with symbolic sources. Cost: one of the builders above; for
Variant, one lookup of `cfg.variants`, one `zipIdx` and one `variantToggles` per variant of `cfg`
(at most 46). -/
def toggles (cfg : Configuration) : LaneRouter → List Toggle
  | .variant => cfg.variants.zipIdx.flatMap fun (v, h) => variantToggles cfg v h
  | .shift => shiftToggles
  | .memory => memoryToggles cfg
  | .compare => compareToggles
  | .branch => form cfg .branch nextPCResidual 0 .NOOP branchForm

/-- Part `i` of router `r`'s toggles under configuration `cfg`, split as `Template.part` splits
them. Cost: for the Variant router one lookup of `cfg.variants` in its 64-entry mask list, one
`zipIdx` of the at most 46 variants and one `slice` (at most 48 list cells); for the Shift and
Compare routers one `slice` of the RV64I constant `shiftKinds` or `keyKinds`
(`Protocol/Routes.lean`), each a filter of its kind catalogue; then the builders of the part's
entries. -/
def part (cfg : Configuration) : LaneRouter → Nat → List Toggle
  | .variant, i => (slice 8 i cfg.variants.zipIdx).flatMap fun (v, h) => variantToggles cfg v h
  | .shift, i => (slice 2 i shiftKinds).flatMap shiftKindToggles
  | .compare, i => (slice 1 i keyKinds).flatMap compareKindToggles
  | .memory, i => if i = 0 then memoryToggles cfg else []
  | .branch, i => if i = 0 then toggles cfg .branch else []

/-- The parts of router `r` make up its toggles: the six Variant parts of up to eight variants each
cover the at most 46 variants of a configuration (`Configuration.variants_length_le`). Parts 0 to 4
hold eight variants and part 5 the rest: five without `adv` and six with it
(`Configuration.variants_length`). -/
theorem flatMap_part (cfg : Configuration) (r : LaneRouter) :
    (List.range (partCount r)).flatMap (part cfg r) = toggles cfg r := by
  cases r with
  | variant =>
    exact flatMap_slices 8 6 _ _ (by
      rw [List.length_zipIdx]
      exact (Configuration.variants_length_le cfg).trans (by decide))
  | shift => exact flatMap_slices 2 3 _ _ (by decide)
  | compare => exact flatMap_slices 1 5 _ _ (by decide)
  | memory => simp [partCount, part, toggles]
  | branch => simp [partCount, part]

/-! ## The RV64I template -/

theorem sources_rv64i : sources .rv64i = Template.sources := by
  funext r v src bit
  unfold sources Template.sources
  rw [Routes.Configured.sources_rv64i]
  cases r <;> rfl

theorem wire_rv64i : wire .rv64i = Template.wire := by
  funext r column h v w
  unfold wire Template.wire
  rw [sources_rv64i]

theorem form_rv64i : form .rv64i = Template.form := by
  funext r base h v f
  unfold form Template.form
  rw [wire_rv64i]

theorem variantToggles_rv64i : variantToggles .rv64i = Template.variantToggles := by
  funext v h
  unfold variantToggles Template.variantToggles
  rw [form_rv64i, wire_rv64i, Routes.Configured.crossingToggles_rv64i, List.map_nil,
    List.append_nil]

theorem memoryToggles_rv64i : memoryToggles .rv64i = Template.memoryToggles := by
  unfold memoryToggles Template.memoryToggles
  rw [form_rv64i, storeFormForTable_of_zicclsm rfl]
  simp only [Routes.Configured.skipsLoad_rv64i, Bool.false_eq_true, ite_false]

/-- At `Configuration.rv64i` the configured template toggles are `Template.toggles`. -/
theorem toggles_rv64i : toggles .rv64i = Template.toggles := by
  funext r
  cases r
  · simp only [toggles, Template.toggles, variantToggles_rv64i]
  · rfl
  · simp only [toggles, Template.toggles, memoryToggles_rv64i]
  · rfl
  · simp only [toggles, Template.toggles, form_rv64i]

/-- At `Configuration.rv64i` the configured parts are `Template.part`. The generator computes the
literals of `Router/Data/` with `part .rv64i`, and the checks it emits compare them with
`Template.part`; this equation links the two. -/
theorem part_rv64i : part .rv64i = Template.part := by
  funext r i
  cases r
  · simp only [part, Template.part, variantToggles_rv64i]
  · rfl
  · simp only [part, Template.part, memoryToggles_rv64i]
  · rfl
  · simp only [part, Template.part, toggles_rv64i]

/-- The Variant router's packed patterns under configuration `cfg`, merged from its parts as
`Template.buildPatterns` merges them: one `part cfg` and one `patternsOf` per part, and one
`addPattern` per pattern of the parts. -/
def buildPatterns (cfg : Configuration) : List PackedPattern :=
  ((List.range (partCount .variant)).flatMap fun i => patternsOf (part cfg .variant i)).foldl
    addPattern []

/-- At `Configuration.rv64i` the configured Variant patterns are `Template.buildPatterns`. -/
theorem buildPatterns_rv64i : buildPatterns .rv64i = Template.buildPatterns := by
  unfold buildPatterns Template.buildPatterns
  rw [part_rv64i]

end Configured

end BinaryJoltQed.Verifier.Stages.Router.Template
