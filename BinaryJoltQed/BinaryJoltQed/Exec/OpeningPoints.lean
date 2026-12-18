import BinaryJoltQed.Protocol.Catalogue.Semantics
import BinaryJoltQed.Protocol.Catalogue.RegisteredOpenings

/-!
# Opening points

The point at which the verifier reads each opening of the base path. The spec names the
openings (`OpeningId`, a polynomial and the relation whose point it is read at) and gives each
polynomial a table (`PolynomialId.table`), but it has no function from an opening to its point:
the points appear only in the docstrings of `Protocol/Catalogue/Semantics.lean`. This module
adds that lookup without changing the spec. `pointOf ctx o` builds the point of opening `o`, low
variable first, from the batch points of `ctx` the way each Rust member's
`derive_opening_points` builds it (under `crates/binary-jolt-verifier/src/stages/`, cited per
relation below). `baseOpenings logT widths` lists every opening of the base-path members: their
registered wire outputs, the openings of their expressions and both sides of their aliases. `openingPoint
ctx o` is `pointOf ctx o` for an opening of `baseOpenings` and `none` for any other
(`openingPoint_of_not_mem`). `openingPoint_arity` says that every opening of `baseOpenings` has
a table and a point, and that the point has the table's arity. `mirrorPoints` is the list of
chunk points of `ChunkMirror`, the list that `mirrorInput` reads (`mirrorInput_eq`).

The lookup reads Lean's tables, not Rust's polynomials. For `mirrorFlip c` Rust opens the
original chunk at $(1+m_c,r_6)$ (`reduce/cycles/chunk_mirror.rs::derive_opening_points`), while
Lean's `mirrorFlip` table already complements its digit (`Protocol/Tables/Committed.lean`), so the
lookup gives $(m_c,r_6)$.

At nine sample layouts, `Tests/Verifier/OpeningCoordinates.lean` compares each coordinate of
`pointOf` with the tagged output of the Rust point derivation. `Tests/Verifier/Openings.lean`
compares the inventory of opening IDs at the same layouts.
-/

namespace BinaryJoltQed.Exec

open Protocol EvalContext

variable {F : Type} [Field F] [CharP F 2] (ctx : EvalContext F)

/-! ## The lookup -/

/-- The point of two parts, `x` then `y`. -/
def twoPart {m n : Nat} (x : Fin m → F) (y : Fin n → F) : Array F := Array.ofFn x ++ Array.ofFn y

/-- Chunk `i` of a list of chunk points, followed by the cycle point $r_6$; `none` past the
last chunk. -/
def chunkAt (points : List (List F)) (i : Nat) : Option (Array F) :=
  points[i]?.map fun u => u.toArray ++ Array.ofFn ctx.r₆

/-- The chunk points of `ChunkMirror`, in `Layout.constraintChunks` order: the bytecode chunks
at consecutive slices of $a_{\rm bc}$, the RAM chunks at consecutive slices of $a_{\rm ram}$,
then $p_0$ and $p_1$ (`reduce/cycles/chunk_mirror.rs::new_shared`). -/
def mirrorPoints : List (List F) :=
  chunkPoints ctx.aBc ctx.widths.bytecode 0 ++ chunkPoints ctx.aRam ctx.widths.ram 0 ++
    [List.ofFn (ctx.posPoint 0), List.ofFn (ctx.posPoint 1)]

/-- `mirrorInput` reads the chunks at `mirrorPoints`. -/
theorem mirrorInput_eq :
    ctx.mirrorInput =
      ((certifiedPoints (Layout.constraintChunks ctx.widths) (mirrorPoints ctx)).zipIdx.map fun (u, c) =>
        ctx.μ c * (u.map fun a => a * (1 + a)).prod).sum :=
  rfl

/-- The points of the router cycle members, all with cycle point $r_3$ (the slot range
followed by the cycle point, `opening_point` and `factor_point` at
`crates/binary-jolt-verifier/src/stages/router/cycles/router_cycle.rs::opening_point`,
`crates/binary-jolt-verifier/src/stages/router/cycles/router_cycle.rs::factor_point`; each router's
selection in its `derive_opening_points`,
`router_cycle.rs::RouterCycleVariant::derive_opening_points`,
`router_cycle.rs::RouterCycleShift::derive_opening_points`,
`router_cycle.rs::RouterCycleMemory::derive_opening_points`,
`router_cycle.rs::RouterCycleCompare::derive_opening_points`,
`router_cycle.rs::RouterCycleBranch::derive_opening_points`): the words at $(p,r_3)$; the kind
selectors at their factor points (`factorPoint`); `variantBits` at $(x_{0:10},r_3)$; the position
chunks at $(p_d,r_3)$; `branch` and `shouldBranch`, which have no slot bits, at $r_3$. The ten slots
of `variantBits` are the variant router's source slots: the six bit slots (`LOW`,
`crates/binary-jolt-verifier/src/public/routes.rs::LOW`) and then its four word slots
(`VARIANT_WORD_BITS`, `public/routes.rs::VARIANT_WORD_BITS`, `public/routes.rs::word_bits`), placed
by `public/routes.rs::word_start`, `public/routes.rs::RouterSlots::new`. `Branch` has one kind and
so no digit bits (`KindSelector::bits`, `crates/binary-jolt-arith/src/variant.rs::bits`), and
`ShouldBranch` has width 0
(`crates/binary-jolt-verifier/src/public/routes/source_list.rs::factor_bits`). The five members
share this map, so it also gives points for pairs that no member opens, such as `pc` of
`routerCycleShift`; `openingPoint` returns `none` for those. -/
def routerCyclePoint : PolynomialId → Option (Array F)
  | .virtual .rs1Value | .virtual .rs2Value | .virtual .rdPreValue | .virtual .ramReadValue
  | .virtual .nextPC | .virtual .pc | .virtual .imm | .virtual .fallThroughPC
  | .virtual .pcPlusImm => some (twoPart ctx.p ctx.r₃)
  | .virtual .variant => some (twoPart (ctx.factorPoint .variant) ctx.r₃)
  | .virtual .shiftKind => some (twoPart (ctx.factorPoint .shiftKind) ctx.r₃)
  | .virtual .accessKind => some (twoPart (ctx.factorPoint .accessKind) ctx.r₃)
  | .virtual .keyKind => some (twoPart (ctx.factorPoint .keyKind) ctx.r₃)
  | .virtual .branch | .committed .shouldBranch => some (Array.ofFn ctx.r₃)
  | .committed .variantBits => some (twoPart (slice ctx.x 0 10) ctx.r₃)
  | .committed .posRa0 => some (twoPart (ctx.posPoint 0) ctx.r₃)
  | .committed .posRa1 => some (twoPart (ctx.posPoint 1) ctx.r₃)
  | _ => none

/-- Does one of the five router cycle members output this opening or alias it?
The scan visits a fixed number of expression factors and aliases for every trace length. -/
def isRouterCycleOpening (logT : Nat) (o : OpeningId) : Bool :=
  (Batches.routerCycles logT).members.any fun m =>
    (m.output.openings ++ m.aliases.map Prod.fst).contains o

/-- The point formula of opening `o`, low variable first, per relation, or `none` for an unsupported point.
The two column bounds take constant time. Constructing the point takes time linear in the
number of coordinates and chunks traversed. The router helper shares formulas across relations.
The point formulas follow the verifier members:
- `spartanOuter`: `az`, `bz`, `cz` at $(\rho_1,r_1)$
  (`spartan/lane/spartan_outer.rs::derive_opening_points`);
- `routerShort`: `routerFold r` at the source then selector slots of `r`
  (`router/slots/lane.rs::derive_opening_points`);
- the router cycle members: `routerCyclePoint`;
- `registersReadChecking`: the register addresses at $(a_{\rm reg},r_4)$ and `registersVal` at
  $(a_{\rm reg},p,r_4)$ (`memory/read/registers_read_checking.rs::derive_opening_points`);
- `ramReadChecking`: `ramRa` at $(a_{\rm ram},r_4)$ and `ramVal` at $(a_{\rm ram},p,r_4)$
  (`memory/read/ram_read_checking.rs::derive_opening_points`);
- `ramOutputCheck`: `ramFinal` at $(a_{\rm ram},p)$
  (`memory/read/ram_output_check.rs::derive_opening_points`);
- `registersValEvaluation` and `ramValEvaluation`: `rdWa` at $(a_{\rm reg},r_5)$, `ramRa` at
  $(a_{\rm ram},r_5)$, `store` at $r_5$ and `inc` at $(p,r_5)$
  (`memory/value/val_evaluation.rs::RegistersValEvaluation::derive_opening_points`,
  `memory/value/val_evaluation.rs::RamValEvaluation::derive_opening_points`);
- `imageInitEval`: `ramInitialImage` at $(a_{\rm ram},p)$
  (`memory/value/val_evaluation.rs::RamValEvaluation::input_points`);
- `bytecodeReadAddress`: `bytecodeAddressClaim` and every `bytecodeColumn` at $a_{\rm bc}$
  (`memory/bytecode/bytecode_read.rs::derive_opening_points`);
- `bytecodeReadCycle` and `ramRaProduct`: chunk `i` at the `i`-th consecutive slice of
  $a_{\rm bc}$ or $a_{\rm ram}$, low first, then $r_6$
  (`reduce/cycles/bytecode_read_cycle.rs::new_shared`,
  `reduce/cycles/bytecode_read_cycle.rs::derive_opening_points`,
  `reduce/cycles/ram_ra_product.rs::new_shared`,
  `reduce/cycles/ram_ra_product.rs::derive_opening_points`);
- `bitsReduction`: every column at $r_6$ (`reduce/cycles/bits_reduction.rs::derive_opening_points`);
- `chunkMirror`: `mirrorChunk c` and `mirrorFlip c` at chunk `c` of `mirrorPoints`, then $r_6$. -/
def pointOf (o : OpeningId) : Option (Array F) :=
  match o.relation, o.polynomial with
  | .spartanOuter, .virtual .az | .spartanOuter, .virtual .bz | .spartanOuter, .virtual .cz =>
      some (twoPart ctx.ρ₁ ctx.r₁)
  | .routerShort, .virtual (.routerFold r) =>
      some (twoPart (ctx.sourcePoint r.toLane) (ctx.selectPoint r.toLane))
  | .routerCycleVariant, q | .routerCycleShift, q | .routerCycleMemory, q
  | .routerCycleCompare, q | .routerCycleBranch, q =>
      if isRouterCycleOpening ctx.logT o then routerCyclePoint ctx q else none
  | .registersReadChecking, .virtual .rs1Ra | .registersReadChecking, .virtual .rs2Ra
  | .registersReadChecking, .virtual .rdWa => some (twoPart ctx.aReg ctx.r₄)
  | .registersReadChecking, .virtual .registersVal =>
      some (Array.ofFn ctx.aReg ++ Array.ofFn ctx.p ++ Array.ofFn ctx.r₄)
  | .ramReadChecking, .virtual .ramRa => some (twoPart ctx.aRam ctx.r₄)
  | .ramReadChecking, .virtual .ramVal =>
      some (Array.ofFn ctx.aRam ++ Array.ofFn ctx.p ++ Array.ofFn ctx.r₄)
  | .ramOutputCheck, .virtual .ramFinal => some (twoPart ctx.aRam ctx.p)
  | .registersValEvaluation, .virtual .rdWa => some (twoPart ctx.aReg ctx.r₅)
  | .ramValEvaluation, .virtual .ramRa => some (twoPart ctx.aRam ctx.r₅)
  | .registersValEvaluation, .virtual .store | .ramValEvaluation, .virtual .store =>
      some (Array.ofFn ctx.r₅)
  | .registersValEvaluation, .committed .inc | .ramValEvaluation, .committed .inc =>
      some (twoPart ctx.p ctx.r₅)
  | .imageInitEval, .virtual .ramInitialImage => some (twoPart ctx.aRam ctx.p)
  | .bytecodeReadAddress, .virtual .bytecodeAddressClaim => some (Array.ofFn ctx.aBc)
  | .bytecodeReadAddress, .static (.bytecodeColumn i) =>
      if i < 256 then some (Array.ofFn ctx.aBc) else none
  | .bytecodeReadCycle, .virtual (.bytecodeRaChunk i) =>
      chunkAt ctx (chunkPoints ctx.aBc ctx.widths.bytecode 0) i
  | .ramRaProduct, .virtual (.ramRaChunk i) => chunkAt ctx (chunkPoints ctx.aRam ctx.widths.ram 0) i
  | .bitsReduction, .committed (.column i) =>
      if i < Layout.width then some (Array.ofFn ctx.r₆) else none
  | .chunkMirror, .virtual (.mirrorChunk c) | .chunkMirror, .virtual (.mirrorFlip c) =>
      if h : c < (certifiedIndices (Layout.constraintChunks ctx.widths)).length then
        chunkAt ctx (mirrorPoints ctx) (certifiedIndices (Layout.constraintChunks ctx.widths))[c].val
      else none
  | _, _ => none

/-! ## The base-path openings -/

/-- Every opening of the base-path members, without repeats. Collect the input and output
expression openings, both sides of each alias, and the registered output IDs emitted from
`crates/jolt-verifier/src/stages/relations.rs::ConcreteSumcheck::wire_output_openings`.
For `n` factor and alias mentions and registered IDs, the deduplication takes $O(n^2)$ ID
comparisons. -/
def baseOpenings (logT : Nat) (widths : Layout.ChunkWidths) : List OpeningId :=
  let mentioned := (batches logT widths).flatMap fun b => b.members.flatMap fun m =>
    m.output.openings ++ m.input.openings ++ m.aliases.flatMap fun (a, c) => [a, c]
  let registered := Catalogue.RegisteredOpenings.wireOutputs.flatMap Prod.snd
  (mentioned ++ registered).eraseDups

/-- The point of opening `o` at `ctx`. Return `none` when its ID falls outside `baseOpenings`.
The lookup adds one linear scan of the inventory to the cost of `baseOpenings` and `pointOf`. -/
def openingPoint (o : OpeningId) : Option (Array F) :=
  if (baseOpenings ctx.logT ctx.widths).contains o then pointOf ctx o else none

/-- Every static bytecode column within the sheet opens at $a_{\mathrm{bc}}$. -/
theorem openingPoint_bytecodeColumn {i : Nat} (hi : i < Layout.width) :
    openingPoint ctx ⟨.static (.bytecodeColumn i), .bytecodeReadAddress⟩ =
      some (Array.ofFn ctx.aBc) := by
  let o : OpeningId := ⟨.static (.bytecodeColumn i), .bytecodeReadAddress⟩
  have hwire : o ∈ Catalogue.RegisteredOpenings.bytecodeAddressRegisteredOutputs := by
    unfold Catalogue.RegisteredOpenings.bytecodeAddressRegisteredOutputs
    exact List.mem_cons_of_mem _ (List.mem_map.mpr ⟨i, List.mem_range.mpr hi, rfl⟩)
  have hbase : o ∈ baseOpenings ctx.logT ctx.widths := by
    simp only [baseOpenings, List.mem_eraseDups, List.mem_append]
    right
    rw [List.mem_flatMap]
    exact ⟨(.bytecodeReadAddress, Catalogue.RegisteredOpenings.bytecodeAddressRegisteredOutputs),
      by simp [Catalogue.RegisteredOpenings.wireOutputs], hwire⟩
  change openingPoint ctx o = _
  have hcontains : (baseOpenings ctx.logT ctx.widths).contains o = true := by
    simpa using hbase
  have hsmall : i < 256 := hi
  unfold openingPoint
  rw [hcontains]
  simp [o, pointOf, hsmall]

/-! ## Arity -/

/-- Opening `o` has a table and a point at `ctx`, and the point has the table's arity. -/
def Fits (B : Fin (2 ^ ctx.logT) → Fin 256 → F) (o : OpeningId) : Prop :=
  ∃ t u, PolynomialId.table ctx B o.polynomial = some t ∧ openingPoint ctx o = some u ∧
    u.size = t.arity

/-- `Fits` for the point formula `pointOf`. -/
def PointFits (B : Fin (2 ^ ctx.logT) → Fin 256 → F) (o : OpeningId) : Prop :=
  ∃ t u, PolynomialId.table ctx B o.polynomial = some t ∧ pointOf ctx o = some u ∧
    u.size = t.arity

omit [CharP F 2] in
theorem map_length_chunkPoints {n : Nat} (u : Fin n → F) :
    ∀ (ws : List Nat) (o : Nat), (chunkPoints u ws o).map List.length = ws
  | [], _ => rfl
  | _ :: ws, o => by simp [chunkPoints, map_length_chunkPoints u ws]

omit [CharP F 2] in
theorem length_chunkPoints {n : Nat} (u : Fin n → F) (ws : List Nat) (o : Nat) :
    (chunkPoints u ws o).length = ws.length := by
  rw [← List.length_map (f := List.length), map_length_chunkPoints]

omit [CharP F 2] in
theorem getElem_chunkPoints {n : Nat} (u : Fin n → F) :
    ∀ (ws : List Nat) (o i : Nat) (h : i < (chunkPoints u ws o).length),
      ((chunkPoints u ws o)[i]).length = ws[i]'(by rwa [length_chunkPoints] at h)
  | [], _, _, h => by simp [chunkPoints] at h
  | _ :: _, _, 0, _ => by simp [chunkPoints]
  | _ :: ws, o, i + 1, h => by
    simp only [chunkPoints, List.getElem_cons_succ]
    exact getElem_chunkPoints u ws _ i _

/-- `chunkAt` of a chunk inside the list is that chunk followed by $r_6$. -/
theorem chunkAt_some {points : List (List F)} {i : Nat} (h : i < points.length) :
    chunkAt ctx points i = some (points[i].toArray ++ Array.ofFn ctx.r₆) := by
  simp [chunkAt, h]

/-- The widths of the chunk points of `ChunkMirror` are those of `Layout.constraintChunks`. -/
theorem map_length_mirrorPoints :
    (mirrorPoints ctx).map List.length = (Layout.constraintChunks ctx.widths).map Prod.snd := by
  simp [mirrorPoints, Layout.constraintChunks, Layout.bytecodeChunks, Layout.ramChunks,
    map_length_chunkPoints, Function.comp_def]

theorem chunkWidth_bytecodeChunk (w : Layout.ChunkWidths) (i : Fin w.bytecode.length) :
    Layout.chunkWidth w (Layout.bytecodeChunk w i) = w.bytecode[i] := by
  show (w.ram ++ w.bytecode)[w.ram.length + i.val]'(by simp) = w.bytecode[i.val]
  simp

theorem chunkWidth_ramChunk (w : Layout.ChunkWidths) (i : Fin w.ram.length) :
    Layout.chunkWidth w (Layout.ramChunk w i) = w.ram[i] := by
  show (w.ram ++ w.bytecode)[i.val]'(by simp; omega) = w.ram[i.val]
  simp [List.getElem_append_left i.isLt]

variable (B : Fin (2 ^ ctx.logT) → Fin 256 → F)

theorem fits_bytecodeRaChunk {c : Nat} (h : c < ctx.widths.bytecode.length) :
    PointFits ctx B ⟨.virtual (.bytecodeRaChunk c), .bytecodeReadCycle⟩ := by
  have hl : c < (chunkPoints ctx.aBc ctx.widths.bytecode 0).length := by
    rwa [length_chunkPoints]
  refine ⟨_, _, by simp only [PolynomialId.table, VirtualPolynomial.table, h, ↓reduceDIte]; rfl,
    chunkAt_some ctx hl, ?_⟩
  simp [BooleanTable.ofTwo, getElem_chunkPoints, chunkWidth_bytecodeChunk]

theorem fits_ramRaChunk {c : Nat} (h : c < ctx.widths.ram.length) :
    PointFits ctx B ⟨.virtual (.ramRaChunk c), .ramRaProduct⟩ := by
  have hl : c < (chunkPoints ctx.aRam ctx.widths.ram 0).length := by
    rwa [length_chunkPoints]
  refine ⟨_, _, by simp only [PolynomialId.table, VirtualPolynomial.table, h, ↓reduceDIte]; rfl,
    chunkAt_some ctx hl, ?_⟩
  simp [BooleanTable.ofTwo, getElem_chunkPoints, chunkWidth_ramChunk]

/-- The size of chunk `c` of `mirrorPoints` plus $t$ is the arity of the mirror tables. -/
theorem mirror_size {c : Nat} (h : c < (Layout.constraintChunks ctx.widths).length) :
    ∃ u, chunkAt ctx (mirrorPoints ctx) c = some u ∧
      u.size = ((Layout.constraintChunks ctx.widths)[c]).2 + ctx.logT := by
  have hm := map_length_mirrorPoints ctx
  have hl : c < (mirrorPoints ctx).length := by
    rw [← List.length_map (f := List.length), hm, List.length_map]; exact h
  refine ⟨_, chunkAt_some ctx hl, ?_⟩
  have h2 : ((mirrorPoints ctx).map List.length)[c]? =
      ((Layout.constraintChunks ctx.widths).map Prod.snd)[c]? := by rw [hm]
  simp only [List.getElem?_map, List.getElem?_eq_getElem hl, List.getElem?_eq_getElem h,
    Option.map_some, Option.some.injEq] at h2
  simp [h2]

theorem fits_mirrorChunk {c : Nat} (h : c < (certifiedIndices (Layout.constraintChunks ctx.widths)).length) :
    PointFits ctx B ⟨.virtual (.mirrorChunk c), .chunkMirror⟩ := by
  obtain ⟨u, hu, hs⟩ := mirror_size ctx (certifiedIndices (Layout.constraintChunks ctx.widths))[c].isLt
  exact ⟨_, u, by simp only [PolynomialId.table, VirtualPolynomial.table, h, ↓reduceDIte]; rfl,
    by simpa only [pointOf, h, ↓reduceDIte] using hu,
    by simp [hs, BooleanTable.ofTwo]⟩

theorem fits_mirrorFlip {c : Nat} (h : c < (certifiedIndices (Layout.constraintChunks ctx.widths)).length) :
    PointFits ctx B ⟨.virtual (.mirrorFlip c), .chunkMirror⟩ := by
  obtain ⟨u, hu, hs⟩ := mirror_size ctx (certifiedIndices (Layout.constraintChunks ctx.widths))[c].isLt
  exact ⟨_, u, by simp only [PolynomialId.table, VirtualPolynomial.table, h, ↓reduceDIte]; rfl,
    by simpa only [pointOf, h, ↓reduceDIte] using hu,
    by simp [hs, BooleanTable.ofTwo]⟩

theorem fits_bytecodeColumn {i : Nat} (h : i < 256) :
    PointFits ctx B ⟨.static (.bytecodeColumn i), .bytecodeReadAddress⟩ :=
  ⟨_, Array.ofFn ctx.aBc, by simp only [PolynomialId.table, StaticPolynomial.table, h, ↓reduceDIte]; rfl,
    by simp [pointOf, h],
    by simp [BooleanTable.ofOne]⟩

theorem fits_column {i : Nat} (h : i < Layout.width) :
    PointFits ctx B ⟨.committed (.column i), .bitsReduction⟩ :=
  ⟨_, Array.ofFn ctx.r₆, by simp only [PolynomialId.table, CommittedPolynomial.table, h, ↓reduceIte]; rfl,
    by simp [pointOf, h],
    by simp [BooleanTable.ofOne]⟩

open Batches in
theorem pointOf_arity : ∀ o ∈ baseOpenings ctx.logT ctx.widths, PointFits ctx B o := by
  simp only [baseOpenings, Catalogue.RegisteredOpenings.wireOutputs,
    Catalogue.RegisteredOpenings.bytecodeAddressRegisteredOutputs,
    Catalogue.RegisteredOpenings.bitsReductionRegisteredOutputs,
    List.mem_eraseDups, batches, spartanOuter, routerSlots, routerCycles,
    memoryRead, memoryValue, memoryBytecode, reduceCycles, place, List.map_cons, List.map_nil,
    List.flatMap_cons, List.flatMap_nil, List.append_nil, MemberSpec.place,
    spartanOuterMember, routerShortMember, routerCycleVariantMember, routerCycleShiftMember,
    routerCycleMemoryMember, routerCycleCompareMember, routerCycleBranchMember,
    registersReadCheckingMember, ramReadCheckingMember, ramOutputCheckMember,
    registersValEvaluationMember, ramValEvaluationMember, bytecodeReadAddressMember,
    bytecodeReadCycleMember, ramRaProductMember, bitsReductionMember, chunkMirrorMember,
    Expr.openings, expr, routerFoldInput, aliasOf, Batches.virt, Batches.comm, Batches.stat,
    List.forall_mem_append, List.forall_mem_flatMap, List.forall_mem_filterMap,
    List.forall_mem_map, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true,
    Source.opening?, Option.some.injEq, reduceCtorEq, forall_eq', and_true, true_and,
    List.zipIdx_cons, List.zipIdx_nil, List.mem_range, List.cons_append, List.nil_append,
    chunkCount]
  have traceColumn {i : Nat} (hi : i < 256) :
      PointFits ctx B ⟨.committed (.column i), .bitsReduction⟩ :=
    fits_column ctx B hi
  have variantColumn {i : Nat} (hi : i < variantLanes) :
      PointFits ctx B ⟨.static (.bytecodeColumn i), .bytecodeReadAddress⟩ :=
    fits_bytecodeColumn ctx B (Nat.lt_trans hi (by decide))
  repeat' apply And.intro
  all_goals
    first
    | intro i hi
      simp only [fits_bytecodeRaChunk ctx B, fits_ramRaChunk ctx B, fits_column ctx B, traceColumn,
        fits_bytecodeColumn ctx B, variantColumn, fits_mirrorChunk ctx B, fits_mirrorFlip ctx B,
        hi, and_self]
    | refine ⟨_, _, rfl, rfl, ?_⟩
      simp only [twoPart, Array.size_append, Array.size_ofFn, KindFactor.bits]
      rfl

/-- **Arity.** Every opening of the base-path members has a table and a point at every context,
and the point has the table's arity. -/
theorem openingPoint_arity : ∀ o ∈ baseOpenings ctx.logT ctx.widths, Fits ctx B o := by
  intro o ho
  obtain ⟨t, u, ht, hu, hs⟩ := pointOf_arity ctx B o ho
  exact ⟨t, u, ht, by simp [openingPoint, ho, hu], hs⟩

/-- Outside `baseOpenings` there is no point. -/
theorem openingPoint_of_not_mem {o : OpeningId} (h : o ∉ baseOpenings ctx.logT ctx.widths) :
    openingPoint ctx o = none := by
  simp [openingPoint, h]

end BinaryJoltQed.Exec
