import BinaryJoltQed.Protocol.Catalogue.Ids
import BinaryJoltQed.Protocol.Catalogue.Expr
import BinaryJoltQed.Protocol.Catalogue.Batches
import BinaryJoltQed.Protocol.Tables.Succinct
import BinaryJoltQed.Protocol.Tables.Layout
import BinaryJoltQed.Protocol.Tables
import BinaryJoltQed.Protocol.Constraints
import BinaryJoltQed.Protocol.Bytecode
import BinaryJoltQed.Protocol.Catalogue.Scope

/-! # Trusted semantics of the generated ids

The trusted, hand-written bridge from every generated id of `Protocol/Catalogue/Ids.lean` to its
Lean meaning (the meaning of each id is in its constructor docstring). The scope guards that say
which ids are modelled are in `Protocol/Catalogue/Scope.lean`.

- `BooleanTable` bundles a table with its arity, since tables have different arities.
- `CommittedPolynomial.table`, `VirtualPolynomial.table` and `StaticPolynomial.table` send each
  base-path constructor to `some` of its `Tables` definition, read as a function on
  low-first Boolean vectors, and every other constructor to `none`.
- `EvalContext` holds the points ($\tau$, $\rho_1$, $r_1,\ldots,r_6$, the slot point
  $x$, $a_{\rm bc}$, $a_{\rm ram}$), the batching challenges, the public data, the route tensor
  and three premises. Every statement that Rust admits satisfies the exponent bounds
  `ExponentRange`. The other premises are the packed-row identities `RowsEncoded` and the public
  PC range check `Tables.PublicRows.PcRangeFits` that Rust makes before it computes the final PC's
  row index. The
  packed bytecode sheet is `packedSheet` of the public rows (`Protocol/Bytecode.lean`), so the
  static openings and the bytecode folds read one representation.
- `DerivedId.value` and `ChallengeId.value` give every derived value and challenge as a total
  function; `DerivedId.modelled` and `ChallengeId.modelled` (`Protocol/Catalogue/Scope.lean`) say
  which ids are modelled (the base-path ones, at the indices Rust accepts), and an unmodelled id has
  value zero; the ungated formulas are private. The Rust verifier is the source of truth for these
  values, and each group cites the Rust file that computes it.

Every `match` is exhaustive and names every constructor, so a new generated constructor breaks
the build here until it is classified. The guards at the end check that the polynomial samples
cover every constructor. The checks of the `none` classification against `basePathTags`, and of
every id in `batches` being modelled, take a context; `Tests/Protocol/Batches.lean` runs them at
the zero context of each sample layout. The guards on the `modelled` classifications are in
`Protocol/Catalogue/Scope.lean`.

Points are low variable first, as in `Tables`. A table whose variables are an
address (or bit) part followed by a cycle part reads its Boolean vector as the low-first
integers of the two parts, in that order, which is the order of Rust's opening points
(`derive_opening_points` in each stage file).
-/

open scoped BigOperators

namespace BinaryJoltQed.Protocol

open Layout (ChunkWidths)

/-! ## Boolean tables -/

/-- A table on the Boolean cube of some arity. The tables have different arities ($t$, $6+t$, $a+t$,
$b$, ...), so the arity is part of the
record. -/
structure BooleanTable (R : Type) where
  /-- The number of Boolean variables. -/
  arity : Nat
  /-- The value at a low-first Boolean vector. -/
  eval : (Fin arity → Fin 2) → R

namespace BooleanTable

/-- The low-first integer of a Boolean vector, the integer index. -/
def index {n : ℕ} (v : Fin n → Fin 2) : Fin (2 ^ n) := finFunctionFinEquiv v

/-- The first `m` coordinates of a Boolean vector on `m + n` variables. -/
def low {m n : ℕ} (v : Fin (m + n) → Fin 2) : Fin m → Fin 2 := fun i => v (Fin.castAdd n i)

/-- The last `n` coordinates of a Boolean vector on `m + n` variables. -/
def high {m n : ℕ} (v : Fin (m + n) → Fin 2) : Fin n → Fin 2 := fun i => v (Fin.natAdd m i)

variable {R : Type}

/-- A table on one integer-indexed part of `n` variables. -/
def ofOne (n : ℕ) (f : Fin (2 ^ n) → R) : BooleanTable R := ⟨n, fun v => f (index v)⟩

/-- A table on two parts, `m` low variables then `n` high variables, such as an address or bit
part followed by a cycle part. -/
def ofTwo (m n : ℕ) (f : Fin (2 ^ m) → Fin (2 ^ n) → R) : BooleanTable R :=
  ⟨m + n, fun v => f (index (low v)) (index (high v))⟩

/-- A table on three parts of `m`, `n` and `k` variables, low part first, such as the
address, bit and cycle parts of a memory state. -/
def ofThree (m n k : ℕ) (f : Fin (2 ^ m) → Fin (2 ^ n) → Fin (2 ^ k) → R) : BooleanTable R :=
  ⟨m + n + k, fun v => f (index (low (low v))) (index (high (low v))) (index (high v))⟩

end BooleanTable

/-! ## The evaluation context -/

/-- Bounds on the trace exponent $t$, RAM exponent $a$ (`Tables.logKRam`) and bytecode exponent
$b$ (`Tables.logKBytecode`) of an admitted `Configuration::RV64I` statement. `ChunkWidths` and
the trace length accept any natural numbers, including $b=0$, so `EvalContext.dims` supplies
these bounds. Rust admits $t\le31$ and $b\le24$, both tighter than the catalogue bounds.
Lean's `TrustedProgram.ofRows` checks the same bytecode cap. Rust also checks static geometry
(`crates/binary-jolt-verifier/src/commitment.rs::StaticGeometry::configured`) and the
platform's address space (`crates/binary-jolt-arith/src/bytecode/table.rs::capacity`). -/
structure ExponentRange (logT : ℕ) (widths : ChunkWidths) : Prop where
  /-- $1\le t\le32$. The catalogue allows the wider bound 32. The proof decoder checks
  $1\le t\le31$ before computing any trace dimension.
  `crates/binary-jolt-verifier/src/proof.rs::read_trace_exponent` -/
  trace : 1 ≤ logT ∧ logT ≤ 32
  /-- $5\le a\le32$: `check_layout` rejects $a$ below `min_log_ram`
  (`RamExponentTooSmall`, `crates/binary-jolt-verifier/src/statement.rs::check_layout`), which is
  the register-address width 5 for `RV64I`
  (`crates/binary-jolt-arith/src/configuration.rs::log_register_count`,
  `crates/binary-jolt-arith/src/configuration.rs::min_log_ram`), and `Layout::check_domain` rejects
  $a>$ `MAX_LOG_K_RAM` $=32$ (`RamExponentTooLarge`,
  `crates/binary-jolt-arith/src/layout.rs::MAX_LOG_K_RAM`,
  `crates/binary-jolt-arith/src/layout.rs::check_domain`). -/
  ram : 5 ≤ Tables.logKRam widths ∧ Tables.logKRam widths ≤ 32
  /-- The catalogue allows $1\le b\le28$. Rust's layout check requires $1\le b\le24$
  (`crates/binary-jolt-arith/src/layout.rs::Layout::check_domain`,
  `crates/binary-jolt-arith/src/configuration.rs::Configuration::max_log_bytecode`). -/
  bytecode : 1 ≤ Tables.logKBytecode widths ∧ Tables.logKBytecode widths ≤ 28

instance (logT : ℕ) (widths : ChunkWidths) : Decidable (ExponentRange logT widths) :=
  decidable_of_iff ((1 ≤ logT ∧ logT ≤ 32) ∧ (5 ≤ Tables.logKRam widths ∧ Tables.logKRam widths ≤ 32) ∧
      (1 ≤ Tables.logKBytecode widths ∧ Tables.logKBytecode widths ≤ 28))
    ⟨fun ⟨h₁, h₂, h₃⟩ => ⟨h₁, h₂, h₃⟩, fun ⟨h₁, h₂, h₃⟩ => ⟨h₁, h₂, h₃⟩⟩

/-- Under the exponent range the $2^b$ PCs from base 0 end at or below $2^{64}$, the
`BaseOverflow` bound of `Tables.PublicRows.PcRangeFits` at $\mathrm{pc}_{\rm base}=0$. -/
theorem ExponentRange.fits {logT : ℕ} {widths : ChunkWidths} (h : ExponentRange logT widths) :
    4 * 2 ^ Tables.logKBytecode widths ≤ 2 ^ 64 := by
  have := Nat.pow_le_pow_right (show 0 < 2 by norm_num) h.bytecode.2
  omega

/-- The data at which derived values, challenges and the point-dependent tables are evaluated. The
points, low variable first, are
$\tau$ of batch `spartan.outer`, the outer point $(\rho_1,r_1)$, the slot point $x$ of batch
`router.slots`, $r_3$ of batch `router.cycles`, $\tau_{\rm out}$ and $(a_{\rm ram},r_4)$ of batch
`memory.read`, $r_5$ of batch `memory.value`, $a_{\rm bc}$ of batch `memory.bytecode` and $r_6$ of
batch `reduce.cycles`. The challenges are the inner batching coefficients of the members (Rust
`draw_challenges` and the `*Challenges` structs in `claims/`). -/
structure EvalContext (F : Type) [Field F] [CharP F 2] where
  /-- `logT`: log₂ of the number of cycles $T=2^t$ (Rust `log_T`); the docstrings write $t$. -/
  logT : ℕ
  /-- `widths`: the RAM and bytecode address chunk widths (`ChunkWidths`); they fix $a$
  (`Tables.logKRam`) and $b$ (`Tables.logKBytecode`). -/
  widths : ChunkWidths
  /-- The catalogue's exponent bounds (`ExponentRange`), $1\le t\le32$, $5\le a\le32$ and
  $1\le b\le28$, hold for every statement that Rust admits. Public static geometry further
  requires $b+1\le25$. -/
  dims : ExponentRange logT widths
  /-- The public tables and statement. -/
  pub : Tables.PublicRows (Tables.logKRam widths) (Tables.logKBytecode widths)
  /-- The public input words at their RAM word indices, zero elsewhere (Rust
  `CheckedInputs::input_words`). On their disjoint supports the image and the input add up to
  $M_0$, so the image part of $M_0$ is `pub.initialRam k ^^^ inputRam k`. -/
  inputRam : Fin (2 ^ Tables.logKRam widths) → BitVec 64
  /-- The protected RAM words as half-open word-index intervals $[s,e)$ with $s<e$ (Rust
  `common/src/protected_words.rs::ProtectedWords::ranges`): the code, the stack canary, the input
  and the two advice regions, clipped to the $2^a$ words, sorted and merged into disjoint
  intervals. -/
  protectedWords : List (ℕ × ℕ)
  /-- `lowestAddress`: the lowest RAM byte address (Rust `Codec::lowest_address`); it fixes the high
  immediate words of the packed sheet (`upperWord`). -/
  lowestAddress : BitVec 64
  /-- The premise that the public rows satisfy the packed-row identities (`RowsEncoded`). -/
  encoded : RowsEncoded lowestAddress pub
  /-- The premise that the public rows pass Rust's admission check of the PC range:
  $\mathrm{pc}_{\rm base}$ is 4-aligned and the $2^b$ rows end at or below $2^{64}$ (which
  `FinalRowHalts` also requires). `BytecodeReadAddress::new` calls `Bytecode::check_aperture`
  before `check_final_pc` and rejects the statement if it fails
  (`stages/memory/bytecode/bytecode_read.rs::new`), so `finalRow` and `eqFinal` correspond to
  Rust only under it (`EvalContext.pc_finalRow`). The same call also checks the bytecode
  exponent, which is the separate premise `dims`, and that the extent fits in $2^b$ rows, which
  is not stated here because `PublicRows` does not record the extent. -/
  pcRange : pub.PcRangeFits
  /-- The field element $\theta=X$. -/
  θ : F
  /-- The batch `spartan.outer` point $\tau\in\mathbb F^{6+t}$. -/
  τ : Fin (6 + logT) → F
  /-- The row coordinates $\rho_1$ of the outer point. -/
  ρ₁ : Fin 6 → F
  /-- The cycle coordinates $r_1$ of the outer point. -/
  r₁ : Fin logT → F
  /-- The 17-coordinate slot point $x$ of batch `router.slots`; $p=x_{0:6}$. -/
  x : Fin 17 → F
  /-- The batch `router.cycles` cycle point $r_3$. -/
  r₃ : Fin logT → F
  /-- The output-check address vector $\tau_{\rm out}$ of batch `memory.read`. -/
  τOut : Fin (Tables.logKRam widths) → F
  /-- The RAM address point $a_{\rm ram}$ of batch `memory.read`;
  $a_{\rm reg}=(a_{\rm ram})_{a-5:a}$. -/
  aRam : Fin (Tables.logKRam widths) → F
  /-- The batch `memory.read` cycle point $r_4$. -/
  r₄ : Fin logT → F
  /-- The batch `memory.value` cycle point $r_5$. -/
  r₅ : Fin logT → F
  /-- The bytecode address point $a_{\rm bc}$ of batch `memory.bytecode`. -/
  aBc : Fin (Tables.logKBytecode widths) → F
  /-- The batch `reduce.cycles` cycle point $r_6$. -/
  r₆ : Fin logT → F
  /-- The lane coefficient $c_A$ of batch `router.slots` (`RouterShortChallenge.laneA`). -/
  laneA : F
  /-- The lane coefficient $c_B$ of batch `router.slots` (`RouterShortChallenge.laneB`). -/
  laneB : F
  /-- The register read coefficients $\gamma_1,\gamma_2,\gamma_3$ of batch `memory.read`. -/
  γRead : RegistersReadChallenge → F
  /-- The RAM protection coefficient $\gamma$ of batch `memory.read`
  (`stages/memory/read/verify.rs::RamProtection::draw`). -/
  γProtect : F
  /-- The RAM value coefficients $\gamma_V,\gamma_F$ of batch `memory.value`. -/
  γRamVal : RamValChallenge → F
  /-- The sixteen $\gamma_u$ and $\kappa$ of batch `memory.bytecode`, by `BytecodeChallenge`. -/
  γBc : BytecodeChallenge → F
  /-- The RAM address product coefficients $\gamma_4,\gamma_5$ of batch `reduce.cycles`. -/
  γRamRa : RamRaChallenge → F
  /-- The committed-functional coefficients $\delta_u$ of `BitsReduction`. -/
  δ : BitsReductionChallenge → F
  /-- The mirror coefficients $\mu_c$ of `ChunkMirror`, by certified chunk in `Layout.constraintChunks`
  order. -/
  μ : ℕ → F

namespace EvalContext

variable {R : Type} [CommRing R]

/-- Coordinate `i` of a point, zero past its end. -/
def coord {n : ℕ} (u : Fin n → R) (i : ℕ) : R := if h : i < n then u ⟨i, h⟩ else 0

/-- The slice $u_{l:l+w}$ of a point, zero past its end. -/
def slice {n : ℕ} (u : Fin n → R) (l w : ℕ) : Fin w → R := fun i => coord u (l + i.val)

/-- $\mathrm{eq}(u,k)$ for an integer `k` standing for its low-first Boolean vector, Rust
`points::eq_index`; `k` is read modulo $2^n$. -/
def eqAt {n : ℕ} (u : Fin n → R) (k : ℕ) : R :=
  eq u (bits (⟨k % 2 ^ n, Nat.mod_lt _ (Nat.two_pow_pos n)⟩ : Fin (2 ^ n)))

/-- The multilinear extension $\widetilde f(u)=\sum_k\mathrm{eq}(u,k)f[k]$. -/
def mleAt {n : ℕ} (u : Fin n → R) (f : Fin (2 ^ n) → R) : R :=
  ∑ k, eq u (bits k) * f k

/-- The restriction points of a list of chunk widths, consecutive slices of `u` from offset
`o`, least significant chunk first (batches `router.cycles` and `memory.read`: chunks restricted at
the slices of $a_{\rm ram}$ and $a_{\rm bc}$). -/
def chunkPoints {n : ℕ} (u : Fin n → R) : List ℕ → ℕ → List (List R)
  | [], _o => []
  | w :: ws, o => ((List.range w).map fun i => coord u (o + i)) :: chunkPoints u ws (o + w)

variable {F : Type} [Field F] [CharP F 2] (ctx : EvalContext F)

/-- The bit point $p=x_{0:6}$. -/
def p : Fin 6 → F := slice ctx.x 0 6

/-- The position points $p_0=x_{6:9}$ and $p_1=x_{9:12}$ (Rust `factor_slots(Shift, Pos(d))`). -/
def posPoint (d : Fin 2) : Fin 3 → F := slice ctx.x (6 + 3 * d.val) 3

/-- The point of a kind factor of the bytecode folds, the slot point read at the factor's
slots in the shared typed slot map (`KindFactor.slot`, from `Tables.LaneRouter.selectSlot`),
as Rust reads `q_variant`, `q_shift`, `q_access` and `q_key` through `factor_slots`
(`public/bytecode.rs::BytecodeReadPoints::configured`). -/
def factorPoint (f : KindFactor) : Fin f.bits → F := fun i => ctx.x (f.slot i)

/-- The kind-factor points are the slices $x_{10:16}$, $x_{12:15}$, $x_{11:15}$ and
$x_{14:17}$ that the folds read before they were derived from the slot map. This holds at every
layout because the slot map does not depend on the layout. -/
theorem factorPoint_eq_slice :
    ctx.factorPoint .variant = slice ctx.x 10 6 ∧ ctx.factorPoint .shiftKind = slice ctx.x 12 3 ∧
      ctx.factorPoint .accessKind = slice ctx.x 11 4 ∧
      ctx.factorPoint .keyKind = slice ctx.x 14 3 := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> funext i <;> fin_cases i <;> rfl

/-- The register address $a_{\rm reg}=(a_{\rm ram})_{a-5:a}$. -/
def aReg : Fin 5 → F := slice ctx.aRam (Tables.logKRam ctx.widths - 5) 5

/-- Under the context's PC range premise, the checked final row has PC $\mathrm{final}$
(`Tables.PublicRows.pc_finalRow`): the row of `eqFinal` is the one Rust's `check_final_pc`
selects after `Bytecode::check_aperture` passes. -/
theorem pc_finalRow {f : Fin (2 ^ Tables.logKBytecode ctx.widths)}
    (hf : ctx.pub.finalRow = some f) : ctx.pub.pc f = ctx.pub.final :=
  Tables.PublicRows.pc_finalRow ctx.pcRange hf

end EvalContext

/-! ## Polynomial tables -/

/-- The `Tables` router of an id `Router`, in the same order. -/
def Router.toLane : Router → Tables.LaneRouter
  | .variant => .variant
  | .shift => .shift
  | .memory => .memory
  | .compare => .compare
  | .branch => .branch

/-- The `Tables` cycle-weight group of an id `CycleWeight`, in the same order. -/
def CycleWeight.toGroup : CycleWeight → Tables.BytecodeGroup
  | .router => .router
  | .read => .read
  | .val => .value
  | .entry => .entry
  | .next => .next

section Tables

variable {F : Type} [Field F] [CharP F 2] (ctx : EvalContext F)
  (B : Fin (2 ^ ctx.logT) → Fin 256 → F)

open BooleanTable EvalContext

/-- The committed tables, as functions of the committed row `B`
($\mathrm{Bits}[j,y]$):
- `variantBits`: $\mathrm{VariantBits}[z,j]$ on $10+t$ variables, opened at $(x_{0:10},r_3)$;
- `posRa0`, `posRa1`: $\mathrm{Pos}_d[v,j]$ on $3+t$ variables, opened at $(p_d,r_3)$;
- `shouldBranch`: $\mathrm{SB}[j]$ on $t$ variables;
- `inc`: $\mathrm{Inc}[i,j]$ on $6+t$ variables, opened at $(p,r_5)$;
- `column i`: $\mathrm{Bits}[j,i]$ on $t$ variables for $i<256$, opened at $r_6$, and `none`
  for $i\ge256$, which names no column;
- `bridgeColumns` is outside the base path.
Rust opening points: `stages/router/cycles/router_cycle.rs::opening_point`,
`stages/router/cycles/router_cycle.rs::factor_point` (the slot range followed by the cycle point)
with each router's selection at `router_cycle.rs::RouterCycleVariant::derive_opening_points`,
`router_cycle.rs::RouterCycleShift::derive_opening_points`,
`router_cycle.rs::RouterCycleMemory::derive_opening_points`,
`router_cycle.rs::RouterCycleCompare::derive_opening_points`,
`router_cycle.rs::RouterCycleBranch::derive_opening_points`,
`stages/memory/value/val_evaluation.rs::RegistersValEvaluation::derive_opening_points`,
`stages/memory/value/val_evaluation.rs::RamValEvaluation::derive_opening_points` and
`stages/reduce/cycles/bits_reduction.rs::derive_opening_points`. The slots are Rust's `RouterSlots`
(`public/routes.rs::RouterSlots`, `LOW` at `public/routes.rs::LOW`): $x_{0:10}$ is Variant's six bit
slots and four word slots (`public/routes.rs::VARIANT_WORD_BITS`, `public/routes.rs::word_start`,
`public/routes.rs::RouterSlots::new`), and $p_d$ is the three slots of `Pos` digit $d$
(`public/routes.rs::pos_start`, the width from `public/routes/source_list.rs::factor_bits` and
`crates/binary-jolt-arith/src/layout.rs::POS_RA`). -/
def CommittedPolynomial.table : CommittedPolynomial → Option (BooleanTable F)
  | .variantBits => some (ofTwo 10 ctx.logT (Tables.variantBits ctx.widths B))
  | .posRa0 => some (ofTwo 3 ctx.logT (Tables.posTable B 0))
  | .posRa1 => some (ofTwo 3 ctx.logT (Tables.posTable B 1))
  | .shouldBranch => some (ofOne ctx.logT (Tables.sbTable B))
  | .inc => some (ofTwo 6 ctx.logT (Tables.incTable B))
  | .column i => if i < Layout.width then some (ofOne ctx.logT (fun j => Tables.column B j i))
      else none
  | .bridgeColumns => none

/-- The route tensor of this context: the lane route tensor of its layout and lowest address
(`Routes.laneRoute`, Rust `RouteTensors::lane`). -/
def EvalContext.route : Tables.RouteTensor := Routes.laneRoute ctx.widths ctx.lowestAddress.toNat

/-- The routed witness $Z[c,j]$ for this context. -/
def EvalContext.witness : Fin 448 → Fin (2 ^ ctx.logT) → F :=
  Tables.routedWitness ctx.widths B ctx.pub ctx.route

/-- The public bytecode folds $h_e=H_e(a_{\rm bc})$, defined below with the
derived values. The kind selectors are read at the kind-factor points (`factorPoint`), the
register selectors at $a_{\rm reg}$ and the words at the bit point $p$ (Rust
`BytecodeWeights::from_columns`, `public/bytecode.rs::from_columns`). -/
def EvalContext.bytecodeFolds : Tables.BytecodeGroup → F := fun e =>
  EvalContext.mleAt ctx.aBc fun k =>
    let pub := ctx.pub
    let p := ctx.p
    let γ := ctx.γBc
    let sel {n : ℕ} (u : Fin n → F) (f : Fin (2 ^ n) → Bool) : F :=
      EvalContext.mleAt u fun q => Tables.ofBool (f q)
    match e with
    | .router =>
        γ .imm * lift (pub.imm k) p + γ .fallThroughPC * lift (pub.ft k) p +
          γ .pcPlusImm * lift (pub.pcImm k) p + γ .pc * lift (pub.pc k) p +
          γ .variant * sel (ctx.factorPoint .variant) (pub.variant k) +
          γ .shiftKind * sel (ctx.factorPoint .shiftKind) (pub.shiftKind k) +
          γ .accessKind * sel (ctx.factorPoint .accessKind) (pub.accessKind k) +
          γ .keyKind * sel (ctx.factorPoint .keyKind) (pub.keyKind k) +
          γ .branch * Tables.ofBool (pub.branch k)
    | .read =>
        γ .rs1Ra * sel ctx.aReg (pub.rs1Ra k) + γ .rs2Ra * sel ctx.aReg (pub.rs2Ra k) +
          γ .rdWaRead * sel ctx.aReg (pub.rdWa k)
    | .value => γ .rdWaWrite * sel ctx.aReg (pub.rdWa k) + γ .store * Tables.ofBool (pub.store k)
    | .entry => γ .entry * lift (pub.pc k) p
    | .next => γ .next * lift (pub.pc k) p

/-- The virtual tables, as functions of the committed row `B` and the public
data:
- `az`, `bz`, `cz`: the lane factors $A$, $B'$, $C''$ of the routed witness on $6+t$
  variables, opened at $(\rho_1,r_1)$
  (`stages/spartan/lane/spartan_outer.rs::derive_opening_points`, the six row variables at
  `crates/binary-jolt-arith/src/rows/lane.rs::LANE_ROW_VARIABLES`,
  `stages/spartan/lane/spartan_outer.rs::EQ_TAU`,
  `stages/spartan/lane/spartan_outer.rs::SpartanOuter`,
  `stages/spartan/lane/spartan_outer.rs::symbolic_with`);
- `routerFold r`: $\mathrm{Fold}_r$ on the source then selector coordinates of router `r`,
  `Tables.routerFold` with cycle weight $\mathrm{eq}(r_1,j)$; Rust opens it at
  `restriction_for(r, x)`, the source slots followed by the selector slots
  (`stages/router/slots/lane.rs::derive_opening_points`, `public/routes.rs::restriction_for`);
- the word reads and fetched words on $6+t$ variables and the selectors on their selector bits
  plus $t$, opened at $(x_{\rm slots},r_3)$ (`stages/router/cycles/router_cycle.rs::opening_point`,
  `stages/router/cycles/router_cycle.rs::factor_point`, each router's slots at
  `router_cycle.rs::RouterCycleVariant::derive_opening_points`,
  `router_cycle.rs::RouterCycleShift::derive_opening_points`,
  `router_cycle.rs::RouterCycleMemory::derive_opening_points`,
  `router_cycle.rs::RouterCycleCompare::derive_opening_points`,
  `router_cycle.rs::RouterCycleBranch::derive_opening_points`);
- the register address tables on $5+t$, the memory states on address, bit and cycle parts and
  the RAM address product on $a+t$; `ramVal` is the RAM history plus the protection term
  $\gamma\,C\,\mathrm{Store}\cdot\mathrm{Inc}$ (`Tables.protectedRamVal`)
  (`stages/memory/read/registers_read_checking.rs::derive_opening_points`,
  `stages/memory/read/ram_read_checking.rs::derive_opening_points`,
  `stages/reduce/cycles/ram_ra_product.rs::input_points`,
  `stages/memory/value/val_evaluation.rs::RamValEvaluation::derive_opening_points`);
- `bytecodeAddressClaim`: $\sum_eh_eR_e[k]$, which the prover computes
  (`crates/binary-jolt-prover/src/optimized/address.rs::AddressKernel::output_claims`), on $b$
  variables (`stages/memory/bytecode/bytecode_read.rs::derive_opening_points`);
- the chunk tables on $k_c+t$ variables, `none` for a chunk index past the layout;
- `ramInitialImage`: the image part of $M_0$ on $a+6$ variables, opened at $(a_{\rm ram},p)$; on the
  public base path Rust computes it from the image. It checks that the bit part of the final
  point equals the first six router slot coordinates
  (`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::from_upstream_with_evaluators`),
  splits the point into $a_{\rm ram}$ and $p$, and calls `evaluate_image` on the program image
  (`verify.rs::from_upstream_with_evaluators`).
The other constructors are outside the base path. -/
def VirtualPolynomial.table : VirtualPolynomial → Option (BooleanTable F)
  | .az => some (ofTwo 6 ctx.logT (Tables.laneA (ctx.witness B)))
  | .bz => some (ofTwo 6 ctx.logT (Tables.laneB ctx.θ (ctx.witness B)))
  | .cz => some (ofTwo 6 ctx.logT (Tables.laneC ctx.θ (ctx.witness B)))
  | .routerFold r => some (ofTwo r.toLane.sourceBits r.toLane.selectBits
      (Tables.routerFold ctx.widths B ctx.pub (fun j => eq ctx.r₁ (bits j)) r.toLane))
  | .rs1Value => some (ofTwo 6 ctx.logT (Tables.rs1 ctx.widths B ctx.pub))
  | .rs2Value => some (ofTwo 6 ctx.logT (Tables.rs2 ctx.widths B ctx.pub))
  | .rdPreValue => some (ofTwo 6 ctx.logT (Tables.rdPre ctx.widths B ctx.pub))
  | .ramReadValue => some (ofTwo 6 ctx.logT (Tables.ramRead ctx.widths B ctx.pub))
  | .nextPC => some (ofTwo 6 ctx.logT (Tables.nextPC ctx.widths B ctx.pub))
  | .pc => some (ofTwo 6 ctx.logT (Tables.pc ctx.widths B ctx.pub))
  | .imm => some (ofTwo 6 ctx.logT (Tables.imm ctx.widths B ctx.pub))
  | .fallThroughPC => some (ofTwo 6 ctx.logT (Tables.ft ctx.widths B ctx.pub))
  | .pcPlusImm => some (ofTwo 6 ctx.logT (Tables.pcImm ctx.widths B ctx.pub))
  | .variant => some (ofTwo 6 ctx.logT (Tables.variant ctx.widths B ctx.pub))
  | .shiftKind => some (ofTwo 3 ctx.logT (Tables.shiftKind ctx.widths B ctx.pub))
  | .accessKind => some (ofTwo 4 ctx.logT (Tables.accessKind ctx.widths B ctx.pub))
  | .keyKind => some (ofTwo 3 ctx.logT (Tables.keyKind ctx.widths B ctx.pub))
  | .branch => some (ofOne ctx.logT (Tables.branch ctx.widths B ctx.pub))
  | .store => some (ofOne ctx.logT (Tables.store ctx.widths B ctx.pub))
  | .rs1Ra => some (ofTwo 5 ctx.logT (Tables.rs1Ra ctx.widths B ctx.pub))
  | .rs2Ra => some (ofTwo 5 ctx.logT (Tables.rs2Ra ctx.widths B ctx.pub))
  | .rdWa => some (ofTwo 5 ctx.logT (Tables.rdWa ctx.widths B ctx.pub))
  | .registersVal => some (ofThree 5 6 ctx.logT (Tables.regVal ctx.widths B ctx.pub))
  | .ramVal => some (ofThree (Tables.logKRam ctx.widths) 6 ctx.logT
      (Tables.protectedRamVal ctx.widths B ctx.pub ctx.protectedWords ctx.γProtect))
  | .ramFinal => some (ofTwo (Tables.logKRam ctx.widths) 6
      (fun k i => Tables.ramFinal (T := 2 ^ ctx.logT) ctx.widths B ctx.pub k i))
  | .ramRa => some (ofTwo (Tables.logKRam ctx.widths) ctx.logT (Tables.ramRa ctx.widths B))
  | .bytecodeAddressClaim => some (ofOne (Tables.logKBytecode ctx.widths)
      (Tables.bytecodeAddressClaim ctx.widths B ctx.bytecodeFolds
        (Tables.bytecodeCycleWeight ctx.r₃ ctx.r₄ ctx.r₅)))
  | .bytecodeRaChunk i =>
      if h : i < ctx.widths.bytecode.length then
        some (ofTwo (Layout.chunkWidth ctx.widths (Layout.bytecodeChunk ctx.widths ⟨i, h⟩)) ctx.logT
          (Tables.bytecodeRaChunk ctx.widths B ⟨i, h⟩))
      else none
  | .ramRaChunk i =>
      if h : i < ctx.widths.ram.length then
        some (ofTwo (Layout.chunkWidth ctx.widths (Layout.ramChunk ctx.widths ⟨i, h⟩)) ctx.logT
          (Tables.ramRaChunk ctx.widths B ⟨i, h⟩))
      else none
  | .ramInitialImage => some (ofTwo (Tables.logKRam ctx.widths) 6
      (fun k i => Tables.wordBit (R := F) (ctx.pub.initialRam k ^^^ ctx.inputRam k) i))
  | .exit => none
  | .capture => none
  | .ramAddress => none
  | .advice => none
  | .linkWeight _i => none
  | .linkCount => none
  | .linkTable => none
  | .tag => none
  | .mirrorChunk i =>
      if h : i < (certifiedIndices (Layout.constraintChunks ctx.widths)).length then
        let c := (certifiedIndices (Layout.constraintChunks ctx.widths))[i]
        some (ofTwo ((Layout.constraintChunks ctx.widths)[c]).2 ctx.logT
          (Tables.mirrorChunk ctx.widths B c))
      else none
  | .mirrorFlip i =>
      if h : i < (certifiedIndices (Layout.constraintChunks ctx.widths)).length then
        let c := (certifiedIndices (Layout.constraintChunks ctx.widths))[i]
        some (ofTwo ((Layout.constraintChunks ctx.widths)[c]).2 ctx.logT
          (Tables.mirrorFlip ctx.widths B c))
      else none
  | .ramPortRa _i => none
  | .ramPortWa _i => none
  | .straddleCount _i => none
  | .rs1HiValue | .rs2HiValue | .rdHiPreValue => none

/-- The static tables: `bytecodeColumn i` is column `i < 256` of the packed
public bytecode sheet `packedSheet` of the public rows on $b$ variables, whose extension at $a_{\rm
bc}$ is the evaluation Rust computes in `packed_bytecode_columns`
(`public/bytecode.rs::packed_bytecode_columns`, the sum $\sum_k\mathrm{eq}(a_{\rm bc},k)$ over the
rows with bit $i$ set in `packed_columns`, `public/bytecode.rs::packed_columns`, called at
`stages/memory/bytecode/verify.rs::Inputs::reduce_stream`); `none` for $i\ge256$.
`imageColumn` is committed-program mode only and maps to `none`. -/
def StaticPolynomial.table : StaticPolynomial → Option (BooleanTable F)
  | .bytecodeColumn i =>
      if h : i < 256 then
        some (ofOne (Tables.logKBytecode ctx.widths) fun k =>
          Tables.ofBool (packedSheet ctx.lowestAddress ctx.pub k ⟨i, h⟩))
      else none
  | .imageColumn _i => none

/-- The table of any polynomial id, by class. -/
def PolynomialId.table : PolynomialId → Option (BooleanTable F)
  | .committed q => CommittedPolynomial.table ctx B q
  | .virtual q => VirtualPolynomial.table ctx B q
  | .static q => StaticPolynomial.table ctx q

end Tables

/-! ## Derived values

Each derived id is the value the Rust verifier computes in `derive_input_term`,
`derive_output_term` or `expected_output` of its relation. Ids outside the base path have value
zero and are not modelled (`DerivedId.modelled`). -/

namespace EvalContext

variable {F : Type} [Field F] [CharP F 2] (ctx : EvalContext F)

/-- The router weight $w(c)=\beta_{\rm form}\theta^{\rm component}\mathrm{eq}(\rho_1,\mathrm{row})$
of witness column `c` at the row point `ρ₁`, with $\beta=(c_A,c_B,1)$ over the forms
$(A,B',C'')$ and the form, row and component of `Lane.entry c` (Rust `lane_entry`,
`crates/binary-jolt-arith/src/rows/lane.rs::lane_entry`): `RightKeyBit` enters row 0.
`LessThan`, the control residual, and the blocks from 64 to 447 enter row $c\bmod64$, and every
other column is unrouted with weight zero. In characteristic two this is Rust's
`LaneWeights::column` (`public/routes/lane.rs::column`); in other rings `eqAt` differs from
Rust's `points::eq_index`. -/
def laneWeight {R : Type} [CommRing R] (ρ₁ : Fin 6 → R) (laneA laneB θ : R) (c : ℕ) : R :=
  match Lane.entry c with
  | some e =>
    (match e.form with | .A => laneA | .B => laneB | .C => 1) * θ ^ e.component.val *
      eqAt ρ₁ e.row.val
  | none => 0

/-- The router weight `laneWeight` of witness column `c` at the context's row point and lane
coefficients. -/
def columnWeight (c : Fin 448) : F := laneWeight ctx.ρ₁ ctx.laneA ctx.laneB ctx.θ c.val

/-- The source projection $x_{\rm src}$ of router `r`, the slot point read through the typed
slot map `Tables.LaneRouter.sourceSlot` (Rust `source_slots_for`). -/
def sourcePoint (r : Tables.LaneRouter) (i : Fin r.sourceBits) : F := ctx.x (r.sourceSlot i)

/-- The selector projection $x_{\rm sel}$ of router `r`, through
`Tables.LaneRouter.selectSlot` (Rust `selector_slots_for`). -/
def selectPoint (r : Tables.LaneRouter) (i : Fin r.selectBits) : F := ctx.x (r.selectSlot i)

/-- The idle factor $\mathrm{Idle}_r=\prod_{s\ \mathrm{idle}}(1+x_s)$ of router `r` over its idle
slots: Variant $\{16\}$, Shift $\{15,16\}$, Memory $\{10,15,16\}$, Compare none, Branch
$\{7,\ldots,16\}$ (Rust `idle_slots_for`). -/
def idle : Tables.LaneRouter → F
  | .variant => 1 + coord ctx.x 16
  | .shift => (1 + coord ctx.x 15) * (1 + coord ctx.x 16)
  | .memory => (1 + coord ctx.x 10) * (1 + coord ctx.x 15) * (1 + coord ctx.x 16)
  | .compare => 1
  | .branch => ∏ i : Fin 10, (1 + coord ctx.x (7 + i.val))

/-- The public router weight
$W_r(x)=\mathrm{Idle}_r\sum_{c,s,h}\mathrm{Route}_r[c,s,h]\,w(c)\,\mathrm{eq}(x_{\rm src},s)
\,\mathrm{eq}(x_{\rm sel},h)$. Rust's `RouteTensors::weight`
(`crates/binary-jolt-verifier/src/public/routes.rs::weight`) sums the route entries in groups of
runs, each weighted by its source and selector equality entries (`routes.rs::evaluate`), and
multiplies the sum by $1+x_s$ for each idle slot $s$ (`routes.rs::weight`). -/
def routeWeight (r : Tables.LaneRouter) : F :=
  ctx.idle r * ∑ c, ∑ s, ∑ h, Tables.ofBool (ctx.route r c s h) * ctx.columnWeight c *
    eq (ctx.sourcePoint r) (bits s) * eq (ctx.selectPoint r) (bits h)

/-- The router-cycle word weight $\mathrm{eq}(x_{\rm word},n)$ for source word `n < 8`, over the
router's word slots: Variant $x_{6:10}$ (eight words), Memory $x_9$ (two), Compare $x_{12:14}$
(three), Branch $x_6$ (two), Shift none; unused words have weight zero (Rust `CycleGeometry::new`,
`crates/binary-jolt-verifier/src/stages/router/cycles/router_cycle.rs::CycleGeometry::new`).
The word field of a router starts above the six bit slots (`LOW`,
`crates/binary-jolt-verifier/src/public/routes.rs::LOW`) and the `Pos` digit slots the router
reads (`word_start`, `routes.rs::word_start`). It has `VARIANT_WORD_BITS` $=4$ slots for Variant
(`routes.rs::VARIANT_WORD_BITS`, `routes.rs::word_bits`) and, for the other routers, $\lceil\log_2
n\rceil$ slots for $n$ source words (`routes.rs::word_bits`), with the source words of each router
at `crates/binary-jolt-verifier/src/public/routes/source_list.rs::source_words_for`.
`RouterSlots::new` places the field (`routes.rs::RouterSlots::new`), and `word_slots_for` returns it
(`routes.rs::word_slots_for`). -/
def wordWeight (r : Router) (n : ℕ) : F :=
  match r with
  | .variant => eqAt (slice ctx.x 6 4) n
  | .shift => 0
  | .memory => if n < 2 then eqAt (slice ctx.x 9 1) n else 0
  | .compare => if n < 3 then eqAt (slice ctx.x 12 2) n else 0
  | .branch => if n < 2 then eqAt (slice ctx.x 6 1) n else 0

/-- The router-cycle constant-one weight: Variant $\mathrm{eq}(x_{0:10},768)$ (Rust
`VARIANT_ONE_SOURCE`, `public/routes/source_list.rs::VARIANT_ONE_SOURCE`), Compare
$\mathrm{eq}(p,0)\,\mathrm{eq}(x_{12:14},3)$, the bit 0 of its fourth source word `One`
(`public/routes/source_list.rs::source_words_for`), zero for the other routers (Rust
`CycleGeometry::new`, `stages/router/cycles/router_cycle.rs::CycleGeometry::new`). -/
def oneWeight : Router → F
  | .variant => eqAt (slice ctx.x 0 10) 768
  | .shift => 0
  | .memory => 0
  | .compare => eqAt ctx.p 0 * eqAt (slice ctx.x 12 2) 3
  | .branch => 0

/-- The cycle weight $E_e(r_6)$: $\mathrm{eq}(r_3,r_6)$, $\mathrm{eq}(r_4,r_6)$,
$\mathrm{eq}(r_5,r_6)$, $\mathrm{eq}(0,r_6)$ and $\mathrm{next}(r_3,r_6)$ (Rust
`BytecodeReadCycle::weight`, `stages/reduce/cycles/bytecode_read_cycle.rs::weight`). -/
def cycleWeight : Tables.BytecodeGroup → F
  | .router => eq ctx.r₃ ctx.r₆
  | .read => eq ctx.r₄ ctx.r₆
  | .value => eq ctx.r₅ ctx.r₆
  | .entry => eqAt ctx.r₆ 0
  | .next => next ctx.r₃ ctx.r₆

/-- The committed-functional weight $\sum_u\delta_u\mathrm{eq}(t_u,r_6)l_u(y)$ of column `y` in
the committed-functional table: Variant $\mathrm{eq}(x_{0:10},512+y)$ for $y$ below
`Tables.variantEnd`, $\mathrm{Pos}_d$ $\mathrm{eq}(p_d,v)+\mathrm{eq}(p_d,0)$ at
$y=s_{\mathrm{Pos}_d}+v-1$, SB $1$ at $y=64$, all at $t_u=r_3$, and Inc $\mathrm{eq}(p,y)$ for
$y<64$ at $t_u=r_5$ (Rust `BitsReduction::column_weights`,
`stages/reduce/cycles/bits_reduction.rs::column_weights`, over the supports built at
`stages/reduce/cycles/bits_reduction.rs::new_shared`, with $512+y$ from
`public/routes/source_list.rs::VARIANT_BITS_SOURCE` and the SB column 64 from
`crates/binary-jolt-arith/src/layout.rs::should_branch`). -/
def bitsColumnWeight (y : ℕ) : F :=
  let cycle₃ := eq ctx.r₃ ctx.r₆
  let pos (d : Fin 2) (c : BitsReductionChallenge) : F :=
    let s := Layout.posChunkStart d
    if s ≤ y ∧ y < s + 7 then
      ctx.δ c * cycle₃ * (eqAt (ctx.posPoint d) (y + 1 - s) + eqAt (ctx.posPoint d) 0)
    else 0
  (if y < Tables.variantEnd ctx.widths then
      ctx.δ .variantBits * cycle₃ * eqAt (slice ctx.x 0 10) (512 + y) else 0) +
    pos 0 .posRa0 + pos 1 .posRa1 +
    (if y = Layout.shouldBranchColumn then ctx.δ .shouldBranch * cycle₃ else 0) +
    (if y < 64 then ctx.δ .inc * eq ctx.r₅ ctx.r₆ * eqAt ctx.p y else 0)

/-- The mirror input $\sum_c\mu_c\pi_{k_c}(m_c)$ with $\pi_k(u)=\prod_hu_h(1+u_h)$ over the
certified chunks in `Layout.constraintChunks` order: bytecode chunks at the slices of $a_{\rm bc}$, RAM
chunks at the slices of $a_{\rm ram}$, then $p_0$ and $p_1$ (Rust
`ChunkMirror::mirror_input`, `stages/reduce/cycles/chunk_mirror.rs::mirror_input`, over the chunk
points built at `stages/reduce/cycles/chunk_mirror.rs::new_shared`). -/
def mirrorInput : F :=
  let points := chunkPoints ctx.aBc ctx.widths.bytecode 0 ++ chunkPoints ctx.aRam ctx.widths.ram 0 ++
    [List.ofFn (ctx.posPoint 0), List.ofFn (ctx.posPoint 1)]
  ((certifiedPoints (Layout.constraintChunks ctx.widths) points).zipIdx.map fun (u, c) =>
    ctx.μ c * (u.map fun a => a * (1 + a)).prod).sum

end EvalContext

section Derived

variable {F : Type} [Field F] [CharP F 2] (ctx : EvalContext F)

open EvalContext

/-- `OuterDerived`: $\mathrm{eq}(\tau,(\rho_1,r_1))$ (Rust `EQ_TAU`,
`crates/binary-jolt-verifier/src/stages/spartan/lane/spartan_outer.rs::EQ_TAU`,
`crates/binary-jolt-verifier/src/stages/spartan/lane/spartan_outer.rs::derive_output_term`). -/
def OuterDerived.value : OuterDerived → F
  | .eqTau => eq ctx.τ (Fin.append ctx.ρ₁ ctx.r₁)

/-- `RouterShortDerived`: the router weight $W_r(x)$ and the control correction
$w(1)=\theta^4\mathrm{eq}(\rho_1,1)$. Rust's `stages/router/slots/lane.rs::derive_output_term`
dispatches the route weight, and `stages/router/slots/lane.rs::derive_input_term` computes the
control correction by calling `LaneWeights::control_one` at
`public/routes/lane.rs::control_one`. -/
def RouterShortDerived.value : RouterShortDerived → F
  | .routeWeight r => ctx.routeWeight r.toLane
  | .controlOne => ctx.columnWeight ⟨Lane.controlResidualColumn, by decide⟩

/-- `RouterCycleDerived` of router `r`: $\mathrm{eq}(r_1,r_3)$ and the word and one weights
(Rust `CycleGeometry::term`, `stages/router/cycles/router_cycle.rs::term`). -/
def RouterCycleDerived.value (r : Router) : RouterCycleDerived → F
  | .eqCycle => eq ctx.r₁ ctx.r₃
  | .wordWeight n => if n < 8 then ctx.wordWeight r n else 0
  | .oneWeight => ctx.oneWeight r
  | .countWeight _ => 0

/-- `ReadCheckingDerived`: $\mathrm{eq}(r_3,r_4)$ for both read-checking members (Rust
`stages/memory/read/registers_read_checking.rs::derive_output_term` and
`stages/memory/read/ram_read_checking.rs::derive_output_term`); `rs1Domain` and the port ids are
outside the base path. -/
def ReadCheckingDerived.value : ReadCheckingDerived → F
  | .eqCycle => eq ctx.r₃ ctx.r₄
  | .rs1Domain => 0
  | .portTargets => 0
  | .portProtect => 0

/-- `OutputCheckDerived` at the address $a_{\rm ram}$: $\mathrm{eq}(\tau_{\rm out},a_{\rm ram})$,
$\widetilde{\mathrm{IoMask}}(a_{\rm ram})$ and $\widetilde{\mathrm{ValIo}}(a_{\rm ram},p)$
(Rust `crates/binary-jolt-verifier/src/stages/memory/read/ram_output_check.rs::derive_output_term`).
Rust's `io_mask` adds the less-than weights of the two interval ends, which over characteristic two
is the mask of $[\mathrm{start},\mathrm{end})$
(`crates/binary-jolt-verifier/src/public/io.rs::below`,
`crates/binary-jolt-verifier/src/public/io.rs::io_mask`). `val_io_with_first_segment` sums the I/O
segments (`io.rs::val_io_with_first_segment`), and each segment sums its lifted words with split
address weights, one high weight per low-address block
(`crates/binary-jolt-verifier/src/public/ram_init.rs::segment`). -/
def OutputCheckDerived.value : OutputCheckDerived → F
  | .eqTau => eq ctx.τOut ctx.aRam
  | .ioMask => mleAt ctx.aRam (Tables.ioMask ctx.widths ctx.pub)
  | .valIo => mleAt ctx.aRam fun k => lift (ctx.pub.valIo k) ctx.p

/-- `ValEvaluationDerived`: $\mathrm{lt}(r_5,r_4)$, and in Single mode the register boundaries
$0$ and $0$ (Rust
`stages/memory/value/val_evaluation.rs::RegistersValEvaluation::derive_output_term` for
$\mathrm{lt}$, and `derive_input_term` at
`val_evaluation.rs::RegistersValEvaluation::derive_input_term` with the boundaries set at
`stages/memory/value/mod.rs::from_points`, which are zero without a continuation). -/
def ValEvaluationDerived.value : ValEvaluationDerived → F
  | .lt => Protocol.lt ctx.r₅ ctx.r₄
  | .registersInitial => 0
  | .registersFinal => 0

/-- `RamValEvaluationDerived`: $\mathrm{lt}(r_5,r_4)$ and the public input part of $M_0$ at
$(a_{\rm ram},p)$ (Rust `RamValEvaluation`,
`crates/binary-jolt-verifier/src/stages/memory/value/val_evaluation.rs::RamValEvaluation::derive_input_term`,
`crates/binary-jolt-verifier/src/stages/memory/value/val_evaluation.rs::RamValEvaluation::derive_output_term`,
with the input evaluator called at
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::from_upstream_with_evaluators`). The
verifier's evaluator reads the canonical input words `CheckedInputs::input_words`
(`verify.rs::verify_with_advice`), and `ram_init::evaluate_words` sums each word's lift at
$p$ times its split address weight at $a_{\rm ram}$
(`crates/binary-jolt-verifier/src/public/ram_init.rs::evaluate`,
`crates/binary-jolt-verifier/src/public/ram_init.rs::evaluate_words`,
`crates/binary-jolt-verifier/src/public/ram_init.rs::InputEvaluation::evaluate`). The protection
weight is $\gamma\,C(a_{\rm ram})$, the extension of `Tables.protectedMask`
(`stages/memory/read/verify.rs::RamProtection::output`). The read-cycle weight is
$\mathrm{eq}(r_4,r_5)$ (`RamValEvaluation::derive_output_term`). The snapshot ids are outside the
base path. -/
def RamValEvaluationDerived.value : RamValEvaluationDerived → F
  | .lt => Protocol.lt ctx.r₅ ctx.r₄
  | .ramInitialInput => mleAt ctx.aRam fun k => lift (ctx.inputRam k) ctx.p
  | .ramInitialSnapshot => 0
  | .ramFinalSnapshot => 0
  | .protectionWeight => ctx.γProtect * mleAt ctx.aRam (Tables.protectedMask ctx.protectedWords)
  | .eqReadCycle => eq ctx.r₄ ctx.r₅

/-- `BytecodeAddressDerived`: $\mathrm{lift}(\mathrm{entry},p)$,
$\mathrm{eq}(r_3,T-1)\mathrm{lift}(\mathrm{final},p)$ and $\mathrm{eq}(a_{\rm bc},f)$ at the
checked final row `Tables.PublicRows.finalRow`, the index of the $\kappa$ membership term.
`BytecodeReadAddress::new` sets the entry value $\mathrm{lift}(\mathrm{entry},p)$ and the final
value $\mathrm{lift}(\mathrm{final},p)\prod_ir_{3,i}$, which is
$\mathrm{eq}(r_3,T-1)\mathrm{lift}(\mathrm{final},p)$
(`crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs::new`). Rust's
`eq_final` and `final_index` (`bytecode_read.rs::eq_final`, `bytecode_read.rs::final_index`) return
$\mathrm{eq}(a_{\rm bc},f)$ and fail when the final index is absent. Without a checked row Rust
rejects the statement (`check_final_pc`,
`crates/binary-jolt-verifier/src/statement.rs::check_final_pc`) and the value is zero. Rust computes
the index only after the PC range check, which `EvalContext.pcRange` supplies, and under it the row
has PC $\mathrm{final}$ (`EvalContext.pc_finalRow`). The halt coefficients and the straddle fold
are outside the base path. -/
def BytecodeAddressDerived.value : BytecodeAddressDerived → F
  | .entryPc => lift ctx.pub.entry ctx.p
  | .finalPc => (∏ i, ctx.r₃ i) * lift ctx.pub.final ctx.p
  | .eqFinal => match ctx.pub.finalRow with
    | some f => eq ctx.aBc (bits f)
    | none => 0
  | .haltCoefficient _i => 0
  | .straddleFold => 0

/-- `BytecodeCycleDerived`: the public folds $h_e$ and the cycle weights $E_e(r_6)$ (Rust
`stages/reduce/cycles/bytecode_read_cycle.rs::derive_output_term`); the capture and address ids are
outside the base path. -/
def BytecodeCycleDerived.value : BytecodeCycleDerived → F
  | .bytecodeFold w => ctx.bytecodeFolds w.toGroup
  | .weight w => ctx.cycleWeight w.toGroup
  | .captureFold => 0
  | .captureWeight => 0
  | .addressFold => 0
  | .addressWeight => 0

/-- `RamRaProductDerived`: $\mathrm{eq}(r_4,r_6)$ and $\mathrm{eq}(r_5,r_6)$ (Rust
`stages/reduce/cycles/ram_ra_product.rs::derive_output_term`, whose second argument is the cycle
part of the chunk point that `stages/reduce/cycles/ram_ra_product.rs::derive_opening_points` builds
from the batch point $r_6$). -/
def RamRaProductDerived.value : RamRaProductDerived → F
  | .eqRead => eq ctx.r₄ ctx.r₆
  | .eqVal => eq ctx.r₅ ctx.r₆

/-- `BitsReductionDerived`: the position offsets $k_{\mathrm{Pos}_d}=\mathrm{eq}(p_d,0)$ for
$d<2$ and the column weights (Rust `stages/reduce/cycles/bits_reduction.rs::derive_input_term`,
`stages/reduce/cycles/bits_reduction.rs::derive_output_term`; the offsets are computed at
`stages/reduce/cycles/bits_reduction.rs::new_shared` and the weights at
`stages/reduce/cycles/bits_reduction.rs::column_weights`). The straddle columns are outside the
base path. -/
def BitsReductionDerived.value : BitsReductionDerived → F
  | .posZero i => if h : i < 2 then eqAt (ctx.posPoint ⟨i, h⟩) 0 else 0
  | .columnWeight y => ctx.bitsColumnWeight y
  | .straddleColumns => 0

/-- `ChunkMirrorDerived`: the mirror input, $\mathrm{eq}(r_3,r_6)$ and $\mu_c$ (Rust
`stages/reduce/cycles/chunk_mirror.rs::derive_input_term`,
`stages/reduce/cycles/chunk_mirror.rs::derive_output_term`). -/
def ChunkMirrorDerived.value : ChunkMirrorDerived → F
  | .mirrorInput => ctx.mirrorInput
  | .eqCycle => eq ctx.r₃ ctx.r₆
  | .mirrorWeight c => ctx.μ c

/-- The formula of a derived id before the `modelled` gate: the value Rust computes for a
base-path id, zero for most other ids. It is private, so that callers read a derived id only
through `DerivedId.value`. -/
private def DerivedId.rawValue : DerivedId → F
  | .spartanOuter d => OuterDerived.value ctx d
  | .routerShort d => RouterShortDerived.value ctx d
  | .routerCycle r d => RouterCycleDerived.value ctx r d
  | .registersReadChecking d => ReadCheckingDerived.value ctx d
  | .ramReadChecking d => ReadCheckingDerived.value ctx d
  | .ramOutputCheck d => OutputCheckDerived.value ctx d
  | .registersValEvaluation d => ValEvaluationDerived.value ctx d
  | .ramValEvaluation d => RamValEvaluationDerived.value ctx d
  | .bytecodeReadAddress d => BytecodeAddressDerived.value ctx d
  | .bytecodeReadCycle d => BytecodeCycleDerived.value ctx d
  | .ramRaProduct d => RamRaProductDerived.value ctx d
  | .bitsReduction d => BitsReductionDerived.value ctx d
  | .imageInitEval _d => 0
  | .chunkMirror d => ChunkMirrorDerived.value ctx d
  | .linkCycleGf _d => 0
  | .linkCycleCl _d => 0

/-- The value of a derived id: `DerivedId.rawValue` if the id is
modelled at the context's layout (`DerivedId.modelled`), zero otherwise. -/
def DerivedId.value (d : DerivedId) : F :=
  if DerivedId.modelled ctx.widths d then DerivedId.rawValue ctx d else 0

end Derived

/-! ## Challenges -/

section Challenges

variable {F : Type} [Field F] [CharP F 2] (ctx : EvalContext F)

/-- The coefficient of a challenge id before the `modelled` gate: the matching coefficient of
the context. Single mode fixes the register value coefficients to $(1,0)$ (Rust
`stages/memory/value/val_evaluation.rs::draw_challenges`, `draw_challenges`). Rust: `claims/*.rs`
and each relation's `draw_challenges`. It is private, so that no caller reads an excluded
coefficient around `ChallengeId.value`. -/
private def ChallengeId.rawValue : ChallengeId → F
  | .routerShort .laneA => ctx.laneA
  | .routerShort .laneB => ctx.laneB
  | .registersReadChecking c => ctx.γRead c
  | .ramValEvaluation c => ctx.γRamVal c
  | .bytecodeReadAddress c => ctx.γBc c
  | .ramRaProduct c => ctx.γRamRa c
  | .bitsReduction c => ctx.δ c
  | .registersValEvaluation .val => 1
  | .registersValEvaluation .final => 0
  | .linkCycleGf _c => 0
  | .linkCycleCl _c => 0
  | .linkCycleKeccak _i => 0

/-- The value of a challenge id: `ChallengeId.rawValue` if the id
is modelled (`ChallengeId.modelled`), zero otherwise, so an id outside the base path never
resolves through a context coefficient. -/
def ChallengeId.value (c : ChallengeId) : F := if c.modelled then ChallengeId.rawValue ctx c else 0

end Challenges

/-! ## Guards

The tag of a constructor is `Guard.tag` of `Protocol/Catalogue/Scope.lean`, which also holds the
guards on `DerivedId.modelled` and `ChallengeId.modelled`. Each polynomial enum has one sample per
constructor (payload `0`, Router `variant`), and the first guard of each enum checks that the
samples' tags are exactly `ctorTags`, in order, so the `none` check below covers every constructor;
a separate check covers `routerFold` at every router. The tables are evaluated at an all-zero
context over `ZMod 2`; only `Option.isSome` is computed, never a table entry. -/

namespace Guard

/-- Public rows that are zero everywhere. -/
def zeroRows (a b : ℕ) : Tables.PublicRows a b where
  pcBase := 0
  imm _ := 0
  pcImm _ := 0
  variant _ _ := false
  shiftKind _ _ := false
  accessKind _ _ := false
  keyKind _ _ := false
  branch _ := false
  store _ := false
  rs1Ra _ _ := false
  rs2Ra _ _ := false
  rdWa _ _ := false
  valid _ := false
  initialRam _ := 0
  ioMask _ := false
  valIo _ := 0
  entry := 0
  final := 0

/-- The zero rows satisfy `RowsEncoded`: every row is invalid and zero. -/
theorem zeroRows_encoded (a b : ℕ) (lowestAddress : BitVec 64) : RowsEncoded lowestAddress
    (zeroRows a b) where
  invalid _ _ := ⟨fun _ => rfl, fun _ => rfl, fun _ => rfl, fun _ => rfl, rfl, rfl, fun _ => rfl,
    fun _ => rfl, fun _ => rfl, rfl, rfl⟩
  kinds _ h := nomatch h
  registers _ h := nomatch h
  target _ _ h := nomatch h
  window _ h := nomatch h

/-- The all-zero context over `ZMod 2` with trace exponent `logT` and layout `widths` in the
admitted exponent range `dims`, which also gives the PC range of the zero rows, whose base is 0
(`ExponentRange.fits`). -/
def zeroContext (logT : ℕ) (widths : ChunkWidths) (dims : ExponentRange logT widths) : EvalContext
    (ZMod 2) where
  logT := logT
  widths := widths
  dims := dims
  pub := zeroRows _ _
  inputRam _ := 0
  protectedWords := []
  lowestAddress := 0
  encoded := zeroRows_encoded _ _ 0
  pcRange := ⟨rfl, by simpa [zeroRows] using dims.fits⟩
  θ := 0
  τ _ := 0
  ρ₁ _ := 0
  r₁ _ := 0
  x _ := 0
  r₃ _ := 0
  τOut _ := 0
  aRam _ := 0
  r₄ _ := 0
  r₅ _ := 0
  aBc _ := 0
  r₆ _ := 0
  laneA := 0
  laneB := 0
  γRead _ := 0
  γProtect := 0
  γRamVal _ := 0
  γBc _ := 0
  γRamRa _ := 0
  δ _ := 0
  μ _ := 0

/-- The zero committed row of a context. -/
def zeroBits (ctx : EvalContext (ZMod 2)) : Fin (2 ^ ctx.logT) → Fin 256 → ZMod 2 := fun _ _ => 0

/-- One `CommittedPolynomial` per constructor, in declaration order. -/
def committedSamples : List CommittedPolynomial :=
  [.variantBits, .posRa0, .posRa1, .shouldBranch, .inc, .column 0, .bridgeColumns]

/-- One `VirtualPolynomial` per constructor, in declaration order. -/
def virtualSamples : List VirtualPolynomial :=
  [.az, .bz, .cz, .routerFold .variant, .rs1Value, .rs2Value, .rdPreValue, .ramReadValue,
    .nextPC, .pc, .imm, .fallThroughPC, .pcPlusImm, .variant, .shiftKind, .accessKind, .keyKind,
    .branch, .store, .rs1Ra, .rs2Ra, .rdWa, .registersVal, .ramVal, .ramFinal, .ramRa,
    .bytecodeAddressClaim, .bytecodeRaChunk 0, .ramRaChunk 0, .ramInitialImage, .exit, .capture,
    .ramAddress, .advice, .linkWeight 0, .linkCount, .linkTable, .tag,
    .mirrorChunk 0, .mirrorFlip 0, .ramPortRa 0, .ramPortWa 0, .straddleCount 0,
    .rs1HiValue, .rs2HiValue, .rdHiPreValue]

/-- One `StaticPolynomial` per constructor, in declaration order. -/
def staticSamples : List StaticPolynomial := [.bytecodeColumn 0, .imageColumn 0]

/-- The tags of the samples whose table is `none` at context `ctx`. -/
def committedNone (ctx : EvalContext (ZMod 2)) : List String :=
  (committedSamples.filter fun q =>
    (CommittedPolynomial.table ctx (zeroBits ctx) q).isNone).map tag

/-- The tags of the samples whose table is `none` at context `ctx`. -/
def virtualNone (ctx : EvalContext (ZMod 2)) : List String :=
  (virtualSamples.filter fun q =>
    (VirtualPolynomial.table ctx (zeroBits ctx) q).isNone).map tag

/-- The tags of the samples whose table is `none` at context `ctx`. This tests how the table
function classifies each constructor, not the value of any entry. -/
def staticNone (ctx : EvalContext (ZMod 2)) : List String :=
  (staticSamples.filter fun q => (StaticPolynomial.table ctx q).isNone).map tag

/-- The `routerFold` table at context `ctx` is `some` exactly at the base-path routers. -/
def routerFoldsModelled (ctx : EvalContext (ZMod 2)) : Bool :=
  routers.all fun r =>
    (VirtualPolynomial.table ctx (zeroBits ctx) (.routerFold r)).isSome == routerBase r

/-- All factors of the input and output expressions of every member of the batches at the trace
exponent and layout of `ctx`. -/
def factors (ctx : EvalContext (ZMod 2)) : List (Source OpeningId DerivedId ChallengeId) :=
  (batches ctx.logT ctx.widths).flatMap fun bt => bt.members.flatMap fun m =>
    (m.input.terms ++ m.output.terms).flatMap (·.factors)

/-- Every opening, derived id and challenge of the batches at the trace exponent and layout of
`ctx` is modelled: each opening has a table at `ctx`, and each derived id and challenge is
`modelled`. -/
def batchesModelled (ctx : EvalContext (ZMod 2)) : Bool :=
  (factors ctx).all fun
    | .opening o => (PolynomialId.table ctx (zeroBits ctx) o.polynomial).isSome
    | .derived d => DerivedId.modelled ctx.widths d
    | .challenge c => ChallengeId.modelled c

end Guard

open Guard

#guard committedSamples.map tag == CommittedPolynomial.ctorTags
#guard virtualSamples.map tag == VirtualPolynomial.ctorTags
#guard staticSamples.map tag == StaticPolynomial.ctorTags

end BinaryJoltQed.Protocol
