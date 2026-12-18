import BinaryJoltQed.Protocol.Mirror
import BinaryJoltQed.Protocol.Catalogue.Ids
import BinaryJoltQed.Protocol.Catalogue.Expr
import BinaryJoltQed.Protocol.Tables

/-! # Base-path batches

The seven sum-check batches of the base path, in wire order, as functions of `logT` (log₂ of the
number of cycles, Rust `log_T`, written $t$) and the read-address chunk widths `widths`, with
theorems that give their rounds, degree caps and member windows at every layout. Write $a$
for `Tables.logKRam widths` (the RAM exponent), $b$ for `Tables.logKBytecode widths` (the bytecode
exponent), $m_{\mathrm{ram}}$ for `widths.ram.length` and $m_{\mathrm{bc}}$ for
`widths.bytecode.length` (the chunk counts).

Each batch lists its members in the declaration order of its `#[derive(SumcheckBatch)]` struct.
Each member gives its relation, its rounds, the first batch round that binds its variables (its
offset), its degree cap, its input and output claim expressions and its opening aliases. The
round counts and degrees are the formulas of the Rust symbolic relations, cited on each member
below (paths under `crates/binary-jolt-verifier/src/`). `place` builds a batch from its members
the way Rust's `geometry_for` does (`proof.rs::batch_geometry`): the batch runs for the largest
member round count, its degree cap is the largest member degree, and a member binds the last
`rounds` batch variables (`DimensionedRelation::point_offset`, `proof.rs::point_offset`) except
`ramOutputCheck`, which binds the first $a$ (`RamOutputCheck::point_offset`,
`stages/memory/read/ram_output_check.rs::point_offset`). Every coefficient
(`Term.coefficient`, a natural number) is one.

The theorems give each batch's rounds, degree and member windows as formulas in $t$, $a$, $b$,
$m_{\mathrm{ram}}$ and $m_{\mathrm{bc}}$ for every layout, and show that every member window
lies inside its batch (`batches_fit`, `batches_tail`). `Tests/Protocol/Batches.lean` compares
`batches` with Rust's schedule and expressions at sample layouts.
-/

namespace BinaryJoltQed.Protocol

open Layout (ChunkWidths)

/-- One member of a batch: a sum-check relation and its place in the batch. -/
structure Member where
  /-- The relation, `SymbolicSumcheck::id()`. -/
  relation : RelationId
  /-- The member's round count, `SymbolicSumcheck::rounds()`. -/
  rounds : Nat
  /-- The first batch round that binds this member's variables. -/
  offset : Nat
  /-- The member's degree cap, `SymbolicSumcheck::degree()`. -/
  degree : Nat
  /-- The input claim, `SymbolicSumcheck::input_expression()`. -/
  input : Expr OpeningId DerivedId ChallengeId
  /-- The output claim, `SymbolicSumcheck::output_expression()`. -/
  output : Expr OpeningId DerivedId ChallengeId
  /-- Pairs (aliased output, canonical opening): the aliased output is checked equal to the
  canonical opening that another member of the batch produces,
  `ConcreteSumcheck::aliased_output_openings()`. -/
  aliases : List (OpeningId × OpeningId)

/-- One sum-check batch. -/
structure Batch where
  /-- The batch name the verifier reports, such as `spartan.outer`. -/
  name : String
  /-- The batch round count. -/
  rounds : Nat
  /-- The batch degree cap: the largest degree of a round. -/
  degree : Nat
  /-- The members in wire order. -/
  members : List Member

/-- The relation, rounds, offset and degree of a member. -/
def Member.window (m : Member) : RelationId × Nat × Nat × Nat :=
  (m.relation, m.rounds, m.offset, m.degree)

namespace Batches

/-! ## Placement -/

/-- Where a member's variables sit inside its batch. -/
inductive Alignment where
  /-- The member binds the last `rounds` batch variables. -/
  | tail
  /-- The member binds the first `rounds` batch variables. -/
  | head
  deriving DecidableEq, Repr

/-- A member before placement: everything but its offset, and its alignment instead. -/
structure MemberSpec where
  /-- The relation. -/
  relation : RelationId
  /-- The member's round count. -/
  rounds : Nat
  /-- The member's degree cap. -/
  degree : Nat
  /-- Where its variables sit in the batch. -/
  alignment : Alignment := .tail
  /-- The input claim. -/
  input : Expr OpeningId DerivedId ChallengeId
  /-- The output claim. -/
  output : Expr OpeningId DerivedId ChallengeId
  /-- The opening aliases. -/
  aliases : List (OpeningId × OpeningId) := []

/-- The largest round count of `specs`, zero for no member. -/
def maxRounds : List MemberSpec → Nat
  | [] => 0
  | s :: ss => max s.rounds (maxRounds ss)

/-- The largest degree of `specs`, zero for no member. -/
def maxDegree : List MemberSpec → Nat
  | [] => 0
  | s :: ss => max s.degree (maxDegree ss)

/-- The member that `s` becomes in a batch of `batchRounds` rounds: offset
`batchRounds - s.rounds` when tail-aligned and 0 when head-aligned. -/
def MemberSpec.place (batchRounds : Nat) (s : MemberSpec) : Member where
  relation := s.relation
  rounds := s.rounds
  offset := match s.alignment with
    | .tail => batchRounds - s.rounds
    | .head => 0
  degree := s.degree
  input := s.input
  output := s.output
  aliases := s.aliases

/-- The batch `name` with members `specs`, placed as Rust's `geometry_for` places them
(`crates/binary-jolt-verifier/src/proof.rs::batch_geometry`). -/
def place (name : String) (specs : List MemberSpec) : Batch where
  name := name
  rounds := maxRounds specs
  degree := maxDegree specs
  members := specs.map (MemberSpec.place (maxRounds specs))

/-- Every member's round count is at most the largest. -/
theorem rounds_le_maxRounds {specs : List MemberSpec} {s : MemberSpec} (h : s ∈ specs) :
    s.rounds ≤ maxRounds specs := by
  induction specs with
  | nil => simp at h
  | cons x xs ih =>
    simp only [List.mem_cons] at h
    rcases h with rfl | h
    · exact Nat.le_max_left _ _
    · exact (ih h).trans (Nat.le_max_right _ _)

/-- Every member window of a placed batch lies inside the batch. -/
theorem place_fits (name : String) (specs : List MemberSpec) :
    ∀ m ∈ (place name specs).members, m.offset + m.rounds ≤ (place name specs).rounds := by
  intro m hm
  simp only [place, List.mem_map] at hm ⊢
  obtain ⟨s, hs, rfl⟩ := hm
  have := rounds_le_maxRounds hs
  cases h : s.alignment <;> simp only [MemberSpec.place, h] <;> omega

/-- A tail-aligned member placed in a batch of `maxRounds specs` rounds ends at the last batch
round. -/
theorem place_tail {specs : List MemberSpec} {s : MemberSpec} (hs : s ∈ specs)
    (h : s.alignment = .tail) :
    (s.place (maxRounds specs)).offset + (s.place (maxRounds specs)).rounds = maxRounds specs := by
  have := rounds_le_maxRounds hs
  simp only [MemberSpec.place, h]
  omega

/-! ## Expression helpers -/

/-- A factor of a claim term. -/
abbrev Factor : Type := Source OpeningId DerivedId ChallengeId

/-- The opening of virtual polynomial `p` that relation `r` produces. -/
def virt (p : VirtualPolynomial) (r : RelationId) : Factor := .opening ⟨.virtual p, r⟩

/-- The opening of committed polynomial `p` that relation `r` produces. -/
def comm (p : CommittedPolynomial) (r : RelationId) : Factor := .opening ⟨.committed p, r⟩

/-- The opening of static polynomial `p` that relation `r` produces. -/
def stat (p : StaticPolynomial) (r : RelationId) : Factor := .opening ⟨.static p, r⟩

/-- The expression whose terms have coefficient one and the given factors. -/
def expr (terms : List (List Factor)) :
    Expr OpeningId DerivedId ChallengeId :=
  ⟨terms.map fun factors => ⟨1, factors⟩⟩

/-- Opening `p` produced by `aliased` is checked equal to opening `p` produced by `canonical`. -/
def aliasOf (p : PolynomialId) (aliased canonical : RelationId) : OpeningId × OpeningId :=
  (⟨p, aliased⟩, ⟨p, canonical⟩)

/-! ## Layout constants -/

/-- The number of Spartan lane row variables, `LANE_ROW_VARIABLES = 6`
(`crates/binary-jolt-arith/src/rows/lane.rs::LANE_ROW_VARIABLES`). -/
def laneRowVariables : Nat := 6

/-- The variables of the router-slot point, `SHORT_VARIABLES = 17`
(`public/routes.rs::SHORT_VARIABLES`), the widest router's extent. -/
def shortVariables : Nat := 17

/-- The register-address width of `RV64I`, `Configuration::log_register_count() = 5`
(`crates/binary-jolt-arith/src/configuration.rs::log_register_count`). -/
def registerBits : Nat := 5

/-- The number of variant-selector lanes of the packed bytecode sheet of `RV64I`,
`LaneLayout::new(RV64I).variant = 0..45` (`crates/binary-jolt-arith/src/lanes.rs::new`, with
`variant_count` 45 when every add-on is off and `RV64I = Self(0)` at
`crates/binary-jolt-arith/src/configuration.rs::RV64I`,
`crates/binary-jolt-arith/src/configuration.rs::variant_count`). -/
def variantLanes : Nat := 45

/-- Number of trace chunks that require mirror certification. -/
def chunkCount (widths : ChunkWidths) : Nat :=
  (certifiedIndices (Layout.constraintChunks widths)).length

theorem length_constraintChunks (widths : ChunkWidths) :
    (Layout.constraintChunks widths).length = widths.bytecode.length + widths.ram.length + 2 := by
  simp [Layout.constraintChunks, Layout.bytecodeChunks, Layout.ramChunks]
  omega

/-! ## Batch `spartan.outer` -/

/-- `spartanOuter`: rounds $6+t$, degree 3, input zero, output
$\mathrm{eq}_\tau\cdot A\cdot B+\mathrm{eq}_\tau\cdot C$. Rust: `SpartanOuterSymbolic`
(`claims/spartan_outer.rs::rounds`, `claims/spartan_outer.rs::degree`,
`claims/spartan_outer.rs::input_expression`, `claims/spartan_outer.rs::output_expression`), built
with rounds `LANE_ROW_VARIABLES + log_T` by `symbolic_with`
(`stages/spartan/lane/spartan_outer.rs::symbolic_with`,
`stages/spartan/lane/spartan_outer.rs::dimensions`). -/
def spartanOuterMember (logT : Nat) : MemberSpec where
  relation := .spartanOuter
  rounds := laneRowVariables + logT
  degree := 3
  input := expr []
  output := expr
    [[.derived (.spartanOuter .eqTau), virt .az .spartanOuter, virt .bz .spartanOuter],
     [.derived (.spartanOuter .eqTau), virt .cz .spartanOuter]]

/-- Batch `spartan.outer`. -/
def spartanOuter (logT : Nat) : Batch := place "spartan.outer" [spartanOuterMember logT]

/-! ## Batch `router.slots` -/

/-- `routerShort`: rounds `SHORT_VARIABLES` $=17$, degree 2. Rust: `RouterShortLaneSymbolic`
(`claims/router_short_lane.rs::rounds`, `claims/router_short_lane.rs::degree`,
`claims/router_short_lane.rs::input_expression`), built from the unit shape
(`stages/router/slots/lane.rs::symbolic_with`, `stages/router/slots/lane.rs::dimensions`). -/
def routerShortMember : MemberSpec where
  relation := .routerShort
  rounds := shortVariables
  degree := 2
  input := expr
    [[.challenge (.routerShort .laneA), virt .az .spartanOuter],
     [.challenge (.routerShort .laneB), virt .bz .spartanOuter],
     [virt .cz .spartanOuter],
     [.derived (.routerShort .controlOne)]]
  output := expr
    ([Router.variant, .shift, .memory, .compare, .branch].map fun r =>
      [.derived (.routerShort (.routeWeight r)), virt (.routerFold r) .routerShort])

/-- Batch `router.slots`. -/
def routerSlots : Batch := place "router.slots" [routerShortMember]

/-! ## Batch `router.cycles` -/

/-- The input of router cycle member `r`: the router fold of `r` that `routerShort` produces. -/
def routerFoldInput (r : Router) : Expr OpeningId DerivedId ChallengeId :=
  expr [[virt (.routerFold r) .routerShort]]

/-- `routerCycleVariant`: rounds $t$, degree 3. Rust: `RouterCycleVariantSymbolic`
(`claims/router_cycle.rs::RouterCycleVariantSymbolic::rounds`,
`claims/router_cycle.rs::RouterCycleVariantSymbolic::degree`,
`claims/router_cycle.rs::RouterCycleVariantSymbolic::input_expression`), dimensions `(log_T,
configuration)` (`stages/router/cycles/router_cycle.rs::RouterCycleVariant::dimensions`). The rounds
are `log_T`. No configuration adds a term: the capture term needs `Configuration::capture`
(`claims/router_cycle.rs::RouterCycleVariantSymbolic::output_expression`), which is false for every
configuration (`crates/binary-jolt-arith/src/configuration/port.rs::capture`).
-/
def routerCycleVariantMember (logT : Nat) : MemberSpec where
  relation := .routerCycleVariant
  rounds := logT
  degree := 3
  input := routerFoldInput .variant
  output :=
    let eq : Factor := .derived (.routerCycle .variant .eqCycle)
    let sel := virt .variant .routerCycleVariant
    expr
      (([VirtualPolynomial.rs1Value, .rs2Value, .rdPreValue, .imm, .fallThroughPC, .pcPlusImm,
          .pc, .nextPC].zipIdx.map fun (p, i) =>
        [eq, .derived (.routerCycle .variant (.wordWeight i)), virt p .routerCycleVariant,
          sel]) ++
       [[eq, comm .variantBits .routerCycleVariant, sel],
        [eq, .derived (.routerCycle .variant .oneWeight), sel]])

/-- `routerCycleShift`: rounds $t$, degree 5. Rust: `RouterCycleShiftSymbolic`
(`claims/router_cycle.rs::RouterCycleShiftSymbolic::rounds`,
`claims/router_cycle.rs::RouterCycleShiftSymbolic::degree`,
`claims/router_cycle.rs::RouterCycleShiftSymbolic::input_expression`), dimensions `log_T`
(`stages/router/cycles/router_cycle.rs::RouterCycleShift::dimensions`). -/
def routerCycleShiftMember (logT : Nat) : MemberSpec where
  relation := .routerCycleShift
  rounds := logT
  degree := 5
  input := routerFoldInput .shift
  output := expr
    [[.derived (.routerCycle .shift .eqCycle), virt .rs2Value .routerCycleShift,
      virt .shiftKind .routerCycleShift, comm .posRa0 .routerCycleShift,
      comm .posRa1 .routerCycleShift]]
  aliases := [aliasOf (.virtual .rs2Value) .routerCycleShift .routerCycleVariant]

/-- `routerCycleMemory`: rounds $t$, degree 4. Rust: `RouterCycleMemorySymbolic`
(`claims/router_cycle.rs::RouterCycleMemorySymbolic::rounds`,
`claims/router_cycle.rs::RouterCycleMemorySymbolic::degree`,
`claims/router_cycle.rs::RouterCycleMemorySymbolic::input_expression`), dimensions `(log_T,
configuration)` (`stages/router/cycles/router_cycle.rs::RouterCycleMemory::dimensions`). The rounds
are `log_T`. On `RV64I` the configuration adds no term: the `WordWeight(2)·Inc` term needs
`zicclsm` (`claims/router_cycle.rs::RouterCycleMemorySymbolic::output_expression`). -/
def routerCycleMemoryMember (logT : Nat) : MemberSpec where
  relation := .routerCycleMemory
  rounds := logT
  degree := 4
  input := routerFoldInput .memory
  output :=
    let eq : Factor := .derived (.routerCycle .memory .eqCycle)
    expr
      [[eq, .derived (.routerCycle .memory (.wordWeight 0)), virt .ramReadValue .routerCycleMemory,
        virt .accessKind .routerCycleMemory, comm .posRa0 .routerCycleMemory],
       [eq, .derived (.routerCycle .memory (.wordWeight 1)), virt .rdPreValue .routerCycleMemory,
        virt .accessKind .routerCycleMemory, comm .posRa0 .routerCycleMemory]]
  aliases :=
    [aliasOf (.virtual .rdPreValue) .routerCycleMemory .routerCycleVariant,
     aliasOf (.committed .posRa0) .routerCycleMemory .routerCycleShift]

/-- `routerCycleCompare`: rounds $t$, degree 5. Rust: `RouterCycleCompareSymbolic`
(`claims/router_cycle.rs::RouterCycleCompareSymbolic::rounds`,
`claims/router_cycle.rs::RouterCycleCompareSymbolic::degree`,
`claims/router_cycle.rs::RouterCycleCompareSymbolic::input_expression`), dimensions `log_T`
(`stages/router/cycles/router_cycle.rs::RouterCycleCompare::dimensions`). -/
def routerCycleCompareMember (logT : Nat) : MemberSpec where
  relation := .routerCycleCompare
  rounds := logT
  degree := 5
  input := routerFoldInput .compare
  output :=
    let eq : Factor := .derived (.routerCycle .compare .eqCycle)
    let tail := [virt .keyKind .routerCycleCompare, comm .posRa0 .routerCycleCompare,
      comm .posRa1 .routerCycleCompare]
    expr
      (([VirtualPolynomial.rs1Value, .rs2Value, .imm].zipIdx.map fun (p, i) =>
        [eq, .derived (.routerCycle .compare (.wordWeight i)), virt p .routerCycleCompare] ++
          tail) ++
       [[eq, .derived (.routerCycle .compare .oneWeight)] ++ tail])
  aliases :=
    [aliasOf (.virtual .rs1Value) .routerCycleCompare .routerCycleVariant,
     aliasOf (.virtual .rs2Value) .routerCycleCompare .routerCycleVariant,
     aliasOf (.virtual .imm) .routerCycleCompare .routerCycleVariant,
     aliasOf (.committed .posRa0) .routerCycleCompare .routerCycleShift,
     aliasOf (.committed .posRa1) .routerCycleCompare .routerCycleShift]

/-- `routerCycleBranch`: rounds $t$, degree 4. Rust: `RouterCycleBranchSymbolic`
(`claims/router_cycle.rs::RouterCycleBranchSymbolic::rounds`,
`claims/router_cycle.rs::RouterCycleBranchSymbolic::degree`,
`claims/router_cycle.rs::RouterCycleBranchSymbolic::input_expression`), dimensions `(log_T,
configuration)` (`stages/router/cycles/router_cycle.rs::RouterCycleBranch::dimensions`). The rounds
are `log_T`. On `RV64I` the configuration adds no term: the `Exit` term needs an add-on that sets
`ap` (`claims/router_cycle.rs::RouterCycleBranchSymbolic::output_expression`). -/
def routerCycleBranchMember (logT : Nat) : MemberSpec where
  relation := .routerCycleBranch
  rounds := logT
  degree := 4
  input := routerFoldInput .branch
  output :=
    let eq : Factor := .derived (.routerCycle .branch .eqCycle)
    expr
      ([VirtualPolynomial.fallThroughPC, .pcPlusImm].zipIdx.map fun (p, i) =>
        [eq, .derived (.routerCycle .branch (.wordWeight i)), virt p .routerCycleBranch,
          virt .branch .routerCycleBranch, comm .shouldBranch .routerCycleBranch])
  aliases :=
    [aliasOf (.virtual .fallThroughPC) .routerCycleBranch .routerCycleVariant,
     aliasOf (.virtual .pcPlusImm) .routerCycleBranch .routerCycleVariant]

/-- Batch `router.cycles`. -/
def routerCycles (logT : Nat) : Batch :=
  place "router.cycles"
    [routerCycleVariantMember logT, routerCycleShiftMember logT, routerCycleMemoryMember logT,
      routerCycleCompareMember logT, routerCycleBranchMember logT]

/-! ## Batch `memory.read` -/

/-- `registersReadChecking`: rounds $5+t$ (`log_register_count() + logT`), degree 3. Rust:
`RegistersReadCheckingSymbolic` (`claims/registers_read_checking.rs::rounds`,
`claims/registers_read_checking.rs::degree`, `claims/registers_read_checking.rs::input_expression`),
dimensions `(log_T, configuration)` (`stages/memory/read/registers_read_checking.rs::symbolic_with`,
`stages/memory/read/registers_read_checking.rs::dimensions`). The first-source factor is 1 in
every epoch-2 configuration (`claims/registers_read_checking.rs::output_expression` and
`crates/binary-jolt-arith/src/configuration/port.rs::Configuration::capture`). -/
def registersReadCheckingMember (logT : Nat) : MemberSpec where
  relation := .registersReadChecking
  rounds := registerBits + logT
  degree := 3
  input := expr
    [[.challenge (.registersReadChecking .rs1), virt .rs1Value .routerCycleVariant],
     [.challenge (.registersReadChecking .rs2), virt .rs2Value .routerCycleVariant],
     [.challenge (.registersReadChecking .rd), virt .rdPreValue .routerCycleVariant]]
  output :=
    let eq : Factor := .derived (.registersReadChecking .eqCycle)
    let val := virt .registersVal .registersReadChecking
    expr
      [[eq, .challenge (.registersReadChecking .rs1), virt .rs1Ra .registersReadChecking, val],
       [eq, .challenge (.registersReadChecking .rs2), virt .rs2Ra .registersReadChecking, val],
       [eq, .challenge (.registersReadChecking .rd), virt .rdWa .registersReadChecking, val]]

/-- `ramReadChecking`: rounds $a+t$, degree 3. Rust: `RamReadCheckingSymbolic`
(`claims/ram/read_checking.rs::rounds`, `claims/ram/read_checking.rs::degree`,
`claims/ram/read_checking.rs::input_expression`), dimensions `(log_K_ram, log_T)`
(`stages/memory/read/ram_read_checking.rs::symbolic_with`,
`stages/memory/read/ram_read_checking.rs::dimensions`). -/
def ramReadCheckingMember (logT : Nat) (widths : ChunkWidths) : MemberSpec where
  relation := .ramReadChecking
  rounds := Tables.logKRam widths + logT
  degree := 3
  input := expr [[virt .ramReadValue .routerCycleMemory]]
  output := expr
    [[.derived (.ramReadChecking .eqCycle), virt .ramRa .ramReadChecking,
      virt .ramVal .ramReadChecking]]

/-- `ramOutputCheck`: rounds $a$, degree 3, head-aligned (offset 0). Rust:
`RamOutputCheckSymbolic` (`claims/ram/output_check.rs::rounds`,
`claims/ram/output_check.rs::degree`, `claims/ram/output_check.rs::input_expression`), dimensions
`log_K_ram` (`stages/memory/read/ram_output_check.rs::symbolic_with`,
`stages/memory/read/ram_output_check.rs::dimensions`), and `point_offset` returns 0
(`stages/memory/read/ram_output_check.rs::point_offset`). -/
def ramOutputCheckMember (widths : ChunkWidths) : MemberSpec where
  relation := .ramOutputCheck
  rounds := Tables.logKRam widths
  degree := 3
  alignment := .head
  input := expr []
  output := expr
    [[.derived (.ramOutputCheck .eqTau), .derived (.ramOutputCheck .ioMask),
      virt .ramFinal .ramOutputCheck],
     [.derived (.ramOutputCheck .eqTau), .derived (.ramOutputCheck .ioMask),
      .derived (.ramOutputCheck .valIo)]]

/-- Batch `memory.read`. -/
def memoryRead (logT : Nat) (widths : ChunkWidths) : Batch :=
  place "memory.read"
    [registersReadCheckingMember logT, ramReadCheckingMember logT widths, ramOutputCheckMember widths]

/-! ## Batch `memory.value` -/

/-- `registersValEvaluation`: rounds $t$, degree 4. Rust: `RegistersValEvaluationSymbolic`
(`claims/val_evaluation.rs::RegistersValEvaluationSymbolic::rounds`,
`claims/val_evaluation.rs::RegistersValEvaluationSymbolic::degree`,
`claims/val_evaluation.rs::RegistersValEvaluationSymbolic::input_expression`), dimensions `log_T`
(`stages/memory/value/val_evaluation.rs::RegistersValEvaluation::symbolic_with`,
`stages/memory/value/val_evaluation.rs::RegistersValEvaluation::dimensions`). -/
def registersValEvaluationMember (logT : Nat) : MemberSpec where
  relation := .registersValEvaluation
  rounds := logT
  degree := 4
  input := expr
    [[.challenge (.registersValEvaluation .val), virt .registersVal .registersReadChecking],
     [.challenge (.registersValEvaluation .val), .derived (.registersValEvaluation .registersInitial)],
     [.challenge (.registersValEvaluation .final), .derived (.registersValEvaluation .registersFinal)],
     [.challenge (.registersValEvaluation .final), .derived (.registersValEvaluation .registersInitial)]]
  output :=
    let wa := virt .rdWa .registersValEvaluation
    let inc := comm .inc .registersValEvaluation
    let store := virt .store .registersValEvaluation
    let lt : Factor := .derived (.registersValEvaluation .lt)
    expr
      [[.challenge (.registersValEvaluation .val), lt, wa, inc],
       [.challenge (.registersValEvaluation .final), wa, inc],
       [.challenge (.registersValEvaluation .val), lt, wa, store, inc],
       [.challenge (.registersValEvaluation .final), wa, store, inc]]

/-- `ramValEvaluation`: rounds $t$, degree 4. Rust: `RamValEvaluationSymbolic`
(`claims/val_evaluation.rs::RamValEvaluationSymbolic::rounds`,
`claims/val_evaluation.rs::RamValEvaluationSymbolic::degree`,
`claims/val_evaluation.rs::RamValEvaluationSymbolic::input_expression`), dimensions `log_T`
(`stages/memory/value/val_evaluation.rs::RamValEvaluation::symbolic_with`,
`stages/memory/value/val_evaluation.rs::RamValEvaluation::dimensions`). The last output summand is
the protected-store term $\gamma_V\cdot\gamma C(a_{\rm ram})\cdot\mathrm{eq}(r_4,r_5)\cdot
\mathrm{Store}\cdot\mathrm{Inc}$, which Rust adds on every proof
(`claims/val_evaluation.rs::RamValEvaluationSymbolic::with_protection`,
`stages/memory/value/verify.rs::from_upstream_with_evaluators`). -/
def ramValEvaluationMember (logT : Nat) : MemberSpec where
  relation := .ramValEvaluation
  rounds := logT
  degree := 4
  input :=
    let image := virt .ramInitialImage .imageInitEval
    let input : Factor := .derived (.ramValEvaluation .ramInitialInput)
    expr
      [[.challenge (.ramValEvaluation .val), virt .ramVal .ramReadChecking],
       [.challenge (.ramValEvaluation .val), input],
       [.challenge (.ramValEvaluation .val), image],
       [.challenge (.ramValEvaluation .final), virt .ramFinal .ramOutputCheck],
       [.challenge (.ramValEvaluation .final), input],
       [.challenge (.ramValEvaluation .final), image]]
  output :=
    let tail := [virt .ramRa .ramValEvaluation, virt .store .ramValEvaluation,
      comm .inc .ramValEvaluation]
    expr
      [[.challenge (.ramValEvaluation .val), .derived (.ramValEvaluation .lt)] ++ tail,
       [.challenge (.ramValEvaluation .final)] ++ tail,
       [.challenge (.ramValEvaluation .val), .derived (.ramValEvaluation .protectionWeight),
        .derived (.ramValEvaluation .eqReadCycle), virt .store .ramValEvaluation,
        comm .inc .ramValEvaluation]]
  aliases :=
    [aliasOf (.virtual .store) .ramValEvaluation .registersValEvaluation,
     aliasOf (.committed .inc) .ramValEvaluation .registersValEvaluation]

/-- Batch `memory.value`. -/
def memoryValue (logT : Nat) : Batch :=
  place "memory.value" [registersValEvaluationMember logT, ramValEvaluationMember logT]

/-! ## Batch `memory.bytecode` -/

/-- `bytecodeReadAddress`: rounds $b$, degree 2. Rust: `BytecodeReadAddressSymbolic`
(`claims/bytecode_read.rs::BytecodeReadAddressSymbolic::rounds`,
`claims/bytecode_read.rs::BytecodeReadAddressSymbolic::degree`,
`claims/bytecode_read.rs::BytecodeReadAddressSymbolic::input_expression`), dimensions
`(log_K_bytecode, configuration)` (`stages/memory/bytecode/bytecode_read.rs::symbolic_with`,
`stages/memory/bytecode/bytecode_read.rs::dimensions`). The output adds one static column term per
variant lane, `LaneLayout::new(configuration).variant` (`claims/bytecode_read.rs::output_value`). -/
def bytecodeReadAddressMember (widths : ChunkWidths) : MemberSpec where
  relation := .bytecodeReadAddress
  rounds := Tables.logKBytecode widths
  degree := 2
  input := expr
    (([(BytecodeChallenge.imm, VirtualPolynomial.imm, RelationId.routerCycleVariant),
        (.fallThroughPC, .fallThroughPC, .routerCycleVariant),
        (.pcPlusImm, .pcPlusImm, .routerCycleVariant),
        (.pc, .pc, .routerCycleVariant),
        (.variant, .variant, .routerCycleVariant),
        (.shiftKind, .shiftKind, .routerCycleShift),
        (.accessKind, .accessKind, .routerCycleMemory),
        (.keyKind, .keyKind, .routerCycleCompare),
        (.branch, .branch, .routerCycleBranch),
        (.rs1Ra, .rs1Ra, .registersReadChecking),
        (.rs2Ra, .rs2Ra, .registersReadChecking),
        (.rdWaRead, .rdWa, .registersReadChecking),
        (.rdWaWrite, .rdWa, .registersValEvaluation),
        (.store, .store, .registersValEvaluation),
        (.next, .nextPC, .routerCycleVariant)].map fun (c, p, r) =>
      [.challenge (.bytecodeReadAddress c), virt p r]) ++
     [[.challenge (.bytecodeReadAddress .entry), .derived (.bytecodeReadAddress .entryPc)],
      [.challenge (.bytecodeReadAddress .next), .derived (.bytecodeReadAddress .finalPc)],
      [.challenge (.bytecodeReadAddress .kappa)]])
  output := expr
    ([virt .bytecodeAddressClaim .bytecodeReadAddress] ::
      (List.range variantLanes).map fun i =>
        [.challenge (.bytecodeReadAddress .kappa), .derived (.bytecodeReadAddress .eqFinal),
          stat (.bytecodeColumn i) .bytecodeReadAddress])

/-- Batch `memory.bytecode`. -/
def memoryBytecode (widths : ChunkWidths) : Batch :=
  place "memory.bytecode" [bytecodeReadAddressMember widths]

/-! ## Batch `reduce.cycles` -/

/-- `bytecodeReadCycle`: rounds $t$, degree $1+m_{\mathrm{bc}}$. Rust:
`BytecodeReadCycleSymbolic` (`claims/bytecode_read.rs::BytecodeReadCycleSymbolic::rounds`,
`claims/bytecode_read.rs::BytecodeReadCycleSymbolic::degree`,
`claims/bytecode_read.rs::BytecodeReadCycleSymbolic::input_expression`,
`claims/bytecode_read.rs::BytecodeReadCycleSymbolic::output_expression`, through the chunk product
and the five weight terms of `output_expression`), dimensions `(log_T, bytecode_ra().len(),
capture())` (`stages/reduce/cycles/bytecode_read_cycle.rs::dimensions`, through the dimensions
tuple). The output has one term per cycle weight, each with the product of the $m_{\mathrm{bc}}$
bytecode chunk openings, and no capture term because `Configuration::capture` is false for every
configuration (`crates/binary-jolt-arith/src/configuration/port.rs::capture`). -/
def bytecodeReadCycleMember (logT : Nat) (widths : ChunkWidths) : MemberSpec where
  relation := .bytecodeReadCycle
  rounds := logT
  degree := 1 + widths.bytecode.length
  input := expr [[virt .bytecodeAddressClaim .bytecodeReadAddress]]
  output := expr
    ([CycleWeight.router, .read, .val, .entry, .next].map fun w =>
      [.derived (.bytecodeReadCycle (.bytecodeFold w)), .derived (.bytecodeReadCycle (.weight w))] ++
        (List.range widths.bytecode.length).map fun c => virt (.bytecodeRaChunk c) .bytecodeReadCycle)

/-- `ramRaProduct`: rounds $t$, degree $1+m_{\mathrm{ram}}$. Rust: `RamRaProductSymbolic`
(`claims/ram/ra_product.rs::rounds`, `claims/ram/ra_product.rs::degree`,
`claims/ram/ra_product.rs::input_expression`), dimensions `(log_T, ram_ra().len())`
(`stages/reduce/cycles/ram_ra_product.rs::symbolic_with`,
`stages/reduce/cycles/ram_ra_product.rs::dimensions`). -/
def ramRaProductMember (logT : Nat) (widths : ChunkWidths) : MemberSpec where
  relation := .ramRaProduct
  rounds := logT
  degree := 1 + widths.ram.length
  input := expr
    [[.challenge (.ramRaProduct .read), virt .ramRa .ramReadChecking],
     [.challenge (.ramRaProduct .val), virt .ramRa .ramValEvaluation]]
  output :=
    let chunks := (List.range widths.ram.length).map fun c => virt (.ramRaChunk c) .ramRaProduct
    expr
      [[.challenge (.ramRaProduct .read), .derived (.ramRaProduct .eqRead)] ++ chunks,
       [.challenge (.ramRaProduct .val), .derived (.ramRaProduct .eqVal)] ++ chunks]

/-- `bitsReduction`: rounds $t$, degree 2. Rust: `BitsReductionSymbolic`
(`claims/bits_reduction.rs::rounds`, `claims/bits_reduction.rs::degree`,
`claims/bits_reduction.rs::input_expression`), dimensions `(log_T, layout.columns())`
(`stages/reduce/cycles/bits_reduction.rs::dimensions`). The output has one term per committed
column. The Lean entry covers the one-sheet RV64I scope, with `Layout.width` $=256$ committed
columns and 256 column terms. Rust's `layout.columns()` gives 512 columns on a two-sheet layout,
which this entry does not model. -/
def bitsReductionMember (logT : Nat) : MemberSpec where
  relation := .bitsReduction
  rounds := logT
  degree := 2
  input := expr
    [[.challenge (.bitsReduction .variantBits), comm .variantBits .routerCycleVariant],
     [.challenge (.bitsReduction .posRa0), comm .posRa0 .routerCycleShift],
     [.challenge (.bitsReduction .posRa1), comm .posRa1 .routerCycleShift],
     [.challenge (.bitsReduction .shouldBranch), comm .shouldBranch .routerCycleBranch],
     [.challenge (.bitsReduction .inc), comm .inc .registersValEvaluation],
     [.challenge (.bitsReduction .posRa0), .derived (.bitsReduction (.posZero 0))],
     [.challenge (.bitsReduction .posRa1), .derived (.bitsReduction (.posZero 1))]]
  output := expr
    ((List.range Layout.width).map fun y =>
      [.derived (.bitsReduction (.columnWeight y)), comm (.column y) .bitsReduction])

/-- `chunkMirror`: rounds $t$, degree 3. Rust: `ChunkMirrorSymbolic`
(`claims/chunk_mirror.rs::rounds`, `claims/chunk_mirror.rs::degree`,
`claims/chunk_mirror.rs::input_expression`), dimensions `(log_T, layout.certified_chunks().count())`
(`stages/reduce/cycles/chunk_mirror.rs::symbolic_with`,
`stages/reduce/cycles/chunk_mirror.rs::dimensions`). The output has one term per chunk of
`Layout::certified_chunks()`, `chunkCount widths` terms. -/
def chunkMirrorMember (logT : Nat) (widths : ChunkWidths) : MemberSpec where
  relation := .chunkMirror
  rounds := logT
  degree := 3
  input := expr [[.derived (.chunkMirror .mirrorInput)]]
  output := expr
    ((List.range (chunkCount widths)).map fun c =>
      [.derived (.chunkMirror .eqCycle), .derived (.chunkMirror (.mirrorWeight c)),
        virt (.mirrorChunk c) .chunkMirror, virt (.mirrorFlip c) .chunkMirror])

/-- Batch `reduce.cycles`. -/
def reduceCycles (logT : Nat) (widths : ChunkWidths) : Batch :=
  place "reduce.cycles"
    [bytecodeReadCycleMember logT widths, ramRaProductMember logT widths, bitsReductionMember logT,
      chunkMirrorMember logT widths]

end Batches

open Batches in
/-- The base-path batches at trace exponent `logT` and chunk widths `widths`, in wire order. -/
def batches (logT : Nat) (widths : ChunkWidths) : List Batch :=
  [spartanOuter logT, routerSlots, routerCycles logT, memoryRead logT widths, memoryValue logT,
    memoryBytecode widths, reduceCycles logT widths]

namespace Batches

variable (logT : Nat) (widths : ChunkWidths)

/-! ## Formulas for every layout -/

/-- The batch names in wire order. -/
theorem names_batches :
    (batches logT widths).map (·.name) =
      ["spartan.outer", "router.slots", "router.cycles", "memory.read", "memory.value",
        "memory.bytecode", "reduce.cycles"] := rfl

/-- The members of the batches are the base path, in order. -/
theorem relations_batches :
    ((batches logT widths).flatMap (·.members)).map (·.relation) = basePath := rfl

/-- `spartan.outer` runs $6+t$ rounds with degree cap 3. -/
theorem rounds_spartanOuter :
    (spartanOuter logT).rounds = 6 + logT ∧ (spartanOuter logT).degree = 3 := by
  simp [spartanOuter, place, maxRounds, maxDegree, spartanOuterMember, laneRowVariables]

/-- The member window of `spartan.outer`. -/
theorem windows_spartanOuter :
    (spartanOuter logT).members.map Member.window = [(.spartanOuter, 6 + logT, 0, 3)] := by
  simp [spartanOuter, place, maxRounds, MemberSpec.place, Member.window, spartanOuterMember,
    laneRowVariables]

/-- `router.slots` runs 17 rounds with degree cap 2. -/
theorem rounds_routerSlots :
    (routerSlots).rounds = 17 ∧ (routerSlots).degree = 2 := ⟨rfl, rfl⟩

/-- The member window of `router.slots`. -/
theorem windows_routerSlots :
    (routerSlots).members.map Member.window = [(.routerShort, 17, 0, 2)] := rfl

/-- `router.cycles` runs $t$ rounds with degree cap 5. -/
theorem rounds_routerCycles :
    (routerCycles logT).rounds = logT ∧ (routerCycles logT).degree = 5 := by
  simp [routerCycles, place, maxRounds, maxDegree, routerCycleVariantMember,
    routerCycleShiftMember, routerCycleMemoryMember, routerCycleCompareMember,
    routerCycleBranchMember]

/-- The member windows of `router.cycles`. -/
theorem windows_routerCycles :
    (routerCycles logT).members.map Member.window =
      [(.routerCycleVariant, logT, 0, 3), (.routerCycleShift, logT, 0, 5),
        (.routerCycleMemory, logT, 0, 4), (.routerCycleCompare, logT, 0, 5),
        (.routerCycleBranch, logT, 0, 4)] := by
  simp [routerCycles, place, maxRounds, MemberSpec.place, Member.window, routerCycleVariantMember,
    routerCycleShiftMember, routerCycleMemoryMember, routerCycleCompareMember,
    routerCycleBranchMember]

/-- `memory.read` runs $a+t$ rounds with degree cap 3. The hypothesis $a\ge5$ is the lower bound
the theorem needs: `registersReadChecking` runs $5+t$ rounds, and at $a=4$ the batch already runs
$5+t$ rounds instead of $a+t$. -/
theorem rounds_memoryRead (h : 5 ≤ Tables.logKRam widths) :
    (memoryRead logT widths).rounds = Tables.logKRam widths + logT ∧
    (memoryRead logT widths).degree = 3 := by
  simp [memoryRead, place, maxRounds, maxDegree, registersReadCheckingMember,
    ramReadCheckingMember, ramOutputCheckMember, registerBits]
  omega

/-- The member windows of `memory.read`, for $a\ge5$: `registersReadChecking` starts at round
$a-5$. -/
theorem windows_memoryRead (h : 5 ≤ Tables.logKRam widths) :
    (memoryRead logT widths).members.map Member.window =
      [(.registersReadChecking, 5 + logT, Tables.logKRam widths - 5, 3),
        (.ramReadChecking, Tables.logKRam widths + logT, 0, 3),
        (.ramOutputCheck, Tables.logKRam widths, 0, 3)] := by
  simp [memoryRead, place, maxRounds, MemberSpec.place, Member.window, registersReadCheckingMember,
    ramReadCheckingMember, ramOutputCheckMember, registerBits]
  omega

/-- `memory.value` runs $t$ rounds with degree cap 4. -/
theorem rounds_memoryValue :
    (memoryValue logT).rounds = logT ∧ (memoryValue logT).degree = 4 := by
  simp [memoryValue, place, maxRounds, maxDegree, registersValEvaluationMember,
    ramValEvaluationMember]

/-- The member windows of `memory.value`. -/
theorem windows_memoryValue :
    (memoryValue logT).members.map Member.window =
      [(.registersValEvaluation, logT, 0, 4), (.ramValEvaluation, logT, 0, 4)] := by
  simp [memoryValue, place, maxRounds, MemberSpec.place, Member.window, registersValEvaluationMember,
    ramValEvaluationMember]

/-- `memory.bytecode` runs $b$ rounds with degree cap 2. -/
theorem rounds_memoryBytecode :
    (memoryBytecode widths).rounds = Tables.logKBytecode widths ∧
    (memoryBytecode widths).degree = 2 := by
  simp [memoryBytecode, place, maxRounds, maxDegree, bytecodeReadAddressMember]

/-- The member window of `memory.bytecode`. -/
theorem windows_memoryBytecode :
    (memoryBytecode widths).members.map Member.window =
      [(.bytecodeReadAddress, Tables.logKBytecode widths, 0, 2)] := by
  simp [memoryBytecode, place, maxRounds, MemberSpec.place, Member.window, bytecodeReadAddressMember]

/-- `reduce.cycles` runs $t$ rounds with degree cap
$\max(3,1+m_{\mathrm{bc}},1+m_{\mathrm{ram}})$. -/
theorem rounds_reduceCycles :
    (reduceCycles logT widths).rounds = logT ∧
      (reduceCycles logT widths).degree = max 3 (max (1 + widths.bytecode.length) (1 + widths.ram.length)) := by
  simp only [reduceCycles, place, maxRounds, maxDegree, bytecodeReadCycleMember,
    ramRaProductMember, bitsReductionMember, chunkMirrorMember]
  omega

/-- The member windows of `reduce.cycles`. -/
theorem windows_reduceCycles :
    (reduceCycles logT widths).members.map Member.window =
      [(.bytecodeReadCycle, logT, 0, 1 + widths.bytecode.length),
        (.ramRaProduct, logT, 0, 1 + widths.ram.length), (.bitsReduction, logT, 0, 2),
        (.chunkMirror, logT, 0, 3)] := by
  simp [reduceCycles, place, maxRounds, MemberSpec.place, Member.window, bytecodeReadCycleMember,
    ramRaProductMember, bitsReductionMember, chunkMirrorMember]

/-- Every batch is `place` of its members. -/
theorem mem_batches {b : Batch} (hb : b ∈ batches logT widths) :
    ∃ (name : String) (specs : List MemberSpec), b = place name specs ∧
      ∀ s ∈ specs, s.relation ≠ .ramOutputCheck → s.alignment = .tail := by
  simp only [batches, List.mem_cons, List.not_mem_nil, or_false] at hb
  rcases hb with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    exact ⟨_, _, rfl, by simp [spartanOuterMember, routerShortMember, routerCycleVariantMember,
      routerCycleShiftMember, routerCycleMemoryMember, routerCycleCompareMember,
      routerCycleBranchMember, registersReadCheckingMember, ramReadCheckingMember,
      ramOutputCheckMember, registersValEvaluationMember, ramValEvaluationMember,
      bytecodeReadAddressMember, bytecodeReadCycleMember, ramRaProductMember,
      bitsReductionMember, chunkMirrorMember]⟩

/-- Every member window lies inside its batch: offset plus rounds is at most the batch rounds. -/
theorem batches_fit :
    ∀ b ∈ batches logT widths, ∀ m ∈ b.members, m.offset + m.rounds ≤ b.rounds := by
  intro b hb
  obtain ⟨name, specs, rfl, -⟩ := mem_batches logT widths hb
  exact place_fits name specs

/-- Every member other than `ramOutputCheck` ends at the last round of its batch: offset plus
rounds equals the batch rounds. -/
theorem batches_tail :
    ∀ b ∈ batches logT widths, ∀ m ∈ b.members, m.relation ≠ .ramOutputCheck →
      m.offset + m.rounds = b.rounds := by
  intro b hb m hm hrel
  obtain ⟨name, specs, rfl, htail⟩ := mem_batches logT widths hb
  simp only [place, List.mem_map] at hm ⊢
  obtain ⟨s, hs, rfl⟩ := hm
  exact place_tail hs (htail s hs hrel)

end Batches

end BinaryJoltQed.Protocol
