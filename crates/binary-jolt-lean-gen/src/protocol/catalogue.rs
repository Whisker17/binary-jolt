//! The router, weight, relation and polynomial id enums of `binary-jolt-verifier/src/ids.rs`,
//! each listed by an exhaustive `match` with its docstrings and base-path scopes.
//!
//! Docstrings give the symbol of each id in the constraint equations. A scope says whether the
//! base path uses the constructor, and `ids::check_scopes` compares the scopes with the ids that
//! the base-path members use.

use binary_jolt_verifier::ids::{
    CommittedPolynomial, CycleWeight, PolynomialId, RelationId, Router, StaticPolynomial,
    VirtualPolynomial,
};

use super::id_enum::id_enum;

id_enum!(router, Router, r"The five routers of the routed witness, in `Router::index` order.", {
    Variant => Base, "", r"The Variant router: sources $D_n$, $\mathrm{VariantBits}$ and the constant, selector $\mathrm{Variant}$.";
    Shift => Base, "", r"The Shift router: source $\mathrm{Rs2}$, selector $\mathrm{Pos}_0\mathrm{Pos}_1\mathrm{ShiftKind}$.";
    Memory => Base, "", r"The Memory router: sources $\mathrm{RamRead}$ and $\mathrm{RdPre}$, selector $\mathrm{Pos}_0\mathrm{AccessKind}$.";
    Compare => Base, "", r"The Compare router: sources $\mathrm{Rs1}$, $\mathrm{Rs2}$, $\mathrm{Imm}$ and the word 1, selector $\mathrm{Pos}_0\mathrm{Pos}_1\mathrm{KeyKind}$.";
    Branch => Base, "", r"The Branch router: sources $\mathrm{FT}$ and $\mathrm{PCImm}$, selector $\mathrm{Branch}\cdot\mathrm{SB}$.";
});

id_enum!(cycle_weight, CycleWeight, r"The five cycle-weight groups $e$ of the bytecode lookup.", {
    Router => Base, "", r"$E_{\rm router}(j)=\mathrm{eq}(r_3,j)$, the weight of the nine router fields.";
    Read => Base, "", r"$E_{\rm read}(j)=\mathrm{eq}(r_4,j)$, the weight of the three register address claims of batch `memory.read`.";
    Val => Base, "", r"$E_{\rm value}(j)=\mathrm{eq}(r_5,j)$, the weight of $\mathrm{RdWa}$ and $\mathrm{Store}$ from batch `memory.value`.";
    Entry => Base, "", r"$E_{\rm entry}(j)=\mathrm{eq}(0,j)$, the weight of the entry PC term.";
    Next => Base, "", r"$E_{\rm next}(j)=\mathrm{next}(r_3,j)$, the weight of the successor term.";
});

id_enum!(relation_id, RelationId, r"The sum-check relations. A base-path member is one of the 17 members of the seven batches; the others belong to committed-program mode or add-ons.", {
    SpartanOuter => Base, "", r"The lane zero-check, the only member of batch `spartan.outer`.";
    RouterShort => Base, "", r"The slot sum over the five route weights, the only member of batch `router.slots`.";
    RouterCycleVariant => Base, "", r"The Variant member of batch `router.cycles`: the term $\gamma_{\rm Variant}S_{\rm Variant}J_{\rm Variant}$, with source factor $S_{\rm Variant}$ and selector factor $J_{\rm Variant}$.";
    RouterCycleShift => Base, "", r"The Shift member of batch `router.cycles`.";
    RouterCycleMemory => Base, "", r"The Memory member of batch `router.cycles`.";
    RouterCycleCompare => Base, "", r"The Compare member of batch `router.cycles`.";
    RouterCycleBranch => Base, "", r"The Branch member of batch `router.cycles`.";
    RegistersReadChecking => Base, "", r"Register read checking, a member of batch `memory.read`.";
    RamReadChecking => Base, "", r"RAM read checking, a member of batch `memory.read`.";
    RamOutputCheck => Base, "", r"The final I/O check, a member of batch `memory.read`.";
    RegistersValEvaluation => Base, "", r"The register history, a member of batch `memory.value`.";
    RamValEvaluation => Base, "", r"The RAM history, a member of batch `memory.value`.";
    BytecodeReadAddress => Base, "", r"The bytecode address member, the only member of batch `memory.bytecode`.";
    BytecodeReadCycle => Base, "", r"The bytecode cycle member, a member of batch `reduce.cycles`.";
    RamRaProduct => Base, "", r"The RAM address product, a member of batch `reduce.cycles`.";
    BitsReduction => Base, "", r"The committed-functional reduction, a member of batch `reduce.cycles`.";
    ImageInitEval => Outside, "", r"Batch `memory.image` of committed-program mode. On the base path it is not a member: the verifier computes the image evaluation that names this relation from the public image.";
    LinkCycleInc => Outside, "", r"The shared $\mathrm{Inc}$ link of the precompile families, reduced by `BitsReduction`; present only with an add-on.";
    LinkCycleGf => Outside, "", r"The link member of the register-pair family in batch `router.cycles`; present only with an add-on.";
    LinkCycleCl => Outside, "", r"Tag 24 is reserved for the retired Zbc link. The virtual operand gather uses no such member.";
    LinkCycleKeccak => Outside, "", r"The link member of the Keccak family in batch `router.cycles`; present only with an add-on.";
    ChunkMirror => Base, "", r"The mirror one-hot test, a member of batch `reduce.cycles`.";
    BitzBridge => Outside, "", r"The BitZ bridge's reads at the native cycle point; used only by the BitZ integer path.";
    RegistersReadReflected => Outside, "", r"Reflected register reads and the Pair selector at the register read terminal.";
    RegistersValReflected => Outside, "", r"The reflected destination selector and the high increment at the register history terminal.";
});

id_enum!(committed_polynomial, CommittedPolynomial, r"Functionals of the committed bit table $\mathrm{Bits}$.", {
    VariantBits => Base, "", r"$\mathrm{VariantBits}(z,j)=\sum_{y<\mathrm{end}}\mathrm{eq}(z,512+y)\mathrm{Bits}(y,j)$, with $\mathrm{end}$ = `Tables.variantEnd widths`, the column after the last RAM chunk.";
    PosRa0 => Base, "", r"$\mathrm{Pos}_0(u,j)$, the affine evaluation $A_c$ of the first position chunk.";
    PosRa1 => Base, "", r"$\mathrm{Pos}_1(u,j)$, the affine evaluation $A_c$ of the second position chunk.";
    ShouldBranch => Base, "", r"$\mathrm{SB}(j)=\mathrm{Bits}(64,j)$.";
    Inc => Base, "", r"$\mathrm{Inc}(p,j)=\sum_{y<64}\mathrm{eq}(p,y)\mathrm{Bits}(y,j)$.";
    Column(0) => Base, "(i : Nat)", r"$\mathrm{Bits}(i,r_6)$, column $i$ of the committed row `claimedRow` at the terminal cycle point.";
    BridgeColumns => Outside, "", r"The BitZ bridge's combination of bit-table columns at $r_3$; used only by the BitZ integer path.";
});

id_enum!(virtual_polynomial, VirtualPolynomial, r"Virtual tables: replay, routing, image, lane and link functionals.", {
    Az => Base, "", r"$A(\rho_1,r_1)$, the lane factor $A$.";
    Bz => Base, "", r"$B'(\rho_1,r_1)$, the lane factor $B'$.";
    Cz => Base, "", r"$C''(\rho_1,r_1)$, the lane factor $C''$.";
    RouterFold(Router::Variant) => Base, "(r : Router)", r"$\mathrm{Fold}_r(x)$, the slot fold of router `r`.";
    Rs1Value => Base, "", r"$\mathrm{Rs1}(p,j)$, the first register read.";
    Rs2Value => Base, "", r"$\mathrm{Rs2}(p,j)$, the second register read.";
    RdPreValue => Base, "", r"$\mathrm{RdPre}(p,j)$, the destination value before the cycle.";
    RamReadValue => Base, "", r"$\mathrm{RamRead}(p,j)$, the RAM read word.";
    NextPC => Base, "", r"$\mathrm{NextPC}(p,j)$, the next fetched PC or the final PC.";
    PC => Base, "", r"The fetched field $\mathrm{PC}$.";
    Imm => Base, "", r"The fetched field $\mathrm{Imm}$.";
    FallThroughPC => Base, "", r"The fetched field $\mathrm{FT}$.";
    PCPlusImm => Base, "", r"The fetched field $\mathrm{PCImm}$.";
    Variant => Base, "", r"The fetched field $\mathrm{Variant}$, the dense variant selector.";
    ShiftKind => Base, "", r"The fetched field $\mathrm{ShiftKind}$.";
    AccessKind => Base, "", r"The fetched field $\mathrm{AccessKind}$.";
    KeyKind => Base, "", r"The fetched field $\mathrm{KeyKind}$.";
    Branch => Base, "", r"The fetched field $\mathrm{Branch}$, the conditional-branch flag.";
    Store => Base, "", r"The fetched field $\mathrm{Store}$, the store flag.";
    Rs1Ra => Base, "", r"The fetched field $\mathrm{Rs1Ra}$, the first register indicator.";
    Rs2Ra => Base, "", r"The fetched field $\mathrm{Rs2Ra}$, the second register indicator.";
    RdWa => Base, "", r"The fetched field $\mathrm{RdWa}$, the destination register indicator.";
    RegistersVal => Base, "", r"$\mathrm{RegVal}(k,p,j)$, the register state.";
    RamVal => Base, "", r"The RAM history with protection, $\mathrm{RamVal}(k,p,j)+\gamma C(k)\,\mathrm{Store}(j)\,\mathrm{Inc}(p,j)$, where $C$ marks protected words.";
    RamFinal => Base, "", r"$\mathrm{RamFinal}(k,p)$, the final RAM state.";
    RamRa => Base, "", r"$\mathrm{RamRa}(k,j)$, the product of the RAM chunk evaluations.";
    BytecodeAddressClaim => Base, "", r"$z_{\rm bc}$, the address claim of batch `memory.bytecode` that batch `reduce.cycles` reduces.";
    BytecodeRaChunk(0) => Base, "(i : Nat)", r"$A_c(a_{\rm bc}^{(c)},r_6)$ for bytecode chunk $c=i$, an affine projection of the committed row.";
    RamRaChunk(0) => Base, "(i : Nat)", r"$A_c(a_{\rm ram}^{(c)},r_6)$ for RAM chunk $c=i$, an affine projection of the committed row.";
    RamInitialImage => Base, "", r"The program-image part of $M_0(a_{\rm ram},p)$, the initial RAM of batch `memory.value`; `ramInitialInput` is the rest. On the base path the verifier computes it from the public image; committed-program mode proves it in `memory.image`.";
    Exit => Outside, "", r"The static exit indicator; present only on expansion rows, which an add-on brings.";
    Capture => Outside, "", r"The combined delayed capture-source lift; present only when `Configuration::capture` holds, which is false for every configuration (the retired capture convention).";
    RamAddress => Outside, "", r"The normalized RAM address lifted at the bit point; present only when `Configuration::capture` holds, which is false for every configuration (the retired capture convention).";
    Advice => Outside, "", r"The `ADVICE` selector lane. `Configuration::adv` enables it with M, Zbc, Xgf128, Xkeccak or Xbigint.";
    LinkWeight(0) => Outside, "(i : Nat)", r"A precompile family's link weight $W_b$ in basis `i`; add-ons only.";
    LinkCount => Outside, "", r"A precompile family's record count; add-ons only.";
    LinkTable => Outside, "", r"A precompile family's link value, the record table's form; add-ons only.";
    Tag => Outside, "", r"The sixteen-bit lane tag of the precompile consumers; add-ons only.";
    MirrorChunk(0) => Base, "(i : Nat)", r"$A_c(m_c,r_6)$ for chunk $c=i$, the factor $\mathrm{chunk}_c(m_c;\mathit{claimedRow})$ of the mirror terminal.";
    MirrorFlip(0) => Base, "(i : Nat)", r"$A_c(1+m_c,r_6)$ for chunk $c=i$, the factor $\mathrm{chunk}_c(1+m_c;\mathit{claimedRow})$ of the mirror terminal.";
    RamPortRa(0) => Outside, "(i : Nat)", r"$\mathrm{RA}_P(a_{\rm ram},r_4)$ of reading port family `i`; ports only.";
    RamPortWa(0) => Outside, "(i : Nat)", r"$\mathrm{WA}_P(a_{\rm ram},b,r)$ of writing port family `i`; ports only.";
    StraddleCount(0) => Outside, "(i : Nat)", r"The cycle count of straddle records of family `i`.";
    Rs1HiValue => Outside, "", r"The high half of the first Xgf128 operand.";
    Rs2HiValue => Outside, "", r"The high half of the second Xgf128 operand.";
    RdHiPreValue => Outside, "", r"The high half of the Xgf128 destination before the cycle.";
});

id_enum!(polynomial_id, PolynomialId, r"The class of an opened polynomial: committed, virtual or static.", {
    Committed(CommittedPolynomial::VariantBits) => Base, "(p : CommittedPolynomial)", r"A functional of the committed table.";
    Virtual(VirtualPolynomial::Az) => Base, "(p : VirtualPolynomial)", r"A virtual table.";
    Static(StaticPolynomial::BytecodeColumn(0)) => Base, "(p : StaticPolynomial)", r"A column of the public static table.";
});

id_enum!(static_polynomial, StaticPolynomial, r"Column evaluations on the two faces of the public static table.", {
    BytecodeColumn(0) => Base, "(i : Nat)", r"Column $i$ of the packed public bytecode table evaluated at $a_{\rm bc}$.";
    ImageColumn(0) => Outside, "(i : Nat)", r"Column $i$ of the public image face; committed-program mode only.";
});
