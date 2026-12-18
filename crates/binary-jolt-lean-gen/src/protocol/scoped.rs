//! The relation-scoped derived and challenge id enums of `binary-jolt-verifier/src/ids.rs` and
//! `ids/{router_short,bytecode_address,chunk_reads}.rs`, each listed by an exhaustive `match`
//! with its docstrings and base-path scopes.
//!
//! Docstrings give the symbol of each id in the constraint equations. A scope says whether the
//! base path uses the constructor, and `ids::check_scopes` compares the scopes with the ids that
//! the base-path members use.

use binary_jolt_verifier::ids::{
    BitsReductionChallenge, BitsReductionDerived, BytecodeAddressDerived, BytecodeChallenge,
    BytecodeCycleDerived, ChallengeId, ChunkMirrorDerived, CycleWeight, DerivedId,
    ImageInitDerived, LinkChallenge, LinkDerived, OuterDerived, OutputCheckDerived, RamRaChallenge,
    RamRaProductDerived, RamValChallenge, RamValEvaluationDerived, ReadCheckingDerived,
    RegistersReadChallenge, RegistersValChallenge, Router, RouterCycleDerived,
    RouterShortChallenge, RouterShortDerived, ValEvaluationDerived,
};

use super::id_enum::id_enum;

id_enum!(outer_derived, OuterDerived, r"Derived terms of `SpartanOuter` (batch `spartan.outer`).", {
    EqTau => Base, "", r"$\mathrm{eq}(\tau,(\rho_1,r_1))$, the lane equality weight at the terminal point of `spartan.outer`.";
});

id_enum!(router_short_derived, RouterShortDerived, r"Derived terms of `RouterShort` (batch `router.slots`).", {
    RouteWeight(Router::Variant) => Base, "(r : Router)", r"$W_r(x)$, the public route weight of router `r` at the slot point.";
    ControlOne => Base, "", r"$\theta^4\mathrm{eq}(\rho_1,1)$, the public offset of the constant column 1.";
});

id_enum!(router_cycle_derived, RouterCycleDerived, r"Derived terms of the five `RouterCycle` members (batch `router.cycles`).", {
    EqCycle => Base, "", r"$\mathrm{eq}(r_1,r_3)$, the cycle equality weight of the `RouterCycle` members.";
    WordWeight(0) => Base, "(i : Nat)", r"The public weight of source word `i` in the source factor $S_r$ at the slot point.";
    OneWeight => Base, "", r"The public weight of the constant source in the source factor $S_r$.";
    CountWeight(0) => Outside, "(i : Nat)", r"The source weight of the straddle count of family `i`.";
});

id_enum!(read_checking_derived, ReadCheckingDerived, r"Derived terms of `RegistersReadChecking` and `RamReadChecking` (batch `memory.read`).", {
    EqCycle => Base, "", r"$\mathrm{eq}(r_3,r_4)$, the cycle equality weight of the two read-checking members.";
    Rs1Domain => Outside, "", r"The zero extension of the architectural first-source selector in the retired hidden-register path. Every epoch-2 mask has `hid` false, and the register-read expression uses a factor of 1.";
    PortTargets => Outside, "", r"The weighted sum of virtual RAM read claims for the occupied ports.";
    PortProtect => Outside, "", r"The protected port-write weight; ports only.";
});

id_enum!(output_check_derived, OutputCheckDerived, r"Derived terms of `RamOutputCheck` (batch `memory.read`).", {
    EqTau => Base, "", r"$\mathrm{eq}(\tau_{\rm out},a_{\rm ram})$, the output equality weight.";
    IoMask => Base, "", r"$\mathrm{IoMask}(a_{\rm ram})$, the public I/O mask.";
    ValIo => Base, "", r"$\mathrm{ValIo}(a_{\rm ram},p)$, the public I/O words.";
});

id_enum!(val_evaluation_derived, ValEvaluationDerived, r"Derived terms of `RegistersValEvaluation` (batch `memory.value`).", {
    Lt => Base, "", r"$\mathrm{lt}(r_5,r_4)$, the order weight of the register history.";
    RegistersInitial => Base, "", r"The registers before the first cycle, the initial endpoint of both register identities; zero in Single mode, where the register genesis term is zero.";
    RegistersFinal => Base, "", r"The registers after the last cycle, the final endpoint of the final register identity; public for an outgoing continuation and zero in Single mode.";
});

id_enum!(ram_val_evaluation_derived, RamValEvaluationDerived, r"Derived terms of `RamValEvaluation` (batch `memory.value`).", {
    Lt => Base, "", r"$\mathrm{lt}(r_5,r_4)$, the order weight of the RAM history.";
    RamInitialInput => Base, "", r"The input-word part of $M_0(a_{\rm ram},p)$, the public initial RAM; `ramInitialImage` is the rest.";
    RamInitialSnapshot => Outside, "", r"The initial RAM of a chunk with an incoming continuation, the incoming snapshot after zero extension.";
    RamFinalSnapshot => Outside, "", r"The final RAM of a chunk with an outgoing continuation, the outgoing snapshot after zero extension.";
    ProtectionWeight => Base, "", r"$\gamma\,C(a_{\rm ram})$, the protection coefficient of batch `memory.read` times the extension of the protected-word mask at the RAM point.";
    EqReadCycle => Base, "", r"$\mathrm{eq}(r_4,r_5)$, the weight of the protected-store term.";
});

id_enum!(bytecode_address_derived, BytecodeAddressDerived, r"Derived terms of `BytecodeReadAddress` (batch `memory.bytecode`).", {
    EntryPc => Base, "", r"$\mathrm{lift}(\mathrm{entry},p)$, the claimed value of the entry term.";
    FinalPc => Base, "", r"$\mathrm{eq}(r_3,T-1)\mathrm{lift}(\mathrm{final},p)$, the final-PC part of the successor term.";
    EqFinal => Base, "", r"$\mathrm{eq}(f,a_{\rm bc})$, the weight of the $\kappa$ membership term at the final index $f$.";
    HaltCoefficient(1) => Outside, "(i : Nat)", r"A coefficient of the $H_\Pi$ halt encoding; committed-program mode only.";
    StraddleFold => Outside, "", r"The straddle consumer's folded bytecode weight; Zicclsm only.";
});

id_enum!(bytecode_cycle_derived, BytecodeCycleDerived, r"Derived terms of `BytecodeReadCycle` (batch `reduce.cycles`).", {
    BytecodeFold(CycleWeight::Router) => Base, "(w : CycleWeight)", r"$h_e=H_e(a_{\rm bc})$, the public bytecode weight of group `w`.";
    Weight(CycleWeight::Router) => Base, "(w : CycleWeight)", r"$E_e(r_6)$, the cycle weight of group `w` at the terminal cycle point.";
    CaptureFold => Outside, "", r"The capture consumer's folded bytecode weight; present only when `Configuration::capture` holds, which is false for every configuration (the retired capture convention).";
    CaptureWeight => Outside, "", r"The cycle weight of the fall-through capture; present only when `Configuration::capture` holds, which is false for every configuration (the retired capture convention).";
    AddressFold => Outside, "", r"The address capture's folded weight; present only when `Configuration::capture` holds, which is false for every configuration (the retired capture convention).";
    AddressWeight => Outside, "", r"The cycle weight of the address capture; present only when `Configuration::capture` holds, which is false for every configuration (the retired capture convention).";
});

id_enum!(ram_ra_product_derived, RamRaProductDerived, r"Derived terms of `RamRaProduct` (batch `reduce.cycles`).", {
    EqRead => Base, "", r"$\mathrm{eq}(r_4,r_6)$, the read cycle weight.";
    EqVal => Base, "", r"$\mathrm{eq}(r_5,r_6)$, the value cycle weight.";
});

id_enum!(bits_reduction_derived, BitsReductionDerived, r"Derived terms of `BitsReduction` (batch `reduce.cycles`).", {
    PosZero(0) => Base, "(i : Nat)", r"$\mathrm{eq}(p_i,0)$, the public offset $k_u$ of position chunk `i`.";
    ColumnWeight(0) => Base, "(i : Nat)", r"$\sum_u\delta_u\mathrm{eq}(t_u,r_6)l_u(i)$, the public weight of committed column `i`.";
    StraddleColumns => Outside, "", r"The straddle columns' weight; Zicclsm only.";
});

id_enum!(image_init_derived, ImageInitDerived, r"Derived terms of `ImageInitEval`; committed-program mode only.", {
    ShiftEq => Outside, "", r"The image carry equality weight; committed-program mode only.";
    WordWeight(0) => Outside, "(i : Nat)", r"The word weight of image column `i`; committed-program mode only.";
});

id_enum!(chunk_mirror_derived, ChunkMirrorDerived, r"Derived terms of `ChunkMirror` (batch `reduce.cycles`).", {
    MirrorInput => Base, "", r"$s_M=\sum_c\mu_c\pi_{k_c}(m_c)$, the mirror input claim.";
    EqCycle => Base, "", r"$\mathrm{eq}(r_3,r_6)$, the mirror cycle weight.";
    MirrorWeight(0) => Base, "(i : Nat)", r"$\mu_c$, the mirror coefficient of chunk $c=i$.";
});

id_enum!(link_derived, LinkDerived, r"Public link factors of a binary precompile family; add-ons only.", {
    Code(0) => Outside, "(i : Nat)", r"The bit polynomial of advice-code flavour `i` at the link's word-bit point; add-ons only.";
});

id_enum!(derived_id, DerivedId, r"Public derived terms, each scoped to the relation that uses it.", {
    SpartanOuter(OuterDerived::EqTau) => Base, "(d : OuterDerived)", r"A derived term of `SpartanOuter`.";
    RouterShort(RouterShortDerived::ControlOne) => Base, "(d : RouterShortDerived)", r"A derived term of `RouterShort`.";
    RouterCycle(Router::Variant, RouterCycleDerived::EqCycle) => Base, "(r : Router) (d : RouterCycleDerived)", r"A derived term of the `RouterCycle` member of router `r`.";
    RegistersReadChecking(ReadCheckingDerived::EqCycle) => Base, "(d : ReadCheckingDerived)", r"A derived term of `RegistersReadChecking`.";
    RamReadChecking(ReadCheckingDerived::EqCycle) => Base, "(d : ReadCheckingDerived)", r"A derived term of `RamReadChecking`.";
    RamOutputCheck(OutputCheckDerived::EqTau) => Base, "(d : OutputCheckDerived)", r"A derived term of `RamOutputCheck`.";
    RegistersValEvaluation(ValEvaluationDerived::Lt) => Base, "(d : ValEvaluationDerived)", r"A derived term of `RegistersValEvaluation`.";
    RamValEvaluation(RamValEvaluationDerived::Lt) => Base, "(d : RamValEvaluationDerived)", r"A derived term of `RamValEvaluation`.";
    BytecodeReadAddress(BytecodeAddressDerived::EntryPc) => Base, "(d : BytecodeAddressDerived)", r"A derived term of `BytecodeReadAddress`.";
    BytecodeReadCycle(BytecodeCycleDerived::CaptureFold) => Base, "(d : BytecodeCycleDerived)", r"A derived term of `BytecodeReadCycle`.";
    RamRaProduct(RamRaProductDerived::EqRead) => Base, "(d : RamRaProductDerived)", r"A derived term of `RamRaProduct`.";
    BitsReduction(BitsReductionDerived::PosZero(0)) => Base, "(d : BitsReductionDerived)", r"A derived term of `BitsReduction`.";
    ImageInitEval(ImageInitDerived::ShiftEq) => Outside, "(d : ImageInitDerived)", r"A derived term of `ImageInitEval`; committed-program mode only.";
    ChunkMirror(ChunkMirrorDerived::EqCycle) => Base, "(d : ChunkMirrorDerived)", r"A derived term of `ChunkMirror`.";
    LinkCycleGf(LinkDerived::Code(0)) => Outside, "(d : LinkDerived)", r"A derived term of `LinkCycleGf`; add-ons only.";
    LinkCycleCl(LinkDerived::Code(0)) => Outside, "(d : LinkDerived)", r"A derived term of `LinkCycleCl`; add-ons only.";
});

id_enum!(router_short_challenge, RouterShortChallenge, r"Challenges of `RouterShort` (batch `router.slots`).", {
    LaneA => Base, "", r"$c_A$, the coefficient of the lane claim $v_A$.";
    LaneB => Base, "", r"$c_B$, the coefficient of the lane claim $v_B$.";
});

id_enum!(registers_read_challenge, RegistersReadChallenge, r"Challenges of `RegistersReadChecking` (batch `memory.read`).", {
    Rs1 => Base, "", r"$\gamma_1$, the coefficient of $\mathrm{Rs1}$ and $\mathrm{Rs1Ra}$.";
    Rs2 => Base, "", r"$\gamma_2$, the coefficient of $\mathrm{Rs2}$ and $\mathrm{Rs2Ra}$.";
    Rd => Base, "", r"$\gamma_3$, the coefficient of $\mathrm{RdPre}$ and $\mathrm{RdWa}$.";
    Rs1Hi => Outside, "", r"The coefficient of the first reflected operand.";
    Rs2Hi => Outside, "", r"The coefficient of the second reflected operand.";
    RdHi => Outside, "", r"The coefficient of the reflected destination pre-value.";
});

id_enum!(ram_val_challenge, RamValChallenge, r"Challenges of `RamValEvaluation` (batch `memory.value`).", {
    Val => Base, "", r"$\gamma_V$, the coefficient of the current RAM state.";
    Final => Base, "", r"$\gamma_F$, the coefficient of the final RAM state.";
});

id_enum!(registers_val_challenge, RegistersValChallenge, r"Register boundary coefficients of `RegistersValEvaluation` (batch `memory.value`).", {
    Val => Base, "", r"The coefficient of the register history; the constant 1 in Single mode.";
    Final => Base, "", r"The coefficient of the final register state; the constant 0 in Single mode.";
});

id_enum!(bytecode_challenge, BytecodeChallenge, r"Challenges of `BytecodeReadAddress` (batch `memory.bytecode`): the sixteen term coefficients $\gamma_u$ and $\kappa$.", {
    Imm => Base, "", r"$\gamma_{\rm Imm}$.";
    FallThroughPC => Base, "", r"$\gamma_{\rm FT}$.";
    PCPlusImm => Base, "", r"$\gamma_{\rm PCImm}$.";
    PC => Base, "", r"$\gamma_{\rm PC}$.";
    Variant => Base, "", r"$\gamma_{\rm Variant}$.";
    ShiftKind => Base, "", r"$\gamma_{\rm Shift}$.";
    AccessKind => Base, "", r"$\gamma_{\rm Access}$.";
    KeyKind => Base, "", r"$\gamma_{\rm Key}$.";
    Branch => Base, "", r"$\gamma_{\rm Branch}$.";
    Rs1Ra => Base, "", r"$\gamma_{\rm Rs1Ra}$.";
    Rs2Ra => Base, "", r"$\gamma_{\rm Rs2Ra}$.";
    RdWaRead => Base, "", r"$\gamma_{\rm RdRead}$.";
    RdWaWrite => Base, "", r"$\gamma_{\rm RdWrite}$.";
    Store => Base, "", r"$\gamma_{\rm Store}$.";
    Entry => Base, "", r"$\gamma_{\rm Entry}$.";
    Next => Base, "", r"$\gamma_{\rm Next}$.";
    Kappa => Base, "", r"$\kappa$, the coefficient of the final-index membership term.";
    Consumer(17) => Outside, "(i : Nat)", r"The coefficient of the consumer claim with tag `i`; present only with add-on lanes.";
    Capture => Outside, "", r"The coefficient of the capture consumer; present only when `Configuration::capture` holds, which is false for every configuration (the retired capture convention).";
});

id_enum!(ram_ra_challenge, RamRaChallenge, r"Challenges of `RamRaProduct` (batch `reduce.cycles`).", {
    Read => Base, "", r"$\gamma_4$, the coefficient of the read address claim.";
    Val => Base, "", r"$\gamma_5$, the coefficient of the value address claim.";
});

id_enum!(bits_reduction_challenge, BitsReductionChallenge, r"Challenges of `BitsReduction` (batch `reduce.cycles`): the coefficients $\delta_u$.", {
    VariantBits => Base, "", r"$\delta_{\rm Variant}$.";
    PosRa0 => Base, "", r"$\delta_{\mathrm{Pos}_0}$.";
    PosRa1 => Base, "", r"$\delta_{\mathrm{Pos}_1}$.";
    ShouldBranch => Base, "", r"$\delta_{\rm SB}$.";
    Inc => Base, "", r"$\delta_{\rm Inc}$.";
    IncLink => Outside, "", r"The coefficient of the shared link increment; add-ons only.";
    Bridge => Outside, "", r"The coefficient of the BitZ bridge columns; the BitZ integer path only.";
});

id_enum!(link_challenge, LinkChallenge, r"Link coefficients of a binary precompile family; add-ons only.", {
    Rs1 => Outside, "", r"$\alpha_1$, the weight of $\mathrm{Rs1}$; add-ons only.";
    Rs2 => Outside, "", r"$\alpha_2$, the weight of $\mathrm{Rs2}$; add-ons only.";
    Out => Outside, "", r"$\alpha_3$, the weight of $\mathrm{RdPre}+\mathrm{Inc}$; add-ons only.";
    Lane => Outside, "", r"$\alpha_{\rm lane}$, the weight of the advice lane; add-ons only.";
    Code => Outside, "", r"$\alpha_{\rm code}$, the weight of the advice-code check; add-ons only.";
    A1 => Outside, "", r"The weight of the first Xgf128 high operand.";
    B1 => Outside, "", r"The weight of the second Xgf128 high operand.";
    E => Outside, "", r"The weight of the Xgf128 destination high pre-value.";
});

id_enum!(challenge_id, ChallengeId, r"Relation-scoped scalar challenges.", {
    RouterShort(RouterShortChallenge::LaneA) => Base, "(c : RouterShortChallenge)", r"A challenge of `RouterShort`.";
    RegistersReadChecking(RegistersReadChallenge::Rs1) => Base, "(c : RegistersReadChallenge)", r"A challenge of `RegistersReadChecking`.";
    RamValEvaluation(RamValChallenge::Val) => Base, "(c : RamValChallenge)", r"A challenge of `RamValEvaluation`.";
    BytecodeReadAddress(BytecodeChallenge::Imm) => Base, "(c : BytecodeChallenge)", r"A challenge of `BytecodeReadAddress`.";
    RamRaProduct(RamRaChallenge::Read) => Base, "(c : RamRaChallenge)", r"A challenge of `RamRaProduct`.";
    BitsReduction(BitsReductionChallenge::VariantBits) => Base, "(c : BitsReductionChallenge)", r"A challenge of `BitsReduction`.";
    RegistersValEvaluation(RegistersValChallenge::Val) => Base, "(c : RegistersValChallenge)", r"A register boundary coefficient of `RegistersValEvaluation`, fixed in Single mode.";
    LinkCycleGf(LinkChallenge::Rs1) => Outside, "(c : LinkChallenge)", r"A challenge of `LinkCycleGf`; add-ons only.";
    LinkCycleCl(LinkChallenge::Rs1) => Outside, "(c : LinkChallenge)", r"A challenge of `LinkCycleCl`; add-ons only.";
    LinkCycleKeccak(0) => Outside, "(i : Nat)", r"The challenge of `LinkCycleKeccak` with tag `i`; add-ons only.";
});
