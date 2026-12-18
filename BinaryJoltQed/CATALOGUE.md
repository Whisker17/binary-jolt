# RV64I protocol catalogue

Use this page to trace the polynomials opened by the seven RV64I sum-check
batches, the Spartan outer lane relation and the claims passed between batches.
The coverage ledger links the Lean constraints to Rust.

The [Rust generator](../crates/binary-jolt-lean-gen/) uses
`crates/binary-jolt-lean-gen/src/generated.rs::write_generated` to write
the Lean tables and tests. Its freshness check covers those generated files.
Review this page separately against the verifier. The base path covers one
execution of a public RV64I program without advice or extensions. Each row
fits one sheet of 256 columns.

Sizes are formulas in the layout parameters, written with short symbols: `t` is `logT`, log₂ of the number of cycles $T=2^t$ (Rust `log_T`); `a` is `Tables.logKRam widths`, the RAM word-address bits (Rust `log_K_ram`); `b` is `Tables.logKBytecode widths`, the bytecode row-address bits (Rust `log_K_bytecode`); `m_bc` and `m_ram` are `widths.bytecode.length` and `widths.ram.length`, the numbers of bytecode and RAM read-address chunks. `N_cert` counts the chunks in `ChunkMirror`. For a chunk-indexed polynomial, `k_i` is the bit width of chunk `i` in the corresponding list. The generator reads Rust at 9 sample layouts (the fixtures of `Tests/Protocol/Samples.lean`) and prints, for each size, the simplest formula that gives Rust's value at every sample; it stops when no formula or more than one formula of the smallest size fits. A formula is therefore a fit checked at the sampled layouts, not a statement about every layout Rust admits. A batch's degree cap is the maximum of its member degree formulas, checked against the cap at every sample.

Names follow `Ids.lean`, with each Rust constructor in lowerCamelCase and its payload in parentheses, such as `column(3)` or `routerFold(variant)`. An opening is written `polynomial@relation`, where the relation is the member that produces it; in a member's own output the `@relation` is left out. `γ.name` is a challenge of the member, and other plain names are derived values that the verifier computes from public data. `Σ_{i=lo..hi}` and `Π_{c=lo..hi}` stand for runs of terms or factors that differ only in a counter. Lean names are relative to the namespace `BinaryJoltQed.Protocol` unless they start with `Lane.` or `Rv64i.`, which are relative to `BinaryJoltQed`; `Tests/Protocol/Catalogue.lean` checks that each one exists.

## Polynomials

One table per class of opened polynomial. Each row is one constructor of the Rust id enum with the instances that the base path opens. The symbol is the constructor's docstring in `Ids.lean`. The arity is the number of variables at the opening point: the length of the point that the producing member's `derive_opening_points` returns, at every sample (`ramInitialImage`, which no member produces, takes the length of the `ramFinal` point). The producing member is the first member whose output expression mentions the opening. Column "Consumed by" lists the expression edges: the members whose input expression mentions an opening, as in section Claim flow. Column "Checked by the verifier" says what the verifier does directly with an opening that no member consumes. The Lean definition is what `Protocol/Catalogue/Semantics.lean` builds the constructor's table from in `CommittedPolynomial.table`, `VirtualPolynomial.table` and `StaticPolynomial.table`, the trusted bridge from ids to `Protocol/Tables.lean`.

### Committed

| Id | Symbol | Arity | Lean definition | Produced by | Consumed by | Checked by the verifier |
| --- | --- | --- | --- | --- | --- | --- |
| `variantBits` | $\mathrm{VariantBits}(z,j)=\sum_{y<\mathrm{end}}\mathrm{eq}(z,512+y)\mathrm{Bits}(y,j)$, with $\mathrm{end}$ = `Tables.variantEnd widths`, the column after the last RAM chunk. | 10 + t | `Tables.variantBits` | `routerCycleVariant` | `bitsReduction` | none |
| `posRa0` | $\mathrm{Pos}_0(u,j)$, the affine evaluation $A_c$ of the first position chunk. | 3 + t | `Tables.posTable` | `routerCycleShift`, `routerCycleMemory`, `routerCycleCompare` | `bitsReduction` | the openings no member consumes: checked equal to their canonical opening |
| `posRa1` | $\mathrm{Pos}_1(u,j)$, the affine evaluation $A_c$ of the second position chunk. | 3 + t | `Tables.posTable` | `routerCycleShift`, `routerCycleCompare` | `bitsReduction` | the openings no member consumes: checked equal to their canonical opening |
| `shouldBranch` | $\mathrm{SB}(j)=\mathrm{Bits}(64,j)$. | t | `Tables.sbTable` | `routerCycleBranch` | `bitsReduction` | none |
| `inc` | $\mathrm{Inc}(p,j)=\sum_{y<64}\mathrm{eq}(p,y)\mathrm{Bits}(y,j)$. | 6 + t | `Tables.incTable` | `registersValEvaluation`, `ramValEvaluation` | `bitsReduction` | the openings no member consumes: checked equal to their canonical opening |
| `column(i)`, i = 0..255 | $\mathrm{Bits}(i,r_6)$, column $i$ of the committed row `claimedRow` at the terminal cycle point. | t | `Tables.column` | `bitsReduction` | none | opened against the commitment |

Outside the base path: `bridgeColumns`.

### Virtual

| Id | Symbol | Arity | Lean definition | Produced by | Consumed by | Checked by the verifier |
| --- | --- | --- | --- | --- | --- | --- |
| `az` | $A(\rho_1,r_1)$, the lane factor $A$. | 6 + t | `Tables.laneA`, `Tables.routedWitness` | `spartanOuter` | `routerShort` | none |
| `bz` | $B'(\rho_1,r_1)$, the lane factor $B'$. | 6 + t | `Tables.laneB`, `Tables.routedWitness` | `spartanOuter` | `routerShort` | none |
| `cz` | $C''(\rho_1,r_1)$, the lane factor $C''$. | 6 + t | `Tables.laneC`, `Tables.routedWitness` | `spartanOuter` | `routerShort` | none |
| `routerFold(r)`, r ∈ {variant, shift, memory, compare, branch} | $\mathrm{Fold}_r(x)$, the slot fold of router `r`. | variant: 16, shift: 15, memory: 14, compare: 17, branch: 7 | `Tables.routerFold` | `routerShort` | `routerCycleVariant`, `routerCycleShift`, `routerCycleMemory`, `routerCycleCompare`, `routerCycleBranch` | none |
| `rs1Value` | $\mathrm{Rs1}(p,j)$, the first register read. | 6 + t | `Tables.rs1` | `routerCycleVariant`, `routerCycleCompare` | `registersReadChecking` | the openings no member consumes: checked equal to their canonical opening |
| `rs2Value` | $\mathrm{Rs2}(p,j)$, the second register read. | 6 + t | `Tables.rs2` | `routerCycleVariant`, `routerCycleShift`, `routerCycleCompare` | `registersReadChecking` | the openings no member consumes: checked equal to their canonical opening |
| `rdPreValue` | $\mathrm{RdPre}(p,j)$, the destination value before the cycle. | 6 + t | `Tables.rdPre` | `routerCycleVariant`, `routerCycleMemory` | `registersReadChecking` | the openings no member consumes: checked equal to their canonical opening |
| `ramReadValue` | $\mathrm{RamRead}(p,j)$, the RAM read word. | 6 + t | `Tables.ramRead` | `routerCycleMemory` | `ramReadChecking` | none |
| `nextPC` | $\mathrm{NextPC}(p,j)$, the next fetched PC or the final PC. | 6 + t | `Tables.nextPC` | `routerCycleVariant` | `bytecodeReadAddress` | none |
| `pc` | The fetched field $\mathrm{PC}$. | 6 + t | `Tables.pc` | `routerCycleVariant` | `bytecodeReadAddress` | none |
| `imm` | The fetched field $\mathrm{Imm}$. | 6 + t | `Tables.imm` | `routerCycleVariant`, `routerCycleCompare` | `bytecodeReadAddress` | the openings no member consumes: checked equal to their canonical opening |
| `fallThroughPC` | The fetched field $\mathrm{FT}$. | 6 + t | `Tables.ft` | `routerCycleVariant`, `routerCycleBranch` | `bytecodeReadAddress` | the openings no member consumes: checked equal to their canonical opening |
| `pcPlusImm` | The fetched field $\mathrm{PCImm}$. | 6 + t | `Tables.pcImm` | `routerCycleVariant`, `routerCycleBranch` | `bytecodeReadAddress` | the openings no member consumes: checked equal to their canonical opening |
| `variant` | The fetched field $\mathrm{Variant}$, the dense variant selector. | 6 + t | `Tables.variant` | `routerCycleVariant` | `bytecodeReadAddress` | none |
| `shiftKind` | The fetched field $\mathrm{ShiftKind}$. | 3 + t | `Tables.shiftKind` | `routerCycleShift` | `bytecodeReadAddress` | none |
| `accessKind` | The fetched field $\mathrm{AccessKind}$. | 4 + t | `Tables.accessKind` | `routerCycleMemory` | `bytecodeReadAddress` | none |
| `keyKind` | The fetched field $\mathrm{KeyKind}$. | 3 + t | `Tables.keyKind` | `routerCycleCompare` | `bytecodeReadAddress` | none |
| `branch` | The fetched field $\mathrm{Branch}$, the conditional-branch flag. | t | `Tables.branch` | `routerCycleBranch` | `bytecodeReadAddress` | none |
| `store` | The fetched field $\mathrm{Store}$, the store flag. | t | `Tables.store` | `registersValEvaluation`, `ramValEvaluation` | `bytecodeReadAddress` | the openings no member consumes: checked equal to their canonical opening |
| `rs1Ra` | The fetched field $\mathrm{Rs1Ra}$, the first register indicator. | 5 + t | `Tables.rs1Ra` | `registersReadChecking` | `bytecodeReadAddress` | none |
| `rs2Ra` | The fetched field $\mathrm{Rs2Ra}$, the second register indicator. | 5 + t | `Tables.rs2Ra` | `registersReadChecking` | `bytecodeReadAddress` | none |
| `rdWa` | The fetched field $\mathrm{RdWa}$, the destination register indicator. | 5 + t | `Tables.rdWa` | `registersReadChecking`, `registersValEvaluation` | `bytecodeReadAddress` | none |
| `registersVal` | $\mathrm{RegVal}(k,p,j)$, the register state. | 11 + t | `Tables.regVal` | `registersReadChecking` | `registersValEvaluation` | none |
| `ramVal` | The RAM history with protection, $\mathrm{RamVal}(k,p,j)+\gamma C(k)\,\mathrm{Store}(j)\,\mathrm{Inc}(p,j)$, where $C$ marks protected words. | 6 + a + t | `Tables.protectedRamVal` | `ramReadChecking` | `ramValEvaluation` | none |
| `ramFinal` | $\mathrm{RamFinal}(k,p)$, the final RAM state. | 6 + a | `Tables.ramFinal` | `ramOutputCheck` | `ramValEvaluation` | none |
| `ramRa` | $\mathrm{RamRa}(k,j)$, the product of the RAM chunk evaluations. | a + t | `Tables.ramRa` | `ramReadChecking`, `ramValEvaluation` | `ramRaProduct` | none |
| `bytecodeAddressClaim` | $z_{\rm bc}$, the address claim of batch `memory.bytecode` that batch `reduce.cycles` reduces. | b | `Tables.bytecodeAddressClaim`, `EvalContext.bytecodeFolds` | `bytecodeReadAddress` | `bytecodeReadCycle` | none |
| `bytecodeRaChunk(i)`, i = 0..m_bc−1 | $A_c(a_{\rm bc}^{(c)},r_6)$ for bytecode chunk $c=i$, an affine projection of the committed row. | k_i + t | `Tables.bytecodeRaChunk` | `bytecodeReadCycle` | none | checked as projections of the committed row |
| `ramRaChunk(i)`, i = 0..m_ram−1 | $A_c(a_{\rm ram}^{(c)},r_6)$ for RAM chunk $c=i$, an affine projection of the committed row. | k_i + t | `Tables.ramRaChunk` | `ramRaProduct` | none | checked as projections of the committed row |
| `ramInitialImage` | The program-image part of $M_0(a_{\rm ram},p)$, the initial RAM of batch `memory.value`; `ramInitialInput` is the rest. On the base path the verifier computes it from the public image; committed-program mode proves it in `memory.image`. | 6 + a | `Tables.wordBit`, `EvalContext.inputRam` | none (external input) | `ramValEvaluation` | none |
| `mirrorChunk(i)`, i = 0..N_cert−1 | $A_c(m_c,r_6)$ for chunk $c=i$, the factor $\mathrm{chunk}_c(m_c;\mathit{claimedRow})$ of the mirror terminal. | k_i + t | `Tables.mirrorChunk` | `chunkMirror` | none | checked as projections of the committed row |
| `mirrorFlip(i)`, i = 0..N_cert−1 | $A_c(1+m_c,r_6)$ for chunk $c=i$, the factor $\mathrm{chunk}_c(1+m_c;\mathit{claimedRow})$ of the mirror terminal. | k_i + t | `Tables.mirrorFlip` | `chunkMirror` | none | checked as projections of the committed row |

Outside the base path: `exit`, `capture`, `ramAddress`, `advice`, `linkWeight(i)`, `linkCount`, `linkTable`, `tag`, `ramPortRa(i)`, `ramPortWa(i)`, `straddleCount(i)`, `rs1HiValue`, `rs2HiValue`, `rdHiPreValue`.

### Static

The public RV64I check in `memory.bytecode` uses 45 variant columns in the
terminal expression of `bytecodeReadAddress`. See
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::output_value` and
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeReadAddressSymbolic::output_expression`.
With no extensions, the variant lanes run from 0 through 44
(`crates/binary-jolt-arith/src/configuration.rs::variant_count`,
`crates/binary-jolt-arith/src/lanes.rs::new`).
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::batch_from_points`
omits the halt term on this path. Before the first challenge,
`verify.rs::draw_host_challenges` calls `verify.rs::check_public_halt`.
For a role without an output it rejects a public row at the final PC that
does not match the halt selected by the panic bit.

The verifier computes all 256 columns locally at $a_{\rm bc}$. Compare
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Inputs::reduce_stream`
and `crates/binary-jolt-verifier/src/public/bytecode.rs::packed_bytecode_columns`.
After the terminal check, the verifier absorbs **only the address claim** for the
native member (`verify.rs::transcript_outputs`). The driver then absorbs any
hosted members’ outputs in order (`verify.rs::Inputs::finish_stream`,
`crates/binary-jolt-verifier/src/stages/hosted.rs::append_outputs`).
See also [`verifyPrepared`](BinaryJoltQed/Verifier/Stages/Memory/Bytecode.lean).

`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::finish` passes
all 256 columns to `crates/binary-jolt-verifier/src/public/bytecode.rs::BytecodeWeights::from_columns`.
This method rejects any other length. It builds the five bytecode folds $h_e$ of
`bytecodeReadCycle.bytecodeFold(w)` using only the live lanes. It sums the
variant lanes directly for `valid` and reads the other columns through `lane`.
The wrapper `public/bytecode.rs::from_columns_with_capture` returns the folds
paired with `None`.

| Id | Symbol | Arity | Lean definition | Produced by | Consumed by | Checked by the verifier |
| --- | --- | --- | --- | --- | --- | --- |
| `bytecodeColumn(i)`, i = 0..44 | Column $i$ of the packed public bytecode table evaluated at $a_{\rm bc}$. | b | `packedSheet` | `bytecodeReadAddress` | none | evaluated from public data |

Outside the base path: `imageColumn(i)`.

### Derived

Derived values are scalars that the verifier computes from public data and earlier challenges, so they have no arity, producer or consumer. Each row lists the members whose expressions use the value. The Lean definition is the function of `Protocol/Catalogue/Semantics.lean` that `DerivedId.value` applies to the relation-scoped part of the id.

| Id | Symbol | Lean definition | Used by |
| --- | --- | --- | --- |
| `spartanOuter.eqTau` | $\mathrm{eq}(\tau,(\rho_1,r_1))$, the lane equality weight at the terminal point of `spartan.outer`. | `OuterDerived.value` | `spartanOuter` |
| `routerShort.controlOne` | $\theta^4\mathrm{eq}(\rho_1,1)$, the public offset of the constant column 1. | `RouterShortDerived.value` | `routerShort` |
| `routerShort.routeWeight(r)` | $W_r(x)$, the public route weight of router `r` at the slot point. | `RouterShortDerived.value` | `routerShort` |
| `routerCycle(r).eqCycle` | $\mathrm{eq}(r_1,r_3)$, the cycle equality weight of the `RouterCycle` members. | `RouterCycleDerived.value` | `routerCycleVariant`, `routerCycleShift`, `routerCycleMemory`, `routerCycleCompare`, `routerCycleBranch` |
| `routerCycle(r).wordWeight(i)` | The public weight of source word `i` in the source factor $S_r$ at the slot point. | `RouterCycleDerived.value` | `routerCycleVariant`, `routerCycleMemory`, `routerCycleCompare`, `routerCycleBranch` |
| `routerCycle(r).oneWeight` | The public weight of the constant source in the source factor $S_r$. | `RouterCycleDerived.value` | `routerCycleVariant`, `routerCycleCompare` |
| `registersReadChecking.eqCycle` | $\mathrm{eq}(r_3,r_4)$, the cycle equality weight of the two read-checking members. | `ReadCheckingDerived.value` | `registersReadChecking` |
| `ramReadChecking.eqCycle` | $\mathrm{eq}(r_3,r_4)$, the cycle equality weight of the two read-checking members. | `ReadCheckingDerived.value` | `ramReadChecking` |
| `ramOutputCheck.eqTau` | $\mathrm{eq}(\tau_{\rm out},a_{\rm ram})$, the output equality weight. | `OutputCheckDerived.value` | `ramOutputCheck` |
| `ramOutputCheck.ioMask` | $\mathrm{IoMask}(a_{\rm ram})$, the public I/O mask. | `OutputCheckDerived.value` | `ramOutputCheck` |
| `ramOutputCheck.valIo` | $\mathrm{ValIo}(a_{\rm ram},p)$, the public I/O words. | `OutputCheckDerived.value` | `ramOutputCheck` |
| `registersValEvaluation.registersInitial` | The registers before the first cycle, the initial endpoint of both register identities; zero in Single mode, where the register genesis term is zero. | `ValEvaluationDerived.value` | `registersValEvaluation` |
| `registersValEvaluation.registersFinal` | The registers after the last cycle, the final endpoint of the final register identity; public for an outgoing continuation and zero in Single mode. | `ValEvaluationDerived.value` | `registersValEvaluation` |
| `registersValEvaluation.lt` | $\mathrm{lt}(r_5,r_4)$, the order weight of the register history. | `ValEvaluationDerived.value` | `registersValEvaluation` |
| `ramValEvaluation.ramInitialInput` | The input-word part of $M_0(a_{\rm ram},p)$, the public initial RAM; `ramInitialImage` is the rest. | `RamValEvaluationDerived.value` | `ramValEvaluation` |
| `ramValEvaluation.lt` | $\mathrm{lt}(r_5,r_4)$, the order weight of the RAM history. | `RamValEvaluationDerived.value` | `ramValEvaluation` |
| `ramValEvaluation.protectionWeight` | $\gamma\,C(a_{\rm ram})$, the protection coefficient of batch `memory.read` times the extension of the protected-word mask at the RAM point. | `RamValEvaluationDerived.value` | `ramValEvaluation` |
| `ramValEvaluation.eqReadCycle` | $\mathrm{eq}(r_4,r_5)$, the weight of the protected-store term. | `RamValEvaluationDerived.value` | `ramValEvaluation` |
| `bytecodeReadAddress.entryPc` | $\mathrm{lift}(\mathrm{entry},p)$, the claimed value of the entry term. | `BytecodeAddressDerived.value` | `bytecodeReadAddress` |
| `bytecodeReadAddress.finalPc` | $\mathrm{eq}(r_3,T-1)\mathrm{lift}(\mathrm{final},p)$, the final-PC part of the successor term. | `BytecodeAddressDerived.value` | `bytecodeReadAddress` |
| `bytecodeReadAddress.eqFinal` | $\mathrm{eq}(f,a_{\rm bc})$, the weight of the $\kappa$ membership term at the final index $f$. | `BytecodeAddressDerived.value` | `bytecodeReadAddress` |
| `bytecodeReadCycle.bytecodeFold(w)` | $h_e=H_e(a_{\rm bc})$, the public bytecode weight of group `w`. | `BytecodeCycleDerived.value` | `bytecodeReadCycle` |
| `bytecodeReadCycle.weight(w)` | $E_e(r_6)$, the cycle weight of group `w` at the terminal cycle point. | `BytecodeCycleDerived.value` | `bytecodeReadCycle` |
| `ramRaProduct.eqRead` | $\mathrm{eq}(r_4,r_6)$, the read cycle weight. | `RamRaProductDerived.value` | `ramRaProduct` |
| `ramRaProduct.eqVal` | $\mathrm{eq}(r_5,r_6)$, the value cycle weight. | `RamRaProductDerived.value` | `ramRaProduct` |
| `bitsReduction.posZero(i)` | $\mathrm{eq}(p_i,0)$, the public offset $k_u$ of position chunk `i`. | `BitsReductionDerived.value` | `bitsReduction` |
| `bitsReduction.columnWeight(i)` | $\sum_u\delta_u\mathrm{eq}(t_u,r_6)l_u(i)$, the public weight of committed column `i`. | `BitsReductionDerived.value` | `bitsReduction` |
| `chunkMirror.mirrorInput` | $s_M=\sum_c\mu_c\pi_{k_c}(m_c)$, the mirror input claim. | `ChunkMirrorDerived.value` | `chunkMirror` |
| `chunkMirror.eqCycle` | $\mathrm{eq}(r_3,r_6)$, the mirror cycle weight. | `ChunkMirrorDerived.value` | `chunkMirror` |
| `chunkMirror.mirrorWeight(i)` | $\mu_c$, the mirror coefficient of chunk $c=i$. | `ChunkMirrorDerived.value` | `chunkMirror` |

### Succinct families

The derived values, and some verifier steps outside the member expressions, evaluate the six succinct polynomials of `Protocol/Tables/Succinct.lean`. Each row is one family at one kind of point, with the number of variables of that point as a formula, followed by its value where it does not depend on the layout; the generator compares each size with the length of the matching Rust point at every sample. A derived id names the member whose expression uses it. A table sum is the multilinear extension $\sum_k\mathrm{eq}(u,k)f(k)$ of a public table, which Lean evaluates with `EvalContext.mleAt`. Rows marked Verifier are Rust steps, under `crates/binary-jolt-verifier/src/`, that evaluate a family outside any member expression. The generator lists the expression uses by hand from the derived-value definitions of `Protocol/Catalogue/Semantics.lean` (`succinct_uses.rs`, an exhaustive match on the Rust derived-id enums); no check compares the list with Lean. The base path writes `mirrorTarget` out inline in `EvalContext.mirrorInput` and `ChunkMirror::mirror_input` (`crates/binary-jolt-verifier/src/stages/reduce/cycles/chunk_mirror.rs::mirror_input`). In the verifier, the add-on path calls `binary_jolt_arith::mirror_target` once, in `mirror_constant` (`crates/binary-jolt-verifier/src/stages/link/pointer.rs::mirror_constant`). The link stages at `pointer.rs::new` and `crates/binary-jolt-verifier/src/stages/link/affine.rs::mirror_constant` call that helper.

| Family | Point | Variables | Used by |
| --- | --- | --- | --- |
| `eq` | $(\rho_1,r_1)$ | 6 + t | `spartanOuter.eqTau` |
| `eq` | $\rho_1$ | 6 | `routerShort.controlOne`, `routerShort.routeWeight(r)` |
| `eq` | $x_{\rm src}$ and $x_{\rm sel}$ of router `r` | source and selector slots of `r`: variant 10 and 6, shift 6 and 9, memory 7 and 7, compare 8 and 9, branch 7 and 0 | `routerShort.routeWeight(r)` |
| `eq` | a cycle point $r_1$ to $r_6$ | t | `routerCycle(r).eqCycle`, `registersReadChecking.eqCycle`, `ramReadChecking.eqCycle`, `ramValEvaluation.eqReadCycle`, `bytecodeReadAddress.finalPc`, `bytecodeReadCycle.weight(w)`, `ramRaProduct.eqRead`, `ramRaProduct.eqVal`, `bitsReduction.columnWeight(i)`, `chunkMirror.eqCycle`; `bytecodeReadAddress.finalPc` takes $\mathrm{eq}(r_3,T-1)$, which Lean writes as $\prod_ir_{3,i}$ |
| `eq` | $x_{\rm word}$ of router `r` | word slots of `r`: variant 4, memory 1, compare 2, branch 1 | `routerCycle(r).wordWeight(i)`, `routerCycle(r).oneWeight` |
| `eq` | $x_{0:10}$ | Variant source slots, 10 | `routerCycle(r).oneWeight`, `bitsReduction.columnWeight(i)` |
| `eq` | $p$ | 6 | `routerCycle(r).oneWeight`, `bitsReduction.columnWeight(i)` |
| `eq` | $a_{\rm ram}$ | a | `ramOutputCheck.eqTau` |
| `eq` | $a_{\rm ram}$, table sum | a | `ramOutputCheck.ioMask`, `ramOutputCheck.valIo`, `ramValEvaluation.ramInitialInput`, `ramValEvaluation.protectionWeight` |
| `eq` | $a_{\rm bc}$ | b | `bytecodeReadAddress.eqFinal` |
| `eq` | $a_{\rm bc}$, table sum | b | `bytecodeReadCycle.bytecodeFold(w)`. Verifier, batch `memory.bytecode`: `packed_bytecode_columns` evaluates every column of the packed bytecode sheet at $a_{\rm bc}$ from `points::equality_table` (`stages/memory/bytecode/verify.rs::Inputs::reduce_stream`, `public/bytecode.rs::packed_columns`, `public/bytecode.rs::packed_bytecode_columns`) |
| `eq` | the Variant, ShiftKind, AccessKind and KeyKind selector slots of $x$, table sum | selector bits: variant 6, shiftKind 3, accessKind 4, keyKind 3 | `bytecodeReadCycle.bytecodeFold(w)` |
| `eq` | $a_{\rm reg}$, table sum | register bits, 5 | `bytecodeReadCycle.bytecodeFold(w)` |
| `eq` | $p_d$ | $k_{\mathrm{Pos}_d}$, 3 | `bitsReduction.posZero(i)`, `bitsReduction.columnWeight(i)` |
| `lt` | a cycle point $r_1$ to $r_6$ | t | `registersValEvaluation.lt`, `ramValEvaluation.lt` |
| `lt` | the suffix $a_{\rm ram}[v_2(h)..a)$ for each interior mask endpoint $0<h<2^a$ (`io_mask_start`, `io_mask_end`); the endpoints $h=2^a$ and $h=0$ give the constants 1 and 0 without a call | $a-v_2(h)$ | Verifier, batch `memory.read`: `io_mask` computes `ramOutputCheck.ioMask` as the sum of the terms of its two endpoints; `below` calls `points::lt` once per interior endpoint, on a suffix whose width depends on the endpoint, where Lean sums the mask table (`public/io.rs::below`, `public/io.rs::io_mask`) |
| `next` | a cycle point $r_1$ to $r_6$ | t | `bytecodeReadCycle.weight(w)` |
| `lift` | $p$ | 6 | `ramOutputCheck.valIo`, `ramValEvaluation.ramInitialInput`, `bytecodeReadAddress.entryPc`, `bytecodeReadAddress.finalPc`, `bytecodeReadCycle.bytecodeFold(w)`. Verifier, after batch `memory.bytecode`: `finish` builds the five bytecode folds from the packed sheet columns with word-lift weights at $p$ (`stages/memory/bytecode/verify.rs::finish`, `stages/memory/bytecode/bytecode_read.rs::BytecodeReadAddress::for_geometry`, `stages/memory/bytecode/bytecode_read.rs::BytecodeReadAddress::public_weights`, `public/bytecode.rs::from_columns`) |
| `chunkEval` | $m_c$ and $1+m_c$, one pair per chunk ($1+m_c$ for the `mirrorFlip` openings) | $k_c$ | Verifier, batch `reduce.cycles`: `RamRaProduct::project` and `BytecodeReadCycle::project` compute the projected chunk openings at $m_c$ from the committed columns, each calling `points::chunk` once per chunk (`crates/binary-jolt-verifier/src/stages/reduce/cycles/ram_ra_product.rs::project`, `crates/binary-jolt-verifier/src/stages/reduce/cycles/bytecode_read_cycle.rs::project`, `points::chunk` at `crates/binary-jolt-verifier/src/points.rs::chunk`). `ChunkMirror::project_with` reuses those RAM and bytecode projections as its mirror openings at $m_c$ and computes, through `ChunkWeights`, the `Pos` chunk openings at $m_c$ and every mirror flip at $1+m_c$ (`crates/binary-jolt-verifier/src/stages/reduce/cycles/chunk_mirror.rs::project_with`), reading the table of $m_c$ at complemented digits for $1+m_c$ (`points.rs::evaluate_complement`); the batch passes the reused projections at `crates/binary-jolt-verifier/src/stages/reduce/cycles/mod.rs::expand` (`stages/reduce/cycles`) |
| `mirrorTarget` | $m_c$, one per chunk | $k_c$ | `chunkMirror.mirrorInput`; $\pi_k$ is written out inline in Lean (`EvalContext.mirrorInput`) and Rust (`ChunkMirror::mirror_input`) |

## Batches

The seven batches in wire order. Each batch runs one sum-check for as many rounds as its longest member, with the largest member degree as its degree cap; each member binds its own window of rounds, which starts at the member's first round. For each member the page prints the input expression (the claim it starts from) and the output expression (the claim it reduces to at the terminal point). The constraint entries name related Lean propositions. The Constraints section describes their relation to the sampled checks.

### Batch `spartan.outer`

Rounds 6 + t, degree cap 3. Constraint entries: `LaneRowsHold` (lane rows).

The stage checks a sampled terminal equation. The correspondence with `LaneRowsHold` assumes `RoutedWitnessMatches` and vanishing at every batch point.

| Member | Rounds | First round | Degree |
| --- | --- | --- | --- |
| `spartanOuter` | 6 + t | 0 | 3 |

`spartanOuter`:

```text
input = 0
output =
    eqTau · az · bz
  + eqTau · cz
```

### Batch `router.slots`

Rounds 17, degree cap 2. Constraint entries: `RoutedWitnessMatches` (routed witness equals the lane witness at every routed column).

The stage reduces the three sampled lane-factor claims to five router-fold claims. A theorem deriving the pointwise `RoutedWitnessMatches` invariant from verifier acceptance remains open.

| Member | Rounds | First round | Degree |
| --- | --- | --- | --- |
| `routerShort` | 17 | 0 | 2 |

`routerShort`:

```text
input =
    γ.laneA · az@spartanOuter
  + γ.laneB · bz@spartanOuter
  + cz@spartanOuter
  + controlOne
output =
    routeWeight(variant) · routerFold(variant)
  + routeWeight(shift) · routerFold(shift)
  + routeWeight(memory) · routerFold(memory)
  + routeWeight(compare) · routerFold(compare)
  + routeWeight(branch) · routerFold(branch)
```

### Batch `router.cycles`

Rounds t, degree cap 5. Constraint entries: `RoutedWitnessMatches` (routed witness equals the lane witness at every routed column); `PositionSelected` (position digits and the Lean position bound); `BytecodeRowSelected` (public bytecode selection); `RegisterReads` (register reads and value history); `RegisterWrite` (destination write and register zero); `RamAccess` (RAM reads, updates and address bounds); `PcSuccessor` (successor); `ColumnClaimsCorrect` (authentication of committed functionals and the opening interface).

`PositionSelected` and `BytecodeRowSelected` follow from one-hot chunks. `PcSuccessor` follows from the definition of `Tables.nextPC`. The column claims enter at `reduce.cycles`. The final opening checks only the folded partial evaluations of that row.

| Member | Rounds | First round | Degree |
| --- | --- | --- | --- |
| `routerCycleVariant` | t | 0 | 3 |
| `routerCycleShift` | t | 0 | 5 |
| `routerCycleMemory` | t | 0 | 4 |
| `routerCycleCompare` | t | 0 | 5 |
| `routerCycleBranch` | t | 0 | 4 |

`routerCycleVariant`:

```text
input = routerFold(variant)@routerShort
output =
    variant.eqCycle · variant.wordWeight(0) · rs1Value · variant
  + variant.eqCycle · variant.wordWeight(1) · rs2Value · variant
  + variant.eqCycle · variant.wordWeight(2) · rdPreValue · variant
  + variant.eqCycle · variant.wordWeight(3) · imm · variant
  + variant.eqCycle · variant.wordWeight(4) · fallThroughPC · variant
  + variant.eqCycle · variant.wordWeight(5) · pcPlusImm · variant
  + variant.eqCycle · variant.wordWeight(6) · pc · variant
  + variant.eqCycle · variant.wordWeight(7) · nextPC · variant
  + variant.eqCycle · variantBits · variant
  + variant.eqCycle · variant.oneWeight · variant
```

`routerCycleShift`:

```text
input = routerFold(shift)@routerShort
output = shift.eqCycle · rs2Value · shiftKind · posRa0 · posRa1
```

Aliases: the verifier checks `rs2Value@routerCycleShift` = `rs2Value@routerCycleVariant` instead of passing these outputs on.

`routerCycleMemory`:

```text
input = routerFold(memory)@routerShort
output =
    memory.eqCycle · memory.wordWeight(0) · ramReadValue · accessKind · posRa0
  + memory.eqCycle · memory.wordWeight(1) · rdPreValue · accessKind · posRa0
```

Aliases: the verifier checks `rdPreValue@routerCycleMemory` = `rdPreValue@routerCycleVariant`, `posRa0@routerCycleMemory` = `posRa0@routerCycleShift` instead of passing these outputs on.

`routerCycleCompare`:

```text
input = routerFold(compare)@routerShort
output =
    compare.eqCycle · compare.wordWeight(0) · rs1Value · keyKind · posRa0 · posRa1
  + compare.eqCycle · compare.wordWeight(1) · rs2Value · keyKind · posRa0 · posRa1
  + compare.eqCycle · compare.wordWeight(2) · imm · keyKind · posRa0 · posRa1
  + compare.eqCycle · compare.oneWeight · keyKind · posRa0 · posRa1
```

Aliases: the verifier checks `rs1Value@routerCycleCompare` = `rs1Value@routerCycleVariant`, `rs2Value@routerCycleCompare` = `rs2Value@routerCycleVariant`, `imm@routerCycleCompare` = `imm@routerCycleVariant`, `posRa0@routerCycleCompare` = `posRa0@routerCycleShift`, `posRa1@routerCycleCompare` = `posRa1@routerCycleShift` instead of passing these outputs on.

`routerCycleBranch`:

```text
input = routerFold(branch)@routerShort
output =
    branch.eqCycle · branch.wordWeight(0) · fallThroughPC · branch · shouldBranch
  + branch.eqCycle · branch.wordWeight(1) · pcPlusImm · branch · shouldBranch
```

Aliases: the verifier checks `fallThroughPC@routerCycleBranch` = `fallThroughPC@routerCycleVariant`, `pcPlusImm@routerCycleBranch` = `pcPlusImm@routerCycleVariant` instead of passing these outputs on.

### Batch `memory.read`

Rounds a + t, degree cap 3. Constraint entries: `RegisterReads` (register reads and value history); `RamAccess` (RAM reads, updates and address bounds); `OutputsAgree` (final I/O agreement).

| Member | Rounds | First round | Degree |
| --- | --- | --- | --- |
| `registersReadChecking` | 5 + t | a − 5 | 3 |
| `ramReadChecking` | a + t | 0 | 3 |
| `ramOutputCheck` | a | 0 | 3 |

`registersReadChecking`:

```text
input =
    γ.rs1 · rs1Value@routerCycleVariant
  + γ.rs2 · rs2Value@routerCycleVariant
  + γ.rd · rdPreValue@routerCycleVariant
output =
    eqCycle · γ.rs1 · rs1Ra · registersVal
  + eqCycle · γ.rs2 · rs2Ra · registersVal
  + eqCycle · γ.rd · rdWa · registersVal
```

`ramReadChecking`:

```text
input = ramReadValue@routerCycleMemory
output = eqCycle · ramRa · ramVal
```

`ramOutputCheck`:

```text
input = 0
output =
    eqTau · ioMask · ramFinal
  + eqTau · ioMask · valIo
```

### Batch `memory.value`

Rounds t, degree cap 4. Constraint entries: `RegisterReads` (register reads and value history); `RegisterWrite` (destination write and register zero); `RamAccess` (RAM reads, updates and address bounds); `OutputsAgree` (final I/O agreement); `InitialMemory` (initial register and RAM values).

`InitialMemory` follows from the definitions of the history tables. The stage uses the initial values in its sampled history equations.

| Member | Rounds | First round | Degree |
| --- | --- | --- | --- |
| `registersValEvaluation` | t | 0 | 4 |
| `ramValEvaluation` | t | 0 | 4 |

`registersValEvaluation`:

```text
input =
    γ.val · registersVal@registersReadChecking
  + γ.val · registersInitial
  + γ.final · registersFinal
  + γ.final · registersInitial
output =
    γ.val · lt · rdWa · inc
  + γ.final · rdWa · inc
  + γ.val · lt · rdWa · store · inc
  + γ.final · rdWa · store · inc
```

`ramValEvaluation`:

```text
input =
    γ.val · ramVal@ramReadChecking
  + γ.val · ramInitialInput
  + γ.val · ramInitialImage@imageInitEval
  + γ.final · ramFinal@ramOutputCheck
  + γ.final · ramInitialInput
  + γ.final · ramInitialImage@imageInitEval
output =
    γ.val · lt · ramRa · store · inc
  + γ.final · ramRa · store · inc
  + γ.val · protectionWeight · eqReadCycle · store · inc
```

Aliases: the verifier checks `store@ramValEvaluation` = `store@registersValEvaluation`, `inc@ramValEvaluation` = `inc@registersValEvaluation` instead of passing these outputs on.

### Batch `memory.bytecode`

Rounds b, degree cap 2. Constraint entries: `RegisterReads` (register reads and value history); `RegisterWrite` (destination write and register zero); `EntryPc` (entry PC); `FinalRowHalts` (final PC and halt kind).

| Member | Rounds | First round | Degree |
| --- | --- | --- | --- |
| `bytecodeReadAddress` | b | 0 | 2 |

`bytecodeReadAddress`:

```text
input =
    γ.imm · imm@routerCycleVariant
  + γ.fallThroughPC · fallThroughPC@routerCycleVariant
  + γ.pcPlusImm · pcPlusImm@routerCycleVariant
  + γ.pc · pc@routerCycleVariant
  + γ.variant · variant@routerCycleVariant
  + γ.shiftKind · shiftKind@routerCycleShift
  + γ.accessKind · accessKind@routerCycleMemory
  + γ.keyKind · keyKind@routerCycleCompare
  + γ.branch · branch@routerCycleBranch
  + γ.rs1Ra · rs1Ra@registersReadChecking
  + γ.rs2Ra · rs2Ra@registersReadChecking
  + γ.rdWaRead · rdWa@registersReadChecking
  + γ.rdWaWrite · rdWa@registersValEvaluation
  + γ.store · store@registersValEvaluation
  + γ.next · nextPC@routerCycleVariant
  + γ.entry · entryPc
  + γ.next · finalPc
  + γ.kappa
output =
    bytecodeAddressClaim
  + Σ_{i=0..44} γ.kappa · eqFinal · bytecodeColumn(i)
```

### Batch `reduce.cycles`

Rounds t, degree cap max(3, 1 + m_bc, 1 + m_ram). Constraint entries: `ChunksOneHot` (chunk one-hotness); `RamWordSelected` (RAM digits and the Lean RAM index bound); `RamAccess` (RAM reads, updates and address bounds); `EntryPc` (entry PC); `FinalRowHalts` (final PC and halt kind).

`ChunkMirror` checks a weighted mirror sum at sampled points. The stage receives the 256 claimed column values at its terminal cycle point and passes them to the final opening.

| Member | Rounds | First round | Degree |
| --- | --- | --- | --- |
| `bytecodeReadCycle` | t | 0 | 1 + m_bc |
| `ramRaProduct` | t | 0 | 1 + m_ram |
| `bitsReduction` | t | 0 | 2 |
| `chunkMirror` | t | 0 | 3 |

`bytecodeReadCycle`:

```text
input = bytecodeAddressClaim@bytecodeReadAddress
output =
    bytecodeFold(router) · weight(router) · Π_{c=0..m_bc−1} bytecodeRaChunk(c)
  + bytecodeFold(read) · weight(read) · Π_{c=0..m_bc−1} bytecodeRaChunk(c)
  + bytecodeFold(val) · weight(val) · Π_{c=0..m_bc−1} bytecodeRaChunk(c)
  + bytecodeFold(entry) · weight(entry) · Π_{c=0..m_bc−1} bytecodeRaChunk(c)
  + bytecodeFold(next) · weight(next) · Π_{c=0..m_bc−1} bytecodeRaChunk(c)
```

`ramRaProduct`:

```text
input =
    γ.read · ramRa@ramReadChecking
  + γ.val · ramRa@ramValEvaluation
output =
    γ.read · eqRead · Π_{c=0..m_ram−1} ramRaChunk(c)
  + γ.val · eqVal · Π_{c=0..m_ram−1} ramRaChunk(c)
```

`bitsReduction`:

```text
input =
    γ.variantBits · variantBits@routerCycleVariant
  + γ.posRa0 · posRa0@routerCycleShift
  + γ.posRa1 · posRa1@routerCycleShift
  + γ.shouldBranch · shouldBranch@routerCycleBranch
  + γ.inc · inc@registersValEvaluation
  + γ.posRa0 · posZero(0)
  + γ.posRa1 · posZero(1)
output = Σ_{i=0..255} columnWeight(i) · column(i)
```

`chunkMirror`:

```text
input = mirrorInput
output = Σ_{i=0..N_cert−1} eqCycle · mirrorWeight(i) · mirrorChunk(i) · mirrorFlip(i)
```

## Spartan outer in detail

Batch `spartan.outer` is a zero-check of one packed relation per cycle. For every row i < 64 and every cycle j, the lane residual

```text
E[i,j] = A[i,j]·B′[i,j] + C″[i,j]
```

must vanish in F_{2^128}, where θ = X is the generator of the polynomial basis. The three factors read the routed witness columns with weights 1, θ, …, θ^4:

```text
A[i,j] = LaneA[i,j]
B′[i,j] = LaneB[i,j] + θ^4·[i=0]·RightKeyBit[j]
C″[i,j] = LaneC[i,j] + θ·RdResidual[i,j] + θ^2·RamResidual[i,j] + θ^3·NextPCResidual[i,j] + θ^4·Small_C[i,j]
```

Here `LaneA[i,j]` is bit i of block `LaneA` at cycle j, and `[i=0]` keeps a term in row 0 only. `Small_C[i,j]` reads `LessThan` at row 0 and the control residual at rows 1–11, and is zero elsewhere. Because 1, θ, …, θ^4 are linearly independent over F_2, on bit inputs the relation splits into separate equations for the rail, the register, RAM and successor residuals, the control residual and the comparison bit.

The witness has 448 columns in 7 blocks of 64 bits, of which 397 are routed into the lane. The tables below are `LaneBlock::ALL` and `lane_entry` read as runs of columns, the same runs that generate `Lane/Table.lean`.

| Block | Name | Columns | Routed |
| --- | --- | --- | --- |
| 0 | `Small` | 0–63 | 13 |
| 1 | `LaneA` | 64–127 | 64 |
| 2 | `LaneB` | 128–191 | 64 |
| 3 | `LaneC` | 192–255 | 64 |
| 4 | `RdResidual` | 256–319 | 64 |
| 5 | `RamResidual` | 320–383 | 64 |
| 6 | `NextPCResidual` | 384–447 | 64 |

| Form | Power of θ | Columns | Row entered |
| --- | --- | --- | --- |
| C″ | 4 | 0–11 (Small_C) | bit index |
| B′ | 4 | 12 (RightKeyBit) | 0 |
| A | 0 | 64–127 (LaneA) | bit index |
| B′ | 0 | 128–191 (LaneB) | bit index |
| C″ | 0 | 192–255 (LaneC) | bit index |
| C″ | 1 | 256–319 (RdResidual) | bit index |
| C″ | 2 | 320–383 (RamResidual) | bit index |
| C″ | 3 | 384–447 (NextPCResidual) | bit index |

**What the lane lemma proves.** `Lane.holds_witness_iff` in `Lane/Relation.lean` states that, for the witness assembled from words and bits (`Lane.LaneWords.witness`), all 64 row equations hold exactly when the cycle relation `Lane.CycleRelation` holds: `LaneA AND LaneB = LaneC` bitwise, the register, RAM and next-PC residual words are zero, the 11-bit control residual is zero, and `LessThan` equals bit 0 of `LaneA` AND `RightKeyBit`. It is the paper's Lane lemma (`lem:piop-lane`); the assembly from bits supplies its bitness premise, and the bridge from field elements to Lean bits comes before it is applied.

**Variants.** The base path (`Configuration::RV64I`) has 45 dense variant selectors out of the 48 variants of `Variant::ALL` (51 catalogue slots, counting the retired discriminants that `Variant::ALL` skips). Every variant's row selects its Variant router line through `Variant`; the Shift, Memory, Compare and Branch routers read a variant only when its line has a digit in their kind selector (`ShiftKind`, `AccessKind`, `KeyKind`, `Branch`), and the table names that digit. A dot means the router does not read the variant.

| Variant | Selector | Rails | Shift | Memory | Compare | Branch |
| --- | --- | --- | --- | --- | --- | --- |
| `ADD` | 0 | adder | · | · | · | · |
| `SUB` | 1 | adder | · | · | · | · |
| `ADDW` | 2 | adder | · | · | · | · |
| `SUBW` | 3 | adder | · | · | · | · |
| `AND` | 4 | and | · | · | · | · |
| `OR` | 5 | and | · | · | · | · |
| `XOR` | 6 | none | · | · | · | · |
| `SLT` | 7 | compare | · | · | SignedCombined | · |
| `SLTU` | 8 | compare | · | · | UnsignedCombined | · |
| `SLL` | 9 | none | SLL | · | · | · |
| `SRL` | 10 | none | SRL | · | · | · |
| `SRA` | 11 | none | SRA | · | · | · |
| `SLLW` | 12 | none | SLLW | · | · | · |
| `SRLW` | 13 | none | SRLW | · | · | · |
| `SRAW` | 14 | none | SRAW | · | · | · |
| `LB` | 15 | adder | · | LB | · | · |
| `LH` | 16 | adder | · | LH | · | · |
| `LW` | 17 | adder | · | LW | · | · |
| `LD` | 18 | adder | · | LD | · | · |
| `LBU` | 19 | adder | · | LBU | · | · |
| `LHU` | 20 | adder | · | LHU | · | · |
| `LWU` | 21 | adder | · | LWU | · | · |
| `SB` | 22 | adder | · | SB | · | · |
| `SH` | 23 | adder | · | SH | · | · |
| `SW` | 24 | adder | · | SW | · | · |
| `SD` | 25 | adder | · | SD | · | · |
| `BEQ` | 26 | compare | · | · | Equality | Equal |
| `BNE` | 27 | compare | · | · | Equality | NotEqual |
| `BLT` | 28 | compare | · | · | SignedRs2 | Less |
| `BGE` | 29 | compare | · | · | SignedRs2 | NotLess |
| `BLTU` | 30 | compare | · | · | UnsignedRs2 | Less |
| `BGEU` | 31 | compare | · | · | UnsignedRs2 | NotLess |
| `JAL` | 32 | none | · | · | · | · |
| `JALR` | 33 | adder | · | · | · | · |
| `AUIPC` | 34 | none | · | · | · | · |
| `NOOP` | 35 | none | · | · | · | · |
| `ECALL` | 36 | none | · | · | · | · |
| `EBREAK` | 37 | none | · | · | · | · |
| `JAL_X0` | 38 | none | · | · | · | · |
| `JALR_X0` | 39 | adder | · | · | · | · |
| `LOAD1_X0` | 40 | adder | · | · | · | · |
| `LOAD2_X0` | 41 | adder | · | · | · | · |
| `LOAD4_X0` | 42 | adder | · | · | · | · |
| `LOAD8_X0` | 43 | adder | · | · | · | · |
| `SUCCESS` | 44 | none | · | · | · | · |

The other 3 catalogue variants are outside the base path. Each variant with listed add-ons requires one of them. Any add-on listed for `ADVICE` enables it. The 2 variants with no listed add-ons are the retired `CAPADDR` and `CAPRET` variants. They have no selector because `Configuration::capture` is false for every configuration (`crates/binary-jolt-arith/src/configuration/port.rs::Configuration::capture`).

| Variant | Add-ons that enable it |
| --- | --- |
| `CAPADDR` |  |
| `CAPRET` |  |
| `ADVICE` | M, Zbc, Xgf128, Xkeccak, Xbigint |

## Constraints

The constraint entries. Each is one `Prop` of `Protocol/Constraints.lean` with the entry's name, stated on the committed table `bits : Fin T → Fin 256 → R` and the public data through the `Tables` definitions of the polynomial tables above. `ConstraintEquations` groups the entries under batch names in wire order and gives `BitsBoolean` a separate field. `IdealTrace` holds four facts about an ideal trace. The related batches and Rust files identify the sampled checks or computations that motivate each proposition. The generator checks the Lean grouping against the batch table and checks that the files exist. A replay consequence uses the listed entries and the public statement.

- A theorem deriving `RoutedWitnessMatches` from verifier acceptance remains open. `Router.Slots.run_sound` relates the sampled lane-factor claims to five router-fold claims, as in `crates/binary-jolt-verifier/src/claims/router_short_lane.rs::RouterShortLaneSymbolic`.
- `ColumnClaimsCorrect` asserts correctness of each column value at the terminal point. The values enter at `reduce.cycles` (`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream`). Rust authenticates their folded partial evaluations at the final opening (`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream`, `crates/binary-jolt-verifier/src/whir/bridge.rs::slice_claims`).
- On the embedding of a Boolean table, `positionSelected_of_oneHot` combines the two one-hot position digits into a position. `bytecodeRowSelected_bytecodeIndex` uses one-hot bytecode chunks to identify the single row selected by `Tables.fetch`. In characteristic two, `pcSuccessor_holds` follows from the definition of `Tables.nextPC` as the next fetched PC with the public final PC at the boundary. `initialMemory_holds` follows from the empty history at cycle zero in `Tables.regVal` and `Tables.ramVal`.
- `chunksOneHot_iff_mirrorResidual` equates one-hotness with each chunk residual being the zero polynomial. Rust checks a weighted sum of sampled mirror products in `reduce.cycles` (`crates/binary-jolt-verifier/src/claims/chunk_mirror.rs::ChunkMirrorSymbolic`, `crates/binary-jolt-verifier/src/stages/reduce/cycles/chunk_mirror.rs::ChunkMirror::mirror_input`).

| Entry | Lean | Held by | Proof plan | Rust | Theorems |
| --- | --- | --- | --- | --- | --- |
| Lane rows | `LaneRowsHold` | `ConstraintEquations.spartanOuter`, `SpartanOuterEntries.laneRows`, `IdealTrace.rows` | `spartan.outer` | `stages/spartan/lane/spartan_outer.rs`, `claims/spartan_outer.rs`, `stages/router/slots/lane.rs`, `claims/router_short_lane.rs` | `laneWitness_placeholders` |
| Routed witness equals the lane witness at every routed column | `RoutedWitnessMatches` | `ConstraintEquations.routerSlots`, `RouterSlotsEntries.routedWitness` | `router.slots` reduces the sampled factor claims | `claims/router_short_lane.rs`, `claims/router_cycle.rs`, `stages/router/cycles/verify.rs`, `public/routes.rs` | none |
| Chunk one-hotness | `ChunksOneHot` | `ConstraintEquations.reduceCycles`, `ReduceCyclesEntries.chunksOneHot`, `IdealTrace.oneHot` | `reduce.cycles` checks the weighted mirror sum | `claims/chunk_mirror.rs`, `stages/reduce/cycles/chunk_mirror.rs` | `chunksOneHot_iff_mirrorResidual` |
| Position digits and the Lean position bound | `PositionSelected` | `ConstraintEquations.routerCycles`, `RouterCyclesEntries.position` | Consequence of one-hot chunks | `claims/router_cycle.rs`, `claims/chunk_mirror.rs` | none |
| RAM digits and the Lean RAM index bound | `RamWordSelected` | `ConstraintEquations.reduceCycles`, `ReduceCyclesEntries.ramWord` | `reduce.cycles` | `claims/chunk_mirror.rs`, `claims/ram/ra_product.rs` | `Tables.ramRa_oneHot`, `ramWordSelected_ramIndex` |
| Public bytecode selection | `BytecodeRowSelected` | `ConstraintEquations.routerCycles`, `RouterCyclesEntries.bytecodeRow` | Consequence of one-hot chunks | `claims/bytecode_read.rs`, `stages/memory/bytecode/verify.rs`, `public/bytecode.rs`, `stages/reduce/cycles/bytecode_read_cycle.rs` | `Tables.bcRa_oneHot`, `bytecodeRowSelected_bytecodeIndex` |
| Register reads and value history | `RegisterReads` | `ConstraintEquations.routerCycles`, `RouterCyclesEntries.registerReads` | `router.cycles`, `memory.read`, `memory.value`, `memory.bytecode` | `claims/registers_read_checking.rs`, `claims/val_evaluation.rs`, `stages/memory/read/registers_read_checking.rs`, `stages/memory/value/val_evaluation.rs` | `registerReads_iff_oneHot` |
| Destination write and register zero. Replay consequence: the register-zero invariant follows only in the replay argument, which also uses the zero genesis of `InitialMemory`, the normalized no-write variant of the public bytecode (`BytecodeRowSelected`), the zero destination value for a non-store from `LaneRowsHold`, and induction with the old value of `RegisterReads` | `RegisterWrite` | `ConstraintEquations.routerCycles`, `RouterCyclesEntries.registerWrite` | `router.cycles`, `memory.value`, `memory.bytecode` | `claims/router_cycle.rs`, `claims/val_evaluation.rs`, `claims/bytecode_read.rs` | `Tables.regVal_succ` |
| RAM reads, updates and address bounds. Replay consequence: the access-window bound (`Rv64i.Window.locate`) follows only in the replay argument, which also uses the access address and alignment equations of `LaneRowsHold`, the public statement's layout checks that 8 divides `lowestAddress` and that `lowestAddress` $+\,8K\le2^{64}$, and $k_j<K$ and $d_0<8$ from `ChunksOneHot` and `RamWordSelected` | `RamAccess` | `ConstraintEquations.routerCycles`, `RouterCyclesEntries.ramAccess` | `router.cycles`, `memory.read`, `memory.value`, `reduce.cycles` | `claims/ram/read_checking.rs`, `claims/val_evaluation.rs`, `claims/ram/ra_product.rs` | none |
| Successor | `PcSuccessor` | `ConstraintEquations.routerCycles`, `RouterCyclesEntries.pcSuccessor` | Identity for the next fetched PC and final PC | `claims/bytecode_read.rs`, `stages/memory/bytecode/verify.rs`, `stages/reduce/cycles/bytecode_read_cycle.rs` | `pcSuccessor_holds` |
| Entry PC | `EntryPc` | `ConstraintEquations.memoryBytecode`, `MemoryBytecodeEntries.entryPc`, `IdealTrace.entry` | `memory.bytecode`, `reduce.cycles` | `claims/bytecode_read.rs`, `stages/reduce/cycles/bytecode_read_cycle.rs` | none |
| Final PC and halt kind | `FinalRowHalts` | `ConstraintEquations.memoryBytecode`, `MemoryBytecodeEntries.finalRow` | `memory.bytecode`, `reduce.cycles` | `stages/memory/bytecode/verify.rs`, `claims/bytecode_read.rs`, `crates/binary-jolt-verifier/src/statement.rs` | `Tables.PublicRows.pc_finalRow` |
| Final I/O agreement | `OutputsAgree` | `ConstraintEquations.memoryRead`, `MemoryReadEntries.outputs`, `IdealTrace.outputs` | `memory.read`, `memory.value` | `claims/ram/output_check.rs`, `claims/val_evaluation.rs` | none |
| Initial register and RAM values | `InitialMemory` | `ConstraintEquations.memoryValue`, `MemoryValueEntries.initialMemory` | Identity at cycle zero | `claims/val_evaluation.rs`, `stages/memory/value/verify.rs`, `public/ram_init.rs` | `initialMemory_holds` |
| Booleanity of the commitment | `BitsBoolean` | `ConstraintEquations.commitment` | Commitment premise | `crates/binary-jolt-verifier/src/commitment.rs`, `crates/binary-jolt-verifier/src/whir` | none |
| Authentication of committed functionals and the opening interface | `ColumnClaimsCorrect` | `ConstraintEquations.routerCycles`, `RouterCyclesEntries.columnClaims` | `reduce.cycles` supplies the row. The final opening authenticates its folded partials. | `claims/bits_reduction.rs`, `stages/reduce/cycles/bits_reduction.rs`, `stages/reduce/cycles/mod.rs`, `crates/binary-jolt-verifier/src/verifier.rs`, `whir/bridge.rs` | none |

## Claim flow

A member produces the openings that its output expression mentions and consumes those that its input expression mentions. Each edge below passes one opening from its producer (the first member in wire order that produces it) to a consumer, in the order of `Flow.edges`: consumers in wire order, and each consumer's openings in first-use order. Every consumed opening comes from an earlier batch or is an external input.

| Consumer | Opening | Producer |
| --- | --- | --- |
| `routerShort` | `az@spartanOuter` | `spartanOuter` |
| `routerShort` | `bz@spartanOuter` | `spartanOuter` |
| `routerShort` | `cz@spartanOuter` | `spartanOuter` |
| `routerCycleVariant` | `routerFold(variant)@routerShort` | `routerShort` |
| `routerCycleShift` | `routerFold(shift)@routerShort` | `routerShort` |
| `routerCycleMemory` | `routerFold(memory)@routerShort` | `routerShort` |
| `routerCycleCompare` | `routerFold(compare)@routerShort` | `routerShort` |
| `routerCycleBranch` | `routerFold(branch)@routerShort` | `routerShort` |
| `registersReadChecking` | `rs1Value@routerCycleVariant` | `routerCycleVariant` |
| `registersReadChecking` | `rs2Value@routerCycleVariant` | `routerCycleVariant` |
| `registersReadChecking` | `rdPreValue@routerCycleVariant` | `routerCycleVariant` |
| `ramReadChecking` | `ramReadValue@routerCycleMemory` | `routerCycleMemory` |
| `registersValEvaluation` | `registersVal@registersReadChecking` | `registersReadChecking` |
| `ramValEvaluation` | `ramVal@ramReadChecking` | `ramReadChecking` |
| `ramValEvaluation` | `ramFinal@ramOutputCheck` | `ramOutputCheck` |
| `bytecodeReadAddress` | `imm@routerCycleVariant` | `routerCycleVariant` |
| `bytecodeReadAddress` | `fallThroughPC@routerCycleVariant` | `routerCycleVariant` |
| `bytecodeReadAddress` | `pcPlusImm@routerCycleVariant` | `routerCycleVariant` |
| `bytecodeReadAddress` | `pc@routerCycleVariant` | `routerCycleVariant` |
| `bytecodeReadAddress` | `variant@routerCycleVariant` | `routerCycleVariant` |
| `bytecodeReadAddress` | `shiftKind@routerCycleShift` | `routerCycleShift` |
| `bytecodeReadAddress` | `accessKind@routerCycleMemory` | `routerCycleMemory` |
| `bytecodeReadAddress` | `keyKind@routerCycleCompare` | `routerCycleCompare` |
| `bytecodeReadAddress` | `branch@routerCycleBranch` | `routerCycleBranch` |
| `bytecodeReadAddress` | `rs1Ra@registersReadChecking` | `registersReadChecking` |
| `bytecodeReadAddress` | `rs2Ra@registersReadChecking` | `registersReadChecking` |
| `bytecodeReadAddress` | `rdWa@registersReadChecking` | `registersReadChecking` |
| `bytecodeReadAddress` | `rdWa@registersValEvaluation` | `registersValEvaluation` |
| `bytecodeReadAddress` | `store@registersValEvaluation` | `registersValEvaluation` |
| `bytecodeReadAddress` | `nextPC@routerCycleVariant` | `routerCycleVariant` |
| `bytecodeReadCycle` | `bytecodeAddressClaim@bytecodeReadAddress` | `bytecodeReadAddress` |
| `ramRaProduct` | `ramRa@ramReadChecking` | `ramReadChecking` |
| `ramRaProduct` | `ramRa@ramValEvaluation` | `ramValEvaluation` |
| `bitsReduction` | `variantBits@routerCycleVariant` | `routerCycleVariant` |
| `bitsReduction` | `posRa0@routerCycleShift` | `routerCycleShift` |
| `bitsReduction` | `posRa1@routerCycleShift` | `routerCycleShift` |
| `bitsReduction` | `shouldBranch@routerCycleBranch` | `routerCycleBranch` |
| `bitsReduction` | `inc@registersValEvaluation` | `registersValEvaluation` |

The openings that no edge carries fall into five classes, as in `Flow.lean`.

- External inputs, consumed but produced by no member: `ramInitialImage@imageInitEval`. The verifier computes them from public data.
- Aliased outputs, which the verifier checks equal to their canonical opening: `rs2Value@routerCycleShift`, `rdPreValue@routerCycleMemory`, `posRa0@routerCycleMemory`, `rs1Value@routerCycleCompare`, `rs2Value@routerCycleCompare`, `imm@routerCycleCompare`, `posRa0@routerCycleCompare`, `posRa1@routerCycleCompare`, `fallThroughPC@routerCycleBranch`, `pcPlusImm@routerCycleBranch`, `store@ramValEvaluation`, `inc@ramValEvaluation`.
- Static openings, evaluated from the public bytecode: `bytecodeColumn(i)@bytecodeReadAddress for i = 0..44`.
- Projected openings, checked as affine projections of the committed row: `bytecodeRaChunk(i)@bytecodeReadCycle for i = 0..m_bc−1`, `ramRaChunk(i)@ramRaProduct for i = 0..m_ram−1`, `mirrorChunk(i)@chunkMirror for i = 0..N_cert−1`, `mirrorFlip(i)@chunkMirror for i = 0..N_cert−1`.
- Committed openings, the final openings against the commitment: `column(i)@bitsReduction for i = 0..255`.

Rust also reports aliases whose aliased side no member produces. `Flow.aliasedOutputs` leaves them out, since the output expression of the member that lists them never mentions that opening.

There are none.

## Coverage ledger

One row per item of the Lean model, with the check that keeps Lean and Rust in agreement and the file that performs it. Lean files are under `BinaryJoltQed/BinaryJoltQed/` and Rust files under the repository root; the generator checks that each file in column Checked in exists, except the files it generates itself, which it exempts from this check because the check runs before the same run writes them. The last column names the Lean theorems proved about the item. The check kinds, strongest first:

- **generated and proved equal** (1 row): Rust generates the Lean data and a Lean theorem proves it equal or equivalent to the hand-written definition.
- **generated and compared by a guard** (5 rows): Rust generates the Lean data, and a check on each side (a Lean `#guard` or `run_meta`, or a generator self-check before it writes) compares it with an independent source.
- **exhaustive test** (2 rows): a generated test compares Lean with Rust on every input of a finite domain.
- **sampled test** (15 rows): a generated test compares Lean with Rust at seeded inputs.
- **audited by reading** (7 rows): the Lean definition is hand-written and was read against the Rust code; nothing compares them mechanically.
- **declaration-existence check** (1 row): a generated `#check` fails unless each named Lean declaration exists; it compares nothing with Rust.
- **outside the model** (3 rows): neither a Lean statement nor a test covers it.

| Item | Lean | Rust | Check kind | Checked in | Proved in Lean |
| --- | --- | --- | --- | --- | --- |
| Id enums (31 enums) | `RelationId`, `PolynomialId`, `OpeningId`, `DerivedId`, `ChallengeId`, `checkCtorTags` | `crates/binary-jolt-verifier/src/ids.rs`, `crates/binary-jolt-verifier/src/ids` | generated and compared by a guard | `Protocol/Catalogue/Ids.lean`, `crates/binary-jolt-lean-gen/src/protocol/catalogue.rs`, `crates/binary-jolt-lean-gen/tests/current.rs` | `basePath_length` |
| Base-path classification: committed 6 of 7 constructors, virtual 32 of 46 constructors, static 1 of 2 constructors | `basePath`, `CommittedPolynomial.basePathTags`, `VirtualPolynomial.basePathTags`, `StaticPolynomial.basePathTags` | the scopes of the exhaustive `match`es, compared with the ids that the base-path members use | generated and compared by a guard | `Tests/Protocol/Batches.lean`, `crates/binary-jolt-lean-gen/src/protocol/ids.rs` | none |
| Batch order, rounds, degree caps and member windows, for every trace exponent and chunk layout in the one-sheet RV64I scope (256 committed columns; the Lean `bitsReduction` entry does not model the 512 columns of a two-sheet layout) | `batches`, `Batch`, `Member` | `proof::geometry_for_layout` at each sample's exact layout for the batch order, and each batch value's `geometry()` for its rounds, degree cap and member windows, checked equal to that schedule (`crates/binary-jolt-verifier/src/proof.rs`, `crates/binary-jolt-verifier/src/proof/schedule.rs`), the `SumcheckBatch` structs; the generator also recomputes each batch's rounds and each member's offset from the members' `SymbolicSumcheck::rounds()` and the alignment rule | sampled test | `Tests/Protocol/Batches.lean`, `crates/binary-jolt-lean-gen/src/protocol/batches.rs`, `crates/binary-jolt-lean-gen/src/protocol/windows.rs` | `Batches.relations_batches`, `Batches.rounds_spartanOuter`, `Batches.rounds_memoryRead`, `Batches.windows_memoryRead`, `Batches.rounds_reduceCycles`, `Batches.windows_reduceCycles`, `Batches.batches_fit`, `Batches.batches_tail` |
| Member claim expressions and aliases (17 members, input and output) | `Expr.eval`, `batches` | `SymbolicSumcheck::input_expression`, `output_expression`, `ConcreteSumcheck::aliased_output_openings`, `Expr::evaluate` (`upstream/crates/jolt-claim-expr/src/claims.rs`); the test compares every expression and alias list at each sample layout and evaluates the expressions at seeded field values at one | sampled test | `Tests/Protocol/Batches.lean`, `Tests/Protocol/Expected.lean`, `Tests/Protocol/Expr.lean` | none |
| Claim flow: edges and the five classes of openings (`externalInputs` holds the openings that a member consumes and no member produces; the other four classes are unconsumed outputs) | `Flow.edges`, `Flow.externalInputs`, `Flow.aliasedOutputs`, `Flow.staticOpenings`, `Flow.projectedOpenings`, `Flow.committedOpenings` | computed again from the Rust members by the generator, which writes every edge and each class at every sample layout into a Lean test | generated and compared by a guard | `Tests/Protocol/Flow.lean`, `Protocol/Catalogue/Flow.lean`, `crates/binary-jolt-lean-gen/src/protocol/flow.rs` | none |
| Succinct polynomial `eq` | `eq` | `eq` in `crates/binary-jolt-verifier/src/points.rs` | sampled test | `Tests/Protocol/Succinct.lean` | `eq_eq_eqTilde`, `eq_bits` |
| Succinct polynomial `lt` | `lt` | `lt` in `crates/binary-jolt-verifier/src/points.rs` | sampled test | `Tests/Protocol/Succinct.lean` | `lt_bits`, `lt_eq_MLE` |
| Succinct polynomial `next` | `next` | `next` in `crates/binary-jolt-verifier/src/points.rs` | sampled test | `Tests/Protocol/Succinct.lean` | `next_bits`, `next_eq_MLE` |
| Succinct polynomial `lift` | `lift` | `lift` in `crates/binary-jolt-verifier/src/points.rs` | sampled test | `Tests/Protocol/Succinct.lean` | `lift_bits` |
| Succinct polynomial `chunkEval` | `chunkEval` | `chunk` in `crates/binary-jolt-verifier/src/points.rs` | sampled test | `Tests/Protocol/Succinct.lean` | none |
| Succinct polynomial `mirrorTarget` | `mirrorTarget` | `mirror_target` in `crates/binary-jolt-arith/src/mirror.rs` | sampled test | `Tests/Protocol/Succinct.lean` | `mirrorTarget_eq_eval_target` |
| Committed column map and chunk placement, at every sample layout | `Layout.fixedColumns`, `Layout.chunkStart`, `Layout.chunkColumn`, `Layout.usedColumns`, `Layout.constraintChunks` | `Layout` (`crates/binary-jolt-arith/src/layout.rs`) | exhaustive test | `Tests/Protocol/Layout.lean` | `Layout.fixed_columns_distinct`, `Layout.chunkColumn_lt_width`, `Layout.chunkColumn_injective` |
| Chunk decoders of a committed row | `Layout.ramIndex`, `Layout.bytecodeIndex` | `Layout::ram_index` and `Layout::bytecode_index` (`crates/binary-jolt-arith/src/layout.rs`) | sampled test | `Tests/Protocol/Layout.lean` | none |
| Committed tables (6 of 7 constructors) | `CommittedPolynomial.table` | the committed row and its functionals (`crates/binary-jolt-arith/src/layout.rs`, `crates/binary-jolt-verifier/src/stages/reduce/cycles/bits_reduction.rs`) | audited by reading | `Protocol/Catalogue/Semantics.lean` | none |
| Virtual tables (32 of 46 constructors) | `VirtualPolynomial.table` | the opening points of each stage (`derive_opening_points`, `crates/binary-jolt-verifier/src/stages`) | audited by reading | `Protocol/Catalogue/Semantics.lean` | `Tables.bcRa_oneHot`, `Tables.ramRa_oneHot`, `Tables.regVal_succ` |
| Static tables (1 of 2 constructors): `bytecodeColumn i` is column `i` of the packed sheet. The catalogue guards test which constructors the table function classifies as `none` (`staticNone`). `Tests/Exec/Fetched.lean` checks each static column on the fixture rows | `StaticPolynomial.table` | the 256 columns that `packed_bytecode_columns` evaluates (`crates/binary-jolt-verifier/src/public/bytecode.rs`) | audited by reading | `Protocol/Catalogue/Semantics.lean` | none |
| Packed bytecode sheet, computed from the public rows. A test compares every bit of 164 sampled rows (5 seeded tables: a short program, one row per rv64i variant, invalid rows, a PC carry across bit 32, access rows at U and U+1, and a codec-only fixture with four directly assigned PCImm targets, one per window position) with `Codec::encode`, and decides `RowsEncoded` on the 4 synthetic tables with canonical PCImm values. `RowsEncoded` stays a premise of `EvalContext` for other rows | `packedSheet`, `RowsEncoded`, `RowsEncoded.target`, `EvalContext.encoded`, `EvalContext.pcRange`, `EvalContext.dims` | `Codec::encode` (`crates/binary-jolt-arith/src/codec.rs`) | sampled test | `Tests/Protocol/Bytecode.lean`, `Tests/Protocol/BytecodeFolds.lean`, `Protocol/Bytecode.lean`, `Protocol/Catalogue/Semantics.lean`, `crates/binary-jolt-lean-gen/src/protocol/bytecode_tables.rs` | none |
| Public bytecode folds (router, read, val, entry, next). A test compares them with Rust's reconstruction from the sheet columns at seeded points and distinct seeded coefficients, on 3 tables of 16, 8 and 8 rows, one table with a PC carry across bit 32. The universal packed-row equality and source normalisation remain unproved; `RowsEncoded` is the premise a proof would use | `EvalContext.bytecodeFolds` | `BytecodeWeights::from_columns` at `BytecodeReadAddress::public_weights`, applied to `packed_bytecode_columns` of `Codec::encode`'s sheet (`crates/binary-jolt-verifier/src/public/bytecode.rs`) | sampled test | `Tests/Protocol/BytecodeFolds.lean`, `crates/binary-jolt-lean-gen/src/protocol/bytecode_tables.rs` | none |
| Checked final row. A test compares it with Rust on aligned, misaligned, below base, last-row and past-last-row final PCs, at 4 tables | `Tables.PublicRows.finalRow` | `check_final_pc`, through `BytecodeReadAddress::new` and `final_index` (`crates/binary-jolt-verifier/src/statement.rs`, `crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs`) | sampled test | `Tests/Protocol/Bytecode.lean`, `Tests/Protocol/BytecodeFolds.lean`, `crates/binary-jolt-lean-gen/src/protocol/bytecode_tables.rs` | `Tables.PublicRows.pc_finalRow` |
| `EqFinal` at the checked final row. A test compares it with Rust at the seeded points of the folds, on 3 tables of 16, 8 and 8 rows | `BytecodeAddressDerived.value` | `eq_final`, through `derive_output_term` (`crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs`) | sampled test | `Tests/Protocol/BytecodeFolds.lean`, `crates/binary-jolt-lean-gen/src/protocol/bytecode_tables.rs` | none |
| Public halt check at the final row (`FinalRowHalts`). The generator emits 13 theorems on fixtures with 3 tables of 16, 8 and 8 rows. At the row selected by `check_final_pc`, the theorem states `FinalRowHalts` if Rust's `HaltSuccessor::row_value` is 1 and `¬ FinalRowHalts` otherwise. Lean proves each concrete case by `decide +kernel`. The cases include SUCCESS with panic bit 0, EBREAK with panic bit 1, SUCCESS with panic bit 1, a valid row that is no halt, and an in-range hole, wherever the table has the row | `FinalRowHalts` | The test oracle is `HaltSuccessor::row_value` (`crates/binary-jolt-verifier/src/public/bytecode/halt.rs::HaltSuccessor::row_value`). The verifier checks the packed row with `HaltSuccessor::matches_encoded` (`crates/binary-jolt-verifier/src/public/bytecode/halt.rs::HaltSuccessor::matches_encoded`, called by `crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt`). | sampled test | `Tests/Protocol/BytecodeFolds.lean`, `crates/binary-jolt-lean-gen/src/protocol/bytecode_tables.rs` | none |
| Derived values; the tests check that every one the batches use is modelled at every sample layout, and the guards compare constructor tags (the result does not depend on the layout). At the sampled numeric payloads, which are only zero, an id is modelled exactly when its outer and inner constructors and every nested router and cycle-weight payload are base-path tags of `Ids.lean`. Constructor tags alone do not show that an index, such as a mirror index, is in bounds, and these guards do not check the index bounds of `DerivedId.modelled` | `DerivedId.value`, `DerivedId.modelled`, `Guard.batchesModelled`, `Guard.family` | `derive_input_term`, `derive_output_term` and `expected_output` (`crates/binary-jolt-verifier/src/stages`) | audited by reading | `Protocol/Catalogue/Semantics.lean`, `Protocol/Catalogue/Scope.lean`, `Tests/Protocol/Batches.lean` | `Guard.derivedChecks_layout` |
| Batching challenges; an excluded challenge resolves to zero | `ChallengeId.value`, `ChallengeId.modelled` | `draw_challenges` and the `*Challenges` structs (`crates/binary-jolt-verifier/src/claims`) | audited by reading | `Protocol/Catalogue/Semantics.lean`, `Protocol/Catalogue/Scope.lean` | none |
| Arities in the polynomial tables (all 39 base-path constructors) and point sizes in the succinct-family table. Each arity, and each succinct point size with a formula or a constant, is compared with the length of a point at which Rust opens a polynomial; the arity of `ramInitialImage` with the length of `memory_read.final_point()`, at which `memory.value` evaluates the image. The word slots are compared with the word weights that the router-cycle members derive at a random short point. The I/O suffix width $a-v_2(h)$ is evaluated from the representation the table prints: `io_mask` must equal `lt` on that suffix and differ from `lt` on the suffix one coordinate shorter, at seeded interior endpoints | none | each base-path member's `derive_opening_points` (`crates/binary-jolt-verifier/src/stages`), run at tagged batch points at every sample layout; `Output::final_point` of `memory.read`; the router-cycle members' `derive_output_term`; `public::io::io_mask` | generated and compared by a guard | `crates/binary-jolt-lean-gen/src/protocol/opening_points.rs`, `crates/binary-jolt-lean-gen/src/protocol/arity.rs`, `crates/binary-jolt-lean-gen/src/protocol/succinct_uses.rs` | none |
| Succinct-family uses (section Polynomials, Succinct families) | `DerivedId.value` | the derived-value terms and the verifier steps named in the table, under `crates/binary-jolt-verifier/src/` | audited by reading | `crates/binary-jolt-lean-gen/src/protocol/succinct_uses.rs` | none |
| Constraint entries (section Constraints) | `ConstraintEquations`, `IdealTrace` | the files of section Constraints, under `crates/binary-jolt-verifier/src/` | audited by reading | `Protocol/Constraints.lean` | `chunksOneHot_iff_mirrorResidual`, `ramWordSelected_ramIndex`, `bytecodeRowSelected_bytecodeIndex`, `registerReads_iff_oneHot`, `pcSuccessor_holds`, `initialMemory_holds`, `laneWitness_placeholders` |
| Batch grouping of the constraint entries: the fields of `ConstraintEquations`, of each batch structure and of `IdealTrace`, and the full type of each field, which must be the batch structure or entry `Prop` applied to the structure parameters that the generator's table names, with no further binders | `ConstraintEquations`, `IdealTrace` | the generator's table of entries associated with each batch | generated and compared by a guard | `crates/binary-jolt-lean-gen/src/protocol/ledger.rs`, `crates/binary-jolt-lean-gen/src/protocol/grouping.rs`, `Tests/Protocol/Catalogue.lean` | none |
| Lane router entries, all 512 columns (section Spartan outer in detail) | `Lane.routes`, `Lane.entry` | `lane_entry` (`crates/binary-jolt-arith/src/rows/lane.rs`) | exhaustive test | `Tests/Lane.lean` | none |
| The lane lemma: `Lane.Holds`, built on the generated routes, is equivalent to the hand-written `Lane.CycleRelation`; it says nothing about Rust's entries, which the row above compares | `Lane.Holds`, `Lane.CycleRelation` | none | generated and proved equal | `Lane/Relation.lean` | `Lane.holds_witness_iff` |
| Lean names on this page | every name in backticks that this page cites as a Lean declaration | none (the generator's name table lists the names) | declaration-existence check | `Tests/Protocol/Catalogue.lean`, `crates/binary-jolt-lean-gen/src/protocol/lean_names.rs` | none |
| Lane route tensors of `RoutedWitnessMatches` and the router column weights, RV64I: each router's entries at every sample layout and at two layouts with a width-2 RAM chunk (by count and fingerprint in Lean, and one by one through `ExportRoutes.lean` and `check-routes`), and the weights at a seeded point | `Routes.laneToggles`, `Routes.canonical`, `Routes.laneRoute`, `EvalContext.laneWeight` | `RouteTensors::lane` and `LaneWeights::column` (`crates/binary-jolt-verifier/src/public/routes.rs`, `crates/binary-jolt-verifier/src/public/routes/builder.rs`, `crates/binary-jolt-verifier/src/public/routes/lane.rs`) | sampled test | `Tests/Protocol/Routes.lean`, `crates/binary-jolt-lean-gen/src/protocol/route_export.rs` | none |
| Committed-program mode (`memory.image`) and the add-on relations | the tags outside `basePathTags` | `crates/binary-jolt-verifier/src/stages/memory/image`, `crates/binary-jolt-verifier/src/stages/link` | outside the model | none | none |
| The commitment and its opening (the premise `BitsBoolean`) | `BitsBoolean` | `crates/binary-jolt-verifier/src/commitment.rs`, `crates/binary-jolt-verifier/src/whir` | outside the model | none | none |
| Soundness of each batch's sum-check | none | `crates/binary-jolt-verifier/src/sumcheck.rs` | outside the model | none | none |
