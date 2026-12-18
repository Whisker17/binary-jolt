# Comparing the mask 3 protocol with the Rust verifier

The Lean script and the Rust verifier agree on the order of interactive
messages, challenges and checks in the cases below. This finding comes from
a manual source comparison for one execution of an admitted public program
without a separate advice commitment. The comparison stops at exact oracle
queries. It gives no proof that the Rust verifier implements the Lean
protocol or that a proof in bytes authenticates the answers to those queries.

The Lean script follows epoch 5. The Rust verifier implements format epoch 1,
which changes the checks of crossing loads and stores. A crossing record
commits no old RAM words, and `memory.read` draws no per-family comparison
point or scalar and reads no comparison target. Instead, `memory.read` draws one
fold for a shared virtual read target after γ. The port batch has no PortTable member,
and the cycle link of a crossing record carries its kind code and address but
no value. The [RAM](#ram) section and the crossing-family rows below therefore
describe the Lean script, not the current Rust verifier
(see the [format caveat](../trust.md#the-main-caveats)).

Start with the [theorem walkthrough](../reader-path.md) for the meaning of
the protocol. To repeat the comparison, read [`binaryJoltScript`](../../BinaryJoltQed/Piop/Composition/Defs/Script.lean)
beside `crates/binary-jolt-verifier/src/verifier.rs::verify_body`.
[ScriptSteps](../../BinaryJoltQed/Piop/Composition/Defs/ScriptSteps.lean)
defines each batch and [ScriptClaims](../../BinaryJoltQed/Piop/Composition/Defs/ScriptClaims.lean)
computes its inputs from earlier claims. Compare each draw and round degree
with the [error ledger](../../BinaryJoltQed/Piop/Ledger/Defs.lean).
The theorem [`binaryJoltScript_eq`](../../BinaryJoltQed/Piop/Composition/Proofs/Script.lean)
identifies two Lean descriptions of the protocol.
[`Configured.binaryJolt_eq`](../../BinaryJoltQed/Piop/Composition/Configured/Proofs/Agreement.lean)
connects the configured protocol at mask 3 to that equality. The [trust review](../trust.md)
explains the limits of that equality.

## Cases that change the script

A crossing load or store accesses two adjacent RAM words. A reservation
allocates space for records of a particular kind. A live record represents
an actual use. The header fixes the reservation even if the live count is zero.

Use t, a and b for the base-two logarithms of the trace length, RAM size in
words and bytecode table size. Write L and S for the indicators of reserved
crossing loads and stores, in that order, and f = L + S. A family is occupied
if it has a reservation. M in a formula is 1 if any integer instruction has a
reservation and 0 otherwise. Enabling the M extension alone does not imply
M = 1. Write c for the live count of a class and h = ceil(log₂ B) for the
number of coordinates at positive capacity B.

A rank is a record index. Virtual ranks complete a power-of-two domain
without occupying stored cells. A sheet is a block of 256 columns. Sheet
growth means that the records require sheets beyond the original trace.
The protocol first checks the M arithmetic (the front), then links its
claims to the trace. A gather combines claims about the same source.
Crossing records have their own checks for RAM accesses (ports).

The explicit script requires mask 3 (RV64IM_Zicclsm). To compare with masks
0–2, follow [`Configured.afterCommit`](../../BinaryJoltQed/Piop/Composition/Configured/Defs/Schedule.lean).
The cases below isolate individual choices. Admission can rule out particular
combinations of dimensions and policies.

| Case | Effect on the events | Rust |
|---|---|---|
| Masks 0 and 2, M disabled | Rust skips the M front and registration. The configured script has no M contribution. The Memory router uses one bit to select a word in mask 0 and two in mask 2. | `crates/binary-jolt-arith/src/configuration.rs::Addon`, `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body`, `crates/binary-jolt-verifier/src/public/routes.rs::word_bits` |
| Masks 1 and 3, enabled but unreserved | Rust constructs an empty front, rejects nonempty native endpoints without a pointer and drops the empty registration. Both masks use the batches without an M reservation. Enabled M still adds a bytecode Advice coefficient with zero input. | `crates/binary-jolt-verifier/src/bitz/front.rs::empty_front`, `crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register`, `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer`, `crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeConsumer::present`, `crates/binary-jolt-arith/src/configuration/port.rs::Configuration::adv` |
| Masks 1 and 3, M = 1 | The verifier selects the arithmetic by capacity, then binds the counts. It runs the integer checks even at total live count zero. These include the arithmetic front, membership, gather, certificate, record member and family reduction. Only masks 2 and 3 allow crossings. | `crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::prepare`, `crates/binary-jolt-verifier/src/statement/integer.rs::bind_m_counts`, `crates/binary-jolt-verifier/src/statement.rs::has_live_records`, `crates/binary-jolt-arith/src/configuration.rs::zicclsm` |
| Default and pinned profiles | The default policy rounds a count of 9 up to capacity 10. A profile may reserve an unused type. The prover rejects a profile that omits an active type or reserves too few records. Only integer entries include counts. Rust checks the declared types, capacities and integer bounds again. | `crates/binary-jolt-prover/src/family/capacity.rs::CapacityPolicy::capacity`, `crates/binary-jolt-prover/src/family/counts.rs::FamilyCallCounts::declarations`, `crates/binary-jolt-arith/src/family/capacity.rs::check_capacity`, `crates/binary-jolt-arith/src/family/capacity/maps.rs::Reserved::bind` |
| Crossing capacities 1, 3, 5 | The record points have 0, 2 and 3 coordinates. The rank spans have lengths `[1]`, `[2,1]`, `[4,1]`. At B = 3 the first two ranks each use 128 old-word bits, rank 2 starts a new piece and rank 3 is virtual. At B = 5 ranks 5–7 are virtual. Use each family's own h, including unequal capacities. | `crates/binary-jolt-verifier/src/statement/straddle.rs::straddle_geometry`, `crates/binary-jolt-arith/src/straddle/geometry.rs::Segment::pieces`, `crates/binary-jolt-arith/src/family/capacity/table.rs::RecordTable::rank_spans` |
| Exact or padded M allocation | All port rectangles precede M. With R allocated ranks, r = ceil(log₂ R) and N = Σc, live tiles cover `[0,N)`, allocated padding `[N,R)` and the virtual suffix `[R,2^r)`. In-word narrow reads select even cells. Wide reads interleave both halves or use separate upper spans. | `crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::place_native_prefix`, `crates/binary-jolt-arith/src/integer/placement.rs::with_live_counts`, `crates/binary-jolt-verifier/src/bitz/front.rs::advice_claims` |
| One or several exponent levels | Only multiple levels require the second oracle, its coefficients and partials, and a pending opening. This choice is independent of sheet growth. | `crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::commit_stream`, `crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream`, `crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` |

For mask 3, `afterCommitScript` selects `NoRecords.script` when M = 0
and `LivePlan.script` otherwise. Both can include crossing records.

**One reserved rank.** Let R = 1. Even with zero live records the verifier
selects `LivePlan.script`. The pointer exists and its record point has
r = 0 coordinates, just as for c = 1. Membership consumes no challenge
coordinates or nonce. For c = 0, both derived membership claims are zero.
The verifier still draws the gather coefficients for Advice and Imm in
addition to those for all native endpoints. The record member has no
rounds but the prover still sends its report. See
[`singleton_replay`](../../BinaryJoltQed/Piop/Integer/Bridge/Proofs/Bridge/Erasure.lean),
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::log_records`
and `crates/binary-jolt-verifier/src/bitz/bridge/classes.rs::membership_at`.

**Empty classes.** With mixed live and unused classes, each
reserved block keeps its endpoints. An empty advice read becomes a zero
functional with the original reported target, which the verifier must still
check (`crates/binary-jolt-verifier/src/bitz/front.rs::advice_claims`, `crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RecordReduction::planned_degrees`).

For example, reserve 128 DIV records and set c successively to 0, 1, 127,
128 and 0. At each step the verifier replaces the live tiles and counts.
The class point still has seven coordinates and the sparse degrees stay
fixed, just as if the verifier rebuilt the layout. Membership uses one
prefix span per set bit of c, hence 0, 1, 7, 1 and 0 spans. At the last
zero the verifier replaces the live read with a scalar zero and keeps the
claim. See `crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::bind_bigint_counts`,
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparseGeometry::bind_counts` and `crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::bind_m_counts`. Rust's advice test
uses this exact sequence (`crates/binary-jolt-verifier/src/bitz/front/capacity.rs::reserved_advice_uses_a_scalar_zero_after_rebinding`). A separate test compares cached and fresh schedules at B = 16
and checks rejection of 19 live records at capacity 18
(`crates/binary-jolt-verifier/src/bitz/prepared.rs::declared_div_capacity_controls_cached_sparse_rounds`).

## Reading the event lists

A batch combines one or more sum-checks (members) into one sum-check. The
host is the batch to which the verifier adds members. Its original members
are the native members. A target is the
starting claim for a member. A terminal check compares the final reduced
claim with the expression evaluated at the sampled point. We write eq
and lt for the multilinear extensions of equality and strict comparison on
bit strings. A fold is a linear combination.

D0, D1, … are zero-based draw indices **within a batch and layer**. A vector
occupies one index. Unless stated otherwise, omit an absent vector and number
the rest consecutively. Round j has its own index j starting at zero.
Except for raw words and the modular check, each field element belongs
to the binary field of size 2¹²⁸. The prover sends fresh values. The verifier
computes derived values without absorbing them separately into the transcript.
The prover first commits to the trace. Lean models this step by attaching
the witness as an oracle (`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body`).

* In an ordinary batch the verifier takes native targets first, then those
  of the added members. It absorbs only fresh targets and draws an independent
  mixing coefficient for each target, even for a single target or a member
  with zero rounds. The initial claim is the dot product of
  targets and coefficients. All native inputs
  here are derived, including the first five cycle folds
  (`crates/binary-jolt-verifier/src/stages/hosted.rs::begin`).
* Align the added members at the last round. Preserve the active rounds
  (windows) of the native members.
  Write d×n for n rounds of degree d. In round j take the maximum active
  degree d, with idle degree one. Read d coefficients in order 0,2,…,d,
  recover coefficient 1 from the current Boolean sum, draw one coordinate
  and evaluate. Rust expands equal-degree runs in the same order
  (`crates/binary-jolt-verifier/src/stages/hosted.rs::HostSchedule::merge_widths`, `crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_window`,
  `crates/binary-jolt-verifier/src/grinding.rs::visit_runs`).
* Read the reports in member order. Check the reduced claim against the sum
  of the terminal terms times their mixing coefficients and the product of
  1 − x[j] on each member's idle coordinates. A mismatch stops the host
  before output absorption. Append only wire outputs. The slot prefix and
  the deferred family below specify the two residuals explicitly
  (`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal`).
* For a grouped draw, omit empty groups. The **loss** is the factor in the
  error bound for a draw. A linear group has loss one and an ordinary
  evaluation point has loss equal to its dimension. Sum within a relation
  and take the largest sum over relations. The loss can differ from the
  number of coordinates
  (`crates/binary-jolt-verifier/src/grinding/phase.rs::loss`, `crates/binary-jolt-verifier/src/grinding/vector.rs::consume`).

## Reserved M front

`singleLevelFront` and `multilevelFront` use the same modular verifier.
The arithmetic front checks integer equations modulo a prime q, then
reduces the resulting bit query to claims on the committed tables. Let
m and n be the base-two logarithms of the slot count and bit count in the
selected layout. Let E be the equation count. These dimensions can differ
from the record dimension r.

| Order | Fields, predicate and next draw | Rust |
|---|---|---|
| Arithmetic layer 0 | With a fixed q the verifier makes no prime draw. Otherwise Lean models D0 as a uniform draw from the primes in the selected interval. For fixed q the joint draw is D0. For sampled q it is D1. Skip it if m + E − 1 = 0. Take m coordinates τ, then E − 1 equation coefficients. Prepend 1 to the coefficients to form η. The loss is m plus one if E > 1, otherwise m. | `crates/binary-jolt-verifier/src/bitz/plan/prime.rs::PrimeSource::choose`, `crates/binary-jolt-verifier/src/bitz/prime/mod.rs::replay`, `crates/binary-jolt-verifier/src/bitz/piop/verify.rs::run`, `crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::arithmetic_rows` |
| Record rounds | Start at zero. For j < m read canonical linear and quadratic coefficients, reconstruct the constant as claim − τ[j] times their sum and draw one wide residue. Read E canonical triples (left, right, output) at the resulting point. Check the η-weighted sum of left × right − output before λ, even at m = 0. | `crates/binary-jolt-verifier/src/bitz/piop/rounds.rs::reduce_stream`, `crates/binary-jolt-verifier/src/bitz/piop/verify.rs::check_residual` |
| Arithmetic layer 1 | D0 is λ of length 3E in triple order. Subtract each block's weighted constant from the λ-weighted sum of the triples. For j < n read canonical constant and quadratic coefficients, recover the linear coefficient by the Boolean sum and draw one wide residue. At `InnerCheck`, require the reduced claim to equal the final canonical value u times the coefficient evaluation. Both round degrees are two. | `crates/binary-jolt-verifier/src/bitz/piop/verify.rs::run`, `crates/binary-jolt-verifier/src/bitz/piop/query.rs::batched_claim`, `crates/binary-jolt-verifier/src/bitz/piop/rounds.rs::reduce_stream` |
| Exponent input | After `InnerCheck` succeeds, construct the coefficient tensor from the bit query, then commit the auxiliary payload if present. Read one raw 128-bit partial per terminal column. Check modulus and tensor dimensions, reduce the partials modulo q and check their weighted target before binding them. | `crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream`, `crates/binary-jolt-verifier/src/bitz/leaves.rs::query_tensor`, `crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::commit_stream`, `crates/binary-jolt-verifier/src/bitz/exponent/mod.rs::open_root` |
| Exponent roots | For k levels put F = 2k − 1, s = ceil(log₂ F) and C equal to the largest base-two logarithm of the column count. Draw C column coordinates, read and bind k − 1 asserted roots, derive the terminal root from the low column coordinates and partials, then draw s slot coordinates. Number nonempty points from D0. Duplicate each paired root, then place the terminal root, padding with ones. | `crates/binary-jolt-verifier/src/bitz/exponent/batch.rs::Batch::root_claim`, `crates/binary-jolt-verifier/src/bitz/exponent/mod.rs::open_root` |
| Exponent layer i | Run 4×(C + s + 2i) equality-factored rounds. Each reads coefficients 1 through 4, derives the constant from the parent coordinate and claim, then draws one coordinate. Read four children and check their product before layer D0, a two-coordinate selector. Insert it after the column coordinates and interpolate the children. When C + s + 2i = 0, skip only the rounds. Still check the product and draw both coordinates. | `crates/binary-jolt-verifier/src/bitz/exponent/gkr.rs::LayerVerifier::verify_rounds`, `crates/binary-jolt-verifier/src/bitz/exponent/batch.rs::BatchGeometry::layers`, `crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::PhaseTable::append_exponent_rows` |
| Exponent exit | Bind F fresh leaves. Check the slot interpolation with ones on unused slots and high rows. Combination remains D2 even when an earlier point is empty. Draw left, right, parity per nonterminal level, then left, parity for the terminal level. | `crates/binary-jolt-verifier/src/bitz/exponent/mod.rs::bind_leaves`, `crates/binary-jolt-verifier/src/bitz/exponent/batch.rs::check_leaf_claim`, `crates/binary-jolt-verifier/src/bitz/exponent/claims.rs::level_claim_kinds`, `crates/binary-jolt-verifier/src/bitz/front.rs::verify_exponent`, `crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::PhaseTable::append_exponent_rows` |
| Split | Combine repeated tables. Use original sources in compiler order, then auxiliary tables in first-use order. With at least two pieces, read all piece values. With one piece, derive its value from the adjusted target. With zero pieces, require that target to vanish. Check the sum against the combined value plus public constant before separating decoder, native, advice and auxiliary claims. | `crates/binary-jolt-verifier/src/bitz/leaves/compile.rs::classes_for_tables`, `crates/binary-jolt-verifier/src/bitz/leaves/compile/sizes.rs::original_sizes`, `crates/binary-jolt-verifier/src/bitz/leaves/compile/shared.rs::sources`, `crates/binary-jolt-verifier/src/bitz/leaves.rs::BoundLeaves::split_decoder`, `crates/binary-jolt-verifier/src/bitz/front.rs::verify_exponent` |

## Sparse draw and Spartan exit

Before the Spartan sum-check the verifier draws coefficients for the
integer checks in the table below. This is the sparse prologue, with
`prologueDraw` at D0. Concatenate the following slices
in block order. Here h is the block's log capacity. Check decoder class,
weight and size before drawing. After all blocks append one scalar per
auxiliary claim. Skip the entire vector when empty, for example a single-level
full-width MUL alone. Only positive loss uses the sparse tag. The loss is
the maximum of h + 7 per comparison, h + 6 per sign extension and one for
any decoder pieces or auxiliary claims (`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::draw`,
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream`, `crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::rows`).

| Member or obligation | Draw slice and derived target | Degree list, fresh report and terminal | Rust |
|---|---|---|---|
| Comparison | τ[h], ξ[6], α, β. Target zero. | 3×6, 2×6, 5×h. Left, right, right at position, digit 0, digit 1, keys differ, zero divisor, then sign for signed comparison only. Use record equality, the two digit factors and the bit and position factors of the comparison. Derive unused sign as zero. | `crates/binary-jolt-verifier/src/bitz/sparse.rs::comparison_selected` |
| Decoder | One scalar per matching quotient or gap piece in split order. Fold the piece values and their respective weights. | 2×(log₂ word width + 6), 4×h. Word, digit 0, digit 1. Multiply all three by the evaluated decoder weight. | `crates/binary-jolt-verifier/src/bitz/sparse.rs::EndpointValues::degrees` |
| Sign extension | τ[h], ξ[6] for each 32-bit result (W) class. | No member or fresh field. Register a zero destination claim comparing high bits with copies of bit 31. | `crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::draw`, `crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::sign_extension` |
| Auxiliary | One scalar per normalized auxiliary endpoint. Target is their dot product. | 2×V for V auxiliary variables. Read 128 partials. Multiply the combined weight by their interpolation on the low seven coordinates. | `crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::AuxSource::variables`, `crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::AuxDraw::terminal` |

For the comparison let D = left + right, P = digit 0 × digit 1,
K = keys differ and Z = zero divisor. The unsigned target U is 1 + Z.
For signed comparison multiply it by 1 + sign × (1 + K). At bit i and
position j the terminal is eq(τ, record) times the sum of

* α eq(ξ,i) P (K (lt(i,j) D + eq(i,j)) + D) and
* β eq(i,0) (P K rightAtPosition + eq(j,0) U).

The verifier compares the bits from most to least significant
(`crates/binary-jolt-verifier/src/bitz/sparse.rs::comparison_factors`).

`NoRecords.outer` and `jointOuter` draw D0 = τ[6+t] in lane then cycle
order, then D1 for Spartan followed by the listed members. Spartan has
target zero and degree 3×(6+t). Read Az, Bz, Cz before the added members' reports.
Its term is eq(τ, point) × (Az Bz + Cz). Use the native suffix for the six
lane coordinates and the cycle point r₁ even when another member starts earlier
(`crates/binary-jolt-verifier/src/stages/spartan/lane/verify.rs::from_log_T`, `crates/binary-jolt-verifier/src/claims/spartan_outer.rs::output_expression`,
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream`).

`LivePlan.registration` uses the verified reports without a new message.
Keep original native pieces, sign extensions, native comparison projections,
then normalized position digits in member order. The comparison left key is
native for unsigned remainder. Right keys, flags and optional sign use their
native sources. Route the remaining words to advice, including the decoder
word. Retain the same auxiliary point, partials and commitment for opening
(`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::register`, `crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::register`,
`crates/binary-jolt-verifier/src/bitz/leaves.rs::NormalizedLeaves::append_sparse`, `crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream`,
`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::AuxCommitted::into_pending`).

## Registration, routers and preparation

1. **Coverage with an M reservation.** Before membership Rust checks
   translated tensor lengths,
   adds one term per set bit of N to each of Advice and Imm and checks per-source
   and total sizes. Membership D0 draws r coordinates. Derive Advice as
   prefix mass and Imm as the tile-weighted opcode. Neither is sent.
   Gather D0 draws one scalar for **each occurrence** of a native endpoint
   then one each for Advice and Imm. Combine weights and values by source,
   then sort the distinct sources by code and check the prepared order.
   Let g be the number of distinct sources. Let u be the total number of
   column reads for these sources. Without an integer reservation both are zero
   (`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register`, `crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::translated_len`,
   `crates/binary-jolt-verifier/src/bitz/bridge/classes.rs::membership_at`, `crates/binary-jolt-verifier/src/bitz/bridge/verify.rs::combine_gathers`,
   `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer`). For r = 0 there is only one possible membership
   point. Omitting its draw consumes no field element or nonce and leaves
   the duplex state unchanged. Rust can still
   advance the phase cursor. The gather starts at the same tape position
   (`crates/binary-jolt-verifier/src/grinding/vector/stream.rs::Reading::phase`, `crates/binary-jolt-verifier/src/grinding/vector.rs::consume`,
   `crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::rows`, [`singleton_duplex`](../../BinaryJoltQed/Piop/Integer/Bridge/Proofs/Bridge/Erasure.lean)).
2. **Slots.** D0 draws lane A, lane B. Derive A·Az + B·Bz + Cz plus the
   control-one correction at the outer point. D1 draws the native scalar
   then g source scalars α. Run 2×17. With gathers, immediately after
   coordinate 5 read and bind one native exit e. Retain the difference
   between the running claim and e for the cycle gather. Continue on e
   for eleven rounds. There is no provider exit for crossing records.
   Without gathers there is no split. Read Variant, Shift, Memory, Compare,
   Branch folds once. Check their route-weighted sum times the native
   scalar and retain the 17-coordinate point x, its first six coordinates p
   and r₁
   (`crates/binary-jolt-verifier/src/stages/router/slots/verify.rs::from_upstream_with_routes`, `crates/binary-jolt-verifier/src/claims/router_short_lane.rs::input_expression`,
   `crates/binary-jolt-verifier/src/bitz/bridge/slots.rs::draw_mix`, `crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_inputs`,
   `crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_prefix`, `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body`).
3. **Cycles.** If f > 0, D0 draws (kind, address, value, record point[h])
   for each family, loss max(h + 1). Then read one fresh link target per
   family. Mix at D1, or D0 if f = 0. The 5 + M + f targets are the five
   derived folds, optional derived gather residual and the fresh link
   targets. Run 5×t to r₃. The five degrees are 3, 5, 4, 5, 4. The gather
   and links have degree two (`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::draw_links`,
   `crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleDraws::draw_groups`,
   `crates/binary-jolt-verifier/src/proof/router_cycle/stream.rs::CycleInputs::read`, `crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch`,
   `crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::CYCLE_DEGREE`).

The cycle report has three consecutive parts. [`CycleValues.expanded`](../../BinaryJoltQed/Piop/Integer/Bridge/Defs/Configured/Openings.lean)
and [`StraddleOpening.wireOutputs`](../../BinaryJoltQed/Piop/Integer/Bridge/Defs/Configured/Straddle.lean) give the first and last.

| Fresh fields in order | Derived uses and checks | Rust |
|---|---|---|
| Rs1, Rs2, RdPre, Imm, FallThroughPC, PCPlusImm, PC, NextPC, VariantBits, Variant, Advice if M, count for each occupied crossing, ShiftKind, Pos0, Pos1, RamRead, AccessKind, Inc if L, KeyKind, Branch, ShouldBranch | Use eq(r₁,r₃) throughout. Variant selects the eight words, constant, committed bits and counts. Shift uses Rs2, kind and both digits. Memory selects RamRead, RdPre and optional Inc with Pos0 and AccessKind. Compare selects Rs1, Rs2, Imm or one with KeyKind and both digits. Branch uses the two PC alternatives, Branch and ShouldBranch. Aliases reuse the same openings. | `crates/binary-jolt-verifier/src/proof/router_cycle.rs::LinkPresence::of_families`, `crates/binary-jolt-verifier/src/proof/router_cycle/stream.rs::CycleInputs::read_native`, `crates/binary-jolt-verifier/src/claims/router_cycle.rs::RouterCycleVariantSymbolic::output_expression`, `crates/binary-jolt-verifier/src/stages/router/cycles/router_cycle.rs::CycleGeometry::term` |
| g pushed weights, then u column reads if M | In order of source identifier use Rs1, Rs2, RdOut, optional ShouldBranch, JalrLowBit, KeysDiffer, Advice, Imm and position indicators as required. RdOut uses RdPre plus a separate Inc read, even if a load supplied native Inc. Read the overflow and difference columns when required and seven stored indicators per position digit. Reconstruct digit zero affinely. Check the gather term Σ αᵢ weightᵢ sourceᵢ at r₃. | `crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch`, `crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::native_claim`, `crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::SourceId::reads`, `crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::CycleGather::expected_final_claim` |
| If f > 0, code and relative address once, then one weight per family | Each term is weight × (kind coefficient × code + address coefficient × address + value coefficient × (RdPre + load-only Inc)). Check the combined terminal before appending native, gather and late wire values. | `crates/binary-jolt-verifier/src/proof/router_cycle/stream.rs::CycleOutputs::read_straddle`, `crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleCycleMember::wire_outputs`, `crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` |

With an M reservation, put P = 1 if any class uses comparison or decoding, K = 1
for any comparison and O = 1 for signed division, with zero otherwise.
Then g = 5 + 3P + K + O and u = 1 + 14P + K + O. P contributes the
zero-divisor flag and two digits. K and O each add one flag and one read.
These are distinct sources across the whole reservation
(`crates/binary-jolt-verifier/src/bitz/leaves/source.rs::LeafSource::of_class`, `crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::native_claim`,
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::SourceId::reads`, [`bridgePlan`](../../BinaryJoltQed/Piop/Ledger/Defs.lean)).

The following counts exclude the M fields. The second column lists the
fields in addition to the 18 common native outputs. All four cases retain two
bits for word selection in the Memory router when Zicclsm is enabled. See `crates/binary-jolt-verifier/src/public/routes.rs::word_bits`,
`crates/binary-jolt-verifier/src/public/routes/source_list.rs::source_words_for` and [`straddleWire_reconstructs`](../../BinaryJoltQed/Piop/Straddle/Proofs/Link.lean).

| L,S | Added native | Late | Link targets | Port members |
|---|---|---|---|---|
| 0,0 | 0 | 0 | 0 | 0 |
| 1,0 | load count, Inc | code, address, load weight | 1 | 9 |
| 0,1 | store count | code, address, store weight | 1 | 10 |
| 1,1 | load count, store count, Inc | code, address, load weight, store weight | 2 | 19 |

**Preparation.** Read one contribution if M, otherwise use zero. Check
equality to Advice (zero when absent) before absorbing the contribution.
Crossing counts do not enter this equation. Failure prevents every
certificate draw. If M = 0 skip the whole draw
(`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`, `crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage`,
`crates/binary-jolt-verifier/src/stages/router/cycles/ports/coverage.rs::check_port_advice_coverage`, `crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::check_advice_coverage`).

For a digit list w let H(w) be its length plus the number of widths above
one. In digit order take a mirror scalar when width exceeds one, then a
padding scalar for every digit (`crates/binary-jolt-verifier/src/stages/link/pointer.rs::MirrorCoefficients::draws`).
Certificate D0 concatenates g scalars, β, a point of length r, H(pointer)
scalars and u read scalars. The verifier folds the pushed weights plus β
times the contribution and forms the corresponding masked weight. It folds
the reads into one added column claim when u > 0, expanding Inc with eq(p,·).
There is no intervening absorb or grind. The shared loss is max(r + 3, 1),
with the read relation counted separately inside the maximum
(`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare`, `crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::column_claim`,
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::rows`).

## RAM

`ramRead` first requires Rs1, Rs2, RdPre and RamRead at the same (p,r₃).
For f = 0, D0 joins the output point τ[a] and the three register scalars
in that order. D1 draws protection γ and D2 mixes the three members.
For f > 0, D0 draws τ alone. For family i starting at zero, D(1+i)
draws the lane and h record coordinates then one port scalar, loss h + 2.
Immediately read and bind its comparison target **before** the next draw.
D(f+1) draws the three register scalars. D(f+2) draws the writer address
q[a] only if S, then γ, then f read folds. Protection loss is one for
load alone and a + 2 with a writer. D(f+3) mixes registers, RAM and output
(`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::verify_stream`,
`crates/binary-jolt-verifier/src/grinding.rs::PhaseTable::insert_read_phases`).
In epoch 1, the Rust verifier draws no family point or port scalar and reads no
comparison target. Its protection phase draws q[a] only if S, then γ, then
one fold for the virtual read target when a family reads virtually
(`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::groups`).

Run 3×(a+t) to address A and cycle r₄. Read Rs1Ra, Rs2Ra, RdWa,
RegistersVal, RamRa, RamVal, RamFinal, then f access shares and S protected
write shares. The three terms use the following windows
(`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::verify_stream`, `crates/binary-jolt-verifier/src/stages/memory/read/mod.rs::native_values`).

* Registers use the last five address bits and r₄. Fold the three source
  claims and the three corresponding address openings with the same
  coefficients. Multiply the latter by RegistersVal and cycle equality
  (`crates/binary-jolt-verifier/src/claims/registers_read_checking.rs::output_expression`,
  `crates/binary-jolt-verifier/src/stages/memory/read/registers_read_checking.rs::instance_point_offset`).
* RAM uses the whole point. Add the folded comparison targets to RamRead.
  Multiply RamVal by the sum of eq(r₃,r₄) RamRa and the access shares.
  With a writer add the protected write share times eq(r₃,r₄), γ, eq(q,A)
  and the protected mask at A. Keep γ times the mask for the value check
  (`crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingSymbolic::port_output`,
  `crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::protect`, `crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::output`).
* Output uses the first a coordinates and target zero. Its term is
  eq(τ,A) times the I/O mask times (RamFinal + public I/O value)
  (`crates/binary-jolt-verifier/src/stages/memory/read/ram_output_check.rs::point_offset`, `crates/binary-jolt-verifier/src/claims/ram/output_check.rs::output_expression`).

`ramValue` checks p and derives initialization I from the public image and
input. No image, continuation or advice subprotocol intervenes. D0 draws
(v,w) for v(RamVal + I) + w(RamFinal + I). The register coefficients are
fixed at (1,0). D1 mixes RegistersVal and the RAM claim. Run 4×t to r₅.
Read RdWa, Store, Inc, RamRa, then the store write share if S. Reuse Store
and Inc in RAM. With ℓ the earlier-cycle indicator, check the mixture of
ℓ RdWa (1 + Store) Inc and (vℓ + w)(RamRa Store Inc + write share) plus
the RAM correction v γ mask(A) eq(r₄,r₅) Store Inc inside the RAM term
(`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify`, `crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::verify_stream`,
`crates/binary-jolt-verifier/src/stages/memory/value/mod.rs::native_values`,
`crates/binary-jolt-verifier/src/stages/memory/value/val_evaluation.rs::draw_challenges`, `crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::output_expression`).

## Public bytecode and hosted records

`NoRecords.bytecode` and `Registration.bytecode` check the public final
row against the panic bit **before D0**. D0 takes coefficients for Imm,
FallThroughPC, PCPlusImm, PC, Variant, ShiftKind, AccessKind, KeyKind,
Branch, Rs1Ra, Rs2Ra, read RdWa, write RdWa, Store, entry, next and κ.
The next coefficient combines NextPC with the public final-PC term.
Append an Advice coefficient whenever M is **enabled**, even unreserved
(the input contribution is then zero). Append one shared code coefficient
if f > 0. No Exit or pair fields occur
(`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt`,
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeReadAddressSymbolic::input_expression`,
`crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs::BytecodeReadAddress::draw_challenges`, `crates/binary-jolt-arith/src/configuration/port.rs::Configuration::adv`).

If f > 0, D1 concatenates each family's flag folds (25 load, 10 store),
H(cycle) scalars, μ for store only, τ[h], one bound scalar and H(base)
scalars. No increment residual scalar occurs. Use a separate relation per
family. Mix at D2, or D1 without ports, in native, M record, load, store
order. There are 1 + M + 9L + 10S independent weights
(`crates/binary-jolt-arith/src/straddle.rs::Family::pairs`, `crates/binary-jolt-verifier/src/stages/reduce/ports/batch/draws.rs::draw_parameters`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs::validate_values`, `crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs::host_inputs`).

* The native member runs 2×b. For a public program the prover reports
  a single native value after the rounds, the address claim. The verifier
  derives the columns from public rows and checks the address claim plus κ times final-index equality times
  validity. After the terminal check, it absorbs **only the address claim**
  for this member, then the fresh reports of the other members in order.
  It derives the five folds for router, read, value, entry and next.
  It draws no static column point. Compare
  [`bytecodeNative`](../../BinaryJoltQed/Piop/Memory/Bytecode/Defs/Hosted.lean)
  with `crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::transcript_outputs`
  (`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeReadAddressSymbolic::output_value`,
  `crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Inputs::finish_stream`).
* For M, with d pointer digits use max(d+1,3)×r. Read direct digits,
  certified mirrors and one padding read, H(pointer)+1 fields even at
  r = 0. Add the product of the digits times the prepared weight to
  record equality times the certificate residual. Project the reads to
  tensor claims with their affine constants removed
  (`crates/binary-jolt-verifier/src/bitz/bridge/records.rs::RecordRelation::masked_terminal`, `crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::expected_final_claim`,
  `crates/binary-jolt-verifier/src/bitz/bridge/certificate.rs::PointerCertificate::terminal`, `crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify`).

For each crossing family let c and d be the cycle and base digit counts.
The table gives member order, derived target and degrees. A leading single
degree binds the lane before the h record coordinates. Each terminal uses
the corresponding products on the shared report. Rust constructs the
windows from factor scopes (`crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs::Builder::finish`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/geometry.rs::port_schedule`), and the targets and
points from `crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs::member_targets` and
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::new`.

| Member | Target and terminal factors | Degrees | Rust |
|---|---|---|---|
| LinkWeights | Link weight, lane mask, record equality, flags and cycle digits | 1, (2+c)×h | `crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs::PortFamily::plan_straddle` |
| LinkCount | Early count, flags and cycle digits | (1+c)×h | `crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs::PortFamily::plan_straddle` |
| LinkTable | Link target, selected kind, address and value at link equality | 3×h | `crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs::PortFamily::plan_straddle`, which in epoch 1 links the kind code and address only |
| OneHot, GroupFlags | Zero each, cycle mirror and padding identity, then folded pairwise flag products | 3×h each | `crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs::PortFamily::plan_straddle` |
| PortTable | Comparison target, selected old word and comparison equality | 2, 3×h | None in epoch 1 |
| PortAccess | Access share, shifted address and read-cycle products | 2, (2+c+d)×h | `crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_access` |
| PortWrite (store) | Write share + μ times protected share, selected increments at the two cycle points | 2, (2+c+d)×h | `crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_write` |
| PortBounds | Zero, selected final carry at τ | (2+d)×h | `crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_bounds` |
| PortOneHot | Zero, base mirror and padding identity at τ | 3×h | `crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_one_hot` |

In `memory.bytecode`, let w be the longest window and x the host point.
For a member with k active rounds, the verifier evaluates its terminal on
the last k coordinates. It multiplies the terminal by its mixing coefficient
and by the product of (1 − x[j]) for 0 ≤ j < w − k. This applies to the
native bytecode member with k = b and to the M record member with k = r.
In particular, with one reserved rank, the M record member uses the empty
point and the product over **all** w coordinates. See
[`idleScale`](../../BinaryJoltQed/Piop/Hosted/Defs/Summand.lean) and
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal`.

For example, with load capacity 3 and store capacity 5,
w = max(b, 3, 4, r) with r omitted when M = 0. Load LinkWeights uses the
last three coordinates and store LinkWeights the last four. LinkCount
uses just the last two and three respectively. At capacity one LinkCount
has no active coordinate and its terminal still carries the full idle
selector (`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal`).

The first member reports each distinct linear part once. Later members reuse
the record suffix and add their own constants. In [`endpointPlan`](../../BinaryJoltQed/Piop/Reduce/Ports/Defs/Endpoints.lean)
the fresh sequence is the old word at the lane, store deltas by flag, flags,
then per base digit the shifted head entries in matrix order, carry,
base lift on digit zero and certified direct and mirror reads. Next come
cycle digits at r₄, at r₅ for stores and at r₃, applicable value forms,
certified cycle mirrors, cycle padding and base padding. Keep first uses
only. Upper unshifted heads can supply direct reads, one-bit affine reads
share their linear part and store value forms share a source. Discard loads
have no result form. Accidental equality of sampled points does not remove
fields (`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs::PortFamily::grouped`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle.rs::PortFamily::straddle_functionals`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/linear.rs::Linear::alias_index`, `crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs::output_claims`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::prepare_ports_stream`).

## Cycle reduction

`MemoryClaims.reductionShape` and `reductionInput` use the same native
claims on both paths. D0 consists of the following consecutive slices.
There is no fresh input between them
(`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::draw_family`,
`crates/binary-jolt-verifier/src/stages/reduce/cycles/mod.rs::ReduceCyclesBatchSumchecks::draw_challenges`).

1. Take five scalars for VariantBits, Pos0, Pos1, ShouldBranch at r₃ and
   Inc at r₅. Add Inc at r₃ for L, the prepared read fold at r₃ for u > 0
   and the relative address at r₃ for f > 0, in that order. The public bytecode fold
   already includes the shared straddle code
   (`crates/binary-jolt-verifier/src/claims/bits_reduction.rs::BitsReductionChallenges`, `crates/binary-jolt-verifier/src/stages/reduce/cycles/bits_reduction.rs::draw_challenges`,
   `crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::column_claims`).
2. Take two scalars for RamRa at r₄ and r₅. Then take one μ per certified
   chunk in bytecode, RAM, position order. Bytecode has no further draw
   (`crates/binary-jolt-verifier/src/claims/ram/ra_product.rs::RamRaProductChallenges`, `crates/binary-jolt-verifier/src/stages/reduce/cycles/chunk_mirror.rs::draw_challenges`).
3. With M or f > 0, append one γ per tensor claim. `Registration.integer`
   gives H(pointer)+1 pointer claims followed by the advice claims,
   including zero functionals. `tensors` gives load then store claims,
   one per distinct linear part. Without M start with the ports. Rust
   draws in this order even when it stores the coefficients separately
   (`crates/binary-jolt-verifier/src/verifier/reduce.rs::family_claims`, `crates/binary-jolt-verifier/src/stages/reduce/cycles/family/claims.rs::FamilyClaims::split_ordered`,
   `crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs::FamilyMember::draw_admitted`).

Rust can defer evaluation of a port family. It weights each allocated
power-of-two span by its record equality factor. The omitted suffix has
mass one plus the sum of these factors in characteristic two. Rust corrects
the target for that mass only for stored zero indicators. Crossing pointers
use affine encodings and store no zero indicators. Their reported linear
parts need no correction
(`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/geometry.rs::straddle_family`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/geometry.rs::PortGeometry::stored_zero_columns`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/deferred.rs::DeferredPortFamily::from_deferred`).

Neither an alias nor an extra span adds a γ.
[Lean's deferred evaluation proofs](../../BinaryJoltQed/Piop/Reduce/Ports/Proofs/Deferred.lean)
show that for arbitrary coefficients the two Lean evaluations have the same
ordered inputs, trace terminal, growth residual and column weights. Compare
the Rust implementations
(`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/claims.rs::new_fused`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/deferred.rs::DeferredPortFamily::evaluate_weights_with_scratch`).

D1 mixes the four native members and, if present, **one** family member.
Take the maximum of these degrees for all t rounds to r₆. Read exactly
one vector C of trace columns. Every member projects from C
(`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream`, `crates/binary-jolt-verifier/src/stages/reduce/cycles/mod.rs::expand_columns`).

| Member | Target and terminal | Degree | Rust |
|---|---|---|---|
| Bytecode | Address claim to the product of the bytecode chunks times the five public folds with their cycle weights | 1 + bytecode chunk count | `crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeReadCycleSymbolic::output_expression` |
| RAM | Folded RamRa to the product of the RAM chunks times the same fold of eq(r₄,r₆) and eq(r₅,r₆) | 1 + RAM chunk count | `crates/binary-jolt-verifier/src/claims/ram/ra_product.rs::output_expression` |
| Bits | First slice's dot product to the same weighted column projections times equality to their respective cycles | 2 | `crates/binary-jolt-verifier/src/claims/bits_reduction.rs::BitsReductionSymbolic::output_expression`, `crates/binary-jolt-verifier/src/stages/reduce/cycles/bits_reduction.rs::column_weights` |
| Mirrors | Sum over chunks of μ times the product of x(1+x) over chunk coordinates x, to eq(r₃,r₆) times the μ-weighted sum of chunk times flipped chunk | 3 | `crates/binary-jolt-verifier/src/stages/reduce/cycles/chunk_mirror.rs::mirror_input`, `crates/binary-jolt-verifier/src/claims/chunk_mirror.rs::output_expression` |
| Family | γ-weighted values to the γ-weighted tensor evaluations against C if the placement fits the trace sheets | 2 | `crates/binary-jolt-verifier/src/stages/reduce/cycles/family.rs::FAMILY_DEGREE`, `crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs::FamilyMember::trace_terminal` |

Without growth the verifier checks the entire terminal before binding C.
With growth it subtracts the four mixed native terms from the final claim.
It keeps this residual, r₆ and the family coefficient times its idle scale.
The verifier never divides by the coefficient, which can be zero. Neither
path requires a fresh family report. Rust requires a residual exactly when
the placement adds sheets
(`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal`, `crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs::FamilyMember::closure`).

## Last opening

`LastOpening.script` chooses the column protocol exactly when the family
is present and the committed sheet count exceeds the trace sheet count.
The decision also applies to ports alone and to reserved M with zero live
records. It is independent of the auxiliary opening
(`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs::FamilyMember::grows`, `crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream`).

* **Direct.** Check C against all original trace columns at r₆. One sheet
  and several trace sheets alike need no further interactive draw or report.
* **Growth.** Require the residual and matching dimensions. D0 takes one
  δ per trace column and D1 takes α. Start with α(residual + δ·C). Run
  2×(8 + log₂ committed sheets) to q, low eight column bits first, then
  sheet bits. At q, add the family weight times the combined tensor weight
  to the δ-weighted equality indicators for the trace columns. Extend by
  zero outside the support. Check the final claim against α times this sum
  times the original oracle evaluation at (q column, r₆ followed by q sheet)
  (`crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::verify_stream`).
* **Auxiliary.** Only the multilevel branch checks the pending partials
  against the auxiliary commitment at the saved outer member point.
  This follows the original query and adds no PIOP round
  (`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::AuxCommitted::into_pending`, `crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream`,
  `crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::open_stream`).

## Failure cases and scope

An out-of-order record block fails decoding. A count c > B fails the
capacity check before the front (`crates/binary-jolt-verifier/src/format.rs::RecordBlock::read_checked`,
`crates/binary-jolt-arith/src/family/capacity/maps.rs::Reserved::bind`). If the outer modular residual is wrong,
the verifier stops before drawing λ. It checks the inner product before
the auxiliary commitment and each child product before the selector. A failed coverage equation stops
before preparation and a wrong public halt stops before bytecode D0.

Two active indicators in a pointer chunk can leave a nonzero mirror
residual. A wrong opcode can change the Imm membership claim.
A protected crossing write contributes to the protected share and the
store member ties that share to its increments
(`crates/binary-jolt-verifier/src/bitz/bridge/certificate.rs::PointerCertificate::terminal`, `crates/binary-jolt-verifier/src/bitz/bridge/classes.rs::membership_at`,
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::protect`, `crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_write`).
A nonzero residual polynomial can vanish at the sampled point.
In particular a parity sum alone cannot exclude paired duplicate records.
The extraction argument requires more than this comparison. See the
Lean proofs of [`base_batches_sound`](../../BinaryJoltQed/Piop/Composition/Configured/Proofs/Base/Sound.lean)
and [`m_batches_sound`](../../BinaryJoltQed/Piop/Composition/Configured/Proofs/Integer/Sound.lean).

## Checks outside the comparison

* **Admission and bytes.** The configured script starts with admitted data.
  [`ArithmeticFrontAt`](../../BinaryJoltQed/Verifier/Stages/Arithmetic.lean) uses `integerPointer`, which `DecodedExecution.pointer`
  ties to reserved M capacity. Even DIV with capacity 16 and zero live records
  requires the front, coverage registration and closing
  ([typed header](../../BinaryJoltQed/Spec/Defs/Header/Decoded.lean),
  `crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::prepare`).
  [The RV64I decoder](../../BinaryJoltQed/Verifier/Decode.lean) handles the header with no record entries. A configured byte-stream
  replay must check execution form and registration, role, ordered record
  types, capacities, live bounds, alignment, body budget and end of input
  (`crates/binary-jolt-verifier/src/format.rs::RecordBlock::read_checked`,
  `crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::read_header`,
  `crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::Header::admit`,
  `crates/binary-jolt-verifier/src/verifier/entry.rs::Encoded::run_stream`,
  `crates/binary-jolt-verifier/src/proof/stream.rs::Stream::finish`).
* **Session.** Bind the type count even at zero, then each
  `id | (capacity << 8)` and its integer live word where applicable.
  For masks without M, the statement includes the registration digest
  when present. With M placement, follow the statement with the
  optional registration digest, `binary-jolt/p7-placement/v1`, the family digest
  and protocol. Without placement use the native preamble
  (`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntries::statement_words`, `crates/binary-jolt-verifier/src/transcript.rs::preamble`,
  `crates/binary-jolt-verifier/src/bitz/placement.rs::commit_preamble`).
* **Challenges and failure prefixes.** Lean proves the nonemptiness
  needed for [`idealInterval`](../../BinaryJoltQed/Piop/Composition/Defs/Arithmetic.lean).
  The soundness bound assumes [`PublishedPrimeCountBound`](../../BinaryJoltQed/Piop/Integer/Defs/PrimePlan.lean).
  To justify Rust's challenges separately, check bounded sampling,
  primality tests, wide residue sampling, Fiat–Shamir and grinding.
  Rust does not absorb derived clear values. Compare the duplex transcript
  tags, phase advances, nonces at positive difficulty, checked sizes, term
  budgets and the exact prefix consumed on rejection
  (`crates/binary-jolt-verifier/src/bitz/prime/mod.rs::replay`, `crates/binary-jolt-verifier/src/bitz/prime/sampler.rs::sample_prime`,
  `crates/binary-jolt-verifier/src/transcript.rs::bind_derived_clear_hook`, `crates/binary-jolt-verifier/src/grinding.rs::PhaseTable::from_statement_schedule`,
  `crates/binary-jolt-verifier/src/grinding/coverage.rs::PhaseTable::for_checked`, `crates/binary-jolt-verifier/src/proof/stream.rs::Stream::read_round`).
* **Nonce order.** The interactive script contains no grinding nonces.
  In Rust, a positive-difficulty site uses one little-endian 64-bit nonce.
  A zero-difficulty site consumes no nonce bytes. In a sum-check round
  the coefficients precede the nonce on the wire. Rust reads and bounds
  the nonce, absorbs the coefficients, checks the proof of work and only
  then draws the round challenge. At positive difficulty Rust checks one
  nonce before the first draw of a vector phase, even when the phase
  contains several groups. At an exponent layer it absorbs the children and checks their
  product before it reads any selector nonce
  (`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::nonce`,
  `crates/binary-jolt-verifier/src/proof/stream.rs::Stream::read_round`,
  `crates/binary-jolt-verifier/src/sumcheck/stream.rs::reduce_window`,
  `crates/binary-jolt-verifier/src/bitz/piop/rounds.rs::reduce_stream`,
  `crates/binary-jolt-verifier/src/grinding/vector/stream.rs::Reading::phase`,
  `crates/binary-jolt-verifier/src/bitz/exponent/gkr.rs::LayerVerifier::draw_child`).
* **Commitments.** Rust finishes the scheduled phases before opening.
  The verifier appends no separate `Open` tag for the trace. On the direct path it folds high sheet bits first,
  reverses the draws into row order after r₆ and draws eight late ρ
  coordinates. With growth it reads and binds 128 partials before the
  terminal check. The prover folds the eighth coordinate h into
  each partial using low + h · (low + upper) before summing over sheets.
  For fixed partials, interpolation uses only the low seven
  coordinates. Repeating the partials in both halves prevents a second
  fold by h. WHIR checks h together with the row point
  (`crates/binary-jolt-prover/src/stages/reduce/cycles/family/columns.rs::prove_column_values`,
  `crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::ColumnsClaim::opening`,
  `crates/binary-jolt-verifier/src/whir/verify.rs::opening_body`).
  WHIR must authenticate this data and then any
  pending auxiliary claim against the same commitments used earlier
  (`crates/binary-jolt-verifier/src/verifier/sheet_fold.rs::SheetFold`, `crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::opening`,
  `crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream`). The Lean protocol queries the oracles directly.
