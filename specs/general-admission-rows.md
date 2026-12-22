# Spec: One size law for every registration row

| Field       | Value                          |
|-------------|--------------------------------|
| Author(s)   | Quang Dao                      |
| Created     | 2026-12-17                     |
| Status | proposed |
| PR          | [#1507](https://github.com/a16z/binary-jolt/pull/1507) |

## Summary

The registration catalogue gives each configuration different limits, and several hand-written
row builders set them instead of one rule. Before this change, most fixture rows admit traces of
up to \\(2^{20}\\) cycles and the Xbigint fixtures \\(2^{22}\\). A separate benchmark row admits
\\(2^{26}\\) for nine masks, the advice fixture admits \\(2^{24}\\), and the production block admits
\\(2^{26}\\) with RAM up to \\(2^{28}\\) words. Only mask 63 has certified continuation profiles, and
Xbigint record tables stop at \\(2^{18}\\) records whatever the trace. The benchmark, group, union and
integer-continuation rows exist only to lift these limits for particular programs. This spec
replaces them with one size law and one record law, applied to every configuration, and certifies
the result.

## Intent

### Goal

Under the general size masks (every catalogue row except the recursion node row), every
configuration's rows admit traces of up to \\(2^{28}\\) cycles and RAM of up to \\(2^{31}\\)
words, every record class holds at most one record per cycle, and every committed Zicclsm
configuration has an advised continuation row with certified profiles.

- **Size law** (`rows.rs::general_sizes`). For configuration \\(c\\), the general size masks
  (applied to every catalogue row except the recursion node row; advised continuation rows start
  their trace mask at the continuation chunk minimum) have exponents ranging as follows:
  - trace from 1 to 28;
  - RAM from \\(c\\)'s minimum to the continuation chunk bound, 31;
  - bytecode from 1 to 28. The static table uses one additional bit to select the face, and the
    Johnson schedules cover static row exponents up to 29;
  - image from 2 to the image bound, and static rows from 2 to the scheduled bound;
  - committed rows from 1 to 32, the placement ceiling, because the record segments of a full trace
    can double the committed sheets more than once.
- **Record law** (`versions.rs::Component::record_domain`). Each record takes a cycle, so a class
  of a row whose trace bound is \\(2^t\\) holds at most \\(2^t\\) records. The GKR record shape also
  caps Keccak classes at \\(2^{32}\\) records, which a \\(2^{28}\\) trace never reaches.
- **M capacity and Xbigint record law** (`versions.rs::IntegerRecordBudget::check_complete`,
  `versions.rs::check_integer_record_law`). The sum of the capacities reserved for all M opcodes in
  a proof must be at most \\(2^{27}\\) (`DomainError::Resource("M capacities")`). The continuation
  prover applies this limit after rounding each capacity. The widest M record needs 320 logical
  bits. A full trace of \\(2^{28}\\) such records exceeds the BitZ limit of \\(2^{36}\\) bits.
  Separate opcode caps would still allow oversized mixtures. The Lean completeness proof covers
  the RV64IM+Zicclsm fixture.
  - On Xbigint configurations (masks 32 through 63), canonical rows keep their encoded per-class
    `RecordDomain` ceilings at \\(2^{t_{\max}}\\) for the row's trace maximum \\(t_{\max}\\) (which
    can exceed a particular proof's cycle count and what the joint law admits, for example at
    \\(t = 28\\) the canonical `Secp256k1InvMod` ceiling is \\(2^{28}\\) while even
    \\(2^{25} + 1\\) fails; custom `SingleOnly` descriptors may carry smaller encoded maxima at the
    same trace maximum, and no canonical registration digest changes against PR 1517), and complete
    integer declarations
    (including M-only declarations on Xbigint masks) conjoin the outer \\(S_M \le 2^{27}\\) cap
    with a seven-branch downward-closed sufficient union (six isolatable arms 1 through 6 and one
    redundant arm 7, which implies arm 3 because \\(S_M = 0 \land L_B \le 2^{34}\\) implies
    \\(z \le 204 < 232\\) and \\(W \le 2 L_B \le 2^{35}\\)) over post-rounding capacities
    (\\(S = S_M + S_B\\), logical bits \\(L = L_M + L_B\\), widened power-of-two bits
    \\(W = \sum 2^{\lceil \log_2 b_i \rceil} c_i\\), and summed tile charge
    \\(z = \sum \mathrm{tile\_charge}(c_i)\\)):
    1. \\(L \le 2^{32}\\);
    2. \\(L \le 2^{33} \land z \le 350\\);
    3. \\(W \le 2^{35} \land z \le 232\\);
    4. \\(S \le 2^{23}\\);
    5. \\(S_B = 0 \land S_M \le 2^{26}\\);
    6. \\(S_B = 0 \land L_M \le 2^{34}\\);
    7. \\(S_M = 0 \land L_B \le 2^{34}\\) (redundant because it implies arm 3).
    Refusals from the aggregate check report `DomainError::Resource("M capacities")` when
    \\(S_B = 0\\) (or \\(S_M > 2^{27}\\)) and `DomainError::Resource("bigint records")` otherwise.
    Earlier checks in a caller's validation order can report another error first:
    `capacity.rs::RegistrationDescriptor::check_capacities` checks `live cycles` before the
    aggregate check, whereas `joint.rs::RegistrationDescriptor::check_joint_header` validates
    complete declarations before charging cycles and can report `bigint records` first. Partial
    projections that omit any integer domain
    (`domain.rs::RegistrationDescriptor::validate_integer_counts`,
    `joint.rs::RegistrationDescriptor::registration_domain`) keep only \\(S_M \le 2^{27}\\) as their
    aggregate integer conjunct while retaining fixed-domain and cycle checks.
    Producer single-class limits (`domain.rs::RegistrationDescriptor::record_limits`) give
    necessary scalar bounds before joint checks, tightening M classes to
    \\(\min(\mathrm{max\_real\_records}, 2^t, 2^{27}, \lfloor 2^{35} / b_i^+ \rfloor)\\) and bigint
    classes to \\(\min(\mathrm{max\_real\_records}, 2^t, \lfloor 2^{35} / b_i^+ \rfloor)\\) (where
    \\(\mathrm{max\_real\_records}\\) is the registered domain ceiling; after the integer clamp a
    single class is at most \\(2^{27}\\) with tile charge at most 27). When pinning capacities onto
    a continuation record budget (`budget/projection.rs::RecordBudget::pin_capacities`), a refused
    pin is not atomic on the budget object, so the caller must discard that budget on error (the
    public entry points reject oversized profiles before installation).
  - **Scope of the Xbigint guarantee.** For otherwise valid Xbigint records fitting the proof's
    trace, the law ensures an arithmetic plan (`bitz/plan/mod.rs::plan_bigint_records`) for
    nonempty input; empty input needs no plan (`Ok(None)`). Placement, compiled geometry, and
    device limits can still refuse. For example, on the Node row (\\(\log T = 26\\), RAM 24),
    reserving \\(2^{25}\\) `Secp256k1InvMod` records passes branch 3 and plans arithmetically, yet
    needs at least \\(1031 \cdot 2^{25}\\) committed cells against Node's \\(1024 \cdot 2^{25}\\)
    ceiling and is refused during joint placement. Pinned reuse
    (`statement/bigint.rs::BigintSchedule`) can avoid a fresh planner search, and CUDA device
    guards (`writer.rs::ArithmeticWriter::run` 8-level limit,
    `x_ingress.rs::XIngressPlan::for_cut` \\(2^{26}\\)-row gate) remain separate.
- **Rows.** The catalogue has, per hash suite:
  - a fixture row for each of the 64 configurations and each program mode, on the Single route;
  - an advice row for each of the 64 configurations in committed mode. Xbigint uses the advised
    single-proof route. Its ordinary committed fixture also accepts advice;
  - an advised continuation row for each committed Zicclsm configuration other than mask 63, with
    traces from the continuation chunk minimum to \\(2^{28}\\);
  - the production block, which is the advised continuation row of mask 63;
  - under SHA3-256 only, the recursion node row. It keeps its own smaller bounds (trace \\(2^{26}\\),
    RAM \\(2^{24}\\), image \\(2^{22}\\)) because the node program fixes them.

### Invariants

- The soundness certificate covers every catalogue row at the security target: each certified cell
  reaches \\(\kappa \ge 127.133\\) bits with at most \\(2^{50}\\) verifier queries. The generator
  (`grinding_policy --family-level-write`) writes only cells that meet the target, and
  `--family-level-shortfalls` lists none.
- Every advised continuation row has certified profiles for \\(\log T\\) from 1 to 28 under both
  hash suites. `admission::descriptor::tests::canonical_catalogue` checks that release admission
  accepts each such row, and the planner test `continuation_ledger_is_current` checks that the
  generated profiles match the certificate.
- The proof format, the transcript and the descriptor wire encoding do not change. This spec
  changes which rows the catalogue lists and which cells the certificate admits. The node row keeps
  its bytes and its registration digest.
- The record domains of every catalogue row match the encoded template under the record law, so a
  catalogue row's route depends only on its continuation scope, program mode and configuration
  (`route.rs::DescriptorFields::classify_route`).

### Non-Goals

- Raising the format ceilings (\\(2^{31}\\) cycles, \\(2^{32}\\) committed rows) or the node row's bounds.
- Reducing the prover's memory. A \\(2^{28}\\)-cycle Single proof needs far more memory than a laptop
  has. The limit states what the verifier accepts, not what every machine can prove.
- Advised continuations for configurations without Zicclsm, which the continuation design does not
  support.

## Evaluation

### Acceptance Criteria

- [ ] `rows.rs` has one size law and one record law, and no benchmark, group, union or
      integer-continuation rows.
- [ ] Header admission and continuation cuts reject a sum of M capacities above \\(2^{27}\\),
      including mixtures with smaller live counts, and on Xbigint configurations enforce the
      seven-branch union conjoined with \\(S_M \le 2^{27}\\).
- [ ] The certificate covers every catalogue row with no shortfall.
- [ ] `profiles_generated.rs` lists profiles for all 32 Zicclsm masks under both suites, for
      \\(\log T\\) from 1 to 28.
- [ ] The Rust catalogue generates `scripts/fixtures/registration_descriptor.json`, and the
      independent Python codec decodes and re-encodes every vector.
- [ ] One run of `python3 -B scripts/binary_jolt_regen.py --write cpu` regenerates every affected
      artifact, and `--check` passes afterwards.
- [ ] The verifier, planner, prover and Keccak census tests pass.

### Testing Strategy

The change rewrites these tests:

- the catalogue route table, `field_routes_match_catalogue_routes` (keep (a));
- the record law, `records_follow_the_cycle_law` (keep (c));
- the production block as the general advised row (keep (a));
- the chunk bounds of the M fixtures and the production dimension masks at the new edges (keep (e));
- the advice rows at the general trace cap (keep (e)).

The proof encoding stays the same. The wider general-admission catalogue change keeps the node
registration digest. Regenerate affected fixtures because changing a registration digest affects
proof bytes, keys and transcript challenges. The Xbigint joint record law leaves encoded record
domains and canonical registration bytes unchanged relative to PR 1517. The change needs no
CUDA-specific coverage.

### Performance

The wider catalogue change expands the generated table from 26 to 896 profiles, each shared by
both hash suites. Record admission accumulates declared capacities
(`capacity.rs::RegistrationDescriptor::check_capacities`). For an unpinned exact Xbigint budget,
an integer increment can trigger a full integer check even within one height bucket. A rounded
reservation can force a cut. These checks give no guarantee of unchanged proving time.

## Design

### Architecture

- `rows.rs` owns the size law, its advised variant and the node row.
- `versions.rs` owns the record law.
- `rows/test_utils.rs` names the advice, continuation-advice and node shapes by a predicate over
  configurations instead of a list of masks.
- The planner derives its continuation candidates from the catalogue rows whose route is
  `AdvisedChunks`, so a new advised row gets profiles without a code change.
- The test-utils function `rows::registration_vectors` writes the registration vectors from the
  catalogue, and `scripts/binary_jolt_registration_descriptor.py --expand-vectors` decodes them.

### Alternatives Considered

- **Keep per-program rows and raise each.** Every new workload would need another named row and
  another certificate cell. This is the pattern the spec removes.
- **A trace bound of \\(2^{31}\\).** The format allows it, but a full trace would then leave its
  record segments one doubling below the \\(2^{32}\\) committed-row ceiling, where \\(2^{28}\\)
  leaves four. The workloads need \\(2^{28}\\). The PR reports a certification probe at
  \\(2^{31}\\).

## Documentation

Update the registration-row table in the configurations guide, the size limits in the layout
chapter, the certified profiles in the continuations chapter and the evaluated range in the
soundness chapter. When the change lands, fold this spec into the configurations guide and the
continuations chapter, then delete it.

## References

- [Formats and epochs](../docs/book/src/08-formats.md)
- [Continuations and recursion](../docs/book/src/06-continuations.md)
