//! Declarative E2E matrix schema, cell catalog, and group dispatchers.

use binary_jolt_arith::{Addon, Configuration, KeccakCall};
use binary_jolt_prover::test_programs::Program;
use binary_jolt_verifier::{
    admission::descriptor::rows::{RV64IM_ALL_XBIGINT, RV64IM_ZICCLSM_XKECCAK},
    continuation::Role,
    program::ProgramMode,
};

use crate::{
    execute,
    mixed_records::{Population, MIXED},
    negative,
};

/// Protocol family grouping for matrix dispatch and T8–T10 folding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Family {
    Rv64i,
    IntegerM,
    Zicclsm,
    Zbc,
    Xgf128,
    Xkeccak,
    Xbigint,
    AllOn,
    Advised,
    Continuation,
}

impl Family {
    pub const ALL: [Self; 10] = [
        Self::Rv64i,
        Self::IntegerM,
        Self::Zicclsm,
        Self::Zbc,
        Self::Xgf128,
        Self::Xkeccak,
        Self::Xbigint,
        Self::AllOn,
        Self::Advised,
        Self::Continuation,
    ];
}

/// Proving and verification route with its continuation role contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    Public,
    Committed,
    AdvisedSingle,
    ContinuationChunks { mode: ProgramMode, log_t: u8 },
    AdvisedChunks { log_t: u8, max_chunks: u32 },
}

/// Guest workload generator backed by shared support fixtures.
#[derive(Clone, Copy, Debug)]
pub enum Workload {
    Program {
        program: Program,
        log_t: u8,
    },
    BinaryConfigured,
    Keccak {
        flavour: KeccakCall,
        log_t: u8,
    },
    AllOnCombined {
        log_t: u8,
    },
    Bigint {
        log_t: u8,
        with_keccak: bool,
    },
    AdvisedSingleGuest {
        log_t: u8,
    },
    /// Chosen `[MUL, MULH]` and Xbigint flavour record counts in one 64-cycle panel.
    Records(Population),
    ContinuationLoop,
    AdvisedDelayedRead {
        advice_len: usize,
        delayed_chunks: usize,
    },
    /// Two records of each live straddle family, so a count differs from its link weight.
    Straddles {
        load: bool,
        store: bool,
    },
}

/// Rayon thread-pool axis for proving execution and determinism checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThreadPolicy {
    Single,
    Parallel,
    Compare1Vs4,
}

/// What a stream cell's honest proof must contain before its bytes are flipped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamShape {
    Plain,
    JoinedWhir,
    TwoWhirRecursions,
    /// One M record and one Xbigint record gathered jointly.
    MixedIntegerBigint,
    /// BitZ and Keccak share grinding ticks.
    SharedTicks,
}

/// Structured mutation applied on top of a verified positive baseline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NegativeControl {
    CorruptOutputStatement,
    CorruptProofPayload,
    WrongProgramMode,
    WrongRouteRole,
    AdvicePolicyViolation,
    MissingAdvisedExecution,
    WrongConfigurationAdmission,
    TruncatedProof,
    CorruptContinuationSnapshot,
    ForeignHashSuite,
    /// Framing faults, then flips of every range's end bytes and of blind offsets.
    StreamFlips(StreamShape),
}

/// Expected outcome contract for a matrix cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpectedOutcome {
    Accept { expected_roles: &'static [Role] },
    Reject(NegativeControl),
}

/// One self-describing row in the unified E2E matrix.
#[derive(Clone, Copy, Debug)]
pub struct MatrixCell {
    pub id: &'static str,
    pub family: Family,
    pub configuration: Configuration,
    pub route: Route,
    pub workload: Workload,
    pub threads: ThreadPolicy,
    pub expected: ExpectedOutcome,
}

impl MatrixCell {
    pub const fn is_positive(&self) -> bool {
        matches!(self.expected, ExpectedOutcome::Accept { .. })
    }

    pub const fn checks_thread_determinism(&self) -> bool {
        matches!(self.threads, ThreadPolicy::Compare1Vs4)
    }
}

/// Partition for negative-control test binaries so nextest runs route classes in parallel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NegativeGroup {
    Single,
    Advised,
    Continuation,
    Stream,
}

impl NegativeGroup {
    pub const ALL: [Self; 4] = [
        Self::Single,
        Self::Advised,
        Self::Continuation,
        Self::Stream,
    ];

    pub const fn matches(self, cell: &MatrixCell) -> bool {
        if cell.is_positive() {
            return false;
        }
        if let ExpectedOutcome::Reject(NegativeControl::StreamFlips(_)) = cell.expected {
            return matches!(self, Self::Stream);
        }
        match self {
            Self::Stream => false,
            Self::Single => matches!(cell.route, Route::Public | Route::Committed),
            Self::Advised => {
                matches!(
                    cell.route,
                    Route::AdvisedSingle | Route::AdvisedChunks { .. }
                )
            }
            Self::Continuation => {
                matches!(cell.route, Route::ContinuationChunks { .. })
            }
        }
    }
}

const SINGLE_ROLE: &[Role] = &[Role::Single];
const CHUNK_ROLES: &[Role] = &[Role::First, Role::Middle, Role::Last];

pub const RV64IM: Configuration = Configuration::RV64I.with(Addon::M);
const RV64I_ZICCLSM: Configuration = Configuration::RV64I.with(Addon::Zicclsm);
const RV64I_ZBC: Configuration = Configuration::RV64I.with(Addon::Zbc);
const RV64I_XGF128: Configuration = Configuration::RV64I.with(Addon::Xgf128);
const RV64I_XKECCAK: Configuration = Configuration::RV64I.with(Addon::Xkeccak);
pub const RV64I_XBIGINT: Configuration = Configuration::RV64I.with(Addon::Xbigint);

/// A positive cell whose Xbigint records sit on either side of a commitment growth step.
const fn records_cell(
    id: &'static str,
    family: Family,
    configuration: Configuration,
    route: Route,
    population: Population,
) -> MatrixCell {
    MatrixCell {
        id,
        family,
        configuration,
        route,
        workload: Workload::Records(population),
        threads: ThreadPolicy::Parallel,
        expected: ExpectedOutcome::Accept {
            expected_roles: SINGLE_ROLE,
        },
    }
}

const fn stream_cell(
    id: &'static str,
    family: Family,
    configuration: Configuration,
    route: Route,
    workload: Workload,
    shape: StreamShape,
) -> MatrixCell {
    MatrixCell {
        id,
        family,
        configuration,
        route,
        workload,
        threads: ThreadPolicy::Parallel,
        expected: ExpectedOutcome::Reject(NegativeControl::StreamFlips(shape)),
    }
}

/// Unified E2E matrix catalog. Subsequent T8–T10 steps append family rows here.
pub const MATRIX: &[MatrixCell] = &[
    // Positive controls: base RV64I and individual add-ons
    MatrixCell {
        id: "rv64i_public_counting_loop_1v4",
        family: Family::Rv64i,
        configuration: Configuration::RV64I,
        route: Route::Public,
        workload: Workload::Program {
            program: Program::CountingLoop,
            log_t: 6,
        },
        threads: ThreadPolicy::Compare1Vs4,
        expected: ExpectedOutcome::Accept {
            expected_roles: SINGLE_ROLE,
        },
    },
    MatrixCell {
        id: "rv64i_committed_byte_copy_1v4",
        family: Family::Rv64i,
        configuration: Configuration::RV64I,
        route: Route::Committed,
        workload: Workload::Program {
            program: Program::ByteCopy,
            log_t: 6,
        },
        threads: ThreadPolicy::Compare1Vs4,
        expected: ExpectedOutcome::Accept {
            expected_roles: SINGLE_ROLE,
        },
    },
    MatrixCell {
        id: "rv64im_public_1v4",
        family: Family::IntegerM,
        configuration: RV64IM,
        route: Route::Public,
        workload: Workload::BinaryConfigured,
        threads: ThreadPolicy::Compare1Vs4,
        expected: ExpectedOutcome::Accept {
            expected_roles: SINGLE_ROLE,
        },
    },
    MatrixCell {
        id: "rv64im_committed_4t",
        family: Family::IntegerM,
        configuration: RV64IM,
        route: Route::Committed,
        workload: Workload::BinaryConfigured,
        threads: ThreadPolicy::Parallel,
        expected: ExpectedOutcome::Accept {
            expected_roles: SINGLE_ROLE,
        },
    },
    MatrixCell {
        id: "rv64i_zicclsm_public_1v4",
        family: Family::Zicclsm,
        configuration: RV64I_ZICCLSM,
        route: Route::Public,
        workload: Workload::BinaryConfigured,
        threads: ThreadPolicy::Compare1Vs4,
        expected: ExpectedOutcome::Accept {
            expected_roles: SINGLE_ROLE,
        },
    },
    MatrixCell {
        id: "rv64i_zbc_public_1v4",
        family: Family::Zbc,
        configuration: RV64I_ZBC,
        route: Route::Public,
        workload: Workload::BinaryConfigured,
        threads: ThreadPolicy::Compare1Vs4,
        expected: ExpectedOutcome::Accept {
            expected_roles: SINGLE_ROLE,
        },
    },
    MatrixCell {
        id: "rv64i_zbc_committed_1t",
        family: Family::Zbc,
        configuration: RV64I_ZBC,
        route: Route::Committed,
        workload: Workload::BinaryConfigured,
        threads: ThreadPolicy::Single,
        expected: ExpectedOutcome::Accept {
            expected_roles: SINGLE_ROLE,
        },
    },
    MatrixCell {
        id: "rv64i_xgf128_public_1v4",
        family: Family::Xgf128,
        configuration: RV64I_XGF128,
        route: Route::Public,
        workload: Workload::BinaryConfigured,
        threads: ThreadPolicy::Compare1Vs4,
        expected: ExpectedOutcome::Accept {
            expected_roles: SINGLE_ROLE,
        },
    },
    MatrixCell {
        id: "rv64i_xgf128_committed_1t",
        family: Family::Xgf128,
        configuration: RV64I_XGF128,
        route: Route::Committed,
        workload: Workload::BinaryConfigured,
        threads: ThreadPolicy::Single,
        expected: ExpectedOutcome::Accept {
            expected_roles: SINGLE_ROLE,
        },
    },
    MatrixCell {
        id: "rv64i_xkeccak_public_sha3_1v4",
        family: Family::Xkeccak,
        configuration: RV64I_XKECCAK,
        route: Route::Public,
        workload: Workload::Keccak {
            flavour: KeccakCall::Sha3_256_64,
            log_t: 8,
        },
        threads: ThreadPolicy::Compare1Vs4,
        expected: ExpectedOutcome::Accept {
            expected_roles: SINGLE_ROLE,
        },
    },
    MatrixCell {
        id: "rv64i_xkeccak_committed_keccakf_1t",
        family: Family::Xkeccak,
        configuration: RV64I_XKECCAK,
        route: Route::Committed,
        workload: Workload::Keccak {
            flavour: KeccakCall::KeccakF,
            log_t: 8,
        },
        threads: ThreadPolicy::Single,
        expected: ExpectedOutcome::Accept {
            expected_roles: SINGLE_ROLE,
        },
    },
    MatrixCell {
        id: "rv64i_xbigint_public_1v4",
        family: Family::Xbigint,
        configuration: RV64I_XBIGINT,
        route: Route::Public,
        workload: Workload::Bigint {
            log_t: 7,
            with_keccak: false,
        },
        threads: ThreadPolicy::Compare1Vs4,
        expected: ExpectedOutcome::Accept {
            expected_roles: SINGLE_ROLE,
        },
    },
    records_cell(
        "rv64i_xbigint_committed_records_3_2",
        Family::Xbigint,
        RV64I_XBIGINT,
        Route::Committed,
        Population {
            m: [0, 0],
            bigint: [3, 2],
        },
    ),
    records_cell(
        "rv64i_xbigint_committed_records_5_2",
        Family::Xbigint,
        RV64I_XBIGINT,
        Route::Committed,
        Population {
            m: [0, 0],
            bigint: [5, 2],
        },
    ),
    records_cell(
        "rv64i_xbigint_committed_records_5_4",
        Family::Xbigint,
        RV64I_XBIGINT,
        Route::Committed,
        Population {
            m: [0, 0],
            bigint: [5, 4],
        },
    ),
    // Positive controls: RV64IM + all add-on combinations
    MatrixCell {
        id: "rv64im_all_on_public_1v4",
        family: Family::AllOn,
        configuration: Configuration::ALL_ON,
        route: Route::Public,
        workload: Workload::AllOnCombined { log_t: 8 },
        threads: ThreadPolicy::Compare1Vs4,
        expected: ExpectedOutcome::Accept {
            expected_roles: SINGLE_ROLE,
        },
    },
    MatrixCell {
        id: "rv64im_all_on_committed_4t",
        family: Family::AllOn,
        configuration: Configuration::ALL_ON,
        route: Route::Committed,
        workload: Workload::AllOnCombined { log_t: 8 },
        threads: ThreadPolicy::Parallel,
        expected: ExpectedOutcome::Accept {
            expected_roles: SINGLE_ROLE,
        },
    },
    MatrixCell {
        id: "rv64im_all_xbigint_public_1v4",
        family: Family::AllOn,
        configuration: RV64IM_ALL_XBIGINT,
        route: Route::Public,
        workload: Workload::Bigint {
            log_t: 8,
            with_keccak: true,
        },
        threads: ThreadPolicy::Compare1Vs4,
        expected: ExpectedOutcome::Accept {
            expected_roles: SINGLE_ROLE,
        },
    },
    // Positive controls: AdvisedSingle and multi-chunk continuations (First/Middle/Last)
    MatrixCell {
        id: "advised_single_rv64im_zicclsm_xkeccak_1v4",
        family: Family::Advised,
        configuration: RV64IM_ZICCLSM_XKECCAK,
        route: Route::AdvisedSingle,
        workload: Workload::AdvisedSingleGuest { log_t: 7 },
        threads: ThreadPolicy::Compare1Vs4,
        expected: ExpectedOutcome::Accept {
            expected_roles: SINGLE_ROLE,
        },
    },
    records_cell(
        "advised_single_mixed_records_5_1",
        Family::Advised,
        MIXED,
        Route::AdvisedSingle,
        Population {
            m: [5, 1],
            bigint: [5, 1],
        },
    ),
    MatrixCell {
        id: "continuation_rv64i_public_chunks_1v4",
        family: Family::Continuation,
        configuration: Configuration::RV64I,
        route: Route::ContinuationChunks {
            mode: ProgramMode::Public,
            log_t: 6,
        },
        workload: Workload::ContinuationLoop,
        threads: ThreadPolicy::Compare1Vs4,
        expected: ExpectedOutcome::Accept {
            expected_roles: CHUNK_ROLES,
        },
    },
    MatrixCell {
        id: "continuation_rv64i_committed_chunks_4t",
        family: Family::Continuation,
        configuration: Configuration::RV64I,
        route: Route::ContinuationChunks {
            mode: ProgramMode::Committed,
            log_t: 6,
        },
        workload: Workload::ContinuationLoop,
        threads: ThreadPolicy::Parallel,
        expected: ExpectedOutcome::Accept {
            expected_roles: CHUNK_ROLES,
        },
    },
    MatrixCell {
        id: "advised_chunks_rv64im_zicclsm_xkeccak_1v4",
        family: Family::Continuation,
        configuration: RV64IM_ZICCLSM_XKECCAK,
        route: Route::AdvisedChunks {
            log_t: 6,
            max_chunks: 4,
        },
        workload: Workload::AdvisedDelayedRead {
            advice_len: 32,
            delayed_chunks: 2,
        },
        threads: ThreadPolicy::Compare1Vs4,
        expected: ExpectedOutcome::Accept {
            expected_roles: CHUNK_ROLES,
        },
    },
    // Negative controls: single routes, advised routes, continuation routes
    MatrixCell {
        id: "neg_rv64i_public_corrupt_output",
        family: Family::Rv64i,
        configuration: Configuration::RV64I,
        route: Route::Public,
        workload: Workload::Program {
            program: Program::ByteCopy,
            log_t: 6,
        },
        threads: ThreadPolicy::Single,
        expected: ExpectedOutcome::Reject(NegativeControl::CorruptOutputStatement),
    },
    MatrixCell {
        id: "neg_rv64im_public_corrupt_payload",
        family: Family::IntegerM,
        configuration: RV64IM,
        route: Route::Public,
        workload: Workload::BinaryConfigured,
        threads: ThreadPolicy::Single,
        expected: ExpectedOutcome::Reject(NegativeControl::CorruptProofPayload),
    },
    MatrixCell {
        id: "neg_rv64i_wrong_program_mode",
        family: Family::Rv64i,
        configuration: Configuration::RV64I,
        route: Route::Public,
        workload: Workload::Program {
            program: Program::CountingLoop,
            log_t: 6,
        },
        threads: ThreadPolicy::Single,
        expected: ExpectedOutcome::Reject(NegativeControl::WrongProgramMode),
    },
    MatrixCell {
        id: "neg_rv64i_single_verified_as_chunk",
        family: Family::Rv64i,
        configuration: Configuration::RV64I,
        route: Route::Public,
        workload: Workload::Program {
            program: Program::CountingLoop,
            log_t: 6,
        },
        threads: ThreadPolicy::Single,
        expected: ExpectedOutcome::Reject(NegativeControl::WrongRouteRole),
    },
    MatrixCell {
        id: "neg_rv64im_wrong_configuration_admission",
        family: Family::IntegerM,
        configuration: RV64IM,
        route: Route::Public,
        workload: Workload::BinaryConfigured,
        threads: ThreadPolicy::Single,
        expected: ExpectedOutcome::Reject(NegativeControl::WrongConfigurationAdmission),
    },
    MatrixCell {
        id: "neg_rv64i_zbc_truncated_proof",
        family: Family::Zbc,
        configuration: RV64I_ZBC,
        route: Route::Public,
        workload: Workload::BinaryConfigured,
        threads: ThreadPolicy::Single,
        expected: ExpectedOutcome::Reject(NegativeControl::TruncatedProof),
    },
    MatrixCell {
        id: "neg_advised_single_policy_violation",
        family: Family::Advised,
        configuration: RV64IM_ZICCLSM_XKECCAK,
        route: Route::AdvisedSingle,
        workload: Workload::AdvisedSingleGuest { log_t: 7 },
        threads: ThreadPolicy::Single,
        expected: ExpectedOutcome::Reject(NegativeControl::AdvicePolicyViolation),
    },
    MatrixCell {
        id: "neg_advised_chunks_missing_execution",
        family: Family::Advised,
        configuration: RV64IM_ZICCLSM_XKECCAK,
        route: Route::AdvisedChunks {
            log_t: 6,
            max_chunks: 4,
        },
        workload: Workload::AdvisedDelayedRead {
            advice_len: 32,
            delayed_chunks: 2,
        },
        threads: ThreadPolicy::Single,
        expected: ExpectedOutcome::Reject(NegativeControl::MissingAdvisedExecution),
    },
    MatrixCell {
        id: "neg_continuation_chunk_verified_as_single",
        family: Family::Continuation,
        configuration: Configuration::RV64I,
        route: Route::ContinuationChunks {
            mode: ProgramMode::Public,
            log_t: 6,
        },
        workload: Workload::ContinuationLoop,
        threads: ThreadPolicy::Single,
        expected: ExpectedOutcome::Reject(NegativeControl::WrongRouteRole),
    },
    MatrixCell {
        id: "neg_continuation_corrupt_snapshot",
        family: Family::Continuation,
        configuration: Configuration::RV64I,
        route: Route::ContinuationChunks {
            mode: ProgramMode::Public,
            log_t: 6,
        },
        workload: Workload::ContinuationLoop,
        threads: ThreadPolicy::Single,
        expected: ExpectedOutcome::Reject(NegativeControl::CorruptContinuationSnapshot),
    },
    MatrixCell {
        id: "neg_rv64i_foreign_hash_suite",
        family: Family::Rv64i,
        configuration: Configuration::RV64I,
        route: Route::Public,
        workload: Workload::BinaryConfigured,
        threads: ThreadPolicy::Parallel,
        expected: ExpectedOutcome::Reject(NegativeControl::ForeignHashSuite),
    },
    // Stream controls: one cell per proof grammar, run one per test by `stream`
    stream_cell(
        "stream_joined_whir",
        Family::Rv64i,
        Configuration::RV64I,
        Route::Committed,
        Workload::Program {
            program: Program::CountingLoop,
            log_t: 6,
        },
        StreamShape::JoinedWhir,
    ),
    stream_cell(
        "stream_two_whir_recursions",
        Family::Rv64i,
        Configuration::RV64I,
        Route::Committed,
        Workload::Program {
            program: Program::CountingLoop,
            log_t: 6,
        },
        StreamShape::TwoWhirRecursions,
    ),
    stream_cell(
        "stream_public_whir",
        Family::Rv64i,
        Configuration::RV64I,
        Route::Public,
        Workload::BinaryConfigured,
        StreamShape::Plain,
    ),
    stream_cell(
        "stream_integer",
        Family::IntegerM,
        RV64IM,
        Route::Public,
        Workload::BinaryConfigured,
        StreamShape::Plain,
    ),
    stream_cell(
        "stream_bigint",
        Family::Xbigint,
        RV64I_XBIGINT,
        Route::Public,
        Workload::Bigint {
            log_t: 6,
            with_keccak: false,
        },
        StreamShape::Plain,
    ),
    stream_cell(
        "stream_mixed_integer_bigint",
        Family::Xbigint,
        RV64IM.with(Addon::Xbigint),
        Route::Public,
        Workload::Bigint {
            log_t: 6,
            with_keccak: false,
        },
        StreamShape::MixedIntegerBigint,
    ),
    stream_cell(
        "stream_advised_single",
        Family::Advised,
        RV64IM_ZICCLSM_XKECCAK,
        Route::AdvisedSingle,
        Workload::AdvisedSingleGuest { log_t: 7 },
        StreamShape::Plain,
    ),
    stream_cell(
        "stream_shared_ticks",
        Family::Xkeccak,
        RV64IM.with(Addon::Xgf128).with(Addon::Xkeccak),
        Route::Committed,
        Workload::Keccak {
            flavour: KeccakCall::Sha3_256_64,
            log_t: 12,
        },
        StreamShape::SharedTicks,
    ),
    stream_cell(
        "stream_straddle_load",
        Family::Zicclsm,
        RV64I_ZICCLSM,
        Route::Public,
        Workload::Straddles {
            load: true,
            store: false,
        },
        StreamShape::Plain,
    ),
    stream_cell(
        "stream_straddle_store",
        Family::Zicclsm,
        RV64I_ZICCLSM,
        Route::Public,
        Workload::Straddles {
            load: false,
            store: true,
        },
        StreamShape::Plain,
    ),
    stream_cell(
        "stream_straddle_both",
        Family::Zicclsm,
        RV64I_ZICCLSM,
        Route::Public,
        Workload::Straddles {
            load: true,
            store: true,
        },
        StreamShape::Plain,
    ),
];

/// Runs the one cell named `id`.
pub fn run_id(id: &str) {
    run_cell(MATRIX.iter().find(|cell| cell.id == id).unwrap());
}

pub fn run_cell(cell: &MatrixCell) {
    match cell.expected {
        ExpectedOutcome::Accept { expected_roles } => execute::run_positive(cell, expected_roles),
        ExpectedOutcome::Reject(control) => negative::run_negative(cell, control),
    }
}

pub fn run_family_positive(family: Family) {
    let mut ran = 0usize;
    for cell in MATRIX
        .iter()
        .filter(|cell| cell.family == family && cell.is_positive())
    {
        run_cell(cell);
        ran += 1;
    }
    assert!(
        ran > 0,
        "no positive matrix cells registered for {family:?}"
    );
}

pub fn run_negative_group(group: NegativeGroup) {
    let mut ran = 0usize;
    for cell in MATRIX.iter().filter(|cell| group.matches(cell)) {
        run_cell(cell);
        ran += 1;
    }
    assert!(ran > 0, "no negative matrix cells registered for {group:?}");
}
