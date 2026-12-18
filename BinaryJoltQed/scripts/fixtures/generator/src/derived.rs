//! Derived values: every derived term the base path reads, computed by each relation's own
//! `derive_input_term` or `derive_output_term` at seeded points, with the public program,
//! statement and inputs of an admitted test program
//! (`crates/jolt-verifier/src/stages/relations.rs::ConcreteSumcheck`).
//!
//! Each record lowers one program of the prover's test support at a chosen bytecode exponent,
//! admits it with `CheckedInputs::of_statement` at a chosen RAM exponent (so the layout is
//! Rust's default chunking for the two exponents), draws its points and challenges from a fixed
//! seed, and builds each relation with its public constructor, the arguments matching the
//! verifier's `from_upstream` wiring. A relation's sum-check point is the seeded point that the
//! Lean tree names for it, not a slice of a batch point: the file's `SOURCE` lists them.

#![expect(non_snake_case, reason = "protocol dimensions follow Rust's notation")]

use std::sync::Arc;

use binary_jolt_arith::word_mask::WordMask;
use binary_jolt_arith::{Bytecode, Chunk, Codec, Configuration, Layout, TraceExponent};
use binary_jolt_isa::decode_instruction;
use binary_jolt_prover::commitment::transparent::TransparentBits;
use binary_jolt_prover::prover::ProverPreprocessing;
use binary_jolt_verifier::ids::{
    BitsReductionDerived, BytecodeAddressDerived, BytecodeCycleDerived, ChunkMirrorDerived,
    CycleWeight, DerivedId, OuterDerived, OutputCheckDerived, RamRaProductDerived,
    RamValEvaluationDerived, ReadCheckingDerived, Router, RouterCycleDerived, ValEvaluationDerived,
};
use binary_jolt_verifier::program::{MachineConfig, ProgramMode};
use binary_jolt_verifier::public::bytecode::{packed_bytecode_columns, BytecodeReadPoints};
use binary_jolt_verifier::public::ram_init::evaluate_words;
use binary_jolt_verifier::stages::memory::bytecode::BytecodeReadAddress;
use binary_jolt_verifier::stages::memory::read::{
    RamOutputCheck, RamReadChecking, RegistersReadChecking,
};
use binary_jolt_verifier::stages::memory::value::val_evaluation::{
    RamValEvaluation, RegistersValEvaluation,
};
use binary_jolt_verifier::stages::reduce::cycles::bits_reduction::BitsReduction;
use binary_jolt_verifier::stages::reduce::cycles::bytecode_read_cycle::BytecodeReadCycle;
use binary_jolt_verifier::stages::reduce::cycles::chunk_mirror::ChunkMirror;
use binary_jolt_verifier::stages::reduce::cycles::ram_ra_product::RamRaProduct;
use binary_jolt_verifier::stages::router::cycles::router_cycle::{
    RouterCycleBranch, RouterCycleCompare, RouterCycleMemory, RouterCycleShift, RouterCycleVariant,
};
use binary_jolt_verifier::stages::spartan::lane::spartan_outer::SpartanOuter;
use binary_jolt_verifier::statement::{CheckedInputs, Statement};
use common::jolt_device::{JoltDevice, MemoryConfig, MemoryLayout};
use common::protected_words::ProtectedWords;
use jolt_claims::{SumcheckChallenges, SymbolicSumcheck};
use jolt_field::F128;
use jolt_verifier::stages::relations::{
    ConcreteSumcheck, ConcreteSumcheckChallenges, SumcheckInputPoints,
};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde_json::{json, Value};

use crate::element;
use crate::runs::rows;
use crate::runs::support::{self, Program};

/// One record: a test program lowered at bytecode exponent `b`, admitted at RAM exponent `a`,
/// with points over `log_T` cycle variables.
struct Spec {
    program: Program,
    b: usize,
    a: usize,
    log_T: u8,
}

/// The records: the counting loop at `b = 4`, `a = 5` (one chunk each; `b = 4` is the bytecode
/// exponent of `layoutB` in `Tests/Protocol/BytecodeFolds.lean`), then the byte copy at
/// `b = a = 6`, which Rust's default chunking splits into two chunks each.
const SPECS: [Spec; 2] = [
    Spec {
        program: Program::CountingLoop,
        b: 4,
        a: 5,
        log_T: 3,
    },
    Spec {
        program: Program::ByteCopy,
        b: 6,
        a: 6,
        log_T: 4,
    },
];

/// The seed of the points and challenges; record `i` uses `DERIVED_SEED + i`.
const DERIVED_SEED: u64 = 0x0064_6572_6976_6564;

/// The routers in `Router::index` order.
const ROUTERS: [Router; 5] = [
    Router::Variant,
    Router::Shift,
    Router::Memory,
    Router::Compare,
    Router::Branch,
];

/// The cycle weights in `CycleWeight` order (`crates/binary-jolt-verifier/src/ids/relations.rs::CycleWeight`).
const CYCLE_WEIGHTS: [CycleWeight; 5] = [
    CycleWeight::Router,
    CycleWeight::Read,
    CycleWeight::Val,
    CycleWeight::Entry,
    CycleWeight::Next,
];

fn widths(chunks: &[Chunk]) -> Vec<u8> {
    chunks.iter().map(|chunk| chunk.bits()).collect()
}

fn elements(points: &[F128]) -> Vec<String> {
    points.iter().copied().map(element).collect()
}

fn pairs(words: &[(u64, u64)]) -> Vec<Value> {
    words.iter().map(|&(i, v)| json!([i, v])).collect()
}

/// The derived values of one relation: `(id, value)` in the order given.
type Values = Vec<(DerivedId, F128)>;

/// `derive_output_term` of `relation` for each id, at the outputs its own
/// `derive_opening_points` gives for its input points `inputs` and the sum-check point `point`.
fn outputs<R>(
    relation: &R,
    inputs: &SumcheckInputPoints<F128, R>,
    point: &[F128],
    challenges: &ConcreteSumcheckChallenges<F128, R>,
    ids: impl IntoIterator<Item = DerivedId>,
) -> Values
where
    R: ConcreteSumcheck<F128>,
    R::Symbolic: SymbolicSumcheck<DerivedId = DerivedId>,
{
    assert_eq!(
        point.len(),
        relation.symbolic().rounds(),
        "the sum-check point's length"
    );
    let opened = relation
        .derive_opening_points(point, inputs)
        .expect("the opening points");
    ids.into_iter()
        .map(|id| {
            let value = relation
                .derive_output_term(&id, inputs, &opened, challenges)
                .unwrap_or_else(|e| panic!("{id:?}: {e:?}"));
            (id, value)
        })
        .collect()
}

/// `derive_input_term` of `relation` for each id.
fn inputs<R>(
    relation: &R,
    challenges: &ConcreteSumcheckChallenges<F128, R>,
    ids: impl IntoIterator<Item = DerivedId>,
) -> Values
where
    R: ConcreteSumcheck<F128>,
    R::Symbolic: SymbolicSumcheck<DerivedId = DerivedId>,
{
    ids.into_iter()
        .map(|id| {
            let value = relation
                .derive_input_term(&id, challenges)
                .unwrap_or_else(|e| panic!("{id:?}: {e:?}"));
            (id, value)
        })
        .collect()
}

/// The instruction words of a test program, read back from its image: word `2i` is the low half
/// of image word `4 + i` and word `2i + 1` its high half (`program_words_fixture_with_facts` of
/// the test support), up to the final PC.
fn program_words(image: &[(u64, u64)], entry_pc: u64, final_pc: u64) -> Vec<u32> {
    let count = usize::try_from((final_pc - entry_pc) / 4 + 1).expect("a small program");
    let words: Vec<u32> = image
        .iter()
        .enumerate()
        .flat_map(|(i, &(index, value))| {
            assert_eq!(
                index,
                4 + i as u64,
                "the text is the contiguous image from word 4"
            );
            [value as u32, (value >> 32) as u32]
        })
        .collect();
    words[..count].to_vec()
}

/// Builds one reference fixture, including bytecode and prover preprocessing, statement
/// admission, and witness construction and replay
/// (`crates/binary-jolt-prover/src/test_programs.rs::program_words_fixture_with_facts`).
/// It then lowers the same instructions, builds fresh preprocessing and admits the statement at
/// the requested exponents. The bytecode column fold allocates a $2^b$-entry equality table,
/// scans the $2^b$ packed rows with at most 256 field additions per row, and reduces the
/// 256 column sums of each chunk of up to 4096 rows
/// (`crates/binary-jolt-verifier/src/public/bytecode.rs::packed_columns`).
/// Beyond setup and the fold, this makes a fixed set of relation
/// evaluations on points of length $O(a + b + \log T)$. The mask evaluation visits each
/// protected interval once per RAM address coordinate and once for the final suffix.
/// Constructing the JSON value takes time linear in the number of emitted fields and elements.
fn record(position: u64, spec: &Spec) -> Value {
    let configuration = Configuration::RV64I;
    // The program as the test support builds it, at its least exponents.
    let (base, natural, witness) =
        support::program_fixture_in(spec.program, spec.log_T.max(6), ProgramMode::Public);
    let final_pc = witness.final_pc();
    let image = natural
        .verifier()
        .program()
        .public()
        .expect("a public program")
        .image()
        .to_vec();
    let entry_pc = natural.verifier().program().metadata().entry_pc;
    // The support's memory layout with `8 << a` heap bytes, as the support itself adds when its
    // RAM exponent exceeds the program's
    // (`test_programs.rs::program_words_fixture_with_facts`), so that the statement admits RAM
    // exponent `a`.
    let m = &base.device.memory_layout;
    let memory_layout = MemoryLayout::try_new(&MemoryConfig {
        max_input_size: m.max_input_size,
        max_output_size: m.max_output_size,
        max_trusted_advice_size: m.max_trusted_advice_size,
        max_untrusted_advice_size: m.max_untrusted_advice_size,
        stack_size: m.stack_size,
        heap_size: 8 << spec.a,
        program_size: Some(m.program_size),
    })
    .expect("the memory layout with heap");
    let lowest_address = memory_layout.get_lowest_address();
    assert_eq!(
        lowest_address,
        m.get_lowest_address(),
        "the heap leaves the lowest address"
    );
    let device = JoltDevice {
        memory_layout,
        ..base.device.clone()
    };
    // The same instructions lowered at bytecode exponent `b`.
    let lowering = Layout::new_with_configuration(spec.b, spec.a, lowest_address, configuration)
        .expect("Rust's layout of the exponents");
    let instructions: Vec<_> = program_words(&image, entry_pc, final_pc)
        .iter()
        .enumerate()
        .map(|(i, &word)| {
            decode_instruction(
                word,
                entry_pc + 4 * i as u64,
                false,
                &configuration.source_profile(),
            )
            .expect("the instruction decodes")
        })
        .collect();
    let bytecode = Bytecode::preprocess(&instructions, &lowering).expect("the program lowers");
    assert_eq!(bytecode.log_K(), spec.b);
    let preprocessing = ProverPreprocessing::<TransparentBits>::new(
        Arc::new(bytecode),
        image,
        MachineConfig {
            program: ProgramMode::Public,
            ..MachineConfig::default()
        },
        (),
        entry_pc,
    )
    .expect("the preprocessing");
    let statement = Statement {
        continuation: None,
        device,
    };
    let trace = TraceExponent::try_from(u64::from(spec.log_T)).expect("an admitted trace exponent");
    let checked =
        CheckedInputs::of_statement(&preprocessing, &statement, trace, spec.a as u8, final_pc)
            .expect("the statement admits");
    let layout = checked.layout().clone();
    assert_eq!(
        (layout.log_K_bytecode(), layout.log_K_ram()),
        (spec.b, spec.a)
    );
    let program = preprocessing
        .verifier()
        .program()
        .public()
        .expect("a public program");
    let metadata = preprocessing.verifier().program().metadata();

    // Seeded points and challenges, in the order of the file's `points` and `challenges`.
    let mut rng = StdRng::seed_from_u64(DERIVED_SEED + position);
    let mut draw =
        |len: usize| -> Vec<F128> { (0..len).map(|_| F128::from_raw(rng.gen())).collect() };
    let t = usize::from(spec.log_T);
    let (a, b) = (spec.a, spec.b);
    let tau = draw(6 + t);
    let rho_1 = draw(6);
    let r_1 = draw(t);
    let x = draw(17);
    let r_3 = draw(t);
    let tau_out = draw(a);
    let a_ram = draw(a);
    let r_4 = draw(t);
    let r_5 = draw(t);
    let a_bc = draw(b);
    let r_6 = draw(t);
    let lane = draw(2);
    let gamma_read = draw(3);
    let gamma_ram_val = draw(2);
    let gamma_bc = draw(17);
    let gamma_ram_ra = draw(2);
    let delta = draw(5);
    let mu = draw(layout.certified_chunks().count());
    let gamma_protect = draw(1)[0];

    let p = x[..6].to_vec();
    let a_reg = a_ram[a - configuration.log_register_count()..].to_vec();
    let cat = |u: &[F128], v: &[F128]| -> Vec<F128> { u.iter().chain(v).copied().collect() };
    let mut values: Values = Vec::new();

    // SpartanOuter::derive_output_term uses the full rho_1 ++ r_1 point.
    let outer = SpartanOuter::new(t, tau.clone()).expect("SpartanOuter");
    values.extend(outputs(
        &outer,
        &Default::default(),
        &cat(&rho_1, &r_1),
        &Default::default(),
        [DerivedId::SpartanOuter(OuterDerived::EqTau)],
    ));

    // Each RouterCycle member uses r_3 in derive_output_term.
    let cycle_ids = |router: Router| {
        std::iter::once(RouterCycleDerived::EqCycle)
            .chain((0..8).map(RouterCycleDerived::WordWeight))
            .chain([RouterCycleDerived::OneWeight])
            .map(move |d| DerivedId::RouterCycle(router, d))
    };
    macro_rules! router_cycle {
        ($relation:ident, $router:expr) => {{
            let relation =
                $relation::new(&layout, r_1.clone(), x.clone()).expect(stringify!($relation));
            outputs(
                &relation,
                &relation.input_points().expect("the router's input points"),
                &r_3,
                &Default::default(),
                cycle_ids($router),
            )
        }};
    }
    values.extend(router_cycle!(RouterCycleVariant, ROUTERS[0]));
    values.extend(router_cycle!(RouterCycleShift, ROUTERS[1]));
    values.extend(router_cycle!(RouterCycleMemory, ROUTERS[2]));
    values.extend(router_cycle!(RouterCycleCompare, ROUTERS[3]));
    values.extend(router_cycle!(RouterCycleBranch, ROUTERS[4]));

    // RamOutputCheck takes the address prefix a_ram. The other read members end
    // their point at the common cycle suffix r_4.
    let registers = RegistersReadChecking::new(configuration, p.clone(), r_3.clone())
        .expect("RegistersReadChecking");
    let read_challenges = SumcheckChallenges::from_transcript_values(gamma_read.iter().copied())
        .expect("three coefficients");
    values.extend(outputs(
        &registers,
        &registers.input_points(),
        &cat(&a_reg, &r_4),
        &read_challenges,
        [DerivedId::RegistersReadChecking(
            ReadCheckingDerived::EqCycle,
        )],
    ));
    let ram = RamReadChecking::new(&layout, p.clone(), r_3.clone()).expect("RamReadChecking");
    values.extend(outputs(
        &ram,
        &ram.input_points(),
        &cat(&a_ram, &r_4),
        &Default::default(),
        [DerivedId::RamReadChecking(ReadCheckingDerived::EqCycle)],
    ));
    let output_check =
        RamOutputCheck::new(tau_out.clone(), p.clone(), Arc::clone(checked.shared_io()))
            .expect("RamOutputCheck");
    values.extend(outputs(
        &output_check,
        &Default::default(),
        &a_ram,
        &Default::default(),
        [
            OutputCheckDerived::EqTau,
            OutputCheckDerived::IoMask,
            OutputCheckDerived::ValIo,
        ]
        .map(DerivedId::RamOutputCheck),
    ));

    // RegistersValEvaluation::draw_challenges uses one and zero when there is no
    // outgoing register endpoint.
    let registers_val =
        RegistersValEvaluation::new(configuration, a_reg.clone(), p.clone(), r_4.clone())
            .expect("RegistersValEvaluation");
    let registers_val_challenges = SumcheckChallenges::from_transcript_values(
        [F128::from_raw(1), F128::from_raw(0)].into_iter(),
    )
    .expect("two coefficients");
    values.extend(outputs(
        &registers_val,
        &registers_val.input_points(),
        &r_5,
        &registers_val_challenges,
        [DerivedId::RegistersValEvaluation(ValEvaluationDerived::Lt)],
    ));
    values.extend(inputs(
        &registers_val,
        &registers_val_challenges,
        [
            ValEvaluationDerived::RegistersInitial,
            ValEvaluationDerived::RegistersFinal,
        ]
        .map(DerivedId::RegistersValEvaluation),
    ));
    // The input evaluation follows `memory/value/verify.rs::from_upstream`.
    let ram_initial_input =
        evaluate_words(&checked, checked.input_words(), &a_ram, &p).expect("the input evaluation");
    // `memory/read/verify.rs::RamProtection::draw` builds the protected ranges.
    // `memory/read/verify.rs::RamProtection::output` binds their mask at a_ram and scales
    // it by γ. Here gamma_protect supplies γ.
    // `memory/value/verify.rs::from_upstream_with_evaluators` passes on the weight.
    let protected = ProtectedWords::new(
        &checked.statement().device.memory_layout,
        metadata.pc_base,
        metadata.extent,
        1_u64 << checked.log_K_ram(),
    )
    .expect("the protected words");
    let mut mask = WordMask::<F128>::new(protected.ranges());
    for &coordinate in &a_ram {
        mask.bind_low(coordinate);
    }
    let protection_weight = gamma_protect * mask.at_suffix(0);
    let ram_val = RamValEvaluation::new(a_ram.clone(), p.clone(), r_4.clone(), ram_initial_input)
        .expect("RamValEvaluation")
        .with_protection_weight(protection_weight);
    let ram_val_challenges =
        SumcheckChallenges::from_transcript_values(gamma_ram_val.iter().copied())
            .expect("two coefficients");
    values.extend(outputs(
        &ram_val,
        &ram_val.input_points(),
        &r_5,
        &ram_val_challenges,
        [
            RamValEvaluationDerived::Lt,
            RamValEvaluationDerived::ProtectionWeight,
            RamValEvaluationDerived::EqReadCycle,
        ]
        .map(DerivedId::RamValEvaluation),
    ));
    values.extend(inputs(
        &ram_val,
        &ram_val_challenges,
        [DerivedId::RamValEvaluation(
            RamValEvaluationDerived::RamInitialInput,
        )],
    ));

    // `memory/bytecode/verify.rs::from_points` builds the member and
    // `memory/bytecode/verify.rs::finish` computes the folds at a_bc.
    let points = BytecodeReadPoints::new(&x, a_reg.clone(), r_3.clone(), r_4.clone(), r_5.clone())
        .expect("BytecodeReadPoints");
    let address = BytecodeReadAddress::new(
        metadata.pc_base,
        b,
        points,
        entry_pc,
        final_pc,
        configuration,
        metadata.extent,
    )
    .expect("BytecodeReadAddress");
    let bc_challenges = SumcheckChallenges::from_transcript_values(gamma_bc.iter().copied())
        .expect("seventeen coefficients");
    values.extend(inputs(
        &address,
        &bc_challenges,
        [
            BytecodeAddressDerived::EntryPc,
            BytecodeAddressDerived::FinalPc,
        ]
        .map(DerivedId::BytecodeReadAddress),
    ));
    values.extend(outputs(
        &address,
        &address.input_points(),
        &a_bc,
        &bc_challenges,
        [DerivedId::BytecodeReadAddress(
            BytecodeAddressDerived::EqFinal,
        )],
    ));
    let codec = Codec::for_configuration(configuration, metadata.lowest_address, metadata.pc_base);
    let columns =
        packed_bytecode_columns(program.rows(), &a_bc, configuration).expect("the columns");
    let (folds, capture) = address
        .public_weights(&bc_challenges)
        .and_then(|weights| weights.from_columns_with_capture(&columns, &codec, &a_bc))
        .expect("the bytecode folds");
    assert!(capture.is_none(), "RV64I has no capture");

    // `reduce/cycles/verify.rs::from_upstream` builds these members, evaluated here at r_6.
    let read_cycle = BytecodeReadCycle::new(
        &layout,
        folds,
        a_bc.clone(),
        r_3.clone(),
        r_4.clone(),
        r_5.clone(),
    )
    .expect("BytecodeReadCycle");
    values.extend(outputs(
        &read_cycle,
        &read_cycle.input_points(),
        &r_6,
        &Default::default(),
        CYCLE_WEIGHTS
            .map(BytecodeCycleDerived::BytecodeFold)
            .into_iter()
            .chain(CYCLE_WEIGHTS.map(BytecodeCycleDerived::Weight))
            .map(DerivedId::BytecodeReadCycle),
    ));
    let ra_product =
        RamRaProduct::new(&layout, a_ram.clone(), r_4.clone(), r_5.clone()).expect("RamRaProduct");
    let ra_challenges = SumcheckChallenges::from_transcript_values(gamma_ram_ra.iter().copied())
        .expect("two coefficients");
    values.extend(outputs(
        &ra_product,
        &ra_product.input_points(),
        &r_6,
        &ra_challenges,
        [RamRaProductDerived::EqRead, RamRaProductDerived::EqVal].map(DerivedId::RamRaProduct),
    ));
    let bits =
        BitsReduction::new(&layout, r_3.clone(), r_5.clone(), x.clone()).expect("BitsReduction");
    let bits_challenges = SumcheckChallenges::from_transcript_values(delta.iter().copied())
        .expect("five coefficients");
    values.extend(inputs(
        &bits,
        &bits_challenges,
        (0..2).map(|i| DerivedId::BitsReduction(BitsReductionDerived::PosZero(i))),
    ));
    values.extend(outputs(
        &bits,
        &bits.input_points(),
        &r_6,
        &bits_challenges,
        (0..bits.columns())
            .map(|y| DerivedId::BitsReduction(BitsReductionDerived::ColumnWeight(y))),
    ));
    let mirror = ChunkMirror::new(&layout, &a_bc, &a_ram, &x, r_3.clone()).expect("ChunkMirror");
    let mirror_challenges = SumcheckChallenges::from_transcript_values(mu.iter().copied())
        .expect("the chunk coefficients");
    values.extend(inputs(
        &mirror,
        &mirror_challenges,
        [DerivedId::ChunkMirror(ChunkMirrorDerived::MirrorInput)],
    ));
    values.extend(outputs(
        &mirror,
        &mirror.input_points(),
        &r_6,
        &mirror_challenges,
        std::iter::once(ChunkMirrorDerived::EqCycle)
            .chain((0..mu.len()).map(ChunkMirrorDerived::MirrorWeight))
            .map(DerivedId::ChunkMirror),
    ));

    let io = checked.io();
    let val_io: Vec<(u64, u64)> = io
        .segments
        .iter()
        .flat_map(|segment| (segment.start_index as u64..).zip(segment.words.iter().copied()))
        .collect();
    json!({
        "program": spec.program.name(),
        "log_T": spec.log_T,
        "lowest_address": layout.lowest_address(),
        "ram_widths": widths(layout.ram_ra()),
        "bytecode_widths": widths(layout.bytecode_ra()),
        "public": {
            "pc_base": metadata.pc_base,
            "rows": rows(preprocessing.bytecode()),
            "initial_ram": pairs(&preprocessing.initial_ram(&checked)),
            "io_mask": [io.io_mask_start as u64, io.io_mask_end as u64],
            "val_io": pairs(&val_io),
            "entry": entry_pc,
            "final": final_pc,
        },
        "input_ram": pairs(checked.input_words()),
        "points": {
            "tau": elements(&tau),
            "rho_1": elements(&rho_1),
            "r_1": elements(&r_1),
            "x": elements(&x),
            "r_3": elements(&r_3),
            "tau_out": elements(&tau_out),
            "a_ram": elements(&a_ram),
            "r_4": elements(&r_4),
            "r_5": elements(&r_5),
            "a_bc": elements(&a_bc),
            "r_6": elements(&r_6),
            "lane_a": element(lane[0]),
            "lane_b": element(lane[1]),
        },
        "challenges": {
            "gamma_read": elements(&gamma_read),
            "gamma_ram_val": elements(&gamma_ram_val),
            "gamma_bc": elements(&gamma_bc),
            "gamma_ram_ra": elements(&gamma_ram_ra),
            "delta": elements(&delta),
            "mu": elements(&mu),
            "gamma_protect": element(gamma_protect),
        },
        "bytecode_folds": elements(&folds),
        "derived": values
            .into_iter()
            .map(|(id, value)| json!([format!("{id:?}"), element(value)]))
            .collect::<Vec<_>>(),
    })
}

/// The records in `SPECS` order. Calls `record` once per spec. Building the enclosing JSON
/// value also traverses the records to serialize them into its array.
pub fn body() -> Value {
    let records: Vec<Value> = SPECS
        .iter()
        .zip(0..)
        .map(|(spec, position)| record(position, spec))
        .collect();
    json!({ "source": SOURCE, "gaps": GAPS, "records": records })
}

/// The source of the values, for the file's `source` field.
pub const SOURCE: &str = "per record, support::program_fixture_in(program, max(log_T, 6), \
    Public) of the prover's test support gives the statement, the image and the final PC; the \
    statement's memory layout gains 8 << a heap bytes, as the support adds when its RAM exponent \
    exceeds the program's, so that it admits RAM exponent a; the \
    instruction words (the image's text from word 4, low half first, up to the final PC) are \
    decoded with decode_instruction and lowered with Bytecode::preprocess at \
    Layout::new_with_configuration(b, a, lowest_address, Configuration::RV64I); \
    ProverPreprocessing::new(bytecode, image, MachineConfig { program: Public }) and \
    CheckedInputs::of_statement(preprocessing, statement with log_T, a, final_pc) admit it, and \
    the widths are those of checked.layout(). The points and challenges are F128::from_raw of \
    StdRng::seed_from_u64(DERIVED_SEED + record index) draws, in the order tau, rho_1, r_1, x, \
    r_3, tau_out, a_ram, r_4, r_5, a_bc, r_6, lane_a, lane_b, gamma_read, gamma_ram_val, \
    gamma_bc, gamma_ram_ra, delta, mu, gamma_protect. With p = x[0..6] and a_reg the last log_register_count() \
    coordinates of a_ram, each \
    relation is built by its public new and evaluated with its own derive_opening_points at the \
    sum-check point named here, then derive_output_term (or derive_input_term for RegistersInitial, \
    RegistersFinal, RamInitialInput, EntryPc, FinalPc, PosZero and MirrorInput): SpartanOuter::new(log_T, tau) at rho_1 ++ r_1; \
    RouterCycle{Variant,Shift,Memory,Compare,Branch}::new(layout, r_1, x) at r_3; \
    RegistersReadChecking::new(RV64I, p, r_3) at a_reg ++ r_4 with gamma_read; \
    RamReadChecking::new(layout, p, r_3) at a_ram ++ r_4; RamOutputCheck::new(tau_out, p, \
    checked.shared_io()) at a_ram; RegistersValEvaluation::new(RV64I, a_reg, p, r_4) at r_5 with \
    coefficients (1, 0); RamValEvaluation::new(a_ram, p, r_4, evaluate_words(checked, \
    checked.input_words(), a_ram, p)).with_protection_weight(w) at r_5 with gamma_ram_val, where \
    w is gamma_protect times WordMask::new(ProtectedWords::new(memory_layout, pc_base, extent, \
    2^a).ranges()) bound low first at a_ram and read at suffix 0, as RamProtection::output \
    computes it; BytecodeReadAddress::new(pc_base, \
    b, BytecodeReadPoints::new(x, a_reg, r_3, r_4, r_5), entry, final, RV64I, extent) at a_bc with \
    gamma_bc; bytecode_folds is public_weights(gamma_bc).from_columns_with_capture(\
    packed_bytecode_columns(program.rows(), a_bc, RV64I), Codec::for_configuration(RV64I, \
    lowest_address, pc_base), a_bc), in CycleWeight order (Router, Read, Val, Entry, Next); \
    BytecodeReadCycle::new(layout, bytecode_folds, a_bc, r_3, r_4, r_5), RamRaProduct::new(layout, \
    a_ram, r_4, r_5) with gamma_ram_ra, BitsReduction::new(layout, r_3, r_5, x) with delta and \
    ChunkMirror::new(layout, a_bc, a_ram, x, r_3) with mu, all at r_6; ColumnWeight runs \
    over BitsReduction::columns() and MirrorWeight over the chunks. Challenges go through \
    SumcheckChallenges::from_transcript_values. A derived id is named by its Rust Debug form \
    (format!(\"{id:?}\") of DerivedId). The public rows are the columns of \
    preprocessing.bytecode().rows() as runs.json records them; initial_ram is \
    ProverPreprocessing::initial_ram(checked); io_mask is [io_mask_start, io_mask_end) and val_io \
    the words of the segments of checked.io(); input_ram is checked.input_words(). The field \
    elements are F128::to_raw in hexadecimal";

/// What Rust's public API does not expose, or what the generator passes through, for the
/// file's `gaps` field.
pub const GAPS: &str = concat!(
    "Rust reads each sum-check point from its batch reduction (output \
    check a prefix, the other members a suffix of the batch point); the generator passes each \
    member its point directly, so the batch offsets are not exercised. Three values are \
    pass-throughs of a constructor argument, not computed inside the relation: RamInitialInput \
    returns the evaluation given to RamValEvaluation::new (computed here by \
    public/ram_init.rs::evaluate_words, as memory/value/verify.rs::from_upstream does), BytecodeFold returns \
    the folds given to BytecodeReadCycle::new (computed here as \
    memory/bytecode/verify.rs::finish does), and ProtectionWeight returns the weight given to \
    RamValEvaluation::with_protection_weight (computed here as RamProtection::output does, with \
    the seeded gamma_protect in place of the transcript's draw). MirrorWeight(c) is read, not computed: \
    ChunkMirror's derive_output_term returns mu[c] of the challenge bundle passed to it ",
    "(reduce/cycles/chunk_mirror.rs::ChunkMirror::derive_output_term and ChunkMirror::weight). \
    RegistersInitial and RegistersFinal are zero because the base path binds no register endpoint. \
    theta is not recorded: no recorded value reads it (the route \
    weights and ControlOne are in route_weights.json). lane_a, lane_b, gamma_read, gamma_ram_val, \
    gamma_ram_ra and gamma_bc[16] are recorded but enter no recorded value and no fold; Kappa \
    (gamma_bc[16]) enters only BytecodeReadAddress's input and output expressions ",
    "(claims/bytecode_read.rs::BytecodeReadAddressSymbolic::output_expression and consumer). \
    delta has five entries, not four: BitsReductionChallenges has the five native coefficients VariantBits, PosRa0, PosRa1, \
    ShouldBranch and Inc. Ids outside the base path (Rs1Domain, RamInitialSnapshot, RamFinalSnapshot, \
    HaltCoefficient, the capture terms, ImageInitEval and the link terms) are not recorded",
);
