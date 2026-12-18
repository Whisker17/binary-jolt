use super::super::mul;
use super::{
    asm, count_classes, load_address, rows, verify, Addon, BigintFlavour, CheckedInputs, Chunk,
    Configuration, DecodeMode, Fixture, KeccakCall, MemoryLayout, PortCall, ProverPreprocessing,
    TraceExponent, TraceInputs, TraceOutput, VerifyRequest, WhirBits,
};
use binary_jolt_arith::family::capacity::{RecordEntries, RecordEntry, RecordType};
use binary_jolt_arith::{integer::MOpcode, keccak::KeccakPartition, straddle::Family};
use binary_jolt_isa::admit_advice_elf;
use binary_jolt_trace::{adapt_with_keccak_records, Execution};
use binary_jolt_tracer::SourceTracerBackend;
use binary_jolt_verifier::proof::{check_frontend, inspect, inspect_checked, stream::ProofReads};
use binary_jolt_verifier::{
    admission::{bounds::MAX_FRONTEND_MEMBERS, descriptor::DomainError},
    advice::CheckedAdvisedExecution,
    bitz::{bigint::BigintHeader, plan::plan_bigint_records},
    grinding::{PhaseSite, RoundBatch},
    hash_suite::HashSuite,
    join::ChunkProof,
    stages::memory::read::RamPortPlan,
    transcript::RecordedTranscript,
    verifier::replay_chunk_bytes,
};
use jolt_program::execution::JoltProgram;
use std::{num::NonZeroUsize, ops::Range};

#[path = "../../../rest/p1_count_header/matrix/committed_xbigint/inventory.rs"]
mod inventory;

const FULL: Configuration = Configuration::ALL_ON.with(Addon::Xbigint);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Attachment {
    M,
    Store,
    Load,
    Cl,
    Gf,
    Short,
    Sponge,
    Wide,
}

fn program(memory: &MemoryLayout, classes: Range<usize>, omit: Option<Attachment>) -> Vec<u32> {
    let mut words = vec![
        asm::auipc(10, 2),
        asm::addi(11, 10, 256),
        asm::addi(12, 10, 512),
    ];
    load_address(&mut words, 5, memory.untrusted_advice_start);
    words.extend([asm::ld(2, 5, 0), asm::sd(10, 2, 0), asm::sd(11, 2, 0)]);
    let mut emit = |kind, word| {
        words.push(if omit == Some(kind) {
            asm::addi(0, 0, 0)
        } else {
            word
        });
    };
    emit(Attachment::Store, asm::sd(12, 2, 7));
    emit(Attachment::Load, asm::ld(4, 12, 7));
    emit(Attachment::M, mul(6, 2, 4));
    emit(Attachment::Cl, asm::add(7, 2, 4) | (5 << 25) | (1 << 12));
    emit(
        Attachment::Gf,
        (0x60 << 25) | (4 << 20) | (2 << 15) | (8 << 7) | 0x0b,
    );
    for flavour in BigintFlavour::all().skip(classes.start).take(classes.len()) {
        emit(Attachment::Wide, flavour.word());
    }
    emit(Attachment::Short, KeccakCall::Sha3_256_64.word());
    emit(Attachment::Sponge, KeccakCall::KeccakFXor.word());
    words.push(asm::jolt_success());
    words
}

// The streaming advice helper discards second words. Retain both crossings and the GF pair.
fn trace(
    elf: Vec<u8>,
    inputs: TraceInputs,
    prep: &ProverPreprocessing<WhirBits>,
    entry: u64,
    rows: NonZeroUsize,
) -> TraceOutput<Execution> {
    let memory = MemoryLayout::try_new(&inputs.memory_config).unwrap();
    let bytecode = prep.bytecode();
    let protected = admit_advice_elf(&elf, &memory, bytecode.pc_base(), bytecode.extent()).unwrap();
    let guest = JoltProgram::from_elf_bytes_with_profile(elf, FULL.source_profile().base_isa());
    let out = SourceTracerBackend::for_bytecode(bytecode, DecodeMode::Strict)
        .with_streaming_rows(rows)
        .with_protected_words(protected)
        .trace_keccak(&guest, inputs)
        .unwrap();
    let execution =
        adapt_with_keccak_records(bytecode, &prep.image(), &memory, entry, out.trace).unwrap();
    TraceOutput::with_dimensions(
        out.dimensions,
        execution,
        out.device,
        out.final_memory,
        out.advice_tape,
    )
}

fn populations(
    execution: &Execution,
    classes: Range<usize>,
    omit: Option<Attachment>,
) -> (BigintHeader, [u8; 8]) {
    let live = |kind| u8::from(omit != Some(kind));
    let records = execution.precompile_records.as_ref().unwrap();
    assert_eq!(records.carryless.len(), usize::from(live(Attachment::Cl)));
    assert_eq!(records.gf.len(), usize::from(live(Attachment::Gf)));
    let crossings = execution
        .straddles
        .iter()
        .map(|s| s.words.xor_deltas.is_some());
    assert!(crossings.eq([Attachment::Store, Attachment::Load]
        .into_iter()
        .filter(|&k| live(k) != 0)
        .map(|k| k == Attachment::Store)));
    let calls = execution.ports.iter().filter_map(|p| match p.call {
        PortCall::Keccak(call) => Some(call),
        PortCall::Bigint(_) => None,
    });
    assert!(calls.eq([
        (Attachment::Short, KeccakCall::Sha3_256_64),
        (Attachment::Sponge, KeccakCall::KeccakFXor)
    ]
    .into_iter()
    .filter_map(|(k, c)| (live(k) != 0).then_some(c))));
    let header = BigintHeader {
        integer_counts: MOpcode::ALL
            .map(|op| u64::from(op == MOpcode::MUL && omit != Some(Attachment::M))),
        counts: std::array::from_fn(|i| {
            u64::from(classes.contains(&i) && omit != Some(Attachment::Wide))
        }),
    };
    assert_eq!(
        count_classes(&execution.ports, 0..execution.facts.len()),
        header.counts
    );
    let exponents = [
        live(Attachment::Gf),
        live(Attachment::Short),
        live(Attachment::Sponge),
        0,
        live(Attachment::Cl),
        0,
        live(Attachment::Load),
        live(Attachment::Store),
    ];

    (header, exponents)
}

fn roundtrip(fixture: &Fixture) -> (ChunkProof, CheckedAdvisedExecution) {
    let key = fixture.preprocessing.verifier();
    let trace = TraceExponent::try_from(u64::from(fixture.execution.log_T())).unwrap();
    let (mut chunks, common) = fixture.try_prove(trace).unwrap();
    assert_eq!(chunks.len(), 1);
    let chunk = chunks.pop().unwrap().chunk;
    let stmt = &chunk.statement;
    assert!(stmt.continuation.is_none());
    let reads = ProofReads::capture(|| {
        verify(VerifyRequest::chunk_bytes(
            key,
            stmt,
            &chunk.proof,
            Chunk(Some(&common)),
        ))
        .map(drop)
    })
    .unwrap();
    reads
        .replay(&chunk.proof, || {
            Ok(inspect(&chunk.proof, key, stmt)?.body_offset())
        })
        .unwrap();
    (chunk, common)
}

fn check(
    suite: HashSuite,
    classes: Range<usize>,
    omit: Option<Attachment>,
    bytecode_members: usize,
    rectangles: usize,
) {
    let row = rows::scoped_eth_block_for(FULL, suite).unwrap();
    let fixture = Fixture::trace_with(&row, 3, |m| program(m, classes.clone(), omit), trace);
    let key = fixture.preprocessing.verifier();
    assert_eq!(key.hash_suite(), suite);
    let execution = &fixture.execution;
    assert_eq!(execution.log_T(), 5);

    let (header, exponents) = populations(execution, classes.clone(), omit);
    let (chunk, common) = roundtrip(&fixture);
    let (stmt, proof) = (&chunk.statement, &chunk.proof);
    let request = || VerifyRequest::chunk_bytes(key, stmt, proof, Chunk(Some(&common)));
    let checked = inspect_checked(proof, key, stmt).unwrap();
    assert_eq!(inspect(proof, key, stmt).unwrap().counts(), Some(&header));
    assert_eq!(checked.families().exponents(), exponents);
    let records = [
        (Attachment::Gf, RecordType::GfMultiply(0)),
        (
            Attachment::Short,
            RecordType::Keccak(KeccakPartition::Short),
        ),
        (
            Attachment::Sponge,
            RecordType::Keccak(KeccakPartition::Sponge),
        ),
        (Attachment::Cl, RecordType::CarrylessMultiply(0)),
        (Attachment::Load, RecordType::StraddleLoad(14)),
        (Attachment::Store, RecordType::StraddleStore(10)),
        (Attachment::M, RecordType::M(MOpcode::MUL)),
    ]
    .into_iter()
    .chain(
        BigintFlavour::all()
            .skip(classes.start)
            .take(classes.len())
            .map(|f| (Attachment::Wide, RecordType::Bigint(f))),
    )
    .filter(|(attachment, _)| Some(*attachment) != omit)
    .map(|(_, ty)| RecordEntry::new(ty, 1, ty.has_count().then_some(1)).unwrap());
    let mut records: Vec<_> = records.collect();
    records.sort_by_key(|entry| entry.ty().id());
    let records = RecordEntries::new(records).unwrap();
    assert_eq!(checked.records().unwrap(), &records);
    let expected = CheckedInputs::of_record_header(
        key,
        stmt,
        TraceExponent::literal::<5>(),
        execution.log_K_ram,
        records,
        execution.final_pc(),
        true,
    )
    .unwrap();
    let families = checked.families();
    let sheets = if classes.len() == 10 { 4 } else { 2 };
    assert_eq!(families.placement().committed_sheets(), sheets);
    assert_eq!(families.placement().rects().len(), rectangles);
    assert_eq!(families.placement(), expected.families().placement());
    assert_eq!(
        families.integer_placement(),
        expected.families().integer_placement()
    );
    assert_eq!(
        families.bigint_placement(),
        expected.families().bigint_placement()
    );
    let hosting = checked.hosting().unwrap();
    let members = [
        RoundBatch::Outer,
        RoundBatch::Slots,
        RoundBatch::Cycles,
        RoundBatch::Read,
        RoundBatch::Image,
        RoundBatch::Value,
        RoundBatch::Bytecode,
        RoundBatch::Reduction,
        RoundBatch::Columns,
    ]
    .map(|b| hosting.members(b).count());
    assert_eq!(
        members,
        [
            usize::from(exponents[0] + exponents[4]),
            0,
            usize::from(exponents[6] + exponents[7]),
            0,
            0,
            0,
            bytecode_members,
            1,
            0
        ],
        "{omit:?}"
    );
    if omit.is_none() {
        let record = || replay_chunk_bytes::<RecordedTranscript, _>(request());
        let recorded = inventory::check(&checked, proof, record);
        check_occupied_descriptor(&checked, &recorded, classes);
    }
}

fn check_occupied_descriptor(
    checked: &CheckedInputs<'_, WhirBits>,
    recorded: &RecordedTranscript,
    classes: Range<usize>,
) {
    let bytes = checked
        .families()
        .words()
        .into_iter()
        .flat_map(u64::to_le_bytes)
        .collect::<Vec<_>>();
    // Pin every rectangle in descriptor order independently of the allocator used above.
    let placement = match (classes.start, classes.end) {
        (0, 10) => "8fbcd0f071797e7e131e2f905ce9225c883a93a51a59cd0d9fdcd7e1b676c214",
        (0, 5) => "7b33b32ec4504baca39a17e8711029351c39866c21f69a00f7d4a5cb1c6583de",
        (5, 10) => "4bbd6ed27095f2f0bdd3596c0450619533e5f00e4c62bd42fe104af6ebedd2b9",
        _ => panic!("unexpected class panel"),
    };
    assert_eq!(hex::encode(HashSuite::Sha3_256.digest(&bytes)), placement);
    let order = KeccakPartition::ALL
        .map(RamPortPlan::keccak_family)
        .into_iter()
        .chain(
            BigintFlavour::all()
                .skip(classes.start)
                .take(classes.len())
                .map(|f| RamPortPlan::family(PortCall::Bigint(f))),
        )
        .chain(Family::ALL.map(Family::ram_port_id));
    assert!(checked
        .port_families()
        .families()
        .iter()
        .map(|g| g.id)
        .eq(order));
    let phases = checked
        .phase_plan()
        .unwrap()
        .iter()
        .map(|p| p.site())
        .collect::<Vec<_>>();
    assert_eq!(
        phases,
        [
            PhaseSite::KeccakLow,
            PhaseSite::KeccakTop,
            PhaseSite::BigintRegistration,
            PhaseSite::F2,
            PhaseSite::Membership,
            PhaseSite::BinaryGather,
            PhaseSite::BinaryGather,
            PhaseSite::StraddleValue(0),
            PhaseSite::StraddleGather(0),
            PhaseSite::StraddleValue(1),
            PhaseSite::StraddleGather(1),
            PhaseSite::Link,
            PhaseSite::BigintRecord,
            PhaseSite::PointerCertificate,
            PhaseSite::Output,
            PhaseSite::RegisterRead,
            PhaseSite::RamProtect,
            PhaseSite::KeccakRecords,
            PhaseSite::KeccakRecords,
            PhaseSite::BinaryRecords,
            PhaseSite::BinaryRecords,
            PhaseSite::Ports
        ]
    );
    // Link points, then late port parameters in Short, Sponge, class, load, store order.
    let mut expected = vec![8, 1, 5, 5];
    expected.extend([1, 1, 3, 6, 6, 6]);
    expected.extend([1, 1, 2, 6, 6]);
    for i in classes {
        if i % 2 == 0 {
            expected.extend([1, 1, 3, 6, 6, 6]);
        } else {
            expected.extend([1, 1, 2, 6, 6]);
        }
    }
    expected.extend([4, 1, 6, 4, 1, 1, 6]);
    let widths = recorded
        .draws()
        .iter()
        .filter(|d| {
            d.caller.file().contains("stages/link/")
                || d.caller.file().ends_with("reduce/ports/batch/draws.rs")
        })
        .map(|d| d.fields)
        .collect::<Vec<_>>();
    assert_eq!(widths, expected);
}

// keep: (d) both production suites bind all live families and every wide class
#[test]
fn occupied_block() {
    for suite in HashSuite::ALL {
        check(suite, 0..10, None, 108, 430);
    }
}

// keep: (d) pin the first five wide classes with both misaligned families
#[test]
fn occupied_block_first_panel() {
    for suite in HashSuite::ALL {
        check(suite, 0..5, None, 73, 261);
    }
}

// keep: (d) the last five wide classes have a different placement
#[test]
fn occupied_block_last_panel() {
    for suite in HashSuite::ALL {
        check(suite, 5..10, None, 73, 249);
    }
}

fn ceiling_roundtrip(suite: HashSuite) {
    // The cutter must fit 13 rounded M classes even before it knows the role.
    // Stay one below each ceiling until BitZ needs an auxiliary root.
    let counts = [1; BigintFlavour::COUNT];
    let (repeats, log_T) = (7..=11)
        .map(|k| ((1u64 << k) - 1, k + 4))
        .find(|&(n, t)| {
            plan_bigint_records(&[n; MOpcode::ALL.len()], &counts, t)
                .unwrap()
                .is_some_and(|plan| plan.schedule.aux.is_some())
        })
        .unwrap();
    let row = rows::scoped_eth_block_for(FULL, suite).unwrap();
    let fixture = Fixture::trace_with(
        &row,
        3,
        |memory| {
            let mut words = program(memory, 0..10, Some(Attachment::M));
            let halt = words.pop().unwrap();
            load_address(&mut words, 5, repeats);
            let start = words.len();
            for funct3 in 0..8 {
                let op = mul(6, 2, 4) | (funct3 << 12);
                words.push(op);
                if funct3 == 0 || funct3 >= 4 {
                    words.push(op | 0x08);
                }
            }
            words.push(asm::addi(5, 5, -1));
            let offset = -4 * i32::try_from(words.len() - start).unwrap();
            words.extend([asm::bne(5, 0, offset), halt]);
            words
        },
        trace,
    );
    assert_eq!(fixture.execution.log_T(), log_T);
    let (chunk, _) = roundtrip(&fixture);
    let key = fixture.preprocessing.verifier();
    assert_eq!(key.hash_suite(), suite);
    let checked = inspect_checked(&chunk.proof, key, &chunk.statement).unwrap();
    let parsed = inspect(&chunk.proof, key, &chunk.statement).unwrap();
    let header = parsed.counts().unwrap();
    assert_eq!(header.integer_counts, [repeats; MOpcode::ALL.len()]);
    assert_eq!(header.counts, counts);
    let hosting = checked.hosting().unwrap();
    assert_eq!(hosting.members(RoundBatch::Outer).count(), 11);
    let members = check_frontend(&checked, &hosting).unwrap();
    assert_eq!(members, MAX_FRONTEND_MEMBERS - 4);
}

// keep: (d) the largest committed Single round-trips under SHA3
#[test]
fn ceiling_sha3() {
    ceiling_roundtrip(HashSuite::Sha3_256);
}

// keep: (d) the largest committed Single round-trips under Keccak
#[test]
fn ceiling_keccak() {
    ceiling_roundtrip(HashSuite::Keccak256);
}

// keep: (a) empty families remain admissible under the full profile
#[test]
fn empty_families() {
    for (absent, members, rectangles) in [
        (Attachment::M, 72, 255),
        (Attachment::Load, 66, 245),
        (Attachment::Store, 65, 244),
        (Attachment::Cl, 72, 259),
        (Attachment::Gf, 72, 259),
        (Attachment::Short, 63, 242),
        (Attachment::Sponge, 63, 243),
        (Attachment::Wide, 38, 80),
    ] {
        for suite in HashSuite::ALL {
            check(suite, 0..5, Some(absent), members, rectangles);
        }
    }
}

// keep: (a) removing any add-on changes the production profile
#[test]
fn absent_attachments() {
    for suite in HashSuite::ALL {
        for addon in [
            Addon::M,
            Addon::Zicclsm,
            Addon::Zbc,
            Addon::Xgf128,
            Addon::Xkeccak,
            Addon::Xbigint,
        ] {
            let config = Configuration::from_mask(FULL.mask() ^ (1 << addon as u8)).unwrap();
            assert!(matches!(
                rows::scoped_eth_block_for(config, suite),
                Err(DomainError::NotAdmitted)
            ));
        }
    }
}
