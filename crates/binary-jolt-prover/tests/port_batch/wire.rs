//! Port-batch admission, section presence at the typed verifier, the plan's
//! record exponent, and the static column point's draw site.
use crate::fixture::{guest_words, prepare_elf_padded_with_scheme, Prepared};
use crate::key::{calls, family, port_code, stacked, Key, KECCAK, MULMOD};
use crate::stage::{ported, Kind, Ported};
use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::commitment::transparent::TransparentBits;
use binary_jolt_prover::prover::wire_log;
use binary_jolt_prover::prover::{prove, prove_with_transcript};
use binary_jolt_prover::stages::link::ports::prove_reduce_ports;
use binary_jolt_verifier::admission::Admission;
use binary_jolt_verifier::error::{BinaryJoltVerifierError, ProofDecodeError};
use binary_jolt_verifier::grinding::{PhaseNonces, VectorProver, VectorVerifier};
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::proof::{inspect, inspect_checked};
use binary_jolt_verifier::stages::reduce::ports::{
    draw_parameters, prepare_ports, LateInputs, PortGeometry, PortPoints, Selector, TileTable,
    WordSource,
};
use binary_jolt_verifier::stages::router::cycles::ports::{PortLinkDraws, PortLinkValues};
use binary_jolt_verifier::transcript::{recorded_fixture, RecordedTranscript};
use binary_jolt_verifier::verifier::ByteAdmission;
use binary_jolt_verifier::verifier::{replay_bytes, verify, Single, VerifyRequest};
use binary_jolt_verifier::whir::WhirBits;
use jolt_field::{One, F128};
use jolt_transcript::TranscriptEvent;
use sha2::{Digest, Sha256};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

const MIXED: [Kind; 2] = [
    Kind::Keccak { records: 3 },
    Kind::Mulmod {
        records: 2,
        live: 3,
    },
];
const MODES: [ProgramMode; 2] = [ProgramMode::Public, ProgramMode::Committed];

fn ports(key: &Key) -> Ported<'_> {
    ported(key, &MIXED, true, |families| {
        families.iter().map(|family| stacked(family, 6)).collect()
    })
}

// keep: (a) both program modes prove and verify the port batch
#[test]
fn public_and_committed_modes_prove_and_verify_with_ports() {
    for mode in MODES {
        let key = Key::new(Configuration::RV64I, mode);
        let ported = ports(&key);
        let (batch, claims) = ported.prove(&mut recorded_fixture(b"rf-ports")).unwrap();
        let verified = ported.verify(&batch, &mut recorded_fixture(b"rf-ports"));
        assert_eq!(verified.unwrap(), claims, "{mode:?}");
    }
}

// keep: (e) an occupied family requires a batch and a key without ports rejects an unexpected batch
#[test]
fn an_occupied_family_without_its_batch_rejects() {
    let key = Key::new(Configuration::RV64I, ProgramMode::Committed);
    let ported = ports(&key);
    let (batch, _) = ported.prove(&mut recorded_fixture(b"rf-ports")).unwrap();
    let replayed = key.replay(&key.prove(), &key.checked());
    let mut vectors =
        VectorVerifier::planned(PhaseNonces::default(), ported.port_phases().unwrap());
    let absent = prepare_ports(
        &ported.checked,
        (&replayed.memory_read, &replayed.memory_value),
        None,
        (
            &ported.points.r_bit,
            LateInputs {
                draws: &PortLinkDraws::default(),
                values: &PortLinkValues::default(),
                r_3: &[],
                keccak_addresses: &[],
            },
            None,
        ),
        None,
        &mut recorded_fixture(b"rf-ports"),
        &mut vectors,
        |_, _| Ok(()),
    );
    assert!(matches!(
        absent,
        Err(BinaryJoltVerifierError::ProofShape(
            ProofDecodeError::ProofShape
        ))
    ));
    let Prepared {
        preprocessing,
        statement,
        ..
    } = &key.prepared;
    let (plain, mut logs) = wire_log::capture(|| key.prove());
    verify(VerifyRequest::bytes(
        preprocessing.verifier(),
        statement,
        &plain,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
    let verifier = preprocessing.verifier();
    let log = logs.pop().unwrap();
    let end = log
        .iter()
        .rev()
        .find(|item| item.label == "memory.bytecode" && item.kind == "output")
        .unwrap()
        .range
        .end;
    let mut unexpected = plain.clone();
    let fields = batch
        .proof
        .body
        .fields
        .iter()
        .flatten()
        .flat_map(|field| field.to_raw().to_le_bytes());
    drop(unexpected.splice(end..end, fields));
    assert!(unexpected.len() > plain.len());
    assert!(verify(VerifyRequest::bytes(
        verifier,
        statement,
        &unexpected,
        ByteAdmission::Execution,
        Single::default()
    ))
    .is_err());
    // The transparent proof fills the admitted span exactly. Any extra
    // payload exceeds the budget before the body reader runs.
    assert_eq!(
        inspect(&plain, verifier, statement).unwrap().byte_bound(),
        plain.len() as u64
    );
    let extra = [plain.as_slice(), &[0; 16]].concat();
    assert!(matches!(
        verify(VerifyRequest::bytes(
            verifier,
            statement,
            &extra,
            ByteAdmission::Execution,
            Single::default()
        )),
        Err(BinaryJoltVerifierError::Wire {
            at: 0,
            error: ProofDecodeError::Length
        })
    ));
}

// keep: (e) an extra field within the WHIR hint budget must fail at the first unused byte
#[test]
fn unoccupied_port_payload_after_the_opening_rejects_at_the_cursor() {
    let (config, mode) = (Configuration::RV64I, ProgramMode::Committed);
    let admission = Admission::fixture::<WhirBits>(config, mode);
    let elf = build_elf64(&guest_words(config), &[], StrtabOrder::GnuLd);
    let Prepared {
        preprocessing,
        statement,
        witness,
    } = prepare_elf_padded_with_scheme::<WhirBits>(
        &elf,
        config,
        mode,
        &[],
        (),
        Some(12),
        &admission,
    );
    let plain = prove(
        &preprocessing,
        &statement,
        &witness,
        &BinaryJoltBackend::optimized(),
    )
    .unwrap();
    let verifier = preprocessing.verifier();
    let statement = &statement;
    verify(VerifyRequest::bytes(
        verifier,
        statement,
        &plain,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
    let bound = inspect(&plain, verifier, statement).unwrap().byte_bound();
    assert!(plain.len() as u64 + 16 <= bound);
    let extra = [plain.as_slice(), &[0; 16]].concat();
    let result = verify(VerifyRequest::bytes(
        verifier,
        statement,
        &extra,
        ByteAdmission::Execution,
        Single::default(),
    ));
    assert!(
        matches!(result, Err(BinaryJoltVerifierError::Wire { at, error: ProofDecodeError::TrailingBytes }) if at == plain.len()),
        "expected trailing bytes at {}, got {:?}",
        plain.len(),
        result.err()
    );
}

// keep: (e) the plan's e_P fixes a family's record coordinates, so MULMOD geometry with one coordinate under e_P = 3 rejects
#[test]
fn geometry_off_the_plan_record_exponent_rejects() {
    let key = Key::new(Configuration::RV64I, ProgramMode::Committed);
    let checked = key.checked();
    let exponents = (checked.log_T(), checked.log_K_ram());
    let [(id, calls)] = <[_; 1]>::try_from(calls(&[MULMOD])).unwrap();
    let checked = checked
        .with_port_plan(&port_code(&[MULMOD]), &[(id, 3)])
        .unwrap();
    // Rectangles sized for the plan's two record coordinates, so only the
    // record exponent disagrees.
    let rects = stacked(&family(&calls, 2, 1, exponents), 6);
    let family = family(&calls, 1, 1, exponents);
    let geometry = PortGeometry { id, family, rects };
    assert!(checked.with_port_families(vec![geometry], false).is_err());
}

/// Whether admission takes the family of bytecode `lowered`'s calls, after
/// `edit`, under the plan of bytecode `code` with `e_P = 2`.
fn admits(key: &Key, code: u32, lowered: u32, edit: fn(&mut PortGeometry)) -> bool {
    let checked = key.checked();
    let exponents = (checked.log_T(), checked.log_K_ram());
    let [(id, _)] = <[_; 1]>::try_from(calls(&[code])).unwrap();
    let [(_, calls)] = <[_; 1]>::try_from(calls(&[lowered])).unwrap();
    let checked = checked
        .with_port_plan(&port_code(&[code]), &[(id, 2)])
        .unwrap();
    let family = family(&calls, 1, 1, exponents);
    let rects = stacked(&family, 6);
    let mut geometry = PortGeometry { id, family, rects };
    edit(&mut geometry);
    checked.with_port_families(vec![geometry], false).is_ok()
}

// keep: (b) a 60-bit word segment, a pointer block past its indicators and a cycle rectangle whose u32 exponents wrap to its width reached endpoint allocation or tensor conversion; admission rejects each before verify_batch
#[test]
fn misfit_segments_never_reach_verify_batch() {
    let key = Key::new(Configuration::RV64I, ProgramMode::Committed);
    assert!(!admits(&key, MULMOD, MULMOD, |geometry| {
        geometry.family.segments.words[0].1.lane_bits = 60;
        geometry.rects = stacked(&geometry.family, 6);
    }));
    // The SHA3_256_64 writer must open all four increment lanes.
    assert!(!admits(&key, KECCAK[2], KECCAK[2], |geometry| {
        let increment = WordSource::Increment(2);
        let word =
            (geometry.family.segments.words.iter_mut()).find(|(source, _)| *source == increment);
        word.unwrap().1.lane_bits = 1;
        geometry.rects = stacked(&geometry.family, 6);
    }));
    assert!(!admits(&key, MULMOD, MULMOD, |geometry| {
        geometry.family.segments.cycle.blocks[0].columns.end = 1 << 40;
        geometry.rects = stacked(&geometry.family, 6);
    }));
    assert!(!admits(&key, MULMOD, MULMOD, |geometry| {
        let rect = &mut geometry.rects[geometry.family.segments.cycle.blocks[0].segment];
        let variables = rect.log_columns + rect.log_rows;
        (rect.log_columns, rect.log_rows) = (u32::MAX, variables + 1);
    }));
}

// keep: (b) a cycle chunk of its layout's width at an origin near usize::MAX, outside every block, overflowed the endpoint's column translation; admission rejects it
#[test]
fn a_chunk_origin_outside_its_blocks_rejects() {
    let key = Key::new(Configuration::RV64I, ProgramMode::Committed);
    assert!(!admits(&key, MULMOD, MULMOD, |geometry| {
        let chunk = &mut geometry.family.segments.cycle.chunks[0];
        *chunk = usize::MAX - chunk.len()..usize::MAX;
    }));
}

// keep: (b) a one-row cycle rectangle at the last u64 row overflowed the end row of reduce.cycles' aligned-subcube check; admission rejects it
#[test]
fn a_rectangle_at_the_last_row_rejects() {
    let key = Key::new(Configuration::RV64I, ProgramMode::Committed);
    assert!(!admits(&key, MULMOD, MULMOD, |geometry| {
        let rect = &mut geometry.rects[geometry.family.segments.cycle.blocks[0].segment];
        assert!(rect.log_columns + rect.log_rows <= 8);
        *rect = Rect {
            column: 0,
            row: u64::MAX,
            log_columns: rect.log_columns + rect.log_rows,
            log_rows: 0,
        };
    }));
}

// keep: (e) a family lowered for KECCAK256_64 under bytecode that calls only SHA3_256_64 opens flag 3 where the key selected flag 2; admission rejects it
#[test]
fn a_lowering_off_the_bytecode_flavour_rejects() {
    let key = Key::new(Configuration::RV64I, ProgramMode::Committed);
    assert!(!admits(&key, KECCAK[2], KECCAK[3], |_| {}));
}

/// Boundary values for the geometry edits below.
const EDGES: [u64; 12] = [
    0,
    1,
    2,
    3,
    5,
    8,
    32,
    256,
    1 << 40,
    1 << 63,
    u64::MAX - 1,
    u64::MAX,
];

/// One seeded edit of `families` to a boundary value: a field of a family,
/// segment, chunk, block or rectangle, or a dropped entry.
fn edit(families: &mut [PortGeometry], seed: &mut u64) {
    let [index, kind, pointer, pick, part] = std::array::from_fn(|_| {
        *seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (*seed ^ *seed >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ z >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ z >> 31) as usize
    });
    let edge = EDGES[pick % EDGES.len()];
    let value = if pick >> 32 & 1 == 0 {
        edge
    } else {
        edge.wrapping_neg()
    };
    let count = families.len();
    let other = families[(index + 1) % count].family.lowering.clone();
    let PortGeometry { id, family, rects } = &mut families[index % count];
    let segments = &mut family.segments;
    let pointer = match pointer % (segments.bases.len() + 1) {
        0 => &mut segments.cycle,
        base => &mut segments.bases[base - 1],
    };
    let slot = |len: usize| index % len.max(1);
    let chunk = slot(pointer.chunks.len());
    let block = slot(pointer.blocks.len());
    let (word, rect) = (slot(segments.words.len()), slot(rects.len()));
    match kind % 14 {
        0 => *id = value as usize,
        1 => family.records = value as usize,
        2 => {
            let live = u32::try_from(value).unwrap_or(u32::MAX);
            family.selector =
                Selector::Tiles(TileTable::one_class(0, live, family.records).unwrap());
        }
        3 => family.lowering = other,
        4 => segments.flags = Some(value as usize),
        5 => drop(segments.words.pop()),
        6 => {
            if let Some((_, word)) = segments.words.get_mut(word) {
                word.lane_bits = value as usize;
            }
        }
        7 => {
            if let Some(chunk) = pointer.chunks.get_mut(chunk) {
                *chunk = value as usize..(value as usize).wrapping_add(chunk.len());
            }
        }
        8 => {
            if let Some(block) = pointer.blocks.get_mut(block) {
                block.columns.end = value as usize;
            }
        }
        9 => {
            if let Some(block) = pointer.blocks.get_mut(block) {
                block.segment = value as usize;
            }
        }
        10 => drop(pointer.chunks.pop()),
        11 => drop(rects.pop()),
        _ => {
            let Some(rect) = rects.get_mut(rect) else {
                return;
            };
            let size = rect.log_columns.wrapping_add(rect.log_rows);
            match part % 4 {
                0 => rect.column = value as usize,
                1 => rect.row = value,
                // The last aligned row of the rectangle's height.
                2 => rect.row = 0_u64.wrapping_sub(1_u64.checked_shl(rect.log_rows).unwrap_or(0)),
                _ => {
                    rect.log_columns = value as u32;
                    rect.log_rows = size.wrapping_sub(value as u32);
                }
            }
        }
    }
}

// keep: (e) seeded boundary edits of admitted port geometry either fail admission with a typed error or verify the batch and check its tensor claims to a typed result; nothing panics
#[test]
fn edited_port_geometry_never_panics() {
    let key = Key::new(Configuration::RV64I, ProgramMode::Committed);
    let mut ported = ports(&key);
    let (batch, _) = ported.prove(&mut recorded_fixture(b"rf-ports")).unwrap();
    let honest = ported.checked.port_families().families().to_vec();
    let words = [KECCAK.as_slice(), &[MULMOD]].concat();
    let plan: Vec<_> = (honest.iter())
        .map(|geometry| (geometry.id, geometry.family.records as u8 + 1))
        .collect();
    let log_rows = ported.checked.log_T() + ported.checked.layout().log_sheets();
    let mut seed = 0x243f_6a88_85a3_08d3;
    for trial in 0..2000 {
        let mut families = honest.clone();
        for _ in 0..=trial % 2 {
            edit(&mut families, &mut seed);
        }
        let checked = key
            .checked()
            .with_port_plan(&port_code(&words), &plan)
            .unwrap();
        let Ok(checked) = checked.with_port_families(families, true) else {
            continue;
        };
        ported.checked = checked;
        if let Ok(claims) = ported.verify(&batch, &mut recorded_fixture(b"rf-ports")) {
            for claim in claims.keccak.iter().chain(&claims.bigint) {
                let _ = claim.check(log_rows);
            }
        }
    }
}

/// A whole proof of `key`, proved and verified over recorded transcripts that
/// must agree. Returns the static column draws before and after cycle reduction
/// and the SHA-256 of the wire and transcript events.
fn whole_proof(key: &Key, binary: bool, ports: bool) -> ((usize, usize), String) {
    let Prepared {
        preprocessing,
        statement,
        witness,
    } = &key.prepared;
    let backend = BinaryJoltBackend::optimized();
    let ((proof, prover), logs) = wire_log::capture(|| {
        prove_with_transcript::<TransparentBits, RecordedTranscript>(
            preprocessing,
            statement,
            witness,
            &backend,
        )
        .unwrap()
    });
    let verifier = replay_bytes::<RecordedTranscript, _>(VerifyRequest::bytes(
        preprocessing.verifier(),
        statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
    assert_eq!(prover.events(), verifier.events());
    let checked = inspect_checked(&proof, preprocessing.verifier(), statement).unwrap();
    assert_eq!(!checked.families().binary().is_empty(), binary);
    assert_eq!(checked.ports_present(), ports);
    let events = verifier.events();
    if !ports {
        // Between the commitment and the transparent opening, only fresh wire
        // messages enter the transcript, in order, including grinding nonces.
        let range = |label| {
            logs[0]
                .iter()
                .find(|item| item.label == label)
                .unwrap()
                .range
                .clone()
        };
        let body = &proof[range("trace.commitment").end..range("trace.rows").start];
        let start = verifier.grinds().first().unwrap().event;
        let absorbed = events[start..]
            .iter()
            .filter_map(|event| match event {
                TranscriptEvent::Absorb(bytes) => Some(bytes),
                _ => None,
            })
            .flatten();
        assert!(
            absorbed.eq(body),
            "unexpected transcript absorb, binary={binary}"
        );
    }
    let draws = verifier.draws();
    let first_round = logs[0]
        .iter()
        .find(|item| item.label == "reduce.cycles" && item.kind == "fields")
        .unwrap();
    let reduce = events.iter().position(|event|
        matches!(event, TranscriptEvent::Absorb(body) if *body == proof[first_round.range.clone()])
    ).unwrap();
    let parameters = draws
        .iter()
        .filter(|draw| draw.caller.file().ends_with("reduce/ports/batch/draws.rs"))
        .map(|draw| draw.event)
        .collect::<Vec<_>>();
    assert_eq!(!parameters.is_empty(), ports);
    assert!(parameters.iter().all(|&at| at < reduce));
    assert!(parameters.windows(2).all(|pair| pair[1] == pair[0] + 1));
    let columns = draws
        .iter()
        .filter(|draw| draw.caller.file().ends_with("/src/transcript.rs") && draw.fields == 8)
        .map(|draw| draw.event)
        .collect::<Vec<_>>();
    let before = columns.partition_point(|&at| at < reduce);
    let image = usize::from(checked.static_geometry().is_some());
    let sites = (before - image, columns.len() - before);
    assert_ne!(proof.len(), 0);
    (sites, digest(&proof, events))
}

/// The SHA-256 of `bytes` and `events`, each item length-prefixed.
fn digest(bytes: &[u8], events: &[TranscriptEvent<F128>]) -> String {
    let mut hash = Sha256::new();
    let mut item = |kind: u8, len: usize, data: &[u8]| {
        hash.update([kind]);
        hash.update((len as u64).to_le_bytes());
        hash.update(data);
    };
    item(0, bytes.len(), bytes);
    for event in events {
        match event {
            TranscriptEvent::Absorb(bytes) => item(1, bytes.len(), bytes),
            TranscriptEvent::Squeeze(count) => item(2, *count, &[]),
            TranscriptEvent::Challenges(values) => {
                let raw: Vec<u8> = (values.iter())
                    .flat_map(|value| value.to_raw().to_le_bytes())
                    .collect();
                item(3, values.len(), &raw);
            }
        }
    }
    hex::encode(hash.finalize())
}

/// Epoch 1 SHA-256 digests of the transparent wire and recorded verifier events.
const EPOCH_1_DIGESTS: [(ProgramMode, bool, &str); 4] = [
    (
        ProgramMode::Public,
        false,
        "e7e53f01810d6c063abdcb2868fba570c0f3593f0d5d7388517fc0d077b64cb8",
    ),
    (
        ProgramMode::Public,
        true,
        "cf78449f8527a0bef5de325ac17b65de433e819a74eca3425e18c156fa0d6881",
    ),
    (
        ProgramMode::Committed,
        false,
        "6e9d4766e6af672be7c53919f98dffe886f10a537df42b0271121b9762c72fce",
    ),
    (
        ProgramMode::Committed,
        true,
        "9b4e3a4089f02cf73631b07cbeab3a5b205d15d7d1d6446958ac6990e16028e2",
    ),
];

// keep: (d) empty port families add no batch or draws to the Epoch 1 transcript
#[test]
fn empty_port_families_omit_the_tag_parameters_and_batch() {
    let key = Key::new(Configuration::RV64I, ProgramMode::Committed);
    let checked = key.checked();
    assert!(!checked.ports_present());
    let fields = checked.port_plan().fields(true);
    let points = PortPoints {
        straddle: None,
        a_ram: vec![F128::one(); checked.log_K_ram()],
        r_bit: vec![F128::one(); 6],
        r_4: vec![F128::one(); checked.log_T()],
        r_5: vec![F128::one(); checked.log_T()],
        r_3: None,
    };
    let mut prover = recorded_fixture(b"rf-ports");
    let mut vectors = VectorProver::default();
    let proved = prove_reduce_ports(
        checked.port_families(),
        &[],
        &points,
        fields,
        &mut prover,
        &mut vectors,
    );
    assert!(proved.unwrap().is_none());
    assert_eq!(prover.events(), []);
    let mut verifier = recorded_fixture(b"rf-ports");
    let mut vectors = VectorVerifier::planned(PhaseNonces::default(), Vec::new());
    let draws = draw_parameters(std::iter::empty(), fields, &mut verifier, &mut vectors).unwrap();
    assert_eq!(draws, []);
    assert_eq!(verifier.events(), []);

    let actual = EPOCH_1_DIGESTS.map(|(mode, binary, _)| {
        let key = if binary {
            Key::binary(mode)
        } else {
            Key::new(Configuration::RV64I, mode)
        };
        let (sites, digest) = whole_proof(&key, binary, false);
        let expected = match mode {
            ProgramMode::Public => (0, 0),
            ProgramMode::Committed => (1, 0),
        };
        assert_eq!(sites, expected, "{mode:?} binary {binary}");
        digest
    });
    assert_eq!(actual, EPOCH_1_DIGESTS.map(|(_, _, digest)| digest));
}

// keep: (c) with occupied ports, the committed proof draws columns after the hosted port check
#[test]
fn committed_static_point_precedes_reduction_with_occupied_ports() {
    for mode in MODES {
        for binary in [false, true] {
            let mut configuration = Configuration::RV64I.with(Addon::Zicclsm);
            if binary {
                configuration = configuration.with(Addon::Zbc);
            }
            let key = Key::new(configuration, mode);
            let expected = match mode {
                ProgramMode::Public => (0, 0),
                ProgramMode::Committed => (1, 0),
            };
            assert_eq!(
                whole_proof(&key, binary, true).0,
                expected,
                "{mode:?} binary {binary}"
            );
        }
    }
}
