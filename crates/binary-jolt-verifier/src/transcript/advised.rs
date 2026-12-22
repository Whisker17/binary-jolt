use super::*;
use crate::{
    admission::descriptor::{catalogue_preprocessing, listed_domains},
    advice::{AdviceIdentity, CheckedAdvisedExecution},
    bitz::{
        bigint::BigintHeader,
        placement::commit_preamble,
        plan::{PrimeSource, Schedule as BitzSchedule},
        prime::{self, PrimeError},
    },
    commitment::BitsGeometry,
    statement::Statement,
    whir::{params::TraceContext, wire::WhirCommitment, WhirBits},
};
use binary_jolt_arith::{integer::MOpcode, TraceExponent};
use binary_jolt_integer::MAX_SAMPLE_ATTEMPTS;
use common::jolt_device::JoltDevice;
use jolt_transcript::{Script, ScriptedTranscript, TranscriptEvent};
use std::{collections::VecDeque, error::Error};

fn advice(region: AdviceRegion) -> AdviceIdentity {
    let samples = region.schedule().unwrap().commit_samples();
    AdviceIdentity::new(
        region,
        WhirCommitment {
            parameters: region.parameters().unwrap(),
            root: [0x24; 32],
            samples: vec![F128::from_raw(91); samples],
        },
    )
    .unwrap()
}

// keep: (d) The independently replayed advice sample starts after the complete metadata and root.
#[test]
fn canonical_advice_points_are_bound_before_sample_answers() {
    let cap = listed_domains()
        .map(|(_, row)| row.fields().statement_caps.advice_bytes_max)
        .max()
        .unwrap();
    for region in AdviceRegion::opening_domain().take_while(|r| r.byte_length() <= cap) {
        let identity = advice(region);
        let mut wire = Vec::new();
        identity.write(&mut wire);
        let mut reference = StockKeccakInspection::new(
            &Identity::new(Configuration::RV64I, ProgramMode::Committed, 3)
                .advice_commit_session_id(),
        );
        reference.absorb(PaddedBytes::new(&wire[..29], 29).unwrap().encode().as_ref());
        reference.absorb(&identity.commitment().root);
        let points = identity
            .verifier_state::<RecordedTranscript>()
            .unwrap()
            .sample_point();
        assert_eq!(points.len(), identity.commitment().samples.len());
        for point in points {
            let mut raw = [0; 16];
            reference.squeeze(&mut raw);
            assert_eq!(point.to_raw().to_le_bytes(), raw);
        }
    }
}

// keep: (e) Competing snapshot widths must disagree before the first challenge, even with arbitrary digests.
#[test]
#[expect(clippy::panic_in_result_fn, reason = "asserts every preamble boundary")]
fn advised_phase_boundaries() -> Result<(), Box<dyn Error>> {
    let mut samplers = Vec::new();
    for (profile, row) in listed_domains() {
        let configuration = row.fields().configuration;
        let suite = row.hash_suite();
        let ram = *profile.ram_range.end();
        let cap = row.fields().statement_caps.advice_bytes_max;
        let log_T = TraceExponent::try_from(u64::from(profile.log_T))?;
        let genesis = Statement {
            device: JoltDevice::new(&MemoryConfig {
                max_input_size: 0,
                max_trusted_advice_size: 0,
                max_untrusted_advice_size: cap,
                max_output_size: 8,
                stack_size: 8,
                heap_size: 4 << ram,
                program_size: Some(32),
            }),
            continuation: None,
        };
        let view = catalogue_preprocessing(&row, Some(&genesis.device.memory_layout))
            .with_descriptor(row.digest())?;
        assert_eq!(view.program().mode(), profile.mode);
        let exact = SnapshotIdentity::new(13, [0; 32], None)?;
        let johnson = SnapshotIdentity::new(14, [0; 32], Some([F128::from_raw(5); 2]))?;
        let registers = vec![0; configuration.register_count()];
        let pc_out = view.program().metadata().entry_pc;
        let t_c = 1 << log_T.get();
        let middle = |snapshot_in, snapshot_out| Continuation::Middle {
            pc_in: pc_out,
            c: 1,
            t_c,
            pc_out,
            r_in: registers.clone(),
            r_out: registers.clone(),
            snapshot_in,
            snapshot_out,
        };
        let cases = [
            None,
            Some(Continuation::First {
                pc_in: pc_out,
                t_c,
                pc_out,
                r_out: registers.clone(),
                snapshot_out: johnson,
            }),
            Some(middle(exact, johnson)),
            Some(middle(johnson, exact)),
            Some(Continuation::Last {
                pc_in: pc_out,
                c: 2,
                r_in: registers,
                snapshot_in: exact,
            }),
        ];
        let parameter = u8::try_from(profile.parameter_set)?;
        let id = Identity::from_preprocessing(&view, parameter);
        let initial = CheckedInputs::of_advised_genesis(&view, &genesis, log_T, ram)?;
        let exponents = initial.families().exponents();
        let mut single = Vec::new();
        for (case, continuation) in cases.iter().enumerate() {
            let mut statement = genesis.clone();
            statement.continuation.clone_from(continuation);
            let live = configuration.m() && case.is_multiple_of(2);
            let header = BigintHeader {
                counts: Default::default(),
                integer_counts: MOpcode::ALL.map(|op| u64::from(live && op == MOpcode::MUL)),
            };
            let checked = if configuration.m() && !configuration.xbigint() {
                CheckedInputs::of_integer_header(
                    &view,
                    &statement,
                    log_T,
                    ram,
                    &exponents,
                    pc_out,
                    &header.integer_counts,
                )?
            } else {
                let native = CheckedInputs::of_untrusted_advice_header(
                    &view, &statement, log_T, ram, &exponents, pc_out,
                )?;
                if configuration.xbigint() {
                    native.with_key_bigint_counts(header)?
                } else {
                    native
                }
            };
            let length = if case.is_multiple_of(2) { 8 } else { cap };
            let identity = advice(AdviceRegion::new(&genesis.device.memory_layout, length)?);
            let common = if continuation.is_some() {
                CheckedAdvisedExecution::continuation(&initial, &row, 3, parameter, identity)
            } else {
                CheckedAdvisedExecution::single(&checked, 1, parameter, identity)
            }?;
            let mut tape: RecordedTranscript = commit_preamble(&checked, parameter)?;
            common.bind_chunk(&checked, parameter, common.binding(), &mut tape)?;
            assert_eq!(tape.script().session_id, id.session_id(false));
            let bytes = &tape.script().instance;
            let statement_end = bytes.len() - 8 * checked.records()?.statement_words().count();
            let words: &[u64] = if live { &[1, 0x106, 1] } else { &[0] };
            assert!(bytes[statement_end..]
                .iter()
                .copied()
                .eq(words.iter().flat_map(|word| word.to_le_bytes())));
            let bitz = configuration.m() || configuration.xbigint();
            let statement_end = if bitz {
                statement_end
            } else {
                let end = statement_end - 32;
                assert_eq!(bytes[end..statement_end], row.digest().0);
                end
            };
            if let Some(chunk) = continuation {
                let prefix = bytes.strip_prefix(single.as_slice()).unwrap();
                assert_eq!(&prefix[..32], &ProtocolTag::Continuation.bytes());
                assert_eq!(
                    &prefix[32..40],
                    &u64::from(chunk.role().wire_code()).to_le_bytes()
                );
                let snapshots = chunk.snapshot_in().into_iter().chain(chunk.snapshot_out());
                let mut tail = bytes[..statement_end].rchunks_exact(8);
                for snapshot in snapshots.rev() {
                    assert_eq!(tail.next().unwrap(), u64::from(snapshot.n()).to_le_bytes());
                }
            } else {
                assert_ne!(exponents, [] as [u8; 0]);
                single = bytes[..statement_end].to_vec();
                let tag = &ProtocolTag::Continuation.bytes()[..8];
                assert!(u64::from_le_bytes(tag.try_into()?) > u64::from(u8::MAX));
            }
            let mut messages = tape.events().iter().map(|event| match event {
                TranscriptEvent::Absorb(bytes) => bytes.as_slice(),
                TranscriptEvent::Challenges(_) | TranscriptEvent::Squeeze(_) => unreachable!(),
            });
            if bitz {
                let [registration, domain, placement, protocol] =
                    std::array::from_fn(|_| messages.next().unwrap());
                assert_eq!(registration, row.digest().0);
                assert_eq!(placement, checked.families().digest(suite));
                // A 32-byte shift overlaps the P7 domain with itself. At 64 bytes
                // its first data word overlaps the earlier BitZ label's length.
                assert_eq!(domain.len(), 40);
                assert_eq!(placement.len(), 32);
                assert_ne!(&domain[32..], &domain[..8]);
                assert_ne!(&domain[8..16], &protocol[..8]);
            }
            let [digest, body] = std::array::from_fn(|_| messages.next().unwrap());
            assert!(messages.next().is_none());
            assert_eq!(digest, common.digest());
            let mut wire = Vec::new();
            common.identity().write(&mut wire);
            assert_eq!(
                body,
                PaddedBytes::new(&wire, wire.len() as u64)?
                    .encode()
                    .as_ref()
            );
            let geometry = BitsGeometry {
                log_rows: checked.log_T() + checked.families().placement().log_committed_sheets(),
            };
            let parameters = ParameterSet::trace(parameter)?;
            let opening = checked.trace_opening();
            let schedule = TraceContext::for_opening(geometry, parameters, opening)?;
            let trace = WhirCommitment {
                parameters,
                root: [0x53; 32],
                samples: vec![F128::from_raw(7); schedule.into_schedule().commit_samples()],
            };
            let state = WhirBits::verify_commit(&(), suite, geometry, opening, &trace, &mut tape)?;
            assert_eq!(tape.draws().len(), state.sample_point().len());
            if live {
                let schedule = &checked
                    .families()
                    .record_arithmetic(checked.prepared_integer().ok())
                    .unwrap()
                    .plan
                    .schedule;
                // Replay retries once per registration, role and sampler boundary.
                let key = (row.digest(), case, tape.draws().len(), schedule.prime);
                if !samplers.contains(&key) {
                    check_sampler(&checked, &tape, schedule);
                    samplers.push(key);
                }
            }
        }
    }
    Ok(())
}

struct Slot(VecDeque<F128>);
impl Script<F128> for Slot {
    const UNPRICED: bool = false;
    fn draw(&mut self, values: &mut [F128]) {
        self.0.draw(values);
    }
    fn check_bytes(&mut self, bytes: &mut [u8]) {
        bytes.fill(0);
    }
}

fn check_sampler(
    checked: &CheckedInputs<'_, WhirBits>,
    tape: &RecordedTranscript,
    schedule: &BitzSchedule,
) {
    let version = checked.families().bitz_version();
    let PrimeSource::Sampled {
        low,
        projection_grind,
        ..
    } = schedule.prime
    else {
        unreachable!()
    };
    let nonce = (projection_grind != 0).then_some(0);
    let replay = |slot| {
        let mut trial =
            ScriptedTranscript::scripted_by(tape.inner_at(tape.events().len()), Slot(slot));
        let result = prime::verify_planned(&mut trial, schedule, &version, nonce);
        (trial, result)
    };
    let q = replay(VecDeque::new()).1.unwrap().value();
    // Keep the unused suffix hidden. The first disallowed retry must
    // terminate without absorbing a modulus.
    let attempts = MAX_SAMPLE_ATTEMPTS as usize;
    let bases = version.sampler.mr_bases as usize;
    for rejects in [0, 1, 7, 8, attempts - 1, attempts] {
        let draws = 1 + rejects + bases;
        let slot = std::iter::once((q - low - 1) / 2)
            .chain(std::iter::repeat_n(q - 3, rejects))
            .chain(std::iter::repeat_n(0, bases + 1))
            .map(F128::from_raw)
            .collect();
        let (trial, result) = replay(slot);
        if rejects == attempts {
            assert!(matches!(result, Err(PrimeError::Draw(_))));
            assert!(!trial
                .events()
                .iter()
                .any(|event| matches!(event, TranscriptEvent::Absorb(bytes) if bytes.len() == 16)));
        } else {
            assert_eq!(result.unwrap().value(), q);
            assert_eq!(trial.script().0.len(), 1);
            assert!(!trial
                .events()
                .iter()
                .any(|event| matches!(event, TranscriptEvent::Absorb(bytes) if bytes.len() == 16)));
            assert_eq!(
                trial.events().len(),
                draws + 2 * usize::from(nonce.is_some())
            );
        }
    }
}
