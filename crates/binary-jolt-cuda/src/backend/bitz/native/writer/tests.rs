use super::*;

use crate::bitz::compact::folded::tests::SOURCE;
#[cfg(feature = "cuda")]
use crate::{
    backend::CudaAuxiliaryCommitted,
    device::{telemetry::DeviceTelemetry, Device},
};
#[cfg(feature = "cuda")]
use std::time::Duration;

// keep: (d) Replay resident writes for M, X, mixed, retry and a single level, including arena reuse.
#[test]
#[cfg_attr(
    feature = "cuda",
    ignore = "device suite: resident arithmetic requires sm_120"
)]
fn borrowed_proof_parity() -> Result<(), Box<dyn Error>> {
    for case in oracle::fixtures()? {
        let source = CompactSource {
            trace_rows: 1 << case.log_t,
            ..SOURCE
        };
        let mut shape = Shape::new(case.log_t.into(), 1, Vec::new());
        let layouts = BitzLayouts::arithmetic(
            &mut shape,
            &case.layout,
            &case.plan,
            case.source.as_ref(),
            Vec::new(),
            true,
        )?;
        let extra = shape.table(16, BITZ_FRONT..=BITZ_FRONT)?;
        let flag = shape.table(1, BITZ_FRONT..=BITZ_FRONT)?;
        #[cfg(not(feature = "cuda"))]
        let ctx = ProofContext::backed(&shape)?;
        #[cfg(feature = "cuda")]
        let ctx = Device::new(0, &shape)?.begin()?;
        let n = case.native.len();
        let (layout, rows) = case.sheet()?;
        let [low, high] = layout.pos_ra();
        let columns = [
            u64::from(low.start()),
            u64::from(high.start()),
            layout.should_branch() as u64,
            layout.jalr_low_bit() as u64,
            layout.keys_differ() as u64,
        ];
        let mut words = [0; 32];
        words[..rows.len() * 4].copy_from_slice(rows.as_flattened());
        for (i, r) in case.native.iter().enumerate() {
            for (j, v) in [r.rs1, r.rs2, 0, r.rd].into_iter().enumerate() {
                words[8 + j * n + i] = v;
            }
        }
        let trace = Table::from_host(&ctx, extra, &oracle::packed(&words, 16))?;
        let fault = ctx.reserve(flag, 1)?;
        let (advice, mut scatter) = case.scatter(&layouts, &ctx, source)?;
        assert_eq!(case.metadata.layout(), &case.layout);
        let mut expected = Some(case.run);
        if case.retry {
            assert!(expected
                .as_ref()
                .ok_or(BitzError::Shape)?
                .fixture_arithmetic()?
                .prime_nonce
                .is_some());
        }
        for pass in 0..=2 {
            let refuse = pass == 0;
            if refuse && n == 0 {
                continue;
            }
            if let Some(aux) = &layouts.auxiliary {
                let rows = aux.whir.reserve(&ctx)?;
                ctx.write_host(rows.table(), &vec![[u64::MAX; 4]; rows.table().len()])?;
            }
            #[cfg(feature = "cuda")]
            let before = DeviceTelemetry::local();
            let mut transcript = replay_verifier(&case.seed);
            let mut wire = Output::default();
            let run = if n == 0 {
                #[cfg(feature = "cuda")]
                {
                    use super::submit::Input;
                    layouts.submit_placed(
                        &ctx,
                        Some(Input {
                            source,
                            native: None,
                            transcript: &mut transcript,
                            wire: &mut wire,
                            scatter: scatter.as_mut(),
                            keccak: None,
                            vectors: None,
                        }),
                    )?
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let mut writer = ArithmeticWriter {
                        ctx: &ctx,
                        layouts: &layouts,
                        source,
                        transcript: &mut transcript,
                        wire: &mut wire,
                        scatter: scatter.as_mut(),
                        keccak: None,
                        vectors: None,
                    };
                    layouts.produce(
                        &ctx,
                        BorrowedArithmetic {
                            source,
                            native: None,
                            writer: &mut writer,
                        },
                    )?
                }
            } else {
                let mut writer = ArithmeticWriter {
                    ctx: &ctx,
                    layouts: &layouts,
                    source,
                    transcript: &mut transcript,
                    wire: &mut wire,
                    scatter: scatter.as_mut(),
                    keccak: None,
                    vectors: None,
                };
                ctx.write_host(&fault, &[F128::from_raw(u128::from(refuse))])?;
                let result = layouts.staged(
                    &ctx,
                    source,
                    &mut writer,
                    |writer, records, banks, workspace| {
                        let slab = records.primary()[0];
                        let (view, _) =
                            folded_view(records, Some(slab), true, case.layout.rectangles().len())
                                .map_err(device_error)?;
                        let placed = PlacedM::new(
                            address(slab),
                            advice,
                            address(&trace),
                            std::array::from_fn(|i| address(&trace) + 64 + (i * n * 8) as u64),
                            columns,
                            n,
                            address(&fault),
                        )
                        .map_err(device_error)?;
                        writer.run(
                            (records, view),
                            Some((placed, &fault)),
                            banks,
                            workspace,
                            vec![&trace],
                        )
                    },
                );
                if refuse {
                    use crate::backend::bitz::ResidentFault;
                    assert!(matches!(
                        result,
                        Err(BitzError::Resident(ResidentFault::InvalidCycle))
                    ));
                    assert_eq!(checkpoint(&transcript)?, checkpoint(&case.seed)?);
                    continue;
                }
                result?
            };
            #[cfg(feature = "cuda")]
            if case.source.is_none() {
                let levels = &case.plan.schedule.levels;
                let batch = Batch::new(levels);
                let rounds = batch
                    .layers()
                    .map(|layer| round_groups(batch, layer.parent_vars()).count())
                    .sum::<usize>();
                // Front runs in one fused FFI launch after forest init and front setup,
                // plus five forest tail/head calls and the round groups.
                assert_eq!(
                    DeviceTelemetry::local().since(before).launches,
                    (3 + 5 + rounds) as u64
                );
            }
            let cpu = expected
                .as_ref()
                .ok_or(BitzError::Shape)?
                .fixture_arithmetic()?;
            let actual = run.fixture_arithmetic()?;
            assert_eq!(actual.piop.to_bytes()?, cpu.piop.to_bytes()?);
            assert_eq!(actual, cpu, "pass {pass}");
            assert_eq!(checkpoint(&transcript)?, checkpoint(&case.final_state)?);
            // keep: (b) A new epoch cannot reuse a successful X scatter by skipping the write.
            if pass == 1 && n == 0 {
                use crate::bitz::compact::CompactError;
                drop(run);
                let source = CompactSource {
                    epoch: source.epoch + 1,
                    ..source
                };
                let mut writer = ArithmeticWriter {
                    ctx: &ctx,
                    layouts: &layouts,
                    source,
                    transcript: &mut transcript,
                    wire: &mut wire,
                    scatter: &mut |_, _| Ok(()),
                    keccak: None,
                    vectors: None,
                };
                assert!(matches!(
                    layouts.produce(&ctx, BorrowedArithmetic { source, native: None, writer: &mut writer }),
                    Err(BitzError::Device(e)) if matches!(e.downcast_ref::<RecordError>(),
                        Some(RecordError::Compact(CompactError::Identity)))
                ));
                assert_eq!(checkpoint(&transcript)?, checkpoint(&case.final_state)?);
            } else if pass == 2 && case.source.is_some() {
                let mut cpu = replay_verifier(&case.final_state);
                opening(
                    expected.take().ok_or(BitzError::Shape)?,
                    run,
                    &mut cpu,
                    &mut transcript,
                )?;
            }
        }
    }
    Ok(())
}

fn opening(
    reference: IntegerRun,
    run: IntegerRun,
    cpu: &mut BinaryJoltTranscript,
    resident: &mut BinaryJoltTranscript,
) -> Result<(), Box<dyn Error>> {
    use binary_jolt_arith::LOG_SHEET_COLUMNS;
    use binary_jolt_prover::bitz::auxiliary::AuxProverCommitted;
    use binary_jolt_prover::{bitz::auxiliary, stages::hosted::prove_standalone};
    use binary_jolt_verifier::stages::{
        hosted::HostSchedule, reduce::cycles::columns::ColumnsClaim,
    };
    let reference = reference.fixture_auxiliary(cpu)?;
    let actual = run.fixture_auxiliary(resident)?;
    assert_eq!(reference.commitment, actual.commitment);
    let committed = reference
        .state
        .downcast::<AuxProverCommitted>()
        .map_err(|_| BitzError::Shape)?;
    let (left, right) = (reference.member, actual.member);
    assert_eq!(checkpoint(cpu)?, checkpoint(resident)?);
    let schedule = HostSchedule::standalone(&[left.degrees()])?;
    let (a, mut first) = prove_standalone(vec![left], schedule.into_schedule(), cpu)?;
    let schedule = HostSchedule::standalone(&[right.degrees()])?;
    let (b, mut second) = prove_standalone(vec![right], schedule.into_schedule(), resident)?;
    assert_eq!(a.proof, b.proof);
    let a = first.pop().ok_or(BitzError::Shape)?;
    let b = second.pop().ok_or(BitzError::Shape)?;
    assert_eq!(a.point, b.point);
    assert_eq!(a.output_claims, b.output_claims);
    assert_eq!(checkpoint(cpu)?, checkpoint(resident)?);
    let (column, row) = a.point.split_at(LOG_SHEET_COLUMNS);
    let claim = ColumnsClaim::new(
        column.to_vec(),
        row.to_vec(),
        a.output_claims.try_into().map_err(|_| BitzError::Shape)?,
    );
    let expected = auxiliary::open(committed.into_pending(claim.clone()), cpu)?;
    #[cfg(feature = "cuda")]
    let bytes = {
        let state = actual
            .state
            .downcast::<CudaAuxiliaryCommitted>()
            .map_err(|_| BitzError::Shape)?;
        auxiliary::open_with(resident, |t| state.oracle.open(&claim.opening(), t))?
    };
    #[cfg(not(feature = "cuda"))]
    let bytes = {
        let state = actual
            .state
            .downcast::<AuxProverCommitted>()
            .map_err(|_| BitzError::Shape)?;
        auxiliary::open(state.into_pending(claim), resident)?
    };
    assert_eq!(expected, bytes);
    assert_eq!(checkpoint(cpu)?, checkpoint(resident)?);
    Ok(())
}

// keep: (b) A clear latch with a rejected setup or stale packet must return the fault and drain on a multi-block grid.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
#[expect(
    unsafe_code,
    reason = "exercise the cooperative front launchers directly on a device stream"
)]
fn coop_front_fault_drains_without_stranding() -> Result<(), Box<dyn Error>> {
    use super::submit::{binary_jolt_bitz_front_packet, binary_jolt_bitz_front_setup, Op};
    use crate::backend::bitz::{resident_fault, ResidentFault};

    // SAFETY: both queries return static byte sizes without touching memory.
    let (front_bytes, node_bytes) = unsafe {
        (
            binary_jolt_bitz_front_size(),
            binary_jolt_bitz_forest_size(0),
        )
    };
    let front_fields = front_bytes.div_ceil(16) as usize;
    let node_fields = node_bytes.div_ceil(16) as usize;
    let mut shape = Shape::new(8, 1, Vec::new());
    let front_id = shape.table(front_fields, BITZ_FRONT..=BITZ_FRONT)?;
    let node_id = shape.table(node_fields, BITZ_FRONT..=BITZ_FRONT)?;
    let tape_id = shape.table(TAPE, BITZ_FRONT..=BITZ_FRONT)?;
    let fault_id = shape.table(1, BITZ_FRONT..=BITZ_FRONT)?;
    let ctx = Device::new(0, &shape)?.begin()?;
    let front = ctx.reserve(front_id, front_fields)?;
    let node = ctx.reserve(node_id, node_fields)?;
    let tape = ctx.reserve(tape_id, TAPE)?;
    let fault = ctx.reserve(fault_id, 1)?;
    let case = oracle::case(1, false, false, 1)?;
    let prime = PrimeParameters::new(&case.plan)?;
    let bad_plan = FrontPlan {
        tape: address(&tape),
        ..FrontPlan::default()
    };
    let zero_node = vec![F128::default(); node.len()];
    let zero_front = vec![F128::default(); front.len()];
    ctx.write_host(&tape, &[F128::default(); TAPE])?;

    for _ in 0..8 {
        ctx.write_host(&node, &zero_node)?;
        ctx.write_host(&fault, &[F128::default()])?;
        ctx.launch(
            "binary_jolt_bitz_front_setup_rejected",
            [&node, &front, &tape, &fault].into_iter(),
            |stream| {
                // SAFETY: all four tables stay leased until readback; `prime` and `bad_plan` are copied at launch.
                unsafe {
                    binary_jolt_bitz_front_setup(
                        stream,
                        node.device_mut(),
                        front.device_mut(),
                        len(&front) * 16,
                        fault.device_mut().cast(),
                        &prime,
                        &bad_plan,
                    )
                }
            },
        )?;
        let code = fault.read_prefix(1)?[0].to_raw() as u32;
        assert!(matches!(
            resident_fault(code),
            BitzError::Resident(ResidentFault::BadPlan)
        ));

        for (clear_front, op, index) in [
            (false, Op::PrepareStatistics, 1),
            (false, Op::QueryColumns, 0),
            (true, Op::Columns, 0),
        ] {
            if clear_front {
                ctx.write_host(&front, &zero_front)?;
            }
            ctx.write_host(&fault, &[F128::default()])?;
            ctx.launch(
                "binary_jolt_bitz_front_packet_stale",
                [&node, &front, &fault].into_iter(),
                |stream| {
                    // SAFETY: `node`, `front`, and `fault` stay leased until readback.
                    unsafe {
                        binary_jolt_bitz_front_packet(
                            stream,
                            node.device_mut(),
                            front.device_mut(),
                            fault.device_mut().cast(),
                            op as u32,
                            index,
                        )
                    }
                },
            )?;
            let code = fault.read_prefix(1)?[0].to_raw() as u32;
            assert!(matches!(
                resident_fault(code),
                BitzError::Resident(ResidentFault::Stale)
            ));
        }
    }

    ctx.write_host(&fault, &[F128::from_raw(1)])?;
    ctx.launch(
        "binary_jolt_bitz_front_setup_preset_fault",
        [&node, &front, &tape, &fault].into_iter(),
        |stream| {
            // SAFETY: all four tables stay leased until readback.
            unsafe {
                binary_jolt_bitz_front_setup(
                    stream,
                    node.device_mut(),
                    front.device_mut(),
                    len(&front) * 16,
                    fault.device_mut().cast(),
                    &prime,
                    &bad_plan,
                )
            }
        },
    )?;
    let code = fault.read_prefix(1)?[0].to_raw() as u32;
    assert!(matches!(
        resident_fault(code),
        BitzError::Resident(ResidentFault::InvalidCycle)
    ));
    ctx.launch(
        "binary_jolt_bitz_front_packet_preset_fault",
        [&node, &front, &fault].into_iter(),
        |stream| {
            // SAFETY: `node`, `front`, and `fault` stay leased until readback.
            unsafe {
                binary_jolt_bitz_front_packet(
                    stream,
                    node.device_mut(),
                    front.device_mut(),
                    fault.device_mut().cast(),
                    Op::QueryColumns as u32,
                    0,
                )
            }
        },
    )?;
    let code = fault.read_prefix(1)?[0].to_raw() as u32;
    assert!(matches!(
        resident_fault(code),
        BitzError::Resident(ResidentFault::InvalidCycle)
    ));
    Ok(())
}

// keep: (c) Cooperative BitZ front search must match a serial host loop across multi-hit windows, slot reuse, bounds, and 2^32.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
#[expect(
    unsafe_code,
    reason = "compare the cooperative BitZ grind kernel directly against a host reference loop"
)]
fn coop_front_grind_returns_least_nonce() -> Result<(), Box<dyn Error>> {
    use keccak::Keccak;
    use std::ffi::c_void;

    #[repr(C)]
    struct CoopGrindTestArgs {
        seed: [u64; 25],
        first: u64,
        end: u64,
        nonce_word: u32,
        bits: u32,
    }
    const _: () = assert!(size_of::<CoopGrindTestArgs>() == 224);

    unsafe extern "C" {
        fn binary_jolt_bitz_coop_grind_test(
            stream: *mut c_void,
            scratch: *mut c_void,
            scratch_bytes: u64,
            args: *const CoopGrindTestArgs,
            out: *mut u64,
        ) -> i32;
    }

    let keccak = Keccak::new();
    let passes = |seed: &[u64; 25], word: usize, bits: u32, nonce: u64| {
        let mut state = *seed;
        state[word] = nonce;
        keccak.with_f1600(|permute| permute(&mut state));
        state[0] & ((1u64 << bits) - 1) == 0
    };
    let host_least = |seed: &[u64; 25], word: usize, bits: u32, first: u64, end: u64| {
        (first..end).find(|&nonce| passes(seed, word, bits, nonce))
    };
    let make_seed = |tag: u64| -> [u64; 25] {
        std::array::from_fn(|i| {
            tag.wrapping_mul(0x9e37_79b9_7f4a_7c15)
                ^ (i as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
                ^ 0x1234_5678_9abc_def0
        })
    };

    // SAFETY: returns the static FrontStorage byte size without touching memory.
    let front_bytes = unsafe { binary_jolt_bitz_front_size() };
    let front_fields = front_bytes.div_ceil(16) as usize;
    let mut shape = Shape::new(8, 1, Vec::new());
    let scratch_id = shape.table(front_fields, BITZ_FRONT..=BITZ_FRONT)?;
    let out_id = shape.table(1, BITZ_FRONT..=BITZ_FRONT)?;
    let ctx = Device::new(0, &shape)?.begin()?;
    let scratch = ctx.reserve(scratch_id, front_fields)?;
    let out = ctx.reserve(out_id, 1)?;

    let run = |seed, nonce_word, bits, first, end| -> Result<Option<u64>, Box<dyn Error>> {
        let args = CoopGrindTestArgs {
            seed,
            first,
            end,
            nonce_word,
            bits,
        };
        ctx.launch(
            "binary_jolt_bitz_coop_grind_test",
            [&scratch, &out].into_iter(),
            |stream| {
                // SAFETY: `scratch` holds at least `FrontStorage::GrindState`, `out` holds 2 u64s, and `args` is copied at launch.
                unsafe {
                    binary_jolt_bitz_coop_grind_test(
                        stream,
                        scratch.device_mut(),
                        len(&scratch) * 16,
                        &raw const args,
                        out.device_mut().cast(),
                    )
                }
            },
        )?;
        let [nonce, found] = limbs(out.read_prefix(1)?[0]);
        Ok((found != 0).then_some(nonce))
    };

    let (multi_seed, multi_hits) = (0..256)
        .find_map(|tag| {
            let seed = make_seed(tag);
            let hits: Vec<u64> = (0..1_024).filter(|&n| passes(&seed, 0, 10, n)).collect();
            (hits.len() >= 3).then_some((seed, hits))
        })
        .ok_or("missing multi-hit window fixture")?;
    assert_eq!(run(multi_seed, 0, 10, 0, 1_024)?, Some(multi_hits[0]));
    assert_eq!(
        run(multi_seed, 0, 10, multi_hits[0], multi_hits[0] + 1_024)?,
        Some(multi_hits[0])
    );
    assert_eq!(
        run(multi_seed, 0, 10, multi_hits[0] + 1, 1_024)?,
        Some(multi_hits[1])
    );
    let clip_start = multi_hits[0].saturating_sub(300);
    assert_eq!(
        run(multi_seed, 0, 10, clip_start, multi_hits[0] + 1)?,
        Some(multi_hits[0])
    );
    assert_eq!(run(multi_seed, 0, 10, clip_start, multi_hits[0])?, None);
    assert_eq!(run(multi_seed, 0, 10, 100, 100)?, None);
    assert_eq!(run(multi_seed, 0, 10, 100, 50)?, None);

    let (reuse_seed, reuse_expected) = (0..512)
        .find_map(|tag| {
            let seed = make_seed(tag + 1_000);
            if host_least(&seed, 15, 8, 0, 512).is_some() {
                return None;
            }
            let hits: Vec<u64> = (512..768).filter(|&n| passes(&seed, 15, 8, n)).collect();
            (hits.len() >= 2).then_some((seed, hits[0]))
        })
        .ok_or("missing slot-reuse fixture")?;
    assert_eq!(run(reuse_seed, 15, 8, 0, 512)?, None);
    assert_eq!(run(reuse_seed, 15, 8, 0, 4_096)?, Some(reuse_expected));
    assert_eq!(
        run(reuse_seed, 15, 8, 0, reuse_expected + 1)?,
        Some(reuse_expected)
    );
    assert_eq!(
        run(reuse_seed, 15, 8, 17, 4_096)?,
        host_least(&reuse_seed, 15, 8, 17, 4_096)
    );

    let endpoint_end = 1u64 << 32;
    let endpoint_start = endpoint_end - 512;
    let (endpoint_seed, endpoint_expected) = (0..64)
        .find_map(|tag| {
            let seed = make_seed(tag + 2_000);
            host_least(&seed, 7, 8, endpoint_start, endpoint_end).map(|hit| (seed, hit))
        })
        .ok_or("missing endpoint fixture")?;
    assert_eq!(
        run(endpoint_seed, 7, 8, endpoint_start, endpoint_end)?,
        Some(endpoint_expected)
    );
    Ok(())
}

// keep: (b) Rejected two-level plans and mid-loop tape faults must drain without stranding.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn coop_front_rejected_plan_and_mid_loop_fault_drain() -> Result<(), Box<dyn Error>> {
    use std::sync::mpsc::{self, RecvTimeoutError};

    const TIMEOUT: Duration = Duration::from_secs(30);
    let (tx, rx) = mpsc::channel();
    let handle = std::thread::spawn(move || {
        let _ = tx.send(run_coop_front_fault_cases(TIMEOUT).map_err(|e| e.to_string()));
    });
    match rx.recv_timeout(TIMEOUT) {
        Ok(Ok(())) => Ok(()),
        Ok(Err(err)) => Err(err.into()),
        Err(RecvTimeoutError::Timeout) => {
            Err(format!("cooperative front timed out after {TIMEOUT:?}").into())
        }
        Err(RecvTimeoutError::Disconnected) => {
            let _ = handle.join();
            Err("cooperative front worker panicked".into())
        }
    }
}

#[cfg(feature = "cuda")]
#[expect(
    unsafe_code,
    reason = "exercise the fused cooperative front launcher directly on a multi-block grid"
)]
fn run_coop_front_fault_cases(timeout: Duration) -> Result<(), Box<dyn Error>> {
    use super::submit::{
        binary_jolt_bitz_forest_init, binary_jolt_bitz_front_run, binary_jolt_bitz_front_setup,
    };
    use crate::backend::bitz::{resident_fault, ResidentFault};
    use std::time::Instant;

    struct Probe<'a, 'k>(ArithmeticWriter<'a, 'k>);
    impl ArithmeticReplay<()> for Probe<'_, '_> {
        fn scatter(
            &mut self,
            payloads: (PayloadWriter<'_>, Option<PayloadWriter<'_>>),
            templates: &[Vec<F128>; 5],
            catalogue: (PayloadWriter<'_>, &[[u64; 10]]),
            jobs: usize,
        ) -> Result<(), BitzError> {
            self.0.scatter(payloads, templates, catalogue, jobs)
        }

        fn bind(
            &mut self,
            _plan: &BitzPlan,
            _records: (RecordTables<'_>, BitzBitViewArgs),
            _native: Option<&PlacedRows>,
            _banks: &PlacedBanks,
            _workspace: ArithmeticWorkspace<'_>,
        ) -> Result<(), BitzError> {
            Err(BitzError::Shape)
        }
    }

    let case = oracle::case(3, false, false, 2)?;
    let source = CompactSource {
        trace_rows: 1 << case.log_t,
        ..SOURCE
    };
    let mut shape = Shape::new(case.log_t.into(), 1, Vec::new());
    let layouts = BitzLayouts::arithmetic(
        &mut shape,
        &case.layout,
        &case.plan,
        case.source.as_ref(),
        Vec::new(),
        true,
    )?;
    let ctx = Device::new(0, &shape)?.begin()?;
    let (_, mut scatter) = case.scatter(&layouts, &ctx, source)?;
    let mut transcript = replay_verifier(&case.seed);
    let mut wire = Output::default();
    let mut probe = Probe(ArithmeticWriter {
        ctx: &ctx,
        layouts: &layouts,
        source,
        transcript: &mut transcript,
        wire: &mut wire,
        scatter: scatter.as_mut(),
        keccak: None,
        vectors: None,
    });
    layouts.staged(
        &ctx,
        source,
        &mut probe,
        |probe, records, banks, workspace| {
            let (view, _) = folded_view(records, None, false, case.layout.rectangles().len())
                .map_err(device_error)?;
            let layout = layouts.writer.as_ref().ok_or(BitzError::Shape)?;
            let [front, node, tape, output, sites, basis] =
                layout.storage.map(|(slot, n)| ctx.reserve(slot, n));
            let (front, node, tape, output, sites, basis) =
                (front?, node?, tape?, output?, sites?, basis?);
            let fault = &workspace.grind;
            for (tables, descriptors) in banks.forests.iter().zip(&banks.descriptors) {
                for (dst, src) in tables[12..14].iter().zip(descriptors) {
                    ctx.write_host(dst, src)?;
                }
            }
            ctx.write_host(&basis, &layout.basis)?;
            ctx.write_host(&sites, &layout.sites)?;
            let PreparedFront {
                mut config,
                args,
                tape_header,
                prime,
                auxiliary,
            } = probe.0.prepare_front(
                (records, view),
                PlacedM::default(),
                banks,
                &workspace,
                [&node, &tape, &output, &sites, &basis],
            )?;
            assert_eq!(config.levels, 2);
            assert!(config.slots >= 2);
            assert_ne!(config.terminal, 0);
            let (recipe, _) = workspace.recipe;
            let tables = records
                .primary()
                .into_iter()
                .chain(records.secondary())
                .chain([
                    &front,
                    &node,
                    &tape,
                    &output,
                    &sites,
                    &basis,
                    fault,
                    &workspace.catalogue,
                    &workspace.fq,
                    recipe,
                ])
                .chain(&workspace.partials)
                .chain(&workspace.split)
                .chain(&banks.batch)
                .chain(banks.forests.iter().flatten())
                .chain(&auxiliary)
                .collect::<Vec<_>>();
            let max_blocks = banks.max_blocks.max(64);
            let run_case = |cfg: &FrontPlan, hdr: &[F128; TAPE]| {
                ctx.write_host(fault, &[F128::default()])?;
                ctx.write_host(&tape, hdr)?;
                ctx.launch(
                    "binary_jolt_bitz_front_rejected_plan",
                    tables.iter().copied(),
                    |stream| {
                        // SAFETY: all tables stay leased until fault readback.
                        unsafe {
                            let err = binary_jolt_bitz_forest_init(
                                stream,
                                node.device_mut(),
                                &banks.schedule,
                                banks.leases.as_ptr(),
                                &args,
                            );
                            if err != 0 {
                                return err;
                            }
                            let err = binary_jolt_bitz_front_setup(
                                stream,
                                node.device_mut(),
                                front.device_mut(),
                                len(&front) * 16,
                                fault.device_mut().cast(),
                                &prime,
                                cfg,
                            );
                            if err != 0 {
                                return err;
                            }
                            binary_jolt_bitz_front_run(
                                stream,
                                node.device_mut(),
                                front.device_mut(),
                                fault.device_mut().cast(),
                                cfg.slots,
                                cfg.bits_log,
                                cfg.levels,
                                max_blocks,
                            )
                        }
                    },
                )?;
                let code = fault.read_prefix(1)?[0].to_raw() as u32;
                let written = limbs(tape.read_prefix(15)?[14])[0];
                Ok::<(u32, u64), BitzError>((code, written))
            };

            let (ok_code, total_written) = run_case(&config, &tape_header)?;
            assert_eq!(ok_code, 0);
            assert!(total_written > 10);

            let terminal_fields = config.terminal_fields;
            let mut outer_short = tape_header;
            outer_short[13] = from_limbs([address(&output), 3]);
            let mut inner_short = tape_header;
            inner_short[13] = from_limbs([address(&output), total_written - 5]);

            for _ in 0..8 {
                config.terminal_fields = 0;
                let start = Instant::now();
                let (code, written) = run_case(&config, &tape_header)?;
                assert!(start.elapsed() < timeout);
                assert!(matches!(
                    resident_fault(code),
                    BitzError::Resident(ResidentFault::BadPlan)
                ));
                assert_eq!(written, 0);
                config.terminal_fields = terminal_fields;

                for (hdr, min_w, max_w) in
                    [(&outer_short, 2, 3), (&inner_short, 4, total_written - 5)]
                {
                    let start = Instant::now();
                    let (code, written) = run_case(&config, hdr)?;
                    assert!(start.elapsed() < timeout);
                    assert!(matches!(
                        resident_fault(code),
                        BitzError::Resident(ResidentFault::BadPlan)
                    ));
                    assert!((min_w..=max_w).contains(&written));
                }
            }
            Ok(())
        },
    )?;
    Ok(())
}
