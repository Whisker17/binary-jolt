use super::*;

// keep: (c) the Boolean comparisons used before interpolation agree with both verifier relations
#[test]
fn comparison_vertices_match_the_relation() -> Result<(), SparseError> {
    let vertices: [[F128; 6]; 64] = std::array::from_fn(|index| {
        std::array::from_fn(|bit| F128::from_raw(((index >> bit) & 1) as u128))
    });
    for opcode in [MOpcode::DIV, MOpcode::DIVU] {
        let relation = ComparisonRelation {
            comparison: *opcode.class().comparison().ok_or(SparseError::Shape)?,
            tau: vec![],
            xi: std::array::from_fn(|i| F128::from_raw(i as u128)),
            alpha: F128::from_raw(7),
            beta: F128::from_raw(9),
        };
        for (b, bit) in vertices.iter().enumerate() {
            let diagonal = relation.bind_bits(bit, bit)?.factors();
            for (k, position) in vertices.iter().enumerate() {
                let factors = relation.bind_bits(bit, position)?.factors();
                assert_eq!(
                    factors.indicators,
                    [b < k, b == k].map(|v| F128::from_raw(u128::from(v)))
                );
                assert_eq!(
                    (factors.body, factors.output),
                    (diagonal.body, diagonal.output)
                );
                assert_eq!(
                    factors.position_zero,
                    relation
                        .bind_bits(position, position)?
                        .factors()
                        .position_zero
                );
            }
        }
    }
    Ok(())
}

#[cfg(all(test, feature = "test-utils", not(feature = "cuda")))]
// keep: (e) the final singleton read can fault after every earlier sparse tick succeeded.
#[test]
fn mixed_sparse_requires_a_live_terminal_stamp() -> Result<(), Box<dyn Error>> {
    mixed_sparse()
}

#[cfg(all(test, feature = "test-utils", feature = "cuda"))]
// keep: (c) placed DIV and REM must match every control reply with no Raw M table.
#[test]
#[ignore = "requires a CUDA device"]
fn native_bitz_mixed_sparse() -> Result<(), Box<dyn Error>> {
    mixed_sparse()
}

#[cfg(all(test, feature = "test-utils"))]
#[expect(
    unsafe_code,
    reason = "the host sparse kernels borrow the checked replay fixture"
)]
fn mixed_sparse() -> Result<(), Box<dyn Error>> {
    use crate::bitz::aux_reduce::records_projection::split_catalogue;
    use crate::bitz::aux_reduce::records_projection::PlacedM;
    use crate::bitz::compact::folded::tests::{B, SOURCE};
    use crate::bitz::compact::folded::RecordMetadata;
    use binary_jolt_arith::{Addon, Configuration, Layout};
    use binary_jolt_integer::Modulus;
    use binary_jolt_verifier::bitz::exponent::claims::{BitClaim, ClaimKind, TensorTerm};
    use binary_jolt_verifier::bitz::leaves::{compile, BoundPiece};
    use binary_jolt_verifier::bitz::piop::RecordCounts;
    use binary_jolt_verifier::bitz::plan::plan_bigint_records;
    use binary_jolt_verifier::bitz::prepared::PinnedArithmetic;
    use binary_jolt_verifier::bitz::sparse::{SparseGeometry, SparsePrologue};
    use binary_jolt_verifier::stages::hosted::HostedMember;
    use joint::Decoder;
    use jolt_transcript::{KeepChallenges, ScriptedTranscript, TranscriptEvent};
    use std::cell::Cell;
    #[cfg(feature = "cuda")]
    use std::cell::RefCell;

    unsafe extern "C" {
        fn binary_jolt_bitz_sparse_host(args: *const Args);
        fn binary_jolt_bitz_sparse_placed_host(
            args: *const Args,
            placed: *const PlacedM,
            first: u64,
            pointers: u64,
            terminal: *const Terminal,
            plan: *const FactorPlan,
        );
    }

    let mut counts = RecordCounts::default();
    for (opcode, n) in [
        (MOpcode::DIV, 257),
        (MOpcode::DIVU, 1),
        (MOpcode::REM, 257),
        (MOpcode::REMW, 1),
    ] {
        counts[opcode as usize] = n;
    }
    let plan = plan_bigint_records(&counts, &B, 16)?.ok_or(BitzError::Shape)?;
    let integer = IntegerLayout::from_bigint_plan(&counts, &B, &plan.layout)?;
    let native = Layout::new_with_configuration(4, 5, 0, Configuration::RV64I.with(Addon::M))?;
    let placement = RecordPlacement::new(&native, 16, &counts, &[])?;
    let mut shape = Shape::new(16, 1, Vec::new());
    let metadata =
        Modulus::new((1 << 118) - 5)?.with_proof_prime(|fq| RecordMetadata::new(&fq, &integer))?;
    let pinned = PinnedArithmetic::from_layout(integer.clone(), plan.clone())?;
    let (windows, count) = split_catalogue(&integer, &plan)?;
    let catalogue = Catalogue {
        compact: CompactLayout::new(&integer)?,
        plan: &plan,
        classes: &pinned.leaves.combined_classes,
        windows: &windows,
    };
    let layout = FoldedRecordLayout::declare_placed(&mut shape, &metadata, count)?;
    let (advice, classes) = layout.placed_classes(&placement)?;
    let fields = layout.placed_slab_fields(SOURCE.trace_rows)?;
    #[cfg(not(feature = "cuda"))]
    {
        let ctx = ProofContext::backed(&shape)?;
        let replay = layout.fixture_payloads(&ctx, SOURCE)?;
        let tables = replay.tables(SOURCE)?;
        let _split = layout.bind_split(&ctx)?;
        assert!(tables.secondary().is_some());
        assert_eq!(fields, tables.primary()[0].len());
    }
    let active = placement.live() as usize + 1;
    assert_eq!(
        fields * 16,
        advice + ((active - 1) * 8).next_multiple_of(256)
    );
    let mut slab = vec![0u64; fields * 2];
    let mut rows = vec![[0u64; 4]; active];
    let mut trace = [(); 4].map(|()| vec![0u64; active]);
    let mut first = 0;
    for &(opcode, live, pointer) in &classes {
        assert_eq!(live as u64, counts[opcode as usize]);
        let r = opcode.encode(12347, 71);
        let digit = |v: u8| (1_u64 << v) >> 1;
        for i in 0..live {
            let cycle = first + i + 1;
            rows[cycle][1] = digit(r.position & 7) << 2
                | digit(r.position >> 3) << 9
                | (u64::from(r.keys_differ) << 16);
            for (word, value) in trace.iter_mut().zip([r.rs1, r.rs2, 0xb, r.rd ^ 0xb]) {
                word[cycle] = value;
            }
            let slot = pointer + i * 4;
            slab[slot / 8] |= (cycle as u64) << (8 * (slot % 8));
            slab[advice / 8 + first + i] = r.advice;
        }
        first += live;
    }
    let mut fault = 0u32;
    let fault_address = (&raw mut fault).addr() as u64;
    let placed = PlacedM::new(
        slab.as_ptr().addr() as u64,
        advice,
        rows.as_ptr().addr() as u64,
        trace.each_ref().map(|w| w.as_ptr().addr() as u64),
        [66, 73, 64, 65, 80],
        active,
        fault_address,
    )?;
    let mut stamp = [u64::MAX; 6];
    let mut terminal = Terminal::new(stamp.as_mut_ptr().addr() as u64, SOURCE)?;
    #[cfg(feature = "cuda")]
    let (gpu, state, arena, native, native_fault, slab_ptr, rows_ptr) = {
        use crate::device::Device;
        let mut words = vec![0u64; 8];
        let mut append = |data: &[u64]| {
            let start = words.len();
            words.extend_from_slice(data);
            start * size_of::<u64>()
        };
        let slab_at = append(&slab);
        let rows_at = append(rows.as_flattened());
        let trace_at = trace.each_ref().map(|v| append(v));
        words.resize(words.len().next_multiple_of(2), 0);
        let words = words
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(from_limbs)
            .collect::<Vec<_>>();
        let id = shape.table(words.len(), OUTER..=OUTER)?;
        let arena = shape.table(1 << 20, OUTER..=OUTER)?;
        let gpu = Device::new(0, &shape)?.begin()?;
        let state = DeviceTable::from_host(&gpu, id, &words)?;
        let address = |at| state.device().wrapping_byte_add(at).addr() as u64;
        let fault = address(0);
        let native = PlacedM::new(
            address(slab_at),
            advice,
            address(rows_at),
            trace_at.map(address),
            [66, 73, 64, 65, 80],
            active,
            fault,
        )?;
        let ptrs = [address(slab_at), address(rows_at)];
        (gpu, state, arena, native, fault, ptrs[0], ptrs[1])
    };
    let point: [[u64; 2]; MAX_ROUNDS] = std::array::from_fn(|i| [i as u64 + 3, 7]);
    let level = plan.schedule.levels.first().ok_or(BitzError::Shape)?;
    let tensor = TensorTerm {
        table: 0,
        rows: (0..level.rows())
            .map(|i| F128::from_raw((i as u128 + 17).pow(3)))
            .collect(),
        columns: (0..level.column_log())
            .map(|i| F128::from_raw(u128::from(i) + 43))
            .collect(),
    };
    let claim = BitClaim {
        kind: ClaimKind::LeftLeaf,
        level: 0,
        terms: vec![tensor.clone()],
        value: F128::default(),
    };
    let oracle = compile(&integer, &plan.schedule.levels, &[claim])?;
    let pieces: Vec<_> = oracle.claims()[0]
        .pieces()
        .iter()
        .filter(|p| matches!(p.class, PieceClass::Quotient(_) | PieceClass::Gap(_)))
        .enumerate()
        .map(|(i, piece)| BoundPiece {
            piece: piece.clone(),
            value: F128::from_raw(i as u128 + 7),
        })
        .collect();
    let geometry = SparseGeometry::new(&integer, pieces.len(), None)?;
    let mut transcript = ScriptedTranscript::scripted_by(
        BinaryJoltTranscript::new_with_seed(&[0; 32].into(), &0_u64, [0; 32]),
        KeepChallenges,
    );
    let prologue = SparsePrologue::draw(&integer, &geometry, pieces.iter(), &mut transcript)?;
    let source: Vec<_> = transcript
        .events()
        .iter()
        .flat_map(|event| match event {
            TranscriptEvent::Challenges(values) => values.as_slice(),
            _ => &[],
        })
        .copied()
        .collect();
    assert_eq!(source.len(), geometry.prologue_draws(None));
    let mut ranges = geometry.member_draws();
    let mut first = 0;
    let mut endpoints = Vec::new();
    let mut claims = Vec::new();
    assert_eq!(prologue.members().len(), classes.len());
    for (ordinal, (spec, &(opcode, live, pointer))) in
        prologue.members().iter().zip(&classes).enumerate()
    {
        assert_eq!(spec.opcode(), opcode);
        assert!(placed.contains_class(
            slab.as_ptr().addr() as u64,
            fields,
            first,
            pointer as u64,
            live as u64
        ));
        let raw = vec![raw_record(opcode.encode(12347, 71)); live];
        let program = Program::new(spec)?;
        let (shape, range) = ranges.next().ok_or(BitzError::Shape)?;
        let member = descriptor(shape)?;
        let factors = FactorPlan::new(ordinal, opcode, member, &catalogue)?;
        let normalized = (member[0] == 2)
            .then(|| Decoder::new(spec.shape(), &pieces))
            .transpose()?;
        let pieces: Vec<_> = pieces.iter().filter(|p| {
            matches!(p.piece.class, PieceClass::Quotient(op) | PieceClass::Gap(op) if op == opcode)
        }).collect();
        let draws = &source[range];
        let mut input = vec![
            from_limbs([terminal.ticket, terminal.source]),
            from_limbs([terminal.generation, fault_address]),
            from_limbs([ordinal as u64, slab.as_ptr().addr() as u64]),
            from_limbs([rows.as_ptr().addr() as u64, draws.len() as u64]),
        ];
        input.extend_from_slice(draws);
        if !pieces.is_empty() {
            assert_eq!(pieces.len(), 2);
            input.push(from_limbs(factors.pieces));
            input.extend(pieces.iter().map(|p| p.value));
            input.extend_from_slice(&tensor.rows);
            input.extend_from_slice(&tensor.columns);
        }
        assert_eq!(input.len(), factors.input_len(member));
        let lengths = factors.lengths(member);
        let mut out = lengths.map(|n| vec![F128::default(); n]);
        let mut control = program.lengths().map(|n| vec![F128::default(); n]);
        let end = spec.degrees().len();
        let mut device_point = point[..end].to_vec();
        device_point.push([0; 2]);
        #[cfg(feature = "cuda")]
        let packets = RefCell::new(Vec::new());
        let drawn = Cell::new(0);
        out[4].fill(F128::from_raw(u128::MAX));
        let mut run = |round, op, work: usize, terminal: &Terminal, input: &[F128]| {
            let mut args = Args {
                pointers: control.each_mut().map(|t| t.as_mut_ptr().addr() as u64),
                member,
                tiles: work.div_ceil(THREADS) as u64,
                history: program.lengths()[4] as u64,
                round,
                op,
                point,
                dummy: raw_record(if member[0] == 2 {
                    Record::default()
                } else {
                    opcode.dummy()
                }),
            };
            args.pointers[0] = raw.as_ptr().addr() as u64;
            args.pointers[1] = program.metadata.as_ptr().addr() as u64;
            args.pointers[2] = program.fields.as_ptr().addr() as u64;
            if op != 4 {
                // SAFETY: the control borrows the verifier factors and its own history and reply.
                unsafe { binary_jolt_bitz_sparse_host(&raw const args) };
            }
            args.history = lengths[4] as u64;
            args.pointers = out.each_mut().map(|t| t.as_mut_ptr().addr() as u64);
            device_point[end] = [terminal.ticket, drawn.get()];
            args.pointers[0] = device_point.as_ptr().addr() as u64;
            args.point[0] = [input.as_ptr().addr() as u64, input.len() as u64];
            args.point[1] = [ordinal as u64, 0];
            if member[0] == 2 && input.len() == 9 {
                if let Some(data) = &normalized {
                    if op == 0 {
                        let metadata = pack(&data.metadata);
                        out[1][..metadata.len()].copy_from_slice(&metadata);
                        out[2][..data.fields.len()].copy_from_slice(&data.fields);
                    }
                    args.point[3] = limbs(spec.input_claim());
                }
            }
            // SAFETY: the placed packet borrows the complete slab, trace rows, writer draws and planned scratch.
            unsafe {
                binary_jolt_bitz_sparse_placed_host(
                    &raw const args,
                    &raw const placed,
                    first,
                    pointer as u64,
                    &raw const *terminal,
                    &raw const factors,
                );
            }
            if op == 0 {
                assert_eq!(out[3][0], spec.input_claim());
            }
            #[cfg(feature = "cuda")]
            {
                let mut packets = packets.borrow_mut();
                if op == 4 {
                    packets.clear();
                }
                packets.push((args, control[7].clone()));
            }
            (control[7] == out[7], out[7].clone())
        };
        let work = if member[0] == 2 { lengths[2] } else { live + 1 };
        if ordinal == 0 {
            let _ = run(end as u64, 3, 1, &terminal, &input);
            assert_eq!(fault, 3);
            fault = 0;
            let _ = run(0, 0, work, &terminal, &input); // skipped clear
            assert_eq!(fault, 3);
            fault = 0;
            let _ = run(0, 4, 1, &terminal, &input);
            let _ = run(0, 0, work, &terminal, &input);
            let _ = run(0, 0, work, &terminal, &input); // repeated initialization
            assert_eq!(fault, 3);
            fault = 0;
            let _ = run(0, 2, THREADS, &terminal, &input);
            let _ = run(1, 2, live, &terminal, &input); // skipped draw
            assert_eq!(fault, 3);
            fault = 0;
            drawn.set(end as u64);
            let _ = run(end as u64, 3, 1, &terminal, &input);
            assert_eq!(fault, 3);
            let mut skipped = terminal;
            skipped.completed += 1;
            assert!(matches!(
                skipped.publish(1, fault_address, stamp, ()),
                Err(OuterError::Sumcheck(_))
            ));
            fault = 0;
        }
        let saved = stamp;
        for (bad, combined) in (live == 1)
            .then_some((true, false))
            .into_iter()
            .chain(normalized.as_ref().map(|_| (false, true)))
            .chain([(false, false)])
        {
            let input = if combined { &input[..9] } else { &input[..] };
            drawn.set(0);
            let _ = run(0, 4, 1, &terminal, input);
            let _ = run(0, 0, work, &terminal, input);
            let mut reply = Vec::new();
            for (round, degree) in spec
                .degrees()
                .iter()
                .copied()
                .map(Some)
                .chain([None])
                .enumerate()
            {
                drawn.set(round as u64);
                let count = run_step(
                    member,
                    degree,
                    spec.endpoint_shape().values().len(),
                    round,
                    |op, work| {
                        let corrupt = op == 3 && bad;
                        let original = slab[pointer / 8];
                        if corrupt {
                            slab[pointer / 8] = u64::MAX;
                        }
                        let (equal, result) = run(round as u64, op, work, &terminal, input);
                        slab[pointer / 8] = original;
                        if !corrupt {
                            assert!(equal, "{opcode:?} {round} {op}");
                        }
                        reply = result;
                        Ok::<_, OuterError>(())
                    },
                )?;
                if !bad && !combined && round + 1 == end {
                    claims.push(interpolate(&reply[..count]).evaluate(from_limbs(point[round])));
                }
                if !bad && !combined && round == end {
                    endpoints.push(spec.endpoint_shape().from_values(&reply[..count])?);
                }
            }
            if combined {
                assert_eq!(fault, 0);
                stamp = saved;
            } else if bad {
                assert_eq!(fault, 1);
                assert_eq!(stamp[5], 1);
                fault = 0;
                stamp = saved;
            }
        }
        #[cfg(feature = "cuda")]
        {
            use crate::device::schedule::{cuda_memcpy_async, MEMCPY_DEVICE_TO_DEVICE, SUCCESS};
            let mut packets = packets.borrow_mut();
            let reply_len = (end + 1) * NODES;
            let mut data = vec![F128::from_raw(u128::MAX); reply_len];
            let prologue_at = data.len();
            data.extend_from_slice(&input);
            data[prologue_at + 1] = from_limbs([terminal.generation, native_fault]);
            data[prologue_at + 2] = from_limbs([ordinal as u64, slab_ptr]);
            data[prologue_at + 3] = from_limbs([rows_ptr, draws.len() as u64]);
            let point_at = data.len();
            data.extend(point[..end].iter().copied().map(from_limbs));
            data.push(F128::default());
            data.extend((0..=end).map(|round| from_limbs([terminal.ticket, round as u64])));
            let offsets = lengths.map(|len| {
                let start = data.len();
                data.resize(start + len, F128::from_raw(u128::MAX));
                start
            });
            let scratch = DeviceTable::from_host(&gpu, arena, &data)?;
            let address = |index: usize| {
                scratch
                    .device()
                    .wrapping_byte_add(index * size_of::<F128>())
                    .addr() as u64
            };
            let completion = Terminal {
                destination: native_fault + 16,
                ..terminal
            };
            for (args, _) in packets.iter_mut() {
                args.pointers = offsets.map(address);
                args.pointers[0] = address(point_at);
                args.pointers[7] = address(args.round as usize * NODES);
                args.point[0][0] = address(prologue_at);
                gpu.launch(
                    "BitZ placed sparse fixture",
                    [&scratch, &state].into_iter(),
                    |stream| {
                        // SAFETY: the arena spans the generated plans, one draw receipt per round and all reply slots.
                        unsafe {
                            let receipt = point_at + end;
                            let status = cuda_memcpy_async(
                                address(receipt) as *mut _,
                                address(receipt + 1 + args.round as usize) as *const _,
                                size_of::<F128>(),
                                MEMCPY_DEVICE_TO_DEVICE,
                                stream,
                            );
                            if status != SUCCESS {
                                return status;
                            }
                            joint::binary_jolt_launch_bitz_sparse_placed(
                                stream,
                                &raw const *args,
                                &raw const native,
                                first,
                                pointer as u64,
                                &raw const completion,
                                &raw const factors,
                            )
                        }
                    },
                )?;
            }
            let replies = scratch.read_prefix(reply_len)?;
            for (args, expected) in packets.iter().filter(|(args, _)| matches!(args.op, 2 | 3)) {
                let at = args.round as usize * NODES;
                assert_eq!(
                    &replies[at..at + NODES],
                    expected,
                    "{opcode:?} {}",
                    args.round
                );
            }
            let receipt = state
                .read_prefix(4)?
                .into_iter()
                .flat_map(limbs)
                .collect::<Vec<_>>();
            assert_eq!(receipt[0], 0);
            let mut completed = completion;
            completed.completed += 1;
            completed.publish(ordinal + 1, native_fault, receipt[2..].try_into()?, ())?;
        }
        terminal.completed += 1;
        assert_eq!(fault, 0);
        terminal.publish(ordinal + 1, fault_address, stamp, ())?;
        if ordinal == 0 {
            let saved = stamp;
            let mut reused = Terminal::new(terminal.destination, SOURCE)?;
            let _ = run(end as u64, 3, 1, &reused, &input);
            assert_eq!(fault, 2);
            fault = 0;
            input[0] = from_limbs([reused.ticket, reused.source]);
            let _ = run(end as u64, 3, 1, &reused, &input);
            assert_eq!(fault, 3);
            reused.completed += 1;
            assert!(matches!(
                reused.publish(1, fault_address, stamp, ()),
                Err(OuterError::Sumcheck(_))
            ));
            assert!(reused.publish(1, fault_address, saved, ()).is_err());
            stamp = saved;
            fault = 0;
        }
        first += live as u64;
    }
    assert!(ranges.next().is_none());
    let point = point.map(from_limbs);
    for (check, claim) in prologue.checks(&endpoints)?.iter().zip(claims) {
        assert_eq!(
            check.expected_final_claim(&point[..check.degrees().len()])?,
            claim
        );
    }
    let mut stale = terminal;
    stale.generation += 1;
    assert!(stale
        .publish(classes.len(), fault_address, stamp, ())
        .is_err());
    assert!(terminal
        .publish(classes.len() + 1, fault_address, stamp, ())
        .is_err());
    assert!(terminal
        .publish(classes.len(), fault_address + 4, stamp, ())
        .is_err());
    Ok(())
}
