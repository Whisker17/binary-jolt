use super::*;

pub(super) type Proved = (BatchProof<BitsColumns>, Vec<F128>);

// keep: (c) the plan is value-independent, maps every round and the 256 columns, and refuses another log T
#[test]
fn natives_plan_is_value_independent() {
    let sheet = Layout::new(20, 20, 0).unwrap();
    for log_t in [1, 2, 3, 4, 6] {
        let schedule = Synthetic::new(log_t, (20, 20), 1).schedule();
        let other = Synthetic::new(log_t, (20, 20), 2).schedule();
        let layout = NativesLayout::new(&sheet, log_t).unwrap();
        let plan = NativesPlan::new(&schedule, layout.clone()).unwrap();
        assert_eq!(
            plan,
            NativesPlan::new(&other, layout.clone()).unwrap(),
            "log_t {log_t}"
        );
        let rounds: Vec<_> = plan.degrees().collect();
        assert_eq!(rounds, vec![layout.degree(); log_t]);
        let columns: usize = (plan.steps().iter())
            .map(|planned| match planned.step {
                NativesStep::Terminal { len, .. } => len,
                NativesStep::Round { .. } => 0,
            })
            .sum();
        assert_eq!(columns, SHEET_COLUMNS);
        assert_eq!(plan.lowered().slot_counts(), schedule.slot_counts());
        let longer = NativesLayout::new(&sheet, log_t + 1).unwrap();
        assert!(NativesPlan::new(&schedule, longer).is_err());
    }
}

// keep: (c) fake-driver runs equal the dense host model's at every round and column, on both bank parities
#[test]
fn folded_runs_match_the_host_model() {
    let ordinary = [
        (1, (20, 20)),
        (5, (1, 20)),
        (2, (8, 30)),
        (3, (20, 20)),
        (4, (12, 20)),
        (5, (20, 20)),
        (6, (24, 14)),
        (6, (24, 32)),
    ]
    .into_iter()
    .map(|(log_t, sizes)| Synthetic::new(log_t, sizes, log_t as u64));
    for synthetic in ordinary.chain(Synthetic::exempt(5)) {
        let log_t = synthetic.rows.len().ilog2() as usize;
        let schedule = synthetic.schedule();
        let relations = (&synthetic.batch, &synthetic.claims, &synthetic.challenges);
        let (proof, point) = prove_natives(
            log_t,
            &synthetic.layout,
            relations,
            &synthetic.rows,
            &mut tape(),
            &mut Wire::default(),
        );
        assert_eq!(proof.rounds.round_polynomials.len(), log_t);
        assert_eq!(point.len(), log_t);
        let layout = NativesLayout::for_arena(&synthetic.layout, log_t).unwrap();
        let mut model = NativesHost::new(&layout, &synthetic.inputs(), &synthetic.rows).unwrap();
        let claims = model.claims();
        let values = values(&schedule, claims);
        let run = run_host(&schedule, &mut tape(), &mut values.clone(), &mut model).unwrap();
        assert_eq!(run.records.computed, proof.values.0, "log_t {log_t}");
        chains_close(&model, claims, &point);
    }
}

// keep: (a) reusing the committed row table gives the same receipt as packing and uploading the native sheet
#[test]
fn resident_natives_rows_match_host_upload() {
    let log_t = 5;
    for synthetic in
        std::iter::once(Synthetic::new(log_t, (20, 20), 13)).chain(Synthetic::exempt(log_t))
    {
        check_resident_rows(&synthetic);
    }
}

fn check_resident_rows(synthetic: &Synthetic) {
    let log_t = synthetic.rows.len().ilog2() as usize;
    let layout = NativesLayout::new(&synthetic.layout, log_t).unwrap();
    let plan = NativesPlan::new(&synthetic.schedule(), layout.clone()).unwrap();
    let inputs = synthetic.inputs();
    let host = NativesHost::new(&layout, &inputs, &synthetic.rows).unwrap();
    let values = values(plan.lowered(), host.claims());
    let consts = constants(&layout, &inputs).unwrap();

    let run = |arena, regions| {
        let core = NativesCore::new(&plan, regions).unwrap();
        let mut sink = Folded::new(arena, core, &plan);
        run_host(plan.lowered(), &mut tape(), &mut values.clone(), &mut sink).unwrap()
    };
    let arena = Arena::default();
    let uploaded = tables(&arena, &layout, &consts, &synthetic.rows);
    let mut packed = crate::device::schedule::reduce_family::row_fields(&synthetic.rows);
    packed.resize(4 << log_t, F128::one());
    let resident = arena.alloc(&packed);
    let borrowed = tables_with_rows(&arena, &layout, &consts, resident);
    assert_eq!(run(&arena, uploaded), run(&arena, borrowed));
}

// keep: (e) preparing a foreign row lease or a partial sheet fails before the first upload
#[cfg(all(feature = "test-utils", not(feature = "cuda")))]
#[test]
fn native_resident_row_preparation_checks_context_and_shape() {
    let synthetic = Synthetic::new(4, (20, 20), 13);
    let mut shape = Shape::new(4, 2, Vec::new());
    let rows = shape.table(64, 0..=0).unwrap();
    let declaration = NativesDeclaration::new_with_resident_rows(
        &mut shape,
        synthetic.schedule(),
        &synthetic.layout,
        0..=0,
    )
    .unwrap();
    assert!(declaration.row_id.is_none());
    let ctx = ProofContext::unsubmitted(&shape).unwrap();
    let foreign = ProofContext::unsubmitted(&shape).unwrap();
    for table in [
        ctx.reserve(rows, 33).unwrap(),
        foreign.reserve(rows, 64).unwrap(),
    ] {
        assert!(matches!(
            declaration.prepare_with_resident_rows(&ctx, &synthetic.inputs(), &table),
            Err(ScheduleError::Op {
                op_index: 0,
                kind: Failure::TableShape
            })
        ));
    }
}

/// Each member's round polynomials chain: round `k` sums to round `k - 1` at
/// `r_{k-1}`, and the first sums to the member's claim before any bind.
fn chains_close(host: &NativesHost, mut claims: [F128; MEMBERS], point: &[F128]) {
    let evaluate =
        |poly: &[F128], x: F128| poly.iter().rev().fold(F128::zero(), |acc, c| acc * x + *c);
    for (round, members) in host.rounds().iter().enumerate() {
        for (member, poly) in members.iter().enumerate() {
            let sum = evaluate(poly, F128::zero()) + evaluate(poly, F128::one());
            assert_eq!(sum, claims[member], "round {round} member {member}");
            claims[member] = evaluate(poly, point[round]);
        }
    }
}

// keep: (e) the core refuses read-only, short, mis-sized and overlapping tables and another log T
#[test]
fn natives_core_refuses_bad_tables() {
    let synthetic = Synthetic::new(4, (20, 20), 3);
    let schedule = synthetic.schedule();
    let layout = NativesLayout::new(&synthetic.layout, 4).unwrap();
    let plan = NativesPlan::new(&schedule, layout.clone()).unwrap();
    let constants = constants(&layout, &synthetic.inputs()).unwrap();
    let arena = Arena::default();
    let good = tables(&arena, &layout, &constants, &synthetic.rows);
    assert!(NativesCore::new(&plan, good).is_ok());
    let short = |region: Region| Region {
        fields: region.fields - 1,
        ..region
    };
    let sealed = |region: Region| Region {
        read_only: true,
        ..region
    };
    let bad = [
        NativesRegions {
            a: sealed(good.a),
            ..good
        },
        NativesRegions {
            scratch: sealed(good.scratch),
            ..good
        },
        NativesRegions {
            b: short(good.b),
            ..good
        },
        NativesRegions {
            scratch: short(good.scratch),
            ..good
        },
        NativesRegions {
            rows: short(good.rows),
            ..good
        },
        NativesRegions {
            consts: short(good.consts),
            ..good
        },
        NativesRegions { b: good.a, ..good },
    ];
    for (k, regions) in bad.into_iter().enumerate() {
        assert!(NativesCore::new(&plan, regions).is_err(), "case {k}");
    }
    let other = NativesLayout::new(&synthetic.layout, 5).unwrap();
    assert!(NativesPlan::new(&schedule, other).is_err());
}

// keep: (e) constants refuse unshared points, a short mu and foreign chunks before any table is built
#[test]
fn constants_refuse_mismatched_relations() {
    let synthetic = Synthetic::new(3, (20, 20), 4);
    let layout = NativesLayout::new(&synthetic.layout, 3).unwrap();
    assert!(constants(&layout, &synthetic.inputs()).is_ok());
    let other = Synthetic::new(3, (20, 20), 5);
    let mut inputs = synthetic.inputs();
    inputs.ram = &other.batch.ram_ra_product;
    assert!(constants(&layout, &inputs).is_err(), "unshared r_4");
    let mut inputs = synthetic.inputs();
    inputs.mirror = &other.batch.chunk_mirror;
    assert!(
        constants(&layout, &inputs).is_err(),
        "unshared r_3 and chunk points"
    );
    let mut short = synthetic.challenges.chunk_mirror.clone();
    let _ = short.mu.pop();
    let mut inputs = synthetic.inputs();
    inputs.mirror_challenges = &short;
    assert!(constants(&layout, &inputs).is_err(), "short mu");
    assert!(NativesHost::new(&layout, &inputs, &synthetic.rows).is_err());
    let wider = NativesLayout::new(&Layout::new(8, 30, 0).unwrap(), 3).unwrap();
    assert!(
        constants(&wider, &synthetic.inputs()).is_err(),
        "foreign chunks"
    );
}

// keep: (e) a step refuses an op the plan does not hold, a pending draw and an unleased table before any launch
#[test]
fn natives_steps_refuse_foreign_ops_and_pending_draws() {
    let synthetic = Synthetic::new(4, (20, 20), 6);
    let layout = NativesLayout::new(&synthetic.layout, 4).unwrap();
    let plan = NativesPlan::new(&synthetic.schedule(), layout.clone()).unwrap();
    let schedule = plan.lowered();
    let arena = Arena::default();
    let constants = constants(&layout, &synthetic.inputs()).unwrap();
    let regions = tables(&arena, &layout, &constants, &synthetic.rows);
    let core = NativesCore::new(&plan, regions).unwrap();
    let folded = Folded::new(&arena, core, &plan);
    let round = plan.steps()[2].index;
    let terminal = plan.steps().last().unwrap().index;
    let refuse = |step: Step, failure: Failure| {
        assert_eq!(folded.core.enqueue(&step, &folded.emulator), Err(failure));
    };
    let foreign = (0..schedule.ops().len())
        .find(|index| plan.step_for(*index, schedule.ops()[*index]).is_err())
        .unwrap();
    refuse(folded.step(foreign, MEMBERS + 4), Failure::Sink);
    refuse(
        Step {
            op: schedule.ops()[terminal],
            ..folded.step(round, MEMBERS + 4)
        },
        Failure::TableShape,
    );
    refuse(folded.step(round, MEMBERS + 1), Failure::UnsetValue);
    refuse(folded.step(terminal, MEMBERS + 3), Failure::UnsetValue);
    refuse(
        Step {
            omitted: Some(regions.b),
            ..folded.step(round, MEMBERS + 4)
        },
        Failure::Sink,
    );
    assert_eq!(folded.emulator.launches(), []);
}

// keep: (e) the plan refuses a schedule that differs from the recorder's at any op, slot count or degree, even where every round step still matches
#[test]
fn natives_plan_refuses_altered_schedules() {
    let synthetic = Synthetic::new(4, (20, 20), 8);
    let schedule = synthetic.schedule();
    let layout = NativesLayout::new(&synthetic.layout, 4).unwrap();
    let plan = NativesPlan::new(&schedule, layout.clone()).unwrap();
    let ops = schedule.ops();
    let (counts, claim) = (schedule.slot_counts(), schedule.batch_claim());
    let edit = |index: usize, op: Op| {
        let mut ops = ops.to_vec();
        ops[index] = op;
        rebuild(&ops, counts, claim).unwrap()
    };
    let one = |start: u32| ValueRange { start, len: 1 };
    let first_column = (2 * MEMBERS + 4) as u32;
    let terminal = ops.len() - 1;
    let Op::Grind { bits, nonce } = ops[2 * MEMBERS + 1] else {
        unreachable!("round 0 grinds after its wire")
    };
    // Each keeps every round op at its index, so `step_for` alone admits it.
    let same_steps = [
        // The first input absorb reads the second claim's slot.
        edit(
            0,
            Op::Absorb {
                channel: Channel::Private,
                values: one(1),
                source: FieldSource::Slots,
            },
        ),
        // The first input absorb becomes a query-index draw into its slot.
        edit(
            0,
            Op::SqueezeIndices {
                count: 1,
                bits: 8,
                into: 0,
            },
        ),
        // The first two coefficients swap slots.
        edit(MEMBERS, Op::Squeeze { into: one(5) }),
        // Round 0 grinds at another difficulty.
        edit(
            2 * MEMBERS + 1,
            Op::Grind {
                bits: bits + 1,
                nonce,
            },
        ),
        // The input claims go out on the public channel.
        edit(
            1,
            Op::Absorb {
                channel: Channel::Public,
                values: one(1),
                source: FieldSource::Slots,
            },
        ),
    ];
    for (k, altered) in same_steps.iter().enumerate() {
        let rounds = (plan.steps().iter()).filter(|p| matches!(p.step, NativesStep::Round { .. }));
        for planned in rounds {
            let index = planned.index;
            assert!(
                plan.step_for(index, altered.ops()[index]).is_ok(),
                "case {k}"
            );
        }
        assert!(
            NativesPlan::new(altered, layout.clone()).is_err(),
            "case {k}"
        );
    }
    let mut extra = ops.to_vec();
    extra.push(Op::Label(&TAG));
    let mut private = ops.to_vec();
    private[terminal] = Op::Absorb {
        channel: Channel::Private,
        values: one(first_column + 255),
        source: FieldSource::Computed,
    };
    let (values, digests, nonces) = counts;
    let altered = [
        rebuild(&extra, counts, claim).unwrap(),
        rebuild(&private, counts, claim).unwrap(),
        rebuild(ops, (values + 1, digests, nonces), claim).unwrap(),
        rebuild(ops, (values, digests + 1, nonces), claim).unwrap(),
        // The columns as one grouped absorb, as the clear recorder records them.
        recorded(
            ClearSumcheckRecorder::<F128>::new(),
            &synthetic.batch,
            &synthetic.challenges,
            &synthetic.claims,
        ),
    ];
    for (k, altered) in altered.iter().enumerate() {
        assert!(
            NativesPlan::new(altered, layout.clone()).is_err(),
            "case {k}"
        );
    }
    // 8/30 has degree 8 at the same log T; the verifier fixes the width at 6 here.
    let wider = NativesLayout::new(&Layout::new(8, 30, 0).unwrap(), 4).unwrap();
    assert_ne!(wider.degree(), layout.degree());
    assert!(NativesPlan::new(&schedule, wider).is_err());
}

// keep: (c) the prover's ClaimRecorder records exactly the canonical schedule, each column absorbed alone on the public channel
#[test]
fn claim_recorder_schedule_is_canonical() {
    for (log_t, sizes) in [(1, (20, 20)), (3, (8, 30)), (5, (24, 14))] {
        let synthetic = Synthetic::new(log_t, sizes, 9);
        let schedule = synthetic.schedule();
        let layout = NativesLayout::new(&synthetic.layout, log_t).unwrap();
        assert_eq!(schedule, canonical(&layout), "log_t {log_t}");
        // The device runs the columns as the one grouped absorb the clear recorder records.
        let plan = NativesPlan::new(&schedule, layout).unwrap();
        let grouped = recorded(
            ClearSumcheckRecorder::<F128>::new(),
            &synthetic.batch,
            &synthetic.challenges,
            &synthetic.claims,
        );
        assert_eq!(*plan.lowered(), grouped, "log_t {log_t}");
        let singles = (schedule.ops().iter())
            .filter(|op| {
                matches!(op, Op::Absorb { channel: Channel::Public, values, source: FieldSource::Computed } if values.len == 1)
            })
            .count();
        assert_eq!(singles, SHEET_COLUMNS);
    }
}

// keep: (c) one Auto run is one host launch of a graph whose nodes are counted in full, fewer than 100 at T26
#[test]
fn graph_nodes_count_every_kernel() {
    let bits = |layout: &NativesLayout| match canonical(layout).ops()[2 * MEMBERS + 1] {
        Op::Grind { bits, .. } => bits,
        _ => unreachable!("round 0 grinds after its wire"),
    };
    for (log_t, sizes) in [(3, (20, 20)), (9, (8, 30)), (26, (20, 20))] {
        let sheet = Layout::new(sizes.0, sizes.1, 0).unwrap();
        let layout = NativesLayout::new(&sheet, log_t).unwrap();
        let mut shape = Shape::new(log_t as u32, 1, Vec::new());
        let schedule = canonical(&layout);
        let declaration = NativesDeclaration::new(&mut shape, schedule, &sheet, 0..=0).unwrap();
        assert!(bits(&layout) != 0);
        // The prologue, each round's draw and the epilogue; each round's grind,
        // which absorbs its wire; setup, the rounds, point, columns and one copy.
        let nodes = GraphNodes {
            interpreter: log_t + 2,
            grind: log_t,
            native: log_t + 4 + log_t.min(12),
        };
        assert_eq!(declaration.graph_nodes(), nodes, "log_t {log_t}");
        // Each fused grind starts at its round's wire absorb.
        for span in
            (declaration.lowered.spans.iter()).filter(|s| matches!(s.step, Lowered::Grind(_)))
        {
            let first = declaration.plan.lowered().ops()[span.ops.start as usize];
            assert!(matches!(first, Op::AbsorbRound { .. }), "log_t {log_t}");
            assert_eq!(span.ops.len(), 2, "log_t {log_t}");
        }
    }
    let layout = NativesLayout::new(&Layout::new(20, 20, 0).unwrap(), 26).unwrap();
    let mut shape = Shape::new(26, 1, Vec::new());
    let declaration = NativesDeclaration::new(
        &mut shape,
        canonical(&layout),
        &Layout::new(20, 20, 0).unwrap(),
        0..=0,
    )
    .unwrap();
    let total = declaration.graph_nodes().total();
    assert_eq!(total, 28 + 26 + 42);
    assert!(total < 100, "{total} kernel nodes at T26");
}

// keep: (e) a declaration uploads only its own relations' constants and rows: another layout's same-size constants and a short trace are refused
#[test]
fn declaration_refuses_foreign_relations_and_rows() {
    let ours = Synthetic::new(4, (19, 20), 10);
    let theirs = Synthetic::new(4, (20, 20), 12);
    let mut shape = Shape::new(4, 1, Vec::new());
    let declaration =
        NativesDeclaration::new(&mut shape, ours.schedule(), &ours.layout, 0..=0).unwrap();
    let layout = declaration.plan().layout();
    let foreign = NativesLayout::new(&theirs.layout, 4).unwrap();
    assert_eq!(foreign.fields(), layout.fields(), "the same table length");
    assert_eq!(foreign.degree(), layout.degree(), "the same schedule");
    assert!(constants(&foreign, &theirs.inputs()).is_ok());
    let [rows, consts] = declaration.contents(&ours.inputs(), &ours.rows).unwrap();
    assert_eq!(rows, row_fields(&ours.rows));
    assert_eq!(consts, constants(layout, &ours.inputs()).unwrap());
    assert!(declaration.contents(&theirs.inputs(), &ours.rows).is_err());
    // Row provenance is the caller's: another trace's rows of the same length
    // pass, and their own bytes are packed.
    assert_eq!(theirs.rows.len(), ours.rows.len());
    assert_ne!(theirs.rows, ours.rows);
    let [foreign_rows, _] = declaration.contents(&ours.inputs(), &theirs.rows).unwrap();
    assert_eq!(foreign_rows, row_fields(&theirs.rows));
    assert_ne!(foreign_rows, rows);
    assert!(declaration
        .contents(&ours.inputs(), &ours.rows[1..])
        .is_err());
    let short = Synthetic::new(3, (19, 20), 10);
    assert!(declaration.contents(&short.inputs(), &ours.rows).is_err());
}

// keep: (e) an increment link or bridge present in only some of the relation, its challenges and its claims is refused, not dropped
#[test]
fn constants_refuse_inconsistent_optional_terms() {
    let synthetic = Synthetic::new(3, (20, 20), 11);
    let layout = NativesLayout::new(&synthetic.layout, 3).unwrap();
    assert!(synthetic.batch.bits_reduction.is_linked());
    assert!(synthetic.batch.bits_reduction.is_bridged());
    assert!(constants(&layout, &synthetic.inputs()).is_ok());
    let (claims, challenges) = (
        &synthetic.claims.bits_reduction,
        &synthetic.challenges.bits_reduction,
    );
    let claims = [
        BitsReductionInputClaims {
            inc_link: None,
            ..claims.clone()
        },
        BitsReductionInputClaims {
            bridge: None,
            ..claims.clone()
        },
    ];
    for (k, claims) in claims.iter().enumerate() {
        let mut inputs = synthetic.inputs();
        inputs.bits_claims = claims;
        assert!(constants(&layout, &inputs).is_err(), "claims {k}");
        assert!(NativesHost::new(&layout, &inputs, &synthetic.rows).is_err());
    }
    let mut unlinked = challenges.clone();
    unlinked.inc_link = None;
    let mut unbridged = challenges.clone();
    unbridged.bridge = None;
    for (k, challenges) in [unlinked, unbridged].iter().enumerate() {
        let mut inputs = synthetic.inputs();
        inputs.bits_challenges = challenges;
        assert!(constants(&layout, &inputs).is_err(), "challenges {k}");
    }
}

// keep: (e) standalone layouts exceeding the factor limit are refused and the small-trace bank floor fits the budget
#[test]
fn bank_budget_refuses_extreme_layouts() {
    for (sizes, bytes) in [((20, 20), 92), ((8, 30), 88), ((20, 24), 96)] {
        let sheet = Layout::new(sizes.0, sizes.1, 0).unwrap();
        let layout = NativesLayout::new(&sheet, 26).unwrap();
        assert_eq!(layout.bank_bytes_per_cycle(), bytes, "{sizes:?}");
        assert_eq!(layout.bank_bytes(), bytes << 26, "{sizes:?}");
    }
    // Both banks have a two-field stride floor in the four-round path.
    let sheet = Layout::new(20, 20, 0).unwrap();
    for (log_t, bytes) in (1..=6).zip([1_920, 1_920, 1_920, 1_920, 92 << 5, 92 << 6]) {
        let layout = NativesLayout::new(&sheet, log_t).unwrap();
        let fields: usize = layout.bank_fields().iter().sum();
        assert_eq!(
            layout.bank_bytes(),
            fields * size_of::<F128>(),
            "log_t {log_t}"
        );
        assert_eq!(layout.bank_bytes(), bytes, "log_t {log_t}");
        assert_eq!(layout.bank_bytes_per_cycle(), 92, "log_t {log_t}");
        let cycles = 1 << log_t.max(BANK_FLOOR_BITS);
        assert!(layout.bank_bytes() <= layout.bank_bytes_per_cycle() * cycles);
        assert!(layout.bank_bytes() <= BANK_BYTES_PER_CYCLE * cycles);
    }
    let schedule = Synthetic::new(4, (20, 20), 12).schedule();
    for sizes in [(24, 31), (24, 32)] {
        let sheet = Layout::new(sizes.0, sizes.1, 0).unwrap();
        assert!(NativesLayout::new(&sheet, 26).is_err(), "{sizes:?}");
        let mut shape = Shape::new(4, 1, Vec::new());
        assert!(NativesDeclaration::new(&mut shape, schedule.clone(), &sheet, 0..=0).is_err());
    }
}

/// The CPU backend, except that `runner` proves the native `reduce.cycles`
/// batch as a device backend would: after the prelude, from the native
/// transcript, returning the wire. It counts the batches.
struct Tap(Runner, Cell<usize>);

impl ProvingBackend for Tap {
    type Oracle<S: BitsCommitmentProver> = S::DispatchState;
    type Resident = ();

    fn from_host_state<S: BitsCommitmentProver>(state: S::DispatchState) -> S::DispatchState {
        state
    }

    fn host_state<S: BitsCommitmentProver>(
        state: S::DispatchState,
    ) -> Result<S::DispatchState, S::DispatchState> {
        Ok(state)
    }

    fn reduce_cycles_stream<S: BitsCommitmentScheme, T: PreparedTranscript, D: DigitWord>(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        (transcript, wire): (&mut T, &mut Wire),
        inputs: ReduceCyclesInputs<'_>,
        families: impl FnOnce(&mut T) -> Result<Vec<TensorClaim>, BinaryJoltProverError>,
        host: impl FnOnce(
            Vec<TensorClaim>,
            &mut T,
            &mut CpuKernels<'_, D>,
        ) -> Result<(), BinaryJoltProverError>,
    ) -> Result<(BitsColumns, ReduceCyclesBatchOutput), BinaryJoltProverError> {
        let upstream = from_upstream(
            checked,
            inputs.router_slots,
            inputs.router_cycles,
            inputs.memory_read,
            inputs.memory_value,
            inputs.memory_bytecode,
        )?
        .with_bridge(inputs.bridge);
        let family_claims = families(transcript)?;
        let challenges =
            (upstream.batch.draw_challenges(transcript)).map_err(BinaryJoltVerifierError::from)?;
        host(family_claims, transcript, kernels)?;
        let relations = (&upstream.batch, &upstream.claims, &challenges);
        let rows = inputs.witness.bits().unwrap();
        let native = transcript.integer_prover_transcript();
        let (proof, point) = (self.0)(
            checked.log_T(),
            checked.layout(),
            relations,
            rows,
            native,
            wire,
        );
        self.1.set(self.1.get() + 1);
        Ok((proof.values, ReduceCyclesBatchOutput { point }))
    }
}

/// Proves and verifies `statement` through `proving`, returning the proof's bytes.
fn prove(
    preprocessing: &ProverPreprocessing<WhirBits>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
    proving: &impl ProvingBackend,
) -> Vec<u8> {
    let backend = BinaryJoltBackend::optimized();
    let proof = prove_admitted_in(
        preprocessing,
        statement,
        witness,
        None,
        &backend,
        proving,
        &ParameterSet::default(),
        SourcePreparation::Cpu,
        |_| {},
    )
    .unwrap();
    let verifier = preprocessing.verifier();
    verify_proof(VerifyRequest::bytes(
        verifier,
        statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
    proof
}

/// Requires `runner`'s proof bytes to equal the CPU's in each configuration:
/// RV64I, RV64IM and mask 63, which also proves under Keccak256 and Sha3-256
/// descriptors.
pub(super) fn matches_cpu(runner: Runner) {
    let (rv64i, m) = (Configuration::RV64I, Configuration::RV64I.with(Addon::M));
    let mask = Configuration::from_mask(63).unwrap();
    for configuration in [rv64i, m, mask] {
        let program = Program::CountingLoop;
        let (statement, preprocessing, witness, _) = program_words_fixture_with_facts(
            program,
            7,
            program.words(),
            3,
            ProgramMode::Committed,
            configuration,
        );
        let check = |preprocessing: &ProverPreprocessing<WhirBits>| {
            let cpu = prove(preprocessing, &statement, &witness, &CpuBackend);
            let tap = Tap(runner, Cell::new(0));
            let folded = prove(preprocessing, &statement, &witness, &tap);
            assert_eq!(tap.1.get(), 1, "one native batch");
            assert!(
                folded == cpu,
                "{configuration:?}: proof bytes differ from the CPU's"
            );
        };
        check(&preprocessing);
        for suite in HashSuite::ALL.into_iter().filter(|_| configuration == mask) {
            let r = rows::fixture_for(configuration, 2, suite).unwrap();
            let machine = MachineConfig {
                program: ProgramMode::Committed,
                isa: Isa::default(),
            };
            let descriptor = ProverPreprocessing::new_descriptor(
                preprocessing.bytecode().clone(),
                preprocessing.image(),
                machine,
                (),
                r.digest(),
                &Admission::admit(DescriptorPolicy::experimental(), &r.encode()).unwrap(),
                preprocessing.program().metadata().entry_pc,
            );
            check(&descriptor.unwrap());
        }
    }
}

// keep: (a) the folded natives, run as a device backend runs them, prove each configuration with the CPU's bytes
#[test]
fn folded_natives_prove_with_cpu_bytes() {
    matches_cpu(prove_natives);
}
