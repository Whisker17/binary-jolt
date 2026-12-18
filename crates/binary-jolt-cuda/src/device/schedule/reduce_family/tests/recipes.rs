use super::*;

fn mixed() -> Case {
    let rows = table_rows(11, 1);
    let mut fixed = read(
        rect(0, 0, 7, 12),
        vec![
            Window::Table(fields(1, 16)),
            Window::Eq(vec![F128::zero(), F128::one(), F128::zero(), F128::one()]),
            Window::Eq(fields(2, 11)),
        ],
    );
    fixed.omitted = vec![32, 47];
    let large = read(
        rect(0, 0, 6, 11),
        vec![
            Window::Table(fields(3, 64)),
            Window::AffineEq {
                point: fields(4, 10),
                constant: field(5),
            },
            Window::Eq(fields(6, 1)),
        ],
    );
    let singleton = read(rect(16, 37, 4, 0), vec![Window::Table(fields(7, 16))]);
    let mut claims = claims(vec![fixed, large, singleton], &rows);
    let cancel = read(rect(64, 16, 6, 2), vec![Window::Table(fields(8, 256))]);
    let zero = read(
        rect(128, 0, 6, 0),
        vec![Window::Table(vec![F128::zero(); 64])],
    );
    claims.push(TensorClaim {
        reads: vec![cancel.clone(), cancel, zero],
        value: F128::zero(),
    });
    let member = FamilyMember::draw(claims, 11, 1, 1, &mut tape()).unwrap();
    batch(11, rows, member)
}

fn cases() -> impl Iterator<Item = (Case, FamilyProgram)> {
    [
        (mixed(), false),
        (placement_case(10, 1, 1 << 10), true),
        (case(13, 1, 11), false),
    ]
    .into_iter()
    .map(|(case, advised)| {
        let program = recipe_program(&case, advised);
        if case.log_t == 11 {
            let banks = program.banks();
            assert!(banks.iter().any(|bank| bank.slot_bits == 10));
            assert!(banks.iter().any(|bank| bank.log_rows == 0));
            assert!(banks.iter().filter(|bank| bank.source == 0).count() >= 3);
            assert!(program.consts().len() < 64 << 10);
        }
        (case, program)
    })
}

// keep: (c) cancellation, omitted columns and sheet selectors preserve every round and draw
#[test]
fn family_recipes_match_dense_rounds() {
    for (case, program) in cases() {
        let runs = runs_with_program(case, program);
        assert_eq!(runs.device, runs.host);
    }
}

// keep: (d) device bank construction preserves the CPU receipt on factored and full M banks
#[cfg(feature = "cuda")]
#[test]
#[ignore = "device suite: requires CUDA device 0"]
fn device_family_recipes_match_dense_rounds() {
    session::parity().unwrap();
    for (case, program) in cases() {
        device::device_matches_program(&case, &program);
    }
}

// keep: (d) consecutive admitted M proofs verify with identical bytes and no CPU reduction
#[cfg(not(feature = "cuda"))]
#[test]
fn repeated_family_session_matches_cpu() {
    session::parity().unwrap();
}

// keep: (c) a second draw reuses only the immutable geometry and rechecks the row extent
#[test]
fn family_plan_reuses_jobs_across_draws() {
    let mut shape = Shape::new(7, 2, Vec::new());
    let tables = FamilyDeclaration::new(
        &mut shape,
        FamilyCapacity {
            job_fields: 1 << 16,
            const_fields: 1 << 16,
            work_fields: 1 << 16,
        },
        0..=0,
    )
    .unwrap();
    let plan = |seed| {
        let case = case(7, 1, seed);
        let prover = FamilyProver::new_shared(&case.member, case.rows.into(), false).unwrap();
        let Some(HostedDeviceSpec::FamilyReduction(spec)) = prover.device_spec() else {
            unreachable!()
        };
        let (member, recipes) = spec.recipes().unwrap();
        let program = tables.program(member, recipes, 512).unwrap();
        assert!(tables.program(member, recipes, 511).is_none());
        program
    };
    let (first, second) = (plan(91), plan(92));
    assert!(Arc::ptr_eq(&first.jobs, &second.jobs));
    assert_ne!(first.consts(), second.consts());
}

// keep: (b) packed reads can outgrow a singleton bank even when its cached jobs fit
#[test]
fn packed_recipe_capacity_controls_admission() {
    let rows: Arc<[BitsRow]> = table_rows(8, 0).into();
    let singleton = |seed| read(rect(0, 0, 6, 0), vec![Window::Table(fields(seed, 64))]);
    let prover = |reads| {
        let member = FamilyMember::draw(claims(reads, &rows), 8, 0, 0, &mut tape()).unwrap();
        FamilyProver::new_shared(&member, Arc::clone(&rows), false).unwrap()
    };
    let five = prover((1..=5).map(singleton).collect());
    let Some(HostedDeviceSpec::FamilyReduction(spec)) = five.device_spec() else {
        unreachable!()
    };
    let program = FamilyProgram::new(&spec, 8).unwrap();
    let exact = FamilyCapacity::for_program(&program);
    assert_eq!(
        (
            program.dense_fields,
            exact.job_fields,
            program.consts().len()
        ),
        (72, 272, 349)
    );
    assert_eq!(exact.const_fields, 77);
    let shape = |const_fields, job_fields| {
        let mut shape = Shape::new(8, 1, Vec::new());
        shape
            .reduce_cycles(
                &Layout::new(6, 6, 0).unwrap(),
                Some(FamilyCapacity {
                    job_fields,
                    const_fields,
                    ..exact
                }),
            )
            .unwrap();
        shape
    };
    let dense = shape(72, 272);
    assert!(dense.admits_reduce_family(&rows, &prover(vec![singleton(1)])));
    assert!(!dense.admits_reduce_family(&rows, &five));
    assert!(!shape(76, 272).admits_reduce_family(&rows, &five));
    let full = shape(77, 272);
    assert!(full.admits_reduce_family(&rows, &five));
    let (tables, admitted) = full.admitted_reduce_family(&rows, &five).unwrap();
    assert_eq!(admitted.consts(), program.consts());
    assert!(tables.admits(&admitted, rows.len() * 2));
    let extra_jobs = shape(72, 277);
    let (other, _) = extra_jobs.admitted_reduce_family(&rows, &five).unwrap();
    assert!(other.admits(&admitted, rows.len() * 2));
    #[cfg(not(feature = "cuda"))]
    {
        use crate::device::Device;
        let device = Device::emulated(&full).unwrap();
        let ctx = device.begin().unwrap();
        let (prepared, _) = tables.prepare(&ctx, &admitted, None).unwrap();
        assert_eq!(prepared.program().consts().len(), 349);
    }

    let mut cancelled = singleton(6);
    cancelled.rect.row = 1;
    let mut claim = claims(vec![singleton(1)], &rows).remove(0);
    claim.reads.extend([cancelled.clone(), cancelled]);
    let member = FamilyMember::draw(vec![claim], 8, 0, 0, &mut tape()).unwrap();
    let two = FamilyProver::new_shared(&member, Arc::clone(&rows), false).unwrap();
    assert!(!full.admits_reduce_family(&rows, &two));
}
