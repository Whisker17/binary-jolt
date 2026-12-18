use super::guest::{self, Guest};
use crate::device::replay::{fragment::*, ReplayError};
use binary_jolt_arith::family::binary::{CarrylessRecord, GfRecord};
use binary_jolt_arith::family::capacity::RecordType;
use binary_jolt_arith::{Addon, BitsBuilder, Configuration, CycleFacts, FamilyKind, Layout};
use binary_jolt_isa::gf128_product;
use binary_jolt_prover::family::FamilyCallCounts;
use binary_jolt_prover::prover::family_commitment;
use binary_jolt_prover::stages::link::binary::BinaryRecordTable;
use binary_jolt_prover::test_programs::asm;
use binary_jolt_verifier::statement::{CheckedInputs, FamilyDescriptor};
use binary_jolt_verifier::{
    hash_suite::HashSuite, key::FamilyEntry, program::ProgramMode, stages::link::binary::shapes,
};

fn host(source: &Source, limit: u64) -> Result<Output, ReplayError> {
    unsafe extern "C" {
        fn binary_jolt_fragment_host(input: *const Execution);
    }
    let mut out = Banks::reserve(source.shape, |n| Ok(vec![0u64; n]), |n| Ok(vec![0u32; n]))?;
    let mut failure = 0u32;
    let input = Addresses {
        points: source.points.as_ptr() as u64,
        decoded: source.decoded.as_ptr() as u64,
        text_rows: source.text_rows.as_ptr() as u64,
        tape: source.tape.as_ptr() as u64,
        failure: (&raw mut failure) as u64,
    };
    let mut args = out
        .addresses(|b| Ok(b.as_mut_ptr() as u64), |b| Ok(b.as_mut_ptr() as u64))?
        .bind(source, input);
    args.ranks.limit = limit;
    // SAFETY: checked source extents and disjoint output banks outlive this call.
    unsafe { binary_jolt_fragment_host(&raw const args) };
    check_status(failure)?;
    if !source.shape.occupied() {
        return Ok((out, Vec::new()));
    }
    let mut bits = vec![0; source.plan.output_words()];
    source.plan.place_host(
        out.replay(&source.modes, out.indices.as_slice(), Vec::as_slice),
        &mut bits,
    )?;
    Ok((out, bits))
}

// keep: (a) the last converted checkpoint requires the full aligned lease
#[test]
fn checkpoint_capacity_includes_both_endpoints() {
    let mut shape = Shape {
        origin: 0,
        rows: 1 << 26,
        cycles: 1 << 26,
        lanes: MAX_POINTS - 1,
        live: [1, 0],
    };
    assert!(shape.validate().is_ok());
    assert_eq!(shape.blocks(), 257);
    assert_eq!(shape.phases().count(), 5);
    shape.live = [0, 0];
    let banks = Banks::reserve(shape, Ok, Ok).unwrap();
    assert_eq!(
        [
            banks.bases,
            banks.heads,
            banks.sums,
            banks.directory,
            banks.compact,
            banks.delta
        ],
        [0; 6]
    );
    assert_eq!(shape.phases(), 3..=3);
    shape.lanes += 1;
    assert!(matches!(shape.validate(), Err(ReplayError::LaunchGeometry)));
}

// keep: (b) empty replay must reject overlapping output ranges before any lane writes
#[test]
fn empty_cut_rejects_reversed_boundaries() {
    let shape = Shape {
        origin: 0,
        rows: 3,
        cycles: 4,
        lanes: 3,
        live: [0, 0],
    };
    let mut points = [[0u64; POINT_WORDS]; 4];
    for (i, point) in points.iter_mut().enumerate() {
        point[33] = i as u64;
    }
    shape.check_partition(points.as_flattened()).unwrap();
    points.swap(1, 2);
    assert!(matches!(
        shape.check_partition(points.as_flattened()),
        Err(ReplayError::LaunchGeometry)
    ));
}

// keep: (c) each T26 timing control must loop to its starting register state
#[test]
fn timing_panels_close_one_lane() {
    for calls in [[1, 0], [1, 1], [512, 0], [512, 256], [64, 959]] {
        let mut source = Source::panel(calls, 0).unwrap();
        assert_eq!(source.floors, [if calls == [1, 0] { 3 } else { 0 }, 0]);
        let (out, _) = host(&source, LANE_ROWS).unwrap();
        assert_eq!(out.words[4][1023], 0x1000);
        assert_eq!(out.delta, vec![0; calls[0]]);
        assert_eq!(
            &out.summaries[4..],
            &[0x1000, 1024, 7, calls[0] as u64 | ((calls[1] as u64) << 32)]
        );
        source.tape[1] ^= 1;
        assert!(matches!(
            host(&source, LANE_ROWS),
            Err(ReplayError::KernelFlags { .. })
        ));
    }
}

fn seam(first: usize, gf: bool, cl: bool) -> (Source, FamilyDescriptor) {
    let config = Configuration::RV64I.with(Addon::Xgf128).with(Addon::Zbc);
    let layout = Layout::new_with_configuration(11, 8, 0, config).unwrap();
    let sizes = [2 * u8::from(gf), u8::from(cl)];
    let families = FamilyDescriptor::new(&layout, 11, &FamilyEntry::of(config), &sizes).unwrap();
    let mut raw = vec![asm::addi(0, 0, 0); first + 7];
    raw[0] = asm::ld(10, 0, 0);
    raw[first - 2] = asm::bne(13, 0, 12);
    raw[first - 1] = guest::gf_word(0, 2, 2, 4);
    raw[first] = raw[first - 1];
    raw[first + 1] = asm::addi(11, 3, 0);
    raw[first + 2] = asm::bne(14, 0, 8);
    raw[first + 3] = 0x0a41_1333;
    raw[first + 4] = asm::ld(12, 0, 0);
    raw[first + 5] = 0x0a41_9033; // clmul x0, x3, x4 retains its reads but has no record.
    let rows = raw.len() - 2 * usize::from(!gf) - usize::from(!cl);
    raw.push(asm::jolt_success());
    let mut points = Vec::new();
    let split = (first - usize::from(!gf), first + usize::from(!gf));
    for (i, (cycle, index)) in [(0, 0), split, (rows, raw.len() - 1)]
        .into_iter()
        .enumerate()
    {
        let mut x = [0; POINT_WORDS];
        x[1] = 3 << (i * usize::from(gf));
        x[2] = 1 << (i * usize::from(gf));
        x[3] = 2;
        x[12] = 2 * u64::from(!gf);
        x[13] = u64::from(!cl);
        if i > 0 {
            x[9] = 7;
        }
        if i == 2 {
            x[5] = 2 * x[1] * u64::from(cl);
            x[10] = x[2];
            x[11] = 7;
        }
        x[31] = 19;
        x[32..].copy_from_slice(&[
            0x1000 + 4 * index as u64,
            1009 + cycle as u64,
            6 + i as u64,
            7,
            5,
            8,
            u64::from(gf && i < 2),
            u64::from(cl && i == 1),
        ]);
        points.extend(x);
    }
    let source = Source::checked(
        Input {
            shape: Shape {
                origin: 1009,
                rows,
                cycles: 2048,
                lanes: 2,
                live: sizes.map(usize::from),
            },
            points,
            raw: &raw,
            dense: false,
            entry: 0x1000,
            tape_start: 6,
            tape: vec![7, 7],
            floors: [0, 0],
        },
        &families,
    )
    .unwrap();
    (source, families)
}

type Output = (Banks<Vec<u64>, Vec<u32>>, Vec<u64>);

fn serial(first: usize, source: &Source, families: &FamilyDescriptor, (out, bits): Output) {
    let builder = BitsBuilder::new(families.layout(), &source.bytecode).unwrap();
    let (mut address, mut ft1, mut ft2) = (0, 0, 0);
    let gf = families
        .binary()
        .first()
        .is_some_and(|entry| entry.kind == FamilyKind::GfMultiply.code());
    let cl = families.binary().len() > usize::from(gf);
    let mut pairs = Vec::new();
    let mut calls = Vec::new();
    let mut directory = vec![0u64; 128];
    let (mut lo, mut hi) = (3u64, 1u64);
    let mut index = 0;
    let mut cycle = 0;
    while index < first + 7 {
        let mut next = index + 1;
        let [r, s, d, inc] = if index == 0 || index == first + 4 {
            [0, 0, 0, 7]
        } else if index == first - 2 {
            next += 2 * usize::from(!gf);
            [2 * u64::from(!gf), 0, 0, 0]
        } else if index == first - 1 || index == first {
            let left = u128::from(lo) | (u128::from(hi) << 64);
            let product = gf128_product(left, 2);
            let pair = GfRecord::from_product(cycle as u64, 0, [left, 2], hi, product).unwrap();
            directory[2 * (cycle / 32)] |= 1 << (cycle % 32);
            let old = lo;
            lo = product as u64;
            hi = (product >> 64) as u64;
            pairs.push(pair);
            [old, 2, old, old ^ lo]
        } else if index == first + 1 {
            [hi, 0, 0, hi]
        } else if index == first + 2 {
            next += usize::from(!cl);
            [u64::from(!cl), 0, 0, 0]
        } else if index == first + 3 {
            let call = CarrylessRecord::new(cycle as u64, 0, lo, 2).unwrap();
            directory[2 * (cycle / 32)] |= 1 << (32 + cycle % 32);
            calls.push(call);
            [lo, 2, 0, lo << 1]
        } else if index == first + 5 {
            [hi, 2, 0, 0]
        } else {
            [0; 4]
        };
        assert_eq!(out.indices[cycle], index as u32);
        assert_eq!(
            out.words.each_ref().map(|w| w[cycle]),
            [r, s, d, 7, 0x1000 + 4 * next as u64, inc, address, ft2],
            "row {}",
            1009 + cycle
        );
        let facts = CycleFacts {
            bytecode_index: index as u32,
            rs1_value: r,
            rs2_value: s,
            rd_pre_value: d,
            rd_post_value: d ^ inc,
            ..CycleFacts::default()
        };
        let (row, parts) = builder.bits_row_with_parts(&facts, 0).unwrap();
        assert_eq!(out.original[4 * cycle..4 * (cycle + 1)], row);
        address = (parts.ram_index << 3) ^ u64::from(parts.pos & 7);
        (ft2, ft1) = (ft1, source.bytecode.rows()[index].fall_through_pc);
        index = next;
        cycle += 1;
    }
    let mut base = 0;
    for tile in directory.as_chunks_mut::<2>().0 {
        tile[1] = base;
        base += u64::from((tile[0] as u32).count_ones())
            + (u64::from((tile[0] >> 32).count_ones()) << 32);
    }
    if !gf && !cl {
        assert!(out.directory.is_empty() && out.bases.is_empty() && bits.is_empty());
        return;
    }
    assert_eq!(out.directory, directory);
    assert_eq!(out.bases, [0, u64::from(gf)]);
    if gf {
        assert_eq!(out.delta, [3, 6]);
        assert_eq!(out.compact, [1, 2, 0, 0, 1, 2, 6, 12, 2, 4]);
    }
    let mut expected = vec![[0; 4]; bits.len() / 4];
    for (shape, family) in shapes(families).unwrap().iter().zip(families.binary()) {
        let table = if shape.is_gf() {
            BinaryRecordTable::gf(&pairs, shape)
        } else {
            BinaryRecordTable::carryless(&calls, shape)
        }
        .unwrap();
        table.write(&mut expected, shape, &family.rects).unwrap();
    }
    assert_eq!(bits, expected.as_flattened());
}

fn memory(run: &impl Fn(&Source, u64) -> Result<Output, ReplayError>) {
    let config = Configuration::RV64I.with(Addon::Xgf128);
    let layout = Layout::new_with_configuration(8, 8, 0, config).unwrap();
    let families = FamilyDescriptor::new(&layout, 8, &FamilyEntry::of(config), &[0]).unwrap();
    for (load, store) in [(8, 8), (1, 8), (8, 1)] {
        let mut points = vec![0; 2 * POINT_WORDS];
        points[32] = 0x1000;
        // A truncated access to a zero tape would otherwise match the exit state.
        let value = if (load, store) == (8, 8) { 7 } else { 0 };
        points[POINT_WORDS + 9] = value;
        points[POINT_WORDS + 32..POINT_WORDS + 35].copy_from_slice(&[0x1008, 2, 2]);
        let source = Source::checked(
            Input {
                shape: Shape {
                    origin: 0,
                    rows: 2,
                    cycles: 256,
                    lanes: 1,
                    live: [0, 0],
                },
                points,
                raw: &[
                    asm::ld(10, 0, load),
                    asm::sd(0, 10, store),
                    asm::jolt_success(),
                ],
                entry: 0x1000,
                tape_start: 0,
                tape: vec![value; 2],
                floors: [0, 0],
                dense: false,
            },
            &families,
        )
        .unwrap();
        let result = run(&source, LANE_ROWS);
        if (load, store) == (8, 8) {
            let (out, _) = result.unwrap();
            assert_eq!(&out.ram[..2], &[1, (1 << 63) | 1]);
            assert_eq!(out.words[6][1], 8);
            assert_eq!(out.original[0], 7);
        } else {
            assert!(matches!(result, Err(ReplayError::KernelFlags { .. })));
        }
    }
}

fn capacity(run: &impl Fn(&Source, u64) -> Result<Output, ReplayError>) {
    let lanes = MAX_POINTS - 1;
    let config = Configuration::RV64I.with(Addon::Xgf128).with(Addon::Zbc);
    let layout = Layout::new_with_configuration(8, 8, 0, config).unwrap();
    let families = FamilyDescriptor::new(&layout, 17, &FamilyEntry::of(config), &[16, 16]).unwrap();
    let mut points = Vec::with_capacity(MAX_POINTS * POINT_WORDS);
    for i in 0..=lanes {
        let mut x = [0; POINT_WORDS];
        x[1..8].copy_from_slice(&[3, 0, 1, 0, 3, 0, 3]);
        x[32] = 0x1000 + 4 * (i % 3) as u64;
        x[33] = i as u64;
        x[38] = u64::from(i < lanes && i % 3 == 0);
        x[39] = u64::from(i % 3 == 1);
        points.extend(x);
    }
    let mut source = Source::checked(
        Input {
            shape: Shape {
                origin: 0,
                rows: lanes,
                cycles: 1 << 17,
                lanes,
                live: [lanes / 3; 2],
            },
            points,
            raw: &[guest::gf_word(0, 6, 2, 4), 0x0a41_1433, asm::jal(0, -8)],
            entry: 0x1000,
            tape_start: 0,
            tape: vec![],
            dense: false,
            floors: [0, 0],
        },
        &families,
    )
    .unwrap();
    let (out, _) = run(&source, LANE_ROWS).unwrap();
    for i in 0..=lanes {
        let rank = i.div_ceil(3) | (((i + 1) / 3) << 32);
        assert_eq!(out.summaries[i * 4 + 3], rank as u64);
        if i < lanes {
            assert_eq!(out.bases[i], rank as u64);
        }
    }
    source.points[lanes * POINT_WORDS + 32] += 4;
    assert!(matches!(
        run(&source, LANE_ROWS),
        Err(ReplayError::KernelFlags { flags: 8 })
    ));
}

// keep: (b) two full checkpoint cuts must reach the exit check under the same reservation
#[cfg(not(feature = "cuda"))]
#[test]
fn capacity_reclaims_buffers_before_corrupt_exit() {
    use crate::device::{ProofContext, Shape as SessionShape};
    use std::cell::OnceCell;

    let context = OnceCell::new();
    capacity(&|source, limit| {
        let ctx = context.get_or_init(|| {
            let mut shape = SessionShape::new(12, 1, Vec::new());
            shape.adoption::<u64>(source.points.len(), 0..=1).unwrap();
            shape.adoption::<u32>(source.shape.cycles, 0..=1).unwrap();
            let _ = Banks::reserve(
                source.shape,
                |n| {
                    shape.adoption::<u64>(n, 0..=1).unwrap();
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
            ProofContext::unsubmitted(&shape).unwrap()
        });
        let _points = ctx.reserve_adoption::<u64>(source.points.len()).unwrap();
        let _banks = Banks::reserve(
            source.shape,
            |n| Ok(ctx.reserve_adoption::<u64>(n).unwrap()),
            |n| Ok(ctx.reserve_adoption::<u32>(n).unwrap()),
        )?;
        host(source, limit)
    });
}

fn boundaries(run: impl Fn(&Source, u64) -> Result<Output, ReplayError>) {
    memory(&run);
    capacity(&run);
    for (gf, cl) in [(false, false), (true, false), (false, true), (true, true)] {
        let (source, families) = seam(15, gf, cl);
        serial(15, &source, &families, run(&source, LANE_ROWS).unwrap());
    }
    let (mut source, _) = seam(15, true, true);
    for field in [0, 1, 2, 31, 32, 33, 34, 35, 36, 37, 38, 39] {
        source.points[POINT_WORDS + field] ^= 1;
        assert!(
            matches!(
                run(&source, LANE_ROWS),
                Err(ReplayError::KernelFlags { .. })
            ),
            "field {field}"
        );
        source.points[POINT_WORDS + field] ^= 1;
    }
    let successor = source.text_rows.len() - VIEW_WORDS;
    source.text_rows[successor + 7] = 0;
    assert!(matches!(
        run(&source, LANE_ROWS),
        Err(ReplayError::KernelFlags { .. })
    ));
    source.text_rows.truncate(successor);
    assert!(matches!(
        run(&source, LANE_ROWS),
        Err(ReplayError::KernelFlags { .. })
    ));
    let (long, families) = seam(1025, true, true);
    assert!(matches!(
        run(&long, LANE_ROWS),
        Err(ReplayError::KernelFlags { .. })
    ));
    serial(1025, &long, &families, run(&long, 1025).unwrap());
    assert!(matches!(
        run(&seam(1026, true, true).0, 1025),
        Err(ReplayError::KernelFlags { .. })
    ));
}

// keep: (e) proof-local masks must join across an unaligned seam without relaxing production lengths
#[test]
fn fragments_check_cursors_ranks_and_high_carry() {
    boundaries(host);
}

fn oracle(run: impl Fn(&Source, u64) -> Result<Output, ReplayError>) {
    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        for suite in HashSuite::ALL {
            for count in [1, 2, 3, 16, 31, 32, 33, 255, 256, 257] {
                let calls = guest::calls(count);
                let raw = guest::words(&calls);
                let cpu = Guest::run(&calls, mode, suite);
                let rebuilt = cpu.replay(&cpu.trace.facts).unwrap();
                assert_eq!(
                    rebuilt.cycle_words(0).unwrap().rs1_value,
                    cpu.trace.facts[0].rs1_value
                );
                let witness = cpu.witness();
                let (sizes, placed) = family_commitment(&cpu.pp, &cpu.statement, &witness).unwrap();
                // The call exponent alone cannot locate a segmented GF table.
                let records = FamilyCallCounts::of_witness(&witness)
                    .declare(
                        &Default::default(),
                        &Default::default(),
                        &[0; RecordType::STRADDLE_CLASSES],
                        &Default::default(),
                    )
                    .unwrap();
                let checked = CheckedInputs::of_record_header(
                    &cpu.pp,
                    &cpu.statement,
                    witness.trace_exponent().unwrap(),
                    cpu.trace.log_K_ram,
                    records,
                    cpu.trace.final_pc(),
                    false,
                )
                .unwrap();
                assert_eq!(checked.families().exponents(), sizes);
                let entry = checked.entry_pc();
                let n = cpu.trace.source_rows;
                let mut points = vec![0; 2 * POINT_WORDS];
                points[32] = entry;
                points[38] = count as u64;
                let end = &mut points[POINT_WORDS..];
                for (i, fact) in cpu.trace.facts[..n].iter().enumerate() {
                    let row = &cpu.pp.bytecode().rows()[fact.bytecode_index as usize];
                    if row.rd != 0 {
                        end[usize::from(row.rd) - 1] = fact.rd_post_value;
                    }
                    if let Some(pair) = cpu.trace.gf_pairs.iter().find(|p| p.cycle == i as u64) {
                        end[usize::from(row.rd)] = pair.rd_hi_post;
                    }
                }
                end[32] = entry + 4 * n as u64;
                end[33] = n as u64;
                let source = Source::checked(
                    Input {
                        shape: Shape {
                            origin: 0,
                            rows: n,
                            cycles: 1 << checked.log_T(),
                            lanes: 1,
                            live: [count, 0],
                        },
                        points,
                        raw: &raw,
                        dense: false,
                        entry,
                        tape_start: 0,
                        tape: vec![],
                        floors: [0, 0],
                    },
                    checked.families(),
                )
                .unwrap();
                let (out, bits) = run(&source, LANE_ROWS).unwrap();
                let (family, full) = placed.unwrap();
                let mut expected = vec![[0u64; 4]; full.len()];
                let shape = shapes(checked.families()).unwrap().remove(0);
                family.binary_tables()[0]
                    .write(&mut expected, &shape, &checked.families().binary()[0].rects)
                    .unwrap();
                assert_eq!(bits, expected.as_flattened());
                assert_eq!(&out.original[..4 * n], rebuilt.bits()[..n].as_flattened());
                for (i, f) in cpu.trace.facts[..n].iter().enumerate() {
                    assert_eq!(out.indices[i], f.bytecode_index);
                    assert_eq!(
                        out.words[7][i],
                        if i < 2 { 0 } else { entry + 4 * (i - 1) as u64 }
                    );
                    assert_eq!(
                        out.words.each_ref().map(|w| w[i])[..6],
                        [
                            f.rs1_value,
                            f.rs2_value,
                            f.rd_pre_value,
                            f.ram_pre_value,
                            f.next_pc,
                            f.rd_pre_value ^ f.rd_post_value
                        ],
                        "cycle {i}"
                    );
                }
                for (i, p) in cpu.trace.gf_pairs.iter().enumerate() {
                    assert_eq!(out.delta[i], p.rd_hi_pre ^ p.rd_hi_post);
                }
            }
        }
    }
}

// keep: (d) compact replay must write every CPU commitment cell for both registered suites and program modes
#[test]
fn g0_placements_match_each_registered_program() {
    oracle(host);
}

#[cfg(feature = "cuda")]
fn native(source: &Source, limit: u64) -> Result<Output, ReplayError> {
    use super::{addr, resident::scatter, Storage};
    unsafe extern "C" {
        fn binary_jolt_fragment_launch(
            ordinal: u32,
            stream: u64,
            input: *const Execution,
            phase: u32,
        ) -> i32;
    }
    let shape = source.shape;
    let mut sizes = vec![
        source.points.len(),
        source.decoded.len(),
        source.text_rows.len(),
        source.tape.len(),
        source.modes.len(),
        source.plan.recipe.len(),
        source.plan.output_words(),
        source.plan.class_offset_words(),
        2,
    ];
    let _ = Banks::reserve(
        shape,
        |n| {
            sizes.push(n);
            Ok(())
        },
        |_| Ok(()),
    )?;
    let storage = Storage::new(&sizes, shape.cycles);
    let status = storage.upload(&[0u32]);
    let input = Addresses {
        points: addr(&storage.upload(&source.points)),
        decoded: addr(&storage.upload(&source.decoded)),
        text_rows: addr(&storage.upload(&source.text_rows)),
        tape: addr(&storage.upload(&source.tape)),
        failure: addr(&status),
    };
    let mut out = Banks::reserve(
        shape,
        |n| Ok(storage.upload(&vec![0u64; n])),
        |n| Ok(storage.upload(&vec![0u32; n])),
    )?;
    let mut args = out
        .addresses(|b| Ok(addr(b)), |b| Ok(addr(b)))?
        .bind(source, input);
    args.ranks.limit = limit;
    for phase in shape.phases() {
        storage.launch("binary_jolt_fragment_launch", |stream| {
            // SAFETY: the checked partitions have disjoint outputs and remain leased until readback.
            unsafe {
                binary_jolt_fragment_launch(0, stream.addr() as u64, &raw const args, phase as u32)
            }
        });
    }
    let bits = if shape.occupied() {
        let modes = storage.upload(&source.modes);
        let bits = storage.upload(&vec![0u64; source.plan.output_words()]);
        let replay = out.replay(&modes, &out.indices, |b| b);
        check_status(scatter(
            &storage,
            &source.plan,
            replay,
            &bits,
            &status,
            1,
            false,
        )?)?;
        bits.to_host().unwrap()
    } else {
        check_status(status.to_host().unwrap()[0])?;
        Vec::new()
    };
    let banks = Banks {
        bases: out.bases.to_host().unwrap(),
        sums: out.sums.to_host().unwrap(),
        heads: out.heads.to_host().unwrap(),
        directory: out.directory.to_host().unwrap(),
        compact: out.compact.to_host().unwrap(),
        delta: out.delta.to_host().unwrap(),
        words: out.words.map(|table| table.to_host().unwrap()),
        indices: out.indices.to_host().unwrap(),
        ram: out.ram.to_host().unwrap(),
        original: out.original.to_host().unwrap(),
        summaries: out.summaries.to_host().unwrap(),
    };
    Ok((banks, bits))
}

// keep: (d) native rank, replay and placement must agree with the CPU on each seam and registered mode
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires native CUDA; selected by the native inventory"]
fn native_fragment_matches_cpu() {
    boundaries(native);
    oracle(native);
}
