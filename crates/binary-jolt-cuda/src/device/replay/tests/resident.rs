use crate::device::replay::{
    resident::{binary_modes, Plan, Replay},
    ReplayError,
};
use binary_jolt_arith::family::binary::{CarrylessRecord, GfRecord};
use binary_jolt_arith::{
    Addon, Bytecode, Configuration, Layout, LoweringInstruction, Mode, ROW_WORDS,
};
use binary_jolt_isa::gf128_product;
use binary_jolt_prover::stages::link::binary::BinaryRecordTable;
use binary_jolt_verifier::stages::link::binary::shapes;
use binary_jolt_verifier::{key::FamilyEntry, statement::FamilyDescriptor};

fn cases(mut run: impl FnMut(&Plan, Replay<'_>, &mut [u64], bool)) {
    let config = Configuration::RV64I.with(Addon::Xgf128).with(Addon::Zbc);
    let layout = Layout::new_with_configuration(8, 8, 0, config).unwrap();
    let entries = FamilyEntry::of(config);
    let source = [Mode::Gf(2), Mode::Cl(0), Mode::Cl(1), Mode::Cl(2)]
        .into_iter()
        .enumerate()
        .map(|(i, mode)| LoweringInstruction::Family {
            pc: 0x1000 + i as u64 * 4,
            mode,
            rd: 2,
            rs1: 2,
            rs2: 2,
        })
        .collect::<Vec<_>>();
    let program = Bytecode::preprocess_descriptors(&source, &layout).unwrap();
    let modes = binary_modes(&program).unwrap();
    let low = [0x8000_0000_0000_0003; 512];
    let high = 0x4000_0000_0000_0005;
    let operand = u128::from(low[0]) | (u128::from(high) << 64);
    let product = gf128_product(operand, operand);
    let pair = GfRecord::from_product(31, 2, [operand; 2], high, product).unwrap();
    let calls = [32, 255, 256]
        .into_iter()
        .enumerate()
        .map(|(i, cycle)| CarrylessRecord::new(cycle, i as u8, low[0], low[0]).unwrap())
        .collect::<Vec<_>>();
    let enlarged_cl = FamilyDescriptor::new(&layout, 9, &entries, &[0, 3]).unwrap();
    assert!(matches!(
        Plan::new(&enlarged_cl, [0, 1], [0, 3]),
        Err(ReplayError::LaunchGeometry)
    ));
    for [g, c] in [[0, 0], [1, 0], [0, 3], [1, 3]] {
        let sizes = [if g == 0 { 0 } else { 3 }, c as u8];
        let descriptor = FamilyDescriptor::new(&layout, 9, &entries, &sizes).unwrap();
        let plan = Plan::new(&descriptor, [g, c], [3, 0]).unwrap();
        assert!(Plan::new(&descriptor, [1 - g, c], [3, 0]).is_err());
        let mut digits = [modes.iter().position(|&m| m == 0).unwrap() as u32; 512];
        let mut directory = [0u64; 32];
        let mut inc = [0u64; 512];
        let compact = [high, high, high, product as u64, (product >> 64) as u64];
        let inc_hi = [pair.high_increment()];
        if g != 0 {
            digits[31] = program.index_of_pc(0x1000).unwrap() as u32;
            directory[0] = 1 << 31;
            inc[31] = product as u64;
            assert!(Plan::new(&descriptor, [g, c], [0, 0]).is_err());
            assert!(Plan::new(&descriptor, [5, c], [3, 0]).is_err());
        }
        for (i, cl) in calls[..c].iter().enumerate() {
            let cycle = cl.cycle as usize;
            digits[cycle] = program.index_of_pc(0x1004 + 4 * i as u64).unwrap() as u32;
            directory[2 * (cycle / 32)] |= 1 << (32 + cycle % 32);
            inc[cycle] = low[cycle]
                ^ CarrylessRecord::result_from_product(
                    i as u8,
                    gf128_product(u128::from(low[cycle]), u128::from(low[cycle])),
                )
                .unwrap();
        }
        let mut base = 0;
        for tile in directory.chunks_mut(2) {
            tile[1] = base;
            base += u64::from((tile[0] as u32).count_ones())
                + (u64::from((tile[0] >> 32).count_ones()) << 32);
        }
        let replay: Replay<'_> = Replay {
            directory: &directory,
            compact: &compact[..5 * g],
            inc_hi: &inc_hi[..g],
            lows: [&low; 3],
            inc: &inc,
            digits: &digits,
            modes: &modes,
        };
        let mut expected = vec![[u64::MAX; ROW_WORDS]; plan.output_words() / ROW_WORDS];
        let mut actual = expected.as_flattened().to_vec();
        for (shape, family) in shapes(&descriptor).unwrap().iter().zip(descriptor.binary()) {
            let table = if shape.is_gf() {
                BinaryRecordTable::gf(&[pair], shape)
            } else {
                BinaryRecordTable::carryless(&calls, shape)
            }
            .unwrap();
            table.write(&mut expected, shape, &family.rects).unwrap();
        }
        run(&plan, replay, &mut actual, true);
        assert_eq!(actual, expected.as_flattened());
        if g != 0 {
            let mut invalid = digits;
            invalid[31] += modes.len() as u32;
            run(
                &plan,
                Replay {
                    digits: &invalid,
                    ..replay
                },
                &mut actual,
                false,
            );
            run(
                &plan,
                Replay {
                    inc_hi: &[inc_hi[0] ^ 1],
                    ..replay
                },
                &mut actual,
                false,
            );
            assert!(plan
                .place_host(
                    Replay {
                        compact: &[],
                        ..replay
                    },
                    &mut actual
                )
                .is_err());
        }
        if c != 0 {
            let mut stale = directory;
            stale[3] ^= 1 << 32;
            run(
                &plan,
                Replay {
                    directory: &stale,
                    ..replay
                },
                &mut actual,
                false,
            );
        }
    }
}

// keep: (d) a single static key admits four occupancy states and a live singleton with three pads
#[test]
fn compact_records_preserve_holes_and_nonbinary_cells() {
    cases(|plan, replay, bits, valid| assert_eq!(plan.place_host(replay, bits).is_ok(), valid));
}

#[cfg(feature = "cuda")]
use super::{addr, Storage};
#[cfg(feature = "cuda")]
use crate::device::{launch::MAX_BLOCKS, replay::resident::Scatter, DeviceTable};

#[cfg(feature = "cuda")]
pub(super) fn scatter(
    storage: &Storage,
    plan: &Plan,
    replay: Replay<'_, DeviceTable<u64>, DeviceTable<u32>>,
    bits: &DeviceTable<u64>,
    status: &DeviceTable<u32>,
    generation: u64,
    audit: bool,
) -> Result<u32, ReplayError> {
    unsafe extern "C" {
        fn binary_jolt_launch_compact_scatter(
            ordinal: u32,
            stream: u64,
            args: *const Scatter,
            blocks: u32,
            phase: u32,
            audit: u32,
        ) -> i32;
    }
    let mut args = plan.bind(
        replay,
        DeviceTable::len,
        |table| Ok(addr(table)),
        |digits| Ok((digits.len(), addr(digits))),
        bits.len(),
    )?;
    if plan.recipe.is_empty() {
        return Ok(0);
    }
    let receipt = storage.upload(&[0u64; 2]);
    let class_offsets = storage.upload(&vec![0u64; plan.class_offset_words()]);
    args.recipe = addr(&storage.upload(&plan.recipe));
    args.bits = addr(bits);
    args.status = addr(status);
    args.receipt = addr(&receipt);
    args.class_offsets = addr(&class_offsets);
    args.generation = generation;
    let blocks = plan.cycles.div_ceil(128).min(MAX_BLOCKS as usize) as u32;
    assert!(!audit || blocks as usize * 4 <= bits.len());
    for phase in 0..4 {
        storage.launch("binary_jolt_launch_compact_scatter", |stream| {
            // SAFETY: bind checked every extent. Storage leases all tables through sealing.
            unsafe {
                binary_jolt_launch_compact_scatter(
                    0,
                    stream.addr() as u64,
                    &raw const args,
                    blocks,
                    phase,
                    u32::from(audit),
                )
            }
        });
    }
    let reply = receipt.to_host().unwrap();
    assert_eq!(reply[0], generation);
    u32::try_from(reply[1]).map_err(|_| ReplayError::LaunchGeometry)
}

// keep: (d) native placement and its audit receipt must agree on valid and malformed records
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires native CUDA; selected by the native inventory"]
fn native_compact_scatter_matches_cpu() {
    cases(|plan, replay, bits, valid| {
        for (generation, audit) in [(7, false), (8, true)] {
            if audit && plan.recipe.is_empty() {
                break;
            }
            let sizes = [
                replay.directory.len(),
                replay.compact.len(),
                replay.inc_hi.len(),
                replay.lows[0].len(),
                replay.lows[1].len(),
                replay.lows[2].len(),
                replay.inc.len(),
                replay.modes.len(),
                bits.len(),
                2,
                plan.class_offset_words(),
                plan.recipe.len(),
            ];
            let storage = Storage::new(&sizes, replay.digits.len());
            let copy = |v: &[u64]| storage.upload(v);
            let lows = replay.lows.map(copy);
            let source = Replay {
                directory: &copy(replay.directory),
                compact: &copy(replay.compact),
                inc_hi: &copy(replay.inc_hi),
                lows: lows.each_ref(),
                inc: &copy(replay.inc),
                digits: &storage.upload(replay.digits),
                modes: &copy(replay.modes),
            };
            let output = if audit {
                copy(&vec![u64::MAX; bits.len()])
            } else {
                copy(bits)
            };
            let status = storage.upload(&[0u32]);
            let flags =
                scatter(&storage, plan, source, &output, &status, generation, audit).unwrap();
            assert_eq!(flags == 0, valid);
            let result = output.to_host().unwrap();
            if audit {
                let (prefix, rest) = result.split_at(plan.cycles / 32);
                assert!(rest.iter().all(|&v| v == u64::MAX));
                if valid {
                    assert!(prefix.iter().any(|&v| v != u64::MAX));
                }
            } else {
                bits.copy_from_slice(&result);
            }
        }
    });
}
