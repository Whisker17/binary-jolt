#![expect(
    clippy::unwrap_used,
    reason = "the fixture must admit every declared GF state"
)]

use super::*;
use binary_jolt_arith::{BitsRow, Configuration, Layout};
use binary_jolt_isa::decode_instruction;
use binary_jolt_verifier::claims::bytecode_read::BytecodeReadAddressChallenges;
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::key::FamilyEntry;
use binary_jolt_verifier::points::eq_index;
use binary_jolt_verifier::program::encode_bytecode;
use binary_jolt_verifier::public::bytecode::{packed_columns, BytecodeReadPoints, BytecodeWeights};
use jolt_riscv::JOLT_SUCCESS_WORD;

#[cfg(not(feature = "cuda"))]
fn run(plan: &PairPlan, rows: &[BitsRow], draws: &[F128]) -> Vec<F128> {
    unsafe extern "C" {
        fn binary_jolt_pair_rows_host(args: *const Args);
    }
    let mut scratch = vec![F128::from_raw(0); plan.lookup_fields()];
    let mut output = vec![F128::from_raw(0); plan.output_fields()];
    assert_eq!(rows.len(), plan.recipe.rows as usize);
    assert!(draws.len() >= plan.fields);
    let args = Args {
        recipe: plan.recipe,
        face: rows.as_ptr().cast(),
        draws: draws.as_ptr(),
        lookup: scratch.as_mut_ptr(),
        output: output.as_mut_ptr(),
    };
    // SAFETY: all buffers cover the checked dimensions for the synchronous host invocation.
    unsafe { binary_jolt_pair_rows_host(&raw const args) };
    output
}

#[cfg(feature = "cuda")]
fn run(plan: &PairPlan, rows: &[BitsRow], draws: &[F128]) -> Vec<F128> {
    use crate::device::{Device, DeviceTelemetry, Shape};
    let mut shape = Shape::new(12, 1, Vec::new());
    let face = shape.table::<BitsRow>(rows.len(), 0..=0).unwrap();
    let inputs = shape.table::<F128>(draws.len(), 0..=0).unwrap();
    let lookup = shape.table::<F128>(plan.lookup_fields(), 0..=0).unwrap();
    let out = shape.table::<F128>(plan.output_fields(), 0..=0).unwrap();
    let ctx = Device::new(0, &shape).unwrap().begin().unwrap();
    let face = DeviceTable::from_host(&ctx, face, rows)
        .unwrap()
        .ordered_fields();
    let inputs = DeviceTable::from_host(&ctx, inputs, draws).unwrap();
    let lut = ctx.reserve(lookup, plan.lookup_fields()).unwrap();
    let result = ctx.reserve(out, plan.output_fields()).unwrap();
    assert!(lut.len() >= plan.fields);
    assert!(plan.launch(&ctx, &face, &lut, &lut, &result).is_err());
    let before = DeviceTelemetry::local();
    plan.launch(&ctx, &face, &inputs, &lut, &result).unwrap();
    let events = DeviceTelemetry::local().since(before);
    assert_eq!((events.launches, events.d2h_bytes), (2, 0));
    result.to_host().unwrap()
}

fn check(config: Configuration, suite: HashSuite, gf: bool, cl: bool) {
    let log_k = if config.zicclsm() { 11 } else { 5 };
    let layout = Layout::new_with_configuration(log_k, 20, 0, config).unwrap();
    let base = 0x1_ffff_fff0;
    let instructions = [
        0xfff1_8293,
        0x0002_b183,
        0x0062_9023,
        0xc041_030b,
        if config.zbc() { 0x0a41_1433 } else { 0x13 },
        JOLT_SUCCESS_WORD,
    ]
    .into_iter()
    .enumerate()
    .map(|(i, word)| {
        decode_instruction(word, base + 4 * i as u64, false, &config.source_profile()).unwrap()
    })
    .collect::<Vec<_>>();
    let code = Bytecode::preprocess(&instructions, &layout).unwrap();
    let code = if config.ap() {
        code.with_continuations().unwrap()
    } else {
        code
    };
    let crossing = config.zicclsm() && gf && cl;
    let entries = FamilyEntry::of(config);
    let sizes = FamilyEntry::exponent_entries(&entries)
        .map(|e| {
            u8::from(
                (gf && e.kind == FamilyKind::GfMultiply.code())
                    || (cl && e.kind == FamilyKind::CarrylessMultiply.code())
                    || (crossing && e.kind == FamilyKind::StraddleLoad.code()),
            )
        })
        .collect::<Vec<_>>();
    let families = FamilyDescriptor::new(&layout, 12, &entries, &sizes).unwrap();
    let occupancy = FamilyOccupancy {
        advice: gf || cl,
        bigint: false,
        pair: gf,
    };
    let consumers = BytecodeConsumer::present(config, occupancy);
    let register = SHORT_VARIABLES;
    let start = register + config.log_register_count();
    let end = start + NATIVE + consumers.len() + usize::from(crossing);
    let slots = PairSlots {
        router: 0..register,
        registers: register..start,
        coefficients: start..end,
    };
    let halt = cl.then_some(false);
    let plan = PairPlan::new(&code, &families, halt, slots.clone()).unwrap();
    let mut overlap = slots.clone();
    overlap.registers = 0..config.log_register_count();
    assert!(PairPlan::new(&code, &families, halt, overlap).is_err());
    let mut short = slots.clone();
    short.coefficients.end -= 1;
    assert!(PairPlan::new(&code, &families, halt, short).is_err());
    let draws = (0..end + log_k)
        .map(|i| {
            let hash = suite.digest(&i.to_le_bytes());
            F128::from_raw(u128::from_le_bytes(hash[..16].try_into().unwrap()))
        })
        .collect::<Vec<_>>();
    let points = BytecodeReadPoints::configured(
        config,
        &draws[slots.router],
        draws[slots.registers].to_vec(),
        vec![],
        vec![],
        vec![],
    )
    .unwrap();
    let c = &draws[start..end];
    let challenges = BytecodeReadAddressChallenges {
        imm: c[0],
        fall_through_pc: c[1],
        pc_plus_imm: c[2],
        pc: c[3],
        variant: c[4],
        shift_kind: c[5],
        access_kind: c[6],
        key_kind: c[7],
        branch: c[8],
        rs1_ra: c[9],
        rs2_ra: c[10],
        rd_wa_read: c[11],
        rd_wa_write: c[12],
        store: c[13],
        entry: c[14],
        next: c[15],
        kappa: c[16],
        exit: None,
        family: vec![],
        capture: None,
        straddle: crossing.then(|| c[c.len() - 1]),
    };
    let coeffs = consumers
        .into_iter()
        .zip(&c[NATIVE..])
        .map(|((_, consumer), &x)| (consumer, x))
        .collect();
    let weights =
        BytecodeWeights::configured(config, code.extent(), &points, &challenges, coeffs).unwrap();
    let mut rows = vec![BitsRow::default(); 1 << log_k];
    encode_bytecode(&code, &mut rows).unwrap();
    let fields = run(&plan, &rows, &draws);
    let at = |i: usize| -> [F128; 4] { std::array::from_fn(|j| fields[j * rows.len() + i]) };
    for (i, row) in code.rows().iter().enumerate() {
        assert_eq!(
            at(i),
            weights
                .row_parts(row, code.pc_at_index(i).unwrap())
                .unwrap(),
            "row {i}"
        );
        let valid = halt.map_or(u64::from(row.variant.is_some()), |panic| {
            HaltSuccessor::row_value(row, panic)
        });
        assert_eq!(
            fields[4 * rows.len() + i],
            F128::from_raw(u128::from(valid))
        );
    }
    let point = &draws[end..];
    let mut folded = [F128::from_raw(0); 4];
    for i in 0..rows.len() {
        let eq = eq_index(point, i).unwrap();
        for (sum, value) in folded.iter_mut().zip(at(i)) {
            *sum += eq * value;
        }
    }
    let cols = packed_columns(&rows, point).unwrap();
    let codec = Codec::for_configuration(config, code.lowest_address(), base);
    assert_eq!(
        weights.fold_pc(folded),
        weights.from_columns(&cols, &codec, point).unwrap()
    );
    let pair = LaneLayout::new(config).pair.start;
    rows[3][pair / 64] ^= 1 << (pair % 64);
    let mutated = run(&plan, &rows, &draws);
    let mut expected = fields;
    if gf {
        expected[rows.len() + 3] += c[plan.recipe.pair as usize];
    }
    assert_eq!(mutated, expected);
}

// keep: (d) the five extra consumers affect only the occupied reflected maps and Pair's Read lane
#[test]
#[cfg_attr(feature = "cuda", ignore = "requires native CUDA")]
fn configured_pair_face_matches_rows_and_committed_columns() {
    for suite in HashSuite::ALL {
        for mask in [8, 12, 13, 25, 31, 63] {
            let config = Configuration::from_mask(mask).unwrap();
            for (gf, cl) in [(false, false), (true, false), (false, true), (true, true)] {
                if !cl || config.zbc() {
                    check(config, suite, gf, cl);
                }
            }
        }
    }
}
