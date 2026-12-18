use std::fmt::Debug;

use binary_jolt_arith::family::capacity::SlotSpans;
use binary_jolt_verifier::{
    admission::{descriptor::rows, Admission, DescriptorPolicy},
    bitz::bigint::BigintHeader,
    continuation::Role,
    format::KeyKind,
    key::ProgramKey,
    preprocessing::VerifierPreprocessing,
    whir::WhirBits,
    HashSuite,
};
use common::constants::RAM_START_ADDRESS;
use serde_json::{from_str, from_value, Value};

use super::{
    arena::{fit, Arena, Error as ArenaError, Event, MIB},
    declaration::*,
    graph::Control,
};

fn fixture(suite: HashSuite) -> VerifierPreprocessing<WhirBits> {
    let row = rows::scoped_eth_block_for(FULL, suite).unwrap();
    let descriptor = row.encode();
    let admission = Admission::admit(DescriptorPolicy::release(), &descriptor).unwrap();
    let policy = DescriptorPolicy::with_continuations(row.fields().statement_caps.chunk_count_max);
    assert_eq!(
        admission.selected_row(),
        Admission::admit(policy, &descriptor)
            .unwrap()
            .selected_row()
    );
    // Both keys come from the pinned epoch3.lock.json guest, with the block memory profile.
    let mut keccak = Vec::new();
    let bytes: &[u8] = match suite {
        HashSuite::Sha3_256 => include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../binary-jolt-verifier/src/statement/bigint/shapes/block-key.bin"
        )),
        HashSuite::Keccak256 => {
            KeyKind::Registered.write(&mut keccak);
            keccak.extend_from_slice(&row.digest().0);
            keccak.extend_from_slice(&[
                245, 11, 214, 45, 28, 188, 75, 173, 48, 88, 137, 68, 238, 155, 157, 56, 216, 98,
                191, 229, 87, 12, 207, 154, 154, 187, 40, 127, 150, 38, 243, 213, 64, 0, 0, 0, 0,
                0, 0, 0, 0, 0, 0, 128, 0, 0, 0, 0, 19, 0, 0, 0, 0, 0, 0, 0, 226, 219, 7, 0, 0, 0,
                0, 0, 0, 0, 0, 124, 0, 0, 0, 0, 0, 0, 128, 0, 0, 0, 0, 0, 22, 0, 0, 0, 0, 0, 0, 0,
                0, 0, 0, 128, 0, 0, 0, 0, 7, 1, 0, 32, 2, 0, 32, 3, 0, 32, 4, 0, 32, 6, 0, 32, 9,
                0, 32, 10, 0, 32, 19, 237, 187, 106, 226, 122, 114, 2, 124, 221, 144, 89, 65, 126,
                76, 169, 162, 66, 74, 90, 189, 234, 173, 240, 234, 235, 221, 153, 78, 172, 241, 51,
                98, 105, 110, 97, 114, 121, 45, 106, 111, 108, 116, 47, 107, 101, 121, 45, 99, 111,
                110, 116, 105, 110, 117, 97, 116, 105, 111, 110, 47, 118, 49, 0, 226, 219, 7, 0, 0,
                0, 0, 0,
            ]);
            &keccak
        }
    };
    let key = ProgramKey::<WhirBits>::from_bytes_descriptor(&(), row.digest(), bytes, &admission)
        .unwrap();
    assert_eq!(key.metadata().entry_pc, RAM_START_ADDRESS);
    assert_eq!(key.to_bytes(), bytes);
    VerifierPreprocessing::committed(key, (), &admission)
}

fn census_cut(index: usize) -> Cut {
    let line = include_str!("fixtures/census.jsonl")
        .lines()
        .nth(index)
        .unwrap();
    cut(&from_str(line).unwrap())
}

fn cut(row: &Value) -> Cut {
    let [start, end]: [u64; 2] = from_value(row["interval"].clone()).unwrap();
    Cut {
        role: match row["role"].as_str().unwrap() {
            "first" => Role::First,
            "middle" => Role::Middle,
            "last" => Role::Last,
            _ => unreachable!(),
        },
        interval: start..end,
        records: BigintHeader {
            counts: from_value(row["xbigint_classes"].clone()).unwrap(),
            integer_counts: from_value(row["m_by_opcode"].clone()).unwrap(),
        },
        loads: row["straddle_loads"].as_u64().unwrap(),
        stores: row["straddle_stores"].as_u64().unwrap(),
        short: 0,
        carryless: 0,
        gf: 0,
        sponge: row["keccak_sponge"].as_u64().unwrap(),
        xor: row["keccak_f_xor"].as_u64().unwrap(),
    }
}

#[expect(
    clippy::print_stderr,
    reason = "the budget audit reports offsets and last readers for both suites and each control"
)]
fn print_leases(case: impl Debug, arena: &Arena) {
    eprintln!("{case:?} {:?}", arena.leases);
}

// keep: (c) The release scouts chose different digit widths on one cut and four bit domains reach 2^32.
#[test]
fn both_suites_match_the_six_streams() {
    for suite in HashSuite::ALL {
        let pp = fixture(suite);
        let mut totals = [0u64; 4];
        let mut stream = Vec::new();
        let mut streams = 0;
        for line in include_str!("fixtures/census.jsonl").lines() {
            let row: Value = from_str(line).unwrap();
            let input = cut(&row);
            let plan = MixedPlan::declare(&pp, &input).unwrap();
            // The Keccak scout used exact capacities and the SHA3 scout used
            // power-of-two buckets. Their digit widths differ on one cut.
            let widths = &row["ra_widths"];
            assert_eq!(
                widths["Sha3_256"] != widths["Keccak256"],
                row["block"] == 25_694_235 && row["cut"] == 7
            );
            check_widths(&plan, &widths["Keccak256"]);
            let mut rounded = input.clone();
            let ceiling = |n: u64| if n == 0 { 0 } else { n.next_power_of_two() };
            rounded.records.counts = rounded.records.counts.map(ceiling);
            rounded.records.integer_counts = rounded.records.integer_counts.map(ceiling);
            let bucket = MixedPlan::declare(&pp, &rounded).unwrap();
            check_widths(&bucket, &widths["Sha3_256"]);
            let jobs = plan.joint_jobs(4, 4, 2).jobs().unwrap();
            for (op, present) in [
                ("m.packet", plan.records[0] != 0),
                ("x.registration", plan.records[1] != 0),
                ("output.point", input.role == Role::Last),
            ] {
                assert_eq!(
                    jobs.iter().filter(|job| job.op == op).count(),
                    usize::from(present)
                );
            }
            let arena = Arena::census(&plan).unwrap();
            assert_eq!(arena.peak(), 30_575_726_592);
            assert_eq!(arena.lease("writer").unwrap().last, Event::Value);
            for owner in ["records", "prefix"] {
                let lease = arena.lease(owner).unwrap();
                assert_eq!((lease.first, lease.last), (Event::Address, Event::Reduce));
            }
            assert_eq!(arena.lease("rows").unwrap().last, Event::Open);
            assert_eq!(arena.lease("registration").is_ok(), plan.records[0] > 0);
            assert_eq!(row["records"], Value::from(plan.records));
            assert_eq!(row["wire"], Value::from(plan.wire));
            assert_eq!(row["log_keccak"], plan.wire[2] - 1);
            assert_eq!(row["k_workspace_estimate_bytes"], plan.keccak_bytes);
            assert_eq!(
                row["k_history_bound_bytes"].as_u64().unwrap()
                    + 24 * input.loads
                    + 40 * input.stores,
                plan.history_bytes
            );
            // The census records power-of-two class buckets. Check exact capacities
            // separately against the rank spans in the admitted declaration.
            let spans = SlotSpans::new(&plan.joint.families.records().unwrap());
            let exact = plan.arithmetic.as_ref();
            assert_eq!(spans.log_slots(), exact.map(|l| l.log_slots() as u32));
            assert_eq!(spans.log_bits(), exact.map(|l| l.log_bits() as u32));
            assert_eq!(
                spans.pieces().len(),
                exact.map_or(0, |l| l.rectangles().len())
            );
            assert_eq!(spans.log_bits().map_or(0, |n| 1u64 << n), plan.logical_bits);
            let layout = bucket.arithmetic.as_ref();
            assert_eq!(
                row["log_bitz"].as_u64(),
                layout.map(|l| l.log_bits() as u64)
            );
            assert_eq!(
                row["log_records"].as_u64(),
                layout.map(|l| l.log_slots() as u64)
            );
            assert_eq!(
                row["bitz_rectangles"],
                layout.map_or(0, |l| l.rectangles().len())
            );
            assert_eq!(row["packed_query_bytes"], bucket.logical_bits.div_ceil(8));
            assert_eq!(plan.joint.families.placement().committed_sheets(), 1);
            assert_eq!(
                plan.joint
                    .families
                    .integer_placement()
                    .map(|p| *p.counts())
                    .unwrap_or_default(),
                input.records.integer_counts
            );
            assert_eq!(
                plan.joint
                    .families
                    .bigint_placement()
                    .map(|p| *p.counts())
                    .unwrap_or_default(),
                input.records.counts
            );
            totals[0] += 1;
            totals[1] += input.interval.end - input.interval.start;
            totals[2] += u64::from(bucket.logical_bits == 1 << 32);
            totals[3] = totals[3].max(plan.ports.entries);
            if streams == 0 && stream.is_empty() {
                print_leases(suite, &arena);
            }
            stream.push(plan);
            if input.role == Role::Last {
                assert_eq!(Arena::stream(&stream).unwrap(), 30_575_726_592);
                stream[1].input.interval.start -= 1;
                assert_eq!(Arena::stream(&stream), Err(ArenaError::Stream));
                stream.clear();
                streams += 1;
            }
        }
        assert!(stream.is_empty());
        assert_eq!(streams, 6);
        assert_eq!(totals, [51, 3_211_062_584, 4, 84_134_202]);
    }
}

fn check_widths(plan: &MixedPlan, widths: &Value) {
    for (name, digits) in [("bytecode", &plan.bytecode), ("ram", &plan.ram)] {
        let expected: Vec<u8> = from_value(widths[name].clone()).unwrap();
        let mut shift = 0;
        assert_eq!(digits.len(), expected.len());
        for (digit, width) in digits.iter().zip(expected) {
            assert_eq!((digit.bits, digit.shift), (width, shift));
            shift += width;
        }
    }
}

// keep: (c) All retained controls share the registration offset and retire the address banks before cycles.
#[test]
fn control_layouts() {
    for (control, (persistent, active, peak)) in Control::ALL.into_iter().zip([
        (2048, 12960, 22464),
        (582, 11078, 19782),
        (1714, 12607, 21831),
        (2033, 12815, 21519),
        (897, 11393, 20097),
    ]) {
        let arena = Arena::control(control).unwrap();
        print_leases(control, &arena);
        assert_eq!(
            (arena.persistent, arena.active, arena.peak()),
            (persistent * MIB, active * MIB, peak * MIB)
        );
        let address = arena.lease("address").unwrap();
        let cycles = arena.lease("cycle banks").unwrap();
        assert_eq!(address.bytes.start, cycles.bytes.start);
        assert!(address.last < cycles.first);
        if matches!(control, Control::Sha2 | Control::Counting) {
            assert!(arena.lease("registration").is_err());
        } else {
            let lease = arena.lease("registration").unwrap();
            assert_eq!(lease.bytes, 344 * MIB..408 * MIB);
            assert_eq!(lease.last, Event::Reduce);
        }
    }
}

// keep: (e) A committed key still carries its digest when preprocessing rejects its registration.
#[test]
fn mismatched_registration() {
    let sha3 = fixture(HashSuite::Sha3_256);
    let keccak = fixture(HashSuite::Keccak256);
    let pp = VerifierPreprocessing::committed(sha3.key().unwrap().clone(), (), keccak.admission());
    assert!(pp.registration().is_err());
    assert_eq!(
        MixedPlan::declare(&pp, &census_cut(0)).err(),
        Some(Error::Context)
    );
}

// keep: (e) Invalid intervals and unsupported live families cannot collapse to an empty declaration.
#[test]
fn malformed_populations() {
    let input = census_cut(0);
    let pp = fixture(HashSuite::Sha3_256);
    for invalid in [
        Cut {
            interval: 7..7,
            ..input.clone()
        },
        Cut {
            role: Role::Last,
            ..input.clone()
        },
        Cut {
            xor: input.sponge + 1,
            ..input.clone()
        },
        Cut {
            loads: 1 << 26,
            ..input.clone()
        },
        Cut {
            short: 1,
            ..input.clone()
        },
        Cut {
            carryless: 1,
            ..input.clone()
        },
        Cut {
            gf: 1,
            ..input.clone()
        },
    ] {
        assert!(MixedPlan::declare(&pp, &invalid).is_err());
    }
    let mut overflow = input;
    overflow.records.integer_counts[0] = u64::MAX;
    assert_eq!(
        MixedPlan::declare(&pp, &overflow).err(),
        Some(Error::Overflow)
    );
}

// keep: (c) device fit permits equality only at the packed allowance and uses simultaneous external bytes.
#[test]
fn capacity_boundaries() {
    let hard = 31 << 30;
    let limit = 30 << 30;
    for end in [30208 * MIB, 30208 * MIB + 256, limit] {
        assert_eq!(fit(end, 768 * MIB, hard, hard - 1), Ok(limit - end));
    }
    assert!(fit(limit + 1, 768 * MIB, hard, hard - 1).is_err());
    assert!(fit(limit, 768 * MIB, hard, hard).is_err());
    assert!(fit(limit, 768 * MIB, limit - 1, hard - 1).is_err());
    assert!(fit(limit, u64::MAX, hard, hard - 1).is_err());
}

// keep: (e) Every referenced table stays resident through the last reader and staging is disjoint.
#[test]
fn registration_and_readers() {
    let arena = Arena::control(Control::DenseM).unwrap();
    let mut backing = vec![4096 * 16; 768];
    backing.push(8 * MIB);
    let children = arena.registration(16384, 32, &backing, 83 * MIB).unwrap();
    assert_eq!(children.last().unwrap().bytes.end, (344 + 57) * MIB + 1280);
    assert_eq!(children[3].last, Event::Register);
    assert_eq!(children[4].last, Event::Reduce);
    assert!(arena
        .registration(16384, 32, &backing, 83 * MIB + 1)
        .is_err());
    assert!(arena.registration(16384, 32, &[64 * MIB], 0).is_err());
    assert_eq!(
        arena.registration(u64::MAX, 1, &[], 0),
        Err(ArenaError::Overflow)
    );
    arena.verify(&arena.leases).unwrap();
    let mut leases = arena.leases.clone();
    leases
        .iter_mut()
        .find(|l| l.owner == "registration")
        .unwrap()
        .last = Event::Bytecode;
    assert_eq!(
        arena.verify(&leases),
        Err(ArenaError::Range("registration"))
    );
}

// keep: (c) continuation stream admission wires MixedPlan, Arena::stream, and the device fit check
#[test]
fn mixed_stream_rule49_admission() {
    use crate::device::budget::{continuation::admit_mixed_stream, Rule49Bounds, DEVICE_BYTES};

    let pp = fixture(HashSuite::Sha3_256);
    let cuts: Vec<_> = include_str!("fixtures/census.jsonl")
        .lines()
        .filter(|line| {
            let v: Value = from_str(line).unwrap();
            v["block"] == 26_437_503
        })
        .map(|line| cut(&from_str(line).unwrap()))
        .collect();
    assert_eq!(cuts.len(), 8);
    let receipt = admit_mixed_stream(
        &pp,
        &cuts,
        Rule49Bounds {
            overhead: 768 * MIB,
            free: DEVICE_BYTES,
            measured: DEVICE_BYTES - 1,
        },
    )
    .unwrap();
    assert_eq!(receipt.cuts, 8);
    assert_eq!(receipt.peak_bytes, 30_575_726_592);
    assert!(!receipt.fit.exceeds_forecast_proxy);
}

// keep: (b) Wire exponents alone let a padded history child reach the live ordinal array.
#[test]
fn history_payload_stops_before_ranks() {
    let mut input = census_cut(16);
    let pp = fixture(HashSuite::Sha3_256);
    let base = MixedPlan::declare(&pp, &input).unwrap();
    let arena = Arena::census(&base).unwrap();
    let start = arena.lease("history").unwrap().bytes.start;
    for (owner, lo, hi, last) in [
        ("history", 0, 162, Event::Reduce),
        ("history ordinals", 162, 166, Event::Address),
        ("history tile bases", 166, 168, Event::Address),
    ] {
        let lease = arena.lease(owner).unwrap();
        assert_eq!(lease.bytes, start + lo * MIB..start + hi * MIB);
        assert_eq!((lease.first, lease.last), (Event::Replay, last));
    }
    for (stores, bytes) in [(1_785_040, 171_271_936), (1_749_978, 162 * MIB + 256)] {
        input.stores = stores;
        let plan = MixedPlan::declare(&pp, &input).unwrap();
        assert_eq!(plan.wire, base.wire);
        assert_eq!(
            Arena::census(&plan).unwrap_err(),
            ArenaError::Capacity {
                owner: "history",
                bytes,
                capacity: 162 * MIB,
            }
        );
    }
}

// keep: (b) A correct peak can hide a checkpoint overlapping descriptors or a premature Raw M write.
#[test]
fn replay_scratch_retires_before_scatter() {
    let plan = MixedPlan::declare(&fixture(HashSuite::Sha3_256), &census_cut(0)).unwrap();
    let arena = Arena::census(&plan).unwrap();
    for (owner, lo, hi) in [
        ("overflow", 528, 744),
        ("descriptors", 2792, 3016),
        ("checkpoint allowance", 3016, 3033),
        ("rank", 3033, 7129),
        ("validation", 7129, 8921),
    ] {
        let lease = arena.lease(owner).unwrap();
        assert_eq!(
            lease.bytes,
            arena.active + lo * MIB..arena.active + hi * MIB
        );
        assert_eq!((lease.first, lease.last), (Event::Replay, Event::Replay));
    }
    let raw = arena.lease("raw").unwrap();
    assert_eq!(raw.bytes, arena.lease("overflow").unwrap().bytes);
    assert_eq!((raw.first, raw.last), (Event::Scatter, Event::Outer));
    assert!(arena.lease("descriptors").unwrap().last < arena.lease("samples").unwrap().first);
}
