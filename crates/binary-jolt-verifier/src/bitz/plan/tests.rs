#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "fixture replay"
)]

//! Replays `tests/vectors/binary_jolt_bitz_planner_vectors.json`, the reference planner's decisions
//! frozen by `scripts/binary_jolt_bitz_planner_vectors.py`, field by field.

use serde_json::Value;
use std::path::Path;

use crate::bitz::{
    exponent::{
        batch::{Batch, ARITY},
        proof::{read_prefix, ProofWriter},
    },
    piop::{constant_forms, ClassKind, RectanglePlan},
};
use crate::grinding::policy::BITZ_PRIME_MAX_BITS;
use crate::statement::LOG_T_MAX;
use crate::transcript::BinaryJoltTranscript;
use jolt_field::F128;

use super::arith::{wide_mul, Ratio};
use super::aux::choose_rate;
use super::prime::{exact_q_grind, projection_grind, FqSites, PrimeSource};
use super::sampler::expected_charge;
use super::schedule::ScheduleRequest;
use super::tables::{INTERVALS, INTERVAL_EIGHTHS, PROTH_PRIMES};
use super::{
    model_plan, p7_estimate, plan, plan_bigint_records, plan_with, BitzVersion, IntegerClass,
    IntegerShape, Layout as BitzLayout, Level, Part, Placement, PlanError, SamplerVersion,
    Schedule, SparseDims, Weight, WorkWeights,
};
use binary_jolt_arith::family::pointer::MAX_CHUNK_BITS;
use binary_jolt_arith::integer::placement::RecordPlacement;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{Addon, Configuration, Layout, MAX_CHUNKS};

/// The P7 chunk count and the pointer's committed bits, from the shared record layout.
fn pointer_chunks_and_bits(log_T: u8, advice: u32, version: &BitzVersion) -> (u8, u128) {
    let layout = p7_estimate(log_T, advice, version).unwrap();
    let pointer = layout.pointer();
    (
        pointer.widths().len() as u8,
        pointer.committed_bits() as u128,
    )
}

#[path = "tests_bigint.rs"]
mod bigint;

const CLASS_NAMES: [&str; IntegerClass::COUNT] = [
    "MUL",
    "MULH",
    "MULHSU",
    "MULHU",
    "DIV",
    "DIVU",
    "REM",
    "REMU",
    "MULW",
    "DIVW",
    "DIVUW",
    "REMW",
    "REMUW",
    "secp256k1_mul",
    "secp256k1_inv",
    "secp256k1_scalar_mul",
    "secp256k1_scalar_inv",
    "p256_mul",
    "p256_inv",
    "p256_scalar_mul",
    "p256_scalar_inv",
    "bn254_mul",
    "bn254_inv",
];

pub(in crate::bitz::plan) fn vectors() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/vectors")
        .join("binary_jolt_bitz_planner_vectors.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn int(value: &Value) -> u64 {
    value
        .as_u64()
        .unwrap_or_else(|| panic!("not an integer: {value}"))
}

fn big(value: &Value) -> u128 {
    value.as_str().unwrap().parse().unwrap()
}

fn ratio(value: &Value) -> Ratio {
    Ratio::new(big(&value[0]), big(&value[1])).unwrap()
}

fn optional(value: &Value) -> Option<u64> {
    (!value.is_null()).then(|| int(value))
}

fn weight(value: &Value) -> Weight {
    Weight::new(int(&value[0]), int(&value[1]))
}

/// The reference keyword arguments and model constants of one vector as a version.
pub(in crate::bitz::plan) fn version(knobs: &Value) -> BitzVersion {
    let mut version = BitzVersion::DEFAULT;
    for (key, value) in knobs.as_object().unwrap() {
        let weights = &mut version.weights;
        match key.as_str() {
            "w_h" => weights.h = weight(value),
            "w_fq" => weights.fq = weight(value),
            "w_exp" => weights.exp = weight(value),
            "w_perm" => weights.perm = weight(value),
            "w_td" => weights.trial_division = weight(value),
            "gkr_round_h" => version.gkr_round_h = [int(&value[0]), int(&value[1])],
            "gkr_layer_h" => version.gkr_layer_h = [int(&value[0]), int(&value[1])],
            "budget" => version.work_budget = optional(value).unwrap_or(u64::MAX),
            "aux_symbol_cap" => version.aux_symbol_cap = int(value),
            "aux_target" => version.aux_symbol_target = int(value),
            "aux_log_max" => version.aux_rate_log_max = int(value) as u8,
            "r_cap" => version.r_log_cap = int(value) as u8,
            "record_bits" => version.record_bits = int(value) as u32,
            other => panic!("unknown version knob {other}"),
        }
    }
    version
}

fn levels(value: &Value) -> Vec<Level> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|l| Level::new(int(&l[0]) as u8, int(&l[1]) as u8, l[2].as_bool().unwrap()))
        .collect()
}

fn dims(value: &Value) -> Option<SparseDims> {
    (!value.is_null()).then(|| SparseDims {
        log_records: int(&value["m"]) as u8,
        bit_rounds: int(&value["bit_rounds"]) as u8,
    })
}

/// The late batch of a vector's `comparison` and `decoder` dimensions.
fn late(dimensions: &Value) -> Option<Placement> {
    Placement::new(
        dims(&dimensions["comparison"]),
        dims(&dimensions["decoder"]),
    )
}

pub(in crate::bitz::plan) fn schedule_request(input: &Value) -> ScheduleRequest {
    ScheduleRequest {
        log_N: int(input.get("n").unwrap_or(&input["log_n"])) as u8,
        defect_bits: int(&input["defect"]) as u32,
        log_records: int(&input["m"]) as u8,
        fq_rows: int(&input["rows"]),
        fq_multiplications: int(&input["fq_mults"]),
        late: late(input),
        guards: int(&input["guards"]) == 1,
    }
}

/// Checks a late batch against a reference `late` record: placement, rounds and H elements.
fn assert_late(late: Option<Placement>, expected: &Value, case: &Value) {
    let Some(placed) = late else {
        assert!(
            expected.is_null(),
            "no late batch, reference has one: {case}"
        );
        return;
    };
    let name = match placed {
        Placement::JointLate { .. } => "joint_late",
        Placement::ComparisonOnly { .. } => "comparison_only",
    };
    assert_eq!(name, expected["placement"].as_str().unwrap(), "{case}");
    assert_eq!(placed.rounds(), int(&expected["rounds"]), "{case}");
    assert_eq!(placed.elements(), int(&expected["elements"]), "{case}");
}

fn assert_schedule(schedule: Option<&Schedule>, expected: &Value, case: &Value) {
    let Some(schedule) = schedule else {
        assert!(
            expected.is_null(),
            "no schedule, reference planned one: {case}"
        );
        return;
    };
    assert!(
        !expected.is_null(),
        "planned {schedule:?}, reference planned none: {case}"
    );
    assert_eq!(
        schedule.levels.as_slice(),
        levels(&expected["levels"]),
        "{case}"
    );
    assert_eq!(
        u64::from(schedule.prime.r_max()),
        int(&expected["r_max"]),
        "{case}"
    );
    let prime = &expected["prime"];
    match schedule.prime {
        PrimeSource::Fixed { q0, .. } => assert_eq!(q0, big(&prime["fixed"]), "{case}"),
        PrimeSource::Sampled {
            eighths,
            projection_grind,
            ..
        } => {
            assert_eq!(u64::from(eighths), int(&prime["eighths"]), "{case}");
            assert_eq!(
                u64::from(projection_grind),
                int(&prime["projection_grind"]),
                "{case}"
            );
        }
    }
    assert_eq!(
        schedule.aux.map(|a| u64::from(a.rate_log)),
        optional(&expected["rate_log"]),
        "{case}"
    );
    assert_eq!(
        schedule.aux.map_or(0, |a| a.live_bits),
        int(&expected["aux_bits"]),
        "{case}"
    );
    assert_eq!(
        schedule.aux.map_or(0, |a| a.symbol_bytes),
        int(&expected["symbols"]),
        "{case}"
    );
    let bytes = &expected["bytes"];
    assert_eq!(
        (
            u128::from(schedule.bytes.whole()),
            schedule.bytes.fraction()
        ),
        (big(&bytes[0]), big(&bytes[1])),
        "{case}"
    );
    assert_eq!(schedule.plain_bytes, int(&expected["plain"]), "{case}");
    assert_eq!(schedule.work, int(&expected["work"]), "{case}");
    assert_eq!(schedule.expected_grind, ratio(&expected["grind"]), "{case}");
    assert_eq!(schedule.exponentiations, int(&expected["exps"]), "{case}");
    assert_eq!(schedule.sampler_work, int(&expected["sampler"]), "{case}");
}

// keep: (d) P5 schedules match independent planner vectors
#[test]
fn schedules_match_reference() {
    let vectors = vectors();
    let cases = vectors["schedules"].as_array().unwrap();
    assert_ne!(cases.as_slice(), &[] as &[Value]);
    for case in cases {
        let request = schedule_request(&case["input"]);
        let version = version(&case["version"]);
        let schedule = if version == BitzVersion::DEFAULT {
            request.plan(&version)
        } else {
            request.model_plan(&version)
        }
        .unwrap();
        assert_schedule(schedule.as_ref(), &case["plan"], case);
        if schedule.is_some() {
            assert_late(request.late, &case["plan"]["late"], case);
        }
    }
}

// keep: (b) The selected exponent price covers the shared forest's wire messages
#[test]
fn batched_prices_match_serialized_exponent_fields() {
    let vectors = vectors();
    let mut compared = 0;
    for case in vectors["schedules"].as_array().unwrap() {
        let request = schedule_request(&case["input"]);
        let version = version(&case["version"]);
        if !matches!(request.log_N, 1 | 7 | 12 | 22 | 24 | 30 | 32) || case["plan"].is_null() {
            continue;
        }
        let schedule = if version == BitzVersion::DEFAULT {
            request.plan(&version)
        } else {
            request.model_plan(&version)
        }
        .unwrap()
        .unwrap();
        let batch = Batch::new(&schedule.levels);
        let value = F128::from_raw(u128::MAX);
        let mut writer = ProofWriter::default();
        let mut nonce_bytes = 0;
        let mut nonce = |writer: &mut ProofWriter, bits: u32| {
            writer.nonce(bits, (bits != 0).then_some(0)).unwrap();
            nonce_bytes += usize::from(bits != 0) * size_of::<u64>();
        };
        if batch.column_log() != 0 {
            let bits = batch.root_grind_bits::<BinaryJoltTranscript>().unwrap();
            nonce(&mut writer, bits);
        }
        writer.values(&vec![value; batch.asserted_root_count()]);
        if batch.slot_log() != 0 {
            let bits = batch.slot_grind_bits::<BinaryJoltTranscript>().unwrap();
            nonce(&mut writer, bits);
        }
        for layer in batch.layers() {
            for round in 0..layer.parent_vars() {
                writer.values(&[value; ARITY]);
                let bits = layer
                    .round_grind_bits::<BinaryJoltTranscript>(round)
                    .unwrap();
                nonce(&mut writer, bits);
            }
            writer.values(&[value; ARITY]);
            let bits = layer.child_grind_bits::<BinaryJoltTranscript>().unwrap();
            nonce(&mut writer, bits);
        }
        writer.values(&vec![value; batch.forest_count()]);
        let mut wire = writer.finish();
        let end = wire.len();
        let field_bytes = (end - nonce_bytes) as u64;
        assert!(read_prefix::<BinaryJoltTranscript>(&wire[..end - 1], &schedule.levels).is_err());
        wire.push(0xA5);
        assert_eq!(
            read_prefix::<BinaryJoltTranscript>(&wire, &schedule.levels).unwrap(),
            end
        );
        let fq_fields = 3 * request.fq_rows
            + 2 * (u64::from(request.log_records) + u64::from(request.log_N))
            + 1;
        let partials = 1 << schedule.levels.terminal().unwrap().column_log();
        let late_fields = request.late.map_or(0, Placement::elements);
        let priced_exponent =
            schedule.plain_bytes - (fq_fields + partials + late_fields) * size_of::<u128>() as u64;
        assert_eq!(priced_exponent, field_bytes, "{case}");
        compared += 1;
    }
    assert_ne!(compared, 0);
}

/// The verifier's `W(r)` plans and constant forms against the reference product counts.
// keep: (d) Weight decompositions match products specification vectors
#[test]
fn w_plans_match_reference() {
    let vectors = vectors();
    let cases = vectors["w_plans"].as_array().unwrap();
    assert_eq!(cases.len(), 34);
    for case in cases {
        let index = CLASS_NAMES.iter().position(|c| *c == case["name"]).unwrap();
        let opcode = IntegerClass::ALL[index].opcode().unwrap();
        let part = match case["part"].as_str() {
            Some("w") => Part::Whole,
            _ => Part::Bit(int(&case["part"]) as u8),
        };
        let kind = ClassKind::M(opcode);
        let plan = RectanglePlan::of_part(kind, part).unwrap();
        assert_eq!(plan.multiplications() as u64, int(&case["kappa"]), "{case}");
        assert_eq!(plan.max_height() as u64, int(&case["height"]), "{case}");
        assert_eq!(
            constant_forms(kind) as u64,
            int(&case["constants"]),
            "{case}"
        );
    }
}

// keep: (e) Planner rejects inadmissible shapes in independent P1 vectors
#[test]
fn proofs_match_reference() {
    let vectors = vectors();
    let cases = vectors["proofs"].as_array().unwrap();
    assert!(cases.len() > 200);
    // The P1 vectors exercise the 32-bit layout ceiling, including its rejection path.
    let reference = BitzVersion {
        log_n_max: 32,
        ..BitzVersion::DEFAULT
    };
    for case in cases {
        let mut counts = [0u64; IntegerClass::COUNT];
        for (name, count) in case["counts"].as_object().unwrap() {
            let index = CLASS_NAMES.iter().position(|c| c == name).unwrap();
            counts[index] = int(count);
        }
        let shape = IntegerShape {
            counts,
            log_T: int(&case["log_t"]) as u8,
        };
        let mut version = version(&case["version"]);
        version.log_n_max = reference.log_n_max;
        let result = if version == reference {
            plan(&shape, &version)
        } else {
            model_plan(&shape, &version)
        };
        if case["rejected"].as_str() == Some("trace_exponent_too_large") {
            assert_eq!(
                result,
                Err(PlanError::TraceExponentTooLarge { log_T: shape.log_T }),
                "{case}"
            );
            continue;
        }
        if case["rejected"].as_str() == Some("layout_too_large") {
            let needed = u8::try_from(int(&case["log_n"])).unwrap();
            assert_eq!(
                result,
                Err(PlanError::LayoutTooLarge {
                    needed,
                    limit: version.log_n_max
                }),
                "{case}"
            );
            continue;
        }
        if case["plan"].is_null() {
            assert_eq!(result, Err(PlanError::NoSchedule), "{case}");
            continue;
        }
        let plan = result.unwrap().unwrap();
        assert_eq!(u64::from(plan.layout.log_N), int(&case["log_n"]), "{case}");
        let sizes: Vec<u64> = plan.layout.rectangles.iter().map(|r| r.size).collect();
        let expected: Vec<u64> = case["rectangles"]
            .as_array()
            .unwrap()
            .iter()
            .map(int)
            .collect();
        assert_eq!(sizes, expected, "{case}");
        let mut offset = 0;
        for rectangle in &plan.layout.rectangles {
            assert_eq!(rectangle.offset, offset);
            assert_eq!(rectangle.offset % rectangle.size, 0);
            offset += rectangle.size;
        }
        let mut split: Vec<&str> = plan
            .layout
            .rectangles
            .iter()
            .filter(|r| matches!(r.part, Part::Bit(_)))
            .map(|r| {
                CLASS_NAMES[IntegerClass::ALL
                    .iter()
                    .position(|&c| c == r.class)
                    .unwrap()]
            })
            .collect();
        split.sort_unstable();
        split.dedup();
        let mut expected: Vec<&str> = case["split"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        expected.sort_unstable();
        assert_eq!(split, expected, "{case}");
        assert_eq!(u64::from(plan.defect_bits), int(&case["defect"]), "{case}");
        assert_eq!(u64::from(plan.log_records), int(&case["m"]), "{case}");
        assert_eq!(plan.fq_rows, int(&case["rows"]), "{case}");
        assert_eq!(plan.fq_multiplications, int(&case["fq_mults"]), "{case}");
        assert_eq!(u64::from(plan.guards), int(&case["guards"]), "{case}");
        assert_schedule(Some(&plan.schedule), &case["plan"], case);
        assert_eq!(
            plan.committed_bits,
            u128::from(int(&case["committed"])),
            "{case}"
        );
        let has_m = IntegerClass::ALL
            .iter()
            .zip(&counts)
            .any(|(class, &count)| count > 0 && class.is_m());
        let chunks = has_m.then(|| int(&case["pointer_chunks"]) as u8);
        assert_eq!(plan.pointer_chunks, chunks, "{case}");
        assert_eq!(plan.late, late(case), "{case}");
        assert_late(plan.late, &case["plan"]["late"], case);
    }
}

// keep: (d) Planner primitives match independent specification vectors
#[test]
fn primitives_match_reference() {
    let vectors = vectors();
    for case in vectors["intervals"].as_array().unwrap() {
        let (r, eighths) = (int(&case["r"]) as u8, int(&case["eighths"]) as u8);
        let high = 1u128 << (128 - u32::from(r));
        let source = PrimeSource::Sampled {
            r_max: r,
            eighths,
            low: high / 8 * u128::from(eighths),
            high,
            projection_grind: 0,
        };
        assert_eq!(
            expected_charge(source, &BitzVersion::DEFAULT).unwrap(),
            int(&case["sampler"]),
            "{case}"
        );
        let column = INTERVAL_EIGHTHS.iter().position(|&e| e == eighths).unwrap();
        let floor = INTERVALS[usize::from(r) - 1][column].prime_count_floor;
        for (defect, grind) in case["projection_grind"].as_object().unwrap() {
            let defect: u32 = defect.parse().unwrap();
            assert_eq!(
                u64::from(projection_grind(defect, r, eighths, floor).unwrap()),
                int(grind),
                "{case}"
            );
        }
    }
    // A site set of `c` once and `1` once: E(c) + E(1).
    let expected = vectors["expected_grind"].as_array().unwrap();
    let unit = |r: &Value, e: &Value| {
        expected
            .iter()
            .find(|v| v["c"] == 1 && &v["r"] == r && &v["eighths"] == e)
            .map(|v| ratio(&v["value"]))
            .unwrap()
    };
    for case in expected {
        let (r, eighths) = (int(&case["r"]) as u8, int(&case["eighths"]) as u8);
        let sites = FqSites {
            joint: int(&case["c"]),
            outer_rounds: 0,
            inner_rounds: 0,
        };
        let (a, b) = (ratio(&case["value"]), unit(&case["r"], &case["eighths"]));
        let sum = Ratio::new(
            a.numerator() * b.denominator() + b.numerator() * a.denominator(),
            a.denominator() * b.denominator(),
        )
        .unwrap();
        assert_eq!(sites.expected_work(r, eighths).unwrap(), sum, "{case}");
    }
    for case in vectors["exact_grind"].as_array().unwrap() {
        assert_eq!(
            u64::from(exact_q_grind(int(&case["c"]), big(&case["q"])).unwrap()),
            int(&case["bits"]),
            "{case}"
        );
    }
    for case in vectors["pointer_chunks"].as_array().unwrap() {
        let version = BitzVersion {
            record_bits: int(&case["record_bits"]) as u32,
            ..BitzVersion::DEFAULT
        };
        let (chunks, _) = pointer_chunks_and_bits(
            int(&case["log_t"]) as u8,
            int(&case["advice"]) as u32,
            &version,
        );
        assert_eq!(u64::from(chunks), int(&case["chunks"]), "{case}");
    }
    for case in vectors["late"].as_array().unwrap() {
        assert_late(late(case), &case["late"], case);
    }
    for case in vectors["aux_rates"].as_array().unwrap() {
        let version = BitzVersion {
            aux_symbol_cap: int(&case["symbol_cap"]),
            aux_symbol_target: int(&case["target"]),
            aux_rate_log_max: int(&case["log_max"]) as u8,
            ..BitzVersion::DEFAULT
        };
        let choice = choose_rate(int(&case["log_capacity"]) as u8, &version).unwrap();
        let expected = &case["choice"];
        let Some(choice) = choice else {
            assert!(expected.is_null(), "{case}");
            continue;
        };
        assert_eq!(
            u64::from(choice.rate_log),
            int(&expected["rate_log"]),
            "{case}"
        );
        assert_eq!(choice.symbol_bytes, int(&expected["symbols"]), "{case}");
        let bytes = &expected["bytes"];
        assert_eq!(
            (
                u128::from(choice.closing.whole()),
                choice.closing.fraction()
            ),
            (big(&bytes[0]), big(&bytes[1])),
            "{case}"
        );
    }
}

fn mul_mod(a: u128, b: u128, q: u128) -> u128 {
    let add = |x: u128, y: u128| {
        let (sum, carry) = x.overflowing_add(y);
        if carry || sum >= q {
            sum.wrapping_sub(q)
        } else {
            sum
        }
    };
    (0..128).rev().fold(0, |acc, bit| {
        let doubled = add(acc, acc);
        if b >> bit & 1 == 1 {
            add(doubled, a)
        } else {
            doubled
        }
    })
}

fn pow_mod(base: u128, exponent: u128, q: u128) -> u128 {
    (0..128).rev().fold(1, |acc, bit| {
        let squared = mul_mod(acc, acc, q);
        if exponent >> bit & 1 == 1 {
            mul_mod(squared, base, q)
        } else {
            squared
        }
    })
}

/// Proth's theorem: `q0 = k 2^64 + 1` with `k < 2^64` is prime when
/// `witness^((q0-1)/2) = -1 mod q0` (an even k only moves powers of two into `2^64`).
// keep: (c) Fixed primes satisfy Proth's certificate equation
#[test]
fn fixed_primes_carry_proth_certificates() {
    for (r, prime) in (1u32..).zip(PROTH_PRIMES) {
        let q0 = prime.q0();
        assert!(q0 < 1 << (128 - r) && q0 >= 1 << (127 - r), "r = {r}");
        assert_eq!(
            pow_mod(u128::from(prime.witness), (q0 - 1) / 2, q0),
            q0 - 1,
            "r = {r}"
        );
    }
    assert_eq!(wide_mul(u128::MAX, u128::MAX), (u128::MAX - 1, 1));
}

// keep: (e) Prime admission rejects insufficient projection security
#[test]
fn prime_policy_checks_the_projection_and_worst_case_fq_site() {
    let sites = FqSites {
        joint: 1,
        outer_rounds: 0,
        inner_rounds: 0,
    };
    let low = 1u128 << (128 - BITZ_PRIME_MAX_BITS);
    let fixed = |q0| PrimeSource::Fixed {
        r_max: 1,
        q0,
        witness: 1,
    };
    assert!(fixed(low).admissible(sites).unwrap());
    assert!(!fixed(low - 1).admissible(sites).unwrap());
    let sampled = |low, projection_grind| PrimeSource::Sampled {
        r_max: 1,
        eighths: 2,
        low,
        high: 4 * low,
        projection_grind,
    };
    assert!(sampled(low, BITZ_PRIME_MAX_BITS as u8)
        .admissible(sites)
        .unwrap());
    assert!(!sampled(low - 1, 0).admissible(sites).unwrap());
    assert!(!sampled(low, BITZ_PRIME_MAX_BITS as u8 + 1)
        .admissible(sites)
        .unwrap());
}

// keep: (e) Planner rejects invalid shapes and version limits
#[test]
fn rejects_shapes_and_versions_outside_the_planner() {
    let version = BitzVersion::DEFAULT;
    let mut counts = [0u64; IntegerClass::COUNT];
    assert_eq!(
        plan(&IntegerShape { counts, log_T: 20 }, &version),
        Ok(None)
    );
    counts[0] = 1000;
    assert_eq!(
        plan(&IntegerShape { counts, log_T: 0 }, &version),
        Err(PlanError::TraceLength(0))
    );
    let log_T = 32;
    assert_eq!(
        plan(&IntegerShape { counts, log_T }, &version),
        Err(PlanError::TraceExponentTooLarge { log_T })
    );
    assert_eq!(
        plan_bigint_records(&Default::default(), &Default::default(), log_T),
        Err(PlanError::TraceExponentTooLarge { log_T })
    );
    let shape = IntegerShape { counts, log_T: 20 };
    let tight = BitzVersion {
        work_budget: 1000,
        ..version
    };
    assert_eq!(model_plan(&shape, &tight), Err(PlanError::NoSchedule));
    // At 2^16 MUL records, every schedule within budget needs auxiliary symbols.
    let mut many = [0u64; IntegerClass::COUNT];
    many[0] = 1 << 16;
    let many = IntegerShape {
        counts: many,
        log_T: 20,
    };
    let selected = plan(&many, &version).unwrap().unwrap();
    assert_eq!(selected.schedule.levels.len(), 4);
    assert_eq!(selected.schedule.work, 65_952);
    let no_symbols = BitzVersion {
        aux_symbol_cap: 0,
        ..version
    };
    assert_eq!(model_plan(&many, &no_symbols), Err(PlanError::NoSchedule));
    let huge = IntegerShape {
        counts: [1 << 30; IntegerClass::COUNT],
        log_T: LOG_T_MAX,
    };
    assert!(matches!(
        plan(&huge, &version),
        Err(PlanError::LayoutTooLarge { limit: 36, .. })
    ));
    let broken = BitzVersion {
        aux_rate_log_max: 11,
        ..version
    };
    assert!(matches!(
        plan(&shape, &broken),
        Err(PlanError::InvalidVersion(_))
    ));
    let planned = plan(&shape, &version).unwrap().unwrap();
    let schedule = &planned.schedule;
    let outside = match schedule.prime {
        PrimeSource::Fixed { q0, .. } => q0 + 2,
        PrimeSource::Sampled { high, .. } => high,
    };
    assert_eq!(
        schedule.prime.fq_grind(schedule.sites, outside),
        Err(PlanError::PrimeOutsideSource)
    );
}

/// Each bounded tunable at its bound passes `check`, one past it is rejected, and so is the
/// version that wrapped before the domain existed: one MULW record at `R_LOG_CAP = 1` with a
/// GKR round constant of 2^63, whose six rounds once priced to 2,203 units in release builds.
// keep: (b) Work-price validation prevents wrapped GKR costs
#[test]
fn rejects_versions_outside_the_domain() {
    let mut counts = [0u64; IntegerClass::COUNT];
    counts[IntegerClass::ALL
        .iter()
        .position(|&c| c == IntegerClass::Mulw)
        .unwrap()] = 1;
    let shape = IntegerShape { counts, log_T: 1 };
    let invalid = |version: &BitzVersion| {
        matches!(
            model_plan(&shape, version),
            Err(PlanError::InvalidVersion(_))
        )
    };
    let wrapped = BitzVersion {
        r_log_cap: 1,
        gkr_round_h: [1 << 63; 2],
        ..BitzVersion::DEFAULT
    };
    assert!(invalid(&wrapped));
    let bound = 1u64 << 16;
    let setters: [fn(&mut BitzVersion, u64); 14] = [
        |v, x| v.weights.h.num = x,
        |v, x| v.weights.h.den = x,
        |v, x| v.weights.fq.num = x,
        |v, x| v.weights.fq.den = x,
        |v, x| v.weights.exp.num = x,
        |v, x| v.weights.exp.den = x,
        |v, x| v.weights.perm.num = x,
        |v, x| v.weights.perm.den = x,
        |v, x| v.weights.trial_division.num = x,
        |v, x| v.weights.trial_division.den = x,
        |v, x| v.gkr_round_h[0] = x,
        |v, x| v.gkr_round_h[1] = x,
        |v, x| v.gkr_layer_h[0] = x,
        |v, x| v.gkr_layer_h[1] = x,
    ];
    for (i, set) in setters.iter().enumerate() {
        let mut at = BitzVersion::DEFAULT;
        set(&mut at, bound);
        assert_eq!(at.check(), Ok(()), "setter {i} at the bound");
        let mut past = BitzVersion::DEFAULT;
        set(&mut past, bound + 1);
        assert!(invalid(&past), "setter {i} past the bound");
    }
    for (i, set) in setters
        .iter()
        .enumerate()
        .filter(|(i, _)| i % 2 == 1 && *i < 10)
    {
        let mut zero = BitzVersion::DEFAULT;
        set(&mut zero, 0);
        assert!(invalid(&zero), "setter {i}: zero denominator");
    }
    let sampler = |mr_bases, liar_inverse| BitzVersion {
        sampler: SamplerVersion {
            mr_bases,
            liar_inverse,
        },
        ..BitzVersion::DEFAULT
    };
    assert_eq!(sampler(70, 4).check(), Ok(()));
    for bases in [0, 69, 71, bound as u32, bound as u32 + 1] {
        assert!(invalid(&sampler(bases, 4)), "MR bases {bases}");
    }
    for inverse in [1, 3, 5, bound as u32, bound as u32 + 1] {
        assert!(invalid(&sampler(70, inverse)), "liar inverse {inverse}");
    }
    // The widest M advice is 64 bits, so P7 needs 64 + MAX_CHUNKS - 1 = 75 record bits.
    let least = 64 + MAX_CHUNKS as u32 - 1;
    for (record_bits, admitted) in [(least, true), (least - 1, false), (32, false)] {
        let version = BitzVersion {
            record_bits,
            ..BitzVersion::DEFAULT
        };
        assert_eq!(!invalid(&version), admitted, "record_bits {record_bits}");
    }
}

/// The largest admitted layouts plan through P6 and the work total at the weight and GKR bounds,
/// with pairwise coprime denominators, unbounded caps, and with zero weights. Test builds check
/// overflow, so an unchecked sum that exceeded its range would panic here.
// keep: (e) Planner handles bounded extremes and rejects unsupported shapes
#[test]
fn plans_without_overflow_across_the_domain() {
    let bound = 1u64 << 16;
    let largest = BitzVersion {
        work_budget: u64::MAX,
        aux_symbol_cap: u64::MAX,
        aux_symbol_target: u64::MAX,
        // Rates 2^-1..2^-4 have closing rows at every capacity, so pricing runs to the end.
        aux_rate_log_max: 4,
        // The largest admitted width: the narrowest M advice (32) plus `2^(MAX_CHUNK_BITS + 1) - 2`.
        record_bits: 32 + (1 << (MAX_CHUNK_BITS + 1)) - 2,
        weights: WorkWeights {
            h: Weight::new(bound, bound),
            fq: Weight::new(bound, bound - 1),
            exp: Weight::new(bound, bound - 3),
            perm: Weight::new(bound, bound - 15),
            trial_division: Weight::new(bound, bound - 5),
        },
        gkr_round_h: [bound; 2],
        gkr_layer_h: [bound; 2],
        ..BitzVersion::DEFAULT
    };
    let free = BitzVersion {
        weights: WorkWeights {
            h: Weight::new(0, 1),
            fq: Weight::new(0, 1),
            exp: Weight::new(0, 1),
            perm: Weight::new(0, 1),
            trial_division: Weight::new(0, 1),
        },
        gkr_round_h: [0; 2],
        gkr_layer_h: [0; 2],
        ..largest
    };
    let class = |name: IntegerClass| IntegerClass::ALL.iter().position(|&c| c == name).unwrap();
    let shape = |entries: &[(IntegerClass, u64)], log_T: u8| {
        let mut counts = [0u64; IntegerClass::COUNT];
        for &(name, count) in entries {
            counts[class(name)] = count;
        }
        IntegerShape { counts, log_T }
    };
    // The largest admitted layouts (log N 31 and 32), every class, and every class at a size
    // P1 rejects.
    let shapes = [
        shape(&[(IntegerClass::Mul, 1 << 24)], LOG_T_MAX),
        shape(&[(IntegerClass::Remw, 1 << 24)], LOG_T_MAX),
        shape(
            &[(IntegerClass::Divu, 1 << 22), (IntegerClass::Remw, 1 << 22)],
            LOG_T_MAX,
        ),
        shape(&[(IntegerClass::Secp256k1MulMod, 1 << 20)], LOG_T_MAX),
        IntegerShape {
            counts: [1; IntegerClass::COUNT],
            log_T: LOG_T_MAX,
        },
    ];
    let too_large = IntegerShape {
        counts: [1 << 30; IntegerClass::COUNT],
        log_T: LOG_T_MAX,
    };
    let overflow = IntegerShape {
        counts: [1 << 40; IntegerClass::COUNT],
        log_T: LOG_T_MAX,
    };
    assert_eq!(largest.check(), Ok(()));
    assert_eq!(free.check(), Ok(()));
    for version in [&largest, &free, &BitzVersion::DEFAULT] {
        for shape in &shapes {
            let result = model_plan(shape, version);
            assert!(
                matches!(result, Ok(Some(_))),
                "{shape:?} under {version:?}: {result:?}"
            );
        }
        assert!(matches!(
            model_plan(&too_large, version),
            Err(PlanError::LayoutTooLarge { .. })
        ));
        assert_eq!(model_plan(&overflow, version), Err(PlanError::Overflow));
    }
}

/// At the least admitted record width, P7 falls back (no chunk count fits) only at
/// `log_T >= MAX_CHUNKS`, so its bound `min(MAX_CHUNKS, log_T)` is `MAX_CHUNKS = 12`.
// keep: (d) P7 uses the maximum chunk count when no layout fits
#[test]
fn pointer_fallback_is_max_chunks_on_the_domain() {
    let version = BitzVersion {
        record_bits: 64 + MAX_CHUNKS as u32 - 1,
        ..BitzVersion::DEFAULT
    };
    assert_eq!(version.check(), Ok(()));
    let mut fallbacks = 0;
    for class in IntegerClass::ALL.iter().filter(|c| c.is_m()) {
        let advice = class.descriptor().advice_bits;
        for log_T in 1..=LOG_T_MAX {
            let (chunks, pointer_bits) = pointer_chunks_and_bits(log_T, advice, &version);
            let bits = u128::from(advice) + pointer_bits;
            if bits > u128::from(version.record_bits) {
                fallbacks += 1;
                assert_eq!(
                    usize::from(chunks),
                    MAX_CHUNKS,
                    "{class:?} at log T {log_T}"
                );
            }
        }
    }
    assert!(fallbacks > 0);
}

// keep: (c) independent geometry vectors check that narrow records leave room for wider pointers.
#[test]
fn unified_m_placement_matches_the_python_reference() {
    let vectors = vectors();
    for case in vectors["unified_m_placement"].as_array().unwrap() {
        let [bytecode, ram] = ["log_k_bytecode", "log_k_ram"].map(|key| int(&case[key]) as usize);
        // The reference models M alone beside the narrowest native layout.
        let layout =
            Layout::new_with_configuration(bytecode, ram, 0, Configuration::RV64I.with(Addon::M))
                .unwrap()
                .with_read_address_counts(MAX_CHUNKS.min(bytecode), MAX_CHUNKS.min(ram))
                .unwrap();
        assert_eq!(layout.used_columns() as u64, int(&case["native_columns"]));
        let counts = MOpcode::ALL.map(|opcode| {
            optional(&case["counts"][CLASS_NAMES[opcode as usize]]).unwrap_or_default()
        });
        let placement =
            RecordPlacement::new(&layout, int(&case["log_t"]) as u32, &counts, &[]).unwrap();
        let advice = placement.advice();
        let stride = advice.map_or(0, |advice| 1 << advice.shared_log_stride());
        let [upper_stride, upper_slots] = advice
            .and_then(|advice| advice.upper_log_stride().zip(advice.upper_log_records()))
            .map_or([0; 2], |(stride, slots)| [1 << stride, 1 << slots]);
        let [pointer_cells, chunks] = placement.pointer().map_or([0; 2], |pointer| {
            [pointer.committed_bits(), pointer.widths().len()]
        });
        assert_eq!(
            [
                stride,
                upper_stride,
                upper_slots,
                pointer_cells,
                chunks,
                placement.geometry().committed_sheets() as usize
            ],
            [
                "advice_stride",
                "upper_stride",
                "upper_slots",
                "pointer_cells",
                "pointer_chunks",
                "committed_sheets"
            ]
            .map(|key| int(&case[key]) as usize),
            "{counts:?}"
        );
    }
}

mod schedules;
