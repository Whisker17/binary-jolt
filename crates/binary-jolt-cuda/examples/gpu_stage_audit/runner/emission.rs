//! One complete mask-63 T26 cut. The prologue replaces the first loop iteration.

use std::io::{self, Write};

use binary_jolt_arith::{Addon, Configuration, TraceExponent};
use binary_jolt_isa::{BigintFlavour, DecodeMode, KeccakCall};
use binary_jolt_prover::{
    continuation::ChunkBuilder, prover::ProverPreprocessing, test_programs::asm,
};
use binary_jolt_tracer::BinaryJoltProgram;
use binary_jolt_verifier::{
    admission::{descriptor::rows, Admission, DescriptorPolicy},
    hash_suite::HashSuite,
    statement::Statement,
    whir::{params::ParameterSet, WhirBits},
};
use common::jolt_device::{JoltDevice, MemoryConfig};
use serde_json::json;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

use super::super::{stage_report::peak_rss_mib, timing::ms, Failure};

pub(super) const LABEL: &str = "rv64_cut_emission/mask63/T26";
const SEGMENTS: usize = 1 << 16;
const PASSES: usize = SEGMENTS - 1;

pub(super) fn selected(max_log_t: u8, filter: Option<&str>) -> bool {
    max_log_t >= 26 && filter.is_none_or(|filter| LABEL.contains(filter))
}

// ladder_k(2) visits 1, 2, 4, 8, then four capacities per doubling.
// Six domains reach 2^16 - 1. The 12-per-pass domain reaches 12 * (2^16 - 1),
// two steps past 2^19. Aggregate M trips 1, 2, 3, 5, 9 and 33 coincide with
// domain growth. Trip 33 raises the third M domain's capacity from 10 to 12.
const DOMAIN_TRIPS: u64 = 6 * (4 + 4 * (16 - 3)) + (4 + 4 * (19 - 3) + 2);
const M_TRIPS: u64 = 19;
const EVALUATIONS: u64 = 1 + DOMAIN_TRIPS + M_TRIPS - 6;
// Keccak caps probe on the first call and at 2^8 + 1 through 2^15 + 1.
const CAP_TRIPS: u64 = 1 + (16 - 8);
// The first crossing needs a per-class declaration. Only genesis fits
// natively, with one joint fit for each role.
const FULL: u64 = EVALUATIONS;
const NATIVE: u64 = 1;
const JOINT: u64 = 2 * NATIVE;

fn program() -> Result<Vec<u8>, Failure> {
    let mut words = vec![
        asm::auipc(10, 1 << 15),
        asm::addi(11, 10, 256),
        asm::addi(12, 10, 512),
        asm::addi(5, 0, 3),
        asm::addi(31, 0, 1),
        asm::slli(31, 31, 16),
        asm::addi(31, 31, -1),
    ];
    words.resize(1024, asm::addi(4, 4, 1));
    words.extend([
        asm::sd(10, 5, 769),
        asm::ld(6, 10, 769),
        KeccakCall::KeccakF.word(),
        asm::addi(10, 10, 1024),
    ]);
    let product = BigintFlavour::from_index(0).ok_or("missing bigint class")?;
    words.extend([product.word(); 12]);
    words.extend([
        asm::addi(10, 10, -1024),
        0x0252_8333,
        0x0252_b333,
        0x0252_d333,
    ]);
    words.resize(2046, asm::addi(4, 4, 1));
    words.extend([
        asm::addi(31, 31, -1),
        asm::bne(31, 0, -4092),
        asm::jolt_success(),
    ]);
    Ok(build_elf64(&words, &[], StrtabOrder::GnuLd))
}

const FORECAST_NS: u128 = 3_000_000;
const EMISSION_LIMIT_NS: i128 = 6_000_000;
const BOUNDARY_LIMIT_NS: u128 = 2_000_000;

#[derive(Clone, Copy)]
struct Timing {
    emission: i128,
    probes: i128,
    boundary: u128,
}

impl Timing {
    fn over_limit(self) -> bool {
        self.emission > EMISSION_LIMIT_NS || self.probes > EMISSION_LIMIT_NS
    }

    fn boundary_over_limit(self) -> bool {
        self.boundary > BOUNDARY_LIMIT_NS
    }

    // The subtraction cannot resolve a forecast-sized signal if reversing
    // order changes it by more than the forecast, or a nested probe exceeds it.
    fn inconclusive(self, other: Self) -> bool {
        self.emission < self.probes
            || other.emission < other.probes
            || self.emission.abs_diff(other.emission) > FORECAST_NS
    }
}

pub(super) fn audit(sink: &mut impl Write) -> Result<(), Failure> {
    let config = Configuration::ALL_ON.with(Addon::Xbigint);
    let row = rows::scoped_eth_block_for(config, HashSuite::Sha3_256)?;
    let policy = DescriptorPolicy::with_continuations(row.fields().statement_caps.chunk_count_max);
    let admission = Admission::admit(policy, &row.encode())?;
    let elf = program()?;
    let memory = MemoryConfig {
        max_input_size: 0,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 32,
        stack_size: 256,
        heap_size: 1 << 28,
        program_size: None,
    };
    let (prep, admitted) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
        &elf,
        memory,
        DecodeMode::DataHoles,
        (),
        true,
        config,
        &admission,
    )?;
    let memory = admitted.memory_config();
    let program = BinaryJoltProgram::from_elf_bytes_with_profile(elf, config.source_profile());
    let statement = Statement {
        device: JoltDevice::new(&memory),
        continuation: None,
    };
    let parameters = ParameterSet::default();
    let reserve = [
        SEGMENTS,
        PASSES * (4 + 25 + 12 * 12),
        PASSES * 13,
        PASSES * (25 + 12 * 4),
    ];
    let run = |guest_first| {
        let metrics = ChunkBuilder::new(
            &prep,
            &statement,
            TraceExponent::literal::<26>(),
            None,
            &parameters,
        )?
        .audit_cut_emission_ordered(&program, memory, &[1, 3], reserve, guest_first)?;
        if metrics.segments != SEGMENTS
            || metrics.placement_misses != EVALUATIONS
            || metrics.transitions != EVALUATIONS
            || metrics.placement.full != FULL
            || metrics.placement.fallbacks != FULL - 1
            || metrics.placement.native_refits != NATIVE
            || metrics.placement.joint_refits != JOINT
            || metrics.reasons != [1, DOMAIN_TRIPS, M_TRIPS, 1, 1, CAP_TRIPS]
            || metrics.rollbacks != 0
            || metrics.replayed_rows != 0
        {
            return Err(
                format!("unexpected T26 capture geometry or scalar replay: {metrics:?}").into(),
            );
        }
        let timing = Timing {
            emission: metrics.emission_ns(),
            probes: metrics.probe_time.as_nanos() as i128,
            boundary: metrics.boundary_time.as_nanos(),
        };
        Ok::<_, Failure>((metrics, timing))
    };
    // One full warm-up in each order, then two balanced AB/BA replicates.
    for pair in 0..3 {
        let warm = pair != 0;
        let (ab, a) = run(true)?;
        let (ba, b) = run(false)?;
        for (guest_first, metrics, timing, other) in [(true, ab, a, b), (false, ba, b, a)] {
            let sample = 2 * pair + usize::from(!guest_first);
            let [first, domain, integer, ram, access, cap] = metrics.reasons;
            let guest = metrics.guest_time.ok_or("missing paired guest")?;
            let boundary = metrics.boundary_time;
            let emission = timing.emission as f64 / 1e6;
            let residual = metrics.residual_ns() as f64 / 1e6;
            let inconclusive = timing.inconclusive(other);
            let placements = metrics.placement_misses;
            let incremental_time = metrics
                .placement_time
                .checked_sub(metrics.placement.full_time)
                .ok_or("full placement time exceeds total placement time")?;
            for (name, elapsed, count) in [
                ("trace.guest", ms(guest), 1),
                ("trace.cut.emission", emission, 1),
                ("trace.cut.boundary", ms(boundary), metrics.rollbacks as u64),
                (
                    "trace.cut.placement",
                    ms(metrics.placement_time),
                    placements,
                ),
                (
                    "trace.cut.probes",
                    ms(metrics.probe_time),
                    metrics.transitions,
                ),
                ("trace.cut.close", ms(metrics.close_time), 1),
            ] {
                let mut record = json!({
                    "workload": format!("rv64_cut_emission/sample-{sample}"), "config":"mask63",
                    "log_t":26, "warm":warm, "sample":sample, "pair":pair, "guest_first":guest_first, "kind":"host", "stage":name,
                    "cpu_ms":elapsed, "gpu_ms":null, "count":count, "top_level":false,
                    "peak_rss_mib":peak_rss_mib(), "measured_vram_mib":null, "planned_vram_mib":null,
                    "segments":metrics.segments, "placement_evaluations":placements,
                    "full":metrics.placement.full, "fallbacks":metrics.placement.fallbacks,
                    "incremental":placements-metrics.placement.full,
                    "full_ms":ms(metrics.placement.full_time),
                    "incremental_ms":ms(incremental_time),
                    "native_refits":metrics.placement.native_refits, "joint_refits":metrics.placement.joint_refits,
                    "native_fit_ms":ms(metrics.placement.native_time), "joint_fit_ms":ms(metrics.placement.joint_time),
                    "triggers":metrics.transitions, "reasons":{
                        "first":first, "domain":domain, "integer":integer, "ram":ram, "access":access, "cap":cap
                    },
                    "rollbacks":metrics.rollbacks, "replayed_rows":metrics.replayed_rows,
                    "retry_ms":ms(metrics.retry_time), "retries":metrics.retries,
                    "instrumented_ms":ms(metrics.guest_and_emission), "paired_delta_ms":emission,
                    "probe_ms":ms(metrics.probe_time), "residual_ms":residual,
                    "emission_over_limit":timing.over_limit(), "boundary_over_limit":timing.boundary_over_limit(),
                });
                record["order_spread_ms"] =
                    json!(timing.emission.abs_diff(other.emission) as f64 / 1e6);
                record["inconclusive"] = json!(inconclusive);
                record["diagnostic"] = json!(true);
                writeln!(sink, "{record}")?;
            }
            sink.flush()?;
            let message = format!("{LABEL} sample {sample} guest_first={guest_first} emission {emission:.3} ms (reference 6), probes {:.3} ms, residual {residual:.3} ms, boundary {:.3} ms (reference 2), {placements} exact placements in {:.3} ms, inconclusive={inconclusive}", ms(metrics.probe_time), ms(boundary), ms(metrics.placement_time));
            writeln!(io::stderr().lock(), "{message}")?;
        }
    }
    Ok(())
}

// keep: (c) The native audit runs the legacy rv64 filter through T26.
#[test]
fn legacy_native_filter_includes_emission() {
    assert!(selected(26, Some("rv64")));
    assert!(selected(26, Some("cut_emission")));
    assert!(selected(26, None));
    assert!(!selected(25, Some("rv64")));
    assert!(!selected(26, Some("mixed_rv64im")));
}

// keep: (c) Report overruns and unstable pairs independently, including negative deltas.
#[test]
fn timing_diagnostics_distinguish_overruns_from_uncertainty() {
    let limit = Timing {
        emission: EMISSION_LIMIT_NS,
        probes: 1_000_000,
        boundary: BOUNDARY_LIMIT_NS,
    };
    assert!(!limit.over_limit());
    assert!(!limit.boundary_over_limit());
    assert!(!limit.inconclusive(limit));
    let over = Timing {
        emission: EMISSION_LIMIT_NS + 1,
        ..limit
    };
    assert!(over.over_limit());
    assert!(!over.inconclusive(limit));
    let boundary = Timing {
        boundary: BOUNDARY_LIMIT_NS + 1,
        ..limit
    };
    assert!(boundary.boundary_over_limit());
    assert!(!boundary.over_limit());
    let probes = Timing {
        probes: EMISSION_LIMIT_NS + 1,
        ..limit
    };
    assert!(probes.over_limit());
    for emission in [-1, 2_000_000] {
        let other = Timing { emission, ..limit };
        assert!(!other.over_limit());
        assert!(limit.inconclusive(other));
        assert!(other.inconclusive(limit));
    }
    assert!(probes.inconclusive(limit));
}
