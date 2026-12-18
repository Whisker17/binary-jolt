use std::io;
use std::io::Write;
use std::mem::size_of;

use crate::reducer::REFERENCE_FAMILY_CAPACITY;
use binary_jolt_arith::integer::placement::RecordPlacement;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{Addon, Bytecode, Configuration, Layout};
use binary_jolt_cuda::device::whir::trace_retains_codeword;
use binary_jolt_cuda::device::{whir, ExpandCapacity};
use binary_jolt_cuda::{fits, Shape, DEVICE_BYTES};
use binary_jolt_pcs::backend::CheckedCommitShape;
use binary_jolt_verifier::bitz::{auxiliary::AuxSource, prepared::PreparedInteger};
use binary_jolt_verifier::commitment::{BitsGeometry, StaticGeometry};
use binary_jolt_verifier::key::FamilyEntry;
use binary_jolt_verifier::statement::FamilyDescriptor;
use binary_jolt_verifier::whir::params::{ParameterSet, TraceOpening};
use jolt_field::F128;
use serde_json::{json, Value};

use super::continuations::{self, LOG_T};
use super::shape::{declare_memory, Probe};
use super::timing::{prove_timed, Recorder};
use super::workload::{prepare_case, Case};
use super::{debug, mib, workloads, Failure, Options, GIB};

/// The log T of every `--budget-only` shape.
const BUDGET_LOG_TS: [u32; 6] = [18, 20, 22, 24, 25, 26];
const BUDGET_LOG_CYCLES_PER_M_RECORD: u32 = 6;
/// Stress the arena at the extended benchmark size, including for configurations
/// whose registered proofs require smaller images.
const BUDGET_LOG_IMAGE_WORDS: usize = 22;
const BUDGET_LOG_K_BYTECODE: usize = 16;
const BUDGET_LOG_K_RAM: usize = 25;
/// The `spartan.outer` peak per cycle that `estimate` budgets in
/// `src/device/budget/admission.rs`.
const OUTER_BYTES_PER_CYCLE: u64 = 73;
/// The budgeted `spartan.outer` peak at log T 26.
const OUTER_T26_BYTES: f64 = 4.56 * GIB;

pub(super) fn budget_counts(log_t: u32, bitz: bool) -> [u64; MOpcode::ALL.len()] {
    if bitz {
        let per_opcode = 1_u64 << (log_t - BUDGET_LOG_CYCLES_PER_M_RECORD - 2);
        MOpcode::ALL.map(|opcode| match opcode {
            MOpcode::MUL | MOpcode::MULH | MOpcode::DIV | MOpcode::REM => per_opcode,
            _ => 0,
        })
    } else {
        let live = 1_u64 << (log_t - 2);
        MOpcode::ALL.map(|opcode| if opcode == MOpcode::MUL { live } else { 0 })
    }
}

fn budget_integer(layout: &Layout, log_t: u32, bitz: bool) -> Result<FamilyDescriptor, Failure> {
    let counts = budget_counts(log_t, bitz);
    let entries = FamilyEntry::of(layout.configuration());
    FamilyDescriptor::new(
        layout,
        log_t as usize,
        &entries,
        &vec![0; FamilyEntry::exponent_entries(&entries).count()],
    )
    .and_then(|families| families.with_integer_counts(&counts))
    .map_err(debug)
}

/// Plans every `--budget-only` shape, writing one JSON object per shape to
/// `out`, and returns the failed checks.
pub(super) fn budget(out: &mut impl Write, options: &Options) -> Result<Vec<String>, Failure> {
    let mut failures = Vec::new();
    if let Some(log_t) = continuations::selected(options)? {
        continuations::budget(log_t, out)?;
        return Ok(failures);
    }
    if options.filter.is_none() {
        continuations::budget(LOG_T, out)?;
    }
    let mut stderr = io::stderr().lock();
    for (workload, config, configuration, family_shift) in [
        ("rv64i", "rv64i", Configuration::RV64I, None),
        (
            "mixed_rv64im",
            "rv64im",
            Configuration::RV64I.with(Addon::M),
            Some(2),
        ),
        (
            "scoped_eth_block",
            "mask63",
            Configuration::ALL_ON.with(Addon::Xbigint),
            Some(2),
        ),
        (
            "mixed_rv64im_bitz",
            "rv64im",
            Configuration::RV64I.with(Addon::M),
            Some(BUDGET_LOG_CYCLES_PER_M_RECORD),
        ),
    ] {
        // Keep the largest guest workload, with a small padding domain that
        // suffices to collect the registered router inputs.
        let sample = Case {
            workload,
            config,
            configuration,
            log_t: 12,
            device_records: false,
            real: None,
        };
        let (fixture, _) = prepare_case(&sample, Case::iterations(26))?;
        let probe = Probe::for_case(&sample, 0);
        let _ = prove_timed(&Recorder::default(), &fixture, &probe)?;
        let layout = Layout::new_with_configuration(
            BUDGET_LOG_K_BYTECODE,
            BUDGET_LOG_K_RAM,
            0,
            configuration,
        )
        .map_err(debug)?;
        let bytecode = Bytecode::with_rows_for_test(
            fixture.preprocessing.bytecode().decoded_rows().to_vec(),
            &layout,
        );
        let family = configuration.m().then_some(REFERENCE_FAMILY_CAPACITY);
        for log_t in BUDGET_LOG_TS {
            let bitz_budget = workload == "mixed_rv64im_bitz";
            let families = (config == "rv64im")
                .then(|| budget_integer(&layout, log_t, bitz_budget))
                .transpose()?;
            let layout = families.as_ref().map_or(&layout, FamilyDescriptor::layout);
            let placement = families
                .as_ref()
                .and_then(FamilyDescriptor::integer_placement);
            let m_record_domain = placement.and_then(RecordPlacement::log_records);
            let family_domains = family_shift
                .filter(|_| m_record_domain.is_none())
                .map_or(Vec::new(), |shift| vec![log_t - shift]);
            let sheets = placement.map_or(1, |placement| placement.geometry().committed_sheets());
            let opening = if bitz_budget {
                let statics = StaticGeometry::configured(
                    configuration,
                    BUDGET_LOG_K_BYTECODE,
                    BUDGET_LOG_IMAGE_WORDS,
                )
                .map_err(debug)?;
                TraceOpening::Committed { statics }
            } else {
                TraceOpening::Public
            };
            let commit = CheckedCommitShape::trace(
                BitsGeometry {
                    log_rows: log_t as usize + sheets.ilog2() as usize,
                },
                ParameterSet::trace(1).map_err(debug)?,
                opening,
            )
            .map_err(debug)?;
            let mut shape = Shape::new(log_t, u32::try_from(sheets)?, family_domains.clone());
            shape.estimate_integer_records(m_record_domain);
            shape.commit(&commit).map_err(debug)?;
            let estimated = fits(&shape).map_err(debug)?;
            let bitz = families
                .as_ref()
                .filter(|_| bitz_budget)
                .map(PreparedInteger::new)
                .transpose()
                .map_err(debug)?;
            if let Some(prepared) = &bitz {
                shape.bitz(prepared).map_err(debug)?;
            }
            shape.outer(1 << (log_t - 12)).map_err(debug)?;
            let outer = shape
                .outer_bytes()
                .ok_or("the shape declared no outer tables")?;
            let outer_budget = OUTER_BYTES_PER_CYCLE << log_t;
            shape
                .expand(ExpandCapacity::for_trace(
                    log_t,
                    layout.configuration().zicclsm(),
                    1 << layout.log_K_bytecode(),
                ))
                .map_err(debug)?;
            probe.declare_routers(&mut shape, layout, &bytecode)?;
            declare_memory(&mut shape, layout, BUDGET_LOG_IMAGE_WORDS)?;
            if let Some(placement) = placement {
                shape.records(placement).map_err(debug)?;
            }
            let image = shape
                .memory_image_bytes()
                .ok_or("the shape declared no image tables")?;
            shape.reduce_cycles(layout, family).map_err(debug)?;
            let label = format!("{workload} log T {log_t}");
            if outer > outer_budget {
                failures.push(format!(
                    "{label}: outer tables {outer} B > {outer_budget} B"
                ));
            }
            if log_t == 26 && outer as f64 > OUTER_T26_BYTES {
                failures.push(format!("{label}: outer tables {outer} B > 4.56 GiB"));
            }
            let planned = fits(&shape);
            let mut line = json!({
                "workload": workload,
                "config": config,
                "log_t": log_t,
                "committed_sheets": sheets,
                "family_domain_exponents": family_domains,
                "m_record_domain_exponent": m_record_domain,
                "record_pointer_widths": placement
                    .and_then(RecordPlacement::pointer)
                    .map(|pointer| pointer.widths()),
                "record_projection_spans": placement
                    .and_then(RecordPlacement::record_rects)
                    .map(|(_, rects)| {
                        rects
                            .spans()
                            .iter()
                            .map(|span| [span.log_records, span.log_width, span.rect.log_columns])
                            .collect::<Vec<_>>()
                    }),
                "outer_bytes": outer,
                "outer_gib": outer as f64 / GIB,
                "outer_budget_bytes": outer_budget,
                "log_k_bytecode": layout.log_K_bytecode(),
                "log_k_ram": layout.log_K_ram(),
                "expand_bytes": shape.expand_bytes(),
                "log_image_words": BUDGET_LOG_IMAGE_WORDS,
                "memory_image_bytes": image,
                "estimated_arena_bytes": estimated.bytes(),
                "device_bytes": DEVICE_BYTES,
            });
            if let Some(prepared) = &bitz {
                line["bitz_records"] = json!(prepared.shape().counts.iter().sum::<u64>());
                line["bitz_arithmetic_tables"] = json!(prepared.plan().is_some());
            }
            let summary = match &planned {
                Ok(plan) => {
                    if !whir::admits(plan, &commit) {
                        failures.push(format!("{label}: plan does not admit the WHIR commit"));
                    }
                    if plan.bytes() >= DEVICE_BYTES {
                        failures.push(format!("{label}: arena {} B", plan.bytes()));
                    }
                    let region_bytes = |name| {
                        plan.regions()
                            .iter()
                            .find(|(region, _)| region.name == name)
                            .map(|(region, _)| region.bytes)
                    };
                    for estimate in [
                        "router.slots",
                        "router.cycles native and links",
                        "memory trace",
                        "bytecode groups",
                        "memory.read",
                        "memory.value",
                        "memory.bytecode",
                        "cross-batch Inc",
                        "cross-batch RAM addresses",
                        "checkpoint and value tape A",
                        "checkpoint and value tape B",
                        "initial RAM image",
                        "final RAM image",
                    ] {
                        if region_bytes(estimate) != Some(0) {
                            failures.push(format!("{label}: duplicate {estimate} estimate"));
                        }
                    }
                    if m_record_domain.is_some() && region_bytes("family records") != Some(0) {
                        failures.push(format!("{label}: duplicate M record estimate"));
                    }
                    let trace_codeword = commit.codeword_len() * size_of::<F128>();
                    if region_bytes("WHIR commit codeword") != Some(trace_codeword as u64) {
                        failures.push(format!("{label}: incorrect level-zero trace codeword size"));
                    }
                    if let Some(source) = bitz.as_ref().and_then(PreparedInteger::auxiliary) {
                        let auxiliary = CheckedCommitShape::trace(
                            source.geometry(),
                            source.parameters(),
                            AuxSource::OPENING,
                        )
                        .map_err(debug)?;
                        let aux_codeword = auxiliary.codeword_len() * size_of::<F128>();
                        if region_bytes("auxiliary WHIR codeword") != Some(aux_codeword as u64) {
                            failures.push(format!(
                                "{label}: incorrect level-zero auxiliary codeword size"
                            ));
                        }
                    }
                    if log_t == 26 && !trace_retains_codeword(plan) {
                        failures.push(format!("{label}: plan loses the level-zero codeword"));
                    }
                    let regions: Vec<Value> = plan
                        .regions()
                        .iter()
                        .map(|(region, offset)| {
                            json!({
                                "name": region.name,
                                "bytes": region.bytes,
                                "mib": mib(region.bytes),
                                "first_stage": region.first,
                                "last_stage": region.last,
                                "estimated": region.estimated,
                                "offset": offset,
                            })
                        })
                        .collect();
                    line["fits"] = json!(true);
                    line["arena_bytes"] = json!(plan.bytes());
                    line["arena_gib"] = json!(plan.bytes() as f64 / GIB);
                    line["upload_bytes"] = json!(plan.upload_bytes());
                    line["regions"] = json!(regions);
                    format!(
                        "fits: arena {:.3} GiB (estimate {:.3} GiB)",
                        plan.bytes() as f64 / GIB,
                        estimated.bytes() as f64 / GIB
                    )
                }
                Err(refusal) => {
                    failures.push(format!("{label}: refused: {refusal:?}"));
                    line["fits"] = json!(false);
                    line["refusal"] = json!(format!("{refusal:?}"));
                    format!("refused: {refusal:?}")
                }
            };
            writeln!(out, "{line}")?;
            writeln!(
                stderr,
                "{label}: {summary}; spartan.outer {:.3} GiB (budget {:.3} GiB); \
                 memory.image {:.1} MiB",
                outer as f64 / GIB,
                outer_budget as f64 / GIB,
                mib(image)
            )?;
        }
    }
    workloads::budget(out, &mut stderr, &mut failures)?;
    Ok(failures)
}
