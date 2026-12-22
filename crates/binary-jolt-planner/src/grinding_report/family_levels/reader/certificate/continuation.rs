//! A canonical sample is a separate session:
//! charge it at first exposure or once, unfiltered, at verifier completion.
use std::{
    collections::{btree_map::Entry, BTreeMap},
    fmt::Write,
    fs,
    path::Path,
};

use binary_jolt_verifier::{
    admission::{
        descriptor::{rows, RegistrationDescriptor, Route, SOUNDNESS_CERTIFICATE},
        DescriptorPolicy,
    },
    continuation::Role,
    hash_suite::{digest_blocks, HashSuite},
    key::FamilyEntry,
    program::ProgramMode,
    snapshot::SnapshotIdentity,
    test_utils::snapshot_inventory::snapshot_inventory,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::{array, cell_key, domain, exponents, hex, CertificateResult, Reader, BOUND_PRECISION};
use crate::{
    compose::{endpoints, floor, milli_log2, Bound, CellInventory, Native, SegmentEnvelope},
    exact::Dyadic,
    grinding_report::family_levels::{
        bootstrap::projection_path, canonical, certified_schedules,
        render::validate_segment_coverage, whir::physical_bound,
    },
    phases::COMMIT_SAMPLE_ERROR_BITS,
    Certified, Phase, RowId,
};

struct Candidate {
    mask: u16,
    mode: ProgramMode,
    set: u16,
    route: Route,
    suites: Vec<HashSuite>,
}

/// Every advised continuation row of the catalogue, with the suites that carry it.
fn candidates() -> CertificateResult<Vec<Candidate>> {
    let mut listed = BTreeMap::<(u16, u16), Vec<HashSuite>>::new();
    for suite in HashSuite::ALL {
        for (_, row) in rows::catalogue_for_suite(suite.id())? {
            let fields = row.fields();
            if row.route() == Some(Route::AdvisedChunks) && row.permits_chunk_roles() {
                if fields.program_modes != 1 << ProgramMode::Committed as u8 {
                    return Err("advised continuation row outside committed mode".into());
                }
                listed
                    .entry((fields.configuration.mask(), fields.parameter_set))
                    .or_default()
                    .push(suite);
            }
        }
    }
    Ok(listed
        .into_iter()
        .map(|((mask, set), suites)| Candidate {
            mask,
            mode: ProgramMode::Committed,
            set,
            route: Route::AdvisedChunks,
            suites,
        })
        .collect())
}

fn scaled(value: &Dyadic) -> String {
    value.ceil_scaled(BOUND_PRECISION).to_string()
}

fn sample(phases: &[Phase]) -> CertificateResult<Dyadic> {
    match phases {
        [] => Ok(Dyadic::zero()),
        [phase] if phase.bits == 0 && phase.within_target() => {
            Ok(phase.error.ceil_at(BOUND_PRECISION))
        }
        _ => Err("invalid canonical sample phase".into()),
    }
}

fn cuts(
    certificate: &Certified,
    min: u8,
    max: u8,
) -> CertificateResult<(SegmentEnvelope, Dyadic, Vec<Value>)> {
    let mut choices = Vec::new();
    let mut samples = Dyadic::zero();
    let mut rows = Vec::new();
    for n in min..=max {
        let s = SnapshotIdentity::geometry_of(n)?.log_rows;
        let id = RowId::Snapshot { s: s.try_into()? };
        let row = certificate
            .snapshots()
            .iter()
            .find(|row| row.id == id)
            .ok_or("missing seam row")?;
        // Exact entry separates request batching from
        // the bridges. Johnson entry prices all four draws together.
        let separation = sample(&row.commit_phases())?;
        if separation > Dyadic::new(1u32.into(), COMMIT_SAMPLE_ERROR_BITS) {
            return Err("snapshot separation exceeds 2^-176".into());
        }
        let mut body = physical_bound(row.opening_phases(false));
        body.fv = body.fv.ceil_at(BOUND_PRECISION);
        let work = snapshot_inventory(Role::Last, s)?;
        let commit = work.commit;
        let cert = work.certificate;
        let inventory = CellInventory {
            absorbed_blocks: (commit.absorbed_blocks_upper_bound()
                + cert.absorbed_blocks_upper_bound()) as u64,
            squeezed_blocks: (commit.squeeze_blocks + cert.squeeze_blocks) as u64,
            max_phase_blocks: commit.max_phase_blocks.max(cert.max_phase_blocks) as u64,
            // Both session IDs and the registration/key context digest.
            other_queries: work.merkle_permutations as u64 + 3,
        };
        rows.push(json!({"s": s, "e": scaled(&separation), "H": scaled(&body.fv), "eta": scaled(&body.eta),
            "merkle": work.merkle_permutations, "roots": commit.roots + cert.roots, "commit_blocks": commit.squeeze_blocks,
            "certificate_blocks": cert.squeeze_blocks, "absorb": inventory.absorbed_blocks}));
        choices.push(SegmentEnvelope::from_bound(body, inventory)?);
        samples = samples.max(separation);
    }
    Ok((SegmentEnvelope::envelope(choices)?, samples, rows))
}

/// Four advertisements before a Middle's first draw (two snapshots,
/// advice and trace). Later moves bind at most one auxiliary or two joint
/// roots. This also bounds abandoned attempts by 4 t_psi. K <= squeezed
/// and a seal consumes a phase. Charge a private replay and an early
/// declaration even on exact entries. The common key is set up once.
/// The hash coefficient 3/2^257 depends on roots per rate block, not per
/// move: it needs at most three roots whose last byte lies in one 128-byte
/// block, and the prover's e2e `roots` tests measure three. Four per move
/// then only enlarges `v`.
fn inventory(work: CellInventory, setup: u64, early: u64) -> (u64, Value) {
    let k = work.squeezed_blocks;
    let direct = work.absorbed_blocks + k;
    let digest = work.other_queries + setup;
    let w = 4 * k + early;
    let v = direct.max((4 * digest + w).div_ceil(3));
    (
        v,
        json!({"v": v, "absorbed": work.absorbed_blocks, "squeezed": k,
        "digest_blocks": work.other_queries, "setup": setup, "early_and_setup_roots": early,
        "w": w, "max_segment_phase": work.max_phase_blocks}),
    )
}

fn chunk_work(
    row: &RegistrationDescriptor,
    role: Role,
    mut work: CellInventory,
    setup: u64,
    context: u64,
) -> CertificateResult<(u64, Value)> {
    let fields = row.fields();
    // The export's native hash allowance includes the whole program.
    // Move it out of the per-chunk inventory. The canonical descriptor,
    // static key and program are fixed before the first session.
    work.other_queries = work
        .other_queries
        .checked_sub(setup)
        .ok_or("missing native setup")?;
    let genesis = !role.has_input();
    // FamilyDescriptor::words: four words per rectangle. Each class
    // and digit needs at most a count, shape, offset and payload word.
    let policy = fields.native_policy;
    let slots = FamilyEntry::exponent_entries(&FamilyEntry::of(fields.configuration)).count();
    let framing =
        4 * (fields.record_domains.len() + slots + 3 * usize::from(policy.digit_count_max) + 8);
    let placement = size_of::<u64>() * (framing + 4 * usize::try_from(fields.caps.tiles)?);
    // Census and decode can each construct placement. Allow a third
    // replay at verification. IDs occupy one padded block apiece.
    let placement_blocks = 3 * digest_blocks(placement);
    // advice.bind already charges the context bytes plus padding as blocks.
    work.other_queries += (placement_blocks + 3) as u64;
    // Role preamble: two register files, count/PC words, advice identity,
    // protocol, registration and placement bindings. Charge whole bytes
    // as blocks across any intervening absorb/squeeze boundaries.
    work.absorbed_blocks +=
        (2 * fields.configuration.register_count() * 8 + 1024 + framing * 8) as u64;
    let (v, mut detail) = inventory(
        work,
        if genesis { setup } else { 0 },
        if genesis { 2 } else { 0 },
    );
    detail["placement_blocks"] = json!(placement_blocks);
    detail["context_blocks"] = json!(context);
    Ok((v, detail))
}

fn level(completion: &Dyadic, v: u64, blocks: u64) -> CertificateResult<(u64, Value)> {
    let mut bound = Bound::of(&[]);
    bound.eta = Dyadic::units(1u32);
    bound.fv = completion.clone();
    let (q, small, large) = endpoints(&bound, v, blocks).ok_or("no feasible query budget")?;
    let milli = milli_log2(&q);
    if q > Dyadic::new(2u32.into(), 0).pow(128) {
        return Err("four-root budget exceeds 2^128".into());
    }
    Ok((
        milli,
        json!({"C": scaled(completion), "kappa_milli": milli,
        "Q": scaled(&q), "Q_B1": scaled(&small), "B_Q": scaled(&large)}),
    ))
}

fn multiple(x: &Dyadic, n: u64) -> Dyadic {
    x * &Dyadic::new(n.into(), 0)
}

fn render(document: &Value, certificate: &Certified) -> CertificateResult<(Value, String)> {
    let mut reader = Reader::new(document);
    let mut native = BTreeMap::new();
    let mut profiles = Vec::new();
    let mut listing = String::from(
        r#"// Generated by grinding_policy --continuation-write.

#[rustfmt::skip]
#[expect(clippy::unreadable_literal, reason = "print the certified horizon in decimal")]
pub(crate) static CERTIFIED_PROFILES: &[ContinuationProfile] = &[
"#,
    );
    let mut index = String::new();
    let mut domains = BTreeMap::new();
    let mut offset = 0;
    for Candidate {
        mask,
        mode,
        set,
        route,
        suites,
    } in candidates()?
    {
        if suites.is_empty() {
            return Err("empty continuation suite set".into());
        }
        let mut listed = BTreeMap::<_, Vec<u16>>::new();
        for (i, &suite) in suites.iter().enumerate() {
            if suites[..i].contains(&suite) {
                return Err("duplicate continuation suite".into());
            }
            let mut candidates =
                rows::catalogue_for_suite(suite.id())?
                    .into_iter()
                    .filter(|(_, row)| {
                        let fields = row.fields();
                        fields.configuration.mask() == mask
                            && fields.program_modes == 1 << mode as u8
                            && fields.parameter_set == set
                            && row.permits_chunk_roles()
                            && row.hash_suite() == suite
                            && row.route() == Some(route)
                    });
            let (name, row) = candidates.next().ok_or("missing continuation domain")?;
            if candidates.next().is_some() {
                return Err("ambiguous continuation domain".into());
            }
            let key = cell_key(&row);
            let cell = array(document, "routes")?
                .iter()
                .find(|cell| cell["cell_key"] == key)
                .ok_or("missing certificate cell")?;
            if !array(cell, "descriptor_domains")?.contains(&domain(name, &row)) {
                return Err("uncovered continuation row".into());
            }
            let fields = row.fields();
            let caps = fields.statement_caps;
            // Require the compiled domain before certifying its first continuation size.
            let admitted =
                DescriptorPolicy::with_continuations(caps.chunk_count_max).admit(&row.encode())?;
            let n = u64::from(caps.chunk_count_max);
            let ram = fields.sizes.ram_bits;
            let min = u8::try_from(ram.trailing_zeros())?;
            let max = u8::try_from(ram.checked_ilog2().ok_or("missing RAM range")?)?;
            let max_snapshot = max.min(caps.snapshot_bits_max);
            let (cut, e_cut, seams) = cuts(certificate, min, max_snapshot)?;
            let (cut_v, cut_work) = inventory(cut.inventory, 0, 1);
            let mut schedules = Vec::new();
            let domains = super::super::role_domains(cell)?;
            let permitted = [Role::Single, Role::First, Role::Middle, Role::Last];
            for role in permitted {
                let label = format!("{role:?}");
                let schedule = reader.schedule(
                    cell,
                    &label,
                    domains.get(label.as_str()).ok_or("missing role")?,
                )?;
                schedules.push((role, schedule));
            }
            let e_advice = &schedules
                .iter()
                .find(|(role, _)| *role == Role::First)
                .ok_or("missing First")?
                .1
                .advice_sample;
            let samples = &multiple(&e_cut, n - 1) + e_advice;
            let certified = admitted.descriptor().fields().record_capacity_bounds()?;
            let max_record = fields
                .record_domains
                .iter()
                .map(|record| record.key_log_rows_max)
                .max()
                .unwrap_or_default();
            let family_bounds: Vec<_> =
                FamilyEntry::exponent_entries(&FamilyEntry::of(fields.configuration))
                    .map(|entry| {
                        (0..=max_record + 1)
                            .rev()
                            .find(|&e| entry.admits(e))
                            .unwrap_or_default()
                    })
                    .collect();
            let mut traces = Vec::new();
            for trace in exponents(fields.sizes.trace_bits) {
                let layout = match native.entry(trace) {
                    Entry::Occupied(entry) => entry.into_mut(),
                    Entry::Vacant(entry) => entry.insert(Native::new(trace)?),
                };
                let mut h = cut.bound.fv.clone();
                let mut union = multiple(&h, n - 1);
                let mut v = (n - 1) * cut_v;
                // A complete squeeze, including merged windows, consumes
                // at most the sum of all rounded draws in its session.
                let mut blocks = cut.inventory.squeezed_blocks;
                let mut roles = json!({});
                for (role, schedule) in &schedules {
                    let result = schedule.body(trace, layout)?;
                    let (queries, work) = chunk_work(
                        &row,
                        *role,
                        result.inventory,
                        schedule.setup,
                        schedule.context,
                    )?;
                    // Compose the published upper bounds so the ledger alone
                    // reproduces both sums and both endpoint inequalities.
                    let body = &result.bound.fv.ceil_at(BOUND_PRECISION);
                    let count = match role {
                        Role::Single => 0,
                        Role::Middle => n - 2,
                        Role::First | Role::Last => 1,
                    };
                    let fv = body + &schedule.advice_sample;
                    let mut record = json!({"count": count, "H": scaled(body), "F_V": scaled(&fv),
                        "eta": scaled(&result.bound.eta), "work": work});
                    if *role == Role::Single {
                        let (milli, single) =
                            level(&fv, queries, result.inventory.squeezed_blocks)?;
                        if milli < floor(mode) {
                            return Err("Single below floor".into());
                        }
                        record["level"] = single;
                    } else if count > 0 {
                        h = h.max(body.clone());
                        union = &union + &multiple(body, count);
                        v = v
                            .checked_add(count.checked_mul(queries).ok_or("query product")?)
                            .ok_or("query sum")?;
                        blocks = blocks.max(result.inventory.squeezed_blocks);
                    }
                    roles[format!("{role:?}")] = record;
                }
                let (milli, sealed) = level(&(&h + &samples), v, blocks)?;
                let (_, baseline) = level(&(&union + &samples), v, blocks)?;
                let eligible = milli >= floor(mode);
                if eligible {
                    listed
                        .entry((trace, min, max, n, family_bounds.clone(), certified))
                        .or_default()
                        .push(suite.id());
                }
                let capacity_bounds = certified.map(|cap| cap.min(1_u64 << trace));
                traces.push(json!({"log_T": trace, "roles": roles, "B": blocks, "V": v,
                    "capacity_bounds": capacity_bounds.as_slice(),
                    "sealed": sealed, "union": baseline, "eligible": eligible}));
            }
            profiles.push(
                json!({"key": key, "ram": [min, max], "family_bounds": family_bounds,
                "n_cap": n, "e_advice": scaled(e_advice), "e_cut": scaled(&e_cut),
                "cut": {"H": scaled(&cut.bound.fv), "F_V": scaled(&(&cut.bound.fv + &e_cut)),
                    "work": cut_work, "rows": seams}, "traces": traces}),
            );
        }
        for ((log_t, min, max, n, bounds, certified), suites) in listed {
            writeln!(
                index,
                "        (ProgramMode::{mode:?}, {mask}, {set}, {log_t}) => {offset},"
            )?;
            offset += 1;
            for &suite in &suites {
                *domains
                    .entry((mask, set, suite, mode as u8, certified))
                    .or_insert(0_u64) |= 1 << log_t;
            }
            writeln!(listing, "    ContinuationProfile {{ mode: ProgramMode::{mode:?}, configuration_mask: {mask}, suites: &{suites:?}, parameter_set: {set}, log_T: {log_t}, ram_range: {min}..={max}, family_bounds: &{bounds:?}, n_cap: {n} }},")?;
        }
    }
    listing.push_str("];

#[rustfmt::skip]
pub(crate) fn certified_profile(mode: ProgramMode, mask: u16, set: u16, log_T: u8) -> Option<&'static ContinuationProfile> {
    let index = match (mode, mask, set, log_T) {
");
    listing.push_str(&index);
    listing.push_str("        _ => return None,\n    };\n    CERTIFIED_PROFILES.get(index)\n}\n");
    listing.push_str(r#"
#[rustfmt::skip]
#[expect(clippy::unnested_or_patterns, clippy::unreadable_literal, reason = "print the complete key and exact decimal capacities")]
fn certified_domain(fields: &DescriptorFields) -> bool {
    let (traces, bounds) = match (fields.configuration.mask(), fields.parameter_set, fields.program_modes, fields.hash_suite) {
"#);
    let mut groups = BTreeMap::<_, Vec<_>>::new();
    for ((mask, set, suite, mode, certified), traces) in domains {
        groups
            .entry((traces, certified))
            .or_default()
            .push(format!("({mask}, {set}, {}, {suite})", 1 << mode));
    }
    for ((traces, certified), patterns) in groups {
        writeln!(
            listing,
            "        {} => (0x{:04x}_{:04x}_{:04x}_{:04x}, {certified:?}),",
            patterns.join(" | "),
            traces >> 48,
            (traces >> 32) & 0xffff,
            (traces >> 16) & 0xffff,
            traces & 0xffff
        )?;
    }
    listing.push_str(
        "        _ => return false,\n    };\n    fields.sizes.trace_bits & traces != 0\n        && fields.record_capacity_bounds().is_ok_and(|offered| offered.iter().zip(bounds).all(|(&cap, max)| cap <= max))\n}\n",
    );
    Ok((
        json!({"fraction_bits": BOUND_PRECISION, "export_sha256": hex(&SOUNDNESS_CERTIFICATE.export_sha256),
        "profiles": profiles}),
        listing,
    ))
}

pub fn continuation_file(write: bool) -> CertificateResult<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let bytes = fs::read(projection_path())?;
    let digest: [u8; 32] = Sha256::digest(&bytes).into();
    if digest != SOUNDNESS_CERTIFICATE.export_sha256 {
        return Err("uncertified family export".into());
    }
    let projection = serde_json::from_slice(&bytes)?;
    validate_segment_coverage(&projection)?;
    let (document, listing) = render(&projection, &certified_schedules()?)?;
    if !array(&document, "profiles")?.iter().any(|profile| {
        profile["traces"]
            .as_array()
            .is_some_and(|traces| traces.iter().any(|trace| trace["eligible"] == true))
    }) {
        return Err("no continuation shape reaches the mode floor".into());
    }
    let ledger = canonical(&document)?;
    for (file, contents) in [
        ("scripts/binary_jolt_continuations.json", ledger.as_slice()),
        ("crates/binary-jolt-verifier/src/admission/descriptor/continuation/profiles_generated.rs", listing.as_bytes()),
    ] {
        let path = root.join(file);
        if write {
            fs::write(path, contents)?;
        } else if fs::read(&path)? != contents {
            return Err(format!("stale {file}").into());
        }
    }
    Ok(())
}

// keep: (d) every listed shape must reproduce both exact endpoint checks
#[test]
fn continuation_ledger_is_current() -> CertificateResult<()> {
    continuation_file(false)
}
