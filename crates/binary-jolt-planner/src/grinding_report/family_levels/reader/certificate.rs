mod continuation;
pub use continuation::continuation_file;

use std::{
    collections::{btree_map::Entry, BTreeMap},
    error::Error,
    fmt::Write,
    io::Write as _,
    path::Path,
};

use binary_jolt_arith::{Configuration, MAX_LOG_SHEETS};
use binary_jolt_verifier::{
    admission::descriptor::{rows, RegistrationDescriptor},
    advice::AdviceRegion,
    hash_suite::HashSuite,
    program::ProgramMode,
};
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::super::{
    cell_key, domain, hex, whir::exponents, BOUND_PRECISION, PLACEMENT_RULE_VERSION,
};
use super::{array, id, number, numerator, string, Leaf, Reader, RULE};
use crate::compose::{
    certify_cell, Bound, CellBound, CellInventory, Native, SegmentEnvelope, Span,
};
use crate::exact::Dyadic;

const GR5_EXPORT: [u8; 32] = [
    90, 191, 233, 76, 129, 142, 45, 130, 107, 246, 14, 250, 117, 145, 147, 20, 149, 138, 159, 93,
    223, 225, 226, 166, 115, 15, 88, 156, 75, 70, 75, 146,
];

type CertificateResult<T> = Result<T, Box<dyn Error>>;

fn price(record: &Value) -> CertificateResult<SegmentEnvelope> {
    price_with(record, record.get("price").unwrap_or(record))
}

fn price_with(record: &Value, row: &Value) -> CertificateResult<SegmentEnvelope> {
    let inventory = CellInventory {
        absorbed_blocks: number(&record["absorbed_blocks"])?,
        squeezed_blocks: number(&record["squeezed_blocks"])?,
        max_phase_blocks: number(&record["max_phase_blocks"])?,
        other_queries: number(&record["other_queries"])?,
    };
    let mut bound = Bound::of(&[]);
    if !matches!(
        record["boundary"].as_str(),
        Some("native_inventory" | "advice.bind" | "chunk.seal" | "snapshot_sessions")
    ) {
        bound.bits = number(&row["bits_min"])?;
        bound.eta = Dyadic::new(numerator(&row["eta_max"])?, BOUND_PRECISION);
        bound.fv = Dyadic::new(numerator(&row["fv_max"])?, BOUND_PRECISION);
    }
    Ok(SegmentEnvelope::from_bound(bound, inventory)?)
}

enum Segment {
    Native(Span),
    Trace(BTreeMap<usize, SegmentEnvelope>),
    Fixed(SegmentEnvelope),
    Opening {
        choices: Vec<SegmentEnvelope>,
        fallback: Option<Span>,
    },
}

fn sheet_fold(descriptors: &[&Value]) -> CertificateResult<Span> {
    let mut sheets = 0;
    for row in descriptors {
        let limit = number(&row["native_policy"]["native_sheets_max"])?;
        sheets = sheets.max(limit.checked_ilog2().ok_or("empty sheet domain")? as usize);
    }
    Ok(Span::SheetFold(sheets.min(MAX_LOG_SHEETS)))
}

impl Segment {
    #[cfg(test)]
    fn native_span(&self) -> Option<Span> {
        match self {
            Self::Native(span) => Some(*span),
            Self::Opening { fallback, .. } => *fallback,
            _ => None,
        }
    }

    fn append(
        &self,
        prefix: &SegmentEnvelope,
        trace: usize,
        native: &Native,
    ) -> CertificateResult<SegmentEnvelope> {
        let next = match self {
            Self::Native(span) => native.get(*span)?,
            Self::Trace(prices) => prices.get(&trace).ok_or("missing trace price")?,
            Self::Fixed(bound) => bound,
            // Keep a schedule's suffix filter paired with its own opening error.
            Self::Opening { choices, fallback } => {
                let fold = fallback.map(|span| native.get(span)).transpose()?;
                let alternatives = choices
                    .iter()
                    .chain(fold)
                    .map(|choice| prefix.then(choice))
                    .collect::<Result<Vec<_>, _>>()?;
                return Ok(SegmentEnvelope::envelope(alternatives)?);
            }
        };
        Ok(prefix.then(next)?)
    }
}

struct SessionSchedule {
    segments: Vec<Segment>,
    advice_sample: Dyadic,
    seam: Option<Segment>,
    setup: u64,
    context: u64,
}

impl SessionSchedule {
    fn body(&self, trace: usize, layout: &Native) -> CertificateResult<SegmentEnvelope> {
        let empty = SegmentEnvelope::from_phases(&[], CellInventory::default())?;
        self.segments
            .iter()
            .try_fold(empty, |prefix, part| part.append(&prefix, trace, layout))
    }
}

impl<'a> Reader<'a> {
    fn segment(
        &mut self,
        records: &[&'a Value],
        descriptors: &[&'a Value],
    ) -> CertificateResult<Segment> {
        let first = *records.first().ok_or("empty family span")?;
        let boundary = string(&first["boundary"])?;
        if boundary == "advice.reduction" {
            let prices = records.iter().map(|record| {
                (
                    record["skeleton_key"]["log_words"].as_u64(),
                    record["bits_min"].as_u64(),
                )
            });
            if !prices.eq(AdviceRegion::opening_domain().map(|region| {
                let words = Some(u64::from(region.log_words()));
                (words, words)
            })) {
                return Err("incomplete advice reduction domain".into());
            }
        }
        let mut choices = Vec::new();
        if first["rule"] == RULE {
            let (_, leaves) = self.joint(first, descriptors)?;
            for leaf in leaves {
                let Leaf::Joint(index) = leaf else {
                    return Err("invalid joint price".into());
                };
                choices.push(price(&self.document["joint_bounds"][index])?);
            }
        } else if first.get("whir_refs").is_some() {
            let part = match boundary {
                "whir_commit" | "commit.auxiliary" | "advice.commit" => "commit",
                "whir_opening" | "open.auxiliary" | "advice.open" => "opening",
                _ => return Err("unknown WHIR span".into()),
            };
            let extra = first
                .get("absorbed_blocks")
                .map(number)
                .transpose()?
                .unwrap_or_default();
            let prelude = SegmentEnvelope::from_phases(
                &[],
                CellInventory {
                    absorbed_blocks: extra,
                    ..CellInventory::default()
                },
            )?;
            let mut domain = AdviceRegion::opening_domain();
            let advice = matches!(boundary, "advice.commit" | "advice.open");
            for key in array(first, "whir_refs")? {
                let whir = &self.document["whir_records"][string(key)?];
                if advice {
                    let region = domain.next().ok_or("extra advice opening")?;
                    if whir["axes"]["log_auxiliary_rows"] != region.geometry().log_rows
                        || whir["parameter_set"] != region.parameters()?.id()
                        || whir["selection"]["kind"] != "terminal"
                        || number(&whir["opening"]["other_queries"])? == 0
                    {
                        return Err("incorrect advice WHIR inventory".into());
                    }
                }
                choices.push(prelude.then(&price(&whir[part])?)?);
            }
            if advice && domain.next().is_some() {
                return Err("incomplete advice WHIR domain".into());
            }
        } else if boundary == "open.columns" {
            for key in array(first, "column_refs")? {
                choices.push(price(&self.document["column_records"][string(key)?])?);
            }
        } else if first["skeleton_key"].get("log_trace").is_some() {
            let mut prices = BTreeMap::new();
            for record in records {
                let trace = id(&record["skeleton_key"]["log_trace"])?;
                if prices.insert(trace, price(record)?).is_some() {
                    return Err("duplicate trace price".into());
                }
            }
            return Ok(Segment::Trace(prices));
        } else {
            for record in records {
                choices.push(price(record)?);
            }
        }
        if choices.is_empty() {
            return Err("missing segment choices".into());
        }
        if first["allow_absent"] == true {
            choices.push(SegmentEnvelope::from_phases(&[], CellInventory::default())?);
        }
        if matches!(
            boundary,
            "whir_opening" | "open.auxiliary" | "advice.open" | "open.columns"
        ) {
            // Growth replaces the native sheet fold and trace column point.
            let fallback = (boundary == "open.columns")
                .then(|| sheet_fold(descriptors))
                .transpose()?;
            return Ok(Segment::Opening { choices, fallback });
        }
        Ok(Segment::Fixed(SegmentEnvelope::envelope(choices)?))
    }

    fn schedule(
        &mut self,
        cell: &'a Value,
        role: &str,
        descriptors: &[&'a Value],
    ) -> CertificateResult<SessionSchedule> {
        let records = array(&cell["segments"], role)?
            .iter()
            .map(|reference| {
                self.document["segment_records"]
                    .get(id(reference)?)
                    .ok_or_else(|| "missing segment".into())
            })
            .collect::<CertificateResult<Vec<_>>>()?;
        let groups =
            records.chunk_by(|a, b| a["boundary"] == b["boundary"] && a["entries"] == b["entries"]);
        let mut groups = groups.peekable();
        let mut segments = Vec::new();
        macro_rules! take {
            ($name:literal $(, $entry:literal)?) => {{
                let group = groups.next_if(|group| group[0]["boundary"] == $name $(&& group[0]["entries"][0] == $entry)?);
                if let Some(records) = group {
                    segments.push(self.segment(records, descriptors)?);
                }
                group.is_some()
            }};
        }
        let advised = if role == "Single" {
            descriptors
                .iter()
                .any(|row| row["supports_single_advice"] == true)
        } else {
            cell["cell_key"]["route"] == "AdvisedChunks"
        };
        let genesis = advised && matches!(role, "Single" | "First");
        if !take!("native_inventory")
            || take!("advice.bind") != advised
            || take!("advice.commit") != genesis
        {
            return Err("missing native or advice inventory".into());
        }
        let [Segment::Fixed(initial), rest @ ..] = segments.as_slice() else {
            return Err("missing setup".into());
        };
        let setup = initial.inventory.other_queries;
        let context = if advised {
            let Some(Segment::Fixed(binding)) = rest.first() else {
                return Err("missing advice binding".into());
            };
            binding.inventory.other_queries
        } else {
            0
        };
        // The canonical commitment session has no
        // terminal site. Later body grinds cannot filter its sample error.
        let advice_sample = if genesis {
            let Some(Segment::Fixed(commit)) = segments.last_mut() else {
                return Err("missing canonical advice commitment".into());
            };
            if commit.bound.bits != 0 || commit.bound.fv != commit.bound.eta {
                return Err("unexpected advice sample phase".into());
            }
            std::mem::replace(&mut commit.bound.fv, Dyadic::zero())
        } else {
            Dyadic::zero()
        };
        if !take!("whir_commit") {
            return Err("missing native or WHIR inventory".into());
        }
        let _ = take!("spartan.integer-prime");
        let _ = take!("spartan.integer-piop");
        let _ = take!("commit.auxiliary");
        let _ = take!("spartan.integer-bitz");
        let _ = take!("bitz.bigint.registration");
        let _ = take!("bitz.bigint.gather");
        let _ = take!("prepare_hosts.keccak");
        if !take!("spartan.outer") {
            segments.push(Segment::Native(Span::Outer));
        }
        let _ = take!("router.slots", "Membership");
        let key = &cell["cell_key"];
        let configuration = Configuration::from_mask(number(&key["configuration"])?.try_into()?)
            .ok_or("invalid configuration")?;
        let products = configuration.xgf128() || configuration.zbc();
        if products
            && groups
                .peek()
                .is_none_or(|group| group[0]["entries"] != serde_json::json!(["BinaryGather"]))
        {
            return Err("missing binary membership or gather price".into());
        }
        if take!("router.slots", "BinaryGather") != products {
            return Err("unexpected binary slot segment".into());
        }
        let expected = configuration.zicclsm();
        if expected
            && groups.peek().is_none_or(|group| {
                group[0]["entries"] != serde_json::json!(["StraddleValue", "StraddleGather"])
            })
        {
            return Err("missing misaligned value or gather price".into());
        }
        if take!("router.slots", "StraddleValue") != expected {
            return Err("unexpected misaligned slot segment".into());
        }
        // A virtual gather envelope includes the slot prelude even when empty.
        if !expected && !products {
            segments.push(Segment::Native(Span::SlotMix));
        }
        segments.push(Segment::Native(Span::Slots));
        let _ = take!("router.cycles", "Link");
        segments.push(Segment::Native(Span::CycleMix));
        if !take!("router.cycles", "Rounds") {
            segments.push(Segment::Native(Span::Cycles));
        }
        if take!("router.cycles.after", "StraddleWeights") != expected {
            return Err("misaligned value and weight segments disagree".into());
        }
        let _ = take!("router.cycles.after", "BigintRecord");
        if take!("router.cycles.after", "BinaryColumnRead") != products {
            return Err("binary gather and column segments disagree".into());
        }
        let _ = take!("router.cycles.after", "PointerCertificate");
        let outgoing = matches!(role, "First" | "Middle");
        if !take!("memory.read") {
            segments.push(Segment::Native(Span::Ingress { outgoing }));
        }
        segments.push(Segment::Native(Span::Read {
            outgoing,
            pairs: configuration.xgf128(),
        }));
        let committed = key["program_mode"] == 2;
        if committed && matches!(role, "Single" | "First") {
            segments.push(Segment::Native(Span::Image));
            // An intervening absorb splits the image point from the Value coefficients.
            if genesis || outgoing {
                segments.push(Segment::Native(Span::Column));
            }
        }
        if take!("advice.reduction") != genesis
            || take!("snapshot.in") != matches!(role, "Middle" | "Last")
            || take!("snapshot.out") != outgoing
        {
            return Err("invalid memory request coverage".into());
        }
        // Value coefficients share the final advice or snapshot point. Without
        // optional advice, the image point above covers the same joint draw.
        if role == "Single" && !genesis {
            segments.push(Segment::Native(Span::ValueCoefficients));
        }
        segments.push(Segment::Native(Span::Value));
        if !take!("memory.bytecode") {
            segments.push(Segment::Native(Span::Bytecode));
        }
        if committed {
            segments.push(Segment::Native(Span::Column));
        }
        segments.push(Segment::Native(Span::ReductionMix));
        if !take!("reduce.cycles") {
            segments.push(Segment::Native(Span::Reduction));
        }
        if !take!("open.columns") {
            segments.push(Segment::Native(sheet_fold(descriptors)?));
        }
        let main = groups
            .next_if(|group| group[0]["boundary"] == "whir_opening")
            .ok_or("missing WHIR opening")?;
        let mut opening = self.segment(main, descriptors)?;
        if let Some(aux) = groups.next_if(|group| group[0]["boundary"] == "open.auxiliary") {
            if cell["cell_key"]["program_mode"] == 1 {
                // A public trace has the terminal site exactly when the auxiliary is absent.
                let Segment::Opening { choices, .. } = &mut opening else {
                    return Err("missing public opening choices".into());
                };
                let whir = &self.document["whir_records"];
                let tails = array(aux[0], "whir_refs")?
                    .iter()
                    .map(|key| price(&whir[string(key)?]["opening"]))
                    .collect::<CertificateResult<Vec<_>>>()?;
                for key in array(main[0], "whir_refs")? {
                    let trace = &whir[string(key)?];
                    let prefix = price_with(&trace["opening"], &trace["before_auxiliary"])?;
                    for tail in &tails {
                        choices.push(prefix.then(tail)?);
                    }
                }
            } else {
                segments.push(opening);
                opening = self.segment(aux, descriptors)?;
            }
        }
        segments.push(opening);
        if take!("advice.open") != genesis {
            return Err("invalid genesis opening coverage".into());
        }
        let _ = take!("chunk.seal");
        let seam = if take!("snapshot_sessions") {
            segments.pop()
        } else {
            None
        };
        if groups.next().is_some() {
            return Err("unconsumed family segment".into());
        }
        Ok(SessionSchedule {
            segments,
            advice_sample,
            seam,
            setup,
            context,
        })
    }

    fn certify(
        &mut self,
        cell: &'a Value,
        native: &mut BTreeMap<usize, Native>,
    ) -> CertificateResult<CellBound> {
        let mode = match number(&cell["cell_key"]["program_mode"])? {
            1 => ProgramMode::Public,
            2 => ProgramMode::Committed,
            _ => return Err("invalid mode".into()),
        };
        let mut skeletons = Vec::new();
        for (role, domains) in super::role_domains(cell)? {
            let schedule = self.schedule(cell, role, &domains)?;
            let mut mask = 0;
            for domain in domains {
                mask |= number(&domain["size_masks"]["trace"])?;
            }
            for trace in exponents(mask) {
                let layout = match native.entry(trace) {
                    Entry::Occupied(entry) => entry.into_mut(),
                    Entry::Vacant(entry) => entry.insert(Native::new(trace)?),
                };
                let mut result = schedule.body(trace, layout)?;
                if let Some(seam) = &schedule.seam {
                    result = seam.append(&result, trace, layout)?;
                }
                result.bound.fv = &result.bound.fv + &schedule.advice_sample;
                skeletons.push(vec![result]);
            }
        }
        Ok(certify_cell(mode, &skeletons, CellInventory::LIMITS)?)
    }
}

// RegistrationDescriptor has already checked the full positive interval.
// Keep its exact upper endpoint even when it shares a height with a larger cap.
fn compact(row: &RegistrationDescriptor) -> String {
    let fields = row.fields();
    let (records, m_shared, m_wide) = fields.capacity_bounds();
    format!(
        "Domain {{ sizes: {:?}, caps: {:?}, records: &{records:?}, m_shared: {m_shared}, m_wide: {m_wide} }}",
        fields.sizes, fields.statement_caps
    )
}

pub fn render_certificate(bytes: &[u8], path: &Path) -> CertificateResult<String> {
    super::super::check_bytes(bytes, path)?;
    certify_projection(
        &serde_json::from_slice(bytes)?,
        Sha256::digest(bytes).into(),
    )
}

pub(in crate::grinding_report::family_levels) fn certify_projection(
    document: &Value,
    digest: [u8; 32],
) -> CertificateResult<String> {
    let mut reader = Reader::new(document);
    let mut catalogue = BTreeMap::new();
    for suite in HashSuite::ALL {
        for (name, row) in rows::catalogue_for_suite(suite.id())? {
            let _ = catalogue.entry(hex(&row.digest().0)).or_insert((name, row));
        }
    }
    let mut native = BTreeMap::new();
    let mut groups = BTreeMap::<_, Vec<_>>::new();
    let mut output = format!(
        r#"// Generated by scripts/binary_jolt_family_level_inputs.sh.

#[rustfmt::skip]
pub const SOUNDNESS_CERTIFICATE: Certificate = Certificate {{
    gr5_export_sha256: {GR5_EXPORT:?},
    export_sha256: {digest:?},
    placement_rule_version: {PLACEMENT_RULE_VERSION},
}};

#[rustfmt::skip]
#[expect(clippy::unnested_or_patterns, clippy::unreadable_literal, reason = "each exported key is printed in full with its decimal masks")]
fn domains(key: (u16, u16, u8, Route)) -> &'static [Domain] {{
    match key {{
"#
    );
    for cell in array(document, "routes")? {
        let key = &cell["cell_key"];
        let mut domains = Vec::new();
        for descriptor in array(cell, "descriptor_domains")? {
            let (name, row) = catalogue
                .get(string(&descriptor["descriptor_digest"])?)
                .ok_or("unrecognized domain")?;
            if cell_key(row) != *key || domain(name, row) != *descriptor {
                return Err("descriptor domain mismatch".into());
            }
            domains.push(compact(row));
        }
        let bound = reader
            .certify(cell, &mut native)
            .map_err(|e| format!("{key}: {e}"))?;
        let mask = number(&key["configuration"])?;
        let suite = number(&key["hash_suite"])?;
        let mode = number(&key["program_mode"])?;
        let route = string(&key["route"])?;
        let pattern = format!("({mask}, {suite}, {mode}, Route::{route})");
        writeln!(
            std::io::stdout().lock(),
            "{pattern} F={}*2^-148 v={} kappa_milli={}",
            bound.f_star.ceil_scaled(148),
            bound.verifier_queries,
            bound.kappa_milli
        )?;
        domains.sort_unstable();
        domains.dedup();
        let test_only = route == "SingleAdvice" && suite == u64::from(HashSuite::Keccak256.id());
        groups
            .entry((test_only, domains))
            .or_default()
            .push(pattern);
    }
    for ((test_only, domains), patterns) in groups {
        if test_only {
            output.push_str("        #[cfg(feature = \"test-utils\")]\n");
        }
        writeln!(output, "        {} => &[", patterns.join(" | "))?;
        for domain in domains {
            writeln!(output, "            {domain},")?;
        }
        output.push_str("        ],\n");
    }
    output.push_str("        _ => &[],\n    }\n}\n");
    Ok(output)
}

// keep: (e) both Keccak partitions inherit the exact cap at a shared height
#[test]
fn compact_preserves_partition_caps() -> CertificateResult<()> {
    use binary_jolt_verifier::admission::descriptor::{exponent_mask, KECCAK_SLOT};

    let row = rows::fixture(Configuration::ALL_ON, 1)?;
    for cap in [13, 14] {
        let mut fields = row.fields().clone();
        let keccak = fields
            .record_domains
            .iter_mut()
            .find(|record| record.key.component_slot == KECCAK_SLOT)
            .ok_or("missing Keccak domain")?;
        keccak.key_log_rows_max = 4;
        keccak.present_log_rows = exponent_mask(0, 4);
        keccak.max_real_records = cap;
        let encoded = compact(&RegistrationDescriptor::new(fields)?);
        assert_eq!(encoded.matches(&format!("capacity: {cap},")).count(), 2);
    }
    Ok(())
}

// keep: (c) replay phases and measured duplex calls must fit their certified cell
#[test]
fn family_replays_fit_cell_envelopes() -> CertificateResult<()> {
    use super::super::replay_phases;
    use std::fs;

    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/family-level-inputs.json");
    let document: Value = serde_json::from_slice(&fs::read(path)?)?;
    let mut reader = Reader::new(&document);
    let mut native = BTreeMap::new();
    let mut count = 0;
    for cell in array(&document, "routes")? {
        let bound = reader
            .certify(cell, &mut native)
            .map_err(|e| format!("{}: {e}", cell["cell_key"]))?;
        for replay in array(cell, "replay_realizations")? {
            let mut phases = Vec::new();
            for segment in array(replay, "segments")? {
                phases.extend(replay_phases(array(segment, "phases")?)?);
            }
            let mut measured = CellInventory::default();
            for lane in ["binary", "fq"] {
                let calls = &replay["recorder_inventory"][lane];
                measured.absorbed_blocks += number(&calls["absorb_blocks"])?;
                measured.squeezed_blocks += number(&calls["squeeze_blocks"])?;
                measured.max_phase_blocks = measured
                    .max_phase_blocks
                    .max(number(&calls["max_phase_blocks"])?);
            }
            let segment = SegmentEnvelope::from_phases(&phases, measured)?;
            let mode = if cell["cell_key"]["program_mode"] == 1 {
                ProgramMode::Public
            } else {
                ProgramMode::Committed
            };
            let observed = certify_cell(mode, &[vec![segment]], CellInventory::LIMITS)?;
            assert!(
                observed.f_star <= bound.f_star
                    && observed.verifier_queries <= bound.verifier_queries,
                "{}",
                replay["route"]
            );
            count += 1;
        }
    }
    assert!(count > 0);
    Ok(())
}

// keep: (b) aggregate bounds hid missing zero-grind draws inside the native spans
#[test]
fn native_spans_match_every_recorded_phase() -> CertificateResult<()> {
    use std::{fs, ops::Range};

    use binary_jolt_arith::LOG_SHEET_COLUMNS;

    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/family-level-inputs.json");
    let document: Value = serde_json::from_slice(&fs::read(path)?)?;
    let mut reader = Reader::new(&document);
    let mut count = 0;
    for cell in array(&document, "routes")? {
        let mask = number(&cell["cell_key"]["configuration"])?;
        for replay in array(cell, "replay_realizations")? {
            let role = string(&replay["role"])?;
            let axes = &replay["axes"];
            let trace = id(&axes["log_trace"])?;
            let parts = Native::realization(
                trace,
                id(&axes["log_bytecode"])?,
                id(&axes["log_ram"])?,
                axes["log_image_words"]
                    .as_u64()
                    .map(u32::try_from)
                    .transpose()?,
                id(&axes["log_committed_rows"])? - trace,
            )?;
            // Zero-based physical runs between hosted records, read directly from the recorder.
            let runs: &[Range<usize>] = match (mask, role, trace) {
                (1, "Single", 1) => &[44..65, 66..81, 85..87, 88..89],
                (1, "Single", 4) => &[54..78, 79..101, 107..109, 113..114],
                (2, "Single", _) => &[0..12, 16..33, 34..35, 42..67, 74..76, 80..81],
                (3, "First", _) => &[130..147, 148..149, 163..190, 191..202, 215..217, 227..228],
                (3, "Middle", _) => &[130..147, 148..149, 163..184, 186..197, 210..212, 222..223],
                (3, "Last", _) => &[114..131, 131..132, 145..166, 167..178, 188..190, 200..201],
                (4, "Single", _) => &[0..12, 13..35, 38..54, 61..63, 67..68],
                (18, "Single", _) => &[248..265, 269..286, 287..288, 300..333, 341..343, 352..353],
                (25, "Single", _) => &[285..302, 303..316, 320..360, 369..371, 383..384],
                (27, "Single", _) => &[285..302, 303..304, 320..360, 369..371, 383..384],
                (31, "Single", _) => &[57..74, 75..76, 89..116, 126..128, 135..136],
                (32, "Single", _) => &[76..95, 96..103, 106..128, 135..137, 143..144],
                (33, "Single", _) => &[61..80, 81..88, 92..114, 121..123, 129..130],
                _ => return Err("unaccounted replay".into()),
            };
            let schedule = reader.schedule(cell, role, &super::role_domains(cell)?[role])?;
            let recorded = array(&replay["segments"][0], "phases")?;
            let (gathers, columns): (&[usize], Range<usize>) = match mask {
                4 => (&[12], 35..36),
                25 | 27 => (&[284], 316..317),
                31 => (&[51, 52], 84..86),
                _ => (&[], 0..0),
            };
            for &index in gathers {
                let gather = &recorded[index];
                assert_eq!(gather["phase"], "BinaryGather");
                let (draws, loss, bits) = match mask {
                    4 => (11, 4, 2),
                    31 => (7, 3, 2),
                    _ => (9, 2, 1),
                };
                assert_eq!(gather["squeezed_coordinates"], draws);
                assert_eq!(gather["price"]["loss"], loss);
                assert_eq!(gather["applied_bits"], bits);
            }
            for column in &recorded[columns] {
                assert_eq!(column["phase"], "BinaryColumnRead");
                assert_eq!(column["squeezed_coordinates"], 1);
            }
            let mut expected = runs.iter();
            for run in schedule
                .segments
                .chunk_by(|a, b| a.native_span().is_some() == b.native_span().is_some())
            {
                if run.first().and_then(Segment::native_span).is_none() {
                    continue;
                }
                let range = expected.next().ok_or("unexpected native run")?;
                let spans: Vec<_> = run.iter().filter_map(Segment::native_span).collect();
                let mut actual = Vec::new();
                for &span in &spans {
                    actual.extend_from_slice(&parts[&span]);
                }
                // The last virtual gather includes the mix. When no family
                // is occupied the prelude still has both native draws.
                if spans == [Span::Slots] {
                    let end = range.start;
                    let prelude = &recorded[end - 2..end];
                    if prelude[1]["phase"] == "BinaryGather" {
                        assert_eq!(gathers.last(), Some(&(end - 1)));
                    } else if prelude[1]["phase"] == "StraddleGather" {
                        assert_eq!(prelude[0]["phase"], "StraddleValue");
                        assert_eq!(prelude[1]["squeezed_coordinates"], 7);
                        assert_eq!(prelude[1]["price"]["loss"], 2);
                        assert_eq!(prelude[1]["applied_bits"], 1);
                    } else {
                        assert_eq!(prelude[0]["phase"], "relations.rs");
                        assert_eq!(prelude[1]["phase"], "slots.rs");
                        for draw in prelude {
                            assert_eq!(draw["price"]["loss"], 1);
                            assert_eq!(draw["applied_bits"], 0);
                        }
                    }
                }
                // Without a Reduce tag the column point and reduction coefficients
                // share one physical phase. The certificate prices both separately.
                if spans == [Span::Column, Span::ReductionMix] {
                    let groups = array(&recorded[range.start], "groups")?;
                    assert_eq!(groups[0]["kind"], "ColumnPoint");
                    assert_eq!(groups[0]["coordinates"], LOG_SHEET_COLUMNS);
                    assert_eq!(groups.len(), 5);
                    for group in &groups[1..] {
                        assert_eq!(group["kind"], "Linear");
                        assert!(number(&group["coordinates"])? > 0);
                    }
                    assert_eq!(parts[&Span::Column], [(0, 1)]);
                    assert_eq!(parts[&Span::ReductionMix][0], (0, 1));
                    assert_eq!(actual.remove(0), (0, 1));
                }
                let prices = recorded[range.clone()]
                    .iter()
                    .map(|p| {
                        Ok((
                            number(&p["applied_bits"])?.try_into()?,
                            number(&p["price"]["loss"])?,
                        ))
                    })
                    .collect::<CertificateResult<Vec<(u32, u64)>>>()?;
                assert_eq!(actual, prices, "{} phases {range:?}", replay["route"]);
            }
            assert!(expected.next().is_none(), "{}", replay["route"]);
            count += 1;
        }
    }
    assert!(count > 0);
    Ok(())
}
