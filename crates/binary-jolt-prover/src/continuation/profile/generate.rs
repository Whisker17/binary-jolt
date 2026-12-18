//! Run-profile generation from the validated output of binary_jolt_capacity_corpus.py.

use super::{
    candidates, from_vector, rows, CapacityProfile, EdgeRefusal, RecordType,
    RegistrationDescriptor, Role, RunProfile,
};
use binary_jolt_arith::family::capacity::ladder_k;
use binary_jolt_pcs::snapshot::Snapshot;
use binary_jolt_verifier::admission::descriptor::rows::RV64IM_ALL_XBIGINT;
use binary_jolt_verifier::hash_suite::HashSuite;
use serde::Deserialize;
use serde_json::json;
use std::{collections::BTreeMap, error::Error, fmt::Write};

#[derive(Deserialize)]
pub struct Capture {
    pub block: u64,
    pub trace_bits: u8,
    pub hash_suite: u16,
    pub input_sha256: String,
    pub cut_source: String,
    pub horizon: u32,
    pub public_words: u64,
    pub initial_image_extent: u64,
    pub advice_bytes: Option<u64>,
    pub cuts: Vec<Cut>,
}

#[derive(Deserialize)]
pub struct Cut {
    pub counts: Vec<u32>,
    pub index: usize,
    pub role: String,
    pub rows: u64,
    pub ram: u8,
    pub entry_pc: u64,
    pub exit_pc: u64,
    pub incoming_snapshot_bits: Option<u8>,
    pub outgoing_snapshot_bits: Option<u8>,
    pub image_extent: u64,
    pub highest_scalar_access: Option<u64>,
    pub highest_port_access: Option<u64>,
}

impl Capture {
    fn validate(&self, width: usize) -> Result<(), Box<dyn Error>> {
        if self.cuts.is_empty()
            || self.cuts.len() > self.horizon as usize
            || self.cut_source.trim().is_empty()
            || self.input_sha256.len() != 64
            || !self.input_sha256.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Err(format!("invalid reference for block {}", self.block).into());
        }
        for (index, cut) in self.cuts.iter().enumerate() {
            let role = self.role(index);
            if (index == 0 && cut.image_extent != self.initial_image_extent)
                || cut.incoming_snapshot_bits.is_some_and(|n| {
                    usize::try_from(cut.image_extent)
                        .ok()
                        .and_then(|words| Snapshot::word_exponent_for_extent(words).ok())
                        != Some(n)
                })
                || cut
                    .incoming_snapshot_bits
                    .into_iter()
                    .chain(cut.outgoing_snapshot_bits)
                    .any(|n| !(5..=cut.ram).contains(&n))
                || cut.index != index
                || cut.role
                    != match role {
                        Role::Single => "Single",
                        Role::First => "First",
                        Role::Middle => "Middle",
                        Role::Last => "Last",
                    }
                || cut.incoming_snapshot_bits.is_some() != role.has_input()
                || cut.outgoing_snapshot_bits.is_some() != role.has_output()
                || !(1..=1 << self.trace_bits).contains(&cut.rows)
                || cut.counts.len() != width
                || cut.counts.iter().copied().map(u64::from).sum::<u64>() > cut.rows
                || !(5..=32).contains(&cut.ram)
            {
                return Err(format!("invalid block {} cut {index}", self.block).into());
            }
        }
        for pair in self.cuts.windows(2) {
            if pair[0].exit_pc != pair[1].entry_pc
                || pair[0].outgoing_snapshot_bits != pair[1].incoming_snapshot_bits
            {
                return Err(
                    format!("broken seam at block {} cut {}", self.block, pair[1].index).into(),
                );
            }
        }
        Ok(())
    }

    fn role(&self, index: usize) -> Role {
        match (index == 0, index + 1 == self.cuts.len()) {
            (true, true) => Role::Single,
            (true, false) => Role::First,
            (false, true) => Role::Last,
            (false, false) => Role::Middle,
        }
    }
}

fn any_ram(
    mask: u64,
    mut check: impl FnMut(u8) -> Result<(), EdgeRefusal>,
) -> Result<(), EdgeRefusal> {
    let mut first = None;
    for x in candidates(mask, 0) {
        match check(x) {
            Ok(()) => return Ok(()),
            Err(error) if first.is_none() => first = Some(error),
            Err(_) => {}
        }
    }
    Err(first.unwrap_or(EdgeRefusal::NoExponent))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Target {
    Production,
    Measurement,
}

impl Target {
    pub fn sizes(self) -> [u8; 2] {
        match self {
            Self::Production => [25, 26],
            Self::Measurement => [23, 24],
        }
    }
}

pub const TABLE: &str = "run_profiles_generated.rs";
pub type Files = BTreeMap<String, String>;

/// A missing edge requests only the role's construction checks. A captured
/// edge requires the full predicate, including production device limits.
pub fn render(
    corpus: &str,
    target: Target,
    mut check: impl FnMut(
        &RegistrationDescriptor,
        u8,
        &CapacityProfile,
        Role,
        u8,
        Option<(&Capture, &Cut)>,
    ) -> Result<(), EdgeRefusal>,
) -> Result<Files, Box<dyn Error>> {
    let mut runs = BTreeMap::new();
    let mut sources = BTreeMap::new();
    let mut maxima = BTreeMap::new();
    let mut width = None;
    for line in corpus.lines() {
        let run: Capture = serde_json::from_str(line)?;
        if !matches!(run.trace_bits, 23..=26) {
            return Err("unexpected trace size".into());
        }
        // Archived fixed-window captures have 29 family and integer counters.
        // Keep those maxima at their original IDs. Extra classes get only the
        // minimum reservation until new captures supply per-class maxima.
        let width =
            *width.get_or_insert_with(|| run.cuts.first().map_or(0, |cut| cut.counts.len()));
        if width != RecordType::COUNT
            && !(width == 29 && run.cut_source.starts_with("fixed-window:elf:"))
        {
            return Err("unexpected capture width".into());
        }
        run.validate(width)?;
        if !target.sizes().contains(&run.trace_bits) {
            continue;
        }
        let key = (run.trace_bits, run.block, run.hash_suite);
        if HashSuite::from_id(run.hash_suite).is_none()
            || sources
                .entry(run.block)
                .or_insert_with(|| run.input_sha256.clone())
                != &run.input_sha256
        {
            return Err(format!("inconsistent capture {key:?}").into());
        }
        let mut high = [0u32; RecordType::COUNT];
        for cut in &run.cuts {
            for (m, &count) in high.iter_mut().zip(&cut.counts) {
                *m = (*m).max(count);
            }
        }
        let mut include = |block| {
            let peak = maxima.entry((run.trace_bits, block)).or_insert(high);
            for (m, &count) in peak.iter_mut().zip(&high) {
                *m = (*m).max(count);
            }
        };
        include(None);
        if target == Target::Measurement {
            include(Some(run.block));
        }
        if runs.insert(key, run).is_some() {
            return Err(format!("duplicate capture {key:?}").into());
        }
    }
    if sources.is_empty() || runs.len() != sources.len() * 2 * HashSuite::ALL.len() {
        return Err("expected both requested sizes and suites for every block".into());
    }
    let mut files = Files::new();
    let mut output = String::from("// @generated by export_run_profiles\n#[rustfmt::skip]\n#[expect(clippy::unreadable_literal, reason = \"print exact decimal capacities\")]\nconst RUN_PROFILES: &[GeneratedProfile] = &[\n");
    for ((bits, block), high) in maxima {
        let (start, end) = block.map_or((0, u64::MAX), |b| (b, b));
        let mut shared = None;
        for suite in HashSuite::ALL {
            let row = rows::scoped_eth_block_for(RV64IM_ALL_XBIGINT, suite)?;
            let mut capacities = [0u32; RecordType::COUNT];
            let limits = row.record_limits(bits)?;
            for (key, _) in limits.partitioned_domains() {
                let id = usize::from(key.record_type().ok_or("unassigned record key")?.id());
                // Each current record type can occur once per source cycle.
                capacities[id] = ladder_k(2, high[id])?.max(1);
            }
            let pinned = from_vector(&capacities)?;
            let profile = RunProfile::resolve(&row, bits, Some(pinned))?;
            let profile = profile.capacities();
            let mask = row.fields().sizes.ram_bits;
            for role in [Role::Single, Role::First, Role::Last, Role::Middle] {
                if role == Role::Middle && row.fields().statement_caps.chunk_count_max < 3 {
                    continue;
                }
                any_ram(mask, |x| check(&row, bits, profile, role, x, None))
                    .map_err(|e| format!("{suite:?} trace {bits} {role:?}: {e}"))?;
            }
            for (_, run) in runs.range((bits, start, 0)..=(bits, end, u16::MAX)) {
                for cut in &run.cuts {
                    if cut.counts.iter().zip(capacities).any(|(&c, b)| c > b) {
                        return Err(format!(
                            "block {} cut {} exceeds the profile",
                            run.block, cut.index
                        )
                        .into());
                    }
                    let role = run.role(cut.index);
                    any_ram(mask, |x| {
                        check(&row, bits, profile, role, x, Some((run, cut)))
                    })
                    .map_err(|e| {
                        format!(
                            "{suite:?} trace {bits} block {} cut {}: {e}",
                            run.block, cut.index
                        )
                    })?;
                }
            }
            if target == Target::Production {
                writeln!(output, "    GeneratedProfile {{ digest: DescriptorDigest({:?}), log_T: {bits}, capacities: {capacities:?} }},", row.digest().0)?;
            } else if shared
                .replace(capacities)
                .is_some_and(|prior| prior != capacities)
            {
                return Err(format!("suites disagree on trace {bits} capacities").into());
            }
        }
        if let Some(capacities) = shared {
            let name = match block {
                None => format!("log{bits}.json"),
                Some(block) => format!("log{bits}/{block}.json"),
            };
            let profile = json!({"trace_bits": bits, "capacities": capacities.as_slice()});
            let _ = files.insert(name, format!("{profile}\n"));
        }
    }
    if target == Target::Production {
        output.push_str("];\n");
        let _ = files.insert(TABLE.into(), output);
    }
    Ok(files)
}
