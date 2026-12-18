use super::{
    emit, BenchResult, ChunkBuilder, DescriptorPolicy, Options, RegistrationDescriptor, WhirBits,
    ADVISED_CHUNK_CAP,
};
use binary_jolt_arith::family::capacity::RecordType;
use binary_jolt_prover::continuation::{
    capacity::CapacityProfile, CutterCounters, CutterStats, DeclarationRule, ProfileSource,
    RunProfile,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{fs, path::Path};

#[derive(Deserialize)]
struct ProfileFile {
    trace_bits: u8,
    capacities: Vec<u32>,
}

fn read_profile(path: &Path, bits: u8) -> BenchResult<CapacityProfile> {
    let data: ProfileFile = serde_json::from_slice(&fs::read(path)?)?;
    if data.capacities.len() != RecordType::COUNT {
        return Err("profile length differs from record catalogue".into());
    }
    if data.trace_bits != bits {
        return Err("profile trace_bits differs from --log-t".into());
    }
    Ok(CapacityProfile::from_capacities(
        data.capacities
            .into_iter()
            .enumerate()
            .filter_map(|(i, b)| (b != 0).then_some((RecordType::from_id(i as u8)?, b))),
    )?)
}

pub(super) fn scoped_policy(options: &Options) -> DescriptorPolicy {
    options.continuation_cap.map_or_else(
        DescriptorPolicy::release,
        DescriptorPolicy::with_continuations,
    )
}

pub(super) struct Routing {
    pub cap: u32,
    profile: Option<RunProfile>,
    rule: DeclarationRule,
    scoped: bool,
    seed: bool,
}

impl Routing {
    pub fn new(
        options: &Options,
        row: &RegistrationDescriptor,
        policy: &DescriptorPolicy,
    ) -> BenchResult<Self> {
        let scoped = options.scoped_row;
        if scoped && *policy != scoped_policy(options) {
            return Err("scoped admission lost the requested coverage or cap".into());
        }
        let cap = if scoped {
            options.continuation_cap.unwrap_or(ADVISED_CHUNK_CAP)
        } else if options.untrusted_advice {
            options
                .chunks
                .map(u32::try_from)
                .transpose()?
                .unwrap_or(ADVISED_CHUNK_CAP)
        } else {
            ADVISED_CHUNK_CAP
        };
        let seed = options.seed_cuts.is_some();
        let profile = if seed || (!scoped && options.run_profile.is_none()) {
            None
        } else {
            let explicit = options
                .run_profile
                .as_deref()
                .map(|path| read_profile(path, options.log_T))
                .transpose()?;
            Some(RunProfile::resolve(row, options.log_T, explicit)?)
        };
        Ok(Self {
            cap,
            profile,
            rule: options.declaration,
            scoped,
            seed,
        })
    }

    pub fn builder<'a>(
        &self,
        builder: ChunkBuilder<'a, WhirBits>,
        advice: Option<&[u8]>,
    ) -> BenchResult<ChunkBuilder<'a, WhirBits>> {
        if self.scoped && advice.is_none_or(<[u8]>::is_empty) {
            return Err("scoped cutter requires the measured block advice".into());
        }
        let builder = match advice {
            Some(bytes) => builder.with_untrusted_advice(bytes, self.cap)?,
            None => builder,
        };
        Ok(match &self.profile {
            Some(p) => builder.with_run_profile(p.clone(), self.rule)?,
            None => builder,
        })
    }

    pub fn policy_json(&self) -> Value {
        let mut vector = [0; RecordType::COUNT];
        let source = self.profile.as_ref().map(|p| {
            for (ty, b) in p.capacities().iter() {
                vector[usize::from(ty.id())] = b;
            }
            match p.source() {
                ProfileSource::Caller => "caller",
                ProfileSource::Generated => "generated",
            }
        });
        let rule = match self.rule {
            DeclarationRule::Trial => "trial",
            DeclarationRule::Profile => "profile",
        };
        json!({
            "profile_source": source, "capacities": source.map(|_| vector.as_slice()),
            "declaration": source.map(|_| rule), "fixed_capture": self.seed,
        })
    }

    pub fn report(&self, counters: &CutterCounters, advice_bytes: usize) -> BenchResult<Value> {
        self.report_outcome(counters, advice_bytes, false)
    }

    pub fn report_outcome(
        &self,
        counters: &CutterCounters,
        advice_bytes: usize,
        refused: bool,
    ) -> BenchResult<Value> {
        if self.profile.is_none() {
            return Ok(Value::Null);
        }
        let metrics = metrics(
            counters.snapshot(),
            self.scoped.then_some(self.cap),
            refused,
        )?;
        emit(json!({
            "kind": "admission", "certificate_coverage": self.scoped, "refused": refused,
            "continuation_cap": self.scoped.then_some(self.cap), "advice_bytes": advice_bytes,
            "capacity_policy": self.policy_json(), "cutter": metrics,
        }))?;
        Ok(metrics)
    }
}

pub(super) fn metrics(c: CutterStats, cap: Option<u32>, refused: bool) -> BenchResult<Value> {
    let boundaries: u64 = c.by_role.iter().sum();
    let checks: u64 = c.predicate_calls.iter().sum();
    if (!refused && (boundaries == 0 || checks == 0))
        || cap.is_some_and(|cap| boundaries > u64::from(cap))
    {
        return Err("profiled run has no cuts, no edge checks, or exceeds its horizon".into());
    }
    Ok(json!({
        "role_order": ["single", "first", "middle", "last"],
        "by_role": c.by_role, "predicate_calls": c.predicate_calls, "edge_checks": checks,
        "trials": c.trials, "outside_profile": c.outside_profile, "refused_trial": c.refused_trial,
        "exponent_trials": c.exponent_trials, "dropped_nonterminal": c.dropped_nonterminal,
        "dropped_terminal": c.dropped_terminal, "evaluations": c.evaluations, "skipped": c.skipped,
        "bulk_accepted": c.bulk_accepted, "bulk_rejected": c.bulk_rejected,
        "moves": c.moves, "refed": c.refed, "replayed": c.replayed, "pages": c.pages,
        "terminal_forced": c.terminal_forced, "refusals": c.refusals,
        "refusal_order": ["horizon", "boundary", "pin", "width", "check"],
        "first_cut_ns": c.first_cut_ns, "peak_buffer_bytes": c.peak_buffer_bytes,
        "planning_ns": c.planning_ns, "planning_ns_per_boundary": c.planning_ns.checked_div(boundaries),
    }))
}

// keep: (a) the capped benchmark keeps certificate coverage and uses the CLI horizon
#[cfg(all(test, feature = "trace-timing"))]
#[test]
fn scoped_cap_retains_coverage() -> BenchResult<()> {
    let base = "--stream --complete --family-protocol staged --guest jeth --elf guest.elf --keccak --scoped-row --untrusted-advice --xbigint --xgf128 --zbc --command census";
    for cap in [128, 256] {
        let args = format!(
            "{base} --continuation-cap {cap} --run-profile generated --declaration profile"
        );
        let options = Options::parse(args.split_whitespace().map(str::to_owned).collect())?;
        assert_eq!(
            scoped_policy(&options),
            DescriptorPolicy::with_continuations(cap)
        );
        assert_eq!(options.declaration, DeclarationRule::Profile);
    }
    let options = Options::parse(base.split_whitespace().map(str::to_owned).collect())?;
    assert_eq!(scoped_policy(&options), DescriptorPolicy::release());
    Ok(())
}
