use std::{
    fs,
    path::{Path, PathBuf},
};

use binary_jolt_arith::{family::capacity::RecordType, Addon, Configuration, LOG_T_MAX};
use binary_jolt_prover::continuation::{
    capacity::{CapacityProfile, CapacityRule},
    DeclarationRule, RunProfile,
};
use binary_jolt_recursion::{guest::ChunkRequest, ChunkProfile, PipelineResult, RootError};
use binary_jolt_verifier::{
    admission::{
        descriptor::{
            rows::{self, RV64IM_ALL_XBIGINT, RV64IM_ZICCLSM_XKECCAK},
            RegistrationDescriptor,
        },
        Admission, DescriptorPolicy,
    },
    key::registered_key_prefix,
};
use clap::{Parser, ValueEnum};
use serde::{Deserialize, Serialize};

use super::run_scope::check_run;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Row {
    Production,
    Benchmark,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Declaration {
    Trial,
    Profile,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Policy {
    Legacy,
    Profile,
    Default,
    Exact,
    Ladder(u8),
}

fn parse_policy(value: &str) -> Result<Policy, &'static str> {
    match value {
        "legacy" => Ok(Policy::Legacy),
        "default" => Ok(Policy::Default),
        "exact" => Ok(Policy::Exact),
        _ => value
            .strip_prefix("k=")
            .and_then(|k| k.parse().ok())
            .map(Policy::Ladder)
            .ok_or("expected legacy, default, exact or k=N"),
    }
}

#[derive(Parser)]
#[command(
    about = "Prove a jeth block or an indexed chunk export and verify the recursion root",
    override_usage = "prove_block [OPTIONS] ELF INPUT EXPECTED TARGET BUILD_RUNNER LLVM_OBJDUMP OUTPUT\n       prove_block [OPTIONS] --export DIR TARGET BUILD_RUNNER LLVM_OBJDUMP OUTPUT"
)]
pub struct Args {
    /// Prove base chunks and recursion nodes sequentially on CUDA.
    #[arg(long)]
    pub cuda: bool,
    /// Keep all replay data and RAM snapshots through CUDA setup to avoid a second
    /// execution. Host memory then grows with the entire block during base proving.
    #[arg(long, requires = "cuda")]
    pub retain_scout: bool,
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=i64::from(LOG_T_MAX)))]
    pub log_t: Option<u8>,
    /// Both rows admit chunks with the continuation opt-in; the benchmark row also has no
    /// certified continuation profile.
    #[arg(long, value_enum, default_value = "benchmark")]
    pub row: Row,
    #[arg(long, value_parser = clap::value_parser!(u32).range(2..=256))]
    pub chunk_cap: Option<u32>,
    #[arg(long, value_name = "generated|PATH")]
    pub run_profile: Option<PathBuf>,
    #[arg(long, value_enum)]
    pub declaration: Option<Declaration>,
    #[arg(long, value_name = "legacy|default|exact|k=N", value_parser = parse_policy)]
    pub capacity_policy: Option<Policy>,
    #[arg(long, value_name = "PATH")]
    pub events: Option<PathBuf>,
    #[arg(long, value_name = "PATH")]
    pub perfetto: Option<PathBuf>,
    /// Read already proved chunks without executing the ELF.
    #[arg(long, value_name = "DIR", conflicts_with_all = ["export_cuts", "replay_cuts"])]
    pub export: Option<PathBuf>,
    #[arg(long, value_name = "DIR", conflicts_with = "replay_cuts")]
    pub export_cuts: Option<PathBuf>,
    #[arg(long, value_name = "DIR")]
    pub replay_cuts: Option<PathBuf>,
    #[arg(num_args = 4..=7, required = true)]
    pub paths: Vec<PathBuf>,
}

pub struct Scope {
    pub configuration: Configuration,
    pub log_t: u8,
    pub chunk_cap: u32,
    pub base: Admission,
    pub node: RegistrationDescriptor,
}

#[derive(Deserialize)]
struct ProfileFile {
    trace_bits: u8,
    capacities: Vec<u32>,
}

fn read_profile(path: &Path, log_t: u8) -> PipelineResult<CapacityProfile> {
    let data: ProfileFile = serde_json::from_slice(&fs::read(path)?)?;
    if data.capacities.len() != RecordType::COUNT {
        return Err("profile length differs from record catalogue".into());
    }
    if data.trace_bits != log_t {
        return Err("profile trace_bits differs from --log-t".into());
    }
    Ok(CapacityProfile::from_capacities(
        data.capacities
            .into_iter()
            .enumerate()
            .filter_map(|(i, b)| (b != 0).then_some((RecordType::from_id(i as u8)?, b))),
    )?)
}

impl Args {
    pub fn supported_policy(
        &self,
        row: &RegistrationDescriptor,
        log_t: u8,
    ) -> PipelineResult<(Policy, Option<ChunkProfile>)> {
        if self.run_profile.is_none()
            && self.declaration.is_none()
            && matches!(self.capacity_policy, None | Some(Policy::Legacy))
        {
            return Ok((Policy::Legacy, None));
        }
        if self.export.is_some() {
            return Err("profile selection requires an ELF execution".into());
        }
        let mut policy = self.capacity_policy.unwrap_or(Policy::Default);
        let trial = match policy {
            Policy::Default | Policy::Ladder(2) => CapacityRule::Ladder,
            Policy::Ladder(k) => CapacityRule::LadderK { k },
            Policy::Exact => CapacityRule::Exact,
            Policy::Legacy | Policy::Profile => {
                return Err("legacy cutting cannot use a profile".into())
            }
        };
        let declaration = match self.declaration.unwrap_or(Declaration::Trial) {
            Declaration::Trial => DeclarationRule::Trial,
            Declaration::Profile => {
                if trial != CapacityRule::Ladder {
                    return Err("exact and custom ladders require trial declarations".into());
                }
                policy = Policy::Profile;
                DeclarationRule::Profile
            }
        };
        let caller = match self.run_profile.as_deref() {
            Some(path) if path != Path::new("generated") => Some(read_profile(path, log_t)?),
            _ => None,
        };
        let run = RunProfile::resolve(row, log_t, caller)?;
        Ok((
            policy,
            Some(ChunkProfile {
                run,
                declaration,
                trial,
            }),
        ))
    }

    pub fn scope(&self) -> PipelineResult<Scope> {
        let (configuration, log_t, chunk_cap, exported) = if let Some(directory) = &self.export {
            let first = ChunkRequest::read_export(directory, 0)?;
            let request = first.parse().map_err(RootError::Request)?;
            if self.log_t.is_some_and(|log| log != request.log_T.get())
                || self.chunk_cap.is_some_and(|cap| cap != request.chunk_cap)
            {
                return Err(
                    "export dimensions differ from the requested log-t or chunk-cap".into(),
                );
            }
            (
                request.configuration,
                request.log_T.get(),
                request.chunk_cap,
                Some(registered_key_prefix(request.key)?.0),
            )
        } else {
            let configuration = match self.row {
                Row::Production => RV64IM_ALL_XBIGINT,
                Row::Benchmark => RV64IM_ZICCLSM_XKECCAK.with(Addon::Xbigint),
            };
            (
                configuration,
                self.log_t.unwrap_or(26),
                self.chunk_cap.unwrap_or(256),
                None,
            )
        };
        let row = match self.row {
            Row::Production => rows::scoped_eth_block(configuration)?,
            Row::Benchmark => rows::continuation_advice_benchmark(configuration)?,
        };
        // A Node refuses chunk children admitted under the release policy, even for a row
        // with certified continuation profiles.
        let policy = DescriptorPolicy::with_continuations(chunk_cap);
        let base = Admission::admit(policy, &row.encode())?;
        let node = check_run(
            &base,
            &exported.unwrap_or_else(|| row.digest()),
            policy,
            configuration,
            log_t,
            chunk_cap,
        )?;
        Ok(Scope {
            configuration,
            log_t,
            chunk_cap,
            base,
            node,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // keep: (a) a matched replay re-executes the ELF and may never consume an indexed proof export
    #[test]
    fn replay_and_export_are_distinct_inputs() -> PipelineResult<()> {
        let run = "prove_block --row production --log-t 24 --capacity-policy k=3 \
                   --run-profile log24.json --replay-cuts control elf input expected target env objdump output"
            .split_whitespace();
        let mut args = Args::try_parse_from(run.clone())?;
        assert_eq!(args.row, Row::Production);
        assert_eq!(args.log_t, Some(24));
        assert_eq!(args.capacity_policy, Some(Policy::Ladder(3)));
        let row = rows::scoped_eth_block(RV64IM_ALL_XBIGINT)?;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("log24.json");
        args.run_profile = Some(path.clone());
        assert!(args.supported_policy(&row, 24).is_err());
        let mut capacities = [0_u32; RecordType::COUNT];
        capacities[6] = 4;
        fs::write(
            path,
            serde_json::to_vec(
                &serde_json::json!({"trace_bits":24,"capacities":capacities.as_slice()}),
            )?,
        )?;
        let (policy, profile) = args.supported_policy(&row, 24)?;
        assert_eq!(policy, Policy::Ladder(3));
        let profile = profile.ok_or("missing profile")?;
        assert_eq!(profile.trial, CapacityRule::LadderK { k: 3 });
        assert_eq!(
            profile.run.capacities().iter().next(),
            Some((RecordType::from_id(6).ok_or("missing M type")?, 4))
        );
        assert!(args.supported_policy(&row, 25).is_err());
        assert!(Args::try_parse_from(run.clone().chain(["--export", "proofs"])).is_err());
        assert!(!args.retain_scout);
        assert!(Args::try_parse_from(
            ["prove_block", "--retain-scout"]
                .into_iter()
                .chain(run.clone().skip(1))
        )
        .is_err());
        assert!(
            Args::try_parse_from(
                ["prove_block", "--cuda", "--retain-scout"]
                    .into_iter()
                    .chain(run.skip(1))
            )?
            .retain_scout
        );
        Ok(())
    }
}
