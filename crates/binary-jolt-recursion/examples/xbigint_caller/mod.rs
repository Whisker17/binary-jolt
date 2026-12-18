use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    ffi::OsStr,
    fs,
    path::{Component, Path, PathBuf},
};

use binary_jolt_recursion::{
    scoped_eth::{base_row, sha256, CheckedFixture},
    PipelineResult,
};
use binary_jolt_verifier::{admission::descriptor::RegistrationDescriptor, hash_suite::HashSuite};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub mod evidence;
pub mod statement;
use evidence::{Pins, Span};
use statement::Execution;

pub struct Args {
    approved: PathBuf,
    approved_sha256: String,
    scoped_route: PathBuf,
    j_receipt: PathBuf,
    cases: PathBuf,
    cases_sha256: String,
    pub out: PathBuf,
    pub proofs: Option<PathBuf>,
}

impl Args {
    pub fn parse(replay: bool) -> PipelineResult<Self> {
        let mut raw = env::args_os().skip(1);
        let mut paths = BTreeMap::new();
        while let Some(flag) = raw.next() {
            if paths
                .insert(flag, raw.next().ok_or("missing argument value")?)
                .is_some()
            {
                return Err("repeated argument".into());
            }
        }
        let mut take = |flag: &str| -> PipelineResult<PathBuf> {
            paths
                .remove(OsStr::new(flag))
                .map(PathBuf::from)
                .ok_or_else(|| format!("missing {flag}").into())
        };
        let args = Self {
            approved: take("--approved")?,
            approved_sha256: digest_arg(take("--approved-sha256")?)?,
            scoped_route: take("--scoped-route")?,
            j_receipt: take("--j-receipt")?,
            cases: take("--cases")?,
            cases_sha256: digest_arg(take("--cases-sha256")?)?,
            out: take("--out")?,
            proofs: if replay {
                Some(take("--proofs")?)
            } else {
                None
            },
        };
        if !paths.is_empty() {
            return Err("unrecognized argument".into());
        }
        Ok(args)
    }

    pub fn load(&self) -> PipelineResult<Inputs> {
        let approval = read_pinned(&self.approved, &self.approved_sha256)?;
        let approval: Value = serde_json::from_slice(&approval)?;
        let suite = approval
            .get("hash_suite")
            .map(|value| serde_json::from_value::<u16>(value.clone()))
            .transpose()?
            .unwrap_or(HashSuite::Sha3_256.id());
        let suite = HashSuite::from_id(suite).ok_or("unsupported campaign hash suite")?;
        let case_bytes = read_pinned(&self.cases, &self.cases_sha256)?;
        let fixture_pins = self.scoped_route.join("FIXTURE_PINS.json");
        let fixture =
            CheckedFixture::load(suite, &fixture_pins, &self.scoped_route.join("bundle"))?;
        let row = base_row(suite)?;
        let configuration = row.fields().configuration;
        if fixture.roles().base.descriptor_digest() != Some(row.digest())
            || configuration.mask() != 63
            || configuration.profile_word() != 64
            || !configuration.zicclsm()
        {
            return Err("scoped fixture differs from the approved fused base row".into());
        }

        let cases = match serde_json::from_slice(&case_bytes)? {
            CaseIndex::Named { cases } | CaseIndex::List(cases) => cases,
        };
        let root = self
            .cases
            .canonicalize()?
            .parent()
            .ok_or("missing case index parent")?
            .to_owned();
        if cases.is_empty() {
            return Err("case index has no callers".into());
        }
        let mut ids = BTreeSet::new();
        let descriptor = hex::encode(row.digest().0);
        for case in &cases {
            case.check(&self.approved_sha256, &descriptor)?;
            if !ids.insert(&case.case_id) {
                return Err(format!("duplicate case ID {}", case.case_id).into());
            }
        }
        Ok(Inputs {
            row,
            root,
            cases,
            pins: Pins {
                approved_sha256: self.approved_sha256.clone(),
                cases_sha256: self.cases_sha256.clone(),
                j_receipt_sha256: sha256(&fs::read(&self.j_receipt)?),
                scoped_route_pins_sha256: sha256(&fs::read(fixture_pins)?),
            },
        })
    }
}

fn digest_arg(path: PathBuf) -> PipelineResult<String> {
    let digest = path
        .into_os_string()
        .into_string()
        .map_err(|_| "sha256 mismatch: digest is not UTF-8")?;
    if !is_hash(&digest) {
        return Err("sha256 mismatch: digest must be 64 lowercase hex digits".into());
    }
    Ok(digest)
}

fn is_hash(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

pub fn read_pinned(path: &Path, digest: &str) -> PipelineResult<Vec<u8>> {
    let bytes = fs::read(path)?;
    if sha256(&bytes) != digest {
        return Err(format!("sha256 mismatch: {}", path.display()).into());
    }
    Ok(bytes)
}

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum CaseIndex {
    Named { cases: Vec<Case> },
    List(Vec<Case>),
}

pub struct Inputs {
    pub row: RegistrationDescriptor,
    pub root: PathBuf,
    pub pins: Pins,
    pub cases: Vec<Case>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    pub case_id: String,
    pub source: Source,
    pub precompile: String,
    pub block_number: u64,
    pub parent_hash: String,
    pub transaction_id: Option<String>,
    pub call_id: Option<String>,
    #[serde(default)]
    pub nontrivial_pairing: bool,
    pub elf: PathBuf,
    pub elf_sha256: String,
    pub framed_advice: PathBuf,
    pub framed_advice_sha256: String,
    pub expected_output: PathBuf,
    pub expected_output_sha256: String,
    pub dispatch_spans: Vec<Span>,
    pub binding: Binding,
    pub execution: Execution,
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Source {
    Real,
    ForkVector,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Binding {
    pub role: String,
    pub approved_sha256: String,
    pub key_digest: String,
    pub descriptor_digest: String,
}

impl Case {
    fn check(&self, policy: &str, descriptor: &str) -> PipelineResult<()> {
        if self.case_id.is_empty()
            || !self
                .case_id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
            || !matches!(
                Path::new(&self.case_id).components().next(),
                Some(Component::Normal(_))
            )
            || !matches!(
                self.precompile.as_str(),
                "0x01"
                    | "0x05"
                    | "0x06"
                    | "0x07"
                    | "0x08"
                    | "0x0a"
                    | "0x0b"
                    | "0x0c"
                    | "0x0d"
                    | "0x0e"
                    | "0x0f"
                    | "0x10"
                    | "0x11"
                    | "0x100"
                    | "sender"
            )
            || !is_hash(
                self.parent_hash
                    .strip_prefix("0x")
                    .unwrap_or(&self.parent_hash),
            )
            || ![
                &self.elf_sha256,
                &self.framed_advice_sha256,
                &self.expected_output_sha256,
                &self.binding.key_digest,
            ]
            .into_iter()
            .all(|hash| is_hash(hash))
            || self.binding.role != "base"
            || self.binding.approved_sha256 != policy
            || self.binding.descriptor_digest != descriptor
            || self.dispatch_spans.is_empty()
            || self
                .dispatch_spans
                .iter()
                .any(|span| span.start >= span.end || span.end > self.execution.source_cycles)
            || self
                .dispatch_spans
                .windows(2)
                .any(|pair| matches!(pair, [left, right] if left.end > right.start))
        {
            return Err(format!(
                "invalid caller identity, scope or dispatch spans for {}",
                self.case_id
            )
            .into());
        }
        self.execution.check()?;
        Ok(())
    }
}
