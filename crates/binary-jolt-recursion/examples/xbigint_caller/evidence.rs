use std::{
    error::Error,
    fmt::{Display, Formatter, Result as FmtResult},
    fs,
    io::Error as IoError,
    path::{Component, Path, PathBuf},
};

use binary_jolt_isa::{BigintFlavour, CallPort, PortCall, PortCycle, PortWords};
use binary_jolt_recursion::{scoped_eth::sha256, PipelineResult};
use binary_jolt_verifier::bitz::plan::IntegerClass;
use serde::{Deserialize, Serialize};

use super::{read_pinned, Case, Source};

pub type ClassCounts = [u64; BigintFlavour::COUNT];
const FIRST_CLASS: u8 = IntegerClass::Secp256k1MulMod as u8;

#[derive(Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Pins {
    pub approved_sha256: String,
    pub cases_sha256: String,
    pub j_receipt_sha256: String,
    pub scoped_route_pins_sha256: String,
}

#[derive(Serialize, Deserialize)]
pub struct Index {
    #[serde(flatten)]
    pub pins: Pins,
    pub cases: Vec<CaseEvidence>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CaseEvidence {
    pub case_id: String,
    pub source: Source,
    pub precompile: String,
    pub elf_sha256: String,
    pub expected_output_sha256: String,
    pub actual_output_sha256: String,
    pub key_digest: String,
    pub descriptor_digest: String,
    pub dispatch_spans: Vec<Span>,
    pub cuts: Vec<Cut>,
    pub proofs: Vec<FileRef>,
    pub files: Files,
    pub cpu_elapsed_ms: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Span {
    pub start: usize,
    pub end: usize,
    pub class_counts: ClassCounts,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cut {
    pub interval: [usize; 2],
    pub source_interval: [usize; 2],
    pub log_t: u8,
    pub log_ram: u8,
    pub class_counts: ClassCounts,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Files {
    pub elf: FileRef,
    pub output: FileRef,
    pub key: FileRef,
    pub descriptor: FileRef,
    pub framed_advice: FileRef,
    pub events: FileRef,
    pub genesis: FileRef,
    pub context: FileRef,
    pub statements: Vec<FileRef>,
    pub seams: Vec<FileRef>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileRef {
    pub path: PathBuf,
    pub sha256: String,
}

impl FileRef {
    pub fn write(root: &Path, path: PathBuf, bytes: &[u8]) -> PipelineResult<Self> {
        fs::write(root.join(&path), bytes)?;
        Ok(Self {
            path,
            sha256: sha256(bytes),
        })
    }

    pub fn read(&self, root: &Path) -> PipelineResult<Vec<u8>> {
        if self.path.components().count() != 2
            || self
                .path
                .components()
                .any(|c| !matches!(c, Component::Normal(_)))
        {
            return Err("invalid retained file path".into());
        }
        let path = root.join(&self.path).canonicalize()?;
        if !path.starts_with(root) {
            return Err("retained file leaves the proof directory".into());
        }
        read_pinned(&path, &self.sha256)
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Events {
    pub source_cycles: usize,
    pub adapted_cycles: usize,
    pub ports: Vec<PortEvent>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortEvent {
    source_cycle: usize,
    adapted_cycle: usize,
    advice_code: u32,
    class: Option<u8>,
    ports: Vec<Access>,
}

impl From<&PortCycle> for PortEvent {
    fn from(event: &PortCycle) -> Self {
        Self {
            source_cycle: event.cycle,
            adapted_cycle: event.cycle,
            advice_code: event.call.advice_code(),
            class: class(event.call),
            ports: event.ports.iter().map(Access::from).collect(),
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Access {
    first_address: u64,
    pre_words: Vec<u64>,
    xor_deltas: Option<Vec<u64>>,
}

impl From<&PortWords> for Access {
    fn from(words: &PortWords) -> Self {
        Self {
            first_address: words.first_address,
            pre_words: words.pre_words.clone(),
            xor_deltas: words.xor_deltas.clone(),
        }
    }
}

impl Access {
    fn matches(&self, port: CallPort) -> bool {
        let last_byte = u64::try_from(port.words)
            .ok()
            .and_then(|words| words.checked_mul(8))
            .and_then(|bytes| bytes.checked_sub(1))
            .and_then(|offset| self.first_address.checked_add(offset));
        last_byte.is_some()
            && self.first_address.is_multiple_of(8)
            && self.pre_words.len() == port.words
            && self.xor_deltas.as_ref().map(Vec::len) == port.access.writes().then_some(port.words)
    }
}

fn class(call: PortCall) -> Option<u8> {
    match call {
        PortCall::Bigint(flavour) => Some(FIRST_CLASS + flavour.index()),
        PortCall::Keccak(_) => None,
    }
}

impl Events {
    pub fn check(&self, limit: usize) -> PipelineResult<()> {
        if self.source_cycles == 0
            || self.source_cycles > limit
            || self.source_cycles != self.adapted_cycles
            || self
                .ports
                .windows(2)
                .any(|pair| matches!(pair, [a, b] if a.source_cycle >= b.source_cycle))
        {
            return Err(EventError::Trace.into());
        }
        for item in &self.ports {
            let call = PortCall::from_advice_code(item.advice_code).ok_or(EventError::Port)?;
            if item.source_cycle >= self.source_cycles
                || item.source_cycle != item.adapted_cycle
                || item.class != class(call)
                || item.ports.len() != call.ports().count()
                || item
                    .ports
                    .iter()
                    .zip(call.ports())
                    .any(|(words, port)| !words.matches(port))
            {
                return Err(EventError::Port.into());
            }
        }
        Ok(())
    }

    pub fn count(&self, [start, end]: [usize; 2]) -> PipelineResult<ClassCounts> {
        if start >= end || end > self.source_cycles {
            return Err(EventError::Interval.into());
        }
        let mut counts: ClassCounts = Default::default();
        let first = self.ports.partition_point(|port| port.source_cycle < start);
        let after = self.ports.partition_point(|port| port.source_cycle < end);
        for port in self.ports.get(first..after).ok_or(EventError::Interval)? {
            if let Some(flavour) = port.class.and_then(|class| class.checked_sub(FIRST_CLASS)) {
                let count = counts
                    .get_mut(usize::from(flavour))
                    .ok_or(EventError::Port)?;
                *count = count.checked_add(1).ok_or(EventError::Count)?;
            }
        }
        Ok(counts)
    }

    pub fn check_spans(&self, case: &Case) -> PipelineResult<()> {
        for span in &case.dispatch_spans {
            if self.count([span.start, span.end])? != span.class_counts {
                return Err(
                    format!("{}: caller dispatch counts differ from J", case.case_id).into(),
                );
            }
        }
        Ok(())
    }
}

#[derive(Debug)]
enum EventError {
    Trace,
    Port,
    Interval,
    Count,
}

impl Display for EventError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.write_str(match self {
            Self::Trace => "invalid length or order in retained guest events",
            Self::Port => "invalid retained PortCycle",
            Self::Interval => "invalid caller event interval",
            Self::Count => "caller count overflow",
        })
    }
}

impl Error for EventError {}

pub fn io_error(error: impl Display) -> IoError {
    IoError::other(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    // keep: (c) retained interval and address checks agree with integer bounds.
    #[test]
    fn event_admission_checks_arbitrary_intervals_and_addresses() -> PipelineResult<()> {
        let flavour = BigintFlavour::from_index(0).ok_or("missing active test flavour")?;
        let call = PortCall::Bigint(flavour);
        let source_cycles = 8;
        for address in [0, 1, 8, u64::MAX - 31, u64::MAX - 15, u64::MAX] {
            let ports = call
                .ports()
                .map(|port| Access {
                    first_address: address,
                    pre_words: vec![0; port.words],
                    xor_deltas: port.access.writes().then(|| vec![0; port.words]),
                })
                .collect();
            let events = Events {
                source_cycles,
                adapted_cycles: source_cycles,
                ports: vec![PortEvent {
                    source_cycle: 3,
                    adapted_cycle: 3,
                    advice_code: call.advice_code(),
                    class: class(call),
                    ports,
                }],
            };
            let fits =
                address.is_multiple_of(8) && u128::from(address) + 31 <= u128::from(u64::MAX);
            assert_eq!(events.check(source_cycles).is_ok(), fits);
            for start in [0, 3, 4, 8, 9, usize::MAX] {
                for end in [0, 3, 4, 8, 9, usize::MAX] {
                    let result = events.count([start, end]);
                    assert_eq!(result.is_ok(), start < end && end <= source_cycles);
                    if let Ok(counts) = result {
                        assert_eq!(counts.first(), Some(&u64::from(start <= 3 && 3 < end)));
                    }
                }
            }
        }
        Ok(())
    }
}
