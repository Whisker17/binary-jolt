use std::{error::Error, fs, path::Path};

use binary_jolt_recursion::{guest::ChunkRequest, ChunkCut, CutRefusal, PipelineResult};
use binary_jolt_verifier::format::FORMAT_EPOCH;
use common::jolt_device::MemoryLayout;
use keccak_rv_verifier_guest::continuation::chunk_directory;
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};

use super::{events::Events, options::Policy};

#[derive(Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Inputs {
    #[serde(rename = "elf_sha256")]
    elf: String,
    #[serde(rename = "input_sha256")]
    pub input: String,
    #[serde(rename = "expected_sha256")]
    expected: String,
}

impl Inputs {
    /// Hash the three files before postcard framing or output padding.
    pub fn new(elf: &[u8], input: &[u8], expected: &[u8]) -> Self {
        let hash = |bytes: &[u8]| hex::encode(Sha256::digest(bytes));
        Self {
            elf: hash(elf),
            input: hash(input),
            expected: hash(expected),
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub format_epoch: u32,
    pub capacity_policy: Policy,
    pub inputs: Inputs,
    pub memory_layout: MemoryLayout,
    pub chunks: Vec<ChunkCut>,
}

impl Manifest {
    pub(super) fn read(
        directory: &Path,
        inputs: &Inputs,
        chunk_cap: u32,
        events: &Events,
    ) -> PipelineResult<Self> {
        let result = Self::read_checked(directory, inputs, chunk_cap);
        if let Err(error) = &result {
            log_refusal(events, &inputs.input, error.as_ref())?;
        }
        result
    }

    fn read_checked(directory: &Path, inputs: &Inputs, chunk_cap: u32) -> PipelineResult<Self> {
        let manifest: Self = serde_json::from_slice(&fs::read(directory.join("cuts.json"))?)?;
        if &manifest.inputs != inputs {
            return Err("replay ELF, input or expected output digest differs".into());
        }
        manifest.validate(chunk_cap)?;
        Ok(manifest)
    }

    fn validate(&self, chunk_cap: u32) -> PipelineResult<()> {
        if self.format_epoch != FORMAT_EPOCH
            || !(2..=chunk_cap as usize).contains(&self.chunks.len())
        {
            return Err("incompatible cut epoch or chunk count".into());
        }
        let mut start = 0;
        for (index, cut) in self.chunks.iter().enumerate() {
            if cut.end_cycle <= start
                || cut.role.has_input() != (index != 0)
                || cut.role.has_output() != (index + 1 < self.chunks.len())
            {
                return Err(CutRefusal {
                    index,
                    check: "invalid interval or role".into(),
                }
                .into());
            }
            start = cut.end_cycle;
        }
        Ok(())
    }

    pub fn check_request(
        &self,
        policy: Policy,
        control: &Path,
        index: usize,
        context: &[u8],
        request: &[u8],
    ) -> Result<(), CutRefusal> {
        if self.capacity_policy != policy {
            return Ok(());
        }
        let reference = ChunkRequest::read_export(control, index).map_err(|_| CutRefusal {
            index,
            check: "control request missing or unreadable".into(),
        })?;
        if reference.request() != request || reference.context() != context {
            return Err(CutRefusal {
                index,
                check: "same-policy request bytes".into(),
            });
        }
        Ok(())
    }

    pub fn write(&self, directory: &Path, chunk_cap: u32) -> PipelineResult<()> {
        self.validate(chunk_cap)?;
        fs::write(directory.join("cuts.json"), serde_json::to_vec(self)?)?;
        Ok(())
    }
}

pub(super) fn log_refusal(
    events: &Events,
    block: &str,
    error: &(dyn Error + 'static),
) -> PipelineResult<()> {
    let refusal = error.downcast_ref::<CutRefusal>();
    events.write(&json!({
        "kind": "refusal", "block": block,
        "chunk_index": refusal.map_or(0, |r| r.index),
        "check": refusal.map_or_else(|| error.to_string(), |r| r.check.clone()),
    }))?;
    Ok(())
}

pub fn write_request(
    directory: &Path,
    index: usize,
    context: &[u8],
    request: &[u8],
) -> PipelineResult<()> {
    let chunk = directory.join(chunk_directory(index));
    fs::create_dir_all(&chunk)?;
    fs::write(chunk.join("context.bin"), context)?;
    fs::write(chunk.join("accepted.bin"), request)?;
    Ok(())
}

pub fn write_index(directory: &Path, count: usize) -> PipelineResult<()> {
    let chunks: Vec<_> = (0..count).map(|index| json!({ "index": index })).collect();
    fs::write(
        directory.join("index.json"),
        serde_json::to_vec(&json!({ "chunks": chunks }))?,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use binary_jolt_arith::family::capacity::RecordType;
    use binary_jolt_verifier::continuation::Role;
    use serde_json::Value;
    use std::fs::File;
    use tempfile::tempdir;

    // keep: (b) replay failures identify the control block, cut and failed check
    #[test]
    fn refusal_events() -> PipelineResult<()> {
        let directory = tempdir()?;
        let block = Inputs::new(b"elf", b"block", b"result").input;
        for (index, check) in [
            (0, "cutter chose a different end cycle"),
            (1, "record census"),
        ] {
            let path = directory.path().join("events.jsonl");
            let events = Events::new(Some(File::create(&path)?));
            log_refusal(
                &events,
                &block,
                &CutRefusal {
                    index,
                    check: check.into(),
                },
            )?;
            let event: Value = serde_json::from_slice(&fs::read(path)?)?;
            assert_eq!(
                event,
                json!({
                    "kind": "refusal", "block": block, "chunk_index": index, "check": check,
                })
            );
        }
        Ok(())
    }

    // keep: (d) replays bind raw inputs and every cut, and the request reader consumes the indexed export
    #[test]
    fn cut_export_round_trip() -> PipelineResult<()> {
        let directory = tempdir()?;
        let path = directory.path();
        let manifest = Manifest {
            format_epoch: FORMAT_EPOCH,
            capacity_policy: Policy::Legacy,
            inputs: Inputs::new(b"elf", b"block", b"result"),
            memory_layout: MemoryLayout::default(),
            chunks: [(55, Role::First), (93, Role::Last)]
                .map(|(end_cycle, role)| ChunkCut {
                    end_cycle,
                    role,
                    log_ram: 10,
                    counts: [0; RecordType::COUNT],
                })
                .into(),
        };
        for index in 0..2 {
            write_request(path, index, b"context", &[index as u8])?;
        }
        write_index(path, 2)?;
        let chunk = ChunkRequest::read_export(path, 1)?;
        assert_eq!(chunk.context(), b"context");
        assert_eq!(chunk.request(), &[1]);
        manifest.write(path, 2)?;
        let log = path.join("events.jsonl");
        let events = Events::new(Some(File::create(&log)?));
        let replay = Manifest::read(path, &manifest.inputs, 2, &events)?;
        replay.check_request(Policy::Legacy, path, 1, b"context", &[1])?;
        assert!(replay
            .check_request(Policy::Legacy, path, 1, b"context", &[2])
            .is_err());
        replay.check_request(Policy::Exact, path, 1, b"context", &[2])?;
        assert!(replay.inputs == manifest.inputs);
        assert!(replay.memory_layout == manifest.memory_layout);
        assert!(replay.chunks == manifest.chunks);
        let other = Inputs::new(b"elf", b"other", b"result");
        assert!(Manifest::read(path, &other, 2, &events).is_err());
        let event: Value = serde_json::from_slice(&fs::read(log)?)?;
        assert_eq!(event["kind"], "refusal");
        assert_eq!(event["block"], other.input);
        assert_eq!(event["chunk_index"], 0);
        assert!(event["check"]
            .as_str()
            .is_some_and(|check| check.contains("digest")));
        Ok(())
    }
}
