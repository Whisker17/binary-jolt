use std::{
    error::Error,
    fmt::{Display, Formatter, Result as FmtResult},
};

use binary_jolt_arith::TraceExponent;
use binary_jolt_recursion::PipelineResult;
use binary_jolt_verifier::{
    continuation::Continuation, join::chunk_index_in_horizon, snapshot::SnapshotIdentity,
    statement::Statement,
};
use common::jolt_device::{JoltDevice, MemoryConfig, MemoryLayout};
use jolt_field::F128;
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Execution {
    pub memory: [u64; 6],
    pub log_t: u8,
    pub n_max: u32,
    pub halt_pc: u64,
    pub trace_limit: usize,
    pub source_cycles: usize,
    pub adapted_cycles: usize,
    pub ram_exponents: Option<Vec<u8>>,
}

#[derive(Debug)]
struct ExecutionGeometry;

impl Display for ExecutionGeometry {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.write_str("invalid caller statement geometry")
    }
}

impl Error for ExecutionGeometry {}

impl Execution {
    pub fn memory(&self) -> MemoryConfig {
        let [input, output, trusted, advice, stack, heap] = self.memory;
        MemoryConfig {
            max_input_size: input,
            max_output_size: output,
            max_trusted_advice_size: trusted,
            max_untrusted_advice_size: advice,
            stack_size: stack,
            heap_size: heap,
            program_size: None,
        }
    }

    pub fn check(&self) -> PipelineResult<()> {
        let log_t = TraceExponent::try_from(u64::from(self.log_t))?;
        let [_, _, _, advice, _, _] = self.memory;
        if log_t.get() == 0
            || !chunk_index_in_horizon(0, self.n_max)
            || self.source_cycles == 0
            || self.source_cycles > self.trace_limit
            || self.source_cycles != self.adapted_cycles
            || advice == 0
            || !self.halt_pc.is_multiple_of(4)
        {
            return Err(ExecutionGeometry.into());
        }
        Ok(())
    }

    pub fn genesis(&self, memory: MemoryConfig, output: Vec<u8>) -> PipelineResult<Statement> {
        Ok(Statement {
            device: JoltDevice {
                memory_layout: MemoryLayout::try_new(&memory)?,
                outputs: output,
                ..JoltDevice::default()
            },
            continuation: None,
        })
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PublicStatement {
    device: JoltDevice,
    continuation: Option<Endpoint>,
}

impl From<&Statement> for PublicStatement {
    fn from(statement: &Statement) -> Self {
        Self {
            device: statement.device.clone(),
            continuation: statement.continuation.as_ref().map(Endpoint::from),
        }
    }
}

impl TryFrom<PublicStatement> for Statement {
    type Error = Box<dyn Error>;

    fn try_from(wire: PublicStatement) -> PipelineResult<Self> {
        Ok(Self {
            device: wire.device,
            continuation: wire.continuation.map(Endpoint::try_into).transpose()?,
        })
    }
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum Endpoint {
    First {
        pc_in: u64,
        t_c: u64,
        pc_out: u64,
        r_out: Vec<u64>,
        snapshot_out: Snapshot,
    },
    Middle {
        pc_in: u64,
        c: u32,
        t_c: u64,
        pc_out: u64,
        r_in: Vec<u64>,
        r_out: Vec<u64>,
        snapshot_in: Snapshot,
        snapshot_out: Snapshot,
    },
    Last {
        pc_in: u64,
        c: u32,
        r_in: Vec<u64>,
        snapshot_in: Snapshot,
    },
}

impl From<&Continuation> for Endpoint {
    fn from(continuation: &Continuation) -> Self {
        match continuation {
            Continuation::First {
                pc_in,
                t_c,
                pc_out,
                r_out,
                snapshot_out,
            } => Self::First {
                pc_in: *pc_in,
                t_c: *t_c,
                pc_out: *pc_out,
                r_out: r_out.clone(),
                snapshot_out: (*snapshot_out).into(),
            },
            Continuation::Middle {
                pc_in,
                c,
                t_c,
                pc_out,
                r_in,
                r_out,
                snapshot_in,
                snapshot_out,
            } => Self::Middle {
                pc_in: *pc_in,
                c: *c,
                t_c: *t_c,
                pc_out: *pc_out,
                r_in: r_in.clone(),
                r_out: r_out.clone(),
                snapshot_in: (*snapshot_in).into(),
                snapshot_out: (*snapshot_out).into(),
            },
            Continuation::Last {
                pc_in,
                c,
                r_in,
                snapshot_in,
            } => Self::Last {
                pc_in: *pc_in,
                c: *c,
                r_in: r_in.clone(),
                snapshot_in: (*snapshot_in).into(),
            },
        }
    }
}

impl TryFrom<Endpoint> for Continuation {
    type Error = Box<dyn Error>;

    fn try_from(wire: Endpoint) -> PipelineResult<Self> {
        Ok(match wire {
            Endpoint::First {
                pc_in,
                t_c,
                pc_out,
                r_out,
                snapshot_out,
            } => Self::First {
                pc_in,
                t_c,
                pc_out,
                r_out,
                snapshot_out: snapshot_out.try_into()?,
            },
            Endpoint::Middle {
                pc_in,
                c,
                t_c,
                pc_out,
                r_in,
                r_out,
                snapshot_in,
                snapshot_out,
            } => Self::Middle {
                pc_in,
                c,
                t_c,
                pc_out,
                r_in,
                r_out,
                snapshot_in: snapshot_in.try_into()?,
                snapshot_out: snapshot_out.try_into()?,
            },
            Endpoint::Last {
                pc_in,
                c,
                r_in,
                snapshot_in,
            } => Self::Last {
                pc_in,
                c,
                r_in,
                snapshot_in: snapshot_in.try_into()?,
            },
        })
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    n: u8,
    root: [u8; 32],
    samples: Option<[[u8; 16]; 2]>,
}

impl From<SnapshotIdentity> for Snapshot {
    fn from(identity: SnapshotIdentity) -> Self {
        Self {
            n: identity.n(),
            root: identity.root(),
            samples: identity
                .samples()
                .map(|samples| samples.map(|sample| sample.to_raw().to_le_bytes())),
        }
    }
}

impl TryFrom<Snapshot> for SnapshotIdentity {
    type Error = Box<dyn Error>;

    fn try_from(wire: Snapshot) -> PipelineResult<Self> {
        let samples = wire
            .samples
            .map(|samples| samples.map(|sample| F128::from_raw(u128::from_le_bytes(sample))));
        Ok(Self::new(wire.n, wire.root, samples)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // keep: (c) any supplied exponent, horizon and halt address obey the statement bounds.
    #[test]
    fn execution_admission_checks_arbitrary_geometry() {
        for log_t in 0..=u8::MAX {
            for n_max in [0, 1, 256, 1 << 20, (1 << 20) + 1, u32::MAX] {
                for (halt_pc, source_cycles, adapted_cycles) in [
                    (0, 33, 33),
                    (1, 33, 33),
                    (u64::MAX - 3, 33, 33),
                    (u64::MAX, 33, 33),
                    (0, 0, 0),
                    (0, 257, 257),
                    (0, 33, 32),
                    (0, usize::MAX, usize::MAX),
                ] {
                    let execution = Execution {
                        memory: [0, 8, 0, 8, 256, 16384],
                        log_t,
                        n_max,
                        halt_pc,
                        trace_limit: 256,
                        source_cycles,
                        adapted_cycles,
                        ram_exponents: None,
                    };
                    assert_eq!(
                        execution.check().is_ok(),
                        (1..=31).contains(&log_t)
                            && (1..=1 << 20).contains(&n_max)
                            && halt_pc & 3 == 0
                            && (1..=256).contains(&source_cycles)
                            && source_cycles == adapted_cycles
                    );
                }
            }
        }
    }
}
