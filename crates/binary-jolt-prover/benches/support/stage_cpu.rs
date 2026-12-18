use std::sync::Arc;
use std::sync::PoisonError;
use std::time::Duration;

use tracing::span::Id;

use super::super::{CpuInterval, CpuTotal, CpuTotals, StageTiming};
use super::{Error as CpuError, Sample, Usage};

#[derive(Default)]
pub(crate) struct CpuState {
    totals: CpuTotals,
    active: Vec<Id>,
    overlap_epoch: u64,
}

pub(crate) struct PendingCpu {
    sample: Result<Sample, CpuError>,
    overlap_epoch: u64,
    disjoint: bool,
}

impl CpuState {
    pub(crate) fn enter(&mut self, id: &Id) -> PendingCpu {
        let disjoint = self.active.is_empty();
        if !disjoint {
            self.overlap_epoch += 1;
        }
        self.active.push(id.clone());
        PendingCpu {
            sample: Sample::read(),
            overlap_epoch: self.overlap_epoch,
            disjoint,
        }
    }

    pub(crate) fn exit(&mut self, id: &Id, key: &Arc<str>, pending: PendingCpu, busy: Duration) {
        let end = Sample::read();
        self.active.retain(|active| active != id);
        let usage = if !pending.disjoint || pending.overlap_epoch != self.overlap_epoch {
            Err(CpuError(
                "overlapping top-level process CPU intervals".to_owned(),
            ))
        } else {
            pending
                .sample
                .clone()
                .and_then(|start| end.clone().and_then(|end| start.delta(&end)))
        };
        let index = self
            .totals
            .iter()
            .position(|(each, _)| each == key)
            .unwrap_or_else(|| {
                self.totals.push((
                    Arc::clone(key),
                    CpuTotal {
                        usage: Ok(Usage::default()),
                        host_busy: Duration::ZERO,
                        intervals: Vec::new(),
                    },
                ));
                self.totals.len() - 1
            });
        let total = &mut self.totals[index].1;
        total.usage = total
            .usage
            .clone()
            .and_then(|total| usage.clone().map(|usage| total.combined(usage)));
        total.host_busy += busy;
        total.intervals.push(CpuInterval {
            start: pending.sample,
            end,
            usage,
        });
    }
}

impl StageTiming {
    /// Taking wall totals does not consume these raw CPU samples.
    pub fn take_cpu(&self) -> CpuTotals {
        self.cpu.as_ref().map_or_else(Vec::new, |cpu| {
            std::mem::take(&mut cpu.lock().unwrap_or_else(PoisonError::into_inner).totals)
        })
    }
}
