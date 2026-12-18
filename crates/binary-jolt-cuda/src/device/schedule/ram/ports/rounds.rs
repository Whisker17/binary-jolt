use std::ffi::c_void;
use std::ptr;

use binary_jolt_transcript::schedule::Failure;
use jolt_field::F128;

use super::super::{Cuda, Kernels, Launch, Mode, PointArgs, RamStep};
use super::{invalid, Built, DeviceTable, Handle, ScheduleError, Status};
use crate::device::ffi::SUCCESS;
use crate::device::schedule::outer::Slots;

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub(crate) struct History {
    directory: Handle,
    groups: Handle,
    count: u64,
    fault: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Project {
    history: History,
    rules: *const c_void,
    occurrences: *const c_void,
    writers: *const c_void,
    reads: *const c_void,
    deltas: *const c_void,
    q: *const c_void,
    address: Handle,
}

#[repr(C)]
struct PortRound {
    history: History,
    rules: *const c_void,
    shares: Handle,
    challenge: *const c_void,
    coefficient: *const c_void,
    point: *const c_void,
    scratch: *const c_void,
    params: *const c_void,
    values: *const c_void,
    out: Handle,
    suffix: *const c_void,
    low_offset: u64,
    high_offset: u64,
    low_bits: u32,
    high_bits: u32,
    round: u32,
    log_t: u32,
    families: u32,
    value: u32,
}

#[derive(Clone, Debug)]
pub(crate) struct Projected {
    rules: DeviceTable<F128>,
    directory: DeviceTable<F128>,
    groups: DeviceTable<F128>,
    shares: DeviceTable<F128>,
}

impl Built {
    pub(crate) fn projected(&self) -> Projected {
        Projected {
            rules: self.rules.clone(),
            directory: self.cycles.clone(),
            groups: self.projected.clone(),
            shares: self.shares.clone(),
        }
    }
}

impl Projected {
    pub(crate) fn inputs(&self) -> impl Iterator<Item = &DeviceTable<F128>> {
        [&self.rules, &self.directory, &self.groups, &self.shares].into_iter()
    }

    pub(crate) fn outputs(&self) -> Result<Vec<F128>, ScheduleError> {
        let fields = self.shares.to_host()?;
        if fields.len() != self.shares.len() {
            return Err(invalid());
        }
        Ok(fields)
    }

    pub(crate) fn kernels<'a>(
        &'a self,
        step: &impl Slots<&'a DeviceTable<F128>>,
        local: RamStep,
        read: Option<(&'a Built, Option<&'a DeviceTable<F128>>)>,
        log_t: usize,
    ) -> Result<PortKernels, Failure> {
        let history = History {
            fault: ptr::null(),
            directory: step.input(&self.directory)?.cast_mut(),
            groups: step.input(&self.groups)?.cast_mut(),
            count: (self.directory.len() - 1) as u64,
        };
        let project = read
            .map(|(b, q)| {
                Ok::<_, Failure>(Project {
                    history,
                    rules: step.input(&self.rules)?,
                    occurrences: step.input(&b.occurrences)?,
                    writers: if b.counts.writers == 0 {
                        ptr::null()
                    } else {
                        step.input(&b.writers)?
                    },
                    reads: step.input(&b.reads)?,
                    deltas: if b.counts.writers == 0 {
                        ptr::null()
                    } else {
                        step.input(&b.deltas)?
                    },
                    q: if b.counts.writers == 0 {
                        ptr::null()
                    } else {
                        q.map(|t| step.input(t)).transpose()?.unwrap_or(ptr::null())
                    },
                    address: ptr::null_mut(),
                })
            })
            .transpose()?;
        Ok(PortKernels {
            history,
            project,
            rules: step.input(&self.rules)?,
            shares: step.input(&self.shares)?.cast_mut(),
            families: (self.shares.len() / 2) as u32,
            log_t: log_t as u32,
            terminal: matches!(local, RamStep::Terminal { first: 0, .. }),
        })
    }
}

pub(crate) struct PortKernels {
    history: History,
    project: Option<Project>,
    rules: *const c_void,
    shares: Handle,
    families: u32,
    log_t: u32,
    terminal: bool,
}

impl Kernels for PortKernels {
    unsafe fn launch(&self, launch: &Launch, stream: Handle) -> Status {
        let mut native = *launch;
        let mut round = PortRound {
            history: self.history,
            rules: self.rules,
            shares: self.shares,
            challenge: ptr::null(),
            coefficient: ptr::null(),
            point: ptr::null(),
            scratch: ptr::null(),
            params: ptr::null(),
            values: ptr::null(),
            out: ptr::null_mut(),
            suffix: ptr::null(),
            low_offset: 0,
            high_offset: 0,
            low_bits: 0,
            high_bits: 0,
            round: self.log_t,
            log_t: self.log_t,
            families: self.families,
            value: u32::from(self.project.is_none()),
        };
        let correct = match &mut native {
            Launch::Chunks(args) => {
                args.source.ports = self.history;
                false
            }
            Launch::Pair(args) => {
                args.source.ports = self.history;
                round.challenge = args.challenge;
                round.coefficient = args.coefficient;
                round.point = args.point;
                round.scratch = args.scratch;
                round.suffix = args.eq;
                round.low_offset = args.lo_offset;
                round.high_offset = args.hi_offset;
                round.low_bits = args.lo_bits;
                round.high_bits = self.log_t - args.round - 1 - args.lo_bits;
                round.values = if args.mode == Mode::Fused as u32 {
                    args.b[1]
                } else {
                    args.a[1]
                };
                round.out = args.out.cast_mut();
                round.round = args.round;
                true
            }
            Launch::Value(args) => {
                round.challenge = args.challenge;
                round.coefficient = args.coefficient;
                round.point = args.point;
                round.scratch = args.scratch;
                round.params = args.params;
                round.suffix = args.suffix;
                round.low_offset = args.ea;
                round.high_offset = args.eb;
                round.low_bits = args.la;
                round.high_bits = args.lb;
                round.out = args.out.cast_mut();
                round.round = args.round;
                true
            }
            Launch::Terminal(args) => {
                round.challenge = args.challenge;
                self.terminal
            }
            Launch::Point(_) | Launch::Words(_) | Launch::Reset(_) => false,
        };
        // SAFETY: the batch leases the directory, projections and all native inputs for the entire graph.
        unsafe {
            let status = Cuda.launch(&native, stream);
            if status != SUCCESS {
                return status;
            }
            if let (Launch::Point(point), Some(project)) = (&native, &self.project) {
                #[cfg(feature = "cuda")]
                crate::device::telemetry::called("bjg_ram_ports_project");
                return raw::bjg_ram_ports_project(&raw const *project, &raw const *point, stream);
            }
            if correct {
                #[cfg(feature = "cuda")]
                crate::device::telemetry::called("bjg_ram_ports_round");
                return raw::bjg_ram_ports_round(&raw const round, stream);
            }
        }
        SUCCESS
    }
}

#[cfg(feature = "cuda")]
mod raw {
    use super::{Handle, PointArgs, PortRound, Project, Status};
    extern "C" {
        pub(super) fn bjg_ram_ports_project(
            args: *const Project,
            point: *const PointArgs,
            stream: Handle,
        ) -> Status;
        pub(super) fn bjg_ram_ports_round(args: *const PortRound, stream: Handle) -> Status;
    }
}
#[cfg(not(feature = "cuda"))]
mod raw {
    use super::{Handle, PointArgs, PortRound, Project, Status};
    use crate::device::ffi::ERROR_NO_DEVICE;
    pub(super) unsafe fn bjg_ram_ports_project(
        _: *const Project,
        _: *const PointArgs,
        _: Handle,
    ) -> Status {
        ERROR_NO_DEVICE
    }
    pub(super) unsafe fn bjg_ram_ports_round(_: *const PortRound, _: Handle) -> Status {
        ERROR_NO_DEVICE
    }
}
