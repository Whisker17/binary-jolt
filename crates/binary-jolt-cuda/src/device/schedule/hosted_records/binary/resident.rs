use super::{Packet, Plan, Ranges};
#[cfg(not(feature = "cuda"))]
use crate::device::ffi::ERROR_NO_DEVICE;
use crate::device::ffi::{Handle, Status};
use crate::device::schedule::ScheduleError;
use crate::device::{DeviceTable, ProofContext, Shape, TableId};
use binary_jolt_transcript::schedule::Failure;
use binary_jolt_verifier::statement::FamilyDescriptor;
use jolt_field::F128;
use std::ffi::c_void;
use std::ops::RangeInclusive;

#[derive(Clone, Debug)]
pub struct Allocation {
    plan: Plan,
    metadata: TableId<u64>,
    work: TableId<F128>,
    result: TableId<F128>,
}

pub struct Prepared {
    allocation: Allocation,
    metadata: DeviceTable<F128>,
    last: Option<u64>,
}

pub struct Session<'a> {
    prepared: &'a Prepared,
    frame: &'a DeviceTable<F128>,
    bits: &'a DeviceTable<F128>,
    work: DeviceTable<F128>,
    out: DeviceTable<F128>,
    generation: u64,
}

/// The common driver must finish all active rounds before the outside bind.
/// The consuming transition prevents a second bind or an early F close.
pub struct Endpoints<'a>(Session<'a>);

#[repr(C)]
pub(super) struct Args {
    pub packets: [Packet; 2],
    pub metadata: *const u64,
    pub bits: *const u64,
    pub frame: *const F128,
    pub work: *mut F128,
    pub out: *mut F128,
    pub generation: u64,
    pub count: u32,
    pub rounds: u32,
}
const _: () = assert!(size_of::<Args>() == 248);

fn invalid() -> ScheduleError {
    ScheduleError::at(0, Failure::TableShape)
}

impl Plan {
    pub fn declare(
        self,
        arena: &mut Shape,
        bytecode: u32,
        last_reader: u32,
    ) -> Result<Allocation, ScheduleError> {
        if self.descriptor.log_T() != arena.log_t() as usize || bytecode > last_reader {
            return Err(invalid());
        }
        arena.declaring(|shape| {
            let lifetime = RangeInclusive::new(bytecode, last_reader);
            Ok(Allocation {
                metadata: shape.table(self.recipe.len(), bytecode..=bytecode)?,
                work: shape.table(self.workspace, bytecode..=bytecode)?,
                result: shape.table(self.result, lifetime)?,
                plan: self,
            })
        })
    }

    pub fn check_receipt(
        &self,
        family: usize,
        generation: u64,
        field: F128,
    ) -> Result<(), ScheduleError> {
        let packet = self
            .packets
            .get(..self.groups.len())
            .and_then(|p| p.get(family))
            .ok_or_else(invalid)?;
        let completed = (1_u128 << 96) | (u128::from(packet.gf) << 64) | u128::from(generation);
        if field.to_raw() != completed {
            return Err(invalid());
        }
        Ok(())
    }
}

impl Allocation {
    /// Cold, immutable geometry. The proof's point and upstream claims come
    /// from the device frame, never from hosted CPU kernels.
    pub fn install(self, ctx: &ProofContext) -> Result<Prepared, ScheduleError> {
        let metadata =
            DeviceTable::from_host(ctx, self.metadata, &self.plan.recipe)?.ordered_fields();
        Ok(Prepared {
            allocation: self,
            metadata,
            last: None,
        })
    }
}

impl Prepared {
    pub fn plan(&self) -> &Plan {
        &self.allocation.plan
    }

    pub fn start<'a>(
        &'a mut self,
        descriptor: &FamilyDescriptor,
        ranges: &[Ranges],
        bits: &'a DeviceTable<F128>,
        frame: &'a DeviceTable<F128>,
        generation: u64,
    ) -> Result<Session<'a>, ScheduleError> {
        let plan = self.plan();
        let ctx = &self.metadata.ctx;
        if descriptor != &plan.descriptor
            || ranges != plan.ranges()
            || bits.len() != plan.committed_fields()
            || frame.len() != plan.frame
            || !ctx.same_context(&bits.ctx)
            || !ctx.same_context(&frame.ctx)
            || bits.lease.same_claim(&frame.lease)
            || self.last.is_some_and(|prior| generation <= prior)
        {
            return Err(invalid());
        }
        let work = ctx.reserve(self.allocation.work, plan.workspace)?;
        let out = ctx.reserve(self.allocation.result, plan.result)?;
        self.last = Some(generation);
        let session = Session {
            prepared: self,
            frame,
            bits,
            work,
            out,
            generation,
        };
        session.job("cuda.g.Q.setup", 0)?;
        Ok(session)
    }
}

impl<'a> Session<'a> {
    fn args(&self) -> Args {
        let plan = self.prepared.plan();
        Args {
            packets: plan.packets,
            metadata: self.prepared.metadata.device().cast(),
            bits: self.bits.device().cast(),
            frame: self.frame.device().cast(),
            work: self.work.device_mut().cast(),
            out: self.out.device_mut().cast(),
            generation: self.generation,
            count: plan.groups.len() as u32,
            rounds: plan.rounds as u32,
        }
    }

    fn submit(
        &self,
        name: &'static str,
        extra: &[&DeviceTable<F128>],
        launch: impl FnOnce(&Args, Handle) -> Status,
    ) -> Result<(), ScheduleError> {
        let tables = [
            &self.prepared.metadata,
            self.bits,
            self.frame,
            &self.work,
            &self.out,
        ];
        self.out.ctx.launch(
            name,
            tables.into_iter().chain(extra.iter().copied()),
            |stream| launch(&self.args(), stream),
        )?;
        Ok(())
    }

    fn job(&self, name: &'static str, phase: u32) -> Result<(), ScheduleError> {
        self.submit(name, &[], |args, stream| launch(args, stream, phase))
    }

    /// Let the cooperative Bytecode driver copy the checked packet by value.
    /// Every callback must finish its grid barrier before the next transcript draw.
    pub fn project(
        self,
        additional: &[&DeviceTable<F128>],
        driver: impl FnOnce(*const c_void, *mut c_void) -> i32,
    ) -> Result<Endpoints<'a>, ScheduleError> {
        self.submit("binary.bytecode.driver", additional, |args, stream| {
            driver(std::ptr::from_ref(args).cast(), stream)
        })?;
        if self
            .prepared
            .plan()
            .groups
            .iter()
            .any(|g| !g.window.is_empty())
        {
            self.job("cuda.g.Q.bind", 1)?;
        }
        self.job("cuda.g.Q.terminal", 2)?;
        Ok(Endpoints(self))
    }
}

impl Endpoints<'_> {
    /// Read only the sender intervals until port and bigint closure.
    pub fn senders(&self) -> DeviceTable<F128> {
        let out = &self.0.out;
        let fields = self
            .0
            .prepared
            .plan()
            .ranges()
            .iter()
            .map(|r| r.sender.len())
            .sum();
        DeviceTable::new(out.ctx.clone(), out.lease.clone(), fields).into_read_only()
    }

    pub fn close(self) -> Result<DeviceTable<F128>, ScheduleError> {
        self.0.job("cuda.g.F.tensors", 3)?;
        self.validate()
    }

    fn validate(self) -> Result<DeviceTable<F128>, ScheduleError> {
        self.0.job("cuda.g.F.validate", 4)?;
        Ok(self.0.out.into_read_only())
    }
}

#[cfg(feature = "cuda")]
fn launch(args: &Args, stream: Handle, phase: u32) -> Status {
    unsafe extern "C" {
        fn binary_jolt_launch_projection_job(
            args: *const Args,
            stream: Handle,
            phase: u32,
        ) -> Status;
    }
    crate::device::telemetry::called("binary_jolt_launch_projection_job");
    // SAFETY: start checked all shapes. The stream orders uses of the five leases
    // and each launch copies the packet before returning.
    unsafe { binary_jolt_launch_projection_job(args, stream, phase) }
}
#[cfg(not(feature = "cuda"))]
fn launch(_: &Args, _: Handle, _: u32) -> Status {
    ERROR_NO_DEVICE
}
