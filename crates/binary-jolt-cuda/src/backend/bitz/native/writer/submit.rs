use super::*;

use crate::bitz::aux_reduce::records_projection::ScatterRows;
use crate::device::schedule::SchedulePlan;

use binary_jolt_verifier::grinding::VectorProver;

use std::{ffi::c_void, sync::Arc};

pub(in crate::backend) struct Input<'a, 'k> {
    pub source: CompactSource,
    pub native: Option<(&'a CudaSession<'a>, ScatterRows<'a>, PlacedGeometry<'a>)>,
    pub transcript: &'a mut BinaryJoltTranscript,
    pub wire: &'a mut Output,
    pub scatter: &'a mut Scatter<'a>,
    pub keccak: Option<Shared<'a, 'k>>,
    pub vectors: Option<&'a mut VectorProver>,
}
impl BitzLayouts {
    pub(in crate::backend) fn submit_placed(
        &self,
        ctx: &ProofContext,
        input: Option<Input<'_, '_>>,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        let Some(Input {
            source,
            native,
            transcript,
            wire,
            scatter,
            keccak,
            vectors,
        }) = input
        else {
            crate::device::telemetry::decline("bitz.missing_placement", true);
            return Err(BinaryJoltProverError::Device(Box::new(MissingPlacement)));
        };
        let error = |e| BinaryJoltProverError::Device(Box::new(e));
        if native
            .as_ref()
            .is_some_and(|(_, _, p)| !self.admits_placed(p))
        {
            return Err(error(BitzError::Shape));
        }
        let joint = (!self.sparse.is_empty()).then(|| Arc::new(JointOuter::default()));
        let native = native.map(|(session, rows, _)| {
            (
                session,
                SparseReplay {
                    rows,
                    writer: joint.clone(),
                },
            )
        });
        let mut pending = replay_verifier(transcript);
        let mut writer = ArithmeticWriter {
            layouts: self,
            ctx,
            source,
            transcript: &mut pending,
            wire,
            scatter,
            keccak,
            vectors,
        };
        let run = self
            .produce(
                ctx,
                BorrowedArithmetic {
                    source,
                    native,
                    writer: &mut writer,
                },
            )
            .map_err(error)?;
        transcript.duplex_sponge_state = pending.duplex_sponge_state;
        Ok(run)
    }
}

type Ptr = *mut c_void;
#[repr(C)]
struct CompletionKey {
    ticket: u64,
    generation: u64,
    source: u64,
    primary: u64,
    secondary: u64,
}
#[repr(u32)]
#[derive(Clone, Copy)]
pub(super) enum Op {
    #[cfg(all(test, feature = "test-utils"))]
    Columns = 1,
    Roots = 2,
    Compile = 4,
    Project = 5,
    Normalize = 6,
    #[cfg(all(test, feature = "test-utils"))]
    PrepareStatistics = 7,
    #[cfg(all(test, feature = "test-utils"))]
    QueryColumns = 9,
}

#[expect(
    unsafe_code,
    reason = "device calls borrow the front and forest workspaces on one proof stream"
)]
unsafe extern "C" {
    pub(super) fn binary_jolt_bitz_front_setup(
        stream: Ptr,
        node: Ptr,
        front: Ptr,
        bytes: u64,
        fault: *mut u32,
        prime: &PrimeParameters,
        plan: &FrontPlan,
    ) -> i32;
    #[cfg(all(test, feature = "test-utils"))]
    pub(super) fn binary_jolt_bitz_front_packet(
        stream: Ptr,
        node: Ptr,
        front: Ptr,
        fault: *mut u32,
        op: u32,
        index: u64,
    ) -> i32;
    pub(super) fn binary_jolt_bitz_front_run(
        stream: Ptr,
        node: Ptr,
        front: Ptr,
        fault: *mut u32,
        slots: u64,
        bits_log: u64,
        levels: u64,
        max_blocks: u32,
    ) -> i32;
    pub(super) fn binary_jolt_bitz_forest_init(
        stream: Ptr,
        node: Ptr,
        plan: &BatchPlan,
        leases: *const ForestLease,
        args: &ForestArgs,
    ) -> i32;
    fn binary_jolt_bitz_forest_step(
        stream: Ptr,
        node: Ptr,
        fault: *mut u32,
        op: u32,
        index: u64,
        max_blocks: u32,
    ) -> i32;
    fn binary_jolt_bitz_forest_round(
        stream: Ptr,
        node: Ptr,
        fault: *mut u32,
        plan: &BatchPlan,
        index: u64,
        max_blocks: u32,
        count: u32,
        rho_lo: u64,
        rho_hi: u64,
    ) -> i32;
    fn binary_jolt_bitz_forest_apply_selector(
        stream: Ptr,
        node: Ptr,
        fault: *mut u32,
        s0_lo: u64,
        s0_hi: u64,
        s1_lo: u64,
        s1_hi: u64,
    ) -> i32;
    fn binary_jolt_bitz_complete(
        stream: Ptr,
        node: *const c_void,
        bytes: u64,
        fault: *mut u32,
        key: CompletionKey,
        output: *mut u64,
    ) -> i32;
}

pub(super) struct Launch<'a> {
    pub ctx: &'a ProofContext,
    pub tables: Vec<&'a Table>,
    pub config: &'a FrontPlan,
    pub args: &'a ForestArgs,
    pub banks: &'a PlacedBanks,
    pub front: &'a Table,
    pub node: &'a Table,
    pub fault: &'a Table,
    pub completion: &'a Table,
}
fn checked(status: i32) -> Result<(), i32> {
    if status == 0 {
        Ok(())
    } else {
        Err(status)
    }
}
#[expect(
    unsafe_code,
    reason = "the proof stream pins all nested tables until the completion receipt"
)]
impl Launch<'_> {
    fn segment(
        &self,
        name: &'static str,
        f: impl FnOnce(Ptr, Ptr, *mut u32) -> Result<(), i32>,
    ) -> Result<(), BitzError> {
        self.ctx
            .launch(name, self.tables.iter().copied(), |stream| {
                f(
                    stream,
                    self.node.device_mut(),
                    self.fault.device_mut().cast(),
                )
                .err()
                .unwrap_or_default()
            })?;
        Ok(())
    }
    pub(super) fn front(&self, prime: &PrimeParameters) -> Result<u32, BitzError> {
        let c = self.config;
        self.segment("binary_jolt_launch_bitz_resident", |stream, node, fault| {
            let front = self.front.device_mut();
            // SAFETY: the shape reserved the queried byte extents and one lease per scheduled forest.
            unsafe {
                checked(SchedulePlan::bitz_launch(
                    "binary_jolt_launch_bitz_forest_init",
                    || {
                        binary_jolt_bitz_forest_init(
                            stream,
                            node,
                            &self.banks.schedule,
                            self.banks.leases.as_ptr(),
                            self.args,
                        )
                    },
                ))?;
                checked(SchedulePlan::bitz_launch(
                    "binary_jolt_launch_bitz_front_setup",
                    || {
                        binary_jolt_bitz_front_setup(
                            stream,
                            node,
                            front,
                            len(self.front) * 16,
                            fault,
                            prime,
                            c,
                        )
                    },
                ))?;
                checked(SchedulePlan::bitz_launch(
                    "binary_jolt_launch_bitz_resident",
                    || {
                        binary_jolt_bitz_front_run(
                            stream,
                            node,
                            front,
                            fault,
                            c.slots,
                            c.bits_log,
                            c.levels,
                            self.banks.max_blocks,
                        )
                    },
                ))?;
            }
            Ok(())
        })?;
        Ok(self.fault.read_prefix(1)?[0].to_raw() as u32)
    }
    pub(super) fn forest(&self, plan: &BitzPlan) -> Result<u32, BitzError> {
        let c = self.config;
        self.segment("binary_jolt_bitz_forest_step", |stream, node, fault| {
            let issue = |op: Op, i| {
                // SAFETY: the continuation uses the original node and pinned operand tables.
                unsafe {
                    checked(SchedulePlan::bitz_launch(
                        "binary_jolt_launch_bitz_forest_step",
                        || {
                            binary_jolt_bitz_forest_step(
                                stream,
                                node,
                                fault,
                                op as u32,
                                i,
                                self.banks.max_blocks,
                            )
                        },
                    ))
                }
            };
            issue(Op::Roots, 0)?;
            let batch = Batch::new(&plan.schedule.levels);
            for layer in batch.layers() {
                for (round, count) in round_groups(batch, layer.parent_vars()) {
                    let index = ((layer.index() as u64) << 32) | round as u64;
                    self.enqueue_round(stream, node, fault, index, count, None)?;
                }
            }
            issue(Op::Compile, 0)?;
            issue(Op::Project, self.args.split_fields[3])?;
            issue(Op::Normalize, 0)?;
            let key = CompletionKey {
                ticket: c.ticket,
                generation: c.generation,
                source: c.source,
                primary: c.bits.p[0],
                secondary: c.bits.p[3],
            };
            // SAFETY: after normalization the unused factor slot has at least one writable field.
            unsafe {
                checked(SchedulePlan::bitz_launch(
                    "binary_jolt_launch_bitz_complete",
                    || {
                        binary_jolt_bitz_complete(
                            stream,
                            node,
                            self.args.bytes,
                            fault,
                            key,
                            self.completion.device_mut().cast(),
                        )
                    },
                ))
            }
        })?;
        let [ticket, status] = limbs(self.completion.read_prefix(1)?[0]);
        if ticket != c.ticket {
            return Err(BitzError::ScheduleReceipt);
        }
        status.try_into().map_err(|_| BitzError::ScheduleReceipt)
    }

    pub(super) fn step_op(&self, op: u32, index: u64) -> Result<u32, BitzError> {
        self.segment("binary_jolt_bitz_forest_step", |stream, node, fault| {
            // SAFETY: the continuation uses the original node and pinned operand tables.
            unsafe {
                checked(SchedulePlan::bitz_launch(
                    "binary_jolt_launch_bitz_forest_step",
                    || {
                        binary_jolt_bitz_forest_step(
                            stream,
                            node,
                            fault,
                            op,
                            index,
                            self.banks.max_blocks,
                        )
                    },
                ))
            }
        })?;
        Ok(self.fault.read_prefix(1)?[0].to_raw() as u32)
    }

    fn enqueue_round(
        &self,
        stream: Ptr,
        node: Ptr,
        fault: *mut u32,
        index: u64,
        count: u32,
        bind: Option<F128>,
    ) -> Result<(), i32> {
        let [lo, hi] = bind.map(limbs).unwrap_or_default();
        // SAFETY: the segment pins the node and tables. The launcher reads the plan by value.
        unsafe {
            checked(SchedulePlan::bitz_launch(
                "binary_jolt_launch_bitz_forest_round",
                || {
                    binary_jolt_bitz_forest_round(
                        stream,
                        node,
                        fault,
                        &self.banks.schedule,
                        index,
                        self.banks.max_blocks,
                        count,
                        lo,
                        hi,
                    )
                },
            ))
        }
    }

    pub(super) fn round(
        &self,
        index: u64,
        count: u32,
        bind: Option<F128>,
    ) -> Result<u32, BitzError> {
        self.segment("binary_jolt_bitz_forest_round", |stream, node, fault| {
            self.enqueue_round(stream, node, fault, index, count, bind)
        })?;
        Ok(self.fault.read_prefix(1)?[0].to_raw() as u32)
    }

    pub(super) fn apply_selector(&self, s0: F128, s1: F128) -> Result<u32, BitzError> {
        let [s0_lo, s0_hi] = limbs(s0);
        let [s1_lo, s1_hi] = limbs(s1);
        self.segment(
            "binary_jolt_bitz_forest_apply_selector",
            |stream, node, fault| {
                // SAFETY: the continuation pins `node` and `fault` on this stream.
                unsafe {
                    checked(SchedulePlan::bitz_launch(
                        "binary_jolt_launch_bitz_forest_apply_selector",
                        || {
                            binary_jolt_bitz_forest_apply_selector(
                                stream, node, fault, s0_lo, s0_hi, s1_lo, s1_hi,
                            )
                        },
                    ))
                }
            },
        )?;
        Ok(self.fault.read_prefix(1)?[0].to_raw() as u32)
    }

    pub(super) fn finish_shared_forest(&self, pieces: u64) -> Result<u32, BitzError> {
        let c = self.config;
        self.segment("binary_jolt_bitz_forest_step", |stream, node, fault| {
            let issue = |op: Op, i| {
                // SAFETY: the continuation uses the original node and pinned operand tables.
                unsafe {
                    checked(SchedulePlan::bitz_launch(
                        "binary_jolt_launch_bitz_forest_step",
                        || {
                            binary_jolt_bitz_forest_step(
                                stream,
                                node,
                                fault,
                                op as u32,
                                i,
                                self.banks.max_blocks,
                            )
                        },
                    ))
                }
            };
            issue(Op::Compile, 0)?;
            issue(Op::Project, pieces)?;
            issue(Op::Normalize, 0)?;
            let key = CompletionKey {
                ticket: c.ticket,
                generation: c.generation,
                source: c.source,
                primary: c.bits.p[0],
                secondary: c.bits.p[3],
            };
            // SAFETY: after normalization the completion slot has at least one writable field.
            unsafe {
                checked(SchedulePlan::bitz_launch(
                    "binary_jolt_launch_bitz_complete",
                    || {
                        binary_jolt_bitz_complete(
                            stream,
                            node,
                            self.args.bytes,
                            fault,
                            key,
                            self.completion.device_mut().cast(),
                        )
                    },
                ))
            }
        })?;
        let [ticket, status] = limbs(self.completion.read_prefix(1)?[0]);
        if ticket != c.ticket {
            return Err(BitzError::ScheduleReceipt);
        }
        status.try_into().map_err(|_| BitzError::ScheduleReceipt)
    }
}
