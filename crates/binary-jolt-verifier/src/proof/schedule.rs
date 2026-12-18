use super::*;

/// Batch schedules in wire order; batch `memory.image` is present only for a committed program.
#[derive(Clone, Debug)]
pub struct Schedule {
    pub spartan_outer: BatchPrelude<F128>,
    pub router_slots: BatchPrelude<F128>,
    pub router_cycles: BatchPrelude<F128>,
    pub memory_read: BatchPrelude<F128>,
    pub memory_image: Option<BatchPrelude<F128>>,
    pub memory_value: BatchPrelude<F128>,
    pub memory_bytecode: BatchPrelude<F128>,
    pub reduce_cycles: BatchPrelude<F128>,
}

impl Schedule {
    /// The present batches in wire order, each with its nonce owner.
    pub fn hosts(&self) -> impl Iterator<Item = (RoundBatch, &BatchPrelude<F128>)> {
        [
            (RoundBatch::Outer, &self.spartan_outer),
            (RoundBatch::Slots, &self.router_slots),
            (RoundBatch::Cycles, &self.router_cycles),
            (RoundBatch::Read, &self.memory_read),
        ]
        .into_iter()
        .chain(
            self.memory_image
                .as_ref()
                .map(|batch| (RoundBatch::Image, batch)),
        )
        .chain([
            (RoundBatch::Value, &self.memory_value),
            (RoundBatch::Bytecode, &self.memory_bytecode),
            (RoundBatch::Reduction, &self.reduce_cycles),
        ])
    }
}

/// Reads the batch schedules from their generated member lists after validating dimensions:
/// `Layout::new` admits `b`, and `geometry_for_layout` admits `t`, `a` and a committed `m`.
/// Geometry construction uses symbolic dimensions and performs no field arithmetic or table construction.
pub fn geometry(
    t: usize,
    b: usize,
    a: usize,
    m: Option<usize>,
) -> Result<Schedule, ProofDecodeError> {
    let layout = Layout::new(b, a, 0).map_err(|_| ProofDecodeError::Dimensions)?;
    geometry_for_layout(t, &layout, m)
}

/// Reads the batch schedules at an explicit committed layout after validating dimensions:
/// `t`, the RAM exponent of `layout` and a committed `m` must be admitted.
pub fn geometry_for_layout(
    t: usize,
    layout: &Layout,
    m: Option<usize>,
) -> Result<Schedule, ProofDecodeError> {
    if !(1..=usize::from(LOG_T_MAX)).contains(&t)
        || !ram_exponent_admitted(layout.log_K_ram())
        || m.is_some_and(|m| StaticGeometry::check_image_words(m).is_err())
    {
        return Err(ProofDecodeError::Dimensions);
    }
    let dimensions = |_| ProofDecodeError::Dimensions;
    Ok(Schedule {
        spartan_outer: SpartanLaneBatchSumchecks::geometry_for(t, layout).map_err(dimensions)?,
        router_slots: RouterSlotsBatchSumchecks::geometry_for(t, layout).map_err(dimensions)?,
        router_cycles: RouterCyclesBatchSumchecks::geometry_for(t, layout).map_err(dimensions)?,
        memory_read: MemoryReadBatchSumchecks::geometry_for(t, layout).map_err(dimensions)?,
        memory_image: m
            .map(MemoryImageBatchSumchecks::<F128>::geometry_for_image)
            .transpose()
            .map_err(dimensions)?,
        memory_value: MemoryValueBatchSumchecks::geometry_for(t, layout).map_err(dimensions)?,
        memory_bytecode: MemoryBytecodeBatchSumchecks::geometry_for(t, layout)
            .map_err(dimensions)?,
        reduce_cycles: ReduceCyclesBatchSumchecks::geometry_for(t, layout).map_err(dimensions)?,
    })
}
pub(crate) fn geometry_for_role(
    t: usize,
    layout: &Layout,
    m: Option<usize>,
    role: Role,
    pair: bool,
) -> Result<Schedule, ProofDecodeError> {
    let mut schedule = geometry_for_layout(t, layout, m)?;
    if role.has_input() {
        schedule.memory_image = None;
    }
    if role.has_output() || pair {
        let mut read = MemoryReadBatchSumchecks::for_geometry(t, layout)
            .map_err(|_| ProofDecodeError::Dimensions)?;
        read.registers_read_checking = read.registers_read_checking.with_pair_reads(pair);
        if role.has_output() {
            read.ram_output_check = None;
        }
        schedule.memory_read = read.geometry().map_err(|_| ProofDecodeError::Dimensions)?;
    }
    Ok(schedule)
}
