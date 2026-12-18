use super::*;

/// Device-resident projected cycle weights produced by [`BridgeProjectionLayout::project`].
#[derive(Clone, Debug)]
pub struct ProjectedCycleWeights {
    pub sources: Vec<SourceId>,
    pub unscaled: DeviceTable<F128>,
    pub combined: DeviceTable<F128>,
    pub cycles: usize,
}

impl ProjectedCycleWeights {
    /// Device base address of the combined cycle-weight slice for `source`.
    pub(crate) fn combined_addr(&self, source: SourceId) -> Option<u64> {
        let slot = self.sources.iter().position(|&id| id == source)?;
        let end = slot.checked_add(1)?.checked_mul(self.cycles)?;
        if end > self.combined.len() {
            return None;
        }
        let offset = slot
            .checked_mul(self.cycles)?
            .checked_mul(size_of::<F128>())?;
        (self.combined.device().addr() as u64).checked_add(offset as u64)
    }

    /// Device base address of the unscaled cycle-weight slice for `gather_index`.
    pub(crate) fn unscaled_addr(&self, gather_index: usize) -> Option<u64> {
        let end = gather_index.checked_add(1)?.checked_mul(self.cycles)?;
        if end > self.unscaled.len() {
            return None;
        }
        let offset = gather_index
            .checked_mul(self.cycles)?
            .checked_mul(size_of::<F128>())?;
        (self.unscaled.device().addr() as u64).checked_add(offset as u64)
    }
}

/// Lengths after interning the native M directory, independent of slot-prefix pairs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BridgeProjectionCapacity {
    pub(crate) gathers: usize,
    pub(crate) sources: usize,
    pub(crate) terms: usize,
    pub(crate) tables: usize,
    pub(crate) points: usize,
    pub(crate) live_records: usize,
}

impl BridgeProjectionCapacity {
    pub fn for_gathers(gathers: &[SourceGather], live_records: usize) -> Result<Self, BridgeError> {
        let directory =
            MappedGatherDirectory::compile(gathers, &vec![F128::default(); gathers.len()])?;
        Ok(Self {
            gathers: directory.alphas.len(),
            sources: directory.sources.len(),
            terms: directory.terms.len(),
            tables: directory.tables.len(),
            points: directory.points.len(),
            live_records,
        })
    }
}

/// Planned arena tables for resident [`MappedGatherDirectory::launch_project_device`].
#[derive(Clone, Debug)]
pub struct BridgeProjectionLayout {
    gather_starts: TableId<u64>,
    gather_sources: TableId<u32>,
    terms: TableId<MappedTerm>,
    tables: TableId<F128>,
    points: TableId<F128>,
    alphas: TableId<F128>,
    eq_bit: TableId<F128>,
    record_cycles: TableId<u32>,
    unscaled_out: TableId<F128>,
    combined_out: TableId<F128>,
    max_gathers: usize,
    max_sources: usize,
    max_terms: usize,
    max_tables: usize,
    max_points: usize,
    max_records: usize,
    max_cycles: usize,
}

impl BridgeProjectionLayout {
    #[expect(clippy::too_many_arguments, reason = "explicit arena capacities")]
    pub(crate) fn declare(
        shape: &mut Shape,
        gather_count: usize,
        source_count: usize,
        term_count: usize,
        table_len: usize,
        points_len: usize,
        live_records: usize,
        cycles: usize,
    ) -> Result<Self, ScheduleError> {
        let refuse = || ScheduleError::at(0, Failure::TableShape);
        if gather_count == 0 || source_count == 0 || cycles == 0 {
            return Err(refuse());
        }
        let unscaled_len = gather_count.checked_mul(cycles).ok_or_else(refuse)?;
        let combined_len = source_count.checked_mul(cycles).ok_or_else(refuse)?;
        let live = ROUTER_CYCLES..=ROUTER_CYCLES;
        Ok(Self {
            gather_starts: shape.table::<u64>(gather_count + 1, live.clone())?,
            gather_sources: shape.table::<u32>(gather_count, live.clone())?,
            terms: shape.table::<MappedTerm>(term_count.max(1), live.clone())?,
            tables: shape.table::<F128>(table_len.max(1), live.clone())?,
            points: shape.table::<F128>(points_len.max(1), live.clone())?,
            alphas: shape.table::<F128>(gather_count, live.clone())?,
            eq_bit: shape.table::<F128>(64, live.clone())?,
            record_cycles: shape.table::<u32>(live_records.max(1), live.clone())?,
            unscaled_out: shape.table::<F128>(unscaled_len, live.clone())?,
            combined_out: shape.table::<F128>(combined_len, live)?,
            max_gathers: gather_count,
            max_sources: source_count,
            max_terms: term_count,
            max_tables: table_len,
            max_points: points_len,
            max_records: live_records,
            max_cycles: cycles,
        })
    }

    /// Stages `eq(r_bit, b)` and host `record_cycles` into planned arena tables
    /// and delegates to [`Self::project`].
    pub fn project_from_host(
        &self,
        ctx: &ProofContext,
        directory: &MappedGatherDirectory,
        r_bit: &[F128],
        record_cycles: &[usize],
        cycles: usize,
    ) -> Result<ProjectedCycleWeights, BridgeError> {
        if r_bit.len() != 6 {
            return Err(BridgeError::InvalidBuffer("r_bit must have 6 coordinates"));
        }
        let eq = equality_table(r_bit).map_err(|_| BridgeError::InvalidBuffer("eq(r_bit)"))?;
        let mut cyc = Vec::with_capacity(record_cycles.len().max(1));
        for &c in record_cycles {
            if c >= cycles {
                return Err(BridgeError::InvalidBuffer("record cycle exceeds trace"));
            }
            cyc.push(u32::try_from(c).map_err(|_| BridgeError::Overflow)?);
        }
        if cyc.is_empty() {
            cyc.push(0);
        }
        let dev_err = |error: GpuError| BridgeError::Device(error.to_string());
        let eq_tbl = DeviceTable::from_host(ctx, self.eq_bit, &eq).map_err(dev_err)?;
        let cyc_tbl = DeviceTable::from_host(ctx, self.record_cycles, &cyc).map_err(dev_err)?;
        self.project(
            ctx,
            directory,
            &eq_tbl,
            &cyc_tbl,
            record_cycles.len(),
            cycles,
        )
    }

    pub(super) fn check_directory(
        &self,
        directory: &MappedGatherDirectory,
        live_records: usize,
        cycles: usize,
    ) -> Result<(), BridgeError> {
        directory.validate_buffers()?;
        if directory.alphas.len() > self.max_gathers
            || directory.sources.len() > self.max_sources
            || directory.terms.len() > self.max_terms
            || directory.tables.len() > self.max_tables
            || directory.points.len() > self.max_points
            || live_records > self.max_records
            || cycles == 0
            || cycles > self.max_cycles
        {
            return Err(BridgeError::InvalidBuffer(
                "directory exceeds declared BridgeProjectionLayout capacity",
            ));
        }
        Ok(())
    }

    /// Uploads the validated directory into planned arena regions and launches
    /// `bjg_router_cycles_bridge_project` to produce resident cycle weights.
    pub fn project(
        &self,
        ctx: &ProofContext,
        directory: &MappedGatherDirectory,
        eq_bit: &DeviceTable<F128>,
        record_cycles: &DeviceTable<u32>,
        live_records: usize,
        cycles: usize,
    ) -> Result<ProjectedCycleWeights, BridgeError> {
        self.check_directory(directory, live_records, cycles)?;
        let dev_err = |error: GpuError| BridgeError::Device(error.to_string());
        let gather_starts =
            DeviceTable::from_host(ctx, self.gather_starts, &directory.gather_starts)
                .map_err(dev_err)?;
        let gather_sources =
            DeviceTable::from_host(ctx, self.gather_sources, &directory.gather_sources)
                .map_err(dev_err)?;
        let terms = DeviceTable::from_host(ctx, self.terms, &directory.terms).map_err(dev_err)?;
        let tables =
            DeviceTable::from_host(ctx, self.tables, &directory.tables).map_err(dev_err)?;
        let points =
            DeviceTable::from_host(ctx, self.points, &directory.points).map_err(dev_err)?;
        let alphas =
            DeviceTable::from_host(ctx, self.alphas, &directory.alphas).map_err(dev_err)?;
        let unscaled_len = directory
            .alphas
            .len()
            .checked_mul(cycles)
            .ok_or(BridgeError::Overflow)?;
        let combined_len = directory
            .sources
            .len()
            .checked_mul(cycles)
            .ok_or(BridgeError::Overflow)?;
        let unscaled_out = ctx
            .reserve(self.unscaled_out, unscaled_len)
            .map_err(dev_err)?;
        let combined_out = ctx
            .reserve(self.combined_out, combined_len)
            .map_err(dev_err)?;
        ctx.zero_table(&unscaled_out).map_err(dev_err)?;
        ctx.zero_table(&combined_out).map_err(dev_err)?;
        directory.launch_project_device(
            ctx,
            &BridgeProjectTables {
                gather_starts: &gather_starts,
                gather_sources: &gather_sources,
                terms: &terms,
                tables: &tables,
                points: &points,
                eq_bit,
                alphas: &alphas,
                record_cycles,
                unscaled_out: &unscaled_out,
                combined_out: &combined_out,
            },
            live_records,
            cycles,
        )?;
        Ok(ProjectedCycleWeights {
            sources: directory.sources.clone(),
            unscaled: unscaled_out,
            combined: combined_out,
            cycles,
        })
    }
}

/// Planned arena tables for the L2 52-byte planar compact R0 -> R1 -> R2 bridge.
#[derive(Clone, Debug)]
pub struct CompactBridgeLayout {
    pub r0_tiles: TableId<CompactR0Tile>,
    pub compact_r1: TableId<CompactR1Pair>,
    pub full_r1: TableId<F128>,
    pub full_r2: TableId<F128>,
    pub factor_tables: TableId<F128>,
    pub factor_offsets: TableId<u32>,
    cycles: usize,
    factor_len: usize,
}

/// Device tables backing a resident [`CompactBridgeLayout::launch_r1`] launch.
pub struct CompactR1Tables<'a> {
    pub tiles: &'a DeviceTable<CompactR0Tile>,
    pub rs2: &'a DeviceTable<u64>,
    pub branch: &'a DeviceTable<F128>,
    pub byte_tables: &'a DeviceTable<F128>,
    pub factor_tables: &'a DeviceTable<F128>,
    pub factor_offsets: &'a DeviceTable<u32>,
    pub exit_scale: &'a DeviceTable<F128>,
    pub r0: &'a DeviceTable<F128>,
    pub full_r1_out: Option<&'a DeviceTable<F128>>,
    pub compact_r1_out: &'a DeviceTable<CompactR1Pair>,
}

/// Device tables backing a resident [`CompactBridgeLayout::launch_r2`] launch.
pub struct CompactR2Tables<'a> {
    pub compact_r1: &'a DeviceTable<CompactR1Pair>,
    pub factor_tables: &'a DeviceTable<F128>,
    pub factor_offsets: &'a DeviceTable<u32>,
    pub exit_scale: &'a DeviceTable<F128>,
    pub r0: &'a DeviceTable<F128>,
    pub r1: &'a DeviceTable<F128>,
    pub full_r2_out: &'a DeviceTable<F128>,
}

impl CompactBridgeLayout {
    pub(crate) fn declare(
        shape: &mut Shape,
        cycles: usize,
        factor_len: usize,
    ) -> Result<Self, ScheduleError> {
        let refuse = || ScheduleError::at(0, Failure::TableShape);
        if cycles < 4 || !cycles.is_power_of_two() || factor_len == 0 {
            return Err(refuse());
        }
        let tiles = cycles.div_ceil(256);
        let r1_pairs = cycles / 2;
        let r2_pairs = cycles / 4;
        let full_cols = SHAPES + FACTORS + 1;
        let live = ROUTER_CYCLES..=ROUTER_CYCLES;
        Ok(Self {
            r0_tiles: shape.table::<CompactR0Tile>(tiles, live.clone())?,
            compact_r1: shape.table::<CompactR1Pair>(r1_pairs, live.clone())?,
            full_r1: shape.table::<F128>(
                full_cols.checked_mul(r1_pairs).ok_or_else(refuse)?,
                live.clone(),
            )?,
            full_r2: shape.table::<F128>(
                full_cols.checked_mul(r2_pairs).ok_or_else(refuse)?,
                live.clone(),
            )?,
            factor_tables: shape.table::<F128>(factor_len, live.clone())?,
            factor_offsets: shape.table::<u32>(FACTORS, live)?,
            cycles,
            factor_len,
        })
    }

    pub fn cycles(&self) -> usize {
        self.cycles
    }

    /// Validates all compact R0->R1 device buffers and launches `bjg_router_cycles_bridge_compact_r1`.
    pub fn launch_r1(
        &self,
        ctx: &ProofContext,
        dev: &CompactR1Tables<'_>,
        pairs: usize,
    ) -> Result<(), BridgeError> {
        let cycles = pairs.checked_mul(2).ok_or(BridgeError::Overflow)?;
        let tiles_needed = cycles.div_ceil(256);
        let full_cols = SHAPES + FACTORS + 1;
        let full_r1_len = full_cols.checked_mul(pairs).ok_or(BridgeError::Overflow)?;
        if pairs == 0
            || cycles > self.cycles
            || dev.tiles.len() < tiles_needed
            || dev.rs2.len() < cycles
            || dev.branch.len() < cycles
            || dev.byte_tables.len() < 8 * 256
            || dev.factor_tables.len() < self.factor_len
            || dev.factor_offsets.len() < FACTORS
            || dev.exit_scale.is_empty()
            || dev.r0.is_empty()
            || dev.compact_r1_out.len() < pairs
            || dev.compact_r1_out.is_read_only()
            || dev
                .full_r1_out
                .is_some_and(|t| t.len() < full_r1_len || t.is_read_only())
        {
            return Err(BridgeError::InvalidBuffer(
                "compact R1 device buffer too small or read-only",
            ));
        }
        if !ctx.same_context(&dev.tiles.ctx)
            || !ctx.same_context(&dev.rs2.ctx)
            || !ctx.same_context(&dev.branch.ctx)
            || !ctx.same_context(&dev.byte_tables.ctx)
            || !ctx.same_context(&dev.factor_tables.ctx)
            || !ctx.same_context(&dev.factor_offsets.ctx)
            || !ctx.same_context(&dev.exit_scale.ctx)
            || !ctx.same_context(&dev.r0.ctx)
            || !ctx.same_context(&dev.compact_r1_out.ctx)
            || dev.full_r1_out.is_some_and(|t| !ctx.same_context(&t.ctx))
        {
            return Err(BridgeError::InvalidBuffer(
                "compact R1 table belongs to another ProofContext",
            ));
        }
        if dev
            .full_r1_out
            .is_some_and(|out| out.lease.same_claim(&dev.compact_r1_out.lease))
            || [
                &dev.tiles.lease,
                &dev.rs2.lease,
                &dev.branch.lease,
                &dev.byte_tables.lease,
                &dev.factor_tables.lease,
                &dev.factor_offsets.lease,
                &dev.exit_scale.lease,
                &dev.r0.lease,
            ]
            .into_iter()
            .any(|input| {
                input.same_claim(&dev.compact_r1_out.lease)
                    || dev
                        .full_r1_out
                        .is_some_and(|out| input.same_claim(&out.lease))
            })
        {
            return Err(BridgeError::InvalidBuffer(
                "compact R1 outputs must not alias each other or inputs",
            ));
        }
        #[cfg(feature = "cuda")]
        {
            let ordered = [
                dev.tiles.ordered_fields(),
                dev.rs2.ordered_fields(),
                dev.factor_offsets.ordered_fields(),
                dev.compact_r1_out.ordered_fields(),
            ];
            let tables = ordered
                .iter()
                .chain([
                    dev.branch,
                    dev.byte_tables,
                    dev.factor_tables,
                    dev.exit_scale,
                    dev.r0,
                ])
                .chain(dev.full_r1_out);
            let full_ptr = dev
                .full_r1_out
                .map_or(std::ptr::null_mut(), |t| t.device_mut().cast());
            ctx.launch("bjg_router_cycles_bridge_compact_r1", tables, |stream| {
                // SAFETY: all lengths and context ownership were verified above.
                unsafe {
                    device_ffi::bjg_router_cycles_bridge_compact_r1(
                        dev.tiles.device().cast(),
                        dev.rs2.device().cast(),
                        dev.branch.device().cast(),
                        dev.byte_tables.device().cast(),
                        dev.factor_tables.device().cast(),
                        dev.factor_tables.len() as u64,
                        dev.factor_offsets.device().cast(),
                        dev.exit_scale.device().cast(),
                        dev.r0.device().cast(),
                        pairs as u64,
                        full_ptr,
                        dev.compact_r1_out.device_mut().cast(),
                        stream,
                    )
                }
            })
            .map_err(|error| BridgeError::Device(error.to_string()))?;
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            Err(BridgeError::DeviceUnavailable)
        }
    }

    /// Validates all compact R1->R2 device buffers and launches `bjg_router_cycles_bridge_compact_r2`.
    pub fn launch_r2(
        &self,
        ctx: &ProofContext,
        dev: &CompactR2Tables<'_>,
        r2_pairs: usize,
    ) -> Result<(), BridgeError> {
        let r1_needed = r2_pairs.checked_mul(2).ok_or(BridgeError::Overflow)?;
        let full_cols = SHAPES + FACTORS + 1;
        let full_r2_len = full_cols
            .checked_mul(r2_pairs)
            .ok_or(BridgeError::Overflow)?;
        if r2_pairs == 0
            || r2_pairs.checked_mul(4).is_none_or(|c| c > self.cycles)
            || dev.compact_r1.len() < r1_needed
            || dev.factor_tables.len() < self.factor_len
            || dev.factor_offsets.len() < FACTORS
            || dev.exit_scale.is_empty()
            || dev.r0.is_empty()
            || dev.r1.is_empty()
            || dev.full_r2_out.len() < full_r2_len
            || dev.full_r2_out.is_read_only()
        {
            return Err(BridgeError::InvalidBuffer(
                "compact R2 device buffer too small or read-only",
            ));
        }
        if !ctx.same_context(&dev.compact_r1.ctx)
            || !ctx.same_context(&dev.factor_tables.ctx)
            || !ctx.same_context(&dev.factor_offsets.ctx)
            || !ctx.same_context(&dev.exit_scale.ctx)
            || !ctx.same_context(&dev.r0.ctx)
            || !ctx.same_context(&dev.r1.ctx)
            || !ctx.same_context(&dev.full_r2_out.ctx)
        {
            return Err(BridgeError::InvalidBuffer(
                "compact R2 table belongs to another ProofContext",
            ));
        }
        if [
            &dev.compact_r1.lease,
            &dev.factor_tables.lease,
            &dev.factor_offsets.lease,
            &dev.exit_scale.lease,
            &dev.r0.lease,
            &dev.r1.lease,
        ]
        .into_iter()
        .any(|input| input.same_claim(&dev.full_r2_out.lease))
        {
            return Err(BridgeError::InvalidBuffer(
                "compact R2 output must not alias inputs",
            ));
        }
        #[cfg(feature = "cuda")]
        {
            let ordered = [
                dev.compact_r1.ordered_fields(),
                dev.factor_offsets.ordered_fields(),
            ];
            let tables = ordered.iter().chain([
                dev.factor_tables,
                dev.exit_scale,
                dev.r0,
                dev.r1,
                dev.full_r2_out,
            ]);
            ctx.launch("bjg_router_cycles_bridge_compact_r2", tables, |stream| {
                // SAFETY: all lengths and context ownership were verified above.
                unsafe {
                    device_ffi::bjg_router_cycles_bridge_compact_r2(
                        dev.compact_r1.device().cast(),
                        dev.factor_tables.device().cast(),
                        dev.factor_tables.len() as u64,
                        dev.factor_offsets.device().cast(),
                        dev.exit_scale.device().cast(),
                        dev.r0.device().cast(),
                        dev.r1.device().cast(),
                        r2_pairs as u64,
                        dev.full_r2_out.device_mut().cast(),
                        stream,
                    )
                }
            })
            .map_err(|error| BridgeError::Device(error.to_string()))?;
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            Err(BridgeError::DeviceUnavailable)
        }
    }
}
