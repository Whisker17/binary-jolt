//! The frontier may run past a chosen cut. Keep bounded source slabs until their
//! last fragment is published, without rewinding the scout or a previous cut.

use std::collections::VecDeque;

use binary_jolt_isa::Stride;
use binary_jolt_tracer::segment::{
    BoundaryVersions, ReplayCursor, Segment, SegmentError, TerminalEffect,
};

use super::{
    info_span, lower, mem, split_last_segment, Arc, BitsCommitmentProver, Bytecode, ChunkEnd,
    ChunkRam, ChunkingError, CutChunk, ExecutionPlan, ExpandTableCache, HaltSuccessor, Image,
    PlannedChunk, PlannedFragment, PortEvent, Scout, ScoutCutter, ScoutedExecution, SegmentData,
};

struct Slab {
    data: Arc<SegmentData>,
    port_origin: u64,
    post_origin: u64,
    exit: ReplayCursor,
    counts: Vec<u64>,
    io: Vec<(u64, usize, bool)>,
    inc_hi: Vec<(u64, u64)>,
}

impl Slab {
    fn new(
        mut data: SegmentData,
        start: &ReplayCursor,
        exit: &ReplayCursor,
        io: Vec<(u64, usize, bool)>,
        inc_hi: Vec<(u64, u64)>,
    ) -> Result<Self, ChunkingError> {
        if data.checkpoints != [start.checkpoint, exit.checkpoint]
            || data.tape_origin != start.checkpoint.tape_cursor
            || start
                .checkpoint
                .tape_cursor
                .checked_add(data.tape.len() as u64)
                != Some(exit.checkpoint.tape_cursor)
            || start.port_cursor.checked_add(data.ports.len() as u64) != Some(exit.port_cursor)
            || start.post_cursor.checked_add(data.post_words.len() as u64) != Some(exit.post_cursor)
        {
            return Err(ChunkingError::Dimension);
        }
        Ok(Self {
            counts: mem::take(&mut data.record_counts),
            data: Arc::new(data),
            port_origin: start.port_cursor,
            post_origin: start.post_cursor,
            exit: *exit,
            io,
            inc_hi,
        })
    }

    fn port(&self, cursor: &ReplayCursor) -> Result<u64, ChunkingError> {
        let local = cursor
            .port_cursor
            .checked_sub(self.port_origin)
            .ok_or(ChunkingError::Dimension)?;
        if local > self.data.ports.len() as u64 {
            return Err(ChunkingError::Dimension);
        }
        let offset = self
            .data
            .ports
            .get(local as usize)
            .map_or(self.data.post_words.len() as u64, |p| p.post_start);
        if self.post_origin.checked_add(offset) != Some(cursor.post_cursor) {
            return Err(ChunkingError::Dimension);
        }
        Ok(local)
    }

    // A drain can discover a second candidate behind the live callback. Recover
    // just the interior checkpoint from that cut's already lowered facts.
    fn interior(
        &self,
        mut cursor: ReplayCursor,
        bytecode: &Bytecode,
        cut: &CutChunk,
        offset: usize,
        image: &Image,
    ) -> Result<ReplayCursor, ChunkingError> {
        let local_offset = offset
            .checked_sub(cut.prefix_rows)
            .ok_or(ChunkingError::Dimension)?;
        let mut events = cut
            .port_events
            .iter()
            .skip_while(|e| e.adapted_cycle() < local_offset)
            .peekable();
        let checkpoint = &mut cursor.checkpoint;
        for (i, fact) in cut.rows.iter().enumerate().skip(local_offset) {
            let row = &bytecode.rows()[fact.bytecode_index as usize];
            if row.rd != 0 {
                checkpoint.registers[usize::from(row.rd - 1)] = fact.rd_post_value;
            }
            if row.pair {
                let index = self
                    .inc_hi
                    .binary_search_by_key(&checkpoint.row, |&(cycle, _)| cycle)
                    .map_err(|_| ChunkingError::Dimension)?;
                checkpoint.registers[usize::from((row.rd ^ 1) - 1)] ^= self.inc_hi[index].1;
            }
            if let Some(event) = events.next_if(|e| e.adapted_cycle() == i) {
                for port in event.words() {
                    checkpoint.tape_cursor += port.pre_words.len() as u64;
                }
            } else if row.variant.and_then(|v| v.access()).is_some() {
                checkpoint.tape_cursor += 1;
            }
            checkpoint.pc = fact.next_pc;
            checkpoint.row += 1;
        }
        checkpoint.word_zero = image.words_from(0).first().copied().unwrap_or(0);
        let local = self
            .data
            .ports
            .partition_point(|p| p.cycle < checkpoint.row);
        cursor.port_cursor = self.port_origin + local as u64;
        cursor.post_cursor = self.post_origin
            + self
                .data
                .ports
                .get(local)
                .map_or(self.data.post_words.len() as u64, |p| p.post_start);
        if let Some(&(_, len, panic)) =
            self.io[..self.io.partition_point(|v| v.0 <= checkpoint.row)].last()
        {
            cursor.output_len = len;
            cursor.panicked = panic;
        }
        if checkpoint.tape_cursor > self.exit.checkpoint.tape_cursor
            || !Stride::FULL.is_text_pc(checkpoint.pc)
        {
            return Err(ChunkingError::Dimension);
        }
        Ok(cursor)
    }
}

struct PendingBulk {
    segment: Segment,
    start: ReplayCursor,
    exit: ReplayCursor,
}

struct Forward {
    plan: ExecutionPlan,
    position: ReplayCursor,
    image: Image,
    image_row: u64,
    pending: VecDeque<Slab>,
}

impl Forward {
    fn execution(&self, row: u64, chunk: usize, source: ChunkingError) -> ChunkingError {
        ChunkingError::Execution {
            row,
            chunk,
            start: self.plan.start.row,
            source: Box::new(source),
        }
    }

    fn detach_bulk_data(&mut self, data: SegmentData) {
        if !self.plan.fragments.iter().any(|f| f.data.is_none()) {
            return;
        }
        let shared = Arc::new(data);
        for fragment in &mut self.plan.fragments {
            if fragment.data.is_none() {
                fragment.data = Some(Arc::clone(&shared));
            }
        }
    }

    fn flush_pending_to(&mut self, target_row: u64) -> Result<(), ChunkingError> {
        while self.position.checkpoint.row < target_row {
            let slab = self.pending.front_mut().ok_or(ChunkingError::Dimension)?;
            if slab.exit.checkpoint.row > target_row
                || slab.exit.checkpoint.row <= self.position.checkpoint.row
                || slab.counts.len() != self.plan.counts.len()
            {
                return Err(ChunkingError::Dimension);
            }
            let offset = (self.position.checkpoint.row - self.plan.start.row) as usize;
            let exit = slab.exit;
            let ports = slab.port(&self.position)?..slab.port(&exit)?;
            self.plan.fragments.push(PlannedFragment {
                data: Some(Arc::clone(&slab.data)),
                entry: 0,
                exit: 1,
                split: (self.position.checkpoint != slab.data.checkpoints[0])
                    .then(|| Box::new([self.position, exit])),
                ports,
                output_offset: offset,
            });
            self.plan
                .fragment_record_offsets
                .extend_from_slice(&self.plan.counts);
            for (total, remaining) in self.plan.counts.iter_mut().zip(&slab.counts) {
                *total = total
                    .checked_add(*remaining)
                    .ok_or(ChunkingError::Dimension)?;
            }
            self.position = exit;
            let _ = self.pending.pop_front();
        }
        Ok(())
    }

    fn close(
        &mut self,
        bytecode: &Bytecode,
        mut cut: CutChunk,
        candidate: Option<&ReplayCursor>,
        terminal: Option<Box<Scout>>,
        bulk_data: SegmentData,
        live: Option<(&mut BoundaryVersions<'_>, u64, &[u64])>,
    ) -> Result<(PlannedChunk, usize), ChunkingError> {
        let rows = cut.admitted_rows();
        if cut.record_counts.len() != self.plan.counts.len() {
            return Err(ChunkingError::Dimension);
        }
        let end = self
            .plan
            .start
            .row
            .checked_add(rows as u64)
            .ok_or(ChunkingError::Dimension)?;
        if end < self.position.checkpoint.row {
            return Err(ChunkingError::Dimension);
        }
        let candidate = candidate.filter(|c| c.checkpoint.row == end);
        let mut live = live;
        let mut published_ram: Option<Image> = None;
        let mut copies = 0;

        // When the cut falls strictly before the live segment, advance `self.image`
        // over only the tiny unpromoted suffix not yet reflected in `self.image`.
        let use_live = terminal.is_none()
            && live
                .as_ref()
                .is_some_and(|(_, live_start, _)| end >= *live_start);
        if terminal.is_none() && !use_live {
            let cut_rows_start = self
                .plan
                .start
                .row
                .checked_add(cut.prefix_rows as u64)
                .ok_or(ChunkingError::Dimension)?;
            if end > self.image_row {
                let skip = usize::try_from(
                    self.image_row
                        .checked_sub(cut_rows_start)
                        .ok_or(ChunkingError::Dimension)?,
                )
                .map_err(|_| ChunkingError::Dimension)?;
                copies = self.image.publish_from(bytecode, &cut, skip)?;
                self.image_row = end;
            }
        }

        while self.position.checkpoint.row < end {
            let slab = self.pending.front_mut().ok_or(ChunkingError::Dimension)?;
            let offset = (self.position.checkpoint.row - self.plan.start.row) as usize;
            let complete = slab.exit.checkpoint.row <= end;
            let mut exit = if complete {
                slab.exit
            } else if let Some(cursor) = candidate {
                *cursor
            } else {
                slab.interior(self.position, bytecode, &cut, offset, &self.image)?
            };
            if !complete && use_live && candidate.is_none() {
                if let Some((versions, _, tape)) = live.as_mut() {
                    let state = versions
                        .publish_cursor(&exit, tape)
                        .map_err(ChunkingError::from)?;
                    exit.checkpoint.word_zero =
                        state.ram.words_from(0).first().copied().unwrap_or(0);
                    let image = Image::new(state.ram)?;
                    self.image = image.clone();
                    self.image_row = end;
                    published_ram = Some(image);
                }
            }
            if exit.checkpoint.row <= self.position.checkpoint.row
                || slab.counts.len() != self.plan.counts.len()
            {
                return Err(ChunkingError::Dimension);
            }
            let ports = slab.port(&self.position)?..slab.port(&exit)?;
            self.plan.fragments.push(PlannedFragment {
                data: Some(Arc::clone(&slab.data)),
                entry: 0,
                exit: 1,
                split: (self.position.checkpoint != slab.data.checkpoints[0] || !complete)
                    .then(|| Box::new([self.position, exit])),
                ports,
                output_offset: offset,
            });
            self.plan
                .fragment_record_offsets
                .extend_from_slice(&self.plan.counts);
            for ((total, remaining), target) in self
                .plan
                .counts
                .iter_mut()
                .zip(&mut slab.counts)
                .zip(&cut.record_counts)
            {
                if complete {
                    *total = total
                        .checked_add(*remaining)
                        .ok_or(ChunkingError::Dimension)?;
                } else {
                    let used = target.checked_sub(*total).ok_or(ChunkingError::Dimension)?;
                    *remaining = remaining
                        .checked_sub(used)
                        .ok_or(ChunkingError::Dimension)?;
                    *total = *target;
                }
            }
            self.position = exit;
            if complete {
                let _ = self.pending.pop_front();
            }
        }
        if self.plan.counts != cut.record_counts
            || candidate.is_some_and(|cursor| cursor != &self.position)
            || terminal
                .as_ref()
                .is_some_and(|scout| !self.pending.is_empty() || self.position != scout.cursor())
        {
            return Err(ChunkingError::Dimension);
        }
        let ram = match terminal {
            Some(scout) => ChunkRam::Terminal(scout),
            None => {
                if let Some(image) = published_ram {
                    ChunkRam::Boundary(image)
                } else if use_live {
                    let (versions, _, tape) = live.ok_or(ChunkingError::Dimension)?;
                    let state = versions
                        .publish_cursor(&self.position, tape)
                        .map_err(ChunkingError::from)?;
                    let image = Image::new(state.ram)?;
                    self.image = image.clone();
                    self.image_row = end;
                    ChunkRam::Boundary(image)
                } else {
                    ChunkRam::Boundary(self.image.clone())
                }
            }
        };
        cut.access_words = Some(cut.accessed_ram_words());
        cut.prefix_rows = rows;
        cut.rows = Vec::new();
        cut.port_events = Vec::new();
        let plan = self
            .plan
            .cut(cut, &self.position.checkpoint, ram, bulk_data)?;
        Ok((plan, copies))
    }
}

impl<S: BitsCommitmentProver> ScoutCutter<'_, S> {
    #[expect(
        clippy::too_many_arguments,
        reason = "shared non-bulk segment replay path for interior and terminal boundary segments"
    )]
    fn replay_non_bulk<E>(
        &mut self,
        scout: &mut Scout,
        forward: &mut Forward,
        segment: &Segment,
        start: &ReplayCursor,
        exit: &ReplayCursor,
        frontier: &mut ReplayCursor,
        candidate: &mut Option<ReplayCursor>,
        cuts: &mut Vec<(CutChunk, Option<ReplayCursor>)>,
        consume: &mut impl FnMut(PlannedChunk) -> Result<bool, E>,
    ) -> Result<bool, E>
    where
        E: From<ChunkingError>,
    {
        let mut io = Vec::new();
        let mut inc_hi = Vec::new();
        let mut row_number = start.checkpoint.row;
        let mut chunk_start = forward.plan.start.row;
        forward.plan.boundary_replays += 1;
        let replayed = scout
            .replay_boundary(segment, |row, replay| {
                let cycle = usize::try_from(row_number).map_err(|_| ChunkingError::Dimension)?;
                let (fact, crossing) = lower(self.bytecode, cycle, &row.row, row.second_word)?;
                if let Some(pair) = row.gf_pair {
                    inc_hi.push((pair.cycle, pair.high_increment()));
                }
                let event = row.port.map(PortEvent::Call).or(crossing);
                let mut closed = self.cutter.push_profiled_owned(fact, event)?;
                while let Some(mut cut) = closed {
                    chunk_start = chunk_start
                        .checked_add(cut.admitted_rows() as u64)
                        .ok_or(ChunkingError::Dimension)?;
                    let cursor = candidate
                        .take()
                        .filter(|c| c.checkpoint.row == chunk_start)
                        .or_else(|| (frontier.checkpoint.row == chunk_start).then_some(*frontier));
                    let successor = mem::replace(&mut cut.successor, Ok(()));
                    cuts.push((cut, cursor));
                    successor?;
                    closed = self.cutter.drain_source()?;
                }
                if self.cutter.candidate_end() == Some(frontier.checkpoint.row) {
                    *candidate = Some(*frontier);
                }
                row_number += 1;
                if Stride::FULL.is_text_pc(fact.next_pc) {
                    let next = replay.cut_at(row_number)?.cursor();
                    if (next.output_len, next.panicked) != (frontier.output_len, frontier.panicked)
                    {
                        io.push((row_number, next.output_len, next.panicked));
                    }
                    *frontier = next;
                }
                Ok::<_, ChunkingError>(())
            })
            .unwrap_or_else(|source| Err(source.into()));

        let (mut data, mut versions) = scout.take_boundary_data();
        let (tail, _) = split_last_segment(&mut data, *segment)?;
        let slab = Slab::new(tail, start, exit, io, inc_hi)?;
        let tail_data = Arc::clone(&slab.data);
        forward.pending.push_back(slab);

        for (cut, cursor) in cuts.drain(..) {
            let bulk_data = mem::take(&mut data);
            let (plan, pages) =
                info_span!("trace.cut.publish", chunk = cut.index).in_scope(|| {
                    forward.close(
                        self.bytecode,
                        cut,
                        cursor.as_ref(),
                        None,
                        bulk_data,
                        Some((&mut versions, start.checkpoint.row, &tail_data.tape)),
                    )
                })?;
            self.cutter.add_publication(plan.admitted_rows(), pages);
            if !consume(plan)? {
                return Ok(false);
            }
        }

        // If no cut took the bulk slab, attach it to the open plan's fragments so the
        // scout can start a fresh slab cleanly while preserving boundary RAM at `candidate`.
        forward.detach_bulk_data(data);
        if let Some(cand) = *candidate {
            if cand.checkpoint.row >= start.checkpoint.row
                && cand.checkpoint.row <= exit.checkpoint.row
                && cand.checkpoint.row > forward.image_row
            {
                let state = versions
                    .publish_cursor(&cand, &tail_data.tape)
                    .map_err(ChunkingError::from)?;
                forward.image = Image::new(state.ram)?;
                forward.image_row = cand.checkpoint.row;
            }
        }

        replayed.map_err(|error| match error {
            ChunkingError::Source(_) => forward.execution(row_number, self.cutter.index, error),
            other => other,
        })?;
        if let Some(error) = scout.pending_refusal() {
            return Err(forward
                .execution(
                    exit.checkpoint.row,
                    self.cutter.index,
                    SegmentError::from(error).into(),
                )
                .into());
        }
        if *frontier != *exit {
            return Err(ChunkingError::Dimension.into());
        }
        Ok(true)
    }

    pub(super) fn forward<E>(
        mut self,
        mut scout: Scout,
        check_halt: impl FnOnce(&Scout) -> Result<(), E>,
        mut consume: impl FnMut(PlannedChunk) -> Result<bool, E>,
        count: usize,
    ) -> Result<Option<ScoutedExecution>, E>
    where
        E: From<ChunkingError>,
    {
        let mut frontier = scout.cursor();
        let initial_row = frontier.checkpoint.row;
        let mut forward = Forward {
            plan: ExecutionPlan {
                expander: scout.expander(),
                expand_cache: Arc::new(ExpandTableCache::default()),
                start: frontier.checkpoint,
                fragments: Vec::new(),
                fragment_record_offsets: Vec::new(),
                boundary_replays: 0,
                counts: vec![0; count],
                classes: self
                    .cutter
                    .record_budget()
                    .ok_or(ChunkingError::Dimension)?
                    .classes(),
                slab_recycle: None,
            },
            position: frontier,
            image: Image::new(scout.cut_state().ram)?,
            image_row: initial_row,
            pending: VecDeque::new(),
        };
        let mut straddles = 0;
        let mut candidate: Option<ReplayCursor> = None;
        let mut cuts = Vec::new();
        let mut pending_bulk: Option<PendingBulk> = None;
        while let Some(segment) = scout.next_segment().map_err(|source| {
            forward.execution(scout.checkpoint().row, self.cutter.index, source.into())
        })? {
            // A segment can end immediately before a halt or a guest fault.
            // Only the next nonempty segment proves that its exit is interior.
            if let Some(prev) = pending_bulk.take() {
                let from = usize::try_from(prev.segment.census.record_start)
                    .map_err(|_| ChunkingError::Dimension)?;
                let to = from.checked_add(count).ok_or(ChunkingError::Dimension)?;
                let added = scout
                    .data()
                    .record_counts
                    .get(from..to)
                    .ok_or(ChunkingError::Dimension)?;
                forward.flush_pending_to(prev.start.checkpoint.row)?;
                self.cutter.promote_profiled(
                    &prev.segment.census,
                    added,
                    prev.exit.checkpoint.pc,
                )?;
                forward
                    .plan
                    .add_fragment(&prev.segment, prev.start.checkpoint.row, None, added)?;
                forward.position = prev.exit;
                candidate = Some(prev.exit);
            }
            straddles += segment.census.straddles;
            let exit = scout.cursor();
            let from = usize::try_from(segment.census.record_start)
                .map_err(|_| ChunkingError::Dimension)?;
            let to = from.checked_add(count).ok_or(ChunkingError::Dimension)?;
            let added = scout
                .data()
                .record_counts
                .get(from..to)
                .ok_or(ChunkingError::Dimension)?;
            let bulk = scout.pending_refusal().is_none()
                && scout.terminal().is_none()
                && Stride::FULL.is_text_pc(exit.checkpoint.pc)
                && self.cutter.probe_profiled(&segment.census, added);
            if bulk {
                pending_bulk = Some(PendingBulk {
                    segment,
                    start: frontier,
                    exit,
                });
                frontier = exit;
                continue;
            }
            let start = frontier;
            if !self.replay_non_bulk(
                &mut scout,
                &mut forward,
                &segment,
                &start,
                &exit,
                &mut frontier,
                &mut candidate,
                &mut cuts,
                &mut consume,
            )? {
                return Ok(None);
            }
        }
        // Any unconfirmed bulk segment right before halt is replayed once here.
        if let Some(last) = pending_bulk.take() {
            frontier = last.start;
            if !self.replay_non_bulk(
                &mut scout,
                &mut forward,
                &last.segment,
                &last.start,
                &last.exit,
                &mut frontier,
                &mut candidate,
                &mut cuts,
                &mut consume,
            )? {
                return Ok(None);
            }
        }
        let halt_error = || {
            forward.execution(
                frontier.checkpoint.row,
                self.cutter.index,
                ChunkingError::Stall,
            )
        };
        let effect = scout.terminal().ok_or_else(halt_error)?;
        let dimensions = scout.dimensions();
        if frontier != scout.cursor()
            || frontier.checkpoint.row != dimensions.trace_length as u64
            || frontier.output_len != scout.device().outputs.len()
            || (frontier.panicked || effect == TerminalEffect::Ebreak) != self.panic
            || scout.panicked() != self.panic
            || !HaltSuccessor::ends_at(self.bytecode, frontier.checkpoint.pc, self.panic)
        {
            return Err(halt_error().into());
        }
        check_halt(&scout)?;
        // Scalar draining tests the terminal role without promoting the halt PC.
        loop {
            let cut = self.cutter.finish_source()?;
            if matches!(cut.ending, ChunkEnd::Terminal(_)) {
                let device = scout.device().clone();
                let data = scout.take_data();
                let (plan, _) = forward.close(
                    self.bytecode,
                    cut,
                    Some(&frontier),
                    Some(Box::new(scout)),
                    data,
                    None,
                )?;
                return Ok(consume(plan)?.then_some(ScoutedExecution {
                    device,
                    dimensions,
                    straddles,
                }));
            }
            let (plan, pages) = forward.close(
                self.bytecode,
                cut,
                candidate.take().as_ref(),
                None,
                SegmentData::default(),
                None,
            )?;
            self.cutter.add_publication(plan.admitted_rows(), pages);
            if !consume(plan)? {
                return Ok(None);
            }
        }
    }
}

#[cfg(test)]
mod tests;
