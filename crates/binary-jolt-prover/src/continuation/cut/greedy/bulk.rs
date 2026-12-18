//! A successful exit dominates every interior candidate of the segment.
use super::*;

impl<S: BitsCommitmentProver> ChunkCutter<'_, S> {
    pub(in crate::continuation) fn probe_profiled(
        &mut self,
        census: &Census,
        added: &[u64],
    ) -> bool {
        let limit = self.row_limit();
        let fixed = self.fixed_rows().is_some();
        let pin = self.pinned_ram();
        let (Some(g), Some(caps), Some(budget)) = (&mut self.greedy, &self.caps, &self.budget)
        else {
            return false;
        };
        let start = Instant::now();
        let admitted = (|| {
            let rows = g
                .open
                .seen
                .checked_add(usize::try_from(census.rows).ok()?)?;
            let configuration = self.preprocessing.bytecode().configuration();
            if g.open.seen != g.open.prefix_rows + self.rows.len()
                || g.open.next == 0
                || g.open.overflow.is_some()
                || rows > limit
                || (fixed && rows != limit)
                || (rows < self.cycles
                    && self.preprocessing.program().metadata().pad_index.is_none())
            {
                return None;
            }
            let _ = budget.check_added(added, false)?;
            let access = caps.access().max(census.highest_word.checked_add(1)?);
            let floor = caps.minimum(configuration, access).ok()?;
            let mut n = 5;
            for (i, (&old, delta)) in caps.nonzero().iter().zip(census.nonzero_delta).enumerate() {
                let count = old.checked_add(delta)?;
                if count < 0 {
                    return None;
                }
                if count > 0 {
                    n = n.max(i as u8);
                }
            }
            let mask = pin.map_or(u64::MAX, |x| 1_u64.checked_shl(x.into()).unwrap_or(0));
            if g.snapshots & 1_u64.checked_shl(n.into())? == 0
                || g.open.next & mask & (u64::MAX << floor.max(n)) == 0
            {
                return None;
            }
            Some(())
        })()
        .is_some();
        g.stats.planning_ns += start.elapsed().as_nanos() as u64;
        g.stats.bulk_rejected += u64::from(!admitted);
        admitted
    }

    /// The scout has found a successor. Promote the bulk segment without staging facts.
    pub(in crate::continuation) fn promote_profiled(
        &mut self,
        census: &Census,
        added: &[u64],
        exit_pc: u64,
    ) -> Result<(), ChunkingError> {
        let start = Instant::now();
        let pin = self.pinned_ram();
        let g = self.greedy.as_mut().ok_or(ChunkingError::Dimension)?;
        let caps = self.caps.as_mut().ok_or(ChunkingError::Dimension)?;
        let budget = self.budget.as_mut().ok_or(ChunkingError::Dimension)?;
        let total_before = g.open.prefix_rows + self.rows.len();
        if g.open.seen != total_before || !budget.accept_segment(census, added, None) {
            return Err(ChunkingError::Dimension);
        }
        let delta = self
            .rows
            .len()
            .checked_add(census.rows as usize)
            .ok_or(ChunkingError::Dimension)?;
        self.ports.advance_promoted(delta)?;
        self.rows.clear();
        caps.accept_segment(census, added);
        let n = caps.outgoing();
        let floor = caps.minimum(self.preprocessing.bytecode().configuration(), caps.access())?;
        let mask = (u64::MAX << floor)
            & pin.map_or(u64::MAX, |x| 1_u64.checked_shl(x.into()).unwrap_or(0));
        g.open.prefix_rows = g
            .open
            .prefix_rows
            .checked_add(delta)
            .ok_or(ChunkingError::Dimension)?;
        g.open.seen = g.open.prefix_rows;
        g.open.last_pc = exit_pc;
        g.open.promoted = true;
        let _ = g.open.shortest.get_or_insert(Requirements {
            floor: floor.max(n),
            overflow: None,
        });
        g.stats.bulk_accepted += 1;
        g.stats.evaluations += 1;
        g.stats.dropped_terminal += (g.open.terminal & !mask).count_ones() as u64;
        g.open.terminal &= mask;
        let outgoing = mask & (u64::MAX << n);
        g.stats.dropped_nonterminal += (g.open.next & !outgoing).count_ones() as u64;
        g.open.next &= outgoing;
        if g.open.next == 0 {
            return Err(ChunkingError::Dimension);
        }
        g.stats.moves += 1;
        g.open.candidate = Some(Candidate {
            end: g.open.seen,
            x: g.open.next.trailing_zeros() as u8,
            access: caps.access(),
            ports: 0,
            snapshot: Some(n),
            pc_out: exit_pc,
        });
        g.stats.planning_ns += start.elapsed().as_nanos() as u64;
        Ok(())
    }
}
