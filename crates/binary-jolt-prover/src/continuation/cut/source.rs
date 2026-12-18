use super::*;

pub(in crate::continuation) struct CutterBatchSnapshot {
    budget: Option<RecordBudget>,
    joint: Option<JointBudget>,
    caps: Option<Box<Capped>>,
    aligned: Option<AlignedPrefix>,
}

impl<S: BitsCommitmentProver> ChunkCutter<'_, S> {
    pub(in crate::continuation) fn can_defer_joint_checks(&self) -> bool {
        self.scouting
            && !self.failed()
            && !self.has_run_profile()
            && self.fixed_rows().is_none()
            && self.rows.is_empty()
            && self.budget.is_some()
            && self.joint.is_some()
            && self.caps.as_ref().is_none_or(|caps| !caps.binds())
    }

    pub(in crate::continuation) fn save_batch_snapshot(&self) -> CutterBatchSnapshot {
        CutterBatchSnapshot {
            budget: self.budget.clone(),
            joint: self.joint.clone(),
            caps: self.caps.clone(),
            aligned: self.aligned.as_ref().map(|prefix| AlignedPrefix {
                rows: prefix.rows,
                words: prefix.words,
            }),
        }
    }

    pub(in crate::continuation) fn restore_batch_snapshot(&mut self, snap: CutterBatchSnapshot) {
        self.budget = snap.budget;
        self.joint = snap.joint;
        self.caps = snap.caps;
        self.aligned = snap.aligned;
        self.rows.clear();
        self.state = State::Open;
    }

    pub(in crate::continuation) fn current_census(&self) -> Option<Box<ChunkCensus>> {
        self.budget
            .as_ref()
            .and_then(|budget| budget.checked_chunk_counts(&[]).ok())
            .map(Box::new)
    }

    pub(in crate::continuation) fn classify_deferred_segment(
        &mut self,
        census: &Census,
        added: &[u64],
    ) -> DeferredSegment {
        let Ok(rows) = usize::try_from(census.rows) else {
            return DeferredSegment::SyncRequired;
        };
        if self.failed() || rows > self.cycles - self.row_count() {
            return DeferredSegment::SyncRequired;
        }
        let (Some(budget), Some(joint)) = (self.budget.as_mut(), self.joint.as_mut()) else {
            return DeferredSegment::SyncRequired;
        };
        let outcome = budget.classify_deferred_segment(census, added, joint);
        if matches!(outcome, DeferredSegment::FastAccepted) {
            if let Some(caps) = &mut self.caps {
                caps.accept_segment(census, added);
            }
            self.fold_aligned(rows, census.highest_word.saturating_add(1));
        }
        outcome
    }

    pub(in crate::continuation) fn commit_deferred_segment(
        &mut self,
        census: &Census,
        added: &[u64],
        m_added: u64,
    ) -> bool {
        let Ok(rows) = usize::try_from(census.rows) else {
            return false;
        };
        let (Some(budget), Some(joint)) = (self.budget.as_mut(), self.joint.as_mut()) else {
            return false;
        };
        if !budget.commit_deferred_segment(census, added, m_added, joint) {
            return false;
        }
        if let Some(caps) = &mut self.caps {
            caps.accept_segment(census, added);
        }
        self.fold_aligned(rows, census.highest_word.saturating_add(1));
        true
    }
    pub(in crate::continuation) fn record_budget(&self) -> Option<&RecordBudget> {
        self.budget
            .as_ref()
            .or_else(|| self.caps.as_ref()?.tally.as_ref())
    }

    pub(in crate::continuation) fn record_domains(&self) -> Result<RecordDomains, ChunkingError> {
        let budget = self.record_budget().ok_or(ChunkingError::Dimension)?;
        Ok(budget.scout_record_domains(self.preprocessing.bytecode().rows())?)
    }

    pub(in crate::continuation) fn try_segment(&mut self, census: &Census, added: &[u64]) -> bool {
        self.apply_segment(census, added, false)
    }

    pub(in crate::continuation) fn apply_segment(
        &mut self,
        census: &Census,
        added: &[u64],
        probed: bool,
    ) -> bool {
        if self.has_run_profile() {
            return false;
        }
        let Ok(rows) = usize::try_from(census.rows) else {
            return false;
        };
        if self.failed()
            || rows > self.cycles - self.row_count()
            || self
                .fixed_rows()
                .is_some_and(|limit| self.row_count() + rows >= limit)
        {
            return false;
        }
        if self.caps.as_ref().is_some_and(|caps| {
            !caps
                .admits_segment(
                    self.preprocessing.verifier(),
                    self.budget.as_ref(),
                    census,
                    added,
                    self.pinned_ram(),
                )
                .unwrap_or(false)
        }) {
            return false;
        }
        if self.budget.as_mut().is_some_and(|budget| {
            if probed {
                !budget.commit_checked_segment(census, added, self.joint.as_mut())
            } else if self.scouting {
                !budget.accept_segment_checked(
                    census,
                    added,
                    self.joint.as_mut(),
                    self.preprocessing.verifier(),
                )
            } else {
                !budget.accept_segment(census, added, self.joint.as_mut())
            }
        }) {
            return false;
        }
        if let Some(caps) = &mut self.caps {
            caps.accept_segment(census, added);
        }
        self.fold_aligned(rows, census.highest_word.saturating_add(1));
        true
    }

    /// A saved aligned origin has no outstanding facts or queued port events.
    pub(in crate::continuation) fn fork_origin(&self) -> Result<Self, ChunkingError> {
        if !self.scouting || self.failed() || !self.rows.is_empty() {
            return Err(ChunkingError::Dimension);
        }
        let prefix = self.aligned.as_ref().ok_or(ChunkingError::Dimension)?;
        Ok(Self {
            preprocessing: self.preprocessing,
            statement: self.statement,
            ram: self.ram,
            cycles: self.cycles,
            log_T: self.log_T,
            rows: Vec::new(),
            index: self.index,
            state: State::Open,
            greedy: None,
            aligned: Some(AlignedPrefix {
                rows: prefix.rows,
                words: prefix.words,
            }),
            scouting: true,
            ports: PortQueue::default(),
            budget: self.budget.clone(),
            joint: self.joint.clone(),
            horizon: self.horizon,
            memory_limit: self.memory_limit,
            overlapped: false,
            caps: self.caps.clone(),
        })
    }

    /// The caller holds an entire operation until its text successor is known.
    /// A refusal leaves the trigger outside this prefix.
    pub(in crate::continuation) fn append_source(
        &mut self,
        fact: CycleFacts,
        event: Option<&PortEvent>,
    ) -> Result<bool, ChunkingError> {
        if !self.scouting || self.failed() {
            return Err(ChunkingError::Dimension);
        }
        if self.row_count() == self.row_limit() {
            return Ok(false);
        }
        let ports = match event {
            Some(event) => PortRam::source(event, &self.statement.device.memory_layout)?,
            None => PortRam::default(),
        };
        if !self.caps_admit(&fact, ports)?
            || self.budget.as_mut().is_some_and(|budget| {
                !budget.accept_checked(&fact, ports, self.joint.as_mut(), self.preprocessing)
            })
        {
            return Ok(false);
        }
        self.push_fact(fact, ports.bound_extent(), event)?;
        Ok(true)
    }

    pub(in crate::continuation) fn close_prefix(
        &mut self,
        terminal: bool,
    ) -> Result<CutChunk, ChunkingError> {
        if !self.scouting || self.failed() || !self.rows.is_empty() || self.row_count() == 0 {
            return Err(ChunkingError::Dimension);
        }
        let tally = self
            .caps
            .as_ref()
            .and_then(|caps| caps.tally.as_ref())
            .map(|budget| budget.checked_chunk_counts(&[]))
            .transpose()?;
        let mut cut = if terminal {
            self.finish_source()?
        } else {
            let cut = self.cut(ChunkEnd::Cut)?;
            let pinned = self.pinned_ram();
            if let Some(budget) = &mut self.budget {
                budget.restart_empty(self.joint.as_mut(), pinned);
            }
            cut
        };
        if cut.census.is_none() {
            cut.census = tally;
        }
        Ok(cut)
    }

    pub(in crate::continuation) fn start_scouting(self) -> Result<Self, ChunkingError> {
        let mut cutter = self.compact()?;
        cutter.scouting = true;
        Ok(cutter)
    }

    pub(in crate::continuation) fn push_source(
        &mut self,
        fact: CycleFacts,
        event: Option<&PortEvent>,
    ) -> Result<Option<CutChunk>, ChunkingError> {
        self.push_checked(fact, event)
    }

    pub(in crate::continuation) fn finish_source(&mut self) -> Result<CutChunk, ChunkingError> {
        self.finish_at(None)
    }

    pub(in crate::continuation) fn compact(mut self) -> Result<Self, ChunkingError> {
        if !self.is_fresh() {
            return Err(ChunkingError::Dimension);
        }
        if !self.has_run_profile() {
            self.aligned = Some(AlignedPrefix::default());
        }
        Ok(self)
    }
}
