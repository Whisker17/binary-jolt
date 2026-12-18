use binary_jolt_pcs::backend::TerminalFold;

use super::super::launch::ScalarPass;
use super::super::WhirReadbackOracle;
use super::{
    backend, blocks_for, bridge, bytes, element, fields, geometry, limbs, read_folds, refuse, run,
    ArenaLaunch, Failure, FoldPlace, FoldedWhirError, LevelZeroFold, LevelZeroFolds, WhirArena,
    WhirStream, F128,
};

/// Scalar folds of a bridge, an induced level or the terminal proof values.
pub(in crate::device::whir) struct ScalarFold {
    place: FoldPlace,
    len: u64,
    rounds: usize,
    completed: usize,
}

impl ScalarFold {
    pub(in crate::device::whir) fn begin(
        stream: &dyn WhirStream,
        arena: &WhirArena,
        request: &LevelZeroFold,
    ) -> Result<(Self, Option<[F128; 2]>), Failure> {
        let (fold, setup) = Self::prepare_zero(stream, arena, request)?;
        fold.begin_prepared(stream, arena, &setup)
    }

    pub(in crate::device::whir) fn prepare_zero(
        stream: &dyn WhirStream,
        arena: &WhirArena,
        request: &LevelZeroFold,
    ) -> Result<(Self, Vec<ArenaLaunch>), Failure> {
        let (place, launch) = bridge(stream, arena, request)?;
        Ok((
            Self::new(place, request.message_len() as u64, request.rounds())?,
            vec![launch],
        ))
    }

    pub(in crate::device::whir) fn new(
        place: FoldPlace,
        len: u64,
        rounds: usize,
    ) -> Result<Self, Failure> {
        if !len.is_power_of_two() || rounds >= len.ilog2() as usize {
            return refuse(FoldedWhirError::Geometry);
        }
        Ok(Self {
            place,
            len,
            rounds,
            completed: 0,
        })
    }

    pub(in crate::device::whir) fn begin_prepared(
        self,
        stream: &dyn WhirStream,
        arena: &WhirArena,
        setup: &[ArenaLaunch],
    ) -> Result<(Self, Option<[F128; 2]>), Failure> {
        run(stream, setup)?;
        let record = if self.rounds == 0 {
            None
        } else {
            self.step(stream, arena, None)?
        };
        Ok((self, record))
    }

    pub(in crate::device::whir) fn rounds(&self) -> usize {
        self.rounds
    }

    pub(in crate::device::whir) fn closing_window(&self) -> bool {
        self.rounds == self.len.ilog2() as usize
    }

    fn input(&self) -> (u64, u64) {
        self.completed
            .checked_sub(1)
            .map_or(self.place.first, |at| self.place.targets[at % 2])
    }

    pub(in crate::device::whir) fn bind(
        &mut self,
        stream: &dyn WhirStream,
        arena: &WhirArena,
        challenge: F128,
    ) -> Result<Option<[F128; 2]>, Failure> {
        if self.completed >= self.rounds {
            return refuse(FoldedWhirError::Geometry);
        }
        if self.closing_window() && self.completed + 1 == self.rounds {
            self.completed += 1;
            return Ok(None);
        }
        let record = self.step(stream, arena, Some(challenge))?;
        self.completed += 1;
        Ok(record)
    }

    fn step(
        &self,
        stream: &dyn WhirStream,
        arena: &WhirArena,
        challenge: Option<F128>,
    ) -> Result<Option<[F128; 2]>, Failure> {
        if !self.submit(stream, arena, challenge)? {
            return Ok(None);
        }
        let mut words = [0; 4];
        stream
            .download(arena.banks.record, &mut words)
            .map_err(backend)?;
        Ok(Some(coefficients(words)))
    }

    pub(in crate::device::whir) fn passes(
        &self,
        arena: &WhirArena,
        bind: bool,
    ) -> Result<Vec<ArenaLaunch>, Failure> {
        let banks = &arena.banks;
        let len = self.len >> self.completed;
        let fused = bind && self.completed + 1 < self.rounds;
        let blocks = blocks_for(if fused { len / 4 } else { len / 2 }).map_err(geometry)?;
        let partials = if blocks == 1 {
            banks.record
        } else {
            banks.partials
        };
        let pass = if bind {
            ScalarPass::Fold {
                output: self.place.targets[self.completed % 2],
                challenge: banks.params,
                partials: fused.then_some(partials),
            }
        } else {
            ScalarPass::Coefficients { partials }
        };
        let (message, weight) = self.input();
        let launch = ArenaLaunch::Scalar {
            message,
            from_rows: self.completed == 0 && self.place.from_rows,
            weight,
            pass,
            len,
            blocks,
        };
        let reduce = ArenaLaunch::ScalarReduce {
            partials,
            record: banks.record,
            blocks,
        };
        let records = pass.partials().is_some();
        let launches = [launch, reduce];
        let launches = &launches[..=usize::from(records && blocks > 1)];
        arena.admit(launches).map_err(backend)?;
        Ok(launches.to_vec())
    }

    pub(in crate::device::whir) fn next(
        &mut self,
        arena: &WhirArena,
    ) -> Result<Vec<ArenaLaunch>, Failure> {
        if self.completed >= self.rounds
            || (self.closing_window() && self.completed + 1 == self.rounds)
        {
            return refuse(FoldedWhirError::Geometry);
        }
        let launches = self.passes(arena, true)?;
        self.completed += 1;
        Ok(launches)
    }

    fn submit(
        &self,
        stream: &dyn WhirStream,
        arena: &WhirArena,
        challenge: Option<F128>,
    ) -> Result<bool, Failure> {
        let launches = self.passes(arena, challenge.is_some())?;
        let launch = launches[0];
        let records = matches!(launch, ArenaLaunch::Scalar {pass, ..} if pass.partials().is_some());
        if let Some(challenge) = challenge {
            stream
                .upload(arena.banks.params, &limbs(challenge))
                .map_err(backend)?;
            if self.place.from_rows && arena.readback_oracle == Some(WhirReadbackOracle::Static) {
                let _span = tracing::info_span!("cuda.whir.static_bind").entered();
                stream.launch(&launch).map_err(backend)?;
            } else if self.rounds == self.len.ilog2() as usize {
                stream.launch(&launch).map_err(backend)?;
            } else {
                self.place.submit_challenge(stream, &launch)?;
            }
            run(stream, &launches[1..])?;
        } else {
            run(stream, &launches)?;
        }
        Ok(records)
    }

    pub(in crate::device::whir) fn finish_kept(
        &self,
        arena: &WhirArena,
    ) -> Result<((u64, u64), usize), Failure> {
        if self.completed != self.rounds {
            return refuse(FoldedWhirError::Geometry);
        }
        let pair = self.input();
        let banks = &arena.banks;
        let len = usize::try_from(self.len >> self.completed).map_err(geometry)?;
        let byte_len = bytes(len, 16).map_err(backend)?;
        let source = if self.completed == 0 && self.place.from_rows {
            arena.rows
        } else {
            banks.fold
        };
        if !source.holds(pair.0, byte_len) || !banks.fold.holds(pair.1, byte_len) {
            return refuse(FoldedWhirError::Geometry);
        }
        Ok((pair, len))
    }

    pub(in crate::device::whir) fn finish(
        self,
        stream: &dyn WhirStream,
        arena: &WhirArena,
    ) -> Result<LevelZeroFolds, Failure> {
        let (pair, len) = self.finish_kept(arena)?;
        read_folds(stream, pair, len, None)
    }

    pub(in crate::device::whir) fn finish_terminal(
        self,
        stream: &dyn WhirStream,
        arena: &WhirArena,
        rounds: usize,
        scheduled: bool,
    ) -> Result<(Self, TerminalFold), Failure> {
        let (_, len) = self.finish_kept(arena)?;
        if len.ilog2() as usize != rounds {
            return refuse(FoldedWhirError::Geometry);
        }
        Self::closing(
            stream,
            arena,
            self.place,
            self.completed,
            rounds,
            None,
            scheduled,
        )
    }

    pub(super) fn closing(
        stream: &dyn WhirStream,
        arena: &WhirArena,
        place: FoldPlace,
        completed: usize,
        rounds: usize,
        overflow: Option<(u64, usize)>,
        scheduled: bool,
    ) -> Result<(Self, TerminalFold), Failure> {
        if rounds == 0 || rounds >= 32 {
            return refuse(FoldedWhirError::Geometry);
        }
        // A one-round later level reserves just one output bank. Reuse its
        // dead inputs for the first closing bind. Level-zero rows stay immutable.
        let place = if completed == 0 {
            place
        } else {
            let held = place.targets[(completed - 1) % 2];
            let next = if place.from_rows {
                place.targets[completed % 2]
            } else {
                place.first
            };
            FoldPlace {
                first: held,
                from_rows: false,
                targets: [next, held],
            }
        };
        let len = 1_usize << rounds;
        let fold = Self {
            place,
            len: len as u64,
            rounds,
            completed: 0,
        };
        if !scheduled {
            let _ = fold.submit(stream, arena, None)?;
        }
        let (at, count) = overflow.unwrap_or_default();
        let mut message = vec![0; 2 * len];
        let mut overflow = vec![0; 2 * count];
        let mut record = [0; 4];
        let mut reads = [
            (place.first.0, message.as_mut_slice()),
            (at, overflow.as_mut_slice()),
            (arena.banks.record, record.as_mut_slice()),
        ];
        stream
            .download_many(&mut reads[..if scheduled { 2 } else { 3 }])
            .map_err(backend)?;
        Ok((
            fold,
            TerminalFold {
                message: fields(message),
                overflow: fields(overflow),
                record: (!scheduled).then(|| coefficients(record)),
            },
        ))
    }
}

fn coefficients([a, b, c, d]: [u64; 4]) -> [F128; 2] {
    [element([a, b]), element([c, d])]
}
