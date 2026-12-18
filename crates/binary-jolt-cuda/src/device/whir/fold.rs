//! The "WHIR open" region's layout and level 0's folds over the
//! resident rows in its fold parts (`docs/book/src/02-commitment.md`).
//!
//! The bridge kernel writes the level's weight into bank A. The first round
//! reads the committed rows as its message and bank A as its weight, and folds
//! into bank B; later rounds alternate between the banks, so the rows stay
//! read-only. Each bank holds `2 * rows` elements: a fold's message in its
//! first half and its weight in its second. The affine part holds the two
//! overflow banks, the params, the record and the per-block partials.

use binary_jolt_pcs::backend::{CheckedCommitShape, LevelZeroFold, LevelZeroFolds, TerminalFold};
use binary_jolt_verifier::whir::projection::Projection;
use jolt_field::F128;

use super::grind::{GRIND_CONTROL_WORDS, GRIND_INPUT_WORDS};
use super::launch::{
    AffineOutput, AffineRecord, AffineRecordTarget, AFFINE_PARAMS, PHI_ELEMENTS, RECORD_BYTES,
    SCALAR_RECORD_BYTES,
};
use super::levels::OpeningPlan;
use super::{
    backend, bytes, element, geometry, refuse, run, ArenaLaunch, Failure, FoldedWhirError, Span,
    WhirArena, WhirStream, LEVEL_ZERO_CHALLENGE_FOLD, MAX_POSITION_BITS, OOD_SAMPLES,
};
use crate::device::encoding::limbs;
use crate::device::launch::blocks_for;
use crate::device::plan::align_up;
use crate::device::whir::layout::AffineTiling;

mod scalar;
pub(super) use scalar::ScalarFold;

/// The most `κ̄` scales a params bank holds: one per row variable.
const MAX_ROW_LOG: u64 = 32;

/// Placement inside the "WHIR open" region: index words, then the coordinate
/// steps, then the sibling digests, then the grind predicate and control words,
/// then level 0's fold parts.
pub(super) struct OpenLayout {
    pub(super) steps: u64,
    pub(super) digests: u64,
    pub(super) grind: u64,
    pub(super) fold_start: u64,
    pub(super) bytes: u64,
    pub(super) banks: FoldBanks,
}

impl OpenLayout {
    pub(super) fn new(
        shape: &CheckedCommitShape,
        base: u64,
        opening: &OpeningPlan,
    ) -> Result<Self, FoldedWhirError> {
        let steps = align_up(opening.needs.indices).ok_or(FoldedWhirError::Geometry)?;
        let digests =
            align_up(steps + u64::from(MAX_POSITION_BITS) * 16).ok_or(FoldedWhirError::Geometry)?;
        let grind = digests
            .checked_add(opening.needs.digests)
            .and_then(align_up)
            .ok_or(FoldedWhirError::Geometry)?;
        let fold_start = grind + ((GRIND_INPUT_WORDS + GRIND_CONTROL_WORDS) * 8) as u64;
        let commit = shape.plan();
        let start = base
            .checked_add(fold_start)
            .ok_or(FoldedWhirError::Geometry)?;
        let banks = FoldBanks::new(start, WhirArena::row_count(shape)?, commit.lanes(), opening)?;
        let bytes = banks.affine.end() - base;
        Ok(Self {
            steps,
            digests,
            grind,
            fold_start,
            bytes,
            banks,
        })
    }
}

/// The fold parts of the "WHIR open" region for a level-0 message of
/// `2 * rows` elements in rows of `lanes` lanes.
#[derive(Clone, Copy, Debug)]
pub(super) struct FoldBanks {
    pub(super) tables: Span,
    pub(super) fold: Span,
    pub(super) affine: Span,
    targets: [(u64, u64); 2],
    overflow: [u64; 2],
    pub(super) params: u64,
    pub(super) record: u64,
    partials: u64,
    lanes: u64,
    max_lanes: u64,
}

impl FoldBanks {
    /// The parts from `start`. The tables part bounds the split equality
    /// tables, `2^⌊L/2⌋ + 2^⌈L/2⌉` entries for `2^L` rows, and the commit
    /// samples' split tables, at most 256 low and `max(1, 2·rows / 256)` high
    /// entries each.
    fn new(
        start: u64,
        rows: usize,
        lanes: usize,
        opening: &OpeningPlan,
    ) -> Result<Self, FoldedWhirError> {
        let geometry = FoldedWhirError::Geometry;
        let rows = u64::try_from(rows).map_err(|_| geometry.clone())?;
        let lanes = u64::try_from(lanes).map_err(|_| geometry.clone())?;
        let len = rows.checked_mul(2).ok_or(geometry.clone())?;
        if !rows.is_power_of_two() || !lanes.is_power_of_two() || len < lanes {
            return Err(geometry);
        }
        let log_rows = rows.ilog2();
        let equality = (1 << (log_rows / 2)) + (1 << log_rows.div_ceil(2));
        let sampled = OOD_SAMPLES as u64 * (256 + (len / 256).max(1));
        let tables_bytes = (2 * (PHI_ELEMENTS + equality) + sampled) * 16;
        let half = rows.checked_mul(16).ok_or(geometry.clone())?;
        let fold_bytes = half.checked_mul(4).ok_or(geometry.clone())?;
        let affine_partials = if lanes > 1 {
            AffineTiling::new(lanes, (len / lanes).ilog2(), 2).blocks() * RECORD_BYTES
        } else {
            0
        };
        let scalar_partials =
            u64::from(blocks_for(rows).map_err(|_| geometry.clone())?) * SCALAR_RECORD_BYTES;
        let tables = Span {
            offset: align_up(start).ok_or(geometry.clone())?,
            bytes: tables_bytes.max(opening.needs.tables),
        };
        let offset = align_up(tables.end()).ok_or(geometry.clone())?;
        let _ = offset.checked_add(fold_bytes).ok_or(geometry.clone())?;
        let targets = opening
            .targets
            .map(|(message, weight)| (offset + message, offset + weight));
        let fold = Span {
            offset,
            bytes: opening.needs.fold.max(fold_bytes),
        };
        let affine_at = align_up(fold.end()).ok_or(geometry)?;
        let max_lanes = lanes.max(opening.needs.lanes);
        let half = max_lanes / 2 * 16;
        let params = affine_at + 2 * half;
        let record = params + (AFFINE_PARAMS + MAX_ROW_LOG) * 16;
        let partials = record + RECORD_BYTES;
        Ok(Self {
            tables,
            fold,
            targets,
            affine: Span {
                offset: affine_at,
                bytes: partials
                    + affine_partials
                        .max(scalar_partials)
                        .max(opening.needs.partials)
                    - affine_at,
            },
            overflow: [affine_at, affine_at + half],
            params,
            record,
            partials,
            lanes,
            max_lanes,
        })
    }

    fn initial_weight(&self) -> u64 {
        self.targets[1].0
    }

    /// Level 0's places: the rows and bank A's weight, then banks B and A.
    pub(super) fn level_zero(&self, rows: u64) -> FoldPlace {
        FoldPlace {
            first: (rows, self.initial_weight()),
            from_rows: true,
            targets: self.targets,
        }
    }
}

/// Where a level's fold reads its first round and writes each fold: fold `h`
/// writes `targets[h mod 2]`, and every later fold reads the previous target.
#[derive(Clone, Copy, Debug)]
pub(super) struct FoldPlace {
    /// The first round's message and weight offsets.
    pub(super) first: (u64, u64),
    /// Whether the first message is the committed rows.
    pub(super) from_rows: bool,
    pub(super) targets: [(u64, u64); 2],
}

impl FoldPlace {
    fn submit_challenge(
        &self,
        stream: &dyn WhirStream,
        launch: &ArenaLaunch,
    ) -> Result<(), Failure> {
        let _span = self
            .from_rows
            .then(|| tracing::info_span!(LEVEL_ZERO_CHALLENGE_FOLD).entered());
        stream.launch(launch).map_err(backend)
    }
}

/// The bytes of `log_rows` affine params: `a`, `b`, the counter, then each
/// `κ̄_z` gather scale.
fn params(log_rows: u32) -> Result<Vec<u64>, Failure> {
    let mut params = vec![0; 2 * AFFINE_PARAMS as usize];
    let projection = Projection::<F128>::new(log_rows as usize).map_err(geometry)?;
    for z in 1..=log_rows {
        let gather = projection.gather(1 << z).ok_or_else(|| geometry(()))?;
        params.extend(limbs(gather.scale));
    }
    Ok(params)
}

/// A level's fold state between rounds: `lanes` lanes of `2^log_rows` rows
/// after `held` folds, and which overflow bank holds the overflow.
pub(super) struct DeviceFold {
    lanes: u64,
    held: u64,
    log_rows: u32,
    rounds: usize,
    overflow: usize,
    overflow_len: u64,
    place: FoldPlace,
}

impl DeviceFold {
    /// Initializes the parameter table and plans the first round.
    pub(super) fn prepare(
        stream: &dyn WhirStream,
        arena: &WhirArena,
        place: FoldPlace,
        (rounds, log_rows): (usize, u32),
        before: &[ArenaLaunch],
    ) -> Result<(Self, Vec<ArenaLaunch>), Failure> {
        let banks = &arena.banks;
        if rounds == 0 || rounds >= 32 || 1 << rounds > banks.max_lanes || log_rows >= 32 {
            return refuse(FoldedWhirError::Geometry);
        }
        let fold = Self {
            lanes: 1 << rounds,
            held: 0,
            log_rows,
            rounds,
            overflow: 0,
            overflow_len: 1 << (rounds - 1),
            place,
        };
        let mut launches = before.to_vec();
        launches.push(fold.pass(arena, false, true)?);
        arena.admit(&launches).map_err(backend)?;
        stream
            .upload(banks.params, &params(log_rows)?)
            .map_err(backend)?;
        Ok((fold, launches))
    }

    /// Writes the bridge weight and returns the first round's record.
    pub(super) fn begin(
        stream: &dyn WhirStream,
        arena: &WhirArena,
        request: &LevelZeroFold,
    ) -> Result<(Self, [F128; 4]), Failure> {
        let (fold, launches) = Self::prepare_zero(stream, arena, request)?;
        run(stream, &launches)?;
        Ok((fold, record(stream, &arena.banks)?))
    }

    pub(super) fn prepare_zero(
        stream: &dyn WhirStream,
        arena: &WhirArena,
        request: &LevelZeroFold,
    ) -> Result<(Self, Vec<ArenaLaunch>), Failure> {
        let rounds = request.rounds();
        let log_rows = u32::try_from(request.message_log()).map_err(geometry)?;
        if rounds == 0 {
            return refuse(FoldedWhirError::Geometry);
        }
        let (place, launch) = bridge(stream, arena, request)?;
        Self::prepare(stream, arena, place, (rounds, log_rows), &[launch])
    }

    /// The pass of the next round: its record only, before the first fold,
    /// or its fold, which reduces the following round's record unless it is
    /// the last.
    fn pass(&self, arena: &WhirArena, folds: bool, records: bool) -> Result<ArenaLaunch, Failure> {
        let banks = &arena.banks;
        let first = self.held == 0;
        let (message, weight) = if first {
            self.place.first
        } else {
            self.output()
        };
        let folded = folds.then(|| {
            let (message, weight) = self.place.targets[(self.held % 2) as usize];
            AffineOutput {
                overflow: banks.overflow[self.overflow],
                message,
                weight,
                folded_overflow: banks.overflow[1 - self.overflow],
            }
        });
        let width = if folds && records { 4 } else { 2 };
        let blocks = AffineTiling::new(self.lanes, self.log_rows, width).blocks();
        let record = records.then_some(AffineRecord {
            target: AffineRecordTarget::Workspace(banks.record),
            partials: (blocks > 1).then_some(banks.partials),
        });
        Ok(ArenaLaunch::Affine {
            message,
            from_rows: first && self.place.from_rows,
            weight,
            folded,
            record,
            params: banks.params,
            lanes: self.lanes,
            held: self.held,
            overflow_len: self.overflow_len,
            log_rows: self.log_rows,
            blocks: u32::try_from(blocks).map_err(geometry)?,
        })
    }

    /// Folds the round at `challenges` and returns the next round's record,
    /// or `None` after the last round.
    pub(super) fn bind(
        &mut self,
        stream: &dyn WhirStream,
        arena: &WhirArena,
        [a, b]: [F128; 2],
    ) -> Result<Option<[F128; 4]>, Failure> {
        let launch = self.next(arena)?;
        let mut words = [0; 4];
        words[..2].copy_from_slice(&limbs(a));
        words[2..].copy_from_slice(&limbs(b));
        let banks = &arena.banks;
        stream.upload(banks.params, &words).map_err(backend)?;
        self.place.submit_challenge(stream, &launch)?;
        (self.rounds > 0).then(|| record(stream, banks)).transpose()
    }

    pub(super) fn rounds(&self) -> usize {
        self.rounds
    }

    pub(super) fn next(&mut self, arena: &WhirArena) -> Result<ArenaLaunch, Failure> {
        if self.rounds == 0 || self.lanes < 2 {
            return refuse(FoldedWhirError::Geometry);
        }
        let launch = self.pass(arena, true, self.rounds > 1)?;
        arena.admit(&[launch]).map_err(backend)?;
        self.rounds -= 1;
        self.lanes /= 2;
        self.held += 1;
        self.overflow = 1 - self.overflow;
        Ok(launch)
    }

    /// The last fold's message and weight offsets.
    pub(super) fn output(&self) -> (u64, u64) {
        self.place.targets[((self.held + 1) % 2) as usize]
    }

    /// The overflow after the last round, leaving the folded message and
    /// weight at [`Self::output`].
    pub(super) fn kept_overflow(&self, arena: &WhirArena) -> Result<(u64, usize), Failure> {
        if self.rounds != 0 || self.lanes != 1 {
            return refuse(FoldedWhirError::Geometry);
        }
        Ok((
            arena.banks.overflow[self.overflow],
            usize::try_from(self.held).map_err(geometry)?,
        ))
    }

    pub(super) fn finish_kept(
        &self,
        stream: &dyn WhirStream,
        arena: &WhirArena,
    ) -> Result<Vec<F128>, Failure> {
        let (at, held) = self.kept_overflow(arena)?;
        read(stream, at, held)
    }

    pub(super) fn finish_terminal(
        self,
        stream: &dyn WhirStream,
        arena: &WhirArena,
        rounds: usize,
        scheduled: bool,
    ) -> Result<(ScalarFold, TerminalFold), Failure> {
        if self.rounds != 0 || self.lanes != 1 || rounds != self.log_rows as usize {
            return refuse(FoldedWhirError::Geometry);
        }
        let held = usize::try_from(self.held).map_err(geometry)?;
        ScalarFold::closing(
            stream,
            arena,
            self.place,
            held,
            rounds,
            Some((arena.banks.overflow[self.overflow], held)),
            scheduled,
        )
    }

    /// The folded message, weight and overflow after the last round.
    pub(super) fn finish(
        &self,
        stream: &dyn WhirStream,
        arena: &WhirArena,
    ) -> Result<LevelZeroFolds, Failure> {
        if self.rounds != 0 || self.lanes != 1 {
            return refuse(FoldedWhirError::Geometry);
        }
        let banks = &arena.banks;
        let len = 1_usize << self.log_rows;
        let (message, weight) = self.output();
        let held = usize::try_from(self.held).map_err(geometry)?;
        let len_bytes = bytes(len, 16).map_err(backend)?;
        if !banks.fold.holds(message, len_bytes) || !banks.fold.holds(weight, len_bytes) {
            return refuse(FoldedWhirError::Geometry);
        }
        read_folds(
            stream,
            (message, weight),
            len,
            Some((banks.overflow[self.overflow], held)),
        )
    }
}

/// Prepares the bridge weight shared by both fold forms.
fn bridge(
    stream: &dyn WhirStream,
    arena: &WhirArena,
    request: &LevelZeroFold,
) -> Result<(FoldPlace, ArenaLaunch), Failure> {
    let banks = &arena.banks;
    let rounds = request.rounds();
    let pairs = arena.row_count as u64;
    let log_rows = u32::try_from(request.message_log()).map_err(geometry)?;
    if rounds != banks.lanes.ilog2() as usize
        || log_rows >= 32
        || request.message_len() as u64 != 2 * pairs
        || banks.lanes << log_rows != 2 * pairs
    {
        return refuse(FoldedWhirError::Geometry);
    }
    let samples = request.samples();
    let sample_low = samples.low_len() as u64;
    let sample_high = samples.high_len() as u64;
    let sample_count = u32::try_from(samples.count()).map_err(geometry)?;
    let second = request.second_bridge();
    let low_len = 1_u64 << (pairs.ilog2() / 2);
    let place = banks.level_zero(arena.rows.offset);
    let launch = ArenaLaunch::BridgeWeight {
        tables: banks.tables.offset,
        weight: place.first.1,
        pairs,
        low_len,
        two_points: second.is_some(),
        sample_low,
        sample_high,
        samples: sample_count,
        blocks: blocks_for(pairs).map_err(geometry)?,
    };
    arena.admit(&[launch]).map_err(backend)?;
    let mut tables = Vec::new();
    let upload_at = if let Some(left) = request.inputs() {
        let log_rows = pairs.ilog2();
        let points = 1 + u32::from(second.is_some());
        let mut inputs = Vec::new();
        for point in std::iter::once(left).chain(second.as_ref().and_then(|p| p.inputs())) {
            inputs.extend(point.iter().flat_map(|&value| limbs(value)));
        }
        if inputs.len() != (2 * points * (log_rows + 3)) as usize {
            return refuse(FoldedWhirError::Geometry);
        }
        // The first coefficient pass initializes params and partials only
        // after the table kernel has consumed the point coordinates.
        let prepare = ArenaLaunch::BridgeTables {
            inputs: banks.params,
            tables: banks.tables.offset,
            log_rows,
            points,
        };
        arena.admit(&[prepare]).map_err(backend)?;
        stream.upload(banks.params, &inputs).map_err(backend)?;
        run(stream, &[prepare])?;
        banks.tables.offset + u64::from(points) * (PHI_ELEMENTS + low_len + pairs / low_len) * 16
    } else {
        for values in [
            request.phi_columns().as_flattened(),
            request.low(),
            request.high(),
        ] {
            tables.extend(values.iter().flat_map(|&value| limbs(value)));
        }
        if let Some(second) = &second {
            if second.low().len() != request.low().len()
                || second.high().len() != request.high().len()
            {
                return refuse(FoldedWhirError::Geometry);
            }
            for values in [
                second.phi_columns().as_flattened(),
                second.low(),
                second.high(),
            ] {
                tables.extend(values.iter().flat_map(|&value| limbs(value)));
            }
        }
        banks.tables.offset
    };
    tables.extend(samples.low_values().iter().flat_map(|&value| limbs(value)));
    let high_factors = samples.high_factors();
    if samples.high_high_len() > 1 {
        // The first round reads the rows and bank A's first half. Its second
        // half is available until the second round folds into bank A.
        let factors = banks.targets[1].1;
        let high_tables = upload_at + bytes(tables.len(), 8).map_err(backend)?;
        let expand = ArenaLaunch::ExpandSamples {
            factors,
            high_tables,
            lower: samples.high_low_len() as u64,
            upper: samples.high_high_len() as u64,
            samples: sample_count,
            blocks: blocks_for(u64::from(sample_count) * sample_high).map_err(geometry)?,
        };
        arena.admit(&[expand]).map_err(backend)?;
        let factors_words: Vec<_> = high_factors
            .iter()
            .flat_map(|&value| limbs(value))
            .collect();
        stream.upload(factors, &factors_words).map_err(backend)?;
        run(stream, &[expand])?;
    } else {
        let high_len = samples.count() * samples.high_len();
        tables.extend(
            high_factors[..high_len]
                .iter()
                .flat_map(|&value| limbs(value)),
        );
    }
    if !tables.is_empty() {
        stream.upload(upload_at, &tables).map_err(backend)?;
    }
    Ok((place, launch))
}

fn read_folds(
    stream: &dyn WhirStream,
    (message, weight): (u64, u64),
    len: usize,
    overflow: Option<(u64, usize)>,
) -> Result<LevelZeroFolds, Failure> {
    if stream.context().is_some() {
        super::super::telemetry::whir_fold_export_d2h(len as u64 * 32);
    }

    let (overflow_at, held) = overflow.unwrap_or_default();
    let [mut message_words, mut weight_words, mut overflow_words] =
        [len, len, held].map(|count| vec![0; 2 * count]);
    let mut reads = [
        (message, message_words.as_mut_slice()),
        (weight, weight_words.as_mut_slice()),
        (overflow_at, overflow_words.as_mut_slice()),
    ];
    stream
        .download_many(&mut reads[..2 + usize::from(overflow.is_some())])
        .map_err(backend)?;
    Ok(LevelZeroFolds {
        message: fields(message_words),
        weight: fields(weight_words),
        overflow: fields(overflow_words),
    })
}

/// `count` elements from `offset`.
pub(super) fn read(
    stream: &dyn WhirStream,
    offset: u64,
    count: usize,
) -> Result<Vec<F128>, Failure> {
    let mut words = vec![0; 2 * count];
    stream.download(offset, &mut words).map_err(backend)?;
    Ok(fields(words))
}

fn fields(words: Vec<u64>) -> Vec<F128> {
    words
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&pair| element(pair))
        .collect()
}

pub(super) fn record(stream: &dyn WhirStream, banks: &FoldBanks) -> Result<[F128; 4], Failure> {
    let mut words = [0; 8];
    stream.download(banks.record, &mut words).map_err(backend)?;
    let (pairs, _) = words.as_chunks::<2>();
    Ok(std::array::from_fn(|k| element(pairs[k])))
}
