//! Immutable ranges over the original emission, independent of provisional cuts.

use std::{borrow::Borrow, mem::size_of_val, ops::Range};

use binary_jolt_isa::Stride;
use binary_jolt_tracer::segment::{
    Census, Checkpoint, Fragment, PortRecord, ReplayCursor, Segment, SegmentData,
};

use crate::continuation::ChunkingError;

#[cfg(test)]
mod tests;

const RUN: usize = 256;
const BUCKETS: usize = 65;

type Checked<T> = Result<T, ChunkingError>;

fn index(value: u64) -> Checked<usize> {
    usize::try_from(value).map_err(|_| ChunkingError::Dimension)
}

fn bounded(start: u64, end: u64, len: usize) -> Checked<Range<usize>> {
    if start > end || index(end)? > len {
        return Err(ChunkingError::Dimension);
    }
    Ok(index(start)?..index(end)?)
}

fn tape_indices(
    entry: &Checkpoint,
    exit: &Checkpoint,
    data: &SegmentData,
) -> Checked<Range<usize>> {
    let offset = |point: &Checkpoint| {
        point
            .tape_cursor
            .checked_sub(data.tape_origin)
            .ok_or(ChunkingError::Dimension)
    };
    bounded(offset(entry)?, offset(exit)?, data.tape.len())
}

fn counts(data: &SegmentData, from: u64, width: usize) -> Checked<&[u64]> {
    let start = index(from)?;
    let end = start.checked_add(width).ok_or(ChunkingError::Dimension)?;
    data.record_counts
        .get(start..end)
        .ok_or(ChunkingError::Dimension)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::continuation) struct Effects<M = [i64; BUCKETS]> {
    pub minimum: M,
    pub touched: u128,
    pub single_words: u64,
    pub flavours: [u64; 4],
}

impl Effects {
    fn empty() -> Self {
        Self {
            minimum: [0; BUCKETS],
            touched: 0,
            single_words: 0,
            flavours: [0; 4],
        }
    }
}

fn buckets(mut touched: u128) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if touched == 0 {
            return None;
        }
        let bucket = touched.trailing_zeros() as usize;
        touched &= touched - 1;
        Some(bucket)
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::continuation) struct Summary {
    pub census: Census,
    pub counts: Vec<u64>,
    pub effects: Effects,
}

struct Node {
    census: Census,
    effects: Effects,
    occupied: [u128; 2],
}

impl Node {
    fn empty() -> Self {
        Self {
            census: Census::default(),
            effects: Effects::empty(),
            occupied: [0; 2],
        }
    }

    fn domains(&self) -> impl Iterator<Item = usize> {
        buckets(self.occupied[0]).chain(buckets(self.occupied[1]).map(|i| 128 + i))
    }

    fn extend(
        &mut self,
        totals: &mut [u64],
        part: &Census,
        counts: &[u64],
        effects: &Effects<impl Borrow<[i64; BUCKETS]>>,
        domains: impl Iterator<Item = usize>,
    ) -> Checked<()> {
        if totals.len() != counts.len() {
            return Err(ChunkingError::Dimension);
        }
        let add = |a: u64, b| a.checked_add(b).ok_or(ChunkingError::Dimension);
        let c = &mut self.census;
        c.rows = add(c.rows, part.rows)?;
        c.ports = add(c.ports, part.ports)?;
        c.tape_words = add(c.tape_words, part.tape_words)?;
        c.straddles = add(c.straddles, part.straddles)?;
        c.highest_word = c.highest_word.max(part.highest_word);
        self.effects.single_words = add(self.effects.single_words, effects.single_words)?;
        self.effects.touched |= effects.touched;
        // The second interval starts at the first interval's net change.
        for i in buckets(effects.touched) {
            let before = c.nonzero_delta[i];
            let low = before
                .checked_add(effects.minimum.borrow()[i])
                .ok_or(ChunkingError::Dimension)?;
            self.effects.minimum[i] = self.effects.minimum[i].min(low);
            c.nonzero_delta[i] = before
                .checked_add(part.nonzero_delta[i])
                .ok_or(ChunkingError::Dimension)?;
        }
        for i in domains {
            totals[i] = add(totals[i], counts[i])?;
            self.occupied[i / 128] |= 1_u128 << (i % 128);
        }
        for (total, delta) in self.effects.flavours.iter_mut().zip(effects.flavours) {
            *total = add(*total, delta)?;
        }
        Ok(())
    }
}

// Each level has one flat count allocation. Nodes accumulate in their final
// slots, including the last partial run. Parents consume their children in order.
struct Level {
    nodes: Vec<Node>,
    counts: Vec<u64>,
}

impl Level {
    fn new(n: usize, width: usize) -> Checked<Self> {
        let len = n.checked_mul(width).ok_or(ChunkingError::Dimension)?;
        let mut nodes = Vec::new();
        let mut counts = Vec::new();
        nodes
            .try_reserve_exact(n)
            .map_err(|_| ChunkingError::HostMemory)?;
        counts
            .try_reserve_exact(len)
            .map_err(|_| ChunkingError::HostMemory)?;
        nodes.resize_with(n, Node::empty);
        counts.resize(len, 0);
        Ok(Self { nodes, counts })
    }

    fn append(&self, i: usize, node: &mut Node, totals: &mut [u64]) -> Checked<()> {
        let child = &self.nodes[i];
        let width = totals.len();
        node.extend(
            totals,
            &child.census,
            &self.counts[i * width..(i + 1) * width],
            &child.effects,
            child.domains(),
        )
    }

    fn at_mut(&mut self, i: usize, width: usize) -> (&mut Node, &mut [u64]) {
        (
            &mut self.nodes[i],
            &mut self.counts[i * width..(i + 1) * width],
        )
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::continuation) struct SourceEntry {
    pub checkpoint: Checkpoint,
    pub port_cursor: u64,
    pub post_cursor: u64,
    pub output_len: u64,
    pub panicked: u64,
}

const _: () = assert!(size_of::<SourceEntry>() == 320);

impl From<&ReplayCursor> for SourceEntry {
    fn from(cursor: &ReplayCursor) -> Self {
        Self {
            checkpoint: cursor.checkpoint,
            port_cursor: cursor.port_cursor,
            post_cursor: cursor.post_cursor,
            output_len: cursor.output_len as u64,
            panicked: u64::from(cursor.panicked),
        }
    }
}

impl SourceEntry {
    fn cursor(&self) -> Checked<ReplayCursor> {
        Ok(ReplayCursor {
            checkpoint: self.checkpoint,
            port_cursor: self.port_cursor,
            post_cursor: self.post_cursor,
            output_len: index(self.output_len)?,
            panicked: self.panicked != 0,
        })
    }
}

// A segment has at most 1,024 rows of at most 25 stores. Runs use i64.
struct Delta {
    net: i16,
    minimum: i16,
}

struct Recorded {
    touched: u128,
    start: usize,
    highest_word: u64,
    straddles: u64,
    single_words: u64,
    flavours: [u16; 4],
    origin: u64,
}

const _: () = assert!(size_of::<Recorded>() == 64);

impl Recorded {
    fn pack(
        census: &Census,
        effects: &Effects<impl Borrow<[i64; BUCKETS]>>,
        origin: u64,
        deltas: &mut Vec<Delta>,
    ) -> Checked<Self> {
        if effects.touched >> BUCKETS != 0 {
            return Err(ChunkingError::Dimension);
        }
        let start = deltas.len();
        if effects.touched.count_ones() as usize > deltas.capacity() - start {
            return Err(ChunkingError::HostMemory);
        }
        let mut flavours = [0; 4];
        for (out, n) in flavours.iter_mut().zip(effects.flavours) {
            *out = u16::try_from(n).map_err(|_| ChunkingError::Dimension)?;
        }
        // A zero net can still hide a negative prefix at a late split.
        for i in buckets(effects.touched) {
            let net = census.nonzero_delta[i];
            if effects.minimum.borrow()[i] > net.min(0) {
                return Err(ChunkingError::Dimension);
            }
            deltas.push(Delta {
                net: i16::try_from(net).map_err(|_| ChunkingError::Dimension)?,
                minimum: i16::try_from(effects.minimum.borrow()[i])
                    .map_err(|_| ChunkingError::Dimension)?,
            });
        }
        Ok(Self {
            start,
            touched: effects.touched,
            highest_word: census.highest_word,
            straddles: census.straddles,
            single_words: effects.single_words,
            flavours,
            origin,
        })
    }

    fn unpack(&self, deltas: &[Delta], value: impl Fn(&Delta) -> i16) -> Checked<[i64; BUCKETS]> {
        let n = self.touched.count_ones() as usize;
        let slice = deltas
            .get(self.start..)
            .and_then(|tail| tail.get(..n))
            .ok_or(ChunkingError::Dimension)?;
        let mut result = [0; BUCKETS];
        for (i, delta) in buckets(self.touched).zip(slice) {
            result[i] = i64::from(value(delta));
        }
        Ok(result)
    }
}

pub(super) struct Changes<'a> {
    pub(super) dirty: &'a [u8],
    pub(super) total: u64,
}

pub(in crate::continuation) struct Directory {
    generation: u64,
    entries: Vec<SourceEntry>,
    seams: Vec<SourceEntry>,
    segments: Vec<Recorded>,
    deltas: Vec<Delta>,
    width: usize,
    limit: Option<usize>,
    levels: Vec<Level>,
    sealed: bool,
}

impl Directory {
    pub(in crate::continuation) fn new(
        generation: u64,
        width: usize,
        start: &ReplayCursor,
    ) -> Checked<Self> {
        if width > usize::from(u8::MAX) + 1
            || !Stride::FULL.is_text_pc(start.checkpoint.pc)
            || start.port_cursor != 0
            || start.post_cursor != 0
        {
            return Err(ChunkingError::Dimension);
        }
        Ok(Self {
            generation,
            entries: vec![start.into()],
            seams: Vec::new(),
            segments: Vec::new(),
            deltas: Vec::new(),
            width,
            limit: None,
            levels: Vec::new(),
            sealed: false,
        })
    }

    pub(in crate::continuation) fn reserve(&mut self, segments: usize) -> Checked<()> {
        if self.limit.is_some() || self.sealed {
            return Err(ChunkingError::Dimension);
        }
        self.entries
            .try_reserve_exact(segments)
            .map_err(|_| ChunkingError::HostMemory)?;
        self.segments
            .try_reserve_exact(segments)
            .map_err(|_| ChunkingError::HostMemory)?;
        let max_deltas = segments
            .checked_mul(BUCKETS)
            .ok_or(ChunkingError::Dimension)?;
        self.deltas
            .try_reserve_exact(max_deltas)
            .map_err(|_| ChunkingError::HostMemory)?;
        let mut levels = Vec::new();
        let mut n = segments.div_ceil(RUN);
        while n > 0 {
            levels.push(Level::new(n, self.width)?);
            n /= 2;
        }
        self.levels = levels;
        self.limit = Some(segments);
        Ok(())
    }

    pub(in crate::continuation) fn resident_bytes(&self) -> usize {
        size_of::<Self>()
            + self.entries.capacity() * size_of::<SourceEntry>()
            + self.seams.capacity() * size_of::<SourceEntry>()
            + self.segments.capacity() * size_of::<Recorded>()
            + self.deltas.capacity() * size_of::<Delta>()
            + self.levels.capacity() * size_of::<Level>()
            + self
                .levels
                .iter()
                .map(|level| {
                    level.nodes.capacity() * size_of::<Node>()
                        + level.counts.capacity() * size_of::<u64>()
                })
                .sum::<usize>()
    }

    pub(in crate::continuation) fn len(&self) -> usize {
        self.segments.len()
    }

    pub(in crate::continuation) fn checkpoints(&self) -> &[SourceEntry] {
        &self.entries
    }

    pub(in crate::continuation) fn cursor(&self, i: usize) -> Checked<ReplayCursor> {
        self.entries
            .get(i)
            .ok_or(ChunkingError::Dimension)?
            .cursor()
    }

    fn at(&self, i: usize) -> Checked<&Recorded> {
        self.segments.get(i).ok_or(ChunkingError::Dimension)
    }

    pub(in crate::continuation) fn segment(&self, i: usize) -> Checked<Segment> {
        let part = self.at(i)?;
        let entry = &self.entries[i];
        let exit = &self.entries[i + 1];
        Ok(Segment {
            entry: i as u64,
            exit: (i + 1) as u64,
            port_start: entry.port_cursor,
            port_end: exit.port_cursor,
            census: Census {
                rows: exit.checkpoint.row - entry.checkpoint.row,
                ports: exit.port_cursor - entry.port_cursor,
                tape_words: exit.checkpoint.tape_cursor - entry.checkpoint.tape_cursor,
                highest_word: part.highest_word,
                straddles: part.straddles,
                record_start: (i * self.width) as u64,
                nonzero_delta: part.unpack(&self.deltas, |delta| delta.net)?,
            },
        })
    }

    pub(in crate::continuation) fn effects(&self, i: usize) -> Checked<Effects> {
        let part = self.at(i)?;
        Ok(Effects {
            minimum: part.unpack(&self.deltas, |delta| delta.minimum)?,
            touched: part.touched,
            single_words: part.single_words,
            flavours: part.flavours.map(u64::from),
        })
    }

    pub(in crate::continuation) fn origin(&self, i: usize) -> Checked<u64> {
        Ok(self.at(i)?.origin)
    }

    pub(in crate::continuation) fn counts<'a>(
        &self,
        i: usize,
        data: &'a SegmentData,
    ) -> Checked<&'a [u64]> {
        if i >= self.len() {
            return Err(ChunkingError::Dimension);
        }
        let width = self.width;
        counts(data, (i * width) as u64, width)
    }

    pub(in crate::continuation) fn fragment<'a>(
        &self,
        i: usize,
        data: &'a SegmentData,
    ) -> Checked<Fragment<'a>> {
        let entry = self.cursor(i)?;
        let exit = self.cursor(i + 1)?;
        Ok(Fragment {
            entry: entry.checkpoint,
            exit: exit.checkpoint,
            tape: &data.tape[tape_indices(&entry.checkpoint, &exit.checkpoint, data)?],
            ports: &data.ports[bounded(entry.port_cursor, exit.port_cursor, data.ports.len())?],
            post_words: &data.post_words,
        })
    }

    pub(super) fn push<'a>(
        &mut self,
        segment: &Segment,
        data: &'a SegmentData,
        exit: &ReplayCursor,
        effects: &Effects<impl Borrow<[i64; BUCKETS]>>,
        origin: u64,
        changes: Changes<'_>,
    ) -> Checked<&'a [u64]> {
        if self.len() >= self.limit.ok_or(ChunkingError::Dimension)? {
            return Err(ChunkingError::HostMemory);
        }
        let width = self.width;
        let entry = &self.entries[self.len()];
        let c = &segment.census;
        let start = index(c.record_start)?;
        let added = data
            .record_counts
            .get(start..)
            .ok_or(ChunkingError::Dimension)?;
        if self.sealed
            || c.rows == 0
            || data.tape_origin != self.entries[0].checkpoint.tape_cursor
            || data.ports.len() != index(exit.port_cursor)?
            || data.post_words.len() != index(exit.post_cursor)?
            || added.len() != width
            || !Stride::FULL.is_text_pc(exit.checkpoint.pc)
            || segment.entry.checked_add(1) != Some(segment.exit)
            || data.checkpoints.get(index(segment.entry)?) != Some(&entry.checkpoint)
            || data.checkpoints.get(index(segment.exit)?) != Some(&exit.checkpoint)
            || segment.port_start != entry.port_cursor
            || segment.port_end != exit.port_cursor
            || entry.checkpoint.row.checked_add(c.rows) != Some(exit.checkpoint.row)
            || entry.checkpoint.tape_cursor < data.tape_origin
            || data.tape_origin.checked_add(data.tape.len() as u64)
                != Some(exit.checkpoint.tape_cursor)
            || entry.checkpoint.tape_cursor.checked_add(c.tape_words)
                != Some(exit.checkpoint.tape_cursor)
            || entry.port_cursor.checked_add(c.ports) != Some(exit.port_cursor)
            || entry.output_len > exit.output_len as u64
            || entry.panicked != 0 && !exit.panicked
            || self.len().checked_mul(width) != Some(start)
            || c.ports > c.rows
            || c.straddles > c.rows - c.ports
            || effects.single_words > c.rows - c.ports - c.straddles
            || effects
                .flavours
                .iter()
                .try_fold(c.ports, |left, &n| left.checked_sub(n))
                .is_none()
        {
            return Err(ChunkingError::Dimension);
        }
        check_ports(exit, data)?;
        let Changes { dirty, mut total } = changes;
        let mut seen = [0_u128; 2];
        for &domain in dirty {
            let i = usize::from(domain);
            let bit = 1_u128 << (i % 128);
            if i >= width || added[i] == 0 || seen[i / 128] & bit != 0 {
                return Err(ChunkingError::Dimension);
            }
            seen[i / 128] |= bit;
            total = total
                .checked_sub(added[i])
                .ok_or(ChunkingError::Dimension)?;
        }
        if total != 0 {
            return Err(ChunkingError::Dimension);
        }
        let run = self.len() / RUN;
        let (node, totals) = self.levels[0].at_mut(run, width);
        let start = self.deltas.len();
        let record = Recorded::pack(c, effects, origin, &mut self.deltas)
            .and_then(|record| {
                node.extend(
                    totals,
                    c,
                    added,
                    effects,
                    dirty.iter().copied().map(usize::from),
                )?;
                Ok(record)
            })
            .inspect_err(|_| self.deltas.truncate(start))?;
        self.entries.push(exit.into());
        self.segments.push(record);
        if self.len().is_multiple_of(RUN) {
            self.flush()?;
        }
        Ok(added)
    }

    fn flush(&mut self) -> Checked<()> {
        let mut completed = self.len().div_ceil(RUN);
        let mut levels = self.levels.iter_mut();
        let mut children = levels.next().ok_or(ChunkingError::Dimension)?;
        while completed.is_multiple_of(2) {
            let parents = levels.next().ok_or(ChunkingError::Dimension)?;
            let (node, totals) = parents.at_mut(completed / 2 - 1, self.width);
            children.append(completed - 2, node, totals)?;
            children.append(completed - 1, node, totals)?;
            children = parents;
            completed /= 2;
        }
        Ok(())
    }

    pub(in crate::continuation) fn finish(&mut self) -> Checked<()> {
        if self.sealed {
            return Err(ChunkingError::Dimension);
        }
        if !self.len().is_multiple_of(RUN) {
            self.flush()?;
        }
        self.sealed = true;
        Ok(())
    }

    pub(in crate::continuation) fn summary(
        &self,
        range: Range<usize>,
        data: &SegmentData,
    ) -> Checked<Summary> {
        if range.start > range.end || range.end > self.len() {
            return Err(ChunkingError::Dimension);
        }
        let mut result = Node::empty();
        let mut totals = vec![0; self.width];
        result.census.record_start = range
            .start
            .checked_mul(self.width)
            .ok_or(ChunkingError::Dimension)? as u64;
        let mut row = range.start;
        let end_run = if self.sealed && range.end == self.len() {
            range.end.div_ceil(RUN)
        } else {
            range.end / RUN
        };
        while row < range.end {
            let run = row / RUN;
            if row.is_multiple_of(RUN) && run < end_run {
                let level = run.trailing_zeros().min((end_run - run).ilog2());
                self.levels[level as usize].append(run >> level, &mut result, &mut totals)?;
                row = ((run + (1 << level)) * RUN).min(self.len());
            } else {
                let added = self.counts(row, data)?;
                result.extend(
                    &mut totals,
                    &self.segment(row)?.census,
                    added,
                    &self.effects(row)?,
                    self.levels[0].nodes[run]
                        .domains()
                        .filter(|&i| added[i] != 0),
                )?;
                row += 1;
            }
        }
        Ok(Summary {
            census: result.census,
            counts: totals,
            effects: result.effects,
        })
    }
}

#[inline]
fn check_ports(cursor: &ReplayCursor, data: &SegmentData) -> Checked<()> {
    let port = index(cursor.port_cursor)?;
    let post = index(cursor.post_cursor)?;
    if port > data.ports.len() || post > data.post_words.len() {
        return Err(ChunkingError::Dimension);
    }
    if let Some(previous) = data.ports[..port].last() {
        if previous.cycle >= cursor.checkpoint.row
            || previous.post_start.checked_add(previous.post_count) != Some(cursor.post_cursor)
        {
            return Err(ChunkingError::Dimension);
        }
    } else if post != 0 {
        return Err(ChunkingError::Dimension);
    }
    if data.ports.get(port).is_some_and(|next| {
        next.cycle < cursor.checkpoint.row || next.post_start != cursor.post_cursor
    }) {
        return Err(ChunkingError::Dimension);
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::continuation) struct Splice {
    pub device_index: usize,
    pub entry: SourceEntry,
}

/// Byte offsets into one immutable producer stream per payload. A relocated
/// checkpoint travels beside the control header, never in both ranges.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::continuation) struct Receipt {
    pub generation: u64,
    pub rows: Range<u64>,
    pub checkpoints: Range<usize>,
    pub tape: Range<usize>,
    pub ports: Range<usize>,
    pub post_words: Range<usize>,
    pub splices: [Option<Splice>; 2],
}

fn bytes<T>(elements: Range<usize>) -> Checked<Range<usize>> {
    let scale = |i: usize| {
        i.checked_mul(size_of::<T>())
            .ok_or(ChunkingError::Dimension)
    };
    Ok(scale(elements.start)?..scale(elements.end)?)
}

impl Directory {
    /// The insertion index is the next original checkpoint if replay split
    /// this segment. Its pre-halt state still bounds the replacement cursor.
    fn locate(&self, point: &ReplayCursor) -> Checked<(usize, Option<SourceEntry>)> {
        let row = point.checkpoint.row;
        match self
            .entries
            .binary_search_by_key(&row, |e| e.checkpoint.row)
        {
            Ok(i) if self.cursor(i)? == *point => Ok((i, None)),
            Err(i) if i > 0 && i <= self.len() => {
                let before = self.cursor(i - 1)?;
                let after = self.cursor(i)?;
                if !Stride::FULL.is_text_pc(point.checkpoint.pc)
                    || !(before.checkpoint.tape_cursor..=after.checkpoint.tape_cursor)
                        .contains(&point.checkpoint.tape_cursor)
                    || !(before.output_len..=after.output_len).contains(&point.output_len)
                    || !(before.port_cursor..=after.port_cursor).contains(&point.port_cursor)
                    || !(before.post_cursor..=after.post_cursor).contains(&point.post_cursor)
                    || (before.panicked && !point.panicked)
                    || (point.panicked && !after.panicked)
                {
                    return Err(ChunkingError::Dimension);
                }
                Ok((i, Some(point.into())))
            }
            _ => Err(ChunkingError::Dimension),
        }
    }

    /// Only the cutter's replayed origins establish new checkpoints. Declarations
    /// may name those rows but cannot supply their own register or tape state.
    pub(in crate::continuation) fn remember(&mut self, cursor: &ReplayCursor) -> Checked<()> {
        if !self.sealed {
            return Err(ChunkingError::Dimension);
        }
        let (_, Some(entry)) = self.locate(cursor)? else {
            return Ok(());
        };
        match self
            .seams
            .binary_search_by_key(&cursor.checkpoint.row, |e| e.checkpoint.row)
        {
            Ok(i) if self.seams[i] != entry => return Err(ChunkingError::Dimension),
            Ok(_) => (),
            Err(i) => self.seams.insert(i, entry),
        }
        Ok(())
    }

    pub(in crate::continuation) fn forget(&mut self) {
        self.seams.clear();
    }

    fn verified(&self, cursor: &ReplayCursor) -> Checked<(usize, Option<SourceEntry>)> {
        let (next, splice) = self.locate(cursor)?;
        if let Some(entry) = splice {
            let i = self
                .seams
                .binary_search_by_key(&cursor.checkpoint.row, |e| e.checkpoint.row)
                .map_err(|_| ChunkingError::Dimension)?;
            if self.seams[i] != entry {
                return Err(ChunkingError::Dimension);
            }
        }
        Ok((next, splice))
    }

    pub(in crate::continuation) fn receipt(
        &self,
        generation: u64,
        start: &ReplayCursor,
        end: &ReplayCursor,
        data: &SegmentData,
    ) -> Checked<Receipt> {
        if !self.sealed
            || generation != self.generation
            || start.checkpoint.row >= end.checkpoint.row
            || start.output_len > end.output_len
            || start.panicked && !end.panicked
        {
            return Err(ChunkingError::Dimension);
        }
        let (first, left) = self.verified(start)?;
        let (last, right) = self.verified(end)?;
        check_ports(start, data)?;
        check_ports(end, data)?;
        let originals = first..last + usize::from(right.is_none());
        let after_originals = originals.len() + usize::from(left.is_some());
        Ok(Receipt {
            generation,
            rows: start.checkpoint.row..end.checkpoint.row,
            checkpoints: bytes::<SourceEntry>(originals)?,
            tape: bytes::<u64>(tape_indices(&start.checkpoint, &end.checkpoint, data)?)?,
            ports: bytes::<PortRecord>(bounded(
                start.port_cursor,
                end.port_cursor,
                data.ports.len(),
            )?)?,
            post_words: bytes::<u64>(bounded(
                start.post_cursor,
                end.post_cursor,
                data.post_words.len(),
            )?)?,
            splices: [
                left.map(|entry| Splice {
                    device_index: 0,
                    entry,
                }),
                right.map(|entry| Splice {
                    device_index: after_originals,
                    entry,
                }),
            ],
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::continuation) enum Stream {
    Header,
    Replacements,
    Checkpoints,
    Tape,
    Ports,
    PostWords,
    Genesis,
}

/// The device producer must establish readiness for the complement of
/// `Missing` on this generation. Early DMA from this guest is still External.
pub(in crate::continuation) enum Provenance {
    External,
    Resident,
    Missing(Range<usize>),
}

#[derive(Debug, PartialEq, Eq)]
pub(in crate::continuation) struct Window {
    pub stream: Stream,
    pub bytes: Range<usize>,
    pub pages: Range<usize>,
}

impl Receipt {
    pub(in crate::continuation) fn checkpoint_count(&self) -> usize {
        self.checkpoints.len() / size_of::<SourceEntry>() + self.splices.iter().flatten().count()
    }

    pub(in crate::continuation) fn relocated_bytes(&self) -> usize {
        self.splices.iter().flatten().count() * size_of::<SourceEntry>()
    }

    /// Select at most one contiguous window per stream. The caller retains
    /// the storage and page registrations through the last reader event.
    pub(in crate::continuation) fn windows(
        &self,
        directory: &Directory,
        data: &SegmentData,
        header: &[u8],
        genesis: &[u8],
        page_size: usize,
        mut source: impl FnMut(Stream, Range<usize>) -> Provenance,
    ) -> Checked<Vec<Window>> {
        let incoming = self.rows.start != 0;
        let relocated = self.relocated_bytes();
        let moved = if relocated == 0 {
            0
        } else {
            match source(Stream::Replacements, 0..relocated) {
                Provenance::External => relocated,
                Provenance::Resident => 0,
                Provenance::Missing(part)
                    if !part.is_empty()
                        && part.end <= relocated
                        && part.start.is_multiple_of(size_of::<SourceEntry>())
                        && part.end.is_multiple_of(size_of::<SourceEntry>()) =>
                {
                    part.len()
                }
                Provenance::Missing(_) => return Err(ChunkingError::Dimension),
            }
        };
        let control = header
            .len()
            .checked_sub(moved)
            .ok_or(ChunkingError::Dimension)?;
        if self.generation != directory.generation
            || !page_size.is_power_of_two()
            || control == 0
            || control > 65_536 - 32 * usize::from(incoming)
            || (incoming && !genesis.is_empty())
        {
            return Err(ChunkingError::Dimension);
        }
        let mut windows = Vec::with_capacity(6);
        let mut pinned = 0_usize;
        let mut append = |stream, base: usize, len: usize, span: Range<usize>| -> Checked<()> {
            if span.end > len || span.start > span.end {
                return Err(ChunkingError::Dimension);
            }
            if span.is_empty() {
                return Ok(());
            }
            let bytes = if stream == Stream::Header {
                span
            } else {
                match source(stream, span.clone()) {
                    Provenance::External => span,
                    Provenance::Resident => return Ok(()),
                    Provenance::Missing(part)
                        if span.start <= part.start && part.end <= span.end && !part.is_empty() =>
                    {
                        part
                    }
                    Provenance::Missing(_) => return Err(ChunkingError::Dimension),
                }
            };
            let start = base
                .checked_add(bytes.start)
                .ok_or(ChunkingError::Dimension)?;
            let end = base
                .checked_add(bytes.end)
                .and_then(|n| n.checked_next_multiple_of(page_size))
                .ok_or(ChunkingError::Dimension)?;
            let pages = (start & !(page_size - 1))..end;
            pinned = pinned
                .checked_add(pages.len())
                .ok_or(ChunkingError::Dimension)?;
            windows.push(Window {
                stream,
                bytes,
                pages,
            });
            Ok(())
        };
        append(
            Stream::Header,
            header.as_ptr().addr(),
            header.len(),
            0..header.len(),
        )?;
        append(
            Stream::Checkpoints,
            directory.checkpoints().as_ptr().addr(),
            size_of_val(directory.checkpoints()),
            self.checkpoints.clone(),
        )?;
        append(
            Stream::Tape,
            data.tape.as_ptr().addr(),
            size_of_val(data.tape.as_slice()),
            self.tape.clone(),
        )?;
        append(
            Stream::Ports,
            data.ports.as_ptr().addr(),
            size_of_val(data.ports.as_slice()),
            self.ports.clone(),
        )?;
        append(
            Stream::PostWords,
            data.post_words.as_ptr().addr(),
            size_of_val(data.post_words.as_slice()),
            self.post_words.clone(),
        )?;
        append(
            Stream::Genesis,
            genesis.as_ptr().addr(),
            genesis.len(),
            0..genesis.len(),
        )?;
        if pinned > 768 << 20 {
            return Err(ChunkingError::HostMemory);
        }
        Ok(windows)
    }
}
