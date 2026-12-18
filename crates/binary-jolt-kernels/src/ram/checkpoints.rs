use super::entries::Entries;
use super::initial::Initial;
use super::{zeroed, RANGES, ZERO};
use crate::memory::pair::PackedMessage;
use crate::par::piece_len;
use crate::round::eq::eq_table;
use jolt_field::{Accumulator, F128Accumulator, F128};
use rayon::prelude::*;
use std::ops::Range;

#[derive(Clone)]
pub(super) struct Block {
    entries: Range<usize>,
    increments: Range<usize>,
}

type TiledScanner = fn(&Block, &Scan<'_>, &mut [F128], &mut [F128], &mut [[F128Accumulator; 16]]);

fn window_sums(cells: &[F128], n: usize, direct: bool) -> AddressSums {
    let mut d0 = ZERO;
    let mut d1 = ZERO;
    let mut ex = ZERO;
    for j in (0..n).step_by(2) {
        let row0 = j * n;
        let row1 = (j + 1) * n;
        d0 += cells[row0 + j];
        d1 += cells[row1 + j + 1];
        ex += cells[row0 + j + 1] + cells[row1 + j];
    }
    AddressSums {
        cross: [d0, ex],
        diagonal: direct.then_some(d0 + d1),
    }
}

fn bind_window_in_place(cells: &mut [F128], n: usize, r: F128) -> usize {
    let half = n / 2;
    for u in 0..n {
        let row = u * n;
        for v in 0..half {
            let a = cells[row + 2 * v];
            let b = cells[row + 2 * v + 1];
            cells[row + v] = a + r * (a + b);
        }
    }
    for u in 0..half {
        let row0 = (2 * u) * n;
        let row1 = (2 * u + 1) * n;
        let dst = u * half;
        for v in 0..half {
            let a = cells[row0 + v];
            let b = cells[row1 + v];
            cells[dst + v] = a + r * (a + b);
        }
    }
    half
}

fn packed_from_4x4(c: &[F128], direct: bool) -> (PackedMessage, Option<F128>) {
    let message = PackedMessage([
        c[0],
        c[5],
        c[10],
        c[1] + c[4],
        c[11] + c[14],
        c[2] + c[8],
        c[7] + c[13],
        c[3] + c[12] + c[6] + c[9],
    ]);
    (message, direct.then_some(c[15]))
}

enum WindowState {
    Empty,
    Matrix { len: usize },
    Pair(PackedMessage, Option<F128>),
}

/// Weights and increments stay bound only through earlier phases. `bound` is
/// the eq table of this phase's bound challenges, indexed by an entry's bound
/// in-phase bits β. Each scan produces a multi-bit correlation window so a
/// 12- or 13-bit phase finishes in three trace passes instead of six or seven.
pub(super) struct Phase {
    pub(super) start: usize,
    pub(super) width: usize,
    pub(super) blocks: Vec<Block>,
    pub(super) arena: Vec<F128>,
    bound: Vec<F128>,
    challenges: [F128; 16],
    challenges_len: usize,
    folded_to: usize,
    window_cells: Vec<F128>,
    window: WindowState,
}

fn fold_checkpoint(cells: usize, checkpoint: &mut [F128], fold_eq: &[F128]) {
    let step = fold_eq.len();
    if step <= 1 {
        return;
    }
    if let Ok(weights) = <&[F128; 16]>::try_from(fold_eq) {
        for i in 0..cells {
            let base = i * 16;
            let mut acc = F128Accumulator::default();
            for (&v, &w) in checkpoint[base..base + 16].iter().zip(weights) {
                if v != ZERO {
                    acc.fmadd(v, w);
                }
            }
            checkpoint[i] = acc.reduce();
        }
        return;
    }
    for i in 0..cells {
        let base = i * step;
        let mut acc = F128Accumulator::default();
        for (&v, &w) in checkpoint[base..base + step].iter().zip(fold_eq) {
            if v != ZERO {
                acc.fmadd(v, w);
            }
        }
        checkpoint[i] = acc.reduce();
    }
}

fn fill_eq_inline(challenges: &[F128], out: &mut [F128; 32]) -> usize {
    out[0] = F128::from_raw(1);
    let mut len = 1;
    for &r in challenges {
        for i in 0..len {
            let high = out[i] * r;
            out[i + len] = high;
            out[i] += high;
        }
        len *= 2;
    }
    len
}

struct PrefixTile<'a, 'b> {
    blocks: &'a mut [&'b mut [F128]],
    cells: Range<usize>,
    initial: Range<usize>,
    group: usize,
}
impl PrefixTile<'_, '_> {
    #[inline(never)]
    fn apply<const CELLS: usize>(self, initial: &Initial, width: usize) {
        let mut state = [ZERO; CELLS];
        self.prefix(initial, width, &mut state);
    }

    #[inline(never)]
    fn prefix(self, initial: &Initial, width: usize, state: &mut [F128]) {
        for i in self.initial {
            let cell = initial.cells[i] as usize - (self.group << width) - self.cells.start;
            state[cell] = initial.values[i];
        }
        for block in self.blocks {
            for (value, sum) in block.iter_mut().zip(&mut *state) {
                let delta = *value;
                *value = *sum;
                *sum += delta;
            }
        }
    }
}
pub(super) struct AddressSums {
    pub(super) cross: [F128; 2],
    pub(super) diagonal: Option<F128>,
}

impl Phase {
    pub(super) fn empty() -> Self {
        Self {
            start: 0,
            width: 0,
            blocks: Vec::new(),
            arena: Vec::new(),
            bound: Vec::new(),
            challenges: [ZERO; 16],
            challenges_len: 0,
            folded_to: 0,
            window_cells: Vec::new(),
            window: WindowState::Empty,
        }
    }

    #[inline(never)]
    pub(super) fn new(
        entries: &mut Entries,
        initial: &Initial,
        start: usize,
        block_entries: usize,
        occupied: bool,
    ) -> Self {
        let (width, last) = entries.phase(start);
        let cells = 1 << width;
        let groups = entries.groups();
        let block_entries = if groups.len() == 1 && cells >= 4096 {
            block_entries.max(cells * 8)
        } else {
            block_entries
        };
        let block_count = groups
            .iter()
            .map(|group| group.entries.len().div_ceil(block_entries))
            .sum();
        let mut blocks = Vec::with_capacity(block_count);
        let mut group_blocks = Vec::with_capacity(groups.len());
        for group in groups {
            let first = blocks.len();
            for begin in (group.entries.clone()).step_by(block_entries) {
                let end = begin + block_entries.min(group.entries.end - begin);
                blocks.push(Block {
                    entries: begin..end,
                    increments: 0..0,
                });
            }
            group_blocks.push(first..blocks.len());
        }
        let stores: Vec<_> = blocks
            .par_iter()
            .map(|block| {
                entries.stores[block.entries.clone()]
                    .iter()
                    .map(|&store| usize::from(store))
                    .sum::<usize>()
            })
            .collect();
        for (group, bounds) in groups.iter().zip(&group_blocks) {
            let mut store = group.stores.start;
            for index in bounds.clone() {
                let end = store + stores[index];
                blocks[index].increments = store..end;
                store = end;
            }
        }
        if occupied && last && start != 0 {
            // The final phase has one group and no remaining scatter routes.
            let mut increments = entries.increments.as_mut_slice();
            let parts: Vec<_> = stores
                .into_iter()
                .map(|count| {
                    let (part, rest) = std::mem::take(&mut increments).split_at_mut(count);
                    increments = rest;
                    part
                })
                .collect();
            blocks
                .par_iter_mut()
                .zip(entries.addresses.par_chunks_mut(block_entries))
                .zip(entries.weights.par_chunks_mut(block_entries))
                .zip(entries.stores.par_chunks_mut(block_entries))
                .zip(parts)
                .for_each(|((((block, addresses), weights), flags), increments)| {
                    block.coalesce(start, addresses, weights, flags, increments);
                });
        }
        let groups = entries.groups();
        let mut arena = zeroed(cells * blocks.len(), ZERO);
        arena
            .par_chunks_mut(cells)
            .zip(blocks.par_iter())
            .for_each(|(state, block)| {
                if block.increments.is_empty() {
                    return;
                }
                let mut increments = entries.increments[block.increments.clone()].iter();
                for (&address, _) in entries.addresses[block.entries.clone()]
                    .iter()
                    .zip(&entries.stores[block.entries.clone()])
                    .filter(|(_, &store)| store != 0)
                {
                    if let Some(&increment) = increments.next() {
                        state[(address as usize >> start) & (cells - 1)] += increment;
                    }
                }
            });
        let tile_count = (RANGES / groups.len().max(1))
            .max(1)
            .next_power_of_two()
            .min(cells);
        let tile_len = cells / tile_count;
        let prefix: fn(PrefixTile<'_, '_>, &Initial, usize) = match tile_len {
            1 => |tile, initial, width| tile.apply::<1>(initial, width),
            2 => |tile, initial, width| tile.apply::<2>(initial, width),
            4 => |tile, initial, width| tile.apply::<4>(initial, width),
            8 => |tile, initial, width| tile.apply::<8>(initial, width),
            16 => |tile, initial, width| tile.apply::<16>(initial, width),
            32 => |tile, initial, width| tile.apply::<32>(initial, width),
            64 => |tile, initial, width| tile.apply::<64>(initial, width),
            128 => |tile, initial, width| tile.apply::<128>(initial, width),
            256 => |tile, initial, width| tile.apply::<256>(initial, width),
            512 => |tile, initial, width| tile.apply::<512>(initial, width),
            1024 => |tile, initial, width| tile.apply::<1024>(initial, width),
            2048 => |tile, initial, width| tile.apply::<2048>(initial, width),
            4096 => |tile, initial, width| tile.apply::<4096>(initial, width),
            _ => |tile, initial, width| tile.apply::<8192>(initial, width),
        };
        let mut cursors: Vec<_> = arena
            .chunks_mut(cells)
            .map(|block| block.chunks_mut(tile_len))
            .collect();
        let mut pieces = Vec::with_capacity(blocks.len() * cells.div_ceil(tile_len));
        let mut metadata = Vec::with_capacity(groups.len() * tile_count);
        for (group, block_range) in groups.iter().zip(&group_blocks) {
            let first = initial
                .cells
                .partition_point(|&cell| (cell as usize >> width) < group.number);
            let last = initial
                .cells
                .partition_point(|&cell| (cell as usize >> width) <= group.number);
            for begin in (0..cells).step_by(tile_len) {
                let n = pieces.len();
                for block in block_range.clone() {
                    pieces.extend(cursors[block].next());
                }
                let cell_start = (group.number << width) + begin;
                let cell_end = (group.number << width) + (begin + tile_len).min(cells);
                let tile_first = first
                    + initial.cells[first..last]
                        .partition_point(|&cell| (cell as usize) < cell_start);
                let tile_last = first
                    + initial.cells[first..last]
                        .partition_point(|&cell| (cell as usize) < cell_end);
                metadata.push((
                    pieces.len() - n,
                    begin..(begin + tile_len).min(cells),
                    tile_first..tile_last,
                    group.number,
                ));
            }
        }
        let mut rest = pieces.as_mut_slice();
        let mut tiles = Vec::with_capacity(metadata.len());
        for (len, cells, initial, group) in metadata {
            let (blocks, tail) = rest.split_at_mut(len);
            rest = tail;
            tiles.push(PrefixTile {
                blocks,
                cells,
                initial,
                group,
            });
        }
        tiles
            .into_par_iter()
            .for_each(|tile| prefix(tile, initial, width));
        drop(pieces);
        drop(cursors);
        Self {
            start,
            width,
            blocks,
            arena,
            bound: Vec::new(),
            challenges: [ZERO; 16],
            challenges_len: 0,
            folded_to: 0,
            window_cells: Vec::new(),
            window: WindowState::Empty,
        }
    }

    #[inline(never)]
    pub(super) fn scan(
        &mut self,
        entries: &Entries,
        bit: usize,
        bind: Option<F128>,
        direct: bool,
    ) -> AddressSums {
        if let Some(challenge) = bind {
            self.challenges[self.challenges_len] = challenge;
            self.challenges_len += 1;
            match std::mem::replace(&mut self.window, WindowState::Empty) {
                WindowState::Pair(message, last_corner) => {
                    return AddressSums {
                        diagonal: last_corner.map(|d11| message.diagonal(d11, Some(challenge))),
                        cross: message.second(challenge),
                    };
                }
                WindowState::Matrix { len } => {
                    if len > 2 {
                        let next_len = bind_window_in_place(&mut self.window_cells, len, challenge);
                        return self.deliver_window(next_len, direct);
                    }
                }
                WindowState::Empty => {}
            }
        }
        let mut fold_buf = [ZERO; 32];
        let fold_len = if self.folded_to < self.challenges_len {
            let len = fill_eq_inline(
                &self.challenges[self.folded_to..self.challenges_len],
                &mut fold_buf,
            );
            self.bound = eq_table(&self.challenges[..self.challenges_len], None);
            self.folded_to = self.challenges_len;
            len
        } else {
            fold_buf[0] = F128::from_raw(1);
            1
        };
        let fold_eq = &fold_buf[..fold_len];
        let rem_width = self.width - bit;
        let has_bound = self.challenges_len != 0;
        match rem_width {
            1 => {
                let reduced = self.scan_full_inline::<2>(entries, bit, fold_eq, has_bound);
                let c = [reduced[0][0], reduced[0][1], reduced[1][0], reduced[1][1]];
                window_sums(&c, 2, direct)
            }
            2 => {
                let reduced = self.scan_full_inline::<4>(entries, bit, fold_eq, has_bound);
                let mut c = [ZERO; 16];
                for u in 0..4 {
                    c[u * 4..(u + 1) * 4].copy_from_slice(&reduced[u]);
                }
                let (message, last_corner) = packed_from_4x4(&c, direct);
                let cross = message.first();
                let diagonal = last_corner.map(|d11| message.diagonal(d11, None));
                self.window = WindowState::Pair(message, last_corner);
                AddressSums { cross, diagonal }
            }
            3 => {
                let reduced = self.scan_full_inline::<8>(entries, bit, fold_eq, has_bound);
                self.load_window(&reduced);
                self.deliver_window(8, direct)
            }
            4 => {
                let reduced = self.scan_full_inline::<16>(entries, bit, fold_eq, has_bound);
                self.load_window(&reduced);
                self.deliver_window(16, direct)
            }
            5 => {
                self.scan_full_wide(entries, bit, fold_eq, has_bound);
                self.deliver_window(32, direct)
            }
            _ => {
                let reduced = self.scan_tiled(entries, bit, rem_width, fold_eq, has_bound);
                self.load_window(&reduced);
                self.deliver_window(16, direct)
            }
        }
    }

    fn load_window<const WINDOW: usize>(&mut self, matrix: &[[F128; WINDOW]; WINDOW]) {
        self.window_cells.resize(WINDOW * WINDOW, ZERO);
        for (u, row) in matrix.iter().enumerate() {
            self.window_cells[u * WINDOW..(u + 1) * WINDOW].copy_from_slice(row);
        }
    }

    fn deliver_window(&mut self, len: usize, direct: bool) -> AddressSums {
        if len == 4 {
            let (message, last_corner) = packed_from_4x4(&self.window_cells, direct);
            let cross = message.first();
            let diagonal = last_corner.map(|d11| message.diagonal(d11, None));
            self.window = WindowState::Pair(message, last_corner);
            AddressSums { cross, diagonal }
        } else {
            let sums = window_sums(&self.window_cells, len, direct);
            self.window = WindowState::Matrix { len };
            sums
        }
    }

    #[inline(never)]
    fn scan_full_inline<const WINDOW: usize>(
        &mut self,
        entries: &Entries,
        bit: usize,
        fold_eq: &[F128],
        has_bound: bool,
    ) -> [[F128; WINDOW]; WINDOW] {
        let stride = 1 << self.width;
        let scan = Scan {
            entries,
            global_bit: self.start + bit,
            start: self.start,
            bound: &self.bound,
            fold_eq,
        };
        let per_piece = piece_len(self.blocks.len());
        let reduced = self
            .blocks
            .par_chunks(per_piece)
            .zip(self.arena.par_chunks_mut(per_piece * stride))
            .map(|(blocks, arena)| {
                let mut matrix = [[F128Accumulator::default(); WINDOW]; WINDOW];
                let mut suffix = [ZERO; WINDOW];
                if has_bound {
                    for (block, checkpoint) in blocks.iter().zip(arena.chunks_mut(stride)) {
                        block.scan_full_window::<WINDOW, true>(
                            &scan,
                            checkpoint,
                            &mut suffix,
                            &mut matrix,
                        );
                    }
                } else {
                    for (block, checkpoint) in blocks.iter().zip(arena.chunks_mut(stride)) {
                        block.scan_full_window::<WINDOW, false>(
                            &scan,
                            checkpoint,
                            &mut suffix,
                            &mut matrix,
                        );
                    }
                }
                matrix
            })
            .reduce(
                || [[F128Accumulator::default(); WINDOW]; WINDOW],
                |mut a, b| {
                    for (ra, rb) in a.iter_mut().zip(b) {
                        for (left, right) in ra.iter_mut().zip(rb) {
                            left.merge(right);
                        }
                    }
                    a
                },
            );
        reduced.map(|row| row.map(Accumulator::reduce))
    }

    #[inline(never)]
    fn scan_full_wide(&mut self, entries: &Entries, bit: usize, fold_eq: &[F128], has_bound: bool) {
        const WINDOW: usize = 32;
        let stride = 1 << self.width;
        let scan = Scan {
            entries,
            global_bit: self.start + bit,
            start: self.start,
            bound: &self.bound,
            fold_eq,
        };
        let per_piece = piece_len(self.blocks.len());
        let pieces = self.blocks.len().div_ceil(per_piece);
        let mut piece_matrices = vec![[F128Accumulator::default(); WINDOW]; pieces * WINDOW];
        self.blocks
            .par_chunks(per_piece)
            .zip(self.arena.par_chunks_mut(per_piece * stride))
            .zip(piece_matrices.par_chunks_mut(WINDOW))
            .for_each(|((blocks, arena), matrix)| {
                let mut suffix = [ZERO; WINDOW];
                if has_bound {
                    for (block, checkpoint) in blocks.iter().zip(arena.chunks_mut(stride)) {
                        block.scan_full_window::<WINDOW, true>(
                            &scan,
                            checkpoint,
                            &mut suffix,
                            matrix,
                        );
                    }
                } else {
                    for (block, checkpoint) in blocks.iter().zip(arena.chunks_mut(stride)) {
                        block.scan_full_window::<WINDOW, false>(
                            &scan,
                            checkpoint,
                            &mut suffix,
                            matrix,
                        );
                    }
                }
            });
        let mut totals = vec![[F128Accumulator::default(); WINDOW]; WINDOW];
        for piece in piece_matrices.as_chunks::<WINDOW>().0 {
            for (dst, src) in totals.iter_mut().zip(piece) {
                for (left, &right) in dst.iter_mut().zip(src) {
                    left.merge(right);
                }
            }
        }
        self.window_cells.resize(WINDOW * WINDOW, ZERO);
        for (u, row) in totals.into_iter().enumerate() {
            for (v, acc) in row.into_iter().enumerate() {
                self.window_cells[u * WINDOW + v] = acc.reduce();
            }
        }
    }

    #[inline(never)]
    fn scan_tiled(
        &mut self,
        entries: &Entries,
        bit: usize,
        rem_width: usize,
        fold_eq: &[F128],
        has_bound: bool,
    ) -> [[F128; 16]; 16] {
        const WINDOW: usize = 16;
        let cells = 1 << rem_width;
        let stride = 1 << self.width;
        let scanner: TiledScanner = if has_bound {
            Block::tiled_scanner::<true>(rem_width)
        } else {
            Block::tiled_scanner::<false>(rem_width)
        };
        let scan = Scan {
            entries,
            global_bit: self.start + bit,
            start: self.start,
            bound: &self.bound,
            fold_eq,
        };
        let per_piece = piece_len(self.blocks.len());
        let pieces = self.blocks.len().div_ceil(per_piece);
        let mut suffixes = vec![ZERO; pieces * cells];
        let reduced = self
            .blocks
            .par_chunks(per_piece)
            .zip(self.arena.par_chunks_mut(per_piece * stride))
            .zip(suffixes.par_chunks_mut(cells))
            .map(|((blocks, arena), suffix)| {
                let mut matrix = [[F128Accumulator::default(); WINDOW]; WINDOW];
                for (block, checkpoint) in blocks.iter().zip(arena.chunks_mut(stride)) {
                    scanner(block, &scan, checkpoint, suffix, &mut matrix);
                }
                matrix
            })
            .reduce(
                || [[F128Accumulator::default(); WINDOW]; WINDOW],
                |mut a, b| {
                    for (ra, rb) in a.iter_mut().zip(b) {
                        for (left, right) in ra.iter_mut().zip(rb) {
                            left.merge(right);
                        }
                    }
                    a
                },
            );
        reduced.map(|row| row.map(Accumulator::reduce))
    }
}

struct Scan<'a> {
    entries: &'a Entries,
    global_bit: usize,
    start: usize,
    bound: &'a [F128],
    fold_eq: &'a [F128],
}

impl Block {
    /// After the low bits bind, adjacent port lanes often have the same
    /// remaining address. Sum their weights and increments as long as all
    /// reads still see the same pre-write value.
    fn coalesce(
        &mut self,
        start: usize,
        addresses: &mut [u32],
        weights: &mut [F128],
        flags: &mut [u8],
        increments: &mut [F128],
    ) {
        let (mut read, mut store) = (0, 0);
        let (mut out, mut writes) = (0, 0);
        while read < addresses.len() {
            let address = addresses[read];
            let mut weight = ZERO;
            let mut delta = ZERO;
            loop {
                weight += weights[read];
                if flags[read] != 0 {
                    delta += increments[store];
                    store += 1;
                }
                read += 1;
                if read == addresses.len()
                    || (addresses[read] ^ address) >> start != 0
                    || (delta != ZERO && weights[read] != ZERO)
                {
                    break;
                }
            }
            if weight == ZERO && delta == ZERO {
                continue;
            }
            addresses[out] = address;
            weights[out] = weight;
            flags[out] = u8::from(delta != ZERO);
            if delta != ZERO {
                increments[writes] = delta;
                writes += 1;
            }
            out += 1;
        }
        self.entries.end = self.entries.start + out;
        self.increments.end = self.increments.start + writes;
    }

    fn tiled_scanner<const HAS_BOUND: bool>(width: usize) -> TiledScanner {
        match width {
            6 => Self::scan_tiled_16::<64, HAS_BOUND>,
            7 => Self::scan_tiled_16::<128, HAS_BOUND>,
            8 => Self::scan_tiled_16::<256, HAS_BOUND>,
            9 => Self::scan_tiled_16::<512, HAS_BOUND>,
            10 => Self::scan_tiled_16::<1024, HAS_BOUND>,
            11 => Self::scan_tiled_16::<2048, HAS_BOUND>,
            12 => Self::scan_tiled_16::<4096, HAS_BOUND>,
            _ => Self::scan_tiled_16::<8192, HAS_BOUND>,
        }
    }

    #[inline(always)]
    fn reverse<const HAS_BOUND: bool>(
        &self,
        scan: &Scan<'_>,
        mut visit: impl FnMut(usize, F128, F128),
    ) {
        let entries = scan.entries;
        let weights = &entries.weights[self.entries.clone()];
        let addresses = &entries.addresses[self.entries.clone()];
        let flags = &entries.stores[self.entries.clone()];
        let increments = &entries.increments[self.increments.clone()];
        let bound_mask = scan.bound.len().saturating_sub(1);
        let factor = |address: usize| scan.bound[(address >> scan.start) & bound_mask];
        let mut store = increments.len();
        let mut i = weights.len();
        while i != 0 {
            i -= 1;
            let address = addresses[i] as usize;
            let cell = address >> scan.global_bit;
            let weight = weights[i];
            let mut delta = ZERO;
            if flags[i] != 0 {
                store -= 1;
                delta = increments[store];
                if HAS_BOUND {
                    // Adjacent write-only lanes that fold to the same cell see
                    // the same selector suffix. Reduce their dot product once.
                    if weight == ZERO {
                        let mut sum = F128Accumulator::default();
                        sum.fmadd(delta, factor(address));
                        while i != 0
                            && flags[i - 1] != 0
                            && weights[i - 1] == ZERO
                            && (addresses[i - 1] as usize >> scan.global_bit) == cell
                        {
                            i -= 1;
                            store -= 1;
                            sum.fmadd(increments[store], factor(addresses[i] as usize));
                        }
                        delta = sum.reduce();
                    } else if delta != ZERO {
                        delta *= factor(address);
                    }
                }
            }
            let weight = if HAS_BOUND && weight != ZERO {
                weight * factor(address)
            } else {
                weight
            };
            visit(cell, delta, weight);
        }
    }

    #[inline(never)]
    fn scan_full_window<const WINDOW: usize, const HAS_BOUND: bool>(
        &self,
        scan: &Scan<'_>,
        checkpoint: &mut [F128],
        suffix: &mut [F128; WINDOW],
        matrix: &mut [[F128Accumulator; WINDOW]],
    ) {
        fold_checkpoint(WINDOW, checkpoint, scan.fold_eq);
        let Ok(state): Result<&[F128; WINDOW], _> = (&checkpoint[..WINDOW]).try_into() else {
            return;
        };
        self.reverse::<HAS_BOUND>(scan, |address, delta, weight| {
            let cell = address & (WINDOW - 1);
            if delta != ZERO {
                for (acc, &w) in matrix[cell].iter_mut().zip(suffix.iter()) {
                    acc.fmadd(w, delta);
                }
            }
            if weight != ZERO {
                suffix[cell] += weight;
            }
        });
        for cell in 0..WINDOW {
            let w = suffix[cell];
            if w != ZERO {
                suffix[cell] = ZERO;
                let row = &mut matrix[cell];
                for (acc, &v) in row.iter_mut().zip(state.iter()) {
                    acc.fmadd(v, w);
                }
            }
        }
    }

    #[inline(never)]
    fn scan_tiled_16<const CELLS: usize, const HAS_BOUND: bool>(
        &self,
        scan: &Scan<'_>,
        checkpoint: &mut [F128],
        suffix: &mut [F128],
        matrix: &mut [[F128Accumulator; 16]],
    ) {
        fold_checkpoint(CELLS, checkpoint, scan.fold_eq);
        let Ok(state): Result<&[F128; CELLS], _> = (&checkpoint[..CELLS]).try_into() else {
            return;
        };
        let Ok(suffix): Result<&mut [F128; CELLS], _> = (&mut suffix[..CELLS]).try_into() else {
            return;
        };
        let mut touched = [0_u64; 128];
        let words = CELLS / 64;
        self.reverse::<HAS_BOUND>(scan, |address, delta, weight| {
            let cell = address & (CELLS - 1);
            let base = cell & !15;
            if delta != ZERO && (touched[cell >> 6] >> (base & 63)) & 0xffff != 0 {
                for (acc, &w) in matrix[cell & 15].iter_mut().zip(&suffix[base..base + 16]) {
                    acc.fmadd(w, delta);
                }
            }
            if weight != ZERO {
                suffix[cell] += weight;
                touched[cell >> 6] |= 1_u64 << (cell & 63);
            }
        });
        for (word, &bits) in touched[..words].iter().enumerate() {
            let mut mask_bits = bits;
            while mask_bits != 0 {
                let cell = word * 64 + mask_bits.trailing_zeros() as usize;
                mask_bits &= mask_bits - 1;
                let w = suffix[cell];
                suffix[cell] = ZERO;
                if w != ZERO {
                    let base = cell & !15;
                    let row = &mut matrix[cell & 15];
                    for (acc, &v) in row.iter_mut().zip(&state[base..base + 16]) {
                        acc.fmadd(v, w);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Block;
    use jolt_field::F128;

    // keep: (c) adjacent lanes coalesce until a read observes a nonzero change.
    #[test]
    fn final_phase_preserves_reads_after_writes() {
        let mut block = Block {
            entries: 8..16,
            increments: 2..6,
        };
        let mut addresses = [4, 5, 6, 7, 5, 8, 9, 10];
        let mut weights = [1, 2, 0, 0, 4, 0, 0, 8].map(F128::from_raw);
        let mut flags = [0, 0, 1, 1, 0, 1, 1, 0];
        let mut deltas = [1, 2, 4, 4].map(F128::from_raw);
        block.coalesce(2, &mut addresses, &mut weights, &mut flags, &mut deltas);
        assert_eq!(block.entries, 8..11);
        assert_eq!(block.increments, 2..3);
        assert_eq!(addresses[..3], [4, 5, 8]);
        assert_eq!(weights[..3], [3, 4, 8].map(F128::from_raw));
        assert_eq!(flags[..3], [1, 0, 0]);
        assert_eq!(deltas[0], F128::from_raw(3));
    }
}
