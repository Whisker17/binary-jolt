//! Levels `1..` of a kept trace opening (`binary_jolt_pcs::levels`) in the
//! fold part of the "WHIR open" region, after level 0's fold leaves its
//! message and weight there. Each later level encodes the held message into
//! its codeword and tree, answers its samples from the message, gathers its
//! queried leaves from the kept codeword, induces the next weight and folds
//! the next level; nothing larger than a query reply leaves the device before
//! the last level's message.
//!
//! The plan places every codeword, tree, induction domain and fold target by
//! first fit over the fold part, keeping two objects apart only while both
//! live. Level `i`'s steps are: encode at `4i`, level `i - 1`'s query at
//! `4i + 1`, induction at `4i + 2` and folds at `4i + 3`, so its codeword and
//! tree live over `[4i, 4i + 5]`. The small tables of each step use the tables
//! part used earlier for the bridge. Admission reserves the complete chain.
//!
//! A committed join ([`join`]) continues the same chain: the trace's levels
//! up to its entrance, the joined oracle at the next level's steps, then the
//! tail's later levels.

use binary_jolt_pcs::backend::{OracleBinding, SampleTables};
use binary_jolt_pcs::levels::{LevelEncode, LevelInduction, LevelSamples};
use binary_jolt_pcs::ntt::Encoder;
use binary_jolt_pcs::query::{LevelZeroQueryCapacity, LevelZeroQueryRequest};
use binary_jolt_verifier::whir::merkle::Digest;
use jolt_field::F128;

mod join;
mod plan;

pub(in crate::device) use plan::OpeningPlan;
use plan::{JoinPlace, LevelPlace};

use super::fold::{read, record, DeviceFold, FoldPlace, ScalarFold};
use super::stream::QueryReads;
use super::{
    backend, geometry, refuse, run, ArenaLaunch, Bank, Failure, FoldedWhirError, Span, WhirArena,
    WhirStream, DIGEST_BYTES, OOD_SAMPLES,
};
use crate::device::encoding::limbs;
use crate::device::launch::blocks_for;
use crate::device::plan::align_up;
use crate::device::whir::layout::{merkle_bands, OracleLayout};

/// Low-table entries of a sample's split tables (`binary_jolt_pcs::sample`).
const SAMPLE_LOW_BITS: u32 = 8;

/// Where an encoding reads its message and writes its codeword, tree and
/// constants, with `leaf_words` words per leaf.
pub(super) struct EncodeAt {
    pub(super) message: u64,
    pub(super) codeword: u64,
    pub(super) tree: u64,
    pub(super) bases: u64,
    pub(super) leaf_words: u64,
}

/// Re-splits `passes` without adding passes when the final tiled pass fits the
/// SM120 shared-memory budget for fused NTT + Merkle leaf hashing (`<= 99 KiB`,
/// preferring `<= 48 KiB` for 2 blocks/SM such as L0's `(8, 8, 6)`).
fn fused_forward_passes(
    message_log: u32,
    lanes_log: u32,
    leaf_words: u64,
    passes: &[(u32, u32)],
) -> Option<Vec<(u32, u32)>> {
    if leaf_words != (2_u64 << lanes_log) || passes.is_empty() {
        return None;
    }
    let candidates: &[u32] = match lanes_log {
        5 => &[6, 5, 7],
        4 => &[7, 6, 5, 8],
        3 => &[8, 7, 6, 5],
        _ => return None,
    };
    let pass_count = passes.len() as u32;
    if pass_count == 1 {
        return candidates
            .contains(&message_log)
            .then(|| vec![(message_log - 1, message_log)]);
    }
    let max_tile = passes
        .iter()
        .map(|&(_, count)| count)
        .max()
        .unwrap_or(0)
        .clamp(8, 9);
    let earlier = pass_count - 1;
    for &last in candidates {
        if message_log <= last {
            continue;
        }
        let remaining = message_log - last;
        if remaining < earlier * 5 || remaining > earlier * max_tile {
            continue;
        }
        let (short, long) = (remaining / earlier, remaining % earlier);
        let mut planned = Vec::with_capacity(passes.len());
        let mut top = message_log;
        for pass in 0..earlier {
            let count = short + u32::from(pass < long);
            planned.push((top - 1, count));
            top -= count;
        }
        planned.push((last - 1, last));
        return Some(planned);
    }
    None
}

/// The transform passes from the message into the codeword, then the tree.
pub(super) fn encode_launches(
    layout: &OracleLayout,
    at: &EncodeAt,
    passes: impl Iterator<Item = (u32, u32)>,
) -> Result<Vec<ArenaLaunch>, FoldedWhirError> {
    let geometry = |_| FoldedWhirError::Geometry;
    let (message_log, code_log, lanes_log) = layout.logs();
    let code_len = layout.code_len().map_err(geometry)?;
    let message_len = layout.message_len().map_err(geometry)?;
    let leaves = layout.leaves().map_err(geometry)?;
    let suite = layout.hash_suite();
    let passes: Vec<(u32, u32)> = passes.collect();
    let mut launches = Vec::new();
    if let Some(planned) = fused_forward_passes(message_log, lanes_log, at.leaf_words, &passes) {
        let Some((&(high, count), prefix)) = planned.split_last() else {
            return Err(FoldedWhirError::Geometry);
        };
        for &(high, count) in prefix {
            let first = high + 1 == message_log;
            launches.push(ArenaLaunch::Transform {
                codeword: at.codeword,
                bases: at.bases,
                message: if first { at.message } else { at.codeword },
                message_len: if first { message_len } else { code_len },
                code_len,
                bases_len: layout.bases_len(),
                code_log,
                lanes_log,
                high,
                count,
                blocks: blocks_for(code_len >> count).map_err(geometry)?,
            });
        }
        let first = high + 1 == message_log;
        launches.push(ArenaLaunch::TransformMerkle {
            codeword: at.codeword,
            bases: at.bases,
            message: if first { at.message } else { at.codeword },
            nodes: at.tree,
            message_len: if first { message_len } else { code_len },
            code_len,
            bases_len: layout.bases_len(),
            leaves,
            code_log,
            lanes_log,
            high,
            count,
            blocks: blocks_for(code_len >> count).map_err(geometry)?,
            suite,
        });
    } else {
        for (high, count) in passes {
            let first = high + 1 == message_log;
            launches.push(ArenaLaunch::Transform {
                codeword: at.codeword,
                bases: at.bases,
                message: if first { at.message } else { at.codeword },
                message_len: if first { message_len } else { code_len },
                code_len,
                bases_len: layout.bases_len(),
                code_log,
                lanes_log,
                high,
                count,
                blocks: blocks_for(code_len >> count).map_err(geometry)?,
            });
        }
        launches.push(ArenaLaunch::MerkleBottom {
            codeword: at.codeword,
            nodes: at.tree,
            leaves,
            leaf_words: at.leaf_words,
            blocks: blocks_for(leaves.div_ceil(2)).map_err(geometry)?,
            suite,
        });
    }
    for children in merkle_bands(leaves) {
        launches.push(ArenaLaunch::MerkleBand {
            nodes: at.tree,
            nodes_len: 2 * leaves - 1,
            children,
            blocks: blocks_for((children / 4).max(1)).map_err(geometry)?,
            suite,
        });
    }
    Ok(launches)
}

/// Kept levels place their oracles, messages and domains in the fold part
/// and their tables in the tables part.
fn kept_bank(bank: Bank) -> Bank {
    match bank {
        Bank::Rows | Bank::Codeword | Bank::Tree => Bank::OpenFold,
        Bank::Scratch => Bank::OpenTables,
        other => other,
    }
}

/// Sample answers read a kept message and keep their tables in the tables part.
fn sample_bank(bank: Bank) -> Bank {
    match bank {
        Bank::Rows => Bank::OpenFold,
        Bank::Codeword => Bank::OpenTables,
        other => other,
    }
}

/// Consecutive aligned ranges of a span.
struct Bump {
    at: u64,
    span: Span,
}

impl Bump {
    fn new(span: Span) -> Self {
        Self {
            at: span.offset,
            span,
        }
    }

    fn take(&mut self, bytes: u64) -> Result<u64, FoldedWhirError> {
        let at = align_up(self.at).ok_or(FoldedWhirError::Geometry)?;
        if !self.span.holds(at, bytes) {
            return Err(FoldedWhirError::Outside { offset: at, bytes });
        }
        self.at = at + bytes;
        Ok(at)
    }
}

/// Entries of one sample's low and high tables over `2^log_len` values.
fn sample_entries(log_len: u32) -> u64 {
    let low = log_len.min(SAMPLE_LOW_BITS);
    (1 << low) + (1 << (log_len - low))
}

/// The tables part of a sample answer over `len` values: the tables, the
/// per-block partials and the answers, with the launch's block count.
pub(super) fn sample_parts(tables: Span, len: u64) -> Result<([u64; 3], u32), FoldedWhirError> {
    let blocks = blocks_for(len).map_err(|_| FoldedWhirError::Geometry)?;
    let samples = OOD_SAMPLES as u64 * 16;
    let mut bump = Bump::new(tables);
    let parts = [
        bump.take(sample_entries(len.ilog2()) * samples)?,
        bump.take(u64::from(blocks) * samples)?,
        bump.take(samples)?,
    ];
    Ok((parts, blocks))
}

/// The tables part of an induction: positions, coefficients, the one-lane
/// constants and the sample tables.
fn induction_parts(
    bump: &mut Bump,
    queries: u64,
    bases_len: u64,
    sample_values: u64,
) -> Result<[u64; 4], FoldedWhirError> {
    Ok([
        bump.take(queries * 8)?,
        bump.take(queries * 16)?,
        bump.take(bases_len * 16)?,
        bump.take(sample_values * 16)?,
    ])
}

/// The retained codeword and tree of a level that can gather its queried leaves.
pub(super) struct StoredOracle {
    pub(super) leaves: u64,
    pub(super) leaf_words: u64,
    pub(super) codeword: u64,
    pub(super) tree: u64,
    pub(super) capacity: LevelZeroQueryCapacity,
}

impl StoredOracle {
    pub(super) fn gather(
        &self,
        stream: &dyn WhirStream,
        arena: &WhirArena,
        request: &LevelZeroQueryRequest,
        bank: fn(Bank) -> Bank,
    ) -> Result<QueryReads, Failure> {
        let (queries, siblings) = (request.queries(), request.siblings());
        let indices = request.indices();
        let (leaves, leaf_words) = (self.leaves, self.leaf_words);
        let nodes = 2 * leaves - 1;
        let (positions, digests) = indices.split_at(queries.min(indices.len()));
        if queries == 0
            || queries > self.capacity.queries()
            || siblings > self.capacity.siblings()
            || indices.len() != queries + siblings
            || request.leaf_words() as u64 != leaf_words
            || request.output_words() != queries * leaf_words as usize + siblings * 4
            || positions.iter().any(|&position| position >= leaves)
            || digests.iter().any(|&node| node >= nodes)
        {
            return refuse(FoldedWhirError::Bounds);
        }
        let query_words = queries as u64 * leaf_words;
        let sibling_words = siblings as u64 * 4;
        let launches = [ArenaLaunch::GatherOracle {
            codeword: self.codeword,
            code_words: leaves * leaf_words,
            tree: self.tree,
            nodes,
            indices: arena.open_indices.offset,
            leaf_output: arena.groups.offset,
            digest_output: arena.open_digests.offset,
            queries: queries as u64,
            siblings: siblings as u64,
            leaf_words: leaf_words as u32,
            blocks: blocks_for(query_words.max(sibling_words)).map_err(geometry)?,
        }];
        arena.admit_in(&launches, bank).map_err(backend)?;
        stream
            .upload(arena.open_indices.offset, indices)
            .map_err(backend)?;
        run(stream, &launches)?;
        Ok(QueryReads([
            (arena.groups.offset, query_words as usize),
            (arena.open_digests.offset, sibling_words as usize),
        ]))
    }
}

/// Levels `1..` of an opening, kept in the fold part, and the binding of
/// each level's encoded oracle. Level `i` of the chain is `places[i - 1]`.
pub(super) struct KeptLevels {
    places: Vec<LevelPlace>,
    oracles: Vec<Option<OracleBinding>>,
    /// The chain level of the current opening's level 0: zero, or the joined
    /// level once a join encodes it.
    first: usize,
    join: Option<JoinPlace>,
    entrance: Option<[Span; 2]>,
    /// The chain level whose rounds run, or ran last.
    level: usize,
}

impl KeptLevels {
    pub(super) fn entrance(&self) -> Option<[Span; 2]> {
        self.entrance.filter(|_| self.level == self.places.len())
    }

    /// The chain level of the current opening's level `index`.
    fn chain(&self, index: usize) -> usize {
        self.first + index
    }

    fn place_at(&self, chain: usize) -> Result<&LevelPlace, Failure> {
        match chain.checked_sub(1).and_then(|at| self.places.get(at)) {
            Some(place) => Ok(place),
            None => refuse(FoldedWhirError::Geometry),
        }
    }

    fn place(&self, index: usize) -> Result<&LevelPlace, Failure> {
        self.place_at(self.chain(index))
    }

    /// Whether chain level `level` is kept, other than the last.
    pub(super) fn keeps(&self, level: usize) -> bool {
        level < self.places.len() || (level == self.places.len() && self.entrance.is_some())
    }

    /// The chain level whose rounds run.
    pub(super) fn level(&self) -> usize {
        self.level
    }

    /// Encodes the held message as level `request.index()`'s oracle.
    pub(super) fn encode(
        &mut self,
        stream: &dyn WhirStream,
        arena: &WhirArena,
        request: &LevelEncode<'_>,
    ) -> Result<Digest, Failure> {
        let chain = self.chain(request.index());
        self.encode_at(
            stream,
            arena,
            (chain, request.oracle_binding(), request.encoder()),
            request.bases(),
            &[],
        )
    }

    /// Runs `before`, then encodes chain level `chain`'s message with
    /// `encoder` and binds the oracle.
    fn encode_at(
        &mut self,
        stream: &dyn WhirStream,
        arena: &WhirArena,
        (chain, binding, encoder): (usize, &OracleBinding, &Encoder<'_>),
        bases: &[F128],
        before: &[ArenaLaunch],
    ) -> Result<Digest, Failure> {
        let place = self.place_at(chain)?.clone();
        let layout = OracleLayout::from_encoder(encoder).map_err(geometry)?;
        let (message_log, code_log, lanes_log) = layout.logs();
        if (message_log, code_log, u64::from(lanes_log)) != (place.c, place.d, place.rounds as u64)
            || bases.len() as u64 != layout.bases_len()
            || self.oracles[chain - 1].is_some()
        {
            return refuse(FoldedWhirError::Geometry);
        }
        let at_bases = Bump::new(arena.banks.tables)
            .take(layout.bases_len() * 16)
            .map_err(backend)?;
        let at = EncodeAt {
            message: place.message,
            codeword: place.codeword,
            tree: place.tree,
            bases: at_bases,
            leaf_words: place.leaf_words(),
        };
        let mut launches = before.to_vec();
        launches.extend(
            encode_launches(&layout, &at, layout.opening_forward_passes()).map_err(backend)?,
        );
        arena.admit_in(&launches, kept_bank).map_err(backend)?;
        stream.upload(at_bases, &words(bases)).map_err(backend)?;
        run(stream, &launches)?;
        let mut root = [0; 4];
        let nodes = 2 * place.leaves() - 1;
        stream
            .download(place.tree + (nodes - 1) * DIGEST_BYTES, &mut root)
            .map_err(backend)?;
        let mut digest: Digest = [0; 32];
        for (bytes, word) in digest.as_chunks_mut::<8>().0.iter_mut().zip(root) {
            *bytes = word.to_le_bytes();
        }
        self.oracles[chain - 1] = Some(binding.clone());
        Ok(digest)
    }

    /// The held message's answers at the request's points.
    pub(super) fn samples(
        &self,
        stream: &dyn WhirStream,
        arena: &WhirArena,
        request: &LevelSamples,
    ) -> Result<Vec<F128>, Failure> {
        let place = self.place(request.index())?;
        let tables = request.tables();
        let len = place.message_len();
        if tables.count() != OOD_SAMPLES || tables.len() as u64 != len {
            return refuse(FoldedWhirError::Geometry);
        }
        let ([at, partials, answers], blocks) =
            sample_parts(arena.banks.tables, len).map_err(backend)?;
        let launches = [
            ArenaLaunch::Samples {
                message: place.message,
                tables: at,
                partials,
                len,
                low_len: tables.low_len() as u64,
                high_len: tables.high_len() as u64,
                blocks,
            },
            ArenaLaunch::Reduce {
                partials,
                answers,
                len: u64::from(blocks),
            },
        ];
        arena.admit_in(&launches, sample_bank).map_err(backend)?;
        stream
            .upload(at, &words(tables.values()))
            .map_err(backend)?;
        run(stream, &launches)?;
        read(stream, answers, OOD_SAMPLES)
    }

    /// The leaves and sibling digests of a query on a kept oracle, or `None`
    /// when the request names no kept oracle.
    pub(super) fn gather(
        &self,
        stream: &dyn WhirStream,
        arena: &WhirArena,
        request: &LevelZeroQueryRequest,
    ) -> Option<Result<QueryReads, Failure>> {
        let index = self
            .oracles
            .iter()
            .position(|oracle| oracle.as_ref().is_some_and(|oracle| request.is_for(oracle)))?;
        let place = &self.places[index];
        Some(
            StoredOracle {
                leaves: place.leaves(),
                leaf_words: place.leaf_words(),
                codeword: place.codeword,
                tree: place.tree,
                capacity: place.capacity,
            }
            .gather(stream, arena, request, kept_bank),
        )
    }

    /// Induces level `request.index()`'s weight and starts its fold.
    pub(super) fn begin(
        &mut self,
        stream: &dyn WhirStream,
        arena: &WhirArena,
        request: &LevelInduction,
    ) -> Result<(DeviceFold, [F128; 4]), Failure> {
        let (fold, launches) = self.prepare(stream, arena, request)?;
        run(stream, &launches)?;
        Ok((fold, record(stream, &arena.banks)?))
    }

    pub(super) fn prepare(
        &mut self,
        stream: &dyn WhirStream,
        arena: &WhirArena,
        request: &LevelInduction,
    ) -> Result<(DeviceFold, Vec<ArenaLaunch>), Failure> {
        let (place, launches) = self.induce(stream, arena, request)?;
        prepare_fold(stream, arena, &place, &launches)
    }

    pub(super) fn prepare_scalar(
        &mut self,
        stream: &dyn WhirStream,
        arena: &WhirArena,
        request: &LevelInduction,
    ) -> Result<(ScalarFold, Vec<ArenaLaunch>), Failure> {
        let (place, launches) = self.induce(stream, arena, request)?;
        scalar_fold(arena, &place, launches)
    }

    fn induce(
        &mut self,
        stream: &dyn WhirStream,
        arena: &WhirArena,
        request: &LevelInduction,
    ) -> Result<(LevelPlace, Vec<ArenaLaunch>), Failure> {
        let chain = self.chain(request.index());
        let place = self.place_at(chain)?.clone();
        let samples = request.samples();
        let len = place.message_len();
        let induced = Induced {
            scale: None,
            positions: request.positions(),
            coefficients: request.coefficients(),
            bases: request.bases(),
            code_log: request.code_log(),
            message_log: request.message_log(),
        };
        if chain != self.level + 1
            || request.fold_log() != place.c as usize
            || request.rounds() != place.rounds
            || induced.code_log != place.domain_log as usize
            || induced.message_log != len.ilog2() as usize
        {
            return refuse(FoldedWhirError::Geometry);
        }
        let mut tables = Bump::new(arena.banks.tables);
        let (mut launches, at_samples) =
            induced.launches(stream, &mut tables, &place, place.weight, samples.values())?;
        launches.extend(sample_weight(at_samples, samples, (place.weight, len))?);
        self.level = chain;
        Ok((place, launches))
    }
}

/// An induction's sparse one-lane positions and coefficients over
/// `2^code_log` entries, transposed into `2^message_log` weight values.
struct Induced<'r> {
    scale: Option<[u64; 2]>,
    positions: &'r [u64],
    coefficients: &'r [F128],
    bases: &'r [F128],
    code_log: usize,
    message_log: usize,
}

impl Induced<'_> {
    /// Uploads the induction's tables and `samples`' values, and returns the
    /// launches that zero `place`'s domain, scatter and transpose into it
    /// and merge it into `weight`, with where the sample tables went.
    fn launches(
        &self,
        stream: &dyn WhirStream,
        tables: &mut Bump,
        place: &LevelPlace,
        weight: u64,
        samples: &[F128],
    ) -> Result<(Vec<ArenaLaunch>, u64), Failure> {
        let code_log = u32::try_from(self.code_log).map_err(geometry)?;
        let message_log = u32::try_from(self.message_log).map_err(geometry)?;
        let positions = self.positions;
        if code_log > place.domain_log
            || code_log <= message_log
            || positions.len() != self.coefficients.len()
            || positions.windows(2).any(|pair| pair[0] >= pair[1])
            || positions.last().is_some_and(|&last| last >> code_log != 0)
        {
            return refuse(FoldedWhirError::Geometry);
        }
        let bases_len = OracleLayout::basis_offset(code_log, message_log);
        if self.bases.len() as u64 != bases_len {
            return refuse(FoldedWhirError::Geometry);
        }
        let [at_positions, at_coefficients, at_bases, at_samples] = induction_parts(
            tables,
            positions.len() as u64,
            bases_len,
            samples.len() as u64,
        )
        .map_err(backend)?;
        let domain_len = 1_u64 << code_log;
        let mut launches = vec![ArenaLaunch::Zero {
            domain: place.domain,
            domain_len,
            blocks: blocks_for(domain_len).map_err(geometry)?,
        }];
        if !positions.is_empty() {
            for (pass, (high, count)) in OracleLayout::transpose_passes(message_log).enumerate() {
                launches.push(if pass == 0 {
                    ArenaLaunch::Scatter {
                        domain: place.domain,
                        positions: at_positions,
                        coefficients: at_coefficients,
                        bases: at_bases,
                        domain_len,
                        count: positions.len() as u64,
                        bases_len,
                        code_log,
                        layers: count,
                        blocks: blocks_for(positions.len() as u64).map_err(geometry)?,
                    }
                } else {
                    ArenaLaunch::Transpose {
                        domain: place.domain,
                        bases: at_bases,
                        domain_len,
                        bases_len,
                        code_log,
                        high,
                        count,
                        blocks: blocks_for(domain_len >> count).map_err(geometry)?,
                    }
                });
            }
        }
        if !positions.is_empty() || self.scale.is_some() {
            let message_len = 1_u64 << message_log;
            launches.push(ArenaLaunch::Merge {
                scale: self.scale,
                domain: place.domain,
                weight,
                domain_len,
                message_len,
                blocks: blocks_for(message_len).map_err(geometry)?,
            });
        }
        for (at, values) in [
            (at_coefficients, self.coefficients),
            (at_bases, self.bases),
            (at_samples, samples),
        ] {
            if !values.is_empty() {
                stream.upload(at, &words(values)).map_err(backend)?;
            }
        }
        if !positions.is_empty() {
            stream.upload(at_positions, positions).map_err(backend)?;
        }
        Ok((launches, at_samples))
    }
}

/// The launch that adds `samples`' weights, uploaded at `tables`, to the
/// `len` values at `weight`, if there are samples.
fn sample_weight(
    tables: u64,
    samples: &SampleTables,
    (weight, len): (u64, u64),
) -> Result<Option<ArenaLaunch>, Failure> {
    if samples.is_empty() {
        return Ok(None);
    }
    if samples.len() as u64 != len {
        return refuse(FoldedWhirError::Geometry);
    }
    Ok(Some(ArenaLaunch::SampleWeight {
        tables,
        weight,
        len,
        sample_low: samples.low_len() as u64,
        sample_high: samples.high_len() as u64,
        samples: u32::try_from(samples.count()).map_err(geometry)?,
        blocks: blocks_for(len).map_err(geometry)?,
    }))
}

/// Prepares `place`'s first round from its message and weight.
fn scalar_fold(
    arena: &WhirArena,
    place: &LevelPlace,
    before: Vec<ArenaLaunch>,
) -> Result<(ScalarFold, Vec<ArenaLaunch>), Failure> {
    arena.admit_in(&before, kept_bank).map_err(backend)?;
    let fold = ScalarFold::new(
        FoldPlace {
            first: (place.message, place.weight),
            from_rows: false,
            targets: place.targets,
        },
        place.message_len(),
        place.rounds,
    )?;
    Ok((fold, before))
}

fn prepare_fold(
    stream: &dyn WhirStream,
    arena: &WhirArena,
    place: &LevelPlace,
    before: &[ArenaLaunch],
) -> Result<(DeviceFold, Vec<ArenaLaunch>), Failure> {
    let fold_place = FoldPlace {
        first: (place.message, place.weight),
        from_rows: false,
        targets: place.targets,
    };
    DeviceFold::prepare(stream, arena, fold_place, (place.rounds, place.c), before)
}

fn words(values: &[F128]) -> Vec<u64> {
    values.iter().flat_map(|&value| limbs(value)).collect()
}
