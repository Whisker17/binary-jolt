//! Device grinds from a prepared Keccak predicate in the "WHIR open" region's
//! grind part.

#[cfg(any(test, feature = "cuda"))]
use std::ops::Range;

use binary_jolt_pcs::opening_search::GrindSite;
use binary_jolt_transcript::PreparedPow;

use super::{
    backend, geometry, refuse, run, ArenaLaunch, Failure, FoldedWhirError, WhirArena, WhirStream,
};
use crate::device::launch::blocks_for;
use crate::device::whir::nonce_search::{grind_cursor_bound, GRIND_BATCH, GRIND_BLOCKS};

#[cfg(feature = "cuda")]
use crate::device::encoding::{from_limbs, limbs};
#[cfg(any(test, feature = "cuda"))]
use crate::device::whir::nonce_search::GrindPlan;
#[cfg(feature = "cuda")]
use crate::device::DeviceTable;
#[cfg(feature = "cuda")]
use binary_jolt_verifier::grinding::GrindBits;
#[cfg(feature = "cuda")]
use jolt_field::F128;

/// The Keccak-f lanes of a prepared grind predicate (`cuda/whir/grind.cuh`).
pub(super) const GRIND_INPUT_WORDS: usize = 25;
/// Control words of a grind: the claim cursor, the least hit and the check count.
pub(super) const GRIND_CONTROL_WORDS: usize = 3;
/// The rate lanes the nonce may overwrite.
const GRIND_RATE_LANES: usize = 17;
/// The most difficulty bits the grind kernel's mask admits.
const GRIND_MAX_BITS: u32 = 25;

pub(crate) const GRIND_FIELDS: usize = (GRIND_INPUT_WORDS + GRIND_CONTROL_WORDS).div_ceil(2);

#[cfg(any(test, feature = "cuda"))]
fn suffix_plan(range: Range<u64>, mask: u64, nonce_word: usize) -> Result<GrindPlan, Failure> {
    GrindPlan::new(range, mask, nonce_word, GRIND_BATCH).map_err(geometry)
}

/// Searches a suffix of the public nonce domain in the caller's leased arena table.
#[cfg(feature = "cuda")]
pub(crate) fn search_suffix(
    workspace: &DeviceTable<F128>,
    snapshot: &PreparedPow,
    bits: GrindBits,
    first: u64,
) -> Result<(Option<u64>, u64), Failure> {
    let end = bits.nonce_bound();
    if first >= end {
        return Ok((None, 0));
    }
    if workspace.len() != GRIND_FIELDS {
        return refuse(FoldedWhirError::Geometry);
    }
    let mask = (1_u64 << bits.get()) - 1;
    let nonce_word = snapshot.nonce_word_index();
    let plan = suffix_plan(first..end, mask, nonce_word)?;
    let mut words = [0_u64; 2 * GRIND_FIELDS];
    words[..GRIND_INPUT_WORDS].copy_from_slice(snapshot.lanes());
    words[GRIND_INPUT_WORDS..].copy_from_slice(&plan.control_words());
    let mut fields = [F128::from_raw(0); GRIND_FIELDS];
    for (field, &words) in fields.iter_mut().zip(words.as_chunks::<2>().0) {
        *field = from_limbs(words);
    }
    let ctx = &workspace.ctx;
    ctx.write_host(workspace, &fields).map_err(backend)?;
    let launch = ArenaLaunch::Grind {
        predicate: 0,
        control: GRIND_INPUT_WORDS as u64 * 8,
        bound: end,
        mask,
        nonce_word: u32::try_from(nonce_word).map_err(geometry)?,
        blocks: plan.blocks().map_err(geometry)?,
    };
    let base = workspace.device().addr() as u64;
    ctx.launch(launch.name(), [workspace].into_iter(), |stream| {
        super::kernels::enqueue(base, &launch, stream)
    })
    .map_err(backend)?;
    let reply = workspace.to_host().map_err(backend)?;
    let [_, cursor] = limbs(reply[GRIND_FIELDS - 2]);
    let [minimum, checks] = limbs(reply[GRIND_FIELDS - 1]);
    plan.validate_reply([cursor, minimum, checks])
        .map_err(|_| backend(FoldedWhirError::GrindReply))
}

/// Grinds `site` from the prepared Keccak lanes in the "WHIR open" region's
/// grind part: one launch finds the least passing nonce in
/// `[0, bits.nonce_bound())`, and a 24-byte readback returns the control words.
pub(super) fn grind_on(
    stream: &dyn WhirStream,
    arena: &WhirArena,
    site: GrindSite,
    snapshot: &PreparedPow,
) -> Result<Option<u32>, Failure> {
    let bits = u32::from(site.bits.get());
    let nonce_word = snapshot.nonce_word_index();
    if bits == 0 || bits > GRIND_MAX_BITS || nonce_word >= GRIND_RATE_LANES {
        return refuse(FoldedWhirError::Geometry);
    }
    let end = site.bits.nonce_bound();
    let (predicate, control) = (
        arena.open_grind.offset,
        arena.open_grind.offset + GRIND_INPUT_WORDS as u64 * 8,
    );
    // Size the grid to expected work (`2 * 2^bits`) rather than the `128 * 2^bits`
    // exhaustion bound so medium-difficulty grinds avoid multi-wave launch overhead;
    // the search domain `bound = end` remains complete.
    let blocks = blocks_for(1_u64 << (bits + 1))
        .map_err(geometry)?
        .min(GRIND_BLOCKS);
    let launch = ArenaLaunch::Grind {
        predicate,
        control,
        bound: end,
        mask: (1 << bits) - 1,
        nonce_word: u32::try_from(nonce_word).map_err(geometry)?,
        blocks,
    };
    arena.admit(&[launch]).map_err(backend)?;
    let mut input = [0; GRIND_INPUT_WORDS + GRIND_CONTROL_WORDS];
    let (lanes, initial) = input.split_at_mut(GRIND_INPUT_WORDS);
    lanes.copy_from_slice(snapshot.lanes());
    initial.copy_from_slice(&[0, end, 0]);
    stream.upload(predicate, &input).map_err(backend)?;
    run(stream, &[launch])?;
    let mut reply = [0; GRIND_CONTROL_WORDS];
    stream.download(control, &mut reply).map_err(backend)?;
    let nonce = grind_reply(end, blocks, reply).map_err(backend)?;
    // `end <= 2^32`, so a hit below it fits.
    nonce.map(u32::try_from).transpose().map_err(geometry)
}

/// The least nonce of a grind over `[0, end)` from its control words, after the
/// consistency checks of `GrindPlan::validate_reply` (`src/whir/launch.rs`):
/// every nonce below the hit, or the whole range on a miss, was checked, and
/// the claim cursor stayed within what the grid's warps can claim.
pub(super) fn grind_reply(
    end: u64,
    blocks: u32,
    [cursor, minimum, checks]: [u64; GRIND_CONTROL_WORDS],
) -> Result<Option<u64>, FoldedWhirError> {
    let cursor_bound = grind_cursor_bound(0..end, blocks, GRIND_BATCH);
    if minimum > end
        || checks > end
        || cursor > cursor_bound
        || cursor < minimum
        || (minimum == end && checks != end)
        || (minimum < end && checks <= minimum)
    {
        return Err(FoldedWhirError::GrindReply);
    }
    Ok((minimum < end).then_some(minimum))
}

#[cfg(test)]
mod tests {
    use binary_jolt_verifier::grinding::GrindBits;

    use super::suffix_plan;

    // keep: (b) a one-nonce suffix accepts the CUDA cursor after all warps exit
    #[test]
    #[expect(clippy::unwrap_used, reason = "fixed valid suffix geometry")]
    fn single_nonce_suffix_accepts_exhausted_cursor() {
        let end = GrindBits::new(4).unwrap().nonce_bound();
        let first = end - 1;
        let plan = suffix_plan(first..end, 15, 12).unwrap();
        // One partial claim and eight empty claims each advance by 256.
        assert_eq!(plan.validate_reply([first + 2_304, end, 1]), Ok((None, 1)));
    }
}
