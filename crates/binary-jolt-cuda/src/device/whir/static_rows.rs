//! The image batch and the static opening read the same immutable table.

use std::sync::Arc;

use binary_jolt_arith::BitsRow;
use binary_jolt_pcs::commit::StaticProverState;
use binary_jolt_verifier::commitment::{Face, StaticGeometry};
use binary_jolt_verifier::whir::merkle::Digest;

use super::{
    lock, ArenaStream, FoldedWhirError, StaticKey, WhirStream, WhirWorkspace, STATIC_ROWS,
};
use crate::device::{telemetry, ArenaPlan, ProofContext};

#[derive(Debug)]
pub(super) enum StaticCache {
    Staged(StaticKey),
    Authenticated(StaticKey),
}

impl StaticCache {
    pub(super) fn stage(
        cache: &mut Option<Self>,
        stream: &dyn WhirStream,
        offset: u64,
        key: &StaticKey,
        rows: &[BitsRow],
    ) -> Result<(), FoldedWhirError> {
        match cache {
            Some(Self::Staged(held) | Self::Authenticated(held)) if held != key => {
                Err(FoldedWhirError::Binding)
            }
            Some(_) => Ok(()),
            None => {
                stream.upload(offset, rows.as_flattened())?;
                if stream.context().is_some() {
                    telemetry::static_rows_h2d(size_of_val(rows) as u64);
                }
                *cache = Some(Self::Staged(key.clone()));
                Ok(())
            }
        }
    }
}

#[derive(Debug)]
pub(crate) struct StaticRows {
    key: StaticKey,
    rows: Arc<Vec<BitsRow>>,
}

/// A read-only image span. The static row region is reserved for the full
/// lifetime of this context and only its compute stream reads the span.
pub(crate) struct ImageFace<'a> {
    ctx: &'a ProofContext,
    address: u64,
    words: usize,
}

impl ImageFace<'_> {
    pub(crate) fn address(&self, ctx: &ProofContext, words: usize) -> Option<u64> {
        (ctx.same_context(self.ctx) && words == self.words).then_some(self.address)
    }
}

impl StaticRows {
    pub(crate) fn new(
        geometry: StaticGeometry,
        rows: &Arc<Vec<BitsRow>>,
        state: &StaticProverState,
    ) -> Option<Self> {
        if geometry != state.geometry() || !std::ptr::eq(rows.as_slice(), state.rows()) {
            return None;
        }
        Some(Self {
            key: StaticKey {
                geometry,
                suite: state.hash_suite(),
                root: state.root(),
            },
            rows: Arc::clone(rows),
        })
    }

    pub(crate) fn image(&self) -> &[u64] {
        let start = self.key.geometry.face_offset(Face::Image);
        let words = 1 << self.key.geometry.log_image_words();
        &self.rows[start..].as_flattened()[..words]
    }

    pub(crate) fn borrow_image<'a>(
        &self,
        ctx: &'a ProofContext,
        digest: Digest,
    ) -> Result<Option<ImageFace<'a>>, FoldedWhirError> {
        let Some(start) = self.stage_image(
            &ArenaStream(ctx.clone()),
            &ctx.device().plan,
            ctx.whir_workspace(),
            digest,
        )?
        else {
            return Ok(None);
        };
        let image = self.image();
        let address = ctx.arena_address(start, size_of_val(image))?.addr() as u64;
        Ok(Some(ImageFace {
            ctx,
            address,
            words: image.len(),
        }))
    }

    pub(super) fn stage_image(
        &self,
        stream: &dyn WhirStream,
        plan: &ArenaPlan,
        workspace: &WhirWorkspace,
        digest: Digest,
    ) -> Result<Option<u64>, FoldedWhirError> {
        let Some(&(region, offset)) = plan
            .regions()
            .iter()
            .find(|(region, _)| region.name == STATIC_ROWS)
        else {
            return Ok(None);
        };
        if workspace
            .program
            .get()
            .is_some_and(|(bound, key)| *bound != digest || *key != self.key)
            || region.bytes < size_of_val(self.rows.as_slice()) as u64
        {
            return Err(FoldedWhirError::Binding);
        }
        StaticCache::stage(
            &mut lock(&workspace.static_cache),
            stream,
            offset,
            &self.key,
            &self.rows,
        )?;
        let face = self.key.geometry.face_offset(Face::Image);
        Ok(Some(offset + (face * size_of::<BitsRow>()) as u64))
    }
}
