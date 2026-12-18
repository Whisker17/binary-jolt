//! A committed join kept in the fold part: the trace's levels `1..=e`, the
//! joined oracle at chain level `e + 1` and the tail's later levels at
//! `e + 2..`. The two entrance vectors remain in their source arenas until
//! the join interleaves them. Both inductions reuse one transpose domain.

use binary_jolt_pcs::levels::{JoinEncode, JoinTail};
use binary_jolt_verifier::whir::merkle::Digest;

use super::{
    kept_bank, prepare_fold, sample_weight, scalar_fold, Bump, Induced, JoinPlace, KeptLevels,
    LevelPlace, ScalarFold,
};
use crate::device::encoding::limbs;
use crate::device::launch::blocks_for;
use crate::device::telemetry;
use crate::device::whir::{
    backend, geometry, refuse, ArenaLaunch, Bank, DeviceFold, Failure, FoldedWhirError, WhirArena,
    WhirStream,
};

impl JoinPlace {
    /// Interleaves the held `trace` values with the held `statics` into
    /// the joined `target` of `half` value pairs.
    fn interleave(
        &self,
        source: Bank,
        target: u64,
        (trace, statics): (u64, u64),
        half: u64,
    ) -> Result<ArenaLaunch, Failure> {
        Ok(ArenaLaunch::Interleave {
            source,
            target,
            even: trace,
            odd: statics,
            even_len: 1 << self.held_log,
            odd_len: 1 << self.static_log,
            half,
            blocks: blocks_for(half).map_err(geometry)?,
        })
    }
}

impl KeptLevels {
    pub(in crate::device::whir) fn induces_static_join(&self) -> bool {
        self.join.is_some()
    }

    /// Interleaves the held trace entrance message with the held static
    /// one, encodes the joined oracle and makes it the tail's level 0.
    pub(in crate::device::whir) fn encode_join(
        &mut self,
        stream: &dyn WhirStream,
        arena: &WhirArena,
        request: &JoinEncode<'_>,
    ) -> Result<Digest, Failure> {
        let Some(join) = self.join.clone() else {
            return refuse(FoldedWhirError::Binding);
        };
        let place = self.place_at(join.level)?;
        let [message, _] = arena.checked_entrance(request.static_binding(), join.static_log)?;
        if self.first != 0 || self.level + 1 != join.level {
            return refuse(FoldedWhirError::Geometry);
        }
        let interleave = join.interleave(
            Bank::StaticMessage,
            place.message,
            (join.held.0, message.offset),
            place.message_len() / 2,
        )?;
        arena
            .admit_in(std::slice::from_ref(&interleave), kept_bank)
            .map_err(backend)?;
        let root = self.encode_at(
            stream,
            arena,
            (join.level, request.oracle_binding(), request.encoder()),
            request.bases(),
            &[interleave],
        )?;
        if stream.context().is_some() {
            telemetry::whir_interleaves(1);
        }
        self.first = join.level;
        Ok(root)
    }

    /// Adds the trace source's induction to the held trace entrance weight,
    /// induces any remaining static weight, interleaves the weights, adds
    /// the join samples' weights, then starts the tail's level-0 fold.
    pub(in crate::device::whir) fn prepare_join(
        &mut self,
        stream: &dyn WhirStream,
        arena: &WhirArena,
        request: &JoinTail,
    ) -> Result<(DeviceFold, Vec<ArenaLaunch>), Failure> {
        let (place, launches) = self.induce_join(stream, arena, request)?;
        prepare_fold(stream, arena, &place, &launches)
    }

    pub(in crate::device::whir) fn prepare_scalar_join(
        &mut self,
        stream: &dyn WhirStream,
        arena: &WhirArena,
        request: &JoinTail,
    ) -> Result<(ScalarFold, Vec<ArenaLaunch>), Failure> {
        let (place, launches) = self.induce_join(stream, arena, request)?;
        scalar_fold(arena, &place, launches)
    }

    fn induce_join(
        &mut self,
        stream: &dyn WhirStream,
        arena: &WhirArena,
        request: &JoinTail,
    ) -> Result<(LevelPlace, Vec<ArenaLaunch>), Failure> {
        let Some(join) = self.join.clone() else {
            return refuse(FoldedWhirError::Binding);
        };
        let place = self.place_at(join.level)?.clone();
        let len = place.message_len();
        let [_, weight] = arena.checked_entrance(request.static_binding(), join.static_log)?;
        let samples = request.samples();
        let induced = Induced {
            scale: None,
            positions: request.positions(),
            coefficients: request.coefficients(),
            bases: request.bases(),
            code_log: request.code_log(),
            message_log: request.message_log(),
        };
        if self.first != join.level
            || self.level + 1 != join.level
            || self.oracles[join.level - 1].is_none()
            || request.fold_log() != place.c as usize
            || request.rounds() != place.rounds
            || induced.code_log != join.trace_domain as usize
            || induced.message_log != join.held_log as usize
        {
            return refuse(FoldedWhirError::Geometry);
        }
        let mut tables = Bump::new(arena.banks.tables);
        let (mut launches, at_samples) =
            induced.launches(stream, &mut tables, &place, join.held.1, samples.values())?;
        let Some(request) = request.static_induction() else {
            return refuse(FoldedWhirError::Geometry);
        };
        let (code_log, queries) = join.static_induction;
        if request.code_log() != code_log as usize
            || request.message_log() != join.static_log as usize
            || request.positions().len() as u64 > queries
        {
            return refuse(FoldedWhirError::Geometry);
        }
        let induced = Induced {
            scale: Some(limbs(request.scale())),
            positions: request.positions(),
            coefficients: request.coefficients(),
            bases: request.bases(),
            code_log: request.code_log(),
            message_log: request.message_log(),
        };
        // Trace merge consumes the shared domain before static zeroing.
        let (extra, _) = induced.launches(stream, &mut tables, &place, weight.offset, &[])?;
        launches.extend(extra);
        launches.push(join.interleave(
            Bank::StaticWeight,
            place.weight,
            (join.held.1, weight.offset),
            len / 2,
        )?);
        launches.extend(sample_weight(at_samples, samples, (place.weight, len))?);
        arena.admit_in(&launches, kept_bank).map_err(backend)?;
        self.level = join.level;
        Ok((place, launches))
    }
}
