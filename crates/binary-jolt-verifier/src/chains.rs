//! End-aligned BitZ exponent and Keccak GKR layers.

use crate::{
    bitz::{
        exponent::{
            batch::{Batch, BatchLayer, ARITY},
            BitzError,
        },
        plan::Levels,
    },
    error::ProofDecodeError,
    stages::link::keccak::Routing,
    statement::FamilyDescriptor,
    sumcheck::degree_schedule,
};
use binary_jolt_arith::keccak::KeccakNative;
use binary_jolt_keccak::Shape;
use jolt_field::F128;
use jolt_sumcheck::{round_pow_bits, BatchMember, BatchPrelude, SumcheckError};
use jolt_transcript::FieldTranscript;

#[derive(Clone, Copy, Debug)]
pub struct Chains<'a> {
    bitz: Option<Batch<'a>>,
    keccak: Option<Shape>,
}

#[derive(Clone, Copy, Debug)]
pub struct Tick {
    pub bitz: Option<BatchLayer>,
    pub keccak: Option<usize>,
    keccak_rounds: usize,
}

impl<'a> Chains<'a> {
    pub fn new(bitz: Option<&'a Levels>, keccak: Option<Shape>) -> Self {
        Self {
            bitz: bitz.map(Batch::new),
            keccak,
        }
    }

    pub fn of_families(
        bitz: Option<&'a Levels>,
        families: &FamilyDescriptor,
    ) -> Result<Self, ProofDecodeError> {
        Ok(Self::new(bitz, families.keccak_native_shape()?))
    }

    pub(crate) fn of_exponents(
        bitz: Option<&'a Levels>,
        exponents: [Option<u8>; 2],
    ) -> Result<Self, ProofDecodeError> {
        let keccak = if exponents == [None, None] {
            None
        } else {
            let batch =
                KeccakNative::from_local_logs(exponents).ok_or(ProofDecodeError::ProofShape)?;
            Some(Routing::work_shape(batch)?)
        };
        Ok(Self::new(bitz, keccak))
    }

    pub fn ticks(self) -> impl Iterator<Item = Tick> + 'a {
        let bitz_count = self.bitz.map_or(0, |batch| batch.layers().len());
        let keccak_count = self.keccak.map_or(0, |shape| shape.depth());
        let keccak_rounds = self.keccak.map_or(0, |shape| shape.layer_rounds());
        let bitz = std::iter::repeat_n(None, keccak_count.saturating_sub(bitz_count))
            .chain(self.bitz.into_iter().flat_map(Batch::layers).map(Some));
        let keccak = std::iter::repeat_n(None, bitz_count.saturating_sub(keccak_count))
            .chain((0..keccak_count).map(Some));
        bitz.zip(keccak).map(move |(bitz, keccak)| Tick {
            bitz,
            keccak,
            keccak_rounds,
        })
    }

    pub fn has_shared_ticks(self) -> bool {
        self.keccak.is_some() && self.bitz.is_some_and(|batch| batch.layers().len() != 0)
    }

    pub fn ticked_keccak(self) -> u32 {
        self.ticks()
            .filter(|tick| tick.bitz.is_some())
            .filter_map(|tick| tick.keccak)
            .fold(0, |mask, layer| mask | (1 << layer))
    }

    pub fn keccak_shape(self) -> Option<Shape> {
        self.keccak
    }

    pub fn ticked_bitz(self) -> impl Iterator<Item = BatchLayer> + 'a {
        self.ticks()
            .filter(|tick| tick.keccak.is_some())
            .filter_map(|tick| tick.bitz)
    }

    pub(crate) fn first_ticked_bitz(self) -> Option<usize> {
        if !self.has_shared_ticks() {
            return None;
        }
        self.ticked_bitz().next().map(BatchLayer::index)
    }
}

impl Tick {
    pub fn keccak_rounds(self) -> usize {
        self.keccak.map_or(0, |_| self.keccak_rounds)
    }

    pub fn prelude(
        self,
        inputs: [F128; 2],
        coefficients: [F128; 2],
    ) -> Result<BatchPrelude<F128>, BitzError> {
        let bitz = self.bitz.ok_or(BitzError::PointShape)?;
        let rounds = [bitz.parent_vars(), self.keccak_rounds()];
        let schedule = degree_schedule(&self.shared_degrees().collect::<Vec<_>>())?;
        let members = inputs
            .into_iter()
            .zip(coefficients)
            .zip(rounds)
            .map(|((input_claim, coefficient), rounds)| BatchMember {
                input_claim,
                coefficient,
                windows: vec![(0, rounds)],
            })
            .collect();
        Ok(BatchPrelude::try_new_scheduled(members, schedule)?)
    }

    pub fn shared_degrees(self) -> impl ExactSizeIterator<Item = usize> {
        let bitz_rounds = self.bitz.map_or(0, BatchLayer::parent_vars);
        let rounds = if self.bitz.is_some() && self.keccak.is_some() {
            bitz_rounds.max(self.keccak_rounds)
        } else {
            0
        };
        (0..rounds).map(move |round| if round < bitz_rounds { ARITY + 1 } else { 3 })
    }

    pub fn shared_rounds<T: FieldTranscript<F128>>(
        self,
    ) -> impl ExactSizeIterator<Item = Result<(usize, u32), SumcheckError<F128>>> {
        self.shared_degrees()
            .map(|degree| Ok((degree, round_pow_bits::<F128, T>(degree)?)))
    }
}
