use binary_jolt_integer::SMALL_PRIMES;
use binary_jolt_transcript::LaneCursor;

use super::PrimeError;
use crate::bitz::plan::{BitzVersion, Schedule, WorkWeights, SQUEEZE_BYTES};

/// A new replay starts from the fixed reservation and the bound transcript cursor.
#[derive(Clone, Copy)]
pub(super) struct Meter {
    remaining: u128,
    initial: u128,
    sieve: u128,
    product: u128,
    permutation: u128,
    scale: u128,
    cursor: LaneCursor,
}

/// Upper bound on products charged for one strong test at this modulus width.
pub const fn strong_test_products(width: u32) -> u32 {
    // One lift, eight odd-power operations, width - 1 squarings and windows.
    8 + width + width.div_ceil(4)
}

impl Meter {
    pub(super) fn new(
        schedule: &Schedule,
        version: &BitzVersion,
        cursor: LaneCursor,
    ) -> Result<Self, PrimeError> {
        let fixed = schedule
            .work
            .checked_sub(schedule.sampler_work)
            .filter(|&fixed| fixed <= version.work_budget)
            .ok_or(PrimeError::WorkReservation)?;
        let WorkWeights {
            trial_division,
            fq,
            perm,
            h: _,
            exp: _,
        } = version.weights;
        let (sieve_den, fq_den, perm_den) = (
            u128::from(trial_division.den),
            u128::from(fq.den),
            u128::from(perm.den),
        );
        if sieve_den == 0 || fq_den == 0 || perm_den == 0 {
            return Err(PrimeError::WorkReservation);
        }
        let sieve_scale = fq_den * perm_den;
        let product_scale = sieve_den * perm_den;
        let permutation_scale = sieve_den * fq_den;
        let scale = permutation_scale
            .checked_mul(perm_den)
            .ok_or(PrimeError::WorkReservation)?;
        let initial = u128::from(version.work_budget - fixed)
            .checked_mul(scale)
            .ok_or(PrimeError::WorkReservation)?;
        let sieve = u128::from(trial_division.num)
            .checked_mul(sieve_scale)
            .and_then(|x| x.checked_mul(SMALL_PRIMES.len() as u128))
            .ok_or(PrimeError::WorkReservation)?;
        let product = u128::from(fq.num)
            .checked_mul(product_scale)
            .ok_or(PrimeError::WorkReservation)?;
        let permutation = u128::from(perm.num)
            .checked_mul(permutation_scale)
            .ok_or(PrimeError::WorkReservation)?;
        Ok(Self {
            remaining: initial,
            initial,
            sieve,
            product,
            permutation,
            scale,
            cursor,
        })
    }

    pub(super) fn sieve(&mut self) -> Result<(), PrimeError> {
        self.debit(self.sieve)
    }

    pub(super) fn strong_test(&mut self, width: u32) -> Result<(), PrimeError> {
        self.debit_units(self.product, u128::from(strong_test_products(width)))
    }

    pub(super) fn absorb(&mut self, bytes: usize) -> Result<(), PrimeError> {
        let permutations = self.cursor.absorb(bytes);
        self.debit_units(self.permutation, permutations as u128)
    }

    pub(super) fn squeeze(&mut self, bytes: usize) -> Result<(), PrimeError> {
        let permutations = self.cursor.squeeze(bytes);
        self.debit_units(self.permutation, permutations as u128)
    }

    pub(super) fn grind(&mut self) -> Result<(), PrimeError> {
        self.absorb(size_of::<u64>())?;
        self.squeeze(size_of::<u64>())
    }

    pub(super) fn raw_draw(&mut self) -> Result<(), PrimeError> {
        self.squeeze(SQUEEZE_BYTES as usize)
    }

    pub(super) fn spent(&self) -> (u128, u128) {
        (self.initial - self.remaining, self.scale)
    }

    fn debit_units(&mut self, weight: u128, count: u128) -> Result<(), PrimeError> {
        self.debit(
            weight
                .checked_mul(count)
                .ok_or(PrimeError::WorkBudgetExceeded)?,
        )
    }

    fn debit(&mut self, amount: u128) -> Result<(), PrimeError> {
        self.remaining = self
            .remaining
            .checked_sub(amount)
            .ok_or(PrimeError::WorkBudgetExceeded)?;
        Ok(())
    }
}
