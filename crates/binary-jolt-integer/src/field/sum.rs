//! Column sums for kernels that hold a [`ProofPrime`]: exact integer sums of
//! Montgomery forms, reduced once at the end.
//!
//! Both sums take [`LazyResidue`] operands, so lazy kernels feed them
//! without a final subtraction; a canonical [`Residue`] converts for free.
//! Each holds at most `2^62` terms, far above any table a kernel sums.

use super::{Brand, Columns, LazyResidue, ProofPrime, Residue};

/// `sum_i a_i * b_i` over residues.
#[derive(Clone, Copy, Debug, Default)]
pub struct ProductSum<'q> {
    columns: Columns,
    brand: Brand<'q>,
}

impl<'q> ProductSum<'q> {
    #[inline(always)]
    pub fn add(&mut self, a: impl Into<LazyResidue<'q>>, b: impl Into<LazyResidue<'q>>) {
        self.columns
            .add_product(a.into().montgomery(), b.into().montgomery());
    }

    pub fn merge(&mut self, other: Self) {
        self.columns.merge(other.columns);
    }

    pub fn reduce(self, fq: &ProofPrime<'q>) -> Residue<'q> {
        fq.reduce_products(self.columns.normalize())
    }
}

/// `sum_i a_i * n_i` over residues `a_i` and integers `n_i < 2^128`, where a
/// plain term has `n_i = 1`, a masked term `n_i` in `{0, 1}`, and a 64-bit
/// `n_i` costs half the limb products of a 128-bit one.
#[derive(Clone, Copy, Debug, Default)]
pub struct ResidueSum<'q> {
    columns: Columns,
    brand: Brand<'q>,
}

impl<'q> ResidueSum<'q> {
    #[inline(always)]
    pub fn add(&mut self, a: impl Into<LazyResidue<'q>>) {
        self.columns.add(a.into().montgomery());
    }

    /// Adds `a` when `bit` is set, without a branch.
    #[inline(always)]
    pub fn add_masked(&mut self, a: impl Into<LazyResidue<'q>>, bit: bool) {
        self.columns.add_masked(a.into().montgomery(), bit);
    }

    #[inline(always)]
    pub fn fmadd_u128(&mut self, a: impl Into<LazyResidue<'q>>, n: u128) {
        self.columns.add_product(a.into().montgomery(), n);
    }

    #[inline(always)]
    pub fn fmadd_u64(&mut self, a: impl Into<LazyResidue<'q>>, n: u64) {
        self.columns.add_product_u64(a.into().montgomery(), n);
    }

    pub fn merge(&mut self, other: Self) {
        self.columns.merge(other.columns);
    }

    pub fn reduce(self, fq: &ProofPrime<'q>) -> Residue<'q> {
        fq.reduce_scaled(self.columns.normalize())
    }
}
