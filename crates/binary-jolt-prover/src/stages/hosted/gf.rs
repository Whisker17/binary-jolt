//! Binary multiplication's degree-three product member, folded in record order.

use super::{HostedOutcome, HostedProver};
use crate::bitz::bridge::native::NativeColumns;
use crate::bitz::bridge::sources::ColumnValues;
use crate::bitz::front::shape;
use crate::error::BinaryJoltProverError;
use crate::family::FamilyWitness;
use crate::plane::BinaryJoltWitness;
use binary_jolt_arith::FamilyKind;
use binary_jolt_kernels::round::eq::{bind_eq, eq_round, split_eq};
use binary_jolt_kernels::round::{bind_pair, quadratic};
use binary_jolt_verifier::bitz::bridge::claims::SourceId;
use binary_jolt_verifier::bitz::bridge::gather::SourceIndex;
use binary_jolt_verifier::bitz::bridge::gf::{roles, sources};
use binary_jolt_verifier::bitz::bridge::reads::Read;
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::points;
use binary_jolt_verifier::stages::hosted::gf::{degrees, rounds, ProductEndpoint};
use binary_jolt_verifier::stages::hosted::HostedMember;
use binary_jolt_verifier::stages::link::binary::{gf::pack_h, shapes};
use binary_jolt_verifier::statement::CheckedInputs;
use jolt_field::{Zero, F128};
use jolt_poly::{GruenSplitEqPolynomial, UnivariatePoly};
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_verifier::VerifierError;
use std::array;

type Row = [F128; 4];

pub(crate) struct Forms {
    rows: Vec<Row>,
    pub(crate) rounds: usize,
}

pub(crate) struct TakeForms;

enum Word<'a> {
    Trace(&'a ColumnValues, u32),
    High(usize),
}

impl Word<'_> {
    fn packed(&self, cycle: usize, reflected: [u64; 3]) -> u128 {
        match self {
            Self::Trace(column, shift) => u128::from(column.word(cycle)) << shift,
            Self::High(index) => u128::from(reflected[*index]) << 64,
        }
    }
}

pub(crate) fn prepare(
    checked: &CheckedInputs<'_, impl BitsCommitmentScheme>,
    witness: Option<&BinaryJoltWitness>,
    family: Option<&FamilyWitness>,
) -> Result<Vec<(Forms, FamilyKind, NativeColumns)>, BinaryJoltProverError> {
    let records = checked.records().map_err(BinaryJoltVerifierError::from)?;
    let mut products = rounds(records).peekable();
    let Some(&(first, _)) = products.peek() else {
        return Ok(Vec::new());
    };
    let witness = witness.ok_or_else(shape)?;
    let tables = family.ok_or_else(shape)?.binary_tables();
    let shapes = shapes(checked.families()).map_err(BinaryJoltVerifierError::from)?;
    let catalogue = sources(first);
    let shared = NativeColumns::new(witness, checked.log_T(), catalogue, &[Read::Inc])?;
    let slots =
        SourceIndex::new(catalogue.iter().copied()).map_err(BinaryJoltVerifierError::from)?;
    let column = |source| {
        let index = slots.slot(source).map_err(BinaryJoltVerifierError::from)?;
        shared
            .sources
            .get(index)
            .filter(|c| c.source == source)
            .ok_or_else(shape)
    };
    let mut result = Vec::new();
    for (index, (kind, rounds)) in products.enumerate() {
        let geometry = shapes
            .get(index)
            .filter(|g| g.kind() == kind.code() && g.rounds() == rounds)
            .ok_or_else(shape)?;
        let table = tables.get(index).ok_or_else(shape)?;
        let pairs = if geometry.is_gf() {
            Some(
                column(SourceId::Rs1Hi)?
                    .values
                    .reflected()
                    .ok_or_else(shape)?
                    .0,
            )
        } else {
            None
        };
        let tiles = records.class_tiles(kind).map_err(|_| shape())?;
        let mut rows = Vec::with_capacity(tiles.live() as usize);
        let mut cycles = Vec::with_capacity(tiles.live() as usize);
        let word = |rank| table.word(rank).map_err(BinaryJoltVerifierError::from);
        for tile in tiles.tiles() {
            let roles = roles(tile.class_id).map_err(BinaryJoltVerifierError::from)?;
            let [a, b, p] = roles.map(|terms| {
                terms
                    .iter()
                    .map(|&(source, shift)| {
                        if let Some(index) = source.reflected([0, 1, 2]) {
                            Ok(Word::High(index))
                        } else {
                            column(source).map(|c| Word::Trace(&c.values, shift))
                        }
                    })
                    .collect::<Result<Vec<_>, _>>()
            });
            let roles = [a?, b?, p?];
            for rank in
                tile.global_start as usize..tile.global_start as usize + (1 << tile.log_size)
            {
                let cycle = table
                    .cycle(rank, geometry)
                    .map_err(BinaryJoltVerifierError::from)?;
                if cycle >= 1usize << checked.log_T() {
                    return Err(shape());
                }
                cycles.push(cycle);
                let reflected = pairs.map_or([0; 3], |p| p.row(cycle));
                let [a, b, p] = roles.each_ref().map(|terms| {
                    F128::from_raw(
                        terms
                            .iter()
                            .fold(0, |sum, word| sum ^ word.packed(cycle, reflected)),
                    )
                });
                let h = if geometry.is_gf() {
                    F128::from_raw(u128::from(word(rank)?) << 64)
                } else {
                    pack_h(tile.class_id, word(rank)?).map_err(BinaryJoltVerifierError::from)?
                };
                rows.push([a, b, p, h]);
            }
        }
        // Only Xgf128 writes an increment even outside the live tiles.
        if geometry.is_gf() {
            for rank in rows.len()..records.family_capacity(kind) as usize {
                let high = word(rank)?;
                if high != 0 {
                    rows.resize(rank, Row::default());
                    rows.push([
                        F128::zero(),
                        F128::zero(),
                        F128::zero(),
                        F128::from_raw(u128::from(high) << 64),
                    ]);
                }
            }
        }
        let native = NativeColumns {
            sources: sources(kind)
                .iter()
                .map(|&id| column(id).cloned())
                .collect::<Result<_, _>>()?,
            reads: shared.reads.clone(),
            record_cycles: cycles,
        };
        result.push((Forms { rows, rounds }, kind, native));
    }
    Ok(result)
}

pub(crate) fn endpoint(
    native: Vec<(FamilyKind, NativeColumns)>,
    outcomes: Vec<HostedOutcome>,
) -> Result<Vec<(ProductEndpoint, NativeColumns)>, BinaryJoltProverError> {
    if native.len() != outcomes.len() {
        return Err(shape());
    }
    native
        .into_iter()
        .zip(outcomes)
        .map(|((family, columns), result)| {
            Ok((
                ProductEndpoint {
                    family,
                    point: result.point,
                    values: result.output_claims.try_into().map_err(|_| shape())?,
                },
                columns,
            ))
        })
        .collect()
}

struct Product {
    rows: Vec<Row>,
    tau: Vec<F128>,
    equality: Option<GruenSplitEqPolynomial<F128>>,
    degrees: Vec<usize>,
}

impl Forms {
    pub(crate) fn member(
        self,
        tau: &[F128],
    ) -> Result<Box<dyn HostedProver>, BinaryJoltProverError> {
        if tau.len() != self.rounds {
            return Err(shape());
        }
        let equality = if tau.is_empty() {
            None
        } else {
            Some(split_eq(tau, None).map_err(|_| shape())?)
        };
        Ok(Box::new(Product {
            rows: self.rows,
            tau: tau.to_vec(),
            equality,
            degrees: degrees(self.rounds),
        }))
    }
}

impl Product {
    fn bind(&mut self, challenge: F128) -> Result<(), SumcheckError<F128>> {
        let equality = self
            .equality
            .as_mut()
            .ok_or_else(|| SumcheckError::backend(shape()))?;
        bind_eq(equality, challenge)?;
        let count = self.rows.len().div_ceil(2);
        for i in 0..count {
            let low = self.rows[2 * i];
            let high = self.rows.get(2 * i + 1).copied().unwrap_or_default();
            self.rows[i] = array::from_fn(|j| bind_pair(low[j], high[j], challenge));
        }
        self.rows.truncate(count);
        Ok(())
    }
}

impl ProveRounds<F128> for Product {
    fn num_rounds(&self) -> usize {
        self.degrees.len()
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        _round: usize,
        _previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        if let Some(challenge) = bind {
            self.bind(challenge)?;
        }
        let equality = self
            .equality
            .as_ref()
            .ok_or_else(|| SumcheckError::backend(shape()))?;
        let active = eq_round(equality)?;
        let coefficients = equality.par_fold_out_in_prefix(
            self.rows.len().div_ceil(2),
            || [F128::zero(); 3],
            |sum, pair, _, weight| {
                let [a, b, p, h] = self.rows[2 * pair];
                let [u, v, q, k] = self.rows.get(2 * pair + 1).copied().unwrap_or_default();
                let [constant, linear, quad] = quadratic([a, a + u], [b, b + v]);
                sum[0] += weight * (constant + p + h);
                sum[1] += weight * (linear + p + q + h + k);
                sum[2] += weight * quad;
            },
            |_, weight, sum| sum.map(|c| weight * c),
            |left, right| array::from_fn(|i| left[i] + right[i]),
        );
        Ok(active.gruen_mul(&coefficients))
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.bind(bind)
    }
}

pub struct OuterProduct<'a> {
    pub rows: &'a [[F128; 4]],
    pub tau: &'a [F128],
}

impl OuterProduct<'_> {
    #[cfg(feature = "test-utils")]
    pub fn fixture_member(&self) -> Result<Box<dyn HostedProver>, BinaryJoltProverError> {
        Forms {
            rows: self.rows.to_vec(),
            rounds: self.tau.len(),
        }
        .member(self.tau)
    }

    /// A device receipt must satisfy the same endpoint equation as the folded rows.
    pub fn check(&self, values: [F128; 4]) -> impl HostedMember + use<> {
        ProductCheck {
            tau: self.tau.to_vec(),
            degrees: degrees(self.tau.len()),
            values,
        }
    }
}

struct ProductCheck {
    tau: Vec<F128>,
    degrees: Vec<usize>,
    values: Row,
}

impl HostedMember for ProductCheck {
    fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    fn input_claim(&self) -> F128 {
        F128::zero()
    }

    fn absorbs_input(&self) -> bool {
        false
    }

    fn output_claims(&self) -> &[F128] {
        &self.values
    }

    fn expected_final_claim(&self, point: &[F128]) -> Result<F128, VerifierError> {
        let weight = points::eq(&self.tau, point).map_err(|error| {
            VerifierError::StageClaimSumcheckFailed {
                stage: "spartan.outer".to_owned(),
                reason: error.to_string(),
            }
        })?;
        let [a, b, p, h] = self.values;
        Ok(weight * (a * b + p + h))
    }
}

impl HostedProver for Product {
    fn outer_product(&self) -> Option<OuterProduct<'_>> {
        Some(OuterProduct {
            rows: &self.rows,
            tau: &self.tau,
        })
    }

    #[cfg(any(test, feature = "test-utils"))]
    fn cpu_kind(&self) -> Option<&'static str> {
        Some("GfProduct")
    }

    fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    fn input_claim(&self) -> F128 {
        F128::zero()
    }

    fn absorbs_input(&self) -> bool {
        false
    }

    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        Ok(self.rows.first().copied().unwrap_or_default().to_vec())
    }
}

// keep: (b) a CPU label cannot exempt a non-outer member from descriptor validation
#[cfg(test)]
#[test]
fn cpu_label_does_not_hide_missing_device_spec() {
    use super::device::testing::{inspect_hosted_members, observe};
    let product = Product {
        rows: vec![],
        tau: vec![],
        equality: None,
        degrees: vec![],
    };
    let ((), observed) = inspect_hosted_members(|| observe(false, [&product as &dyn HostedProver]));
    assert_eq!(observed.cpu, [("GfProduct", false)]);
    assert_eq!(observed.missing, 1);
    assert!(observed.specs.contains("missing"));
}
