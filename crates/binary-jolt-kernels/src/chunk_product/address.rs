use super::validation::{check_address_points, checked_len};
use super::{
    combined_weight, ChunkProductCore, ChunkProductError, ChunkWeight, ChunkWeightTerm,
    MAX_RAM_CHUNKS, ONE, ZERO,
};
use crate::link::{ProductTerm, RecordKernel, SharedColumnTable, SharedRecordTable};
use crate::round::eq::eq_table;
use crate::source::PresentGroup;
use jolt_field::F128;
use jolt_kernel_algorithms::lazy_ra::RetainedMemoryPolicy;
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, SumcheckError};

/// Read-address cycle products over the canonical layout's chunk-count range.
/// The caller supplies its admitted bytecode or RAM group. Counts through eight retain
/// the existing core; wider groups use the same product's generic field kernel.
pub struct AddressProductCore {
    core: Core,
}

enum Core {
    Narrow(ChunkProductCore),
    Wide(RecordKernel),
}

impl AddressProductCore {
    /// Checks the layout's arity bound, point dimensions and cycle weights.
    /// Each wide factor remains a separate multilinear table, so its off-cube
    /// product and degree agree with the verifier's read-address relation.
    pub fn new(
        columns: PresentGroup,
        points: Vec<Vec<F128>>,
        weight: ChunkWeight,
    ) -> Result<Self, ChunkProductError> {
        if columns.widths().len() <= MAX_RAM_CHUNKS {
            return ChunkProductCore::new(columns, points, weight).map(|core| Self {
                core: Core::Narrow(core),
            });
        }
        let d = check_address_points(columns.widths(), &points)?;
        let cycles = columns.cycles();
        let rounds = cycles.ilog2() as usize;
        let weight = match weight {
            ChunkWeight::Dense(table) => table,
            ChunkWeight::Bytecode(plan) => {
                let actual = plan.parts().cycles();
                if actual != cycles {
                    return Err(ChunkProductError::BytecodeCycles {
                        expected: cycles,
                        actual,
                    });
                }
                plan.0.evaluate()
            }
            ChunkWeight::EqTerms(terms) => combined_weight(
                rounds,
                &terms
                    .into_iter()
                    .map(|term| ChunkWeightTerm::Eq {
                        coefficient: term.coefficient,
                        point: term.point,
                    })
                    .collect::<Vec<_>>(),
            )?,
        };
        if weight.len() != cycles {
            return Err(ChunkProductError::WeightLength {
                expected: cycles,
                actual: weight.len(),
            });
        }
        let _ = checked_len::<u8>(Some(cycles), "wide address indices")?;
        let mut indices = (0..d)
            .map(|_| Vec::with_capacity(cycles))
            .collect::<Vec<_>>();
        for row in columns.bytes().chunks_exact(d) {
            for (column, &index) in indices.iter_mut().zip(row) {
                column.push(index);
            }
        }
        drop(columns);
        let mut tables = Vec::with_capacity(d + 1);
        tables.push(SharedColumnTable {
            table: SharedRecordTable::new(rounds, weight, vec![ZERO])?,
            variables: vec![true; rounds],
            common_weight: true,
        });
        for (indices, point) in indices.into_iter().zip(points) {
            tables.push(SharedColumnTable {
                table: SharedRecordTable::indexed(
                    rounds,
                    indices,
                    eq_table(&point, None),
                    vec![ZERO],
                )?,
                variables: vec![true; rounds],
                common_weight: false,
            });
        }
        let retained = tables
            .iter()
            .map(|column| column.table.clone())
            .collect::<Vec<_>>();
        let core = RecordKernel::from_shared(
            rounds,
            tables,
            vec![ProductTerm {
                coefficient: ONE,
                factors: (0..=d).collect(),
            }],
        )?;
        for table in retained {
            table.release_initial()?;
        }
        Ok(Self {
            core: Core::Wide(core),
        })
    }

    /// Selects the existing lazy core's allocator policy. Wide shared tables
    /// release prior levels as their checked folds advance.
    pub fn with_memory_policy(mut self, policy: RetainedMemoryPolicy) -> Self {
        if let Core::Narrow(core) = self.core {
            self.core = Core::Narrow(core.with_memory_policy(policy));
        }
        self
    }

    /// Returns the combined weight and every chunk read after the final bind.
    pub fn final_values(&self) -> Result<(F128, Vec<F128>), ChunkProductError> {
        match &self.core {
            Core::Narrow(core) => core.final_values(),
            Core::Wide(core) => {
                let values = core.endpoint()?;
                let (weight, chunks) = values.split_first().ok_or(ChunkProductError::Unfinished)?;
                Ok((*weight, chunks.to_vec()))
            }
        }
    }
}

impl ProveRounds<F128> for AddressProductCore {
    fn num_rounds(&self) -> usize {
        match &self.core {
            Core::Narrow(core) => core.num_rounds(),
            Core::Wide(core) => core.num_rounds(),
        }
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        match &mut self.core {
            Core::Narrow(core) => core.prove_round(bind, round, previous_claim),
            Core::Wide(core) => core.prove_round(bind, round, previous_claim),
        }
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        match &mut self.core {
            Core::Narrow(core) => core.finish_rounds(bind),
            Core::Wide(core) => core.finish_rounds(bind),
        }
    }
}
