//! Provers of the trace-side port links: one flag family's or class's
//! records and the shared cycle cells become the trace tables `W_f` and
//! `T_f`, proved by the shared link core.

use super::cycle::{LinkColumn, LinkCore, LinkProduct};
use crate::stages::hosted::device::{HostedDeviceSpec, PortLinkSpec};
use crate::stages::hosted::{HostedProver, SharedFold};
pub use crate::stages::router::cycles::links::PortLinkRecord;
use crate::stages::router::cycles::links::{missing, LinkGroup, LinkOutput, LinkSource};
use jolt_field::{Zero, F128};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, SumcheckError};

/// One port link member over the cycle rounds. Its outputs are the slots of
/// the verifier's `PortLinkMember`.
pub struct PortLinkProver {
    core: LinkCore,
    /// The core column of each output slot.
    outputs: Vec<usize>,
    degrees: Vec<usize>,
}

impl PortLinkProver {
    /// Columns are the group's weights, then each source in first use, the
    /// constant one standing for a term without a source.
    #[cfg_attr(
        not(any(test, feature = "test-utils")),
        expect(
            dead_code,
            reason = "only the port link test fixture builds a port link prover since the CUDA router core was removed"
        )
    )]
    fn build(
        group: LinkGroup,
        rounds: usize,
        mut source: impl FnMut(LinkSource) -> Result<LinkColumn, SumcheckError<F128>>,
    ) -> Result<Self, SumcheckError<F128>> {
        let weights = group.weights.len();
        let mut columns: Vec<_> = group.weights.into_iter().map(LinkColumn::Support).collect();
        let mut sources = Vec::new();
        let mut column = |columns: &mut Vec<LinkColumn>, read: Option<LinkSource>| {
            if let Some(index) = sources.iter().position(|&other| other == read) {
                return Ok(weights + index);
            }
            columns.push(read.map_or(Ok(LinkColumn::One), &mut source)?);
            sources.push(read);
            Ok::<_, SumcheckError<F128>>(columns.len() - 1)
        };
        let terms = (group.terms.iter())
            .map(|term| {
                Ok(LinkProduct {
                    coefficient: term.coefficient,
                    sparse: term.weight,
                    other: vec![column(&mut columns, term.source)?],
                })
            })
            .collect::<Result<_, SumcheckError<F128>>>()?;
        let outputs = (group.outputs.iter())
            .map(|&output| match output {
                LinkOutput::Weight(weight) => Ok(weight),
                LinkOutput::Source(read) => column(&mut columns, Some(read)),
            })
            .collect::<Result<_, _>>()?;
        let mut core = LinkCore {
            rounds,
            emitted: 0,
            bound: 0,
            columns,
            terms,
            claim: F128::zero(),
            family: "port",
            first: None,
        };
        core.fuse();
        let first = core.coefficients(true);
        core.claim = first[1] + first[2];
        core.first = Some(first);
        Ok(Self {
            core,
            outputs,
            degrees: vec![2; rounds],
        })
    }
}

impl ProveRounds<F128> for PortLinkProver {
    fn num_rounds(&self) -> usize {
        self.core.num_rounds()
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        self.core.prove_round(bind, round, previous_claim)
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.core.finish_rounds(bind)
    }
}

impl HostedProver for PortLinkProver {
    fn device_spec(&self) -> Option<HostedDeviceSpec<'_>> {
        Some(HostedDeviceSpec::PortLink(PortLinkSpec {
            columns: &self.core.columns,
            terms: &self.core.terms,
            outputs: &self.outputs,
        }))
    }

    fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    fn shared_folds(&self) -> Vec<&dyn SharedFold> {
        (self.core.columns.iter())
            .filter_map(|column| match column {
                LinkColumn::Dense(table) if !table.needs_source_folds() => {
                    Some(&**table as &dyn SharedFold)
                }
                _ => None,
            })
            .collect()
    }

    fn input_claim(&self) -> F128 {
        self.core.claim
    }

    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        if self.core.bound != self.core.rounds {
            return Err(self.core.sequence_error(self.core.rounds));
        }
        (self.outputs.iter())
            .map(|&column| self.core.columns.get(column).map(|column| column.at(0)))
            .collect::<Option<_>>()
            .ok_or_else(|| missing("a port link output has no column"))
    }
}

#[cfg(any(test, feature = "test-utils"))]
mod fixture;
#[cfg(any(test, feature = "test-utils"))]
pub use fixture::PortCycleColumns;

#[cfg(test)]
mod tests;

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "fixed flag-link fixtures")]
mod flag_tests {
    use super::{LinkColumn, PortCycleColumns, PortLinkProver, PortLinkRecord};
    use binary_jolt_isa::{KeccakCall, PortCall};
    use binary_jolt_verifier::claims::router_cycle::ports::PortCells;
    use binary_jolt_verifier::points::eq_index;
    use binary_jolt_verifier::stages::router::cycles::ports::{FlagLink, FlagLinkDraw, PortLinks};
    use binary_jolt_verifier::transcript::recorded_fixture;
    use jolt_field::{One, Zero, F128};

    fn fixture() -> (FlagLink, FlagLinkDraw, PortCycleColumns) {
        let calls = [0, 1].map(|index| PortCall::Keccak(KeccakCall::from_index(index).unwrap()));
        let links = PortLinks {
            flags: vec![FlagLink::new(512, &calls, 9).unwrap()],
            classes: Vec::new(),
        };
        let mut draws = links.draw(&mut recorded_fixture(b"flag-link")).unwrap();
        let trace = PortCycleColumns::new(&vec![PortCells::default(); 1024]).unwrap();
        let link = links.flags.into_iter().next().unwrap();
        let mut draw = draws.flags.pop().unwrap();
        draw.r_link[0] = F128::zero();
        (link, draw, trace)
    }

    // keep: (d) bulk flag-link setup preserves the values that enter the proof
    #[test]
    fn flag_link_columns_match_per_record_equality() {
        let (link, draw, trace) = fixture();
        let r_bit = [F128::from_raw(7); 6];
        let mut records: Vec<_> = (0..384)
            .map(|g| PortLinkRecord {
                flavour: Some(g / 2 % 2),
                cycle: 2 * g + 1,
            })
            .collect();
        let live = records.len();
        records.resize(
            512,
            PortLinkRecord {
                flavour: None,
                cycle: 0,
            },
        );
        let prover = PortLinkProver::flag(&link, &draw, &r_bit, &trace, &records).unwrap();

        let mut expected_weights = [Vec::new(), Vec::new()];
        let mut expected_count = Vec::new();
        for (g, record) in records[..live].iter().enumerate() {
            let flavour = record.flavour.unwrap();
            let weight = eq_index(&draw.r_link, g).unwrap();
            if !weight.is_zero() {
                expected_weights[flavour].push((record.cycle, weight));
            }
            expected_count.push((record.cycle, F128::one()));
        }

        let entries = |column: &LinkColumn| match column {
            LinkColumn::Support(support) => Some(support.flatten()),
            _ => None,
        };
        for (column, expected) in prover.core.columns.iter().zip(expected_weights) {
            assert_eq!(entries(column), Some(expected));
        }
        let count = &prover.core.columns[*prover.outputs.last().unwrap()];
        assert_eq!(entries(count), Some(expected_count));
    }

    // keep: (a) malformed flag records return an error before sparse column construction completes
    #[test]
    fn flag_link_rejects_invalid_records() {
        let (link, mut draw, trace) = fixture();
        let r_bit = [F128::from_raw(7); 6];
        let first = PortLinkRecord {
            flavour: Some(0),
            cycle: 4,
        };
        let second = PortLinkRecord {
            flavour: Some(1),
            cycle: 5,
        };
        for cycle in [4, 3] {
            let records = [first, PortLinkRecord { cycle, ..second }];
            assert!(PortLinkProver::flag(&link, &draw, &r_bit, &trace, &records).is_err());
        }
        draw.r_link.clear();
        assert!(PortLinkProver::flag(&link, &draw, &r_bit, &trace, &[first, second]).is_err());
    }
}
