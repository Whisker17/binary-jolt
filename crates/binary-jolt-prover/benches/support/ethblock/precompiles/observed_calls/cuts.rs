use std::collections::BTreeMap;

use binary_jolt_isa::BigintFlavour;
use serde::{Deserialize, Serialize};

use super::{CallerError, FIRST_BIGINT_CLASS};

#[derive(Deserialize)]
pub(super) struct Census {
    pub totals: CensusTotals,
    pub cuts: Vec<Cut>,
    #[serde(default)]
    pub refused: bool,
}

#[derive(Deserialize)]
pub(super) struct CensusTotals {
    pub dynamic_instructions: usize,
    pub adapted_live_rows: usize,
}

#[derive(Deserialize)]
pub(super) struct Cut {
    ordinal: usize,
    interval: [usize; 2],
    bigint_classes: BTreeMap<String, u64>,
}

#[derive(Debug, PartialEq, Eq, Serialize)]
pub(super) struct Intersection {
    ordinal: usize,
    start: usize,
    end: usize,
}

impl Census {
    pub fn validate(&self) -> Result<(), CallerError> {
        let mut end = 0;
        for (ordinal, cut) in self.cuts.iter().enumerate() {
            let [start, next] = cut.interval;
            if cut.ordinal != ordinal || start != end || start >= next {
                return Err(CallerError::Cuts);
            }
            end = next;
        }
        if end != self.totals.adapted_live_rows || end < self.totals.dynamic_instructions {
            return Err(CallerError::Cuts);
        }
        Ok(())
    }

    pub fn position(&self, cycle: usize) -> Result<usize, CallerError> {
        let ordinal = self.cuts.partition_point(|cut| cut.interval[1] <= cycle);
        self.cuts
            .get(ordinal)
            .filter(|cut| cut.interval[0] <= cycle)
            .map(|cut| cut.ordinal)
            .ok_or(CallerError::Cuts)
    }

    pub fn intersections(
        &self,
        [start, end]: [usize; 2],
    ) -> Result<Vec<Intersection>, CallerError> {
        if start >= end || end > self.totals.adapted_live_rows {
            return Err(CallerError::Cuts);
        }
        let first = self.position(start)?;
        let last = self.position(end - 1)?;
        let cuts = self.cuts.get(first..=last).ok_or(CallerError::Cuts)?;
        Ok(cuts
            .iter()
            .map(|cut| Intersection {
                ordinal: cut.ordinal,
                start: start.max(cut.interval[0]),
                end: end.min(cut.interval[1]),
            })
            .collect())
    }

    pub fn reconcile(&self, counts: &[[u64; BigintFlavour::COUNT]]) -> Result<(), CallerError> {
        if counts.len() != self.cuts.len() {
            return Err(CallerError::Cuts);
        }
        for (cut, observed) in self.cuts.iter().zip(counts) {
            if cut.bigint_classes.len() != BigintFlavour::COUNT
                || observed.iter().enumerate().any(|(i, count)| {
                    cut.bigint_classes
                        .get(&(i + FIRST_BIGINT_CLASS).to_string())
                        != Some(count)
                })
            {
                return Err(CallerError::BigintPopulation(cut.ordinal));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    // keep: (c) observed call spans use the admitting cutter's half-open intervals.
    #[test]
    fn observed_calls_map_spans_into_cuts() {
        use super::{Census, CensusTotals, Cut, Intersection};
        use std::collections::BTreeMap;

        let census = Census {
            totals: CensusTotals {
                dynamic_instructions: 16,
                adapted_live_rows: 16,
            },
            cuts: [[0, 4], [4, 7], [7, 16]]
                .into_iter()
                .enumerate()
                .map(|(ordinal, interval)| Cut {
                    ordinal,
                    interval,
                    bigint_classes: BTreeMap::new(),
                })
                .collect(),
            refused: false,
        };
        assert_eq!(
            census.intersections([2, 7]).ok(),
            Some(vec![
                Intersection {
                    ordinal: 0,
                    start: 2,
                    end: 4,
                },
                Intersection {
                    ordinal: 1,
                    start: 4,
                    end: 7,
                },
            ])
        );
        assert!(census.intersections([7, 7]).is_err());
        assert!(census.intersections([9, 17]).is_err());
        assert!(census.intersections([usize::MAX, 17]).is_err());
    }
}
