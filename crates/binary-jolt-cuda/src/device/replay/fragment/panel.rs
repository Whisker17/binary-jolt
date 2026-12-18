use super::{FamilyDescriptor, Input, ReplayError, Shape, Source, LANE_ROWS, POINT_WORDS};

use binary_jolt_arith::{Addon, Configuration, Layout};
use binary_jolt_verifier::key::FamilyEntry;

const ENTRY: u64 = 0x1000;
const LOG_TEXT: usize = 19;
const LOG_TRACE: usize = 26;
const BACK_EDGES: usize = 1 << (LOG_TRACE - LOG_TEXT);

/// Live `[GF, CL]` counts and authorized GF size floor for each T26 replay.
pub const G1_CONTROLS: [([usize; 2], u8); 6] = [
    ([1, 0], 3),
    ([1, 1], 0),
    ([1 << 16, 0], 0),
    ([1 << 25, 0], 0),
    ([1 << 25, 1 << 24], 0),
    ([1 << 22, (15 << 22) - BACK_EDGES], 0),
];

struct Program {
    families: FamilyDescriptor,
    shape: Shape,
    floors: [u8; 2],
    per_lane: [usize; 2],
    text_lanes: usize,
    loop_start: usize,
}

impl Program {
    fn new(live: [usize; 2], log_lanes: usize) -> Result<Self, ReplayError> {
        let (text, ram, floor) = match log_lanes {
            16 => {
                let (_, floor) = G1_CONTROLS
                    .into_iter()
                    .find(|(counts, _)| *counts == live)
                    .ok_or(ReplayError::LaunchGeometry)?;
                (LOG_TEXT, 25, floor)
            }
            #[cfg(test)]
            0 if matches!(live, [1, 0 | 1] | [512, 0 | 256] | [64, 959]) => {
                (10, 8, if live == [1, 0] { 3 } else { 0 })
            }
            _ => return Err(ReplayError::LaunchGeometry),
        };
        let config = Configuration::RV64I.with(Addon::Xgf128).with(Addon::Zbc);
        let layout = Layout::new_with_configuration(text, ram, 0, config)
            .map_err(|_| ReplayError::LaunchGeometry)?;
        let lanes = 1 << log_lanes;
        let log_t = log_lanes + LANE_ROWS.ilog2() as usize;
        let mut sizes = live.map(|n| {
            if n == 0 {
                0
            } else {
                n.next_power_of_two().ilog2() as u8 + 1
            }
        });
        sizes[0] = sizes[0].max(floor);
        let families = FamilyDescriptor::new(&layout, log_t, &FamilyEntry::of(config), &sizes)
            .map_err(|_| ReplayError::LaunchGeometry)?;
        if families.placement().log_rows() > 27 {
            return Err(ReplayError::LaunchGeometry);
        }
        let shape = Shape {
            cycles: 1 << log_t,
            rows: 1 << log_t,
            lanes,
            live,
            origin: 0,
        };
        let text_lanes = (1 << text) / LANE_ROWS as usize;
        let per_lane = live.map(|n| n.div_ceil(lanes));
        // Only the first pass visits the singleton instruction block.
        let loop_start = usize::from(live[0] == 1 && text_lanes > 1);
        Ok(Self {
            families,
            shape,
            floors: [floor, 0],
            per_lane,
            text_lanes,
            loop_start,
        })
    }

    fn slot(&self, lane: usize) -> usize {
        if lane < self.loop_start {
            lane
        } else {
            self.loop_start + (lane - self.loop_start) % (self.text_lanes - self.loop_start)
        }
    }

    fn counts(&self, slot: usize) -> [usize; 2] {
        if self.loop_start != 0 && slot != 0 {
            return [0, 0];
        }
        let [gf, cl] = self.per_lane;
        let jump = usize::from(slot + 1 == self.text_lanes);
        [gf, cl.min(LANE_ROWS as usize - gf - jump)]
    }

    fn instructions(&self) -> Vec<u32> {
        let mut raw = vec![0x0000_0013; self.text_lanes * LANE_ROWS as usize];
        for (slot, chunk) in raw.chunks_mut(LANE_ROWS as usize).enumerate() {
            let [gf, cl] = self.counts(slot);
            chunk[..gf].fill(0xc041_030b); // fmul128 x6, x2, x4
            chunk[gf..gf + cl].fill(0x0a41_1433); // clmul x8, x2, x4
        }
        let last = raw.len() - 1;
        raw[last] = 0x0000_8067; // jalr x0, x1, 0
        raw
    }

    fn checkpoints(&self) -> Vec<u64> {
        let mut points = Vec::with_capacity((self.shape.lanes + 1) * POINT_WORDS);
        for lane in 0..=self.shape.lanes {
            let slot = self.slot(lane);
            let row = lane as u64 * LANE_ROWS;
            let mut point = [0u64; POINT_WORDS];
            // x2 * 1 = x6 and clmul(x2, 1) = x8 preserve both destinations.
            point[0] = ENTRY + 4 * LANE_ROWS * self.loop_start as u64;
            point[1..8].copy_from_slice(&[5, 1 << 63, 1, 0, 5, 1 << 63, 5]);
            point[32] = ENTRY + 4 * LANE_ROWS * slot as u64;
            point[33..36].copy_from_slice(&[row, row, 7]);
            if lane < self.shape.lanes {
                point[38..].copy_from_slice(&self.counts(slot).map(|v| v as u64));
            }
            points.extend(point);
        }
        points
    }
}

impl Source {
    pub fn panel(live: [usize; 2], log_lanes: usize) -> Result<Self, ReplayError> {
        let program = Program::new(live, log_lanes)?;
        Self::checked(
            Input {
                shape: program.shape,
                points: program.checkpoints(),
                raw: &program.instructions(),
                entry: ENTRY,
                tape_start: 0,
                tape: vec![7; program.shape.rows],
                floors: program.floors,
                dense: true,
            },
            &program.families,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::replay::resident::Plan;
    use binary_jolt_arith::ROW_WORDS;

    // keep: (c) the full static loop must give exactly the billed ranks, including its final jump
    #[test]
    fn t26_uses_checked_floors_and_real_back_edges() -> Result<(), ReplayError> {
        for (live, floor) in G1_CONTROLS {
            let program = Program::new(live, 16)?;
            let plan = Plan::new(&program.families, live, program.floors)?;
            assert_eq!(
                plan.output_words(),
                ROW_WORDS << program.families.placement().log_rows()
            );
            if live[0] == 1 << 22 {
                assert_eq!(program.families.exponents(), [23, 27]);
            }
            let code = program.instructions();
            assert_eq!(code.len(), 1 << LOG_TEXT);
            let points = program.checkpoints();
            let mut totals = [0; 2];
            let mut pc = ENTRY;
            for p in points.as_chunks::<POINT_WORDS>().0 {
                assert_eq!(p[32], pc);
                assert_eq!(p[33], p[34]);
                totals[0] += p[38];
                totals[1] += p[39];
                pc += 4 * LANE_ROWS;
                if pc == ENTRY + 4 * code.len() as u64 {
                    pc = p[0];
                }
            }
            assert_eq!(totals, live.map(|n| n as u64));
            assert_eq!(program.floors, [floor, 0]);
            if floor != 0 {
                assert_eq!(program.families.exponents(), [3, 0]);
            }
        }
        Ok(())
    }
}
