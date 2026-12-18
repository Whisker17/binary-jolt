use super::bucket::{first_two, SecondRow};
use super::geometry::{MonomialGeometry, WindowGeometry};
use super::monomial::{JointNibble, Monomial};
use super::window::Window;
use super::{OuterError, PositionRecipe, Sums, ZERO};
use crate::par::CycleChunks;
use jolt_field::F128;

pub(crate) struct Geometry {
    pub(crate) chunks: CycleChunks,
    pub(crate) lo: Vec<F128>,
    pub(crate) hi: Vec<F128>,
}

pub(crate) struct CpuLanes {
    pub(crate) source: Vec<[u64; 3]>,
    geometry: Geometry,
    second: Option<SecondRow>,
}

impl CpuLanes {
    pub(crate) fn new(source: Vec<[u64; 3]>, geometry: Geometry) -> Self {
        Self {
            source,
            geometry,
            second: None,
        }
    }

    pub(crate) fn position_round(
        &mut self,
        recipe: &PositionRecipe<'_>,
    ) -> Result<[F128; 3], OuterError> {
        if recipe.k == 0 && self.geometry.lo.len() >= 4 {
            let Geometry { chunks, lo, hi } = &self.geometry;
            let ([zero, leading], second) = first_two(&self.source, *chunks, lo, hi, recipe.rho)?;
            self.second = Some(second);
            return Ok([zero, leading, ZERO]);
        }
        if let (1, [r], Some(second)) = (recipe.k, recipe.point, self.second.take()) {
            return Ok(second.evaluate(*r, recipe.at_one));
        }
        let [zero, leading] = self.position::<false>(recipe)?;
        let one = if recipe.at_one && recipe.k > 0 {
            self.position::<true>(recipe)?[0]
        } else {
            ZERO
        };
        Ok([zero, leading, one])
    }

    fn position<const AT_ONE: bool>(
        &self,
        recipe: &PositionRecipe<'_>,
    ) -> Result<Sums, OuterError> {
        let PositionRecipe { k, point, rho, .. } = *recipe;
        let source = &self.source;
        let Geometry { chunks, lo, hi } = &self.geometry;
        let chunks = *chunks;
        if k == 2 {
            return Ok(JointNibble::new(point, rho)?.pass::<AT_ONE>(source, chunks, lo, hi));
        }
        if k < 2 {
            let form = Monomial::new(point, rho)?;
            macro_rules! pass {
                ($k:literal) => {{
                    const GEOMETRY: MonomialGeometry = MonomialGeometry::new($k);
                    form.pass::<$k, AT_ONE, { GEOMETRY.n }, { GEOMETRY.tables }, { GEOMETRY.count }, { GEOMETRY.squared }>(source, chunks, lo, hi)
                }};
            }
            if k == 0 {
                pass!(0)
            } else {
                pass!(1)
            }
        } else {
            macro_rules! window {
                ($k:literal) => {{
                    const GEOMETRY: WindowGeometry = WindowGeometry::new($k);
                    Ok(Window::<
                        $k,
                        { GEOMETRY.n },
                        { GEOMETRY.a },
                        { GEOMETRY.c },
                        { GEOMETRY.units },
                    >::new(point, rho)?
                    .pass::<AT_ONE>(source, chunks, lo, hi))
                }};
            }
            match k {
                3 => window!(3),
                4 => window!(4),
                _ => window!(5),
            }
        }
    }
}
