/// A routing support entry in output-column, source-bit and selector coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub struct RouteEntry {
    pub column: usize,
    pub source: usize,
    pub selector: usize,
}
