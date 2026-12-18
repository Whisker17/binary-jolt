use super::shared::SharedView;
use super::{ColumnTable, RecordKernelError, SharedRecordTable};

/// A table's declared dependence in this member's local coordinate window.
/// The representation enforces independence without scanning an expanded cube.
pub struct SharedColumnTable {
    pub table: SharedRecordTable,
    pub variables: Vec<bool>,
    /// A common multilinear weight may be summed over a periodic padding tail.
    pub common_weight: bool,
}

impl SharedColumnTable {
    /// Expands the initial Boolean table for an accelerator that consumes dense
    /// columns. The declared coordinate scope selects the compact table indices.
    pub fn dense(&self) -> Result<ColumnTable, RecordKernelError> {
        let rounds = self.variables.len();
        let rows = 1usize
            .checked_shl(u32::try_from(rounds).unwrap_or(u32::MAX))
            .ok_or(RecordKernelError::Rounds { rounds })?;
        let positions = self
            .variables
            .iter()
            .enumerate()
            .filter_map(|(position, &varies)| varies.then_some(position))
            .collect::<Vec<_>>();
        let values = self.table.level(0)?;
        if values.size != 1usize << positions.len() {
            return Err(RecordKernelError::SharedVariables {
                expected: positions.len(),
                actual: self.table.variables()?,
            });
        }
        let view = SharedView {
            values,
            positions,
            remaining: self.variables.len(),
        };
        Ok(ColumnTable {
            values: (0..rows).map(|row| view.at(row)).collect(),
            variables: self.variables.clone(),
        })
    }
}
