//! Full canonical ports for the group relation. The codec uses little-endian integers
//! and a u32 byte length for each variable-width item.

use super::super::{chunk_index_in_horizon, JoinError, MAX_EXECUTION_CHUNKS};
use super::context::check_context;
use crate::{
    continuation::Role,
    snapshot::{SnapshotIdentity, SnapshotRequest},
};
use binary_jolt_arith::Configuration;
use jolt_field::F128;

const RECEIPT_VERSION: u8 = 1;
const REGISTER_COUNTS: [usize; 2] = [
    Configuration::RV64I.register_count(),
    Configuration::ALL_ON.register_count(),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum NodeKind {
    Group = 1,
    Upper = 2,
}

/// The full-port reference encoding. Callers must authenticate the receipt and
/// check its context against the execution they expect.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntervalReceipt {
    pub context: Vec<u8>,
    pub start: u32,
    pub end: u32,
    pub kind: NodeKind,
    pub left: Port,
    pub right: Port,
}

/// The outer ports have no link obligation. Their role and public I/O come
/// from the adjacent interval endpoints and the common execution context.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Port {
    Genesis { entry_pc: u64 },
    Interior(Box<InteriorPort>),
    Completion { final_pc: u64 },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InteriorPort {
    pub pc: u64,
    pub registers: Vec<u64>,
    pub predecessor: PredecessorPort,
}

/// Both sides of a cut expose the same predecessor request and seal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PredecessorPort {
    pub index: u32,
    pub role: Role,
    pub log_ram: u8,
    pub request: SnapshotRequest,
    pub seal: [u8; 32],
}

impl IntervalReceipt {
    pub fn to_bytes(&self) -> Result<Vec<u8>, JoinError> {
        let len = self.checked_encoded_len()?;
        let mut bytes = Vec::with_capacity(len);
        self.write_body_into(&mut bytes)?;
        Ok(bytes)
    }

    pub(in crate::join) fn checked_encoded_len(&self) -> Result<usize, JoinError> {
        Self::validate_ports(self.start, self.end, &self.left, &self.right)?;
        if self.context.is_empty() {
            return Err(JoinError::Shape);
        }
        let len = 2usize
            .checked_add(size_of::<u32>())
            .and_then(|n| n.checked_add(self.context.len()))
            .and_then(|n| n.checked_add(2 * size_of::<u32>()))
            .and_then(|n| n.checked_add(self.left.encoded_len()?))
            .and_then(|n| n.checked_add(self.right.encoded_len()?))
            .ok_or(JoinError::Shape)?;
        let _ = frame_len(self.context.len())?;
        Ok(len)
    }

    pub(in crate::join) fn write_body_into(&self, bytes: &mut Vec<u8>) -> Result<(), JoinError> {
        let mut writer = Writer(bytes);
        writer.put([RECEIPT_VERSION, self.kind as u8]);
        writer.frame(&self.context)?;
        writer.put(self.start.to_le_bytes());
        writer.put(self.end.to_le_bytes());
        self.left.write(&mut writer)?;
        self.right.write(&mut writer)?;
        Ok(())
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, JoinError> {
        Self::read(bytes, false)
    }

    pub(in crate::join) fn from_bytes_for_verification(bytes: &[u8]) -> Result<Self, JoinError> {
        Self::read(bytes, true)
    }

    fn read(bytes: &[u8], validate_context: bool) -> Result<Self, JoinError> {
        let mut reader = Reader(bytes);
        if reader.byte()? != RECEIPT_VERSION {
            return Err(JoinError::Shape);
        }
        let kind = match reader.byte()? {
            1 => NodeKind::Group,
            2 => NodeKind::Upper,
            _ => return Err(JoinError::Shape),
        };
        let context = reader.frame()?;
        if context.is_empty() {
            return Err(JoinError::Shape);
        }
        if validate_context {
            check_context(context)?;
        }
        let start = u32::from_le_bytes(reader.array()?);
        let end = u32::from_le_bytes(reader.array()?);
        let left = Port::read(&mut reader)?;
        let right = Port::read(&mut reader)?;
        reader.finish()?;
        Self::validate_ports(start, end, &left, &right)?;
        Ok(Self {
            context: context.to_vec(),
            start,
            end,
            kind,
            left,
            right,
        })
    }

    pub(super) fn validate_ports(
        start: u32,
        end: u32,
        left: &Port,
        right: &Port,
    ) -> Result<(), JoinError> {
        if start >= end || end > MAX_EXECUTION_CHUNKS {
            return Err(JoinError::Shape);
        }
        match left {
            Port::Genesis { .. } if start == 0 => (),
            Port::Interior(port) => port.validate(start)?,
            Port::Genesis { .. } | Port::Completion { .. } => return Err(JoinError::Shape),
        }
        match right {
            Port::Interior(port) => port.validate(end),
            Port::Completion { .. } => Ok(()),
            Port::Genesis { .. } => Err(JoinError::Shape),
        }
    }
}

impl Port {
    fn encoded_len(&self) -> Option<usize> {
        let body = match self {
            Self::Genesis { .. } | Self::Completion { .. } => 1 + size_of::<u64>(),
            Self::Interior(port) => 1usize.checked_add(port.encoded_len()?)?,
        };
        let _ = u32::try_from(body).ok()?;
        size_of::<u32>().checked_add(body)
    }

    fn write(&self, writer: &mut Writer<'_>) -> Result<(), JoinError> {
        let len_pos = writer.0.len();
        writer.put([0; size_of::<u32>()]);
        let start = writer.0.len();
        match self {
            Self::Genesis { entry_pc } => {
                writer.put([0]);
                writer.put(entry_pc.to_le_bytes());
            }
            Self::Interior(port) => {
                writer.put([1]);
                port.write(writer)?;
            }
            Self::Completion { final_pc } => {
                writer.put([2]);
                writer.put(final_pc.to_le_bytes());
            }
        }
        let len = frame_len(writer.0.len() - start)?;
        let slot = writer.0.get_mut(len_pos..start).ok_or(JoinError::Shape)?;
        slot.copy_from_slice(&len);
        Ok(())
    }

    fn read(reader: &mut Reader<'_>) -> Result<Self, JoinError> {
        let mut body = Reader(reader.frame()?);
        let port = match body.byte()? {
            0 => Self::Genesis {
                entry_pc: u64::from_le_bytes(body.array()?),
            },
            1 => Self::Interior(Box::new(InteriorPort::read(&mut body)?)),
            2 => Self::Completion {
                final_pc: u64::from_le_bytes(body.array()?),
            },
            _ => return Err(JoinError::Shape),
        };
        body.finish()?;
        Ok(port)
    }
}

impl InteriorPort {
    pub fn validate(&self, cut: u32) -> Result<(), JoinError> {
        let predecessor = &self.predecessor;
        let role = if predecessor.index == 0 {
            Role::First
        } else {
            Role::Middle
        };
        if predecessor.index.checked_add(1) != Some(cut)
            || !chunk_index_in_horizon(cut, MAX_EXECUTION_CHUNKS)
            || predecessor.role != role
            || predecessor.request.chunk != predecessor.index
            || predecessor.log_ram > 31
            || predecessor.request.snapshot.n() > predecessor.log_ram
            || !REGISTER_COUNTS.contains(&self.registers.len())
        {
            return Err(JoinError::Shape);
        }
        predecessor.request.validate().map_err(|_| JoinError::Shape)
    }

    /// Uses the same body as the interior variant in the interval receipt.
    pub fn to_bytes(&self, cut: u32) -> Result<Vec<u8>, JoinError> {
        self.validate(cut)?;
        let len = self.encoded_len().ok_or(JoinError::Shape)?;
        let mut bytes = Vec::with_capacity(len);
        self.write(&mut Writer(&mut bytes))?;
        Ok(bytes)
    }

    fn encoded_len(&self) -> Option<usize> {
        let regs = self.registers.len().checked_mul(size_of::<u64>())?;
        let req = &self.predecessor.request;
        let samples = req
            .snapshot
            .samples()
            .as_slice()
            .as_flattened()
            .len()
            .checked_mul(size_of::<u128>())?;
        let row_point = req.row_point.len().checked_mul(size_of::<u128>())?;
        let col_point = req.column_point.len().checked_mul(size_of::<u128>())?;
        let columns = req.columns.as_ref().len().checked_mul(size_of::<u128>())?;
        size_of::<u64>()
            .checked_add(size_of::<u32>())?
            .checked_add(regs)?
            .checked_add(size_of::<u32>() + 2)?
            .checked_add(size_of::<u32>() + 1 + 32 + size_of::<u32>())?
            .checked_add(samples)?
            .checked_add(size_of::<u32>())?
            .checked_add(row_point)?
            .checked_add(col_point)?
            .checked_add(columns)?
            .checked_add(32)
    }

    pub fn from_bytes(bytes: &[u8], cut: u32) -> Result<Self, JoinError> {
        let mut reader = Reader(bytes);
        let port = Self::read(&mut reader)?;
        reader.finish()?;
        port.validate(cut)?;
        Ok(port)
    }

    fn write_machine_state(&self, writer: &mut Writer<'_>) -> Result<(), JoinError> {
        writer.put(self.pc.to_le_bytes());
        writer.put(frame_len(self.registers.len() * size_of::<u64>())?);
        for register in &self.registers {
            writer.put(register.to_le_bytes());
        }
        Ok(())
    }

    fn write(&self, writer: &mut Writer<'_>) -> Result<(), JoinError> {
        self.write_machine_state(writer)?;
        self.predecessor.write_header(writer)?;
        writer.request(&self.predecessor.request)?;
        writer.put(self.predecessor.seal);
        Ok(())
    }

    fn read(reader: &mut Reader<'_>) -> Result<Self, JoinError> {
        let pc = u64::from_le_bytes(reader.array()?);
        let registers = reader.registers()?;
        let index = u32::from_le_bytes(reader.array()?);
        let role = match reader.byte()? {
            1 => Role::First,
            2 => Role::Middle,
            _ => return Err(JoinError::Shape),
        };
        let log_ram = reader.byte()?;
        let request = reader.request()?;
        let seal = reader.array()?;
        Ok(Self {
            pc,
            registers,
            predecessor: PredecessorPort {
                index,
                role,
                log_ram,
                request,
                seal,
            },
        })
    }
}

impl PredecessorPort {
    fn write_header(&self, writer: &mut Writer<'_>) -> Result<(), JoinError> {
        let role = match self.role {
            Role::First => 1,
            Role::Middle => 2,
            Role::Single | Role::Last => return Err(JoinError::Shape),
        };
        writer.put(self.index.to_le_bytes());
        writer.put([role, self.log_ram]);
        Ok(())
    }
}

fn frame_len(len: usize) -> Result<[u8; 4], JoinError> {
    Ok(u32::try_from(len)
        .map_err(|_| JoinError::Shape)?
        .to_le_bytes())
}

struct Writer<'a>(&'a mut Vec<u8>);

impl Writer<'_> {
    fn put(&mut self, fixed: impl AsRef<[u8]>) {
        self.0.extend_from_slice(fixed.as_ref());
    }

    fn frame(&mut self, bytes: &[u8]) -> Result<(), JoinError> {
        self.put(frame_len(bytes.len())?);
        self.put(bytes);
        Ok(())
    }

    fn fields(&mut self, fields: &[F128]) {
        for field in fields {
            self.put(field.to_raw().to_le_bytes());
        }
    }

    fn field_frame(&mut self, fields: &[F128]) -> Result<(), JoinError> {
        self.put(frame_len(fields.len() * size_of::<u128>())?);
        self.fields(fields);
        Ok(())
    }

    fn snapshot(&mut self, snapshot: SnapshotIdentity) -> Result<(), JoinError> {
        self.put([snapshot.n()]);
        self.put(snapshot.root());
        self.field_frame(snapshot.samples().as_slice().as_flattened())
    }

    fn request(&mut self, request: &SnapshotRequest) -> Result<(), JoinError> {
        self.put(request.chunk.to_le_bytes());
        self.snapshot(request.snapshot)?;
        self.field_frame(&request.row_point)?;
        self.fields(&request.column_point);
        self.fields(request.columns.as_ref());
        Ok(())
    }
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, len: usize) -> Result<&'a [u8], JoinError> {
        let (head, tail) = self.0.split_at_checked(len).ok_or(JoinError::Shape)?;
        self.0 = tail;
        Ok(head)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], JoinError> {
        self.take(N)?.try_into().map_err(|_| JoinError::Shape)
    }

    fn byte(&mut self) -> Result<u8, JoinError> {
        let [byte] = self.array()?;
        Ok(byte)
    }

    fn frame(&mut self) -> Result<&'a [u8], JoinError> {
        let bytes = u32::from_le_bytes(self.array()?);
        self.take(usize::try_from(bytes).map_err(|_| JoinError::Shape)?)
    }

    fn finish(self) -> Result<(), JoinError> {
        self.0.is_empty().then_some(()).ok_or(JoinError::Shape)
    }

    fn registers(&mut self) -> Result<Vec<u64>, JoinError> {
        let bytes = self.frame()?;
        let (words, remainder) = bytes.as_chunks::<8>();
        if !REGISTER_COUNTS.contains(&words.len()) || !remainder.is_empty() {
            return Err(JoinError::Shape);
        }
        Ok(words.iter().copied().map(u64::from_le_bytes).collect())
    }

    fn field(&mut self) -> Result<F128, JoinError> {
        // Every 16-byte string names a distinct binary field element.
        Ok(F128::from_raw(u128::from_le_bytes(self.array()?)))
    }

    fn snapshot(&mut self) -> Result<SnapshotIdentity, JoinError> {
        let n = self.byte()?;
        let root = self.array()?;
        let mut samples = Self(self.frame()?);
        let values = if samples.0.is_empty() {
            None
        } else {
            Some([samples.field()?, samples.field()?])
        };
        samples.finish()?;
        SnapshotIdentity::new(n, root, values).map_err(|_| JoinError::Shape)
    }

    fn request(&mut self) -> Result<SnapshotRequest, JoinError> {
        let chunk = u32::from_le_bytes(self.array()?);
        let snapshot = self.snapshot()?;
        let mut row = Self(self.frame()?);
        let log_rows = snapshot.geometry().map_err(|_| JoinError::Shape)?.log_rows;
        let row_point = (0..log_rows)
            .map(|_| row.field())
            .collect::<Result<Vec<_>, _>>()?;
        row.finish()?;
        let mut column_point = [F128::from_raw(0); 8];
        let mut columns = Box::new([F128::from_raw(0); 256]);
        for field in column_point.iter_mut().chain(columns.iter_mut()) {
            *field = self.field()?;
        }
        Ok(SnapshotRequest {
            chunk,
            snapshot,
            row_point,
            column_point,
            columns,
        })
    }
}

#[cfg(test)]
#[path = "receipt_tests.rs"]
mod tests;
