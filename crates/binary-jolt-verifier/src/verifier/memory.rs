pub(super) mod stream;
use crate::advice;
use crate::bitz::bridge::{bigint_record::BigintRecordCheck, coverage::RecordCheck};
use crate::continuation::{self, Requests};
use crate::error::ProofDecodeError;
use crate::stages::{
    hosted::{member_refs, HostedEndpoint, HostedMember},
    link::{binary::gf::RecordCheck as ProductCheck, keccak_port::link::LinkCheck},
    memory::{
        bytecode as memory_bytecode, image as memory_image,
        read::{self as memory_read, verify::VerifiedRead},
        value::{self as memory_value, verify::AdvisedRam},
    },
    reduce::cycles::{columns::ColumnsClaim, family::TensorClaim},
    reduce::ports::{LateInputs, PortEndpoint},
};
use jolt_field::F128;

pub(super) struct Memory {
    pub(super) read: memory_read::Output,
    pub(super) image: Option<memory_image::Output>,
    pub(super) value: memory_value::Output,
    pub(super) bytecode: memory_bytecode::Output,
    pub(super) requests: Requests,
    pub(super) binary: Option<Vec<TensorClaim>>,
    pub(super) ports: Option<Vec<PortEndpoint>>,
    pub(super) advice_eval: Option<(F128, ColumnsClaim)>,
}

/// The transcript binds Keccak, M, binary, Xbigint and ports in field order.
struct BytecodeHosts<'a> {
    keccak: Vec<LinkCheck>,
    integer: Option<&'a RecordCheck<'a>>,
    binary: Vec<ProductCheck<'a>>,
    bigint: Vec<BigintRecordCheck<'a>>,
    ports: &'a [&'a dyn HostedMember],
}

struct BytecodeEndpoints<'a> {
    keccak: &'a [HostedEndpoint],
    integer: &'a [HostedEndpoint],
    binary: &'a [HostedEndpoint],
    bigint: &'a [HostedEndpoint],
}

impl BytecodeHosts<'_> {
    fn members(&self) -> Vec<&dyn HostedMember> {
        member_refs(&self.keccak)
            .chain(self.integer.map(|member| member as &dyn HostedMember))
            .chain(member_refs(&self.binary))
            .chain(member_refs(&self.bigint))
            .chain(self.ports.iter().copied())
            .collect()
    }

    fn split<'a>(
        &self,
        mut endpoints: &'a [HostedEndpoint],
    ) -> Result<BytecodeEndpoints<'a>, ProofDecodeError> {
        let mut take = |count| {
            endpoints
                .split_off(..count)
                .ok_or(ProofDecodeError::ProofShape)
        };
        let records = BytecodeEndpoints {
            keccak: take(self.keccak.len())?,
            integer: take(usize::from(self.integer.is_some()))?,
            binary: take(self.binary.len())?,
            bigint: take(self.bigint.len())?,
        };
        // The port checks return their own exits through prepare_ports.
        if endpoints.len() != self.ports.len() {
            return Err(ProofDecodeError::ProofShape);
        }
        Ok(records)
    }
}
