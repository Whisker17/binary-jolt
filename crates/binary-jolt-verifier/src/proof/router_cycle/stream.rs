//! Link inputs precede the rounds. Native outputs, ports, the optional gather
//! and straddle outputs follow them, in that order.

use super::{LinkPresence, RouterCycleValues};
use crate::error::{BinaryJoltVerifierError, ProofDecodeError};
use crate::proof::stream::Stream;
use crate::stages::router::cycles::{
    ports::{ClassLinkValues, FlagLinkValues, IncOwner, PortLinkValues, PortLinks},
    straddle::{StraddleFamilyValues, StraddleValues},
};
use binary_jolt_arith::Configuration;
use jolt_field::F128;

type Read<T> = Result<T, BinaryJoltVerifierError>;

pub(crate) struct CycleInputs {
    links: LinkPresence,
    owner: Option<IncOwner>,
    ports: Vec<F128>,
    straddle: [Option<F128>; 2],
}

pub(crate) struct CycleOutputs {
    pub values: RouterCycleValues,
    owner: Option<IncOwner>,
    ports: Vec<F128>,
    straddle: [Option<(F128, F128)>; 2],
}

fn field(stream: &mut Stream<'_>) -> Read<F128> {
    let [value] = stream.values()?;
    Ok(value)
}

fn optional(stream: &mut Stream<'_>, present: bool) -> Read<Option<F128>> {
    present.then(|| field(stream)).transpose()
}

impl CycleInputs {
    pub(crate) fn read(
        stream: &mut Stream<'_>,
        links: LinkPresence,
        ports: &PortLinks,
    ) -> Read<Self> {
        let [load, store] = links.straddle;
        Ok(Self {
            links,
            owner: ports.inc_owner(links),
            ports: stream.vector(ports.flags.len() + ports.classes.len())?,
            straddle: [optional(stream, load)?, optional(stream, store)?],
        })
    }

    pub(crate) fn ports(&self) -> &[F128] {
        &self.ports
    }

    pub(crate) fn straddle(&self) -> [Option<F128>; 2] {
        self.straddle
    }

    pub(crate) fn read_native(
        self,
        stream: &mut Stream<'_>,
        configuration: Configuration,
    ) -> Read<CycleOutputs> {
        let [rs1_value, rs2_value, rd_pre_value, imm, fall_through_pc, pc_plus_imm, pc, next_pc, variant_bits, variant] =
            stream.values()?;
        let advice = optional(stream, self.links.advice())?;
        let [load, store] = self.straddle;
        let mut count =
            |link: Option<F128>| link.map(|z| field(stream).map(|n| (z, n))).transpose();
        let straddle = [count(load)?, count(store)?];
        let [shift_kind, pos_ra_0, pos_ra_1, ram_read_value, access_kind] = stream.values()?;
        let inc = optional(stream, self.links.zicclsm)?;
        let [key_kind, branch, should_branch] = stream.values()?;
        let exit = optional(stream, configuration.ap())?;
        let values = RouterCycleValues {
            rs1_value,
            rs2_value,
            rd_pre_value,
            imm,
            fall_through_pc,
            pc_plus_imm,
            pc,
            next_pc,
            variant_bits,
            variant,
            advice,
            shift_kind,
            pos_ra_0,
            pos_ra_1,
            ram_read_value,
            access_kind,
            inc,
            key_kind,
            branch,
            should_branch,
            exit,
            common_inc_link: None,
            ports: PortLinkValues::default(),
            straddle: None,
        };
        Ok(CycleOutputs {
            values,
            owner: self.owner,
            ports: self.ports,
            straddle,
        })
    }
}

impl CycleOutputs {
    pub(crate) fn read_ports(&mut self, stream: &mut Stream<'_>, ports: &PortLinks) -> Read<()> {
        let (flags, classes) = self
            .ports
            .split_at_checked(ports.flags.len())
            .filter(|(_, classes)| classes.len() == ports.classes.len())
            .ok_or_else(|| stream.error(ProofDecodeError::ProofShape))?;
        let mut values = PortLinkValues::default();
        for (i, (link, &z_link)) in ports.flags.iter().zip(flags).enumerate() {
            let weights = stream.vector(link.flavours.len())?;
            if i == 0 && self.owner == Some(IncOwner::Flag) {
                values.inc_link = Some(field(stream)?);
            }
            values.flags.push(FlagLinkValues {
                z_link,
                weights,
                count: field(stream)?,
            });
        }
        for (i, &z_link) in classes.iter().enumerate() {
            let weight = field(stream)?;
            if i == 0 && self.owner == Some(IncOwner::Class) {
                values.inc_link = Some(field(stream)?);
            }
            values.classes.push(ClassLinkValues { z_link, weight });
        }
        self.values.ports = values;
        Ok(())
    }

    pub(crate) fn read_straddle(mut self, stream: &mut Stream<'_>) -> Read<RouterCycleValues> {
        if self.straddle.iter().any(Option::is_some) {
            let cells = Some(stream.values()?);
            let mut families = [None; 2];
            for (slot, pair) in families.iter_mut().zip(self.straddle) {
                if let Some((link, count)) = pair {
                    *slot = Some(StraddleFamilyValues {
                        link,
                        count,
                        weight: field(stream)?,
                    });
                }
            }
            self.values.straddle = Some(StraddleValues { cells, families });
        }
        Ok(self.values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stages::router::cycles::ports::{ClassLink, FlagLink};
    use binary_jolt_arith::Addon;
    use binary_jolt_isa::{BigintFlavour, KeccakCall, PortCall};

    // keep: (d) One native Inc and two Variant counts supply every link across the gather.
    #[test]
    #[expect(
        clippy::unwrap_used,
        reason = "fixed link layouts and complete wire cells"
    )]
    fn mixed_cycle_links_share_increment_and_counts() {
        let configuration = Configuration::ALL_ON.with(Addon::Xbigint);
        let links = LinkPresence {
            gf: true,
            binary: true,
            flags: true,
            ported: true,
            zicclsm: true,
            straddle: [true; 2],
            ..LinkPresence::default()
        };
        let calls = KeccakCall::ALL.map(PortCall::Keccak);
        let ports = PortLinks {
            flags: vec![FlagLink::new(512, &calls, 1).unwrap()],
            classes: vec![ClassLink::new(BigintFlavour::from_index(0).unwrap(), 1).unwrap()],
        };
        let bytes: Vec<_> = (1..=38_u128).flat_map(u128::to_le_bytes).collect();
        let mut stream = Stream::new(&bytes, 72);
        let inputs = CycleInputs::read(&mut stream, links, &ports).unwrap();
        let f = F128::from_raw;
        assert_eq!(inputs.ports(), [f(1), f(2)]);
        assert_eq!(inputs.straddle(), [Some(f(3)), Some(f(4))]);
        let mut outputs = inputs.read_native(&mut stream, configuration).unwrap();
        outputs.read_ports(&mut stream, &ports).unwrap();
        assert_eq!(stream.values::<1>().unwrap(), [f(34)]);
        let values = outputs.read_straddle(&mut stream).unwrap();
        stream.finish().unwrap();
        assert_eq!(values.advice, Some(f(15)));
        assert_eq!(values.inc, Some(f(23)));
        assert_eq!(values.ports.inc_link, None);
        assert_eq!(values.ports.flags.first().unwrap().count, f(32));
        assert_eq!(values.ports.classes.first().unwrap().weight, f(33));
        let straddle = values.straddle.unwrap();
        assert_eq!(straddle.cells, Some([f(35), f(36)]));
        let [load, store] = straddle.families.map(Option::unwrap);
        assert_eq!((load.link, load.count, load.weight), (f(3), f(16), f(37)));
        assert_eq!(
            (store.link, store.count, store.weight),
            (f(4), f(17), f(38))
        );
    }
}
