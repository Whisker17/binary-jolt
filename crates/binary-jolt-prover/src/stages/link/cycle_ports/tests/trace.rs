//! An honest eight-cycle trace with Keccak and Xbigint calls, and its trace-
//! and record-side link sums computed directly from the protocol formulas.

use super::super::{PortCycleColumns, PortLinkProver, PortLinkRecord};
use binary_jolt_isa::{BigintFlavour, KeccakCall, PortCall};
use binary_jolt_verifier::claims::router_cycle::ports::PortCells;
use binary_jolt_verifier::points::{eq_index, lift};
use binary_jolt_verifier::stages::router::cycles::ports::{
    ClassLink, FlagLink, PortLinkDraws, PortLinks, PortRegister,
};
use binary_jolt_verifier::transcript::recorded_fixture;
use jolt_field::{One, Zero, F128};

const CYCLES: usize = 8;
pub(super) const LOG_T: usize = 3;
pub(super) const KECCAK_CYCLES: [usize; 4] = [1, 3, 4, 6];
pub(super) const CLASS_CYCLES: [usize; 2] = [2, 5];

pub(super) fn f(value: u128) -> F128 {
    F128::from_raw(value)
}

pub(super) fn r_bit() -> Vec<F128> {
    (7..13).map(f).collect()
}

pub(super) fn links(flags: bool, classes: bool) -> PortLinks {
    let calls: Vec<_> = (0..)
        .map_while(KeccakCall::from_index)
        .map(PortCall::Keccak)
        .collect();
    PortLinks {
        flags: flags
            .then(|| FlagLink::new(512, &calls, 2).unwrap())
            .into_iter()
            .collect(),
        classes: classes
            .then(|| ClassLink::new(BigintFlavour::from_index(0).unwrap(), 1).unwrap())
            .into_iter()
            .collect(),
    }
}

/// `X_π(g)`, the base address record `g` of `family` gives port `π`.
fn address(family: u128, g: usize, port: usize) -> F128 {
    f(1000 * family + 10 * g as u128 + port as u128)
}

fn register(cycle: &mut PortCells, register: PortRegister) -> &mut F128 {
    match register {
        PortRegister::Rs1 => &mut cycle.rs1_value,
        PortRegister::Rs2 => &mut cycle.rs2_value,
        PortRegister::RdPre => &mut cycle.rd_pre_value,
    }
}

/// An honest trace: Keccak flavour `f` is called at `KECCAK_CYCLES[f]` and
/// the class at `CLASS_CYCLES`, each with its ports' addresses in the root
/// registers, `Inc = 0`, `Advice = 1` and its code in `Imm`.
pub(super) struct Case {
    pub(super) cycles: Vec<PortCells>,
    pub(super) keccak: Vec<PortLinkRecord>,
    pub(super) class: Vec<PortLinkRecord>,
}

impl Case {
    pub(super) fn honest(links: &PortLinks) -> Self {
        let mut cycles: Vec<_> = (0..CYCLES as u128)
            .map(|j| PortCells {
                rs1_value: f(100 + j),
                rs2_value: f(200 + j),
                rd_pre_value: f(300 + j),
                inc_link: f(400 + j),
                advice: F128::zero(),
                imm: f(500 + j),
            })
            .collect();
        let mut call = |j: usize, code: u32, ports: &[(usize, PortRegister)], family, g| {
            let cycle = &mut cycles[j];
            for &(port, root) in ports {
                *register(cycle, root) = address(family, g, port);
            }
            cycle.inc_link = F128::zero();
            cycle.advice = F128::one();
            cycle.imm = lift(u64::from(code), &r_bit()).unwrap();
        };
        for link in &links.flags {
            for (g, flavour) in link.flavours.iter().enumerate() {
                let ports: Vec<_> = flavour.ports.iter().map(|&p| (p, link.ports[p])).collect();
                call(KECCAK_CYCLES[g], flavour.code, &ports, 1, g);
            }
        }
        for link in &links.classes {
            let code = PortCall::Bigint(BigintFlavour::from_index(0).unwrap()).advice_code();
            let ports: Vec<_> = link.registers.iter().copied().enumerate().collect();
            for (g, &j) in CLASS_CYCLES.iter().enumerate() {
                call(j, code, &ports, 2, g);
            }
        }
        let records = |cycles: &[usize], live: &dyn Fn(usize) -> usize| {
            (0..cycles.len())
                .map(|g| PortLinkRecord {
                    flavour: Some(live(g)),
                    cycle: cycles[g],
                })
                .collect()
        };
        Self {
            cycles,
            keccak: records(&KECCAK_CYCLES, &|g| g),
            class: records(&CLASS_CYCLES, &|_| 0),
        }
    }

    pub(super) fn provers(&self, links: &PortLinks, draws: &PortLinkDraws) -> Vec<PortLinkProver> {
        let trace = PortCycleColumns::new(&self.cycles).unwrap();
        let flags = links.flags.iter().zip(&draws.flags).map(|(link, draw)| {
            PortLinkProver::flag(link, draw, &r_bit(), &trace, &self.keccak).unwrap()
        });
        let classes = links
            .classes
            .iter()
            .zip(&draws.classes)
            .map(|(link, draw)| PortLinkProver::class(link, draw, &trace, &self.class).unwrap());
        flags.chain(classes).collect()
    }
}

/// `Σ_g E(g) Σ_f Fl_f(g) U_f(g)` over the live honest records of each link:
/// `U_f(g) = Σ_{π∈J_f} α^A_π X_π(g) + α_lane` for a flag family and
/// `Σ_π α_{c,π} X_π(g)` for a class.
pub(super) fn record_sums(links: &PortLinks, draws: &PortLinkDraws, live: &[usize]) -> Vec<F128> {
    let flags = links.flags.iter().zip(&draws.flags).map(|(link, draw)| {
        let r_call = &draw.r_link;
        live.iter()
            .map(|&g| {
                let ports: F128 = link.flavours[g]
                    .ports
                    .iter()
                    .map(|&p| draw.ports[p] * address(1, g, p))
                    .sum();
                eq_index(r_call, g).unwrap() * (ports + draw.lane)
            })
            .sum()
    });
    let classes = draws.classes.iter().map(|draw| {
        (0..CLASS_CYCLES.len())
            .map(|g| {
                let registers: F128 = (0..draw.registers.len())
                    .map(|p| draw.registers[p] * address(2, g, p))
                    .sum();
                eq_index(&draw.r_link, g).unwrap() * registers
            })
            .sum()
    });
    flags.chain(classes).collect()
}

/// `Σ_j Σ_f W_f(j) T_f(j)` for each link, with `W_f(j) = Σ_g E(g) Fl_f(g) [σ(g) = j]`.
pub(super) fn trace_sums(links: &PortLinks, draws: &PortLinkDraws, case: &Case) -> Vec<F128> {
    let weight = |records: &[PortLinkRecord], point: &[F128], flavour: usize, j: usize| -> F128 {
        (0..records.len())
            .filter(|&g| records[g].flavour == Some(flavour) && records[g].cycle == j)
            .map(|g| eq_index(point, g).unwrap())
            .sum()
    };
    let flags = links.flags.iter().zip(&draws.flags).map(|(link, draw)| {
        let r_call = &draw.r_link;
        let mut sum = F128::zero();
        for (j, cycle) in case.cycles.iter().enumerate() {
            for (flavour, spec) in link.flavours.iter().enumerate() {
                let ports: F128 = spec
                    .ports
                    .iter()
                    .map(|&p| draw.ports[p] * cycle.register(link.ports[p]))
                    .sum();
                let code = lift(u64::from(spec.code), &r_bit()).unwrap();
                sum += weight(&case.keccak, r_call, flavour, j)
                    * (ports
                        + draw.keep * cycle.inc_link
                        + draw.lane * cycle.advice
                        + draw.code * (cycle.imm + code));
            }
        }
        sum
    });
    let classes = links
        .classes
        .iter()
        .zip(&draws.classes)
        .map(|(link, draw)| {
            let mut sum = F128::zero();
            for (j, cycle) in case.cycles.iter().enumerate() {
                let registers: F128 = draw
                    .registers
                    .iter()
                    .zip(&link.registers)
                    .map(|(&alpha, &register)| alpha * cycle.register(register))
                    .sum();
                sum += weight(&case.class, &draw.r_link, 0, j)
                    * (registers + draw.inc * cycle.inc_link);
            }
            sum
        });
    flags.chain(classes).collect()
}

pub(super) fn draws(links: &PortLinks) -> PortLinkDraws {
    links.draw(&mut recorded_fixture(b"port-links")).unwrap()
}
