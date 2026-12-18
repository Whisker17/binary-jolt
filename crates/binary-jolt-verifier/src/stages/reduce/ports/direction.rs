//! The one lowering of a port call into directions, old-word expressions,
//! increments and committed word forms.

use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_isa::{CallPort, PortAccess, PortCall, RecordWords};
mod straddle;
use straddle::{Straddle, StraddlePort};

/// The direction of one port of one flavour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    None,
    Read,
    Write,
    ReadWrite,
}

/// How a write increment `Δ` is committed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Increment {
    /// A committed `Δ` column of `64 N_π` bits.
    Stored,
}

/// An input or output view of the port's words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct View {
    pub words: RecordWords,
}

/// The single old-word expression of an active port lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OldWord {
    /// The virtual `In` claim routes to its source `M`.
    RouteInput,
    /// The virtual `Out` claim routes to its source `M + Δ`.
    RouteOutput,
}

/// A port increment or a scalar store’s pair of XOR deltas.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum WordSource {
    Increment(usize),
    Delta(usize),
}

/// A primitive committed word form: lane `ℓ` reads `[ℓ < words] W[first + ℓ]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct WordForm {
    pub source: WordSource,
    pub first: usize,
    pub words: usize,
}

/// One port of one flavour. An unused port has zero words and no views.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PortLowering {
    /// `n_{f,π}`.
    pub words: usize,
    pub first: usize,
    pub input: Option<View>,
    pub output: Option<View>,
    pub increment: Option<Increment>,
    straddle: Option<StraddlePort>,
}

impl PortLowering {
    const UNUSED: Self = Self {
        words: 0,
        first: 0,
        input: None,
        output: None,
        increment: None,
        straddle: None,
    };

    fn new(port: CallPort) -> Self {
        let view = |words| View { words };
        let (input, output) = match port.access {
            PortAccess::Read(words) => (Some(view(words)), None),
            PortAccess::Write(words) => (None, Some(view(words))),
            PortAccess::ReadWrite(input, output) => (Some(view(input)), Some(view(output))),
        };
        Self {
            words: port.words,
            first: port.record_first_word,
            input,
            output,
            increment: output.map(|_| Increment::Stored),
            straddle: None,
        }
    }

    pub fn direction(&self) -> Direction {
        if let Some(port) = self.straddle {
            return port.direction();
        }
        match (self.input, self.output) {
            (None, None) => Direction::None,
            (Some(_), None) => Direction::Read,
            (None, Some(_)) => Direction::Write,
            (Some(_), Some(_)) => Direction::ReadWrite,
        }
    }

    /// A write-only port recovers the pre-state from its output and increment.
    pub fn old_word(&self) -> Option<OldWord> {
        if self.straddle.is_some() {
            return Some(OldWord::RouteInput);
        }
        match (self.input, self.output) {
            (Some(_), _) => Some(OldWord::RouteInput),
            (None, Some(_)) => Some(OldWord::RouteOutput),
            (None, None) => None,
        }
    }

    pub(super) fn routes_output(&self) -> bool {
        self.output.is_some()
    }

    /// The committed forms whose sum is `Δ`; empty without an increment.
    pub fn increment_forms(&self, port: usize) -> Vec<WordForm> {
        if let Some(straddle) = self.straddle {
            return straddle.delta().into_iter().collect();
        }
        match self.increment {
            Some(Increment::Stored) => vec![WordForm {
                source: WordSource::Increment(port),
                first: 0,
                words: self.words,
            }],
            None => Vec::new(),
        }
    }
}

/// One flavour's ports in family port order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlavourLowering {
    pub call: PortCall,
    /// Whether the key's bytecode calls this flavour; only active flavours add terms.
    pub active: bool,
    pub ports: Vec<PortLowering>,
}

/// The lowering of one family's fixed descriptor: every flavour at its flag
/// index and every port of the record layout, with the key's flavours active.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FamilyLowering {
    flavours: Vec<FlavourLowering>,
    /// `N_π` per port: the power of two covering every active word count.
    capacities: Vec<usize>,
    /// The two-word port shared by every scalar class of a family.
    straddle: Option<Straddle>,
}

/// The flavours of `call`'s descriptor, in flag order within its Keccak partition
/// or Xbigint class.
fn descriptor(call: PortCall) -> Vec<PortCall> {
    match call {
        PortCall::Keccak(flavour) => KeccakPartition::of(flavour)
            .flavours()
            .into_iter()
            .map(PortCall::Keccak)
            .collect(),
        PortCall::Bigint(_) => vec![call],
    }
}

impl FamilyLowering {
    /// `calls` are the key's distinct flavours of one family; `None` when
    /// empty or when they span families.
    pub fn new(calls: &[PortCall]) -> Option<Self> {
        let descriptor = descriptor(*calls.first()?);
        if !calls.iter().all(|call| descriptor.contains(call)) {
            return None;
        }
        let ports = descriptor.iter().map(|call| call.ports().count()).max()?;
        let flavours: Vec<_> = descriptor
            .into_iter()
            .map(|call| {
                let mut lowered: Vec<_> = call.ports().map(PortLowering::new).collect();
                lowered.resize(ports, PortLowering::UNUSED);
                FlavourLowering {
                    call,
                    active: calls.contains(&call),
                    ports: lowered,
                }
            })
            .collect();
        let capacities = (0..ports)
            .map(|port| {
                flavours
                    .iter()
                    .filter(|flavour| flavour.active)
                    .filter_map(|flavour| flavour.ports.get(port))
                    .map(|lowering| lowering.words.next_power_of_two())
                    .max()
                    .unwrap_or(1)
            })
            .collect();
        Some(Self {
            flavours,
            capacities,
            straddle: None,
        })
    }

    pub fn flavours(&self) -> &[FlavourLowering] {
        &self.flavours
    }

    pub fn ports(&self) -> usize {
        self.capacities.len()
    }

    /// `N_π`.
    pub fn capacity(&self, port: usize) -> usize {
        self.capacities.get(port).copied().unwrap_or(1)
    }

    pub(crate) fn port_words(&self, port: usize) -> Vec<usize> {
        let mut words: Vec<_> = self
            .active()
            .filter(|&(_, other, _)| other == port)
            .map(|(_, _, lowering)| lowering.words)
            .collect();
        words.sort_unstable();
        words.dedup();
        words
    }

    /// `ν = max_π log₂ N_π`, the width of the family lane cube.
    pub fn lane_bits(&self) -> usize {
        self.capacities
            .iter()
            .map(|capacity| capacity.trailing_zeros() as usize)
            .max()
            .unwrap_or(0)
    }

    /// The flag indices of the active flavours, ascending.
    pub fn active_flavours(&self) -> impl Iterator<Item = usize> + '_ {
        (self.flavours.iter().enumerate())
            .filter(|(_, flavour)| flavour.active)
            .map(|(f, _)| f)
            .chain(self.straddle_active().map(|(h, _, _)| h))
    }

    /// `(flavour, port, lowering)` for every used port of an active flavour,
    /// with `flavour` its flag index.
    pub fn active(&self) -> impl Iterator<Item = (usize, usize, &PortLowering)> {
        let active = self.flavours.iter().enumerate();
        let flavours = active
            .filter(|(_, flavour)| flavour.active)
            .flat_map(|(f, flavour)| {
                flavour
                    .ports
                    .iter()
                    .enumerate()
                    .filter(|(_, lowering)| lowering.words > 0)
                    .map(move |(port, lowering)| (f, port, lowering))
            });
        flavours.chain(self.straddle_active())
    }

    /// Whether any port carries an increment, so the family opens `WA_P`.
    pub fn writes(&self) -> bool {
        self.active()
            .any(|(_, _, lowering)| lowering.increment.is_some())
    }

    /// Whether a virtual output leaves the increment residual `c_{Δ,P}`.
    pub fn increment_residual(&self) -> bool {
        self.active()
            .any(|(_, _, lowering)| lowering.routes_output())
    }
}
