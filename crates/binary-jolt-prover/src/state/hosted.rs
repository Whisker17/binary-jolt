//! The recorder and device see a flat batch. Keep the group lengths across
//! that boundary so fallback and publication can restore the same partition.

use super::BinaryProofState;
use crate::plane::DigitWord;
use crate::stages::hosted::device::{missing_completion, DeviceMemberTerminal, DevicePrefixExit};
use crate::stages::hosted::gf::{Forms, TakeForms};
use crate::stages::hosted::{HostedOutcome, HostedProver};
use jolt_field::F128;
use jolt_kernels::ApplyState;
use jolt_sumcheck::SumcheckError;

type Members = Vec<Box<dyn HostedProver>>;

#[derive(Default)]
struct Queue {
    pending: Members,
    taken: usize,
    outcomes: Vec<HostedOutcome>,
}

// Each field appears once. The same order drives take, restore and publish.
macro_rules! host_queues {
    ($($(#[$doc:meta])* $host:ident $name:ident $field:ident { $($group:ident => $key:ident),+ }),+ $(,)?) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Host { $($host),+ }

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum MemberGroup { $($($group),+),+ }

        $(
            $(#[$doc])*
            #[derive(Default)]
            struct $name { taken: Option<usize>, $($key: Queue),+ }
        )+

        #[derive(Default)]
        pub(super) struct HostQueues { product: Vec<Forms>, $($field: $name),+ }

        impl HostQueues {
            fn group(&mut self, group: MemberGroup) -> &mut Queue {
                match group { $($(MemberGroup::$group => &mut self.$field.$key,)+)+ }
            }

            fn taken(&mut self, batch: Host) -> &mut Option<usize> {
                match batch { $(Host::$host => &mut self.$field.taken,)+ }
            }

            fn visit(&mut self, batch: Host, mut visit: impl FnMut(&mut Queue)) {
                match batch {
                    $(Host::$host => { $(visit(&mut self.$field.$key);)+ })+
                }
            }

            pub(super) fn has_pending(&self) -> bool {
                !self.product.is_empty() $( $(|| !self.$field.$key.pending.is_empty())+ )+
            }
        }
    };
}

host_queues! {
    /// Transcript order matches OuterHosts, sparse checks before auxiliary.
    Outer OuterQueue outer { Sparse => sparse, Auxiliary => auxiliary, Products => products },
    /// PrefixExit uses integer, Xbigint and hash gathers in that order.
    Slots SlotQueue slots { IntegerPrefix => integer, BigintPrefix => bigint, HashPrefix => hash, StraddlePrefix => straddle },
    /// Transcript order matches CycleHosts, even when the gather arrives first.
    Cycles CycleQueue cycles { PortLinks => ports, Gather => gather, Straddles => straddles },
    /// Transcript order matches BytecodeHosts. M precedes binary and Xbigint precedes ports.
    Bytecode BytecodeQueue bytecode {
        Keccak => keccak, M => m, Binary => binary, Xbigint => xbigint, Ports => ports
    },
    /// The optional family is the sole member. Only growth defers its claim.
    Reduction ReduceQueue reduction { Family => family },
}

impl HostQueues {
    fn distribute<T>(
        &mut self,
        batch: Host,
        items: &mut Vec<T>,
        mut put: impl FnMut(&mut Queue, Vec<T>),
    ) -> Result<(), SumcheckError<F128>> {
        let taken = self.taken(batch);
        if *taken != Some(items.len()) {
            return Err(missing_completion("hosted batch member count"));
        }
        *taken = None;
        let mut items = items.drain(..);
        self.visit(batch, |queue| {
            let len = std::mem::take(&mut queue.taken);
            put(queue, items.by_ref().take(len).collect());
        });
        Ok(())
    }
}

impl<D: DigitWord> ApplyState<Forms> for BinaryProofState<D> {
    type Output = ();
    fn apply_state(&mut self, forms: Forms) {
        self.hosted.product.push(forms);
    }
}

impl<D: DigitWord> ApplyState<TakeForms> for BinaryProofState<D> {
    type Output = Vec<Forms>;
    fn apply_state(&mut self, _: TakeForms) -> Self::Output {
        std::mem::take(&mut self.hosted.product)
    }
}

pub struct HostMembers {
    pub group: MemberGroup,
    pub members: Members,
}

impl<D: DigitWord> ApplyState<HostMembers> for BinaryProofState<D> {
    type Output = ();
    fn apply_state(&mut self, request: HostMembers) {
        self.hosted
            .group(request.group)
            .pending
            .extend(request.members);
    }
}

/// A host accepts another take only after restore or publication, even for an empty batch.
pub struct TakeHosted(pub Host);

impl<D: DigitWord> ApplyState<TakeHosted> for BinaryProofState<D> {
    type Output = Result<Members, SumcheckError<F128>>;
    fn apply_state(&mut self, TakeHosted(batch): TakeHosted) -> Self::Output {
        if self.hosted.taken(batch).is_some() {
            return Err(missing_completion("hosted batch already taken"));
        }
        let mut members = Vec::new();
        self.hosted.visit(batch, |queue| {
            queue.taken = queue.pending.len();
            members.append(&mut queue.pending);
        });
        *self.hosted.taken(batch) = Some(members.len());
        #[cfg(any(test, feature = "test-utils"))]
        crate::stages::hosted::device::testing::observe(
            batch == Host::Outer,
            members.iter().map(Box::as_ref),
        );
        Ok(members)
    }
}

/// Returns an inspected batch to its original queues for CPU fallback.
pub struct RestoreHosted {
    pub batch: Host,
    pub members: Members,
}

impl<D: DigitWord> ApplyState<&mut RestoreHosted> for BinaryProofState<D> {
    type Output = Result<(), SumcheckError<F128>>;
    fn apply_state(&mut self, request: &mut RestoreHosted) -> Self::Output {
        self.hosted
            .distribute(request.batch, &mut request.members, |queue, mut members| {
                members.append(&mut queue.pending);
                queue.pending = members;
            })
    }
}

pub struct PublishHosted {
    pub batch: Host,
    pub outcomes: Vec<HostedOutcome>,
}

impl<D: DigitWord> ApplyState<PublishHosted> for BinaryProofState<D> {
    type Output = Result<(), SumcheckError<F128>>;
    fn apply_state(&mut self, mut request: PublishHosted) -> Self::Output {
        self.hosted
            .distribute(request.batch, &mut request.outcomes, |queue, outcomes| {
                queue.outcomes.extend(outcomes);
            })
    }
}

impl PublishHosted {
    /// Rebuilds the original outcomes from a device batch before publishing them.
    pub fn from_device(
        batch: Host,
        members: Vec<Box<dyn HostedProver>>,
        batch_point: &[F128],
        terminals: Vec<DeviceMemberTerminal>,
        exit: Option<&DevicePrefixExit<'_>>,
    ) -> Result<Self, SumcheckError<F128>> {
        if members.len() != terminals.len() {
            return Err(missing_completion("hosted batch terminal count"));
        }
        let outcomes = terminals
            .into_iter()
            .zip(members)
            .map(|(terminal, member)| terminal.complete(member, batch_point, exit))
            .collect::<Result<_, _>>()?;
        Ok(Self { batch, outcomes })
    }
}

/// Peel off the straddle part of the joined gather before M and Xbigint finish.
pub(crate) struct TakeStraddleFields(pub usize);
impl<D: DigitWord> ApplyState<TakeStraddleFields> for BinaryProofState<D> {
    type Output = Option<Vec<F128>>;
    fn apply_state(&mut self, request: TakeStraddleFields) -> Self::Output {
        let outcomes = &mut self.hosted.group(MemberGroup::Gather).outcomes;
        let [outcome] = outcomes.as_mut_slice() else {
            return None;
        };
        let fields = &mut outcome.output_claims;
        let tail = fields.split_off(fields.len().checked_sub(request.0)?);
        if fields.is_empty() {
            outcomes.clear();
        }
        Some(tail)
    }
}

pub struct TakeHostedOutcomes(pub MemberGroup);

impl<D: DigitWord> ApplyState<TakeHostedOutcomes> for BinaryProofState<D> {
    type Output = Vec<HostedOutcome>;
    fn apply_state(&mut self, TakeHostedOutcomes(group): TakeHostedOutcomes) -> Self::Output {
        std::mem::take(&mut self.hosted.group(group).outcomes)
    }
}
