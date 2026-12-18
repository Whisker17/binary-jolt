//! The production router cycle group's recipe selection.
#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "fixture failures fail their enclosing test"
)]
use super::support;
use support::narrow;

use crate::optimized::routers::{
    CycleState, RouterCycleBranchPrepare, RouterCycleComparePrepare, RouterCycleMemoryPrepare,
    RouterCycleShiftPrepare, RouterCycleVariantPrepare,
};
use crate::state::BinaryProofState;
use binary_jolt_kernels::router::cycle::RouterCycleRecipe;
use jolt_field::F128;
use jolt_kernels::{PrepareKernelWithPlane, ProverInputs};
use jolt_sumcheck::GroupMemberInput;
use jolt_verifier::stages::relations::ConcreteSumcheck;

/// The production shapes and descriptors configure the weighted pass for the
/// full member set and the general pass for a proper subset.
#[test]
fn production_cycle_group_takes_the_weighted_recipe_for_all_five_members() {
    let (statement, preprocessing, witness) = support::separating_fixture();
    let reference = support::reference_batches(&statement, &preprocessing, &witness);
    let inputs = &reference.router_cycles.inputs;
    let challenges = inputs
        .batch
        .draw_challenges(&mut reference.router_cycles.transcript.fork())
        .unwrap();
    for selected in [5, 4] {
        let mut session = BinaryProofState::for_witness(narrow(&witness)).unwrap();
        let mut members = Vec::new();
        macro_rules! member {
            ($prepare:expr, $router:ident) => {{
                let relation = &inputs.batch.$router;
                let kernel = $prepare
                    .prepare_with_plane(
                        &mut session,
                        narrow(&witness).plane_view(),
                        ProverInputs {
                            relation,
                            claims: &inputs.claims.$router,
                            points: &inputs.points.$router,
                            challenges: &challenges.$router,
                        },
                    )
                    .unwrap();
                members.push(GroupMemberInput {
                    slot: kernel.round_group().unwrap().slot,
                    coefficient: F128::from_raw(members.len() as u128 + 2),
                    input_claim: relation
                        .input_claim(&inputs.claims.$router, &challenges.$router)
                        .unwrap(),
                });
            }};
        }
        member!(RouterCycleVariantPrepare, variant);
        member!(RouterCycleShiftPrepare, shift);
        member!(RouterCycleMemoryPrepare, memory);
        member!(RouterCycleComparePrepare, compare);
        member!(RouterCycleBranchPrepare, branch);
        let CycleState::Prepared(prepared) = &mut session.cycle else {
            panic!("the first preparation builds the cycle group");
        };
        assert_eq!(
            prepared.configure(&members[..selected]).unwrap(),
            if selected == 5 {
                RouterCycleRecipe::Weighted
            } else {
                RouterCycleRecipe::General
            }
        );
    }
}
