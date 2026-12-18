#![expect(clippy::unwrap_used, reason = "fixed reserved DIV fixture")]

use super::{advice_claims, AdviceKind, NormalizedLeaves, Omega, RecordPlacement, Window, F128};
use crate::bitz::bridge::weights::OmegaTensor;
use crate::bitz::leaves::AdviceEndpoint;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{Addon, Configuration, Layout};
use jolt_field::Zero;

// keep: (b) A dead DIV claim keeps its opening even when its span exceeds the table limit.
#[test]
fn reserved_advice_uses_a_scalar_zero_after_rebinding() {
    let layout =
        Layout::new_with_configuration(4, 5, 0, Configuration::RV64I.with(Addon::M)).unwrap();
    let counts = |n| MOpcode::ALL.map(|op| if op == MOpcode::DIV { n } else { 0 });
    let reserve = || RecordPlacement::new(&layout, 12, &counts(128), &[]).unwrap();
    let leaves = NormalizedLeaves {
        advice: vec![AdviceEndpoint {
            kind: AdviceKind::M(MOpcode::DIV),
            omega: Omega::tensors(vec![OmegaTensor::packed_word_window(
                0,
                vec![F128::from_raw(5); 7],
            )
            .unwrap()])
            .unwrap(),
            value: F128::zero(),
        }],
        ..Default::default()
    };
    let mut warm = reserve();
    for live in [0, 1, 127, 128, 0] {
        warm = warm.with_live_counts(&counts(live)).unwrap();
        let fresh = reserve().with_live_counts(&counts(live)).unwrap();
        let claims = advice_claims(&warm, &leaves).unwrap();
        assert_eq!(claims, advice_claims(&fresh, &leaves).unwrap());
        assert_eq!(claims.len(), 1);
        let claim = claims.first().unwrap();
        claim.check(warm.geometry().log_rows()).unwrap();
        if live == 0 {
            assert_eq!(claim.reads.len(), 1);
            let read = claim.reads.first().unwrap();
            assert_eq!(
                read.windows,
                [
                    Window::Table(vec![F128::zero()]),
                    Window::vertex(0, 13).unwrap()
                ]
            );
        }
    }
}
