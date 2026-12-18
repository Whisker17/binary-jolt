use super::{StraddleDraws, StraddleValues};
use crate::stages::reduce::ports::{kind_projection, LinkDraws};
use binary_jolt_arith::AccessKind;
use jolt_field::{Zero, F128};

fn f(value: u128) -> F128 {
    F128::from_raw(value)
}

fn empty() -> StraddleValues {
    StraddleValues {
        cells: None,
        families: [None, None],
    }
}

// keep: (a) C is 1–11 in polynomial basis on the straddling kinds in `kind_code` order, else zero
#[test]
fn kind_projection_uses_codes_one_through_eleven() {
    let kinds = [
        AccessKind::LH,
        AccessKind::LHU,
        AccessKind::LW,
        AccessKind::LWU,
        AccessKind::LD,
        AccessKind::LOAD2_X0,
        AccessKind::LOAD4_X0,
        AccessKind::LOAD8_X0,
        AccessKind::SH,
        AccessKind::SW,
        AccessKind::SD,
    ];
    for (code, kind) in (1..).zip(kinds) {
        assert_eq!(kind_projection(kind), f(code), "{kind:?}");
    }
    for kind in [AccessKind::LB, AccessKind::LBU, AccessKind::SB] {
        assert_eq!(kind_projection(kind), F128::zero(), "{kind:?}");
    }
}

// keep: (e) empty families add no router member and refuse occupied link draws
#[test]
fn empty_families_have_no_router_members() {
    let draws = StraddleDraws {
        links: [None, None],
    };
    let values = empty();
    assert_eq!(values.members(&draws, 4).unwrap().len(), 0);
    let link = LinkDraws {
        alpha: [f(1); 2],
        u: vec![],
    };
    let unsent = StraddleDraws {
        links: [Some(link), None],
    };
    assert!(values.members(&unsent, 4).is_err());
}
