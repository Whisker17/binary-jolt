use binary_jolt_integer::Modulus;

use super::super::recipe_request;
use super::{binary_jolt_bitz_compact_host, CompactArgs};

// keep: (e) A flipped WideForms flag must never turn coordinates into descriptor writes.
#[test]
fn wide_forms_rejects_a_flipped_recipe_flag() {
    // Both interpretations fit. The jobs encode ones into distinct terms and ordinary forms are zero.
    let mut tables = [
        vec![0u64, 0, 1, 1, 64, 0, 0, 0, 1, 0],
        vec![0; 15],
        vec![u64::MAX; 4],
        vec![0, 0, 0, 1, 2, 0, 0, 1, 1, 0],
    ];
    let pointers = tables.each_mut().map(|v| v.as_mut_ptr() as u64);
    let recipe = Modulus::new((1 << 118) - 5)
        .unwrap()
        .with_proof_prime(|fq| recipe_request(&fq, 2, pointers));
    let payload = [0u64];
    let mut initial = [u128::MAX; 6];
    let mut ordinary = recipe;
    ordinary.endpoint_one = 0;
    ordinary.p[0] = payload.as_ptr() as u64;
    ordinary.p[11] = initial.as_mut_ptr() as u64;
    ordinary.n = [2, 1, 1, 1, 0, 0, 1, 1];
    let run = |args: CompactArgs| {
        // SAFETY: both jobs and both output triples fit the live tables above.
        unsafe { binary_jolt_bitz_compact_host(&raw const args) };
    };
    run(ordinary);
    assert_eq!(initial, [0; 6]);
    ordinary.endpoint_one = 1;
    run(ordinary);
    for slot in [0, 5, 6, 7, 8, 9, 10, 11] {
        let mut conflict = recipe;
        conflict.p[slot] = ordinary.p[0];
        run(conflict);
    }
    for slot in 1..8 {
        let mut conflict = recipe;
        conflict.n[slot] = 1;
        run(conflict);
    }
    let mut conflict = recipe;
    conflict.challenge_slot = ordinary.p[0];
    run(conflict);
    assert_eq!(tables[2], [u64::MAX; 4]);
    run(recipe);
    let r = recipe.constants.r;
    assert_eq!(tables[2], [r.lo, r.hi, r.lo, r.hi]);
}
