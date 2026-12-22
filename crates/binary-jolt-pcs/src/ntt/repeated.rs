//! Additive NTT windows for messages with a long constant suffix.

use super::Encoder;
use crate::merkle::HASH_WINDOW_LOG;
use crate::parallel::MAX_SUBTREE_LOG;
use binary_jolt_verifier::whir::field::pack;
use jolt_field::{One, F128};
use rayon::prelude::*;

pub(crate) struct RepeatedRows<'a> {
    pub(crate) head: &'a [[u64; 4]],
    tail: [F128; 2],
    pub(crate) layers: usize,
}

impl Encoder<'_, F128> {
    pub(crate) fn repeated_rows<'r>(&self, rows: &'r [[u64; 4]]) -> Option<RepeatedRows<'r>> {
        // Keep the nonconstant prefix in at most 2 MiB of worker scratch.
        // Require at least three layers of savings to cover the extra scan.
        if self.lanes < 2 || self.c < HASH_WINDOW_LOG + 3 {
            return None;
        }
        let max_layers = (self.c - 3).min(MAX_SUBTREE_LOG);
        let limit = (self.lanes / 2) << max_layers;
        let last = *rows.last()?;
        if rows[limit] != last
            || !rows[limit..]
                .par_chunks(4096)
                .all(|chunk| chunk.iter().all(|row| *row == last))
        {
            return None;
        }
        let mut layers = max_layers;
        let mut head = &rows[..limit];
        while layers > HASH_WINDOW_LOG {
            let (low, high) = head.split_at(head.len() / 2);
            if high.iter().any(|row| *row != last) {
                break;
            }
            layers -= 1;
            head = low;
        }
        Some(RepeatedRows {
            head,
            tail: [pack(last[0], last[1]), pack(last[2], last[3])],
            layers,
        })
    }

    pub(crate) fn window_packer(
        &self,
        repeated: &RepeatedRows<'_>,
        base: usize,
    ) -> impl Fn(&[u64; 4]) -> [F128; 2] {
        // Every high-index block except block zero has the same coefficient pair.
        // Their basis weights sum to ∏(1 + Ŵ_i(base)) + 1 in characteristic two.
        let sum = (repeated.layers..self.c).fold(F128::one(), |acc, i| {
            acc * (F128::one() + self.table.w_hat(i, base as u32))
        }) + F128::one();
        let [a, b] = repeated.tail.map(|x| x * sum);
        move |row| [pack(row[0], row[1]) + a, pack(row[2], row[3]) + b]
    }
}
