//! Disjoint destinations for parallel passes whose parts differ in length.
//! A pass that knows each part's offsets splits its output inside rayon's own
//! recursive split, so no thread walks every boundary and no part writes
//! outside its range.

use rayon::iter::plumbing::{bridge, Consumer, Producer, ProducerCallback, UnindexedConsumer};
use rayon::iter::{IndexedParallelIterator, ParallelIterator};

/// A destination that splits into disjoint halves at a part boundary.
pub trait Parts: Send + Sized {
    /// What one part's task receives.
    type Part: Send;
    fn parts(&self) -> usize;
    /// The first `mid` parts and the rest.
    fn split(self, mid: usize) -> (Self, Self);
    /// The destination of a single part.
    fn part(self) -> Self::Part;
}

/// A slice cut at nondecreasing offsets: part `i` covers
/// `bounds[i] - bounds[0]..bounds[i + 1] - bounds[0]`.
pub struct Cut<'a, T> {
    items: &'a mut [T],
    bounds: &'a [usize],
}

impl<'a, T> Cut<'a, T> {
    /// `bounds` has one more entry than there are parts, and its span is the
    /// slice's length.
    pub fn new(items: &'a mut [T], bounds: &'a [usize]) -> Self {
        debug_assert_eq!(
            bounds
                .last()
                .zip(bounds.first())
                .map(|(end, start)| end - start),
            Some(items.len())
        );
        Self { items, bounds }
    }
}

impl<'a, T: Send> Parts for Cut<'a, T> {
    type Part = &'a mut [T];

    fn parts(&self) -> usize {
        self.bounds.len() - 1
    }

    fn split(self, mid: usize) -> (Self, Self) {
        let (left, right) = self.items.split_at_mut(self.bounds[mid] - self.bounds[0]);
        (
            Self {
                items: left,
                bounds: &self.bounds[..=mid],
            },
            Self {
                items: right,
                bounds: &self.bounds[mid..],
            },
        )
    }

    fn part(self) -> Self::Part {
        self.items
    }
}

/// The parts of a destination as an indexed parallel iterator, so it zips
/// with other indexed passes over the same parts.
pub struct PartIter<P>(pub P);

impl<P: Parts> ParallelIterator for PartIter<P> {
    type Item = P::Part;

    fn drive_unindexed<C: UnindexedConsumer<Self::Item>>(self, consumer: C) -> C::Result {
        bridge(self, consumer)
    }

    fn opt_len(&self) -> Option<usize> {
        Some(self.0.parts())
    }
}

impl<P: Parts> IndexedParallelIterator for PartIter<P> {
    fn len(&self) -> usize {
        self.0.parts()
    }

    fn drive<C: Consumer<Self::Item>>(self, consumer: C) -> C::Result {
        bridge(self, consumer)
    }

    fn with_producer<CB: ProducerCallback<Self::Item>>(self, callback: CB) -> CB::Output {
        callback.callback(PartProducer(self.0))
    }
}

struct PartProducer<P>(P);

impl<P: Parts> Producer for PartProducer<P> {
    type Item = P::Part;
    type IntoIter = Sequential<P>;

    fn into_iter(self) -> Self::IntoIter {
        Sequential(Some(self.0))
    }

    fn split_at(self, index: usize) -> (Self, Self) {
        let (left, right) = self.0.split(index);
        (Self(left), Self(right))
    }
}

/// One worker's parts, split off one at a time.
struct Sequential<P>(Option<P>);

impl<P: Parts> Iterator for Sequential<P> {
    type Item = P::Part;

    fn next(&mut self) -> Option<Self::Item> {
        let rest = self.0.take()?;
        match rest.parts() {
            0 => None,
            1 => Some(rest.part()),
            _ => {
                let (first, rest) = rest.split(1);
                self.0 = Some(rest);
                Some(first.part())
            }
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.0.as_ref().map_or(0, Parts::parts);
        (len, Some(len))
    }
}

impl<P: Parts> DoubleEndedIterator for Sequential<P> {
    fn next_back(&mut self) -> Option<Self::Item> {
        let rest = self.0.take()?;
        match rest.parts() {
            0 => None,
            1 => Some(rest.part()),
            parts => {
                let (rest, last) = rest.split(parts - 1);
                self.0 = Some(rest);
                Some(last.part())
            }
        }
    }
}

impl<P: Parts> ExactSizeIterator for Sequential<P> {}

#[cfg(test)]
mod tests {
    use super::{Cut, PartIter};
    use rayon::prelude::*;

    // keep: (a) uneven parts receive exactly their ranges, in part order
    #[test]
    fn cut_parts_cover_their_ranges() {
        let bounds = [3, 3, 7, 8, 20];
        let mut items = vec![0; 17];
        PartIter(Cut::new(&mut items, &bounds))
            .enumerate()
            .for_each(|(part, slice)| slice.fill(part + 1));
        let expected: Vec<_> = (bounds.windows(2).enumerate())
            .flat_map(|(part, run)| std::iter::repeat_n(part + 1, run[1] - run[0]))
            .collect();
        assert_eq!(items, expected);
        let lens: Vec<_> = PartIter(Cut::new(&mut items, &bounds))
            .rev()
            .map(|slice| slice.len())
            .collect();
        assert_eq!(lens, [12, 1, 4, 0]);
    }
}
