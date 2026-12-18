//! Stored forest layouts shared by native indexing and CUDA code generation.

/// First child of parent slot `index`, after transposing its product into
/// the next layer's interleaved child order. Both arities and `columns`
/// divide the checked layer's node count.
#[inline]
pub fn parent_child<V: Copy>(
    [index, columns, arity, next]: [V; 4],
    add: impl Fn(V, V) -> V,
    mul: impl Fn(V, V) -> V,
    div: impl Fn(V, V) -> V,
    rem: impl Fn(V, V) -> V,
) -> V {
    let parent = div(index, next);
    let child = rem(index, next);
    let column = rem(parent, columns);
    let node = add(mul(div(parent, columns), next), child);
    mul(add(mul(node, columns), column), arity)
}
