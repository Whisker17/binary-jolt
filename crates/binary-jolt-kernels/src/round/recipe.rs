//! Finite round expressions, interpreted as CPU values or generated scalar slots.
//!
//! An emitter implements these operations with copyable slot IDs and records
//! each operation through interior mutability. It calls the same functions as
//! the CPU adapters; no relation is selected by name inside the emitter.

/// Additive operations also admit exact integer differences before reduction.
pub trait Additive {
    type Value: Copy;

    fn add(&self, left: Self::Value, right: Self::Value) -> Self::Value;
    fn sub(&self, left: Self::Value, right: Self::Value) -> Self::Value;
}

pub trait Constants: Additive {
    fn one(&self) -> Self::Value;
}

pub trait Arithmetic: Additive {
    fn mul(&self, left: Self::Value, right: Self::Value) -> Self::Value;
}

/// Polynomial-basis shifts in the characteristic-two field.
pub trait BinaryArithmetic: Arithmetic + Constants {
    fn mul_x(&self, value: Self::Value) -> Self::Value;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Endpoint {
    Zero,
    One,
}

impl Endpoint {
    #[inline]
    pub fn select<V>(self, zero: V, one: V) -> V {
        match self {
            Self::Zero => zero,
            Self::One => one,
        }
    }
}

/// A terminal multiplication can accumulate without an intermediate reduction.
#[derive(Clone, Copy, Debug)]
pub struct Product<V> {
    pub left: V,
    pub right: V,
}

impl<V: Copy> Product<V> {
    #[inline]
    pub fn evaluate<A: Arithmetic<Value = V>>(self, ops: &A) -> V {
        ops.mul(self.left, self.right)
    }
}

/// Ascending coefficients of a linear factor given its endpoint values.
#[inline]
pub fn linear<A: Additive>(ops: &A, [low, high]: [A::Value; 2]) -> [A::Value; 2] {
    [low, ops.sub(high, low)]
}

/// Ascending coefficients of the product of two binary-field linear factors.
#[inline]
pub fn quadratic<A: BinaryArithmetic>(
    ops: &A,
    left: [A::Value; 2],
    right: [A::Value; 2],
) -> [A::Value; 3] {
    let constant = ops.mul(left[0], right[0]);
    let leading = ops.mul(left[1], right[1]);
    let middle = ops.add(
        ops.add(
            ops.mul(ops.add(left[0], left[1]), ops.add(right[0], right[1])),
            constant,
        ),
        leading,
    );
    [constant, middle, leading]
}

/// Values at raw binary-field nodes 2 through 8, sharing nine shifts.
#[inline]
pub fn quadratic_at_nodes<A: BinaryArithmetic>(ops: &A, [a, b, c]: [A::Value; 3]) -> [A::Value; 7] {
    let xc = ops.mul_x(c);
    let x2c = ops.mul_x(xc);
    let two = ops.add(a, ops.mul_x(ops.add(b, xc)));
    let four = ops.add(a, ops.mul_x(ops.mul_x(ops.add(b, x2c))));
    let eight = ops.add(
        a,
        ops.mul_x(ops.mul_x(ops.mul_x(ops.add(b, ops.mul_x(x2c))))),
    );
    let six = ops.add(ops.add(two, four), a);
    let odd_delta = ops.add(b, c);
    [
        two,
        ops.add(two, odd_delta),
        four,
        ops.add(four, odd_delta),
        six,
        ops.add(six, odd_delta),
        eight,
    ]
}

/// Values at raw binary-field nodes 2 through 8, sharing three shifts.
#[inline]
pub fn linear_at_nodes<A: BinaryArithmetic>(ops: &A, [a, b]: [A::Value; 2]) -> [A::Value; 7] {
    let xb = ops.mul_x(b);
    let x2b = ops.mul_x(xb);
    let two = ops.add(a, xb);
    let four = ops.add(a, x2b);
    let six = ops.add(ops.add(two, four), a);
    [
        two,
        ops.add(two, b),
        four,
        ops.add(four, b),
        six,
        ops.add(six, b),
        ops.add(a, ops.mul_x(x2b)),
    ]
}

/// Two product-tree factors at the selected endpoint and raw nodes 2, 3, 4.
#[inline]
pub fn product_pair<A: BinaryArithmetic>(
    ops: &A,
    values: [A::Value; 2],
    slopes: [A::Value; 2],
    endpoint: Endpoint,
) -> [A::Value; 4] {
    let q = quadratic(ops, [values[0], slopes[0]], [values[1], slopes[1]]);
    let [two, three, four, ..] = quadratic_at_nodes(ops, q);
    let at_endpoint = match endpoint {
        Endpoint::Zero => q[0],
        Endpoint::One => ops.add(ops.add(q[0], q[1]), q[2]),
    };
    [at_endpoint, two, three, four]
}

/// Four product-tree factors at the selected endpoint and raw nodes 2, 3, 4.
#[inline(always)]
pub fn product_four<A: BinaryArithmetic>(
    ops: &A,
    values: [A::Value; 4],
    slopes: [A::Value; 4],
    endpoint: Endpoint,
) -> [A::Value; 4] {
    let low = product_pair(
        ops,
        [values[0], values[1]],
        [slopes[0], slopes[1]],
        endpoint,
    );
    let high = product_pair(
        ops,
        [values[2], values[3]],
        [slopes[2], slopes[3]],
        endpoint,
    );
    std::array::from_fn(|k| ops.mul(low[k], high[k]))
}

/// Constant product node for `W(X) x(X)`.
#[inline]
pub fn bit_product_constant<V: Copy>([w0, _]: [V; 2], [x0, _]: [V; 2]) -> Product<V> {
    Product {
        left: w0,
        right: x0,
    }
}

/// Constant and leading product nodes for `W(X) x(X)`.
#[inline]
pub fn bit_product<A: Additive>(
    ops: &A,
    weights: [A::Value; 2],
    values: [A::Value; 2],
) -> [Product<A::Value>; 2] {
    [
        bit_product_constant(weights, values),
        rank_one_leading(ops, weights, values),
    ]
}

/// The selected endpoint of the rank-one residual `A(X) B(X) - C(X)`.
#[inline]
pub fn rank_one_endpoint<A: Arithmetic>(
    ops: &A,
    a: [A::Value; 2],
    b: [A::Value; 2],
    c: [A::Value; 2],
    endpoint: Endpoint,
) -> A::Value {
    ops.sub(
        ops.mul(endpoint.select(a[0], a[1]), endpoint.select(b[0], b[1])),
        endpoint.select(c[0], c[1]),
    )
}

/// Leading product node of `A(X) B(X) - C(X)`, also over exact integers.
#[inline]
pub fn rank_one_leading<A: Additive>(
    ops: &A,
    a: [A::Value; 2],
    b: [A::Value; 2],
) -> Product<A::Value> {
    Product {
        left: linear(ops, a)[1],
        right: linear(ops, b)[1],
    }
}

/// Which endpoint was evaluated. `Zero` requires a nonzero equality coordinate
/// and its inverse; `One` is the singular-coordinate branch. The host chooses
/// the branch after attempting inversion, before calling the recipe.
pub enum EqEndpoint<V> {
    Zero { value: V, inverse_coordinate: V },
    One { value: V },
}

/// Reconstruct endpoints from the normalized equality-weighted claim.
#[inline]
pub fn eq_endpoints<A: Arithmetic + Constants>(
    ops: &A,
    coordinate: A::Value,
    claim: A::Value,
    endpoint: EqEndpoint<A::Value>,
) -> [A::Value; 2] {
    match endpoint {
        EqEndpoint::Zero {
            value,
            inverse_coordinate,
        } => [
            value,
            ops.mul(
                ops.sub(claim, ops.mul(ops.sub(ops.one(), coordinate), value)),
                inverse_coordinate,
            ),
        ],
        EqEndpoint::One { value } => [claim, value],
    }
}

/// Fq equality-factored rank-one quotient coefficients.
#[inline]
pub fn fq_zerocheck<A: Arithmetic + Constants>(
    ops: &A,
    tau: A::Value,
    claim: A::Value,
    endpoint: EqEndpoint<A::Value>,
    leading: A::Value,
) -> [A::Value; 3] {
    let [h0, h1] = eq_endpoints(ops, tau, claim, endpoint);
    [h0, ops.sub(ops.sub(h1, h0), leading), leading]
}

/// Ordinary Fq query: `claim = 2 c0 + c1 + c2`.
#[inline]
pub fn fq_query<A: Additive>(
    ops: &A,
    claim: A::Value,
    [constant, leading]: [A::Value; 2],
) -> [A::Value; 3] {
    [
        constant,
        ops.sub(ops.sub(claim, ops.add(constant, constant)), leading),
        leading,
    ]
}

/// Ordinary F128 attachment: `claim = c1 + c2` in characteristic two.
#[inline]
pub fn binary_attachment<A: BinaryArithmetic>(
    ops: &A,
    claim: A::Value,
    [constant, leading]: [A::Value; 2],
) -> [A::Value; 3] {
    [constant, ops.sub(claim, leading), leading]
}

/// Integer operations on the checked indices of a logical-bit rectangle.
pub trait QueryIndices: Constants {
    fn shr(&self, value: Self::Value, bits: Self::Value) -> Self::Value;
    fn select_less(
        &self,
        left: Self::Value,
        right: Self::Value,
        yes: Self::Value,
        no: Self::Value,
    ) -> Self::Value;
}

/// Returns 0 for packed bits, 1 for dense record prefixes, and 2 for points.
#[inline]
pub fn query_phase<A: QueryIndices>(
    ops: &A,
    bound: A::Value,
    log_width: A::Value,
    log_size: A::Value,
) -> A::Value {
    let one = ops.one();
    let dense_or_point = ops.select_less(bound, log_size, one, ops.add(one, one));
    ops.select_less(bound, log_width, ops.sub(one, one), dense_or_point)
}

/// The remaining prefix after binding `bound` low coordinates, including a wholly dead span.
#[inline]
pub fn query_prefix<A: QueryIndices>(ops: &A, live: A::Value, bound: A::Value) -> A::Value {
    let one = ops.one();
    let occupied = ops.select_less(live, one, live, one);
    ops.add(ops.shr(ops.sub(live, occupied), bound), occupied)
}

/// One rectangle's bank holds either two packed arrays or a live prefix with two header words.
#[inline]
pub fn query_bank_words<A: QueryIndices>(ops: &A, width: A::Value, live: A::Value) -> A::Value {
    let one = ops.one();
    let packed = ops.add(width, width);
    let dense = ops.add(live, ops.add(one, one));
    ops.select_less(packed, dense, dense, packed)
}

/// The index of a point at the bound level, also used to map it to its parent.
#[inline]
pub fn query_point<A: QueryIndices>(ops: &A, offset: A::Value, bound: A::Value) -> A::Value {
    ops.shr(offset, bound)
}

#[inline]
pub fn fq_query_equality<A: Arithmetic + Constants>(ops: &A, x: A::Value, y: A::Value) -> A::Value {
    let xy = ops.mul(x, y);
    ops.add(ops.sub(ops.sub(ops.add(xy, xy), x), y), ops.one())
}

/// Constant coefficient contributed by the pairs with two dummy values.
#[inline]
pub fn fq_query_tail_correction<A: Arithmetic + Constants>(
    ops: &A,
    scale: A::Value,
    coordinate: A::Value,
    tail: A::Value,
    dummy: A::Value,
) -> Product<A::Value> {
    Product {
        left: ops.mul(scale, ops.mul(ops.sub(ops.one(), coordinate), tail)),
        right: dummy,
    }
}
