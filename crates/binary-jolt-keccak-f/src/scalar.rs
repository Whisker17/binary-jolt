pub(super) fn permute_many<const N: usize>(state: &mut [[u64; N]; 25]) {
    for lane in 0..N {
        let mut scalar = state.map(|word| word[lane]);
        super::permute_one(&mut scalar);
        for (word, value) in state.iter_mut().zip(scalar) {
            word[lane] = value;
        }
    }
}
