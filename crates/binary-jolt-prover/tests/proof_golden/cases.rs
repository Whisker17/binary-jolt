macro_rules! native_goldens {
    ($register:ident) => {
        $register! {
            input_loop_whir,
            input_loop_transparent,
            input_loop_whir_public,
            input_loop_transparent_public,
            recursion_whir,
            recursion_transparent,
            large_loop_whir,
            large_loop_transparent,
        }
    };
}
