#[derive(Clone, Copy, Debug)]
#[repr(u32)]
pub(crate) enum Operation {
    Project,
    Round = 2,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(crate) struct CertificateArgs {
    pub p: [u64; 4],
    pub n: [u64; 4],
    pub challenge: [u64; 2],
    pub operation: Operation,
    pub columns: u32,
}

const _: () = assert!(size_of::<CertificateArgs>() == 88);
