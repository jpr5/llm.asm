//! The session with an NVIDIA GPU in confidential mode for the no-OS image, where there is
//! neither Linux nor NVIDIA's driver: SPDM 1.1 with secured messages, the check of the GPU's
//! certificates, the keys that come out of it, and the encrypted messages to its firmware.
//! docs/GPU-CC.md has the steps and where they are from; server/internal/gpucc is the same in
//! Go, which this is tested against.
//!
//! The cryptography is ring's, and the certificates are checked by webpki: the pieces that
//! rustls is made of. Nothing in here computes any. It lays out bytes, keeps the transcript,
//! counts and compares. It allocates nothing, and all it keeps is in the caller's `Cc`.
#![cfg_attr(not(test), no_std)]

mod keys;
mod spdm;

pub use keys::*;
pub use spdm::*;

extern "C" {
    /// The image stops. Only a mistake in here leads to it.
    fn cc_abort() -> !;
}

#[cfg(not(test))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unsafe { cc_abort() }
}

/// Rust wants an allocator as soon as a crate names the allocating library, and ring's tests do.
/// This one asks for a function that nobody has, so that build.sh fails if anything ever calls it.
#[cfg(not(test))]
mod nothing {
    use core::alloc::{GlobalAlloc, Layout};

    extern "C" {
        fn cc_must_not_allocate() -> *mut u8;
    }

    struct Nothing;
    unsafe impl GlobalAlloc for Nothing {
        unsafe fn alloc(&self, _: Layout) -> *mut u8 {
            cc_must_not_allocate()
        }
        unsafe fn dealloc(&self, _: *mut u8, _: Layout) {}
    }

    #[global_allocator]
    static NOTHING: Nothing = Nothing;
}

pub(crate) fn u16le(b: &[u8], at: usize) -> usize {
    u16::from_le_bytes([b[at], b[at + 1]]) as usize
}

pub(crate) fn u32le(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

pub(crate) struct Len(pub usize);
impl ring::hkdf::KeyType for Len {
    fn len(&self) -> usize {
        self.0
    }
}

/// HKDF-Expand. The lengths are ours, so it can't fail.
pub(crate) fn expand(alg: ring::hkdf::Algorithm, secret: &[u8], info: &[&[u8]], out: &mut [u8]) {
    ring::hkdf::Prk::new_less_safe(alg, secret).expand(info, Len(out.len())).and_then(|o| o.fill(out)).unwrap()
}
