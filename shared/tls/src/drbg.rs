//! Random numbers on an ARM64 CPU that has no instruction for them: HACL*'s HMAC_DRBG with SHA-256 (NIST
//! SP 800-90A, 10.1.2), seeded once with what the UEFI firmware gave before boot services ended
//! (aarch64/baremetal/platform/tls.s, which also decides whether this is used at all).
//!
//! After that there is no new entropy. SP 800-90A wants a new seed after some number of answers, and HACL*
//! refuses to go on after 1,024. Then this one seeds itself with 48 bytes of its own, as SP 800-90C has one
//! generator seed another: who doesn't know the state before can't tell them from random. It adds no
//! entropy, and it needs none: 256 bits are enough for as long as the machine runs.

use core::ptr::addr_of_mut;

#[repr(C)]
#[derive(Clone, Copy)]
struct State {
    k: *mut u8,
    v: *mut u8,
    count: *mut u32,
}

const SHA2_256: u8 = 1; // Hacl_Streaming_Types.h
const MOST: u32 = 1024; // Hacl_HMAC_DRBG_reseed_interval

extern "C" {
    fn Hacl_HMAC_DRBG_instantiate(a: u8, st: State, entropy_len: u32, entropy: *const u8, nonce_len: u32, nonce: *const u8, name_len: u32, name: *const u8);
    fn Hacl_HMAC_DRBG_reseed(a: u8, st: State, entropy_len: u32, entropy: *const u8, more_len: u32, more: *const u8);
    fn Hacl_HMAC_DRBG_generate(a: u8, out: *mut u8, st: State, n: u32, more_len: u32, more: *const u8) -> bool;
}

static mut K: [u8; 32] = [0; 32];
static mut V: [u8; 32] = [0; 32];
static mut COUNT: u32 = 0; // of answers since the last seed, and 1; 0: never seeded

/// Everything in the image runs on one core, and nothing interrupts it.
fn state() -> State {
    State { k: addr_of_mut!(K).cast(), v: addr_of_mut!(V).cast(), count: addr_of_mut!(COUNT) }
}

pub fn seed(entropy: &[u8], nonce: &[u8], name: &[u8]) {
    assert!(entropy.len() >= 32 && nonce.len() >= 16); // for 256 bits of strength
    let n = |b: &[u8]| u32::try_from(b.len()).unwrap();
    unsafe { Hacl_HMAC_DRBG_instantiate(SHA2_256, state(), n(entropy), entropy.as_ptr(), n(nonce), nonce.as_ptr(), n(name), name.as_ptr()) };
}

pub fn draw(out: &mut [u8]) {
    let st = state();
    let get = |b: &mut [u8]| {
        let n = u32::try_from(b.len()).unwrap();
        assert!(unsafe { *st.count != 0 && Hacl_HMAC_DRBG_generate(SHA2_256, b.as_mut_ptr(), st, n, 0, [].as_ptr()) });
    };
    if unsafe { *st.count } >= MOST {
        let mut own = zeroize::Zeroizing::new([0; 48]);
        get(&mut own[..]);
        unsafe { Hacl_HMAC_DRBG_reseed(SHA2_256, st, 48, own.as_ptr(), 0, [].as_ptr()) };
    }
    get(out);
}

/// The firmware's n bytes: three quarters of them are the entropy, the rest the nonce.
/// # Safety
/// p has n bytes.
#[no_mangle]
pub unsafe extern "C" fn tls_seed(p: *const u8, n: usize) -> usize {
    let (entropy, nonce) = unsafe { core::slice::from_raw_parts(p, n) }.split_at(n / 4 * 3);
    seed(entropy, nonce, b"TIE HTTPS");
    0
}

/// What tls_random is on such a CPU.
/// # Safety
/// out has room for 32 bytes.
#[no_mangle]
pub unsafe extern "C" fn tls_draw(out: *mut u8) {
    draw(unsafe { core::slice::from_raw_parts_mut(out, 32) });
}
