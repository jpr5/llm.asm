//! Random numbers, one way for every CPU: HACL*'s HMAC_DRBG with SHA-256 (NIST SP 800-90A, 10.1.2).
//!
//! Where the CPU has a generator (RDSEED and RDRAND, RNDRRS and RNDR), HMAC_DRBG is seeded from it, and
//! again with 32 new bytes before every answer (SP 800-90A calls that prediction resistance). So an answer is
//! as good as the CPU's own numbers, and still good if those get worse later. A CPU that has a generator and
//! gets nothing from it ends the call: nothing goes on with less.
//!
//! Where it has none (AWS's Graviton2), the UEFI firmware gives the seed before boot services end
//! (EFI_RNG_PROTOCOL, UEFI 2.11 chapter 37.5), and nothing new comes after it. SP 800-90A wants a new seed after
//! some number of answers, and HACL* refuses to go on after 1,024. Then this one seeds itself with 48 bytes
//! of its own, as SP 800-90C has one generator seed another: who doesn't know the state before can't tell them
//! from random. It adds no entropy, and it needs none: 256 bits are enough for as long as the machine runs.
//!
//! With neither there is no HTTPS, and the image doesn't start.

use core::ptr::{addr_of, addr_of_mut, null};

use zeroize::Zeroizing;

extern "C" {
    /// Which generators the CPU has: 1, the better one; 2, the other. 3: both.
    fn tls_cpu_has() -> u32;
    /// A number from the one or the other, if the CPU has it; 0: it has none to give now.
    fn tls_cpu_random(which: u32, out: *mut u64) -> u32;
    static g_efi_systab: *const u8;

    fn Hacl_HMAC_DRBG_instantiate(a: u8, st: State, entropy_len: u32, entropy: *const u8, nonce_len: u32, nonce: *const u8, name_len: u32, name: *const u8);
    fn Hacl_HMAC_DRBG_reseed(a: u8, st: State, entropy_len: u32, entropy: *const u8, more_len: u32, more: *const u8);
    fn Hacl_HMAC_DRBG_generate(a: u8, out: *mut u8, st: State, n: u32, more_len: u32, more: *const u8) -> bool;
}

#[repr(C)]
#[derive(Clone, Copy)]
struct State {
    k: *mut u8,
    v: *mut u8,
    count: *mut u32,
}

const SHA2_256: u8 = 1; // Hacl_Streaming_Types.h
const MOST: u32 = 1024; // Hacl_HMAC_DRBG_reseed_interval
/// Bytes from the CPU or the firmware: three quarters are the entropy, the rest the nonce.
pub const SEED: usize = 128;

#[repr(C)]
pub struct Generator {
    k: [u8; 32],
    v: [u8; 32],
    count: u32, // of answers since the last seed, and 1; 0: never seeded
    cpu: u32,   // tls_cpu_has
}

/// Everything in the image runs on one core, and nothing interrupts it. (The name is for tests/tls_hostile.c.)
#[no_mangle]
static mut TLS_GENERATOR: Generator = Generator { k: [0; 32], v: [0; 32], count: 0, cpu: 0 };

fn state() -> State {
    let g = addr_of_mut!(TLS_GENERATOR);
    unsafe { State { k: addr_of_mut!((*g).k).cast(), v: addr_of_mut!((*g).v).cast(), count: addr_of_mut!((*g).count) } }
}

pub fn seed(entropy: &[u8], nonce: &[u8], name: &[u8]) {
    assert!(entropy.len() >= 32 && nonce.len() >= 16); // for 256 bits of strength
    let n = |b: &[u8]| u32::try_from(b.len()).unwrap();
    unsafe { Hacl_HMAC_DRBG_instantiate(SHA2_256, state(), n(entropy), entropy.as_ptr(), n(nonce), nonce.as_ptr(), n(name), name.as_ptr()) };
}

fn reseed(entropy: &[u8]) {
    assert!(entropy.len() >= 32);
    unsafe { Hacl_HMAC_DRBG_reseed(SHA2_256, state(), entropy.len() as u32, entropy.as_ptr(), 0, [].as_ptr()) };
}

fn generate(out: &mut [u8]) {
    let st = state();
    let n = u32::try_from(out.len()).unwrap();
    assert!(unsafe { *st.count != 0 && Hacl_HMAC_DRBG_generate(SHA2_256, out.as_mut_ptr(), st, n, 0, [].as_ptr()) });
}

/// The image's seed.
pub fn seed_with(b: &[u8; SEED], cpu: u32) {
    let (entropy, nonce) = b.split_at(SEED / 4 * 3);
    seed(entropy, nonce, b"TIE HTTPS");
    unsafe { TLS_GENERATOR.cpu = cpu };
}

/// Which generators of the CPU's the numbers come from; 0: from none, but from the firmware's seed.
pub fn cpu() -> u32 {
    unsafe { TLS_GENERATOR.cpu }
}

/// Before boot services end, and before anything is drawn. None: nobody has random numbers.
pub fn start() -> Option<()> {
    let mut b = Zeroizing::new([0; SEED]);
    let cpu = unsafe { tls_cpu_has() };
    if cpu != 0 {
        from_cpu(cpu, &mut *b);
    } else {
        from_firmware(&mut b)?;
    }
    seed_with(&b, cpu);
    Some(())
}

pub fn draw(out: &mut [u8]) {
    let cpu = cpu();
    if cpu != 0 {
        let mut new = Zeroizing::new([0; 32]);
        from_cpu(cpu, &mut *new);
        reseed(&*new);
    } else if unsafe { TLS_GENERATOR.count } >= MOST {
        let mut own = Zeroizing::new([0; 48]);
        generate(&mut *own);
        reseed(&*own);
    }
    generate(out);
}

/// Numbers of 64 bits: AMD's Zen 5 can give 0 for the shorter ones of RDSEED and call it random. Not 0, nor all
/// ones, nor the same twice: CPUs have given each and called it random.
fn from_cpu(cpu: u32, out: &mut [u8]) {
    let mut last = 0;
    for b in out.chunks_exact_mut(8) {
        let word = || {
            for (which, tries) in [(1, 10_000), (2, 1000)] {
                for _ in 0..if cpu & which != 0 { tries } else { 0 } {
                    let mut w = 0;
                    if unsafe { tls_cpu_random(which, &mut w) } != 0 && w != 0 && w != !0 && w != last {
                        return Some(w);
                    }
                    core::hint::spin_loop();
                }
            }
            unsafe { crate::CAUSE = 1 };
            None
        };
        last = word().unwrap(); // or the call ends here
        b.copy_from_slice(&last.to_le_bytes());
    }
}

#[repr(C)]
struct Firmware {
    info: usize,
    get: unsafe extern "efiapi" fn(me: *const Firmware, algorithm: *const u8, n: usize, out: *mut u8) -> usize,
}
type Locate = unsafe extern "efiapi" fn(id: *const u8, registration: *const u8, found: *mut *const Firmware) -> usize;
/// EFI_RNG_PROTOCOL: 3152bca5-eade-433d-862e-c01cdc291f44
static ID: [u8; 16] = [0xa5, 0xbc, 0x52, 0x31, 0xde, 0xea, 0x3d, 0x43, 0x86, 0x2e, 0xc0, 0x1c, 0xdc, 0x29, 0x1f, 0x44];

/// Asked twice for 64 bytes, by its default algorithm.
fn from_firmware(out: &mut [u8; SEED]) -> Option<()> {
    let mut firmware = null();
    unsafe {
        let services = addr_of!(g_efi_systab).read().add(96).cast::<*const u8>().read(); // boot services
        let locate = services.add(320).cast::<Locate>().read();
        if locate(ID.as_ptr(), null(), &mut firmware) >> 63 != 0 || firmware.is_null() {
            return None;
        }
        for b in out.chunks_exact_mut(SEED / 2) {
            if ((*firmware).get)(firmware, null(), b.len(), b.as_mut_ptr()) != 0 {
                return None; // a warning is no success either
            }
        }
    }
    // No word 0, nor all ones, nor there twice: less than 2^-56 likely with true random numbers, and what a
    // firmware does that only says it gave some
    let word = |i: usize| u64::from_le_bytes(out[8 * i..][..8].try_into().unwrap());
    let good = |i| word(i) != 0 && word(i) != !0 && (0..i).all(|k| word(k) != word(i));
    (0..SEED / 8).all(good).then_some(())
}
