//! The provider's functions one by one, for the published test vectors
//! (tests/test_tls.py through tests/tls_test.c).

use core::{ptr, slice};

use alloc::vec::Vec;

#[cfg(target_arch = "aarch64")]
use crate::drbg;
use crate::{cert, hacl};

#[repr(C)]
pub struct Arg {
    p: *const u8,
    n: usize,
}

/// What `op` makes of its n arguments, in out; -1: it refuses them.
/// # Safety
/// args has n of them, and out has room for the answer.
#[no_mangle]
pub unsafe extern "C" fn tls_vector(op: u8, args: *const Arg, n: usize, out: *mut u8) -> isize {
    let args: Vec<&[u8]> = unsafe { slice::from_raw_parts(args, n) }
        .iter()
        .map(|a| if a.n == 0 { &[][..] } else { unsafe { slice::from_raw_parts(a.p, a.n) } })
        .collect();
    let Some(answer) = run(op, &args) else { return -1 };
    unsafe { ptr::copy_nonoverlapping(answer.as_ptr(), out, answer.len()) };
    answer.len() as isize
}

fn run(op: u8, a: &[&[u8]]) -> Option<Vec<u8>> {
    let fixed = |i: usize| -> Option<[u8; 32]> { a[i].try_into().ok() };
    Some(match op {
        b'h' => hacl::sha256(a[0]).to_vec(),
        // in pieces, going on after a fork and after a digest in between
        b'H' => {
            let mut c = hacl::HASH.start();
            for (i, piece) in a.iter().enumerate() {
                if i % 2 == 1 {
                    c.fork_finish();
                    c = c.fork();
                }
                c.update(piece);
            }
            c.finish().as_ref().to_vec()
        }
        b'm' => hacl::hmac_sha256(a[0], a[1]).to_vec(),
        b'k' => {
            let mut out = alloc::vec![0; usize::from(a[3][0]) * 256 + usize::from(a[3][1])];
            hacl::hkdf_expand(&hacl::hkdf_extract(a[0], a[1]), a[2], &mut out);
            out
        }
        b'x' => hacl::x25519(&fixed(0)?, &fixed(1)?)?.to_vec(),
        b'X' => hacl::x25519_public(&fixed(0)?).to_vec(),
        b'p' => hacl::p256_public(&fixed(0)?)?.to_vec(),
        b's' => hacl::p256_sign(&fixed(0)?, &fixed(1)?, a[2])?.to_vec(),
        b'd' => hacl::signature_der(a[0].try_into().ok()?),
        b'e' => {
            let mut text = a[3].to_vec();
            let tag = hacl::seal(a[0].try_into().ok()?, a[1].try_into().ok()?, a[2], &mut text);
            text.extend_from_slice(&tag);
            text
        }
        b'o' => {
            let mut text = a[3].to_vec();
            hacl::open(a[0].try_into().ok()?, a[1].try_into().ok()?, a[2], &mut text, a[4].try_into().ok()?).then_some(text)?
        }
        // two answers, as NIST's vectors have it: the second
        #[cfg(target_arch = "aarch64")]
        b'r' => {
            let mut out = alloc::vec![0; usize::from(a[3][0]) * 256 + usize::from(a[3][1])];
            drbg::seed(a[0], a[1], a[2]);
            drbg::draw(&mut out);
            drbg::draw(&mut out);
            out
        }
        // the image's: all answers of 32 bytes, n of them
        #[cfg(target_arch = "aarch64")]
        b'R' => {
            unsafe { drbg::tls_seed(a[0].as_ptr(), a[0].len()) };
            let mut out = alloc::vec![0; 32 * (usize::from(a[1][0]) * 256 + usize::from(a[1][1]))];
            out.chunks_mut(32).for_each(|b| unsafe { drbg::tls_draw(b.as_mut_ptr()) });
            out
        }
        b't' => cert::date(u64::from_be_bytes(a[0].try_into().ok()?)).into_bytes(),
        _ => return None,
    })
}
