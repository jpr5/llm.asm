//! For tests/tls_test.c, and left out of the image: the provider's functions one by one, for the published test
//! vectors (tests/test_tls.py), and the server and its connections without image.rs. Memory is that program's.

use alloc::{boxed::Box, vec::Vec};
use core::{ptr, slice};

use crate::{cert, hacl, random, Conn, Next, Server, MORE};

extern "C" {
    pub fn tls_alloc(size: usize, align: usize) -> *mut u8;
    pub fn tls_free(p: *mut u8);
}

/// # Safety
/// info has room for 91 bytes.
#[no_mangle]
unsafe extern "C" fn tls_start(info: *mut [u8; 91]) -> *mut Server {
    random::start().unwrap();
    let (server, own) = Server::new();
    unsafe { *info = own };
    Box::into_raw(Box::new(server))
}

/// # Safety
/// s is tls_start's, ips has n addresses, and out has room.
#[no_mangle]
unsafe extern "C" fn tls_certificate(s: *mut Server, ips: *const [u8; 4], n: usize, out: *mut u8) -> usize {
    let der = unsafe { (*s).certificate(slice::from_raw_parts(ips, n)) };
    unsafe { ptr::copy_nonoverlapping(der.as_ptr(), out, der.len()) };
    der.len()
}

/// # Safety
/// s is tls_start's, after tls_certificate.
#[no_mangle]
unsafe extern "C" fn tls_accept(s: *const Server) -> *mut Conn {
    Box::into_raw(Box::new(Conn::new(unsafe { &*s })))
}

/// # Safety
/// c is tls_accept's, and isn't used again.
#[no_mangle]
unsafe extern "C" fn tls_drop(c: *mut Conn) {
    drop(unsafe { Box::from_raw(c) })
}

#[repr(C)]
struct Buffers {
    received: *mut u8,
    received_len: usize,
    out: *mut u8,
    out_room: usize,
    text: *mut u8,
    text_room: usize,
    // the results
    used: usize,
    out_len: usize,
    text_len: usize,
}

/// # Safety
/// c is tls_accept's, and the three buffers of b are apart from each other.
#[no_mangle]
unsafe extern "C" fn tls_step(c: *mut Conn, b: *mut Buffers) -> Next {
    let (c, b) = unsafe { (&mut *c, &mut *b) };
    let of = |p, n| unsafe { slice::from_raw_parts_mut(p, n) };
    let s = c.step(of(b.received, b.received_len), of(b.out, b.out_room), of(b.text, b.text_room));
    (b.used, b.out_len, b.text_len) = (s.used, s.out, s.text);
    s.next
}

#[no_mangle]
extern "C" fn tls_room(n: usize) -> usize {
    n + (n / 16384 + 1) * MORE
}

/// # Safety
/// c is tls_accept's, and text and out are apart from each other.
#[no_mangle]
unsafe extern "C" fn tls_write(c: *mut Conn, text: *const u8, n: usize, end: bool, out: *mut u8, room: usize) -> usize {
    let text = if n == 0 { &[][..] } else { unsafe { slice::from_raw_parts(text, n) } };
    unsafe { (*c).write(text, end, slice::from_raw_parts_mut(out, room)) }
}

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
        b'r' => {
            let mut out = alloc::vec![0; usize::from(a[3][0]) * 256 + usize::from(a[3][1])];
            random::seed(a[0], a[1], a[2]);
            random::draw(&mut out);
            random::draw(&mut out);
            out
        }
        // the image's, on a CPU without a generator and on one with: all answers of 32 bytes, n of them
        b'R' => {
            random::seed_with(a[0].try_into().ok()?, u32::from(a[2][0]));
            let mut out = alloc::vec![0; 32 * (usize::from(a[1][0]) * 256 + usize::from(a[1][1]))];
            out.chunks_mut(32).for_each(random::draw);
            out
        }
        b't' => cert::date(u64::from_be_bytes(a[0].try_into().ok()?)).into_bytes(),
        _ => return None,
    })
}
