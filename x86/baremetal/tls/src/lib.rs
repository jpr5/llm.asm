//! HTTPS for the no-OS image: rustls speaks TLS 1.3, HACL* does the crypto (hacl.rs),
//! and this file is what the image's assembly calls. There is no operating system
//! below. The image gives memory, random bytes, the time and a way out (`extern "C"`).
//!
//! One connection's buffers belong to the caller, who moves the bytes to and from TCP.
//! Everything runs on one core.
//!
//! Whatever goes wrong inside ends in tls_abort, which must not return: no memory left, or
//! a fault in here. The caller goes back to before the call, and drops the connection with all its
//! memory. What the other side sends never leads there by itself. It leads to
//! TLS_FAILED and an alert.
#![no_std]
#![deny(unsafe_op_in_unsafe_fn)]

extern crate alloc;

mod cert;
#[cfg(target_arch = "aarch64")]
mod drbg;
mod hacl;

use alloc::{boxed::Box, sync::Arc, vec};
use core::alloc::{GlobalAlloc, Layout};
use core::{ptr, slice};

use rustls::pki_types::{CertificateDer, UnixTime};
use rustls::server::{ClientHello, ResolvesServerCert, UnbufferedServerConnection};
use rustls::sign::CertifiedKey;
use rustls::unbuffered::{ConnectionState, EncodeError, UnbufferedStatus};
use rustls::ServerConfig;

extern "C" {
    /// size bytes at a multiple of align, or 0. The memory is the calling connection's, or, during
    /// tls_start, the image's for good.
    fn tls_alloc(size: usize, align: usize) -> *mut u8;
    fn tls_free(p: *mut u8);
    /// 32 bytes that nobody can guess.
    fn tls_random(out: *mut u8);
    /// Seconds since 1970.
    fn tls_time() -> u64;
    fn tls_abort() -> !;
}

struct Memory;

unsafe impl GlobalAlloc for Memory {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        unsafe { tls_alloc(l.size(), l.align()) }
    }
    unsafe fn dealloc(&self, p: *mut u8, _: Layout) {
        unsafe { tls_free(p) }
    }
}

#[global_allocator]
static MEMORY: Memory = Memory;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unsafe { tls_abort() }
}

fn random() -> [u8; 32] {
    let mut b = [0; 32];
    unsafe { tls_random(b.as_mut_ptr()) };
    b
}

#[derive(Debug)]
struct Clock;

impl rustls::time_provider::TimeProvider for Clock {
    fn current_time(&self) -> Option<UnixTime> {
        Some(UnixTime::since_unix_epoch(core::time::Duration::from_secs(unsafe { tls_time() })))
    }
}

#[derive(Debug)]
struct Only(Arc<CertifiedKey>);

impl ResolvesServerCert for Only {
    fn resolve(&self, _: ClientHello<'_>) -> Option<Arc<CertifiedKey>> {
        Some(self.0.clone())
    }
}

/// The server: its key, its certificate and rustls's settings.
pub struct Server {
    config: Arc<ServerConfig>,
    key: hacl::Key,
    info: [u8; 91],
}

/// Makes the server's key. info gets its public half as a SubjectPublicKeyInfo, 91
/// bytes, whose SHA-256 is what gets measured. 0: it can't be made.
/// # Safety
/// info has room for 91 bytes.
#[no_mangle]
pub unsafe extern "C" fn tls_start(info: *mut u8) -> *mut Server {
    let (key, point) = hacl::Key::new();
    let der = cert::public_key_info(&point);
    let mut own = [0; 91];
    own.copy_from_slice(&der);
    let server = Server { config: config(&key, vec![]), key, info: own };
    unsafe { ptr::copy_nonoverlapping(own.as_ptr(), info, 91) };
    Box::into_raw(Box::new(server))
}

fn config(key: &hacl::Key, cert: alloc::vec::Vec<u8>) -> Arc<ServerConfig> {
    let certified = CertifiedKey::new(vec![CertificateDer::from(cert)], Arc::new(key.clone()));
    let mut c = ServerConfig::builder_with_details(Arc::new(hacl::provider()), Arc::new(Clock))
        .with_protocol_versions(&[&rustls::version::TLS13])
        .unwrap()
        .with_no_client_auth()
        .with_cert_resolver(Arc::new(Only(Arc::new(certified))));
    c.send_tls13_tickets = 0; // no session is taken up again, and nothing comes before the handshake
    c.alpn_protocols = vec![b"http/1.1".to_vec()];
    Arc::new(c)
}

/// Makes the certificate, once the machine has its addresses (n of them, 4 bytes each)
/// and the time. out gets it (DER); its length comes back, or 0 if it is longer than room.
/// # Safety
/// s is tls_start's; ips has 4 * n bytes, and out has room.
#[no_mangle]
pub unsafe extern "C" fn tls_certificate(s: *mut Server, ips: *const [u8; 4], n: usize, out: *mut u8, room: usize) -> usize {
    let s = unsafe { &mut *s };
    let ips = if n == 0 { &[] } else { unsafe { slice::from_raw_parts(ips, n) } };
    let mut serial = [0; 16];
    serial.copy_from_slice(&random()[..16]);
    let der = cert::make(&s.key, &s.info, serial, ips, unsafe { tls_time() });
    if der.len() > room {
        return 0;
    }
    unsafe { ptr::copy_nonoverlapping(der.as_ptr(), out, der.len()) };
    let n = der.len();
    s.config = config(&s.key, der);
    n
}

/// A connection, and how many records without text have come.
pub struct Conn {
    tls: UnbufferedServerConnection,
    quiet: u8,
    held: usize, // whole records at the front that rustls has read and still needs: parts of a message
}

/// More of those end the connection. A client has its hello, "change cipher spec", its Finished and
/// a goodbye to send, once each, and maybe a new key. Every new key costs three HKDFs, for 27 bytes
/// from somebody who has shown no token, and a hello in thousands of pieces is read again with each.
const QUIET: u8 = 32;

/// A connection somebody has made. It is freed with tls_drop, or by throwing away its memory.
/// # Safety
/// s is tls_start's, after tls_certificate.
#[no_mangle]
pub unsafe extern "C" fn tls_accept(s: *const Server) -> *mut Conn {
    let s = unsafe { &*s };
    Box::into_raw(Box::new(Conn { tls: UnbufferedServerConnection::new(s.config.clone()).unwrap(), quiet: 0, held: 0 }))
}

/// # Safety
/// c is tls_accept's, and isn't used again.
#[no_mangle]
pub unsafe extern "C" fn tls_drop(c: *mut Conn) {
    drop(unsafe { Box::from_raw(c) })
}

pub const TLS_WAIT: i32 = 0; // more has to come first
pub const TLS_OPEN: i32 = 1; // the handshake is done: tls_write works
pub const TLS_ENDED: i32 = 2; // the other side sends no more. tls_write works
pub const TLS_FULL: i32 = 3; // text or out has no room for what is next: empty them, and call again
pub const TLS_FAILED: i32 = -1; // the connection is over. out has the alert to send

#[repr(C)]
pub struct Step {
    pub received: *mut u8, // from TCP. Changed in place
    pub received_len: usize,
    pub out: *mut u8, // for TCP
    pub out_room: usize,
    pub text: *mut u8, // what the other side said
    pub text_room: usize,
    // the results
    pub used: usize, // of received: take them away from its front before the next call
    pub out_len: usize,
    pub text_len: usize,
}

/// Takes what TCP received as far as it goes.
/// # Safety
/// c is tls_accept's, and the three buffers of s are apart from each other.
#[no_mangle]
pub unsafe extern "C" fn tls_step(c: *mut Conn, s: *mut Step) -> i32 {
    let (c, s) = unsafe { (&mut *c, &mut *s) };
    let received = unsafe { slice::from_raw_parts_mut(s.received, s.received_len) };
    let out = unsafe { slice::from_raw_parts_mut(s.out, s.out_room) };
    let text = unsafe { slice::from_raw_parts_mut(s.text, s.text_room) };
    (s.used, s.out_len, s.text_len) = (0, 0, 0);
    let mut failed = false;
    let mut end = c.held.min(received.len()); // rustls gets one record more each time, so that they can be counted
    let mut whole = end; // how far that is whole records
    let mut before = None; // the text there was before that record
    loop {
        // once it failed, only the alert is left to fetch. rustls may still hold places in these bytes
        let UnbufferedStatus { discard, state } = c.tls.process_tls_records(&mut received[s.used..end]);
        let mut done = None;
        match state {
            Ok(ConnectionState::EncodeTlsData(mut e)) => match e.encode(&mut out[s.out_len..]) {
                Ok(n) => s.out_len += n,
                // rustls gives each of these only once, so out has to have room for a whole handshake
                Err(EncodeError::InsufficientSize(_) | EncodeError::AlreadyEncoded) => return TLS_FAILED,
            },
            Ok(ConnectionState::TransmitTlsData(t)) => t.done(), // the caller sends out, whatever comes next
            Ok(ConnectionState::ReadTraffic(mut r)) => {
                while let Some(n) = r.peek_len() {
                    if n.get() > text.len() - s.text_len {
                        done = Some(TLS_FULL);
                        break;
                    }
                    if let Some(Ok(record)) = r.next_record() {
                        text[s.text_len..][..n.get()].copy_from_slice(record.payload);
                        s.text_len += n.get();
                    }
                }
            }
            Ok(ConnectionState::BlockedHandshake) => done = Some(if failed { TLS_FAILED } else { TLS_WAIT }),
            Ok(ConnectionState::WriteTraffic(_)) => done = Some(if failed { TLS_FAILED } else { TLS_OPEN }),
            Ok(ConnectionState::PeerClosed | ConnectionState::Closed) => done = Some(TLS_ENDED),
            Ok(_) => return TLS_FAILED, // early data, which is off
            Err(_) if failed => return TLS_FAILED,
            Err(_) => failed = true,
        }
        if !failed {
            s.used += discard;
        }
        let Some(d) = done else { continue };
        if (d == TLS_OPEN || d == TLS_WAIT) && before.take() == Some(s.text_len) {
            c.quiet += 1;
            if c.quiet > QUIET {
                return TLS_FAILED;
            }
        }
        if !(d == TLS_OPEN || d == TLS_WAIT) || end == received.len() {
            c.held = whole.max(s.used) - s.used;
            return d;
        }
        let next = &received[end..];
        let n = if next.len() < 5 { next.len() } else { 5 + usize::from(u16::from_be_bytes([next[3], next[4]])) };
        if n <= next.len() && next.len() >= 5 {
            whole = end + n;
            before = Some(s.text_len);
        }
        end += n.min(next.len());
    }
}

/// The room that tls_write needs for n bytes: every record takes up to 512 more, and 22.
#[no_mangle]
pub extern "C" fn tls_room(n: usize) -> usize {
    n + (n / 16384 + 1) * (512 + 22)
}

/// Encrypts text into out (tls_room bytes at least) and returns how long it got; 0: the
/// connection isn't open. end: also say that no more comes.
/// # Safety
/// c is tls_accept's, after TLS_OPEN; text and out are apart from each other.
#[no_mangle]
pub unsafe extern "C" fn tls_write(c: *mut Conn, text: *const u8, n: usize, end: bool, out: *mut u8, room: usize) -> usize {
    let c = unsafe { &mut *c };
    let text = if n == 0 { &[][..] } else { unsafe { slice::from_raw_parts(text, n) } };
    let out = unsafe { slice::from_raw_parts_mut(out, room) };
    let mut len = 0;
    loop {
        match c.tls.process_tls_records(&mut []).state {
            // rustls has something to say first, such as a new key
            Ok(ConnectionState::EncodeTlsData(mut e)) => match e.encode(&mut out[len..]) {
                Ok(n) => len += n,
                Err(_) => return 0,
            },
            Ok(ConnectionState::TransmitTlsData(t)) => t.done(),
            Ok(ConnectionState::PeerClosed) => {}
            Ok(ConnectionState::WriteTraffic(mut w)) => {
                if !text.is_empty() {
                    match w.encrypt(text, &mut out[len..]) {
                        Ok(n) => len += n,
                        Err(_) => return 0,
                    }
                }
                if end {
                    match w.queue_close_notify(&mut out[len..]) {
                        Ok(n) => len += n,
                        Err(_) => return 0,
                    }
                }
                return len;
            }
            _ => return 0,
        }
    }
}

// For the published test vectors only (tests/tls_test.c). Left out of the image.
#[cfg(feature = "vectors")]
mod vectors;
