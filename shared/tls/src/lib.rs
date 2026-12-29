//! HTTPS for the no-OS image, the same for x86-64 and ARM64: rustls speaks TLS 1.3, HACL* does the crypto
//! (hacl.rs). This file is the server and a connection of it. image.rs is what the image calls, and moves
//! the bytes to and from TCP. There is no operating system below. The image gives the CPU's random
//! numbers, the time and a way out (`extern "C"`). Everything runs on one core.
//!
//! Whatever goes wrong inside ends in tls_abort, which must not return: no memory left, or
//! a fault in here. image.rs goes back to before the call, and drops the connection with all its
//! memory. What the other side sends never leads there by itself. It leads to
//! Next::Failed and an alert.
#![no_std]
#![deny(unsafe_op_in_unsafe_fn)]

extern crate alloc;

mod cert;
mod hacl;
mod random;
// The published test vectors, and the server of tests/tls_test.c, have a program around them instead of the image
#[cfg(not(feature = "vectors"))]
mod image;
#[cfg(not(feature = "vectors"))]
mod pool;
#[cfg(feature = "vectors")]
mod vectors;

use alloc::{sync::Arc, vec, vec::Vec};
use core::alloc::{GlobalAlloc, Layout};

#[cfg(not(feature = "vectors"))]
use pool::{tls_alloc, tls_free};
#[cfg(feature = "vectors")]
use vectors::{tls_alloc, tls_free};

use rustls::pki_types::{CertificateDer, UnixTime};
use rustls::server::{ClientHello, ResolvesServerCert, UnbufferedServerConnection};
use rustls::sign::CertifiedKey;
use rustls::unbuffered::{ConnectionState, EncodeError, UnbufferedStatus};
use rustls::ServerConfig;

extern "C" {
    /// Seconds since 1970.
    fn plat_unix_time() -> u64;
    fn tls_abort() -> !;
}

/// Why a call ends in tls_abort: 0, no memory; 1, no random number; 2, anything else. In the order of the image's counters.
static mut CAUSE: usize = 2;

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

/// 32 bytes that nobody can guess.
fn random() -> [u8; 32] {
    let mut b = [0; 32];
    random::draw(&mut b);
    b
}

#[derive(Debug)]
struct Clock;

impl rustls::time_provider::TimeProvider for Clock {
    fn current_time(&self) -> Option<UnixTime> {
        Some(UnixTime::since_unix_epoch(core::time::Duration::from_secs(unsafe { plat_unix_time() })))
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

impl Server {
    /// Makes the server's key, and gives its public half as a SubjectPublicKeyInfo, whose SHA-256 is what gets
    /// measured. After random::start.
    pub fn new() -> (Self, [u8; 91]) {
        let (key, point) = hacl::Key::new();
        let info = cert::public_key_info(&point).try_into().unwrap();
        (Self { config: config(&key, vec![]), key, info }, info)
    }

    /// Makes the certificate (DER), once the machine has its addresses and the time.
    pub fn certificate(&mut self, ips: &[[u8; 4]]) -> Vec<u8> {
        let mut serial = [0; 16];
        serial.copy_from_slice(&random()[..16]);
        let der = cert::make(&self.key, &self.info, serial, ips, unsafe { plat_unix_time() });
        self.config = config(&self.key, der.clone());
        der
    }
}

fn config(key: &hacl::Key, cert: Vec<u8>) -> Arc<ServerConfig> {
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

/// Records that one step takes. A record of one byte costs nearly as much as one of 1,000, and a buffer full of them would
/// hold up everybody's answers. The 128 kB that TCP has room for (image.rs) are 128 records of 1 kB, so a client whose
/// records are that long never waits for this.
pub const RECORDS: usize = 128;

/// What a step found. The numbers are for tests/tls_test.c.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Next {
    Wait = 0,    // more has to come first
    Open = 1,    // the handshake is done: write works
    Ended = 2,   // the other side sends no more. write works
    Full = 3,    // text or out has no room for what is next: empty them, and call again
    Failed = -1, // the connection is over. out has the alert to send
}

pub struct Step {
    pub next: Next,
    pub used: usize, // of received: take them away from its front before the next step
    pub out: usize,  // bytes in out, for TCP
    pub text: usize, // bytes in text
    pub more: bool,  // whole records are left, for the next step
}

/// What a record adds to its text at the most: filling, its type, its tag and its head.
pub const MORE: usize = 512 + 22;

impl Conn {
    /// A connection somebody has made. After Server::certificate.
    pub fn new(s: &Server) -> Self {
        Self { tls: UnbufferedServerConnection::new(s.config.clone()).unwrap(), quiet: 0, held: 0 }
    }

    /// Takes what TCP received as far as it goes. received is changed in place. out is for TCP, and has room for a
    /// whole handshake. text gets what the other side said.
    pub fn step(&mut self, received: &mut [u8], out: &mut [u8], text: &mut [u8]) -> Step {
        let mut s = Step { next: Next::Failed, used: 0, out: 0, text: 0, more: false };
        s.next = self.take(received, out, text, &mut s);
        s
    }

    fn take(&mut self, received: &mut [u8], out: &mut [u8], text: &mut [u8], s: &mut Step) -> Next {
        let mut failed = false;
        let mut end = self.held.min(received.len()); // rustls gets one record more each time, so that they can be counted
        let mut whole = end; // how far that is whole records
        let mut before = None; // the text there was before that record
        let mut records = 0;
        loop {
            // once it failed, only the alert is left to fetch. rustls may still hold places in these bytes
            let UnbufferedStatus { discard, state } = self.tls.process_tls_records(&mut received[s.used..end]);
            let mut done = None;
            match state {
                Ok(ConnectionState::EncodeTlsData(mut e)) => match e.encode(&mut out[s.out..]) {
                    Ok(n) => s.out += n,
                    // rustls gives each of these only once, so out has to have room for a whole handshake
                    Err(EncodeError::InsufficientSize(_) | EncodeError::AlreadyEncoded) => return Next::Failed,
                },
                Ok(ConnectionState::TransmitTlsData(t)) => t.done(), // the caller sends out, whatever comes next
                Ok(ConnectionState::ReadTraffic(mut r)) => {
                    while let Some(n) = r.peek_len() {
                        if n.get() > text.len() - s.text {
                            done = Some(Next::Full);
                            break;
                        }
                        if let Some(Ok(record)) = r.next_record() {
                            text[s.text..][..n.get()].copy_from_slice(record.payload);
                            s.text += n.get();
                        }
                    }
                }
                Ok(ConnectionState::BlockedHandshake) => done = Some(if failed { Next::Failed } else { Next::Wait }),
                Ok(ConnectionState::WriteTraffic(_)) => done = Some(if failed { Next::Failed } else { Next::Open }),
                Ok(ConnectionState::PeerClosed | ConnectionState::Closed) => done = Some(Next::Ended),
                Ok(_) => return Next::Failed, // early data, which is off
                Err(_) if failed => return Next::Failed,
                Err(_) => failed = true,
            }
            if !failed {
                s.used += discard;
            }
            let Some(d) = done else { continue };
            if (d == Next::Open || d == Next::Wait) && before.take() == Some(s.text) {
                self.quiet += 1;
                if self.quiet > QUIET {
                    return Next::Failed;
                }
            }
            if !(d == Next::Open || d == Next::Wait) || end == received.len() {
                self.held = whole.max(s.used) - s.used;
                return d;
            }
            let next = &received[end..];
            let n = if next.len() < 5 { next.len() } else { 5 + usize::from(u16::from_be_bytes([next[3], next[4]])) };
            if n <= next.len() && next.len() >= 5 {
                if records == RECORDS {
                    s.more = true;
                    self.held = whole.max(s.used) - s.used;
                    return d;
                }
                records += 1;
                whole = end + n;
                before = Some(s.text);
            }
            end += n.min(next.len());
        }
    }

    /// Encrypts text into out, which has room for it and for MORE each time 16384 bytes begin, and gives how long it got; 0:
    /// the connection isn't open. end: also say that no more comes.
    pub fn write(&mut self, text: &[u8], end: bool, out: &mut [u8]) -> usize {
        let mut len = 0;
        loop {
            match self.tls.process_tls_records(&mut []).state {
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
}
