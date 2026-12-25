//! Opening the session, and what goes on inside it.

use core::ffi::c_void;

use ring::aead::{Aad, LessSafeKey, Nonce, UnboundKey, AES_256_GCM};
use ring::agreement::{agree_ephemeral, EphemeralPrivateKey, UnparsedPublicKey as Point, ECDH_P384};
use ring::digest::{digest, SHA384};
use ring::rand::{SecureRandom, SystemRandom};
use ring::signature::{UnparsedPublicKey, ECDSA_P384_SHA384_FIXED};
use ring::{hkdf, hmac};
use rustls_pki_types::{alg_id, AlgorithmIdentifier, CertificateDer, InvalidSignature, SignatureVerificationAlgorithm, UnixTime};
use zeroize::Zeroize;

use crate::{expand, keys::CardKeys, u16le, u32le};

/// The most that the GPU's buffer takes, NVIDIA's header of 12 bytes included.
pub const FRAME: usize = 0x1200;
const HEAD: usize = 12;
const RECORD: usize = 6; // the session's number, a length
const HASH: usize = 48;
const SIGNATURE: usize = 96;
const POINT: usize = 96;
const MOST_CHAIN: usize = 0x1000;
const CHUNK: usize = 0x1000; // for one GET_CERTIFICATE, as NVIDIA's driver asks

/// NVIDIA's certificate that vouches for every GB202, checked up to NVIDIA's root by the tests
/// (server/internal/attest/verify): no other chip has one from it.
static GB202: &[u8] = include_bytes!("../gb202.der");

/// Why there is no session. The numbers are part of the interface (cc.h).
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The way to the GPU failed.
    Way = -1,
    /// An answer of the wrong form.
    Answer = -2,
    /// The GPU answers with an error.
    Refused = -3,
    /// Another version, capability or algorithm than this chip has today.
    Choice = -4,
    /// The certificates don't lead to NVIDIA's for a GB202.
    Certificate = -5,
    /// The key exchange isn't signed by the certified key.
    Signature = -6,
    /// The GPU asks the host for a certificate, and TIE has none.
    HostLogin = -7,
    /// The two sides have different secrets.
    Secret = -8,
    /// A record or a message that is not the next one: changed, repeated or missing.
    Record = -9,
    /// No random numbers.
    Random = -10,
    /// A key has done all it may.
    Spent = -11,
    /// The call makes no sense now, or a buffer is too small.
    Call = -12,
    /// The firmware's next message isn't there yet. Ask again; nothing was counted.
    NotYet = -13,
}
type Result<T> = core::result::Result<T, Error>;

/// How a frame gets to the GPU and its answer back: `frame` holds `FRAME` bytes of the caller's
/// own memory, `len` of them the request. It returns the answer's length, or less than 0.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Way {
    pub context: *mut c_void,
    pub exchange: extern "C" fn(context: *mut c_void, frame: *mut u8, len: usize) -> isize,
}

/// One direction of the session.
struct Direction {
    secret: [u8; HASH],
    key: Option<LessSafeKey>,
    iv: [u8; 12],
    next: u64,
}

const NONE: Direction = Direction { secret: [0; HASH], key: None, iv: [0; 12], next: 0 };

fn labelled(secret: &[u8], label: &[u8], context: &[u8], out: &mut [u8]) {
    let n = (out.len() as u16).to_le_bytes();
    expand(hkdf::HKDF_SHA384, secret, &[&n, b"spdm1.1 ", label, context], out)
}

impl Direction {
    fn new(secret: [u8; HASH]) -> Self {
        let (mut key, mut iv) = ([0; 32], [0; 12]);
        labelled(&secret, b"key", b"", &mut key);
        labelled(&secret, b"iv", b"", &mut iv);
        let d = Direction { secret, key: UnboundKey::new(&AES_256_GCM, &key).ok().map(LessSafeKey::new), iv, next: 0 };
        key.zeroize();
        d
    }

    fn update(&mut self) {
        let mut next = [0; HASH];
        labelled(&self.secret, b"traffic upd", b"", &mut next);
        self.secret.zeroize();
        *self = Direction::new(next);
    }

    fn step(&mut self) -> Result<(&LessSafeKey, Nonce)> {
        let mut iv = self.iv;
        for (b, n) in iv.iter_mut().zip(self.next.to_le_bytes()) {
            *b ^= n;
        }
        self.next = self.next.checked_add(1).ok_or(Error::Spent)?;
        Ok((self.key.as_ref().ok_or(Error::Call)?, Nonce::assume_unique_for_key(iv)))
    }
}

/// All that a session needs, in the caller's memory: `cc_size` bytes, 16 aligned, private.
pub struct Cc {
    way: Way,
    open: bool,
    id: u32,
    request: Direction,
    response: Direction,
    frame: [u8; FRAME],
    pub(crate) keys: CardKeys,
    /// What the GPU signed when the session was opened, and the signature behind it.
    said: [u8; 1024],
    said_len: usize,
    /// Its two certificates, one behind the other.
    certs: [u8; MOST_CHAIN],
    certs_len: usize,
}

/// What both sides have said, for the hash that is signed.
struct Transcript {
    b: [u8; 1024],
    n: usize,
}

impl Transcript {
    fn add(&mut self, more: &[u8]) -> Result<()> {
        self.b.get_mut(self.n..self.n + more.len()).ok_or(Error::Answer)?.copy_from_slice(more);
        self.n += more.len();
        Ok(())
    }
    fn hash(&self) -> ring::digest::Digest {
        digest(&SHA384, &self.b[..self.n])
    }
}

const GET_CERTIFICATE: u8 = 0x82;
const GET_MEASUREMENTS: u8 = 0xe0;
const KEY_EXCHANGE: u8 = 0xe4;
const FINISH: u8 = 0xe5;
const HEARTBEAT: u8 = 0xe8;
const KEY_UPDATE: u8 = 0xe9;

// The hello: the version, the capabilities, the algorithms. Ours are what NVIDIA's driver says
// for this chip, and the GPU's are what it answers. One set of each.
const ASK_VERSION: [u8; 4] = [0x10, 0x84, 0, 0];
const ASK_CAPABILITIES: [u8; 12] = [0x11, 0xe1, 0, 0, 0, 31, 0, 0, 0xc2, 0x72, 0, 0];
const CAPABILITIES: [u8; 12] = [0x11, 0x61, 0, 0, 0, 31, 0, 0, 0xf2, 0x73, 0, 0];
const TABLES: [u8; 12] = [2, 0x20, 0x10, 0, 3, 0x20, 2, 0, 5, 0x20, 1, 0]; // ECDHE P-384, AES-256-GCM, the key schedule
const ASK_ALGORITHMS: [u8; 32] = [0x11, 0xe3, 3, 0, 44, 0, 1, 0, 0x80, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
const OPAQUE: [u8; 26] = *b"\x18\x00FTMD\x01\x01\x00\x00\x00\x00\x09\x00\x01\x01\x03\x00\x10\x00\x11\x00\x12\x00\x00\x00";
const CHOSEN: [u8; 17] = *b"\x10\x00FTMD\x01\x01\x00\x00\x00\x00\x04\x00\x01\x00\x00";

/// An answer's head, or what is wrong with it.
fn head(request: &[u8], answer: &[u8], least: usize) -> Result<()> {
    if answer.len() < 4 {
        return Err(Error::Answer);
    }
    if answer[1] == 0x7f {
        return Err(Error::Refused);
    }
    if answer[0] != request[0] || answer[1] != request[1] & 0x7f || answer.len() < least {
        return Err(Error::Answer);
    }
    Ok(())
}

/// The algorithms are the ones asked for. Tables with nothing chosen in them may come along.
fn algorithms(a: &[u8]) -> bool {
    if a.len() < 36 || u16le(a, 4) != a.len() || a[6] != 1 || u32le(a, 8) != 4 || u32le(a, 12) != 0x80 || u32le(a, 16) != 2 || a[32] != 0 || a[33] != 0
        || a.len() != 36 + 4 * a[2] as usize
    {
        return false;
    }
    let mut want = TABLES.chunks(4);
    a[36..].chunks(4).all(|t| t[1] == 0x20 && (t[2..] == [0, 0] || Some(t) == want.next())) && want.next().is_none()
}

/// The certificates one after the other.
fn certificate(b: &[u8]) -> Result<(&[u8], &[u8])> {
    if b.len() < 4 || b[0] != 0x30 || b[1] != 0x82 {
        return Err(Error::Answer);
    }
    let n = 4 + u16::from_be_bytes([b[2], b[3]]) as usize;
    if n > b.len() {
        return Err(Error::Answer);
    }
    Ok(b.split_at(n))
}

/// The two certificates that the GPU gives: the chip's, and the one that signs.
fn certificates(raw: &[u8]) -> Result<(CertificateDer<'_>, CertificateDer<'_>)> {
    let (chip, rest) = certificate(raw)?;
    let (signs, rest) = certificate(rest)?;
    if !rest.is_empty() {
        return Err(Error::Answer);
    }
    Ok((chip.into(), signs.into()))
}

/// Checks them up to `anchor`, and returns the one that signs.
fn trust<'a>(chip: &CertificateDer<'_>, signs: &'a CertificateDer<'_>, anchor: &[u8], now: u64) -> Result<webpki::EndEntityCert<'a>> {
    let anchor = CertificateDer::from(anchor);
    let anchor = webpki::anchor_from_trusted_cert(&anchor).map_err(|_| Error::Certificate)?;
    let signs = webpki::EndEntityCert::try_from(signs).map_err(|_| Error::Certificate)?;
    let now = UnixTime::since_unix_epoch(core::time::Duration::from_secs(now));
    signs
        .verify_for_usage(&[webpki::ring::ECDSA_P384_SHA384], &[anchor], core::slice::from_ref(chip), now, webpki::KeyUsage::client_auth(), None, None)
        .map_err(|_| Error::Certificate)?;
    Ok(signs)
}

/// ECDSA on P-384 with SHA-384 as SPDM writes it, r then s, for webpki, which has the key.
#[derive(Debug)]
struct Fixed;

impl SignatureVerificationAlgorithm for Fixed {
    fn verify_signature(&self, key: &[u8], message: &[u8], signature: &[u8]) -> core::result::Result<(), InvalidSignature> {
        UnparsedPublicKey::new(&ECDSA_P384_SHA384_FIXED, key).verify(message, signature).map_err(|_| InvalidSignature)
    }
    fn public_key_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::ECDSA_P384
    }
    fn signature_alg_id(&self) -> AlgorithmIdentifier {
        alg_id::ECDSA_SHA384
    }
}

impl Cc {
    /// Sends what is in the frame behind its head, `n` bytes, and returns the answer's bytes in there.
    fn exchange(&mut self, kind: u32, n: usize) -> Result<usize> {
        for (i, w) in [kind, n as u32, 0x10].iter().enumerate() {
            self.frame[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
        }
        let got = (self.way.exchange)(self.way.context, self.frame.as_mut_ptr(), HEAD + n);
        let got = usize::try_from(got).map_err(|_| Error::Way)?;
        if got < HEAD || got > FRAME || u32le(&self.frame, 8) != 0x10 || u32le(&self.frame, 0) != kind {
            return Err(Error::Answer);
        }
        let n = u32le(&self.frame, 4) as usize;
        if n > got - HEAD {
            return Err(Error::Answer);
        }
        Ok(n)
    }

    /// One message in the clear.
    fn plain(&mut self, request: &[u8], least: usize) -> Result<&[u8]> {
        self.frame[HEAD..HEAD + request.len()].copy_from_slice(request);
        let n = self.exchange(0, request.len())?;
        let answer = &self.frame[HEAD..HEAD + n];
        head(request, answer, least)?;
        Ok(answer)
    }

    /// One message inside the session. After an error the session is over.
    fn ask(&mut self, request: &[u8], least: usize) -> Result<&[u8]> {
        if !self.open {
            return Err(Error::Call);
        }
        self.open = false;
        let n = request.len();
        let id = self.id;
        let at = HEAD + RECORD;
        self.frame[HEAD..HEAD + 4].copy_from_slice(&id.to_le_bytes());
        self.frame[HEAD + 4..at].copy_from_slice(&((2 + n + 16) as u16).to_le_bytes());
        self.frame[at..at + 2].copy_from_slice(&(n as u16).to_le_bytes());
        self.frame[at + 2..at + 2 + n].copy_from_slice(request);
        let aad: [u8; RECORD] = self.frame[HEAD..at].try_into().map_err(|_| Error::Call)?;
        let (key, nonce) = self.request.step()?;
        let tag = key.seal_in_place_separate_tag(nonce, Aad::from(aad), &mut self.frame[at..at + 2 + n]).map_err(|_| Error::Call)?;
        self.frame[at + 2 + n..at + 2 + n + 16].copy_from_slice(tag.as_ref());

        let got = self.exchange(1, RECORD + 2 + n + 16)?;
        if got < RECORD + 2 + 16 || u32le(&self.frame, HEAD) != id || u16le(&self.frame, HEAD + 4) != got - RECORD {
            return Err(Error::Record);
        }
        let aad: [u8; RECORD] = self.frame[HEAD..at].try_into().map_err(|_| Error::Call)?;
        let (key, nonce) = self.response.step()?;
        let text = key.open_in_place(nonce, Aad::from(aad), &mut self.frame[at..HEAD + got]).map_err(|_| Error::Record)?;
        let n = u16le(text, 0);
        let answer = text.get(2..2 + n).ok_or(Error::Record)?;
        head(request, answer, least)?;
        self.open = true;
        Ok(answer)
    }

    fn start(&mut self, anchor: &[u8], now: u64) -> Result<()> {
        let mut th = Transcript { b: [0; 1024], n: 0 };
        let v = self.plain(&ASK_VERSION, 6)?;
        if v.len() != 6 + 2 * v[5] as usize {
            return Err(Error::Answer);
        }
        if !v[6..].chunks(2).any(|v| v[1] == 0x11) {
            return Err(Error::Choice);
        }
        th.add(&ASK_VERSION)?;
        th.add(v)?;
        let c = self.plain(&ASK_CAPABILITIES, 12)?;
        if c[4..] != CAPABILITIES[4..] {
            return Err(Error::Choice);
        }
        th.add(&ASK_CAPABILITIES)?;
        th.add(c)?;
        let mut ask = [0; 44];
        ask[..32].copy_from_slice(&ASK_ALGORITHMS);
        ask[32..].copy_from_slice(&TABLES);
        let a = self.plain(&ask, 36)?;
        if !algorithms(a) {
            return Err(Error::Choice);
        }
        th.add(&ask)?;
        th.add(a)?;

        // length 2, reserved 2, the root's hash, then the certificates
        let mut chain = [0; MOST_CHAIN];
        let (mut have, mut want) = (0, CHUNK);
        loop {
            let (o, w) = ((have as u16).to_le_bytes(), (want as u16).to_le_bytes());
            let p = self.plain(&[0x11, GET_CERTIFICATE, 0, 0, o[0], o[1], w[0], w[1]], 8)?;
            let (n, left) = (u16le(p, 4), u16le(p, 6));
            if n == 0 || n > want || p.len() != 8 + n || p[2] & 15 != 0 || have + n + left > MOST_CHAIN {
                return Err(Error::Answer);
            }
            chain[have..have + n].copy_from_slice(&p[8..]);
            have += n;
            if left == 0 {
                break;
            }
            want = left.min(CHUNK);
        }
        let chain = &chain[..have];
        if have < 4 + HASH || u16le(chain, 0) != have {
            return Err(Error::Answer);
        }
        let (chip, signs) = certificates(&chain[4 + HASH..])?;
        let signs = trust(&chip, &signs, anchor, now)?;

        let random = SystemRandom::new();
        let mine = EphemeralPrivateKey::generate(&ECDH_P384, &random).map_err(|_| Error::Random)?;
        let mut ask = [0; 40 + POINT + OPAQUE.len()];
        ask[..6].copy_from_slice(&[0x11, KEY_EXCHANGE, 0, 0, 0xff, 0xff]); // no summary of measurements, slot 0; our half of the number
        random.fill(&mut ask[8..40]).map_err(|_| Error::Random)?;
        ask[40..40 + POINT].copy_from_slice(&mine.compute_public_key().map_err(|_| Error::Random)?.as_ref()[1..]);
        ask[40 + POINT..].copy_from_slice(&OPAQUE);
        const SIGNED: usize = 40 + POINT + CHOSEN.len() + 1;
        let r = self.plain(&ask, 8)?;
        if r[6] != 0 {
            return Err(Error::HostLogin);
        }
        if r.len() != SIGNED + SIGNATURE + HASH || r[2] != 4 || r[40 + POINT..SIGNED - 1] != CHOSEN || !(0x10..=0x12).contains(&r[SIGNED - 1]) {
            return Err(Error::Answer);
        }
        let (signed, rest) = r.split_at(SIGNED);
        let (signature, proof) = rest.split_at(SIGNATURE);
        th.add(digest(&SHA384, chain).as_ref())?;
        th.add(&ask)?;
        th.add(signed)?;
        signs.verify_signature(&Fixed, &th.b[..th.n], signature).map_err(|_| Error::Signature)?;
        th.add(signature)?;
        let said = th.n;
        let mut theirs = [4; 1 + POINT];
        theirs[1..].copy_from_slice(&signed[40..40 + POINT]);
        let mut handshake = [0; HASH];
        agree_ephemeral(mine, &Point::new(&ECDH_P384, &theirs), |shared| extract(&[0; HASH], shared, &mut handshake)).map_err(|_| Error::Answer)?;
        let id = u32::from(signed[4]) << 16 | u32::from(signed[5]) << 24 | 0xffff;

        let th1 = th.hash();
        let (mut request, mut response, mut finished) = ([0; HASH], [0; HASH], [0; HASH]);
        labelled(&handshake, b"req hs data", th1.as_ref(), &mut request);
        labelled(&handshake, b"rsp hs data", th1.as_ref(), &mut response);
        labelled(&response, b"finished", b"", &mut finished);
        hmac::verify(&hmac::Key::new(hmac::HMAC_SHA384, &finished), th1.as_ref(), proof).map_err(|_| Error::Secret)?;
        th.add(proof)?;

        labelled(&request, b"finished", b"", &mut finished);
        let mut ask = [0; 4 + HASH];
        ask[..2].copy_from_slice(&[0x11, FINISH]);
        th.add(&ask[..4])?;
        ask[4..].copy_from_slice(hmac::sign(&hmac::Key::new(hmac::HMAC_SHA384, &finished), th.hash().as_ref()).as_ref());
        finished.zeroize();
        th.add(&ask[4..])?;
        self.id = id;
        self.request = Direction::new(request);
        self.response = Direction::new(response);
        self.open = true;
        let r = self.ask(&ask, 4)?;
        if r.len() != 4 {
            self.open = false;
            return Err(Error::Answer);
        }
        th.add(r)?;
        self.said[..said].copy_from_slice(&th.b[..said]);
        self.said_len = said;
        self.certs[..have - 4 - HASH].copy_from_slice(&chain[4 + HASH..]);
        self.certs_len = have - 4 - HASH;

        let th2 = th.hash();
        let (mut derived, mut master, mut export) = ([0; HASH], [0; HASH], [0; HASH]);
        labelled(&handshake, b"derived", b"", &mut derived);
        extract(&derived, &[0; HASH], &mut master);
        labelled(&master, b"req app data", th2.as_ref(), &mut request);
        labelled(&master, b"rsp app data", th2.as_ref(), &mut response);
        labelled(&master, b"exp master", th2.as_ref(), &mut export);
        self.request = Direction::new(request);
        self.response = Direction::new(response);
        self.keys = CardKeys::new(&export);
        for s in [&mut handshake, &mut derived, &mut master, &mut export, &mut request, &mut response] {
            s.zeroize();
        }
        Ok(())
    }

    fn rekey(&mut self) -> Result<()> {
        if !self.open {
            return Err(Error::Call);
        }
        let mut tag = [0; 2];
        SystemRandom::new().fill(&mut tag).map_err(|_| Error::Random)?;
        self.response.update(); // the answer comes with the new key already
        for (op, tag) in [(2, tag[0]), (3, tag[1])] {
            let r = self.ask(&[0x11, KEY_UPDATE, op, tag], 4)?;
            if r.len() != 4 || r[2..] != [op, tag] {
                self.open = false;
                return Err(Error::Answer);
            }
            if op == 2 {
                self.request.update();
            }
        }
        Ok(())
    }
}

/// HKDF-Extract is an HMAC with the salt as its key.
fn extract(salt: &[u8; HASH], secret: &[u8], out: &mut [u8; HASH]) {
    out.copy_from_slice(hmac::sign(&hmac::Key::new(hmac::HMAC_SHA384, salt), secret).as_ref())
}

fn code(r: Result<usize>) -> isize {
    match r {
        Ok(n) => n as isize,
        Err(e) => e as i32 as isize,
    }
}

/// How many bytes a `Cc` has.
#[no_mangle]
pub extern "C" fn cc_size() -> usize {
    core::mem::size_of::<Cc>()
}

/// Opens a session; 0, or an `Error`. `now` is the time in seconds since 1970, for the
/// certificates. `s` need not be anything before.
///
/// # Safety
/// `s` has `cc_size` bytes, 16 aligned, that nothing else uses.
#[no_mangle]
pub unsafe extern "C" fn cc_open(s: *mut Cc, way: &Way, now: u64) -> isize {
    open(s, way, now, GB202)
}

/// The same with another certificate to trust, for the tests; the image doesn't link it.
///
/// # Safety
/// As cc_open, and `anchor` has `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn cc_open_test(s: *mut Cc, way: &Way, now: u64, anchor: *const u8, len: usize) -> isize {
    open(s, way, now, core::slice::from_raw_parts(anchor, len))
}

unsafe fn open(s: *mut Cc, way: &Way, now: u64, anchor: &[u8]) -> isize {
    core::ptr::write_bytes(s as *mut u8, 0, core::mem::size_of::<Cc>());
    let p = core::ptr::addr_of_mut!((*s).way);
    p.write(*way);
    core::ptr::addr_of_mut!((*s).open).write(false);
    core::ptr::addr_of_mut!((*s).request).write(NONE);
    core::ptr::addr_of_mut!((*s).response).write(NONE);
    core::ptr::addr_of_mut!((*s).keys).write(CardKeys::none());
    let s = &mut *s;
    let r = s.start(anchor, now);
    if r.is_err() {
        s.open = false;
        s.keys = CardKeys::none();
        (s.said_len, s.certs_len) = (0, 0);
    }
    code(r.map(|_| 0))
}

/// The GPU's signed report over a nonce, as `tie verify` takes it: the request, then the answer.
/// Returns its length.
///
/// # Safety
/// `out` has `most` bytes.
#[no_mangle]
pub unsafe extern "C" fn cc_report(s: &mut Cc, nonce: &[u8; 32], out: *mut u8, most: usize) -> isize {
    let mut ask = [0; 37];
    ask[..4].copy_from_slice(&[0x11, GET_MEASUREMENTS, 1, 0xff]); // signed, all of them, slot 0
    ask[4..36].copy_from_slice(nonce);
    let out = core::slice::from_raw_parts_mut(out, most);
    code(s.ask(&ask, 8).and_then(|r| {
        let n = ask.len() + r.len();
        let to = out.get_mut(..n).ok_or(Error::Call)?;
        to[..ask.len()].copy_from_slice(&ask);
        to[ask.len()..].copy_from_slice(r);
        Ok(n)
    }))
}

fn give(from: &[u8], out: &mut [u8]) -> Result<usize> {
    if from.is_empty() {
        return Err(Error::Call);
    }
    out.get_mut(..from.len()).ok_or(Error::Call)?.copy_from_slice(from);
    Ok(from.len())
}

/// What the GPU signed when the session was opened: all messages up to its half of the key
/// exchange, then the signature's 96 bytes. Our random number and our half of the exchange are
/// in it, so it is this session's and no other's. Nothing in it is secret. Returns the length.
///
/// # Safety
/// `out` has `most` bytes.
#[no_mangle]
pub unsafe extern "C" fn cc_said(s: &Cc, out: *mut u8, most: usize) -> isize {
    code(give(&s.said[..s.said_len], core::slice::from_raw_parts_mut(out, most)))
}

/// The two certificates that the GPU gave (DER), the chip's and then the one that signs, one
/// behind the other. Returns the length.
///
/// # Safety
/// `out` has `most` bytes.
#[no_mangle]
pub unsafe extern "C" fn cc_certificates(s: &Cc, out: *mut u8, most: usize) -> isize {
    code(give(&s.certs[..s.certs_len], core::slice::from_raw_parts_mut(out, most)))
}

/// Tells the GPU that we are still here: at the latest every 4 seconds.
#[no_mangle]
pub extern "C" fn cc_heartbeat(s: &mut Cc) -> isize {
    let r = s.ask(&[0x11, HEARTBEAT, 0, 0], 4).map(|r| r.len());
    if matches!(r, Ok(n) if n != 4) {
        s.open = false;
        return Error::Answer as i32 as isize;
    }
    code(r.map(|_| 0))
}

/// New keys for the session's own messages.
#[no_mangle]
pub extern "C" fn cc_rekey(s: &mut Cc) -> isize {
    let r = s.rekey();
    if r.is_err() {
        s.open = false;
    }
    code(r.map(|_| 0))
}
