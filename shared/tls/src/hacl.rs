//! rustls's crypto provider on HACL*. One of each: AES-128-GCM with SHA-256, or, on ARM64,
//! ChaCha20-Poly1305 with it (HACL*'s AES-GCM is assembly for x86-64); X25519;
//! ECDSA on P-256. Nothing in here computes any crypto. It hands bytes to HACL*'s
//! proven functions, and puts what they return in the form that TLS writes.

use alloc::{boxed::Box, sync::Arc, vec, vec::Vec};

use rustls::crypto::cipher::{
    make_tls13_aad, AeadKey, InboundOpaqueMessage, InboundPlainMessage, Iv, MessageDecrypter, MessageEncrypter, Nonce, OutboundOpaqueMessage,
    OutboundPlainMessage, PrefixedPayload, Tls13AeadAlgorithm, UnsupportedOperationError,
};
use rustls::crypto::tls13::{Hkdf, HkdfExpander, OkmBlock, OutputLengthError};
use rustls::crypto::{
    hash, hmac, ActiveKeyExchange, CipherSuiteCommon, CryptoProvider, GetRandomFailed, KeyProvider, SecureRandom, SharedSecret, SupportedKxGroup,
    WebPkiSupportedAlgorithms,
};
use rustls::pki_types::PrivateKeyDer;
use rustls::sign::{Signer, SigningKey};
use rustls::{
    CipherSuite, ConnectionTrafficSecrets, ContentType, Error, NamedGroup, ProtocolVersion, SignatureAlgorithm, SignatureScheme, SupportedCipherSuite,
    Tls13CipherSuite,
};

use zeroize::Zeroizing;

use crate::random;

#[repr(C)]
struct Sha256State {
    _opaque: [u8; 0],
}

extern "C" {
    fn Hacl_Hash_SHA2_hash_256(out: *mut u8, data: *const u8, len: u32);
    fn Hacl_Hash_SHA2_malloc_256() -> *mut Sha256State;
    fn Hacl_Hash_SHA2_copy_256(s: *mut Sha256State) -> *mut Sha256State;
    fn Hacl_Hash_SHA2_update_256(s: *mut Sha256State, data: *const u8, len: u32) -> u8;
    fn Hacl_Hash_SHA2_digest_256(s: *mut Sha256State, out: *mut u8);
    fn Hacl_Hash_SHA2_free_256(s: *mut Sha256State);
    fn Hacl_HMAC_compute_sha2_256(out: *mut u8, key: *const u8, key_len: u32, data: *const u8, len: u32);
    fn Hacl_HKDF_extract_sha2_256(prk: *mut u8, salt: *const u8, salt_len: u32, ikm: *const u8, ikm_len: u32);
    fn Hacl_HKDF_expand_sha2_256(okm: *mut u8, prk: *const u8, prk_len: u32, info: *const u8, info_len: u32, len: u32);
    fn Hacl_Curve25519_51_secret_to_public(public: *mut u8, secret: *const u8);
    fn Hacl_Curve25519_51_ecdh(out: *mut u8, secret: *const u8, public: *const u8) -> bool;
    fn Hacl_P256_dh_initiator(public: *mut u8, secret: *const u8) -> bool;
    fn Hacl_P256_ecdsa_sign_p256_sha2(signature: *mut u8, len: u32, msg: *const u8, secret: *const u8, nonce: *const u8) -> bool;
    #[cfg(not(target_arch = "aarch64"))]
    fn EverCrypt_AEAD_encrypt_expand_aes128_gcm_no_check(
        key: *const u8, iv: *const u8, iv_len: u32, ad: *const u8, ad_len: u32, plain: *const u8, len: u32, cipher: *mut u8, tag: *mut u8,
    ) -> u8;
    #[cfg(not(target_arch = "aarch64"))]
    fn EverCrypt_AEAD_decrypt_expand_aes128_gcm_no_check(
        key: *const u8, iv: *const u8, iv_len: u32, ad: *const u8, ad_len: u32, cipher: *const u8, len: u32, tag: *const u8, plain: *mut u8,
    ) -> u8;
    #[cfg(target_arch = "aarch64")]
    fn Hacl_AEAD_Chacha20Poly1305_encrypt(
        cipher: *mut u8, tag: *mut u8, plain: *const u8, len: u32, ad: *const u8, ad_len: u32, key: *const u8, nonce: *const u8,
    );
    #[cfg(target_arch = "aarch64")]
    fn Hacl_AEAD_Chacha20Poly1305_decrypt(
        plain: *mut u8, cipher: *const u8, len: u32, ad: *const u8, ad_len: u32, key: *const u8, nonce: *const u8, tag: *const u8,
    ) -> u32;
}

/// The cipher's key.
#[cfg(not(target_arch = "aarch64"))]
pub const KEY: usize = 16;
#[cfg(target_arch = "aarch64")]
pub const KEY: usize = 32;

/// HACL* counts in 32 bits. Nothing here comes near; if it did, the connection ends.
fn len(b: &[u8]) -> u32 {
    u32::try_from(b.len()).unwrap()
}

pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut out = [0; 32];
    unsafe { Hacl_Hash_SHA2_hash_256(out.as_mut_ptr(), data.as_ptr(), len(data)) };
    out
}

pub fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
    let mut out = [0; 32];
    unsafe { Hacl_HMAC_compute_sha2_256(out.as_mut_ptr(), key.as_ptr(), len(key), data.as_ptr(), len(data)) };
    out
}

pub fn hkdf_extract(salt: &[u8], secret: &[u8]) -> [u8; 32] {
    let mut out = [0; 32];
    unsafe { Hacl_HKDF_extract_sha2_256(out.as_mut_ptr(), salt.as_ptr(), len(salt), secret.as_ptr(), len(secret)) };
    out
}

/// RFC 5869 gives at most 255 blocks: the caller asks for no more.
pub fn hkdf_expand(prk: &[u8; 32], info: &[u8], out: &mut [u8]) {
    unsafe { Hacl_HKDF_expand_sha2_256(out.as_mut_ptr(), prk.as_ptr(), 32, info.as_ptr(), len(info), len(out)) };
}

pub fn x25519_public(secret: &[u8; 32]) -> [u8; 32] {
    let mut out = [0; 32];
    unsafe { Hacl_Curve25519_51_secret_to_public(out.as_mut_ptr(), secret.as_ptr()) };
    out
}

/// None: the other side's key is one of the few that give everybody the same secret, zero.
pub fn x25519(secret: &[u8; 32], public: &[u8; 32]) -> Option<[u8; 32]> {
    let mut out = [0; 32];
    unsafe { Hacl_Curve25519_51_ecdh(out.as_mut_ptr(), secret.as_ptr(), public.as_ptr()) }.then_some(out)
}

/// The public point, X and Y; None: that is no private key.
pub fn p256_public(secret: &[u8; 32]) -> Option<[u8; 64]> {
    let mut out = [0; 64];
    unsafe { Hacl_P256_dh_initiator(out.as_mut_ptr(), secret.as_ptr()) }.then_some(out)
}

/// ECDSA with SHA-256, R and S; None: the private key or the nonce is out of range.
pub fn p256_sign(secret: &[u8; 32], nonce: &[u8; 32], msg: &[u8]) -> Option<[u8; 64]> {
    let mut out = [0; 64];
    unsafe { Hacl_P256_ecdsa_sign_p256_sha2(out.as_mut_ptr(), len(msg), msg.as_ptr(), secret.as_ptr(), nonce.as_ptr()) }.then_some(out)
}

/// Encrypts in place. HACL*'s contract lets the output be the input itself, for both ciphers.
#[cfg(not(target_arch = "aarch64"))]
pub fn seal(key: &[u8; KEY], iv: &[u8; 12], ad: &[u8], text: &mut [u8]) -> [u8; 16] {
    let mut tag = [0; 16];
    let p = text.as_mut_ptr();
    let e = unsafe {
        EverCrypt_AEAD_encrypt_expand_aes128_gcm_no_check(key.as_ptr(), iv.as_ptr(), 12, ad.as_ptr(), len(ad), p, len(text), p, tag.as_mut_ptr())
    };
    assert!(e == 0);
    tag
}

/// Decrypts in place; false: it is not what the other side sent.
#[cfg(not(target_arch = "aarch64"))]
pub fn open(key: &[u8; KEY], iv: &[u8; 12], ad: &[u8], text: &mut [u8], tag: &[u8; 16]) -> bool {
    let p = text.as_mut_ptr();
    let e = unsafe {
        EverCrypt_AEAD_decrypt_expand_aes128_gcm_no_check(key.as_ptr(), iv.as_ptr(), 12, ad.as_ptr(), len(ad), p, len(text), tag.as_ptr(), p)
    };
    e == 0
}

#[cfg(target_arch = "aarch64")]
pub fn seal(key: &[u8; KEY], iv: &[u8; 12], ad: &[u8], text: &mut [u8]) -> [u8; 16] {
    let mut tag = [0; 16];
    let p = text.as_mut_ptr();
    unsafe { Hacl_AEAD_Chacha20Poly1305_encrypt(p, tag.as_mut_ptr(), p, len(text), ad.as_ptr(), len(ad), key.as_ptr(), iv.as_ptr()) };
    tag
}

#[cfg(target_arch = "aarch64")]
pub fn open(key: &[u8; KEY], iv: &[u8; 12], ad: &[u8], text: &mut [u8], tag: &[u8; 16]) -> bool {
    let p = text.as_mut_ptr();
    unsafe { Hacl_AEAD_Chacha20Poly1305_decrypt(p, p, len(text), ad.as_ptr(), len(ad), key.as_ptr(), iv.as_ptr(), tag.as_ptr()) == 0 }
}

/// A new private key. A number that is none is thrown away and drawn again, so
/// that each one is as likely as any other.
pub fn p256_secret() -> ([u8; 32], [u8; 64]) {
    loop {
        let secret = random();
        if let Some(public) = p256_public(&secret) {
            return (secret, public);
        }
    }
}

/// A signature as certificates and TLS write it: SEQUENCE { INTEGER r, INTEGER s }.
pub fn p256_sign_der(secret: &[u8; 32], msg: &[u8]) -> Vec<u8> {
    loop {
        if let Some(s) = p256_sign(secret, &random(), msg) {
            return signature_der(&s);
        }
    }
}

pub fn signature_der(rs: &[u8; 64]) -> Vec<u8> {
    let mut out = vec![0x30, 0];
    for n in rs.chunks(32) {
        // no zeros in front, but for one where the first bit would make it negative
        let n = &n[n.iter().position(|b| *b != 0).unwrap_or(31)..];
        let pad = n[0] >> 7;
        out.extend_from_slice(&[2, n.len() as u8 + pad]);
        out.extend_from_slice(&[0][..pad as usize]);
        out.extend_from_slice(n);
    }
    out[1] = out.len() as u8 - 2;
    out
}

// ---------------------------------------------------------------- the provider

#[derive(Debug)]
struct Hacl;

#[cfg(feature = "vectors")]
pub static HASH: &dyn hash::Hash = &Hacl;

static SUITE: Tls13CipherSuite = Tls13CipherSuite {
    // 2^24.5 full records are safe with one key (RFC 8446, 5.5). rustls changes it before
    #[cfg(not(target_arch = "aarch64"))]
    common: CipherSuiteCommon { suite: CipherSuite::TLS13_AES_128_GCM_SHA256, hash_provider: &Hacl, confidentiality_limit: 1 << 24 },
    // with this one the records' numbers would run out first (the same place)
    #[cfg(target_arch = "aarch64")]
    common: CipherSuiteCommon { suite: CipherSuite::TLS13_CHACHA20_POLY1305_SHA256, hash_provider: &Hacl, confidentiality_limit: u64::MAX },
    hkdf_provider: &Hacl,
    aead_alg: &Hacl,
    quic: None,
};

pub fn provider() -> CryptoProvider {
    CryptoProvider {
        cipher_suites: vec![SupportedCipherSuite::Tls13(&SUITE)],
        kx_groups: vec![&Hacl],
        // for the certificates of others: the server asks for none
        signature_verification_algorithms: WebPkiSupportedAlgorithms { all: &[], mapping: &[] },
        secure_random: &Hacl,
        key_provider: &Hacl,
    }
}

impl SecureRandom for Hacl {
    fn fill(&self, buf: &mut [u8]) -> Result<(), GetRandomFailed> {
        for b in buf.chunks_mut(32) {
            b.copy_from_slice(&random()[..b.len()]);
        }
        Ok(())
    }
}

impl KeyProvider for Hacl {
    /// The one key is made here (Key), and none is ever loaded.
    fn load_private_key(&self, _: PrivateKeyDer<'static>) -> Result<Arc<dyn SigningKey>, Error> {
        Err(Error::General("no keys from outside".into()))
    }
}

// SHA-256, a piece at a time

struct Sha256(*mut Sha256State);

// one connection's state is never in two hands: nothing here runs on another core
unsafe impl Send for Sha256 {}
unsafe impl Sync for Sha256 {}

impl Sha256 {
    fn own(s: *mut Sha256State) -> Self {
        assert!(!s.is_null()); // no memory
        Self(s)
    }
}

impl Drop for Sha256 {
    fn drop(&mut self) {
        unsafe { Hacl_Hash_SHA2_free_256(self.0) }
    }
}

impl hash::Hash for Hacl {
    fn start(&self) -> Box<dyn hash::Context> {
        Box::new(Sha256::own(unsafe { Hacl_Hash_SHA2_malloc_256() }))
    }
    fn hash(&self, data: &[u8]) -> hash::Output {
        hash::Output::new(&sha256(data))
    }
    fn output_len(&self) -> usize {
        32
    }
    fn algorithm(&self) -> hash::HashAlgorithm {
        hash::HashAlgorithm::SHA256
    }
}

impl hash::Context for Sha256 {
    fn fork_finish(&self) -> hash::Output {
        let mut out = [0; 32];
        unsafe { Hacl_Hash_SHA2_digest_256(self.0, out.as_mut_ptr()) }; // the state goes on as it was
        hash::Output::new(&out)
    }
    fn fork(&self) -> Box<dyn hash::Context> {
        Box::new(Sha256::own(unsafe { Hacl_Hash_SHA2_copy_256(self.0) }))
    }
    fn finish(self: Box<Self>) -> hash::Output {
        self.fork_finish()
    }
    fn update(&mut self, data: &[u8]) {
        assert!(unsafe { Hacl_Hash_SHA2_update_256(self.0, data.as_ptr(), len(data)) } == 0);
    }
}

// HKDF with SHA-256

struct Expander(Zeroizing<[u8; 32]>);

impl Hkdf for Hacl {
    fn extract_from_zero_ikm(&self, salt: Option<&[u8]>) -> Box<dyn HkdfExpander> {
        self.extract_from_secret(salt, &[0; 32])
    }
    fn extract_from_secret(&self, salt: Option<&[u8]>, secret: &[u8]) -> Box<dyn HkdfExpander> {
        Box::new(Expander(hkdf_extract(salt.unwrap_or(&[0; 32]), secret).into()))
    }
    fn expander_for_okm(&self, okm: &OkmBlock) -> Box<dyn HkdfExpander> {
        let prk: [u8; 32] = okm.as_ref().try_into().unwrap();
        Box::new(Expander(prk.into()))
    }
    fn hmac_sign(&self, key: &OkmBlock, message: &[u8]) -> hmac::Tag {
        hmac::Tag::new(&hmac_sha256(key.as_ref(), message))
    }
}

impl HkdfExpander for Expander {
    fn expand_slice(&self, info: &[&[u8]], output: &mut [u8]) -> Result<(), OutputLengthError> {
        if output.len() > 255 * 32 {
            return Err(OutputLengthError);
        }
        hkdf_expand(&self.0, &info.concat(), output);
        Ok(())
    }
    fn expand_block(&self, info: &[&[u8]]) -> OkmBlock {
        let mut out = [0; 32];
        hkdf_expand(&self.0, &info.concat(), &mut out);
        OkmBlock::new(&out)
    }
    fn hash_len(&self) -> usize {
        32
    }
}

// X25519

struct Exchange {
    secret: Zeroizing<[u8; 32]>,
    public: [u8; 32],
}

impl SupportedKxGroup for Hacl {
    fn start(&self) -> Result<Box<dyn ActiveKeyExchange>, Error> {
        let secret = Zeroizing::new(random());
        let public = x25519_public(&secret);
        Ok(Box::new(Exchange { secret, public }))
    }
    fn name(&self) -> NamedGroup {
        NamedGroup::X25519
    }
}

impl ActiveKeyExchange for Exchange {
    fn complete(self: Box<Self>, peer: &[u8]) -> Result<SharedSecret, Error> {
        let shared = peer.try_into().ok().and_then(|peer| x25519(&self.secret, peer));
        let shared = Zeroizing::new(shared.ok_or(rustls::PeerMisbehaved::InvalidKeyShare)?);
        Ok(SharedSecret::from(&shared[..]))
    }
    fn pub_key(&self) -> &[u8] {
        &self.public
    }
    fn group(&self) -> NamedGroup {
        NamedGroup::X25519
    }
}

// AES-128-GCM or ChaCha20-Poly1305

struct Direction {
    key: Zeroizing<[u8; KEY]>,
    iv: Iv,
}

impl Direction {
    fn new(key: AeadKey, iv: Iv) -> Box<Self> {
        let key: [u8; KEY] = key.as_ref().try_into().unwrap();
        Box::new(Self { key: key.into(), iv })
    }
}

impl Tls13AeadAlgorithm for Hacl {
    fn encrypter(&self, key: AeadKey, iv: Iv) -> Box<dyn MessageEncrypter> {
        Direction::new(key, iv)
    }
    fn decrypter(&self, key: AeadKey, iv: Iv) -> Box<dyn MessageDecrypter> {
        Direction::new(key, iv)
    }
    fn key_len(&self) -> usize {
        KEY
    }
    fn extract_keys(&self, _: AeadKey, _: Iv) -> Result<ConnectionTrafficSecrets, UnsupportedOperationError> {
        Err(UnsupportedOperationError)
    }
}

/// Somebody on the way sees how long a record is, and a streamed answer has a record
/// for each word or so. So every record is filled up with zeros to a multiple of this,
/// as RFC 8446 (5.4) provides for: the other side takes them off again.
const FILL: usize = 512;
/// A record's text and its type: the most that TLS allows.
const MOST: usize = 16384 + 1;

fn filled(text: usize) -> usize {
    (text + 1).next_multiple_of(FILL).min(MOST).max(text + 1)
}

impl MessageEncrypter for Direction {
    fn encrypt(&mut self, m: OutboundPlainMessage<'_>, seq: u64) -> Result<OutboundOpaqueMessage, Error> {
        let inner = filled(m.payload.len());
        let total = inner + 16;
        let mut p = PrefixedPayload::with_capacity(total);
        p.extend_from_chunks(&m.payload);
        p.extend_from_slice(&[m.typ.into()]);
        let mut left = inner - m.payload.len() - 1;
        while left > 0 {
            let n = left.min(FILL);
            p.extend_from_slice(&[0; FILL][..n]);
            left -= n;
        }
        let tag = seal(&self.key, &Nonce::new(&self.iv, seq).0, &make_tls13_aad(total), p.as_mut());
        p.extend_from_slice(&tag);
        Ok(OutboundOpaqueMessage::new(ContentType::ApplicationData, ProtocolVersion::TLSv1_2, p))
    }
    fn encrypted_payload_len(&self, text: usize) -> usize {
        filled(text) + 16
    }
}

impl MessageDecrypter for Direction {
    fn decrypt<'a>(&mut self, mut m: InboundOpaqueMessage<'a>, seq: u64) -> Result<InboundPlainMessage<'a>, Error> {
        let total = m.payload.len();
        let end = total.checked_sub(16).ok_or(Error::DecryptError)?;
        // the tag covers the record's type, but make_tls13_aad takes it for granted (RFC 8446, 5.2)
        if m.typ != ContentType::ApplicationData {
            return Err(Error::DecryptError);
        }
        let (text, tag) = m.payload.split_at_mut(end);
        let tag: &[u8; 16] = (&*tag).try_into().unwrap();
        if !open(&self.key, &Nonce::new(&self.iv, seq).0, &make_tls13_aad(total), text, tag) {
            return Err(Error::DecryptError);
        }
        m.payload.truncate(end);
        m.into_tls13_unpadded_message()
    }
}

// ECDSA on P-256

/// The server's key. It is made here at start, and never leaves this memory.
#[derive(Clone)]
pub struct Key(Arc<Zeroizing<[u8; 32]>>);

impl core::fmt::Debug for Key {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Key")
    }
}

impl Key {
    pub fn new() -> (Self, [u8; 64]) {
        let (secret, public) = p256_secret();
        (Self(Arc::new(secret.into())), public)
    }
    pub fn sign_der(&self, msg: &[u8]) -> Vec<u8> {
        p256_sign_der(&self.0, msg)
    }
}

impl SigningKey for Key {
    fn choose_scheme(&self, offered: &[SignatureScheme]) -> Option<Box<dyn Signer>> {
        offered.contains(&SignatureScheme::ECDSA_NISTP256_SHA256).then(|| Box::new(self.clone()) as Box<dyn Signer>)
    }
    fn algorithm(&self) -> SignatureAlgorithm {
        SignatureAlgorithm::ECDSA
    }
}

impl Signer for Key {
    fn sign(&self, msg: &[u8]) -> Result<Vec<u8>, Error> {
        Ok(self.sign_der(msg))
    }
    fn scheme(&self) -> SignatureScheme {
        SignatureScheme::ECDSA_NISTP256_SHA256
    }
}
