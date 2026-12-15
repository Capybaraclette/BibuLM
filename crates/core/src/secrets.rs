#[cfg(target_os = "windows")]
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use sha2::{Digest, Sha256};
use zeroize::Zeroize;

const DPAPI_PREFIX: &str = "dpapi:v1:";

/// Computes lowercase hex SHA-256 digest of a UTF-8 string.
pub fn sha256_hex(input: &str) -> String {
    format!("{:x}", Sha256::digest(input.as_bytes()))
}

/// Constant-time byte-slice comparison to avoid timing side-channels on token checks.
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff: u8 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= std::hint::black_box(x ^ y);
    }
    std::hint::black_box(diff) == 0
}

/// Overwrites a sensitive `String`'s buffer with zeroes before clearing it.
pub fn zeroize_secret(secret: &mut String) {
    secret.zeroize();
}

/// Masks a secret API token for safe storage/display (e.g. `rs-1234••••••abcd`).
pub fn mask_api_token(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.contains("••••") {
        return trimmed.to_string();
    }
    let chars: Vec<char> = trimmed.chars().collect();
    if chars.len() <= 10 {
        return "••••••".to_string();
    }
    let prefix: String = chars.iter().take(7).collect();
    let suffix: String = chars[chars.len() - 4..].iter().collect();
    format!("{prefix}••••••{suffix}")
}

/// Encrypts a secret string at rest using Windows DPAPI (`CryptProtectData`), scoped to
/// the current Windows user account, failing closed if DPAPI fails. On non-Windows platforms
/// returns the value untouched (database file permissions are restricted to `0600`).
pub fn try_encrypt_secret(plain: &str) -> Result<String, String> {
    if plain.is_empty() || plain.starts_with(DPAPI_PREFIX) {
        return Ok(plain.to_string());
    }
    #[cfg(target_os = "windows")]
    {
        let cipher = dpapi_protect(plain.as_bytes())
            .map_err(|()| "Windows DPAPI CryptProtectData failed".to_string())?;
        Ok(format!("{DPAPI_PREFIX}{}", BASE64.encode(cipher)))
    }
    #[cfg(not(target_os = "windows"))]
    {
        Ok(plain.to_string())
    }
}

/// Encrypts a secret string at rest using [`try_encrypt_secret`], returning an empty string
/// on Windows DPAPI failure instead of leaking plaintext.
pub fn encrypt_secret(plain: &str) -> String {
    try_encrypt_secret(plain).unwrap_or_default()
}

/// Decrypts a secret stored by [`encrypt_secret`] / [`try_encrypt_secret`], transparently
/// passing through legacy plaintext values for backward compatibility.
pub fn decrypt_secret(stored: &str) -> String {
    if let Some(b64) = stored.strip_prefix(DPAPI_PREFIX) {
        #[cfg(target_os = "windows")]
        {
            if let Ok(cipher) = BASE64.decode(b64)
                && let Ok(plain) = dpapi_unprotect(&cipher)
            {
                match String::from_utf8(plain) {
                    Ok(s) => return s,
                    Err(e) => {
                        let mut bytes = e.into_bytes();
                        bytes.zeroize();
                    }
                }
            }
        }
        let _ = b64;
        return String::new();
    }
    stored.to_string()
}

#[cfg(target_os = "windows")]
struct LocalFreeGuard {
    ptr: *mut u8,
    len: usize,
    zeroize_on_drop: bool,
}

#[cfg(target_os = "windows")]
impl Drop for LocalFreeGuard {
    fn drop(&mut self) {
        use std::ffi::c_void;
        use windows::Win32::Foundation::{HLOCAL, LocalFree};

        if !self.ptr.is_null() {
            if self.zeroize_on_drop && self.len > 0 {
                // SAFETY: `self.ptr` and `self.len` were returned by a successful
                // `CryptUnprotectData` call and remain valid writable bytes until `LocalFree`.
                let buf = unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) };
                buf.zeroize();
            }
            // SAFETY: `self.ptr` was allocated by DPAPI (`LocalAlloc`) and is freed once here.
            let _ = unsafe { LocalFree(HLOCAL(self.ptr as *mut c_void)) };
        }
    }
}

#[cfg(target_os = "windows")]
fn dpapi_protect(plain: &[u8]) -> Result<Vec<u8>, ()> {
    use windows::Win32::Security::Cryptography::{
        CRYPT_INTEGER_BLOB, CRYPTPROTECT_UI_FORBIDDEN, CryptProtectData,
    };

    let in_blob = CRYPT_INTEGER_BLOB {
        cbData: u32::try_from(plain.len()).map_err(|_| ())?,
        pbData: plain.as_ptr() as *mut u8,
    };
    let mut out_blob = CRYPT_INTEGER_BLOB::default();
    // SAFETY: `in_blob` points to `plain` (`plain.len() <= u32::MAX`) for the synchronous call,
    // and `out_blob` is a stack-allocated output struct populated by `CryptProtectData`.
    unsafe {
        CryptProtectData(
            &in_blob,
            None,
            None,
            None,
            None,
            CRYPTPROTECT_UI_FORBIDDEN,
            &mut out_blob,
        )
    }
    .map_err(|_| ())?;
    let _guard = LocalFreeGuard {
        ptr: out_blob.pbData,
        len: out_blob.cbData as usize,
        zeroize_on_drop: false,
    };
    if out_blob.pbData.is_null() || out_blob.cbData == 0 {
        return Ok(Vec::new());
    }
    // SAFETY: `CryptProtectData` succeeded and `out_blob.pbData` points to `out_blob.cbData`
    // readable bytes that stay allocated until `_guard` drops.
    let slice = unsafe { std::slice::from_raw_parts(out_blob.pbData, out_blob.cbData as usize) };
    Ok(slice.to_vec())
}

#[cfg(target_os = "windows")]
fn dpapi_unprotect(cipher: &[u8]) -> Result<Vec<u8>, ()> {
    use windows::Win32::Security::Cryptography::{
        CRYPT_INTEGER_BLOB, CRYPTPROTECT_UI_FORBIDDEN, CryptUnprotectData,
    };

    let in_blob = CRYPT_INTEGER_BLOB {
        cbData: u32::try_from(cipher.len()).map_err(|_| ())?,
        pbData: cipher.as_ptr() as *mut u8,
    };
    let mut out_blob = CRYPT_INTEGER_BLOB::default();
    // SAFETY: `in_blob` points to `cipher` (`cipher.len() <= u32::MAX`) for the synchronous call,
    // and `out_blob` is a stack-allocated output struct populated by `CryptUnprotectData`.
    unsafe {
        CryptUnprotectData(
            &in_blob,
            None,
            None,
            None,
            None,
            CRYPTPROTECT_UI_FORBIDDEN,
            &mut out_blob,
        )
    }
    .map_err(|_| ())?;
    let _guard = LocalFreeGuard {
        ptr: out_blob.pbData,
        len: out_blob.cbData as usize,
        zeroize_on_drop: true,
    };
    if out_blob.pbData.is_null() || out_blob.cbData == 0 {
        return Ok(Vec::new());
    }
    // SAFETY: `CryptUnprotectData` succeeded and `out_blob.pbData` points to `out_blob.cbData`
    // readable bytes that stay allocated until `_guard` drops.
    let slice = unsafe { std::slice::from_raw_parts(out_blob.pbData, out_blob.cbData as usize) };
    Ok(slice.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_and_constant_time_and_mask_work() {
        let h1 = sha256_hex("rs-abc1234567890");
        let h2 = sha256_hex("rs-abc1234567890");
        assert_eq!(h1.len(), 64);
        assert!(constant_time_eq(h1.as_bytes(), h2.as_bytes()));
        assert!(!constant_time_eq(h1.as_bytes(), b"different"));
        assert_eq!(mask_api_token("rs-1234567890abcdef"), "rs-1234••••••cdef");
    }

    #[test]
    fn secret_encryption_roundtrips_and_handles_legacy_plaintext() {
        let raw = "hf_super_secret_token_12345";
        let enc = try_encrypt_secret(raw).expect("encrypt secret");
        #[cfg(target_os = "windows")]
        {
            assert!(enc.starts_with(DPAPI_PREFIX));
            assert_ne!(enc, raw);
        }
        assert_eq!(decrypt_secret(&enc), raw);
        assert_eq!(decrypt_secret("legacy_plain_token"), "legacy_plain_token");

        let mut mutable = raw.to_string();
        zeroize_secret(&mut mutable);
        assert!(mutable.is_empty());
    }
}
