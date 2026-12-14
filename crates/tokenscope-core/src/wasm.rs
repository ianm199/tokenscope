//! Minimal zero-dependency WASM FFI exports for browser TS02 verification.

use crate::ts02::verify_ts02_bundle_with_digest;
use std::cell::RefCell;

thread_local! {
    static LAST_JSON: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[no_mangle]
pub extern "C" fn ts_alloc(len: usize) -> *mut u8 {
    let mut buf = Vec::<u8>::with_capacity(len);
    let ptr = buf.as_mut_ptr();
    core::mem::forget(buf);
    ptr
}

#[no_mangle]
pub extern "C" fn ts_dealloc(ptr: *mut u8, len: usize) {
    if !ptr.is_null() {
        unsafe {
            let _ = Vec::from_raw_parts(ptr, 0, len);
        }
    }
}

fn run_verify_and_store(bytes: &[u8], expected_digest: Option<&str>) -> u32 {
    let r = verify_ts02_bundle_with_digest(bytes, expected_digest);
    let fmt_i32s = |v: &[i32]| -> String {
        let mut s = String::from("[");
        for (i, x) in v.iter().enumerate() {
            if i > 0 { s.push(','); }
            s.push_str(&x.to_string());
        }
        s.push(']');
        s
    };
    let json = format!(
        "{{\"accepted\":{},\"spec_version\":\"TS02\",\"protocol_status\":\"zero_gap_composed_fp2_ligero_pcs\",\"weight_openings_verified\":{},\"failed_check\":{},\"model_digest\":{},\"prompt_len\":{},\"seq_tokens\":{},\"gen_tokens\":{},\"main_claims_verified\":{},\"inv_claims_verified\":{}}}",
        r.accepted,
        r.accepted,
        match &r.failed_check { Some(s) => json_escape(s), None => "null".into() },
        json_escape(&r.model_digest),
        r.prompt_len,
        fmt_i32s(&r.seq_tokens),
        fmt_i32s(&r.gen_tokens),
        r.main_claims_verified,
        r.inv_claims_verified,
    );
    let bytes_out = json.into_bytes();
    let out_len = bytes_out.len() as u32;
    LAST_JSON.with(|cell| {
        *cell.borrow_mut() = bytes_out;
    });
    out_len
}

#[no_mangle]
pub extern "C" fn ts_verify_ts02_bundle(ptr: *const u8, len: usize) -> u32 {
    let bytes = if ptr.is_null() || len == 0 {
        &[]
    } else {
        unsafe { core::slice::from_raw_parts(ptr, len) }
    };
    run_verify_and_store(bytes, None)
}

#[no_mangle]
pub extern "C" fn ts_verify_ts02_bundle_with_digest(
    ptr: *const u8,
    len: usize,
    digest_ptr: *const u8,
    digest_len: usize,
) -> u32 {
    let bytes = if ptr.is_null() || len == 0 {
        &[]
    } else {
        unsafe { core::slice::from_raw_parts(ptr, len) }
    };
    let expected = if digest_ptr.is_null() || digest_len == 0 {
        None
    } else {
        let dbytes = unsafe { core::slice::from_raw_parts(digest_ptr, digest_len) };
        core::str::from_utf8(dbytes).ok()
    };
    run_verify_and_store(bytes, expected)
}

#[no_mangle]
pub extern "C" fn ts_result_ptr() -> *const u8 {
    LAST_JSON.with(|cell| cell.borrow().as_ptr())
}
