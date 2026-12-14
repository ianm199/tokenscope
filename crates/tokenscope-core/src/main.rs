use std::env;
use std::fs;
use std::process;
use std::time::Instant;
use tokenscope_core::ts01::verify_ts01_proof_bytes;
use tokenscope_core::ts02::verify_ts02_bundle_with_digest;
use tokenscope_core::ts03::{verify_ts03_bundle_pinned, MAGIC_TS03B};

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

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut path: Option<String> = None;
    let mut expected_digest: Option<String> = None;
    let mut expected_prompt: Option<Vec<i32>> = None;
    let mut allow_unpinned_ts03 = false;
    let mut allow_legacy_ts01 = false;
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--expected-digest" => {
                if i + 1 >= args.len() {
                    eprintln!("--expected-digest requires a hex digest argument");
                    process::exit(1);
                }
                expected_digest = Some(args[i + 1].clone());
                i += 2;
            }
            "--expected-prompt" => {
                if i + 1 >= args.len() {
                    eprintln!("--expected-prompt requires comma-separated token IDs");
                    process::exit(1);
                }
                let parsed: Result<Vec<i32>, _> = args[i + 1]
                    .split(',')
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| s.trim().parse::<i32>())
                    .collect();
                match parsed {
                    Ok(v) if !v.is_empty() => expected_prompt = Some(v),
                    _ => {
                        eprintln!("Invalid --expected-prompt list: {}", args[i + 1]);
                        process::exit(1);
                    }
                }
                i += 2;
            }
            "--allow-unpinned-ts03" => {
                allow_unpinned_ts03 = true;
                i += 1;
            }
            "--allow-legacy-ts01" => {
                allow_legacy_ts01 = true;
                i += 1;
            }
            arg if arg.starts_with('-') => {
                eprintln!("Unknown option: {}", arg);
                process::exit(1);
            }
            arg => {
                path = Some(arg.to_string());
                i += 1;
            }
        }
    }
    let Some(file_path) = path else {
        eprintln!("Usage: tokenscope-verify <path/to/bundle.ts03b|.ts02b> --expected-digest <sha256_hex> [--expected-prompt 1,2,3] [--allow-unpinned-ts03] [--allow-legacy-ts01]");
        process::exit(1);
    };
    let bytes = fs::read(&file_path).unwrap_or_else(|e| {
        eprintln!("Failed to read {}: {}", file_path, e);
        process::exit(1);
    });

    if bytes.len() >= 8 && &bytes[..8] == MAGIC_TS03B {
        let t0 = Instant::now();
        let r = verify_ts03_bundle_pinned(
            &bytes,
            expected_digest.as_deref(),
            expected_prompt.as_deref(),
            allow_unpinned_ts03,
        );
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let fmt_i32s = |v: &[i32]| -> String {
            let mut s = String::from("[");
            for (i, x) in v.iter().enumerate() {
                if i > 0 { s.push(','); }
                s.push_str(&x.to_string());
            }
            s.push(']');
            s
        };
        println!(
            "{{\"accepted\":{},\"spec_version\":\"TS03\",\"protocol_status\":\"zero_weight_basefold_fp2_pcs\",\"bundled_weight_bytes\":{},\"weight_openings_verified\":{},\"failed_check\":{},\"model_weight_digest\":{},\"weight_root\":{},\"prompt_len\":{},\"seq_tokens\":{},\"gen_tokens\":{},\"eval_fp\":[{},{}],\"eval_fp_str\":[\"{}\",\"{}\"],\"main_claims_verified\":{},\"inv_claims_verified\":{},\"weight_claims_verified\":{},\"bundle_kb\":{:.2},\"rust_verify_ms\":{:.2}}}",
            r.accepted,
            r.bundled_weight_bytes,
            r.accepted,
            match &r.failed_check { Some(s) => json_escape(s), None => "null".into() },
            json_escape(&r.model_weight_digest),
            json_escape(&r.weight_root),
            r.prompt_len,
            fmt_i32s(&r.seq_tokens),
            fmt_i32s(&r.gen_tokens),
            r.eval_fp[0],
            r.eval_fp[1],
            r.eval_fp[0],
            r.eval_fp[1],
            r.main_claims_verified,
            r.inv_claims_verified,
            r.weight_claims_verified,
            (bytes.len() as f64) / 1024.0,
            ms,
        );
        process::exit(if r.accepted { 0 } else { 2 });
    }

    if bytes.len() >= 8 && &bytes[..8] == b"TS02B\x00\x00\x01" {
        let t0 = Instant::now();
        let r = verify_ts02_bundle_with_digest(&bytes, expected_digest.as_deref());
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let fmt_i32s = |v: &[i32]| -> String {
            let mut s = String::from("[");
            for (i, x) in v.iter().enumerate() {
                if i > 0 { s.push(','); }
                s.push_str(&x.to_string());
            }
            s.push(']');
            s
        };
        println!(
            "{{\"accepted\":{},\"spec_version\":\"TS02\",\"protocol_status\":\"zero_gap_composed_fp2_ligero_pcs\",\"weight_openings_verified\":{},\"failed_check\":{},\"model_digest\":{},\"prompt_len\":{},\"seq_tokens\":{},\"gen_tokens\":{},\"main_claims_verified\":{},\"inv_claims_verified\":{},\"bundle_kb\":{:.2},\"rust_verify_ms\":{:.2}}}",
            r.accepted,
            r.accepted,
            match &r.failed_check { Some(s) => json_escape(s), None => "null".into() },
            json_escape(&r.model_digest),
            r.prompt_len,
            fmt_i32s(&r.seq_tokens),
            fmt_i32s(&r.gen_tokens),
            r.main_claims_verified,
            r.inv_claims_verified,
            (bytes.len() as f64) / 1024.0,
            ms,
        );
        process::exit(if r.accepted { 0 } else { 2 });
    }

    if !allow_legacy_ts01 {
        println!(
            "{{\"accepted\":false,\"spec_version\":\"TS01\",\"protocol_status\":\"legacy_rejected_by_default\",\"failed_check\":\"legacy_ts01_rejected_pass_allow_legacy_ts01_flag\"}}"
        );
        process::exit(3);
    }

    let r = verify_ts01_proof_bytes(&bytes);
    println!(
        "{{\"accepted\":{},\"spec_version\":\"TS01\",\"protocol_status\":\"experimental_uncomposed\",\"verification_scope\":\"transcript_sumchecks_and_logups\",\"weight_openings_verified\":false,\"failed_check\":{},\"model_id\":{},\"model_digest\":{},\"n_layers\":{},\"sumchecks_verified\":{},\"logups_verified\":{},\"proof_kb\":{:.2},\"rust_verify_ms\":{:.2}}}",
        r.accepted,
        match &r.failed_check { Some(s) => json_escape(s), None => "null".into() },
        json_escape(&r.model_id),
        json_escape(&r.model_digest),
        r.n_layers,
        r.sumchecks_verified,
        r.logups_verified,
        r.proof_kb,
        r.elapsed_ms,
    );
    process::exit(if r.accepted { 0 } else { 2 });
}
