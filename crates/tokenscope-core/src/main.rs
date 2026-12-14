use std::env;
use std::fs;
use std::process;
use tokenscope_core::ts01::verify_ts01_proof_bytes;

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
    if args.len() < 2 {
        eprintln!("Usage: tokenscope-verify <path/to/turn.proof>");
        process::exit(1);
    }
    let bytes = fs::read(&args[1]).unwrap_or_else(|e| {
        eprintln!("Failed to read {}: {}", args[1], e);
        process::exit(1);
    });
    let r = verify_ts01_proof_bytes(&bytes);
    println!(
        "{{\"accepted\":{},\"protocol_status\":\"experimental_uncomposed\",\"verification_scope\":\"transcript_sumchecks_and_logups\",\"weight_openings_verified\":false,\"failed_check\":{},\"model_id\":{},\"model_digest\":{},\"n_layers\":{},\"sumchecks_verified\":{},\"logups_verified\":{},\"proof_kb\":{:.2},\"rust_verify_ms\":{:.2}}}",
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
