use std::env;
use std::fs;
use std::process;
use tokenscope_core::ts01::verify_ts01_proof_bytes;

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
        "{{\"accepted\":{},\"verification_scope\":\"transcript_sumchecks_and_logups\",\"weight_openings_verified\":false,\"failed_check\":{},\"model_id\":\"{}\",\"model_digest\":\"{}\",\"n_layers\":{},\"sumchecks_verified\":{},\"logups_verified\":{},\"proof_kb\":{:.2},\"rust_verify_ms\":{:.2}}}",
        r.accepted,
        match &r.failed_check { Some(s) => format!("\"{}\"", s), None => "null".into() },
        r.model_id,
        r.model_digest,
        r.n_layers,
        r.sumchecks_verified,
        r.logups_verified,
        r.proof_kb,
        r.elapsed_ms,
    );
    process::exit(if r.accepted { 0 } else { 2 });
}
