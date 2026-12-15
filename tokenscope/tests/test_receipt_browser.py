"""Check real WASM verification and WebCrypto decisions in a local browser."""

import json
import shutil
import threading
import unittest
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from tokenscope.ts03_model import WEIGHT_DIGEST
from tokenscope.ts03_receipt import (
    ed25519_sign,
    encode_receipt_payload,
    verify_signed_receipt,
)

ROOT = Path(__file__).resolve().parents[2]
PROMPT = [504, 3575, 282, 4649, 314]
KEY = b"tokenscope-smollm2-30l-demo-key!"
FIXTURES = json.loads((ROOT / "vectors/smollm2_30l_receipts_and_attacks.json").read_text())
HONEST = FIXTURES["honest_receipt"]
PUB = HONEST["provider_pubkey_hex"]


def signed(receipt, **changes):
    data = receipt | changes
    msg = encode_receipt_payload(
        WEIGHT_DIGEST,
        PROMPT,
        data["gen_tokens"],
        data["sampling_seed"],
        data["eval_fp"],
        data["timestamp_ms"],
        nonce=data.get("nonce"),
    )
    if "nonce" in data:
        data.pop("eval_fp")
    data["signature_hex"] = ed25519_sign(KEY, msg).hex()
    return data


class BrowserTests(unittest.TestCase):
    def test_offline_one_bit_experiment(self):
        from playwright.sync_api import expect, sync_playwright

        with sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=shutil.which("chromium"), headless=True)
            page = browser.new_page(offline=True, viewport={"width": 390, "height": 844})
            requests = []
            page.on("request", lambda r: requests.append(r.url))
            page.goto((ROOT / "_site/ts03/tokenscope.html").as_uri())
            outcome = page.locator("#outcome")
            expect(outcome).to_have_text("CONTRADICTION")
            expect(page.locator("#changed")).to_have_text("344,051")
            expect(page.locator("#layers button")).to_have_count(30)
            self.assertEqual(page.evaluate("document.documentElement.scrollWidth"), 390)
            expect(page.locator("#step-label")).to_have_text("Choice 6 of 12")
            expect(page.locator("#rank-a .rank").first).to_contain_text("15.022")
            page.locator("#steps button").first.click()
            expect(page.locator("#insight")).to_contain_text("Every score matches")
            for index, fragment in [(1, "token 5"), (2, "token 2"), (3, "scores match")]:
                page.locator(f'[data-example="{index}"]').click()
                expect(page.locator("#takeaway")).to_contain_text(fragment)
                expect(page.locator("#signed")).to_be_hidden()
                expect(page.locator("#summary-prompt")).to_have_text(page.locator("#prompt").input_value())
                expect(page.locator("#summary-scores")).to_contain_text(page.locator("#changed").inner_text())
                expect(page.locator("#france-notes")).to_be_hidden()
            page.locator('[data-example="0"]').click()
            page.locator("#other").click()
            page.locator("[data-mode=original]").click()
            expect(outcome).to_have_text("RECEIPT CONSISTENT")
            expect(page.locator("#changed")).to_have_text("0")
            page.locator("[data-mode=bit]").click()
            for bit in range(8):
                page.locator(f'[data-bit="{bit}"]').click()
                expect(page.locator("#run-label")).to_contain_text(f"bit {bit} flipped")
                expect(outcome).to_have_text("CONTRADICTION")
                match = bit in (0, 4, 5, 7)
                self.assertEqual(page.locator("#run-tokens .diff").count() == 0, match)
                self.assertNotEqual(
                    page.locator("#proof-fp").text_content(), page.locator("#run-fp").text_content()
                )
                self.assertEqual(
                    page.evaluate("i => runs['bit'+i].layer_changes.findIndex(x=>x>0)", bit), 17
                )
            page.locator("[data-mode=int4]").click()
            expect(page.locator("#explain")).to_contain_text("token 3")
            page.locator("#repeat").click()
            expect(outcome).to_have_text("CONTRADICTION")
            page.locator("#tools > summary").click()
            page.locator("#btn-t4").click()
            expect(page.locator("#rcpt-check")).to_contain_text("Client nonce")
            expect(page.locator("#rcpt-verdict-title")).to_have_text("RECEIPT CONSISTENT")
            page.evaluate("runs.bit0.receipt.signature_hex='00'.repeat(64)")
            page.evaluate("() => selectRun('bit',0)")
            expect(page.locator("#error-message")).to_contain_text("REJECTED")
            expect(page.locator("#trace")).to_be_hidden()
            expect(page.locator("#checks")).to_be_empty()
            self.assertFalse([url for url in requests if url.startswith("http")])
            browser.close()

    @unittest.skipUnless((ROOT / "_site/ts03/model/manifest.json").exists(), "pack browser weights first")
    def test_custom_prompt(self):
        from playwright.sync_api import expect, sync_playwright

        release = threading.Event()

        class PreviewServer(SimpleHTTPRequestHandler):
            def end_headers(self):
                self.send_header("Cache-Control", "no-store")
                super().end_headers()

            def copyfile(self, source, output):
                # Pause mid-file so a progress bar based on completed parts cannot pass.
                if self.path.endswith(".bin"):
                    output.write(source.read(1024 * 1024))
                    release.wait(timeout=10)
                super().copyfile(source, output)

        http = ThreadingHTTPServer(
            ("127.0.0.1", 0), partial(PreviewServer, directory=str(ROOT / "_site"))
        )
        self.addCleanup(release.set)
        self.addCleanup(http.server_close)
        self.addCleanup(http.shutdown)
        threading.Thread(target=http.serve_forever, daemon=True).start()
        with sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=shutil.which("chromium"), headless=True)
            page = browser.new_page(viewport={"width": 390, "height": 844})
            failures = []
            requests = []
            page.on("pageerror", lambda err: failures.append(str(err)))
            page.context.on("request", lambda req: requests.append(req))
            url = f"http://127.0.0.1:{http.server_port}/ts03/"
            page.goto(url)
            expect(page.locator("#outcome")).to_have_text("CONTRADICTION")
            field = page.locator("#prompt")
            field.fill("A small dog likes to")
            expect(page.locator("#outcome")).to_be_empty()
            expect(page.locator("#signed")).to_be_hidden()
            self.assertFalse(any(req.url.endswith(".bin") for req in requests))

            page.context.route("**/model/*.bin", lambda route: route.fulfill(body=b"corrupt"))
            field.press("Enter")
            expect(page.locator("#error-message")).to_contain_text("integrity")
            expect(page.locator("#story")).to_be_hidden()
            page.context.unroute("**/model/*.bin")
            field.press("Enter")
            page.locator("#cancel").click()
            expect(page.locator("#map")).to_be_hidden()
            field.press("Enter")
            try:
                expect(page.locator("#hint")).to_contain_text("4.2 of 195.0 MB")
                expect(page.locator("#map")).to_be_hidden()
            finally:
                release.set()
            expect(page.locator("#run-tokens")).to_contain_text("play with a toy", timeout=20000)
            expect(page.locator("#proof-tokens")).to_contain_text("play with a ball")
            expect(page.locator("#signed")).to_be_hidden()
            expect(page.locator("#step-label")).to_have_text("Choice 4 of 4")
            expect(page.locator("#summary-output")).to_contain_text("Token 4 differed")
            field.fill("The capital of Italy is")
            expect(page.locator("#run-summary")).to_be_hidden()
            field.press("Enter")
            expect(page.locator("#summary-prompt")).to_have_text("The capital of Italy is")
            expect(page.locator(".seed")).to_have_text(["The capital of Italy is"] * 2)
            for answer in ["#proof-tokens", "#run-tokens"]:
                self.assertEqual(
                    page.locator(answer).text_content(), " Rome.\n\nThe capital of France is Paris.\n"
                )
            expect(page.locator("#summary-output")).to_have_text("All 12 tokens matched")
            expect(page.locator("#summary-scores")).to_have_text("491,494 of 786,432 changed")
            expect(page.locator("#france-notes")).to_be_hidden()
            expect(page.locator("#send")).to_contain_text("See scores")
            page.locator("#send").click()
            expect(page.locator("#steps")).to_be_in_viewport()
            expect(page.locator("#score-heading")).to_contain_text("a line break")
            page.locator("#steps button").first.click()
            expect(page.locator("#score-heading")).to_contain_text("Rome")
            expect(page.locator("#context")).to_contain_text("The capital of Italy is")
            self.assertEqual(page.evaluate("document.documentElement.scrollWidth"), 390)
            page.locator("#restore").click()
            expect(page.locator("#changed")).to_have_text("0")
            expect(page.locator("#summary-scores")).to_have_text("0 of 786,432 changed")
            expect(page.locator("#summary-edit")).to_have_text("No edits")
            field.fill("token " * 58)
            field.press("Enter")
            expect(page.locator("#error-message")).to_contain_text("Shorten")
            field.fill("Hello 世界")
            field.press("Enter")
            expect(page.locator("#map")).to_be_visible()
            page.locator("#back-proof").click()
            expect(page.locator("#outcome")).to_have_text("CONTRADICTION")
            expect(page.locator("#run-summary")).to_be_hidden()
            expect(page.locator("#france-notes")).to_be_visible()
            # Reopen the page with network access to weights disabled.
            before = len(requests)
            page.context.route("**/model/*.bin", lambda route: route.abort())
            page.reload()
            expect(page.locator("#outcome")).to_have_text("CONTRADICTION")
            field.fill("A small dog likes to")
            field.press("Enter")
            expect(page.locator("#run-tokens")).to_contain_text("play with a toy", timeout=15000)
            self.assertFalse(any(req.url.endswith(".bin") for req in requests[before:]))
            for req in requests:
                self.assertEqual(req.method, "GET")
                self.assertTrue(req.url.startswith(url), req.url)
                self.assertNotIn("dog", req.url)
                self.assertNotIn("?", req.url)
            self.assertFalse(failures, failures)
            browser.close()

    def test_verdicts(self):
        from playwright.sync_api import sync_playwright

        site = ROOT / "_site/ts03"
        http = ThreadingHTTPServer(
            ("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=str(site))
        )
        self.addCleanup(http.server_close)
        self.addCleanup(http.shutdown)
        threading.Thread(target=http.serve_forever, daemon=True).start()
        with sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=shutil.which("chromium"), headless=True)
            page = browser.new_page()
            errors = []
            page.on("pageerror", lambda err: errors.append(str(err)))
            page.route("https://**/*", lambda route: route.abort())
            page.goto(f"http://127.0.0.1:{http.server_port}/")
            page.wait_for_function(
                "document.querySelector('#rcpt-check').textContent.includes('WebCrypto')"
            )
            page.locator("#tools > summary").click()
            self.assertIn("ACCEPTED", page.locator("#verdict-title").inner_text())
            page.locator("#btn-t4").click()
            page.wait_for_function(
                "document.querySelector('#rcpt-check').textContent.includes('Client nonce')"
            )
            self.assertEqual(page.locator("#rcpt-verdict-title").text_content(), "RECEIPT CONSISTENT")
            sampled = signed(FIXTURES["live_int4_downgrade"]["receipt"], sampling_seed=17)
            short = signed(HONEST, gen_tokens=HONEST["gen_tokens"][:-1])
            for receipt, expected in [
                (HONEST, "RECEIPT CONSISTENT"),
                (FIXTURES["live_l17_1bit_tamper"]["receipt"], "CONTRADICTION"),
                (FIXTURES["live_int4_downgrade"]["receipt"], "CONTRADICTION"),
                (HONEST | {"signature_hex": "00" * 64}, "REJECTED"),
                (HONEST | {"provider_pubkey_hex": "00" * 32}, "REJECTED"),
                (HONEST | {"prompt_len": 4}, "REJECTED"),
                (HONEST | {"model_weight_digest": "00" * 32}, "REJECTED"),
                (HONEST | {"gen_tokens": [7042.25] + HONEST["gen_tokens"][1:]}, "REJECTED"),
                (short, "INCONCLUSIVE"),
                (sampled, "INCONCLUSIVE"),
            ]:
                page.evaluate(
                    "async r=>{rcptData.honest_receipt=r;await inspectReceiptMode('honest')}", receipt
                )
                self.assertEqual(page.locator("#rcpt-verdict-title").text_content(), expected)
            for change in [
                "null",
                "{...verified30lRes,accepted:false}",
                "{...verified30lRes,prompt_len:2}",
            ]:
                result = page.evaluate(
                    f"async r=>await adjudicate(r,{change},PINNED_SMOLLM2_30L_DIGEST,demoKey)", HONEST
                )
                self.assertEqual(result["status"], "INCONCLUSIVE")

            nonce = "aa" * 32
            req = {"prompt_tokens": PROMPT, "max_tokens": 12, "nonce": nonce}
            live = signed(HONEST, spec_version="TS03R2", nonce=nonce)
            self.assertTrue(
                verify_signed_receipt(live, PROMPT, WEIGHT_DIGEST, PUB, expected_request=req)["accepted"]
            )
            page.locator(".live summary").click()
            page.locator("#live-key").fill(PUB)
            page.locator("#live-receipt").fill(json.dumps(live))
            for request, expected in [
                (req, "RECEIPT CONSISTENT"),
                (req | {"nonce": "bb" * 32}, "REJECTED"),
            ]:
                page.locator("#live-request").fill(json.dumps(request))
                page.locator("#btn-live").click()
                page.wait_for_function(
                    "document.querySelector('#rcpt-check').textContent.includes('WebCrypto')"
                )
                self.assertEqual(page.locator("#rcpt-verdict-title").text_content(), expected)
            page.route("**/one-bit.json", lambda route: route.fulfill(body=b"{}"))
            page.reload()
            page.wait_for_function("document.querySelector('#error-message').textContent.includes('Check incomplete')")
            self.assertIn("pinned experiment", page.locator("#error-message").text_content())
            self.assertFalse(page.locator("#trace").is_visible())
            self.assertFalse(errors, errors)
            browser.close()
