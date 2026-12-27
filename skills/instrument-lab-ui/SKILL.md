---
name: instrument-lab-ui
argument-hint: "[--html lab.html | --thin-dir dist_thin/ | --spec spec.json]"
user_invocable: true
description: Build and audit #FAF8F4 tactile physical-instrument research & decision UIs with cryptographic t <= 0 SHA-256/HMAC pre-commit prediction receipts, Pass-1 vs Counterfactual Pass-2 delta attribution bars, calibrated q80/q90 conformal bands, zero-leakage postEventReveal segregation, and <= 4,096 B IP-locked thin-client viewport shells.
---

# Build leak-free `#FAF8F4` pre-commit research instruments & `<= 4 KB` IP-locked thin clients

Decision and forecasting UIs fail silently in three recurring ways:
1. **Hindsight / post-event leakage:** Future outcomes (`t > 0`) sit inside the same dictionary or render loop as pre-event analysis (`t <= 0`), tainting human predictions or model features before commitment.
2. **Unquantized floating-point receipt drift:** Hashing raw IEEE-754 floats (`0.14005000000000002`) produces diverging SHA-256 receipts between Python backends and browser JavaScript, or fails offline over `file://` where WebCrypto `crypto.subtle` is disabled.
3. **Client-side IP & AI-slop leaks:** Shipping proprietary weights (`in_proj_w`, `qkv_w`, `Float64Array`), `localStorage` paywalls, external CDN scripts, dark-mode neon gradients, robotic `speechSynthesis`, or silent `catch {}` blocks inside commercial browser bundles.

Always build and verify physical-instrument labs with `workshop.instrument_lab_ui` and gate every artifact with `instrument_ui_gate.py`.

## 1. Run the Executable Instrument UI & Lockdown Gate (`exit 2` on any leak or slop violation)

```sh
# Built-in passing + adversarial-rejection self-test (including Node.js SHA-256 byte parity when node is on PATH)
python3 skills/instrument-lab-ui/scripts/instrument_ui_gate.py --demo
python3 skills/instrument-lab-ui/scripts/instrument_ui_gate.py --self-test

# Verify a standalone offline #FAF8F4 pre-commit instrument HTML file
python3 skills/instrument-lab-ui/scripts/instrument_ui_gate.py --html instrument_lab.html

# Verify a <= 4,096 B commercial thin-client HTML + engine-client.js bundle
python3 skills/instrument-lab-ui/scripts/instrument_ui_gate.py --thin-dir thin_client_dist/

# Run adversarial poisoning & deletion zero-leakage proof on an InstrumentLabSpec JSON
python3 skills/instrument-lab-ui/scripts/instrument_ui_gate.py --spec instrument_spec.json
```

`instrument_ui_gate.py` fails closed (`exit 2`) on:
1. **`POST_EVENT_LEAKAGE_ON_POISON` / `LEAK_KEY_IN_PRECOMMIT`:** Any non-zero prediction or SHA-256 receipt sensitivity (`> 0.0`) when `postEventReveal` is adversarially poisoned or deleted, or any `t > 0` frame inside `preCommitInput`.
2. **`PRECOMMIT_TIMESTAMP_AFTER_EVENT` / `SHA256_DIGEST_MISMATCH`:** Any prediction receipt committed at `t > 0` or mismatched against canonical half-up quantization (`math.floor(x * scale + 0.5)` / `Math.floor(x * scale + 0.5)`).
3. **`DARK_MEDIA_QUERY` / `DARK_BG_TOKEN` / `NEON_CYBER_SLOP` / `MISSING_FAF8F4_LIGHT_PAPER_TOKEN`:** Dark mode CSS (`prefers-color-scheme: dark`), dark backgrounds, neon tokens, missing `#FAF8F4` paper background, missing `44px` touch targets, or missing `<noscript>` fallback.
4. **`EXTERNAL_CDN_OR_HTTP_URL` / `EMPTY_CATCH_BLOCK` / `ROBOTIC_SPEECH_SYNTHESIS_FORBIDDEN`:** External CDN/HTTP links, swallowed `catch {}` errors, or browser `speechSynthesis`.
5. **`THIN_CLIENT_JS_SIZE_EXCEEDED` / `INLINE_SCRIPT_FORBIDDEN_IN_THIN_CLIENT` / `THIN_CLIENT_IP_OR_PAYWALL_LEAK`:** `engine-client.js > 4,096` bytes, inline `<script>` tags in thin-client HTML, or leaked weight/solver/paywall tokens (`in_proj_w`, `qkv_w`, `Float64Array`, `safetensors`, `localStorage`).

## 2. Closed-Loop CLI Workflow (`python3 -m workshop instrument-ui`)

```sh
# 1. Export & verify the standalone #FAF8F4 Pre-Commit & Conformal Instrument HTML
python3 -m workshop instrument-ui demo --out instrument-lab.html
python3 -m workshop instrument-ui verify --html instrument-lab.html

# 2. Export & audit a <= 4,096 B IP-locked thin-client viewport bundle (index.html + engine-client.js)
python3 -m workshop instrument-ui thin-client --out-dir thin_bundle/
python3 -m workshop instrument-ui verify --thin-dir thin_bundle/

# 3. Mint or verify a canonical half-up SHA-256 / HMAC-SHA256 pre-commit receipt
python3 -m workshop instrument-ui receipt --case-id inst_01 --probs 0.14,0.74,0.12 --commit-t -0.25
```

## 3. Non-Negotiable Physical-Instrument Design Rules

1. **Quantize before hashing:** Always convert probabilities and scalars via signed half-up integer quantization (`math.floor(x * scale + 0.5)` at `scale = 10000` basis points) into lexicographically sorted JSON before computing SHA-256 / HMAC-SHA256, and embed pure-JS FIPS 180-4 `swSha256Hex` so offline `file://` documents never depend on `crypto.subtle`.
2. **Segregate `preCommitInput` from `postEventReveal`:** Keep `t <= 0` series, Pass-1 vs Counterfactual Pass-2 delta attribution bars (`compute_pass_delta_attribution`), and calibrated $q_{80}/q_{90}$ conformal bands (`build_conformal_band_spec`, `|empirical_cov - target_cov| <= 0.03`) completely decoupled from `postEventReveal` (`t > 0`).
3. **Keep commercial browser shells `<= 4,096 B`:** In paid/hosted deployments, use `compile_thin_client_bundle` (`script-src 'self'`, `engine-client.js <= 4,096 B`) and execute all proprietary parsers, solvers, and weight kernels server-side.
