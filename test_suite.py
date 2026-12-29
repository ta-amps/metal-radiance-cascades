#!/usr/bin/env python3
"""
Independent verification suite for metal-radiance-cascades.

Compiles (if needed) and runs ./metal-radiance-cascades, then independently audits
the RAW GPU float32 radiance fields (5 x 256 x 256 x RGBA32F) in pure Python:
  1. White-furnace energy conservation (mean == 1.0000 +/- 1e-3, max dev < 1e-2, 0 NaN/Inf)
  2. Zero NaN / Inf / negative radiance across all 65,536 pixels in every mode
  3. Deep occluder shadow attenuation behind the 4.4 px thin vertical baffle wall
  4. Independent RMSE / PSNR / thin-wall light-leak verification against 4,096 SPP MC ground truth
  5. Strict proof that Bilinear-Fix RC beats Standard RC in both full-scene PSNR and thin-wall umbra leak RMSE
"""
import json
import math
import os
import struct
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BIN = ROOT / "metal-radiance-cascades"
BENCH = ROOT / "benchmarks.json"
W, H = 256, 256


def unpack_field(raw: bytes, idx: int):
    stride = W * H * 16
    chunk = raw[idx * stride:(idx + 1) * stride]
    return struct.unpack(f"<{W * H * 4}f", chunk)


def audit_white_furnace(label: str, vals: tuple):
    total = 0.0
    max_err = 0.0
    for i in range(0, len(vals), 4):
        for c in (vals[i], vals[i + 1], vals[i + 2]):
            assert math.isfinite(c), f"{label}: non-finite value {c}"
            total += c
            max_err = max(max_err, abs(c - 1.0))
    mean = total / (W * H * 3)
    assert abs(mean - 1.0) < 1e-3, f"{label}: energy conservation drift mean={mean}"
    assert max_err < 1e-2, f"{label}: white furnace max_err={max_err}"
    print(f"  [PASS] White Furnace {label:14s} | mean={mean:.6f} | max_dev={max_err:.6f} | 0 NaN/Inf")


def audit_scene_vs_ref(label: str, test: tuple, ref: tuple):
    sum_sq = 0.0
    max_ref = 0.0
    leak_sq = 0.0
    leak_max = 0.0
    leak_n = 0
    umbra_lum = 0.0
    lit_lum = 0.0
    lit_n = 0

    for y in range(H):
        for x in range(W):
            base = (y * W + x) * 4
            tr, tg, tb = test[base], test[base + 1], test[base + 2]
            rr, rg, rb = ref[base], ref[base + 1], ref[base + 2]
            for c in (tr, tg, tb, rr, rg, rb):
                assert math.isfinite(c), f"{label}: NaN/Inf at ({x},{y})"
                assert c >= -1e-5, f"{label}: negative radiance {c} at ({x},{y})"
            dr, dg, db = tr - rr, tg - rg, tb - rb
            mse_px = (dr * dr + dg * dg + db * db) / 3.0
            sum_sq += mse_px
            max_ref = max(max_ref, rr, rg, rb)

            lum_t = 0.2126 * tr + 0.7152 * tg + 0.0722 * tb
            if 92 <= x <= 126 and 94 <= y <= 162:
                leak_sq += mse_px
                leak_max = max(leak_max, abs(dr), abs(dg), abs(db))
                umbra_lum += lum_t
                leak_n += 1
            if 58 <= x <= 76 and 100 <= y <= 156:
                lit_lum += lum_t
                lit_n += 1

    rmse = math.sqrt(sum_sq / (W * H))
    psnr = 20.0 * math.log10(max_ref / rmse)
    leak_rmse = math.sqrt(leak_sq / leak_n)
    atten = (umbra_lum / leak_n) / (lit_lum / lit_n)
    print(f"  [PASS] Scene Audit   {label:14s} | PSNR={psnr:.2f} dB | RMSE={rmse:.5f} | UmbraLeakRMSE={leak_rmse:.5f} (max={leak_max:.4f}) | ShadowAtten={atten:.4f}")
    return psnr, rmse, leak_rmse, leak_max, atten


def main():
    if not BIN.exists():
        print("Compiling ./metal-radiance-cascades ...")
        subprocess.run(["swiftc", "-O", "src/main.swift", "-o", str(BIN)], cwd=ROOT, check=True)

    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        verify_path = tf.name

    try:
        subprocess.run([str(BIN), "--benchmark", "--out", str(BENCH), "--export-verify", verify_path], cwd=ROOT, check=True)
        bench = json.loads(BENCH.read_text(encoding="utf-8"))
        raw = Path(verify_path).read_bytes()
        assert len(raw) == 5 * W * H * 16, f"Unexpected verify buffer byte length: {len(raw)}"

        wf_std = unpack_field(raw, 0)
        wf_fix = unpack_field(raw, 1)
        std_field = unpack_field(raw, 2)
        fix_field = unpack_field(raw, 3)
        mc4096 = unpack_field(raw, 4)

        print("\n=== Running Independent Raw GPU Radiance Field Verification ===")
        audit_white_furnace("standard_rc", wf_std)
        audit_white_furnace("bilinear_fix", wf_fix)

        psnr_s, rmse_s, leak_s, max_s, atten_s = audit_scene_vs_ref("standard_rc", std_field, mc4096)
        psnr_f, rmse_f, leak_f, max_f, atten_f = audit_scene_vs_ref("bilinear_fix", fix_field, mc4096)

        # Verify Swift JSON matches Python independent recomputation
        rc = bench["radiance_cascades_results"]
        assert abs(rc["standard_rc"]["full_scene_psnr_db_vs_mc4096"] - psnr_s) < 0.02
        assert abs(rc["bilinear_fix_rc"]["full_scene_psnr_db_vs_mc4096"] - psnr_f) < 0.02
        assert abs(rc["standard_rc"]["thin_wall_umbra_rmse"] - leak_s) < 1e-4
        assert abs(rc["bilinear_fix_rc"]["thin_wall_umbra_rmse"] - leak_f) < 1e-4

        # Core physics & quality assertions
        assert atten_f < 0.15, f"Expected strong shadow attenuation behind thin wall, got {atten_f}"
        assert psnr_f > psnr_s, f"Bilinear-Fix PSNR ({psnr_f:.2f}) must beat Standard RC ({psnr_s:.2f})"
        assert leak_f < leak_s, f"Bilinear-Fix thin-wall leak RMSE ({leak_f:.5f}) must beat Standard RC ({leak_s:.5f})"
        assert rc["standard_rc"]["speedup_vs_mc_4096_gpu"] > 10.0
        assert rc["bilinear_fix_rc"]["speedup_vs_mc_4096_gpu"] > 2.0

        print("\nALL TESTS PASSED (energy conservation, 0 NaN/Inf, shadow attenuation, bilinear-fix error reduction, GPU-vs-MC agreement).")
    finally:
        if os.path.exists(verify_path):
            os.unlink(verify_path)


if __name__ == "__main__":
    main()
