"""校色分濾鏡類型的依據：每組量「星色直線的方向」（認濾鏡）與參考校色後的星色（各類型的目標色）。

    python -m tools.analysis.filter_class [代號…] [--out output/filter_class/summary.json]

每組：
- 方向：在我們去光後的圖上，用 color.star_table 的星（全部、亮度 SNR ≥ 50 兩種）算 color.locus_angle
- 有參考校色的：去光（參考）→ 參考校色 兩張用同一組星點範圍量光通量，比值的中位數＝參考倍率（G＝1）；
  參考校色後的星色（color.star_colors）＝這張要對到的目標；去光（參考）上的星色＝校正前
結果存 JSON，給 filter_class_eval 用。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from apu_processing import background, color
from apu_processing.imageio import load_image
from tools.scorecard.data import Sample, all_samples

SNR_MIN = 50.0


def ref_gains(before: np.ndarray, after: np.ndarray) -> tuple[list[float], float, int]:
    """同一組星點範圍上，校色前後光通量比的中位數（G＝1）與離散（確認參考校色是單純乘倍率）。"""
    lab, idx, ok, _sig, _area = color.star_labels(before)
    fb = color.label_fluxes(before, lab, idx)[ok]
    fa = color.label_fluxes(after, lab, idx)[ok]
    good = (fb > 0).all(axis=1) & (fa > 0).all(axis=1)
    r = fa[good] / fb[good]
    r = r / r[:, 1:2]
    g = np.median(r, axis=0)
    spread = float(np.median(np.abs(np.log(r / g)), axis=0).max())
    return [float(v) for v in g], spread, int(good.sum())


def analyse(key: str) -> dict:
    s = Sample(key)
    t0 = time.time()
    ours = background.correct(s.load_raw())
    tab = color.star_table(ours)
    a_all, sc_all, n_all = color.locus_angle(tab.flux)
    bright = tab.flux[tab.snr >= SNR_MIN]
    a_hi, sc_hi, n_hi = color.locus_angle(bright)
    r_ours, b_ours, _ = color.star_colors(ours)
    out = {"key": key, "angle_all": a_all, "scatter_all": sc_all, "n_all": n_all,
           "angle_snr50": a_hi, "scatter_snr50": sc_hi, "n_snr50": n_hi,
           "ours_rg": r_ours, "ours_bg": b_ours, "stars": tab.count}
    cpath, gpath = s.stage_path("color"), s.stage_path("gradient")
    if cpath and gpath:
        gc = load_image(gpath)[0]
        ref = load_image(cpath)[0]
        g, spread, n = ref_gains(gc, ref)
        r_gc, b_gc, _ = color.star_colors(gc)
        r_ref, b_ref, _ = color.star_colors(ref)
        out.update(ref_gains=g, ref_spread=spread, ref_n=n, gc_rg=r_gc, gc_bg=b_gc, target_rg=r_ref, target_bg=b_ref)
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("keys", nargs="*")
    ap.add_argument("--out", default="output/filter_class/summary.json")
    a = ap.parse_args()
    keys = a.keys or [s.key for s in all_samples()]
    path = Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for k in keys:
        r = analyse(k)
        done[k] = r
        path.write_text(json.dumps(done, indent=1, ensure_ascii=False), encoding="utf-8")   # 每組存一次（中斷不白跑）
        line = (f"{k:12} 方向 全部 {r['angle_all']:6.1f}°（{r['n_all']} 顆，σ {r['scatter_all']:.3f}）"
                f" SNR≥50 {r['angle_snr50']:6.1f}°（{r['n_snr50']} 顆，σ {r['scatter_snr50']:.3f}）")
        if "ref_gains" in r:
            line += (f" | 參考倍率 R {r['ref_gains'][0]:.3f} B {r['ref_gains'][2]:.3f}（離散 {r['ref_spread']:.3f}）"
                     f" 目標 R/G {r['target_rg']:.3f} B/G {r['target_bg']:.3f}")
        print(line + f"  {r['seconds']} s", flush=True)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
