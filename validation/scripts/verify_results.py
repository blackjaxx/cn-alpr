#!/usr/bin/env python3
"""独立复算校验：用仓库内保存的原始预测 + 本地 CRPD 标注重算全部指标，并与 results/summary.json 逐项比对。

用途：让第三方在不信任报告数字的前提下，独立验证"报告里的每个指标确实能从原始预测和标注算出来"。

两种用法：
  1) 校验文件完整性（不需要数据集）：
       python scripts/verify_results.py --checksums
     按 MANIFEST.sha256 逐个校验 figures / results / logs / env 的 SHA-256。

  2) 指标复算（需要 CRPD 数据集，用于生成 work/crpd_double/gt.json）：
       export CRPD_DOUBLE_DIR=/path/to/CRPD_double
       python scripts/crpd_prepare.py                 # 生成 validation/work/crpd_double/gt.json
       python scripts/verify_results.py               # 复算并比对，全部一致则退出码 0

说明：
  - 原始预测（results/raw/*.json）随仓库分发；CRPD 图像与标注遵循数据集许可，不随仓库分发。
  - 复算逻辑直接调用本目录的 metrics.py（与 eval_all.py 生成 summary.json 时使用的同一套实现）。
  - 阈值规则与 eval_all.py 一致：每个带分数的检测方法在 val 上取 F1 最优置信度阈值，固定用于 test。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
RAW = RES / "raw"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M  # noqa: E402

DET_FILES = {
    "demo": "demo_test_preds.json",
    "classical": "classical_test_preds.json",
    "fastalpr": "fastalpr_test_preds.json",
    "hyperlpr3": "hyperlpr_test_preds.json",
    "yolo26n": "yolo26n_test_preds.json",
}
E2E_FILES = {
    "hyperlpr3": "hyperlpr_test_preds.json",
    "fastalpr": "fastalpr_test_preds.json",
    "demo": "demo_test_preds.json",
    "finetuned": "finetuned_test_preds.json",
    "hybrid": "hybrid_test_preds.json",
}
REC_FILES = {
    "demo": "demo_test_rec.json",
    "lprnet32": "lprnet_crpd_test_rec.json",
    "lprnet48": "lprnet_crpd48_test_rec.json",
    "clearlpr_ccpd": "clearlpr_ccpd_test_rec.json",
    "clearlpr_cblprd": "clearlpr_cblprd_test_rec.json",
}


def raw_path(name: str) -> Path:
    p = RAW / name
    return p if p.exists() else RES / name


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def close(a, b, tol: float) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(float(a)) and math.isnan(float(b)):
            return True
        return abs(float(a) - float(b)) <= tol
    return a == b


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checksums(manifest: Path) -> int:
    if not manifest.exists():
        print(f"[checksums] 找不到清单: {manifest}")
        return 1
    bad = 0
    n = 0
    for ln in manifest.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        digest, rel = ln.split(None, 1)
        p = ROOT / rel
        n += 1
        if not p.exists():
            print(f"  MISSING  {rel}")
            bad += 1
            continue
        got = sha256_file(p)
        if got != digest:
            print(f"  MISMATCH {rel}")
            bad += 1
    print(f"[checksums] 校验 {n} 个文件，失败 {bad} 个 ({manifest.relative_to(ROOT)})")
    return 0 if bad == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default=str(ROOT / "work" / "crpd_double"), help="含 gt.json 的工作目录（crpd_prepare.py 生成）")
    ap.add_argument("--summary", default=str(RES / "summary.json"))
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--checksums", action="store_true", help="按 MANIFEST.sha256 校验文件完整性")
    ap.add_argument("--checksums-only", action="store_true", help="只校验完整性，不要求数据集")
    args = ap.parse_args()

    rc = 0
    if args.checksums or args.checksums_only:
        rc = verify_checksums(ROOT / "MANIFEST.sha256")
        if args.checksums_only:
            return rc

    gt_dir = Path(args.gt)
    if not (gt_dir / "gt.json").exists():
        print(f"\n[gt] 未找到 {gt_dir / 'gt.json'}")
        print("     请下载 CRPD_double 后执行: export CRPD_DOUBLE_DIR=/path/to/CRPD_double && python scripts/crpd_prepare.py")
        print("     或通过 --gt 指定已生成的 work/crpd_double 目录。")
        return 2

    summary = load_json(Path(args.summary))
    gt = M.load_gt(gt_dir, "test")
    gt_val = M.load_gt(gt_dir, "val")
    n_gt = sum(len(v) for v in gt.values())
    print(f"[gt] test 图像 {len(gt)} 张 / GT 牌 {n_gt} 个；val 图像 {len(gt_val)} 张 / GT 牌 {sum(len(v) for v in gt_val.values())} 个")

    checks = 0
    fails = 0

    def chk(label: str, pub, got) -> None:
        nonlocal checks, fails
        checks += 1
        if not close(pub, got, args.tol):
            fails += 1
            print(f"  FAIL {label}: 发布值={pub} 复算值={got}")

    # ---------------- 检测 ----------------
    print("\n== 检测（COCO AP + val 阈值固定后的 P/R/F1）==")
    for key, fname in DET_FILES.items():
        if key not in summary.get("detection", {}):
            continue
        pub = summary["detection"][key]
        payload = load_json(raw_path(fname))
        preds = payload["images"]
        res = M.evaluate_detection(preds, gt, score_thr=0.5)

        vname = fname.replace("_test_", "_val_")
        vp = raw_path(vname)
        thr = 0.5
        if vp.exists():
            vres = M.evaluate_detection(load_json(vp)["images"], gt_val, score_thr=0.5)
            thr = float(vres["best_f1"]["conf"])
        s, tp, fp, ign, n_g = M._collect(preds, gt, 0.5)
        at_val = M.pr_f1_at_threshold(s, tp, fp, ign, n_g, thr)

        before = fails
        chk(f"{key}.ap50", pub["ap50"], res["ap50"])
        chk(f"{key}.ap75", pub["ap75"], res["ap75"])
        chk(f"{key}.ap50_95", pub["ap50_95"], res["ap50_95"])
        chk(f"{key}.val_thr", pub["val_thr"], thr)
        for m in ("precision", "recall", "f1"):
            chk(f"{key}.at_val_thr.{m}", pub["at_val_thr"][m], at_val[m])
            chk(f"{key}.at_score_thr.{m}", pub["at_score_thr"][m], res["at_score_thr"][m])
        chk(f"{key}.best_f1.f1", pub["best_f1"]["f1"], res["best_f1"]["f1"])
        for size, sm in pub.get("by_size", {}).items():
            chk(f"{key}.by_size[{size}].ap50", sm["ap50"], res["by_size"][size]["ap50"])
            chk(f"{key}.by_size[{size}].recall", sm["recall"], res["by_size"][size]["recall"])
        for typ, tm in pub.get("by_type", {}).items():
            chk(f"{key}.by_type[{typ}].recall", tm["recall"], res["by_type"][typ]["recall"])
        chk(f"{key}.n_preds", pub["n_preds"], sum(len(v) for v in preds.values()))
        status = "OK" if fails == before else "FAIL"
        print(f"  {status:4s} {key:10s} AP50={res['ap50']:.4f} AP50-95={res['ap50_95']:.4f} val_thr={thr:.2f} F1@thr={at_val['f1']:.4f}")

    # ---------------- 端到端 ----------------
    print("\n== 端到端（CRPD 口径：IoU>0.6 且文本完全一致）==")
    for key, fname in E2E_FILES.items():
        if key not in summary.get("e2e", {}):
            continue
        pub = summary["e2e"][key]
        payload = load_json(raw_path(fname))
        preds = payload["images"]
        vname = fname.replace("_test_", "_val_")
        vp = raw_path(vname)
        thr = float(pub["val_thr"])
        if vp.exists():
            vres = M.evaluate_detection(load_json(vp)["images"], gt_val, score_thr=0.5)
            thr = float(vres["best_f1"]["conf"])
        acc = M.evaluate_e2e(preds, gt, 0.6, use_accepted=True, score_thr=thr)
        raw = M.evaluate_e2e(preds, gt, 0.6, use_accepted=False, score_thr=thr)

        before = fails
        chk(f"{key}.val_thr", pub["val_thr"], thr)
        for tag, got in (("accepted", acc), ("raw", raw)):
            for m in ("precision", "recall", "f1"):
                chk(f"{key}.{tag}.{m}", pub[tag][m], got[m])
            chk(f"{key}.{tag}.tp", pub[tag]["tp"], got["tp"])
            chk(f"{key}.{tag}.fp", pub[tag]["fp"], got["fp"])
            chk(f"{key}.{tag}.fn", pub[tag]["fn"], got["fn"])
            for t, v in got.get("recall_by_type", {}).items():
                chk(f"{key}.{tag}.recall_by_type[{t}]", pub[tag]["recall_by_type"][t], v)
            chk(f"{key}.{tag}.clean.recall", pub[tag]["clean"]["recall"], got["clean"]["recall"])
            chk(f"{key}.{tag}.match_stats", pub[tag]["match_stats"], got["match_stats"])
        status = "OK" if fails == before else "FAIL"
        print(f"  {status:4s} {key:10s} thr={thr:.2f} accepted P={acc['precision']:.4f} R={acc['recall']:.4f} F1={acc['f1']:.4f}")

    # ---------------- 识别 ----------------
    print("\n== 识别（oracle GT 裁剪，clean 子集）==")
    for key, fname in REC_FILES.items():
        if key not in summary.get("recognition", {}):
            continue
        pub = summary["recognition"][key]
        records = load_json(raw_path(fname))["records"]
        res = M.evaluate_recognition(records, clean_only=True)
        res_all = M.evaluate_recognition(records, clean_only=False)

        before = fails
        chk(f"{key}.n", pub["n"], res["n"])
        chk(f"{key}.exact_raw", pub["exact_raw"], res["exact_raw"])
        chk(f"{key}.cer", pub["cer"], res["cer"])
        chk(f"{key}.accepted", pub["accepted"], res["accepted"])
        chk(f"{key}.accepted_acc", pub["accepted_acc"], res["accepted_acc"])
        chk(f"{key}.coverage_exact", pub["coverage_exact"], res["coverage_exact"])
        chk(f"{key}.all_exact_raw", pub["all_exact_raw"], res_all["exact_raw"])
        for t, tm in pub.get("per_type", {}).items():
            chk(f"{key}.per_type[{t}].exact_raw", tm["exact_raw"], res["per_type"][t]["exact_raw"])
            chk(f"{key}.per_type[{t}].n", tm["n"], res["per_type"][t]["n"])
        status = "OK" if fails == before else "FAIL"
        print(f"  {status:4s} {key:16s} n={res['n']} exact={res['exact_raw']:.4f} CER={res['cer']:.4f} accepted={res['accepted']:.3f}")

    # ---------------- 补充实验（多种子 / 单类消融 / 同分布对照 / CRPD_single） ----------------
    print("\n== 补充实验（多种子、单类检测消融、同分布对照、CRPD_single 跨数据集）==")
    gt_train = M.load_gt(gt_dir, "train")

    def _e2e_chk(prefix: str, pub: dict, preds: dict, gt_split: dict) -> dict:
        got = M.evaluate_e2e(preds, gt_split, 0.6, use_accepted=True, score_thr=float(pub["score_thr"]))
        for m in ("precision", "recall", "f1", "tp", "fp", "fn"):
            if m in pub:
                chk(f"{prefix}.{m}", pub[m], got[m])
        return got

    def _rec_chk(prefix: str, pub: dict, fname: str) -> dict | None:
        fp_ = raw_path(fname)
        if not fp_.exists():
            return None
        got = M.evaluate_recognition(load_json(fp_)["records"], clean_only=True)
        chk(f"{prefix}.n", pub["n"], got["n"])
        chk(f"{prefix}.exact_raw", pub["exact_raw"], got["exact_raw"])
        chk(f"{prefix}.cer", pub["cer"], got["cer"])
        return got

    # (a) 多种子（YOLO26n / LPRNet seed 0、1）与单类检测消融
    ms_p = RES / "summary_multiseed.json"
    if ms_p.exists():
        ms = load_json(ms_p)
        thr_ms = float(ms.get("threshold", 0.70))
        for key, fname in [("yolo26n_seed42", "yolo26n_test_preds.json"), ("yolo26n_seed0", "yolo26n_seed0_test_preds.json"),
                           ("yolo26n_seed1", "yolo26n_seed1_test_preds.json"), ("yolo26n_singlecls", "yolo26n_singlecls_test_preds.json")]:
            if key not in ms.get("detection", {}):
                continue
            fp_ = raw_path(fname)
            if not fp_.exists():
                continue
            pub = ms["detection"][key]
            preds = load_json(fp_)["images"]
            res = M.evaluate_detection(preds, gt, score_thr=0.5)
            s, tp, fp, ign, n_g = M._collect(preds, gt, 0.5)
            at = M.pr_f1_at_threshold(s, tp, fp, ign, n_g, thr_ms)
            before = fails
            chk(f"multiseed.det.{key}.ap50", pub["ap50"], res["ap50"])
            chk(f"multiseed.det.{key}.ap50_95", pub["ap50_95"], res["ap50_95"])
            chk(f"multiseed.det.{key}.f1_at_thr", pub["f1_at_thr"], at["f1"])
            print(f"  {'OK' if fails == before else 'FAIL':4s} det  {key:18s} AP50={res['ap50']:.4f} AP50-95={res['ap50_95']:.4f} F1@{thr_ms:.2f}={at['f1']:.4f}")
        for key, fname in [("seed42", "finetuned_test_preds.json"), ("seed0", "finetuned_seed0_test_preds.json"), ("seed1", "finetuned_seed1_test_preds.json")]:
            if key not in ms.get("e2e", {}):
                continue
            fp_ = raw_path(fname)
            if not fp_.exists():
                continue
            pub = dict(ms["e2e"][key]); pub["score_thr"] = thr_ms
            before = fails
            got = _e2e_chk(f"multiseed.e2e.{key}", pub, load_json(fp_)["images"], gt)
            print(f"  {'OK' if fails == before else 'FAIL':4s} e2e  {key:18s} P={got['precision']:.4f} R={got['recall']:.4f} F1={got['f1']:.4f}")
        for key, fname in [("lprnet32_seed42", "lprnet_crpd_test_rec.json"), ("lprnet32_seed0", "lprnet_crpd_seed0_test_rec.json"),
                           ("lprnet32_seed1", "lprnet_crpd_seed1_test_rec.json")]:
            if key not in ms.get("recognition", {}):
                continue
            before = fails
            got = _rec_chk(f"multiseed.rec.{key}", ms["recognition"][key], fname)
            if got is not None:
                print(f"  {'OK' if fails == before else 'FAIL':4s} rec  {key:18s} n={got['n']} exact={got['exact_raw']:.4f} CER={got['cer']:.4f}")

    # (b) 同分布对照（CRPD_double train 留出 test_in，800 图 / 1600 牌）
    id_p = RES / "summary_indist.json"
    if id_p.exists():
        ids = load_json(id_p)
        pub = ids["detection"]["yolo26n"]
        payload = load_json(raw_path("indist_yolo26n_preds.json"))
        preds = payload["images"]
        gt_in = {im: gt_train[im] for im in preds if im in gt_train}
        res = M.evaluate_detection(preds, gt_in, score_thr=0.5)
        s, tp, fp, ign, n_g = M._collect(preds, gt_in, 0.5)
        at = M.pr_f1_at_threshold(s, tp, fp, ign, n_g, float(pub.get("val_thr", 0.70)))
        before = fails
        chk("indist.det.ap50", pub["ap50"], res["ap50"])
        chk("indist.det.ap50_95", pub["ap50_95"], res["ap50_95"])
        chk("indist.det.f1_at_val_thr", pub["at_val_thr"]["f1"], at["f1"])
        print(f"  {'OK' if fails == before else 'FAIL':4s} indist det  test_in n_img={len(gt_in)} AP50={res['ap50']:.4f} AP50-95={res['ap50_95']:.4f} F1={at['f1']:.4f}")
        pub = ids["e2e"]["finetuned"]
        before = fails
        got = _e2e_chk("indist.e2e.finetuned", pub, load_json(raw_path("indist_finetuned_preds.json"))["images"], gt_in)
        print(f"  {'OK' if fails == before else 'FAIL':4s} indist e2e  P={got['precision']:.4f} R={got['recall']:.4f} F1={got['f1']:.4f}")
        for key, fname in [("lprnet32_full_on_test_in", "lprnet_crpd_test_in_rec.json"), ("lprnet_indist_on_test_in", "lprnet_indist_test_in_rec.json"),
                           ("lprnet_indist_on_test", "lprnet_indist_test_rec.json")]:
            if key not in ids.get("recognition", {}):
                continue
            before = fails
            got = _rec_chk(f"indist.rec.{key}", ids["recognition"][key], fname)
            if got is not None:
                print(f"  {'OK' if fails == before else 'FAIL':4s} indist rec  {key:26s} n={got['n']} exact={got['exact_raw']:.4f} CER={got['cer']:.4f}")

    # (c) CRPD_single 跨数据集（识别用 oracle 裁剪；检测/端到端需 work/crpd_single/gt.json）
    sg_p = RES / "summary_single.json"
    if sg_p.exists():
        sg = load_json(sg_p)
        for key, fname in [("lprnet32", "single_lprnet32_rec.json"), ("clearlpr_cblprd", "single_clearlpr_cblprd_rec.json")]:
            if key not in sg.get("recognition", {}):
                continue
            before = fails
            got = _rec_chk(f"single.rec.{key}", sg["recognition"][key], fname)
            if got is not None:
                print(f"  {'OK' if fails == before else 'FAIL':4s} single rec  {key:18s} n={got['n']} exact={got['exact_raw']:.4f} CER={got['cer']:.4f}")
        sg_dir = gt_dir.parent / "crpd_single"
        if (sg_dir / "gt.json").exists():
            gt_sg = M.load_gt(sg_dir, "test")
            pub = sg["detection"]["yolo26n"]
            preds = load_json(raw_path("single_yolo26n_preds.json"))["images"]
            res = M.evaluate_detection(preds, gt_sg, score_thr=0.5)
            s, tp, fp, ign, n_g = M._collect(preds, gt_sg, 0.5)
            at = M.pr_f1_at_threshold(s, tp, fp, ign, n_g, float(pub.get("score_thr", 0.5)))
            before = fails
            chk("single.det.ap50", pub["ap50"], res["ap50"])
            chk("single.det.ap50_95", pub["ap50_95"], res["ap50_95"])
            chk("single.det.f1_at_score_thr", pub["at_score_thr"]["f1"], res["at_score_thr"]["f1"])
            print(f"  {'OK' if fails == before else 'FAIL':4s} single det  AP50={res['ap50']:.4f} AP50-95={res['ap50_95']:.4f}")
            for key, fname in [("hyperlpr3", "single_hyperlpr3_preds.json"), ("finetuned", "single_finetuned_preds.json"), ("hybrid", "single_hybrid_preds.json")]:
                if key not in sg.get("e2e", {}):
                    continue
                before = fails
                got = _e2e_chk(f"single.e2e.{key}", sg["e2e"][key], load_json(raw_path(fname))["images"], gt_sg)
                print(f"  {'OK' if fails == before else 'FAIL':4s} single e2e  {key:12s} P={got['precision']:.4f} R={got['recall']:.4f} F1={got['f1']:.4f}")
        else:
            print("  (跳过 CRPD_single 检测/端到端复算：未找到 work/crpd_single/gt.json，运行 scripts/crpd_single_prepare.py 后重试)")

    print(f"\n[summary] 共比对 {checks} 个指标，不一致 {fails} 个（容差 {args.tol:g}）")
    if fails == 0:
        print("[PASS] 所有指标均可由仓库内原始预测 + CRPD 标注独立复算复现。")
    else:
        print("[FAIL] 存在不一致，请检查数据集/标注版本、依赖版本与 summary.json 是否对应。")
    return 0 if (fails == 0 and rc == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
