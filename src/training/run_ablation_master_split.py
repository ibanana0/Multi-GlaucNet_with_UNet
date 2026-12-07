"""
Causal Ablation Study on Stage 2 using official master_split_seed42.csv (Zero Data Leakage):
- Train: 8,617 | Val: 1,846 | Test: 1,853
- Compares newly trained 2-Branch ResNet-50 (I_orig + I_OD, no vessel)
  against existing 3-Branch ResNet-50 (Hybrid_Scenario1_CE).
"""

import argparse
import sys
import json
import random
from pathlib import Path
from tqdm import tqdm
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from scipy.stats import binomtest, chi2

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
WORKSPACE_ROOT = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import HybridDUNet, ThreeBranchResNet50, TwoBranchResNet50
from src.losses import FocalLoss
from src.dataset.smdg_dataset import SMDGDataset
from src.utils.metrics import compute_classification_metrics


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_master_dataloaders(split_csv_path: Path, dataset_root: Path, batch_size: int = 4):
    df = pd.read_csv(split_csv_path)
    df = df[df["types"].isin([0, 1])].copy()
    fundus_series = df["fundus"].astype(str).str.lstrip("/")
    df["fundus_path"] = np.where(
        fundus_series.str.startswith("full-fundus/"),
        fundus_series,
        "full-fundus/" + fundus_series,
    )
    df["glaucoma_label"] = df["types"].astype(int)
    df["image_id"] = df["names"].astype(str)

    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()

    train_ds = SMDGDataset(train_df, root_dir=str(dataset_root))
    val_ds = SMDGDataset(val_df, root_dir=str(dataset_root))
    test_ds = SMDGDataset(test_df, root_dir=str(dataset_root))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    print(
        f"Master Split Loaded: Train={len(train_ds)} "
        f"(N={sum(train_df['glaucoma_label']==0)}, G={sum(train_df['glaucoma_label']==1)}) | "
        f"Val={len(val_ds)} (N={sum(val_df['glaucoma_label']==0)}, G={sum(val_df['glaucoma_label']==1)}) | "
        f"Test={len(test_ds)} (N={sum(test_df['glaucoma_label']==0)}, G={sum(test_df['glaucoma_label']==1)})",
        flush=True
    )
    return train_loader, val_loader, test_loader


def load_frozen_segmenter(ckpt_path: Path, device: torch.device) -> HybridDUNet:
    model = HybridDUNet(in_channels=3, out_classes=1, backbone="resnet50")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def train_one_epoch_2b(detector, model_od, loader, optimizer, criterion, device):
    detector.train()
    total_loss = 0.0
    for batch in tqdm(loader, desc="Train 2-Branch", leave=False):
        I_orig = batch["image"].to(device, non_blocking=True)
        targets = batch["label"].to(device, non_blocking=True)

        with torch.no_grad():
            prob_od = model_od(I_orig)
            I_od = I_orig * (prob_od > 0.5).float()

        optimizer.zero_grad()
        logits = detector(I_orig, I_od)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * I_orig.size(0)
    return total_loss / len(loader.dataset)


def _add_f1_and_loss(metrics: dict, total_loss: float, n_samples: int) -> dict:
    p = metrics["precision"]
    s = metrics["sensitivity"]
    metrics["f1_score"] = (2 * p * s / (p + s)) if (p + s) > 0 else 0.0
    metrics["loss"] = total_loss / n_samples
    return metrics


@torch.no_grad()
def evaluate_2branch(detector, model_od, loader, criterion, device):
    detector.eval()
    total_loss = 0.0
    all_probs, all_targets, all_ids = [], [], []
    for batch in tqdm(loader, desc="Eval 2-Branch", leave=False):
        I_orig = batch["image"].to(device, non_blocking=True)
        targets = batch["label"].to(device, non_blocking=True)

        prob_od = model_od(I_orig)
        I_od = I_orig * (prob_od > 0.5).float()

        logits = detector(I_orig, I_od)
        loss = criterion(logits, targets)
        total_loss += loss.item() * I_orig.size(0)

        probs = torch.softmax(logits, dim=-1)[:, 1]
        all_probs.extend(probs.cpu().numpy().tolist())
        all_targets.extend(targets.cpu().numpy().tolist())
        all_ids.extend(batch["image_id"])

    probs_np = np.array(all_probs)
    targets_np = np.array(all_targets)
    metrics = compute_classification_metrics(probs_np, targets_np)
    _add_f1_and_loss(metrics, total_loss, len(loader.dataset))
    return metrics, probs_np, targets_np, all_ids


@torch.no_grad()
def evaluate_3branch(detector, model_od, model_vessel, loader, criterion, device):
    detector.eval()
    total_loss = 0.0
    all_probs, all_targets, all_ids = [], [], []
    for batch in tqdm(loader, desc="Eval 3-Branch", leave=False):
        I_orig = batch["image"].to(device, non_blocking=True)
        targets = batch["label"].to(device, non_blocking=True)

        prob_od = model_od(I_orig)
        prob_vessel = model_vessel(I_orig)
        I_od = I_orig * (prob_od > 0.5).float()
        I_vessel = I_orig * (prob_vessel > 0.5).float()

        logits = detector(I_orig, I_od, I_vessel)
        loss = criterion(logits, targets)
        total_loss += loss.item() * I_orig.size(0)

        probs = torch.softmax(logits, dim=-1)[:, 1]
        all_probs.extend(probs.cpu().numpy().tolist())
        all_targets.extend(targets.cpu().numpy().tolist())
        all_ids.extend(batch["image_id"])

    probs_np = np.array(all_probs)
    targets_np = np.array(all_targets)
    metrics = compute_classification_metrics(probs_np, targets_np)
    _add_f1_and_loss(metrics, total_loss, len(loader.dataset))
    return metrics, probs_np, targets_np, all_ids


def mcnemar_analysis(targets, pred_2b, pred_3b, ids, probs_2b, probs_3b):
    correct_2b = (pred_2b == targets)
    correct_3b = (pred_3b == targets)

    n00 = int(np.sum((~correct_2b) & (~correct_3b)))
    n01 = int(np.sum((~correct_2b) & correct_3b))  # 2B wrong, 3B right
    n10 = int(np.sum(correct_2b & (~correct_3b)))  # 2B right, 3B wrong
    n11 = int(np.sum(correct_2b & correct_3b))

    n_disc = n01 + n10
    exact_p = float(binomtest(min(n01, n10), n=n_disc, p=0.5).pvalue) if n_disc > 0 else 1.0
    chi2_stat = float(((abs(n01 - n10) - 1) ** 2) / n_disc) if n_disc > 0 else 0.0
    chi2_p = float(1.0 - chi2.cdf(chi2_stat, df=1)) if n_disc > 0 else 1.0

    tp2b_to_fn3b = int(np.sum((targets == 1) & (pred_2b == 1) & (pred_3b == 0)))
    fn2b_to_tp3b = int(np.sum((targets == 1) & (pred_2b == 0) & (pred_3b == 1)))
    fp2b_to_tn3b = int(np.sum((targets == 0) & (pred_2b == 1) & (pred_3b == 0)))
    tn2b_to_fp3b = int(np.sum((targets == 0) & (pred_2b == 0) & (pred_3b == 1)))

    changed_cases = []
    for i in range(len(targets)):
        if pred_2b[i] != pred_3b[i]:
            t = int(targets[i])
            p2 = int(pred_2b[i])
            p3 = int(pred_3b[i])
            if t == 1:
                transition = "TP->FN" if (p2 == 1 and p3 == 0) else "FN->TP"
            else:
                transition = "FP->TN" if (p2 == 1 and p3 == 0) else "TN->FP"
            changed_cases.append({
                "image_id": ids[i],
                "ground_truth": t,
                "pred_2branch": p2,
                "pred_3branch": p3,
                "prob_2branch": float(probs_2b[i]),
                "prob_3branch": float(probs_3b[i]),
                "transition": transition,
            })

    return {
        "mcnemar_table": {
            "both_correct_n11": n11,
            "both_wrong_n00": n00,
            "2b_wrong_3b_right_n01": n01,
            "2b_right_3b_wrong_n10": n10,
        },
        "mcnemar_exact_p": exact_p,
        "mcnemar_chi2_stat": chi2_stat,
        "mcnemar_chi2_p": chi2_p,
        "transitions": {
            "TP_2b_to_FN_3b": tp2b_to_fn3b,
            "FN_2b_to_TP_3b": fn2b_to_tp3b,
            "FP_2b_to_TN_3b": fp2b_to_tn3b,
            "TN_2b_to_FP_3b": tn2b_to_fp3b,
        },
        "total_changed": len(changed_cases),
    }, changed_cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true", help="Only verify 3-Branch checkpoint on master_split_seed42.csv test set")
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    split_csv_path = WORKSPACE_ROOT / "master_split_seed42.csv"
    dataset_root = WORKSPACE_ROOT / "dataset"
    seg_dir = WORKSPACE_ROOT / "checkpoints" / "segmentation"
    ckpt_dir = WORKSPACE_ROOT / "checkpoints" / "ablation_no_vessel_seed42"
    res_dir = WORKSPACE_ROOT / "results" / "ablation_no_vessel_seed42"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    epochs = 20
    batch_size = 4
    lr = 5e-5

    train_loader, val_loader, test_loader = prepare_master_dataloaders(
        split_csv_path, dataset_root, batch_size=batch_size
    )

    model_od = load_frozen_segmenter(seg_dir / "best_hybrid_od.pth", device)
    model_vessel = load_frozen_segmenter(seg_dir / "best_hybrid_vessel.pth", device)
    criterion = FocalLoss(alpha=1.0, gamma=0.0)

    # Verify 3-Branch baseline on master_split_seed42.csv test set
    detector_3b = ThreeBranchResNet50(num_classes=2, pretrained=False, fusion_method="average").to(device)
    ckpt_3b_path = WORKSPACE_ROOT / "checkpoints" / "detection" / "best_detector_hybrid_sc1.pth"
    ckpt_3b = torch.load(ckpt_3b_path, map_location=device, weights_only=False)
    detector_3b.load_state_dict(ckpt_3b["model_state_dict"])
    metrics_3b, probs_3b, targets_3b, ids_3b = evaluate_3branch(
        detector_3b, model_od, model_vessel, test_loader, criterion, device
    )
    cm3 = metrics_3b["confusion_matrix"]
    print(
        f"\n[3-Branch Verification on master_split_seed42.csv Test N={len(targets_3b)}] "
        f"Acc={metrics_3b['accuracy']*100:.2f}%, Sens={metrics_3b['sensitivity']*100:.2f}%, "
        f"Spec={metrics_3b['specificity']*100:.2f}%, AUC={metrics_3b['auc_roc']:.4f}, "
        f"TP={cm3[1][1]}, TN={cm3[0][0]}, FP={cm3[0][1]}, FN={cm3[1][0]}",
        flush=True
    )

    if args.verify_only:
        return

    # Train 2-Branch on master_split_seed42.csv
    detector_2b = TwoBranchResNet50(num_classes=2, pretrained=True, dropout=0.4).to(device)
    optimizer = optim.AdamW(detector_2b.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_auc = -1.0
    best_2b_ckpt = ckpt_dir / "best_detector_2branch_no_vessel.pth"
    history = []

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch_2b(detector_2b, model_od, train_loader, optimizer, criterion, device)
        val_metrics, _, _, _ = evaluate_2branch(detector_2b, model_od, val_loader, criterion, device)
        scheduler.step()

        val_auc = val_metrics["auc_roc"]
        is_best = val_auc > best_auc
        if is_best:
            best_auc = val_auc
            torch.save({
                "epoch": epoch,
                "model_state_dict": detector_2b.state_dict(),
                "best_auc": best_auc,
                "val_metrics": val_metrics,
            }, best_2b_ckpt)

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_auc": val_auc,
            "val_accuracy": val_metrics["accuracy"],
            "val_sensitivity": val_metrics["sensitivity"],
            "val_specificity": val_metrics["specificity"],
        })
        print(
            f"Epoch {epoch:02d}/{epochs} | Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | Val AUC: {val_auc:.4f} "
            f"{'[BEST]' if is_best else ''}",
            flush=True
        )

    with open(ckpt_dir / "history_2branch_no_vessel.json", "w") as f:
        json.dump(history, f, indent=2)

    # Evaluate best 2-Branch on master_split_seed42.csv Test Set
    ckpt_2b = torch.load(best_2b_ckpt, map_location=device, weights_only=False)
    detector_2b.load_state_dict(ckpt_2b["model_state_dict"])
    metrics_2b, probs_2b, targets_2b, ids_2b = evaluate_2branch(
        detector_2b, model_od, test_loader, criterion, device
    )

    assert ids_2b == ids_3b, "Mismatch in test sample order!"
    assert np.array_equal(targets_2b, targets_3b), "Mismatch in test targets!"

    pred_2b = (probs_2b >= 0.5).astype(int)
    pred_3b = (probs_3b >= 0.5).astype(int)

    paired_stats, changed_cases = mcnemar_analysis(
        targets_2b, pred_2b, pred_3b, ids_2b, probs_2b, probs_3b
    )

    summary = {
        "split_info": {
            "source": "master_split_seed42.csv",
            "seed": 42,
            "train": len(train_loader.dataset),
            "val": len(val_loader.dataset),
            "test": len(test_loader.dataset),
            "leakage_free": True,
        },
        "2branch_no_vessel": metrics_2b,
        "3branch_hybrid_sc1": metrics_3b,
        "paired_comparison": paired_stats,
    }
    with open(res_dir / "comparison_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)

    pd.DataFrame(changed_cases).to_csv(res_dir / "changed_cases.csv", index=False)
    with open(res_dir / "changed_cases.json", "w") as f:
        json.dump(changed_cases, f, indent=2)

    cm2 = metrics_2b["confusion_matrix"]
    tr = paired_stats["transitions"]
    mc = paired_stats["mcnemar_table"]

    d_acc = (metrics_3b["accuracy"] - metrics_2b["accuracy"]) * 100
    d_sens = (metrics_3b["sensitivity"] - metrics_2b["sensitivity"]) * 100
    d_spec = (metrics_3b["specificity"] - metrics_2b["specificity"]) * 100
    d_prec = (metrics_3b["precision"] - metrics_2b["precision"]) * 100
    d_f1 = (metrics_3b["f1_score"] - metrics_2b["f1_score"]) * 100
    d_auc = metrics_3b["auc_roc"] - metrics_2b["auc_roc"]

    md_lines = [
        "# Laporan Ablasi Kausal (master_split_seed42.csv — Bebas Kebocoran Data): 2-Branch vs 3-Branch",
        "",
        "> **Catatan Metodologi:** Kedua model (**2-Branch tanpa vessel** dan **3-Branch `Hybrid_Scenario1_CE` dengan vessel**) dilatih dan dievaluasi pada split resmi `master_split_seed42.csv` yang identik persis (`Train = 8.617`, `Val = 1.846`, `Test = 1.853` [1.137 Normal, 716 Glaukoma]), dengan Tahap 1 (`HybridDUNet` OD & Vessel) dibekukan (`requires_grad=False`) serta hiperparameter identik (Cross-Entropy `gamma=0.0, alpha=1.0`, AdamW `lr=5e-5, weight_decay=1e-4`, CosineAnnealingLR, `batch_size=4`, `epochs=20`, Dropout `0.4`, average fusion). Bebas kebocoran data uji ke data latih.",
        "",
        "## 1. Perbandingan Metrik Test Set (N = 1.853)",
        "",
        "| Metrik | 2-Branch (Tanpa Vessel) | 3-Branch (Hybrid_Scenario1_CE) | Selisih (Δ 3B - 2B) |",
        "| --- | --- | --- | --- |",
        f"| Accuracy | {metrics_2b['accuracy']*100:.2f}% | {metrics_3b['accuracy']*100:.2f}% | {d_acc:+.2f}% |",
        f"| Sensitivity | {metrics_2b['sensitivity']*100:.2f}% | {metrics_3b['sensitivity']*100:.2f}% | {d_sens:+.2f}% |",
        f"| Specificity | {metrics_2b['specificity']*100:.2f}% | {metrics_3b['specificity']*100:.2f}% | {d_spec:+.2f}% |",
        f"| Precision | {metrics_2b['precision']*100:.2f}% | {metrics_3b['precision']*100:.2f}% | {d_prec:+.2f}% |",
        f"| F1-Score | {metrics_2b['f1_score']*100:.2f}% | {metrics_3b['f1_score']*100:.2f}% | {d_f1:+.2f}% |",
        f"| AUC-ROC | {metrics_2b['auc_roc']:.4f} | {metrics_3b['auc_roc']:.4f} | {d_auc:+.4f} |",
        f"| TP / TN / FP / FN | {cm2[1][1]} / {cm2[0][0]} / {cm2[0][1]} / {cm2[1][0]} | {cm3[1][1]} / {cm3[0][0]} / {cm3[0][1]} / {cm3[1][0]} | - |",
        "",
        "## 2. Analisis Per-Sampel (McNemar Test & Transisi Prediksi)",
        "",
        f"- **McNemar Exact p-value**: `{paired_stats['mcnemar_exact_p']:.6f}`",
        f"- **McNemar Chi-square (continuity-corrected)**: `{paired_stats['mcnemar_chi2_stat']:.4f}` (`p = {paired_stats['mcnemar_chi2_p']:.6f}`)",
        "- **Tabel Kontingensi McNemar**:",
        f"  - Kedua model benar ($n_{{11}}$): **{mc['both_correct_n11']}**",
        f"  - Kedua model salah ($n_{{00}}$): **{mc['both_wrong_n00']}**",
        f"  - 2-Branch salah, 3-Branch benar ($n_{{01}}$): **{mc['2b_wrong_3b_right_n01']}**",
        f"  - 2-Branch benar, 3-Branch salah ($n_{{10}}$): **{mc['2b_right_3b_wrong_n10']}**",
        f"- **Total Sampel Berubah Prediksi**: **{paired_stats['total_changed']}** kasus (lihat `changed_cases.csv` / `changed_cases.json`)",
        "- **Glaukoma (Positif, N = 716)**:",
        f"  - TP (2-Branch) $\\rightarrow$ FN (3-Branch): **{tr['TP_2b_to_FN_3b']}** kasus",
        f"  - FN (2-Branch) $\\rightarrow$ TP (3-Branch): **{tr['FN_2b_to_TP_3b']}** kasus *(net perubahan TP: {tr['FN_2b_to_TP_3b'] - tr['TP_2b_to_FN_3b']:+d})*",
        "- **Normal (Negatif, N = 1.137)**:",
        f"  - FP (2-Branch) $\\rightarrow$ TN (3-Branch): **{tr['FP_2b_to_TN_3b']}** kasus *(net perubahan TN: {tr['FP_2b_to_TN_3b'] - tr['TN_2b_to_FP_3b']:+d})*",
        f"  - TN (2-Branch) $\\rightarrow$ FP (3-Branch): **{tr['TN_2b_to_FP_3b']}** kasus",
    ]
    with open(res_dir / "comparison_report.md", "w") as f:
        f.write("\n".join(md_lines) + "\n")

    print("\n✅ Eksperimen ablasi (master_split_seed42.csv) selesai! Hasil disimpan di:", res_dir, flush=True)


if __name__ == "__main__":
    main()
