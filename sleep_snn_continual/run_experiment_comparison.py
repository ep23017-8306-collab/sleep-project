# -*- coding: utf-8 -*-
"""
================================================================================
 先輩(神谷涼太 2025)の実験設定を再現し、Sleep-SNN-Continual-Systemの結果と比較する
================================================================================

【実験設定（ユーザー指定 / 神谷2025 4.1.1節・4.2.3節を踏襲）】
    1. MNISTを対象に、クラス[0,1,2,3,4]を1エポック目(Day1)、
       クラス[5,6,7,8,9]を2エポック目(Day2)として追加学習する。
    2. 全クラスを学習した後、テストデータに対する認識率を評価する（夜間学習後）。
    3. 夜学習の前後で結果を比較する（表1相当：夜間学習の効果）。
    4. Adapter(LoRA)を除去した場合の認識率・再構成画像への影響を確認する
       （表2相当：提案手法とアダプタなし手法の比較）。

本スクリプトは、`sleep_snn_continual_system.py` の
SleepSNNModel / Trainer / NapController / DynamicMoE を用いて
上記4段階を実行し、先輩の結果（表1・表2）と同じ形式で結果を出力する。
================================================================================
"""

import copy
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from sleep_snn_continual_system import (
    set_seed, get_device, get_datasets,
    build_fewshot_subset, build_eval_subset,
    SleepSNNModel, NapController, Trainer, reparameterize,
)


def print_table(title, header_cols, rows, avg_row=None):
    print(f"\n{title}")
    col_w = [8] + [18] * (len(header_cols) - 1)
    header = "".join(h.ljust(w) for h, w in zip(header_cols, col_w))
    print(header)
    print("-" * len(header))
    for row in rows:
        print("".join(str(v).ljust(w) for v, w in zip(row, col_w)))
    if avg_row is not None:
        print("-" * len(header))
        print("".join(str(v).ljust(w) for v, w in zip(avg_row, col_w)))


def main():
    set_seed(42)
    device = get_device()
    print(f"使用デバイス: {device}")

    # ---- 実験設定（神谷2025 踏襲） ----
    dataset_name = "mnist"
    shots = 30           # Few-shot: 1クラスあたりの学習サンプル数
    batch_size = 16
    epochs_day = 3
    epochs_night = 3

    day1_classes = [0, 1, 2, 3, 4]
    day2_classes = [5, 6, 7, 8, 9]
    all_classes = day1_classes + day2_classes

    train_ds, test_ds, input_dim = get_datasets(dataset_name)

    day1_train = build_fewshot_subset(train_ds, day1_classes, shots, seed=42)
    day2_train = build_fewshot_subset(train_ds, day2_classes, shots, seed=42)
    all_eval = build_eval_subset(test_ds, all_classes)

    day1_loader = DataLoader(day1_train, batch_size=batch_size, shuffle=True)
    day2_loader = DataLoader(day2_train, batch_size=batch_size, shuffle=True)
    all_eval_loader = DataLoader(all_eval, batch_size=256, shuffle=False)
    recon_eval_loader = DataLoader(all_eval, batch_size=256, shuffle=False)

    # ---- モデル構築 ----
    model = SleepSNNModel(
        input_dim=input_dim, n_classes=10,
        hidden_dim=512, latent_dim=128,
        lora_r=8, lora_alpha=16,
        moe_confidence_threshold=0.5, moe_consecutive_fail=3, moe_max_experts=8,
    )
    nap_controller = NapController(fatigue_threshold=0.75, nap_max_steps=5,
                                    nap_weight_update_clip=0.01, cooldown_steps=20)
    trainer = Trainer(model=model, device=device, nap_controller=nap_controller,
                       lr_day=1e-3, lr_night=1e-3)

    # =========================================================
    # Day1昼 -> Day1夜 -> Day2昼 -> Day2夜（全クラス追加学習まで実施）
    # =========================================================
    trainer.train_day(day1_loader, epochs=epochs_day, day_label="Day1 (クラス0-4)")
    trainer.train_night(epochs=epochs_night, day_label="Day1 (クラス0-4)", batch_size=batch_size)

    trainer.train_day(day2_loader, epochs=epochs_day, day_label="Day2 (クラス5-9)")

    # ---- 「夜学習前」= Day2昼学習直後（全クラス学習済み、まだ夜間統合前）の評価 ----
    _, before_night_acc = trainer.evaluate(
        all_eval_loader, all_classes, "全クラス学習後・夜学習前(Daytime)",
        return_detail=True)

    # ---- 夜間学習（睡眠フェーズ）を実行 ----
    trainer.train_night(epochs=epochs_night, day_label="Day2 (クラス5-9)", batch_size=batch_size)

    # ---- 「夜学習後」の評価 ----
    _, after_night_acc = trainer.evaluate(
        all_eval_loader, all_classes, "全クラス学習後・夜学習後(Nighttime)",
        return_detail=True)

    # =========================================================
    # 表1：夜間学習の効果（Before Nighttime vs After Nighttime）
    # =========================================================
    rows = []
    before_list, after_list = [], []
    for c in sorted(all_classes):
        b = before_night_acc[c]
        a = after_night_acc[c]
        before_list.append(b)
        after_list.append(a)
        rows.append([c, f"{b:.2f}", f"{a:.2f}"])
    avg_before = float(np.mean(before_list))
    avg_after = float(np.mean(after_list))
    print_table("=== 表1: 夜間学習の効果（本実装の結果） ===",
                ["Class", "After Daytime(%)", "After Nighttime(%)"],
                rows,
                avg_row=["Average", f"{avg_before:.2f}", f"{avg_after:.2f}"])

    # =========================================================
    # 表2：提案手法とアダプタなし手法の比較
    # =========================================================
    # 提案手法（Adapter有効）での認識率は「夜学習後」の結果をそのまま使用
    proposed_acc = after_night_acc
    proposed_recon_mse = trainer.evaluate_reconstruction_quality(recon_eval_loader)

    # Adapterを無効化して再評価（重みは変更せず、LoRAの寄与のみをOFFにする）
    model.set_adapter(False)
    _, without_adapter_acc = trainer.evaluate(
        all_eval_loader, all_classes, "Adapter除去後（Without Adapter）",
        return_detail=True)
    without_adapter_recon_mse = trainer.evaluate_reconstruction_quality(recon_eval_loader)
    model.set_adapter(True)  # 元に戻す

    rows2 = []
    proposed_list, without_list = [], []
    for c in sorted(all_classes):
        p = proposed_acc[c]
        w = without_adapter_acc[c]
        proposed_list.append(p)
        without_list.append(w)
        rows2.append([c, f"{p:.2f}", f"{w:.2f}"])
    avg_proposed = float(np.mean(proposed_list))
    avg_without = float(np.mean(without_list))
    print_table("=== 表2: 提案手法とアダプタなし手法の比較（本実装の結果） ===",
                ["Class", "Proposed(%)", "Without Adapter(%)"],
                rows2,
                avg_row=["Average", f"{avg_proposed:.2f}", f"{avg_without:.2f}"])

    print("\n=== 再構成誤差（MSE, 画素値0-1スケール, 値が小さいほど高品質） ===")
    print(f"  Proposed Method (Adapter有効) : {proposed_recon_mse:.4f}")
    print(f"  Without Adapter               : {without_adapter_recon_mse:.4f}")
    recon_degradation = (without_adapter_recon_mse - proposed_recon_mse) / max(proposed_recon_mse, 1e-8) * 100
    print(f"  → Adapter除去による再構成誤差の増加率: {recon_degradation:+.1f}%")

    # =========================================================
    # 先輩の結果（ユーザー提示の表1・表2）とのサマリ比較
    # =========================================================
    senior_table1 = {
        0: (98.36, 89.08), 1: (99.47, 92.51), 2: (80.72, 67.54), 3: (85.15, 74.52),
        4: (89.21, 67.68), 5: (46.86, 77.91), 6: (62.73, 91.96), 7: (50.97, 81.32),
        8: (35.73, 84.29), 9: (16.55, 78.30),
    }
    senior_avg_before = float(np.mean([v[0] for v in senior_table1.values()]))
    senior_avg_after = float(np.mean([v[1] for v in senior_table1.values()]))

    senior_table2 = {
        0: (89.08, 77.86), 1: (92.51, 93.30), 2: (67.54, 78.88), 3: (74.52, 74.75),
        4: (67.68, 39.51), 5: (77.91, 76.91), 6: (91.96, 92.59), 7: (81.32, 82.49),
        8: (84.29, 67.66), 9: (78.30, 70.17),
    }
    senior_avg_proposed = float(np.mean([v[0] for v in senior_table2.values()]))
    senior_avg_without = float(np.mean([v[1] for v in senior_table2.values()]))

    print("\n" + "=" * 70)
    print(" 先輩の結果 vs 本実装（Sleep-SNN-Continual-System）の比較サマリ")
    print("=" * 70)
    print(f"[表1: 夜間学習の効果]")
    print(f"  先輩   : Before={senior_avg_before:.2f}%  After={senior_avg_after:.2f}%  "
          f"改善幅={senior_avg_after - senior_avg_before:+.2f}pt")
    print(f"  本実装 : Before={avg_before:.2f}%  After={avg_after:.2f}%  "
          f"改善幅={avg_after - avg_before:+.2f}pt")

    print(f"\n[表2: Adapter有無の比較]")
    print(f"  先輩   : Proposed={senior_avg_proposed:.2f}%  WithoutAdapter={senior_avg_without:.2f}%  "
          f"低下幅={senior_avg_proposed - senior_avg_without:+.2f}pt")
    print(f"  本実装 : Proposed={avg_proposed:.2f}%  WithoutAdapter={avg_without:.2f}%  "
          f"低下幅={avg_proposed - avg_without:+.2f}pt")
    print("=" * 70)


if __name__ == "__main__":
    main()
