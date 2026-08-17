# -*- coding: utf-8 -*-
"""
論文(神谷2025 Table4.2)実設定に近いハイパーパラメータでの再現実験
(LoRA r=128, alpha=256 / shots増 / epoch増)
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from torch.utils.data import DataLoader
from sleep_snn_continual_system import (
    set_seed, get_device, get_datasets,
    build_fewshot_subset, build_eval_subset,
    SleepSNNModel, NapController, Trainer,
)

def main():
    set_seed(42)
    device = get_device()
    dataset_name = "mnist"
    shots = 100
    batch_size = 32
    epochs_day = 5
    epochs_night = 5

    day1_classes = [0,1,2,3,4]
    day2_classes = [5,6,7,8,9]
    all_classes = day1_classes + day2_classes

    train_ds, test_ds, input_dim = get_datasets(dataset_name)
    day1_train = build_fewshot_subset(train_ds, day1_classes, shots, seed=42)
    day2_train = build_fewshot_subset(train_ds, day2_classes, shots, seed=42)
    all_eval = build_eval_subset(test_ds, all_classes)

    day1_loader = DataLoader(day1_train, batch_size=batch_size, shuffle=True)
    day2_loader = DataLoader(day2_train, batch_size=batch_size, shuffle=True)
    all_eval_loader = DataLoader(all_eval, batch_size=256, shuffle=False)
    recon_eval_loader = DataLoader(all_eval, batch_size=256, shuffle=False)

    model = SleepSNNModel(
        input_dim=input_dim, n_classes=10,
        hidden_dim=512, latent_dim=128,
        lora_r=128, lora_alpha=256,
        moe_confidence_threshold=0.5, moe_consecutive_fail=3, moe_max_experts=8,
    )
    nap_controller = NapController(fatigue_threshold=0.75, nap_max_steps=5,
                                    nap_weight_update_clip=0.01, cooldown_steps=20)
    trainer = Trainer(model=model, device=device, nap_controller=nap_controller,
                       lr_day=1e-3, lr_night=1e-3)

    trainer.train_day(day1_loader, epochs=epochs_day, day_label="Day1")
    trainer.train_night(epochs=epochs_night, day_label="Day1", batch_size=batch_size)
    trainer.train_day(day2_loader, epochs=epochs_day, day_label="Day2")

    _, before = trainer.evaluate(all_eval_loader, all_classes, "夜学習前", return_detail=True)
    trainer.train_night(epochs=epochs_night, day_label="Day2", batch_size=batch_size)
    _, after = trainer.evaluate(all_eval_loader, all_classes, "夜学習後", return_detail=True)

    avg_before = float(np.mean(list(before.values())))
    avg_after = float(np.mean(list(after.values())))
    print(f"\n[表1] Before={avg_before:.2f}% After={avg_after:.2f}% 改善幅={avg_after-avg_before:+.2f}pt")
    for c in sorted(all_classes):
        print(f"  Class {c}: {before[c]:.2f}% -> {after[c]:.2f}%")

    proposed_recon = trainer.evaluate_reconstruction_quality(recon_eval_loader)
    model.set_adapter(False)
    _, without = trainer.evaluate(all_eval_loader, all_classes, "Adapter除去", return_detail=True)
    without_recon = trainer.evaluate_reconstruction_quality(recon_eval_loader)
    model.set_adapter(True)

    avg_proposed = avg_after
    avg_without = float(np.mean(list(without.values())))
    print(f"\n[表2] Proposed={avg_proposed:.2f}% WithoutAdapter={avg_without:.2f}% 低下幅={avg_proposed-avg_without:+.2f}pt")
    for c in sorted(all_classes):
        print(f"  Class {c}: {after[c]:.2f}% -> {without[c]:.2f}%")
    print(f"\n再構成MSE: Proposed={proposed_recon:.4f} WithoutAdapter={without_recon:.4f} 増加率={(without_recon-proposed_recon)/max(proposed_recon,1e-8)*100:+.1f}%")

if __name__ == "__main__":
    main()
