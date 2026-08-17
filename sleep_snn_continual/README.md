# Sleep-SNN-Continual-System

「睡眠期間を導入した Few-shot 継続学習」（神谷涼太, 2025 / 岸本優真, 2024）の
昼夜学習フレームワークをベースに、以下の2つの新規提案を統合した
PyTorch実装です。

## 構成

- **[神谷モデルベース]**：LoRAアダプタ付きVAE Encoder/Decoder ＋ K-NN(最近傍法)認識ヘッド。
  昼学習でLoRA学習＋プロトタイプ更新、夜学習でGenerative Replay ＋ 特徴蒸留Loss ＋
  識別Loss ＋ Contrastive Lossによる全体再構築を行います。
- **[提案①] 海馬専門家モジュール（SNN Dynamic MoE）**：`SNNExpertModule`（LIFニューロン
  ＋ サロゲート勾配）、`RoutingNetwork`（振り分け係）、`DynamicMoE`
  （動的生成・Merge/Prune整理）で構成。
- **[提案②] 動的代謝コントロール（お昼寝機能）**：`NapController` が疲労スコア
  （エラー率・損失変化率・出力ブレの重み付き和）を算出し、閾値超過時にポアソン
  ノイズ注入による軽微な自己修正（Nap）を実行。時間制限・更新量制限・クールダウンの
  3つの安全装置を備えます。

## ファイル

- `sleep_snn_continual_system.py` : 単一実行可能なPyTorchスクリプト
  （`SNNExpertModule` / `NapController` / `SleepSNNModel` / `Trainer` を含む）

## 実行方法

```bash
pip install torch torchvision numpy

# MNIST（デフォルト）でのDay1昼→Day1夜→Day2昼→Day2夜サイクルを実行
python sleep_snn_continual_system.py --dataset mnist --shots 30 --epochs_day 3 --epochs_night 3

# CIFAR-10で実行する場合
python sleep_snn_continual_system.py --dataset cifar10 --shots 30 --epochs_day 3 --epochs_night 3
```

### 主なオプション

| オプション | 説明 | デフォルト |
|---|---|---|
| `--dataset` | `mnist` または `cifar10` | `mnist` |
| `--shots` | 1クラスあたりのFew-shotサンプル数 | 30 |
| `--epochs_day` / `--epochs_night` | 昼／夜学習のエポック数 | 3 / 3 |
| `--moe_confidence_threshold` | [提案①] 未知タスク判定の確信度閾値 | 0.5 |
| `--moe_consecutive_fail` | [提案①] 新規モジュール追加に必要な連続失敗回数 | 3 |
| `--fatigue_threshold` | [提案②] Nap発動の疲労スコア閾値 | 0.75 |
| `--nap_max_steps` | [提案②] 安全装置1：Napのステップ数上限 | 5 |
| `--nap_weight_update_clip` | [提案②] 安全装置2：Nap中の勾配ノルム上限 | 0.01 |
| `--cooldown_steps` | [提案②] 安全装置3：Nap後のクールダウン期間 | 20 |

## 実験設定（神谷2025を踏襲）

- Day1：クラス[0,1,2,3,4] のFew-shotデータを学習
- Day2：クラス[5,6,7,8,9] のFew-shotデータを追加学習
- 各段階（Day1昼／Day1夜／Day2昼／Day2夜）終了後にクラス別精度・平均認識率を出力

## 動作確認

MNISTデータセット・小規模設定（shots=8〜10, epochs=1）にて、
昼夜学習サイクル・Nap発動・SNN専門家モジュールの動的生成とMerge/Prune整理が
正常に動作することを確認済みです。
