# -*- coding: utf-8 -*-
"""
================================================================================
 Sleep-SNN-Continual-System
 「睡眠期間を導入した Few-shot 継続学習」への新規提案統合モデル
================================================================================

■ 本コードの構成（3つの起源を明示）
    [神谷モデルベース]  : 神谷涼太(2025)「睡眠期間を導入したFew-shot継続学習」を踏襲。
                           - 昼間学習：LoRAアダプタ付きVAE Encoder による特徴抽出
                                       ＋ K-NN(最近傍法)認識ヘッドでのプロトタイプ更新
                           - 夜間学習：VAEによる Generative Replay（過去データの疑似再構成）
                                       ＋ 特徴蒸留Loss（Distillation Loss）
                                       ＋ 識別Loss（Classification Loss）
                                       ＋ Contrastive Loss（Triplet形式）
                           を用いた全体再構築（ネットワーク全体を対象に更新）。

    [提案① 海馬専門家モジュール] : SNN Dynamic MoE (Mixture of Experts)
                           - バックボーン（VAE Encoderの皮質系特徴）を受け取り、
                             ルーター(Routing Network)が入力の確信度／タスク特徴を判定。
                           - 確信度が低い（未知タスク）場合は、SNNベースの
                             「海馬専門家モジュール」を動的に新規生成・追加。
                           - 既知タスクの場合は、既存の専門家モジュールを選択して処理。

    [提案② 動的代謝コントロール] : Nap Regulation（お昼寝機能）
                           - 昼間学習中、直近のLoss変化率やスパイク発火率から
                             「モデルの疲労度 (Fatigue Score)」をリアルタイム算出。
                           - 疲労度が閾値を超えた場合、学習を一時中断して
                             「お昼寝 (Nap) モード」を発動。
                           - お昼寝モードでは、外部入力を遮断し、自発発火を模倣した
                             微小なポアソンスパイクノイズを注入してパラメータの
                             微調整（重みのリセット・局所解脱出）を実施。
                           - 3つの安全装置（時間制限／更新量制限／クールダウン）を実装。

■ 実験設定（神谷2025を踏襲）
    - データセット : MNIST (28x28) をデフォルトとし、CIFAR-10 (32x32) もサポート。
    - タスク分割   : Day1 = クラス[0,1,2,3,4]、Day2 = クラス[5,6,7,8,9] のFew-shot学習。
    - サイクル     : Day1昼 → Day1夜 → Day2昼 → Day2夜 の4段階。
    - 評価指標     : 各段階終了時点でのクラス別精度・平均認識率を出力。

■ 実行方法
    $ python sleep_snn_continual_system.py --dataset mnist --shots 20 --epochs_day 3 --epochs_night 3

================================================================================
"""

import argparse
import copy
import math
import random
from collections import defaultdict, deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


# ============================================================================
# 0. 共通ユーティリティ
# ============================================================================

def set_seed(seed: int = 42):
    """再現性確保のためのシード固定。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================================
# 1. [神谷モデルベース] LoRA (Low-Rank Adaptation) 層
#    ---------------------------------------------------------------------
#    神谷(2025) 3.3節「アダプタの詳細構造」に基づく実装。
#    事前学習済み重み W0 を固定し、低ランク行列 A, B のみを学習することで
#    破滅的忘却を防ぎつつ新規タスクへ効率的に適応する。
#    h = W0 x + (alpha / r) * B A x
# ============================================================================

class LoRALinear(nn.Module):
    """LoRAを組み込んだ全結合層。

    [神谷モデルベース]
    - 行列A: Kaiming一様初期化
    - 行列B: ゼロ初期化 → 学習開始時は BA = 0 となり元の重みの挙動を保持
    """

    def __init__(self, in_features: int, out_features: int,
                 r: int = 8, alpha: int = 16, dropout: float = 0.1):
        super().__init__()
        self.base = nn.Linear(in_features, out_features)
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        # LoRA低ランク行列
        self.lora_A = nn.Parameter(torch.zeros(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

        self.dropout = nn.Dropout(dropout)
        self.adapter_enabled = True  # フラグ変数 AdapterFlag に相当

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.adapter_enabled:
            lora_out = self.dropout(x) @ self.lora_A.t() @ self.lora_B.t()
            out = out + self.scaling * lora_out
        return out

    def set_adapter(self, flag: bool):
        self.adapter_enabled = flag


# ============================================================================
# 2. [神谷モデルベース] アダプタ付きVAE（Encoder / Decoder）
#    ---------------------------------------------------------------------
#    3.2節「アダプタ付きVAEの詳細構造」に基づく簡略化実装（MLPベース、
#    MNIST/CIFAR-10双方を28x28/32x32→flattenして扱えるよう汎用化）。
#    Encoderの出力（バックボーン特徴）は、後段の
#    [提案①] SNN Dynamic MoE のルーターへも供給される。
# ============================================================================

class VAEEncoder(nn.Module):
    """LoRA適用済みEncoder。 [神谷モデルベース]"""

    def __init__(self, input_dim: int, hidden_dim: int = 512, latent_dim: int = 128,
                 lora_r: int = 8, lora_alpha: int = 16):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim

        self.fc1 = LoRALinear(input_dim, hidden_dim, r=lora_r, alpha=lora_alpha)
        self.fc2 = LoRALinear(hidden_dim, hidden_dim // 2, r=lora_r, alpha=lora_alpha)
        self.fc_mean = LoRALinear(hidden_dim // 2, latent_dim, r=lora_r, alpha=lora_alpha)
        self.fc_var = LoRALinear(hidden_dim // 2, latent_dim, r=lora_r, alpha=lora_alpha)

        # 潜在空間の明示的補正アダプタ（式3.9, 3.10 に相当）
        self.fcA_mean = LoRALinear(latent_dim, latent_dim, r=lora_r, alpha=lora_alpha)
        self.fcA_var = LoRALinear(latent_dim, latent_dim, r=lora_r, alpha=lora_alpha)

        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor):
        x = x.view(x.size(0), -1)
        h = self.act(self.fc1(x))
        h = self.act(self.fc2(h))
        mu = self.fc_mean(h)
        logvar = self.fc_var(h)

        # 潜在空間アダプタによる補正（式3.9, 3.10）
        mu_adapted = mu + self.fcA_mean(mu)
        var_adapted = torch.exp(logvar) + self.fcA_var(torch.exp(logvar))
        var_adapted = torch.clamp(var_adapted, 1e-6, 10.0)  # 式3.11 数値安定化
        logvar_adapted = torch.log(var_adapted)

        return mu_adapted, logvar_adapted, h  # h: バックボーン特徴（提案①のルーター入力に使用）

    def set_adapter(self, flag: bool):
        for m in [self.fc1, self.fc2, self.fc_mean, self.fc_var, self.fcA_mean, self.fcA_var]:
            m.set_adapter(flag)


class VAEDecoder(nn.Module):
    """Decoder。生成された疑似画像は夜学習のGenerative Replayに利用される。 [神谷モデルベース]"""

    def __init__(self, output_dim: int, hidden_dim: int = 512, latent_dim: int = 128):
        super().__init__()
        self.output_dim = output_dim
        self.fc1 = nn.Linear(latent_dim, hidden_dim // 2)
        self.fc2 = nn.Linear(hidden_dim // 2, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, output_dim)
        self.act = nn.ReLU()

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.act(self.fc1(z))
        h = self.act(self.fc2(h))
        x_hat = torch.sigmoid(self.fc_out(h))
        return x_hat


def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """再パラメータ化トリック。 [神谷モデルベース]"""
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + eps * std


# ============================================================================
# 3. [神谷モデルベース] K-NN (最近傍法) 認識ヘッド
#    ---------------------------------------------------------------------
#    3.4節「認識ヘッド」に基づく実装。重み更新を伴う分類層を持たず、
#    潜在空間上のコサイン類似度に基づいてクラスを判定する。
#    昼学習でクラスごとにプロトタイプ（メモリ）を更新する。
# ============================================================================

class KNNHead:
    """クラスごとの潜在特徴メモリを保持し、コサイン類似度で分類する。"""

    def __init__(self, max_memory_per_class: int = 200):
        self.memory: dict[int, list[torch.Tensor]] = defaultdict(list)
        self.max_memory_per_class = max_memory_per_class

    @torch.no_grad()
    def update(self, features: torch.Tensor, labels: torch.Tensor):
        """昼学習：新規クラスの潜在ベクトルをメモリ M_c に保存（式に相当）。"""
        feats = F.normalize(features, dim=1).detach().cpu()
        for f, y in zip(feats, labels.cpu().tolist()):
            self.memory[y].append(f)
            if len(self.memory[y]) > self.max_memory_per_class:
                self.memory[y].pop(0)

    @torch.no_grad()
    def predict(self, features: torch.Tensor) -> torch.Tensor:
        """コサイン類似度の最大値をクラススコアとして推論（式3.13, 3.14）。"""
        if len(self.memory) == 0:
            return torch.zeros(features.size(0), dtype=torch.long)
        feats = F.normalize(features, dim=1).detach().cpu()
        classes = sorted(self.memory.keys())
        scores = torch.zeros(features.size(0), len(classes))
        for ci, c in enumerate(classes):
            mem = torch.stack(self.memory[c], dim=0)  # (N_c, D)
            sim = feats @ mem.t()  # (B, N_c)
            scores[:, ci] = sim.max(dim=1).values
        pred_idx = scores.argmax(dim=1)
        preds = torch.tensor([classes[i] for i in pred_idx.tolist()])
        return preds

    def sample_class_stats(self):
        """夜学習用：クラスごとの平均・分散をサンプリングし擬似データ生成に利用。"""
        stats = {}
        for c, feats in self.memory.items():
            if len(feats) == 0:
                continue
            mat = torch.stack(feats, dim=0)
            stats[c] = (mat.mean(dim=0), mat.var(dim=0) + 1e-6)
        return stats

    def known_classes(self):
        return sorted(self.memory.keys())


# ============================================================================
# 4. [提案①] SNNExpertModule / Dynamic MoE（海馬専門家モジュール）
#    ---------------------------------------------------------------------
#    ・SNNExpertModule : サロゲートグラディエントを用いたLIFニューロンベースの
#                          専門家モジュール（海馬を模倣し、担当タスクの知識を保持）。
#    ・RoutingNetwork  : バックボーン特徴を入力とし、既存専門家への割当確信度を
#                          出力する「振り分け係」。確信度が閾値未満なら未知タスクと判断。
#    ・DynamicMoE      : 確信度が低い場合に新規専門家を動的生成し、
#                          定期的にMerge（統合）/Prune（剪定）を行う。
# ============================================================================

class SurrogateSpike(torch.autograd.Function):
    """スパイク発火のためのサロゲート勾配関数。
    順伝播ではステップ関数（発火 or 非発火）、逆伝播では高速シグモイド微分で近似する。
    [提案①]
    """

    @staticmethod
    def forward(ctx, v: torch.Tensor, threshold: float):
        ctx.save_for_backward(v)
        ctx.threshold = threshold
        return (v >= threshold).float()

    @staticmethod
    def backward(ctx, grad_output):
        (v,) = ctx.saved_tensors
        threshold = ctx.threshold
        # 高速シグモイド近似によるサロゲート勾配
        alpha = 5.0
        sg = alpha / (2 * (1 + alpha * torch.abs(v - threshold)) ** 2)
        return grad_output * sg, None


spike_fn = SurrogateSpike.apply


class LIFNeuronLayer(nn.Module):
    """Leaky Integrate-and-Fire (LIF) ニューロン層。
    海馬の神経細胞に近い挙動として、パルス(スパイク)で情報を伝達する。
    [提案①]
    """

    def __init__(self, in_features: int, out_features: int,
                 threshold: float = 1.0, decay: float = 0.9, n_steps: int = 4):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.threshold = threshold
        self.decay = decay
        self.n_steps = n_steps
        self.out_features = out_features

    def forward(self, x: torch.Tensor, noise: torch.Tensor = None):
        """入力xをn_stepsステップに渡って膜電位を積分し、スパイク列を生成する。

        戻り値:
            spike_rate : 各出力ユニットの平均発火率（時間平均）→ 後段の分類に使用
            mean_potential : 平均膜電位（疲労度スコアの計算にも利用可能）
        """
        batch_size = x.size(0)
        v = torch.zeros(batch_size, self.out_features, device=x.device)
        spikes_sum = torch.zeros(batch_size, self.out_features, device=x.device)
        input_current = self.linear(x)

        for t in range(self.n_steps):
            cur = input_current
            if noise is not None:
                # [提案②] お昼寝モードで注入される自発発火模倣ノイズ（ポアソンスパイク）
                cur = cur + noise
            v = self.decay * v + cur
            spike = spike_fn(v, self.threshold)
            v = v * (1.0 - spike)  # 発火したニューロンはリセット（ソフトリセット）
            spikes_sum = spikes_sum + spike

        spike_rate = spikes_sum / self.n_steps
        return spike_rate, v


class SNNExpertModule(nn.Module):
    """SNNベースの「海馬専門家モジュール」。 [提案①]

    バックボーン特徴（VAE Encoderの隠れ表現）を受け取り、LIFニューロンを
    通した2層構成で処理し、当該専門家が担当するタスクの分類ロジットを出力する。
    """

    def __init__(self, feature_dim: int, hidden_dim: int = 128,
                 n_classes: int = 10, n_steps: int = 4):
        super().__init__()
        self.lif1 = LIFNeuronLayer(feature_dim, hidden_dim, n_steps=n_steps)
        self.lif2 = LIFNeuronLayer(hidden_dim, hidden_dim, n_steps=n_steps)
        self.readout = nn.Linear(hidden_dim, n_classes)
        self.owned_classes = set()  # このモジュールが担当するクラス集合
        self.usage_count = 0  # Prune判定用の使用頻度カウンタ

    def forward(self, feat: torch.Tensor, noise_std: float = 0.0):
        noise1 = None
        noise2 = None
        if noise_std > 0.0:
            # [提案②] お昼寝時の自発発火模倣ポアソンノイズ
            noise1 = torch.poisson(torch.ones_like(self.lif1.linear(feat)) * noise_std) - noise_std
            noise2 = None  # 1層目にのみ注入し、過度な擾乱を避ける
        s1, _ = self.lif1(feat, noise=noise1)
        s2, v2 = self.lif2(s1, noise=noise2)
        logits = self.readout(s2)
        self.usage_count += feat.size(0)
        return logits, s2  # s2: 発火率（疲労度の指標としても利用）


class RoutingNetwork(nn.Module):
    """「振り分け係」：宅配便の仕分けセンターのように、入力特徴を見て
    どの専門家モジュールに担当させるかを判定する。 [提案①]

    確信度（ソフトマックス最大値）が閾値未満の場合、未知タスクとみなし
    新規モジュール生成のトリガーとする。
    """

    def __init__(self, feature_dim: int, max_experts: int = 16, hidden_dim: int = 64):
        super().__init__()
        self.feature_dim = feature_dim
        self.max_experts = max_experts
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, max_experts),
        )

    def forward(self, feat: torch.Tensor):
        logits = self.net(feat)
        probs = F.softmax(logits, dim=1)
        confidence, expert_idx = probs.max(dim=1)
        return confidence, expert_idx, probs


class DynamicMoE(nn.Module):
    """SNN Dynamic MoE 全体を管理するクラス。 [提案①]

    Step1: RoutingNetworkが入力の確信度／担当モジュールを判定
    Step2: 振り分けられたモジュールのみを動かして学習（既知タスク）
           確信度が低い場合は新規SNNExpertModuleを動的生成（未知タスク）
    Step3: タスク終了後（夜間）、Merge（類似モジュール統合）/ Prune（不要モジュール削除）で整理
    """

    def __init__(self, feature_dim: int, n_classes: int = 10,
                 confidence_threshold: float = 0.5,
                 consecutive_fail_required: int = 3,
                 max_experts: int = 16):
        super().__init__()
        self.feature_dim = feature_dim
        self.n_classes = n_classes
        self.confidence_threshold = confidence_threshold
        self.consecutive_fail_required = consecutive_fail_required
        self.max_experts = max_experts

        self.router = RoutingNetwork(feature_dim, max_experts=max_experts)
        self.experts = nn.ModuleList()
        self._fail_streak = 0  # 深堀③：連続失敗カウンタ（1回のミスでは追加しない）

    def _add_expert(self, device):
        """新規モジュールを追加（深堀③：連続的な失敗を確認してから増やす）。"""
        if len(self.experts) >= self.max_experts:
            return len(self.experts) - 1  # 上限に達したら最後の専門家を再利用
        expert = SNNExpertModule(self.feature_dim, n_classes=self.n_classes).to(device)
        self.experts.append(expert)
        return len(self.experts) - 1

    def route_and_maybe_grow(self, feat: torch.Tensor, device):
        """確信度を判定し、必要であれば新規専門家を生成する（Step1相当）。"""
        if len(self.experts) == 0:
            self._add_expert(device)
            self._fail_streak = 0
            return 0, torch.ones(feat.size(0), device=device)

        # 既存専門家のうち、feature_dim分のみをRouterに通して確信度評価
        confidence, expert_idx, _ = self.router(feat)
        mean_conf = confidence.mean().item()

        if mean_conf < self.confidence_threshold:
            self._fail_streak += 1
        else:
            self._fail_streak = 0

        # 深堀③：連続的な失敗（未知タスクの疑い）が閾値回数続いたら新規モジュール追加
        if self._fail_streak >= self.consecutive_fail_required:
            new_idx = self._add_expert(device)
            self._fail_streak = 0
            return new_idx, confidence
        else:
            # 最頻出のexpert_idxを選択（バッチ全体で最も多く選ばれたモジュール）
            values, counts = torch.unique(expert_idx, return_counts=True)
            chosen = values[counts.argmax()].item()
            chosen = min(chosen, len(self.experts) - 1)
            return chosen, confidence

    def forward(self, feat: torch.Tensor, device, noise_std: float = 0.0, force_idx: int = None):
        """Step2：選択された専門家モジュールのみを動かして処理する。"""
        if force_idx is not None:
            idx = force_idx
        else:
            idx, _ = self.route_and_maybe_grow(feat, device)
        expert = self.experts[idx]
        logits, spike_rate = expert(feat, noise_std=noise_std)
        return logits, idx, spike_rate

    @torch.no_grad()
    def merge_and_prune(self, usage_threshold: int = 5, similarity_threshold: float = 0.95):
        """Step3：夜の睡眠中にモジュールを整理する（深堀④）。

        Merge : readout層の重みベクトル間のコサイン類似度が高いモジュール同士を平均化して統合。
        Prune : 使用頻度が著しく低いモジュールを削除。
        """
        if len(self.experts) <= 1:
            return

        # --- Prune（剪定）: 使用頻度が低いモジュールを削除 ---
        keep_indices = [i for i, e in enumerate(self.experts) if e.usage_count >= usage_threshold]
        if len(keep_indices) == 0:
            keep_indices = list(range(len(self.experts)))  # 全滅を防ぐ
        pruned_experts = nn.ModuleList([self.experts[i] for i in keep_indices])
        self.experts = pruned_experts

        if len(self.experts) <= 1:
            return

        # --- Merge（統合）: readout層の重みが類似するモジュールを平均化 ---
        weight_vectors = [e.readout.weight.detach().flatten() for e in self.experts]
        merged_flags = [False] * len(self.experts)
        new_experts = []
        for i in range(len(self.experts)):
            if merged_flags[i]:
                continue
            group = [i]
            for j in range(i + 1, len(self.experts)):
                if merged_flags[j]:
                    continue
                sim = F.cosine_similarity(weight_vectors[i].unsqueeze(0),
                                           weight_vectors[j].unsqueeze(0)).item()
                if sim >= similarity_threshold:
                    group.append(j)
                    merged_flags[j] = True
            merged_flags[i] = True
            if len(group) == 1:
                new_experts.append(self.experts[group[0]])
            else:
                # 重みを平均化して1つの新しいモジュールに統合
                base_expert = copy.deepcopy(self.experts[group[0]])
                with torch.no_grad():
                    for param_name, param in base_expert.named_parameters():
                        stacked = torch.stack(
                            [dict(self.experts[g].named_parameters())[param_name].data for g in group],
                            dim=0)
                        param.data = stacked.mean(dim=0)
                base_expert.usage_count = sum(self.experts[g].usage_count for g in group)
                new_experts.append(base_expert)
        self.experts = nn.ModuleList(new_experts)

    def reset_usage_counters(self):
        for e in self.experts:
            e.usage_count = 0


# ============================================================================
# 5. [提案②] NapController（動的代謝コントロール／お昼寝機能）
#    ---------------------------------------------------------------------
#    昼間学習中の疲労度をリアルタイムに算出し、閾値超過時に「お昼寝(Nap)」を
#    発動する。お昼寝中は外部入力を遮断し、自発発火を模倣したポアソンノイズを
#    注入して重みを軽微に調整する（局所解からの脱出・軌道修正）。
#
#    疲労スコアは3つのサインの重み付き和として定義する：
#       サイン1: エラー率の上昇（直近の正解率低下）
#       サイン2: 損失の急上昇（Loss変化率）
#       サイン3: 出力のブレ（予測分布のエントロピー変動 / 分散）
#
#    3つの安全装置：
#       安全装置1: 時間制限（Napのステップ数に上限）
#       安全装置2: 更新量の制限（重み変化量にクリッピングを適用）
#       安全装置3: クールダウン（Nap直後は一定期間、再Napを禁止）
# ============================================================================

class NapController:
    """疲労度計算とお昼寝（ノイズ注入・軽量パラメータ調整）を管理するクラス。 [提案②]"""

    def __init__(self,
                 fatigue_threshold: float = 0.7,
                 loss_window: int = 10,
                 w_error: float = 0.4,
                 w_loss_spike: float = 0.4,
                 w_variance: float = 0.2,
                 nap_max_steps: int = 5,          # 安全装置1：時間制限
                 nap_weight_update_clip: float = 0.01,  # 安全装置2：更新量の制限
                 cooldown_steps: int = 20,         # 安全装置3：クールダウン
                 nap_noise_std: float = 0.3):
        self.fatigue_threshold = fatigue_threshold
        self.loss_window = loss_window
        self.w_error = w_error
        self.w_loss_spike = w_loss_spike
        self.w_variance = w_variance

        self.nap_max_steps = nap_max_steps
        self.nap_weight_update_clip = nap_weight_update_clip
        self.cooldown_steps = cooldown_steps
        self.nap_noise_std = nap_noise_std

        self.loss_history = deque(maxlen=loss_window)
        self.acc_history = deque(maxlen=loss_window)
        self.pred_entropy_history = deque(maxlen=loss_window)

        self._cooldown_counter = 0
        self.nap_count = 0
        self.total_naps_triggered = 0

    def record_step(self, loss_value: float, accuracy: float, pred_probs: torch.Tensor):
        """昼学習の各ステップの統計を記録する。"""
        self.loss_history.append(loss_value)
        self.acc_history.append(accuracy)
        # 予測分布のエントロピー（出力のブレを表す指標。サイン3）
        entropy = -(pred_probs * torch.log(pred_probs.clamp_min(1e-8))).sum(dim=1).mean().item()
        self.pred_entropy_history.append(entropy)
        if self._cooldown_counter > 0:
            self._cooldown_counter -= 1

    def compute_fatigue_score(self) -> float:
        """3つのサインを重み付き加算して疲労スコアを算出する。 [提案②深堀②]"""
        if len(self.loss_history) < 2:
            return 0.0

        # サイン1：エラー率の上昇 = (1 - 直近平均精度)
        recent_acc = np.mean(list(self.acc_history)) if len(self.acc_history) > 0 else 1.0
        error_signal = 1.0 - recent_acc

        # サイン2：損失の急上昇 = 直近の損失変化率（正規化）
        losses = np.array(self.loss_history)
        if len(losses) >= 2:
            loss_diff = losses[-1] - losses[0]
            loss_scale = max(abs(losses[0]), 1e-6)
            loss_spike_signal = max(0.0, loss_diff / loss_scale)
            loss_spike_signal = min(loss_spike_signal, 1.0)  # クリップ
        else:
            loss_spike_signal = 0.0

        # サイン3：出力のブレ（予測エントロピーの分散、正規化）
        entropies = np.array(self.pred_entropy_history)
        variance_signal = float(np.std(entropies)) if len(entropies) >= 2 else 0.0
        variance_signal = min(variance_signal, 1.0)

        fatigue = (self.w_error * error_signal +
                   self.w_loss_spike * loss_spike_signal +
                   self.w_variance * variance_signal)
        return float(np.clip(fatigue, 0.0, 1.0))

    def should_nap(self) -> bool:
        """疲労度が閾値を超え、かつクールダウン中でなければNapを発動する。"""
        if self._cooldown_counter > 0:
            return False  # 安全装置3：クールダウン中は発動しない
        return self.compute_fatigue_score() >= self.fatigue_threshold

    def run_nap(self, model: "SleepSNNModel", nap_inputs: torch.Tensor, device):
        """お昼寝(Nap)モードを実行する。 [提案②]

        - 外部入力（実際のラベル付きデータ）は遮断し、モデル自身の重みのみを
          対象に、自発発火模倣ノイズを注入した状態で小さく再構成させる。
        - 更新幅は非常に小さく制限し（安全装置2）、暴走を防ぐ。
        - 実行後はクールダウンに入る（安全装置3）。
        """
        self.nap_count += 1
        self.total_naps_triggered += 1

        model.eval()
        # Napモード専用の軽量オプティマイザ（学習率を極小に設定）
        nap_params = [p for p in model.parameters() if p.requires_grad]
        nap_optimizer = torch.optim.SGD(nap_params, lr=1e-4)

        with torch.enable_grad():
            for step in range(self.nap_max_steps):  # 安全装置1：時間制限
                nap_optimizer.zero_grad()
                # 外部入力を遮断し、モデル内部のみで自己再構成（ノイズ注入付き）
                mu, logvar, feat = model.encoder(nap_inputs)
                z = reparameterize(mu, logvar)
                x_hat = model.decoder(z)

                # SNN専門家モジュールにも自発発火ノイズを注入して軽く整合を取る
                if len(model.moe.experts) > 0:
                    idx, _ = model.moe.route_and_maybe_grow(feat.detach(), device)
                    logits, _ = model.moe.experts[idx](feat, noise_std=self.nap_noise_std)

                # 「軽い軌道修正」= 再構成誤差のみを対象にした小さな自己教師あり調整
                recon_loss = F.mse_loss(x_hat, nap_inputs.view(nap_inputs.size(0), -1))
                recon_loss.backward()

                # 安全装置2：更新量（勾配ノルム）を厳しくクリッピング
                torch.nn.utils.clip_grad_norm_(nap_params, self.nap_weight_update_clip)
                nap_optimizer.step()

        model.train()
        # 安全装置3：Nap直後はクールダウンに入り、しばらく次のNapを禁止する
        self._cooldown_counter = self.cooldown_steps
        # Nap後は疲労シグナルをリセットして「回復」を表現
        self.loss_history.clear()
        self.acc_history.clear()
        self.pred_entropy_history.clear()

        return recon_loss.item()


# ============================================================================
# 6. SleepSNNModel : VAE(LoRA) + SNN-MoE(提案①) + NapController(提案②) を
#    統合したメインモデル。 [神谷モデルベース ＋ 提案①・提案②]
# ============================================================================

class SleepSNNModel(nn.Module):
    def __init__(self, input_dim: int, n_classes: int = 10,
                 hidden_dim: int = 512, latent_dim: int = 128,
                 lora_r: int = 8, lora_alpha: int = 16,
                 moe_confidence_threshold: float = 0.5,
                 moe_consecutive_fail: int = 3,
                 moe_max_experts: int = 8):
        super().__init__()
        # --- [神谷モデルベース] アダプタ付きVAE ---
        self.encoder = VAEEncoder(input_dim, hidden_dim, latent_dim, lora_r, lora_alpha)
        self.decoder = VAEDecoder(input_dim, hidden_dim, latent_dim)

        # --- [神谷モデルベース] 補助分類ヘッド（潜在平均ベクトルμを入力） ---
        self.classifier_head = nn.Linear(latent_dim, n_classes)

        # --- [神谷モデルベース] K-NN 認識ヘッド ---
        self.knn_head = KNNHead(max_memory_per_class=200)

        # --- [提案①] SNN Dynamic MoE（海馬専門家モジュール） ---
        # ルーターへの入力はEncoderの中間バックボーン特徴（fc2の出力）を用いる。
        backbone_feat_dim = hidden_dim // 2
        self.moe = DynamicMoE(backbone_feat_dim, n_classes=n_classes,
                               confidence_threshold=moe_confidence_threshold,
                               consecutive_fail_required=moe_consecutive_fail,
                               max_experts=moe_max_experts)

        self.n_classes = n_classes
        self.latent_dim = latent_dim
        self.input_dim = input_dim

    def set_adapter(self, flag: bool):
        self.encoder.set_adapter(flag)

    @torch.no_grad()
    def predict(self, x: torch.Tensor, device, moe_weight: float = 0.4) -> torch.Tensor:
        """[神谷モデルベース K-NN] と [提案① MoE] のスコアを統合して最終予測を行う。"""
        self.eval()
        mu, logvar, feat = self.encoder(x)

        # --- K-NN スコア（全クラス0..n_classes-1に対応するベクトルへパディング） ---
        knn_scores = torch.full((x.size(0), self.n_classes), -1e4)
        if len(self.knn_head.memory) > 0:
            feats_n = F.normalize(mu, dim=1).cpu()
            for c, mem_list in self.knn_head.memory.items():
                mem = torch.stack(mem_list, dim=0)
                sim = feats_n @ mem.t()
                knn_scores[:, c] = sim.max(dim=1).values
        knn_probs = F.softmax(knn_scores, dim=1)

        # --- MoE スコア（既存専門家の中から確信度最大のものを選択。成長は行わない） ---
        if len(self.moe.experts) > 0:
            confidence, expert_idx, _ = self.moe.router(feat)
            moe_probs_total = torch.zeros(x.size(0), self.n_classes)
            for i in range(x.size(0)):
                idx = min(expert_idx[i].item(), len(self.moe.experts) - 1)
                logits, _ = self.moe.experts[idx](feat[i:i + 1])
                moe_probs_total[i] = F.softmax(logits, dim=1).squeeze(0)
        else:
            moe_probs_total = torch.zeros(x.size(0), self.n_classes)

        combined = (1 - moe_weight) * knn_probs + moe_weight * moe_probs_total
        preds = combined.argmax(dim=1)
        return preds


# ============================================================================
# 7. データセットユーティリティ（Few-shot タスク分割）
#    ---------------------------------------------------------------------
#    Day1 = クラス[0,1,2,3,4] / Day2 = クラス[5,6,7,8,9] の Few-shot 分割。
#    神谷(2025) 4.1.1節「実験設定」を踏襲。
# ============================================================================

def build_fewshot_subset(dataset: Dataset, target_classes, shots_per_class: int, seed: int = 42):
    """指定クラスから shots_per_class 件ずつサンプリングしたサブセットを構築する。"""
    rng = random.Random(seed)
    targets = dataset.targets
    if torch.is_tensor(targets):
        targets = targets.tolist()

    class_to_indices = defaultdict(list)
    for idx, y in enumerate(targets):
        if y in target_classes:
            class_to_indices[y].append(idx)

    selected_indices = []
    for c in target_classes:
        idxs = class_to_indices[c]
        rng.shuffle(idxs)
        selected_indices.extend(idxs[:shots_per_class])

    rng.shuffle(selected_indices)
    return Subset(dataset, selected_indices)


def build_eval_subset(dataset: Dataset, target_classes):
    """評価用：指定クラス全件を含むサブセットを構築する（クラス別精度評価のため）。"""
    targets = dataset.targets
    if torch.is_tensor(targets):
        targets = targets.tolist()
    indices = [i for i, y in enumerate(targets) if y in target_classes]
    return Subset(dataset, indices)


def get_datasets(dataset_name: str, data_root: str = "/home/user/webapp/data"):
    """MNIST または CIFAR-10 の学習・評価用データセットを取得する。"""
    if dataset_name.lower() == "mnist":
        transform = transforms.Compose([transforms.ToTensor()])
        train_ds = datasets.MNIST(root=data_root, train=True, download=True, transform=transform)
        test_ds = datasets.MNIST(root=data_root, train=False, download=True, transform=transform)
        input_dim = 28 * 28
    elif dataset_name.lower() == "cifar10":
        transform = transforms.Compose([transforms.ToTensor()])
        train_ds = datasets.CIFAR10(root=data_root, train=True, download=True, transform=transform)
        test_ds = datasets.CIFAR10(root=data_root, train=False, download=True, transform=transform)
        input_dim = 3 * 32 * 32
        # torchvision CIFAR10 の targets は list なのでそのまま利用可能
    else:
        raise ValueError(f"未対応のデータセットです: {dataset_name}")
    return train_ds, test_ds, input_dim


# ============================================================================
# 8. Trainer : Day1昼 → Day1夜 → Day2昼 → Day2夜 の実験サイクルを自動実行
#    ---------------------------------------------------------------------
#    [神谷モデルベース] 昼間学習・夜間学習のLoss構成、
#    [提案①] MoEのStep1~3（振り分け・学習・整理）、
#    [提案②] Nap発動判定・実行
#    を統合的に駆動する。
# ============================================================================

class Trainer:
    def __init__(self, model: SleepSNNModel, device: torch.device,
                 nap_controller: NapController,
                 lr_day: float = 1e-3, lr_night: float = 1e-3,
                 beta_kl: float = 1.0, gamma_cls: float = 1.0,
                 lambda_distill: float = 2.0, lambda_cont: float = 1.5,
                 replay_multiplier: int = 3, moe_loss_weight: float = 0.5):
        self.model = model.to(device)
        self.device = device
        self.nap = nap_controller

        self.beta_kl = beta_kl
        self.gamma_cls = gamma_cls
        self.lambda_distill = lambda_distill
        self.lambda_cont = lambda_cont
        self.replay_multiplier = replay_multiplier
        self.moe_loss_weight = moe_loss_weight

        self.lr_day = lr_day
        self.lr_night = lr_night

        self.teacher_encoder = None  # 夜学習における蒸留の教師モデル

    # ------------------------------------------------------------------
    # 昼学習 (Daytime Learning)  [神谷モデルベース] + [提案①] + [提案②]
    # ------------------------------------------------------------------
    def train_day(self, dataloader: DataLoader, epochs: int, day_label: str):
        """昼間学習：LoRAアダプタ学習 + K-NNメモリ更新 + SNN専門家学習 + Nap監視。"""
        model = self.model
        model.set_adapter(True)  # 昼間学習ではアダプタを有効化 [神谷モデルベース]
        model.train()

        # 昼学習ではLoRAパラメータ・分類ヘッド・MoEパラメータのみを主対象に更新
        day_params = list(model.encoder.parameters()) + \
                     list(model.classifier_head.parameters()) + \
                     list(model.moe.parameters())
        optimizer = torch.optim.Adam(day_params, lr=self.lr_day)

        print(f"\n===== [昼学習 開始] {day_label} =====")
        for epoch in range(epochs):
            epoch_loss = 0.0
            n_batches = 0
            for x, y in dataloader:
                x, y = x.to(self.device), y.to(self.device)
                x_flat = x.view(x.size(0), -1)

                optimizer.zero_grad()

                # --- [神谷モデルベース] VAE Encoder + 再構成 + KL + 分類 ---
                mu, logvar, feat = model.encoder(x)
                z = reparameterize(mu, logvar)
                x_hat = model.decoder(z)

                recon_loss = F.mse_loss(x_hat, x_flat)
                kl_loss = -0.5 * torch.mean(
                    torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))
                cls_logits = model.classifier_head(mu)
                cls_loss = F.cross_entropy(cls_logits, y)

                # --- [提案①] SNN Dynamic MoE：確信度判定・振り分け・専門家学習 ---
                moe_logits, expert_idx, spike_rate = model.moe(feat, self.device)
                moe_loss = F.cross_entropy(moe_logits, y)

                loss = recon_loss + self.beta_kl * kl_loss + self.gamma_cls * cls_loss \
                       + self.moe_loss_weight * moe_loss

                loss.backward()
                optimizer.step()

                # --- [神谷モデルベース] K-NNメモリ更新（式に相当。プロトタイプ蓄積） ---
                model.knn_head.update(mu, y)

                # --- [提案②] 疲労度モニタリングとお昼寝判定 ---
                with torch.no_grad():
                    probs = F.softmax(cls_logits, dim=1)
                    acc = (cls_logits.argmax(dim=1) == y).float().mean().item()
                self.nap.record_step(loss.item(), acc, probs)

                if self.nap.should_nap():
                    fatigue = self.nap.compute_fatigue_score()
                    print(f"  [提案②:Nap発動] 疲労スコア={fatigue:.3f} → お昼寝モード突入"
                          f"(発動回数={self.nap.total_naps_triggered})")
                    nap_recon = self.nap.run_nap(model, x, self.device)
                    print(f"  [提案②:Nap終了] 軽微再構成誤差={nap_recon:.4f} → 学習を再開します")

                epoch_loss += loss.item()
                n_batches += 1

            avg_loss = epoch_loss / max(n_batches, 1)
            print(f"  [昼学習] Epoch {epoch + 1}/{epochs} - 平均Loss: {avg_loss:.4f} "
                  f"- 専門家モジュール数: {len(model.moe.experts)}")

        # 夜学習の蒸留用に、昼学習終了時点のEncoderを教師モデルとして保存
        self.teacher_encoder = copy.deepcopy(model.encoder).to(self.device)
        for p in self.teacher_encoder.parameters():
            p.requires_grad_(False)
        self.teacher_encoder.eval()

        print(f"===== [昼学習 終了] {day_label} =====")

    # ------------------------------------------------------------------
    # 夜学習 (Nighttime / Sleep Learning)  [神谷モデルベース] + [提案①整理]
    # ------------------------------------------------------------------
    def train_night(self, epochs: int, day_label: str, batch_size: int = 64):
        """夜間学習：Generative Replay + 蒸留 + 識別Loss + Contrastive Loss で全体再構築。
        さらに [提案①] 深堀④に基づき、SNN専門家モジュールのMerge/Pruneを実施する。
        """
        model = self.model
        model.set_adapter(True)  # 夜学習でもアダプタは有効のまま、全体を更新 [神谷モデルベース]
        model.train()

        # 夜学習では、ベースモデル全体（Encoder+Decoder+分類ヘッド+MoE）を更新対象とする
        night_params = list(model.parameters())
        optimizer = torch.optim.Adam(night_params, lr=self.lr_night)

        class_stats = model.knn_head.sample_class_stats()
        known_classes = list(class_stats.keys())
        if len(known_classes) == 0:
            print("  [夜学習] メモリが空のためスキップします。")
            return

        print(f"\n===== [夜学習 開始（睡眠フェーズ）] {day_label} =====")
        for epoch in range(epochs):
            epoch_loss = 0.0
            n_batches = 0

            # --- [神谷モデルベース] Generative Replay：クラス統計量から擬似潜在ベクトルを生成 ---
            n_replay_per_class = self.replay_multiplier * batch_size // max(len(known_classes), 1)
            n_replay_per_class = max(n_replay_per_class, 4)

            replay_z_list = []
            replay_y_list = []
            for c in known_classes:
                mean_c, var_c = class_stats[c]
                std_c = torch.sqrt(var_c)
                z_c = mean_c.unsqueeze(0) + std_c.unsqueeze(0) * torch.randn(
                    n_replay_per_class, mean_c.size(0))
                replay_z_list.append(z_c)
                replay_y_list.extend([c] * n_replay_per_class)

            replay_z = torch.cat(replay_z_list, dim=0).to(self.device)
            replay_y = torch.tensor(replay_y_list, dtype=torch.long).to(self.device)

            perm = torch.randperm(replay_z.size(0))
            replay_z, replay_y = replay_z[perm], replay_y[perm]

            for start in range(0, replay_z.size(0), batch_size):
                zb = replay_z[start:start + batch_size]
                yb = replay_y[start:start + batch_size]
                if zb.size(0) < 2:
                    continue

                optimizer.zero_grad()

                # デコーダで疑似画像 x~ を生成（[神谷モデルベース] Generative Replay）
                x_tilde = model.decoder(zb).detach()  # 疑似入力（勾配は再学習側で新たに計算）
                x_tilde_reshaped = x_tilde.view(x_tilde.size(0), *self._infer_shape(x_tilde))

                # 新モデル（Student）による再エンコード
                mu_new, logvar_new, feat_new = model.encoder(x_tilde_reshaped)
                z_new = reparameterize(mu_new, logvar_new)
                x_hat = model.decoder(z_new)

                recon_loss = F.mse_loss(x_hat, x_tilde)
                kl_loss = -0.5 * torch.mean(
                    torch.sum(1 + logvar_new - mu_new.pow(2) - logvar_new.exp(), dim=1))

                # --- 分類Loss（式3.21相当） ---
                cls_logits = model.classifier_head(mu_new)
                cls_loss = F.cross_entropy(cls_logits, yb)

                # --- [神谷モデルベース] 特徴蒸留Loss（式3.20）：教師(Day学習後)との潜在表現一致 ---
                with torch.no_grad():
                    mu_old, _, _ = self.teacher_encoder(x_tilde_reshaped)
                distill_loss = F.mse_loss(mu_new, mu_old)

                # --- [神谷モデルベース] Contrastive Loss（式3.22, Triplet形式） ---
                cont_loss = self._contrastive_loss(mu_new, yb)

                night_loss = (recon_loss + self.beta_kl * kl_loss + self.gamma_cls * cls_loss
                              + self.lambda_distill * distill_loss
                              + self.lambda_cont * cont_loss)

                # --- [提案①] SNN専門家モジュールも疑似データで再学習し、記憶を安定化 ---
                if len(model.moe.experts) > 0:
                    moe_logits, expert_idx, _ = model.moe(feat_new, self.device)
                    moe_loss = F.cross_entropy(moe_logits, yb)
                    night_loss = night_loss + self.moe_loss_weight * moe_loss

                night_loss.backward()
                optimizer.step()

                # 夜学習中もメモリを疑似データで補強し、記憶の定着を図る
                with torch.no_grad():
                    model.knn_head.update(mu_new.detach(), yb)

                epoch_loss += night_loss.item()
                n_batches += 1

            avg_loss = epoch_loss / max(n_batches, 1)
            print(f"  [夜学習] Epoch {epoch + 1}/{epochs} - 平均Loss: {avg_loss:.4f}")

        # --- [提案① 深堀④] 夜の睡眠中にMoEのMerge（統合）/ Prune（剪定）を実施 ---
        before = len(model.moe.experts)
        model.moe.merge_and_prune(usage_threshold=5, similarity_threshold=0.95)
        model.moe.reset_usage_counters()
        after = len(model.moe.experts)
        print(f"  [提案①:整理] 専門家モジュール数 {before} → {after} "
              f"(Merge/Pruneによる整理整頓)")

        print(f"===== [夜学習 終了（睡眠フェーズ）] {day_label} =====")

    def _infer_shape(self, x_flat: torch.Tensor):
        """flattenされた入力から元の画像shapeを推定するヘルパー。"""
        dim = x_flat.size(1)
        if dim == 28 * 28:
            return (1, 28, 28)
        elif dim == 3 * 32 * 32:
            return (3, 32, 32)
        else:
            return (dim,)

    def _contrastive_loss(self, features: torch.Tensor, labels: torch.Tensor, margin: float = 1.0):
        """Triplet形式のContrastive Loss（式3.22）。 [神谷モデルベース]
        バッチ内でPositive/Negativeペアをランダムサンプリングして計算する簡易実装。
        """
        batch_size = features.size(0)
        if batch_size < 3:
            return torch.tensor(0.0, device=features.device)

        loss_total = 0.0
        count = 0
        labels_list = labels.tolist()
        for i in range(batch_size):
            anchor = features[i]
            anchor_label = labels_list[i]
            pos_indices = [j for j in range(batch_size) if labels_list[j] == anchor_label and j != i]
            neg_indices = [j for j in range(batch_size) if labels_list[j] != anchor_label]
            if len(pos_indices) == 0 or len(neg_indices) == 0:
                continue
            pos = features[random.choice(pos_indices)]
            neg = features[random.choice(neg_indices)]
            d_pos = torch.sum((anchor - pos) ** 2)
            d_neg = torch.sum((anchor - neg) ** 2)
            loss_total = loss_total + torch.clamp(d_pos - d_neg + margin, min=0.0)
            count += 1

        if count == 0:
            return torch.tensor(0.0, device=features.device)
        return loss_total / count

    # ------------------------------------------------------------------
    # 評価：クラス別精度・平均認識率の算出
    # ------------------------------------------------------------------
    @torch.no_grad()
    def evaluate(self, eval_loader: DataLoader, all_classes, stage_label: str,
                 return_detail: bool = False, verbose: bool = True):
        model = self.model
        model.eval()
        class_correct = defaultdict(int)
        class_total = defaultdict(int)

        for x, y in eval_loader:
            x = x.to(self.device)
            preds = model.predict(x, self.device).cpu()
            for p, t in zip(preds.tolist(), y.tolist()):
                class_total[t] += 1
                if p == t:
                    class_correct[t] += 1

        if verbose:
            print(f"\n----- 評価結果: {stage_label} -----")
        accs = []
        per_class_acc = {}
        for c in sorted(all_classes):
            total = class_total.get(c, 0)
            correct = class_correct.get(c, 0)
            acc = 100.0 * correct / total if total > 0 else float("nan")
            per_class_acc[c] = acc
            if total > 0:
                accs.append(acc)
            if verbose:
                print(f"  Class {c}: {acc:.2f}% ({correct}/{total})")

        avg_acc = float(np.mean(accs)) if len(accs) > 0 else float("nan")
        if verbose:
            print(f"  >>> Average Accuracy: {avg_acc:.2f}%")

        if return_detail:
            return avg_acc, per_class_acc
        return avg_acc

    # ------------------------------------------------------------------
    # 再構成品質の評価：Adapter有無で再構成画像のMSEを比較する
    # ------------------------------------------------------------------
    @torch.no_grad()
    def evaluate_reconstruction_quality(self, eval_loader: DataLoader, max_batches: int = 20):
        """VAEの再構成誤差（MSE）を算出する。Adapter有無比較用。"""
        model = self.model
        model.eval()
        total_mse = 0.0
        n = 0
        for i, (x, y) in enumerate(eval_loader):
            if i >= max_batches:
                break
            x = x.to(self.device)
            x_flat = x.view(x.size(0), -1)
            mu, logvar, feat = model.encoder(x)
            x_hat = model.decoder(mu)  # 平均ベクトルで決定的に再構成
            mse = F.mse_loss(x_hat, x_flat, reduction="sum").item()
            total_mse += mse
            n += x.size(0)
        return total_mse / max(n, 1)


# ============================================================================
# 9. メイン実行部：Day1昼→Day1夜→Day2昼→Day2夜 の4段階実験サイクル
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Sleep-SNN-Continual-System")
    parser.add_argument("--dataset", type=str, default="mnist", choices=["mnist", "cifar10"],
                         help="使用するデータセット（MNIST または CIFAR-10）")
    parser.add_argument("--shots", type=int, default=30,
                         help="Few-shot設定：1クラスあたりの学習サンプル数")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs_day", type=int, default=3, help="昼学習のエポック数")
    parser.add_argument("--epochs_night", type=int, default=3, help="夜学習のエポック数")
    parser.add_argument("--lr_day", type=float, default=1e-3)
    parser.add_argument("--lr_night", type=float, default=1e-3)
    parser.add_argument("--latent_dim", type=int, default=128)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)

    # [提案①] SNN Dynamic MoE 関連ハイパーパラメータ
    parser.add_argument("--moe_confidence_threshold", type=float, default=0.5)
    parser.add_argument("--moe_consecutive_fail", type=int, default=3)
    parser.add_argument("--moe_max_experts", type=int, default=8)

    # [提案②] Nap Regulation 関連ハイパーパラメータ
    parser.add_argument("--fatigue_threshold", type=float, default=0.75)
    parser.add_argument("--nap_max_steps", type=int, default=5)
    parser.add_argument("--nap_weight_update_clip", type=float, default=0.01)
    parser.add_argument("--cooldown_steps", type=int, default=20)

    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device()
    print(f"使用デバイス: {device}")

    # --- データ準備 ---
    train_ds, test_ds, input_dim = get_datasets(args.dataset)

    day1_classes = [0, 1, 2, 3, 4]
    day2_classes = [5, 6, 7, 8, 9]
    all_classes = day1_classes + day2_classes

    day1_train_subset = build_fewshot_subset(train_ds, day1_classes, args.shots, seed=args.seed)
    day2_train_subset = build_fewshot_subset(train_ds, day2_classes, args.shots, seed=args.seed)

    day1_eval_subset = build_eval_subset(test_ds, day1_classes)
    all_eval_subset = build_eval_subset(test_ds, all_classes)

    day1_loader = DataLoader(day1_train_subset, batch_size=args.batch_size, shuffle=True)
    day2_loader = DataLoader(day2_train_subset, batch_size=args.batch_size, shuffle=True)
    day1_eval_loader = DataLoader(day1_eval_subset, batch_size=256, shuffle=False)
    all_eval_loader = DataLoader(all_eval_subset, batch_size=256, shuffle=False)

    # --- モデル構築 ---
    model = SleepSNNModel(
        input_dim=input_dim,
        n_classes=10,
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        moe_confidence_threshold=args.moe_confidence_threshold,
        moe_consecutive_fail=args.moe_consecutive_fail,
        moe_max_experts=args.moe_max_experts,
    )

    nap_controller = NapController(
        fatigue_threshold=args.fatigue_threshold,
        nap_max_steps=args.nap_max_steps,
        nap_weight_update_clip=args.nap_weight_update_clip,
        cooldown_steps=args.cooldown_steps,
    )

    trainer = Trainer(
        model=model,
        device=device,
        nap_controller=nap_controller,
        lr_day=args.lr_day,
        lr_night=args.lr_night,
    )

    results = {}

    # ===================== Day 1 =====================
    trainer.train_day(day1_loader, epochs=args.epochs_day, day_label="Day1 (クラス0-4)")
    results["Day1_Daytime"] = trainer.evaluate(day1_eval_loader, day1_classes, "Day1 昼学習後")

    trainer.train_night(epochs=args.epochs_night, day_label="Day1 (クラス0-4)",
                         batch_size=args.batch_size)
    results["Day1_Nighttime"] = trainer.evaluate(day1_eval_loader, day1_classes, "Day1 夜学習後")

    # ===================== Day 2 =====================
    trainer.train_day(day2_loader, epochs=args.epochs_day, day_label="Day2 (クラス5-9)")
    results["Day2_Daytime"] = trainer.evaluate(all_eval_loader, all_classes, "Day2 昼学習後（全クラス）")

    trainer.train_night(epochs=args.epochs_night, day_label="Day2 (クラス5-9)",
                         batch_size=args.batch_size)
    results["Day2_Nighttime"] = trainer.evaluate(all_eval_loader, all_classes, "Day2 夜学習後（全クラス）")

    # ===================== 最終サマリ =====================
    print("\n" + "=" * 60)
    print(" 実験サマリ（Average Accuracy）")
    print("=" * 60)
    for stage, acc in results.items():
        print(f"  {stage:20s} : {acc:.2f}%")
    print(f"\n  [提案②] Nap発動回数（総計）: {nap_controller.total_naps_triggered}")
    print(f"  [提案①] 最終専門家モジュール数: {len(model.moe.experts)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
