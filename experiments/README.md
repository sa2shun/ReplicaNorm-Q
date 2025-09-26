# ReplicaNorm-Q Experiments

このディレクトリには、paper/paper_memo.md に記載された実験計画を再現するためのトレーニングスクリプトが含まれています。いずれも `torchrun` を用いた PyTorch DDP 実行を前提としており、結果は `results/` 以下に JSON 形式で保存されます。

## 0. 環境構築

### 0.1 scripts/setup_env.sh を使う

```bash
chmod +x scripts/setup_env.sh  # 初回のみ

# 例: CUDA 12.1 環境 / オンライン
./scripts/setup_env.sh

# 例: オフラインでローカルホイールを用意済み
PIP_FIND_LINKS=/raid/$USER/wheels ./scripts/setup_env.sh

# 例: 別の PyTorch インデックスを利用
TORCH_EXTRA_INDEX=https://download.pytorch.org/whl/cu122 ./scripts/setup_env.sh
```

### 0.2 手動で行う場合

1. Python 仮想環境の作成（例: プロジェクト直下に `.venv`）
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install --upgrade pip
   ```
2. 依存パッケージのインストール。GPU (CUDA 12.1, H100 想定) の場合:
   ```bash
   pip install --extra-index-url https://download.pytorch.org/whl/cu121 -r requirements.txt
   ```
   CPU 実行や別バージョンの CUDA を用いる場合は [PyTorch 公式インストール手順](https://pytorch.org/get-started/locally/) に従って `torch` / `torchvision` を調整し、その後 `pip install -r requirements.txt --no-deps` で残りのパッケージを導入してください。
3. 作業が終わったら `deactivate` で仮想環境を終了できます。再開時は `source .venv/bin/activate` を実行してください。

補足:

- 大規模データは `/raid/$USER` 以下に配置してください（例: `/raid/$USER/datasets/imagenet`）。個人ディレクトリの空き容量保護のためです。
- オフライン環境では事前にホイールを取得しローカルインデックスを指定するなどの対策が必要です。ネットワーク制限下で直接 `pip install` を実行すると失敗します。


## 1. 画像分類 (ResNet-50 / ViT)

```bash
# 仮想環境を有効化していることを前提 (例: source .venv/bin/activate)
# RNQ を有効にした例
torchrun --nproc_per_node=8 experiments/run_image_classification.py \
  --train-dir /path/to/imagenet/train \
  --val-dir /path/to/imagenet/val \
  --model resnet50 \
  --epochs 90 \
  --batch-size 256 \
  --rnq --rnq-bits 6 --rnq-mode channel --rnq-error-feedback \
  --output results/image/rnq_resnet50_bits6.json
```

主なオプション:

- `--model`: `resnet50`, `vit_b_16`, `vit_s_16`
- `--rnq`: ReplicaNorm-Q を有効化。未指定なら通常の FP/DDP 学習。
- `--rnq-bits`, `--rnq-tau`, `--rnq-mode`: 量子化ビット幅と標準化モード (`tensor` / `channel` / `group`)。
- `--rnq-group-size`: `group` モード時のチャネルグループ幅 (デフォルト 32)。
- `--rnq-error-feedback`, `--rnq-ema`, `--rnq-outlier`: EF, EMA, 外れ値バイパス制御。
- `--max-train-steps`, `--max-eval-steps`: 数ステップだけ実行するクイックサニティチェック向けオプション。
- `--standalone`: torchrun を使わずに単一プロセスで確認（RNQは使用不可）。

Mixup/CutMix や AutoAugment など、標準レシピに合わせたデータ拡張も指定できます。学習履歴は `history.train/val` として Top-1/Top-5/Loss を保存します。

## 2. 言語モデル (GPT-125M 相当)

```bash
# 仮想環境を有効化していることを前提 (例: source .venv/bin/activate)
# `transformers` が利用可能で、モデル/トークナイザをローカルに用意している前提
torchrun --nproc_per_node=8 experiments/run_language_model.py \
  --train-data /path/to/wikitext103/train.txt \
  --val-data /path/to/wikitext103/valid.txt \
  --model-name gpt2 \
  --seq-len 512 --batch-size 8 --epochs 10 \
  --rnq --rnq-bits 6 --rnq-mode tensor --rnq-error-feedback \
  --output results/language/rnq_gpt2_bits6.json
```

- `--model-name`: Hugging Face のモデル識別子またはローカルディレクトリ。
- `--tokenizer-name`: トークナイザを分けたい場合に指定 (未指定なら `model-name`)。
- `--seq-len`: トークン列長。テキストはシーケンスに分割され、クロスエントロピー/Perplexity を記録します。
- `--max-train-steps`, `--max-eval-steps`: 本番前のウォームアップ検証用にステップ数を制限します。
- `--standalone`: torchrun なしで単一プロセス実行（RNQは使用不可）。

torchrun の環境変数 (`RANK`, `WORLD_SIZE`, `LOCAL_RANK`) が設定されている必要があります。RNQ 設定は画像スクリプトと同じです。

## 3. 出力とログ

各スクリプトは学習/検証それぞれの履歴を `history` に記録し、再解析がしやすい JSON で `results/` に保存します。追加で指標を記録したい場合は、`experiments/replicanorm_q/utils.py` の `save_metrics` を拡張してください。

## 4. 注意事項

- DDP 実行前に `torch.distributed` が初期化されている必要があります (scripts 内で環境変数から初期化します)。
- RNQ を無効にしたベースラインは `--rnq` を付けずに実行してください。
- `transformers` パッケージと対象モデルのローカル配備が必要です。ネットワークアクセスが禁止されている場合は事前にダウンロードしてください。
