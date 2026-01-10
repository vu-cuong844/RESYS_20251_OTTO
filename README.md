# OTTO Multi-Objective Recommender System

Hệ thống recommendation dựa trên session cho OTTO e-commerce, dự đoán 3 loại hành động:
- **Clicks**: Items user sẽ click
- **Carts**: Items user sẽ thêm vào giỏ
- **Orders**: Items user sẽ mua

## 📁 Cấu trúc Project

```
OTTO_RESYS/
├── data/                           # Thư mục dữ liệu
│   ├── train.parquet              # Training data (216M events)
│   ├── test.parquet               # Test data
│   └── sample_submission.csv      # Format submission
│
├── candidates/                     # Output của Phase 1
│   ├── candidates_phase1.parquet  # Candidates từ History + Popular + Covisit
│   ├── covisit_matrix.parquet     # Co-visitation matrix
│   └── w2v_candidates.parquet     # Candidates từ Word2Vec (optional)
│
├── artifacts/                      # Trained models
│   └── word2vec/
│       └── w2v_model.model        # Word2Vec model
│
├── output/                         # Output của Phase 2
│   ├── lgb_ranker_clicks.txt      # LightGBM model cho clicks
│   ├── lgb_ranker_carts.txt       # LightGBM model cho carts
│   ├── lgb_ranker_orders.txt      # LightGBM model cho orders
│   ├── feature_importance_*.png   # Feature importance plots
│   └── submission.csv             # File submission
│
├── get_hist_pop_candidates.py     # Phase 1: History + Popular + Covisit
├── w2v_cand.py                    # Phase 1: Word2Vec candidates 
├── rerank.py                      # Phase 2: LightGBM reranking
├── co_visitation.py               # Co-visitation (GPU version)
└── stats_data.py                  # Data statistics
```

## 🔄 Pipeline Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                        PHASE 1: CANDIDATE GENERATION            │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │   History    │  │   Popular    │  │  Co-visitation│          │
│  │  Candidates  │  │  Candidates  │  │   Matrix     │          │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘          │
│         │                 │                 │                   │
│         └────────────┬────┴─────────────────┘                   │
│                      ▼                                          │
│              ┌──────────────┐                                   │
│              │  RRF Fusion  │                                   │
│              └──────┬───────┘                                   │
│                     │                                           │
│  ┌──────────────────┼──────────────────┐  (Optional)           │
│  │                  │                  │                        │
│  │    ┌─────────────┴─────────────┐    │                        │
│  │    │    Word2Vec Candidates    │    │                        │
│  │    └─────────────┬─────────────┘    │                        │
│  └──────────────────┼──────────────────┘                        │
│                     ▼                                           │
│         candidates_phase1.parquet                               │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                     PHASE 2: RERANKING (LightGBM)               │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Load Phase 1 Candidates                                        │
│           │                                                     │
│           ▼                                                     │
│  ┌──────────────────────────────────────────────────┐          │
│  │           Feature Engineering                     │          │
│  ├──────────────────────────────────────────────────┤          │
│  │ • session_length     • history_click_score       │          │
│  │ • is_in_history      • history_cart_score        │          │
│  │ • interaction_count  • history_order_score       │          │
│  │ • last_interaction   • covisit_score             │          │
│  │ • global_popularity  • recent_popularity         │          │
│  └──────────────────────────────────────────────────┘          │
│           │                                                     │
│           ▼                                                     │
│  ┌────────────────────────────────────────┐                    │
│  │  LightGBM Ranker (LambdaRank)          │                    │
│  │  • clicks model                        │                    │
│  │  • carts model                         │                    │
│  │  • orders model                        │                    │
│  └────────────────────────────────────────┘                    │
│           │                                                     │
│           ▼                                                     │
│      submission.csv                                             │
└─────────────────────────────────────────────────────────────────┘
```

## 🚀 Quick Start

### 1. Cài đặt Dependencies

```bash
pip install polars numpy lightgbm matplotlib gensim
```

**MacOS M1/M2:** Cần cài thêm `libomp` cho LightGBM:
```bash
brew install libomp
export DYLD_LIBRARY_PATH="/opt/homebrew/opt/libomp/lib:$DYLD_LIBRARY_PATH"
```

### 2. Chạy Pipeline

#### Option A: Full Pipeline (Recommended)

```bash
# Step 1: Generate Phase 1 candidates
python get_hist_pop_candidates.py

# Step 2: (Optional) Generate W2V candidates
python w2v_cand.py --quick

# Step 3: Train LightGBM + Create submission
python rerank.py --submit
```

#### Option B: Quick Test (~5 phút)

```bash
# Phase 1 + Phase 2 with small sample
python get_hist_pop_candidates.py
python rerank.py --quick --submit
```

#### Option C: Inference Only (nếu đã có model)

```bash
# Chỉ tạo submission từ model có sẵn
python rerank.py --inference
```

## 📝 Chi tiết các Script

### 1. `get_hist_pop_candidates.py` - Phase 1 Candidate Generation

Tạo candidates từ 3 nguồn:

| Nguồn | Mô tả | Top K |
|-------|-------|-------|
| **History** | Items user đã tương tác gần đây (time-decayed) | 50 |
| **Popular** | Global + Recent + Peak Hour popularity (RRF fusion) | 100 |
| **Co-visitation** | Items thường xuất hiện cùng trong sessions | 50 |

```bash
python get_hist_pop_candidates.py
```

**Output:**
- `candidates/candidates_phase1.parquet`
- `candidates/covisit_matrix.parquet`

### 2. `w2v_cand.py` - Word2Vec Candidates (Optional)

Train Word2Vec trên session sequences để tìm similar AIDs.

```bash
# Quick test
python w2v_cand.py --quick

# Full training
python w2v_cand.py
```

**Output:**
- `artifacts/word2vec/w2v_model.model`
- `candidates/w2v_candidates.parquet`

### 3. `rerank.py` - Phase 2 LightGBM Reranking

Train LightGBM ranker với features từ Phase 1 candidates.

```bash
# Full training + submission
python rerank.py --submit

# Quick test
python rerank.py --quick

# Chỉ inference (dùng model có sẵn)
python rerank.py --inference

# Train cho 1 loại cụ thể
python rerank.py --type clicks
```

**Arguments:**
- `--quick`: Quick test với sample nhỏ (5000 sessions)
- `--submit`: Tạo submission sau khi train
- `--inference`: Chỉ inference, không train lại
- `--type [clicks|carts|orders]`: Train cho loại cụ thể
- `--no-phase1`: Không dùng Phase 1 candidates

**Output:**
- `output/lgb_ranker_*.txt`: Trained models
- `output/feature_importance_*.png`: Feature importance plots
- `submission.csv`: File submission

## 📊 Features

| Feature | Mô tả |
|---------|-------|
| `session_length` | Số events trong session |
| `is_in_history` | Candidate có trong history không (0/1) |
| `interaction_count` | Số lần user tương tác với candidate |
| `history_click_score` | Time-decayed click score |
| `history_cart_score` | Time-decayed cart score |
| `history_order_score` | Time-decayed order score |
| `last_interaction_time` | Thời gian kể từ lần tương tác cuối (hours) |
| `covisit_score` | Score từ co-visitation matrix |
| `recent_popularity` | Popularity trong 3 ngày gần nhất |
| `global_popularity` | Overall popularity |

## 📈 Feature Importance (Example)

```
session_length        : 24.71%
last_interaction_time : 15.60%
global_popularity     : 13.70%
recent_popularity     : 13.50%
covisit_score         : 13.40%  
history_click_score   : 10.50%
history_cart_score    :  8.60%
interaction_count     :  7.70%
history_order_score   :  3.50%
is_in_history         :  2.80%
```

## 🎯 Evaluation Metric

**NDCG@20** (Normalized Discounted Cumulative Gain):
- Đánh giá chất lượng ranking của top 20 predictions
- Score cao hơn = ranking tốt hơn

## ⚙️ Configuration

Các tham số có thể điều chỉnh trong mỗi script:

### `get_hist_pop_candidates.py`
```python
HISTORY_TOP_K = 50       # History candidates per session
POPULAR_TOP_K = 100      # Popular candidates
COVISIT_TOP_K = 50       # Co-visitation candidates
FINAL_CANDIDATES = 100   # Final candidates after fusion
```

### `rerank.py`
```python
SAMPLE_SESSIONS = 20000  # Sessions for training
MAX_CANDIDATES = 50      # Max candidates per session
```

### `w2v_cand.py`
```python
W2V_PARAMS = {
    'vector_size': 64,   # Embedding dimension
    'window': 5,         # Context window
    'epochs': 3,         # Training epochs
}
N_CANDIDATES = 50        # Candidates per AID
```

## 🖥️ Hardware Requirements

| Config | RAM | Time (Full) | Time (Quick) |
|--------|-----|-------------|--------------|
| M1 8GB | 8GB | ~30 min | ~5 min |
| M1 16GB | 16GB | ~20 min | ~3 min |
| GPU (Kaggle) | 16GB | ~10 min | ~2 min |

## 📚 References & Documentation

- [OTTO Kaggle Competition](https://www.kaggle.com/competitions/otto-recommender-system)
- [LightGBM LambdaRank](https://lightgbm.readthedocs.io/en/latest/Parameters.html#objective)
- [Word2Vec for Recommendations](https://arxiv.org/abs/1603.04259)
- [Co-visitation Matrix](https://www.kaggle.com/code/radek1/co-visitation-matrix-simplified-imprvd-logic)

### 📖 Chi tiết Parameters

- **[LIGHTGBM_PARAMETERS.md](./LIGHTGBM_PARAMETERS.md)** - Giải thích chi tiết từng tham số LightGBM
  - Objective & Metric
  - Tree Structure
  - Learning Rate & Iterations
  - Regularization
  - System Parameters
