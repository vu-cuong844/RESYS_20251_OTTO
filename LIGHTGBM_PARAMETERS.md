# 📚 Giải thích Chi tiết LightGBM Parameters

## 🎯 MỤC LỤC

1. [Objective & Metric](#1-objective--metric)
2. [Tree Structure](#2-tree-structure)
3. [Learning Rate & Iterations](#3-learning-rate--iterations)
4. [Regularization](#4-regularization)
5. [System Parameters](#5-system-parameters)
6. [Training Parameters](#6-training-parameters)

---

## 1. OBJECTIVE & METRIC

### `objective: 'lambdarank'`

**Ý nghĩa:** Thuật toán học để giải bài toán ranking.

**Giải thích:**
```
❌ Classification: "Item này user có click không?" → Yes/No
❌ Regression: "User sẽ click bao nhiêu lần?" → Số lượng
✅ Ranking: "Trong 50 items, cái nào nên recommend trước?" → Thứ tự
```

**LambdaRank hoạt động như thế nào:**
```
Với mỗi session (group):
  - Có nhiều candidates với labels khác nhau
  - LambdaRank học cách sắp xếp sao cho:
    * Items có label=1 (user thực sự click) → Rank cao
    * Items có label=0 (user không click) → Rank thấp

Ví dụ:
Session 123:
  iPhone   (label=1) → Model học đưa lên rank 1
  Samsung  (label=0) → Model học đưa xuống rank 5
  Xiaomi   (label=1) → Model học đưa lên rank 2
```

**Tại sao không dùng `binary` hay `multiclass`?**
- Binary: Chỉ biết đúng/sai, không biết thứ tự quan trọng
- Ranking: Biết rank 1 quan trọng hơn rank 10 nhiều lần

---

### `metric: 'ndcg'`

**Ý nghĩa:** Metric để đánh giá chất lượng ranking.

**NDCG = Normalized Discounted Cumulative Gain**

**Công thức:**
```
DCG@K = Σ (relevance_i / log2(i+1))
         i=1 to K

NDCG@K = DCG@K / Ideal_DCG@K

Ví dụ:
Predictions: [iPhone, Samsung, Xiaomi, Oppo]
Labels:      [1, 0, 1, 0]  (1=relevant, 0=not)

DCG@4 = 1/log2(2) + 0/log2(3) + 1/log2(4) + 0/log2(5)
      = 1/1 + 0/1.58 + 1/2 + 0/2.32
      = 1.5

Ideal DCG@4 = 1/log2(2) + 1/log2(3) + 0/log2(4) + 0/log2(5)
            = 1 + 0.63 + 0 + 0
            = 1.63

NDCG@4 = 1.5 / 1.63 = 0.92
```

**Tại sao dùng log?**
- Vị trí 1: Quan trọng nhất → chia cho log2(2) = 1
- Vị trí 2: Ít quan trọng hơn → chia cho log2(3) = 1.58
- Vị trí 10: Rất ít quan trọng → chia cho log2(11) = 3.46

→ Khuyến khích model đưa relevant items lên TOP!

---

### `ndcg_eval_at: [20]`

**Ý nghĩa:** Chỉ tính NDCG cho top 20 predictions.

**Giải thích:**
```
Trong recommendation:
- User chỉ nhìn top 10-20 results đầu tiên
- Không quan trọng items ở rank 50, 100

→ Chỉ optimize cho top 20
```

**Ví dụ:**
```
Model A: NDCG@20 = 0.60, NDCG@100 = 0.65
Model B: NDCG@20 = 0.65, NDCG@100 = 0.60

→ Model B tốt hơn cho recommendation!
```

---

## 2. TREE STRUCTURE

### `boosting_type: 'gbdt'`

**Ý nghĩa:** Loại boosting algorithm.

**Các options:**
```
'gbdt'     = Gradient Boosting Decision Tree (mặc định)
'dart'     = Dropouts meet Multiple Additive Regression Trees
'goss'     = Gradient-based One-Side Sampling
'rf'       = Random Forest
```

**GBDT hoạt động:**
```
Tree 1: Predictions = [0.1, 0.2, 0.3, ...]
Tree 2: Predictions = [0.05, 0.1, 0.15, ...]  ← Sửa lỗi của Tree 1
Tree 3: Predictions = [0.02, 0.05, 0.08, ...]  ← Sửa lỗi của Tree 1+2
...
Final = Tree1 + Tree2 + Tree3 + ...
```

**Tại sao dùng GBDT?**
- Stable và reliable
- DART: Có thể drop trees → không stable
- GOSS: Nhanh hơn nhưng có thể mất accuracy
- RF: Không phù hợp cho ranking

---

### `num_leaves: 31`

**Ý nghĩa:** Số lá (leaf nodes) tối đa trong mỗi cây.

**Visualization:**
```
        [Root]
       /      \
    [Node]   [Node]
    /    \   /    \
  [L1] [L2][L3] [L4]  ← 4 leaves

        [Root]
       /      \
    [Node]   [Node]
    /    \   /    \
  [L1] [L2][L3] [L4]
 /  \  /  \ /  \ /  \
[L5][L6]... ... ...  ← 8 leaves

Max leaves = 31 → Cây có thể có tối đa 31 lá
```

**Ảnh hưởng:**
```
num_leaves ↑  →  Model phức tạp hơn  →  Dễ học patterns phức tạp
                  Nhưng dễ overfitting

num_leaves ↓  →  Model đơn giản     →  Ít overfitting
                  Nhưng có thể underfit
```

**Công thức kinh nghiệm:**
```
num_leaves ≈ 2^max_depth

Ví dụ:
max_depth = 5  →  num_leaves ≤ 32
max_depth = 6  →  num_leaves ≤ 64
```

**Tại sao chọn 31?**
- Balance giữa complexity và overfitting
- Đủ để học patterns phức tạp
- Không quá lớn để tránh overfit

---

### `max_depth: -1` (không set, mặc định)

**Ý nghĩa:** Độ sâu tối đa của cây.

**Visualization:**
```
max_depth = 2:
  [Root]          ← Depth 0
   /  \
 [N1] [N2]        ← Depth 1
 /  \  /  \
[L1][L2][L3][L4] ← Depth 2 (max)

max_depth = 3:
  [Root]
   /  \
 [N1] [N2]
 /  \  /  \
[N3][N4][N5][N6]
/ \ / \ / \ / \
[L1]...[L8]     ← Depth 3 (max)
```

**Ảnh hưởng:**
```
max_depth ↑  →  Cây sâu hơn  →  Học được patterns phức tạp
                  Nhưng dễ overfit

max_depth ↓  →  Cây nông hơn →  Model đơn giản, ít overfit
                  Nhưng có thể không đủ phức tạp
```

**Tại sao không set (dùng -1)?**
- LightGBM tự điều chỉnh theo `num_leaves`
- Thường không cần set cả 2

---

### `min_data_in_leaf: 20` (mặc định)

**Ý nghĩa:** Số lượng samples tối thiểu trong mỗi leaf.

**Ví dụ:**
```
Cây đang split:
  [Node với 100 samples]
       /      \
  [50 samples] [50 samples]  ← OK, cả 2 đều ≥ 20

Nhưng nếu:
  [Node với 30 samples]
       /      \
  [5 samples] [25 samples]  ← Không OK! 5 < 20
                              → Không cho split
```

**Ảnh hưởng:**
```
min_data_in_leaf ↑  →  Leaf lớn hơn  →  Model đơn giản, ít overfit
min_data_in_leaf ↓  →  Leaf nhỏ hơn  →  Model chi tiết, dễ overfit
```

**Tại sao quan trọng cho Ranking?**
- Mỗi session chỉ có 20-50 candidates
- Nếu leaf quá nhỏ → học noise thay vì pattern
- Recommend: 20-50 cho ranking tasks

---

## 3. LEARNING RATE & ITERATIONS

### `learning_rate: 0.05`

**Ý nghĩa:** Tốc độ học của model.

**Giải thích:**
```
Mỗi tree học để sửa lỗi của các trees trước:

Tree 1: Prediction = 0.5
Error = 0.3

Tree 2: Prediction = 0.5 + learning_rate × correction
       = 0.5 + 0.05 × 0.3
       = 0.515

learning_rate = 0.05 → Mỗi tree chỉ sửa 5% lỗi
learning_rate = 0.1  → Mỗi tree sửa 10% lỗi (nhanh hơn)
learning_rate = 0.01 → Mỗi tree sửa 1% lỗi (chậm hơn)
```

**Trade-off:**
```
learning_rate ↑  →  Học nhanh  →  Ít trees cần thiết
                  Nhưng có thể overshoot, không stable

learning_rate ↓  →  Học chậm   →  Cần nhiều trees
                  Nhưng stable, kết quả tốt hơn
```

**Ví dụ thực tế:**
```
learning_rate = 0.1,  num_trees = 100  →  NDCG = 0.58, Time = 2 min
learning_rate = 0.05, num_trees = 200  →  NDCG = 0.60, Time = 4 min
learning_rate = 0.01, num_trees = 1000 →  NDCG = 0.62, Time = 20 min
```

**Tại sao chọn 0.05?**
- Balance tốt giữa tốc độ và chất lượng
- Đủ nhỏ để stable
- Đủ lớn để không quá chậm

---

### `num_boost_round: 200`

**Ý nghĩa:** Số lượng cây (trees) tối đa sẽ train.

**Giải thích:**
```
Tree 1: NDCG = 0.50
Tree 2: NDCG = 0.52
Tree 3: NDCG = 0.54
...
Tree 100: NDCG = 0.60
Tree 101: NDCG = 0.60
...
Tree 200: NDCG = 0.60  ← Không cải thiện nữa
```

**Với early_stopping:**
```
Tree 180: NDCG = 0.60 (best)
Tree 181: NDCG = 0.599
Tree 182: NDCG = 0.598
...
Tree 200: NDCG = 0.595

→ Early stopping dừng ở Tree 180 (best)
```

**Tại sao cần nhiều trees?**
- Mỗi tree chỉ học một phần nhỏ
- Cần nhiều trees để học đầy đủ patterns
- Nhưng quá nhiều → overfitting

---

### `early_stopping_rounds: 20`

**Ý nghĩa:** Dừng training nếu không cải thiện sau N rounds.

**Ví dụ:**
```
Round 100: Valid NDCG = 0.60 (best so far)
Round 101: Valid NDCG = 0.599
Round 102: Valid NDCG = 0.598
...
Round 120: Valid NDCG = 0.595

→ Dừng ở Round 100 (best), không train tiếp
```

**Tại sao quan trọng?**
- Tránh overfitting
- Tiết kiệm thời gian
- Tự động tìm điểm tốt nhất

**Trade-off:**
```
early_stopping_rounds ↑  →  Cho nhiều cơ hội hơn
                          Nhưng có thể train quá lâu

early_stopping_rounds ↓  →  Dừng sớm
                          Nhưng có thể dừng quá sớm
```

---

## 4. REGULARIZATION

### `feature_fraction: 0.8`

**Ý nghĩa:** Tỷ lệ features được dùng trong mỗi cây.

**Giải thích:**
```
Có 10 features: [f1, f2, f3, f4, f5, f6, f7, f8, f9, f10]

feature_fraction = 0.8 → Mỗi cây chỉ dùng 8 features (random)

Tree 1: [f1, f2, f3, f4, f5, f6, f7, f8]
Tree 2: [f1, f3, f4, f6, f7, f9, f10]
Tree 3: [f2, f3, f5, f6, f8, f9, f10]
...
```

**Tại sao làm vậy?**
- Giảm overfitting
- Đa dạng hóa các cây
- Giống Random Forest

**Ảnh hưởng:**
```
feature_fraction ↑  →  Dùng nhiều features →  Model mạnh hơn
                      Nhưng dễ overfit

feature_fraction ↓  →  Dùng ít features →  Model đơn giản
                      Nhưng có thể underfit
```

---

### `bagging_fraction: 0.8`

**Ý nghĩa:** Tỷ lệ samples được dùng trong mỗi cây.

**Giải thích:**
```
Có 1000 training samples

bagging_fraction = 0.8 → Mỗi cây chỉ dùng 800 samples (random)

Tree 1: Samples [1, 2, 3, ..., 800]
Tree 2: Samples [50, 100, 200, ..., 950]  ← Random subset
Tree 3: Samples [10, 20, 30, ..., 810]
...
```

**Tại sao làm vậy?**
- Bootstrap Aggregating (Bagging)
- Giảm variance
- Giảm overfitting

**Ảnh hưởng:**
```
bagging_fraction ↑  →  Dùng nhiều data →  Model mạnh hơn
bagging_fraction ↓  →  Dùng ít data →  Model đơn giản, ít overfit
```

---

### `bagging_freq: 5`

**Ý nghĩa:** Tần suất thực hiện bagging.

**Giải thích:**
```
bagging_freq = 5 → Mỗi 5 trees mới làm bagging một lần

Tree 1-4:   Dùng cùng subset samples
Tree 5:     Resample → Dùng subset mới
Tree 6-9:   Dùng cùng subset samples (từ Tree 5)
Tree 10:    Resample → Dùng subset mới
...
```

**Tại sao không làm mỗi tree?**
- Tiết kiệm thời gian (resampling tốn thời gian)
- Vẫn đủ đa dạng với freq=5

**Trade-off:**
```
bagging_freq ↑  →  Ít resample →  Nhanh hơn, ít đa dạng
bagging_freq ↓  →  Nhiều resample →  Chậm hơn, đa dạng hơn
```

---

### `lambda_l1: 0` (không set)

**Ý nghĩa:** L1 regularization (Lasso).

**Giải thích:**
```
L1 regularization thêm penalty vào loss function:

Loss = Original_Loss + lambda_l1 × Σ|weights|

lambda_l1 ↑  →  Penalty lớn →  Đẩy weights về 0
              →  Feature selection tự động
              →  Model đơn giản hơn
```

**Ví dụ:**
```
Không có L1:
  Feature weights: [0.5, 0.3, 0.1, 0.05, 0.05]

Có lambda_l1 = 0.1:
  Feature weights: [0.4, 0.2, 0.0, 0.0, 0.0]  ← Đẩy weights nhỏ về 0
```

**Khi nào dùng?**
- Có nhiều features không quan trọng
- Muốn feature selection tự động
- Model đang overfit

---

### `lambda_l2: 0` (không set)

**Ý nghĩa:** L2 regularization (Ridge).

**Giải thích:**
```
L2 regularization thêm penalty vào loss function:

Loss = Original_Loss + lambda_l2 × Σ(weights²)

lambda_l2 ↑  →  Penalty lớn →  Giữ weights nhỏ
              →  Smooth model
              →  Giảm overfitting
```

**Khác biệt với L1:**
```
L1 (Lasso):  Đẩy weights về 0 → Feature selection
L2 (Ridge):  Giữ weights nhỏ → Smooth model

Ví dụ:
Feature weights không có regularization: [0.5, 0.3, 0.1]

L1 (lambda=0.1): [0.4, 0.2, 0.0]  ← Đẩy về 0
L2 (lambda=0.1): [0.45, 0.25, 0.08]  ← Giữ nhỏ nhưng không về 0
```

**Khi nào dùng?**
- Model đang overfit
- Muốn smooth predictions
- Features đều quan trọng (không muốn loại bỏ)

---

### `min_gain_to_split: 0` (không set)

**Ý nghĩa:** Gain tối thiểu để cho phép split một node.

**Giải thích:**
```
Khi split một node:
  Gain = Improvement in loss function

Nếu Gain < min_gain_to_split → Không cho split
Nếu Gain ≥ min_gain_to_split → Cho phép split

Ví dụ:
Node có 100 samples, loss = 0.5
Split thành 2 nodes:
  Node 1: 50 samples, loss = 0.3
  Node 2: 50 samples, loss = 0.2
  Total loss = 0.25
  Gain = 0.5 - 0.25 = 0.25

min_gain_to_split = 0.01 → Cho phép split (0.25 > 0.01)
min_gain_to_split = 0.5  → Không cho split (0.25 < 0.5)
```

**Ảnh hưởng:**
```
min_gain_to_split ↑  →  Ít splits →  Model đơn giản, ít overfit
min_gain_to_split ↓  →  Nhiều splits →  Model phức tạp, dễ overfit
```

---

## 5. SYSTEM PARAMETERS

### `num_threads: 4`

**Ý nghĩa:** Số lượng CPU threads để train.

**Giải thích:**
```
num_threads = 4 → Dùng 4 CPU cores song song

Tree training:
  Thread 1: Train node 1
  Thread 2: Train node 2
  Thread 3: Train node 3
  Thread 4: Train node 4
  → Nhanh hơn 4 lần so với 1 thread
```

**Tại sao chọn 4?**
- M1 Mac có 8 cores
- Dùng 4 để tránh quá tải RAM
- Balance giữa tốc độ và memory

**Options:**
```
num_threads = -1  →  Dùng tất cả cores (nhanh nhất)
num_threads = 1   →  Single thread (chậm nhất, ít RAM)
num_threads = 4   →  Balance (recommended cho M1 8GB)
```

---

### `seed: 42`

**Ý nghĩa:** Random seed để đảm bảo reproducibility.

**Giải thích:**
```
Không có seed:
  Run 1: NDCG = 0.60
  Run 2: NDCG = 0.61  ← Khác nhau!

Có seed = 42:
  Run 1: NDCG = 0.60
  Run 2: NDCG = 0.60  ← Giống nhau!
```

**Tại sao quan trọng?**
- Reproducibility (có thể reproduce kết quả)
- Debugging (dễ debug khi có seed)
- Fair comparison (so sánh công bằng)

**Randomness ở đâu?**
- Feature sampling (feature_fraction)
- Sample sampling (bagging_fraction)
- Tree structure initialization

---

### `verbose: -1`

**Ý nghĩa:** Mức độ log output.

**Options:**
```
verbose = -1  →  Không log gì (silent)
verbose = 0   →  Log warnings
verbose = 1   →  Log info
verbose = 2   →  Log debug (rất nhiều)
```

**Tại sao dùng -1?**
- Clean output
- Chỉ log khi cần (qua callbacks)
- Tránh spam console

---

## 6. TRAINING PARAMETERS

### `valid_sets: [train_data, val_data]`

**Ý nghĩa:** Datasets để đánh giá trong quá trình training.

**Giải thích:**
```
valid_sets = [train_data, val_data]

→ LightGBM sẽ tính metric trên cả 2 sets:
  - train_data: Để xem model học tốt không
  - val_data: Để xem model generalize tốt không
```

**Output:**
```
[20]	train's ndcg@20: 0.65	valid's ndcg@20: 0.60
[40]	train's ndcg@20: 0.72	valid's ndcg@20: 0.65
[60]	train's ndcg@20: 0.78	valid's ndcg@20: 0.68  ← Best valid
[80]	train's ndcg@20: 0.82	valid's ndcg@20: 0.67  ← Overfitting!
```

**Tại sao cần cả 2?**
- Train NDCG: Xem model học tốt không
- Valid NDCG: Xem model generalize tốt không
- Gap lớn → Overfitting

---

### `callbacks`

**Ý nghĩa:** Các hàm được gọi trong quá trình training.

**Early Stopping:**
```python
lgb.early_stopping(stopping_rounds=20)
→ Dừng nếu không cải thiện sau 20 rounds
```

**Log Evaluation:**
```python
lgb.log_evaluation(period=20)
→ Log metric mỗi 20 rounds
```

**Custom Callbacks:**
```python
def custom_callback(env):
    if env.iteration % 10 == 0:
        print(f"Custom log at iteration {env.iteration}")

callbacks = [
    lgb.early_stopping(20),
    lgb.log_evaluation(20),
    custom_callback
]
```

---

## 📊 TÓM TẮT QUAN TRỌNG NHẤT

| Parameter | Giá trị | Ảnh hưởng nếu tăng | Khi nào tăng |
|-----------|---------|---------------------|--------------|
| `num_leaves` | 31 | Phức tạp hơn, dễ overfit | Underfitting |
| `learning_rate` | 0.05 | Học nhanh, ít trees | Cần tốc độ |
| `feature_fraction` | 0.8 | Dùng nhiều features | Underfitting |
| `bagging_fraction` | 0.8 | Dùng nhiều data | Underfitting |
| `min_data_in_leaf` | 20 | Leaf lớn hơn, đơn giản | Overfitting |
| `lambda_l1` | 0 | Feature selection | Nhiều features thừa |
| `lambda_l2` | 0 | Smooth model | Overfitting |
| `num_threads` | 4 | Nhanh hơn, nhiều RAM | Có nhiều RAM |

---

## 🎯 QUY TẮC VÀNG

1. **Start Simple:** Dùng default params trước
2. **Tune Learning Rate:** Quan trọng nhất
3. **Tune Tree Structure:** Sau khi có LR tốt
4. **Tune Regularization:** Nếu overfitting
5. **Use Early Stopping:** Luôn luôn!

---

## 📚 REFERENCES

- [LightGBM Official Docs](https://lightgbm.readthedocs.io/)
- [LambdaRank Paper](https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/)
- [NDCG Explained](https://en.wikipedia.org/wiki/Discounted_cumulative_gain)

