"""
OTTO Recommendation System - Phase 2: LightGBM Reranker
Optimized for MacBook M1 8GB RAM

Pipeline:
1. Load candidates from Phase 1 (or generate if not available)
2. Create validation split (last week of train as validation)
3. Feature engineering
4. Train LightGBM ranker
5. Plot feature importance

Usage:
    # Run Phase 1 first
    python get_hist_pop_candidates.py
    
    # Then run Phase 2
    python rerank.py --quick
"""

import polars as pl
import numpy as np
import lightgbm as lgb
from collections import defaultdict
import gc
import os
from datetime import datetime
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ============== CONFIG ==============
DATA_PATH = './data'
OUTPUT_PATH = './output'
CANDIDATES_PATH = './candidates'
os.makedirs(OUTPUT_PATH, exist_ok=True)

# Type mapping
TYPE2INT = {'clicks': 0, 'carts': 1, 'orders': 2}
INT2TYPE = {0: 'clicks', 1: 'carts', 2: 'orders'}

# Trọng số cho các loại hành động (string keys)
TYPE_WEIGHTS = {'clicks': 1, 'carts': 6, 'orders': 3}
TYPE_WEIGHTS_INT = {0: 1, 1: 6, 2: 3}

# Số lượng candidates tối đa mỗi session
MAX_CANDIDATES = 100  # Tăng lên vì Phase 1 đã generate candidates

# Sample size để train (giảm RAM usage cho 8GB)
SAMPLE_SESSIONS = 20000  # Giảm xuống 20k cho 8GB RAM

# Use Phase 1 candidates if available
USE_PHASE1_CANDIDATES = True

# ============== HELPER FUNCTIONS ==============

def reduce_mem_usage(df: pl.DataFrame) -> pl.DataFrame:
    """Optimize memory usage by downcasting numeric columns (except timestamp)"""
    for col in df.columns:
        if col == 'ts':  # Don't downcast timestamp - values too large for Int32
            continue
        col_type = df[col].dtype
        if col_type == pl.Int64:
            # Check if values fit in Int32
            max_val = df[col].max()
            min_val = df[col].min()
            if max_val is not None and min_val is not None:
                if min_val >= -2147483648 and max_val <= 2147483647:
                    df = df.with_columns(pl.col(col).cast(pl.Int32))
        elif col_type == pl.Float64:
            df = df.with_columns(pl.col(col).cast(pl.Float32))
    return df


def load_data_lazy():
    """Load data using lazy evaluation for memory efficiency"""
    train = pl.scan_parquet(f'{DATA_PATH}/train.parquet')
    test = pl.scan_parquet(f'{DATA_PATH}/test.parquet')
    return train, test


# ============== STEP 1: VALIDATION SPLIT ==============

def create_validation_split(train_lf: pl.LazyFrame, split_days: int = 7):
    """
    Split train data into train/validation
    - Validation: last `split_days` days
    - For each validation session: split into history (input) and ground truth (target)
    
    Returns:
        train_df: DataFrame for training features (older data)
        val_history: Validation sessions' history (input for prediction)
        val_labels: Ground truth labels for validation
    """
    print("Creating validation split...")
    
    # Get max timestamp
    max_ts = train_lf.select(pl.col('ts').max()).collect().item()
    split_ts = max_ts - (split_days * 24 * 60 * 60 * 1000)  # milliseconds
    
    print(f"Max timestamp: {max_ts}, Split at: {split_ts}")
    
    # Train data: events before split
    train_df = train_lf.filter(pl.col('ts') < split_ts).collect()
    train_df = reduce_mem_usage(train_df)
    print(f"Train events: {len(train_df):,}")
    
    # Validation data: events after split
    val_df = train_lf.filter(pl.col('ts') >= split_ts).collect()
    val_df = reduce_mem_usage(val_df)
    print(f"Validation events: {len(val_df):,}")
    
    # For validation: further split each session into history (first 50%) and future (labels)
    # This simulates the test scenario where we only have partial session history
    
    val_sessions = val_df.select('session').unique()
    
    # Add row number within each session
    val_df = val_df.sort(['session', 'ts']).with_columns(
        pl.col('aid').cum_count().over('session').alias('event_idx'),
        pl.col('aid').count().over('session').alias('total_events')
    )
    
    # History: first half of events (or at least keep some events)
    # We use 50% as history, rest as ground truth
    val_history = val_df.filter(
        pl.col('event_idx') <= (pl.col('total_events') * 0.5).cast(pl.Int32).clip(lower_bound=1)
    ).drop(['event_idx', 'total_events'])
    
    # Ground truth: items that appear in the second half
    val_future = val_df.filter(
        pl.col('event_idx') > (pl.col('total_events') * 0.5).cast(pl.Int32)
    )
    
    # Create labels: group by session and type, get unique aids
    # Note: type column is string ('clicks', 'carts', 'orders')
    val_labels = {}
    for type_name in ['clicks', 'carts', 'orders']:
        labels_df = val_future.filter(pl.col('type') == type_name).group_by('session').agg(
            pl.col('aid').unique().alias('ground_truth')
        )
        val_labels[type_name] = dict(zip(
            labels_df['session'].to_list(),
            labels_df['ground_truth'].to_list()
        ))
    
    print(f"Validation sessions: {val_history.select('session').n_unique():,}")
    
    del val_df, val_future
    gc.collect()
    
    return train_df, val_history, val_labels


# ============== STEP 2: CANDIDATE GENERATION ==============

def load_phase1_candidates():
    """
    Load candidates from Phase 1 (get_hist_pop_candidates.py)
    Returns dict: {session: [candidates]}
    """
    candidates_file = f'{CANDIDATES_PATH}/candidates_phase1.parquet'
    covisit_file = f'{CANDIDATES_PATH}/covisit_matrix.parquet'
    
    phase1_candidates = None
    covisit_dict = None
    
    if os.path.exists(candidates_file):
        print(f"Loading Phase 1 candidates from {candidates_file}")
        df = pl.read_parquet(candidates_file)
        phase1_candidates = dict(zip(
            df['session'].to_list(),
            df['candidates'].to_list()
        ))
        print(f"Loaded candidates for {len(phase1_candidates):,} sessions")
    
    if os.path.exists(covisit_file):
        print(f"Loading co-visitation matrix from {covisit_file}")
        covisit = pl.read_parquet(covisit_file)
        covisit_dict = defaultdict(list)
        for row in covisit.iter_rows():
            aid, aid_y, score = row
            covisit_dict[aid].append((aid_y, score))
        covisit_dict = dict(covisit_dict)
        print(f"Loaded {len(covisit_dict):,} aids in co-visitation matrix")
    
    return phase1_candidates, covisit_dict


def get_popular_items(df: pl.DataFrame, top_k: int = 100) -> dict:
    """Get globally popular items for each type"""
    popular = {}
    for type_name in ['clicks', 'carts', 'orders']:
        pop_items = (
            df.filter(pl.col('type') == type_name)
            .group_by('aid')
            .count()
            .sort('count', descending=True)
            .head(top_k)['aid']
            .to_list()
        )
        popular[type_name] = pop_items
    return popular


def get_recent_popular_items(df: pl.DataFrame, days: int = 3, top_k: int = 100) -> dict:
    """Get recently popular items (last N days)"""
    max_ts = df['ts'].max()
    cutoff_ts = max_ts - (days * 24 * 60 * 60 * 1000)
    
    recent_df = df.filter(pl.col('ts') > cutoff_ts)
    
    popular = {}
    for type_name in ['clicks', 'carts', 'orders']:
        pop_items = (
            recent_df.filter(pl.col('type') == type_name)
            .group_by('aid')
            .count()
            .sort('count', descending=True)
            .head(top_k)['aid']
            .to_list()
        )
        popular[type_name] = pop_items
    return popular


def build_covisit_dict(df: pl.DataFrame, max_pairs: int = 30) -> dict:
    """
    Build co-visitation dictionary from training data
    Returns: {aid: [(aid2, score), ...]} sorted by score descending
    """
    print("Building co-visitation matrix...")
    
    # Sample sessions to reduce memory (for 8GB RAM)
    n_sample = min(50000, df.select('session').n_unique())  # Reduced for 8GB RAM
    unique_sessions = df.select('session').unique().sample(
        n=n_sample, 
        seed=42
    )['session'].to_list()
    
    df_sample = df.filter(pl.col('session').is_in(unique_sessions))
    print(f"Sampled {len(df_sample):,} events from {n_sample:,} sessions")
    
    # Sort by session and time
    df_sample = df_sample.sort(['session', 'ts'])
    
    # Keep only last 20 events per session (reduced for memory)
    df_sample = df_sample.with_columns(
        pl.col('aid').cum_count().over('session').alias('idx')
    )
    df_sample = df_sample.with_columns(
        pl.col('idx').max().over('session').alias('max_idx')
    )
    df_sample = df_sample.filter(pl.col('idx') > pl.col('max_idx') - 20)
    df_sample = df_sample.drop(['idx', 'max_idx'])
    
    print(f"After filtering: {len(df_sample):,} events")
    
    # Self join to get pairs
    df_pairs = df_sample.join(df_sample, on='session', suffix='_y')
    
    # Keep pairs within 24h window and different aids
    df_pairs = df_pairs.filter(
        (pl.col('aid') != pl.col('aid_y')) &
        ((pl.col('ts') - pl.col('ts_y')).abs() < 24 * 60 * 60 * 1000)
    )
    
    print(f"Pairs count: {len(df_pairs):,}")
    
    # Weight by type (type is string: 'clicks', 'carts', 'orders')
    df_pairs = df_pairs.with_columns(
        pl.col('type_y').replace(TYPE_WEIGHTS).cast(pl.Float32).alias('weight')
    )
    
    # Aggregate
    covisit = (
        df_pairs.group_by(['aid', 'aid_y'])
        .agg(pl.col('weight').sum().alias('score'))
        .sort(['aid', 'score'], descending=[False, True])
    )
    
    # Keep top pairs per aid
    covisit = covisit.with_columns(
        pl.col('score').cum_count().over('aid').alias('rank')
    ).filter(pl.col('rank') <= max_pairs)
    
    # Convert to dict
    covisit_dict = defaultdict(list)
    for row in covisit.iter_rows():
        aid, aid_y, score, rank = row
        covisit_dict[aid].append((aid_y, score))
    
    print(f"Co-visitation dict size: {len(covisit_dict):,} aids")
    
    del df_sample, df_pairs, covisit
    gc.collect()
    
    return dict(covisit_dict)


def generate_candidates(
    session_df: pl.DataFrame,
    covisit_dict: dict,
    popular_items: dict,
    recent_popular: dict,
    target_type: str,
    max_candidates: int = MAX_CANDIDATES,
    phase1_candidates: list = None  # NEW: candidates from Phase 1
) -> list:
    """
    Generate candidates for a single session
    
    If phase1_candidates is provided (from Phase 1), use them directly.
    Otherwise, generate from multiple sources:
    1. History items (user's own interactions)
    2. Co-visitation items
    3. Popular items (fallback)
    """
    candidates = []
    seen = set()
    
    # If Phase 1 candidates available, use them first
    if phase1_candidates is not None and len(phase1_candidates) > 0:
        for aid in phase1_candidates:
            if aid not in seen:
                candidates.append(aid)
                seen.add(aid)
            if len(candidates) >= max_candidates:
                break
    
    # If still need more candidates, generate from history
    if len(candidates) < max_candidates:
        history_aids = session_df.sort('ts', descending=True)['aid'].to_list()
        
        # Source 1: User's history items (most recent first)
        for aid in history_aids:
            if aid not in seen:
                candidates.append(aid)
                seen.add(aid)
            if len(candidates) >= max_candidates:
                break
        
        # Source 2: Co-visitation items
        if covisit_dict and len(candidates) < max_candidates:
            for aid in history_aids[:20]:
                if aid in covisit_dict:
                    for aid2, score in covisit_dict[aid][:10]:
                        if aid2 not in seen:
                            candidates.append(aid2)
                            seen.add(aid2)
                        if len(candidates) >= max_candidates:
                            break
                if len(candidates) >= max_candidates:
                    break
    
    # Source 3: Recent popular items (fallback)
    if len(candidates) < max_candidates:
        for aid in recent_popular.get(target_type, []):
            if aid not in seen:
                candidates.append(aid)
                seen.add(aid)
            if len(candidates) >= max_candidates:
                break
    
    # Source 4: Global popular items (final fallback)
    if len(candidates) < max_candidates:
        for aid in popular_items.get(target_type, []):
            if aid not in seen:
                candidates.append(aid)
                seen.add(aid)
            if len(candidates) >= max_candidates:
                break
    
    return candidates[:max_candidates]


# ============== STEP 3: FEATURE ENGINEERING ==============

def compute_features(
    session_df: pl.DataFrame,
    candidate_aid: int,
    covisit_dict: dict,
    global_popularity: dict,
    recent_popularity: dict,
    all_train_df: pl.DataFrame
) -> dict:
    """
    Compute features for a (session, candidate) pair
    
    Features:
    1. history_click_score: Time-decayed click interaction score
    2. history_cart_score: Time-decayed cart interaction score  
    3. history_order_score: Time-decayed order interaction score
    4. last_interaction_time: Time since last interaction with this item (hours)
    5. covisit_score: Co-visitation score (proxy for W2V similarity)
    6. recent_popularity: Popularity in last N days
    7. global_popularity: Global popularity score
    8. interaction_count: Total interactions with this item in session
    9. is_in_history: Whether item appears in user history
    10. session_length: Number of events in session
    """
    features = {}
    
    # Session info
    session_aids = session_df['aid'].to_list()
    session_types = session_df['type'].to_list()  # Now strings: 'clicks', 'carts', 'orders'
    session_ts = session_df['ts'].to_list()
    max_ts = max(session_ts) if session_ts else 0
    
    # Feature: Session length
    features['session_length'] = len(session_aids)
    
    # Feature: Is in history
    features['is_in_history'] = int(candidate_aid in session_aids)
    
    # Feature: Interaction count
    features['interaction_count'] = session_aids.count(candidate_aid)
    
    # Time-decayed history scores (half-life = 12 hours)
    half_life_ms = 12 * 60 * 60 * 1000
    click_score, cart_score, order_score = 0.0, 0.0, 0.0
    last_interaction_time = float('inf')
    
    for aid, typ, ts in zip(session_aids, session_types, session_ts):
        if aid == candidate_aid:
            time_diff = max_ts - ts
            decay = 0.5 ** (time_diff / half_life_ms) if half_life_ms > 0 else 1.0
            
            if typ == 'clicks':
                click_score += decay
            elif typ == 'carts':
                cart_score += decay
            elif typ == 'orders':
                order_score += decay
            
            last_interaction_time = min(last_interaction_time, time_diff / (60 * 60 * 1000))  # hours
    
    features['history_click_score'] = click_score
    features['history_cart_score'] = cart_score
    features['history_order_score'] = order_score
    features['last_interaction_time'] = last_interaction_time if last_interaction_time != float('inf') else -1
    
    # Feature: Co-visitation score (proxy for W2V similarity)
    covisit_score = 0.0
    for aid in session_aids[-15:]:  # Use last 15 items (reduced for memory)
        if aid in covisit_dict:
            for aid2, score in covisit_dict[aid]:
                if aid2 == candidate_aid:
                    covisit_score += score
                    break
    features['covisit_score'] = covisit_score
    
    # Feature: Recent popularity
    features['recent_popularity'] = recent_popularity.get(candidate_aid, 0)
    
    # Feature: Global popularity
    features['global_popularity'] = global_popularity.get(candidate_aid, 0)
    
    return features


def build_training_data(
    val_history: pl.DataFrame,
    val_labels: dict,
    covisit_dict: dict,
    popular_items: dict,
    recent_popular: dict,
    train_df: pl.DataFrame,
    target_type: str = 'clicks',
    sample_sessions: int = SAMPLE_SESSIONS,
    phase1_candidates: dict = None  # NEW: candidates from Phase 1
):
    """
    Build training data for LightGBM
    
    For each session:
    1. Generate candidates (from Phase 1 if available)
    2. Compute features for each candidate
    3. Label: 1 if candidate in ground truth, 0 otherwise
    """
    print(f"\nBuilding training data for {target_type}...")
    
    if phase1_candidates:
        print(f"Using Phase 1 candidates for {len(phase1_candidates):,} sessions")
    
    # Compute global popularity
    global_pop = (
        train_df.group_by('aid')
        .count()
        .sort('count', descending=True)
    )
    global_popularity = dict(zip(global_pop['aid'].to_list(), global_pop['count'].to_list()))
    
    # Compute recent popularity
    max_ts = train_df['ts'].max()
    recent_df = train_df.filter(pl.col('ts') > max_ts - 3 * 24 * 60 * 60 * 1000)
    recent_pop = recent_df.group_by('aid').count()
    recent_popularity = dict(zip(recent_pop['aid'].to_list(), recent_pop['count'].to_list()))
    
    del recent_df, global_pop, recent_pop
    gc.collect()
    
    # Get sessions with ground truth
    sessions_with_labels = list(val_labels[target_type].keys())
    
    # Sample sessions
    if len(sessions_with_labels) > sample_sessions:
        np.random.seed(42)
        sessions_with_labels = np.random.choice(sessions_with_labels, sample_sessions, replace=False).tolist()
    
    print(f"Processing {len(sessions_with_labels)} sessions...")
    
    X_list = []
    y_list = []
    groups = []
    
    for i, session_id in enumerate(sessions_with_labels):
        if i % 5000 == 0:
            print(f"Progress: {i}/{len(sessions_with_labels)}")
        
        # Get session history
        session_df = val_history.filter(pl.col('session') == session_id)
        if len(session_df) == 0:
            continue
        
        # Get Phase 1 candidates for this session (if available)
        p1_cands = None
        if phase1_candidates and session_id in phase1_candidates:
            p1_cands = phase1_candidates[session_id]
        
        # Generate candidates
        candidates = generate_candidates(
            session_df, covisit_dict, popular_items, recent_popular, target_type,
            phase1_candidates=p1_cands
        )
        
        if len(candidates) == 0:
            continue
        
        # Get ground truth for this session
        ground_truth = set(val_labels[target_type].get(session_id, []))
        
        # Compute features for each candidate
        session_features = []
        session_labels = []
        
        for cand in candidates:
            feat = compute_features(
                session_df, cand, covisit_dict,
                global_popularity, recent_popularity, train_df
            )
            session_features.append(feat)
            session_labels.append(1 if cand in ground_truth else 0)
        
        if sum(session_labels) > 0:  # Only keep sessions with at least one positive
            X_list.extend(session_features)
            y_list.extend(session_labels)
            groups.append(len(session_features))
    
    print(f"Total samples: {len(X_list)}, Positives: {sum(y_list)}")
    
    # Convert to arrays
    feature_names = list(X_list[0].keys()) if X_list else []
    X = np.array([[f[k] for k in feature_names] for f in X_list], dtype=np.float32)
    y = np.array(y_list, dtype=np.int32)
    
    return X, y, groups, feature_names


# ============== STEP 4: TRAIN LIGHTGBM ==============

def train_ranker(X, y, groups, feature_names, target_type: str):
    """Train LightGBM ranker"""
    print(f"\nTraining LightGBM for {target_type}...")
    
    # Split into train/val for early stopping
    n_groups = len(groups)
    train_groups = int(n_groups * 0.8)
    
    train_size = sum(groups[:train_groups])
    
    X_train, X_val = X[:train_size], X[train_size:]
    y_train, y_val = y[:train_size], y[train_size:]
    groups_train = groups[:train_groups]
    groups_val = groups[train_groups:]
    
    print(f"Train size: {len(X_train)}, Val size: {len(X_val)}")
    
    # Create datasets
    train_data = lgb.Dataset(
        X_train, y_train, 
        group=groups_train,
        feature_name=feature_names
    )
    val_data = lgb.Dataset(
        X_val, y_val,
        group=groups_val,
        feature_name=feature_names,
        reference=train_data
    )
    
    # LightGBM parameters for ranking
    params = {
        'objective': 'lambdarank',
        'metric': 'ndcg',
        'ndcg_eval_at': [20],
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'learning_rate': 0.05,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'verbose': -1,
        'seed': 42,
        'num_threads': 4  
    }
    
    # Train
    model = lgb.train(
        params,
        train_data,
        num_boost_round=200,
        valid_sets=[train_data, val_data],
        valid_names=['train', 'valid'],
        callbacks=[
            lgb.early_stopping(stopping_rounds=20),
            lgb.log_evaluation(period=20)
        ]
    )
    
    return model


# ============== STEP 5: PLOT FEATURE IMPORTANCE ==============

def plot_feature_importance(model, feature_names, target_type: str):
    """Plot and save feature importance"""
    importance = model.feature_importance(importance_type='gain')
    
    # Sort by importance
    indices = np.argsort(importance)[::-1]
    sorted_features = [feature_names[i] for i in indices]
    sorted_importance = importance[indices]
    
    # Normalize to percentage
    sorted_importance = sorted_importance / sorted_importance.sum() * 100
    
    # Plot
    plt.figure(figsize=(10, 6))
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(sorted_features)))
    
    bars = plt.barh(range(len(sorted_features)), sorted_importance, color=colors)
    plt.yticks(range(len(sorted_features)), sorted_features)
    plt.xlabel('Feature Importance (%)')
    plt.title(f'LightGBM Feature Importance - {target_type.capitalize()}')
    plt.gca().invert_yaxis()
    
    # Add value labels
    for bar, val in zip(bars, sorted_importance):
        plt.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2, 
                f'{val:.1f}%', va='center', fontsize=9)
    
    plt.tight_layout()
    
    # Save
    output_file = f'{OUTPUT_PATH}/feature_importance_{target_type}.png'
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Feature importance saved to {output_file}")
    
    # Also print
    print(f"\n{'='*50}")
    print(f"Feature Importance for {target_type}:")
    print(f"{'='*50}")
    for feat, imp in zip(sorted_features, sorted_importance):
        print(f"{feat:25s}: {imp:6.2f}%")


# ============== STEP 6: INFERENCE & SUBMISSION ==============

def load_models():
    """Load trained LightGBM models"""
    models = {}
    for target_type in ['clicks', 'carts', 'orders']:
        model_file = f'{OUTPUT_PATH}/lgb_ranker_{target_type}.txt'
        if os.path.exists(model_file):
            models[target_type] = lgb.Booster(model_file=model_file)
            print(f"Loaded model for {target_type}")
    return models


def inference_session(
    session_df: pl.DataFrame,
    candidates: list,
    model: lgb.Booster,
    covisit_dict: dict,
    global_popularity: dict,
    recent_popularity: dict,
    feature_names: list,
    top_k: int = 20
) -> list:
    """
    Inference for a single session
    Returns: top_k aids sorted by predicted score
    """
    if len(candidates) == 0:
        return []
    
    # Compute features for each candidate
    features_list = []
    for cand in candidates:
        feat = compute_features(
            session_df, cand, covisit_dict,
            global_popularity, recent_popularity, None
        )
        features_list.append([feat[k] for k in feature_names])
    
    # Predict
    X = np.array(features_list, dtype=np.float32)
    scores = model.predict(X)
    
    # Sort by score and return top k
    sorted_indices = np.argsort(scores)[::-1]
    top_aids = [candidates[i] for i in sorted_indices[:top_k]]
    
    return top_aids


def create_submission(
    test_df: pl.DataFrame,
    models: dict,
    phase1_candidates: dict,
    covisit_dict: dict,
    popular_items: dict,
    recent_popular: dict,
    train_df: pl.DataFrame,
    output_file: str = 'submission.csv'
):
    """
    Create submission file
    
    Format:
    session_type,labels
    12899779_clicks,129004 126836 118524
    12899779_carts,129004 126836 118524
    12899779_orders,129004 126836 118524
    """
    print("\n" + "="*60)
    print("Creating Submission")
    print("="*60)
    
    # Feature names (must match training)
    feature_names = [
        'session_length', 'is_in_history', 'interaction_count',
        'history_click_score', 'history_cart_score', 'history_order_score',
        'last_interaction_time', 'covisit_score', 
        'recent_popularity', 'global_popularity'
    ]
    
    # Compute popularity dicts
    print("Computing popularity statistics...")
    global_pop = train_df.group_by('aid').len()
    global_popularity = dict(zip(global_pop['aid'].to_list(), global_pop['len'].to_list()))
    
    max_ts = train_df['ts'].max()
    recent_df = train_df.filter(pl.col('ts') > max_ts - 3 * 24 * 60 * 60 * 1000)
    recent_pop = recent_df.group_by('aid').len()
    recent_popularity = dict(zip(recent_pop['aid'].to_list(), recent_pop['len'].to_list()))
    
    del recent_df, global_pop, recent_pop
    gc.collect()
    
    # Get unique sessions
    sessions = test_df.select('session').unique()['session'].to_list()
    print(f"Processing {len(sessions):,} sessions...")
    
    # Group test data by session
    session_data = {}
    for row in test_df.group_by('session').agg([
        pl.col('aid').alias('aids'),
        pl.col('ts').alias('ts_list'),
        pl.col('type').alias('types')
    ]).iter_rows():
        session_id, aids, ts_list, types = row
        session_data[session_id] = (aids, ts_list, types)
    
    # Inference for each session and type
    results = []
    
    for i, session_id in enumerate(sessions):
        if i % 50000 == 0:
            print(f"Progress: {i:,}/{len(sessions):,}")
        
        # Get session data
        aids, ts_list, types = session_data.get(session_id, ([], [], []))
        
        # Create session DataFrame
        session_df = pl.DataFrame({
            'session': [session_id] * len(aids),
            'aid': aids,
            'ts': ts_list,
            'type': types
        })
        
        # Get candidates
        if phase1_candidates and session_id in phase1_candidates:
            candidates = phase1_candidates[session_id]
        else:
            # Fallback: use history + popular
            candidates = list(dict.fromkeys(aids[::-1]))[:50]  # Recent items
            # Add popular
            for aid in popular_items.get('clicks', [])[:50]:
                if aid not in candidates:
                    candidates.append(aid)
        
        # Inference for each type
        for target_type in ['clicks', 'carts', 'orders']:
            if target_type in models:
                top_aids = inference_session(
                    session_df, candidates, models[target_type],
                    covisit_dict, global_popularity, recent_popularity,
                    feature_names, top_k=20
                )
            else:
                # Fallback: just use candidates
                top_aids = candidates[:20]
            
            # Format: session_type, labels
            session_type = f"{session_id}_{target_type}"
            labels = " ".join(map(str, top_aids))
            results.append({'session_type': session_type, 'labels': labels})
    
    # Create submission DataFrame
    submission_df = pl.DataFrame(results)
    
    # Save
    submission_df.write_csv(output_file)
    print(f"\n✅ Submission saved to {output_file}")
    print(f"   Total rows: {len(submission_df):,}")
    
    # Show sample
    print("\nSample submission:")
    print(submission_df.head(6))
    
    return submission_df


# ============== MAIN PIPELINE ==============

def main(target_types=None, quick_test=False, use_phase1=True, create_sub=False, inference_only=False):
    """
    Main pipeline for Phase 2: LightGBM reranker
    
    Args:
        target_types: List of types to train ['clicks', 'carts', 'orders'] or None for all
        quick_test: If True, use smaller sample for quick testing
        use_phase1: If True, try to load candidates from Phase 1
        create_sub: If True, create submission file after training
        inference_only: If True, skip training and only create submission
    """
    print("="*60)
    print("OTTO - Phase 2: LightGBM Reranker")
    print("="*60)
    
    if target_types is None:
        target_types = ['clicks', 'carts', 'orders']
    
    sample_sessions = 5000 if quick_test else SAMPLE_SESSIONS
    
    # Step 0: Try to load Phase 1 candidates
    phase1_candidates = None
    phase1_covisit = None
    
    if use_phase1 and USE_PHASE1_CANDIDATES:
        print("\n[Step 0] Loading Phase 1 candidates...")
        phase1_candidates, phase1_covisit = load_phase1_candidates()
        
        if phase1_candidates is None:
            print("⚠️  Phase 1 candidates not found. Run 'python get_hist_pop_candidates.py' first.")
            print("    Falling back to generating candidates on-the-fly.")
    
    # Step 1: Load data
    print("\n[Step 1] Loading data...")
    train_lf, test_lf = load_data_lazy()
    
    # Load test data for submission
    test_df = test_lf.collect()
    test_df = reduce_mem_usage(test_df)
    
    # If inference only, skip training
    if inference_only:
        print("\n[Inference Only Mode]")
        models = load_models()
        
        if not models:
            print("❌ No trained models found. Run training first.")
            return None
        
        # Load train data for popularity
        train_df = train_lf.collect()
        train_df = reduce_mem_usage(train_df)
        
        # Get popular items
        popular_items = get_popular_items(train_df)
        recent_popular = get_recent_popular_items(train_df, days=3)
        covisit_dict = phase1_covisit if phase1_covisit else {}
        
        # Create submission
        create_submission(
            test_df, models, phase1_candidates, covisit_dict,
            popular_items, recent_popular, train_df,
            output_file='submission.csv'
        )
        return models
    
    # Step 2: Create validation split
    print("\n[Step 2] Creating validation split...")
    train_df, val_history, val_labels = create_validation_split(train_lf, split_days=7)
    
    del train_lf, test_lf
    gc.collect()
    
    # Step 3: Build/load co-visitation matrix
    print("\n[Step 3] Building/loading co-visitation matrix...")
    if phase1_covisit is not None:
        print("Using co-visitation matrix from Phase 1")
        covisit_dict = phase1_covisit
    else:
        covisit_dict = build_covisit_dict(train_df)
    
    # Step 4: Get popular items
    print("\n[Step 4] Computing popular items...")
    popular_items = get_popular_items(train_df)
    recent_popular = get_recent_popular_items(train_df, days=3)
    
    # Step 5: Train models for each type
    models = {}
    
    for target_type in target_types:
        print(f"\n{'='*60}")
        print(f"Processing: {target_type.upper()}")
        print(f"{'='*60}")
        
        # Build training data
        X, y, groups, feature_names = build_training_data(
            val_history, val_labels, covisit_dict,
            popular_items, recent_popular, train_df,
            target_type=target_type,
            sample_sessions=sample_sessions,
            phase1_candidates=phase1_candidates
        )
        
        if len(X) == 0:
            print(f"No training data for {target_type}, skipping...")
            continue
        
        # Train model
        model = train_ranker(X, y, groups, feature_names, target_type)
        models[target_type] = model
        
        # Plot feature importance
        plot_feature_importance(model, feature_names, target_type)
        
        # Save model
        model.save_model(f'{OUTPUT_PATH}/lgb_ranker_{target_type}.txt')
        
        # Clean up
        del X, y, groups
        gc.collect()
    
    print("\n" + "="*60)
    print("DONE! Models and feature importance plots saved to ./output/")
    print("="*60)
    
    # Step 6: Create submission if requested
    if create_sub:
        # Reload full train for popularity stats
        train_full = pl.scan_parquet(f'{DATA_PATH}/train.parquet').collect()
        train_full = reduce_mem_usage(train_full)
        
        create_submission(
            test_df, models, phase1_candidates, covisit_dict,
            popular_items, recent_popular, train_full,
            output_file='submission.csv'
        )
    
    return models


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', action='store_true', help='Quick test with smaller sample')
    parser.add_argument('--type', type=str, default=None, help='Train only specific type: clicks, carts, or orders')
    parser.add_argument('--no-phase1', action='store_true', help='Do not use Phase 1 candidates')
    parser.add_argument('--submit', action='store_true', help='Create submission file after training')
    parser.add_argument('--inference', action='store_true', help='Inference only (skip training)')
    args = parser.parse_args()
    
    target_types = [args.type] if args.type else None
    main(
        target_types=target_types, 
        quick_test=args.quick, 
        use_phase1=not args.no_phase1,
        create_sub=args.submit,
        inference_only=args.inference
    )

