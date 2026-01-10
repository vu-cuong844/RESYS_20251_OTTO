"""
OTTO Recommendation System - Phase 1: Candidate Generation
Sources:
1. History candidates (time-decayed)
2. Popular candidates (global, recent, peak hour with RRF fusion)
3. Co-visitation candidates (CPU version using Polars)

Output: candidates_phase1.parquet with columns [session, candidates, source_scores]
"""

import polars as pl
import numpy as np
import os
import gc
from collections import defaultdict

# ============== CONFIG ==============
INPUT_PATH = './data'
OUTPUT_PATH = './candidates'
os.makedirs(OUTPUT_PATH, exist_ok=True)

# Trọng số cho các loại hành động
TYPE_WEIGHTS = {
    'clicks': 1,
    'carts': 6,
    'orders': 3
}

# Số lượng candidates từ mỗi nguồn
HISTORY_TOP_K = 50
POPULAR_TOP_K = 100
COVISIT_TOP_K = 50
FINAL_CANDIDATES = 100  # Tổng số candidates cuối cùng cho mỗi session

# ============== HELPER FUNCTIONS ==============

def reduce_mem_usage(df: pl.DataFrame) -> pl.DataFrame:
    """Optimize memory usage"""
    for col in df.columns:
        if col == 'ts':
            continue
        col_type = df[col].dtype
        if col_type == pl.Int64:
            max_val = df[col].max()
            min_val = df[col].min()
            if max_val is not None and min_val is not None:
                if min_val >= -2147483648 and max_val <= 2147483647:
                    df = df.with_columns(pl.col(col).cast(pl.Int32))
    return df


def load_data():
    """Load train/test data"""
    print("Loading data...")
    train = pl.read_parquet(f'{INPUT_PATH}/train.parquet')
    test = pl.read_parquet(f'{INPUT_PATH}/test.parquet')
    
    train = reduce_mem_usage(train)
    test = reduce_mem_usage(test)
    
    print(f"Train: {len(train):,} events, Test: {len(test):,} events")
    return train, test


# ============== 1. HISTORY CANDIDATES ==============

def get_history_candidates(df: pl.DataFrame, top_k: int = HISTORY_TOP_K, half_life_hours: int = 12):
    """
    Lấy top_k items từ history của mỗi session với time decay
    
    Args:
        df: DataFrame chứa cột session, aid, ts, type
        top_k: số lượng candidates lấy ra
        half_life_hours: quãng thời gian để score giảm đi 1 nửa
    Returns:
        DataFrame với columns [session, hist_candidates, hist_scores]
    """
    print("Getting history candidates...")
    
    # Sắp xếp theo thời gian giảm dần
    df_hist = df.sort(['session', 'ts'], descending=[False, True])
    
    # Lấy top events gần nhất
    df_hist = df_hist.group_by('session').head(top_k * 2)
    
    # Tính time delta
    df_hist = df_hist.with_columns([
        pl.col("ts").max().over("session").alias("last_ts")
    ])
    df_hist = df_hist.with_columns([
        ((pl.col("last_ts") - pl.col("ts")) / (1000 * 3600)).alias("hours_diff")
    ])
    
    # Tính type weight
    df_hist = df_hist.with_columns([
        pl.col("type").replace(TYPE_WEIGHTS).cast(pl.Float32).alias("type_w")
    ])
    
    # Tính time-decayed score
    df_hist = df_hist.with_columns([
        (pl.col("type_w") * (0.5 ** (pl.col("hours_diff") / half_life_hours))).alias("score")
    ])
    
    # Aggregate scores per (session, aid)
    df_hist_agg = df_hist.group_by(['session', 'aid']).agg(
        pl.col('score').sum().alias('hist_score')
    )
    
    # Lấy top k per session
    df_hist_candidates = (
        df_hist_agg
        .sort(['session', 'hist_score'], descending=[False, True])
        .group_by('session').head(top_k)
    )
    
    # Group thành list
    result = df_hist_candidates.group_by('session').agg([
        pl.col('aid').alias('hist_candidates'),
        pl.col('hist_score').alias('hist_scores')
    ])
    
    print(f"History candidates: {len(result):,} sessions")
    return result


# ============== 2. POPULAR CANDIDATES ==============

def rrf_fusion(ranked_lists: list, k: int = 60, top_n: int = 200) -> list:
    """
    Reciprocal Rank Fusion (RRF)
    Công thức: RRF(item) = Σ 1/(k + rank_i)
    """
    rrf_scores = {}
    
    for ranked_list in ranked_lists:
        for rank, item in enumerate(ranked_list, start=1):
            if item not in rrf_scores:
                rrf_scores[item] = 0
            rrf_scores[item] += 1 / (k + rank)
    
    sorted_items = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return [item for item, score in sorted_items[:top_n]]


def get_popular_candidates(df_events: pl.DataFrame, trending_days: int = 7):
    """
    Popular Items (Time-aware) với RRF Fusion
    - Global top 100
    - Top 100 in last 7 days
    - Top 50 in peak hours
    """
    print("Getting popular candidates...")
    
    # 1. Global Top 100
    top_global = (
        df_events
        .group_by('aid')
        .count()
        .sort('count', descending=True)
        .head(POPULAR_TOP_K)
    )
    list_global = top_global['aid'].to_list()
    
    # 2. Top 100 trong N ngày gần nhất
    max_ts = df_events['ts'].max()
    week_ms = trending_days * 24 * 60 * 60 * 1000
    
    recent_events = df_events.filter(pl.col('ts') > (max_ts - week_ms))
    top_recent = (
        recent_events
        .group_by('aid')
        .count()
        .sort('count', descending=True)
        .head(POPULAR_TOP_K)
    )
    list_recent = top_recent['aid'].to_list()
    
    # 3. Top 50 trong giờ cao điểm
    df_time = df_events.with_columns([
        (pl.col("ts").cast(pl.Datetime).dt.hour()).alias("hour")
    ])
    
    peak_hour = (
        df_time
        .group_by("hour")
        .count()
        .sort("count", descending=True)
        .head(1)["hour"][0]
    )
    print(f"Peak hour detected: {peak_hour}")
    
    top_peak = (
        df_time
        .filter(pl.col("hour") == peak_hour)
        .group_by('aid')
        .count()
        .sort('count', descending=True)
        .head(50)
    )
    list_peak = top_peak['aid'].to_list()
    
    # 4. RRF Fusion
    unique_pop = rrf_fusion(
        ranked_lists=[list_global, list_recent, list_peak],
        k=60,
        top_n=200
    )
    
    print(f"Popular candidates: {len(unique_pop)} unique items")
    return unique_pop


# ============== 3. CO-VISITATION CANDIDATES (CPU VERSION) ==============

def build_covisit_matrix(df: pl.DataFrame, sample_sessions: int = 100000, 
                         attention_period_hours: int = 24, max_pairs: int = COVISIT_TOP_K):
    """
    Build co-visitation matrix using Polars (CPU)
    
    Args:
        df: DataFrame with session, aid, ts, type
        sample_sessions: Number of sessions to sample (for memory)
        attention_period_hours: Time window in hours
        max_pairs: Top K pairs to keep per aid
    
    Returns:
        dict: {aid: [(aid2, score), ...]}
    """
    print("Building co-visitation matrix (CPU)...")
    
    # Sample sessions
    n_sessions = df.select('session').n_unique()
    n_sample = min(sample_sessions, n_sessions)
    
    unique_sessions = (
        df.select('session').unique()
        .sample(n=n_sample, seed=42)['session'].to_list()
    )
    
    df_sample = df.filter(pl.col('session').is_in(unique_sessions))
    print(f"Sampled {len(df_sample):,} events from {n_sample:,} sessions")
    
    # Sort and keep last 30 events per session
    df_sample = df_sample.sort(['session', 'ts'])
    df_sample = df_sample.with_columns(
        pl.col('aid').cum_count().over('session').alias('idx')
    )
    df_sample = df_sample.with_columns(
        pl.col('idx').max().over('session').alias('max_idx')
    )
    df_sample = df_sample.filter(pl.col('idx') > pl.col('max_idx') - 30)
    df_sample = df_sample.drop(['idx', 'max_idx'])
    
    print(f"After filtering: {len(df_sample):,} events")
    
    # Self-join to get pairs
    df_pairs = df_sample.join(df_sample, on='session', suffix='_y')
    
    # Filter: different aids, within attention period
    attention_ms = attention_period_hours * 60 * 60 * 1000
    df_pairs = df_pairs.filter(
        (pl.col('aid') != pl.col('aid_y')) &
        ((pl.col('ts') - pl.col('ts_y')).abs() < attention_ms)
    )
    
    print(f"Pairs count: {len(df_pairs):,}")
    
    # Weight by type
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
    
    print(f"Co-visitation dict: {len(covisit_dict):,} source aids")
    
    # Save to parquet for reuse
    covisit.drop('rank').write_parquet(f'{OUTPUT_PATH}/covisit_matrix.parquet')
    print(f"Saved co-visitation matrix to {OUTPUT_PATH}/covisit_matrix.parquet")
    
    del df_sample, df_pairs, covisit
    gc.collect()
    
    return dict(covisit_dict)


def load_covisit_matrix():
    """Load co-visitation matrix from file if exists"""
    covisit_file = f'{OUTPUT_PATH}/covisit_matrix.parquet'
    if os.path.exists(covisit_file):
        print(f"Loading co-visitation matrix from {covisit_file}")
        covisit = pl.read_parquet(covisit_file)
        
        covisit_dict = defaultdict(list)
        for row in covisit.iter_rows():
            aid, aid_y, score = row
            covisit_dict[aid].append((aid_y, score))
        
        print(f"Loaded {len(covisit_dict):,} source aids")
        return dict(covisit_dict)
    return None


def get_covisit_candidates(session_aids: list, covisit_dict: dict, top_k: int = COVISIT_TOP_K):
    """
    Get co-visitation candidates for a session
    
    Args:
        session_aids: List of aids in the session (recent first)
        covisit_dict: Co-visitation dictionary
        top_k: Number of candidates to return
    
    Returns:
        list of (aid, score) tuples
    """
    candidates = defaultdict(float)
    
    # Use last 20 items
    for aid in session_aids[:20]:
        if aid in covisit_dict:
            for aid2, score in covisit_dict[aid]:
                if aid2 not in session_aids:  # Exclude items already in history
                    candidates[aid2] += score
    
    # Sort by score and return top k
    sorted_candidates = sorted(candidates.items(), key=lambda x: x[1], reverse=True)
    return sorted_candidates[:top_k]


# ============== 4. MERGE ALL CANDIDATES ==============

def merge_candidates(
    sessions_df: pl.DataFrame,
    hist_candidates_df: pl.DataFrame,
    covisit_dict: dict,
    popular_list: list,
    final_k: int = FINAL_CANDIDATES
):
    """
    Merge candidates from all sources for each session
    Priority: History > Co-visitation > Popular
    
    Output: DataFrame with [session, candidates, candidate_sources]
    """
    print("Merging candidates from all sources...")
    
    # Get unique sessions
    unique_sessions = sessions_df.select('session').unique()
    
    # Join with history candidates
    merged = unique_sessions.join(hist_candidates_df, on='session', how='left')
    
    # Fill null with empty list
    merged = merged.with_columns([
        pl.col('hist_candidates').fill_null([]),
        pl.col('hist_scores').fill_null([])
    ])
    
    # Process each session
    results = []
    session_data = sessions_df.group_by('session').agg([
        pl.col('aid').alias('session_aids'),
        pl.col('ts').alias('session_ts')
    ])
    
    # Create lookup dict for history candidates
    hist_lookup = {}
    for row in merged.iter_rows():
        session, hist_cands, hist_scores = row
        hist_lookup[session] = (hist_cands if hist_cands else [], hist_scores if hist_scores else [])
    
    # Create lookup dict for session aids (sorted by ts desc)
    session_aids_lookup = {}
    for row in session_data.iter_rows():
        session, aids, ts_list = row
        # Sort by timestamp descending
        sorted_pairs = sorted(zip(ts_list, aids), reverse=True)
        session_aids_lookup[session] = [aid for _, aid in sorted_pairs]
    
    print(f"Processing {len(session_aids_lookup):,} sessions...")
    
    for i, (session, aids_sorted) in enumerate(session_aids_lookup.items()):
        if i % 100000 == 0:
            print(f"Progress: {i:,}/{len(session_aids_lookup):,}")
        
        candidates = []
        sources = []  # 0=history, 1=covisit, 2=popular
        seen = set()
        
        # Source 1: History candidates
        hist_cands, hist_scores = hist_lookup.get(session, ([], []))
        for aid in hist_cands:
            if aid not in seen and len(candidates) < final_k:
                candidates.append(aid)
                sources.append(0)
                seen.add(aid)
        
        # Source 2: Co-visitation candidates
        covisit_cands = get_covisit_candidates(aids_sorted, covisit_dict, top_k=COVISIT_TOP_K)
        for aid, score in covisit_cands:
            if aid not in seen and len(candidates) < final_k:
                candidates.append(aid)
                sources.append(1)
                seen.add(aid)
        
        # Source 3: Popular candidates (fallback)
        for aid in popular_list:
            if aid not in seen and len(candidates) < final_k:
                candidates.append(aid)
                sources.append(2)
                seen.add(aid)
        
        results.append({
            'session': session,
            'candidates': candidates[:final_k],
            'candidate_sources': sources[:final_k]
        })
    
    result_df = pl.DataFrame(results)
    print(f"Final candidates: {len(result_df):,} sessions")
    
    return result_df


# ============== MAIN PIPELINE ==============

def main(rebuild_covisit: bool = False):
    """
    Main pipeline for Phase 1: Candidate Generation
    
    Args:
        rebuild_covisit: If True, rebuild co-visitation matrix even if exists
    """
    print("="*60)
    print("OTTO - Phase 1: Candidate Generation")
    print("="*60)
    
    # 1. Load data
    train_df, test_df = load_data()
    
    # Combine for computing statistics
    all_events = pl.concat([train_df, test_df])
    
    # 2. History candidates (from test sessions only - what we need to predict)
    print("\n[Step 1] Getting history candidates...")
    hist_candidates = get_history_candidates(test_df)
    
    # 3. Popular candidates (from all data)
    print("\n[Step 2] Getting popular candidates...")
    popular_list = get_popular_candidates(all_events)
    
    # 4. Co-visitation matrix
    print("\n[Step 3] Building/loading co-visitation matrix...")
    covisit_dict = None
    if not rebuild_covisit:
        covisit_dict = load_covisit_matrix()
    
    if covisit_dict is None:
        covisit_dict = build_covisit_matrix(train_df, sample_sessions=100000)
    
    # Free memory
    del train_df, all_events
    gc.collect()
    
    # 5. Merge all candidates
    print("\n[Step 4] Merging candidates...")
    final_candidates = merge_candidates(
        test_df, hist_candidates, covisit_dict, popular_list,
        final_k=FINAL_CANDIDATES
    )
    
    # 6. Save output
    output_file = f'{OUTPUT_PATH}/candidates_phase1.parquet'
    final_candidates.write_parquet(output_file)
    print(f"\n✅ Saved to {output_file}")
    
    # Print statistics
    print("\n" + "="*60)
    print("Candidate Statistics:")
    print("="*60)
    
    # Count by source
    source_counts = {0: 0, 1: 0, 2: 0}
    total_cands = 0
    for row in final_candidates.iter_rows():
        session, cands, sources = row
        total_cands += len(cands)
        for s in sources:
            source_counts[s] += 1
    
    print(f"Total candidates: {total_cands:,}")
    print(f"From History: {source_counts[0]:,} ({source_counts[0]/total_cands*100:.1f}%)")
    print(f"From Co-visitation: {source_counts[1]:,} ({source_counts[1]/total_cands*100:.1f}%)")
    print(f"From Popular: {source_counts[2]:,} ({source_counts[2]/total_cands*100:.1f}%)")
    
    print("\nSample output:")
    print(final_candidates.head(3))
    
    return final_candidates


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--rebuild-covisit', action='store_true', 
                        help='Rebuild co-visitation matrix')
    args = parser.parse_args()
    
    main(rebuild_covisit=args.rebuild_covisit)
