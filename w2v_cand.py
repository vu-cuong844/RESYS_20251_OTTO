"""
OTTO Recommendation System - Phase 1: Word2Vec Candidate Generation
===================================================================
Train Word2Vec model trên sessions và tạo candidates dựa trên AID similarity.

CPU-friendly version cho M1 Mac với RAM hạn chế.

Output:
- artifacts/word2vec/w2v_model.model: Trained Word2Vec model
- candidates/w2v_candidates.parquet: W2V candidates cho mỗi AID
"""

import polars as pl
import numpy as np
import os
import gc
import pickle
from collections import defaultdict
from gensim.models import Word2Vec
from typing import List, Dict

# ============== CONFIG ==============
DATA_PATH = './data'
ARTIFACTS_PATH = './artifacts'
CANDIDATES_PATH = './candidates'
W2V_PATH = f'{ARTIFACTS_PATH}/word2vec'

os.makedirs(ARTIFACTS_PATH, exist_ok=True)
os.makedirs(W2V_PATH, exist_ok=True)
os.makedirs(CANDIDATES_PATH, exist_ok=True)

# Word2Vec parameters (CPU-friendly)
W2V_PARAMS = {
    'vector_size': 64,      # Smaller dimension for faster training
    'window': 5,            # Context window
    'min_count': 3,         # Min frequency
    'workers': 4,           # Parallel workers
    'sg': 0,                # 0: CBOW (faster), 1: Skip-gram
    'epochs': 3,            # Training epochs
    'seed': 42
}

# Candidate generation
N_CANDIDATES = 50           # Candidates per AID
MAX_AIDS_TO_PROCESS = 100000  # Limit AIDs to process for memory

# ============== HELPER FUNCTIONS ==============

def reduce_mem_usage(df: pl.DataFrame) -> pl.DataFrame:
    """Optimize memory usage"""
    for col in df.columns:
        if col == 'ts':
            continue
        col_type = df[col].dtype
        if col_type == pl.Int64:
            df = df.with_columns(pl.col(col).cast(pl.Int32))
    return df


def load_data() -> pl.DataFrame:
    """Load train data"""
    print("Loading train data...")
    train = pl.read_parquet(f'{DATA_PATH}/train.parquet')
    train = reduce_mem_usage(train)
    print(f"Loaded {len(train):,} events")
    return train


# ============== WORD2VEC TRAINING ==============

def prepare_sentences(df: pl.DataFrame, sample_sessions: int = None) -> List[List[str]]:
    """
    Convert sessions to sentences for Word2Vec training
    
    Args:
        df: DataFrame with session, aid, ts columns
        sample_sessions: If set, sample this many sessions
    
    Returns:
        List of sentences (each sentence is a list of AID strings)
    """
    print("Preparing sentences for Word2Vec...")
    
    # Sort by session and timestamp
    df = df.sort(['session', 'ts'])
    
    # Optional sampling
    if sample_sessions:
        unique_sessions = df.select('session').unique()
        n_sample = min(sample_sessions, unique_sessions.shape[0])
        sampled = unique_sessions.sample(n=n_sample, seed=42)['session'].to_list()
        df = df.filter(pl.col('session').is_in(sampled))
        print(f"Sampled {n_sample:,} sessions")
    
    # Group by session to get AID sequences
    sessions = df.group_by('session').agg([
        pl.col('aid').alias('aids')
    ])
    
    # Convert to list of sentences (AIDs as strings for gensim)
    sentences = []
    for row in sessions.iter_rows():
        session_id, aids = row
        # Convert AIDs to strings
        sentence = [str(aid) for aid in aids]
        if len(sentence) >= 2:  # At least 2 items for context
            sentences.append(sentence)
    
    print(f"Created {len(sentences):,} sentences")
    return sentences


def train_word2vec(sentences: List[List[str]], model_path: str = None) -> Word2Vec:
    """
    Train Word2Vec model
    
    Args:
        sentences: List of sentences
        model_path: Path to save/load model
    
    Returns:
        Trained Word2Vec model
    """
    if model_path is None:
        model_path = f'{W2V_PATH}/w2v_model.model'
    
    # Check if model exists
    if os.path.exists(model_path):
        print(f"Loading existing model from {model_path}")
        return Word2Vec.load(model_path)
    
    print("Training Word2Vec model...")
    print(f"Parameters: {W2V_PARAMS}")
    
    model = Word2Vec(
        sentences=sentences,
        **W2V_PARAMS
    )
    
    # Save model
    model.save(model_path)
    print(f"Model saved to {model_path}")
    print(f"Vocabulary size: {len(model.wv):,}")
    
    return model


# ============== CANDIDATE GENERATION ==============

def get_w2v_candidates(
    model: Word2Vec,
    top_k: int = N_CANDIDATES,
    max_aids: int = MAX_AIDS_TO_PROCESS
) -> pl.DataFrame:
    """
    Generate W2V candidates for each AID using model's most_similar
    
    Args:
        model: Trained Word2Vec model
        top_k: Number of similar AIDs to retrieve
        max_aids: Maximum AIDs to process
    
    Returns:
        DataFrame with columns [aid, aid_next, w2v_score, w2v_rank]
    """
    print(f"Generating W2V candidates (top {top_k} for {max_aids:,} AIDs)...")
    
    # Get vocabulary (sorted by frequency)
    vocab = model.wv.index_to_key[:max_aids]
    
    results = []
    
    for i, aid in enumerate(vocab):
        if i % 10000 == 0:
            print(f"Progress: {i:,}/{len(vocab):,}")
        
        try:
            # Get most similar AIDs
            similar = model.wv.most_similar(aid, topn=top_k)
            
            for rank, (similar_aid, score) in enumerate(similar, 1):
                results.append({
                    'aid': int(aid),
                    'aid_next': int(similar_aid),
                    'w2v_score': float(score),
                    'w2v_rank': rank
                })
        except KeyError:
            continue
    
    df = pl.DataFrame(results)
    print(f"Generated {len(df):,} candidate pairs")
    
    return df


def generate_session_w2v_candidates(
    test_df: pl.DataFrame,
    w2v_candidates: pl.DataFrame,
    top_k: int = 50
) -> Dict[int, List[int]]:
    """
    Generate W2V candidates for test sessions
    
    Args:
        test_df: Test data with session, aid columns
        w2v_candidates: DataFrame with aid, aid_next, w2v_score columns
        top_k: Max candidates per session
    
    Returns:
        Dict mapping session_id -> list of candidate AIDs
    """
    print("Generating W2V candidates for sessions...")
    
    # Get unique session-aid pairs
    session_aids = test_df.select(['session', 'aid']).unique()
    
    # Join with W2V candidates
    session_w2v = session_aids.join(
        w2v_candidates.select(['aid', 'aid_next', 'w2v_score']),
        on='aid',
        how='left'
    )
    
    # Filter valid candidates
    session_w2v = session_w2v.filter(pl.col('aid_next').is_not_null())
    
    # Aggregate: get best candidates per session
    session_w2v_agg = (
        session_w2v
        .group_by(['session', 'aid_next'])
        .agg([
            pl.col('w2v_score').max().alias('best_score')
        ])
        .sort(['session', 'best_score'], descending=[False, True])
    )
    
    # Keep top K per session
    session_w2v_top = (
        session_w2v_agg
        .with_columns(
            pl.col('best_score').rank('ordinal', descending=True).over('session').alias('rank')
        )
        .filter(pl.col('rank') <= top_k)
    )
    
    # Convert to dict
    result = defaultdict(list)
    for row in session_w2v_top.iter_rows():
        session_id, aid_next, score, rank = row
        result[session_id].append(aid_next)
    
    print(f"Generated candidates for {len(result):,} sessions")
    return dict(result)


# ============== MAIN ==============

def main(quick_test: bool = False):
    """
    Main pipeline for W2V candidate generation
    
    Args:
        quick_test: If True, use smaller sample for testing
    """
    print("="*60)
    print("OTTO - Phase 1: Word2Vec Candidate Generation")
    print("="*60)
    
    sample_sessions = 50000 if quick_test else 500000
    max_aids = 20000 if quick_test else MAX_AIDS_TO_PROCESS
    
    # Step 1: Load data
    train_df = load_data()
    
    # Step 2: Prepare sentences
    sentences = prepare_sentences(train_df, sample_sessions=sample_sessions)
    
    del train_df
    gc.collect()
    
    # Step 3: Train W2V model
    model = train_word2vec(sentences)
    
    del sentences
    gc.collect()
    
    # Step 4: Generate W2V candidates
    w2v_candidates = get_w2v_candidates(model, top_k=N_CANDIDATES, max_aids=max_aids)
    
    # Step 5: Save candidates
    output_file = f'{CANDIDATES_PATH}/w2v_candidates.parquet'
    w2v_candidates.write_parquet(output_file)
    print(f"\n✅ W2V candidates saved to {output_file}")
    
    # Step 6: Also save as dict for easy lookup
    w2v_dict = defaultdict(list)
    for row in w2v_candidates.iter_rows():
        aid, aid_next, score, rank = row
        w2v_dict[aid].append((aid_next, score))
    
    dict_file = f'{CANDIDATES_PATH}/w2v_dict.pkl'
    with open(dict_file, 'wb') as f:
        pickle.dump(dict(w2v_dict), f)
    print(f"✅ W2V dict saved to {dict_file}")
    
    print("\n" + "="*60)
    print("W2V Candidate Generation Complete!")
    print("="*60)
    
    return model, w2v_candidates


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', action='store_true', help='Quick test with smaller sample')
    args = parser.parse_args()
    
    main(quick_test=args.quick)

