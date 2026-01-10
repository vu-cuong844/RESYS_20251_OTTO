"""
OTTO Recommendation System - Full Pipeline Runner
==================================================
Chạy toàn bộ pipeline từ candidate generation đến submission.

Usage:
    python run_pipeline.py              # Full pipeline
    python run_pipeline.py --quick      # Quick test mode
    python run_pipeline.py --skip-w2v   # Bỏ qua Word2Vec (nhanh hơn)
    python run_pipeline.py --inference  # Chỉ inference (dùng model có sẵn)
"""

import subprocess
import sys
import os
import argparse
from datetime import datetime

def run_command(cmd: str, description: str) -> bool:
    """Run a command and return success status"""
    print("\n" + "="*70)
    print(f"🔄 {description}")
    print("="*70)
    print(f"Command: {cmd}\n")
    
    start_time = datetime.now()
    result = subprocess.run(cmd, shell=True)
    elapsed = datetime.now() - start_time
    
    if result.returncode == 0:
        print(f"\n✅ {description} - Completed in {elapsed}")
        return True
    else:
        print(f"\n❌ {description} - Failed (exit code: {result.returncode})")
        return False


def main():
    parser = argparse.ArgumentParser(description='OTTO Recommendation Pipeline')
    parser.add_argument('--quick', action='store_true', help='Quick test mode')
    parser.add_argument('--skip-w2v', action='store_true', help='Skip Word2Vec (faster)')
    parser.add_argument('--inference', action='store_true', help='Inference only (use existing models)')
    args = parser.parse_args()
    
    print("="*70)
    print("🚀 OTTO RECOMMENDATION SYSTEM PIPELINE")
    print("="*70)
    print(f"Mode: {'Quick Test' if args.quick else 'Full'}")
    print(f"Word2Vec: {'Skipped' if args.skip_w2v else 'Enabled'}")
    print(f"Inference Only: {args.inference}")
    print("="*70)
    
    # Set environment for M1 Mac
    env_cmd = 'export DYLD_LIBRARY_PATH="/opt/homebrew/opt/libomp/lib:$DYLD_LIBRARY_PATH"'
    
    # Track timing
    pipeline_start = datetime.now()
    
    if args.inference:
        # ============== INFERENCE ONLY ==============
        cmd = f'{env_cmd} && python rerank.py --inference'
        if not run_command(cmd, "Phase 2: Inference & Create Submission"):
            sys.exit(1)
    else:
        # ============== PHASE 1: CANDIDATE GENERATION ==============
        print("\n" + "#"*70)
        print("#" + " "*20 + "PHASE 1: CANDIDATE GENERATION" + " "*17 + "#")
        print("#"*70)
        
        # Step 1.1: History + Popular + Co-visitation
        cmd = f'{env_cmd} && python get_hist_pop_candidates.py'
        if not run_command(cmd, "Phase 1.1: History + Popular + Co-visitation Candidates"):
            print("⚠️  Phase 1.1 failed, but continuing...")
        
        # Step 1.2: Word2Vec (optional)
        if not args.skip_w2v:
            quick_flag = ' --quick' if args.quick else ''
            cmd = f'{env_cmd} && python w2v_cand.py{quick_flag}'
            if not run_command(cmd, "Phase 1.2: Word2Vec Candidates"):
                print("⚠️  Word2Vec failed, continuing without it...")
        
        # ============== PHASE 2: RERANKING ==============
        print("\n" + "#"*70)
        print("#" + " "*20 + "PHASE 2: LIGHTGBM RERANKING" + " "*20 + "#")
        print("#"*70)
        
        quick_flag = ' --quick' if args.quick else ''
        cmd = f'{env_cmd} && python rerank.py{quick_flag} --submit'
        if not run_command(cmd, "Phase 2: Train LightGBM & Create Submission"):
            sys.exit(1)
    
    # ============== SUMMARY ==============
    pipeline_elapsed = datetime.now() - pipeline_start
    
    print("\n" + "="*70)
    print("🎉 PIPELINE COMPLETED!")
    print("="*70)
    print(f"Total time: {pipeline_elapsed}")
    print("\nOutputs:")
    
    outputs = [
        ("candidates/candidates_phase1.parquet", "Phase 1 candidates"),
        ("output/lgb_ranker_clicks.txt", "LightGBM model (clicks)"),
        ("output/lgb_ranker_carts.txt", "LightGBM model (carts)"),
        ("output/lgb_ranker_orders.txt", "LightGBM model (orders)"),
        ("output/feature_importance_clicks.png", "Feature importance (clicks)"),
        ("output/feature_importance_carts.png", "Feature importance (carts)"),
        ("output/feature_importance_orders.png", "Feature importance (orders)"),
        ("submission.csv", "📤 SUBMISSION FILE"),
    ]
    
    for path, desc in outputs:
        status = "✅" if os.path.exists(path) else "❌"
        print(f"  {status} {path} - {desc}")
    
    print("\n" + "="*70)
    print("📤 Submit 'submission.csv' to Kaggle!")
    print("="*70)


if __name__ == "__main__":
    main()

