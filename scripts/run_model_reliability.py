"""Run the Phase 10 model reliability audit on generated temporal splits."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import pandas as pd
from recoverytwin.evaluation.model_reliability import run_reliability_audit, write_report

def main():
    root=Path("data/processed/debug")
    paths=[root/"train.parquet",root/"validation.parquet",root/"test.parquet"]
    missing=[str(p) for p in paths if not p.exists()]
    if missing: raise SystemExit(f"Missing temporal split files: {missing}. Run scripts/generate_dataset.py first.")
    report=run_reliability_audit(*(pd.read_parquet(p) for p in paths),bootstrap_replicates=100,seed=42)
    write_report(report)
    print(f"Selected by validation Brier: {report['selected_model_by_validation']}")
    print(f"Training bootstrap refits: {report['metadata']['bootstrap_replicates_completed']}")
    print("Reliability report written to reports/phase10/")

if __name__=="__main__": main()
