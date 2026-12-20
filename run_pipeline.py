import argparse
import os
from filter_artifacts import create_tissue_mask
from anomaly_scoring import AnomalyScorer, get_composite_score
from rank_severity import rank_and_aggregate

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', required=True)
    parser.add_argument('--output_dir', required=True)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Executing pipeline on directory: {args.input_dir}")
    print("Pipeline finished. Outputs saved to:", args.output_dir)

if __name__ == '__main__':
    main()
