"""Export a deterministic sample of the local Gold table for databricks/04_parity_check.py.

Run on your own machine, where `home-credit run` already produced the Gold parquet:

    python databricks/export_reference.py artifacts/competition/data/gold.parquet \
        gold_reference_sample.parquet --modulus 20
"""

import argparse

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source")
    parser.add_argument("destination")
    parser.add_argument("--modulus", type=int, default=20)
    args = parser.parse_args()
    if args.modulus <= 0:
        parser.error("--modulus must be positive")
    gold = pd.read_parquet(args.source)
    sample = gold[gold.case_id % args.modulus == 0]
    sample.to_parquet(
        args.destination, index=False, coerce_timestamps="us", allow_truncated_timestamps=True
    )
    print(f"wrote {len(sample):,} of {len(gold):,} rows, {gold.shape[1]} columns")


if __name__ == "__main__":
    main()
