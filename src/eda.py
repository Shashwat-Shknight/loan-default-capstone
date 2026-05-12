"""EDA helper.

Creates plots and a short JSON summary for the report.

Example:
  python -m src.eda --data data/raw/Loan_Default.csv --target Status --out reports
"""

import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--target', required=True)
    ap.add_argument('--out', default='reports')
    args = ap.parse_args()

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data).drop_duplicates()

    summary = {
        'shape': df.shape,
        'missing_top20': df.isna().sum().sort_values(ascending=False).head(20).to_dict(),
        'target_counts': df[args.target].value_counts(dropna=False).to_dict(),
        'dtypes': df.dtypes.astype(str).value_counts().to_dict(),
    }
    (outdir / 'eda_summary.json').write_text(json.dumps(summary, indent=2))

    plt.figure()
    df[args.target].value_counts(dropna=False).plot(kind='bar')
    plt.title('Target distribution')
    plt.xlabel(args.target)
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(outdir / 'target_distribution.png')
    plt.close()

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    num_cols = [c for c in num_cols if c != args.target]
    for c in num_cols[:10]:
        plt.figure()
        sns.histplot(df[c].dropna(), bins=40)
        plt.title(f'Distribution: {c}')
        plt.tight_layout()
        plt.savefig(outdir / f'dist_{c}.png')
        plt.close()

    if len(num_cols) >= 2:
        corr = df[num_cols[:20]].corr(numeric_only=True)
        plt.figure(figsize=(10, 8))
        sns.heatmap(corr, cmap='viridis')
        plt.title('Correlation heatmap (first 20 numeric features)')
        plt.tight_layout()
        plt.savefig(outdir / 'correlation_heatmap.png')
        plt.close()


if __name__ == '__main__':
    main()
