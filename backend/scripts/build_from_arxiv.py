"""Build data/papers.json from the Kaggle arXiv metadata snapshot.

Download `arxiv-metadata-oai-snapshot.json` (one JSON object per line) from the
"arXiv Dataset" on Kaggle, then for example:

    python scripts/build_from_arxiv.py --snapshot /path/to/arxiv-metadata-oai-snapshot.json \
        --category cs.LG --limit 20000
"""
import argparse
import json
from pathlib import Path

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--category", default="cs.LG", help="keep papers whose categories include this")
    parser.add_argument("--limit", type=int, default=20000)
    args = parser.parse_args()

    papers = []
    with args.snapshot.open() as f:
        for line in f:
            row = json.loads(line)
            if args.category in row.get("categories", "").split():
                papers.append({"id": row["id"], "title": " ".join(row["title"].split()),
                               "abstract": " ".join(row["abstract"].split()), "categories": row["categories"]})
                if len(papers) >= args.limit:
                    break
    out = Path(__file__).resolve().parents[1] / "data" / "papers.json"
    out.write_text(json.dumps(papers))
    print(f"Wrote {len(papers):,} papers to {out}")
