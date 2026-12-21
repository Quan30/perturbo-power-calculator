#!/usr/bin/env python
"""Gene models for the locus view (genome-browser style): gene body, strand and collapsed exons.

For every gene of the Gasperini pair table, read its Ensembl GRCh37 annotation (release 75, the build of the
Gasperini coordinates) and write one row per gene: chromosome, start, end, strand, TSS, and the union of its exons
(all transcripts collapsed, as a browser's collapsed view draws them).

    export_gene_models.py --gtf Homo_sapiens.GRCh37.75.gtf.gz --pairs GSE120861_..._pair_table.at_scale.txt.gz --out artifacts
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

GTF_COLUMNS = ["chrom", "source", "feature", "start", "end", "score", "strand", "frame", "attributes"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def merge_intervals(starts: np.ndarray, ends: np.ndarray) -> tuple[list[int], list[int]]:
    order = np.argsort(starts)
    out_s, out_e = [], []
    for s, e in zip(starts[order], ends[order]):
        if out_e and s <= out_e[-1] + 1:
            out_e[-1] = max(out_e[-1], int(e))
        else:
            out_s.append(int(s))
            out_e.append(int(e))
    return out_s, out_e


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gtf", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    pairs = pd.read_csv(args.pairs, sep="\t", usecols=["ENSG.targetgene", "targetgene_short_name", "chr.targetgene",
                                                      "start.targetgene", "strand.targetgene"])
    wanted = pairs.drop_duplicates("ENSG.targetgene").set_index("ENSG.targetgene")
    gtf = pd.read_csv(args.gtf, sep="\t", comment="#", header=None, names=GTF_COLUMNS, dtype={"chrom": str},
                      usecols=["chrom", "feature", "start", "end", "strand", "attributes"])
    gtf = gtf.loc[gtf["feature"].isin(["gene", "exon"])]
    gtf["gene_id"] = gtf["attributes"].str.extract(r'gene_id "([^"]+)"', expand=False)
    gtf = gtf.loc[gtf["gene_id"].isin(wanted.index)]
    gtf["gene_name"] = gtf["attributes"].str.extract(r'gene_name "([^"]+)"', expand=False)
    gtf["gene_biotype"] = gtf["attributes"].str.extract(r'gene_biotype "([^"]+)"', expand=False)
    rows = []
    for gene_id, g in gtf.groupby("gene_id", sort=False):
        exons = g.loc[g["feature"].eq("exon")]
        body = g.loc[g["feature"].eq("gene")]
        start = int(body["start"].min() if len(body) else exons["start"].min())
        end = int(body["end"].max() if len(body) else exons["end"].max())
        ex_s, ex_e = merge_intervals(exons["start"].to_numpy(), exons["end"].to_numpy()) if len(exons) else ([], [])
        strand = str(g["strand"].iloc[0])
        pair = wanted.loc[gene_id]
        rows.append({"gene": gene_id, "gene_symbol": str(pair["targetgene_short_name"]),
                     "annotation_name": str(g["gene_name"].iloc[0]), "biotype": str(g["gene_biotype"].iloc[0]),
                     "chrom": "chr" + str(g["chrom"].iloc[0]).removeprefix("chr"), "start": start, "end": end,
                     "strand": strand, "tss": start if strand == "+" else end,
                     "pair_table_tss": int(pair["start.targetgene"]), "exon_starts": ex_s, "exon_ends": ex_e})
    out = pd.DataFrame(rows)
    missing = sorted(set(wanted.index) - set(out["gene"]))
    args.out.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out / "gasperini_gene_models.parquet", index=False)
    tss_diff = (out["tss"] - out["pair_table_tss"]).abs()
    meta = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "gtf": args.gtf.name, "gtf_sha256": sha256(args.gtf), "pairs": args.pairs.name,
            "genome_build": "GRCh37 (Ensembl release 75)", "genes_in_pair_table": int(len(wanted)),
            "genes_written": int(len(out)), "genes_missing_in_gtf": len(missing),
            "tss_matches_pair_table": int((tss_diff <= 1).sum()),
            "definition": "start/end = Ensembl gene span; exons = union over all transcripts; tss = 5' end of the gene "
                          "span; pair_table_tss = the TSS used for distances in the Gasperini pair table"}
    (args.out / "gasperini_gene_models.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))
    print(out.loc[out["gene_symbol"].isin(["PPP2R5A", "NENF", "TMEM206", "DTL"])].drop(columns=["exon_starts", "exon_ends"]).to_string())


if __name__ == "__main__":
    main()
