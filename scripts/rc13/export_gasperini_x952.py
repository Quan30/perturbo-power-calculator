#!/usr/bin/env python3
"""Export the two GATA1-enhancer guide groups (chrX.952) from the Gasperini PerTurbo rc13 fit (Jiaqi, 2 Dec 2026).

Every gene tested for the two guide groups, with posterior_mean, posterior_scale, p_value and q_global (BH over every test
of the screen). Used by Figure 5h-i and the gene-set page of the app (observed calls of the GATA1 enhancer, and the
background call rate of the gene-set test).

    export_gasperini_x952.py <Gasperini fitted.h5mu> --out artifacts/gasperini_rc13_x952_effects.csv.gz
"""

import argparse
import csv
import gzip
from pathlib import Path

import h5py
import numpy as np


GUIDE_GROUPS = ("chrX.952_top_two", "chrX.952_second_two")
EFFECT_COLUMNS = ("posterior_mean", "posterior_scale", "p_value", "q_global")
CHUNK_ROWS = 1_000_000


def export(fit_path: Path, output_path: Path) -> dict[str, int]:
    with h5py.File(fit_path, "r") as fitted:
        table = fitted["uns/_perturbo/effects"]
        elements = table["element"]
        names = elements["categories"].asstr()[:]
        lookup = {name: index for index, name in enumerate(names)}
        missing = [name for name in GUIDE_GROUPS if name not in lookup]
        if missing:
            raise ValueError(f"Guide groups not found in this fit: {', '.join(missing)}")

        matches = []
        element_codes = elements["codes"]
        wanted = [lookup[name] for name in GUIDE_GROUPS]
        for start in range(0, len(element_codes), CHUNK_ROWS):
            codes = element_codes[start : start + CHUNK_ROWS]
            relative_rows = np.flatnonzero(np.isin(codes, wanted))
            if relative_rows.size:
                matches.append(start + relative_rows)

        if not matches:
            raise ValueError("The fit contains no effect rows for the requested guide groups.")
        rows = np.concatenate(matches)
        group_names = names[element_codes[rows]]
        counts = {name: int(np.count_nonzero(group_names == name)) for name in GUIDE_GROUPS}
        if any(count == 0 for count in counts.values()):
            raise ValueError(f"The fit does not contain effect rows for both guide groups: {counts}")

        genes = table["gene"]
        gene_codes = genes["codes"][rows]
        if np.any(gene_codes < 0):
            raise ValueError("The selected effects contain missing gene IDs.")
        gene_names = genes["categories"].asstr()[:][gene_codes]
        effects = [table[column][rows] for column in EFFECT_COLUMNS]

    with gzip.open(output_path, "xt", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("element", "gene", *EFFECT_COLUMNS))
        writer.writerows(zip(group_names, gene_names, *effects, strict=True))
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path, help="Path to the Gasperini fitted.h5mu file")
    parser.add_argument("--out", type=Path, default=Path("gasperini_x952_effects.csv.gz"))
    args = parser.parse_args()
    counts = export(args.fit, args.out)
    for guide_group, count in counts.items():
        print(f"{guide_group}: {count:,} effect rows")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
