#!/usr/bin/env python3
"""
Extract asthma-related drug labels from FDA drug label zip files.
Filters to drugs where 'asthma' appears in indications_and_usage.
"""

import zipfile
import json
from pathlib import Path

def extract_asthma_drugs(fda_labels_dir: str, output_file: str):
    """Extract drug labels where asthma is in indications_and_usage."""

    fda_labels_path = Path(fda_labels_dir)
    zip_files = sorted(fda_labels_path.glob("drug-label-*.json.zip"))

    print(f"Found {len(zip_files)} zip files to process")

    asthma_drugs = []
    total_drugs = 0

    for zip_path in zip_files:
        print(f"Processing {zip_path.name}...")

        with zipfile.ZipFile(zip_path) as z:
            json_filename = zip_path.stem

            with z.open(json_filename) as f:
                data = json.load(f)

        results = data.get('results', [])
        total_drugs += len(results)

        for drug in results:
            # Only check indications_and_usage for asthma
            indications = drug.get('indications_and_usage', [])
            if isinstance(indications, list):
                text = ' '.join(indications).lower()
            else:
                text = str(indications).lower()

            if 'asthma' in text:
                asthma_drugs.append(drug)

    print(f"\nTotal drugs scanned: {total_drugs}")
    print(f"Asthma-indicated drugs found: {len(asthma_drugs)}")

    # Save to output file
    output_data = {
        "meta": {
            "description": "FDA drug labels with asthma in indications_and_usage",
            "total_drugs_scanned": total_drugs,
            "asthma_drugs_count": len(asthma_drugs)
        },
        "results": asthma_drugs
    }

    with open(output_file, 'w') as f:
        json.dump(output_data, f, indent=2)

    print(f"Results saved to {output_file}")

    return asthma_drugs


if __name__ == "__main__":
    fda_labels_dir = "/home/ms5267/NAIRR_2026/fda-labels"
    output_file = "/home/ms5267/NAIRR_2026/asthma_drug_labels_indications.json"

    extract_asthma_drugs(fda_labels_dir, output_file)
