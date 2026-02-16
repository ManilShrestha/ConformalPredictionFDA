#!/usr/bin/env python3
"""
Plot calibration curves in a 2x2 grid, one per section.
"""

import json
import matplotlib.pyplot as plt
import numpy as np

# Load results
with open('checkpoints/extraction_results_with_factscore.json') as f:
    data = json.load(f)

results = data.get('results', [])

# Define confidence bins
bins = [0, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99, 0.995, 1.0]

# Sections to plot
sections = ['indications_and_usage', 'adverse_reactions', 'drug_interactions', 'contraindications']
section_colors = {
    'indications_and_usage': '#2E86AB',
    'adverse_reactions': '#A23B72',
    'drug_interactions': '#F18F01',
    'contraindications': '#C73E1D'
}

section_labels = {
    'indications_and_usage': 'Indications and Usage',
    'adverse_reactions': 'Adverse Reactions',
    'drug_interactions': 'Drug Interactions',
    'contraindications': 'Contraindications'
}

# Create 2x2 grid
fig, axes = plt.subplots(2, 2, figsize=(12, 12))
axes = axes.flatten()

for idx, section in enumerate(sections):
    ax = axes[idx]

    # Filter section results
    section_results = [r for r in results if r.get('section') == section]

    if not section_results:
        ax.text(0.5, 0.5, 'No data', ha='center', va='center', fontsize=14)
        ax.set_title(section_labels[section], fontsize=14, fontweight='bold')
        continue

    # Compute calibration for this section
    predicted_conf = []
    actual_accuracy = []
    bin_counts = []

    for i in range(len(bins)-1):
        low, high = bins[i], bins[i+1]

        bin_entities = [
            r for r in section_results
            if r.get('confidence')
            and low <= r['confidence']['prob_avg'] < high
        ]

        if len(bin_entities) < 2:  # Skip bins with too few samples
            continue

        correct = sum(1 for e in bin_entities if e.get('factscore', 0) >= 3)
        total = len(bin_entities)
        accuracy = correct / total
        midpoint = (low + high) / 2

        predicted_conf.append(midpoint)
        actual_accuracy.append(accuracy)
        bin_counts.append(total)

    # Plot diagonal (perfect calibration)
    ax.plot([0, 1], [0, 1], 'k--', linewidth=2, alpha=0.3, label='Perfect Calibration')

    # Plot section calibration
    color = section_colors[section]
    if predicted_conf:
        ax.plot(predicted_conf, actual_accuracy, 'o-', linewidth=3, markersize=10,
                color=color, label='Model', markeredgecolor='white', markeredgewidth=1.5)

        # Add point sizes based on bin counts
        for x, y, count in zip(predicted_conf, actual_accuracy, bin_counts):
            ax.scatter(x, y, s=count*3, alpha=0.2, color=color)

    # Styling
    ax.set_xlabel('Predicted Confidence (prob_avg)', fontsize=11)
    ax.set_ylabel('Actual Accuracy (factscore ≥ 3)', fontsize=11)
    ax.set_title(section_labels[section], fontsize=13, fontweight='bold', pad=10)
    ax.legend(fontsize=9, loc='lower right')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_aspect('equal')

    # Add statistics text box
    total_entities = len(section_results)
    n_correct = sum(1 for r in section_results if r.get('factscore', 0) >= 3)
    accuracy = n_correct / total_entities if total_entities > 0 else 0

    # Compute ECE for this section
    ece = 0
    total_count = 0
    for i in range(len(bins)-1):
        low, high = bins[i], bins[i+1]

        bin_entities = [
            r for r in section_results
            if r.get('confidence')
            and low <= r['confidence']['prob_avg'] < high
        ]

        if not bin_entities:
            continue

        correct = sum(1 for e in bin_entities if e.get('factscore', 0) >= 3)
        total = len(bin_entities)
        bin_accuracy = correct / total
        midpoint = (low + high) / 2

        error = abs(bin_accuracy - midpoint)
        ece += error * total
        total_count += total

    if total_count > 0:
        ece = ece / total_count

    stats_text = f'n = {total_entities}\n'
    stats_text += f'Accuracy = {accuracy:.1%}\n'
    stats_text += f'ECE = {ece:.3f}'

    ax.text(0.05, 0.95, stats_text,
            fontsize=9, verticalalignment='top',
            transform=ax.transAxes,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor=color, linewidth=2))

plt.tight_layout()
plt.savefig('calibration_curves_grid.png', dpi=300, bbox_inches='tight')
print('✓ Saved grid calibration plot to: calibration_curves_grid.png')
plt.close()

print('\nCalibration plots created successfully!')
print('Each subplot shows one section with:')
print('  - Perfect calibration line (diagonal)')
print('  - Model calibration curve')
print('  - Point sizes indicate number of entities in bin')
print('  - Statistics box shows n, accuracy, and ECE')
