# New HEA dataset profile

Source: `New_HEA_dataset.xlsx`, worksheet `All`.

## Canonical dataset

- Output: `New_HEA_dataset.csv`
- Material records: 1,135 accepted; 6 rejected to `New_HEA_dataset_rejected_simplex.csv`
- Columns: 71
- Element columns: 28 (`Al` through `Zr` in the supplied vocabulary)
- Maximum non-zero elements in one record: 10
- Normalized unique compositions: 1,116; repeated-composition rows: 19
- Literature identifiers: 573 rows, 193 normalized unique DOI/source IDs

The final two workbook rows contain MIN/MAX formulas rather than materials and are
excluded. The two unnamed workbook columns are preserved verbatim as
`source_raw_1` and `source_raw_2`, while also being separated into
`process_route`, normalized `source_id`, and `notes`.

## Labels

| Label | Observed | Missing | Range |
|---|---:|---:|---:|
| YS | 1,107 | 28 | 62–2,757 MPa |
| UTS | 438 | 697 | 169–3,929 MPa |
| elongation_pct | 492 | 643 | 0–98 % |

All 415 records jointly labelled with YS and UTS satisfy `UTS >= YS`. The model
therefore uses an ordered strength head to guarantee this relation structurally.

The dataset contains no `HV`, indentation `Load`, `P_glass`, `Tg`, `Tx`, `Tl`,
`Delta_Tx`, `Dc`, `E`, or `rho` labels.

## Context and metadata

- `rolling_pct`, `T_anneal`, and `t_anneal` have no true missing values. The
  numerical process state is five-dimensional: standardized rolling percentage,
  standardized annealing temperature, standardized `log1p` annealing duration,
  `has_rolling`, and `has_anneal`. The former missingness indicators were constant
  zero and have been removed.
- `process_route` is present in 536 rows with 44 raw spellings. It is mapped to
  eight physical families (`CAST`, `ARC_OR_INDUCTION_MELT`, `THERMOMECHANICAL`,
  `SOLUTION_TREATED_WQ`, `SOLUTION_TREATED_OTHER_COOL`, `POWDER_METALLURGY`,
  `HEAT_TREATED_OTHER`, and `OTHER`). Missing or train-unseen families use ID 0.
  The raw 44-category representation is retained only as an ablation.
- `phase` is complete and has ten observed combinations, led by FCC (368), BCC
  (272), BCC+HCP (181), and BCC+FCC (128). It is retained as metadata to avoid
  design-time target leakage.
- Thirteen supplied alloy-level descriptors (`delta_Hmix` through `poisson_ratio`)
  and 18 composition-derived elemental-property statistics are complete. They are
  standardized from the training split only and reconstructed
  from the chemistry latent as an auxiliary physics-supervision task. They are
  deliberately not model inputs, because a newly inverse-designed composition
  would not have these derived values available in advance.
- A traceable 32-feature element table from Mendeleev and matminer is supplied
  and used by the element tokens. All 378 unordered pairs have matminer mixing
  enthalpies, so physical pair-edge attention is enabled.

## Data-quality handling

The strict simplex tolerance is 0.02. Six source rows exceed it, with totals from
0.846154 to 1.232558; they are excluded before training and preserved with source
Excel row, sum, and deviation in `New_HEA_dataset_rejected_simplex.csv`. The loader
raises rather than normalizing any future out-of-tolerance row. One remaining row
has a 0.012201 deviation and is normalized because it is explicitly within tolerance.

Repeated compositions can differ substantially in strength (maximum observed YS
spread: 902 MPa), which is consistent with process/context effects. The HEA config
therefore keeps process context enabled and groups both repeated compositions and
normalized source IDs during partitioning.

The connected grouping produces 736 leakage groups: 632 are single rows, while
the largest contains 123 rows (10.8% of the accepted dataset) and the second
largest contains 11. Source-based protection is complete only for the 573 rows
with a nonempty `source_id`; the 562 rows without provenance can only be protected
through exact-composition grouping. `inspect-data` therefore reports the largest
group's assigned partition and actual partition fractions. If the largest group
enters the test partition, training also writes metrics both with and without it.
