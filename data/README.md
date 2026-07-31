# Dataset location

Place the future dataset here, for example `data/H_v_dataset.csv`.

Required columns are one numerical column per element. Element columns
may contain fractions or atomic percentages; each row is normalized to a unit-sum
composition by the data module. Supported labels are `HV`, `P_glass`, `Tg`, `Tx`,
`Tl`, `Delta_Tx`, `Dc`, `E`, and `rho`. Labels may be missing cell by cell or absent
as complete columns; masked multi-task training retains those rows. At least one
label must be observed in the complete file, and the training split needs at least
two observed `HV` values for the hardness-tail objective.

Optional process/test columns are `D_cast`, `R_cool`, `T_anneal`, `t_anneal`,
`synthesis_method`, and `sample_type`. They are routed to the global-state encoder
and are never interpreted as elements. Numerical process values may be missing;
composition values may not be missing. The entire `Load` column may be absent. A row
with observed `HV` must have a positive `Load`; otherwise `Load` may be missing.
Load is used only by the final hardness curve and never by the process/context
encoder or the other property heads. `P_glass`
must lie in `[0, 1]`. If `Delta_Tx` is missing while both `Tg` and `Tx` are present,
it is derived as `Tx - Tg`. See `multitask_dataset_template.csv` and
`process_state_template.csv` for column names. Use one consistent physical unit per
numerical column across the complete dataset.

For merged literature data, explicitly set `data.element_columns`, retain a
`source_id` column, and list metadata columns in `data.metadata_columns`. Rows
connected by either source or identical composition are grouped into the same
partition. Declare non-canonical units in `data.column_units`; supported canonical
units are N, K, mm, GPa, g/cm3, and s.

The raw dataset is intentionally not committed by the refactor.

Element descriptors should be stored as a separate CSV. Its default schema is
documented in the project README; configure its path with `data.descriptor_path`.
mat2vec embeddings are separate from physical descriptors and are configured with
`model.mat2vec_path`.

Binary mixing enthalpies use `mixing_enthalpy_template.csv` and are configured with
`data.mixing_enthalpy_path`. Strict mode requires one value for every unordered
pair in the active element vocabulary.
