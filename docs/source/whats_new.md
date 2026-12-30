# What's New

Brieflow 1.5.3 is the release these docs describe.
Each release's full list of changes, with the pull request behind each, is in its [release notes](https://github.com/cheeseman-lab/brieflow/releases).

## 1.5.3

Faster `cp_measure` feature extraction, `mozzarellm` installed by default, and pipeline fixes; the [1.5.3 release notes](https://github.com/cheeseman-lab/brieflow/releases/tag/v1.5.3) list every change.

### Main changes

- **Faster `cp_measure` feature extraction (experimental).** `cp_method: cp_measure` now runs on `cp-measure` 0.5.0 with the batched numba featurizer, including `correlation_overlap` (`Correlation_Overlap`, `Correlation_K_1`, `Correlation_K_2`) for colocalization feature coverage alongside `cp_emulator`. Full end-to-end phenotype-to-aggregate wiring for `cp_measure` remains experimental (default remains `cp_emulator`).
- **MozzareLLM in every install.** `mozzarellm` (`v0.3.1`) and `python-dotenv` are now core dependencies instead of an optional extra; no separate `.[mozzarellm]` install step is needed.
- **MozzareLLM adapter improvements.** Passes screen control prefixes through to MozzareLLM, quarantines unparsable trace files before resuming, seeds the local cache when re-running, and supports keyless dry-run cost estimation in `7_analyze.py`.
- **SBS base-calling precision and sparse-tile guards.** Keeps base-calling intensities floating-point instead of truncating to integers, and guards median correction when a tile has too few cells to fit a well-conditioned correction matrix.
- **Montage filenames for any gene symbol.** Montage input matching no longer splits gene symbols containing `G-`.
- **Underscores in channel names.** AnnData feature metadata parsing handles channel names containing underscores in both single-cell and cluster tables.
- **Pipeline stats for OME-Zarr.** The pipeline statistics summary handles OME-Zarr and nested plate directory layouts.
- **Faster cluster benchmarking.** `benchmark_clusters` caches identical Fisher contingency tables and computes STRING pair enrichment in linear time, producing identical CORUM/KEGG/STRING outputs >100× faster on genome-wide screens.

### Upgrading from 1.5.2

Update the conda environment from `brieflow/` (`uv pip install -e .`), since `cp-measure` updates to 0.5.0 and `mozzarellm` `v0.3.1` is now a core dependency. Note that `cp-measure` 0.5.0 scales integer images to `[0, 1]` (matching CellProfiler), so `cp_measure` intensity features are ~65,535× smaller on `uint16` images than in 1.5.2 (`cp_emulator` continues to report raw counts).

## 1.5.2

Secondary objects for puncta and subcellular structures, and faster Slurm submission; the [1.5.2 release notes](https://github.com/cheeseman-lab/brieflow/releases/tag/v1.5.2) list every change.

### Main changes

- **Named secondary objects.** `SECOND_OBJS` in the phenotype notebook defines several objects, each with its own channel and settings. Every column of an object starts with its name, and each name is its own compartment in aggregate. See [Notebook Parameters](notebook_parameters.md).
- **Counting spots.** An object with `second_obj_mode: count` counts spots per cell instead of measuring each one, for puncta and centrosomes.
- **A noise-relative threshold.** `threshold_method: cell_median_mad` cuts at the in-cell median plus `threshold_k` robust standard deviations. It is an option, not a default.
- **Objects built from objects.** `from` derives an object where others overlap, where they touch inside the same cell or nucleus, or as each parent without them (for example nucleoplasm as a baseline). `from: custom` runs your own function for any other rule.
- **Nuclei as parents.** With `SEGMENT_CELLS = False`, secondary objects are assigned to nuclei.
- **Wells without objects.** A well where an object is absent keeps that object's columns, empty, so the other wells keep them when wells are pooled.
- **Faster Slurm submission.** `snakemake-executor-plugin-slurm` 2.8.0 no longer waits 5 s before each submission, so short jobs fill the allowed job count. It comes with numpy 2.4.5 and pandas 2.3.3.

### Upgrading from 1.5.1

Start screens fresh on 1.5.2; outputs from earlier versions are not reused. Rebuild the conda environment, since numpy, pandas and the Slurm plugin change version.

## 1.5.1

A maintenance release on top of 1.5.0; the [1.5.1 release notes](https://github.com/cheeseman-lab/brieflow/releases/tag/v1.5.1) list every change.

### Main changes

- **OME-Zarr by default.** A config without `all.image_format` now writes {term}`OME-Zarr`, as the preprocess notebook already did. TIFF and zarr runs both write to `brieflow_output/`. See [Output formats](3.running_modules.md#output-formats-tiff-and-zarr).
- **Cellpose 3 and 4 together.** Both install with brieflow, and `CELLPOSE_MODEL` picks the version: `cpsam` runs Cellpose 4, the other models Cellpose 3.1.0. No separate Cellpose 4 install; installing brieflow needs `git` and network access.
- **Parquet per-tile tables.** The per-tile tables later steps combine (SBS `reads`, `cells`, `sbs_info`; phenotype `phenotype_cp`) are parquet under `parquets/`, and the final merge streams through polars.
- **Metadata once per well.** Preprocess extracts image-header metadata in one job per well (and cycle or round) instead of one per tile.
- **Finished runs stay finished.** Running a finished screen again has nothing to do. Before, zarr runs re-ran segmentation and everything after it.
- **Cluster waits for the bootstrap.** For a combo with a bootstrap, cluster always runs after it, so `cluster.h5ad` always carries the bootstrap p-values.
- **StarDist in every install.** StarDist and a CPU build of TensorFlow install with brieflow.
- **Figures on white.** QC, cluster and classifier plots are saved on a white background; `TRANSPARENT_FIGURES` in the preprocess notebook turns transparent backgrounds back on. Plate heatmaps are laid out by plate row and column.
- **Optional within-cycle SBS alignment.** `USE_ALIGN_WITHIN_CYCLE` in the SBS notebook turns off the registration of each cycle's base channels, for data where it shifts channels by many pixels.
- **Tied dye states in combinatorial calling.** The `frac` caller can call a cycle whose dye state is equally near two bases `N`, and cell calling can resolve or skip those cycles. Off unless set.
- **Integer metadata stays integer** in the aggregate parquets, instead of becoming float32.

### Upgrading from 1.5.0

Start screens fresh on 1.5.1; outputs from earlier versions are not reused.

## 1.5.0

Brieflow 1.5.0 moved the pipeline to OME-Zarr and the marimo notebooks.
The full list of changes, with the pull request behind each, is in the [1.5.0 release notes](https://github.com/cheeseman-lab/brieflow/releases/tag/v1.5.0).

### Main changes

- **marimo notebooks.** brieflow-analysis configures each phase in a marimo notebook, `0_preprocess.py` … `7_analyze.py`, with the values you set gathered in {term}`parameter cells <Parameter cell>`. `flow.sh <module>` replaces the numbered run scripts. See [Working with the Notebooks](notebook_editor_setup.md).
- **OME-Zarr output.** `all.image_format: zarr` writes {term}`OME-Zarr` plate stores; `tiff` keeps one file per tile. See [Output formats](3.running_modules.md#output-formats-tiff-and-zarr).
- **Merge.** The `positions` approach matches cells from stage positions; the `stitch` approach is removed.
- **Screen description.** `analysis/screen.yaml` describes the screen, and an optional {term}`per-well annotations <Per-well annotations>` table selects the wells to process and the groups to aggregate.
- **Raw data layout.** Inputs are expected one directory per SBS cycle and per phenotype round; see [Before You Screen](1.before_you_screen.md).
- **Aggregate and cluster.** Grouped aggregation, bootstrap control scopes, and a bootstrap that keeps no null distributions on disk.
- **Python 3.12**, and the small test run in both output formats as the pipeline's test.

### Upgrading from 1.4.x

- Start a new screen from the brieflow-analysis template and follow [Installation and Analysis Setup](2.installation_analysis_setup.md).
- An existing screen keeps running the brieflow commit its submodule pins. To move it to 1.5, update the submodule, rebuild the environment, and configure each phase again in the marimo notebooks: the config keys and defaults changed, so a 1.4 `config.yml` is not reused as is.
- The release notes list every renamed or removed config key.
