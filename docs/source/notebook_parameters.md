# Notebook Parameters

The marimo notebooks hold a few hundred settable values, the UPPERCASE variables in their {term}`operator parameter <Marker block>` cells.
This page covers the ones a researcher has to understand or commonly sets, grouped by notebook.
Each entry gives the config key it writes (or what it feeds, when it is not written directly), its default in the notebook, and when to change it.
The notebook's own **SET PARAMETERS** cells remain the full reference.

A default of `None` means there is no usable default: the value is specific to your screen and must be set.

## Shared by several notebooks

```{glossary}
CONFIG_FILE_PATH
  Every notebook · default `"config/config.yml"`. The config file each notebook reads and rewrites. Leave it unless you keep several configs.

TEST_PLATE, TEST_WELL, TEST_TILE
  SBS and phenotype notebooks (merge uses `TEST_PLATE` and `TEST_WELL`; aggregate uses `TEST_PLATE`, `TEST_WELL_1` and `TEST_WELL_2`) · not written · default `None`. The data the notebook loads to test its settings. Pick a tile from the middle of a well with typical cell density; edge tiles are often partly empty.
```

## Preprocess (`0_preprocess.py`)

```{glossary}
ROOT_FP
  `all.root_fp` · default `"brieflow_output/"`. Root directory of all pipeline outputs, relative to `analysis/` or absolute. Point it at larger storage for a big screen.

IMAGE_FORMAT
  `all.image_format` · default `"zarr"`. Output layout for the whole run: `"zarr"` for {term}`OME-Zarr` stores, `"tiff"` for one TIFF per tile. Choose once, before preprocess runs; switching later means re-running from preprocess.

ZARR_MAX_LEVELS
  `all.zarr_max_levels` · default `1`. Resolution levels written for each converted raw image in `"zarr"` mode; `1` writes no pyramid. More levels make large tiles quick to browse in napari and cost disk (5 levels added ~16% on the small test). Pixels at full resolution never change. Ignored in `"tiff"` mode.

TRANSPARENT_FIGURES
  `all.transparent_figures` · default `False`. Set `True` to save the pipeline's plots (the PNGs in each `eval/` directory, in `cluster/` and from classifier training) with a transparent background, for example to import them into Illustrator. `False` saves them on white, which reads in both light and dark viewers.

SBS_IMAGES_DIR_FP, PHENOTYPE_IMAGES_DIR_FP
  Not written; they feed the sample tables (`preprocess.sbs_samples_fp`, `preprocess.phenotype_samples_fp`) · default `None`. Directories holding the raw SBS and phenotype files. Leave one as `None` to process only the other arm.

WELL_ANNOTATIONS_FP (preprocess)
  Not written; it filters the sample tables · default `None`. Table of the wells to analyze (TSV or CSV with `plate` and `well`; the same {term}`per-well annotations <Per-well annotations>` table aggregate reads). When set, only the listed wells enter the sample tables, so no later module processes the others. Its plate and well values must match the ones parsed from the file names.

SBS_PATH_PATTERN, PHENOTYPE_PATH_PATTERN
  Not written; they build the sample tables · default `None`. Regular expressions matched against each file path, with one capture group per entry of `SBS_PATH_METADATA` / `PHENOTYPE_PATH_METADATA` (at least plate, well and tile, plus cycle for SBS). The notebook shows the table they produce; check it lists every file.

SBS_DATA_FORMAT, PHENOTYPE_DATA_FORMAT
  `preprocess.sbs_data_format`, `preprocess.phenotype_data_format` · default `None`. The raw file type: `"nd2"`, `"ims"` or `"tiff"`. TIFF inputs usually also need the external metadata settings (`*_METADATA_*`) for stage positions.

SBS_DATA_ORGANIZATION, PHENOTYPE_DATA_ORGANIZATION
  `preprocess.sbs_data_organization`, `preprocess.phenotype_data_organization` · default `None`. `"tile"` when each file holds one field of view, `"well"` when a file holds a whole well. A single-position well file is read as one tile.

SBS_CHANNEL_ORDER, PHENOTYPE_CHANNEL_ORDER
  `preprocess.sbs_channel_order`, `preprocess.phenotype_channel_order` · default `None`. The channel order to stack, when each file holds a single channel (or a tile spans several files). Leave `None` for multichannel files. DAPI must end up first.

PHENOTYPE_ROUND_ORDER
  `preprocess.phenotype_round_order` · default `None`. The order in which to stack phenotype rounds when a tile was imaged in several rounds, for example `[1, 2]`. `None` for a single round.

SBS_CHANNEL_ORDER_FLIP, PHENOTYPE_CHANNEL_ORDER_FLIP
  `preprocess.sbs_channel_order_flip`, `preprocess.phenotype_channel_order_flip` · default `False`. Reverse the channel order of multichannel files on conversion. Set `True` when the test conversion shows DAPI last.

SBS_N_Z_PLANES, PHENOTYPE_N_Z_PLANES
  `preprocess.sbs_n_z_planes`, `preprocess.phenotype_n_z_planes` · default `None`. Number of z-planes per channel when TIFF files are split by plane; the planes are stacked and max-projected. Requires `"z"` in the path metadata and an explicit channel order.

SAMPLE_FRACTION
  `preprocess.sample_fraction` · default `0.1`. Fraction of tiles used to compute each {term}`IC field`; at least one tile is always used. Raise it toward `1.0` for wells with few tiles; the subset is drawn with a fixed seed.

SBS_CHANNELS_METADATA, PHENOTYPE_CHANNELS_METADATA
  `preprocess.sbs_channels_metadata`, `preprocess.phenotype_channels_metadata` · default `None`. One dictionary per channel (name, index, type, description, optional biological annotation), written into the OME-Zarr plate metadata. Same length and order as the channel names.
```

## SBS (`1_sbs.py`)

```{glossary}
CHANNEL_NAMES (SBS)
  `sbs.channel_names` · default `None`. Names of the SBS channels in image order, for example `["DAPI", "G", "T", "A", "C"]`.

BASES, EXTRA_CHANNELS
  `BASES` writes `sbs.bases`; `EXTRA_CHANNELS` feeds `sbs.extra_channel_indices` · default `None`. Leave both `None` for four-color G/T/A/C imaging. For combinatorial chemistry, `BASES` names the dye channels and `EXTRA_CHANNELS` the channels that encode no base, such as DAPI.

ALIGNMENT_METHOD
  `sbs.alignment_method` · default `None` (chosen automatically). How cycles are aligned: `"DAPI"` when every cycle has DAPI, otherwise `"sbs_mean"` (mean of the base channels).

SKIP_CYCLES
  Feeds `sbs.skip_cycles_indices` · default `None`. Cycle numbers to leave out, for example a failed cycle.

USE_ALIGN_WITHIN_CYCLE
  `sbs.use_align_within_cycle` · default `True`. Registers the base channels of each cycle to the first base channel before cycles are aligned. Set `False` when the channels of a cycle are already registered and the step shifts them by many pixels, leaving black bands in the aligned base channels: for example haze on one channel, or a very dim channel, on images with few spots. Leave it on otherwise; some screens rely on it to register base channels whose position changes from cycle to cycle.

SPOT_DETECTION_METHOD
  `sbs.spot_detection_method` · default `"standard"`. `"standard"` finds spots from the standard deviation across cycles; `"spotiflow"` uses the Spotiflow deep-learning detector on one cycle.

DAPI_CYCLE, CYTO_CYCLE, CYTO_CHANNEL (SBS)
  `sbs.dapi_cycle`, `sbs.cyto_cycle`; `CYTO_CHANNEL` feeds `sbs.cyto_index` · default `None`. Which cycle holds DAPI, and which cycle and channel mark cell boundaries for SBS segmentation. With a cellular stain, set `CYTO_CYCLE` equal to `DAPI_CYCLE`.

SEGMENTATION_METHOD (SBS)
  `sbs.segmentation_method` · default `"cellpose"`. `"cellpose"`, `"stardist"` or `"watershed"`.

SEGMENT_CELLS (SBS)
  `sbs.segment_cells` · default `True`. Segment cell bodies as well as nuclei. Set `False` when barcode spots are nuclear (DNA barcodes), which is faster.

CELLPOSE_MODEL
  `sbs.cellpose_model` or `phenotype.cellpose_model` · default `"cyto3"`. Cellpose model, which also picks the Cellpose version: `"cyto3"`, `"cyto2"`, `"cyto"` or `"nuclei"` run on Cellpose 3.1.0; `"cpsam"` runs on Cellpose 4 (ideally on a GPU). Both versions are installed with brieflow. A custom model path runs on the version whose network the weights file holds. Any other name raises an error. With `SEGMENT_CELLS = False` this model segments the nuclei; with `SEGMENT_CELLS = True` nuclei use the `nuclei` model for Cellpose 3 models and `cpsam` for `cpsam`.

GPU (SBS)
  `sbs.gpu` · default `False`. Run SBS segmentation on a GPU, in the notebook and in the pipeline.

BARCODE_TYPE
  `sbs.barcode_type` · default `"simple"`. `"simple"` for one barcode per construct; `"multi"` for designs with MAP and RECOMB regions, which have their own column and cycle-range settings.

DF_DESIGN_FP, BARCODE_COL
  `DF_DESIGN_FP` is not written; the notebook standardizes it into the library at `sbs.df_barcode_library_fp`. `BARCODE_COL` writes `sbs.barcode_col` · default `None`. The raw guide design table and the column holding each barcode sequence, with `GENE_SYMBOL_COL` and `GENE_ID_COL` naming the gene columns.

SPECIES_ID (SBS)
  Not written · default `"9606"` (human). NCBI taxonomy ID used to fetch UniProt annotations for the library genes.

CHEMISTRY
  `sbs.chemistry` · default `"four_color"`. `"four_color"` when each base has its own channel; `"combinatorial"` when a base is an ON/OFF pattern across dye channels, set in `COMBINATORIAL_CODE` (`sbs.combinatorial`).

CALL_READS_METHOD
  `sbs.call_reads_method` · default `"median"`. How intensities become reads: `"median"` or `"percentile"` for four-color; `"frac"` (recommended) or `"merfish"` for combinatorial.

AMBIGUOUS_CALL
  `sbs.combinatorial.ambiguous_call` · default `"N"` (`"nearest"` when the key is absent). Combinatorial `frac` only. What to call a cycle whose dye state is equally near two or more bases, for example all three dyes on when C and A each differ from it by one dye. `"N"` calls it `N` with quality 0, left out of `Q_MIN`, for `N_WILDCARD` and `RECOMB_MAX_N` to handle; `"nearest"` gives it to the first tied base in code order, which over-calls that base.

THRESHOLD_READS
  `sbs.threshold_peaks` · default `50`. Minimum peak intensity for a spot to become a read. Tune it with the notebook's {term}`mapping rate` curve: higher is stricter.

Q_MIN
  `sbs.q_min` · default `0`. Minimum base quality score for a read to be kept.

SORT_CALLS
  `sbs.sort_calls` · default `"count"`. How a cell's barcodes are ranked among its reads: `"count"` (by read frequency, for mRNA protocols) or `"peak"` (by intensity, for DNA protocols).

ERROR_CORRECT, MAX_DISTANCE
  `sbs.error_correct`, `sbs.max_distance` · defaults `False`, `None`. Allow a called barcode to be corrected to a library barcode up to `MAX_DISTANCE` bases away. Can be used with combinatorial `frac` (start at `1`); must stay `False` with `merfish`.

N_WILDCARD
  `sbs.n_wildcard` · default `1` (`0`, off, when the key is absent). A barcode with up to this many `N` cycles maps to the one library barcode that agrees at every other cycle; it stays unmapped when none or several agree. Only `AMBIGUOUS_CALL = "N"` produces `N` cycles.

RECOMB_MAX_N
  `sbs.recomb_max_n` · default `2` (`0` when the key is absent). `BARCODE_TYPE = "multi"` only. `N` cycles in the recombination barcode count as unknown, not as mismatches: up to this many are skipped when it is compared with the expected barcode, and with more the read is left unchecked (`no_recomb` is NaN). The recombination quality ignores `N` cycles.
```

## Phenotype (`2_phenotype.py`)

```{glossary}
CHANNEL_NAMES (phenotype)
  `phenotype.channel_names` · default `None`. Names of the phenotype channels in image order. These become feature names (`nucleus_DAPI_mean`, …).

ALIGN
  `phenotype.align` · default `None`. Align phenotype channels to each other; needed unless all channels were captured consecutively. `TARGET` and `SOURCE` name the channels to align (written as indices), `RIDERS` follow the source, and `REMOVE_CHANNEL` drops a duplicate channel used only for alignment.

CYTO_CHANNEL (phenotype)
  Feeds `phenotype.cyto_index` · default `None`. The channel that marks cell boundaries for cell segmentation.

SEGMENTATION_METHOD (phenotype)
  `phenotype.segmentation_method` · default `"cellpose"`. `"cellpose"` or `"stardist"`.

SEGMENT_CELLS (phenotype)
  `phenotype.segment_cells` · default `True`. Segment cells as well as nuclei. `False` gives nuclear features only, faster.

RECONCILE
  `phenotype.reconcile` (also `sbs.reconcile`) · default `"contained_in_cells"`. How nuclei and cells are paired; see {term}`Reconcile`. Cytoplasm features need it set when cells are segmented.

GPU (phenotype)
  Not written directly · default `False`. Use a GPU for the notebook's test segmentations. It also becomes `phenotype.gpu` unless `PIPELINE_GPU` is set.

PIPELINE_GPU
  `phenotype.gpu` · default `None` (use `GPU`). GPU setting for the pipeline's `segment_phenotype` and `identify_second_objs` jobs. Set `False` to tune on a GPU node but segment on CPU, or `True` for the reverse.

CP_METHOD
  `phenotype.cp_method` · default `"cp_emulator"`. Feature extractor: `"cp_emulator"` or `"cp_measure"`; see {term}`CP emulator`.

FOCI_CHANNEL
  Feeds `phenotype.foci_channel_index` · default `None`. Channel (or list of channels) in which to measure foci, for example `"GH2AX"`. `None` skips foci features.

CUSTOM_FEATURES
  `phenotype.custom_features` (the function source) · default `[]`. Extra per-cell measurement functions, each measured on the nucleus or a declared compartment. A named secondary object can be the compartment, e.g. `(fn, "nucleoplasm")`; its values land in that object's table as `<name>_custom_<fn>_<hash>`. Requires `CP_METHOD = "cp_emulator"` for nucleus, cell and cytoplasm.

SECOND_OBJ_DETECTION
  `phenotype.second_obj_detection` · default `False`. Turn on {term}`secondary object <Secondary object>` detection.

SECOND_OBJ_CHANNEL
  Feeds `phenotype.second_obj_channel_index` · default `None`. The channel carrying the secondary objects.

SECOND_OBJ_METHOD
  `phenotype.second_obj_method` · default `"threshold"`. `"threshold"`, `"cellpose"` or `"stardist"`, each with its own size filter and method settings in the notebook.

SECOND_OBJ_CELLPOSE_MODEL, SECOND_OBJ_STARDIST_MODEL
  `phenotype.second_obj_cellpose_model` · default `"cyto3"`; `phenotype.second_obj_stardist_model` · default `"2D_versatile_fluo"`. The model for `SECOND_OBJ_METHOD = "cellpose"` or `"stardist"`, as for cells. A Cellpose model can be the path to a fine-tuned model (for example from [goudacell](goudacell.md)), whose weights pick the Cellpose version.

SECOND_OBJS
  `phenotype.second_objs` · default `{}`. Several named secondary objects, as `{name: {"channel": ..., <config key>: value}}`, for example `{"granule": {"channel": "G3BP1", "threshold_method": "otsu_three_peak_mid_bg"}}`. Each entry overrides the secondary-object settings above for that object; `{}` keeps one object from those settings. Names are lowercase snake_case and cannot be or start with `cell_`, `nucleus_`, `cytoplasm_` or `second_obj_`. Every column of a named object starts with `<name>_` (`second_obj_area` becomes `granule_area`; per-cell summaries read `<name>_count`, `<name>_present`, `<name>_total_area`), and each name is its own {term}`compartment <Compartment>`.

  Per-object keys beyond the settings above:
  - `second_obj_mode`: `"segment"` (default) measures every object; `"count"` only counts spots per cell (`foci_radius`, default 3; `foci_threshold`, default 10) and adds their count, area and per-channel intensity to the cell. Use it for puncta and centrosomes.
  - `threshold_method: "cell_median_mad"` with `threshold_k` (default 5): a threshold set by each tile's noise inside cells, so a tile without objects calls few.
  - `from`: an object built from objects listed before it: `{"overlap": [a, b]}` (where they overlap), `{"touching": [a, b]}` (the whole `a` objects that overlap or border a `b`) or `{"parent_minus": [a, b]}` (each cell or nucleus without them, e.g. nucleoplasm as a baseline).
  - `from: {"custom": [a, b]}` with `"function": my_objects`: an object built by your own function, for rules the three above do not cover. `my_objects(image, parents, sources)` gets the aligned image (channel, height, width), the cell or nucleus labels and a dict of the listed objects' labels, and returns a label mask. Like a custom feature, it must define or import every name it uses, and the config stores its source and a hash. Size filters do not apply to it.
```

## Merge (`3_merge.py`)

```{glossary}
MERGE_APPROACH
  `merge.approach` · default `"fast"`. `"fast"` or `"positions"`; the notebook runs only the chosen approach's section. Choose the {term}`positions approach <Positions merge>` at high phenotype magnification or when tiles hold too few cells for `fast`.

INITIAL_SITES_APPROACH
  Not written · default `"auto"`. How the starting tile pairs are given: `"auto"` finds a phenotype tile for each of `INITIAL_SBS_TILES` from stage coordinates; `"manual"` takes explicit `INITIAL_SITES`.

INITIAL_SITES, INITIAL_SBS_TILES
  `merge.initial_sites`, `merge.initial_sbs_tiles` · default `None`. Starting pairs `[phenotype_tile, sbs_tile]`, or SBS tiles spread across the well. At least 5 pairs should pass `DET_RANGE` and the score threshold.

DET_RANGE
  `merge.det_range` · default `None`. The accepted range of the alignment's scale (determinant), which reflects the magnification ratio between phenotype and SBS images, for example `[0.06, 0.065]`.

THRESHOLD
  `merge.threshold` · default `2`. Maximum distance between a phenotype cell and an SBS cell for them to match.

FLIPUD, FLIPLR, ROT90
  `merge.flipud`, `merge.fliplr`, `merge.rot90` · default `False`, `False`, `0`. Tile orientation relative to the stage, used by the `positions` approach: a vertical flip, a horizontal flip, then `ROT90` counterclockwise quarter turns (as `numpy.rot90`). When the fit warns that another orientation lines up the tile overlaps better, set them to the one it names.
```

## Classify (`4_classify.py`)

```{glossary}
TRAINING_DATA_SOURCE
  Not written · default `"merge"`. Which features the classifier is trained on: `"merge"` or `"phenotype"` output.

CLASS_TITLE
  `classify.class_title` · default `None`. Name of the column holding the predicted class, for example `"cell_stage"`.

CLASSIFICATION
  Feeds `classify.class_mapping` · default `None`. The classes to label and predict, numbered 1, 2, … in list order, for example `["Mitotic", "Interphase"]`.

CONFIDENCE_THRESHOLDS
  `classify.confidence_thresholds`. Per-class confidence thresholds keyed by class number, each `{"threshold": float, "mode": str}`; the mode (`"exclude"` or `"reassign"`) sets how a prediction below the threshold is handled.
```

## Aggregate (`5_aggregate.py`)

```{glossary}
WELL_ANNOTATIONS_FP
  `aggregate.well_annotations_fp` · default `None`. TSV of {term}`per-well annotations <Per-well annotations>` (`plate`, `well`, then one column per variable). Only annotated wells are aggregated.

SPLIT_COL (parameter)
  `aggregate.split_col` · default `"class"`. Column whose values become separate datasets ({term}`cell classes <Cell class>`), each with its own embedding. `"class"` uses the classifier; an annotation column (for example `"treatment"`) splits by its values.

GROUP_COLS
  `aggregate.group_cols` · default `[]`. Annotation columns to aggregate within, so a profile is perturbation × group in one shared embedding. Not supported yet: a non-empty value stops aggregate with an error.

BOOTSTRAP_CONTROL_SCOPE, BOOTSTRAP_REFERENCE_GROUP
  `aggregate.bootstrap_control_scope`, `aggregate.bootstrap_reference_group` · defaults `"pooled"`, `None`. The {term}`control scope <Control scope>` of the bootstrap null, and the group (usually the vehicle) that `reference_group` and `within_perturbation` pin it to. Only the defaults are supported yet; any other value stops the bootstrap with an error.

BOOTSTRAP_METHOD, BOOTSTRAP_MEDIAN
  `aggregate.bootstrap_method`, `aggregate.bootstrap_median` · defaults `"stouffer"`, `"lower"`. How the bootstrap turns a gene's constructs into one test, and which median an even count of cells (and, under `median`, of constructs) takes, passed to mantispy's `bootstrap_features`. `stouffer` sums the constructs' z-scores weighted by the root of their cells; `order` calls a gene only when a strict majority of its constructs agree; `fisher` lets one strongly significant construct call its gene; `median` tests the median of the constructs' medians. `lower` takes the lower of the two middle values, `midpoint` their mean. `median` with `midpoint` reproduces brieflow 1.5.2's test, but its exact null grows with the number of distinct values, so it does not scale to large screens. Any other value stops the bootstrap with an error.

CHANNEL_COMBOS
  Written to the aggregate combo table (`aggregate.aggregate_combo_fp`) · default `None`. The {term}`channel combos <Channel combo>` to aggregate, as lists of channel names.

SPLIT_BY_COMPARTMENT, COMPARTMENT_COMBOS
  `aggregate.split_by_compartment`; combos go to the combo table · defaults `False`, `None`. Aggregate and cluster separately per {term}`compartment combo <Compartment combo>`.

SECOND_OBJ_AGG_STRATEGY
  `aggregate.second_obj_agg_strategy` · default `"none"`. How per-object features fold into the cell: `"none"`, `"single"` (cells with exactly one object), `"all"` (numbered columns per object) or `"average"`.

FILTER_QUERIES
  `aggregate.filter_queries` · default `None`. pandas query strings that cells must pass, for example `["mapped_single_gene == True"]`.

DROP_COLS_THRESHOLD, DROP_ROWS_THRESHOLD, IMPUTE
  `aggregate.drop_cols_threshold`, `aggregate.drop_rows_threshold`, `aggregate.impute` · defaults `0.1`, `0.01`, `True`. A feature missing in at least `DROP_COLS_THRESHOLD` of a combo's cells, pooled over its wells, is dropped, then a cell missing at least `DROP_ROWS_THRESHOLD` of the features left. With `IMPUTE` the remaining missing values are filled after each well is scaled on its controls (`FEATURE_NORMALIZATION`), from the nearest cells of the whole combo; without it every cell with a missing value is dropped. All of these drops happen before wells with fewer than two control cells are dropped. The intensity-outlier filter (`CONTAMINATION`) runs after them and before imputation; mantispy fills a missing value with the feature's mean for it. A feature with no scale on a well's controls (no spread, or fewer than two measured control values) is left missing in that well and is not imputed; the feature tables keep it for the other wells, but align leaves it out of PCA for the whole combo and logs it with the reason and the wells. The filtered object (`__filtered.h5ad`) and the single-cell object keep the raw values, missing values included as NaN.

FEATURE_NORMALIZATION
  `aggregate.feature_normalization` · default `"mad"` (`"standard"` when the key is missing from the config). How each well is scaled on its controls before imputation, for the feature tables and for align: `"standard"` (mean and standard deviation) or `"mad"` (median and MAD).

PERTURBATION_NAME_COL
  `aggregate.perturbation_name_col` · default `"gene_symbol_0"`. Column that names each cell's {term}`perturbation <Perturbation>` and that profiles are aggregated on.

PERTURBATION_ID_COL
  `aggregate.perturbation_id_col` · default `"cell_barcode_0"`. Column identifying each {term}`construct <Construct>`. Should essentially always be set; `None` collapses constructs to genes and makes bootstrap p-values under-dispersed.

CONTROL_KEY
  `aggregate.control_key` · default `None`. The {term}`control key <Control key>`, for example `"nontargeting"`. `CONTROL_NAME_COL` (`aggregate.control_name_col`), which would match it against another column, is not supported yet: a column other than `PERTURBATION_NAME_COL` stops aggregate with an error.

BATCH_COLS
  `aggregate.batch_cols` · default `["plate", "well"]`. Metadata columns that define a batch for alignment and TVN. Only the default is supported yet; any other value stops aggregate with an error.

SKIP_PERTURBATION_SCORE
  `aggregate.skip_perturbation_score` · default `False`. Skip {term}`perturbation scoring <Perturbation score>`; `PS_PROBABILITY_THRESHOLD` and `PS_PERCENTILE_THRESHOLD` set which cells it keeps.

PS_N_FOLDS, PS_MIN_CELLS
  `aggregate.ps_n_folds`, `aggregate.ps_min_cells` · defaults `10`, `50`. Cross-validation folds of {term}`perturbation scoring <Perturbation score>`, and the cells a perturbation needs to be scored; one with fewer cells is left unscored. The minimum counts only the perturbation's own cells, not its control sample as earlier versions did.

AGG_METHOD
  `aggregate.agg_method` · default `"median"`. `"median"` or `"mean"`.
```

## Cluster (`6_cluster.py`)

```{glossary}
MIN_CELL_CUTOFFS
  `cluster.min_cell_cutoffs` · default `{"all": 0}`. Minimum cells per perturbation for each cell class, for example `{"all": 5, "Interphase": 5, "Mitotic": 5}`; `0` keeps every perturbation. Lower it for rare classes.

SPECIES_ID (cluster)
  Not written; selects which {term}`benchmarks <Benchmarks>` are generated · default `"9606"` (human). NCBI taxonomy ID of the screen organism.

PHATE_DISTANCE_METRIC
  `cluster.phate_distance_metric` · default `"cosine"`. `"cosine"` (recommended) or `"euclidean"`.

PERTURBATION_AUC_THRESHOLD
  `cluster.perturbation_auc_threshold` · default `None`. Drop perturbations whose perturbation-score AUC is below this, for example `0.6`. Controls are always kept.

CONTROL_SCOPE, CONTROL_REFERENCE_GROUP
  `cluster.control_scope`, `cluster.control_reference_group` · defaults `"pooled"`, `None`. The {term}`control scope <Control scope>` for each point's distance to controls. Matters only when `GROUP_COLS` was set in aggregate.

CLUSTER_CONTROL_KEY
  `cluster.control_key`, written only when set · default `None` (inherit `aggregate.control_key`). Control perturbations for clustering, when the aggregate key names a treatment rather than control perturbations.

FINAL_LEIDEN_RESOLUTIONS
  `cluster.leiden_resolutions` · default `None`. The Leiden resolutions the pipeline clusters and benchmarks; each gets its own output directory.
```

## Analyze and MozzareLLM (`7_analyze.py`)

```{glossary}
CHANNEL_COMBO, CELL_CLASS, LEIDEN_RESOLUTION
  `mozzarellm.channel_combo`, `mozzarellm.cell_class`, `mozzarellm.leiden_resolution` · default `None`. The clustering to study in the notebook, to annotate by default, and to open the visualizer on. `COMPARTMENT_COMBO` adds the compartment combo when aggregation was split.

MOZZARELLM_MODEL
  `mozzarellm.model` · default `"claude-sonnet-5"`. The language model; its provider's API key goes in `analysis/.env`.

MOZZARELLM_SOURCE
  `mozzarellm.source` · default `"affinage_then_uniprot"`. The functional annotation given to the model for each gene; see [MozzareLLM](3.running_modules.md#mozzarellm).

MOZZARELLM_RUN_NAME
  `mozzarellm.run_name` · default `"run1"`. Output directory name under each clustering's `mozzarellm/`. Keep it to resume an interrupted run; change it for a fresh one.

MOZZARELLM_EXTRA_CLUSTERINGS
  Written to the combo table (`mozzarellm.combo_fp`) · default `[]`. Further clusterings to annotate, each a dict of any of `channel_combo`, `cell_class`, `leiden_resolution`, `compartment_combo`.

MOZZARELLM_REWRITE_CONTEXTS
  Not written · default `False`. Re-derive every screen context from `screen.yaml`, discarding hand edits.
```
