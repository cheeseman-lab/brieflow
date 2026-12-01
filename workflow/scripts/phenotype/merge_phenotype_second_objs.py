import pandas as pd
from joblib import Parallel, delayed

from lib.shared.file_utils import read_tsv_safe
from lib.shared.parquet_io import write_parquet

# Load, concatenate, and save the secondary object phenotype data
arr_reads = Parallel(n_jobs=snakemake.threads)(
    delayed(read_tsv_safe)(file) for file in snakemake.input
)

# Combine all dataframes, filtering out empty dataframes
valid_dfs = [df for df in arr_reads if not df.empty]
if valid_dfs:
    second_obj_phenotype = pd.concat(valid_dfs)
    print(
        f"Combined {len(valid_dfs)} files with a total of {len(second_obj_phenotype)} secondary object records"
    )
else:
    print("Warning: No valid data files found!")
    # a well without objects keeps the columns of its empty tile tables
    second_obj_phenotype = pd.concat(arr_reads)

# Save the combined secondary object phenotype data
write_parquet(second_obj_phenotype, snakemake.output[0])
