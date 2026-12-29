"""
Doit build file for SPX Options pipeline.
"""

import os
import platform
import sys
from pathlib import Path

import chartbook
from doit.tools import run_once

sys.path.insert(1, "./src/")

from calc_filters import DIAGNOSTICS_FILENAME
from calc_portfolios import DAILY_FILENAME
from date_config import (
    CJS_FILENAME,
    FINAL_FILENAME,
    HKM_FILENAME,
    L1_FILENAME,
    L2_FILENAME,
    L3_FILENAME,
    L3_IV_ONLY_FILENAME,
    RAW_FILENAMES,
)
from option_quotes import UNFILTERED_FILENAME
from validate_against_published import CJS_PATH, HKM_PATH, HKM_QUARTERLY_PATH

BASE_DIR = chartbook.env.get_project_root()
DATA_DIR = BASE_DIR / "_data"
OUTPUT_DIR = BASE_DIR / "_output"
DATAFRAME_DOCS = sorted(Path("docs_src/dataframes").glob("*.md"))
OS_TYPE = "nix" if platform.system() != "Windows" else "windows"

# A download that fails stops only the tasks that need it.
DOIT_CONFIG = {"continue": True}



## Helpers for handling Jupyter Notebook tasks
os.environ["PYDEVD_DISABLE_FILE_VALIDATION"] = "1"


# fmt: off
def jupyter_execute_notebook(notebook_path):
    return f"jupyter nbconvert --execute --to notebook --ClearMetadataPreprocessor.enabled=True --inplace {notebook_path}"
def jupyter_to_html(notebook_path, output_dir=OUTPUT_DIR):
    return f"jupyter nbconvert --to html --output-dir={output_dir} {notebook_path}"
# fmt: on


def mv(from_path, to_path):
    from_path = Path(from_path)
    to_path = Path(to_path)
    to_path.mkdir(parents=True, exist_ok=True)
    if OS_TYPE == "nix":
        command = f"mv {from_path} {to_path}"
    else:
        command = f"move {from_path} {to_path}"
    return command


def task_config():
    """Create directories for data and output."""
    def create_dirs():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return {
        "actions": [create_dirs],
        "targets": [DATA_DIR, OUTPUT_DIR],
        # doit cannot fingerprint a folder, so without this the task would run every time.
        "uptodate": [run_once],
        "verbosity": 2,
    }


def task_pull_wrds_options():
    """Pull SPX options data of OptionMetrics from WRDS (WRDS login)."""
    return {
        "actions": ["python src/pull_option_data.py"],
        "file_dep": ["src/pull_option_data.py", "src/date_config.py"],
        "targets": [DATA_DIR / name for name in RAW_FILENAMES],
        "verbosity": 2,
        "task_dep": ["config"],
    }


def task_pull_hkm():
    """Pull the files of He, Kelly and Manela from Manela's website (public), for the comparison with their results."""
    return {
        "actions": ["python src/pull_he_kelly_manela.py"],
        "file_dep": ["src/pull_he_kelly_manela.py"],
        "targets": [HKM_PATH, HKM_QUARTERLY_PATH],
        "verbosity": 2,
        "task_dep": ["config"],
    }


def task_pull_cjs():
    """Pull the portfolios that Savov posts on his website (public), for the comparison with the paper."""
    return {
        "actions": ["python src/pull_cjs.py"],
        "file_dep": ["src/pull_cjs.py"],
        "targets": [CJS_PATH],
        "verbosity": 2,
        "task_dep": ["config"],
    }


def task_calc_filters():
    """Apply CJS filters to raw options data."""
    return {
        "actions": ["python src/calc_filters.py"],
        "file_dep": [
            "src/bsm_pricer.py",
            "src/calc_filters.py",
            "src/date_config.py",
            "src/implied_rates.py",
            "src/level_1_filters.py",
            "src/level_2_filters.py",
            "src/level_3_filters.py",
            "src/option_quotes.py",
            *[DATA_DIR / name for name in RAW_FILENAMES],
        ],
        "targets": [
            DATA_DIR / UNFILTERED_FILENAME,
            DATA_DIR / L1_FILENAME,
            DATA_DIR / L2_FILENAME,
            DATA_DIR / L3_IV_ONLY_FILENAME,
            DATA_DIR / L3_FILENAME,
            DATA_DIR / FINAL_FILENAME,
            OUTPUT_DIR / DIAGNOSTICS_FILENAME,
        ],
        "verbosity": 2,
        "task_dep": ["pull_wrds_options"],
    }


def task_calc_portfolios():
    """Build CJS and HKM portfolios from filtered data."""
    return {
        "actions": ["python src/calc_portfolios.py"],
        "file_dep": [
            "src/bsm_pricer.py",
            "src/calc_portfolios.py",
            "src/date_config.py",
            "src/implied_rates.py",
            "src/option_quotes.py",
            DATA_DIR / FINAL_FILENAME,
            DATA_DIR / UNFILTERED_FILENAME,
        ],
        "targets": [
            DATA_DIR / DAILY_FILENAME,
            DATA_DIR / CJS_FILENAME,
            DATA_DIR / HKM_FILENAME,
        ],
        "verbosity": 2,
        "task_dep": ["calc_filters"],
    }


def task_format():
    """Create FTSFR standardized datasets."""
    return {
        "actions": ["python src/create_ftsfr_datasets.py"],
        "file_dep": [
            "src/create_ftsfr_datasets.py",
            "src/date_config.py",
            DATA_DIR / CJS_FILENAME,
            DATA_DIR / HKM_FILENAME,
        ],
        "targets": [
            DATA_DIR / "ftsfr_cjs_option_returns.parquet",
            DATA_DIR / "ftsfr_hkm_option_returns.parquet",
        ],
        "verbosity": 2,
        "task_dep": ["calc_portfolios"],
    }


def task_compare_to_papers():
    """Compare the portfolios and filter counts with the published ones."""
    return {
        "actions": ["python src/validate_against_published.py"],
        "file_dep": [
            "src/validate_against_published.py",
            "src/calc_portfolios.py",
            DATA_DIR / DAILY_FILENAME,
            OUTPUT_DIR / DIAGNOSTICS_FILENAME,
            HKM_PATH,
            HKM_QUARTERLY_PATH,
            CJS_PATH,
        ],
        "targets": [
            OUTPUT_DIR / "validation_filter_counts.csv",
            OUTPUT_DIR / "validation_cjs.csv",
            OUTPUT_DIR / "validation_hkm.csv",
            OUTPUT_DIR / "hkm_tables_4_and_5.csv",
        ],
        "verbosity": 2,
        "task_dep": ["calc_portfolios", "pull_hkm", "pull_cjs"],
    }


def task_test():
    """Check the input data, the code and the finished datasets."""
    return {
        "actions": ["python -m pytest -q"],
        "file_dep": [
            *sorted(Path("src").glob("*.py")),
            *sorted(Path("tests").glob("*.py")),
            "chartbook.toml",
            "dodo.py",
            *DATAFRAME_DOCS,
            *[DATA_DIR / name for name in RAW_FILENAMES],
            DATA_DIR / FINAL_FILENAME,
            DATA_DIR / DAILY_FILENAME,
            DATA_DIR / "ftsfr_cjs_option_returns.parquet",
            DATA_DIR / "ftsfr_hkm_option_returns.parquet",
            HKM_PATH,
            HKM_QUARTERLY_PATH,
            CJS_PATH,
        ],
        "verbosity": 2,
        "task_dep": ["format", "compare_to_papers"],
    }


def task_sensitivity():
    """Measure how much three choices in the portfolio step matter."""
    return {
        "actions": ["python src/sensitivity_checks.py"],
        "file_dep": [
            "src/sensitivity_checks.py",
            "src/calc_portfolios.py",
            DATA_DIR / DAILY_FILENAME,
            DATA_DIR / FINAL_FILENAME,
            DATA_DIR / UNFILTERED_FILENAME,
        ],
        "targets": [
            OUTPUT_DIR / "sensitivity_checks.csv",
            OUTPUT_DIR / "days_not_rebalanced.csv",
        ],
        "verbosity": 2,
        "task_dep": ["calc_portfolios"],
    }


notebook_tasks = {
    "summary_options_ipynb": {
        "path": "./src/summary_options_ipynb.py",
        "file_dep": [
            DATA_DIR / "ftsfr_cjs_option_returns.parquet",
            DATA_DIR / "ftsfr_hkm_option_returns.parquet",
        ],
        "targets": [],
    },
}
notebook_files = []
for notebook in notebook_tasks.keys():
    pyfile_path = Path(notebook_tasks[notebook]["path"])
    notebook_files.append(pyfile_path)


def task_run_notebooks():
    """Execute summary notebook and convert to HTML."""
    for notebook in notebook_tasks.keys():
        pyfile_path = Path(notebook_tasks[notebook]["path"])
        notebook_path = pyfile_path.with_suffix(".ipynb")
        yield {
            "name": notebook,
            "actions": [
                f"jupytext --to notebook --output {notebook_path} {pyfile_path}",
                jupyter_execute_notebook(notebook_path),
                jupyter_to_html(notebook_path),
                mv(notebook_path, OUTPUT_DIR),
            ],
            "file_dep": [
                pyfile_path,
                *notebook_tasks[notebook]["file_dep"],
            ],
            "targets": [
                OUTPUT_DIR / f"{notebook}.html",
                *notebook_tasks[notebook]["targets"],
            ],
            "clean": True,
            "task_dep": ["format"],
        }


def task_generate_charts():
    """Generate interactive HTML charts."""
    return {
        "actions": ["python src/generate_chart.py"],
        "file_dep": [
            "src/generate_chart.py",
            DATA_DIR / "ftsfr_hkm_option_returns.parquet",
        ],
        "targets": [
            OUTPUT_DIR / "options_returns_replication.html",
            OUTPUT_DIR / "options_cumulative_returns.html",
        ],
        "verbosity": 2,
        "task_dep": ["format"],
    }


def task_generate_pipeline_site():
    """Generate chartbook documentation site."""
    return {
        "actions": ["chartbook docs build -f"],
        "file_dep": [
            "chartbook.toml",
            "docs_src/replication_notes.md",
            *DATAFRAME_DOCS,
            *notebook_files,
            OUTPUT_DIR / "options_returns_replication.html",
            OUTPUT_DIR / "options_cumulative_returns.html",
        ],
        "targets": [BASE_DIR / "docs" / "index.html"],
        "verbosity": 2,
        "task_dep": ["run_notebooks", "generate_charts"],
    }
