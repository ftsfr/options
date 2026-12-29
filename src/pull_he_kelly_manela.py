"""
Download the factors and test assets that He, Kelly, and Manela (2017) post.

validate_against_published.py compares the option portfolios with theirs.
"""

import zipfile
from io import BytesIO

import requests

import chartbook

BASE_DIR = chartbook.env.get_project_root()
DATA_DIR = BASE_DIR / "_data"
URL = "https://asafmanela.github.io/papers/hkm/intermediarycapitalrisk/He_Kelly_Manela_Factors.zip"
MONTHLY = "He_Kelly_Manela_Factors_And_Test_Assets_monthly.csv"
QUARTERLY = "He_Kelly_Manela_Factors_And_Test_Assets.csv"


def pull_he_kelly_manela(data_dir=DATA_DIR):
    """Save the monthly and quarterly files of factors and test assets."""
    response = requests.get(URL, timeout=300)
    response.raise_for_status()
    with zipfile.ZipFile(BytesIO(response.content)) as archive:
        for name in (MONTHLY, QUARTERLY):
            (data_dir / name).write_bytes(archive.read(name))


if __name__ == "__main__":
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pull_he_kelly_manela()
    print(f">> Saved {MONTHLY} and {QUARTERLY}")
