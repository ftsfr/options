"""
Download the 54 option portfolios that Alexi Savov posts for Constantinides, Jackwerth,
and Savov (2013), "The Puzzle of Index Option Returns".

His page, https://pages.stern.nyu.edu/~asavov/alexisavov/Alexi_Savov.html, links to the
file. validate_against_published.py compares our portfolios with it.
"""

import requests

import chartbook

BASE_DIR = chartbook.env.get_project_root()
DATA_DIR = BASE_DIR / "_data"
FILENAME = "DataThePuzzleOfOptionReturns.txt"
URL = f"https://pages.stern.nyu.edu/~asavov/alexisavov/Alexi_Savov_files/{FILENAME}"


def pull_cjs(data_dir=DATA_DIR):
    """Save the file of monthly returns as it is posted."""
    response = requests.get(URL, timeout=300)
    response.raise_for_status()
    # A server can answer with a web page in place of a file that has moved
    if b"\t" not in response.content or b"<html" in response.content[:1000].lower():
        raise ValueError(f"{URL} is not a table separated by tabs. Has the file moved?")
    (data_dir / FILENAME).write_bytes(response.content)


if __name__ == "__main__":
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pull_cjs()
    print(f">> Saved {FILENAME}")
