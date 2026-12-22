# %% [markdown]
# # SPX Option Portfolio Returns Summary

# %%
import sys
sys.path.insert(0, "./src")

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import chartbook

BASE_DIR = chartbook.env.get_project_root()
DATA_DIR = BASE_DIR / "_data"

# %% [markdown]
# ## Data Overview
#
# This pipeline produces leverage-adjusted SPX option portfolio returns following:
# - CJS (2013): 54 portfolios (9 moneyness x 3 maturities x 2 option types)
# - HKM (2017): 18 portfolios (average across maturities)
#
# ### Data Sources
#
# - WRDS OptionMetrics (SPX options, secid=108105), January 1996 to December 2024
# - Interest rates implied by put-call parity. Three-month T-bill rates are used only
#   for the first pass of implied volatilities in the filters, and on dates without an
#   implied rate.
#
# The method, the problems found in the papers, and the comparison with the published
# series are described in `docs_src/replication_notes.md`.

# %% [markdown]
# ## HKM 18 Portfolios

# %%
df_hkm = pd.read_parquet(DATA_DIR / "ftsfr_hkm_option_returns.parquet")
print(f"Shape: {df_hkm.shape}")
print(f"Columns: {df_hkm.columns.tolist()}")
print(f"\nDate range: {df_hkm['ds'].min()} to {df_hkm['ds'].max()}")
print(f"Number of portfolios: {df_hkm['unique_id'].nunique()}")

# %%
df_hkm.describe()

# %%
# Show portfolio IDs
print("HKM Portfolio IDs:")
print(df_hkm['unique_id'].unique())

# %% [markdown]
# ### HKM Portfolio Return Statistics

# %%
# Pivot to wide format for analysis
hkm_wide = df_hkm.pivot(index='ds', columns='unique_id', values='y')
hkm_stats = hkm_wide.describe().T
hkm_stats['skewness'] = hkm_wide.skew()
hkm_stats['kurtosis'] = hkm_wide.kurtosis()
print(hkm_stats[['mean', 'std', 'min', 'max', 'skewness', 'kurtosis']].to_string())

# %% [markdown]
# ### Average Return by Moneyness
#
# Average returns fall with moneyness for both calls and puts. For the puts, which are
# sold, this means that selling out-of-the-money puts (moneyness below 1) has paid the
# most. These are raw returns, not returns in excess of the T-bill rate.

# %%
average_returns = pd.DataFrame(
    {
        'moneyness': [int(name.split('_')[2]) / 1000 for name in hkm_wide.columns],
        'type': ['Call' if '_C_' in name else 'Short put' for name in hkm_wide.columns],
        'mean': hkm_wide.mean().to_numpy() * 100,
    }
).pivot(index='moneyness', columns='type', values='mean')
print(average_returns.round(2).to_string())

ax = average_returns.plot(marker='o', figsize=(9, 5), grid=True)
ax.set_xlabel('Moneyness (strike / index)')
ax.set_ylabel('Average monthly return (%)')
ax.set_title('Leverage-adjusted SPX option portfolios, 1996-2024')
ax.set_ylim(bottom=0)
plt.show()

# %% [markdown]
# The chart shows the at-the-money (ATM) and 5% out-of-the-money (OTM) portfolios.
# Moneyness is strike/index, so the OTM call is at 1.05 and the OTM put is at 0.95.
#
# The put portfolios are short puts. Each option position is scaled by 1/elasticity,
# which is negative for a put, so these are returns to selling puts, not buying them.

# %%
# Time series plot of select HKM portfolios
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Select representative portfolios
portfolios = [
    ('hkm_C_1000', 'ATM Call'),
    ('hkm_P_1000', 'Short ATM Put'),
    ('hkm_C_1050', 'OTM Call (1.05)'),
    ('hkm_P_950', 'Short OTM Put (0.95)')
]

for ax, (port_id, label) in zip(axes.flat, portfolios):
    if port_id in hkm_wide.columns:
        ax.plot(hkm_wide.index, hkm_wide[port_id], alpha=0.7)
        ax.set_title(f'{label} ({port_id})')
        ax.set_ylabel('Monthly Return')
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color='r', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig(DATA_DIR.parent / "_output" / "hkm_portfolio_returns.png", dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## CJS 54 Portfolios

# %%
df_cjs = pd.read_parquet(DATA_DIR / "ftsfr_cjs_option_returns.parquet")
print(f"Shape: {df_cjs.shape}")
print(f"Columns: {df_cjs.columns.tolist()}")
print(f"\nDate range: {df_cjs['ds'].min()} to {df_cjs['ds'].max()}")
print(f"Number of portfolios: {df_cjs['unique_id'].nunique()}")

# %%
df_cjs.describe()

# %%
# Show portfolio IDs
print("CJS Portfolio IDs:")
for i, pid in enumerate(sorted(df_cjs['unique_id'].unique())):
    print(pid, end='\t')
    if (i + 1) % 6 == 0:
        print()

# %% [markdown]
# ### CJS Portfolio Return Statistics

# %%
# Pivot to wide format for analysis
cjs_wide = df_cjs.pivot(index='ds', columns='unique_id', values='y')
cjs_stats = cjs_wide.describe().T
cjs_stats['skewness'] = cjs_wide.skew()
cjs_stats['kurtosis'] = cjs_wide.kurtosis()
print(cjs_stats[['mean', 'std', 'min', 'max', 'skewness', 'kurtosis']].round(4).head(20).to_string())

# %% [markdown]
# ### Correlation Heatmap (HKM)

# %%
# Correlation matrix for HKM portfolios
fig, ax = plt.subplots(figsize=(12, 10))
corr = hkm_wide.corr()
sns.heatmap(corr, annot=False, cmap='RdBu_r', center=0, ax=ax)
ax.set_title('HKM Portfolio Correlations')
plt.tight_layout()
plt.savefig(DATA_DIR.parent / "_output" / "hkm_correlation.png", dpi=150, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## Data Definitions
#
# ### HKM Portfolio Returns (ftsfr_hkm_option_returns)
#
# | Variable | Description |
# |----------|-------------|
# | unique_id | Portfolio identifier (e.g., hkm_C_1000 = call, moneyness 1.0) |
# | ds | Month-end date |
# | y | Monthly leverage-adjusted return |
#
# ### CJS Portfolio Returns (ftsfr_cjs_option_returns)
#
# | Variable | Description |
# |----------|-------------|
# | unique_id | Portfolio identifier (e.g., cjs_C_1000_30 = call, moneyness 1.0, 30-day) |
# | ds | Month-end date |
# | y | Monthly leverage-adjusted return |
#
# ### Portfolio Naming Convention
#
# - Format: `{source}_{type}_{moneyness}_{maturity}`
# - type: C (call) or P (put)
# - moneyness: Strike/Spot * 1000 (e.g., 1000 = ATM, 950 = strike 5% below spot: ITM call, OTM put)
# - maturity: 30, 60, or 90 days (CJS only)
