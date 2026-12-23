"""Shared settings for the project."""

import os

# Fixed random seed so results are reproducible across runs.
SEED = 42

# Number of future trading days used for the realized volatility target.
HORIZON = 21

# Trading days in a year, used to annualize volatility.
TRADING_DAYS = 252

# Project folders (built relative to this file so it works from anywhere).
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(PROJECT_DIR, "data", "raw")
PROCESSED_DIR = os.path.join(PROJECT_DIR, "data", "processed")
