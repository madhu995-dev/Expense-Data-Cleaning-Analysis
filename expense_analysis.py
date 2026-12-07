"""
Expense Data Cleaning & Exploratory Analysis
Run: python expense_analysis.py
Dependencies: pandas, numpy, matplotlib
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "expenses.csv"
CLEAN_FILE = BASE_DIR / "clean.csv"
CHART_FILE = BASE_DIR / "category_expenses.png"

def clean_expenses(data: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy; do not modify the caller's DataFrame."""
    required = {"date", "category", "description", "amount", "payment_method"}
    missing_columns = required - set(data.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    cleaned = data.copy()
    # Normalize text fields and represent blank strings as missing.
    for column in ["category", "description", "payment_method"]:
        cleaned[column] = cleaned[column].astype("string").str.strip()
        cleaned[column] = cleaned[column].replace("", pd.NA)

    cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce")
    cleaned["amount"] = pd.to_numeric(cleaned["amount"], errors="coerce")
    # Treat infinite values as missing; NumPy provides the finite-value check.
    cleaned["amount"] = cleaned["amount"].where(np.isfinite(cleaned["amount"]), np.nan)

    # Invalid dates and non-positive amounts cannot represent a valid expense.
    cleaned = cleaned.dropna(subset=["date"])
    cleaned = cleaned.loc[cleaned["amount"].isna() | (cleaned["amount"] > 0)].copy()

    # Fill missing values with transparent, documented defaults.
    cleaned["category"] = cleaned["category"].fillna("Uncategorized")
    cleaned["description"] = cleaned["description"].fillna("No description")
    cleaned["payment_method"] = cleaned["payment_method"].fillna("Unknown")
    if cleaned["amount"].isna().any():
        median_amount = cleaned["amount"].median()
        if pd.isna(median_amount):
            raise ValueError("Cannot impute amount: no valid amount values available.")
        cleaned["amount"] = cleaned["amount"].fillna(float(median_amount))

    # Remove exact duplicate rows after standardization.
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    cleaned["amount"] = cleaned["amount"].round(2)
    cleaned["date"] = cleaned["date"].dt.strftime("%Y-%m-%d")
    return cleaned

def category_totals(cleaned: pd.DataFrame) -> pd.Series:
    """Calculate total spending for each category, highest first."""
    if cleaned.empty:
        return pd.Series(dtype="float64", name="amount")
    return cleaned.groupby("category")["amount"].sum().sort_values(ascending=False)

def create_chart(totals: pd.Series, output_path: Path = CHART_FILE) -> None:
    """Save a labelled bar chart of category-wise spending."""
    fig, ax = plt.subplots(figsize=(9, 5))
    if totals.empty:
        ax.text(0.5, 0.5, "No expense data available", ha="center", va="center")
        ax.set_axis_off()
    else:
        bars = ax.bar(totals.index, totals.values)
        ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set_title("Total Expenses by Category")
        ax.set_xlabel("Expense Category")
        ax.set_ylabel("Total Amount")
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

def main() -> None:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")
    original = pd.read_csv(INPUT_FILE)
    cleaned = clean_expenses(original)
    cleaned.to_csv(CLEAN_FILE, index=False)
    totals = category_totals(cleaned)
    print("Original records:", len(original))
    print("Cleaned records:", len(cleaned))
    print("\nCategory-wise expense totals:")
    print(totals.to_string())
    print(f"\nGrand total: {cleaned['amount'].sum():.2f}")
    create_chart(totals)
    print(f"\nSaved cleaned data to: {CLEAN_FILE.name}")
    print(f"Saved chart to: {CHART_FILE.name}")

if __name__ == "__main__":
    main()
