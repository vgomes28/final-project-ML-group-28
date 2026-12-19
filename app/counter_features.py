"""The 16 columns of the final model (Notebook 3), computed at the counter from the customer's past purchases and today's receipt."""
import numpy as np
import pandas as pd

PEAK_MONTHS = [3, 7, 11]      # the busiest months (Notebook 2, section 4.6)
MAX_EXPECTED = 3              # limit of expected_purchases_90d: "three or more" (Notebook 2, section 4.6)


def region_code(region):
    """'Region RG23: We Will See Later' -> 'RG23' (empty text if the region is unknown)."""
    if pd.isna(region) or region == "":
        return ""
    return region.split(":")[0].replace("Region ", "")


def counter_features(history, purchase_date, tax, line_discount, since_year, busy_day):
    """Same rules as Notebook 2, with log1p where Notebook 2 uses it.

    history: past purchases of this customer, with the columns purchase_date, total, busy (1 if many customers
             bought on that day) and returned (known answer of the training purchases, empty for the others).
    busy_day: 1 if today is a busy day. Its real value is only known when the day ends, so the employee gives it.
    """
    history = history[history["purchase_date"] < purchase_date].sort_values("purchase_date")
    n = len(history)
    days_ago = (purchase_date - history["purchase_date"]).dt.days
    gaps = history["purchase_date"].diff().dt.days.dropna()

    # Was each earlier purchase followed by another one within 90 days? The known answer, or the dates if there is none
    next_date = history["purchase_date"].shift(-1).fillna(purchase_date)
    from_dates = ((next_date - history["purchase_date"]).dt.days <= 90).astype(float)
    repeated = history["returned"].fillna(from_dates)

    # Expected purchases in the next 90 days: yearly pace x share of the past purchases made in this part of the year
    count_365d = int((days_ago <= 365).sum())
    same_season = ((-days_ago) % 364).between(1, 90).sum()
    expected = min((count_365d + 1) * (same_season + 1) / (n + 4), MAX_EXPECTED)

    # Days of the next 90 that fall in a peak month, and the habit of buying on busy days
    next_days = pd.date_range(purchase_date + pd.Timedelta(days=1), periods=90)
    peak_days = int(next_days.month.isin(PEAK_MONTHS).sum())
    busy_share = (history["busy"].sum() + 1) / (n + 2)

    return {
        # Today's purchase
        "Total Imp_": np.log1p(tax),
        "Total Desc_ Linha": np.log1p(line_discount),
        "busy_day": int(busy_day),
        "peak_days_next_90d": peak_days,
        # History (empty values are filled with the training medians, as in Notebook 3)
        "days_since_previous_purchase": np.log1p(days_ago.iloc[-1]) if n >= 1 else np.nan,
        "prior_max_purchase_value": np.log1p(history["total"].max()) if n >= 1 else np.nan,
        "prior_mean_gap_days": np.log1p(gaps.mean()) if n >= 2 else np.nan,
        "prior_std_gap_days": np.log1p(gaps.std(ddof=1)) if n >= 3 else np.nan,
        "purchase_count_90d": np.log1p((days_ago <= 90).sum()),
        "purchase_count_180d": np.log1p((days_ago <= 180).sum()),
        "spend_180d": np.log1p(history.loc[days_ago <= 180, "total"].sum()),
        "past_repeat_share": (repeated.sum() + 1) / (n + 2),
        "expected_purchases_90d": np.log1p(expected),
        "past_busy_share": busy_share,
        "peak_x_busy": peak_days / 31 * busy_share,
        # Customer record
        "customer_since_year": since_year,
        # Not used by the model: only to know the type of customer
        "purchases_before": n,
        "purchases_365d": count_365d,
    }


def customer_segment(row):
    """Type of customer, used to show how reliable the prediction is."""
    if row["purchases_before"] == 0:
        return "First purchase"
    if row["purchases_365d"] == 0:
        return "0 in last year"
    if row["purchases_365d"] <= 3:
        return "1-3 in last year"
    return "4+ in last year"
