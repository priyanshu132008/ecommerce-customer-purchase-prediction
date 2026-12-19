"""Central configuration: paths, seeds, feature groups, thresholds."""
from pathlib import Path

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_CV_FOLDS = 5

# --- Paths ---
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
FIGURES_DIR = ROOT / "reports" / "figures"
EXPORT_DIR = ROOT / "dashboard" / "public" / "data"

TARGET = "Purchase"
ID_COL = "Customer_ID"

# --- Feature groups ---
NUM_FEATURES = [
    "Age", "Session_Duration_Min", "Pages_Viewed", "Products_Viewed",
    "Cart_Items", "Cart_Value_INR", "Discount_Percent", "Previous_Orders",
    "Days_Since_Last_Visit", "Email_Open_Rate", "Customer_Rating",
    "Returns_Last_Year",
]
# Continuous / skewed numerics that get IQR winsorization.
CAPPED_FEATURES = [
    "Session_Duration_Min", "Pages_Viewed", "Cart_Value_INR",
    "Discount_Percent", "Days_Since_Last_Visit",
]
CAT_FEATURES = [
    "Gender", "Device_Type", "Traffic_Source", "Membership_Type",
    "Payment_Method",
]

# --- Modeling ---
C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
CLASS_WEIGHTS = [None, "balanced"]
THRESHOLD_GRID = [round(0.20 + i * 0.05, 2) for i in range(13)]  # 0.20..0.80

def find_dataset():
    """Locate the primary dataset CSV (case-insensitive on data/raw)."""
    for candidate in DATA_DIR.parent.parent.glob("[Dd]ata/raw/*"):
        if candidate.suffix.lower() in (".csv", ".xlsx") and not candidate.name.startswith("."):
            return candidate
    raise FileNotFoundError("No dataset found under data/raw/")


FIGURES = {
    "eda": "eda_overview.png",
    "curves": "roc_pr_curves.png",
    "cm": "confusion_matrix.png",
    "odds": "feature_odds_ratios.png",
}
