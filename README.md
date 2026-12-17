

### 1. `requirements.txt`

```text
pandas
scikit-learn

```

---

### 2. `README.md`

```markdown
# Sensor Window Stage Classification

```bash
pip install -r requirements.txt
python app_clean.py

```

## Result

The accuracy I believe in is **53.9%** on 5-fold `GroupKFold` grouped by `subject_id` using a default `RandomForestClassifier` (with **54.8%** under 30-fold Leave-One-Subject-Out CV).

A standard random split (`StratifiedKFold`) with the same Random Forest gets **99.3%**, which is inflated by **subject-level data leakage**. Each participant (`S00`–`S29`) has strong personal baseline offsets across the sensor features, so random splits put windows from the same person in both train and test sets and let tree models memorize individual baselines instead of generalizing to unseen people. Holding out entire subjects via `GroupKFold` tests generalization to new users and gives the honest **53.9%** score. (`window_id` is also excluded from model features because `stage` cycles deterministically with `window_id % 4`.)

## What You Tried

* Checked `sensor_windows.csv`: 1,800 rows, 30 subjects (`S00`–`S29`, 60 windows each), zero missing values, and 450 rows per stage (`rest`, `pre`, `active`, `post`).
* Evaluated default models without hyperparameter tuning using the six sensor features (`f1_mean` to `f6_dom_freq`):
* **Logistic Regression** (`StandardScaler` in a `Pipeline`): **52.1%** random split vs. **51.9%** `GroupKFold`.
* **Random Forest**: **99.3%** random split vs. **53.9%** `GroupKFold` (**54.8%** LOSO).
* **Gradient Boosting**: **98.6%** random split vs. **50.4%** `GroupKFold`.


* **What did not work:** In early checks, global IQR outlier removal on `f1_mean` dropped most windows for lower-baseline subjects (such as `S04` and `S29`), and applying `log1p`/`log` to negative sensor values produced `NaN`s, so I kept the raw six features without dropping rows.

## What You Would Do With Another Week

1. **Causal per-subject calibration:** Test normalizing features using only initial or past windows (such as an initial resting baseline window or causal rolling stats)—never full-session stats that peek into future windows—evaluated strictly with `GroupKFold`.
2. **Sequential / temporal modeling:** Because stages follow a progression (`rest` → `pre` → `active` → `post`), add causal lagged or rolling features over prior windows and test transition smoothing (such as a Hidden Markov Model) on predicted probabilities.
3. **Worst-subject error audit:** Inspect the lowest-accuracy LOSO subjects (such as `S13` at 6.7%) to see whether sensor offset, scaling differences, or extreme values cause the errors.

```

---

Make sure both files sit in the root of your GitHub repository alongside `solution.py` and `sensor_windows.csv`, and verify that you can explain every line in `solution.py`[cite: 1].

```
