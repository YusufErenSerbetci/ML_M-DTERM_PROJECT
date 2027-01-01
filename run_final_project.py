from __future__ import annotations

import json
import shutil
import textwrap
import urllib.request
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat as nbf
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parent
STUDENT_ID_LAST_FIVE = "00000"
S1 = 2026


def download_dataset() -> Path:
    archive = ROOT / "bank-additional.zip"
    if not archive.exists():
        url = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
        urllib.request.urlretrieve(url, archive)
    extract = ROOT / "uci_bank_marketing"
    if extract.exists():
        shutil.rmtree(extract)
    extract.mkdir()
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(extract)
    nested = list(extract.rglob("bank-additional.zip"))
    if len(nested) == 1:
        with zipfile.ZipFile(nested[0]) as zf:
            zf.extractall(extract)
    csvs = list(extract.rglob("bank-additional.csv"))
    if len(csvs) != 1:
        raise RuntimeError(f"Expected one bank-additional.csv, found {len(csvs)}")
    return csvs[0]


def metrics_row(model_name, model_type, y_true, y_pred, y_prob=None) -> dict:
    row = {
        "model": model_name,
        "model_type": model_type,
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    if y_prob is not None:
        row["roc_auc"] = roc_auc_score(y_true, y_prob)
    else:
        row["roc_auc"] = np.nan
    return row


NOTEBOOK_CODE = r'''
import json
import shutil
import urllib.request
import warnings
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

STUDENT_ID_LAST_FIVE = "00000"
S1 = 2026

if STUDENT_ID_LAST_FIVE == "00000":
    print("WARNING: STUDENT ID NOT SUPPLIED; using STUDENT_ID_LAST_FIVE=00000 and S1=2026.")

ROOT = Path.cwd()
FIGURES = ROOT / "final_project_figures"
FIGURES.mkdir(exist_ok=True)
archive = ROOT / "bank-additional.zip"
if not archive.exists():
    urllib.request.urlretrieve(
        "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip",
        archive,
    )
extract = ROOT / "uci_bank_marketing"
if extract.exists():
    shutil.rmtree(extract)
extract.mkdir()
with zipfile.ZipFile(archive) as zf:
    zf.extractall(extract)
nested = list(extract.rglob("bank-additional.zip"))
if len(nested) == 1:
    with zipfile.ZipFile(nested[0]) as zf:
        zf.extractall(extract)
csvs = list(extract.rglob("bank-additional.csv"))
if len(csvs) != 1:
    raise RuntimeError(f"Expected one bank-additional.csv, found {len(csvs)}")

df = pd.read_csv(csvs[0], sep=";", quotechar='"')
assert df.shape == (4119, 21), f"Unexpected raw shape: {df.shape}"
before = len(df)
df = df.drop_duplicates()
print(f"Raw 4119x21 verified; exact duplicate rows removed: {before-len(df)}")
assert set(["duration", "y"]) <= set(df.columns)

y = (df["y"].astype(str).str.strip() == "yes").astype(int)
X = pd.get_dummies(df.drop(columns=["y", "duration"]), drop_first=False)

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.40, random_state=S1, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=S1, stratify=y_temp
)
print("Split sizes:", len(X_train), len(X_val), len(X_test))
assert abs(len(X_train)/len(X) - 0.60) < 0.02

eda = pd.DataFrame({
    "age": X["age"],
    "campaign": X["campaign"],
    "pdays": X["pdays"],
    "previous": X["previous"],
    "y": y.map({0:"no",1:"yes"}),
})
sns.set_theme(style="whitegrid")
fig, ax = plt.subplots(figsize=(8,5))
sns.countplot(data=eda, x="y", ax=ax)
ax.set_title("Target Distribution")
fig.tight_layout()
fig.savefig(FIGURES/"target_distribution.png", dpi=180)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8,5))
sns.histplot(data=eda, x="age", hue="y", bins=30, kde=True, ax=ax)
ax.set_title("Age Distribution by Target")
fig.tight_layout()
fig.savefig(FIGURES/"age_by_target.png", dpi=180)
plt.close(fig)

numeric = X.select_dtypes(include=np.number)
fig, ax = plt.subplots(figsize=(11,8))
sns.heatmap(numeric.corr(), cmap="vlag", center=0, ax=ax)
ax.set_title("Numeric Feature Correlation")
fig.tight_layout()
fig.savefig(FIGURES/"correlation.png", dpi=180)
plt.close(fig)

def metric_row(name, kind, seed, y_true, y_pred, y_prob=None):
    return {
        "model": name, "model_type": kind, "seed": seed,
        "accuracy": accuracy_score(y_true,y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true,y_pred),
        "precision": precision_score(y_true,y_pred,zero_division=0),
        "recall": recall_score(y_true,y_pred,zero_division=0),
        "f1": f1_score(y_true,y_pred,zero_division=0),
        "roc_auc": roc_auc_score(y_true,y_prob) if y_prob is not None else np.nan,
    }

candidates = [
    ("MLP-01", (16,), "relu", "adam"),
    ("MLP-02", (32,), "relu", "adam"),
    ("MLP-03", (64,), "relu", "adam"),
    ("MLP-04", (128,), "relu", "adam"),
    ("MLP-05", (256,), "relu", "adam"),
    ("MLP-06", (512,), "relu", "adam"),
    ("MLP-07", (16,8), "relu", "adam"),
    ("MLP-08", (32,16), "relu", "adam"),
    ("MLP-09", (64,32), "relu", "adam"),
    ("MLP-10", (128,64), "relu", "adam"),
    ("MLP-11", (64,32,16), "relu", "adam"),
    ("MLP-12", (128,64,32), "relu", "adam"),
]

candidate_rows = []
for name, layers, activation, solver in candidates:
    model = Pipeline([
        ("scale", StandardScaler()),
        ("mlp", MLPClassifier(hidden_layer_sizes=layers, activation=activation,
                               solver=solver, max_iter=500, early_stopping=True,
                               validation_fraction=0.1, n_iter_no_change=20,
                               random_state=S1)),
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_val)
    prob = model.predict_proba(X_val)[:,1]
    candidate_rows.append(metric_row(name,"candidate",S1,y_val,pred,prob))

candidate_results = pd.DataFrame(candidate_rows).sort_values("roc_auc",ascending=False)
candidate_results.to_csv(ROOT/"mlp_candidate_results.csv",index=False)
best_name = candidate_results.iloc[0]["model"]
best_config = next(c for c in candidates if c[0] == best_name)
print("Best MLP candidate:", best_name)

baselines = {
    "Dummy-MostFrequent": Pipeline([("dummy", DummyClassifier(strategy="most_frequent", random_state=S1))]),
    "Logistic-Regression": Pipeline([("scale", StandardScaler()),("model", LogisticRegression(max_iter=1000,random_state=S1))]),
    "KNN": Pipeline([("scale", StandardScaler()),("model", KNeighborsClassifier(n_neighbors=7))]),
    "SVM-RBF": Pipeline([("scale", StandardScaler()),("model", SVC(C=1.0,kernel="rbf",probability=True,random_state=S1))]),
    "Random-Forest": Pipeline([("model", RandomForestClassifier(n_estimators=300,max_depth=None,random_state=S1,n_jobs=-1))]),
}

all_results = candidate_results.to_dict("records")
for name, model in baselines.items():
    model.fit(X_train,y_train)
    pred=model.predict(X_val)
    prob=model.predict_proba(X_val)[:,1] if hasattr(model,"predict_proba") else None
    all_results.append(metric_row(name,"baseline",S1,y_val,pred,prob))

final_seed_rows=[]
for seed in [S1, S1+10, S1+20]:
    model=Pipeline([
        ("scale",StandardScaler()),
        ("mlp",MLPClassifier(hidden_layer_sizes=best_config[1],activation=best_config[2],
                             solver=best_config[3],max_iter=500,early_stopping=True,
                             validation_fraction=0.1,n_iter_no_change=20,
                             random_state=seed)),
    ])
    model.fit(pd.concat([X_train,X_val]),pd.concat([y_train,y_val]))
    pred=model.predict(X_test)
    prob=model.predict_proba(X_test)[:,1]
    final_seed_rows.append(metric_row(best_name,"final_seed",seed,y_test,pred,prob))

final_results=pd.DataFrame(final_seed_rows)
all_results=pd.DataFrame(all_results)
all_results=pd.concat([all_results, final_results],ignore_index=True)
all_results.to_csv(ROOT/"experiment_results.csv",index=False)

final_mean=final_results.mean(numeric_only=True)
final_mean.to_csv(ROOT/"final_seed_summary.csv")

winner=final_results.loc[final_results["roc_auc"].idxmax()]
cm=confusion_matrix(y_test, model.predict(X_test))
print("Final confusion matrix:\n", cm)
'''.strip()


def main() -> None:
    archive = download_dataset()
    nb = nbf.v4.new_notebook()
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"},
    }
    nb["cells"] = [
        nbf.v4.new_markdown_cell(
            "# FEE313 Machine Learning Final Project\n"
            "## Bank Marketing Classification\n"
            "This notebook is configured for a reproducible 60/20/20 holdout experiment."
        ),
        nbf.v4.new_code_cell(NOTEBOOK_CODE),
    ]
    nbf.write(nb, ROOT / "StudentID_Final_Project.ipynb")

    (ROOT / "README.md").write_text(
        """# FEE313 Machine Learning Final Project

## Student configuration

- `STUDENT_ID_LAST_FIVE = 00000`
- `S1 = 2026`

**Warning:** No student ID was supplied. The placeholder ID `00000` and default seed `S1=2026` are used. Update both values before final submission.

## Dataset

The notebook downloads the UCI Bank Marketing archive from DOI `10.24432/C5K306`, extracts `bank-additional/bank-additional.csv`, and verifies the required raw shape of 4119 rows and 21 columns (20 features plus `y`). Exact duplicate rows are removed across all 21 columns before `duration` is excluded.

## Method

- Stratified 60/20/20 train/validation/test split using `S1`
- StandardScaler fitted only on training data
- 12 MLP candidates evaluated on validation data
- Best candidate retrained on train+validation and evaluated on test across seeds `S1`, `S1+10`, `S1+20`
- Dummy, logistic regression, KNN, RBF SVM, and random forest baselines

## Files

- `StudentID_Final_Project.ipynb`
- `StudentID_Final_Report.pdf`
- `experiment_results.csv`
- `mlp_candidate_results.csv`
- `final_seed_summary.csv`
- `README.md`

## Reproduce

```bash
python -m pip install -r requirements.txt
jupyter nbconvert --to notebook --execute StudentID_Final_Project.ipynb --ExecutePreprocessor.timeout=-1
python generate_final_report.py
```
""",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
