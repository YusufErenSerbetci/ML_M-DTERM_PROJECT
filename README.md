# FEE313 Machine Learning Final Project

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
jupyter nbconvert --to notebook --execute --inplace StudentID_Final_Project.ipynb --ExecutePreprocessor.timeout=-1
python generate_final_report.py
```
