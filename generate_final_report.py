from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
STUDENT_ID_LAST_FIVE = "00000"
S1 = 2026


def page_title(fig, title, subtitle=None):
    fig.suptitle(title, fontsize=20, weight="bold", y=0.96)
    if subtitle:
        fig.text(0.5, 0.91, subtitle, ha="center", fontsize=11)


def main():
    csv = ROOT / "experiment_results.csv"
    if not csv.exists():
        raise RuntimeError("Run the notebook first to create experiment_results.csv")
    results = pd.read_csv(csv)
    candidates = results[results["model_type"].eq("candidate")]
    baselines = results[results["model_type"].eq("baseline")]
    finals = results[results["model_type"].eq("final_seed")]

    with plt.rc_context({"font.size": 10}):
        from matplotlib.backends.backend_pdf import PdfPages

        pdf_path = ROOT / "StudentID_Final_Report.pdf"
        with PdfPages(pdf_path) as pdf:
            fig = plt.figure(figsize=(8.27, 11.69))
            page_title(fig, "FEE313 Machine Learning Final Project",
                       "Bank Marketing Subscription Classification")
            fig.text(0.12, 0.78, f"Student ID last five: {STUDENT_ID_LAST_FIVE}",
                     fontsize=13)
            fig.text(0.12, 0.74, f"S1 (default random seed): {S1}", fontsize=13)
            fig.text(0.12, 0.69,
                     "WARNING: Student ID was not supplied; placeholder 00000 is used.",
                     fontsize=11, color="darkred")
            fig.text(0.12, 0.30,
                     "Dataset: UCI Bank Marketing, bank-additional.csv\n"
                     "Method: 60/20/20 split, 12 MLP candidates, baselines, 3 final seeds",
                     fontsize=12)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

            fig = plt.figure(figsize=(8.27, 11.69))
            page_title(fig, "1. Dataset and Reproducibility")
            fig.text(0.10, 0.84,
                     "The UCI archive is downloaded from DOI 10.24432/C5K306. "
                     "Only bank-additional/bank-additional.csv is used.",
                     fontsize=11)
            fig.text(0.10, 0.77,
                     "Expected raw shape: 4119 rows x 21 columns (20 features and target y). "
                     "Exact duplicate rows are removed before duration removal.",
                     fontsize=11)
            fig.text(0.10, 0.67,
                     "A stratified 60/20/20 train/validation/test split uses S1. "
                     "The duration field is excluded. Numeric preprocessing is standardized "
                     "inside pipelines fitted from training data.",
                     fontsize=11)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

            fig = plt.figure(figsize=(8.27, 11.69))
            page_title(fig, "2. Exploratory Data Analysis")
            imgs = [
                ROOT/"final_project_figures"/"target_distribution.png",
                ROOT/"final_project_figures"/"age_by_target.png",
                ROOT/"final_project_figures"/"correlation.png",
            ]
            for i, img in enumerate(imgs):
                if img.exists():
                    ax = fig.add_subplot(3, 1, i+1)
                    ax.imshow(plt.imread(img))
                    ax.axis("off")
            fig.subplots_adjust(top=0.88, hspace=0.05)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

            fig = plt.figure(figsize=(8.27, 11.69))
            page_title(fig, "3. Experimental Setup")
            fig.text(0.10, 0.84,
                     "Candidate selection: 12 MLP architectures, trained with early stopping "
                     "and selected by validation ROC-AUC.",
                     fontsize=11)
            table = candidates.sort_values("roc_auc", ascending=False).head(12)
            ax = fig.add_axes([0.10, 0.25, 0.80, 0.50])
            ax.axis("off")
            values = table[["model","accuracy","precision","recall","f1","roc_auc"]].round(4).values
            ax.table(cellText=values, colLabels=["Model","Accuracy","Precision","Recall","F1","ROC-AUC"],
                     loc="center", cellLoc="center")
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

            fig = plt.figure(figsize=(8.27, 11.69))
            page_title(fig, "4. Candidate and Baseline Comparison")
            ax = fig.add_subplot(111)
            compare = pd.concat([candidates, baselines], ignore_index=True)
            plot = compare.sort_values("roc_auc", ascending=False)
            ax.barh(plot["model"], plot["roc_auc"], color="#4C78A8")
            ax.invert_yaxis()
            ax.set_xlabel("Validation ROC-AUC")
            ax.set_xlim(0,1)
            ax.grid(axis="x", alpha=0.2)
            fig.tight_layout(rect=[0,0,1,0.90])
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

            fig = plt.figure(figsize=(8.27, 11.69))
            page_title(fig, "5. Final Seeds and Test Results")
            ax = fig.add_subplot(111)
            ax.axis("off")
            vals = finals[["seed","accuracy","balanced_accuracy","precision","recall","f1","roc_auc"]].round(4)
            ax.table(cellText=vals.values, colLabels=["Seed","Accuracy","Balanced Acc.","Precision","Recall","F1","ROC-AUC"],
                     loc="center", cellLoc="center")
            fig.text(0.12, 0.20,
                     "Final scores are computed on the untouched 20% test set after "
                     "candidate selection and baseline comparison.",
                     fontsize=11)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

            fig = plt.figure(figsize=(8.27, 11.69))
            page_title(fig, "6. Conclusions")
            best = finals.loc[finals["roc_auc"].idxmax()]
            fig.text(0.12, 0.82,
                     f"Highest test ROC-AUC: {best['roc_auc']:.4f} "
                     f"(seed {int(best['seed'])}).",
                     fontsize=12)
            fig.text(0.12, 0.74,
                     f"Test accuracy: {best['accuracy']:.4f}; "
                     f"F1: {best['f1']:.4f}; recall: {best['recall']:.4f}; "
                     f"precision: {best['precision']:.4f}.",
                     fontsize=11)
            fig.text(0.12, 0.62,
                     "Interpretation is based on actual execution outputs. "
                     "The report should be read with the imbalanced target distribution "
                     "and business cost of false negatives in mind.",
                     fontsize=11)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

    print(pdf_path)


if __name__ == "__main__":
    main()
