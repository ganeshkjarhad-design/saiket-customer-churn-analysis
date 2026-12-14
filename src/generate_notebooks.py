"""
Generate and execute Jupyter Notebooks for Tasks 1-5
SaiKet Systems Data Science Internship — Customer Churn Analysis and Prediction
Author: Ganesh Kailas Jarhad
"""

import ast
import base64
import contextlib
import io
from pathlib import Path
import nbformat as nbf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"


def make_nb(cells: list[tuple[str, str]], execute: bool = True) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb["metadata"]["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    ns = {"__name__": "__main__"}
    nb_cells = []
    exec_count = 1

    for kind, src in cells:
        if kind == "md":
            nb_cells.append(nbf.v4.new_markdown_cell(src))
        else:
            cell = nbf.v4.new_code_cell(src)
            if execute:
                buf = io.StringIO()
                outputs = []
                # Track any IPython.display.Image calls
                displayed_images = []

                def _capture_display(obj):
                    if hasattr(obj, "data") and isinstance(obj.data, bytes):
                        displayed_images.append(base64.b64encode(obj.data).decode("ascii"))
                    elif hasattr(obj, "to_string"):
                        buf.write(obj.to_string() + "\n")
                    else:
                        buf.write(repr(obj) + "\n")

                ns["display"] = _capture_display
                with contextlib.redirect_stdout(buf):
                    tree = ast.parse(src, mode="exec")
                    if tree.body and isinstance(tree.body[-1], ast.Expr):
                        if len(tree.body) > 1:
                            mod_prefix = ast.Module(body=tree.body[:-1], type_ignores=[])
                            exec(compile(mod_prefix, "<cell>", "exec"), ns)
                        expr = ast.Expression(body=tree.body[-1].value)
                        val = eval(compile(expr, "<cell>", "eval"), ns)
                        if val is not None:
                            if hasattr(val, "to_string"):
                                buf.write(val.to_string() + "\n")
                            else:
                                buf.write(repr(val) + "\n")
                    else:
                        exec(compile(tree, "<cell>", "exec"), ns)

                text_out = buf.getvalue()
                if text_out:
                    outputs.append(nbf.v4.new_output("stream", name="stdout", text=text_out))
                for b64_img in displayed_images:
                    outputs.append(
                        nbf.v4.new_output(
                            "display_data",
                            data={"image/png": b64_img, "text/plain": ["<IPython.core.display.Image object>"]},
                        )
                    )
                cell["execution_count"] = exec_count
                cell["outputs"] = outputs
                exec_count += 1
            nb_cells.append(cell)

    nb["cells"] = nb_cells
    return nb


def build_all_notebooks() -> None:
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)

    notebooks = {
        "01_data_preparation.ipynb": [
            ("md", "# Task 1: Data Preparation & Preprocessing\n**Student:** Ganesh Kailas Jarhad | **Company:** SaiKet Systems"),
            ("code", f"import sys\nfrom pathlib import Path\nimport pandas as pd\n\nROOT = Path(r'{PROJECT_ROOT}')\nsys.path.insert(0, str(ROOT))\nfrom src.data_preparation import load_raw_data, clean_dataset, run_data_preparation"),
            ("code", "raw_df = load_raw_data()\nprint('Raw Shape:', raw_df.shape)\nraw_df.head(5)"),
            ("code", "df_clean, stats = clean_dataset(raw_df)\nprint('Data Quality Summary:')\nfor k, v in stats.items():\n    print(f'  {k}: {v}')"),
            ("code", "final_stats = run_data_preparation()\nprint('Saved cleaned dataset & preprocessing pipeline.')\nprint('Train rows:', final_stats['train_rows'], 'Test rows:', final_stats['test_rows'])"),
        ],
        "02_exploratory_data_analysis.ipynb": [
            ("md", "# Task 2: Exploratory Data Analysis (EDA)\n**Student:** Ganesh Kailas Jarhad | **Company:** SaiKet Systems"),
            ("code", f"import sys\nfrom pathlib import Path\nimport pandas as pd\nfrom IPython.display import Image\n\nROOT = Path(r'{PROJECT_ROOT}')\nsys.path.insert(0, str(ROOT))\ndf = pd.read_csv(ROOT / 'dataset' / 'telco_churn_cleaned.csv')\nprint('Cleaned Dataset Shape:', df.shape)\nprint('Overall Churn Rate:', round(df['ChurnBinary'].mean() * 100, 2), '%')"),
            ("code", "df[['tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen', 'ChurnBinary']].describe().T"),
            ("code", "from src.eda_analysis import run_eda\nmetrics = run_eda()\nprint('Contract Churn Rates:', metrics['contract'])"),
            ("code", "for img_name in ['01_overall_churn_rate.png', '04_tenure_distribution_churn.png', '05_churn_by_contract.png', '06_churn_by_payment_method.png']:\n    display(Image(filename=str(ROOT / 'visualizations' / img_name)))"),
        ],
        "03_customer_segmentation.ipynb": [
            ("md", "# Task 3: Customer Segmentation\n**Student:** Ganesh Kailas Jarhad | **Company:** SaiKet Systems"),
            ("code", f"import sys\nfrom pathlib import Path\nimport pandas as pd\nfrom IPython.display import Image\n\nROOT = Path(r'{PROJECT_ROOT}')\nsys.path.insert(0, str(ROOT))\nfrom src.customer_segmentation import run_segmentation\nsummary = run_segmentation()\nsummary"),
            ("code", "hv = pd.read_csv(ROOT / 'reports' / 'high_value_at_risk_summary.csv')\nhv"),
            ("code", "for img_name in ['11_segmentation_elbow_silhouette.png', '12_customer_segments_scatter.png', '13_segment_churn_comparison.png']:\n    display(Image(filename=str(ROOT / 'visualizations' / img_name)))"),
        ],
        "04_churn_prediction_modeling.ipynb": [
            ("md", "# Task 4: Churn Prediction Modeling & Hyperparameter Tuning\n**Student:** Ganesh Kailas Jarhad | **Company:** SaiKet Systems"),
            ("code", f"import sys, json\nfrom pathlib import Path\nimport pandas as pd\n\nROOT = Path(r'{PROJECT_ROOT}')\nsys.path.insert(0, str(ROOT))\ncomp = pd.read_csv(ROOT / 'reports' / 'model_comparison.csv')\ncomp"),
            ("code", "with open(ROOT / 'models' / 'best_model_info.json', 'r') as f:\n    best_info = json.load(f)\nbest_info"),
        ],
        "05_model_evaluation_interpretation.ipynb": [
            ("md", "# Task 5: Model Evaluation & Interpretation\n**Student:** Ganesh Kailas Jarhad | **Company:** SaiKet Systems"),
            ("code", f"import sys\nfrom pathlib import Path\nimport pandas as pd\nfrom IPython.display import Image\n\nROOT = Path(r'{PROJECT_ROOT}')\nsys.path.insert(0, str(ROOT))\nfrom src.model_evaluation import run_evaluation\neval_res = run_evaluation()\neval_res"),
            ("code", "feat_imp = pd.read_csv(ROOT / 'reports' / 'feature_importance.csv')\nfeat_imp.head(15)"),
            ("code", "for img_name in ['14_confusion_matrix.png', '15_roc_curve_comparison.png', '16_feature_importance.png', '17_model_comparison_metrics.png']:\n    display(Image(filename=str(ROOT / 'visualizations' / img_name)))"),
        ],
    }

    for fname, cells in notebooks.items():
        nb_path = NOTEBOOKS_DIR / fname
        print(f"Executing {fname}...")
        nb = make_nb(cells, execute=True)
        with open(nb_path, "w", encoding="utf-8") as f:
            nbf.write(nb, f)
        print(f"Completed {fname}.")


if __name__ == "__main__":
    build_all_notebooks()
