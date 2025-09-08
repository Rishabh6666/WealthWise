import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

def evaluation_report(file="test_results.csv"):
    # Load the data
    df = pd.read_csv(file)
    y_true = df["Known Trend"]
    y_pred = df["Predicted Trend"]

    labels = sorted(list(set(y_true) | set(y_pred)))

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=[f"Actual {l}" for l in labels],
                            columns=[f"Predicted {l}" for l in labels])
    
    # Print Confusion Matrix
    print("\n================ Confusion Matrix =================\n")
    print(cm_df.to_string())
    print("\n==================================================\n")

    # Classification Report (per-class metrics + support)
    report_dict = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    report_df = pd.DataFrame(report_dict).T

    # Add overall Accuracy row
    accuracy = accuracy_score(y_true, y_pred)
    report_df.loc["accuracy"] = [accuracy, None, None, len(y_true)]

    # Rename columns for clarity
    report_df = report_df.rename(columns={
        "precision": "Precision",
        "recall": "Recall",
        "f1-score": "F1 Score",
        "support": "Support"
    })
    report_df = report_df[["Precision", "Recall", "F1 Score", "Support"]]

    # Round for clean presentation
    report_df = report_df.round(4)

    # Print Classification Metrics
    print("\n================ Classification Metrics =================\n")
    print(report_df.to_string())
    print("\n========================================================\n")

    # Summary
    print("\n================ Evaluation Summary =================\n")
    print(f"Total samples: {len(y_true)}")
    print(f"Classes evaluated: {labels}")
    print(f"Overall Accuracy: {accuracy:.4f}")
    print("Macro and Weighted averages available in the table above.")
    print("\n======================================================\n")

# Run the evaluation
evaluation_report("test_results.csv")
