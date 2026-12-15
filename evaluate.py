from sklearn.metrics import accuracy_score, classification_report

def evaluate_model(y_true, y_pred):
    accuracy = accuracy_score(y_true, y_pred)

    print("Model Evaluation")
    print("----------------")
    print("Accuracy:", accuracy)

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))
