import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_curve, auc
from sklearn.model_selection import learning_curve

# Always resolve figures/ relative to this file, not the working directory.
# This means the script works correctly whether you run it from the project root,
# from inside src/, or from anywhere else.
FIGURES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'reports', 'figures')
os.makedirs(FIGURES_DIR, exist_ok=True)


def _fig_path(filename: str) -> str:
    """Return the absolute path for a figure file."""
    return os.path.join(FIGURES_DIR, filename)


def plot_confusion_matrix(y_test, y_pred, model_name):
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix: {model_name}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(_fig_path(f'{model_name.lower().replace(" ", "_")}_cm.png'))
    plt.close()


def plot_learning_curves(model, X, y, model_name):
    train_sizes, train_scores, test_scores = learning_curve(
        model, X, y, cv=5, n_jobs=-1, train_sizes=np.linspace(0.1, 1.0, 5)
    )

    plt.figure(figsize=(8, 5))
    plt.plot(train_sizes, np.mean(train_scores, axis=1), 'o-', label="Training Score")
    plt.plot(train_sizes, np.mean(test_scores, axis=1), 'o-', label="Cross-validation Score")
    plt.title(f"Learning Curve: {model_name}")
    plt.xlabel("Training Examples")
    plt.ylabel("Score")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig(_fig_path(f'{model_name.lower().replace(" ", "_")}_learning_curve.png'))
    plt.close()


def plot_feature_importance(model, features, model_name):
    # Only works for tree-based models like Random Forest
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[-10:]  # Top 10

        plt.figure(figsize=(10, 6))
        plt.title(f'Top 10 Feature Importances: {model_name}')
        plt.barh(range(len(indices)), importances[indices], align='center')
        plt.yticks(range(len(indices)), [features[i] for i in indices])
        plt.xlabel('Relative Importance')
        plt.tight_layout()
        plt.savefig(_fig_path(f'{model_name.lower().replace(" ", "_")}_features.png'))
        plt.close()

def full_model_eval(model, X_train, X_test, y_train, y_test, columns, model_name):
    y_pred = model.predict(X_test)
    
    print(f"\n{'='*20} {model_name} EVALUATION {'='*20}")
    print(f"Training Accuracy: {model.score(X_train, y_train):.4f}")
    print(f"Test Accuracy: {model.score(X_test, y_test):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Generate Plots
    plot_confusion_matrix(y_test, y_pred, model_name)
    plot_learning_curves(model, X_train, y_train, model_name)
    plot_feature_importance(model, columns, model_name)


def plot_roc_curve(y_true, y_proba, title="ROC Curve"):
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
    plt.plot([0,1],[0,1], linestyle='--')
    plt.title(title)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.show()