"""
Model training: Logistic Regression baseline → Random Forest → XGBoost champion.
Run: python src/train.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.preprocess import load_and_preprocess
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score,
                              classification_report, confusion_matrix)
import xgboost as xgb
import joblib, json, numpy as np

def evaluate(name, model, X_test, y_test):
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    metrics = {
        'model':    name,
        'accuracy': round(accuracy_score(y_test, y_pred), 4),
        'roc_auc':  round(roc_auc_score(y_test, y_proba), 4),
        'f1_score': round(f1_score(y_test, y_pred), 4),
    }
    print(f"\n{'─'*50}")
    print(f"  {name}")
    print(f"  Accuracy : {metrics['accuracy']:.4f}")
    print(f"  ROC-AUC  : {metrics['roc_auc']:.4f}")
    print(f"  F1 Score : {metrics['f1_score']:.4f}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['Stay','Churn'])}")
    return metrics

def train():
    print("Loading and preprocessing data...")
    X_train, X_test, y_train, y_test, scaler, features = load_and_preprocess()

    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, C=1.0),
        'Random Forest':       RandomForestClassifier(n_estimators=200, max_depth=8,
                                                       min_samples_leaf=5, random_state=42, n_jobs=-1),
        'Gradient Boosting':   GradientBoostingClassifier(n_estimators=200, learning_rate=0.05,
                                                            max_depth=5, random_state=42),
        'XGBoost':             xgb.XGBClassifier(n_estimators=300, learning_rate=0.05,
                                                   max_depth=6, subsample=0.8,
                                                   colsample_bytree=0.8, use_label_encoder=False,
                                                   eval_metric='logloss', random_state=42, n_jobs=-1),
    }

    all_metrics, best_auc, best_name, best_model = [], 0, '', None

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        m = evaluate(name, model, X_test, y_test)
        all_metrics.append(m)
        if m['roc_auc'] > best_auc:
            best_auc, best_name, best_model = m['roc_auc'], name, model

    # Save champion
    print(f"\n{'═'*50}")
    print(f"  🏆 Champion: {best_name} (ROC-AUC: {best_auc:.4f})")
    joblib.dump(best_model, 'models/champion_model.pkl')
    with open('models/metrics.json', 'w') as f:
        json.dump({'champion': best_name, 'all_results': all_metrics}, f, indent=2)
    print(f"  Model saved → models/champion_model.pkl")

    # Feature importance (XGBoost)
    if hasattr(best_model, 'feature_importances_'):
        imp = sorted(zip(features, best_model.feature_importances_),
                     key=lambda x: x[1], reverse=True)[:15]
        print(f"\n  Top 10 Features:")
        for feat, score in imp[:10]:
            bar = '█' * int(score * 200)
            print(f"    {feat:<35} {bar} {score:.4f}")

if __name__ == '__main__':
    train()
