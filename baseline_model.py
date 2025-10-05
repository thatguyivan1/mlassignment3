
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
import numpy as np


def train_baseline(X_train, y_train, random_state=42):
    # Grid search for optimised architecture (single hidden layer only)
    param_grid = {'hidden_layer_sizes': [(25,), (50,), (100,)]}

    #base  config
    clf = MLPClassifier(
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.2,
        n_iter_no_change=10,
        tol=0.001,
        random_state=random_state,
        solver='adam',
        alpha=0.0001,  # L2
        learning_rate='adaptive',
        learning_rate_init=0.001
    )

    # Use stratified CV for grid search on TRAINING SET ONLY
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)

    # Grid search with macro F1 scoring (weights all classes equally)
    grid = GridSearchCV(
        clf,
        param_grid,
        cv=cv,
        scoring='f1_macro',
        n_jobs=-1,
        verbose=0,
        return_train_score=True
    )

    grid.fit(X_train, y_train)
    return grid.best_estimator_, grid.best_params_, grid.cv_results_

def predict_baseline(model, X_test):
    return model.predict(X_test)

def get_baseline_probabilities(model, X_test):
    return model.predict_proba(X_test)