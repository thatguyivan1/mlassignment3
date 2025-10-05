

from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate, StratifiedKFold
from collections import Counter
import numpy as np
import warnings


class IncrementalNeuralNet:

    def __init__(self, random_state=42):
        self.hidden_neurons = 0  # Start with no hidden layer
        self.active_classes = []
        self.performance_history = []
        self.growthl = []  # Tracking architecture growth
        self.total_stages = 0  # total training iterations
        self.random_state = random_state
        self.final_model = None
        self.class_order = None

    def train_incremental(self, X_train, y_train, class_order=None):

        # class order determination:
        if class_order is None:
            class_counts = Counter(y_train)
            class_order = [cls for cls, _ in sorted(class_counts.items(), key=lambda x: x[1])]

        self.class_order = class_order

        # Step 1: Start with 2 minority classes
        self.active_classes = class_order[:2]
        self.best_val = 0

        # Step 2: Train on initial classes and gradually add more
        for new_class_idx in range(2, len(class_order)):
            # Train current configuration on ALL ACTIVE CLASSES
            iterations = 0
            stage_start_neurons = self.hidden_neurons

            while True:  # looping until ready for next class
                iterations += 1
                self.total_stages += 1

                #  subset of data with currently active classes
                mask = np.isin(y_train, self.active_classes)
                X_subset = X_train[mask]
                y_subset = y_train[mask]

                clf = self._create_model()

                # Get both train and validation scores (ON TRAINING DATA ONLY)
                n_splits = min(3, len(np.unique(y_subset)))

                if n_splits < 2:
                    # Too few classes/samples for stratified CV, use regular train/val split
                    from sklearn.model_selection import train_test_split
                    X_tr, X_val, y_tr, y_val = train_test_split(X_subset, y_subset, test_size=0.2, random_state=self.random_state, stratify=y_subset)
                    clf.fit(X_tr, y_tr)
                    train_score = clf.score(X_tr, y_tr)
                    val_score = clf.score(X_val, y_val)
                else:
                    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        cv_results = cross_validate(clf, X_subset, y_subset, scoring='f1_macro', cv=cv, return_train_score=True, error_score='raise')
                    train_score = cv_results['train_score'].mean()
                    val_score = cv_results['test_score'].mean()

                self.performance_history.append({
                    'stage': self.total_stages,
                    'classes': len(self.active_classes),
                    'neurons': self.hidden_neurons,
                    'train_score': train_score,
                    'val_score': val_score
                })

                prev_best = self.best_val
                self.best_val = max(self.best_val, val_score)

                #DECISION
                if self._is_underfitting(train_score, val_score) and self.hidden_neurons < 100:
                    self.hidden_neurons += 1
                elif (self._is_overfitting(train_score, val_score) or
                      self._is_stagnating(val_score) or
                      val_score >= 0.8):

                    self.best_val = 0
                    break

                if self.hidden_neurons > 200:
                    break
                if iterations > 50:
                    break

            self.growthl.append({
                'classes': len(self.active_classes),
                'hidden_neurons': self.hidden_neurons,
                'stages_for_class': iterations,
                'neurons_added': self.hidden_neurons - stage_start_neurons,
                'final_val_score': val_score
            })

            if new_class_idx < len(class_order):
                self.active_classes.append(class_order[new_class_idx])

        # Step 3: Train final model on all classes with discovered architecture
        self._train_final_model(X_train, y_train)

        return self

    def _create_model(self):
        """Create model based on current architecture."""
        if self.hidden_neurons == 0:
            return LogisticRegression(
                multi_class='multinomial',
                solver='lbfgs',
                max_iter=200,
                random_state=self.random_state
            )
        else:
            return MLPClassifier(
                hidden_layer_sizes=(self.hidden_neurons,),
                max_iter=200,
                early_stopping=True,
                validation_fraction=0.2,
                n_iter_no_change=10,
                random_state=self.random_state,
                solver='adam',
                alpha=0.0001,
                learning_rate='adaptive'
            )

    def _train_final_model(self, X_train, y_train):
        self.final_model = self._create_model()
        self.final_model.fit(X_train, y_train)

    def _is_underfitting(self, train_score, val_score):
        return (val_score < 0.60 and (train_score - val_score) < 0.05) or train_score < 0.65

    def _is_overfitting(self, train_score, val_score):
        return (train_score - val_score) > 0.15

    def _is_stagnating(self, val_score):
        if not hasattr(self, 'best_val') or self.best_val == 0:
            return False
        return (val_score - self.best_val) < 0.005

    def predict(self, X_test):
        if self.final_model is None:
            raise ValueError("Model must be trained before prediction")
        return self.final_model.predict(X_test)

    def predict_proba(self, X_test):
        if self.final_model is None:
            raise ValueError("Model must be trained before prediction")
        return self.final_model.predict_proba(X_test)

    def get_architecture_summary(self):
        return {
            'final_hidden_neurons': self.hidden_neurons,
            'total_stages': self.total_stages,
            'growth_log': self.growthl,
            'active_classes': self.active_classes
        }