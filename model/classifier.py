from abc import ABC, abstractmethod
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, precision_score, recall_score, f1_score
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import joblib


class GripClassifier(ABC):
    def __init__(self, df):
        #keep some data aside to test the model
        self.df = pd.DataFrame(df).copy()
        self.train_df, self.test_df = train_test_split(
            self.df,
            test_size=0.2,
            random_state=42,
            stratify=self.df["success"],
        )
        #Each classifier sets its own model
        self.model = None
        self.split_metrics = []
        self.validation_metrics = {}
        self.validation_confusion_matrix = None
    
    @abstractmethod
    def train(self):
        pass

    @abstractmethod
    def predict(self, pose):
        pass
    
    def train_repeated(self, n_splits=3, seed=42):
        """Reuse each subclass's train() on at least three random 80/20 splits."""
        if n_splits < 3:
            raise ValueError("Use at least three random 80/20 splits.")

        self.split_metrics = []
        self.validation_metrics = {}
        self.validation_confusion_matrix = None

        #repeat training with different splits of the data
        for index in range(n_splits):
            split_seed = seed + index
            self.train_df, self.test_df = train_test_split(
                self.df, test_size=0.2, random_state=split_seed,
                stratify=self.df["success"]
            )

            #start with a fresh model for each split
            self.model = clone(self.model)
            estimator = self.model.steps[-1][1]
            if "random_state" in estimator.get_params():
                estimator.set_params(random_state=split_seed)

            actual = self.test_df["success"]
            if self.train_df["success"].nunique() != 2 or actual.nunique() != 2:
                raise ValueError("Each train/test split must contain both classes.")

            #train the classifier and predict the test results
            accuracy = self.train()
            predicted = self.model.predict(self.test_df.drop(columns="success"))

            self.split_metrics.append({
                "seed": split_seed,
                "train_size": len(self.train_df),
                "test_size": len(self.test_df),
                "accuracy": float(accuracy),
                "precision": precision_score(actual, predicted, zero_division=0),
                "recall": recall_score(actual, predicted, zero_division=0),
                "f1": f1_score(actual, predicted, zero_division=0),
            })

            #add this split to the combined confusion matrix
            matrix = confusion_matrix(actual, predicted, labels=[0, 1])
            if self.validation_confusion_matrix is None:
                self.validation_confusion_matrix = matrix
            else:
                self.validation_confusion_matrix += matrix

        #average the scores across all splits
        metrics = pd.DataFrame(self.split_metrics)
        self.validation_metrics = metrics[["accuracy", "precision", "recall", "f1"]].mean().to_dict()
        self.validation_metrics["accuracy_std"] = float(metrics["accuracy"].std())

        #Train the final model on all the data
        self.model = clone(self.model)
        estimator = self.model.steps[-1][1]
        if "random_state" in estimator.get_params():
            estimator.set_params(random_state=seed)
        self.model.fit(self.df.drop(columns="success"), self.df["success"])

        return float(self.validation_metrics["accuracy"])

    def get_confusion_matrix(self):
        if self.validation_confusion_matrix is None:
            raise RuntimeError("Run train_repeated() first.")

        return self.validation_confusion_matrix.copy()

    def save(self, path):
        #save the trained model to a file
        joblib.dump(self.model, path)

    def load(self, path):
        #Load a saved model
        self.model = joblib.load(path)

class LogisticRegressionClassifier(GripClassifier):
    def __init__(self, df):
        super().__init__(df)
        self.model = make_pipeline(StandardScaler(), LogisticRegression())

    def train(self):
        #separate the labels from the features
        x_train = self.train_df.drop(columns="success")
        y_train = self.train_df["success"]
        x_test = self.test_df.drop(columns="success")
        y_test = self.test_df["success"]

        #Train the model and score its predictions
        self.model.fit(x_train, y_train)
        predictions = self.model.predict(x_test)
        return accuracy_score(y_test, predictions)

    def predict(self, pose):
        #get the features from the pose or use the values given
        features = pose.to_features() if hasattr(pose, "to_features") else pose
        feature_columns = self.train_df.drop(columns="success").columns
        sample = pd.DataFrame([features], columns=feature_columns)
        return bool(self.model.predict(sample)[0])


class SVMClassifier(GripClassifier):
    def __init__(self, df):
        super().__init__(df)
        self.model = make_pipeline(StandardScaler(), SVC())

    def train(self):
        #Train on the features and test on the held out rows
        x_train = self.train_df.drop(columns="success")
        y_train = self.train_df["success"]
        x_test = self.test_df.drop(columns="success")
        y_test = self.test_df["success"]

        self.model.fit(x_train, y_train)
        return accuracy_score(y_test, self.model.predict(x_test))

    def predict(self, pose):
        #get the features from the pose or use the values given
        features = pose.to_features() if hasattr(pose, "to_features") else pose
        feature_columns = self.train_df.drop(columns="success").columns
        sample = pd.DataFrame([features], columns=feature_columns)
        return bool(self.model.predict(sample)[0])


class NeuralNetworkClassifier(GripClassifier):
    def __init__(self, df):
        super().__init__(df)
        self.model = make_pipeline(StandardScaler(), MLPClassifier())

    def train(self):
        #train on the features and test on the held out rows
        x_train = self.train_df.drop(columns="success")
        y_train = self.train_df["success"]
        x_test = self.test_df.drop(columns="success")
        y_test = self.test_df["success"]

        self.model.fit(x_train, y_train)
        return accuracy_score(y_test, self.model.predict(x_test))

    def predict(self, pose):
        #Get the features from the pose or use the values given
        features = pose.to_features() if hasattr(pose, "to_features") else pose
        feature_columns = self.train_df.drop(columns="success").columns
        sample = pd.DataFrame([features], columns=feature_columns)
        return bool(self.model.predict(sample)[0])


