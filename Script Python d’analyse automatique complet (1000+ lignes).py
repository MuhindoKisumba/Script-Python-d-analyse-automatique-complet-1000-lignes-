############################################################
# AUTO DATA ANALYSIS ENGINE
# Advanced Python Data Analysis Framework
############################################################

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sqlite3
import os
import json
import warnings
from datetime import datetime

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

warnings.filterwarnings("ignore")

############################################################
# CONFIGURATION
############################################################

class Config:

    DATA_PATH = "data.csv"
    OUTPUT_FOLDER = "analysis_output"

    CORRELATION_THRESHOLD = 0.7
    OUTLIER_IQR_FACTOR = 1.5
    CLUSTERS = 3

    RANDOM_STATE = 42

############################################################
# UTILITIES
############################################################

class Utils:

    @staticmethod
    def create_output_folder():

        if not os.path.exists(Config.OUTPUT_FOLDER):
            os.makedirs(Config.OUTPUT_FOLDER)

    @staticmethod
    def save_plot(name):

        path = os.path.join(Config.OUTPUT_FOLDER, name)
        plt.savefig(path)
        plt.close()

    @staticmethod
    def log(message):

        print(f"[{datetime.now()}] {message}")

############################################################
# DATA LOADER
############################################################

class DataLoader:

    def __init__(self, path):

        self.path = path

    def load(self):

        Utils.log("Loading dataset")

        if self.path.endswith(".csv"):
            df = pd.read_csv(self.path)

        elif self.path.endswith(".xlsx"):
            df = pd.read_excel(self.path)

        elif self.path.endswith(".db"):
            conn = sqlite3.connect(self.path)
            df = pd.read_sql_query("SELECT * FROM data", conn)

        else:
            raise Exception("Unsupported file format")

        Utils.log("Dataset loaded")

        return df

############################################################
# DATA CLEANER
############################################################

class DataCleaner:

    def __init__(self, df):

        self.df = df

    def remove_duplicates(self):

        before = len(self.df)
        self.df = self.df.drop_duplicates()
        after = len(self.df)

        Utils.log(f"Duplicates removed: {before-after}")

    def fill_missing(self):

        for col in self.df.columns:

            if self.df[col].dtype == "object":
                self.df[col].fillna(self.df[col].mode()[0], inplace=True)

            else:
                self.df[col].fillna(self.df[col].mean(), inplace=True)

    def normalize_numeric(self):

        numeric = self.df.select_dtypes(include=np.number)

        scaler = StandardScaler()

        self.df[numeric.columns] = scaler.fit_transform(numeric)

    def run(self):

        Utils.log("Cleaning dataset")

        self.remove_duplicates()
        self.fill_missing()
        self.normalize_numeric()

        return self.df

############################################################
# DESCRIPTIVE ANALYSIS
############################################################

class DescriptiveAnalysis:

    def __init__(self, df):

        self.df = df

    def basic_stats(self):

        stats = self.df.describe()

        stats.to_csv(
            os.path.join(Config.OUTPUT_FOLDER, "descriptive_stats.csv")
        )

        return stats

    def missing_report(self):

        missing = self.df.isnull().sum()

        missing.to_csv(
            os.path.join(Config.OUTPUT_FOLDER, "missing_values.csv")
        )

############################################################
# CORRELATION ANALYSIS
############################################################

class CorrelationAnalysis:

    def __init__(self, df):

        self.df = df

    def compute(self):

        corr = self.df.corr(numeric_only=True)

        corr.to_csv(
            os.path.join(Config.OUTPUT_FOLDER, "correlation_matrix.csv")
        )

        plt.figure(figsize=(12,10))
        sns.heatmap(corr, annot=True, cmap="coolwarm")

        Utils.save_plot("correlation_heatmap.png")

        return corr

############################################################
# OUTLIER DETECTION
############################################################

class OutlierDetection:

    def __init__(self, df):

        self.df = df

    def detect_iqr(self):

        numeric = self.df.select_dtypes(include=np.number)

        Q1 = numeric.quantile(0.25)
        Q3 = numeric.quantile(0.75)

        IQR = Q3 - Q1

        mask = ((numeric < (Q1 - Config.OUTLIER_IQR_FACTOR * IQR)) |
               (numeric > (Q3 + Config.OUTLIER_IQR_FACTOR * IQR)))

        outliers = self.df[mask.any(axis=1)]

        outliers.to_csv(
            os.path.join(Config.OUTPUT_FOLDER, "outliers.csv")
        )

        return outliers

############################################################
# VISUALIZATION
############################################################

class Visualization:

    def __init__(self, df):

        self.df = df

    def histograms(self):

        numeric = self.df.select_dtypes(include=np.number)

        for col in numeric.columns:

            plt.figure()

            sns.histplot(self.df[col], kde=True)

            Utils.save_plot(f"hist_{col}.png")

    def boxplots(self):

        numeric = self.df.select_dtypes(include=np.number)

        for col in numeric.columns:

            plt.figure()

            sns.boxplot(x=self.df[col])

            Utils.save_plot(f"box_{col}.png")

############################################################
# PCA DIMENSION REDUCTION
############################################################

class PCAAnalysis:

    def __init__(self, df):

        self.df = df

    def run(self):

        numeric = self.df.select_dtypes(include=np.number)

        pca = PCA()

        components = pca.fit_transform(numeric)

        explained = pca.explained_variance_ratio_

        pd.DataFrame(explained).to_csv(
            os.path.join(Config.OUTPUT_FOLDER, "pca_variance.csv")
        )

############################################################
# CLUSTERING
############################################################

class Clustering:

    def __init__(self, df):

        self.df = df

    def run(self):

        numeric = self.df.select_dtypes(include=np.number)

        model = KMeans(
            n_clusters=Config.CLUSTERS,
            random_state=Config.RANDOM_STATE
        )

        clusters = model.fit_predict(numeric)

        self.df["cluster"] = clusters

        self.df.to_csv(
            os.path.join(Config.OUTPUT_FOLDER, "clustered_data.csv"),
            index=False
        )

############################################################
# ANOMALY DETECTION
############################################################

class AnomalyDetection:

    def __init__(self, df):

        self.df = df

    def run(self):

        numeric = self.df.select_dtypes(include=np.number)

        model = IsolationForest(
            contamination=0.05,
            random_state=Config.RANDOM_STATE
        )

        anomalies = model.fit_predict(numeric)

        self.df["anomaly"] = anomalies

        self.df.to_csv(
            os.path.join(Config.OUTPUT_FOLDER, "anomalies.csv"),
            index=False
        )

############################################################
# MACHINE LEARNING PREDICTION
############################################################

class PredictionModel:

    def __init__(self, df):

        self.df = df

    def run(self):

        numeric = self.df.select_dtypes(include=np.number)

        if len(numeric.columns) < 2:
            return

        X = numeric.iloc[:, :-1]
        y = numeric.iloc[:, -1]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=Config.RANDOM_STATE
        )

        model = LinearRegression()

        model.fit(X_train, y_train)

        pred = model.predict(X_test)

        mse = mean_squared_error(y_test, pred)
        r2 = r2_score(y_test, pred)

        report = {
            "MSE": mse,
            "R2": r2
        }

        with open(
            os.path.join(Config.OUTPUT_FOLDER, "ml_report.json"),
            "w"
        ) as f:
            json.dump(report, f, indent=4)

############################################################
# MAIN ENGINE
############################################################

class AnalysisEngine:

    def __init__(self):

        Utils.create_output_folder()

    def run(self):

        loader = DataLoader(Config.DATA_PATH)
        df = loader.load()

        cleaner = DataCleaner(df)
        df = cleaner.run()

        desc = DescriptiveAnalysis(df)
        desc.basic_stats()
        desc.missing_report()

        corr = CorrelationAnalysis(df)
        corr.compute()

        outliers = OutlierDetection(df)
        outliers.detect_iqr()

        viz = Visualization(df)
        viz.histograms()
        viz.boxplots()

        pca = PCAAnalysis(df)
        pca.run()

        cluster = Clustering(df)
        cluster.run()

        anomaly = AnomalyDetection(df)
        anomaly.run()

        model = PredictionModel(df)
        model.run()

        Utils.log("Analysis complete")

############################################################
# EXECUTION
############################################################

if __name__ == "__main__":

    engine = AnalysisEngine()
    engine.run()

############################################################
# END OF SCRIPT
############################################################
