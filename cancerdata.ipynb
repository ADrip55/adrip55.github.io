{
 "cells": [
  {
   "cell_type": "markdown",
   "id": "q1-title",
   "metadata": {},
   "source": [
    "# Question 1 · Cancer diagnosis using machine learning\n",
    "\n",
    "CS 4661 · Homework 3\n",
    "\n",
    "All three classifiers use the same nine numerical features and the same test cases. A diagnosis of 1 means malignant and 0 means benign."
   ]
  },
  {
   "cell_type": "markdown",
   "id": "q1-load-heading",
   "metadata": {},
   "source": [
    "## A. Load and inspect the dataset"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 1,
   "id": "q1-load-code",
   "metadata": {},
   "outputs": [
    {
     "output_type": "stream",
     "name": "stdout",
     "text": [
      "Dataset shape: (150, 10)\n",
      "<class 'pandas.core.frame.DataFrame'>\n",
      "RangeIndex: 150 entries, 0 to 149\n",
      "Data columns (total 10 columns):\n",
      " #   Column                       Non-Null Count  Dtype\n",
      "---  ------                       --------------  -----\n",
      " 0   Clump_Thickness              150 non-null    int64\n",
      " 1   Uniformity_of_Cell_Size      150 non-null    int64\n",
      " 2   Uniformity_of_Cell_Shape     150 non-null    int64\n",
      " 3   Marginal_Adhesion            150 non-null    int64\n",
      " 4   Single_Epithelial_Cell_Size  150 non-null    int64\n",
      " 5   Bare_Nuclei                  150 non-null    int64\n",
      " 6   Bland_Chromatin              150 non-null    int64\n",
      " 7   Normal_Nucleoli              150 non-null    int64\n",
      " 8   Mitoses                      150 non-null    int64\n",
      " 9   Malignant_Cancer             150 non-null    int64\n",
      "dtypes: int64(10)\n",
      "memory usage: 11.8 KB\n"
     ]
    },
    {
     "output_type": "display_data",
     "data": {
      "text/plain": "   Clump_Thickness  Uniformity_of_Cell_Size  ...  Mitoses  Malignant_Cancer\n0                5                        1  ...        1                 0\n1                5                        4  ...        1                 0\n2                3                        1  ...        1                 0\n3                6                        8  ...        1                 0\n4                4                        1  ...        1                 0\n\n[5 rows x 10 columns]",
      "text/html": "<div>\n<style scoped>\n    .dataframe tbody tr th:only-of-type {\n        vertical-align: middle;\n    }\n\n    .dataframe tbody tr th {\n        vertical-align: top;\n    }\n\n    .dataframe thead th {\n        text-align: right;\n    }\n</style>\n<table border=\"1\" class=\"dataframe\">\n  <thead>\n    <tr style=\"text-align: right;\">\n      <th></th>\n      <th>Clump_Thickness</th>\n      <th>Uniformity_of_Cell_Size</th>\n      <th>Uniformity_of_Cell_Shape</th>\n      <th>Marginal_Adhesion</th>\n      <th>Single_Epithelial_Cell_Size</th>\n      <th>Bare_Nuclei</th>\n      <th>Bland_Chromatin</th>\n      <th>Normal_Nucleoli</th>\n      <th>Mitoses</th>\n      <th>Malignant_Cancer</th>\n    </tr>\n  </thead>\n  <tbody>\n    <tr>\n      <th>0</th>\n      <td>5</td>\n      <td>1</td>\n      <td>1</td>\n      <td>1</td>\n      <td>2</td>\n      <td>1</td>\n      <td>3</td>\n      <td>1</td>\n      <td>1</td>\n      <td>0</td>\n    </tr>\n    <tr>\n      <th>1</th>\n      <td>5</td>\n      <td>4</td>\n      <td>4</td>\n      <td>5</td>\n      <td>7</td>\n      <td>10</td>\n      <td>3</td>\n      <td>2</td>\n      <td>1</td>\n      <td>0</td>\n    </tr>\n    <tr>\n      <th>2</th>\n      <td>3</td>\n      <td>1</td>\n      <td>1</td>\n      <td>1</td>\n      <td>2</td>\n      <td>2</td>\n      <td>3</td>\n      <td>1</td>\n      <td>1</td>\n      <td>0</td>\n    </tr>\n    <tr>\n      <th>3</th>\n      <td>6</td>\n      <td>8</td>\n      <td>8</td>\n      <td>1</td>\n      <td>3</td>\n      <td>4</td>\n      <td>3</td>\n      <td>7</td>\n      <td>1</td>\n      <td>0</td>\n    </tr>\n    <tr>\n      <th>4</th>\n      <td>4</td>\n      <td>1</td>\n      <td>1</td>\n      <td>3</td>\n      <td>2</td>\n      <td>1</td>\n      <td>3</td>\n      <td>1</td>\n      <td>1</td>\n      <td>0</td>\n    </tr>\n  </tbody>\n</table>\n</div>"
     },
     "metadata": {}
    }
   ],
   "source": [
    "import numpy as np\n",
    "from pathlib import Path\n",
    "\n",
    "import pandas as pd\n",
    "from sklearn.ensemble import RandomForestClassifier\n",
    "from sklearn.metrics import accuracy_score\n",
    "from sklearn.model_selection import train_test_split\n",
    "from sklearn.tree import DecisionTreeClassifier\n",
    "from sklearn.utils import resample\n",
    "\n",
    "cancer_url = \"https://github.com/mpourhoma/CS4661/raw/master/Cancer.csv\"\n",
    "if Path(\"Cancer.csv\").is_file():\n",
    "    df = pd.read_csv(\"Cancer.csv\")\n",
    "else:\n",
    "    df = pd.read_csv(cancer_url)\n",
    "print(\"Dataset shape:\", df.shape)\n",
    "display(df.head())\n",
    "df.info()"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "q1-split-heading",
   "metadata": {},
   "source": [
    "## B. Create the feature matrix and split the data"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 2,
   "id": "q1-split-code",
   "metadata": {},
   "outputs": [
    {
     "output_type": "stream",
     "name": "stdout",
     "text": [
      "Training rows: 97\n",
      "Testing rows: 53\n"
     ]
    }
   ],
   "source": [
    "# The last column is the binary cancer diagnosis label; the first nine columns are features.\n",
    "X = df.iloc[:, :-1]\n",
    "y = df.iloc[:, -1]\n",
    "\n",
    "X_train, X_test, y_train, y_test = train_test_split(\n",
    "    X, y, test_size=0.35, random_state=3\n",
    ")\n",
    "print(\"Training rows:\", len(X_train))\n",
    "print(\"Testing rows:\", len(X_test))"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "q1-tree-heading",
   "metadata": {},
   "source": [
    "## C. Decision Tree Classifier"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 3,
   "id": "q1-tree-code",
   "metadata": {},
   "outputs": [
    {
     "output_type": "stream",
     "name": "stdout",
     "text": [
      "Decision Tree accuracy: 83.02% (44/53 correct)\n"
     ]
    }
   ],
   "source": [
    "my_DecisionTree = DecisionTreeClassifier(random_state=3)\n",
    "my_DecisionTree.fit(X_train, y_train)\n",
    "y_pred_tree = my_DecisionTree.predict(X_test)\n",
    "\n",
    "tree_accuracy = accuracy_score(y_test, y_pred_tree)\n",
    "print(f\"Decision Tree accuracy: {tree_accuracy:.2%} ({(y_pred_tree == y_test).sum()}/{len(y_test)} correct)\")"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "q1-bagging-heading",
   "metadata": {},
   "source": [
    "## D. Manual bagging with 19 decision trees\n",
    "\n",
    "For each tree, draw 80% of the training-set size in rows, rounding down to a whole row. Sampling with replacement allows a row to appear more than once. A test case is labeled malignant when at least 10 of the 19 trees vote for class 1."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 4,
   "id": "q1-bagging-code",
   "metadata": {},
   "outputs": [
    {
     "output_type": "stream",
     "name": "stdout",
     "text": [
      "Bootstrap draws per tree: 77\n",
      "Votes per test case: 19\n",
      "Manual Bagging (19-tree voting) accuracy: 90.57% (48/53 correct)\n"
     ]
    }
   ],
   "source": [
    "n_trees = 19\n",
    "bootstrap_size = int(0.8 * len(X_train))\n",
    "all_predictions = []\n",
    "\n",
    "for i in range(n_trees):\n",
    "    X_bootstrap, y_bootstrap = resample(\n",
    "        X_train,\n",
    "        y_train,\n",
    "        n_samples=bootstrap_size,\n",
    "        random_state=i,\n",
    "        replace=True\n",
    "    )\n",
    "\n",
    "    Base_DecisionTree = DecisionTreeClassifier(random_state=3)\n",
    "    Base_DecisionTree.fit(X_bootstrap, y_bootstrap)\n",
    "    all_predictions.append(Base_DecisionTree.predict(X_test))\n",
    "\n",
    "# all_predictions has one row per tree and one column per testing sample.\n",
    "all_predictions = np.array(all_predictions)\n",
    "minimum_votes = (n_trees // 2) + 1\n",
    "bagging_prediction = (np.sum(all_predictions == 1, axis=0) >= minimum_votes).astype(int)\n",
    "\n",
    "bagging_accuracy = accuracy_score(y_test, bagging_prediction)\n",
    "print(f\"Bootstrap draws per tree: {bootstrap_size}\")\n",
    "print(f\"Votes per test case: {all_predictions.shape[0]}\")\n",
    "print(f\"Manual Bagging (19-tree voting) accuracy: {bagging_accuracy:.2%} ({(bagging_prediction == y_test).sum()}/{len(y_test)} correct)\")"
   ]
  },
  {
   "cell_type": "markdown",
   "id": "q1-rf-heading",
   "metadata": {},
   "source": [
    "## E. Random Forest Classifier"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 5,
   "id": "q1-rf-code",
   "metadata": {},
   "outputs": [
    {
     "output_type": "stream",
     "name": "stdout",
     "text": [
      "Random Forest accuracy: 92.45% (49/53 correct)\n"
     ]
    }
   ],
   "source": [
    "my_RandomForest = RandomForestClassifier(\n",
    "    n_estimators=19, bootstrap=True, random_state=3\n",
    ")\n",
    "my_RandomForest.fit(X_train, y_train)\n",
    "y_pred_rf = my_RandomForest.predict(X_test)\n",
    "\n",
    "rf_accuracy = accuracy_score(y_test, y_pred_rf)\n",
    "print(f\"Random Forest accuracy: {rf_accuracy:.2%} ({(y_pred_rf == y_test).sum()}/{len(y_test)} correct)\")"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "name": "python",
   "version": "3"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
