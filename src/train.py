import mlflow 
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import pandas as pd

mlflow.set_experiment("CustomerChurn_CICD")

data = pd.read_csv("src/data/dataset.csv")
x = data.drop("target", axis=1)
y = data["target"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)

with mlflow.start_run():
    model = RandomForestClassifier(n_estimators=100)
    model.fit(x_train, y_train)

    mlflow.sklearn.log_model(
        model,
        "model",
        registered_model_name="CustomerChurnModel"
    )
