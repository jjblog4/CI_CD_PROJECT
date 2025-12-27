import mlflow
from mlflow import MlflowClient

client = MlflowClient()

model_name = "CustomerChurnModel"

latest_versions = client.get_latest_versions(
    model_name, stages=["None"]   
)

for version in latest_versions:
    client.transition_model_version_stage(
        name=model_name,
        version=version.version,
        stage= "Production",
        archive_existing_versions=True
    )