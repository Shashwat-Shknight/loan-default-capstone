import argparse
from pathlib import Path

from azure.identity import DefaultAzureCredential
from azure.ai.ml import MLClient
from azure.ai.ml.entities import Model, ManagedOnlineEndpoint, ManagedOnlineDeployment, Environment, CodeConfiguration

from src.utils import load_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='mlops/config.json')
    ap.add_argument('--model-path', required=True)
    ap.add_argument('--endpoint-name', default='loan-default-ep')
    ap.add_argument('--deployment-name', default='blue')
    ap.add_argument('--instance-type', default='Standard_DS3_v2')
    ap.add_argument('--instance-count', type=int, default=1)
    args = ap.parse_args()

    cfg = load_json(args.config)
    cred = DefaultAzureCredential(exclude_interactive_browser_credential=False)
    mlc = MLClient(cred, cfg['subscription_id'], cfg['resource_group'], cfg['workspace_name'])

    model_path = Path(args.model_path)
    registered = mlc.models.create_or_update(Model(path=str(model_path), name='loan-default-model', type='custom_model'))

    env = mlc.environments.create_or_update(
        Environment(
            name='loan-default-env',
            image='mcr.microsoft.com/azureml/minimal-ubuntu22.04-py310-cpu-inference:latest',
            conda_file='mlops/conda.yaml'
        )
    )

    endpoint = ManagedOnlineEndpoint(name=args.endpoint_name, auth_mode='key')
    mlc.online_endpoints.begin_create_or_update(endpoint).result()

    deployment = ManagedOnlineDeployment(
        name=args.deployment_name,
        endpoint_name=args.endpoint_name,
        model=registered.id,
        environment=env.id,
        code_configuration=CodeConfiguration(code='mlops', scoring_script='score.py'),
        instance_type=args.instance_type,
        instance_count=args.instance_count,
    )

    mlc.online_deployments.begin_create_or_update(deployment).result()

    mlc.online_endpoints.begin_update(
        ManagedOnlineEndpoint(name=args.endpoint_name, traffic={args.deployment_name: 100})
    ).result()

    ep = mlc.online_endpoints.get(args.endpoint_name)
    keys = mlc.online_endpoints.get_keys(args.endpoint_name)

    print('Scoring URI:', ep.scoring_uri)
    print('Primary key:', keys.primary_key)


if __name__ == '__main__':
    main()
