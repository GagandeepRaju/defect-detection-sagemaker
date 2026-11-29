#!/usr/bin/env bash
# Removes everything deploy_endpoint.sh created. Run it in AWS CloudShell:
#
#     bash teardown.sh
set -uo pipefail

REGION="${DEPLOY_REGION:-us-west-2}"
NAME="defect-detection"
export AWS_REGION="$REGION" AWS_DEFAULT_REGION="$REGION" AWS_PAGER=""

ACCOUNT="$(aws sts get-caller-identity --query Account --output text)" || exit 1
BUCKET="$NAME-$ACCOUNT-$REGION"
ROLE="$NAME-sagemaker"
APP_USER="$NAME-app"

printf 'This deletes the "%s" endpoint, its models, the S3 bucket %s,\n' "$NAME" "$BUCKET"
printf 'the IAM role %s and the IAM user %s. It cannot be undone.\n' "$ROLE" "$APP_USER"
read -r -p 'Type "delete" to go ahead: ' answer
[[ "$answer" == "delete" ]] || { echo "Nothing was deleted."; exit 0; }

quiet() { "$@" >/dev/null 2>&1 || true; }

quiet aws sagemaker delete-endpoint --endpoint-name "$NAME"
for config in $(aws sagemaker list-endpoint-configs --name-contains "$NAME-" \
    --query 'EndpointConfigs[].EndpointConfigName' --output text 2>/dev/null); do
  quiet aws sagemaker delete-endpoint-config --endpoint-config-name "$config"
done
for model in $(aws sagemaker list-models --name-contains "$NAME-" \
    --query 'Models[].ModelName' --output text 2>/dev/null); do
  quiet aws sagemaker delete-model --model-name "$model"
done

for key in $(aws iam list-access-keys --user-name "$APP_USER" \
    --query 'AccessKeyMetadata[].AccessKeyId' --output text 2>/dev/null); do
  quiet aws iam delete-access-key --user-name "$APP_USER" --access-key-id "$key"
done
quiet aws iam delete-user-policy --user-name "$APP_USER" --policy-name invoke-endpoint
quiet aws iam delete-user --user-name "$APP_USER"

quiet aws iam delete-role-policy --role-name "$ROLE" --policy-name serve-model
quiet aws iam delete-role --role-name "$ROLE"

quiet aws s3 rb "s3://$BUCKET" --force

echo "Removed. The web app will report that the model isn't deployed."
