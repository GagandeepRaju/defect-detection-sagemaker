#!/usr/bin/env bash
# Deploys the trained model to an Amazon SageMaker serverless endpoint.
#
# Run it in AWS CloudShell (the terminal icon in the AWS console), in the same
# folder as model.tar.gz from the training notebook:
#
#     bash deploy_endpoint.sh
#
# It is safe to run again: a second run uploads the new model and updates the
# same endpoint. A serverless endpoint costs nothing while idle; you pay per
# request for the compute time each check uses.
#
# What it creates, all named "defect-detection...":
#   - an S3 bucket holding the model
#   - an IAM role that lets SageMaker read that bucket and write logs
#   - a SageMaker model, endpoint configuration and serverless endpoint
#   - an IAM user for the web app that may do one thing: invoke this endpoint
set -euo pipefail

MODEL_TAR="${1:-model.tar.gz}"
# The region is fixed here on purpose: CloudShell otherwise uses whichever
# region the console happens to be showing.
REGION="${DEPLOY_REGION:-us-west-2}"
NAME="defect-detection"
# AWS's TensorFlow Serving image. It should be the same minor version of
# TensorFlow as the notebook that exported the model, or newer.
IMAGE_TAG="${TF_IMAGE_TAG:-2.21.0-cpu-py312-amzn2023-sagemaker}"
MEMORY_MB="${MEMORY_MB:-3072}"
# At most this many checks run at once, which also caps what the demo can cost.
MAX_CONCURRENCY="${MAX_CONCURRENCY:-2}"

export AWS_REGION="$REGION" AWS_DEFAULT_REGION="$REGION" AWS_PAGER=""

say() { printf '\n==> %s\n' "$*"; }
die() { printf '\nError: %s\n' "$*" >&2; exit 1; }

[[ -f "$MODEL_TAR" ]] || die "Can't find $MODEL_TAR. Upload it to CloudShell first (Actions > Upload file)."
contents="$(tar -tzf "$MODEL_TAR")" || die "$MODEL_TAR isn't a readable .tar.gz file."
grep -q '^defect/1/saved_model.pb$' <<<"$contents" \
  || die "$MODEL_TAR isn't the model from the training notebook (expected defect/1/saved_model.pb inside)."

ACCOUNT="$(aws sts get-caller-identity --query Account --output text)"
BUCKET="$NAME-$ACCOUNT-$REGION"
ROLE="$NAME-sagemaker"
APP_USER="$NAME-app"
STAMP="$(date -u +%Y%m%d-%H%M%S)"
VERSION="$NAME-$STAMP"
MODEL_URL="s3://$BUCKET/models/$STAMP/model.tar.gz"
IMAGE="763104351884.dkr.ecr.$REGION.amazonaws.com/tensorflow-inference:$IMAGE_TAG"
ENDPOINT_ARN="arn:aws:sagemaker:$REGION:$ACCOUNT:endpoint/$NAME"

say "Uploading the model to $MODEL_URL"
if ! aws s3api head-bucket --bucket "$BUCKET" 2>/dev/null; then
  if [[ "$REGION" == "us-east-1" ]]; then
    aws s3api create-bucket --bucket "$BUCKET" >/dev/null
  else
    aws s3api create-bucket --bucket "$BUCKET" \
      --create-bucket-configuration "LocationConstraint=$REGION" >/dev/null
  fi
fi
aws s3 cp "$MODEL_TAR" "$MODEL_URL" --only-show-errors

say "Setting up the role SageMaker runs the model with"
if ! aws iam get-role --role-name "$ROLE" >/dev/null 2>&1; then
  aws iam create-role --role-name "$ROLE" \
    --description "Lets SageMaker serve the defect detection model" \
    --assume-role-policy-document '{
      "Version": "2012-10-17",
      "Statement": [{"Effect": "Allow", "Principal": {"Service": "sagemaker.amazonaws.com"}, "Action": "sts:AssumeRole"}]
    }' >/dev/null
fi
aws iam put-role-policy --role-name "$ROLE" --policy-name serve-model --policy-document "{
  \"Version\": \"2012-10-17\",
  \"Statement\": [
    {\"Effect\": \"Allow\", \"Action\": \"s3:GetObject\", \"Resource\": \"arn:aws:s3:::$BUCKET/models/*\"},
    {\"Effect\": \"Allow\", \"Action\": \"s3:ListBucket\", \"Resource\": \"arn:aws:s3:::$BUCKET\"},
    {\"Effect\": \"Allow\",
     \"Action\": [\"logs:CreateLogGroup\", \"logs:CreateLogStream\", \"logs:PutLogEvents\", \"logs:DescribeLogStreams\"],
     \"Resource\": \"arn:aws:logs:$REGION:$ACCOUNT:log-group:/aws/sagemaker/*\"},
    {\"Effect\": \"Allow\", \"Action\": \"cloudwatch:PutMetricData\", \"Resource\": \"*\"},
    {\"Effect\": \"Allow\",
     \"Action\": [\"ecr:GetAuthorizationToken\", \"ecr:BatchCheckLayerAvailability\", \"ecr:GetDownloadUrlForLayer\", \"ecr:BatchGetImage\"],
     \"Resource\": \"*\"}
  ]
}"
ROLE_ARN="$(aws iam get-role --role-name "$ROLE" --query Role.Arn --output text)"

say "Registering the model with SageMaker"
created=""
for _ in 1 2 3 4 5 6; do
  # A brand-new role takes a few seconds before SageMaker can use it.
  if aws sagemaker create-model --model-name "$VERSION" --execution-role-arn "$ROLE_ARN" \
      --primary-container "{\"Image\": \"$IMAGE\", \"ModelDataUrl\": \"$MODEL_URL\",
                            \"Environment\": {\"SAGEMAKER_TFS_DEFAULT_MODEL_NAME\": \"defect\"}}" \
      >/dev/null 2>/tmp/defect-create-model.err; then
    created="yes"
    break
  fi
  sleep 10
done
[[ -n "$created" ]] || die "SageMaker refused the model: $(cat /tmp/defect-create-model.err)"

aws sagemaker create-endpoint-config --endpoint-config-name "$VERSION" \
  --production-variants "[{\"VariantName\": \"AllTraffic\", \"ModelName\": \"$VERSION\",
    \"ServerlessConfig\": {\"MemorySizeInMB\": $MEMORY_MB, \"MaxConcurrency\": $MAX_CONCURRENCY}}]" >/dev/null

STATUS="$(aws sagemaker describe-endpoint --endpoint-name "$NAME" \
  --query EndpointStatus --output text 2>/dev/null || echo Missing)"
case "$STATUS" in
  Missing)
    say "Creating the endpoint. This takes 3 to 6 minutes."
    aws sagemaker create-endpoint --endpoint-name "$NAME" --endpoint-config-name "$VERSION" >/dev/null
    ;;
  InService)
    say "Updating the existing endpoint. This takes 3 to 6 minutes."
    aws sagemaker update-endpoint --endpoint-name "$NAME" --endpoint-config-name "$VERSION" >/dev/null
    ;;
  Failed)
    say "Replacing the failed endpoint. This takes 3 to 6 minutes."
    aws sagemaker delete-endpoint --endpoint-name "$NAME"
    aws sagemaker wait endpoint-deleted --endpoint-name "$NAME"
    aws sagemaker create-endpoint --endpoint-name "$NAME" --endpoint-config-name "$VERSION" >/dev/null
    ;;
  *)
    die "The endpoint is busy ($STATUS). Wait a few minutes and run this again."
    ;;
esac

if ! aws sagemaker wait endpoint-in-service --endpoint-name "$NAME"; then
  reason="$(aws sagemaker describe-endpoint --endpoint-name "$NAME" --query FailureReason --output text)"
  die "The endpoint didn't start. SageMaker says: $reason"
fi

say "Testing the endpoint with a small image"
# An 8x8 grey PNG. The model takes image bytes, base64-encoded inside JSON.
TINY_PNG="iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAAFUlEQVR42mNsaGhgwAaYGHCAwSkBADAXAZDUexXGAAAAAElFTkSuQmCC"
printf '{"instances": [{"image_bytes": {"b64": "%s"}}]}' "$TINY_PNG" > /tmp/defect-request.json
answered=""
for _ in 1 2 3 4; do
  if aws sagemaker-runtime invoke-endpoint --endpoint-name "$NAME" \
      --content-type application/json --accept application/json \
      --body fileb:///tmp/defect-request.json /tmp/defect-response.json \
      >/dev/null 2>/tmp/defect-invoke.err \
      && grep -q defect_probability /tmp/defect-response.json; then
    answered="yes"
    break
  fi
  sleep 15
done
[[ -n "$answered" ]] || die "The endpoint is up but the test request failed: $(cat /tmp/defect-invoke.err 2>/dev/null) $(head -c 400 /tmp/defect-response.json 2>/dev/null)"
printf 'The model answered: %s\n' "$(head -c 160 /tmp/defect-response.json | tr -d '\n ')..."

# Earlier versions are no longer used once the endpoint runs the new one.
for old in $(aws sagemaker list-endpoint-configs --name-contains "$NAME-" \
    --query 'EndpointConfigs[].EndpointConfigName' --output text); do
  [[ "$old" == "$VERSION" ]] || aws sagemaker delete-endpoint-config --endpoint-config-name "$old" || true
done
for old in $(aws sagemaker list-models --name-contains "$NAME-" --query 'Models[].ModelName' --output text); do
  [[ "$old" == "$VERSION" ]] || aws sagemaker delete-model --model-name "$old" || true
done

say "Setting up the web app's access"
if ! aws iam get-user --user-name "$APP_USER" >/dev/null 2>&1; then
  aws iam create-user --user-name "$APP_USER" >/dev/null
fi
aws iam put-user-policy --user-name "$APP_USER" --policy-name invoke-endpoint --policy-document "{
  \"Version\": \"2012-10-17\",
  \"Statement\": [{\"Effect\": \"Allow\", \"Action\": \"sagemaker:InvokeEndpoint\", \"Resource\": \"$ENDPOINT_ARN\"}]
}"
key_count="$(aws iam list-access-keys --user-name "$APP_USER" --query 'length(AccessKeyMetadata)' --output text)"

printf '\nDone. The endpoint "%s" is in service in %s.\n' "$NAME" "$REGION"
if [[ "$key_count" == "0" || "${NEW_KEY:-}" == "1" ]]; then
  read -r key_id key_secret < <(aws iam create-access-key --user-name "$APP_USER" \
    --query 'AccessKey.[AccessKeyId,SecretAccessKey]' --output text)
  cat <<EOF

The web app signs in to AWS with the key below. This key can only ask this one
endpoint for predictions. It is shown once, so enter it on the web server now,
and don't paste it anywhere else.

    Access key ID:      $key_id
    Secret access key:  $key_secret

EOF
else
  printf 'The web app already has an access key, so no new one was made.\n'
  printf 'To make a replacement, run:  NEW_KEY=1 bash %s %s\n' "$0" "$MODEL_TAR"
fi
