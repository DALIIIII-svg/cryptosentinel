# Shared settings for the infra/aws scripts (sourced, not run).
# Region = the one from `aws configure` (Free plan accounts are locked to one region).
export AWS_REGION="${AWS_REGION:-$(aws configure get region 2>/dev/null)}"
export AWS_REGION="${AWS_REGION:-eu-north-1}"
export AWS_DEFAULT_REGION="$AWS_REGION"
ACCOUNT=$(aws sts get-caller-identity --query Account --output text 2>/dev/null) \
  || { echo "AWS CLI not configured: run 'aws configure' first"; exit 1; }
export ACCOUNT
export BUCKET="${BUCKET:-cryptosentinel-$ACCOUNT}"
export NAME=cs-ec2                       # EC2 instance Name tag
export SG_NAME=cs-sg
export KEY_NAME=cs-key
export KEY_FILE="$HOME/.ssh/cs-key.pem"
export EC2_ROLE=CryptoSentinelEC2Role
export SM_ROLE=CryptoSentinelSageMakerRole
export TOPIC_NAME=cryptosentinel-alerts
export GLUE_DB=cryptosentinel

ok()   { echo "  [ok]   $*"; }
warn() { echo "  [warn] $*"; }
cost() { echo "  [\$\$\$]  $*"; }

instance_id() {  # newest non-terminated instance with our Name tag
  aws ec2 describe-instances --filters "Name=tag:Name,Values=$NAME" \
    "Name=instance-state-name,Values=pending,running,stopping,stopped" \
    --query 'sort_by(Reservations[].Instances[], &LaunchTime)[-1].InstanceId' --output text
}

my_ip() { curl -s https://checkip.amazonaws.com | tr -d '\n'; }

is_serverless() {  # endpoint name -> exit 0 if its config is serverless (no cost while idle)
  local cfg
  cfg=$(aws sagemaker describe-endpoint --endpoint-name "$1" --query EndpointConfigName --output text 2>/dev/null) || return 1
  [ "$(aws sagemaker describe-endpoint-config --endpoint-config-name "$cfg" \
        --query 'ProductionVariants[0].ServerlessConfig.MemorySizeInMB' --output text 2>/dev/null)" != "None" ]
}
