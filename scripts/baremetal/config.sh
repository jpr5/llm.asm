# config.sh -- settings shared by the EC2 bare-metal test scripts (sourced).
# Override any of these in the environment. Nothing here talks to AWS.
#
# Order of use (docs/BAREMETAL.md, "EC2 test rig"):
#   1-upload-source.sh   2-make-ami.sh   3-launch.sh TYPE   4-console.sh
#   5-http-test.sh       6-cleanup.sh
# Measurements: 7-coldstart.sh TYPE, 8-linux-baseline.sh TYPE
#
# Another model: TIE_RIG=<name> keeps a second set of ids and results (.state-<name>,
# out-<name>) beside the default one. MODEL_KEY is given once, to
# 1-upload-source.sh; the later steps of that rig read it from the state:
#   TIE_RIG=q4k TIE_MODEL_KEY=in/<model>.asmbin ./1-upload-source.sh
#   TIE_RIG=q4k ./2-make-ami.sh;  TIE_RIG=q4k ./7-coldstart.sh c7g.xlarge 3;  TIE_RIG=q4k ./6-cleanup.sh
set -eu
# what the environment says: every setting has TIE_ in front there (config.local.sh has them without)
BUCKET=${TIE_BUCKET:-} PREFIX=${TIE_PREFIX:-} LAUNCH=${TIE_LAUNCH:-} RIG=${TIE_RIG:-} MODEL_KEY=${TIE_MODEL_KEY:-} MODEL_NAME=${TIE_MODEL_NAME:-}
PROMPT=${TIE_PROMPT:-} MAX_TOKENS=${TIE_MAX_TOKENS:-} HELPER_TYPE=${TIE_HELPER_TYPE:-} HELPER_ID=${TIE_HELPER_ID:-} BAKE_ID=${TIE_BAKE_ID:-}
HTTP_PORT=${TIE_HTTP_PORT:-} VOLUME_GIB=${TIE_VOLUME_GIB:-} TOKEN_FROM=${TIE_TOKEN_FROM:-} USERDATA=${TIE_USERDATA:-}
IMDS_V2_ONLY=${TIE_IMDS_V2_ONLY:-} MYIP=${TIE_MYIP:-} REBOOTS=${TIE_REBOOTS:-} SG_TRIES=${TIE_SG_TRIES:-} STOP_TIMEOUT=${TIE_STOP_TIMEOUT:-}

# Account settings (AWS_PROFILE, BUCKET, LAUNCH) come from the environment or
# from config.local.sh beside this file, which is not in the repository.
[ -f "$(dirname "$0")/config.local.sh" ] && . "$(dirname "$0")/config.local.sh"
: "${AWS_PROFILE:=default}"
: "${AWS_REGION:=us-west-2}"
: "${BUCKET:?set TIE_BUCKET: the S3 bucket of this rig, or BUCKET in config.local.sh}"
: "${PREFIX:=baremetal}"                        # everything this rig writes goes under s3://$BUCKET/$PREFIX/
: "${LAUNCH:?set TIE_LAUNCH: a script that launches an instance, called as LAUNCH <type> <arm64|x86_64> <userdata file>, or LAUNCH in config.local.sh}"
: "${HELPER_TYPE:=c7g.large}"
: "${HTTP_PORT:=8080}"
: "${PROMPT:=Explain how a CPU cache works in 3 concise sentences.}"
: "${MAX_TOKENS:=48}"
: "${VOLUME_GIB:=}"                             # volume for the disk image; empty: the model's size plus 1 GiB, rounded up
export AWS_PROFILE AWS_REGION AWS_DEFAULT_REGION="$AWS_REGION"

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
RIGS=$HERE
: "${RIG:=}"
STATE="$HERE/.state${RIG:+-$RIG}"               # ids of what was created, one file each
OUT="$HERE/out${RIG:+-$RIG}"
mkdir -p "$STATE" "$OUT"
chmod 700 "$STATE" "$OUT"                        # the token of the image is in both
. "$RIGS/rig.sh"

# key of the model file in $BUCKET (any file the engine loads: .asmbin with Q8_0,
# Q4_K, Q4_0 or Qwen3.5, or a Qwen3 GGUF file) and the model id the API reports; remembered by 1-upload-source.sh
: "${MODEL_KEY:=$(cat "$STATE/model-key" 2>/dev/null || echo in/qwen3-0.6b-q8_0.asmbin)}"
_base=${MODEL_KEY##*/}
[ "$MODEL_KEY" = in/qwen3-0.6b-q8_0.asmbin ] && _base=qwen3-0.6b.asmbin
_base=${_base%.asmbin}
: "${MODEL_NAME:=$(cat "$STATE/model-name" 2>/dev/null || echo "${_base%.gguf}")}"
plain MODEL_KEY "$MODEL_KEY"
plain MODEL_NAME "$MODEL_NAME"
number MAX_TOKENS "$MAX_TOKENS"
number HTTP_PORT "$HTTP_PORT"

# one run id per source upload; later steps reuse it
if [ -f "$STATE/run" ]; then RUN=$(cat "$STATE/run"); else RUN=""; fi
S3="s3://$BUCKET/$PREFIX"
place "$AWS_PROFILE in $AWS_REGION" instance helper linux-instance linux-bake volume sg ami snapshot linux-ami linux-snapshots

# drop_linux_ami: deletes the baseline's AMI, then its snapshots, which are written down before it goes:
# after that nothing says which they were. What may still be there stays written down (left)
drop_linux_ami() {
	_a=$(get linux-ami)
	if [ -n "$_a" ]; then
		if [ -z "$(get linux-snapshots)" ]; then
			_s=$(aws ec2 describe-images --image-ids "$_a" \
			     --query 'Images[0].BlockDeviceMappings[].Ebs.SnapshotId' --output text 2>&1 | tr '\t' ' ') || _s=""
			case $_s in
			snap-*) put linux-snapshots "$_s" ;;
			*InvalidAMIID.*) ;;
			*) left "$_a"; return 0 ;;
			esac
		fi
		if removed ec2 deregister-image --image-id "$_a"; then del linux-ami; echo "deregistered $_a"; else left "$_a"; return 0; fi
	fi
	_rest=""
	for _s in $(get linux-snapshots); do
		if removed ec2 delete-snapshot --snapshot-id "$_s"; then echo "deleted $_s"; else left "$_s"; _rest="$_rest $_s"; fi
	done
	if [ -n "$_rest" ]; then put linux-snapshots "$_rest"; else del linux-snapshots; fi
}

# ensure_sg: print the id of the run's security group, creating it if needed
# (HTTP port open to this machine's public address only)
ensure_sg() {
	_sg=$(get sg)
	if [ -z "$_sg" ]; then
		_ip=${MYIP:-$(curl -fsS https://checkip.amazonaws.com)}
		_vpc=$(aws ec2 describe-vpcs --filters Name=isDefault,Values=true --query 'Vpcs[0].VpcId' --output text)
		_sg=$(aws ec2 create-security-group --group-name "llm-asm-baremetal-$RUN" \
		      --description "llm.asm bare-metal test: HTTP from one address" --vpc-id "$_vpc" \
		      --query GroupId --output text)
		put sg "$_sg"
		aws ec2 authorize-security-group-ingress --group-id "$_sg" --protocol tcp --port "$HTTP_PORT" \
		    --cidr "$_ip/32" >/dev/null
	fi
	printf '%s\n' "$_sg"
}
