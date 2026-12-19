#!/bin/bash
# Manage the bundled Compose stack. Never source .env or export its contents.
set -eu

fail() {
    echo "Compose manager: $1" >&2
    exit 2
}

# The application's env_file is always .env. Keep selection and execution on
# the same inputs. Use Compose directly for custom files and profiles.
custom="custom files or profiles require invoking docker compose directly"
[[ -f .env && -r .env ]] || fail "create a readable .env from .env.example"
[[ -z ${COMPOSE_FILE-}${COMPOSE_ENV_FILES-}${COMPOSE_PROFILES-}${COMPOSE_DISABLE_ENV_FILE-} ]] || fail "$custom"
for file in compose.{yaml,yml} docker-compose.yaml {docker-compose,compose}.override.{yaml,yml}; do
    [[ ! -e $file ]] || fail "$custom"
done
for arg in "$@"; do
    case "$arg" in
        --env-file*|--profile*|--file*|--project-directory*) fail "$custom" ;;
        -f*) [[ $1 == logs && $arg == -f ]] || fail "$custom" ;;
    esac
done

# Compose silently takes the last assignment. Reject duplicate selectors
# instead of letting an appended line unexpectedly switch infrastructure.
check_key() {
    case "$1" in
        USE_EXTERNAL_POSTGRES|USE_EXTERNAL_NEO4J|USE_EXTERNAL_RABBITMQ) ;;
        COMPOSE_*) fail "$custom" ;;
        *) fail "unknown USE_EXTERNAL_ selector" ;;
    esac
}
for key in "${!USE_EXTERNAL_@}"; do
    check_key "$key"
done
seen=" "
while IFS= read -r line || [[ -n $line ]]; do
    if [[ $line =~ ^[[:space:]]*(export[[:space:]]+)?(USE_EXTERNAL_[[:alnum:]_]+|COMPOSE_(FILE|ENV_FILES|PROFILES|DISABLE_ENV_FILE)) ]]; then
        key=${BASH_REMATCH[2]}
        check_key "$key"
        [[ $line =~ $key[[:space:]]*= ]] || fail "use KEY=value for external service flags"
        [[ $seen != *" $key "* ]] || fail "duplicate external service flag"
        seen+="$key "
    fi
done < .env

# Ask Compose to resolve only the three flags, including shell precedence,
# quoting and comments. Never print the environment or a rejected value.
invalid="use true or false for each external service flag and check .env syntax"
selection=$(docker compose --env-file .env -f - config --profiles 2>/dev/null <<'YAML'
services:
  selection:
    image: scratch
    profiles:
      - postgres-${USE_EXTERNAL_POSTGRES-false}
      - neo4j-${USE_EXTERNAL_NEO4J-false}
      - rabbitmq-${USE_EXTERNAL_RABBITMQ-false}
YAML
) || fail "$invalid"

# All infrastructure also belongs to default. Remove external services and
# their dependency edges from the model, even for explicitly named targets.
args=(--env-file .env -f docker-compose.yml --profile default)
external=()
resolved=" "
while IFS= read -r flag; do
    service=${flag%-*}
    case "$flag" in
        postgres-false|neo4j-false|rabbitmq-false) ;;
        postgres-true|neo4j-true|rabbitmq-true)
            args+=(-f "docker-compose.external-$service.yml")
            external+=("$service")
            ;;
        *) fail "$invalid" ;;
    esac
    resolved+="$service "
done <<< "$selection"
for service in postgres neo4j rabbitmq; do
    [[ $resolved == *" $service "* ]] || fail "$invalid"
done

if (( ${#external[@]} )); then
    unsupported="cannot verify external services; check Compose !reset support and .env"
    services=$(docker compose "${args[@]}" config --services 2>/dev/null) || fail "$unsupported"
    services=$'\n'"$services"$'\n'
    [[ $services == *$'\naclarai-core\n'* ]] || fail "$unsupported"
    for service in "${external[@]}"; do
        [[ $services != *$'\n'"$service"$'\n'* ]] || fail "$unsupported"
    done
fi

exec docker compose "${args[@]}" "$@"
