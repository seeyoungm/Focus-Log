#!/bin/zsh

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_PATH="$ROOT_DIR/ios/StudyFocusPrototype/StudyFocusPrototype.xcodeproj"
SCHEME="${SCHEME:-FocusLog}"
DEVICE_ID="${DEVICE_ID:-00008101-000A603801A1001E}"
BUNDLE_ID="${BUNDLE_ID:-com.lgai.focuslog}"
DERIVED_DATA_ROOT="${DERIVED_DATA_ROOT:-$HOME/Library/Developer/Xcode/DerivedData}"
APP_NAME="${APP_NAME:-FocusLog.app}"

resolve_derived_data_path() {
  if [[ -n "${DERIVED_DATA:-}" ]]; then
    print -r -- "$DERIVED_DATA"
    return
  fi

  local candidate
  candidate="$(
    ls -dt \
      "$DERIVED_DATA_ROOT"/FocusLog-* \
      "$DERIVED_DATA_ROOT"/StudyFocusPrototype-* \
      2>/dev/null | head -n 1 || true
  )"

  if [[ -z "$candidate" ]]; then
    candidate="$DERIVED_DATA_ROOT/FocusLog"
  fi

  print -r -- "$candidate"
}

resolve_app_path() {
  local derived_data
  derived_data="$(resolve_derived_data_path)"
  print -r -- "$derived_data/Build/Products/Debug-iphoneos/$APP_NAME"
}

timestamp() {
  date '+%H:%M:%S'
}

log() {
  printf '[%s] %s\n' "$(timestamp)" "$*"
}

show_menu() {
  cat <<EOF

FocusLog iPhone Runner
  r : rebuild + install + relaunch
  l : launch installed app
  k : terminate running app
  p : show running app pid
  b : build only
  i : install current build only
  q : quit this runner
EOF
}

build_app() {
  log "Building for device $DEVICE_ID"
  xcodebuild -allowProvisioningUpdates \
    -project "$PROJECT_PATH" \
    -scheme "$SCHEME" \
    -destination "id=$DEVICE_ID" \
    build
}

install_app() {
  local app_path
  app_path="$(resolve_app_path)"

  if [[ ! -d "$app_path" ]]; then
    log "Built app not found at $app_path"
    return 1
  fi

  log "Installing app on device"
  xcrun devicectl device install app \
    --device "$DEVICE_ID" \
    "$app_path"
}

launch_app() {
  log "Launching app"
  xcrun devicectl device process launch \
    --device "$DEVICE_ID" \
    --terminate-existing \
    "$BUNDLE_ID"
}

find_pid() {
  xcrun devicectl device info processes \
    --device "$DEVICE_ID" \
    --columns pid \
    --columns Name \
    | awk 'NR > 1 && /FocusLog|StudyFocusPrototype/ { print $1 }'
}

print_process() {
  log "Checking running process"
  xcrun devicectl device info processes \
    --device "$DEVICE_ID" \
    --columns pid \
    --columns Name \
    | rg 'FocusLog|StudyFocusPrototype|PID' || true
}

terminate_app() {
  local pid
  pid="$(find_pid | head -n 1)"

  if [[ -z "${pid:-}" ]]; then
    log "No running FocusLog process found"
    return 0
  fi

  log "Terminating pid $pid"
  xcrun devicectl device process terminate \
    --device "$DEVICE_ID" \
    --pid "$pid"
}

reset_cycle() {
  build_app
  install_app
  launch_app
}

main() {
  show_menu
  log "Launching currently installed app"
  launch_app

  while true; do
    printf '\nPress key [r/l/k/p/b/i/q]: '
    read -rsk 1 key
    printf '%s\n' "$key"

    case "${key:l}" in
      r)
        reset_cycle
        ;;
      l)
        launch_app
        ;;
      k)
        terminate_app
        ;;
      p)
        print_process
        ;;
      b)
        build_app
        ;;
      i)
        install_app
        ;;
      q)
        log "Exiting runner"
        break
        ;;
      *)
        log "Unknown key. Use r, l, k, p, b, i, or q."
        ;;
    esac
  done
}

main "$@"
