#!/bin/bash
# Run a command inside the capped, watchdog-controlled night.slice:  night/run.sh <cmd...>
systemctl --user is-active -q night-watchdog || { echo "watchdog not running, refusing to start"; exit 1; }
exec systemd-run --user --scope -q --slice=night.slice --nice=10 -- "$@"
