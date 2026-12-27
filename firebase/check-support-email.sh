#!/bin/sh
# Hosting predeploy check: refuse to deploy while the support email placeholder is still in the pages.
dir="${1:-hosting}"
if grep -rlF '{{SUPPORT_EMAIL}}' "$dir"; then
  echo "Replace {{SUPPORT_EMAIL}} in the hosting pages first (see README)."
  exit 1
fi
exit 0
