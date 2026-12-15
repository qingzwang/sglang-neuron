#!/bin/bash
# stop.sh: kill this machine's sglang server processes (not by a pattern in the caller's own command line)
for p in $(ps -eo pid,args | awk '$2 ~ /python/ && /launch_server|sglang::/ {print $1}'); do kill -9 $p 2>/dev/null; done
for p in $(ps -eo pid,comm | awk '$2 ~ /^sglang::/ {print $1}'); do kill -9 $p 2>/dev/null; done
