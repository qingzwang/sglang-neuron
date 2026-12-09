# load_env.sh (sourced by every script here): read the site settings and check them.
#   source load_env.sh            -> loads pd.env (DSV41_PD_ENV, default this directory's pd.env), every assignment
#                                    exported (set -a). A variable already exported by the caller keeps the caller's
#                                    value (PD_REMOTE=local pd_remote.sh ..., K=V of start_node.sh); the file is
#                                    read once per process tree.
#   pd_require VAR ...            -> fails (return 1, message on stderr) when a variable is unset / empty or still
#                                    holds a <placeholder> of pd.env.example
# A pd.env that does not source cleanly (a syntax error stops bash at that line and drops every later setting) is an
# error, not a warning. No script here falls back to a built-in path: what it needs is in pd.env or the environment.
_pd_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
_pd_file=${DSV41_PD_ENV:-$_pd_dir/pd.env}
if [ "${DSV41_PD_ENV_LOADED:-}" != "$_pd_file" ]; then
  if [ -f "$_pd_file" ]; then
    _pd_saved=$(export -p)  # what the caller exported wins over the file
    set -a; . "$_pd_file"; _pd_rc=$?; set +a
    eval "$_pd_saved"; unset _pd_saved
    if [ $_pd_rc != 0 ]; then
      echo "PD_ENV_FAILED: sourcing $_pd_file returned $_pd_rc (fix the line bash reported: settings after it were NOT read)" >&2
      return 1 2>/dev/null || exit 1
    fi
    export DSV41_PD_ENV_LOADED=$_pd_file
  else
    echo "pd.env: $_pd_file not found (copy pd.env.example); using the environment only" >&2
  fi
fi
pd_require() {
  local _v _bad=0
  for _v in "$@"; do
    if [ -z "${!_v:-}" ]; then echo "PD_ENV_FAILED: $_v is not set (set it in ${DSV41_PD_ENV:-$_pd_dir/pd.env} or the environment; pd.env.example describes it)" >&2; _bad=1
    elif [[ "${!_v}" == *"<"* ]]; then echo "PD_ENV_FAILED: $_v still holds the placeholder '${!_v}' (edit ${DSV41_PD_ENV:-$_pd_dir/pd.env})" >&2; _bad=1; fi
  done
  return $_bad
}
