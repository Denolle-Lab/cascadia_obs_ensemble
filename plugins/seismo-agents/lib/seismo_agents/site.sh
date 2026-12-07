# seismo-agents site config reader for bash (hooks, local replays). Same rules as site.py:
# environment first, then the site file ($SEISMO_SITE_CONFIG, else
# ${XDG_CONFIG_HOME:-$HOME/.config}/seismo-agents/site.env), then nothing (no lab default).
# The file is parsed line by line, never sourced or eval'ed. Works with bash 3.2 (macOS).
#
#   source <plugin>/lib/seismo_agents/site.sh
#   seismo_site_file                 # prints the site file path
#   seismo_site_validate             # status 0: no site file or well formed; 2: malformed (file:line on stderr)
#   v="$(seismo_site_get KEY)"       # status 0: set; 1: set nowhere; 2: malformed file or bad reference
#   v="$(seismo_site_require KEY "who needs it")" || exit 1   # prints the fix on stderr
#
# Built-ins when a key is set neither in the environment nor in the file: SEISMO_PLUGIN_ROOT (this
# plugin's folder), SEISMO_PROJECT_ROOT (git top level of the working directory, else the working
# directory) and HOME. An empty value counts as unset where a path refers to it (${KEY} is an error,
# ${KEY:-default} gives the default), so an empty root never turns into a path at /.

_SEISMO_SITE_LIB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"

seismo_site_file() {
  if [[ -n "${SEISMO_SITE_CONFIG:-}" ]]; then
    case "$SEISMO_SITE_CONFIG" in "~/"*) printf '%s\n' "$HOME/${SEISMO_SITE_CONFIG#\~/}" ;; *) printf '%s\n' "$SEISMO_SITE_CONFIG" ;; esac
  else
    printf '%s\n' "${XDG_CONFIG_HOME:-$HOME/.config}/seismo-agents/site.env"
  fi
}

# seismo_site_validate [FILE]: the whole file, every line, with the rules of site.py parse(): KEY=value
# lines only, no $( or backtick, quotes closed, nothing but a comment after a closing quote. The
# message names the file and the line number, never the value.
seismo_site_validate() {
  local file="${1:-$(seismo_site_file)}" line n=0 k v q rest
  local re_line='^(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$'
  [[ -f "$file" ]] || return 0
  if [[ ! -r "$file" ]]; then echo "seismo-agents: site config $file is not readable" >&2; return 2; fi
  while IFS= read -r line || [[ -n "$line" ]]; do
    n=$((n + 1))
    line="${line#"${line%%[![:space:]]*}"}"
    line="${line%"${line##*[![:space:]]}"}"
    [[ -z "$line" || "$line" == \#* ]] && continue
    if [[ ! "$line" =~ $re_line ]]; then
      echo "seismo-agents: site config $file:$n: not a KEY=value line" >&2; return 2
    fi
    k="${BASH_REMATCH[2]}"; v="${BASH_REMATCH[3]}"
    case "$v" in *'$('*|*'`'*)
      echo "seismo-agents: site config $file:$n: $k: command substitution (\$( or a backtick) is not allowed" >&2
      return 2 ;;
    esac
    v="${v#"${v%%[![:space:]]*}"}"
    q="${v:0:1}"
    if [[ "$q" == '"' || "$q" == "'" ]]; then
      rest="${v:1}"
      if [[ "$rest" != *"$q"* ]]; then
        echo "seismo-agents: site config $file:$n: $k: unterminated $q quote" >&2; return 2
      fi
      rest="${rest#*"$q"}"
      rest="${rest#"${rest%%[![:space:]]*}"}"
      if [[ -n "$rest" && "$rest" != \#* ]]; then
        echo "seismo-agents: site config $file:$n: $k: text after the closing quote" >&2; return 2
      fi
    fi
  done < "$file"
  return 0
}

# _seismo_site_raw KEY FILE: prints "<e|l><value>" (e: expand, l: literal) of the last assignment of KEY.
_seismo_site_raw() {
  local key="$1" file="$2" line k v q rest found=1 out=""
  local re_line='^(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$'
  [[ -f "$file" ]] || return 1
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line#"${line%%[![:space:]]*}"}"
    line="${line%"${line##*[![:space:]]}"}"
    [[ -z "$line" || "$line" == \#* ]] && continue
    [[ "$line" =~ $re_line ]] || { echo "seismo-agents: $file: not a KEY=value line: $line" >&2; return 2; }
    k="${BASH_REMATCH[2]}"; v="${BASH_REMATCH[3]}"
    [[ "$k" == "$key" ]] || continue
    case "$v" in *'$('*|*'`'*) echo "seismo-agents: $file: $k: command substitution is not allowed" >&2; return 2 ;; esac
    v="${v#"${v%%[![:space:]]*}"}"
    q="${v:0:1}"
    if [[ "$q" == '"' || "$q" == "'" ]]; then
      rest="${v:1}"
      [[ "$rest" == *"$q"* ]] || { echo "seismo-agents: $file: $k: unterminated $q quote" >&2; return 2; }
      v="${rest%%"$q"*}"
      if [[ "$q" == "'" ]]; then out="l$v"; else out="e$v"; fi
    else
      v="$(printf '%s' "$v" | sed -E 's/[[:space:]]+#.*$//; s/[[:space:]]+$//')"
      out="e$v"
    fi
    found=0
  done < "$file"
  [[ $found == 0 ]] && printf '%s' "$out"
  return $found
}

# _seismo_site_expand VALUE DEPTH: $HOME, leading ~, ${KEY}, ${KEY:-default}, $KEY.
_seismo_site_expand() {
  local v="$1" depth="$2" out="" pre name def rest rep st
  local re_brace='^([^$]*)[$][{]([A-Za-z_][A-Za-z0-9_]*)(:-([^}]*))?[}](.*)$'
  local re_bare='^([^$]*)[$]([A-Za-z_][A-Za-z0-9_]*)(.*)$'
  if [[ "$v" == "~" || "$v" == "~/"* ]]; then v="$HOME${v:1}"; fi
  while :; do
    if [[ "$v" =~ $re_brace ]]; then
      pre="${BASH_REMATCH[1]}"; name="${BASH_REMATCH[2]}"; def="${BASH_REMATCH[3]}"; rest="${BASH_REMATCH[5]}"
      def="${def#:-}"; [[ -n "${BASH_REMATCH[3]}" ]] || def=$'\001'
    elif [[ "$v" =~ $re_bare ]]; then
      pre="${BASH_REMATCH[1]}"; name="${BASH_REMATCH[2]}"; rest="${BASH_REMATCH[3]}"; def=$'\001'
    else
      break
    fi
    rep="$(_seismo_site_get_depth "$name" $((depth + 1)))"; st=$?
    if [[ $st == 1 || ( $st == 0 && -z "$rep" ) ]]; then
      if [[ "$def" != $'\001' ]]; then rep="$def"
      elif [[ $st == 0 ]]; then
        echo "seismo-agents: $(seismo_site_file): a value refers to \${$name}, which is empty" >&2; return 2
      else echo "seismo-agents: $(seismo_site_file): a value refers to \${$name}, which is set neither in the environment nor in the site file" >&2; return 2; fi
    elif [[ $st != 0 ]]; then
      return 2
    fi
    out="$out$pre$rep"; v="$rest"
  done
  printf '%s' "$out$v"
}

_seismo_site_get_depth() {
  local key="$1" depth="${2:-0}" raw st file envval
  if [[ $depth -gt 20 ]]; then echo "seismo-agents: circular reference at $key in the site file" >&2; return 2; fi
  if envval="$(printenv "$key")"; then printf '%s' "$envval"; return 0; fi
  file="$(seismo_site_file)"
  raw="$(_seismo_site_raw "$key" "$file")"; st=$?
  if [[ $st == 1 ]]; then
    case "$key" in
      SEISMO_PLUGIN_ROOT) (cd "$_SEISMO_SITE_LIB/../.." && pwd -P | tr -d '\n'); return 0 ;;
      SEISMO_PROJECT_ROOT) { git rev-parse --show-toplevel 2>/dev/null || pwd -P; } | tr -d '\n'; return 0 ;;
      HOME) (cd ~ && pwd | tr -d '\n'); return 0 ;;
    esac
  fi
  [[ $st == 0 ]] || return $st
  if [[ "${raw:0:1}" == "l" ]]; then printf '%s' "${raw:1}"; return 0; fi
  _seismo_site_expand "${raw:1}" "$depth"
}

# Like site.py, a malformed site file is an error for every key, also for keys the environment sets.
seismo_site_get() { seismo_site_validate || return 2; _seismo_site_get_depth "$1" 0; }

seismo_site_require() { # seismo_site_require KEY [who needs it]
  local v st file
  v="$(seismo_site_get "$1")"; st=$?
  [[ $st == 2 ]] && return 2
  file="$(seismo_site_file)"
  if [[ $st != 0 || -z "$v" ]]; then
    if [[ -f "$file" ]]; then
      echo "seismo-agents: $1 is set neither in the environment nor in $file${2:+ (needed by $2)}. Add it there (template: site.env.example in the plugin). No default path is used." >&2
    else
      echo "seismo-agents: $1 is not set${2:+ (needed by $2)}. No site config at $file. Create it with \"seismo site init\" (template: site.env.example in the plugin) and set $1, or export it. No default path is used." >&2
    fi
    return 1
  fi
  case "$v" in /path/to/*) echo "seismo-agents: $1 still holds the template value $v (site config $file)" >&2; return 1 ;; esac
  printf '%s' "$v"
}
