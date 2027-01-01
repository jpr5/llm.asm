# modules.sh -- which modules a build has (server/internal/modules/modules.tsv), for the scripts that make or pack programs:
#   MODULES_OF=gpu; . "$top/scripts/modules.sh"        (without MODULES_OF: every module)
# Each module's variable (STEERING ..) is then 1 or 0, as the caller has set it or as we publish it, and
#   MODULE_DEFS    -DVARIABLE=.. for nasm and clang, for each that isn't as published; in NASMENV, too
#   MODULE_DIR     /FOLDER for each of them
#   MODULE_TAGS    ,TAG for each of them, for go build, and for each that is there and has a tag of its own (+TAG)
#   MODULE_ARGS    VARIABLE=1 or 0 for each module, for make
#   MODULE_LABELS  NAME=1 or 0 for each module that tie build has an option for
MODULE_DEFS= MODULE_DIR= MODULE_TAGS= MODULE_ARGS= MODULE_LABELS=
_table=$(tail -n +2 "${top:-.}/server/internal/modules/modules.tsv") || exit 1
while IFS='	' read -r _name _var _published _tag _folder _parts _option _; do
	case ",$_parts," in *",${MODULES_OF:-all},"* | *,all,*) ;; *) [ -z "${MODULES_OF:-}" ] || continue ;; esac
	eval "_now=\${$_var:=$_published}"
	case $_now in 0 | 1) ;; *) echo "$(basename "$0"): $_var is 0 or 1" >&2; exit 2 ;; esac
	MODULE_ARGS="$MODULE_ARGS $_var=$_now"
	[ "$_option" = - ] || MODULE_LABELS="$MODULE_LABELS $_name=$_now"
	case $_tag$_now in +*1) MODULE_TAGS=$MODULE_TAGS,${_tag#+} ;; esac
	[ "$_now" != "$_published" ] || continue
	export "${_var?}"
	MODULE_DEFS="$MODULE_DEFS -D$_var=$_now" MODULE_DIR=$MODULE_DIR/$_folder
	case $_tag in +* | -) ;; *) MODULE_TAGS=$MODULE_TAGS,$_tag ;; esac
done <<TABLE
$_table
TABLE
[ -z "$MODULE_DEFS" ] || export NASMENV="$MODULE_DEFS"
