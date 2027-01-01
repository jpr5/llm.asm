package once

import (
	"encoding/json"
	"go/ast"
	"go/importer"
	"go/parser"
	"go/token"
	"go/types"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

// Every field of every structure that JSON is read into here says how it is spelled there: without a tag the name is Go's, with a capital,
// and what the other side writes would be refused. Looked at are the types of all calls of Unmarshal and Check, wherever they are.
func TestEveryFieldSaysItsName(t *testing.T) {
	if _, err := exec.LookPath("go"); err != nil {
		t.Skip("no go here")
	}
	c := exec.Command("go", "list", "-export", "-deps", "-tags", "attest,splitting", "-json=ImportPath,Export,Dir,GoFiles,DepOnly", "llm-asm/server/...")
	c.Env = append(os.Environ(), "GOOS=linux", "CGO_ENABLED=0")
	c.Stderr = os.Stderr
	out, err := c.Output()
	if err != nil {
		t.Fatal(err)
	}
	type listed struct {
		ImportPath, Export, Dir string
		GoFiles                 []string
		DepOnly                 bool
	}
	var ours []listed
	export := map[string]string{}
	for d := json.NewDecoder(strings.NewReader(string(out))); ; {
		var p listed
		if err := d.Decode(&p); err == io.EOF {
			break
		} else if err != nil {
			t.Fatal(err)
		}
		export[p.ImportPath] = p.Export
		if !p.DepOnly {
			ours = append(ours, p)
		}
	}
	// into: who reads JSON into which of its arguments; a function that hands one of its own on is one, too
	const here = "llm-asm/server/internal/once"
	into := map[string]int{here + ".Unmarshal": 1, here + ".Check": 1}
	calls := 0
	type parsed struct {
		listed
		fset  *token.FileSet
		files []*ast.File
		info  *types.Info
	}
	var all []parsed
	for _, p := range ours {
		q := parsed{listed: p, fset: token.NewFileSet(), info: &types.Info{Types: map[ast.Expr]types.TypeAndValue{}, Uses: map[*ast.Ident]types.Object{}, Defs: map[*ast.Ident]types.Object{}}}
		uses := false
		for _, n := range p.GoFiles {
			f, err := parser.ParseFile(q.fset, filepath.Join(p.Dir, n), nil, 0)
			if err != nil {
				t.Fatal(err)
			}
			for _, i := range f.Imports {
				uses = uses || i.Path.Value == `"`+here+`"` || i.Path.Value == `"llm-asm/server/internal/start"`
			}
			q.files = append(q.files, f)
		}
		if !uses {
			continue
		}
		conf := types.Config{Importer: importer.ForCompiler(q.fset, "gc", func(path string) (io.ReadCloser, error) { return os.Open(export[path]) }), Sizes: types.SizesFor("gc", "amd64")}
		if _, err := conf.Check(p.ImportPath, q.fset, q.files, q.info); err != nil {
			t.Fatal(err)
		}
		all = append(all, q)
	}
	each := func(do func(p parsed, in *ast.FuncDecl, call *ast.CallExpr, arg ast.Expr)) {
		for _, p := range all {
			for _, f := range p.files {
				for _, d := range f.Decls {
					in, _ := d.(*ast.FuncDecl)
					ast.Inspect(d, func(n ast.Node) bool {
						call, ok := n.(*ast.CallExpr)
						if !ok {
							return true
						}
						var id *ast.Ident
						switch x := call.Fun.(type) {
						case *ast.SelectorExpr:
							id = x.Sel
						case *ast.Ident:
							id = x
						default:
							return true
						}
						if f, ok := p.info.Uses[id].(*types.Func); ok {
							if k, reads := into[f.FullName()]; reads && k < len(call.Args) {
								do(p, in, call, call.Args[k])
							}
						}
						return true
					})
				}
			}
		}
	}
	own := func(p parsed, in *ast.FuncDecl, arg ast.Expr) (name string, k int) {
		if id, ok := arg.(*ast.Ident); ok && in != nil {
			for _, f := range in.Type.Params.List {
				for _, n := range f.Names {
					if p.info.Defs[n] == p.info.Uses[id] && types.IsInterface(p.info.Types[arg].Type) {
						return p.info.Defs[in.Name].(*types.Func).FullName(), k
					}
					k++
				}
			}
		}
		return "", 0
	}
	for was := 0; was != len(into); {
		was = len(into)
		each(func(p parsed, in *ast.FuncDecl, _ *ast.CallExpr, arg ast.Expr) {
			if name, k := own(p, in, arg); name != "" {
				into[name] = k
			}
		})
	}
	each(func(p parsed, in *ast.FuncDecl, call *ast.CallExpr, arg ast.Expr) {
		if name, _ := own(p, in, arg); name != "" {
			return
		}
		calls++
		at := p.fset.Position(call.Pos())
		for _, x := range unnamed(p.info.Types[arg].Type, "", nil) {
			t.Errorf("%s:%d: %s", strings.TrimPrefix(at.Filename, p.Dir+"/"), at.Line, x)
		}
	})
	if calls < 30 {
		t.Errorf("%d calls were found", calls)
	}
}

func unnamed(t types.Type, at string, in []types.Type) (l []string) {
	for _, o := range in {
		if types.Identical(o, t) {
			return nil
		}
	}
	in = append(in, t)
	if n, ok := types.Unalias(t).(*types.Named); ok {
		if o, _, _ := types.LookupFieldOrMethod(types.NewPointer(n), true, n.Obj().Pkg(), "UnmarshalJSON"); o != nil {
			return nil
		}
	}
	switch u := t.Underlying().(type) {
	case *types.Pointer:
		return unnamed(u.Elem(), at, in)
	case *types.Slice:
		return unnamed(u.Elem(), at+"[]", in)
	case *types.Array:
		return unnamed(u.Elem(), at+"[]", in)
	case *types.Map:
		return unnamed(u.Elem(), at+"{}", in)
	case *types.Interface:
		if u.NumMethods() > 0 || len(in) == 1 {
			return []string{at + " is " + t.String() + ": what it is read into isn't seen here"}
		}
	case *types.Struct:
		for i := range u.NumFields() {
			f, tag := u.Field(i), reflect.StructTag(u.Tag(i)).Get("json")
			name, _, _ := strings.Cut(tag, ",")
			switch {
			case !f.Exported() && !f.Embedded() || tag == "-":
				continue
			case name == "" && !f.Embedded():
				l = append(l, at+"."+f.Name()+" has no name for JSON")
			}
			l = append(l, unnamed(f.Type(), at+"."+f.Name(), in)...)
		}
	}
	return l
}
