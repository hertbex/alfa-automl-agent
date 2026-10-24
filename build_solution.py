"""Build the flat ZIP required by the organizers. No credentials or data included."""
import ast
import hashlib
import json
from pathlib import Path
import zipfile
import argparse

class FlatImports(ast.NodeTransformer):
    def visit_ImportFrom(self,node):
        if node.level:
            if node.level != 1 or not node.module:
                raise ValueError('Unsupported relative import')
            node.module='automl_'+node.module
            node.level=0
        return node

def build(source, requirements, output, *, seconds=10740, experiments=20):
    if not 150 <= seconds <= 10740 or not 1 <= experiments <= 30:
        raise ValueError('Invalid execution budget')
    entry='from automl_platform_entry import main\nif __name__ == "__main__":\n    raise SystemExit(main(default_seconds='+repr(seconds)+', default_experiments='+repr(experiments)+'))\n'
    members={'solution.py': entry.encode(),
             'requirements.txt':Path(requirements).read_bytes()}
    for path in (Path(source)/'qwen_research').glob('*.py'):
        if path.name=='__init__.py':continue
        tree=FlatImports().visit(ast.parse(path.read_text(encoding='utf-8')))
        code=ast.unparse(ast.fix_missing_locations(tree))+'\n'
        compile(code,path.name,'exec')
        members['automl_'+path.name]=code.encode()
    # Minimal platform images lack the system libgomp that lightgbm links
    # against; ship it next to the flat modules (see automl_openmp.py).
    bundled_omp=Path(source)/'assets'/'libgomp.so.1'
    if bundled_omp.is_file():
        members['libgomp.so.1']=bundled_omp.read_bytes()
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for name,data in sorted(members.items()):
            assert '/' not in name and (name.endswith('.py') or name=='requirements.txt' or name=='libgomp.so.1')
            archive.writestr(name,data)
    assert output.stat().st_size<=100_000_000
    manifest={'zip':str(output.resolve()),'sha256':hashlib.sha256(output.read_bytes()).hexdigest(),
              'seconds_per_task':seconds,'max_experiments':experiments,
              'files':{name:hashlib.sha256(data).hexdigest() for name,data in members.items()}}
    output.with_suffix('.manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--requirements',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seconds',type=int,default=10740)
    parser.add_argument('--experiments',type=int,default=20)
    args=parser.parse_args()
    print(json.dumps(build(Path(__file__).resolve().parent,args.requirements,args.output,seconds=args.seconds,experiments=args.experiments),indent=2))
