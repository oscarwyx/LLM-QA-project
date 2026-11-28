"""Verify packaged evidence and redraw the four-cell presentation on CPU.

No training, model loading, model downloads, inference or external evaluation.
"""
import argparse
import ast
import base64
import hashlib
import html
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def render_html(nb, title='From Pretraining to QA'):
    """Embed recorded cell outputs without depending on Jupyter HTML templates."""
    from nbconvert.filters.markdown import markdown2html
    sections = []
    for cell in nb.cells:
        if cell.cell_type == 'markdown':
            sections.append('<section>' + markdown2html(cell.source) + '</section>')
            continue
        body = []
        for output in cell.get('outputs', []):
            data = output.get('data', {})
            if 'image/png' in data:
                body.append('<img alt="Recorded experiment figure" src="data:image/png;base64,'
                            + data['image/png'].replace('\n', '') + '">')
            elif 'text/html' in data:
                body.append(data['text/html'])
            elif 'text/markdown' in data:
                body.append(markdown2html(data['text/markdown']))
            elif output.output_type == 'stream':
                body.append('<pre>' + html.escape(output.text) + '</pre>')
            elif 'text/plain' in data:
                body.append('<pre>' + html.escape(data['text/plain']) + '</pre>')
        sections.append('<section>' + ''.join(body) + '</section>')
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>' + html.escape(title) + '</title><style>'
            'body{background:white;color:#222;font:16px/1.55 system-ui;margin:0}'
            'header{max-width:1060px;margin:24px auto 0;padding:0 24px 14px;border-bottom:1px solid #ddd}'
            'main{max-width:1060px;margin:20px auto;padding:0 24px}'
            'section{padding:8px 0;margin:0 0 16px;overflow:auto}'
            'img{max-width:100%;height:auto}table{border-collapse:collapse;max-width:100%}'
            'th,td{padding:7px 10px;text-align:left;border-bottom:1px solid #dce5ea}'
            'pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}'
            'a{color:#196b78}h1,h2,h3{line-height:1.3}h2{font-size:24px}h3{font-size:20px}'
            '@media print{header,details{display:none}body{background:white}}'
            '</style></head><body><header>' + html.escape(title) + '</header><main>'
            + ''.join(sections) + '</main></body></html>')


def verify():
    manifest = json.loads((ROOT / 'repro/package_manifest.json').read_text())
    for name, digest in manifest['files'].items():
        path = ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Packaged file differs from its recorded SHA256: {name}')
    raw = json.loads((ROOT / 'repro/raw_index.json').read_text())
    for row in raw:
        digest = hashlib.sha256((ROOT / row['packaged_path']).read_bytes()).hexdigest()
        if digest != row['sha256']:
            raise ValueError(f'Original evidence hash mismatch: {row["packaged_path"]}')
    data = json.loads((ROOT / 'results/evidence.json').read_text())
    notebook = json.loads((ROOT / 'notebooks/pretraining_qa_4cells.ipynb').read_text())
    assert len(notebook['cells']) == 4
    tree = ast.parse(''.join(notebook['cells'][0]['source']))
    assignment = next(n for n in tree.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == 'DATA' for t in n.targets))
    embedded = json.loads(ast.literal_eval(assignment.value.args[0]))
    assert embedded == data, 'Notebook evidence differs from the packaged measurements'
    assert len(data['budget']) == 6 and {r['seed'] for r in data['budget']} == {101}
    assert len(data['lora']) == 6 and len({r['qa_sha256'] for r in data['lora']}) == 1
    assert len(data['full']) == 4 and len({r['order_sha256'] for r in data['full']}) == 1
    for row in data['full']:
        assert [s['step'] for s in row['snapshots']] == [0, 128, 256, 512, 1024]
    return dict(packaged_files=len(manifest['files']), original_records=len(raw),
                embedded_evidence_identical=True, verification='passed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'reproduced')
    args = parser.parse_args()
    audit = verify()
    if args.verify_only:
        print(json.dumps(audit, indent=2))
        return
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    for key, name in [('IPYTHONDIR', 'ipython'), ('JUPYTER_RUNTIME_DIR', 'jupyter'),
                      ('MPLCONFIGDIR', 'matplotlib')]:
        path = out / '.runtime' / name
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    import nbformat
    from nbclient import NotebookClient
    from jupyter_client import KernelManager
    nb = nbformat.read(ROOT / 'notebooks/pretraining_qa_4cells.ipynb', as_version=4)
    km = KernelManager(kernel_name='python3')
    km.kernel_spec.argv[0] = sys.executable
    NotebookClient(nb, km=km, timeout=180,
                   resources={'metadata': {'path': str(ROOT)}}).execute()
    assert [c.execution_count for c in nb.cells] == [1, 2, 3, 4]
    assert not any(o.output_type == 'error' for c in nb.cells for o in c.outputs)
    nbformat.write(nb, out / 'pretraining_qa_4cells.ipynb')
    figures = []
    for i, cell in enumerate(nb.cells, 1):
        figure_number = 0
        for output in cell.outputs:
            image = output.get('data', {}).get('image/png')
            if image:
                figure_number += 1
                suffix = '' if figure_number == 1 else f'_{figure_number}'
                name = f'cell_{i}_figure{suffix}.png'
                (out / name).write_bytes(base64.b64decode(image))
                figures.append(name)
    (out / 'pretraining_qa_4cells.html').write_text(render_html(nb))
    audit.update(executed_cells=4, errors=0, figures=figures,
                 no_training_or_model_inference=True)
    (out / 'execution_check.json').write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))
    print(out)


if __name__ == '__main__':
    main()
