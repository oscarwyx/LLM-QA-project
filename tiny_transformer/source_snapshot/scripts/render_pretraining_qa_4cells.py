"""Execute the four-cell result notebook and export a self-contained talk view."""
import base64
import html
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/llm_project/pretraining_qa_4cells'
os.environ['IPYTHONDIR'] = str(OUT / '.execution/ipython')
os.environ['JUPYTER_RUNTIME_DIR'] = str(OUT / '.execution/jupyter')
os.environ['MPLCONFIGDIR'] = str(OUT / '.execution/matplotlib')
for env in ['IPYTHONDIR', 'JUPYTER_RUNTIME_DIR', 'MPLCONFIGDIR']:
    Path(os.environ[env]).mkdir(parents=True, exist_ok=True)

import nbformat
from nbclient import NotebookClient
from nbconvert.filters.markdown import markdown2html
from jupyter_client import KernelManager

path = OUT / 'pretraining_qa_4cells.ipynb'
nb = nbformat.read(path, as_version=4)
km = KernelManager(kernel_name='python3')
km.kernel_spec.argv[0] = sys.executable
NotebookClient(nb, km=km, timeout=180, resources={'metadata': {'path': str(OUT)}}).execute()
assert len(nb.cells) == 4 and all(c.cell_type == 'code' for c in nb.cells)
assert all(c.execution_count == i + 1 for i, c in enumerate(nb.cells))
assert all(o.output_type != 'error' for c in nb.cells for o in c.outputs)
nbformat.write(nb, path)

sections = []
figures = []
for number, cell in enumerate(nb.cells, 1):
    body = []
    figure_number = 0
    for output in cell.outputs:
        data = output.get('data', {})
        if 'image/png' in data:
            b64 = data['image/png'].replace('\n', '')
            figure_number += 1
            suffix = '' if figure_number == 1 else f'_{figure_number}'
            name = f'cell_{number}_figure{suffix}.png'
            (OUT / name).write_bytes(base64.b64decode(b64))
            figures.append(name)
            body.append(f'<img alt="Question {number} recorded result figure" src="data:image/png;base64,{b64}">')
        elif 'text/html' in data:
            body.append(data['text/html'])
        elif 'text/markdown' in data:
            body.append(markdown2html(data['text/markdown']))
        elif output.output_type == 'stream':
            body.append('<pre>'+html.escape(output.text)+'</pre>')
    sections.append(f'<section id="q{number}" class="question">'+''.join(body)+'</section>')

page = '''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>From Pretraining to QA · Four Questions</title>
<style>
:root{color-scheme:light}*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:90px}
body{margin:0;background:white;color:#222;font:16px/1.55 system-ui,-apple-system,sans-serif}
nav{display:flex;gap:18px;flex-wrap:wrap;max-width:1060px;margin:24px auto 0;
padding:0 24px 14px;border-bottom:1px solid #ddd}
nav b{display:none}nav a{color:#176b78;text-decoration:none;font-size:14px}
nav a:hover{text-decoration:underline}
main{max-width:1060px;margin:20px auto 65px;padding:0 24px}.question{
padding:10px 0 28px;margin-bottom:20px;border-bottom:1px solid #ddd}
img{display:block;max-width:100%;height:auto;margin:16px auto}p{margin:10px 0 14px}
h1{font-size:29px;line-height:1.2;margin:8px 0 14px}h2{font-size:23px;font-weight:600}h3{font-size:19px}
table{border-collapse:collapse;font-size:14px}th,td{padding:8px 12px;text-align:left;border-bottom:1px solid #ddd}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:13px/1.6 ui-monospace,monospace}
.source{border-top:1px solid #dce6ed;padding-top:10px;margin-top:20px;font-size:13px;color:#607886}
.source summary{cursor:pointer}.source pre{background:#f5f7f9;padding:16px;max-height:500px;overflow:auto}
@media(max-width:650px){.question{padding:16px}body{font-size:15px}nav b{width:100%}}
@media print{nav,.source,details{display:none}.question{break-before:page;border:none;margin:0;padding:0}
.question:first-child{break-before:auto}body{background:white}main{margin:0;padding:0}}
</style></head><body><nav><b>FROM PRETRAINING TO QA · ≈5 MIN</b>
<a href="#q1">1 · Language ability</a><a href="#q2">2 · Adaptation</a><a href="#q3">3 · Pretraining factors</a>
<a href="#q4">4 · Generalization</a></nav><main>'''+''.join(sections)+'''</main></body></html>'''
(OUT / 'pretraining_qa_4cells.html').write_text(page)
audit = dict(cells=4, execution_counts=[c.execution_count for c in nb.cells], errors=0,
             figures=figures, execution='All four cells executed with the local Python kernel',
             no_gpu_or_network_used_by_notebook=True)
(OUT / 'execution_check.json').write_text(json.dumps(audit, indent=2))
print(json.dumps(audit))
print(OUT / 'pretraining_qa_4cells.html')
