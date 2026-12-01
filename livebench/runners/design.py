"""design: produce a PDF document from a brief. Graded on the file alone.

Each task is a directory under tasks/design/<task>/:

  records.jsonl     task_id, request (the brief, exactly as the model gets it)
  judgespec.json    the content checks and battery observations (runner-side only, see livebench/judges/design.py)
  refs/             base_v1.pdf and show_v1.pdf, the certified reference documents the craft votes compare against
  inputs/           optional files the brief refers to, seeded into <uploads> before the model's first turn

The model authors HTML and renders it with `html_to_pdf` (Paged.js in headless Chromium, in the image), or builds the PDF any other
way. After its last turn the suite takes the most recently modified top-level .pdf in the work directory (size-capped),
copies it to the run directory and livebench/judges/design.py grades it there: nothing the model left in the sandbox runs during
grading.
"""
from __future__ import annotations

import os
import shlex
from pathlib import Path
from typing import Optional

from livebench.harness.loop import LoopStats
from livebench.harness.sandbox.client import SandboxClient
from livebench.harness.tools.base import Tool
from livebench.harness.tools.bash import BashTool
from livebench.harness.tools.files import BatchFileReadTool, BatchFileStrReplaceTool, BatchFileWriteTool, GrepTool
from livebench.harness.tools.stop import StopTool
from livebench.harness.tools.web_search import ScrapeUrlContentTool, WebSearchTool, search_provider_problem
from livebench.judges.design import grade
from livebench.runners.base import Suite, TaskRecord
from livebench.runners.sandbox_io import push_dir, read_file

SANDBOX_HOME = os.environ.get('LIVEBENCH_SANDBOX_HOME', '/home/ubuntu')
UPLOADS = f'{SANDBOX_HOME}/Uploads'
MAX_PDF_BYTES = 50_000_000

SYSTEM_PROMPT = """You are a document engineer producing PDF deliverables on a Linux computer. You work alone: read the request, produce the PDF fully, and stop when done.

Current date: {current_date}. User timezone: UTC.

# Workspace
- All work happens in {work}: write HTML sources and every output PDF there (e.g. {work}/report.html -> {work}/report.pdf). When the request names an output filename, use exactly that filename, inside {work}.
- Uploaded input files (source PDFs, CSVs, images, documents) are at {uploads}/<filename>. NEVER modify an uploaded file in place — always write results to a new file in {work}.

# Creating a new PDF
- Author the document as a standalone HTML file, then render it: `html_to_pdf <file>.html --output <file>.pdf` (A4 paged output via Playwright + Paged.js; orphan/widow handling is auto-injected — do not add `orphans:`/`widows:` CSS yourself).
- All visuals must be your own work: CSS and inline SVG. Do not reference external image URLs; if you truly need a raster image (e.g. one extracted from an uploaded file), embed it as a data: URI or reference its local file path.

# Manipulating an uploaded PDF
- Work directly with bash and Python on the file from {uploads}/ (install what you need: `pip install -q <pkg>`), writing the result to a new .pdf in {work}.
- Preserve everything the request does not ask you to change: page size, orientation, fonts, and untouched pages and content.

# How your work is graded
When you stop (or run out of turns), the harness collects the .pdf files in {work} exactly as they stand and treats the most recently modified one as the primary deliverable. Its pages are rendered to images and judged on how well the content fulfils the request, layout and typography, and rendering quality. No .pdf in {work} means nothing ships; a stale render ships stale content — re-render after any HTML edit you want reflected.
- web_search and scrape_url_content are available when the request needs facts or source material you are not certain of.

# Working rules
- Implement the request completely. Do not ask the user questions; make reasonable decisions and note them briefly in your final summary.
- You have at most {iteration_limit} turns in this session. Budget them: plan, author or manipulate, render, then stop.
- Call stop when you are finished."""


class DesignSuite(Suite):
    uses_images = True   # the model can view its own rendered pages (batch_file_read on a PNG)
    task_type = 'design'
    task_file = 'tasks/design'
    iteration_limit = 128

    def system_prompt(self, task: TaskRecord, ctx: dict) -> str:
        return SYSTEM_PROMPT.format(current_date=ctx['current_date'], work=ctx['project_path'], uploads=UPLOADS,
                                    iteration_limit=self.iteration_limit)

    def tools(self, sandbox: SandboxClient, ctx: dict) -> list[Tool]:
        return [BashTool(sandbox, ctx), BatchFileReadTool(sandbox, ctx), BatchFileWriteTool(sandbox, ctx),
                BatchFileStrReplaceTool(sandbox, ctx), GrepTool(sandbox, ctx), WebSearchTool(sandbox, ctx),
                ScrapeUrlContentTool(sandbox, ctx), StopTool(sandbox, ctx)]

    def preflight(self) -> Optional[str]:
        missing = [k for k in ('GEMINI_API_KEY', 'ANTHROPIC_API_KEY') if not os.environ.get(k)]
        if missing:
            return f'the design grader needs {" and ".join(missing)} (vision votes and strict review)'
        return search_provider_problem()

    def setup(self, sandbox: SandboxClient, task: TaskRecord, ctx: dict):
        # One project directory per run, as the scored harness names it: /home/ubuntu/pdf_<run_id>.
        ctx['project_path'] = f'{SANDBOX_HOME}/pdf_{ctx["run_id"]}'
        sandbox.run(f'mkdir -p {ctx["project_path"]} {UPLOADS}')
        inputs = task.source.parent / 'inputs'
        if inputs.is_dir():
            push_dir(sandbox, inputs, UPLOADS)

    def user_message(self, task: TaskRecord, ctx: dict) -> str:
        return task.request

    def finalize(self, sandbox: SandboxClient, task: TaskRecord, ctx: dict, stats: LoopStats):
        task_dir = task.source.parent
        out = Path(ctx['out_dir']) / task.task_id
        # Newest regular .pdf at the top of the work directory (symlinks and directories are not deliverables).
        work = shlex.quote(ctx['project_path'])
        newest = sandbox.run(f"find {work} -maxdepth 1 -type f -name '*.pdf' -printf '%T@ %p\\n' "
                             f"2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-").strip()
        pdf_path = None
        if newest:
            data = read_file(sandbox, newest, MAX_PDF_BYTES)
            if data is None:
                ctx['score'], ctx['grade_detail'] = None, {'reason': f'{newest} could not be read out (over the size cap?)'}
                return
            pdf_path = out / 'deliverable.pdf'
            out.mkdir(parents=True, exist_ok=True)
            pdf_path.write_bytes(data)
        model = ctx.get('provenance', {}).get('model', {})
        result = grade(task.task_id, task_dir, task.request, pdf_path, out / 'grading',
                       model_names=(model.get('model', ''), model.get('display_name', '')))
        result['deliverable'] = newest or None
        ctx['score'], ctx['grade_detail'] = result['score'], result

    def result_row(self, task: TaskRecord, ctx: dict, stats: LoopStats, transcript_path: Optional[Path]) -> dict:
        return {
            'task_id': task.task_id, 'task_type': self.task_type,
            'score': ctx.get('score'), 'grade_detail': ctx.get('grade_detail'), 'env_fault': ctx.get('env_fault'),
            'stop_message': ctx.get('stop_message'),
            'finish_reason': 'env_fault' if ctx.get('env_fault') and stats.finish_reason != 'error' else stats.finish_reason,
            'duration': stats.duration, 'error': stats.error,
            'metrics': {'iterations': stats.iterations, 'tool_calls': len(stats.tool_calls), 'llm_calls': stats.llm_calls},
            'provenance': ctx.get('provenance', {}),
        }


SUITE = DesignSuite
