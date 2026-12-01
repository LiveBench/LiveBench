"""research: a written research deliverable, graded on the report the model leaves on disk.

Each task is a directory under tasks/research/<task>/:

  records.jsonl   task_id, request (exactly as the model gets it), seed_files_dir (optional, relative to tasks/research)
  seeds/          the task's input files, written into the project directory before the model's first turn

The system prompt is the one the scored research tasks ran under, verbatim; only the sandbox home is a parameter, and
with the default home (/home/ubuntu) the rendered prompt is byte-identical. The model gets bash, the file tools, grep,
web_search, scrape_url_content and stop.

The deliverable is whatever top-level .md files the model leaves in the project directory: after its last turn the
suite reads them out (size-capped, newest-modified first, so the primary leads; seed .md files are collected too, as
they were in scored runs) and livebench/judges/research.py grades them on the runner. Notes in subdirectories are never
collected. Nothing the model left in the sandbox runs during grading.
"""
from __future__ import annotations

import base64
import os
import shlex
from pathlib import Path
from typing import Optional

from livebench.harness.loop import LoopStats
from livebench.harness.sandbox.client import SandboxClient
from livebench.harness.tools.base import Tool
from livebench.harness.tools.bash import BashTool
from livebench.harness.tools.files import (
    BatchFileReadTool,
    BatchFileStrReplaceTool,
    BatchFileWriteTool,
    GrepTool,
)
from livebench.harness.tools.stop import StopTool
from livebench.harness.tools.web_search import ScrapeUrlContentTool, WebSearchTool, search_provider_problem
from livebench.judges.research import grade
from livebench.runners.base import Suite, TaskRecord, category_root
from livebench.runners.sandbox_io import push_files, read_file

REPO_ROOT = Path(__file__).resolve().parents[2]
SANDBOX_HOME = os.environ.get('LIVEBENCH_SANDBOX_HOME', '/home/ubuntu')
TASK_TYPE = 'research'
ITERATION_LIMIT = 200
PROMPT_VERSION = 'v3'
UPLOAD_LOCATION = 'Uploads'
# Bounds on task-provided seed files: anything beyond these is a malformed task, not input to truncate silently, so
# the whole seed is rejected rather than half-applied.
SEED_MAX_FILES = 40
SEED_MAX_TOTAL_BYTES = 4 * 1024 * 1024
# A "report" larger than this is not a report: its head is graded, and the row says it was truncated.
REPORT_MAX_BYTES = 2 * 1024 * 1024

SYSTEM_PROMPT = """You are a research analyst producing written research deliverables on a Linux computer. You work alone: read the request, do the research fully, write the report, and stop when done.

Current date: {current_date}. User timezone: {timezone}.

# Workspace
- The final deliverable is a markdown report at the top level of {project_path} (e.g. {project_path}/report.md). When the request names an output filename, use exactly that filename, inside {project_path}.
- Keep working notes, gathered evidence and scratch files under {project_path}/notes/ — they are yours alone and never ship. Never write drafts, outlines or scratch .md files at the top level of {project_path}: EVERY top-level .md is collected as a deliverable, and the newest one is treated as primary.
- Uploaded input files (source documents, CSVs, spreadsheets) are at {uploads}/<filename>. NEVER modify an uploaded file in place.

# Doing the research
- web_search finds sources; scrape_url_content reads them (up to 5 URLs per call; handles web pages and .pdf links). Search in the language of the country the facts live in, not only English.
- Old tool outputs are elided from your context as the session grows: save load-bearing evidence (figures, quotes, table rows, and the URL each came from) into files under {project_path}/notes/ as soon as you find it — re-reading a file is cheap, re-scraping is not.
- Do ALL arithmetic with bash/Python (`pip install -q <pkg>` as needed), never in your head, and show the calculation in the report wherever the request asks for visible arithmetic.
- Cite the source of every external fact in the report.

# How your work is graded
When you stop (or run out of turns), the harness collects the top-level .md files in {project_path} exactly as they stand and treats the most recently modified one as the primary deliverable. It is judged on whether the conclusions are right, whether the evidence is real and cited, whether the arithmetic holds, and whether the report follows the request's instructions exactly (sections, tables, word limits, labeled lines). No top-level .md in {project_path} means nothing ships.

# Working rules
- Implement the request completely. Do not ask the user questions; make reasonable decisions and note them briefly in the report.
- Report a claim you could not verify as unverified — never guess it.
- You have at most {iteration_limit} turns in this session. Budget them: plan, search, read, compute, write, then stop.
- Call stop when you are finished."""

SEED_NOTICE = ("\n\n# Provided files\nThe request's input files already exist: {names} are in "
               '{project_path}. They are part of the task — read them before relying on '
               'them, and never recreate or overwrite them.')


class ResearchSuite(Suite):
    uses_images = True
    task_type = TASK_TYPE
    task_file = 'tasks/research'
    iteration_limit = ITERATION_LIMIT
    bare_text_reprompts = 3   # a report pasted as the final chat message (no note file, no stop) gets nudged, not ended

    def system_prompt(self, task: TaskRecord, ctx: dict) -> str:
        prompt = SYSTEM_PROMPT.format(current_date=ctx['current_date'], timezone=ctx['timezone'],
                                      project_path=ctx['project_path'], iteration_limit=self.iteration_limit,
                                      uploads=f'{SANDBOX_HOME}/{UPLOAD_LOCATION}')
        # Keyed off what was actually seeded.
        seeded = ctx.get('seeded_files') or []
        if seeded:
            names = ', '.join(sorted(seeded, key=lambda n: (len(n), n)))
            prompt += SEED_NOTICE.format(names=names, project_path=ctx['project_path'])
        return prompt

    def tools(self, sandbox: SandboxClient, ctx: dict) -> list[Tool]:
        return [BashTool(sandbox, ctx), BatchFileReadTool(sandbox, ctx), BatchFileWriteTool(sandbox, ctx),
                BatchFileStrReplaceTool(sandbox, ctx), GrepTool(sandbox, ctx), WebSearchTool(sandbox, ctx),
                ScrapeUrlContentTool(sandbox, ctx), StopTool(sandbox, ctx)]

    def seed_paths(self, task: TaskRecord) -> list[Path]:
        """Resolve the task's seed_files_dir to a sorted file list, or [] when it has none."""
        seed_dir = task.raw.get('seed_files_dir')
        if not seed_dir:
            return []
        root = category_root(task, REPO_ROOT / 'tasks' / 'research').resolve()
        base = (root / seed_dir).resolve()
        if root not in base.parents:
            raise ValueError(f'seed_files_dir {seed_dir!r} escapes the {TASK_TYPE} tasks directory')
        if not base.is_dir():
            raise ValueError(f'seed_files_dir {seed_dir!r} does not exist')
        paths = sorted(p for p in base.iterdir() if p.is_file())
        if not paths:
            raise ValueError(f'seed_files_dir {seed_dir!r} has no files')
        if len(paths) > SEED_MAX_FILES:
            raise ValueError(f'seed_files_dir {seed_dir!r} has {len(paths)} files (max {SEED_MAX_FILES})')
        total = sum(p.stat().st_size for p in paths)
        if total > SEED_MAX_TOTAL_BYTES:
            raise ValueError(f'seed_files_dir {seed_dir!r} is {total} bytes (max {SEED_MAX_TOTAL_BYTES})')
        return paths

    def preflight(self) -> Optional[str]:
        return search_provider_problem()

    def setup(self, sandbox: SandboxClient, task: TaskRecord, ctx: dict):
        project_path = f'{SANDBOX_HOME}/research_{ctx["run_id"]}'
        upload_dir = f'{SANDBOX_HOME}/{UPLOAD_LOCATION}'
        sandbox.run(f'mkdir -p {shlex.quote(project_path)}/notes {shlex.quote(upload_dir)}')
        ctx['project_path'] = project_path
        seeds = self.seed_paths(task)
        if seeds:
            push_files(sandbox, {p.name: p.read_bytes() for p in seeds}, project_path)
            # Freshly written files, one after another (the archive would otherwise leave them dated 1970).
            sandbox.run(' && '.join(f'touch -- {shlex.quote(f"{project_path}/{p.name}")}' for p in seeds))
        ctx['seeded_files'] = [p.name for p in seeds]
        # doc_infos are uploaded files (base64 content), distinct from seed files (which land in the project dir).
        uploads = {d['filename']: base64.b64decode(d.get('content') or '') for d in task.doc_infos}
        if uploads:
            push_files(sandbox, uploads, upload_dir)
        ctx['uploads'] = sorted(uploads)

    def finalize(self, sandbox: SandboxClient, task: TaskRecord, ctx: dict, stats: LoopStats):
        """Read out the top-level .md deliverables, newest-modified first so the primary leads, and grade them."""
        project_path = ctx['project_path']
        listing = sandbox.run(f'ls -1t {shlex.quote(project_path)}/*.md 2>/dev/null || true')
        names, contents, warnings = [], [], []
        for line in listing.splitlines():
            path = line.strip()
            if not path.endswith('.md'):
                continue
            data = read_file(sandbox, path, REPORT_MAX_BYTES)
            if data is None:
                # Over the cap (or not a regular file): grade the head of a regular file, as the scored runner did.
                size = sandbox.run(f'[ -f {shlex.quote(path)} ] && [ ! -L {shlex.quote(path)} ] && stat -c %s '
                                   f'{shlex.quote(path)} || echo 0').strip()
                if not size.isdigit() or int(size) <= REPORT_MAX_BYTES:
                    warnings.append(f'{path}: not a regular file, skipped')
                    continue
                head = f'{project_path}/notes/.head-{Path(path).name}'
                sandbox.run(f'head -c {REPORT_MAX_BYTES} {shlex.quote(path)} > {shlex.quote(head)}')
                data = read_file(sandbox, head, REPORT_MAX_BYTES) or b''
                warnings.append(f'{path}: {size} bytes, truncated to {REPORT_MAX_BYTES}')
            names.append(Path(path).name)
            contents.append(data.decode('utf-8', errors='replace'))
        ctx['research_filenames'] = names
        ctx['research'] = contents
        ctx['finalize_warnings'] = warnings
        result = grade(task.task_id, contents, names)
        ctx['score'], ctx['grade_detail'] = result['score'], result

    def result_row(self, task: TaskRecord, ctx: dict, stats: LoopStats, transcript_path: Optional[Path]) -> dict:
        reports = ctx.get('research') or []
        metrics = {
            'num_bash_commands': stats.tool_count('bash'),
            'num_file_reads': stats.tool_count('batch_file_read'),
            'num_file_writes': stats.tool_count('batch_file_write', 'batch_file_str_replace'),
            'num_greps': stats.tool_count('grep'),
            'num_web_searches': stats.tool_count('web_search'),
            'num_scrapes': stats.tool_count('scrape_url_content'),
            'iterations': stats.iterations,
            'report_count': len(reports),
            'report_chars': sum(len(r or '') for r in reports),
            'tool_calls': len(stats.tool_calls),
            'llm_calls': stats.llm_calls,
        }
        return {
            'task_id': task.task_id, 'task_type': TASK_TYPE,
            'score': ctx.get('score'), 'grade_detail': ctx.get('grade_detail'), 'env_fault': ctx.get('env_fault'),
            'stop_message': ctx.get('stop_message'),
            'research_filenames': ctx.get('research_filenames') or [], 'research': reports,
            'search_log': ctx.get('search_log', []), 'scrape_log': ctx.get('scrape_log', []),
            'finish_reason': 'env_fault' if ctx.get('env_fault') and stats.finish_reason != 'error' else stats.finish_reason,
            'duration': stats.duration, 'error': stats.error, 'metrics': metrics,
            'provenance': {'prompt_version': PROMPT_VERSION, 'iteration_limit': self.iteration_limit,
                           'seeded_files': ctx.get('seeded_files'), 'uploads': ctx.get('uploads'),
                           'finalize_warnings': ctx.get('finalize_warnings'), **ctx.get('provenance', {})},
        }


SUITE = ResearchSuite
