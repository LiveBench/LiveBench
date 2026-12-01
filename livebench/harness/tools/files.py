"""File tools: batch read, batch write, batch string replace, and ripgrep search, over the sandbox's
performFileOperation and executeCommand endpoints.
"""
from __future__ import annotations

import shlex
from concurrent.futures import ThreadPoolExecutor

from livebench.harness.tools.base import TOOL_RESPONSE_TOKEN_LIMIT, Tool, ToolParam, ToolResult, truncate_text
from livebench.harness.tools.common import escape_spaces, get_absolute_file_path, parse_computer_response

BINARY_EXTS = ('.pdf', '.docx', '.xlsx', '.pptx', '.zip', '.png', '.jpg', '.jpeg', '.gif', '.webp', '.bmp', '.tiff', '.mp4', '.mp3', '.wav')
IMAGE_EXTS = ('.png', '.jpg', '.jpeg', '.gif', '.webp', '.bmp', '.tiff')


def _read_description(supports_images: bool) -> str:
    vision_lines = (
        '- Reads image files (.png, .jpg, .jpeg, .gif, .webp, .bmp, .tiff) and displays them inline for visual analysis. No additional parameters needed.\n'
        '- Reads PDF files (.pdf) and PowerPoint files (.pptx) by rendering pages/slides as images. Defaults to the first 5 pages if `pages` is not specified. Maximum 5 pages per request.\n'
    ) if supports_images else (
        '- Image files (.png, .jpg, .jpeg, .gif, .webp, .bmp, .tiff) CANNOT be viewed using this tool.\n'
        '- Reads PDF files (.pdf) as extracted text. Defaults to the first 5 pages if `pages` is not specified. Maximum 5 pages per request.\n'
    )
    return (
        'Read one or more files at once with individual settings for each file (maximum 10 files).\n'
        '- More efficient than one-by-one FileRead calls\n'
        '- Use after Glob or Grep to read multiple relevant files in a single call\n'
        '- Each file can have its own start_line/end_line range\n'
        '- Ideal for reading related files together\n'
        '- For files you only need context from (not editing), use start_line/end_line to read just the relevant section\n'
        '- Reads Word (.docx) files by converting them to readable markdown text.\n'
        + vision_lines +
        '- The markdown/image view of .docx/.pdf/.pptx is a lossy preview, not the source. Modify via the right skill/component/library (docx-expert or python-docx for .docx, openpyxl for .xlsx, `perform_subtask_presentation_edit` if available or python-pptx for .pptx, a PDF library for .pdf). Never write text back to the original path (file_write or shell redirect) — plain text corrupts these binary containers.\n'
        '- If the user wants the full PDF/PPTX, cover the WHOLE document; for a large PDF (>~40 pages) never loop 5-page reads — extract the full text once via bash (`pdftotext` or pymupdf) into a .txt and read/grep that. Read partially only if the user asks.\n'
        '- For PDF/PPTX content, use a single batch_file_read call with only one PDF/PPTX file, max 5 pages per call.'
    )


class BatchFileReadTool(Tool):
    name = 'batch_file_read'
    parameters = [
        ToolParam('files', {'type': 'array', 'items': {'type': 'object', 'properties': {
            'path': {'type': 'string', 'description': 'Absolute path of the file to read'},
            'start_line': {'type': 'integer', 'description': 'Starting line to read from, 1-based'},
            'end_line': {'type': 'integer', 'description': 'Ending line number (exclusive). Leave blank to read till the end of the file'},
            'pages': {'type': 'string', 'description': 'Only applicable to PDF (.pdf) and PowerPoint (.pptx) files. Page/slide range (e.g., "1-5", "3", "2-5"), 1-based inclusive. Max 5 pages per call.'},
            'vision': {'type': 'boolean', 'description': 'Only for PDF files. When true, renders pages as images. When false (default), extracts text as markdown.'},
            'password': {'type': 'string', 'description': 'Only applicable to encrypted PDF (.pdf) files. If a previous read returned a "password-protected" error, ask the user for the password and pass it here on the retry.'},
        }, 'required': ['path']}}, 'List of file specifications with individual settings for each file (maximum 10 files)'),
        ToolParam('show_line_numbers', 'boolean', 'Whether to show line numbers in the output for all files', required=False),
    ]

    @property
    def description(self) -> str:  # type: ignore[override]
        return _read_description(bool(self.ctx.get('supports_images', False)))

    def _read_one(self, spec: dict, show_line_numbers: bool) -> str:
        path = get_absolute_file_path(spec['path'])
        lower = path.lower()
        if lower.endswith(IMAGE_EXTS):
            return f'---BEGIN:file={path}---\nImage files cannot be viewed by this tool in this harness.\n---END:file={path}---'
        if lower.endswith('.xlsx'):
            return f'---BEGIN:file={path}---\nSpreadsheets cannot be read with this tool; use python (openpyxl/pandas) via bash.\n---END:file={path}---'
        resp = self.sandbox.file_operation(path=path, command='view_raw')
        content = parse_computer_response(resp) or ''
        start, end = spec.get('start_line'), spec.get('end_line')
        lines = content.split('\n')
        total = len(lines)
        header_bits = [f'file={path}']
        if start is not None:
            header_bits.append(f'start_line={start}')
        if end is not None:
            header_bits.append(f'end_line={end}')
        if start is not None or end is not None or show_line_numbers:
            width = len(str(end if end is not None and end <= total else total))
            if show_line_numbers:
                lines = [f'{i + 1:>{width}}| {line}' for i, line in enumerate(lines)]
            s = (start - 1) if start else 0
            lines = lines[s:end]
            header_bits.append(f'lines={total}')
            content = '\n'.join(lines)
        content = truncate_text(content, suffix=f'\n... [truncated due to token limit; this file has {total:,} total lines. You can use start_line to continue reading later lines.]')
        return f"---BEGIN:{';'.join(header_bits)}---\n{content}\n---END:file={path}---"

    def run(self, params: dict) -> ToolResult:
        files = params['files']
        if isinstance(files, dict):
            files = [files]
        if not files:
            return ToolResult(content='No file specifications provided')
        if len(files) > 10:
            return ToolResult(content='Maximum 10 files can be read at once')
        show = bool(params.get('show_line_numbers'))
        try:
            sections = [self._read_one(spec, show) for spec in files]
        except Exception as e:  # noqa: BLE001
            return ToolResult(content=f'Error reading files: {e}')
        out = '\n'.join(sections)
        return ToolResult(content=truncate_text(out, token_limit=TOOL_RESPONSE_TOKEN_LIMIT * len(files), suffix='\n... [truncated due to token limit]'))


class BatchFileWriteTool(Tool):
    name = 'batch_file_write'
    description = 'Tool for creating multiple files at once. If a file path already exists, the tool will overwrite its contents with the data provided. This is more efficient than creating individual files one-by-one.'
    parameters = [
        ToolParam('files', {'type': 'array', 'items': {'type': 'object', 'properties': {
            'path': {'description': 'File path to be created or updated with content.', 'type': 'string'},
            'content': {'description': 'Text content to be written at the given path.', 'type': 'string'},
        }, 'additionalProperties': False, 'required': ['path', 'content']}},
            'List of files to be created or updated. Each entry in the list specifies a path and the text content to be written to the path.'),
    ]

    def _write_one(self, spec: dict) -> str:
        path = get_absolute_file_path(spec['path'])
        if path.lower().endswith(BINARY_EXTS):
            return f'Error: {path} is a binary container; write it with the appropriate library via bash instead of plain text.'
        dir_path = path.rsplit('/', 1)[0] or '/'
        probe = self.sandbox.execute_command(f'if [ ! -d {escape_spaces(dir_path)} ]; then echo "DIR_CREATED"; fi && mkdir -p {escape_spaces(dir_path)}', timeout=60)
        note = f'Directory {dir_path} does not exist. Creating it.\n' if 'DIR_CREATED' in (probe.get('output') or '') else ''
        resp = self.sandbox.file_operation(path=path, command='overwrite', file_text=spec['content'])
        return (note + (parse_computer_response(resp) or '')).strip()

    def run(self, params: dict) -> ToolResult:
        files = params['files']
        if isinstance(files, dict):
            files = [files]
        if not files:
            return ToolResult(content='No files provided')
        with ThreadPoolExecutor(max_workers=min(8, len(files))) as ex:
            results = list(ex.map(self._write_one, files))
        return ToolResult(content='\n'.join(r for r in results if r) or 'Operation done')


class BatchFileStrReplaceTool(Tool):
    name = 'batch_file_str_replace'
    description = """Perform multiple string replacements across one or more files in a single call.
- old_str must match EXACTLY one occurrence in the file (include enough context to be unique)
- If old_str is empty for an edit, the entire file contents will be replaced with new_str
- Same-file edits apply sequentially in order; different-file edits in parallel
- Prefer this for targeted, surgical edits where you know the exact text to change
- If some edits fail (old_str not found — often whitespace), do NOT keep dependent/derived values (totals, summaries) from the ones that succeeded: re-grep the current text and fix every failed edit first, or disclose the discrepancy
- For line-range based editing, prefer BatchFileEditLines instead
- Maximum 20 edits per call"""
    parameters = [
        ToolParam('edits', {'type': 'array', 'items': {'type': 'object', 'properties': {
            'path': {'type': 'string', 'description': 'Absolute path of the file to perform replacement on'},
            'old_str': {'type': 'string', 'description': 'Original string to be replaced. Must match exactly once. If empty, replaces entire file.'},
            'new_str': {'type': 'string', 'description': 'New string to replace with'},
        }, 'required': ['path', 'old_str', 'new_str']}}, 'List of string replacement operations (maximum 20)'),
    ]

    def _process_file(self, path: str, edits: list[dict]) -> list[str]:
        out = []
        for e in edits:
            if not e.get('old_str'):
                resp = self.sandbox.file_operation(path=path, command='overwrite', file_text=e.get('new_str', ''))
                text = '`old_str` is empty. Replacing entire file...\n' + (parse_computer_response(resp) or 'Operation done')
            else:
                resp = self.sandbox.file_operation(path=path, command='str_replace', old_str=e['old_str'], new_str=e.get('new_str', ''))
                text = parse_computer_response(resp) or 'Operation done'
            lines = [(line[:20000] + f'... [this line was truncated: showing first 20000 of {len(line)} characters]') if len(line) > 20000 else line for line in text.split('\n')]
            out.append('\n'.join(lines))
        return out

    def run(self, params: dict) -> ToolResult:
        edits = params['edits']
        if isinstance(edits, dict):
            edits = [edits]
        if not edits:
            return ToolResult(content='No edits provided')
        if len(edits) > 20:
            return ToolResult(content='Maximum 20 edits can be performed at once')
        groups: dict[str, list[dict]] = {}
        for e in edits:
            groups.setdefault(get_absolute_file_path(e['path']), []).append(e)
        with ThreadPoolExecutor(max_workers=min(8, len(groups))) as ex:
            results = list(ex.map(lambda kv: self._process_file(*kv), groups.items()))
        flat = [line for group in results for line in group]
        return ToolResult(content='\n'.join(flat) or 'Operation done')


class GrepTool(Tool):
    name = 'grep'
    description = """A powerful search tool built on ripgrep.
Usage:
- ALWAYS use Grep for search tasks. NEVER invoke `grep` or `rg` as a Bash command. The Grep tool has been optimized for correct permissions and access.
- Supports full regex syntax (e.g., "log.*Error", "function\\s+\\w+")
- Filter files with glob parameter (e.g., "*.js", "**/*.tsx") or type parameter (e.g., "js", "py", "rust")
- Output modes: "content" shows matching lines, "files_with_matches" shows only file paths (default), "count" shows match counts
- Pattern syntax: Uses ripgrep (not grep) - literal braces need escaping (use `interface\\{\\}` to find `interface{}` in Go code)
- Multiline matching: By default patterns match within single lines only. For cross-line patterns like `struct \\{[\\s\\S]*?field`, use `multiline: true`

Input examples:
1. Locate code in a known file with surrounding context — preferred when you plan to read or edit the match. Returns the matching line plus 20 lines of context in one call, so no follow-up file read is needed:
   {"pattern": "handleSave", "path": "/abs/path/components/form.tsx", "output_mode": "content", "-n": true, "-C": 20}
2. Asymmetric context using -A / -B when you only need lines after or before the match:
   {"pattern": "export function generateReport", "path": "/abs/path/lib/reports.ts", "output_mode": "content", "-n": true, "-A": 30}
3. Find which files define a class (no content, no context needed):
   {"pattern": "class UserManager", "output_mode": "files_with_matches"}
4. Multiline pattern spanning several lines:
   {"pattern": "def __init__[\\\\s\\\\S]*?self\\\\.name", "multiline": true, "output_mode": "content", "-C": 10}
5. Restrict search by file type: {"pattern": "import asyncio", "type": "py"}
6. Restrict search by glob (with context): {"pattern": "TODO", "glob": "*.{ts,tsx}", "output_mode": "content", "-n": true, "-C": 5}
7. Paginate through many matches (use offset=20, 40, ... for subsequent pages): {"pattern": "console\\\\.log", "output_mode": "files_with_matches", "head_limit": 20, "offset": 0}
8. Case-insensitive count of occurrences: {"pattern": "error", "-i": true, "path": "/home/ubuntu/project/src", "output_mode": "count"}"""
    parameters = [
        ToolParam('pattern', 'string', 'The regular expression pattern to search for in file contents'),
        ToolParam('path', 'string', 'File or directory to search in (rg PATH). Defaults to current working directory.', required=False),
        ToolParam('output_mode', {'type': 'string', 'enum': ['content', 'files_with_matches', 'count']},
                  'Output mode: "content" shows matching lines (supports -A/-B/-C context, -n line numbers, head_limit), "files_with_matches" shows file paths (supports head_limit), "count" shows match counts (supports head_limit). Defaults to "files_with_matches".', required=False),
        ToolParam('glob', 'string', 'Glob pattern to filter files (e.g. "*.js", "*.{ts,tsx}") - maps to rg --glob', required=False),
        ToolParam('type', 'string', 'File type to search (rg --type). Common types: js, py, rust, go, java, etc. More efficient than include for standard file types.', required=False),
        ToolParam('-i', 'boolean', 'Case insensitive search (rg -i)', required=False),
        ToolParam('-n', 'boolean', 'Show line numbers in output (rg -n). Requires output_mode: "content", ignored otherwise.', required=False),
        ToolParam('-A', {'type': 'integer', 'minimum': 0}, 'Number of lines to show after each match (rg -A). Requires output_mode: "content", ignored otherwise.', required=False),
        ToolParam('-B', {'type': 'integer', 'minimum': 0}, 'Number of lines to show before each match (rg -B). Requires output_mode: "content", ignored otherwise.', required=False),
        ToolParam('-C', {'type': 'integer', 'minimum': 0}, 'Number of lines to show before and after each match (rg -C). Requires output_mode: "content", ignored otherwise.', required=False),
        ToolParam('multiline', 'boolean', 'Enable multiline mode where . matches newlines and patterns can span lines (rg -U --multiline-dotall). Default: false.', required=False),
        ToolParam('head_limit', {'type': 'integer', 'minimum': 1}, 'Limit output to first N lines/entries, equivalent to "| head -N". Works across all output modes: content (limits output lines), files_with_matches (limits file paths), count (limits count entries). When unspecified, shows all results from ripgrep.', required=False),
        ToolParam('offset', {'type': 'integer', 'minimum': 0}, 'Skip first N lines/entries before applying head_limit, equivalent to "| tail -n +N | head -N". Works across all output modes. Use with head_limit for pagination (e.g., offset=0, head_limit=50 for first page; offset=50, head_limit=50 for second page). Defaults to 0.', required=False),
    ]

    def run(self, params: dict) -> ToolResult:
        pattern = params['pattern']
        path = params.get('path') or '.'
        mode = params.get('output_mode') or 'files_with_matches'
        head_limit = params.get('head_limit')
        offset = params.get('offset') or 0
        parts = ['rg', shlex.quote(pattern)]
        flags = []
        if params.get('-i'):
            flags.append('-i')
        if mode == 'content':
            if params.get('-n'):
                flags.append('-n')
            for f in ('-A', '-B', '-C'):
                if params.get(f) is not None:
                    flags.append(f'{f} {int(params[f])}')
        if params.get('multiline'):
            flags += ['-U', '--multiline-dotall']
        if params.get('glob'):
            flags.append(f'--glob {shlex.quote(params["glob"])}')
        if params.get('type'):
            flags.append(f'--type {shlex.quote(params["type"])}')
        parts[1:1] = flags
        if mode == 'files_with_matches':
            parts.append('-l')
        elif mode == 'count':
            parts.append('-c')
        parts.append(shlex.quote(get_absolute_file_path(path) if path != '.' else path))
        command = ' '.join(parts)
        if offset:
            command += f' | tail -n +{int(offset) + 1}'
        if head_limit:
            command += f' | head -n {int(head_limit)}'
        resp = self.sandbox.execute_command(command, timeout=60)
        output = parse_computer_response(resp, clean_ascii=True)
        where = f' in {path}' if path != '.' else ''
        if not output.strip():
            return ToolResult(content=f'No matches found for pattern: {pattern}{where}')
        if mode == 'files_with_matches':
            n = len([line for line in output.split('\n') if line.strip()])
            more = f' (use offset={int(offset) + int(head_limit)} to see more)' if head_limit and n >= int(head_limit) else ''
            result = f'Found {n} file(s) matching pattern: {pattern}{more}\n\n{output}'
        elif mode == 'count':
            result = f'Match counts for pattern: {pattern}\n\n{output}'
        else:
            n = len(output.split('\n'))
            shown = f'(showing {n} lines{f" from offset {offset}" if offset else ""})\n' if head_limit or offset else ''
            result = f'Found matches for pattern: {pattern}\n{shown}\n{output}'
        return ToolResult(content=truncate_text(result, suffix='\n... [output truncated — use offset and head_limit for pagination]'))
