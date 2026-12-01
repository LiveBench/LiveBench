"""stop: the model ends the run with a message."""
from __future__ import annotations

from livebench.harness.tools.base import Tool, ToolParam, ToolResult


class StopTool(Tool):
    name = 'stop'
    description = ('Call this when the task is complete, or when repeated failures mean you cannot make further progress. '
                   'This ends the run.')
    parameters = [
        ToolParam('message', 'string', 'A short summary of what you did and the final state, or why you stopped.'),
    ]

    def run(self, params: dict) -> ToolResult:
        self.ctx['stop_message'] = params.get('message', '')
        return ToolResult(content='Stopped.', terminate=True)
