"""Batch file tools must distinguish invalid arguments from intentional empty strings."""

import pytest

from livebench.harness.tools.files import BatchFileReadTool, BatchFileStrReplaceTool, BatchFileWriteTool


@pytest.mark.parametrize("field, value", [("old_str", None), ("old_str", False), ("old_str", 0), ("new_str", None)])
def test_reject_invalid_replacement_before_applying_any_edits(field, value):
    edit = {"path": "app.py", "old_str": "first", "new_str": "second"}
    error = BatchFileStrReplaceTool(None).validate({"edits": [edit, {**edit, field: value}]})

    assert error and "edits" in error and "[1]" in error and field in error and "string" in error


def test_reject_null_file_content():
    error = BatchFileWriteTool(None).validate({"files": [{"path": "app.py", "content": None}]})
    assert error and "content" in error and "string" in error


def test_reject_null_file_path():
    error = BatchFileReadTool(None).validate({"files": [{"path": None}]})
    assert error and "path" in error and "string" in error


def test_empty_strings_still_allow_overwrite_and_deletion():
    edits = [
        {"path": "app.py", "old_str": "", "new_str": "new contents"},
        {"path": "app.py", "old_str": "new ", "new_str": ""},
    ]
    assert BatchFileStrReplaceTool(None).validate({"edits": edits}) is None
    assert BatchFileWriteTool(None).validate({"files": [{"path": "app.py", "content": ""}]}) is None
