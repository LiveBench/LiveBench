#!/bin/bash
# Run the hidden tests against the model's package; SCORE = passed / total.
# -c /dev/null and --rootdir keep any pytest config or conftest the model left in its work dir out of the grading run;
# the count comes from pytest's final summary line only.
out=$(python3 -m pytest -q -p no:cacheprovider -c /dev/null --rootdir "$GRADER" "$GRADER/test_hidden.py" 2>&1)
echo "$out" | tail -15
passed=$(echo "$out" | tail -1 | grep -oE '[0-9]+ passed' | grep -oE '[0-9]+' || echo 0)
total=$(grep -c '^def test_' "$GRADER/test_hidden.py")
python3 -c "print(f'SCORE={${passed:-0}/$total:.4f}')"
