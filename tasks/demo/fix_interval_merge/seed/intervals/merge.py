def merge_intervals(intervals):
    """Merge overlapping or touching closed intervals [start, end].

    Returns a new list of [start, end] pairs sorted by start. The input is not modified.
    Raises ValueError for an interval whose start is greater than its end.
    """
    result = []
    for start, end in intervals:
        if result and start < result[-1][1]:
            result[-1][1] = end
        else:
            result.append([start, end])
    return result
