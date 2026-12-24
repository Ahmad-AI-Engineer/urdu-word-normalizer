def edit_distance(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a

    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(
                current[j-1] + 1,
                previous[j] + 1,
                previous[j-1] + (ca != cb),
            ))
        previous = current
    return previous[-1]


def common_prefix_length(a: str, b: str) -> int:
    n = 0
    for ca, cb in zip(a, b):
        if ca != cb:
            break
        n += 1
    return n


def error_type(gold: str, pred: str) -> str:
    if pred == gold:
        return "correct"
    if not pred or common_prefix_length(gold, pred) == 0:
        return "unrelated"
    if len(pred) < len(gold):
        return "over-stemming"
    if len(pred) > len(gold):
        return "under-stemming"
    return "substitution"
