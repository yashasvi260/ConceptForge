# Worked example for "chaining": a tree-of-thought style search, with rules in place of the model. Each step replaces
# two numbers by the result of +, -, × or ÷; a scorer judges every new state, and only the best b go on to the next
# step. Run on every set of four numbers from 1 to 13 that can make 24. No model was run for this lesson.
import functools
import itertools
import json

def moves(nums):
    """Every way to replace two of the numbers by their sum, difference, product or quotient: (numbers left, step)."""
    out = []
    for i, j in itertools.combinations(range(len(nums)), 2):
        a, b, rest = nums[i], nums[j], nums[:i] + nums[i + 1:j] + nums[j + 1:]
        for x, op, y, v in [(a, "+", b, a + b), (a, "*", b, a * b), (a, "-", b, a - b), (b, "-", a, b - a),
                            (a, "/", b, a / b if b else None), (b, "/", a, b / a if a else None)]:
            if v is not None:
                out.append((tuple(sorted(rest + (v,))), (x, op, y, v)))
    return out
def is24(x):
    return abs(x - 24) < 1e-6
def value(nums):
    """1 = sure, 0 = impossible once two numbers are left; before that, closer to 24 is better."""
    if len(nums) == 1:
        return 1 if is24(nums[0]) else 0
    if len(nums) == 2:
        return 1 if any(is24(n[0]) for n, _ in moves(nums)) else 0
    return -min(abs(x - 24) for x in nums)
def search(numbers, b):
    """Keep the b best states after each of the 3 steps. Returns (the steps to 24 or None, states scored)."""
    level, scored = [(tuple(sorted(map(float, numbers))), ())], 0
    for _ in range(3):
        seen = {}
        for nums, path in level:
            for n, step in moves(nums):
                seen.setdefault(tuple(round(x, 6) for x in n), (n, path + (step,)))
        scored += len(seen)
        level = sorted(seen.values(), key=lambda c: -value(c[0]))[:b]
    done = [path for nums, path in level if is24(nums[0])]
    return (done[0] if done else None), scored

@functools.lru_cache(None)
def solvable(nums):
    return is24(nums[0]) if len(nums) == 1 else any(solvable(tuple(round(x, 9) for x in n)) for n, _ in moves(nums))
sets = list(itertools.combinations_with_replacement(range(1, 14), 4))
puzzles = [p for p in sets if solvable(tuple(map(float, p)))]

table = []
for b in (1, 2, 3, 5, 10):
    runs = [search(p, b) for p in puzzles]
    solved = sum(path is not None for path, _ in runs)
    table.append([b, solved, f"{100 * solved / len(puzzles):.1f}%", f"{sum(s for _, s in runs) / len(runs):.1f}"])

print(json.dumps({
    f"Keeping the b best states per step, on the {len(puzzles):,} sets of four numbers from 1 to 13 (of {len(sets):,}) that can make 24": table,
}, indent=1))
