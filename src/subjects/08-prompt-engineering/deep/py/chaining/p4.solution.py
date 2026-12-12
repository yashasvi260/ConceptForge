import functools, itertools

def value(nums):
    """The scorer: with two numbers or fewer left, 1 if they can still make 24, else 0; with three, nearer 24 is better."""
    if len(nums) == 1:
        return 1 if is24(nums[0]) else 0
    if len(nums) == 2:
        return 1 if any(is24(n[0]) for n, _ in moves(nums)) else 0
    return -min(abs(x - 24) for x in nums)

def search(numbers, b):
    """After each of 3 steps, score the new states (the same numbers count once), keep the b best: (steps or None, scored)."""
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

# Given: the moves from a state (numbers left, step), and every set of 4 numbers from 1 to 13 that can make 24
def moves(nums):
    out = []
    for i, j in itertools.combinations(range(len(nums)), 2):
        a, b, rest = nums[i], nums[j], nums[:i] + nums[i + 1:j] + nums[j + 1:]
        for x, op, y, v in [(a, "+", b, a + b), (a, "*", b, a * b), (a, "-", b, a - b), (b, "-", a, b - a), (a, "/", b, a / b if b else None), (b, "/", a, b / a if a else None)]:
            if v is not None: out.append((tuple(sorted(rest + (v,))), (x, op, y, v)))
    return out
is24 = lambda x: abs(x - 24) < 1e-6
solvable = functools.lru_cache(None)(lambda nums: is24(nums[0]) if len(nums) == 1 else any(solvable(tuple(round(x, 9) for x in n)) for n, _ in moves(nums)))
PUZZLES = [p for p in itertools.combinations_with_replacement(range(1, 14), 4) if solvable(tuple(map(float, p)))]
print(len(PUZZLES), "puzzles;", [(b, search((1, 2, 4, 7), b)) for b in (1, 3)])
