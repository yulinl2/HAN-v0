"""Hard task definitions for HAN ICL experiments.

Each task is designed to require hierarchical decomposition — a single
LLM pass is unlikely to get everything right. The tasks test:

1. Multi-function coordination (components must work together)
2. Edge case handling (tricky inputs that naive solutions miss)
3. Algorithmic reasoning (not just pattern matching)
4. Code structure (clean decomposition matters for correctness)

Tasks are ordered by difficulty: easy → medium → hard → challenge.
"""
from __future__ import annotations

from han.icl.episode import TaskSpec


def get_all_tasks() -> list[TaskSpec]:
    """Return all tasks ordered by difficulty."""
    return (
        get_easy_tasks()
        + get_medium_tasks()
        + get_hard_tasks()
        + get_challenge_tasks()
    )


def get_easy_tasks() -> list[TaskSpec]:
    return [TASK_ADD_TWO, TASK_REVERSE_STRING, TASK_FIZZBUZZ]


def get_medium_tasks() -> list[TaskSpec]:
    return [TASK_FLATTEN_NESTED, TASK_ROMAN_NUMERALS, TASK_RUN_LENGTH_ENCODING]


def get_hard_tasks() -> list[TaskSpec]:
    return [TASK_CSV_PARSER, TASK_EXPRESSION_EVALUATOR, TASK_LRU_CACHE]


def get_challenge_tasks() -> list[TaskSpec]:
    return [TASK_MINI_REGEX, TASK_JSON_PATH]


# ===================================================================
# EASY TASKS
# ===================================================================

TASK_ADD_TWO = TaskSpec(
    task_id="easy_add_two",
    description="Write a function `add_two(a, b)` that returns the sum of two numbers. Handle int, float, and string-number inputs (e.g., '3' + 2 = 5).",
    test_code="""\
assert add_two(1, 2) == 3
assert add_two(0, 0) == 0
assert add_two(-1, 1) == 0
assert add_two(1.5, 2.5) == 4.0
assert add_two('3', 2) == 5
assert add_two(3, '4') == 7
assert add_two('1.5', '2.5') == 4.0
""",
    difficulty="easy",
    tags=["arithmetic", "type-coercion"],
)

TASK_REVERSE_STRING = TaskSpec(
    task_id="easy_reverse_string",
    description="Write a function `reverse_words(s)` that reverses the order of words in a string. Multiple spaces should become single spaces, and leading/trailing spaces should be removed.",
    test_code="""\
assert reverse_words("hello world") == "world hello"
assert reverse_words("  the sky  is blue  ") == "blue is sky the"
assert reverse_words("a") == "a"
assert reverse_words("") == ""
assert reverse_words("  ") == ""
assert reverse_words("Alice   does   not   even   like   bob") == "bob like even not does Alice"
""",
    difficulty="easy",
    tags=["string", "split"],
)

TASK_FIZZBUZZ = TaskSpec(
    task_id="easy_fizzbuzz",
    description="""Write a function `fizzbuzz(n)` that returns a list of strings from 1 to n.
For multiples of 3, use "Fizz". For multiples of 5, use "Buzz".
For multiples of both 3 and 5, use "FizzBuzz". Otherwise, use the string representation of the number.""",
    test_code="""\
assert fizzbuzz(1) == ["1"]
assert fizzbuzz(3) == ["1", "2", "Fizz"]
assert fizzbuzz(5) == ["1", "2", "Fizz", "4", "Buzz"]
assert fizzbuzz(15)[-1] == "FizzBuzz"
assert fizzbuzz(15)[2] == "Fizz"
assert fizzbuzz(15)[4] == "Buzz"
assert len(fizzbuzz(15)) == 15
assert fizzbuzz(0) == []
""",
    difficulty="easy",
    tags=["loop", "conditionals"],
)

# ===================================================================
# MEDIUM TASKS
# ===================================================================

TASK_FLATTEN_NESTED = TaskSpec(
    task_id="medium_flatten_nested",
    description="""Write a function `flatten(data)` that flattens arbitrarily nested lists/tuples into a single flat list.
Non-list/tuple items should be kept as-is. Strings should NOT be flattened (treat them as atoms).""",
    test_code="""\
assert flatten([1, [2, [3, 4], 5], 6]) == [1, 2, 3, 4, 5, 6]
assert flatten([]) == []
assert flatten([1, 2, 3]) == [1, 2, 3]
assert flatten([[[[1]]]]) == [1]
assert flatten([1, (2, 3), [4, (5, 6)]]) == [1, 2, 3, 4, 5, 6]
assert flatten(["hello", ["world", ["!"]]]) == ["hello", "world", "!"]
assert flatten([None, [True, [False]], 0]) == [None, True, False, 0]
assert flatten([1, [], [2, [], [3, []]]]) == [1, 2, 3]
""",
    difficulty="medium",
    tags=["recursion", "types"],
)

TASK_ROMAN_NUMERALS = TaskSpec(
    task_id="medium_roman_numerals",
    description="""Write two functions:
1. `to_roman(n)` — convert an integer (1-3999) to a Roman numeral string
2. `from_roman(s)` — convert a Roman numeral string back to an integer

Roman numerals: I=1, V=5, X=10, L=50, C=100, D=500, M=1000
Subtractive notation: IV=4, IX=9, XL=40, XC=90, CD=400, CM=900""",
    test_code="""\
assert to_roman(1) == "I"
assert to_roman(4) == "IV"
assert to_roman(9) == "IX"
assert to_roman(14) == "XIV"
assert to_roman(42) == "XLII"
assert to_roman(99) == "XCIX"
assert to_roman(399) == "CCCXCIX"
assert to_roman(1994) == "MCMXCIV"
assert to_roman(3999) == "MMMCMXCIX"
assert from_roman("I") == 1
assert from_roman("IV") == 4
assert from_roman("IX") == 9
assert from_roman("XLII") == 42
assert from_roman("MCMXCIV") == 1994
assert from_roman(to_roman(2048)) == 2048
""",
    difficulty="medium",
    tags=["lookup", "algorithm"],
)

TASK_RUN_LENGTH_ENCODING = TaskSpec(
    task_id="medium_rle",
    description="""Write two functions:
1. `rle_encode(s)` — Run-length encode a string. E.g., "aaabbc" → "3a2b1c"
2. `rle_decode(s)` — Decode a run-length encoded string. E.g., "3a2b1c" → "aaabbc"

Handle edge cases: empty strings, single characters, counts > 9.""",
    test_code="""\
assert rle_encode("aaabbc") == "3a2b1c"
assert rle_encode("") == ""
assert rle_encode("a") == "1a"
assert rle_encode("aaa") == "3a"
assert rle_encode("abcd") == "1a1b1c1d"
assert rle_encode("aaaaaaaaaa") == "10a"  # count > 9
assert rle_decode("3a2b1c") == "aaabbc"
assert rle_decode("") == ""
assert rle_decode("1a") == "a"
assert rle_decode("10a") == "aaaaaaaaaa"
assert rle_decode(rle_encode("hello world")) == "hello world"
assert rle_decode("1h1e2l1o") == "hello"
""",
    difficulty="medium",
    tags=["string", "parsing"],
)

# ===================================================================
# HARD TASKS
# ===================================================================

TASK_CSV_PARSER = TaskSpec(
    task_id="hard_csv_parser",
    description="""Write a CSV parser with these functions:

1. parse_csv(text, delimiter=',') - Parse a CSV string into a list of lists (rows of fields).
   - Handle quoted fields: fields wrapped in double-quotes can contain commas
   - Handle escaped quotes: doubled double-quotes inside a quoted field become one
   - Handle newlines inside quoted fields
   - Empty fields should be empty strings

2. csv_to_dicts(text, delimiter=',') - Parse CSV where first row is headers.
   Returns list of dicts mapping header to value.

3. filter_rows(rows, column, predicate) - Given output of csv_to_dicts,
   filter rows where predicate(row[column]) is True.""",
    test_code=(
        '# Basic parsing\n'
        'assert parse_csv("a,b,c") == [["a", "b", "c"]]\n'
        'assert parse_csv("a,b,c\\n1,2,3") == [["a", "b", "c"], ["1", "2", "3"]]\n'
        'assert parse_csv("") == []\n'
        '\n'
        '# Quoted fields with commas\n'
        'assert parse_csv(\'a,"b,c",d\') == [["a", "b,c", "d"]]\n'
        '\n'
        '# Escaped quotes inside quoted fields\n'
        'assert parse_csv(\'a,"he said ""hi""",c\') == [["a", \'he said "hi"\', "c"]]\n'
        '\n'
        '# Empty fields\n'
        'assert parse_csv("a,,c") == [["a", "", "c"]]\n'
        'assert parse_csv(",") == [["", ""]]\n'
        '\n'
        '# Dict conversion\n'
        'dicts = csv_to_dicts("name,age\\nAlice,30\\nBob,25")\n'
        'assert len(dicts) == 2\n'
        'assert dicts[0] == {"name": "Alice", "age": "30"}\n'
        'assert dicts[1] == {"name": "Bob", "age": "25"}\n'
        '\n'
        '# Filtering\n'
        'data = csv_to_dicts("name,score\\nAlice,85\\nBob,92\\nCharlie,78")\n'
        'high = filter_rows(data, "score", lambda v: int(v) >= 85)\n'
        'assert len(high) == 2\n'
        'assert high[0]["name"] == "Alice"\n'
        'assert high[1]["name"] == "Bob"\n'
    ),
    difficulty="hard",
    tags=["parsing", "state-machine", "csv"],
)

TASK_EXPRESSION_EVALUATOR = TaskSpec(
    task_id="hard_expr_eval",
    description="""Write a mathematical expression evaluator:

1. `evaluate(expr)` — Evaluate a string math expression and return the numeric result.
   - Support: +, -, *, / (float division), ** (power)
   - Support: parentheses for grouping
   - Support: unary minus (e.g., "-3", "(-2)")
   - Respect operator precedence: ** > *, / > +, -
   - Raise ValueError for invalid expressions

Do NOT use eval() or exec(). Implement a proper parser.""",
    test_code="""\
assert evaluate("2 + 3") == 5
assert evaluate("2 + 3 * 4") == 14
assert evaluate("(2 + 3) * 4") == 20
assert evaluate("10 / 4") == 2.5
assert evaluate("2 ** 3") == 8
assert evaluate("-3 + 5") == 2
assert evaluate("(-2) ** 3") == -8
assert evaluate("2 ** 3 ** 2") == 512  # right-associative
assert evaluate("(2 + 3) * (4 - 1)") == 15
assert evaluate("100") == 100
assert evaluate("  3 + 4  ") == 7

# Error handling
try:
    evaluate("")
    assert False, "Should have raised ValueError"
except ValueError:
    pass
try:
    evaluate("2 +")
    assert False, "Should have raised ValueError"
except ValueError:
    pass
""",
    difficulty="hard",
    tags=["parsing", "recursion", "math"],
)

TASK_LRU_CACHE = TaskSpec(
    task_id="hard_lru_cache",
    description="""Implement an LRU (Least Recently Used) cache:

```
class LRUCache:
    def __init__(self, capacity: int): ...
    def get(self, key) -> value or -1 if not found
    def put(self, key, value) -> None
    def size(self) -> int (current number of items)
    def keys(self) -> list of keys in order from most to least recently used
```

Requirements:
- get() and put() must be O(1) average time
- When capacity is exceeded, evict the least recently used item
- get() marks the item as recently used
- put() on existing key updates value and marks as recently used""",
    test_code="""\
cache = LRUCache(2)
cache.put(1, 1)
cache.put(2, 2)
assert cache.get(1) == 1
cache.put(3, 3)  # evicts key 2
assert cache.get(2) == -1
cache.put(4, 4)  # evicts key 1
assert cache.get(1) == -1
assert cache.get(3) == 3
assert cache.get(4) == 4
assert cache.size() == 2

# Test key ordering
cache2 = LRUCache(3)
cache2.put("a", 1)
cache2.put("b", 2)
cache2.put("c", 3)
cache2.get("a")  # move "a" to most recent
assert cache2.keys()[0] == "a"
assert cache2.keys()[-1] == "b"

# Test update existing key
cache3 = LRUCache(2)
cache3.put(1, 10)
cache3.put(2, 20)
cache3.put(1, 100)  # update, not evict
assert cache3.get(1) == 100
assert cache3.get(2) == 20
assert cache3.size() == 2
""",
    difficulty="hard",
    tags=["data-structure", "oop", "performance"],
)

# ===================================================================
# CHALLENGE TASKS (very hard — requires deep reasoning)
# ===================================================================

TASK_MINI_REGEX = TaskSpec(
    task_id="challenge_mini_regex",
    description="""Implement a mini regular expression matcher:

`def match(pattern, text) -> bool`

Supported syntax:
- Literal characters match themselves
- `.` matches any single character
- `*` after a character means zero or more of that character
- `+` after a character means one or more of that character
- `?` after a character means zero or one of that character
- `^` at start means match must begin at start of string
- `$` at end means match must end at end of string

Without ^ or $, the pattern can match anywhere in the text.
Do NOT use Python's `re` module.""",
    test_code="""\
assert match("hello", "hello") == True
assert match("hello", "hello world") == True  # substring match
assert match("^hello$", "hello") == True
assert match("^hello$", "hello world") == False
assert match("h.llo", "hello") == True
assert match("h.llo", "hallo") == True
assert match("ab*c", "ac") == True  # zero b's
assert match("ab*c", "abc") == True  # one b
assert match("ab*c", "abbbc") == True  # many b's
assert match("ab+c", "ac") == False  # need at least one b
assert match("ab+c", "abc") == True
assert match("ab?c", "ac") == True
assert match("ab?c", "abc") == True
assert match("ab?c", "abbc") == False
assert match(".*", "anything") == True
assert match("^a.*z$", "abcxyz") == True
assert match("^a.*z$", "az") == True
assert match("^a.*z$", "abc") == False
""",
    difficulty="challenge",
    tags=["regex", "recursion", "backtracking"],
)

TASK_JSON_PATH = TaskSpec(
    task_id="challenge_json_path",
    description="""Implement a simplified JSONPath query engine:

`def json_query(data, path) -> list`

Supported path syntax:
- `$.key` — access dict key
- `$.key1.key2` — nested access
- `$[0]` — array index
- `$.key[0].name` — mixed access
- `$.key[*]` — all elements of an array
- `$.key[*].name` — name field from all elements
- `$..key` — recursive descent (find all values for 'key' at any depth)

Return a list of matched values. Return empty list for no matches.""",
    test_code="""\
data = {
    "store": {
        "book": [
            {"title": "A", "price": 10},
            {"title": "B", "price": 20},
            {"title": "C", "price": 15},
        ],
        "name": "BookShop"
    },
    "version": 1
}

assert json_query(data, "$.version") == [1]
assert json_query(data, "$.store.name") == ["BookShop"]
assert json_query(data, "$.store.book[0].title") == ["A"]
assert json_query(data, "$.store.book[2].price") == [15]
assert json_query(data, "$.store.book[*].title") == ["A", "B", "C"]
assert json_query(data, "$.store.book[*].price") == [10, 20, 15]
assert json_query(data, "$.nothing") == []
assert json_query(data, "$..title") == ["A", "B", "C"]
assert json_query(data, "$..price") == [10, 20, 15]

# Nested recursive
nested = {"a": {"b": {"a": {"b": 42}}}}
assert json_query(nested, "$..b") == [{"a": {"b": 42}}, 42]
""",
    difficulty="challenge",
    tags=["parsing", "recursion", "tree-traversal"],
)
