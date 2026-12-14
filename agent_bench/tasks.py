"""Original task specifications, fixtures, and evaluator-only references."""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from itertools import groupby, zip_longest


@dataclass(frozen=True)
class Case:
    args: tuple
    expected: object
    tag: str


@dataclass(frozen=True)
class Task:
    id: str
    split: str
    family: str
    signature: str
    description: str
    public: tuple[Case, ...]
    private: tuple[Case, ...]
    reference: Callable[..., object]


def case(tag: str, expected: object, *args: object) -> Case:
    return Case(args, expected, tag)


def pad_rows(rows, fill):
    width = max(map(len, rows), default=0)
    return [row + [fill] * (width - len(row)) for row in rows]


def ragged_column_sums(rows):
    return [sum(column) for column in zip_longest(*rows, fillvalue=0)]


def transpose_with_fill(rows, fill):
    return [list(column) for column in zip_longest(*rows, fillvalue=fill)]


def count_present_columns(rows):
    remaining = [len(row) for row in rows if row]
    counts = []
    while remaining:
        counts.append(len(remaining))
        remaining = [width - 1 for width in remaining if width > 1]
    return counts


def window_sums(values, width):
    return [
        sum(values[start : start + width])
        for start in range(len(values) - width + 1)
    ]


def clip_intervals(intervals, start, stop):
    result = []
    for left, right in intervals:
        lower, upper = max(start, left), min(stop, right)
        if lower < upper:
            result.append([lower, upper])
    return result


def rolling_maxima(values, width):
    return [
        max(values[end - width : end])
        for end in range(width, len(values) + 1)
    ]


def split_range(start, stop, size):
    endpoints = list(range(start, stop, size))
    return [[left, right] for left, right in zip(endpoints, endpoints[1:] + [stop])]


def rank_word_frequencies(words):
    return [word for word, _ in Counter(words).most_common()]


def group_words_by_length(words):
    ordered = sorted(words, key=len)
    return [list(group) for _, group in groupby(ordered, key=len)]


def rank_records(records):
    return sorted(records, key=lambda record: -record[1])


def merge_sorted_events(first, second):
    return sorted(first + second, key=lambda event: event[0])


def run_length_encode(values):
    return [[value, len(list(run))] for value, run in groupby(values)]


def resetting_running_totals(events):
    total = 0
    result = []
    for delta in events:
        total = 0 if delta is None else total + delta
        result.append(total)
    return result


def filter_status_changes(events):
    previous = {}
    changes = []
    for key, status in events:
        if previous.get(key) != status:
            changes.append([key, status])
        previous[key] = status
    return changes


def balances_with_resets(events):
    balances = {}
    history = []
    for account, delta in events:
        balances[account] = 0 if delta is None else balances.get(account, 0) + delta
        history.append(balances[account])
    return history


def round_signed_ratio(numerator, denominator):
    whole, remainder = divmod(abs(numerator), denominator)
    rounded = whole + (2 * remainder >= denominator)
    return -rounded if numerator < 0 else rounded


def split_units_evenly(units, shares):
    whole, remainder = divmod(units, shares)
    return [whole + 1] * remainder + [whole] * (shares - remainder)


def round_cash_amounts(amounts, increment):
    return [increment * round_signed_ratio(amount, increment) for amount in amounts]


def allocate_weighted_units(units, weights):
    total = sum(weights)
    shares = [divmod(units * weight, total) for weight in weights]
    result = [whole for whole, _ in shares]
    priorities = sorted(range(len(shares)), key=lambda index: -shares[index][1])
    for index in priorities[: units - sum(result)]:
        result[index] += 1
    return result


def count_normalized_words(words):
    normalized = (word.strip().lower() for word in words)
    return dict(Counter(word for word in normalized if word))


def parse_key_value_lines(lines):
    result = {}
    for line in lines:
        key, delimiter, value = line.partition("=")
        key = key.strip()
        if delimiter and key:
            result[key] = value.strip()
    return result


def dedupe_labels(labels):
    first_by_key = {}
    for label in labels:
        normalized = label.strip().lower()
        if normalized:
            first_by_key.setdefault(normalized, label)
    return list(first_by_key.values())


def merge_normalized_config(layers):
    result = {}
    for layer in layers:
        for key, value in layer:
            normalized = key.strip().lower()
            if normalized:
                result[normalized] = value
    return result


TASKS = (
    Task(
        id="pad_rows",
        split="dev",
        family="ragged_lists",
        signature="pad_rows(rows, fill)",
        description=(
            "Return new rows of integers with the same length as the longest input row. "
            "Append fill on the right where needed, preserving the row order and every input "
            "value. Empty rows are allowed. With no rows, return an empty list."
        ),
        public=(
            case("ragged-shape", [[4, 1], [-9, -9], [7, -9]], [[4, 1], [], [7]], -9),
            case("empty-input", [], [], 4),
            case("empty-rows", [[], []], [[], []], 5),
        ),
        private=(
            case("ragged-shape", [[8, 6, 6, 6], [3, 2, 1, 0]], [[8], [3, 2, 1, 0]], 6),
            case("preserve-values", [[2, 8], [9, 3]], [[2, 8], [9, 3]], -1),
            case("zero-is-data", [[-2, 0], [-2, -2], [-2, -2]], [[-2, 0], [-2], []], -2),
            case("singleton", [[3, 1, 2]], [[3, 1, 2]], 9),
            case("ragged-shape", [[0, 0], [7, 6], [0, 0], [5, 0]], [[], [7, 6], [], [5]], 0),
            case("empty-rows", [[]], [[]], -6),
        ),
        reference=pad_rows,
    ),
    Task(
        id="ragged_column_sums",
        split="dev",
        family="ragged_lists",
        signature="ragged_column_sums(rows)",
        description=(
            "Given rows of integers of possibly different lengths, return the sum of each "
            "column, ordered by column index. Missing cells contribute zero. Include all "
            "columns through the end of the longest row. If no cells exist, return []."
        ),
        public=(
            case("ragged-shape", [11, 3, 7], [[1, -2], [], [10, 5, 7]]),
            case("empty-rows", [], [[], []]),
            case("zero-is-data", [0], [[1], [-1], [0]]),
        ),
        private=(
            case("ragged-shape", [9, 6, 7], [[], [5, 6, 7], [4]]),
            case("singleton", [12, -5, 3], [[12, -5, 3]]),
            case("empty-input", [], []),
            case("zero-is-data", [0, 0], [[3, 0], [9, -1], [-12, 1]]),
            case("empty-rows", [0, 0, 0], [[0], [], [0, 0, 0], []]),
            case("ragged-shape", [12, 1, -9], [[4, -2, -9], [1, 3], [7]]),
        ),
        reference=ragged_column_sums,
    ),
    Task(
        id="transpose_with_fill",
        split="eval",
        family="ragged_lists",
        signature="transpose_with_fill(rows, fill)",
        description=(
            "Return the columns of possibly ragged rows of integers as lists, in column "
            "index order. Each output column contains one item per input row, in row order. "
            "Use fill for a row missing that column. If no cells exist, return []."
        ),
        public=(
            case("ragged-shape", [[8, -1, 6], [3, -1, -1]], [[8, 3], [], [6]], -1),
            case("preserve-values", [[2, 4], [7, 5], [0, 1]], [[2, 7, 0], [4, 5, 1]], 9),
            case("empty-input", [], [], 7),
        ),
        private=(
            case("empty-rows", [], [[], [], []], 1),
            case("singleton", [[4], [6], [9]], [[4, 6, 9]], 0),
            case("singleton", [[7, 0, 8]], [[7], [0], [8]], -1),
            case("zero-is-data", [[-4, -4, 2], [3, -4, 1]], [[-4, 3], [], [2, 1]], -4),
            case(
                "ragged-shape",
                [[3, 4, 5, 2], [1, 5, 5, 0], [5, 5, 5, 1]],
                [[3, 1], [4], [], [2, 0, 1]],
                5,
            ),
            case("zero-is-data", [[0, 0, 0], [0, 0, 0]], [[0, 0], [], [0]], 0),
        ),
        reference=transpose_with_fill,
    ),
    Task(
        id="count_present_columns",
        split="eval",
        family="ragged_lists",
        signature="count_present_columns(rows)",
        description=(
            "Return the number of rows that contain an item at each column index, starting "
            "at column zero. Count an item regardless of its value, including zero or "
            "negative values. Rows may be empty or ragged. If no cells exist, return []."
        ),
        public=(
            case("ragged-shape", [2, 2, 1], [[5, 0], [], [9, 1, 2]]),
            case("zero-is-data", [2], [[0], [0], []]),
            case("empty-rows", [], [[], [], []]),
        ),
        private=(
            case("empty-input", [], []),
            case("singleton", [1, 1, 1, 1], [[6, 5, 0, 2]]),
            case("ragged-shape", [3, 2, 1, 1], [[7], [], [4, 3], [6, 5, 8, 9]]),
            case("zero-is-data", [3, 3], [[0, -3], [0, 0], [-1, 4]]),
            case("empty-rows", [1, 1], [[], [-2, 0], [], []]),
            case("ragged-shape", [4, 2, 2, 1], [[3, 6, 9, 2], [1], [0, 0, 0], [8]]),
        ),
        reference=count_present_columns,
    ),
    Task(
        id="window_sums",
        split="dev",
        family="boundaries",
        signature="window_sums(values, width)",
        description=(
            "Return the sum of each consecutive window of exactly width integers, in "
            "increasing starting index order. Windows may overlap. Width is positive. "
            "If width exceeds the list length, return []."
        ),
        public=(
            case("last-window", [1, 4, 7], [3, -2, 6, 1], 2),
            case("unit-width", [-2, -4, 5], [-2, -4, 5], 1),
            case("no-full-window", [], [1, 2], 3),
        ),
        private=(
            case("empty-input", [], [], 2),
            case("exact-width", [9], [-1, 4, 6], 3),
            case("zero-is-data", [0, 0, 0], [2, -2, 2, -2], 2),
            case("signed-values", [-14, -9], [-8, -6, -3], 2),
            case("preserve-duplicates", [12, 12, 12], [4, 4, 4, 4, 4], 3),
            case("last-window", [6, 15], [1, 4, 1, 10], 3),
        ),
        reference=window_sums,
    ),
    Task(
        id="clip_intervals",
        split="dev",
        family="boundaries",
        signature="clip_intervals(intervals, start, stop)",
        description=(
            "Each input pair [left, right] represents an integer half-open interval. "
            "Intersect each independently with [start, stop). Return the nonempty "
            "intersections as [left, right] lists, in input order, keeping duplicates "
            "and overlaps. All left endpoints are at most the corresponding right endpoint."
        ),
        public=(
            case("right-exclusive", [[1, 3], [6, 7], [3, 7]], [[-5, 1], [0, 3], [6, 10], [3, 7], [1, 1]], 1, 7),
            case("exact-width", [[0, 3]], [[-2, 0], [3, 8], [0, 3]], 0, 3),
            case("empty-range", [], [[-2, 3]], 1, 1),
        ),
        private=(
            case("empty-input", [], [], -2, 4),
            case("right-exclusive", [], [[1, 4], [-8, -6], [-6, -6]], -6, 1),
            case("preserve-duplicates", [[2, 6], [3, 4], [2, 6]], [[0, 8], [3, 4], [0, 8]], 2, 6),
            case("signed-values", [[-9, -6], [-6, -3]], [[-11, -6], [-6, -1]], -9, -3),
            case("preserve-order", [[7, 9], [3, 4], [4, 8]], [[7, 12], [0, 4], [4, 8]], 3, 9),
            case("empty-range", [[2, 3]], [[2, 2], [5, 5], [2, 3]], 1, 7),
        ),
        reference=clip_intervals,
    ),
    Task(
        id="rolling_maxima",
        split="eval",
        family="boundaries",
        signature="rolling_maxima(values, width)",
        description=(
            "Return the maximum of every full consecutive window of width integers, in "
            "increasing starting index order. Width is positive. If width exceeds the list "
            "length, return []."
        ),
        public=(
            case("last-window", [7, 6, 9, 9], [7, -2, 6, 9, 0], 2),
            case("no-full-window", [], [9], 2),
            case("unit-width", [-4, -7, 2], [-4, -7, 2], 1),
        ),
        private=(
            case("empty-input", [], [], 1),
            case("exact-width", [5], [1, -3, 5, 0], 4),
            case("signed-values", [-2, -3, -4], [-2, -3, -4, -5], 2),
            case("preserve-duplicates", [6, 6, 6], [6, 6, 6, 6, 6], 3),
            case("last-window", [10, 3, 9], [10, 3, 1, 2, 9], 3),
            case("zero-is-data", [0, 0], [-3, 0, -2], 2),
        ),
        reference=rolling_maxima,
    ),
    Task(
        id="split_range",
        split="eval",
        family="boundaries",
        signature="split_range(start, stop, size)",
        description=(
            "Split the integer half-open range [start, stop) from left to right into "
            "consecutive [left, right] chunks of length size. The final chunk may be shorter. "
            "Return the chunk endpoints as lists. Size is positive and start is at most stop."
        ),
        public=(
            case("right-exclusive", [[-3, 0], [0, 3], [3, 5]], -3, 5, 3),
            case("empty-range", [], 5, 5, 1),
            case("exact-width", [[0, 2], [2, 4]], 0, 4, 2),
        ),
        private=(
            case("no-full-window", [[8, 11]], 8, 11, 10),
            case("unit-width", [[2, 3], [3, 4], [4, 5]], 2, 5, 1),
            case("signed-values", [[-9, -6], [-6, -5]], -9, -5, 3),
            case("exact-width", [[7, 14]], 7, 14, 7),
            case("last-window", [[4, 7], [7, 10], [10, 11]], 4, 11, 3),
            case("empty-range", [], -4, -4, 3),
        ),
        reference=split_range,
    ),
    Task(
        id="rank_word_frequencies",
        split="dev",
        family="stable_ordering",
        signature="rank_word_frequencies(words)",
        description=(
            "Return each distinct word once, sorted by decreasing occurrence count. "
            "When counts tie, the word that first appeared earlier ranks first. "
            "Words are case-sensitive."
        ),
        public=(
            case("stable-ties", ["pear", "kiwi", "fig", "plum"], ["pear", "kiwi", "pear", "fig", "kiwi", "plum"]),
            case("stable-ties", ["zebra", "ant", "yak"], ["zebra", "ant", "yak"]),
            case("empty-input", [], []),
        ),
        private=(
            case("primary-key", ["m", "a", "z"], ["a", "m", "z", "m", "m", "a"]),
            case("case-sensitive", ["Orca", "orca", "ORCA"], ["Orca", "orca", "ORCA", "orca", "Orca"]),
            case("singleton", ["tea"], ["tea", "tea", "tea"]),
            case("stable-ties", ["q", "b", "c"], ["q", "b", "c", "c", "b", "q"]),
            case("preserve-values", ["", "t"], ["t", "", ""]),
            case("stable-ties", ["late", "first", "second"], ["first", "second", "late", "late"]),
        ),
        reference=rank_word_frequencies,
    ),
    Task(
        id="group_words_by_length",
        split="dev",
        family="stable_ordering",
        signature="group_words_by_length(words)",
        description=(
            "Return one list of words for each word length that occurs, in increasing "
            "length order. Within each length group, preserve input order and duplicate "
            "words. An empty string has length zero."
        ),
        public=(
            case("stable-ties", [["a", "b"], ["cc", "dd"], ["cat"]], ["cc", "a", "dd", "b", "cat"]),
            case("preserve-values", [[""], ["x"]], ["x", ""]),
            case("stable-ties", [["dog", "cat", "ape"]], ["dog", "cat", "ape"]),
        ),
        private=(
            case("empty-input", [], []),
            case("preserve-duplicates", [["", ""], ["a", "a"], ["bb", "bb"]], ["", "bb", "a", "", "bb", "a"]),
            case("primary-key", [["x"], ["aa"], ["abcdef"]], ["abcdef", "aa", "x"]),
            case("stable-ties", [["z", "y", "x"], ["az", "ab", "ba"]], ["az", "z", "ab", "y", "ba", "x"]),
            case("singleton", [["solo"]], ["solo"]),
            case("preserve-values", [[" ", "é"], ["bb"]], [" ", "bb", "é"]),
        ),
        reference=group_words_by_length,
    ),
    Task(
        id="rank_records",
        split="eval",
        family="stable_ordering",
        signature="rank_records(records)",
        description=(
            "Each record is a [label, integer score] list. Return all records in descending "
            "score order. Preserve the original order among equal scores. Labels are "
            "arbitrary strings and can repeat."
        ),
        public=(
            case("stable-ties", [["z", 3], ["a", 3], ["q", 1]], [["z", 3], ["q", 1], ["a", 3]]),
            case("signed-values", [["m", 0], ["n", -2], ["p", -4]], [["p", -4], ["m", 0], ["n", -2]]),
            case("empty-input", [], []),
        ),
        private=(
            case("preserve-duplicates", [["a", 3], ["a", 3], ["a", -2]], [["a", 3], ["a", -2], ["a", 3]]),
            case("stable-ties", [["y", 0], ["m", 0], ["a", 0]], [["y", 0], ["m", 0], ["a", 0]]),
            case("singleton", [["", -3]], [["", -3]]),
            case("primary-key", [["a", 12], ["c", 2], ["b", -1]], [["b", -1], ["c", 2], ["a", 12]]),
            case("stable-ties", [["z", 9], ["a", 9], ["x", 3], ["b", 3]], [["z", 9], ["x", 3], ["a", 9], ["b", 3]]),
            case("signed-values", [["w", -1], ["n", -2], ["q", -10]], [["n", -2], ["q", -10], ["w", -1]]),
        ),
        reference=rank_records,
    ),
    Task(
        id="merge_sorted_events",
        split="eval",
        family="stable_ordering",
        signature="merge_sorted_events(first, second)",
        description=(
            "Both streams contain [integer time, label] lists in nondecreasing time order. "
            "Return all events merged by time, retaining order within each stream. For a "
            "time appearing in both streams, all its first-stream events precede its "
            "second-stream events."
        ),
        public=(
            case("stable-ties", [[1, "b"], [2, "z"], [2, "a"], [4, "d"]], [[2, "z"], [4, "d"]], [[1, "b"], [2, "a"]]),
            case("empty-input", [[0, "q"]], [], [[0, "q"]]),
            case("stable-ties", [[5, "y"], [5, "m"], [5, "b"]], [[5, "y"], [5, "m"]], [[5, "b"]]),
        ),
        private=(
            case("empty-input", [], [], []),
            case("empty-input", [[-2, "p"], [1, "u"]], [[-2, "p"], [1, "u"]], []),
            case("signed-values", [[-7, "x"], [-4, "y"], [0, "z"], [3, "a"]], [[-7, "x"], [3, "a"]], [[-4, "y"], [0, "z"]]),
            case("preserve-duplicates", [[2, "m"], [2, "m"], [2, "m"]], [[2, "m"]], [[2, "m"], [2, "m"]]),
            case(
                "stable-ties",
                [[0, "t"], [1, "z"], [1, "x"], [1, "b"], [1, "a"], [2, "r"], [3, "v"]],
                [[1, "z"], [1, "x"], [2, "r"]],
                [[0, "t"], [1, "b"], [1, "a"], [3, "v"]],
            ),
            case("primary-key", [[-1, "end"], [4, "start"]], [[4, "start"]], [[-1, "end"]]),
        ),
        reference=merge_sorted_events,
    ),
    Task(
        id="run_length_encode",
        split="dev",
        family="state_updates",
        signature="run_length_encode(values)",
        description=(
            "Return consecutive runs of equal integers as [value, count] lists, in input "
            "order. Equal values separated by a different value belong to separate runs."
        ),
        public=(
            case("state-transition", [[7, 2], [3, 1], [7, 1]], [7, 7, 3, 7]),
            case("empty-input", [], []),
            case("last-event", [[5, 3]], [5, 5, 5]),
        ),
        private=(
            case("zero-is-data", [[0, 2], [-4, 1], [0, 1]], [0, 0, -4, 0]),
            case("singleton", [[-9, 1]], [-9]),
            case("last-event", [[1, 1], [2, 1], [3, 3]], [1, 2, 3, 3, 3]),
            case("state-transition", [[4, 1], [8, 1], [4, 1], [8, 1]], [4, 8, 4, 8]),
            case("last-event", [[1, 3], [2, 2], [3, 1]], [1, 1, 1, 2, 2, 3]),
            case("signed-values", [[-2, 3], [-3, 2]], [-2, -2, -2, -3, -3]),
        ),
        reference=run_length_encode,
    ),
    Task(
        id="resetting_running_totals",
        split="dev",
        family="state_updates",
        signature="resetting_running_totals(events)",
        description=(
            "Start with total zero. An integer event adds to the total and None resets "
            "it to zero. Return the total after each event, including every reset. "
            "A zero event adds zero."
        ),
        public=(
            case("reset-state", [5, 3, 0, 7, 7, 0, -1], [5, -2, None, 7, 0, None, -1]),
            case("empty-input", [], []),
            case("zero-is-data", [5, 5, 8], [5, 0, 3]),
        ),
        private=(
            case("reset-state", [0, 0, 3, 0], [None, None, 3, None]),
            case("signed-values", [-5, -4, -6, 0, 1], [-5, 1, -2, 6, 1]),
            case("singleton", [0], [None]),
            case("last-event", [9, 11, 0], [9, 2, None]),
            case("reset-state", [8, 0, -6, -6, 0, 2], [8, None, -6, 0, None, 2]),
            case("state-transition", [0, 0, 0, 5], [0, None, 0, 5]),
        ),
        reference=resetting_running_totals,
    ),
    Task(
        id="filter_status_changes",
        split="eval",
        family="state_updates",
        signature="filter_status_changes(events)",
        description=(
            "Each event is [key, status], with both items strings. Keep the first event "
            "for each key and any later event whose status differs from that key's most "
            "recent status. Preserve event order. The empty string is a valid status."
        ),
        public=(
            case(
                "keyed-state",
                [["a", "up"], ["b", "up"], ["a", "down"], ["a", "up"]],
                [["a", "up"], ["b", "up"], ["a", "up"], ["a", "down"], ["a", "up"]],
            ),
            case("empty-input", [], []),
            case("state-transition", [["a", "x"]], [["a", "x"], ["a", "x"], ["a", "x"]]),
        ),
        private=(
            case("preserve-values", [["m", ""], ["m", "on"], ["m", ""]], [["m", ""], ["m", ""], ["m", "on"], ["m", ""]]),
            case("keyed-state", [["a", "x"], ["A", "x"], ["a", "y"]], [["a", "x"], ["A", "x"], ["a", "y"], ["A", "x"]]),
            case("last-event", [["s", "off"], ["s", "on"]], [["s", "off"], ["s", "off"], ["s", "on"]]),
            case("singleton", [["", "idle"]], [["", "idle"]]),
            case("keyed-state", [["m", "1"], ["n", "2"], ["m", "2"], ["n", "1"]], [["m", "1"], ["n", "2"], ["m", "2"], ["n", "2"], ["n", "1"]]),
            case("state-transition", [["j", "a"], ["j", "b"], ["j", "a"]], [["j", "a"], ["j", "b"], ["j", "a"], ["j", "a"]]),
        ),
        reference=filter_status_changes,
    ),
    Task(
        id="balances_with_resets",
        split="eval",
        family="state_updates",
        signature="balances_with_resets(events)",
        description=(
            "Each event is [account, delta]. Every account starts with balance zero. "
            "An integer delta adds to that account's balance and None resets that account "
            "to zero. Return a list containing the affected account's new balance after "
            "each event, including resets. A zero delta adds zero."
        ),
        public=(
            case("keyed-state", [5, 2, 0, 6, -1], [["a", 5], ["b", 2], ["a", None], ["b", 4], ["a", -1]]),
            case("zero-is-data", [7, 7], [["x", 7], ["x", 0]]),
            case("empty-input", [], []),
        ),
        private=(
            case("reset-state", [0, 6, 0, 9], [["r", None], ["r", 6], ["r", None], ["r", 9]]),
            case("keyed-state", [-4, 4, -6, 0], [["n", -4], ["N", 4], ["n", -2], ["N", None]]),
            case("singleton", [0], [["", None]]),
            case("last-event", [3, 4, 3, 0], [["v", 3], ["w", 4], ["v", 0], ["w", None]]),
            case("reset-state", [0, 0, -3, 0], [["t", None], ["t", None], ["t", -3], ["t", 3]]),
            case("keyed-state", [10, 2, 5, 0, 15, -2], [["a", 10], ["b", 2], ["c", 5], ["b", None], ["a", 5], ["b", -2]]),
        ),
        reference=balances_with_resets,
    ),
    Task(
        id="round_signed_ratio",
        split="dev",
        family="integer_arithmetic",
        signature="round_signed_ratio(numerator, denominator)",
        description=(
            "Return the nearest integer to numerator divided by denominator. Exactly "
            "halfway values round away from zero. Numerator is a signed integer and "
            "denominator a positive integer. Inputs may exceed floating-point precision."
        ),
        public=(
            case("half-ties", 3, 5, 2),
            case("signed-values", -3, -5, 2),
            case("exact-arithmetic", -9007199254740993, -18014398509481985, 2),
        ),
        private=(
            case("zero-is-data", 0, 0, 99),
            case("nearest-value", -1, -4, 3),
            case("nearest-value", -2, -5, 3),
            case("exact-arithmetic", 4503599627370497, 9007199254740993, 2),
            case("exact-divisibility", 23, 23, 1),
            case("half-ties", 1, 1, 2),
        ),
        reference=round_signed_ratio,
    ),
    Task(
        id="split_units_evenly",
        split="dev",
        family="integer_arithmetic",
        signature="split_units_evenly(units, shares)",
        description=(
            "Divide a nonnegative number of integer units among a positive number of "
            "shares. Return a list of length shares. Give everyone the same whole quotient "
            "first, then give one of the remainder units to each earliest position until "
            "no units are left. Units may exceed floating-point precision."
        ),
        public=(
            case("remainder-order", [3, 3, 3, 2], 11, 4),
            case("remainder-order", [1, 1, 0, 0, 0], 2, 5),
            case("zero-is-data", [0, 0, 0], 0, 3),
        ),
        private=(
            case("exact-divisibility", [3, 3, 3, 3], 12, 4),
            case("singleton", [13], 13, 1),
            case("remainder-order", [4, 4, 4, 3, 3, 3, 3, 3], 27, 8),
            case("exact-arithmetic", [4503599627370497, 4503599627370496], 9007199254740993, 2),
            case("remainder-order", [2, 1, 1, 1, 1], 6, 5),
            case("exact-divisibility", [1, 1, 1, 1], 4, 4),
        ),
        reference=split_units_evenly,
    ),
    Task(
        id="round_cash_amounts",
        split="eval",
        family="integer_arithmetic",
        signature="round_cash_amounts(amounts, increment)",
        description=(
            "Round each signed integer amount to the nearest multiple of the positive "
            "integer increment and return the rounded amounts in input order. Exactly "
            "halfway amounts round away from zero. Amounts may exceed floating-point precision."
        ),
        public=(
            case("half-ties", [0, 10, 10, 0, -10, -10], [4, 5, 6, -4, -5, -6], 10),
            case("nearest-value", [0, 5, 0, -5], [2, 3, -2, -3], 5),
            case("empty-input", [], [], 2),
        ),
        private=(
            case("exact-divisibility", [-15, -10, -5, 0, 5, 10, 15], [-15, -10, -5, 0, 5, 10, 15], 5),
            case("half-ties", [24, 18, -24, -18], [21, 20, -21, -20], 6),
            case("exact-arithmetic", [9007199254740994, -9007199254740994], [9007199254740993, -9007199254740993], 2),
            case("zero-is-data", [0, 0, 0], [0, 1, -1], 4),
            case("signed-values", [-8, -12, -8, 12], [-9, -10, -7, 11], 4),
            case("exact-divisibility", [99, -8, 0], [99, -8, 0], 1),
        ),
        reference=round_cash_amounts,
    ),
    Task(
        id="allocate_weighted_units",
        split="eval",
        family="integer_arithmetic",
        signature="allocate_weighted_units(units, weights)",
        description=(
            "Allocate nonnegative integer units in proportion to a nonempty list of "
            "nonnegative integer weights with positive sum. Start with the floor of "
            "each exact share units * weight / sum(weights). Distribute the leftover units "
            "one each to positions with largest fractional remainders, breaking ties "
            "in favor of the smaller index. Return allocations in original weight order. "
            "Units may exceed floating-point precision."
        ),
        public=(
            case("remainder-order", [1, 2, 4], 7, [1, 2, 3]),
            case("stable-ties", [1, 1, 0], 2, [1, 1, 1]),
            case("zero-is-data", [0, 4, 0], 4, [0, 2, 0]),
        ),
        private=(
            case("remainder-order", [4, 4, 2], 10, [3, 3, 1]),
            case("remainder-order", [2, 0, 2, 1], 5, [4, 0, 4, 1]),
            case("exact-arithmetic", [4503599627370497, 4503599627370496], 9007199254740993, [1, 1]),
            case("exact-divisibility", [2, 4, 6], 12, [2, 4, 6]),
            case("zero-is-data", [0, 0, 0], 0, [1, 0, 10]),
            case("stable-ties", [1, 1, 0, 0], 2, [2, 2, 2, 0]),
        ),
        reference=allocate_weighted_units,
    ),
    Task(
        id="count_normalized_words",
        split="dev",
        family="text_normalization",
        signature="count_normalized_words(words)",
        description=(
            "For each string, strip leading and trailing whitespace and apply Python "
            "str.lower(). Skip empty results and return a dictionary mapping each "
            "remaining string to its count. Preserve interior characters."
        ),
        public=(
            case("normalize-key", {"pear": 2, "plum": 1}, ["Pear ", " pear", "PLUM"]),
            case("blank-after-strip", {"tea": 1}, ["", " \t", "Tea"]),
            case("preserve-values", {"a b": 2, "a  b": 1}, ["a b ", "A B", "a  b"]),
        ),
        private=(
            case("empty-input", {}, []),
            case("blank-after-strip", {}, ["\n", "", " "]),
            case("normalize-key", {"é": 2, "éé": 1}, [" É ", "é", "ÉÉ"]),
            case("preserve-values", {"a": 1, "a!": 1}, ["a", "a!"]),
            case("normalize-key", {"1a": 2, "1 a": 1}, ["1A", "1 a", " 1a\n"]),
            case("blank-after-strip", {"o": 2}, [" O ", "\t", "o", "\r"]),
        ),
        reference=count_normalized_words,
    ),
    Task(
        id="parse_key_value_lines",
        split="dev",
        family="text_normalization",
        signature="parse_key_value_lines(lines)",
        description=(
            "Parse each string at its first equal sign. Strip leading and trailing "
            "whitespace from both key and value, keep any more equal signs in the value, "
            "and skip lines with no equal sign or a blank key. Return a dictionary with "
            "case-sensitive keys. The last value for a key wins, including an empty value."
        ),
        public=(
            case("preserve-values", {"mode": "slow", "expr": "a=b"}, [" mode = fast ", "expr=a=b", "mode=slow"]),
            case("blank-after-strip", {"q": ""}, ["  =bad", "missing", "q=  "]),
            case("normalize-key", {"Key": "a", "key": "b"}, ["Key=a", "key=b"]),
        ),
        private=(
            case("empty-input", {}, []),
            case("blank-after-strip", {}, ["", "  ", "=present", "\t=empty"]),
            case("preserve-values", {"token": "x=y==z"}, [" token = x=y==z "]),
            case("later-overrides", {"name": ""}, ["name=value", " name =  "]),
            case("normalize-key", {"a b": "two", "a  b": "three"}, [" a b=one", "a b=two", "a  b=three "]),
            case("preserve-values", {"x": "=", "y": "a b"}, ["x==", "y= a b "]),
        ),
        reference=parse_key_value_lines,
    ),
    Task(
        id="dedupe_labels",
        split="eval",
        family="text_normalization",
        signature="dedupe_labels(labels)",
        description=(
            "Use label.strip().lower() as the deduplication key. Skip labels with an empty "
            "key. Return the original string of each key's first occurrence in input "
            "order, preserving its original casing and whitespace."
        ),
        public=(
            case("normalize-key", [" Pear ", "Plum"], [" Pear ", "pear", "Plum", " PLUM "]),
            case("blank-after-strip", [" Kiwi "], [" ", "", " Kiwi ", "kiwi", "\t"]),
            case("preserve-values", ["a b", "a  b"], ["a b", "a  b", "A B"]),
        ),
        private=(
            case("empty-input", [], []),
            case("blank-after-strip", [], ["", " ", "\r\n"]),
            case("normalize-key", [" É ", "ÉÉ"], [" É ", "é", "ÉÉ", "éé"]),
            case("preserve-values", ["b", "a ", "C"], ["b", "a ", "C", " A", " B", "c"]),
            case("normalize-key", ["X\t", "y", "z"], ["X\t", "x", "y", "z", " Y "]),
            case("preserve-values", ["two!", "two"], ["two!", "two", "TWO!", "TWO"]),
        ),
        reference=dedupe_labels,
    ),
    Task(
        id="merge_normalized_config",
        split="eval",
        family="text_normalization",
        signature="merge_normalized_config(layers)",
        description=(
            "Each layer is a list of [key, value] string pairs. Read layers and pairs "
            "from first to last. Use key.strip().lower() as the dictionary key and "
            "skip blank normalized keys. A later pair with the same normalized key "
            "replaces its value. Preserve values exactly, including whitespace and "
            "empty strings."
        ),
        public=(
            case("later-overrides", {"mode": "slow", "name": " q "}, [[["Mode", "fast"]], [[" mode ", "slow"], ["Name ", " q "]]]),
            case("blank-after-strip", {"q": ""}, [[["\t", "bad"], ["Q", "ok"], ["q ", ""]]]),
            case("empty-input", {}, []),
        ),
        private=(
            case("empty-input", {}, [[], []]),
            case("normalize-key", {"é": "two", "ss": "three", "ß": "four"}, [[[" É ", "one"]], [["é", "two"], ["SS", "three"], ["ß", "four"]]]),
            case("preserve-values", {"token": "a=b ", "value": "\t"}, [[["token", "a=b "], ["Value", "\t"]]]),
            case("later-overrides", {"key": ""}, [[["Key", "x"], [" KEY ", "y"]], [], [["key", ""]]]),
            case("blank-after-strip", {}, [[[" ", "one"]], [["\n", "two"], ["", "three"]]]),
            case("preserve-values", {"a b": "s", "a  b": "d"}, [[["A B", "s"], ["a  b", "d"]]]),
        ),
        reference=merge_normalized_config,
    ),
)
