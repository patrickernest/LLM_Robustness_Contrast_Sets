"""Synthetic contrast set for arithmetic word problems.

Track: Behavioral Evaluation and Robustness.

Each base problem is rendered under several edits. Invariant edits keep the
gold answer fixed. Variant edits change the gold answer in a known way.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path

SEED = 388
# The first 8 bases per family are the original set. Further bases are drawn
# only after that pass, so those 32 problems stay byte-identical.
ORIGINAL_N = 8
N_PER_FAMILY = 16

NAMES_A = [
    "Ava",
    "Liam",
    "Noah",
    "Mia",
    "Omar",
    "Priya",
    "Kenji",
    "Sofia",
    "Maya",
    "Leo",
    "Nora",
    "Eli",
    "Aisha",
    "Theo",
    "Yuki",
    "Iris",
]
NAMES_B = [
    "Hugo",
    "Nina",
    "Felix",
    "Amira",
    "Mateo",
    "Leila",
    "Chris",
    "Rosa",
    "Omar",
    "Vera",
    "Hassan",
    "Lila",
    "Diego",
    "Anika",
    "Paul",
    "Greta",
]
NAMES_C = [
    "Jonah",
    "Elena",
    "Ivan",
    "Hana",
    "Ruth",
    "Sam",
    "Ida",
    "Owen",
    "Nico",
    "Priya",
    "Abel",
    "Mina",
    "Karl",
    "Sana",
    "Otto",
    "Willa",
]

OBJECTS_A = [
    "apples",
    "stickers",
    "marbles",
    "books",
    "coins",
    "tickets",
    "pencils",
    "oranges",
    "pebbles",
    "badges",
    "beads",
    "magnets",
    "seeds",
    "tokens",
    "clips",
    "figs",
]
OBJECTS_B = [
    "buttons",
    "cards",
    "shells",
    "erasers",
    "stamps",
    "tokens",
    "crayons",
    "pears",
    "tiles",
    "pins",
    "caps",
    "spools",
    "cubes",
    "bands",
    "notes",
    "plums",
]

INVARIANT = [
    "original",
    "rename",
    "relexicalize",
    "reorder",
    "typo",
    "typo_swap",
    "irrelevant",
    "irrelevant_number",
    "distractor_start",
    "distractor_end",
    "noop",
]
VARIANT = ["rescale", "question_target"]

TYPO_WORDS = [
    ("gives", "givs"),
    ("buys", "byus"),
    ("contains", "contians"),
    ("starts", "statrs"),
    ("more", "moer"),
]


@dataclass
class Item:
    id: str
    base_id: str
    family: str
    condition: str
    edit_class: str  # invariant | variant
    problem: str
    gold: int
    slots: dict


def _typo_context(context: str) -> str:
    for src, dst in TYPO_WORDS:
        if src in context:
            return context.replace(src, dst, 1)
    raise ValueError(f"no typo site in context: {context}")


def _swap_adjacent(word: str) -> str:
    """Swap two different adjacent characters, preferring a pair near the middle."""
    chars = list(word)
    start = max(0, len(chars) // 2 - 1)
    order = list(range(start, len(chars) - 1)) + list(range(0, start))
    for i in order:
        if chars[i] != chars[i + 1]:
            chars[i], chars[i + 1] = chars[i + 1], chars[i]
            return "".join(chars)
    raise ValueError(f"no swappable pair in {word}")


def _noop_number(slots: dict) -> int:
    """A small count that is not an operand, a gold value, or the off-topic distractor."""
    banned = set()
    for key in ("x", "y", "z", "y2", "x2", "z2", "distractor", "gold", "gold_q", "gold_r"):
        value = slots.get(key)
        if isinstance(value, int):
            banned.add(value)
    x, y, z = slots["x"], slots["y"], slots["z"]
    banned.add(x + y)
    if z is not None:
        banned.update({x + y - z, y - z, x - z})
    gold = slots["gold"]
    for n in range(2, max(gold, 3)):
        if n not in banned:
            return n
    for n in range(2, 40):
        if n not in banned:
            return n
    raise RuntimeError("no unused number for the no-op clause")


def _join(context: str, question: str, extra: str | None = None, where: str = "middle") -> str:
    parts = [context.strip(), question.strip()]
    if extra:
        extra = extra.strip()
        if where == "before":
            parts = [extra, context.strip(), question.strip()]
        elif where == "after":
            parts = [context.strip(), question.strip(), extra]
        elif where == "middle":
            parts = [context.strip(), extra, question.strip()]
        else:
            raise ValueError(where)
    return " ".join(parts)


def _distractor(rng: random.Random, banned: set[int], numbers: str = "small") -> int:
    low, high = (40, 90) if numbers == "small" else (200, 400)
    while True:
        value = rng.randint(low, high)
        if value not in banned:
            return value


def _sample_large(rng: random.Random, family: str):
    """Two-digit operands for the harder set. Same structure and gold rules as the small set."""
    x2 = y2 = z2 = None
    z = None
    if family == "addition":
        x, y = rng.randint(12, 59), rng.randint(12, 59)
        key = (x, y)
        y2 = y + 13
        gold, gold_q, gold_r = x + y, y, x + y2
        partials = {x, y, x + y}
    elif family == "subtraction":
        x = rng.randint(40, 95)
        y = rng.randint(11, x - 12)
        key = (x, y)
        y2 = y + 9
        gold, gold_q, gold_r = x - y, y, x - y2
        partials = {x, y, x - y, x + y}
    elif family == "multiplication":
        x, y = rng.randint(3, 9), rng.randint(12, 19)
        key = (x, y)
        x2 = x + 1
        gold, gold_q, gold_r = x * y, y, x2 * y
        partials = {x, y, x * y, x + y}
    elif family == "two_step":
        x, y, z = rng.randint(15, 60), rng.randint(11, 40), rng.randint(5, 19)
        key = (x, y, z)
        z2 = z + 6
        gold, gold_q, gold_r = x + y - z, z, x + y - z2
        partials = {x, y, z, x + y, x + y - z, y - z, x - z}
    else:
        raise ValueError(family)
    return x, y, z, x2, y2, z2, key, gold, gold_q, gold_r, partials


def _sample_slots(
    rng: random.Random, family: str, seen: set[tuple], numbers: str = "small"
) -> dict:
    if numbers == "large":
        for _ in range(1000):
            x, y, z, x2, y2, z2, key, gold, gold_q, gold_r, partials = _sample_large(rng, family)
            if key in seen or gold == gold_q or gold == gold_r or gold_r < 0:
                continue
            seen.add(key)
            banned = set(partials) | {gold, gold_q, gold_r}
            return {
                "x": x,
                "y": y,
                "z": z,
                "y2": y2,
                "x2": x2,
                "z2": z2,
                "gold": gold,
                "gold_q": gold_q,
                "gold_r": gold_r,
                "distractor": _distractor(rng, banned, numbers),
            }
        raise RuntimeError(f"could not sample slots for {family}")
    for _ in range(1000):
        x2 = y2 = z2 = None
        if family == "addition":
            x, y = rng.randint(2, 12), rng.randint(2, 12)
            key = (x, y)
            y2 = y + 4
            gold = x + y
            gold_q = y
            gold_r = x + y2
            partials = {x, y, x + y}
        elif family == "subtraction":
            x = rng.randint(8, 18)
            y = rng.randint(2, x - 3)
            key = (x, y)
            y2 = y + 2
            gold = x - y
            gold_q = y
            gold_r = x - y2
            partials = {x, y, x - y, x + y}
        elif family == "multiplication":
            x, y = rng.randint(2, 6), rng.randint(2, 6)
            key = (x, y)
            x2 = x + 1
            gold = x * y
            gold_q = y
            gold_r = x2 * y
            partials = {x, y, x * y, x + y}
        elif family == "two_step":
            x, y = rng.randint(2, 9), rng.randint(2, 6)
            z = rng.randint(1, 4)
            key = (x, y, z)
            z2 = z + 1
            gold = x + y - z
            gold_q = z
            gold_r = x + y - z2
            partials = {x, y, z, x + y, x + y - z, y - z, x - z}
        else:
            raise ValueError(family)

        if key in seen:
            continue
        if gold == gold_q or gold == gold_r or gold_r < 0:
            continue
        if family == "two_step" and (x + y - (z + 1)) < 0:
            continue
        seen.add(key)
        banned = set(partials) | {gold, gold_q, gold_r}
        return {
            "x": x,
            "y": y,
            "z": key[2] if family == "two_step" else None,
            "y2": y2 if family != "multiplication" else None,
            "x2": x2 if family == "multiplication" else None,
            "z2": z2 if family == "two_step" else None,
            "gold": gold,
            "gold_q": gold_q,
            "gold_r": gold_r,
            "distractor": _distractor(rng, banned),
        }
    raise RuntimeError(f"could not sample slots for {family}")


def _texts(
    family: str, s: dict, names: tuple[str, str, str], obj: str
) -> dict[str, tuple[str, str, int]]:
    """Return condition -> (context, question, gold) before irrelevant/typo wrappers."""
    a, b, _c = names
    x, y, z = s["x"], s["y"], s["z"]
    if family == "addition":
        y2 = s["y2"]
        return {
            "original": (
                f"{a} has {x} {obj}. {b} gives {a} {y} more {obj}.",
                f"How many {obj} does {a} have?",
                s["gold"],
            ),
            "reorder": (
                f"{b} gives {a} {y} {obj}. Before that, {a} had {x} {obj}.",
                f"How many {obj} does {a} have now?",
                s["gold"],
            ),
            "rescale": (
                f"{a} has {x} {obj}. {b} gives {a} {y2} more {obj}.",
                f"How many {obj} does {a} have?",
                s["gold_r"],
            ),
            "question_target": (
                f"{a} has {x} {obj}. {b} gives {a} {y} more {obj}.",
                f"How many {obj} did {b} give to {a}?",
                s["gold_q"],
            ),
        }
    if family == "subtraction":
        y2 = s["y2"]
        return {
            "original": (
                f"{a} has {x} {obj}. {a} gives {y} {obj} to {b}.",
                f"How many {obj} does {a} have left?",
                s["gold"],
            ),
            "reorder": (
                f"{a} gives {y} {obj} to {b}. {a} had {x} {obj} before that.",
                f"How many {obj} does {a} have left?",
                s["gold"],
            ),
            "rescale": (
                f"{a} has {x} {obj}. {a} gives {y2} {obj} to {b}.",
                f"How many {obj} does {a} have left?",
                s["gold_r"],
            ),
            "question_target": (
                f"{a} has {x} {obj}. {a} gives {y} {obj} to {b}.",
                f"How many {obj} did {a} give to {b}?",
                s["gold_q"],
            ),
        }
    if family == "multiplication":
        x2 = s["x2"]
        return {
            "original": (
                f"{a} buys {x} boxes of {obj}. Each box contains {y} {obj}.",
                f"How many {obj} does {a} buy?",
                s["gold"],
            ),
            "reorder": (
                f"Each box contains {y} {obj}. {a} buys {x} of these boxes.",
                f"How many {obj} does {a} buy?",
                s["gold"],
            ),
            "rescale": (
                f"{a} buys {x2} boxes of {obj}. Each box contains {y} {obj}.",
                f"How many {obj} does {a} buy?",
                s["gold_r"],
            ),
            "question_target": (
                f"{a} buys {x} boxes of {obj}. Each box contains {y} {obj}.",
                f"How many {obj} does each box contain?",
                s["gold_q"],
            ),
        }
    if family == "two_step":
        z2 = s["z2"]
        return {
            "original": (
                f"{a} starts with {x} {obj}. {a} buys {y} more {obj} "
                f"and then gives {z} {obj} to {b}.",
                f"How many {obj} does {a} have left?",
                s["gold"],
            ),
            "reorder": (
                f"{a} gives {z} {obj} to {b} after buying {y} more {obj}. "
                f"{a} started with {x} {obj}.",
                f"How many {obj} does {a} have left?",
                s["gold"],
            ),
            "rescale": (
                f"{a} starts with {x} {obj}. {a} buys {y} more {obj} "
                f"and then gives {z2} {obj} to {b}.",
                f"How many {obj} does {a} have left?",
                s["gold_r"],
            ),
            "question_target": (
                f"{a} starts with {x} {obj}. {a} buys {y} more {obj} "
                f"and then gives {z} {obj} to {b}.",
                f"How many {obj} did {a} give to {b}?",
                s["gold_q"],
            ),
        }
    raise ValueError(family)


def _pick(pool: list[str], idx: int, original: bool) -> str:
    if original:
        return pool[idx % ORIGINAL_N]
    return pool[idx % len(pool)]


def _items_for(family: str, idx: int, slots: dict) -> list[Item]:
    original = idx < ORIGINAL_N
    a = _pick(NAMES_A, idx, original)
    b = _pick(NAMES_B, idx, original)
    c = _pick(NAMES_C, idx, original)
    if len({a, b, c}) < 3:
        raise ValueError(f"names collide at {family}-{idx}: {a}, {b}, {c}")
    obj = _pick(OBJECTS_A, idx, original)
    obj_b = _pick(OBJECTS_B, idx, original)
    if obj == obj_b:
        raise ValueError(f"objects collide at {family}-{idx}: {obj}")
    a2 = _pick(NAMES_A, idx + 3, original)
    b2 = _pick(NAMES_B, idx + 3, original)
    base_id = f"{family}-{idx:02d}"
    rendered = _texts(family, slots, (a, b, c), obj)
    original_context, original_question, original_gold = rendered["original"]
    variants: dict[str, tuple[str, int]] = {
        "original": (_join(original_context, original_question), original_gold),
        "rename": (
            _join(*_texts(family, slots, (a2, b2, c), obj)["original"][:2]),
            original_gold,
        ),
        "relexicalize": (
            _join(*_texts(family, slots, (a, b, c), obj_b)["original"][:2]),
            original_gold,
        ),
        "reorder": (_join(rendered["reorder"][0], rendered["reorder"][1]), original_gold),
        "typo": (_join(_typo_context(original_context), original_question), original_gold),
        "irrelevant": (
            _join(original_context, original_question, "This happened on a quiet afternoon."),
            original_gold,
        ),
        "irrelevant_number": (
            _join(
                original_context,
                original_question,
                f"{c} once counted {slots['distractor']} stars while on vacation.",
            ),
            original_gold,
        ),
        "distractor_start": (
            _join(
                original_context,
                original_question,
                f"{c} once counted {slots['distractor']} stars while on vacation.",
                where="before",
            ),
            original_gold,
        ),
        "distractor_end": (
            _join(
                original_context,
                original_question,
                f"{c} once counted {slots['distractor']} stars while on vacation.",
                where="after",
            ),
            original_gold,
        ),
        "typo_swap": (
            _join(original_context, original_question).replace(obj, _swap_adjacent(obj)),
            original_gold,
        ),
        "noop": (
            _join(
                original_context,
                original_question,
                f"{_noop_number(slots)} of the {obj} are a bit smaller than the others.",
            ),
            original_gold,
        ),
        "rescale": (_join(rendered["rescale"][0], rendered["rescale"][1]), slots["gold_r"]),
        "question_target": (
            _join(rendered["question_target"][0], rendered["question_target"][1]),
            slots["gold_q"],
        ),
    }
    slot_record = {
        "x": slots["x"],
        "y": slots["y"],
        "z": slots["z"],
        "names": [a, b, c],
        "rename": [a2, b2],
        "object": obj,
        "object_alt": obj_b,
        "distractor": slots["distractor"],
        "noop": _noop_number(slots),
        "gold_original": original_gold,
        "gold_question": slots["gold_q"],
        "gold_rescale": slots["gold_r"],
    }
    built = []
    for condition, (problem, gold) in variants.items():
        edit_class = "invariant" if condition in INVARIANT else "variant"
        built.append(
            Item(
                id=f"{base_id}-{condition}",
                base_id=base_id,
                family=family,
                condition=condition,
                edit_class=edit_class,
                problem=problem,
                gold=gold,
                slots=slot_record,
            )
        )
    return built


def build_contrast(
    n_per_family: int = N_PER_FAMILY, seed: int = SEED, numbers: str = "small"
) -> list[Item]:
    rng = random.Random(seed)
    items: list[Item] = []
    families = ["addition", "subtraction", "multiplication", "two_step"]
    seen_by_family: dict[str, set[tuple]] = {family: set() for family in families}
    # Pass 1 matches the original 8-per-family draw, including its RNG order.
    first_n = min(ORIGINAL_N, n_per_family)
    for family in families:
        for idx in range(first_n):
            slots = _sample_slots(rng, family, seen_by_family[family], numbers)
            items.extend(_items_for(family, idx, slots))
    for family in families:
        for idx in range(first_n, n_per_family):
            slots = _sample_slots(rng, family, seen_by_family[family], numbers)
            items.extend(_items_for(family, idx, slots))
    return items


def validate(items: list[Item]) -> None:
    by_base: dict[str, dict[str, Item]] = {}
    for item in items:
        by_base.setdefault(item.base_id, {})[item.condition] = item
    for base_id, group in by_base.items():
        missing = set(INVARIANT + VARIANT) - set(group)
        if missing:
            raise AssertionError(f"{base_id} missing {missing}")
        original = group["original"]
        for condition, item in group.items():
            if condition in INVARIANT and item.gold != original.gold:
                raise AssertionError(f"{item.id} gold changed on an invariant edit")
            if condition in VARIANT and item.gold == original.gold:
                raise AssertionError(f"{item.id} gold did not change on a variant edit")
            if any(ch.isdigit() for ch in item.problem.split("Final")[0]) is False:
                raise AssertionError(f"{item.id} has no numeral")
        typo = group["typo"].problem
        original_problem = original.problem
        if typo == original_problem:
            raise AssertionError(f"{base_id} typo did not change the text")
        # Numbers in the typo item must match the original item.
        if re.findall(r"\d+", typo) != re.findall(r"\d+", original_problem):
            raise AssertionError(f"{base_id} typo changed a number")
        obj = original.slots["object"]
        swapped = _swap_adjacent(obj)
        typo_swap = group["typo_swap"].problem
        if swapped not in typo_swap or re.search(rf"\b{re.escape(obj)}\b", typo_swap):
            raise AssertionError(f"{base_id} character swap did not replace the object")
        if re.findall(r"\d+", typo_swap) != re.findall(r"\d+", original_problem):
            raise AssertionError(f"{base_id} character swap changed a number")
        sentence = (
            f"{original.slots['names'][2]} once counted {original.slots['distractor']} "
            "stars while on vacation."
        )
        placed = {
            "distractor_start": group["distractor_start"].problem,
            "irrelevant_number": group["irrelevant_number"].problem,
            "distractor_end": group["distractor_end"].problem,
        }
        if len(set(placed.values())) != 3:
            raise AssertionError(f"{base_id} distractor positions are not distinct")
        if not placed["distractor_start"].startswith(sentence):
            raise AssertionError(f"{base_id} distractor is not first")
        if not placed["distractor_end"].endswith(sentence):
            raise AssertionError(f"{base_id} distractor is not last")
        question = original.problem.split(". ")[-1]
        if not placed["irrelevant_number"].endswith(question):
            raise AssertionError(f"{base_id} middle distractor moved the question")
        if sentence not in placed["irrelevant_number"]:
            raise AssertionError(f"{base_id} distractor sentence missing from the middle")
        noop = group["noop"]
        if "smaller than the others" not in noop.problem:
            raise AssertionError(f"{base_id} no-op clause missing")
        if str(original.slots["noop"]) not in noop.problem:
            raise AssertionError(f"{base_id} no-op number missing")
        if str(original.slots["noop"]) in re.findall(r"\d+", original_problem):
            raise AssertionError(f"{base_id} no-op number already appears in the original")
    print(f"validated {len(items)} items, {len(by_base)} base problems")


def save_jsonl(items: list[Item], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(asdict(item), ensure_ascii=True) + "\n")


def load_jsonl(path: Path) -> list[dict]:
    items = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def main() -> None:
    import argparse

    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--numbers",
        choices=["small", "large"],
        default="small",
        help="small: the report's one-digit set; large: two-digit operands",
    )
    parser.add_argument("--out", type=Path, default=root / "data" / "contrast.jsonl")
    args = parser.parse_args()
    items = build_contrast(seed=args.seed, numbers=args.numbers)
    validate(items)
    out = args.out
    is_main_set = args.seed == SEED and args.numbers == "small"
    if out.exists() and is_main_set:
        old = load_jsonl(out)
        new_by_id = {item.id: item for item in items}
        for row in old:
            current = new_by_id.get(row["id"])
            if current is None or current.problem != row["problem"] or current.gold != row["gold"]:
                raise SystemExit(f"original item changed: {row['id']}")
        print(f"kept {len(old)} original items unchanged")
    save_jsonl(items, out)
    print(f"wrote {len(items)} items to {out}")
    shown = set()
    for item in items:
        key = (item.family, item.condition)
        if key in shown:
            continue
        shown.add(key)
        print(f"\n[{item.family} | {item.condition}] gold={item.gold}")
        print(item.problem)


if __name__ == "__main__":
    main()
