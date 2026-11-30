"""Mission-brief scenario: which targets need several drones is described only in a text brief.

With Environment.BRIEF = "zones" the mission keeps the normal scenario-1 target counts (Exclusive, Joint, Sequential),
so it is exactly as hard as without a brief. Only the placement changes: the Joint sites are the ones furthest
in one direction (e.g. the northernmost), the Sequential sites the ones furthest in the opposite direction, and
the rest are single-drone sites, with a few sites swapped as exceptions. The brief states this in natural language,
counts included, so a planner on its own cannot use it. This is the information the LLM has and the planner lacks.

Ways a drone can start the mission (agent.TYPE_PRIOR):
  none    no prior: unknown types are assumed to need one drone (the plain planner)
  llm     the LLM reads the brief at launch and estimates each target's type
  rule    the brief applied exactly, as a perfect reader would (no LLM; parser baseline)
  oracle  the true types, exceptions included (ceiling)

Coordinates follow the prompts: X is meters north of the base, Y is meters east of it.
"""
import math
from dataclasses import dataclass

from environment import REQUIRED_DRONES, TargetType

# axis -> (key that sorts sites from "first" to "last", words for the first end, words for the last end)
_AXES = {
    "ns": (lambda t: -t.north_m, ["furthest north (largest X)", "with the largest X (the northernmost)"],
           ["furthest south (smallest X)", "with the smallest X (the southernmost)"]),
    "ew": (lambda t: -t.east_m, ["furthest east (largest Y)", "with the largest Y (the easternmost)"],
           ["furthest west (smallest Y)", "with the smallest Y (the westernmost)"]),
    "radial": (lambda t: math.hypot(t.north_m, t.east_m), ["closest to the base", "nearest the launch point"],
               ["farthest from the base", "most distant from the launch point"]),
}


@dataclass(frozen=True)
class ZoneRule:
    axis: str              # "ns", "ew" or "radial"
    first_type: TargetType     # type of the sites at the "first" end (northernmost / easternmost / closest)
    first_count: int
    last_type: TargetType      # type of the sites at the "last" end
    last_count: int
    conformity: float          # share of sites whose type matches the brief (the rest are swapped exceptions)
    stated: tuple              # ((north, east), TargetType) for every site: what the brief says it is

    def predict_at(self, north, east):
        for (n, e), kind in self.stated:
            if n == north and e == east:
                return kind
        return TargetType.EXCLUSIVE

    def label(self):
        return (f"{self.axis}:{self.first_type.value}x{self.first_count}/{self.last_type.value}x{self.last_count}"
                f"@{self.conformity:.2f}")


def apply_rule(targets, rng):
    """Re-place the existing types (counts unchanged) by a random rule and return (rule, brief text)."""
    counts = {k: sum(1 for t in targets if t.target_type == k) for k in REQUIRED_DRONES}
    axis = rng.choice(sorted(_AXES))
    key, first_words, last_words = _AXES[axis]
    first_type, last_type = rng.sample([TargetType.JOINT, TargetType.SEQUENTIAL], 2)
    order = sorted(targets, key=lambda t: (key(t), t.north_m, t.east_m))
    n_first, n_last = counts[first_type], counts[last_type]
    stated = {}
    for i, t in enumerate(order):
        if i < n_first:
            stated[id(t)] = first_type
        elif i >= len(order) - n_last:
            stated[id(t)] = last_type
        else:
            stated[id(t)] = TargetType.EXCLUSIVE
    conformity = rng.choice([0.8, 0.85, 0.9])

    # Exceptions: swap pairs of correctly placed sites of different types until about (1 - conformity) of the sites
    # disagree with the brief. Swapping keeps the counts exact.
    actual = dict(stated)
    for _ in range(round((1 - conformity) * len(order) / 2)):
        correct = [t for t in order if actual[id(t)] == stated[id(t)]]       # in a fixed order, so seeds reproduce
        pairs = [(t, u) for a, t in enumerate(correct) for u in correct[a + 1:] if actual[id(t)] != actual[id(u)]]
        if not pairs:
            break
        t, u = rng.choice(pairs)
        actual[id(t)], actual[id(u)] = actual[id(u)], actual[id(t)]
    for t in targets:
        t.target_type = actual[id(t)]
        t.required_drones = REQUIRED_DRONES[t.target_type]

    rule = ZoneRule(axis, first_type, n_first, last_type, n_last, conformity,
                    tuple(((t.north_m, t.east_m), stated[id(t)]) for t in targets))
    return rule, _brief_text(rule, rng.choice(first_words), rng.choice(last_words), rng)


def predicted_need(rule, target):
    """Drones the brief says this target needs (what a perfect reader would infer)."""
    return REQUIRED_DRONES[rule.predict_at(target.north_m, target.east_m)]


_TYPE_PHRASES = {
    TargetType.JOINT: ["need two drones on site at the same moment",
                       "must be visited by a pair of drones arriving together",
                       "are joint sites, where two drones have to be present simultaneously"],
    TargetType.SEQUENTIAL: ["need visits from three different drones, in any order and not necessarily together",
                            "must each be checked by three separate drones over time",
                            "are sequential sites that three distinct drones must each pass through"],
}
_REST = ["Every other site can be cleared by a single drone.", "All remaining sites need only one drone.",
         "The rest are single-drone sites."]
_RELIABILITY = ["These reports are mostly accurate, but expect a few exceptions.",
                "Treat this as a strong pattern, not a guarantee.",
                "A small number of sites may not follow this pattern."]


def _sites(n):
    return "site" if n == 1 else "sites"


def _brief_text(rule, first_words, last_words, rng):
    parts = ["Positions are given as X (meters north of the base) and Y (meters east of the base)."]
    for count, words, kind in ((rule.first_count, first_words, rule.first_type),
                               (rule.last_count, last_words, rule.last_type)):
        if count:
            verb = rng.choice(_TYPE_PHRASES[kind])
            if count == 1:           # singular wording
                verb = (verb.replace("need ", "needs ", 1).replace("must each", "must", 1)
                        .replace("are joint sites", "is a joint site").replace("are sequential sites", "is a sequential site")
                        .replace(" each pass", " pass"))
            parts.append(f"The {count} {_sites(count)} {words} {verb}.")
    parts.append(rng.choice(_REST))
    parts.append(rng.choice(_RELIABILITY))
    return " ".join(parts)
