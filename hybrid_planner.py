"""Hybrid planner: HTN/A* planning with LLM belief reasoning and a shared message codebook.

Implements the architecture proposed in "Collaborative Autonomy under Limited Communication".

  Paper concept                          Here
  -------------------------------------  ----------------------------------------------------------
  Planner decides every action           AStarHTNPlanner (htn_planner.py) picks every FLY/IDLE/RECALL
  Constraints checked before acting      Planner preconditions; LLM output is validated, never executed
  Blanks in the task tree                Which targets teammates are covering; types of unvisited targets
  Task-level messages, shared codebook   Codebook: claim + known types as a bit string (HybridConfig.encoding)
  Event-triggered claims and findings    message_for(): current claim plus every known type, sent on each
                                         decision (the sim shows the latest message to anyone in range,
                                         so a drone that comes back into range receives the repeat)
  LLM reasoning about the blanks         Three selectable framings (HybridConfig.framing); the LLM returns beliefs only:
                                         "node": specific blanks (cover_T, type_T), asked only when the answer
                                                 could change this drone's next move; "unknown" is always allowed
                                         "coverage": does each uncertain target already have enough drones heading to it?
                                         "teammate": what is each silent teammate heading to?
  Knowledge only text can carry          Mission brief (brief.py): the LLM reads it once at launch and estimates
                                         target types (HybridConfig.brief_mode); the planner alone cannot read it
  A message replaces any belief          observe(): message > observation > unexpired LLM belief > memory
  A belief lapses after a set time       HybridConfig.belief_ttl (LLM beliefs), memory_ttl (stale claims)
  Shared priority rule                   Lowest drone index keeps a contested target (AgentHandler._is_surplus,
                                         fed by fresh_claims()). Lives in the planner only, not in the prompts.
  Waiting at a Joint target              Hold timeout (HybridConfig.hold_timeout): a drone that has waited alone at a
                                         target for that many rounds, with no current news of a partner coming, sets it
                                         aside for hold_cooldown rounds, so drones stranded on different Joint
                                         targets do not wait for each other forever.
  Teammates with no information          Sector convention (HybridConfig.slot_rule): open slots are split among the
                                         drones nobody has news of, by bearing from the base, so identical planners
                                         do not all fly to the same target. A teammate's share lapses once it should
                                         have been finished.
  Communication vs reasoning trade-off   HybridConfig.use_messages / use_llm ablation switches

Each drone owns one HybridPlanner. Nothing here is shared between drones; everything a planner
knows arrives through the scene dict that AgentHandler builds for that drone.
"""
import math
import re
import time
from collections import Counter
from dataclasses import dataclass

from environment import REQUIRED_DRONES, VISIT_RADIUS_METERS, TargetType
from htn_planner import UNKNOWN_SLOT_GUESS, AStarHTNPlanner, PlanningBudgetExceeded, PlanningFailed

COMMS_FAILURE_TEXT = "Communication Failure."
FRAMINGS = ("node", "coverage", "teammate")
SLOT_RULES = ("sector", "none")
BRIEF_MODES = ("none", "llm", "rule", "oracle")
ENCODINGS = ("binary", "text")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class HybridConfig:
    use_llm: bool = True              # False: no belief reasoning (planner + messages only)
    use_messages: bool = True         # False: ignore the codebook (planner + observation + LLM only)
    share_types: bool = True          # include type(T,K) findings in messages and accept them
    belief_ttl: int = 10              # rounds before an LLM belief lapses
    memory_ttl: int = 10              # rounds before a stale last-known claim stops counting as a belief
    stale_fallback: str = "last_known"  # no fresh info and no LLM belief: "last_known" claim or "none"
    show_target_coords: bool = False  # mirror the prompt flags so the LLM sees what other prompts show
    show_own_location: bool = False
    framing: str = "node"             # what the LLM is asked: "node" (specific blanks, only when an answer could
                                      # change the next move), "coverage" (is each target already covered?)
                                      # or "teammate" (what is each silent teammate doing?)
    message_max_chars: int | None = None  # fit outgoing messages to this many characters (None = no limit);
                                          # the claim is always sent, findings are dropped to make room
    encoding: str = "binary"          # message format (Codebook): "binary" bit string or the earlier "text" form
    slot_rule: str = "sector"         # teammates nobody has news of: "sector" (split open slots by bearing) or "none"
    brief_mode: str = "none"          # where a type prior comes from: "none", "llm" (reads the brief at launch),
                                      # "rule" (the brief's rule applied exactly) or "oracle" (true types)
    node_max_probes: int = 6          # node framing: blanks checked per decision for whether they could change the move
    probe_budget_s: float = 0.5       # planning time allowed for each of those checks
    convention_slack: float = 1.5     # a teammate's sector share lapses after slack x its expected finish (+10 rounds)
    hold_timeout: int = 15            # rounds a drone waits alone at a target before setting it aside (0 = never)
    hold_cooldown: int = 30           # rounds a target stays set aside after a hold timeout
    brief_worksheet: bool = True      # launch brief read: the reply's "reason" field is used to list the sites at each
                                      # end the brief names before answering (written working, not thinking mode)

    def __post_init__(self):
        for name, value, allowed in (("framing", self.framing, FRAMINGS), ("slot_rule", self.slot_rule, SLOT_RULES),
                                     ("brief_mode", self.brief_mode, BRIEF_MODES),
                                     ("encoding", self.encoding, ENCODINGS)):
            if value not in allowed:
                raise ValueError(f"unknown {name} {value!r}; use one of {', '.join(allowed)}")

    def label(self):
        return (f"llm={int(self.use_llm)},msg={int(self.use_messages)},types={int(self.share_types)},"
                f"ttl={self.belief_ttl},mttl={self.memory_ttl},stale={self.stale_fallback},frame={self.framing},"
                f"slots={self.slot_rule},prior={self.brief_mode},hold={self.hold_timeout}/{self.hold_cooldown},sheet={int(self.brief_worksheet)},enc={self.encoding}"
                f"{'' if self.message_max_chars is None else f',fit={self.message_max_chars}'}")


# ---------------------------------------------------------------------------
# Shared codebook (the "common language" of the team)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Decoded:
    has_claim: bool
    claim: int | None                 # target index; None means the sender said it is idle
    types: dict                       # target index -> TargetType


class Codebook:
    """The team's message format. Two encodings carry exactly the same content (the sender's claim and the target
    types it knows); only the size on the channel differs.

    "binary" (default): a bit string, sent as text of '0'/'1' characters, one character per bit on the channel.
        2 bits   kind: 00 nothing, 01 claim, 10 idle, 11 recall
        w bits   claimed target index (claim only); w = bits needed for the largest index, ceil(log2(n_targets))
        1 bit    findings layout: 0 = list, 1 = map (whichever is shorter is used)
          list:  c bits count (c = ceil(log2(n_targets + 1))), then per finding w bits index + 2 bits type
          map:   2 bits per target, in index order
        type codes: 00 not reported, 01 Exclusive, 10 Joint, 11 Sequential
      Both ends know n_targets from the shared target list, so no lengths or separators are sent.
      Example with 15 targets: claim(3) + Joint at 1 = 2+4+1+4+(4+2) = 17 bits.
    "text": the earlier plain-text form "claim(3);type(1,Joint)", 8 bits per character.
    """
    _CLAIM = re.compile(r"claim\((\d+)\)")
    _TYPE = re.compile(r"type\((\d+),\s*(Exclusive|Joint|Sequential)\)")
    _KIND_BITS = {None: "00", "FLY": "01", "IDLE": "10", "RECALL": "11"}
    _TYPE_BITS = {TargetType.EXCLUSIVE: "01", TargetType.JOINT: "10", TargetType.SEQUENTIAL: "11"}
    _BITS_TYPE = {v: k for k, v in _TYPE_BITS.items()}

    @staticmethod
    def _width(n):
        """Bits needed to write any integer in 0..n-1 (at least 1)."""
        return max(1, (max(n, 1) - 1).bit_length())

    @staticmethod
    def is_binary(text):
        return isinstance(text, str) and text != "" and set(text) <= {"0", "1"}

    @staticmethod
    def size_bits(text):
        """Size on the channel: one bit per character of a binary message, else 8 bits per UTF-8 byte."""
        text = "" if text is None else str(text)
        return len(text) if Codebook.is_binary(text) else 8 * len(text.encode("utf-8"))

    @classmethod
    def _order(cls, findings):
        # most informative first: types that need more drones (an unknown type is assumed to need one)
        return sorted(findings.items(), key=lambda item: (-REQUIRED_DRONES[item[1]], item[0]))

    @classmethod
    def encode(cls, kind, target, findings, n_targets=None, max_bits=None, encoding="binary"):
        """The claim always goes in. Findings follow, most informative first; with max_bits only the findings that
        still fit are sent."""
        if encoding == "text":
            return cls._encode_text(kind, target, findings, None if max_bits is None else max_bits // 8)
        n = n_targets if n_targets else max([target if kind == "FLY" else 0, *findings]) + 1
        w = cls._width(n)
        head = cls._KIND_BITS.get(kind, "00") + (format(target, f"0{w}b") if kind == "FLY" else "")
        chosen = []
        for item in cls._order(findings):
            trial = chosen + [item]
            if max_bits is not None and len(head) + cls._findings_len(len(trial), n) > max_bits:
                continue
            chosen = trial
        return head + cls._findings(dict(chosen), n)

    @classmethod
    def _findings_len(cls, k, n):
        return 1 + min(max(1, n.bit_length()) + k * (cls._width(n) + 2), 2 * n)

    @classmethod
    def _findings(cls, findings, n):
        w, c = cls._width(n), max(1, n.bit_length())
        listed = "0" + format(len(findings), f"0{c}b") + "".join(
            format(i, f"0{w}b") + cls._TYPE_BITS[k] for i, k in sorted(findings.items()))
        mapped = "1" + "".join(cls._TYPE_BITS.get(findings.get(i), "00") for i in range(n))
        return listed if len(listed) <= len(mapped) else mapped

    @classmethod
    def decode(cls, text, n_targets=None):
        """Either encoding. Anything else (a lost-message notice, free text) decodes to nothing. A cut-off binary
        message keeps whatever was complete before the cut."""
        if not cls.is_binary(text):
            return cls._decode_text(text)
        n = n_targets or 0
        w, c = cls._width(n), max(1, n.bit_length())
        bits, pos = text, 0

        def take(k):
            nonlocal pos
            if pos + k > len(bits):
                raise ValueError
            pos += k
            return bits[pos - k:pos]

        has_claim, claim, types = False, None, {}
        try:
            kind = take(2)
            if kind == "01":
                i = int(take(w), 2)
                if i < n:
                    has_claim, claim = True, i
            elif kind == "10":
                has_claim, claim = True, None
            if take(1) == "0":
                for _ in range(int(take(c), 2)):
                    i, k = int(take(w), 2), cls._BITS_TYPE.get(take(2))
                    if k is not None and i < n:
                        types[i] = k
            else:
                for i in range(n):
                    k = cls._BITS_TYPE.get(take(2))
                    if k is not None:
                        types[i] = k
        except ValueError:
            pass
        return Decoded(has_claim, claim, types)

    @classmethod
    def describe(cls, text, n_targets=None):
        """Readable form of a message for printing, e.g. "claim(3);type(1,Joint)"."""
        if not cls.is_binary(text):
            return str(text)
        d = cls.decode(text, n_targets)
        kind = text[:2]
        tokens = [f"claim({d.claim})" if kind == "01" else {"10": "idle", "11": "recall"}.get(kind, "")]
        tokens += [f"type({i},{k.value})" for i, k in cls._order(d.types)]
        return ";".join(t for t in tokens if t)

    # -- the earlier plain-text encoding ---------------------------------------
    @staticmethod
    def _encode_text(kind, target, findings, max_chars=None):
        tokens = []
        if kind == "FLY":
            tokens.append(f"claim({target})")
        elif kind == "IDLE":
            tokens.append("idle")
        elif kind == "RECALL":
            tokens.append("recall")
        for i, k in Codebook._order(findings):
            token = f"type({i},{k.value})"
            if max_chars is not None and len(";".join(tokens + [token])) > max_chars:
                continue
            tokens.append(token)
        return ";".join(tokens)

    @classmethod
    def _decode_text(cls, text):
        has_claim, claim, types = False, None, {}
        for token in str(text).split(";"):
            token = token.strip()
            m = cls._CLAIM.fullmatch(token)
            if m:
                has_claim, claim = True, int(m.group(1))
                continue
            if token == "idle":
                has_claim, claim = True, None
                continue
            m = cls._TYPE.fullmatch(token)
            if m:
                types[int(m.group(1))] = TargetType(m.group(2))
        return Decoded(has_claim, claim, types)


# ---------------------------------------------------------------------------
# Beliefs
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Belief:
    target: int | None    # target the teammate is believed to be flying to; None = idle
    source: str           # "msg" | "obs" | "llm" | "memory" (stale last-known claim)
    round: int            # round the underlying information was obtained


@dataclass(frozen=True)
class Judgment:
    covered: bool         # the LLM's answer: do teammates already have enough drones heading to this target?
    round: int            # round it was made


COVERAGE_SYSTEM_PROMPT = """
You are one drone in a team that is completing a mission together. Communication is limited.
A route planner chooses your actions. Your only job is to judge, for each target listed, whether your TEAMMATES (not you) already have enough drones heading to it, so the planner can avoid targets that are already taken.

How the team behaves (every teammate runs the same procedure as you):
- A teammate flies to one target at a time and keeps flying to it until it is cleared. It then picks another open target.
- Target types: Exclusive needs 1 drone, Joint needs 2 drones at the same time, Sequential needs 3 different drones. If a type is unknown, assume 1 drone.
- Drones avoid targets that already have enough drones heading to them.
- Some teammates are SILENT: you cannot currently see or hear them, and they may be heading to any open target. Their last known target may be out of date.
- Teammates with current information are already counted for you. You only judge whether the silent teammates complete the coverage.
- The drones still missing from a target can only come from the silent teammates, and each silent teammate can only be heading to one target.

For each listed target answer true if you think the number of teammates heading to it is at least the number it needs. Answer false if you think it still needs more drones, or if you are unsure.

Reply with a single JSON object and nothing else:
{"reason": "<one short sentence>", "covered": {"<target index>": true or false}}
Include every target listed.
"""


NODE_SYSTEM_PROMPT = """
You are one drone in a team of drones on a mission. Communication is limited, so you often cannot hear or see some teammates.
A route planner chooses your actions. It asks you a few specific questions, each one only because your answer could change its next move. Answer each question from the information given.
- cover_T: answer "unknown" when the information does not support a confident answer; a wrong answer costs more than "unknown".
- type_T: if a mission brief is given, answer from it. It describes every site, including which ones need a single drone, so it gives an answer for every target; a few exceptions are expected and are not a reason to answer "unknown". Answer "unknown" only when there is no brief.

Question types:
- cover_T: are your TEAMMATES (not you) already sending enough drones to target T? "yes" means it is fully covered and you should leave it to them. "no" means it still needs more drones.
- type_T: how many drones does target T need? "1" (Exclusive: one drone clears it), "2" (Joint: two drones present at the same time) or "3" (Sequential: three different drones, at any time).

Useful facts:
- Drones fly in straight lines at the speed given. A drone keeps flying to its target until the target is cleared, then picks another open target.
- A drone that has been heading to a target for longer than the flight there takes has probably arrived. If that target is still open, it probably needs more drones than one.
- A teammate you have not heard from may still be doing what it last reported, may have finished it, or may never have been heard from at all.
- "type not observed" only means no drone has visited the target yet. It is not an answer; the brief, when given, is.

Reply with a single JSON object and nothing else:
{"reason": "<one short sentence>", "answers": {"<question id>": "<answer>"}}
Answer every question listed.
"""


BRIEF_SYSTEM_PROMPT = """
You are one drone in a team of drones, about to take off. Before the mission you are given a mission brief. It says which sites need more than one drone, picking them out by their position (for example "the 3 sites furthest north"), and says the remaining sites need a single drone.

Your job: apply the brief to every site in the list and say how many drones each site needs:
"1" (one drone clears it), "2" (two drones present at the same time) or "3" (three different drones, at any time).

The brief covers every site, so give a number for every site. The brief warns that a few sites are exceptions; that is expected, and it is not a reason to answer "unknown". Answer "unknown" only for a site the brief does not cover at all.
{worksheet}
Reply with a single JSON object and nothing else:
{{"reason": "{reason_hint}", "answers": {{"type_<site id>": "<1, 2, 3 or unknown>"}}}}
Answer for every site listed.
"""

BRIEF_WORKSHEET = """
Use the "reason" field as your working space, before the answers: for each group the brief names, write which site ids it picks out, in order. For example: "largest X (northernmost) 3: 12, 4, 7. smallest X (southernmost) 2: 9, 3."
"""


BELIEF_SYSTEM_PROMPT = """
You are one drone in a team that is completing a mission together. Communication is limited.
A route planner chooses your actions. Your only job is to estimate what each SILENT teammate is doing right now, because you cannot currently see or hear them.

How the team behaves (every teammate runs the same procedure as you):
- A teammate flies to one target at a time and keeps flying to it until it is cleared. It then picks another open target.
- Target types: Exclusive needs 1 drone, Joint needs 2 drones at the same time, Sequential needs 3 different drones. If a type is unknown, assume 1 drone.
- Drones avoid targets that already have enough drones heading to them.
- A teammate whose last known target is still open has most likely kept flying to it.
- A teammate whose last known target is now cleared has most likely moved on to another open target that still needs drones.
- A teammate with nothing known could be heading to any open target that is not already covered.

Reply with a single JSON object and nothing else:
{"reason": "<one short sentence>", "beliefs": {"<teammate index>": <target index, or null if idle>}}
Include only the silent teammates you are asked about.
"""


class HybridPlanner:
    """One per drone: belief store + message codebook + A* planner, with an injected LLM callback."""

    def __init__(self, agent_index, time_budget_seconds, config=None, planner=None):
        self.me = agent_index
        self.cfg = config or HybridConfig()
        self.htn = planner or AStarHTNPlanner(time_budget_seconds)   # any planner with AStarHTNPlanner's plan() interface
        self.active = set()          # teammates currently flying (recalled drones are dropped)
        self.beliefs = {}            # teammate -> Belief currently in force
        self.last_known = {}         # teammate -> latest Belief from a message or observation
        self.lost_msg = set()        # teammates whose newest message was lost this round
        self.learned_types = {}      # target index -> TargetType, learned from teammates' findings
        self.last_used = {}          # teammate beliefs the most recent plan was built on (for logging only)
        self.coverage = {}           # target index -> Judgment (coverage framing)
        self.last_used_coverage = {}  # judgments the most recent plan applied (for logging only)
        self.queries = 0             # LLM belief queries made
        self.type_beliefs = {}       # target index -> (need, source, round); source "llm", "rule" or "oracle"
        self.prior_snapshot = None   # target index -> need this drone started the mission with (logging only)
        self.brief_read = False      # the LLM has read the mission brief
        self.claim_since = {}        # teammate -> (target, round its current claim was first seen)
        self.stats = Counter()       # llm_influenced, llm_changed, node_questions, node_unknown, node_failed, probes
        self.last_node_answers = []  # [(kind, target, answer or None)] from this decision's node queries (grading)
        self.hold_since = None       # (target, round) this drone started waiting at its target
        self.set_aside = {}          # target -> round until which this drone leaves it alone (hold timeout)
        self.last_plan_s = 0.0       # wall-clock seconds spent in the last A* search (excludes the LLM)
        self._observed_round = None

    # -- belief maintenance -------------------------------------------------
    @staticmethod
    def _dead(target, targets):
        """True for a claim on a target that no longer exists or is already cleared."""
        return isinstance(target, int) and (target < 0 or target >= len(targets) or targets[target].cleared)

    def observe(self, scene, targets):
        """Ingest this round's messages and observations. Cheap; no LLM. Call once per round."""
        rnd = scene["round"]
        self._observed_round = rnd
        views = scene["teammate_targets"]
        messages = scene.get("messages") or {} if self.cfg.use_messages else {}
        self.active = set(views)
        self.lost_msg = set()
        new = {}

        for j in self.active:
            belief = None

            text = messages.get(j)
            if text is not None:
                decoded = Codebook.decode(text, len(targets))
                if self.cfg.share_types:
                    for t, kind in decoded.types.items():
                        if 0 <= t < len(targets):
                            self.learned_types[t] = kind
                if decoded.has_claim and not self._dead(decoded.claim, targets):
                    belief = Belief(decoded.claim, "msg", rnd)
                elif str(text).strip() == COMMS_FAILURE_TEXT:
                    self.lost_msg.add(j)

            if belief is None:
                seen = views[j]
                if seen is None:
                    belief = Belief(None, "obs", rnd)
                elif isinstance(seen, int) and not isinstance(seen, bool) and seen >= 0:
                    belief = Belief(seen, "obs", rnd)

            if belief is not None:
                self.last_known[j] = belief
                since = self.claim_since.get(j)
                if since is None or since[0] != belief.target:
                    self.claim_since[j] = (belief.target, rnd)
            else:
                prev = self.beliefs.get(j)
                if (prev is not None and prev.source == "llm" and rnd - prev.round < self.cfg.belief_ttl
                        and not self._dead(prev.target, targets)):
                    belief = prev
                elif self.cfg.stale_fallback == "last_known":
                    lk = self.last_known.get(j)
                    # A last-known claim only counts while it is recent; an old one would hold a target
                    # "covered" forever for a teammate that may have moved on.
                    if (lk is not None and lk.target is not None and not self._dead(lk.target, targets)
                            and rnd - lk.round < self.cfg.memory_ttl):
                        belief = Belief(lk.target, "memory", lk.round)

            if belief is not None:
                new[j] = belief

        self.beliefs = new
        self.last_known = {j: b for j, b in self.last_known.items() if j in self.active}

        # Coverage judgments lapse with the belief TTL, when the target is cleared, and once nobody is silent
        # (with every teammate accounted for there is nothing left to judge)
        if not self.silent():
            self.coverage = {}
        else:
            self.coverage = {t: jd for t, jd in self.coverage.items()
                             if rnd - jd.round < self.cfg.belief_ttl and not self._dead(t, targets)}

    def fresh_claims(self):
        """teammate -> target for every belief backed by current information (not stale memory)."""
        return {j: b.target for j, b in self.beliefs.items() if b.source != "memory"}

    def silent(self):
        """Active teammates with no current information: the LLM's job."""
        return sorted(j for j in self.active if j not in self.beliefs or self.beliefs[j].source == "memory")

    def type_learned(self, target_index):
        return target_index in self.learned_types

    def set_type_prior(self, needs, source):
        """Start the mission with estimated needs for targets whose type is unknown (rule / oracle priors)."""
        for t, need in needs.items():
            self.type_beliefs[t] = (need, source, 0)
        self.prior_snapshot = dict(needs)

    def need_of(self, i, targets, known, with_llm=True):
        """Drones target i needs as far as this drone knows: the true type when known (or learned), else an
        estimate from the type prior / LLM, else the unknown-type guess."""
        if known(targets[i]):
            return REQUIRED_DRONES[targets[i].target_type]
        if i in self.learned_types:
            return REQUIRED_DRONES[self.learned_types[i]]
        tb = self.type_beliefs.get(i)
        if tb is not None and (with_llm or tb[1] != "llm"):
            return tb[0]
        return UNKNOWN_SLOT_GUESS

    def need_for(self, i, targets, base_known):
        """need_of for callers outside the planner (AgentHandler._is_surplus), which have no scene."""
        return self.need_of(i, targets, base_known)

    # -- LLM reasoning --------------------------------------------------------
    def _belief_prompt(self, targets, scene, silent, rnd):
        known = scene["type_known"]
        me = self.me
        lines = [f"You are agent {me}. Round {rnd}."]
        if self.cfg.show_own_location:
            loc = scene["location"]
            lines.append(f"YOUR LOCATION: X={loc[0]:.1f}m, Y={loc[1]:.1f}m")
        mine = scene.get("my_target")
        lines.append("You are currently heading to target %d." % mine
                     if isinstance(mine, int) and mine >= 0 else "You are currently idle.")

        lines.append("\nTEAMMATES WITH CURRENT INFORMATION:")
        shown = False
        for j in sorted(self.beliefs):
            b = self.beliefs[j]
            if b.source == "memory":
                continue
            where = "idle" if b.target is None else f"target {b.target}"
            how = {"msg": "message", "obs": "observed, may be wrong", "llm": f"your estimate from round {b.round}"}[b.source]
            lines.append(f"  Agent {j}: {where} ({how})")
            shown = True
        if not shown:
            lines.append("  none")

        lines.append("\nSILENT TEAMMATES (you cannot currently see or hear them):")
        for j in silent:
            lk = self.last_known.get(j)
            if lk is None:
                detail = "nothing known about them yet"
            else:
                where = "idle" if lk.target is None else f"target {lk.target}"
                how = "a message" if lk.source == "msg" else "an observation"
                detail = f"last known: {where}, from {how} {rnd - lk.round} rounds ago"
            if j in self.lost_msg:
                detail += "; their newest message was lost"
            lines.append(f"  Agent {j}: {detail}")

        claimed = {}
        for j, b in self.beliefs.items():
            if b.source != "memory" and b.target is not None:
                claimed.setdefault(b.target, []).append(j)

        lines.append("\nTARGETS:")
        for i, t in enumerate(targets):
            if t.cleared:
                lines.append(f"  Target {i}: cleared")
                continue
            kind = t.target_type.value if known(t) else (
                self.learned_types[i].value if i in self.learned_types else "type unknown")
            text = f"  Target {i} ({kind}): open"
            if kind == "Sequential" and me in t.visitors:
                text += ", you have already visited it"
            if i in claimed:
                text += ", claimed by agents " + ", ".join(str(a) for a in sorted(claimed[i]))
            lines.append(text)
            if self.cfg.show_target_coords:
                d = math.dist(scene["location"], t.get_location())
                lines.append(f"      Location: X={t.north_m:.1f}m, Y={t.east_m:.1f}m, {d:.0f} meters away")

        lines.append("\nGive your belief for each silent teammate.")
        return "\n".join(lines)

    def _apply_llm(self, reply, silent, targets, rnd):
        """Validate the LLM's beliefs; anything that is not a legal belief is dropped."""
        beliefs = reply.get("beliefs") if isinstance(reply, dict) else None
        if not isinstance(beliefs, dict):
            return
        for key, val in beliefs.items():
            try:
                j = int(key)
            except (TypeError, ValueError):
                continue
            if j not in silent:
                continue
            if val is None or (isinstance(val, str) and val.strip().lower() in ("idle", "none", "null")):
                target = None
            else:
                m = re.fullmatch(r"\s*(?:target\s*)?(\d+)\s*", str(val), re.I) if not isinstance(val, bool) else None
                if m is None:
                    continue
                target = int(m.group(1))
                if target >= len(targets) or targets[target].cleared:
                    continue
            self.beliefs[j] = Belief(target, "llm", rnd)

    # -- LLM reasoning, coverage framing ---------------------------------------------
    def _need(self, i, targets, known):
        return self.need_of(i, targets, known)

    def _current_claims(self, targets):
        """target -> teammates whose claim comes from current information (message or observation)."""
        claims = {}
        for j, b in self.beliefs.items():
            if b.source != "memory" and isinstance(b.target, int) and not self._dead(b.target, targets):
                claims.setdefault(b.target, []).append(j)
        return claims

    def _coverage_questions(self, targets, scene):
        """Open targets whose coverage is not already settled by current information and not already judged."""
        known = self._known_with_findings(scene, targets)
        claims = self._current_claims(targets)
        asked = []
        for i, t in enumerate(targets):
            if t.cleared:
                continue
            need = self._need(i, targets, known)
            if t.target_type == TargetType.SEQUENTIAL and known(t) and self.me in t.visitors:
                continue                                   # this drone can't count toward it again
            if len(claims.get(i, [])) >= need or i in self.coverage:
                continue
            asked.append(i)
        return asked

    def _silent_detail(self, j, rnd):
        lk = self.last_known.get(j)
        if lk is None:
            detail = "nothing known about them yet"
        else:
            where = "idle" if lk.target is None else f"target {lk.target}"
            how = "a message" if lk.source == "msg" else "an observation"
            detail = f"last known: {where}, from {how} {rnd - lk.round} rounds ago"
        if j in self.lost_msg:
            detail += "; their newest message was lost"
        return f"  Agent {j}: {detail}"

    def _coverage_prompt(self, targets, scene, asked, silent, rnd):
        known = self._known_with_findings(scene, targets)
        claims = self._current_claims(targets)
        lines = [f"You are agent {self.me}. Round {rnd}."]
        if self.cfg.show_own_location:
            loc = scene["location"]
            lines.append(f"YOUR LOCATION: X={loc[0]:.1f}m, Y={loc[1]:.1f}m")
        mine = scene.get("my_target")
        lines.append("You are currently heading to target %d." % mine
                     if isinstance(mine, int) and mine >= 0 else "You are currently idle.")

        lines.append(f"\nSILENT TEAMMATES ({len(silent)}; you cannot currently see or hear them):")
        lines += [self._silent_detail(j, rnd) for j in silent]

        lines.append("\nTEAMMATES WITH CURRENT INFORMATION:")
        current = [(j, b) for j, b in sorted(self.beliefs.items()) if b.source != "memory"]
        if not current:
            lines.append("  none")
        for j, b in current:
            where = "idle" if b.target is None else f"target {b.target}"
            how = {"msg": "message", "obs": "observed, may be wrong"}.get(b.source, "estimate")
            lines.append(f"  Agent {j}: {where} ({how})")

        lines.append("\nTARGETS TO JUDGE:")
        for i in asked:
            t = targets[i]
            need = self._need(i, targets, known)
            if known(t):
                kind = f"{t.target_type.value}, needs {need}"
            else:
                kind = f"type unknown, assume it needs {need}"
            heading = claims.get(i, [])
            if heading:
                seen = f"{len(heading)} teammate(s) known to be heading there (agents {', '.join(map(str, sorted(heading)))})"
            else:
                seen = "no teammate known to be heading there"
            text = f"  Target {i} ({kind}): {seen}; {need - len(heading)} more needed"
            if kind.startswith(("Sequential",)) and self.me in t.visitors:
                text += ", you have already visited it"
            lines.append(text)
            if self.cfg.show_target_coords:
                d = math.dist(scene["location"], t.get_location())
                lines.append(f"      Location: X={t.north_m:.1f}m, Y={t.east_m:.1f}m, {d:.0f} meters away")

        lines.append("\nFor each target: do your teammates already have enough drones heading to it?")
        return "\n".join(lines)

    def _apply_coverage(self, reply, asked, targets, rnd):
        """Validate the LLM's judgments; anything that is not a true/false answer about a listed target is dropped."""
        covered = reply.get("covered") if isinstance(reply, dict) else None
        if not isinstance(covered, dict):
            return
        for key, val in covered.items():
            try:
                t = int(key)
            except (TypeError, ValueError):
                continue
            if t not in asked or targets[t].cleared:
                continue
            if isinstance(val, str):
                val = {"true": True, "false": False}.get(val.strip().lower())
            if isinstance(val, bool):
                self.coverage[t] = Judgment(val, rnd)

    def _inputs(self, targets, scene, silent, with_llm=True):
        """Everything the planner is told, built from this drone's knowledge. with_llm=False leaves out every
        LLM contribution (beliefs, judgments, type estimates), which is how the LLM's effect is measured.
        Returns (teammate_targets, sources, need_override, applied_judgments).

        Order: current claims (message / observation) -> LLM teammate beliefs -> recent stale claims -> sector
        convention for teammates nobody has news of -> coverage judgments, which top a target up to its need
        ("covered") or clear every claim on it that is not current ("not covered")."""
        known = self._known_with_findings(scene, targets)
        need = lambda i: self.need_of(i, targets, known, with_llm)
        need_override = {}
        for i, t in enumerate(targets):
            tb = self.type_beliefs.get(i)
            if (not t.cleared and not known(t) and i not in self.learned_types and tb is not None
                    and (with_llm or tb[1] != "llm")):
                need_override[i] = tb[0]

        claims, sources = {}, {}
        for j, b in self.beliefs.items():
            if b.source == "llm" and not with_llm:
                continue
            claims[j], sources[j] = b.target, b.source
        judged = {t: jd for t, jd in self.coverage.items() if not targets[t].cleared} if with_llm else {}
        for j in [j for j, src in sources.items() if src == "memory" and claims[j] in judged]:
            del claims[j], sources[j]

        for t in sorted(self.set_aside):          # hold timeout: this drone leaves the target alone for now
            pad = need(t) - sum(1 for v in claims.values() if v == t)
            for n in range(max(0, pad)):
                claims[f"aside:{t}:{n}"], sources[f"aside:{t}:{n}"] = t, "aside"

        if self.cfg.slot_rule == "sector":
            free = sorted({self.me} | {j for j in self.active if claims.get(j) is None})
            for n, (j, t) in enumerate(self._sector_claims(targets, scene, need, claims, free)):
                claims[f"conv:{j}:{n}"], sources[f"conv:{j}:{n}"] = t, "convention"

        applied, pool = {}, len(silent)
        for t in sorted(judged):
            jd = judged[t]
            if not jd.covered:
                for k in [k for k, v in claims.items() if v == t and sources[k] not in ("msg", "obs")]:
                    del claims[k], sources[k]
                applied[t] = jd
                continue
            pad = need(t) - sum(1 for v in claims.values() if v == t)
            if pad <= 0:
                applied[t] = jd
            elif pad <= pool:
                for n in range(pad):
                    claims[f"llm:{t}:{n}"], sources[f"llm:{t}:{n}"] = t, "llm"
                pool -= pad
                applied[t] = jd
        return claims, sources, need_override, applied

    def _sector_claims(self, targets, scene, need, claims, free):
        """Split the open slots among the drones nobody has news of (this drone included), by bearing from the
        base, and return (teammate, target) for every slot that falls to someone else. Every drone with the same
        knowledge computes the same split, so identical planners stop flying as one pack. A slot's claim lapses
        once its owner should have reached it (flying its share in order from the base), times the slack."""
        counted = Counter(v for v in claims.values() if isinstance(v, int) and 0 <= v < len(targets)
                          and not targets[v].cleared)
        slots = []
        for i, t in enumerate(targets):
            if not t.cleared and need(i) - counted[i] > 0:
                slots.append((math.atan2(t.east_m, t.north_m), i, need(i) - counted[i]))
        if not slots or not free:
            return []
        slots.sort()
        total, nf = sum(n for _, _, n in slots), len(free)
        owned = {j: [] for j in free}
        pos = 0
        for _, i, n in slots:
            base = pos * nf // total
            for c in range(min(n, nf)):          # the copies of a multi-drone target go to different drones
                owned[free[(base + c) % nf]].append(i)
            pos += n
        rnd, speed = scene["round"], max(float(scene["velocity"]), 1e-9)
        out = []
        for j, share in owned.items():
            if j == self.me:
                continue
            x = y = eta = 0.0
            for i in share:
                t = targets[i]
                eta += math.hypot(t.north_m - x, t.east_m - y) / speed + 1
                x, y = t.north_m, t.east_m
                if rnd <= self.cfg.convention_slack * eta + 10:
                    out.append((j, i))
        return out

    # -- LLM reasoning, node framing ---------------------------------------------------
    def _unknown_type_targets(self, targets, scene):
        known = self._known_with_findings(scene, targets)
        return [i for i, t in enumerate(targets)
                if not t.cleared and not known(t) and i not in self.learned_types and i not in self.type_beliefs]

    def _plan_with(self, agent_index, num_agents, targets, scene, claims, need_override, budget=None, final=False):
        ps = dict(scene)
        ps["teammate_targets"] = claims
        ps["type_known"] = self._known_with_findings(scene, targets)
        ps["need_override"] = need_override
        saved = self.htn.time_budget
        if budget is not None:
            self.htn.time_budget = budget
        t0 = time.perf_counter()
        try:
            return self.htn.plan(agent_index, num_agents, targets, ps)
        finally:
            self.htn.time_budget = saved
            if final:
                self.last_plan_s = time.perf_counter() - t0

    def _probe(self, agent_index, num_agents, targets, scene, silent):
        """First move under the current inputs (short budget); None if the search could not finish."""
        self.stats["probes"] += 1
        claims, _, need_override, _ = self._inputs(targets, scene, silent)
        try:
            return self._plan_with(agent_index, num_agents, targets, scene, claims, need_override,
                                   budget=self.cfg.probe_budget_s)
        except (PlanningBudgetExceeded, PlanningFailed):
            return None

    def _node_questions(self, agent_index, num_agents, targets, scene, silent):
        """Blanks worth asking about: open, not settled by current information, and with at least one answer that
        changes this drone's next move (checked by planning with that answer). Nearest targets first."""
        rnd = scene["round"]
        known = self._known_with_findings(scene, targets)
        claims, _, _, _ = self._inputs(targets, scene, silent)
        fresh = Counter(b.target for b in self.beliefs.values() if b.source in ("msg", "obs"))
        candidates = []
        for i, t in enumerate(targets):
            if t.cleared:
                continue
            dist = math.dist(scene["location"], t.get_location())
            unknown_type = (bool(scene.get("brief")) and not known(t) and i not in self.learned_types
                            and i not in self.type_beliefs)      # without a brief the LLM has nothing to go on
            if unknown_type:
                candidates.append((dist, "type", i))
            if (i not in self.coverage and fresh[i] < self.need_of(i, targets, known)
                    and not (t.target_type == TargetType.SEQUENTIAL and self.me in t.visitors)):
                candidates.append((dist, "cover", i))
        candidates.sort()
        candidates = candidates[:self.cfg.node_max_probes]
        if not candidates:
            return []

        default = self._probe(agent_index, num_agents, targets, scene, silent)
        asked = []
        for _, kind, i in candidates:
            if kind == "cover":
                covered_now = sum(1 for v in claims.values() if v == i) >= self.need_of(i, targets, known)
                self.coverage[i] = Judgment(not covered_now, rnd)
                try:
                    alts = [self._probe(agent_index, num_agents, targets, scene, silent)]
                finally:
                    del self.coverage[i]
            else:
                alts = []
                try:
                    for n in (2, 3):
                        self.type_beliefs[i] = (n, "llm", rnd)
                        alts.append(self._probe(agent_index, num_agents, targets, scene, silent))
                finally:
                    del self.type_beliefs[i]
            if default is None or any(a is None or a != default for a in alts):
                asked.append((kind, i))
        return asked

    def _node_prompt(self, targets, scene, questions, rnd):
        known = self._known_with_findings(scene, targets)
        loc, speed = scene["location"], scene["velocity"]
        lines = [f"You are agent {self.me}. Round {rnd}. Drones fly {speed:.0f} m per round. "
                 f"The base is at X=0, Y=0.",
                 f"YOUR LOCATION: X={loc[0]:.0f}m, Y={loc[1]:.0f}m"]
        mine = scene.get("my_target")
        lines.append(f"You are currently heading to target {mine}." if isinstance(mine, int) and mine >= 0
                     else "You are currently idle.")
        if scene.get("brief"):
            lines += ["", "MISSION BRIEF:", scene["brief"]]

        lines.append("\nTEAMMATES:")
        for j in sorted(self.active):
            b = self.beliefs.get(j)
            if b is not None and b.source in ("msg", "obs"):
                how = "from its message" if b.source == "msg" else "observed, may be wrong"
                if b.target is None:
                    lines.append(f"  Agent {j}: idle ({how})")
                else:
                    since = self.claim_since.get(j)
                    age = rnd - since[1] if since and since[0] == b.target else 0
                    lines.append(f"  Agent {j}: heading to target {b.target} for {age} rounds ({how})")
                continue
            lk = self.last_known.get(j)
            if lk is None:
                lines.append(f"  Agent {j}: SILENT; nothing heard from or seen of it since launch ({rnd} rounds ago)")
            else:
                where = "idle" if lk.target is None else f"heading to target {lk.target}"
                lines.append(f"  Agent {j}: SILENT for {rnd - lk.round} rounds; last known {where}")

        heading = {}
        for j, b in self.beliefs.items():
            if b.source in ("msg", "obs") and b.target is not None:
                heading.setdefault(b.target, []).append(j)
        lines.append("\nOPEN TARGETS:")
        for i, t in enumerate(targets):
            if t.cleared:
                continue
            if known(t):
                kind = f"{t.target_type.value}, needs {REQUIRED_DRONES[t.target_type]}"
            elif i in self.learned_types:
                kind = f"{self.learned_types[i].value}, needs {REQUIRED_DRONES[self.learned_types[i]]} (a teammate reported it)"
            elif i in self.type_beliefs:
                kind = f"type unknown, estimated to need {self.type_beliefs[i][0]}"
            else:
                kind = "type not observed"
            text = (f"  Target {i}: X={t.north_m:.0f}m, Y={t.east_m:.0f}m, "
                    f"{math.dist(loc, t.get_location()):.0f} m from you, {math.hypot(t.north_m, t.east_m):.0f} m "
                    f"from the base; {kind}")
            if i in heading:
                text += "; teammates heading there: agents " + ", ".join(map(str, sorted(heading[i])))
            if self.me in t.visitors:
                text += "; you have visited it"
            lines.append(text)

        lines.append("\nQUESTIONS (answer every one):")
        for kind, i in questions:
            if kind == "cover":
                lines.append(f"  cover_{i}: are your teammates already sending enough drones to target {i}? "
                             f"(yes / no / unknown)")
            else:
                lines.append(f"  type_{i}: how many drones does target {i} need? (1 / 2 / 3 / unknown)")
        return "\n".join(lines)

    def _brief_prompts(self, targets, scene, questions):
        """System and user prompt for the launch read: the brief and every site's position, nothing else."""
        worksheet = BRIEF_WORKSHEET if self.cfg.brief_worksheet else ""
        hint = ("<the site ids each group of the brief picks out>" if self.cfg.brief_worksheet
                else "<one short sentence>")
        system = BRIEF_SYSTEM_PROMPT.format(worksheet=worksheet, reason_hint=hint)
        lines = ["MISSION BRIEF:", scene["brief"], "",
                 "SITES (X = meters north of the base, Y = meters east of the base):"]
        for _, i in questions:
            t = targets[i]
            lines.append(f"  Site {i}: X={t.north_m:.0f}, Y={t.east_m:.0f}, "
                         f"{math.hypot(t.north_m, t.east_m):.0f} m from the base")
        lines.append("\nHow many drones does each site need?")
        return system, "\n".join(lines)

    def _ask_nodes(self, ask_llm, questions, targets, scene, rnd, launch=False):
        """One LLM call for the given (kind, target) questions; valid answers are stored, the rest count as unknown.
        launch=True asks them with the brief-reading prompt instead of the in-flight one."""
        self.queries += 1
        self.stats["brief_questions" if launch else "node_questions"] += len(questions)
        if launch:
            system, user = self._brief_prompts(targets, scene, questions)
            self.launch_prompt = (system, user)     # kept so the caller can print the launch read once
        else:
            system, user = NODE_SYSTEM_PROMPT, self._node_prompt(targets, scene, questions, rnd)
        reply = ask_llm(system, user, "answers", [f"{kind}_{i}" for kind, i in questions])
        answers = reply.get("answers") if isinstance(reply, dict) else None
        if not isinstance(answers, dict):
            self.stats["brief_failed" if launch else "node_failed"] += 1
            answers = {}
        for kind, i in questions:
            raw = str(answers.get(f"{kind}_{i}", "")).strip().lower()
            if kind == "cover":
                value = {"yes": True, "no": False}.get(raw)
                if value is not None and not targets[i].cleared:
                    self.coverage[i] = Judgment(value, rnd)
            else:
                value = int(raw) if raw in ("1", "2", "3") else None
                if value is not None:
                    self.type_beliefs[i] = (value, "llm", rnd)
            if value is None:
                self.stats["brief_unknown" if launch else "node_unknown"] += 1
            if not launch:
                self.last_node_answers.append((kind, i, value))

    # -- planning ---------------------------------------------------------------
    def plan(self, agent_index, num_agents, targets, scene, ask_llm=None):
        """Returns ("FLY", idx) | ("IDLE", None) | ("RECALL", None).
        ask_llm(system_prompt, user_prompt, key, ids) -> parsed JSON dict or None. `key` names the reply's
        top-level field ("answers", "covered" or "beliefs") and `ids` the entries it must contain, so the caller
        can constrain the reply's format to exactly those.
        May raise PlanningBudgetExceeded / PlanningFailed; the caller then uses fallback()."""
        rnd = scene["round"]
        if self._observed_round != rnd:
            self.observe(scene, targets)
        self.last_node_answers = []
        self._track_hold(targets, scene)

        silent = self.silent()
        can_ask = self.cfg.use_llm and ask_llm is not None and not all(t.cleared for t in targets)

        # Launch: the LLM reads the mission brief once and estimates the types of unknown-type targets
        if can_ask and self.cfg.brief_mode == "llm" and not self.brief_read and scene.get("brief"):
            self.brief_read = True
            questions = [("type", i) for i in self._unknown_type_targets(targets, scene)]
            if questions:
                self._ask_nodes(ask_llm, questions, targets, scene, rnd, launch=True)
            self.prior_snapshot = {i: tb[0] for i, tb in self.type_beliefs.items()}

        # In flight: the framing's question about the blanks this drone cannot fill itself
        if can_ask and silent:
            if self.cfg.framing == "node":
                questions = self._node_questions(agent_index, num_agents, targets, scene, silent)
                if questions:
                    self._ask_nodes(ask_llm, questions, targets, scene, rnd)
            elif self.cfg.framing == "coverage":
                asked = self._coverage_questions(targets, scene)
                if asked:
                    self.queries += 1
                    reply = ask_llm(COVERAGE_SYSTEM_PROMPT, self._coverage_prompt(targets, scene, asked, silent, rnd),
                                    "covered", asked)
                    self._apply_coverage(reply, set(asked), targets, rnd)
            else:
                self.queries += 1
                reply = ask_llm(BELIEF_SYSTEM_PROMPT, self._belief_prompt(targets, scene, silent, rnd),
                                "beliefs", silent)
                self._apply_llm(reply, set(silent), targets, rnd)

        claims, sources, need_override, applied = self._inputs(targets, scene, silent)
        self.last_used = {j: b for j, b in self.beliefs.items() if j in claims}
        self.last_used_coverage = applied
        self.stats["convention_claims"] += sum(1 for src in sources.values() if src == "convention")
        action = self._plan_with(agent_index, num_agents, targets, scene, claims, need_override, final=True)

        # Did anything the LLM supplied change the move? Plan again without it (only when the inputs differ).
        if self.cfg.use_llm:
            claims0, _, need0, _ = self._inputs(targets, scene, silent, with_llm=False)
            if claims0 != claims or need0 != need_override:
                self.stats["llm_influenced"] += 1
                try:
                    alt = self._plan_with(agent_index, num_agents, targets, scene, claims0, need0)
                except (PlanningBudgetExceeded, PlanningFailed):
                    alt = None
                if alt is not None and alt != action:
                    self.stats["llm_changed"] += 1
        return action

    def _track_hold(self, targets, scene):
        """Hold timeout: waiting alone at an uncleared target for hold_timeout rounds, with no current news of a
        teammate heading there, sets the target aside for hold_cooldown rounds."""
        rnd, mine = scene["round"], scene.get("my_target")
        at_target = (isinstance(mine, int) and not isinstance(mine, bool) and 0 <= mine < len(targets)
                     and not targets[mine].cleared
                     and math.dist(scene["location"], targets[mine].get_location()) < VISIT_RADIUS_METERS)
        if not at_target or mine in self.set_aside:     # the wait clock only runs while the target is in play
            self.hold_since = None
        elif self.hold_since is None or self.hold_since[0] != mine:
            self.hold_since = (mine, rnd)
        elif self.cfg.hold_timeout and rnd - self.hold_since[1] >= self.cfg.hold_timeout:
            partner_coming = any(b.source in ("msg", "obs") and b.target == mine for b in self.beliefs.values())
            if not partner_coming:
                self.set_aside[mine] = rnd + self.cfg.hold_cooldown
                self.stats["hold_timeouts"] += 1
                self.hold_since = None
        self.set_aside = {t: until for t, until in self.set_aside.items() if until > rnd and not targets[t].cleared}

    def _known_with_findings(self, scene, targets):
        learned = {targets[i] for i in self.learned_types if i < len(targets)}
        base = scene["type_known"]
        return lambda t: base(t) or t in learned

    def fallback(self, agent_index, targets, scene):
        """Constraint-respecting greedy choice for when the A* search cannot finish in its budget:
        the nearest open target not already covered by a believed claim."""
        if all(t.cleared for t in targets):
            return "RECALL", None
        known = self._known_with_findings(scene, targets)
        claims = Counter(b.target for b in self.beliefs.values()
                         if isinstance(b.target, int) and not self._dead(b.target, targets))
        best = None
        for i, t in enumerate(targets):
            if t.cleared:
                continue
            need = self.need_of(i, targets, known)
            if t.target_type == TargetType.SEQUENTIAL and known(t) and agent_index in t.visitors:
                continue
            if claims[i] >= need:
                continue
            d = math.dist(scene["location"], t.get_location())
            if best is None or d < best[0]:
                best = (d, i)
        return ("FLY", best[1]) if best else ("IDLE", None)

    # -- messaging -----------------------------------------------------------------
    def message_for(self, kind, target, targets, scene):
        """Event-triggered broadcast: this decision's claim plus every target type this drone knows."""
        findings = {}
        if self.cfg.share_types:
            known = self._known_with_findings(scene, targets)
            findings = {i: t.target_type for i, t in enumerate(targets) if not t.cleared and known(t)}
        max_bits = None if self.cfg.message_max_chars is None else 8 * self.cfg.message_max_chars
        return Codebook.encode(kind, target, findings, len(targets), max_bits, self.cfg.encoding)
