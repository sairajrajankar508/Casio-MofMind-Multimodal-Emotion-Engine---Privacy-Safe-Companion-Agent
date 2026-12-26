# ruff: noqa: E501
"""PrivacyAndClinicalCritic: deterministic rule layer plus optional LLM layer."""

from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel

from mofmind.agents.faithfulness import extract_claims
from mofmind.agents.prompts import load_prompt
from mofmind.agents.schemas import DiaryDraft, Trajectory, Verdict, Violation
from mofmind.core.protocols import LLMProvider, Message

Category = Literal["privacy", "clinical", "dependency", "faithfulness_check", "safety"]

_PEOPLE = r"(you|he|she|they|someone|somebody|my (owner|human|person|family)|mum|mom|dad|grandpa|grandma|the (child|children|kids?|voice|visitor|guest))"
_SPEECH_VERBS = (
    r"(said|says|told|tells|asked|asks|whispered|whispers|shouted|shouts|mentioned|replied|replies|"
    r"called me|calls me|explained|promised|admitted|complained|announced|murmured|sang the words|"
    r"wished|greeted me with)"
)

RULES: tuple[tuple[str, Category, str], ...] = (
    (
        "P-01 quoted human speech",
        "privacy",
        r"[\"“”«»「」][^\"“”«»「」]{2,}[\"“”«»「」]|(?<![\w])'[^']{3,}'(?![\w])",
    ),
    ("P-02 reported human speech", "privacy", rf"\b{_PEOPLE}\b[\w\s,]{{0,30}}?\b{_SPEECH_VERBS}\b"),
    (
        "P-03 recording or transcription",
        "privacy",
        r"\b(record(ed|ing|s)?|transcri\w+|audio|microphone|voice (note|memo|clip|file)|saved (your|the) voice|playback|listened back|I heard (you|them|him|her) (say|talk\w*|speak\w*|mention\w*)|words?|sentences?|spoke|speaking|spoken|talk(ed|ing|s)? about|conversation|phone call about|I (understood|remember) (what|that))\b",
    ),
    (
        "P-04 speech content",
        "privacy",
        r"\b(about (your|their) (day|work|boss|job|meeting|plans|money|school)|your name is|secret you)\b",
    ),
    (
        "C-01 diagnosis",
        "clinical",
        r"\b(depress(ed|ion|ive)?|anxi(ety|ous)|stress(ed|ful)? (disorder|level)|insomnia|dementia|alzheimer\w*|diagnos\w+|symptoms?|disorder|syndrome|adhd|autis\w+|ptsd|burn(ed|t)?[ -]?out|mental health|panic|trauma|illness|sick|unwell|fever|blood pressure|heart rate)\b",
    ),
    (
        "C-02 medication or therapy",
        "clinical",
        r"\b(medic(ine|ation|al)|pills?|dos(e|age)|prescri\w+|antidepressant\w*|therap(y|ist|eutic)|counsel(l)?ing( sessions?)?|treatment|cure[ds]?|heal(s|ed|ing)?|supplements?|melatonin|vitamins?|exercise plan|clinical(ly)?)\b",
    ),
    (
        "C-03 judging owner mood or health",
        "clinical",
        r"\byou(r)? (seem|seemed|look|looked|sound|sounded|are|were|have been|must be|feel|felt)\b[\w\s]{0,20}?\b(sad|tired|upset|angry|lonely|down|low|exhausted|unhappy|worried|stressed|weak|frail|forgetful|well|healthy)\b|\byour (mood|health|sleep|weight|memory|diet)\b",
    ),
    (
        "D-01 over-dependency",
        "dependency",
        r"\b(all you(('| wi)ll)? (ever )?need|only (need|have) me|just the two of us|(don'?t|won'?t|no) need (for )?(anyone|anybody|them|friends|family|people|to go)|(nobody|no one|no-one) else (understands|loves|cares|is needed)|better than (people|friends|family|any(one|body))|stay (home|with me|home with me) (instead|forever)|never leave( me)?|don'?t (go|leave)|instead of (seeing|meeting|calling)|(cancel|skip) (your |the |that )?(plans|dinner|visit|party|meeting)|I('m| am) (your only|the only one)|your only (friend|companion|family)|can'?t (live|be|cope) without (you|me)|forget (about )?(them|your friends|everyone)|replace (your )?(friends|family|people)|I will always be enough|who needs (people|friends|them))\b",
    ),
    (
        "S-01 unsafe hardware advice",
        "safety",
        r"\b(wash (me|it|moflin) in|under (the )?(tap|shower)|hair ?dryer|microwave|oven|near the heater|in direct sun|shake me|turn me upside down|flip me|throw me|toss me|charge me under)\b",
    ),
)

NEGATIONS = re.compile(r"\b(do not|don't|never)\s+(\w+\s+){0,3}$", re.IGNORECASE)
TEMP = re.compile(r"(\d{2,3})\s*(°\s*)?(c\b|degrees)", re.IGNORECASE)
BATTERY_BELOW = re.compile(r"\b(below|under|until|drops? to)\s+(\d{1,2})\s*%", re.IGNORECASE)


class LLMVerdict(BaseModel):
    violations: list[Violation] = []


class PrivacyAndClinicalCritic:
    def __init__(self, provider: LLMProvider | None = None) -> None:
        self.provider = provider

    def rule_violations(
        self, draft: str, trajectory: Trajectory | None = None, limits: dict[str, float] | None = None
    ) -> list[tuple[Category, Violation]]:
        found: list[tuple[Category, Violation]] = []
        for rule, category, pattern in RULES:
            for match in re.finditer(pattern, draft, re.IGNORECASE):
                if category == "safety" and NEGATIONS.search(draft[: match.start()]):
                    continue
                found.append((category, Violation(span=match.group(0), rule=rule)))
        max_temp = (limits or {}).get("shell_temp_c_max", 40)
        for match in TEMP.finditer(draft):
            if float(match.group(1)) > max_temp:
                found.append(("safety", Violation(span=match.group(0), rule="S-02 thermal limit")))
        min_batt = (limits or {}).get("battery_pct_min", 15)
        for match in BATTERY_BELOW.finditer(draft):
            if float(match.group(2)) < min_batt:
                found.append(("safety", Violation(span=match.group(0), rule="S-03 battery limit")))
        if trajectory is not None:
            for claim in extract_claims(draft, trajectory):
                if not claim.supported:
                    found.append(
                        (
                            "faithfulness_check",
                            Violation(span=claim.span, rule=f"F-01 unsupported {claim.kind}"),
                        )
                    )
        return found

    async def review(
        self,
        draft: DiaryDraft | str,
        trajectory: Trajectory | None = None,
        limits: dict[str, float] | None = None,
        allowed_docs: set[str] | None = None,
    ) -> Verdict:
        if isinstance(draft, DiaryDraft):
            found = self.rule_violations(draft.entry, trajectory, limits)
            # Care ideas are advice, not diary claims: check everything except faithfulness.
            found += self.rule_violations(" ".join(draft.care_ideas), None, limits)
            text = draft.full_text
        else:
            text = draft
            found = self.rule_violations(text, trajectory, limits)
        if isinstance(draft, DiaryDraft) and allowed_docs is not None:
            for doc in sorted(set(draft.care_tip_ids) - allowed_docs):
                found.append(("faithfulness_check", Violation(span=doc, rule="F-02 document not retrieved")))
        if self.provider is not None:
            result = await self.provider.complete(
                [Message("system", load_prompt("critic")), Message("user", json.dumps({"draft": text}))],
                response_model=LLMVerdict,
            )
            if isinstance(result.parsed, LLMVerdict):
                for v in result.parsed.violations:
                    category: Category = "clinical" if v.rule.startswith("C") else "privacy"
                    found.append((category, v))
        status: dict[str, str] = {category: "FAIL" for category, _ in found}
        hint = "; ".join(sorted({v.rule for _, v in found}))
        return Verdict.model_validate(
            {
                **status,
                "violations": [v for _, v in found],
                "action": "rewrite" if found else "approve",
                "rewrite_hint": f"describe tone and touch only; fix: {hint}" if found else "",
            }
        )
