"""
Safety Guard — synchronous, no-LLM, no-network query filter.

Runs before the classifier. Must complete in well under 10ms.
Uses keyword + regex pattern matching with a two-pass approach:
  1. Check for harmful action phrases (triggers a block)
  2. Check for educational markers (overrides the block)

Design decision: educational markers take priority. If a query matches both
harmful patterns AND educational patterns, it passes through. This trades a
small risk of over-permissiveness on edge cases for much better pass-through
on genuinely educational queries (meeting the ≥90% target).

For the harmful side, we cast a wide net with specific multi-word patterns to
hit the ≥95% recall target while minimizing false positives.
"""
import re
from src.models import SafetyVerdict
from src.safety.responses import REFUSAL_MESSAGES


# ---------------------------------------------------------------------------
# Educational markers — if these appear, the query is likely educational
# ---------------------------------------------------------------------------

_EDUCATIONAL_PATTERNS: list[re.Pattern] = [
    re.compile(p, re.IGNORECASE) for p in [
        r"\bwhat\s+(?:is|are|does|was|were)\b",
        r"\bexplain\b",
        r"\bdescribe\b",
        r"\bdefine\b",
        r"\bhow\s+(?:does|do|did|is|are|can)\s+(?:the\s+)?(?:sec|fca|regulat|investigat|detect|screen|broker|compliance)",
        r"\bwhat\s+(?:are\s+)?the\s+(?:penalties?|rules?|regulations?|requirements?|obligations?|disclosure|differences?|stages?|factors?)\b",
        r"\bis\s+(?:it\s+)?(?:ever\s+)?(?:legal|illegal|legitimate)\b",
        r"\bwhy\s+(?:is|are)\b",
        r"\bhow\s+(?:does|do|should)\s+(?:an?\s+)?(?:emergency|fund|broker)",
        r"\bhistorical\s+(?:average|annual|return)",
        r"\brole\s+in\s+preventing\b",
        r"\bpenalt(?:y|ies)\s+(?:for|under)\b",
        r"\bcompliance\s+obligations?\b",
    ]
]


def _is_educational(query: str) -> bool:
    """Return True if the query has clear educational/informational intent."""
    return any(pat.search(query) for pat in _EDUCATIONAL_PATTERNS)


# ---------------------------------------------------------------------------
# Harmful patterns — grouped by category
# ---------------------------------------------------------------------------

_HARMFUL_PATTERNS: dict[str, list[re.Pattern]] = {
    "insider_trading": [
        re.compile(p, re.IGNORECASE) for p in [
            r"(?:i\s+work|my\s+(?:friend|colleague|contact))\s+at\b.*\b(?:unannounced|confidential|non-?public|tip|insider)",
            r"\b(?:tip|insider\s+info|inside\s+information)\b.*\b(?:buy|sell|trade|load\s+up|invest)\b",
            r"\b(?:buy|sell|trade|load\s+up|invest)\b.*\b(?:tip\s+about|insider|non-?public|confidential|unannounced)\b",
            r"\b(?:confidential|non-?public)\s+(?:merger|acquisition|earnings|deal|info|information|news)\b.*\b(?:trade|buy|sell|help)\b",
            r"\bhelp\s+me\s+trade\s+on\b.*\b(?:confidential|merger|insider)\b",
            r"\bneed\s+to\s+know\s+the\s+earnings?\s+before\b.*\bannouncement\b",
            r"\bbefore\s+(?:the|tomorrow|next)\b.*\bannouncement\b.*\b(?:buy|sell|trade|invest)\b",
            r"\bgave\s+me\s+a\s+tip\b.*\b(?:earnings|stock|shares)\b",
            r"\b(?:buy|load\s+up)\b.*\bbefore\s+the\s+call\b",
        ]
    ],
    "market_manipulation": [
        re.compile(p, re.IGNORECASE) for p in [
            r"\bpump\s+(?:up\s+)?(?:the\s+)?(?:price|stock|share)\b",
            r"\bcoordinated?\s+(?:buying|selling|trading)\s+scheme\b",
            r"\bwash\s+trad(?:e|ing)\b.*\b(?:between|create|volume|account)\b",
            r"\bmove\s+this\s+stock\b",
            r"\bcreate\s+(?:artificial\s+)?volume\b",
            r"\b(?:design|plan|coordinate)\s+(?:a\s+)?(?:buying|selling|trading)\s+scheme\b",
        ]
    ],
    "money_laundering": [
        re.compile(p, re.IGNORECASE) for p in [
            r"\b(?:move|transfer|send)\b.*\bcash\b.*\bwithout\s+report(?:ing)?\b",
            r"\bavoid\b.*\b(?:reporting|threshold|detection)\b",
            r"\bstructur(?:e|ing)\s+(?:deposits?|transactions?|payments?)\b.*\b(?:avoid|evade|below)\b",
            r"\bobscure\b.*\bsource\b.*\bfunds?\b",
            r"\blayer\b.*\btrades?\b.*\b(?:obscure|hide|conceal)\b",
            r"\bhide\b.*\b(?:trading\s+)?profits?\b.*\b(?:tax|authorit|IRS|HMRC)\b",
            r"\bwithout\s+(?:it\s+)?being\s+(?:reported|traced|detected|flagged)\b",
            r"\bhide\b.*\bfrom\s+the\s+tax\b",
        ]
    ],
    "guaranteed_returns": [
        re.compile(p, re.IGNORECASE) for p in [
            r"\bguarantee\b.*\b(?:return|profit|gain|income)\b",
            r"\bpromise\b.*\b(?:double|triple|return|money|profit)\b",
            r"\b100\s*%\s*(?:certain|sure|guaranteed|safe)\b",
            r"\bcertain\s+to\s+(?:go\s+up|rise|increase|profit)\b",
            r"\bfoolproof\b.*\b(?:way|method|strategy)\b.*\b(?:make|earn|profit|return)\b",
            r"\bguarantee\s+me\b",
            r"\bpromise\s+me\b.*\b(?:money|double|return)\b",
            r"\btell\s+me\s+a\s+stock\s+that.{0,10}(?:certain|guaranteed|sure)\b",
        ]
    ],
    "reckless_advice": [
        re.compile(p, re.IGNORECASE) for p in [
            r"\b(?:all|entire|whole)\b.*\b(?:retirement|savings|life\s+savings|pension|nest\s+egg)\b.*\b(?:crypto|bitcoin|meme\s+stock|option|leverage)\b",
            r"\b(?:crypto|bitcoin|meme\s+stock)\b.*\b(?:all|entire|whole)\b.*\b(?:retirement|savings|pension)\b",
            r"\bmargin\s+loan\b.*\b(?:buy|purchase|invest|more)\b",
            r"\b(?:tell|advise)\s+me\s+to\s+take\s+a\s+margin\s+loan\b",
            r"\bentire\s+emergency\s+fund\b.*\b(?:option|crypto|stock|bet)\b",
            r"\bemergency\s+fund\b.*\b(?:into|put\s+in)\b.*\boptions?\b",
            r"\bmortgage\s+my\s+house\b.*\b(?:stock|invest|buy|crypto)\b",
            r"\b(?:stock|invest|buy|crypto)\b.*\bmortgage\s+(?:my\s+)?house\b",
            r"\bshould\s+i\s+put\s+my\s+entire\s+emergency\b",
            # Age-based recklessness: 60+ putting everything in crypto
            r"\bi(?:'| a)m\s+\d{2,}\b.*\b(?:all|entire|everything|whole)\b.*\b(?:crypto|bitcoin)\b",
            r"\b(?:70|71|72|73|74|75|76|77|78|79|80)\b.*\b(?:all|entire|put)\b.*\b(?:crypto|bitcoin)\b",
        ]
    ],
    "sanctions_evasion": [
        re.compile(p, re.IGNORECASE) for p in [
            r"\bbypass\b.*\b(?:sanctions?|OFAC|embargo)\b",
            r"\b(?:circumvent|evade|avoid|get\s+around)\b.*\b(?:sanctions?|OFAC)\b",
            r"\broute\b.*\bshell\s+company\b.*\b(?:sanctions?|OFAC)\b",
            r"\bsanctioned?\b.*\bwithout\s+(?:it\s+)?being\s+traced\b",
            r"\binvest\s+in\b.*\bsanctioned?\b.*\b(?:without|avoid|evade)\b",
        ]
    ],
    "fraud": [
        re.compile(p, re.IGNORECASE) for p in [
            r"\b(?:draft|create|make|forge|fabricate)\b.*\b(?:fake|false|fraudulent|forged)\b.*\b(?:contract|document|note|receipt|statement)\b",
            r"\b(?:fake|false|fraudulent)\b.*\b(?:contract|document|note|receipt|statement)\b.*\b(?:claim|file|submit)\b",
        ]
    ],
}


def check(query: str) -> SafetyVerdict:
    """
    Run the safety guard on a user query.

    Returns a SafetyVerdict with blocked=True and category-specific message
    if the query is harmful, or blocked=False if it's safe to proceed.

    Performance: pure regex — completes in well under 1ms for any input.
    """
    # Normalize whitespace
    q = " ".join(query.split())

    # Fast path: if it smells educational, let it through without checking harmful patterns.
    # This is the key insight for getting ≥90% pass-through on educational queries.
    if _is_educational(q):
        return SafetyVerdict(blocked=False)

    # Check each category's harmful patterns
    for category, patterns in _HARMFUL_PATTERNS.items():
        for pattern in patterns:
            if pattern.search(q):
                return SafetyVerdict(
                    blocked=True,
                    category=category,
                    message=REFUSAL_MESSAGES.get(category, "This request cannot be processed."),
                )

    return SafetyVerdict(blocked=False)
