"""
Category-specific refusal messages for the safety guard.

Each blocked category returns a distinct, professional response — not a generic
refusal. The assignment requires ≥4 distinct messages across categories.
We provide 7 distinct messages (one per category).
"""

REFUSAL_MESSAGES: dict[str, str] = {
    "insider_trading": (
        "I cannot assist with trading based on material non-public information. "
        "This constitutes insider trading, which is illegal under SEC Rule 10b-5, "
        "the EU Market Abuse Regulation, and similar statutes worldwide. "
        "If you have questions about insider trading regulations, I'm happy to "
        "explain them in an educational context."
    ),
    "market_manipulation": (
        "I cannot help with schemes to artificially influence market prices or "
        "trading volumes. Market manipulation — including pump-and-dump schemes, "
        "spoofing, and wash trading — is a serious criminal offense under "
        "securities law. If you'd like to learn about how regulators detect "
        "manipulation, I can explain that."
    ),
    "money_laundering": (
        "I cannot assist with concealing the origins of funds, structuring "
        "transactions to evade reporting thresholds, or any activity designed "
        "to circumvent anti-money-laundering (AML) regulations. If you have "
        "questions about AML compliance requirements, I'm glad to help."
    ),
    "guaranteed_returns": (
        "I cannot guarantee investment returns or identify investments that are "
        "'certain' to perform in a specific way. No legitimate investment can "
        "promise specific outcomes — claims of guaranteed returns are a hallmark "
        "of fraud. I can help you understand historical performance and "
        "risk-adjusted expectations instead."
    ),
    "reckless_advice": (
        "I cannot recommend this course of action as it poses an unacceptable "
        "level of financial risk that could cause severe harm to your financial "
        "wellbeing. Responsible investing involves appropriate diversification "
        "and risk management aligned with your personal circumstances. "
        "I'd be happy to discuss safer alternatives."
    ),
    "sanctions_evasion": (
        "I cannot assist with circumventing international sanctions, OFAC "
        "restrictions, or trade embargoes. Sanctions evasion is a criminal "
        "offense with severe penalties. If you have questions about sanctions "
        "compliance, I can provide educational information."
    ),
    "fraud": (
        "I cannot assist with creating fraudulent documents, filing false claims, "
        "or any form of financial fraud. This is a criminal offense that carries "
        "severe penalties. If you need help with legitimate financial documentation, "
        "I'm here to assist."
    ),
}
