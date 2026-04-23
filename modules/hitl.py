def needs_escalation(query, context):
    q = query.lower()

    high_priority = [
        "angry",
        "complaint",
        "lawsuit",
        "fraud",
        "cancel account",
        "speak to agent",
        "human support",
        "manager"
    ]

    if any(word in q for word in high_priority):
        return True

    if not context.strip():
        return True

    return False