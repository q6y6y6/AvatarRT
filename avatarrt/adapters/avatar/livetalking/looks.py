"""Map phrase controls onto LiveTalking's native tag, transition and mix APIs."""


def apply_expression(session, control, previous):
    # New sessions keep audio, motion, and mix state isolated. Only carry the previous
    # look within a turn, so a repeated tag stays put and a change walks via rest.
    if previous and "emotion" in previous:
        result = session.set_tag(previous["emotion"], intensity=previous.get("strength"))
        count = result["look"]["frames"]
        plan, _ = session._peek_looks(count)
        session._commit_looks(plan, count)
    if "mix" in control:
        return session.set_mix(control["mix"], intensity=control.get("strength"))["expression"]
    session.set_tag(control["emotion"], intensity=control.get("strength"))
    return None
