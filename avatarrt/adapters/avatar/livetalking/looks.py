"""Map phrase controls onto LiveTalking's native tag, transition and mix APIs."""


def apply_expression(session, control, previous):
    # A mix must start from rest. Baked mixes walk their own ramp and
    # don't register a temporary expression vector for the caller to remove.
    if "mix" in control:
        return session.set_mix(control["mix"], intensity=control.get("strength")).get("expression")
    if previous and "emotion" in previous:
        result = session.set_tag(previous["emotion"], intensity=previous.get("strength"))
        count = result["look"]["frames"]
        plan, _ = session._peek_looks(count)
        session._commit_looks(plan, count)
    session.set_tag(control["emotion"], intensity=control.get("strength"))
    return None
