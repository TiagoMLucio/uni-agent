"""The reprompt teacher with its solution shown turn by turn: the reflector's labels, no thinking, no tool outputs."""

import torch

from uni_agent.sdpo import TrajectoryRepromptTeacher

CALL = "<tool_call>\n<function=execute_bash>\n<parameter=command>\n{}\n</parameter>\n</function>\n</tool_call>"


class CharTokenizer:
    pad_token_id = 0

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(int(i)) for i in ids)


def segment(*parts):
    """A response and its mask: (text, generated) pieces."""
    ids = torch.tensor([ord(c) for text, _ in parts for c in text])
    mask = torch.cat([torch.full((len(text),), int(generated)) for text, generated in parts])
    return ids, mask


def teacher(**options):
    return TrajectoryRepromptTeacher(CharTokenizer(), success_reward_threshold=1.0, **options)


FIRST = segment(
    ("plan\n</think>\n\nI look first.\n\n" + CALL.format("ls"), True),
    ("<user>out1</>", False),
    ("thinking cut at the cap", True),
    ("<user>err</>", False),
    ("more\n</think>\n\n" + CALL.format("pwd"), True),
)
SECOND = segment(("last\n</think>\n\nDone.", True))


def test_the_solution_reads_as_the_reflector_reads_an_attempt():
    text = teacher().trajectory_text([FIRST, SECOND])
    assert text == (
        "### Turn 1\nReasoning:\nI look first.\n\nTool Call:\nexecute_bash\ncommand: ls\n\n"
        "### Turn 2\nTool Call:\nexecute_bash\ncommand: pwd\n\n"
        "### Turn 3\nReasoning:\nDone."
    )
    for absent in ("out1", "plan", "cut at the cap", "<tool_call>", "<function", "<parameter"):
        assert absent not in text


def test_the_thinking_is_shown_when_the_option_keeps_it():
    text = teacher(remove_thinking_from_demonstration=False).trajectory_text([SECOND])
    assert text == "### Turn 1\nReasoning:\nlast\n\nDone."


def test_a_response_with_no_generated_token_has_no_text():
    ids, mask = SECOND
    for options in ({}, {"remove_thinking_from_demonstration": False}):
        assert teacher(**options).trajectory_text([(ids, mask * 0)]) == ""
