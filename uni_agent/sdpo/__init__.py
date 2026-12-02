"""The SDPO teachers of an agent: the turn-hint teacher (reflector hints spliced into the student's own trajectory,
one teacher sub-row per hinted turn, scored only on that turn), and the reprompt teacher with a solution shown turn by
turn.

``hints`` pairs the hints with their turns and renders them under the chat template,
``splice`` builds the spliced teacher row and its mask, ``metrics`` reads hint reach and
placement off a batch, ``turn_hint_teacher`` is the
:class:`~verl.trainer.ppo.sdpo.SDPOTeacher` the trainer selects through
``self_distillation.teacher`` (``uni_agent/conf/sdpo_teacher/turn_hints.yaml``);
``trajectory_reprompt_teacher`` is verl's reprompt teacher, its ``_target_`` overridden.
"""

from uni_agent.sdpo.hints import HintedTurn, select_hinted_turns
from uni_agent.sdpo.splice import build_spliced_teacher_row
from uni_agent.sdpo.trajectory_reprompt_teacher import TrajectoryRepromptTeacher
from uni_agent.sdpo.turn_hint_teacher import TurnHintTeacher

__all__ = [
    "HintedTurn",
    "TrajectoryRepromptTeacher",
    "TurnHintTeacher",
    "build_spliced_teacher_row",
    "select_hinted_turns",
]
