"""The paper's reprompt teacher with an agent's solution shown turn by turn."""

import torch

from uni_agent.reflection.api import labelled_turn
from verl.trainer.ppo.sdpo import RepromptTeacher
from verl.trainer.ppo.sdpo.reprompt import generated_runs


class TrajectoryRepromptTeacher(RepromptTeacher):
    """The solution is shown as the reflector reads an attempt: each turn under its number, its text under
    "Reasoning:" and its tool calls under "Tool Call:", without the tool outputs and, with
    ``remove_thinking_from_demonstration``, without its thinking. Its options are the reprompt teacher's."""

    def trajectory_text(self, segments: list[tuple[torch.Tensor, torch.Tensor]]) -> str:
        runs = [
            run
            for response, mask in segments
            for run in generated_runs(self.tokenizer, response, mask, self.remove_thinking_from_demonstration)
        ]
        turns = [labelled_turn(run) for run in runs if run.strip()]
        return "\n\n".join(f"### Turn {step}\n{turn}" for step, turn in enumerate(turns, 1))
