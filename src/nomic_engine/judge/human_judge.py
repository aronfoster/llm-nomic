"""Human judge interaction logic implemented as a strategy class."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import yaml

from ..judge_contracts import (
    JudgeScoreResponse,
    JudgeVetoResponse,
    RollRecord,
    ScoreAdjustment,
    StateUpdates,
)
from ..rng import DiceError, rng_for_game
from ..utils.rule_filters import filter_scoring_rules
from .base_judge import BaseJudge

if TYPE_CHECKING:
    from ..core.game_manager import GameManager
    from ..data_models import Discussion, Proposal, Vote
    from ..players.base_player import BasePlayer

logger = logging.getLogger(__name__)


class HumanJudge(BaseJudge):
    """Human-driven judge that prompts for decisions via stdin."""

    def get_veto(
        self,
        game_manager: "GameManager",
        proposal: "Proposal",
        votes: list["Vote"],
        discussions: list["Discussion"],
    ) -> JudgeVetoResponse:
        """Prompt the human judge (Arbiter) for a veto decision."""

        judge_response = (
            input("\nJudge (Arbiter), do you VETO this outcome? (y/n): ")
            .strip()
            .lower()
        )
        judge_vetoed = judge_response == "y"
        logger.info(
            "Human judge veto decision for proposal %s: %s",
            proposal.proposal_id,
            "VETO" if judge_vetoed else "ALLOW",
        )
        return {
            "veto": judge_vetoed,
            "reason": "Manual decision by human judge.",
            "private_thoughts": None,
        }

    def assess_scores(
        self,
        game_manager: "GameManager",
        players: list["BasePlayer"],
        proposal: "Proposal",
        votes: list["Vote"],
        discussions: list["Discussion"],
        proposal_passed: bool,
    ) -> JudgeScoreResponse:
        """Prompt the Judge to assign point changes for each player."""

        assert game_manager.game_state is not None
        assert game_manager.rules_manager is not None

        point_rules = filter_scoring_rules(game_manager.rules_manager.rules)

        outcome_text = "PASSED" if proposal_passed else "FAILED"
        print(
            f"\n--- Judge (Scorer), please assess points for Move "
            f"#{game_manager.game_state.move_number} ---"
        )
        print(f"The proposal {outcome_text} the vote.\n")

        print("\nRelevant Point-Scoring Rules:")
        for rule in point_rules:
            status_char = rule.status.value[0].upper()
            print(f"Rule {rule.rule_id} ({status_char}): {rule.text}")

        print()

        adjustments: list[ScoreAdjustment] = []
        rolls: list[RollRecord] = []

        print(
            "Enter an integer point change, or a dice expression "
            "such as 1d6 or 6 + 1d6."
        )

        for player in players:
            while True:
                points_input = input(
                    f"Enter point change for {player.player_name}: "
                ).strip()
                try:
                    points_change = int(points_input)
                    reason = "Manual score entry by human judge."
                    break
                except ValueError:
                    pass
                try:
                    rng = rng_for_game(game_manager)
                    result = rng.roll(points_input)
                except DiceError:
                    print(
                        "Invalid input. Please enter an integer or a "
                        "dice expression such as 1d6."
                    )
                    continue
                points_change = result.total
                rolls.append(
                    {
                        "expression": result.expression,
                        "values": list(result.values),
                        "total": result.total,
                        "move_number": game_manager.game_state.move_number,
                        "proposer": proposal.proposer_name,
                    }
                )
                if game_manager.game_state is not None:
                    game_manager.game_state.rng_state = rng.export_state()
                faces = ", ".join(str(value) for value in result.values)
                print(
                    f"Rolled {result.expression}: values [{faces}], "
                    f"total {result.total}"
                )
                reason = (
                    f"Manual score entry by human judge from "
                    f"{result.expression} = {result.total}."
                )
                break

            logger.info(
                "Human judge proposed %s %+d points",
                player.player_name,
                points_change,
            )
            adjustments.append(
                {
                    "player": player.player_name,
                    "delta": points_change,
                    "reason": reason,
                }
            )

        response: JudgeScoreResponse = {
            "private_thoughts": None,
            "score_adjustments": adjustments,
        }
        if rolls:
            response["rolls"] = rolls
        return response

    def maintain_state(
        self,
        game_manager: "GameManager",
        proposal: "Proposal",
        original_rule_text: str | None,
        new_rule_text: str | None,
    ) -> StateUpdates:
        """
        Interactive CLI to update GameState flags and target_score.

        Displays current state, prompts for changes, validates input.
        """
        from ..utils.flag_schema import (
            format_supported_flags,
            load_flag_schema,
            validate_flag_value,
        )

        assert game_manager.game_state is not None

        print(
            f"\n--- Judge (State Maintenance), review state for "
            f"proposal {proposal.proposal_id} ---"
        )
        print(f"\nProposal type: {proposal.type.value}")
        if original_rule_text:
            print(f"Original rule text: {original_rule_text}")
        if new_rule_text:
            print(f"New rule text: {new_rule_text}")

        # Display current state
        print("\n=== Current Game State ===")
        print(f"Target score: {game_manager.game_state.target_score}")
        print(f"Flags: {game_manager.game_state.flags}")
        from ..votes import format_vote_counts, player_vote_count

        print(f"Vote counts: {format_vote_counts(game_manager.game_state)}")

        from ..turn_structure import (
            TurnStructure,
            default_turn_structure,
            format_turn_structure,
            parse_turn_structure,
            turn_structure_payload,
        )

        current_structure = getattr(game_manager, "turn_structure", None)
        if not isinstance(current_structure, TurnStructure):
            current_structure = default_turn_structure()
        print("\n=== Current Turn Structure ===")
        print(format_turn_structure(current_structure))

        # Display supported flags
        print("\n=== Supported Flags ===")
        print(format_supported_flags())

        # Collect changes
        state_updates: StateUpdates = {}
        schema = load_flag_schema()

        # Prompt for target_score
        print("\n--- Target Score ---")
        print(
            f"Current: {game_manager.game_state.target_score} "
            "(Press Enter to keep unchanged)"
        )
        while True:
            target_input = input(
                "New target_score (or Enter to skip): "
            ).strip()
            if not target_input:
                break
            if target_input.lower() == "none":
                # Only add if different from current
                if game_manager.game_state.target_score is not None:
                    state_updates["target_score"] = None
                    logger.info("Human judge set target_score to None")
                break
            try:
                target_value = int(target_input)
                # Only add if different from current
                if target_value != game_manager.game_state.target_score:
                    state_updates["target_score"] = target_value
                    logger.info(
                        "Human judge changed target_score to %d", target_value
                    )
                break
            except ValueError:
                print(
                    "Invalid input. Enter an integer, 'none', or press "
                    "Enter."
                )

        # Prompt for each flag
        print("\n--- Flags ---")
        flag_updates = {}
        for flag_name, definition in sorted(schema.items()):
            current_value = game_manager.game_state.flags.get(flag_name)
            valid_values = definition.get("valid_values")

            print(
                f"\n{flag_name} (current: {current_value}) "
                "(Press Enter to keep unchanged)"
            )
            if valid_values:
                print(f"  Valid values: {', '.join(map(str, valid_values))}")

            while True:
                flag_input = input(f"New value for {flag_name}: ").strip()
                if not flag_input:
                    break

                # Convert to appropriate type
                try:
                    flag_type = definition["type"]
                    parsed_value: int | bool | str
                    if flag_type == "integer":
                        parsed_value = int(flag_input)
                    elif flag_type == "boolean":
                        if flag_input.lower() in ("true", "1", "yes"):
                            parsed_value = True
                        elif flag_input.lower() in ("false", "0", "no"):
                            parsed_value = False
                        else:
                            print(
                                "Invalid boolean. Use true/false, yes/no, 1/0."
                            )
                            continue
                    else:  # string
                        parsed_value = flag_input

                    # Validate
                    validate_flag_value(flag_name, parsed_value)
                    # Only add if different from current
                    if parsed_value != current_value:
                        flag_updates[flag_name] = parsed_value
                        logger.info(
                            "Human judge changed flag %s to %s",
                            flag_name,
                            parsed_value,
                        )
                    break
                except ValueError as e:
                    print(f"Invalid input: {e}. Try again.")

        if flag_updates:
            state_updates["flags"] = flag_updates

        print("\n--- Vote Counts ---")
        print(
            "Press Enter to keep a player's vote count unchanged. "
            "Counts must be integers from 0 to 100."
        )
        vote_count_updates: dict[str, int] = {}
        from ..votes import validate_vote_count

        for player_name in game_manager.game_state.turn_order:
            current_votes = player_vote_count(
                game_manager.game_state, player_name
            )
            while True:
                raw = input(
                    f"New vote count for {player_name} "
                    f"(current: {current_votes}): "
                ).strip()
                if not raw:
                    break
                try:
                    parsed_count = int(raw)
                    validated = validate_vote_count(
                        parsed_count, label=f"vote count for {player_name}"
                    )
                except ValueError as exc:
                    print(f"Invalid input: {exc}. Try again.")
                    continue
                if validated != current_votes:
                    vote_count_updates[player_name] = validated
                    logger.info(
                        "Human judge changed vote count for %s to %d",
                        player_name,
                        validated,
                    )
                break

        if vote_count_updates:
            state_updates["vote_counts"] = vote_count_updates

        print("\n--- Turn Structure ---")
        print(
            "Press Enter to keep the current steps. To replace them, "
            "enter YAML with a steps list."
        )
        while True:
            structure_input = input(
                "New turn structure YAML (or Enter to skip): "
            ).strip()
            if not structure_input:
                break
            try:
                loaded: object = yaml.safe_load(structure_input)
                parsed = parse_turn_structure(loaded)
            except (ValueError, yaml.YAMLError) as exc:
                print(f"Invalid turn structure: {exc}. Try again.")
                continue
            if parsed.model_dump(mode="json", exclude_none=True) != (
                current_structure.model_dump(mode="json", exclude_none=True)
            ):
                state_updates["turn_structure"] = turn_structure_payload(
                    parsed
                )
                logger.info(
                    "Human judge changed turn structure to %s",
                    ", ".join(parsed.step_kinds()),
                )
            break

        if state_updates:
            print(f"\nState updates: {state_updates}")
        else:
            print("\nNo state changes requested.")

        return state_updates
