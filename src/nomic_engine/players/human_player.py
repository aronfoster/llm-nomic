"""
Human player implementation for the Nomic game.

This module provides a command-line interface for human players
to participate in the game.
"""

from typing import Literal

from ..data_models import (
    Discussion,
    GameState,
    Proposal,
    ProposalType,
    Rule,
    Vote,
)
from ..utils.player_label import assemble_player_label
from ..votes import player_vote_count, primary_vote_choice, zero_vote
from .base_player import BasePlayer


class HumanPlayer(BasePlayer):
    @property
    def player_label(self) -> str:
        """Return a label identifying this as a human player."""
        return assemble_player_label(
            self.player_name,
            is_human=True,
            personality="",
            model_id="",
        )

    """
    A human player that interacts via command-line input.

    This player implementation prompts the user for input at each
    decision point using the standard input() function.
    """

    def propose(
        self,
        game_state: GameState,
        rules: list[Rule],
        continue_turn: bool = False,
        withdrawal_attempt: int = 0,
        max_withdrawal_retries: int = 0,
        step_guidance: str | None = None,
    ) -> Proposal:
        """
        Interactively gather a proposal from the human player.

        Prompts the user for:
        - Proposal type (Add/Repeal/Transmute/Emend)
        - Rule ID (if applicable)
        - New text (if applicable)
        - Rationale (optional)

        Args:
            game_state: The current state of the game.
            rules: The current list of all rules.
            continue_turn: True when retrying after a withdrawal.
            withdrawal_attempt: The current withdrawal attempt number.
            max_withdrawal_retries: The maximum number of withdrawal retries.

        Returns:
            A complete Proposal object based on user input.
        """
        if continue_turn:
            print(
                f"\n--- {self.player_label}'s Turn: "
                f"Pivoting After Withdrawal "
                f"(attempt {withdrawal_attempt} of {max_withdrawal_retries})"
                " ---"
            )
            print(
                "You may now submit a fresh proposal with any type or "
                "target rule."
            )
            if withdrawal_attempt == max_withdrawal_retries:
                print(
                    "NOTE: If during the revision phase you want to change "
                    "the proposal TYPE or TARGET RULE, choose WITHDRAW — not "
                    "MODIFY. However, this is your last proposal attempt: "
                    "withdrawing in the revision phase will end your turn "
                    "with no vote (your proposal will be skipped entirely)."
                )
            else:
                print(
                    "NOTE: If during the revision phase you want to change "
                    "the proposal TYPE or TARGET RULE, choose WITHDRAW — not "
                    "MODIFY. Withdrawing there will give you another proposal "
                    "opportunity (if retries remain)."
                )
        else:
            print(f"\n--- {self.player_label}'s Turn: Making a Proposal ---")
        if step_guidance:
            print(f"Guidance: {step_guidance}")

        # Get proposal type
        while True:
            type_input = (
                input("Propose (A)dd, (R)epeal, (T)ransmute, or (E)mend? ")
                .strip()
                .upper()
            )

            if type_input in ["A", "ADD"]:
                proposal_type = ProposalType.ADD
                break
            elif type_input in ["R", "REPEAL"]:
                proposal_type = ProposalType.REPEAL
                break
            elif type_input in ["T", "TRANSMUTE"]:
                proposal_type = ProposalType.TRANSMUTE
                break
            elif type_input in ["E", "EMEND", "AMEND"]:
                proposal_type = ProposalType.AMEND
                break
            else:
                print("Invalid choice. Please enter A, R, T, or E.")

        # Get rule ID (not needed for ADD)
        rule_id: str | None = None
        if proposal_type != ProposalType.ADD:
            while True:
                rule_id_input = input("Rule ID to affect? ").strip()
                if rule_id_input:
                    rule_id = rule_id_input
                    break
                else:
                    print("Rule ID is required for this proposal type.")

        # Get new text (needed for ADD and AMEND)
        new_text: str | None = None
        if proposal_type in [ProposalType.ADD, ProposalType.AMEND]:
            new_text_input = input("New text for the rule? ").strip()
            if new_text_input:
                new_text = new_text_input
            else:
                # Allow empty text but warn the user
                print("Warning: Creating rule with empty text.")
                new_text = ""

        # Get optional rationale
        rationale_input = input("Rationale (optional): ").strip()
        rationale: str | None = rationale_input if rationale_input else None

        # Construct and return the proposal
        return Proposal(
            proposer_name=self.player_name,
            move_number=game_state.move_number,
            type=proposal_type,
            proposal_id=None,
            target_rule_id=rule_id,
            new_text=new_text,
            rationale=rationale,
            private_thoughts=None,
        )

    def begin_discussion_turn(
        self,
        proposal: Proposal,
        game_state: GameState,
        rules: list[Rule],
        step_guidance: str | None = None,
    ) -> None:
        """
        No-op for human players.

        Human players manage their own memory; no context initialisation
        is required before ``discuss()``.

        Args:
            proposal: The proposal being discussed (unused).
            game_state: The current state of the game (unused).
            rules: The current list of all rules (unused).
            step_guidance: Optional step guidance (unused; discuss prints it).
        """
        del proposal, game_state, rules, step_guidance

    def on_proposal_updated(
        self,
        proposal: Proposal,
        game_state: GameState,
        rules: list[Rule],
        withdrawal_attempt: int,
        max_withdrawal_retries: int,
    ) -> None:
        """
        Print a notice that the previous proposal was withdrawn and a new
        one has been submitted.

        No state is maintained for human players; this method is purely
        informational console output.

        Args:
            proposal: The new (replacement) proposal.
            game_state: Current game state (unused).
            rules: Current rules (used to look up original rule text).
            withdrawal_attempt: The current retry attempt number (1-based).
            max_withdrawal_retries: Max retries configured for this game.
        """
        del game_state  # Unused for human players

        print(
            "\n--- Notice: Previous Proposal Withdrawn — New Proposal "
            "Submitted ---"
        )
        print(
            f"WITHDRAWAL ATTEMPT: {withdrawal_attempt} of "
            f"{max_withdrawal_retries}"
        )
        print("\nNew proposal details:")
        print(f"  Type: {proposal.type.value}")
        if proposal.target_rule_id:
            print(f"  Target Rule ID: {proposal.target_rule_id}")

            if proposal.type in [
                ProposalType.AMEND,
                ProposalType.REPEAL,
                ProposalType.TRANSMUTE,
            ]:
                original_rule = next(
                    (
                        rule
                        for rule in rules
                        if rule.rule_id == proposal.target_rule_id
                    ),
                    None,
                )
                if original_rule:
                    print(f"  Original Text: {original_rule.text}")
                else:
                    print("  Original Text: [Rule not found]")

        if proposal.new_text:
            print(f"  New Text: {proposal.new_text}")
        if proposal.rationale:
            print(f"  Rationale: {proposal.rationale}")

    def discuss(
        self,
        proposal: Proposal,
        game_state: GameState,
        rules: list[Rule],
        step_guidance: str | None = None,
    ) -> Discussion:
        """
        Allow the human player to discuss a proposal.

        Displays the proposal and prompts for discussion input.

        Args:
            proposal: The proposal being discussed.
            game_state: The current state of the game.
            rules: The current list of all rules.

        Returns:
            A Discussion object containing the player's discussion.
            If the player skips, Discussion.text will be empty.
        """
        print(f"\n--- {self.player_label}'s Turn: Discussion Phase ---")
        if step_guidance:
            print(f"Guidance: {step_guidance}")
        print(f"Proposal by {proposal.proposer_name}:")
        print(f"  Type: {proposal.type.value}")
        if proposal.target_rule_id:
            print(f"  Target Rule ID: {proposal.target_rule_id}")

            # Show original rule text for AMEND, REPEAL, or TRANSMUTE
            if proposal.type in [
                ProposalType.AMEND,
                ProposalType.REPEAL,
                ProposalType.TRANSMUTE,
            ]:
                original_rule = next(
                    (
                        rule
                        for rule in rules
                        if rule.rule_id == proposal.target_rule_id
                    ),
                    None,
                )
                if original_rule:
                    print(f"  Original Text: {original_rule.text}")
                else:
                    print("  Original Text: [Rule not found]")

        if proposal.new_text:
            print(f"  New Text: {proposal.new_text}")
        if proposal.rationale:
            print(f"  Rationale: {proposal.rationale}")

        discussion_text = input(
            "Enter discussion (or press Enter to skip): "
        ).strip()
        return Discussion(
            player_name=self.player_name,
            text=discussion_text,
            private_thoughts=None,
        )

    def vote(
        self,
        proposal: Proposal,
        game_state: GameState,
        rules: list[Rule],
        step_guidance: str | None = None,
    ) -> Vote:
        """
        Gather a vote from the human player.

        Displays the proposal and prompts for a vote (Yes/No/Abstain)
        and optional rationale.

        Args:
            proposal: The proposal being voted on.
            game_state: The current state of the game.
            rules: The current list of all rules.

        Returns:
            A Vote object representing the player's vote.
        """
        print(f"\n--- {self.player_label}'s Turn: Voting Phase ---")
        if step_guidance:
            print(f"Guidance: {step_guidance}")
        print(f"Proposal by {proposal.proposer_name}:")
        print(f"  Type: {proposal.type.value}")
        if proposal.target_rule_id:
            print(f"  Target Rule ID: {proposal.target_rule_id}")

            # Show original rule text for AMEND, REPEAL, or TRANSMUTE
            if proposal.type in [
                ProposalType.AMEND,
                ProposalType.REPEAL,
                ProposalType.TRANSMUTE,
            ]:
                original_rule = next(
                    (
                        rule
                        for rule in rules
                        if rule.rule_id == proposal.target_rule_id
                    ),
                    None,
                )
                if original_rule:
                    print(f"  Original Text: {original_rule.text}")
                else:
                    print("  Original Text: [Rule not found]")

        if proposal.new_text:
            print(f"  New Text: {proposal.new_text}")
        if proposal.rationale:
            print(f"  Rationale: {proposal.rationale}")

        vote_count = player_vote_count(game_state, self.player_name)
        if vote_count == 0:
            print("You currently hold 0 votes and cannot cast a ballot.")
            return zero_vote(self.player_name)

        allow_abstention = bool(
            game_state.flags.get("allow_abstention", False)
        )
        yes_votes = 0
        no_votes = 0
        abstain_votes = 0
        vote_value: Literal["YES", "NO", "ABSTAIN"]

        if vote_count == 1:
            while True:
                vote_input = (
                    input("Vote (Y)es, (N)o, or (A)bstain: ").strip().upper()
                )

                if vote_input in ["Y", "YES"]:
                    vote_value = "YES"
                    yes_votes = 1
                    break
                elif vote_input in ["N", "NO"]:
                    vote_value = "NO"
                    no_votes = 1
                    break
                elif vote_input in ["A", "ABSTAIN"]:
                    vote_value = "ABSTAIN"
                    abstain_votes = 1
                    break
                else:
                    print("Invalid choice. Please enter Y, N, or A.")
        else:
            print(f"You hold {vote_count} votes. Cast all of them.")
            print(
                "Enter YES, NO, or ABSTAIN to cast every vote that way, "
                "or enter counts as YES,NO,ABSTAIN (for example 2,1,0)."
            )
            while True:
                raw = input("Ballot: ").strip().upper()
                if raw in ["Y", "YES"]:
                    yes_votes, no_votes, abstain_votes = vote_count, 0, 0
                    vote_value = "YES"
                    break
                if raw in ["N", "NO"]:
                    yes_votes, no_votes, abstain_votes = 0, vote_count, 0
                    vote_value = "NO"
                    break
                if raw in ["A", "ABSTAIN"]:
                    yes_votes, no_votes, abstain_votes = 0, 0, vote_count
                    vote_value = "ABSTAIN"
                    break
                parts = [part.strip() for part in raw.split(",")]
                if len(parts) != 3:
                    print(
                        "Invalid ballot. Use YES/NO/ABSTAIN or "
                        "YES,NO,ABSTAIN counts."
                    )
                    continue
                try:
                    parsed = [int(part) for part in parts]
                except ValueError:
                    print("Counts must be integers.")
                    continue
                if any(count < 0 for count in parsed):
                    print("Counts cannot be negative.")
                    continue
                if sum(parsed) != vote_count:
                    print(
                        f"Counts must sum to {vote_count}, got {sum(parsed)}."
                    )
                    continue
                yes_votes, no_votes, abstain_votes = parsed
                vote_value = primary_vote_choice(
                    yes_votes, no_votes, abstain_votes
                )
                break

        if not allow_abstention and abstain_votes:
            print("ABSTAIN is not permitted; recording NO for those votes.")
            no_votes += abstain_votes
            abstain_votes = 0
            vote_value = primary_vote_choice(
                yes_votes, no_votes, abstain_votes
            )

        # Get optional reason
        reason_input = input("Rationale (optional): ").strip()
        reason: str | None = reason_input if reason_input else None

        return Vote(
            player_name=self.player_name,
            vote=vote_value,
            reason=reason,
            yes_votes=yes_votes,
            no_votes=no_votes,
            abstain_votes=abstain_votes,
        )

    def revise(
        self,
        proposal: Proposal,
        discussions: list[Discussion],
        game_state: GameState,
        rules: list[Rule],
        step_guidance: str | None = None,
    ) -> Proposal | None:
        """
        Allow the human player to revise their proposal based on discussion.

        Displays the original proposal, all discussions, and prompts the user
        to revise, submit as-is, or withdraw.

        Args:
            proposal: The original proposal made by this player.
            discussions: A list of Discussion objects from all players.
            game_state: The current state of the game.
            rules: The current list of all rules.

        Returns:
            The (potentially) revised Proposal object,
            or None if the player chooses to withdraw the proposal.
        """
        print(f"\n--- {self.player_label}'s Turn: Revision Phase ---")
        if step_guidance:
            print(f"Guidance: {step_guidance}")

        # Print original proposal details
        print("\nOriginal Proposal:")
        print(f"  Type: {proposal.type.value}")
        if proposal.target_rule_id:
            print(f"  Target Rule ID: {proposal.target_rule_id}")
        if proposal.new_text:
            print(f"  New Text: {proposal.new_text}")
        if proposal.rationale:
            print(f"  Rationale: {proposal.rationale}")

        # Print all discussions
        print("\n--- Discussions ---")
        for discussion in discussions:
            if discussion.text:
                print(f"{discussion.player_name}: {discussion.text}")
            else:
                print(f"{discussion.player_name}: (Abstained)")

        prompt = "(R)evise, (S)ubmit as-is, or (W)ithdraw: "

        # Handle input
        while True:
            choice = input(prompt).strip().upper()

            if choice in ["W", "WITHDRAW"]:
                print("Proposal withdrawn.")
                return None

            elif choice in ["S", "SUBMIT"]:
                print("Submitting proposal as-is.")
                return proposal

            elif choice in ["R", "REVISE"]:
                # Create a copy of the original proposal
                new_proposal = proposal.model_copy()

                # Prompt for new text (if applicable for this proposal type)
                if proposal.type in [ProposalType.ADD, ProposalType.AMEND]:
                    new_text_input = input(
                        f"New text for the rule (current: "
                        f"'{proposal.new_text}'): "
                    ).strip()
                    if new_text_input:
                        new_proposal.new_text = new_text_input
                    else:
                        print("Keeping original new_text.")

                # Prompt for new rationale
                rationale_input = input(
                    f"New rationale (current: '{proposal.rationale}'): "
                ).strip()
                if rationale_input:
                    new_proposal.rationale = rationale_input
                else:
                    print("Keeping original rationale.")

                print("Proposal revised.")
                return new_proposal

            else:
                print("Invalid choice. Please enter R, S, or W.")
