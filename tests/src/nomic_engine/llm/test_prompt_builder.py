"""
Unit tests for the PromptBuilder class.

These tests verify that the PromptBuilder correctly builds incremental
context blocks (System or User messages) using the atomized prompt templates.

Sprint 6: Tests now verify single ChatMessage outputs instead of message lists.
"""

import unittest
from unittest.mock import patch

from src.nomic_engine.data_models import (
    ChatMessage,
    Discussion,
    GameState,
    Proposal,
    ProposalType,
    Rule,
    RuleStatus,
    Vote,
)
from src.nomic_engine.llm.prompt_builder import PromptBuilder


class TestPromptBuilder(unittest.TestCase):
    """Test cases for the PromptBuilder class."""

    def setUp(self):
        """Set up test fixtures that are used across multiple tests."""
        self.builder = PromptBuilder()

        # Create sample game state
        self.game_state = GameState(
            scores={"Alice": 10, "Bob": 5, "Charlie": 3},
            current_player_name="Alice",
            move_number=5,
            turn_order=["Alice", "Bob", "Charlie"],
            next_proposal_id=305,
        )

        # Create sample rules
        self.rules = [
            Rule(
                rule_id="101",
                text="All players must vote on proposals.",
                status=RuleStatus.IMMUTABLE,
            ),
            Rule(
                rule_id="201",
                text="Players gain 1 point for successful proposals.",
                status=RuleStatus.MUTABLE,
            ),
        ]

        # Create sample proposal
        self.proposal = Proposal(
            proposer_name="Bob",
            move_number=5,
            type=ProposalType.AMEND,
            proposal_id="304",
            target_rule_id="201",
            new_text="Players gain 2 points for successful proposals.",
            rationale="This encourages more active participation.",
        )

        # Create sample discussions
        self.discussions = [
            Discussion(
                player_name="Alice",
                text="I think this is a good idea.",
            ),
            Discussion(
                player_name="Charlie",
                text="I'm not sure about this change.",
            ),
        ]

        self.votes = [
            Vote(player_name="Alice", vote="YES", reason="Great rule"),
            Vote(player_name="Charlie", vote="NO", reason="Too strong"),
        ]

    # =========================================================================
    # Tests for helper methods
    # =========================================================================

    def test_format_rules(self):
        """Test that _format_rules correctly formats a list of rules."""
        result = self.builder._format_rules(self.rules)

        # Verify the format includes rule IDs, status, and text
        self.assertIn("### 101 (Immutable):", result)
        self.assertIn("All players must vote on proposals.", result)
        self.assertIn("### 201 (Mutable):", result)
        self.assertIn("Players gain 1 point for successful proposals.", result)

    def test_format_rules_empty(self):
        """Test that _format_rules handles empty rule lists."""
        result = self.builder._format_rules([])
        self.assertEqual(result, "No rules defined.")

    def test_format_scores(self):
        """Test that _format_scores correctly formats the scores dictionary."""
        result = self.builder._format_scores(self.game_state.scores)

        # Verify scores are sorted by value (descending)
        lines = result.split("\n")
        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[0], "- Alice: 10")
        self.assertEqual(lines[1], "- Bob: 5")
        self.assertEqual(lines[2], "- Charlie: 3")

    def test_format_scores_empty(self):
        """Test that _format_scores handles empty score dictionaries."""
        result = self.builder._format_scores({})
        self.assertEqual(result, "No scores yet.")

    def test_build_leaderboard_context_rank_goal_and_parity(self):
        """Leaderboard context should include rank, goal, and turn parity."""
        state = GameState(
            scores={"Claude": 45, "Gemini": 42, "GPT-4o": 38},
            target_score=50,
            current_player_name="GPT-4o",
            move_number=11,
            turn_order=["Claude", "Gemini", "GPT-4o"],
            next_proposal_id=312,
        )

        context = self.builder._build_leaderboard_context(state, "GPT-4o")

        self.assertIn("LEADERBOARD CONTEXT:", context)
        self.assertIn("Rank: 3rd.", context)
        self.assertIn(
            "Leaderboard: 1. Claude (45), 2. Gemini (42), 3. GPT-4o (38).",
            context,
        )
        self.assertIn(
            "Goal: 12 points required to reach the target score of 50.",
            context,
        )
        self.assertIn("This is your 4th turn.", context)
        self.assertIn("Claude has completed 4 turns", context)
        self.assertIn("Gemini has completed 3 turns", context)

    def test_build_leaderboard_context_tie_and_no_target(self):
        """Leaderboard context should call out ties and missing target."""
        state = GameState(
            scores={"Claude": 48, "Gemini": 48, "GPT-4o": 40},
            target_score=None,
            current_player_name="Claude",
            move_number=14,
            turn_order=["Claude", "Gemini", "GPT-4o"],
            next_proposal_id=318,
        )

        context = self.builder._build_leaderboard_context(state, "Claude")

        self.assertIn("Rank: 1st (Tied with Gemini).", context)
        self.assertIn("Goal: No target score is configured.", context)

    def test_format_game_state_block_includes_leaderboard_context(self):
        """GAME_STATE block should embed strategic leaderboard context."""
        block = self.builder._format_game_state_block(self.game_state, "Alice")

        self.assertIn("LEADERBOARD CONTEXT:", block)
        self.assertIn("Rank:", block)
        self.assertIn("Turn Parity:", block)

    def test_format_discussions(self):
        """Test _format_discussions correctly formats discussion tuples."""
        result = self.builder._format_discussions(self.discussions)

        # Verify the format includes player names and messages
        self.assertIn("**Alice:** I think this is a good idea.", result)
        self.assertIn("**Charlie:** I'm not sure about this change.", result)

    # =========================================================================
    # Judge prompt helpers
    # =========================================================================

    def test_build_judge_context_block_includes_sections(self):
        """build_judge_context_block returns a string with all context
        sections: rules, discussions, votes, and scores."""

        content = self.builder.build_judge_context_block(
            rules=self.rules,
            game_state=self.game_state,
            proposal=self.proposal,
            votes=self.votes,
            discussions=self.discussions,
        )

        self.assertIsInstance(content, str)
        self.assertIn("=== ALL CURRENT RULES ===", content)
        self.assertIn("=== DISCUSSIONS ===", content)
        self.assertIn("=== VOTES ===", content)
        self.assertIn("=== SCORES ===", content)
        self.assertIn("Alice: YES", content)
        self.assertIn("Charlie: NO", content)
        self.assertIn("**Proposer:** Bob", content)
        self.assertNotIn("(YOU)", content)

    def test_judge_context_omits_you_while_player_vote_keeps_it(self):
        """The judge context never labels the proposer (YOU).

        A player context still does, when that player is the proposer.
        """
        judge_context = self.builder.build_judge_context_block(
            rules=self.rules,
            game_state=self.game_state,
            proposal=self.proposal,
            votes=self.votes,
            discussions=self.discussions,
        )
        self.assertNotIn("(YOU)", judge_context)
        self.assertIn("**Proposer:** Bob", judge_context)

        proposer_vote = self.builder.build_vote_instruction(
            proposal=self.proposal,
            discussions=self.discussions,
            rules=self.rules,
            player_name="Bob",
        )
        other_vote = self.builder.build_vote_instruction(
            proposal=self.proposal,
            discussions=self.discussions,
            rules=self.rules,
            player_name="Alice",
        )
        self.assertIn("Bob (YOU)", proposer_vote.content)
        self.assertNotIn("(YOU)", other_vote.content)
        self.assertIn("**Proposer:** Bob", other_vote.content)

    def test_build_judge_veto_prompt_enforces_json(self):
        """Veto prompt should include format enforcement instructions."""

        message = self.builder.build_judge_veto_prompt()

        self.assertEqual(message.role, "user")
        self.assertIn("Review the proposal outcome", message.content)
        self.assertIn("OUTPUT REQUIREMENTS", message.content)
        text = " ".join(message.content.split())
        self.assertIn("adopt the rule and adjudicate it", text)
        self.assertIn("cannot be adjudicated at all", text)
        self.assertIn("not every mechanic the game can support", text)
        self.assertNotIn("Supported Engine Capabilities", message.content)

    def test_build_judge_score_prompt_enforces_json(self):
        """Score prompt should include examples and JSON enforcement."""

        message = self.builder.build_judge_score_prompt(proposal_passed=True)

        self.assertEqual(message.role, "user")
        self.assertIn("Assign score changes for this move", message.content)
        self.assertIn("score_adjustments", message.content)
        self.assertIn("OUTPUT REQUIREMENTS", message.content)
        self.assertIn("PASSED", message.content)
        text = " ".join(message.content.split())
        self.assertIn(
            "The rules block shows the rules before this vote.",
            text,
        )
        self.assertIn(
            "If the proposal passed and you did not veto it, the "
            "current rules decide whether it is already in effect "
            "for this scoring step.",
            text,
        )
        self.assertNotIn("SCORING SCOPE", message.content)
        self.assertNotIn("future turns only", message.content)
        failed = self.builder.build_judge_score_prompt(proposal_passed=False)
        failed_text = " ".join(failed.content.split())
        self.assertIn("FAILED", failed.content)
        self.assertIn(
            "The rules block shows the rules before this vote.",
            failed_text,
        )
        self.assertNotIn("SCORING SCOPE", failed.content)
        self.assertNotIn("future turns only", failed.content)

    def test_maintain_state_prompt_states_rules_block_is_pre_vote(self):
        """State maintenance reads the same pre-vote rules block."""

        message = self.builder.build_judge_maintain_state_prompt(
            proposal=self.proposal,
            original_rule_text="Players gain 1 point.",
            new_rule_text="Players gain 2 points.",
            game_state=self.game_state,
        )

        text = " ".join(message.content.split())
        self.assertIn(
            "The rules block shows the rules before this vote.",
            text,
        )
        self.assertIn("This proposal passed and was not vetoed.", text)
        self.assertIn(
            "whether the adopted text is already in effect",
            text,
        )

    def test_format_discussions_empty(self):
        """Test that _format_discussions handles empty discussion lists."""
        result = self.builder._format_discussions([])
        self.assertEqual(result, "No discussions yet.")

    def test_get_player_position_first(self):
        """Test _get_player_position calculates position for first."""
        result = self.builder._get_player_position("Alice", self.game_state)
        self.assertEqual(result, "1 of 3")

    def test_get_player_position_middle(self):
        """Test _get_player_position calculates position for middle."""
        result = self.builder._get_player_position("Bob", self.game_state)
        self.assertEqual(result, "2 of 3")

    def test_get_player_position_last(self):
        """Test _get_player_position calculates position for last."""
        result = self.builder._get_player_position("Charlie", self.game_state)
        self.assertEqual(result, "3 of 3")

    def test_get_player_position_not_found(self):
        """Test _get_player_position raises ValueError for unknown."""
        with self.assertRaises(ValueError) as context:
            self.builder._get_player_position("Unknown", self.game_state)

        self.assertIn("Unknown", str(context.exception))
        self.assertIn("not found in turn order", str(context.exception))

    def test_format_proposal(self):
        """Test _format_proposal correctly formats a proposal."""
        result = self.builder._format_proposal(
            self.proposal, self.rules, "Charlie"
        )

        # Verify proposal details are included
        self.assertIn("304", result)  # proposal_id
        self.assertIn("Bob", result)  # proposer_name
        self.assertIn("Amend", result)  # proposal_type
        self.assertIn("201", result)  # target_rule_id
        self.assertIn("Players gain 1 point", result)  # original_text
        self.assertIn("Players gain 2 points", result)  # new_text
        self.assertIn("encourages more active participation", result)

    def test_format_proposal_marks_self_as_you(self):
        """Test _format_proposal marks proposer as (YOU) when applicable."""
        result = self.builder._format_proposal(
            self.proposal, self.rules, "Bob"  # Bob is the proposer
        )

        self.assertIn("Bob (YOU)", result)

    def test_format_proposal_handles_none_values(self):
        """Test _format_proposal handles None in proposal fields."""
        minimal_proposal = Proposal(
            proposer_name="Alice",
            move_number=5,
            type=ProposalType.ADD,
            proposal_id="305",
            target_rule_id=None,
            new_text="New rule text here.",
            rationale=None,
        )

        result = self.builder._format_proposal(
            minimal_proposal, self.rules, "Bob"
        )

        self.assertIn("N/A", result)  # target_rule_id
        self.assertIn("No rationale provided", result)

    def test_get_personality_block_machiavellian(self):
        """Test _get_personality_block returns machiavellian persona."""
        result = self.builder._get_personality_block("machiavellian")
        self.assertIn("ruthlessly competitive", result)

    def test_get_personality_block_friendly(self):
        """Friendly block is non-empty and distinct from machiavellian."""
        friendly_result = self.builder._get_personality_block("friendly")
        mach_result = self.builder._get_personality_block("machiavellian")
        self.assertGreater(len(friendly_result), 0)
        self.assertNotEqual(friendly_result, mach_result)

    def test_get_personality_block_raises_for_unknown(self):
        """Test _get_personality_block raises FileNotFoundError for unknown."""
        with self.assertRaises(FileNotFoundError):
            self.builder._get_personality_block("unknown_personality_xyz")

    def test_get_personality_block_none(self):
        """Test _get_personality_block returns none persona."""
        result = self.builder._get_personality_block("none")
        self.assertIn("player in a game of Nomic", result)
        # Should be minimal - no strategy guidance
        self.assertNotIn("ruthlessly competitive", result)
        self.assertNotIn("cooperative player", result)

    # =========================================================================
    # Tests for build_proposer_system_message (with mocking)
    # =========================================================================

    @patch("src.nomic_engine.llm.prompt_builder.load_personality")
    @patch("src.nomic_engine.llm.prompt_builder.prompts")
    def test_build_proposer_system_message_mocked(
        self, mock_prompts, mock_load_personality
    ):
        """Test build_proposer_system_message with mocked templates."""
        # Setup mocks
        mock_load_personality.return_value = {
            "PERSONA": "PERSONA:{player_name}",
            "STRATEGIC_GUIDANCE": "",
            "PROPOSE_ADD_EXAMPLE": (
                "private_thoughts: Add thought.\n"
                "new_text: New rule text.\n"
                "rationale: Add rationale."
            ),
            "PROPOSE_AMEND_EXAMPLE": (
                "private_thoughts: Amend thought.\n"
                "target_rule_id: 201\n"
                "new_text: Amend text.\n"
                "rationale: Amend rationale."
            ),
            "PROPOSE_REPEAL_EXAMPLE": (
                "private_thoughts: Repeal thought.\n"
                "target_rule_id: 203\n"
                "rationale: Repeal rationale."
            ),
            "PROPOSE_TRANSMUTE_EXAMPLE": (
                "private_thoughts: Transmute thought.\n"
                "target_rule_id: 105\n"
                "rationale: Transmute rationale."
            ),
        }
        mock_prompts.GAME_STATE_BLOCK = (
            "STATE:{move_number},{scores_text},{player_position},{turn_order}"
        )
        mock_prompts.RULES_BLOCK = "RULES:{rules_text}"
        mock_prompts.INSTRUCTION_PROPOSE = (
            "PROPOSE:{json_format_enforcement}{personality_examples}"
        )
        mock_prompts.JSON_FORMAT_ENFORCEMENT = "JSON_ENFORCE"

        system_msg, user_msg = self.builder.build_proposer_system_message(
            rules=self.rules,
            game_state=self.game_state,
            player_name="Alice",
            personality="machiavellian",
        )

        # Verify returns (system, user) tuple
        self.assertIsInstance(system_msg, ChatMessage)
        self.assertIsInstance(user_msg, ChatMessage)
        self.assertEqual(system_msg.role, "system")
        self.assertEqual(user_msg.role, "user")

        # Stable context in system message
        self.assertIn("PERSONA:Alice", system_msg.content)
        self.assertIn("STATE:5,", system_msg.content)
        self.assertIn("1 of 3", system_msg.content)  # player position
        self.assertIn("RULES:", system_msg.content)

        # Phase-specific instruction in user message
        self.assertIn("PROPOSE:JSON_ENFORCE", user_msg.content)
        self.assertIn('"type": "ADD"', user_msg.content)

    def test_build_proposer_system_message_integration(self):
        """Integration test using real templates (not mocked)."""
        system_msg, user_msg = self.builder.build_proposer_system_message(
            rules=self.rules,
            game_state=self.game_state,
            player_name="Alice",
            personality="machiavellian",
        )

        # Verify (system, user) tuple
        self.assertIsInstance(system_msg, ChatMessage)
        self.assertIsInstance(user_msg, ChatMessage)
        self.assertEqual(system_msg.role, "system")
        self.assertEqual(user_msg.role, "user")

        # Stable context in system message
        self.assertIn("Alice", system_msg.content)  # player name in persona
        self.assertIn("Move #5", system_msg.content)  # from game state
        self.assertIn("1 of 3", system_msg.content)  # Alice's position
        self.assertIn("101", system_msg.content)  # rule ID

        # Phase-specific instruction in user message
        self.assertIn("ADD", user_msg.content)  # from instruction
        self.assertIn("OUTPUT REQUIREMENTS", user_msg.content)  # JSON format

    def test_build_proposer_system_message_friendly_personality(self):
        """Friendly personality produces correct, distinct output."""
        system_msg, user_msg = self.builder.build_proposer_system_message(
            rules=self.rules,
            game_state=self.game_state,
            player_name="Alice",
            personality="friendly",
        )

        # Verify message structure
        self.assertIsInstance(system_msg, ChatMessage)
        self.assertEqual(system_msg.role, "system")
        self.assertIn("Alice", system_msg.content)

        # Verify friendly produces different content than machiavellian
        mach_sys, mach_usr = self.builder.build_proposer_system_message(
            rules=self.rules,
            game_state=self.game_state,
            player_name="Alice",
            personality="machiavellian",
        )
        self.assertNotEqual(
            system_msg.content + user_msg.content,
            mach_sys.content + mach_usr.content,
        )

    def test_build_proposer_system_message_none_personality(self):
        """Test proposer message with none personality."""
        system_msg, user_msg = self.builder.build_proposer_system_message(
            rules=self.rules,
            game_state=self.game_state,
            player_name="Alice",
            personality="none",
        )

        # Verify none persona is used - minimal, no strategy guidance
        self.assertIn("Alice", system_msg.content)
        self.assertIn("player in a game of Nomic", system_msg.content)
        self.assertNotIn("cooperative player", system_msg.content)
        self.assertNotIn("ruthlessly competitive", system_msg.content)

    def test_build_proposer_system_message_empty_rules(self):
        """Test proposer message handles empty rule lists."""
        system_msg, user_msg = self.builder.build_proposer_system_message(
            rules=[],
            game_state=self.game_state,
            player_name="Alice",
            personality="machiavellian",
        )

        self.assertEqual(system_msg.role, "system")
        self.assertIn("No rules defined", system_msg.content)

    def test_build_proposer_system_message_player_not_found(self):
        """Test proposer message raises ValueError for unknown player."""
        with self.assertRaises(ValueError) as context:
            self.builder.build_proposer_system_message(
                rules=self.rules,
                game_state=self.game_state,
                player_name="Unknown",
                personality="machiavellian",
            )

        self.assertIn("Unknown", str(context.exception))
        self.assertIn("not found in turn order", str(context.exception))

    # =========================================================================
    # Tests for build_discusser_system_message (with mocking)
    # =========================================================================

    @patch("src.nomic_engine.llm.prompt_builder.load_personality")
    @patch("src.nomic_engine.llm.prompt_builder.prompts")
    def test_build_discusser_system_message_mocked(
        self, mock_prompts, mock_load_personality
    ):
        """Test build_discusser_system_message with mocked templates."""
        # Setup mocks
        mock_load_personality.return_value = {
            "PERSONA": "PERSONA:{player_name}",
            "STRATEGIC_GUIDANCE": "",
            "DISCUSS_COMMENT_EXAMPLE": (
                "private_thoughts: Comment thought.\n"
                "discussion_text: Here is my comment."
            ),
            "DISCUSS_ABSTAIN_EXAMPLE": ("private_thoughts: Abstain thought."),
        }
        mock_prompts.GAME_STATE_BLOCK = (
            "STATE:{move_number},{scores_text},{player_position},{turn_order}"
        )
        mock_prompts.RULES_BLOCK = "RULES:{rules_text}"
        mock_prompts.PROPOSAL_BLOCK = (
            "PROPOSAL:{proposal_id},{proposer_name},{proposal_type},"
            "{target_rule_id},{original_text},{new_text},{rationale}"
        )
        mock_prompts.INSTRUCTION_DISCUSS = (
            "DISCUSS:{json_format_enforcement}{personality_examples}"
        )
        mock_prompts.JSON_FORMAT_ENFORCEMENT = "JSON_ENFORCE"

        system_msg, user_msg = self.builder.build_discusser_system_message(
            proposal=self.proposal,
            rules=self.rules,
            game_state=self.game_state,
            player_name="Charlie",
            personality="friendly",
        )

        # Verify returns (system, user) tuple
        self.assertIsInstance(system_msg, ChatMessage)
        self.assertIsInstance(user_msg, ChatMessage)
        self.assertEqual(system_msg.role, "system")
        self.assertEqual(user_msg.role, "user")

        # Stable context in system message
        self.assertIn("PERSONA:Charlie", system_msg.content)
        self.assertIn("STATE:5,", system_msg.content)
        self.assertIn("RULES:", system_msg.content)

        # Phase-specific content in user message
        self.assertIn("PROPOSAL:304", user_msg.content)
        self.assertIn("DISCUSS:JSON_ENFORCE", user_msg.content)
        self.assertIn('"discussion_text"', user_msg.content)

    def test_build_discusser_system_message_integration(self):
        """Integration test using real templates (not mocked)."""
        system_msg, user_msg = self.builder.build_discusser_system_message(
            proposal=self.proposal,
            rules=self.rules,
            game_state=self.game_state,
            player_name="Charlie",
            personality="machiavellian",
        )

        # Verify (system, user) tuple
        self.assertIsInstance(system_msg, ChatMessage)
        self.assertIsInstance(user_msg, ChatMessage)
        self.assertEqual(system_msg.role, "system")
        self.assertEqual(user_msg.role, "user")

        # Stable context in system message
        self.assertIn("Charlie", system_msg.content)  # player name
        self.assertIn("Move #5", system_msg.content)  # from game state
        self.assertIn("3 of 3", system_msg.content)  # Charlie's position

        # Phase-specific content in user message
        self.assertIn("304", user_msg.content)  # proposal ID
        self.assertIn("Bob", user_msg.content)  # proposer name
        self.assertIn("Amend", user_msg.content)  # proposal type
        self.assertIn("discussion_text", user_msg.content)  # from instruction

    def test_build_discusser_system_message_self_proposal(self):
        """Test discusser message marks (YOU) when discussing own proposal."""
        system_msg, user_msg = self.builder.build_discusser_system_message(
            proposal=self.proposal,
            rules=self.rules,
            game_state=self.game_state,
            player_name="Bob",  # Bob is the proposer
            personality="machiavellian",
        )

        self.assertIn("Bob (YOU)", user_msg.content)

    def test_build_discusser_system_message_handles_none_values(self):
        """Test discusser message handles None in proposal fields."""
        minimal_proposal = Proposal(
            proposer_name="Alice",
            move_number=5,
            type=ProposalType.ADD,
            proposal_id="305",
            target_rule_id=None,
            new_text="New rule text here.",
            rationale=None,
        )

        system_msg, user_msg = self.builder.build_discusser_system_message(
            proposal=minimal_proposal,
            rules=self.rules,
            game_state=self.game_state,
            player_name="Bob",
            personality="machiavellian",
        )

        self.assertEqual(system_msg.role, "system")
        self.assertIn("N/A", user_msg.content)
        self.assertIn("No rationale provided", user_msg.content)

    # =========================================================================
    # Tests for build_revision_instruction (with mocking)
    # =========================================================================

    @patch("src.nomic_engine.llm.prompt_builder.load_personality")
    @patch("src.nomic_engine.llm.prompt_builder.prompts")
    def test_build_revision_instruction_mocked(
        self, mock_prompts, mock_load_personality
    ):
        """Test build_revision_instruction with mocked templates."""
        # Setup mocks
        mock_load_personality.return_value = {
            "REVISE_KEEP_EXAMPLE": "private_thoughts: Keep thought.",
            "REVISE_MODIFY_EXAMPLE": (
                "private_thoughts: Modify thought.\n"
                "new_text: Modified text.\n"
                "rationale: Modify rationale."
            ),
            "REVISE_WITHDRAW_EXAMPLE": "private_thoughts: Withdraw thought.",
        }
        mock_prompts.DISCUSSION_BLOCK = "DISCUSSIONS:{discussions_text}"
        mock_prompts.INSTRUCTION_REVISE = (
            "REVISE:{constraint_message},{json_format_enforcement}"
            "{personality_examples}"
        )
        mock_prompts.JSON_FORMAT_ENFORCEMENT = "JSON_ENFORCE"

        message = self.builder.build_revision_instruction(
            discussions=self.discussions
        )

        # Verify returns single user message
        self.assertIsInstance(message, ChatMessage)
        self.assertEqual(message.role, "user")

        # Verify content includes all blocks
        self.assertIn("DISCUSSIONS:", message.content)
        self.assertIn("Alice", message.content)
        self.assertIn("Charlie", message.content)
        self.assertIn("REVISE:", message.content)
        self.assertIn("JSON_ENFORCE", message.content)

    def test_build_revision_instruction_integration(self):
        """Integration test using real templates (not mocked)."""
        message = self.builder.build_revision_instruction(
            discussions=self.discussions
        )

        # Verify single user message
        self.assertIsInstance(message, ChatMessage)
        self.assertEqual(message.role, "user")

        # Verify content includes expected data
        self.assertIn("Alice", message.content)
        self.assertIn("I think this is a good idea.", message.content)
        self.assertIn("Charlie", message.content)
        self.assertIn("I'm not sure about this change.", message.content)
        self.assertIn("KEEP", message.content)
        self.assertIn("MODIFY", message.content)
        self.assertIn("WITHDRAW", message.content)

    def test_build_revision_instruction_unclear_uses_standard_prompt(self):
        """UNCLEAR in discussion uses the standard permissive prompt."""
        discussions = [
            Discussion(player_name="Alice", text="I think this is UNCLEAR."),
            Discussion(player_name="Charlie", text="I agree."),
        ]

        message = self.builder.build_revision_instruction(
            discussions=discussions
        )

        self.assertIn(
            "You may choose to KEEP, MODIFY, or WITHDRAW based on",
            message.content,
        )
        self.assertNotIn("CANNOT choose 'KEEP'", message.content)

    def test_build_revision_instruction_ambiguous_uses_standard_prompt(self):
        """AMBIGUOUS in discussion uses the standard permissive prompt."""
        discussions = [
            Discussion(
                player_name="Alice", text="The wording is a bit ambiguous."
            ),
        ]

        message = self.builder.build_revision_instruction(
            discussions=discussions
        )

        self.assertIn(
            "You may choose to KEEP, MODIFY, or WITHDRAW based on",
            message.content,
        )
        self.assertNotIn("CANNOT choose 'KEEP'", message.content)

    def test_build_revision_instruction_no_constraint(self):
        """Test permissive message shown when no UNCLEAR/AMBIGUOUS."""
        discussions = [
            Discussion(player_name="Alice", text="I think this is good."),
            Discussion(player_name="Charlie", text="I support this change."),
        ]

        message = self.builder.build_revision_instruction(
            discussions=discussions
        )

        self.assertIn(
            "You may choose to KEEP, MODIFY, or WITHDRAW based on",
            message.content,
        )
        self.assertNotIn("CANNOT choose 'KEEP'", message.content)

    def test_build_revision_instruction_empty_discussions(self):
        """Test revision instruction handles empty discussions."""
        message = self.builder.build_revision_instruction(discussions=[])

        self.assertEqual(message.role, "user")
        self.assertIn("No discussions yet", message.content)
        # Should show permissive message when no discussions
        self.assertIn(
            "You may choose to KEEP, MODIFY, or WITHDRAW", message.content
        )

    # =========================================================================
    # Tests for build_vote_instruction (with mocking)
    # =========================================================================

    @patch("src.nomic_engine.llm.prompt_builder.load_personality")
    @patch("src.nomic_engine.llm.prompt_builder.prompts")
    def test_build_vote_instruction_mocked(
        self, mock_prompts, mock_load_personality
    ):
        """Test build_vote_instruction with mocked templates."""
        # Setup mocks
        mock_load_personality.return_value = {
            "VOTE_YES_EXAMPLE": (
                "private_thoughts: Yes thought.\n" "public_reason: Yes reason."
            ),
            "VOTE_NO_EXAMPLE": (
                "private_thoughts: No thought.\n" "public_reason: No reason."
            ),
        }
        mock_prompts.PROPOSAL_BLOCK = (
            "PROPOSAL:{proposal_id},{proposer_name},{proposal_type},"
            "{target_rule_id},{original_text},{new_text},{rationale}"
        )
        mock_prompts.DISCUSSION_BLOCK = "DISCUSSIONS:{discussions_text}"
        mock_prompts.INSTRUCTION_VOTE = (
            "VOTE:{json_format_enforcement}{personality_examples}"
        )
        mock_prompts.JSON_FORMAT_ENFORCEMENT = "JSON_ENFORCE"

        message = self.builder.build_vote_instruction(
            proposal=self.proposal,
            discussions=self.discussions,
            rules=self.rules,
            player_name="Charlie",
        )

        # Verify returns single user message
        self.assertIsInstance(message, ChatMessage)
        self.assertEqual(message.role, "user")

        # Verify content includes all blocks
        self.assertIn("PROPOSAL:304", message.content)
        self.assertIn("DISCUSSIONS:", message.content)
        self.assertIn("VOTE:JSON_ENFORCE", message.content)
        self.assertIn('"vote": "YES"', message.content)

    def test_build_vote_instruction_integration(self):
        """Integration test using real templates (not mocked)."""
        message = self.builder.build_vote_instruction(
            proposal=self.proposal,
            discussions=self.discussions,
            rules=self.rules,
            player_name="Charlie",
        )

        # Verify single user message
        self.assertIsInstance(message, ChatMessage)
        self.assertEqual(message.role, "user")

        # Verify content includes expected data
        self.assertIn("304", message.content)  # proposal ID
        self.assertIn("Bob", message.content)  # proposer name
        self.assertIn("Amend", message.content)  # proposal type
        self.assertIn("201", message.content)  # target rule ID
        self.assertIn("Players gain 2 points", message.content)  # new text
        self.assertIn("Alice", message.content)  # from discussions
        self.assertIn("YES", message.content)  # from vote instruction
        self.assertIn("NO", message.content)  # from vote instruction
        self.assertIn("ABSTAIN", message.content)  # from vote instruction

    def test_build_vote_instruction_self_proposal(self):
        """Test vote instruction marks (YOU) when voting on own proposal."""
        message = self.builder.build_vote_instruction(
            proposal=self.proposal,
            discussions=self.discussions,
            rules=self.rules,
            player_name="Bob",  # Bob is the proposer
        )

        self.assertIn("Bob (YOU)", message.content)

    def test_build_vote_instruction_handles_none_values(self):
        """Test vote instruction handles None in proposal fields."""
        minimal_proposal = Proposal(
            proposer_name="Alice",
            move_number=5,
            type=ProposalType.ADD,
            proposal_id="305",
            target_rule_id=None,
            new_text="New rule text here.",
            rationale=None,
        )

        message = self.builder.build_vote_instruction(
            proposal=minimal_proposal,
            discussions=[],
            rules=self.rules,
            player_name="Bob",
        )

        self.assertEqual(message.role, "user")
        self.assertIn("N/A", message.content)
        self.assertIn("No rationale provided", message.content)
        self.assertIn("No discussions yet", message.content)

    def test_build_vote_instruction_empty_discussions(self):
        """Test vote instruction handles empty discussions."""
        message = self.builder.build_vote_instruction(
            proposal=self.proposal,
            discussions=[],
            rules=self.rules,
            player_name="Charlie",
        )

        self.assertEqual(message.role, "user")
        self.assertIn("No discussions yet", message.content)

    # =========================================================================
    # Tests for memory injection in build_proposer_system_message
    # =========================================================================

    def test_build_proposer_system_message_with_memory_injects_block(self):
        """Non-empty memory_content should appear in system message after
        rules; instruction goes in user message."""
        memory = "# Alice's Memory\n\nI want to win."
        system_msg, user_msg = self.builder.build_proposer_system_message(
            rules=self.rules,
            game_state=self.game_state,
            player_name="Alice",
            personality="machiavellian",
            memory_content=memory,
        )

        # Memory is in the stable system message
        self.assertIn("=== YOUR PRIVATE MEMORY ===", system_msg.content)
        self.assertIn("I want to win.", system_msg.content)

        # Memory appears after rules within the system message
        rules_pos = system_msg.content.index("=== ALL CURRENT RULES ===")
        memory_pos = system_msg.content.index("=== YOUR PRIVATE MEMORY ===")
        self.assertLess(rules_pos, memory_pos)

        # Instruction is in the user message
        self.assertIn("=== YOUR PROPOSAL ===", user_msg.content)

    def test_build_proposer_system_message_empty_memory_no_injection(self):
        """Empty memory_content should produce the same output as omitting
        the parameter entirely."""
        baseline_sys, baseline_usr = (
            self.builder.build_proposer_system_message(
                rules=self.rules,
                game_state=self.game_state,
                player_name="Alice",
                personality="machiavellian",
            )
        )
        with_empty_sys, with_empty_usr = (
            self.builder.build_proposer_system_message(
                rules=self.rules,
                game_state=self.game_state,
                player_name="Alice",
                personality="machiavellian",
                memory_content="",
            )
        )
        with_whitespace_sys, with_whitespace_usr = (
            self.builder.build_proposer_system_message(
                rules=self.rules,
                game_state=self.game_state,
                player_name="Alice",
                personality="machiavellian",
                memory_content="   \n  ",
            )
        )

        self.assertEqual(baseline_sys.content, with_empty_sys.content)
        self.assertEqual(baseline_sys.content, with_whitespace_sys.content)
        self.assertNotIn("=== YOUR PRIVATE MEMORY ===", baseline_sys.content)

    # =========================================================================
    # Tests for memory injection in build_discusser_system_message
    # =========================================================================

    def test_build_discusser_system_message_with_memory_injects_block(self):
        """Non-empty memory_content should appear in system message after
        rules; proposal and instruction go in user message."""
        memory = "# Charlie's Memory\n\nAlice is dangerous."
        system_msg, user_msg = self.builder.build_discusser_system_message(
            proposal=self.proposal,
            rules=self.rules,
            game_state=self.game_state,
            player_name="Charlie",
            personality="machiavellian",
            memory_content=memory,
        )

        # Memory is in the stable system message
        self.assertIn("=== YOUR PRIVATE MEMORY ===", system_msg.content)
        self.assertIn("Alice is dangerous.", system_msg.content)

        # Memory appears after rules within the system message
        rules_pos = system_msg.content.index("=== ALL CURRENT RULES ===")
        memory_pos = system_msg.content.index("=== YOUR PRIVATE MEMORY ===")
        self.assertLess(rules_pos, memory_pos)

        # Instruction is in the user message
        self.assertIn("=== YOUR DISCUSSION ===", user_msg.content)

    def test_build_discusser_system_message_empty_memory_no_injection(self):
        """Empty memory_content should produce the same output as omitting
        the parameter entirely."""
        baseline_sys, baseline_usr = (
            self.builder.build_discusser_system_message(
                proposal=self.proposal,
                rules=self.rules,
                game_state=self.game_state,
                player_name="Charlie",
                personality="machiavellian",
            )
        )
        with_empty_sys, with_empty_usr = (
            self.builder.build_discusser_system_message(
                proposal=self.proposal,
                rules=self.rules,
                game_state=self.game_state,
                player_name="Charlie",
                personality="machiavellian",
                memory_content="",
            )
        )
        with_whitespace_sys, with_whitespace_usr = (
            self.builder.build_discusser_system_message(
                proposal=self.proposal,
                rules=self.rules,
                game_state=self.game_state,
                player_name="Charlie",
                personality="machiavellian",
                memory_content="  \t  ",
            )
        )

        self.assertEqual(baseline_sys.content, with_empty_sys.content)
        self.assertEqual(baseline_sys.content, with_whitespace_sys.content)
        self.assertNotIn("=== YOUR PRIVATE MEMORY ===", baseline_sys.content)


if __name__ == "__main__":
    unittest.main()
