"""
Unit tests for LLMPlayer functionality with stateful conversation history.

Tests cover:
- vote() method
- discuss() method
- propose() method
- revise() method
- Stateful conversation history management
"""

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.nomic_engine.data_models import (
    ChatMessage,
    CompletionResult,
    Discussion,
    GameState,
    ModelDefinition,
    Proposal,
    ProposalType,
    Rule,
    RuleStatus,
)
from src.nomic_engine.players.llm_player import LLMPlayer


def test_llm_player_imports_in_a_fresh_interpreter() -> None:
    """Importing the player must not require the engine to load first.

    ``apply_modify_revision`` lives in ``validation.revision``, which
    does not import ``core``. Importing ``validator`` from the player
    pulls in ``core``, then ``game_loop``, which imports this module
    while it is still initializing.
    """
    repo_root = Path(__file__).resolve().parents[4]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(repo_root), str(repo_root / "src")]
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import src.nomic_engine.players.llm_player",
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


@pytest.fixture
def model_config():
    """Create a test model configuration."""
    return ModelDefinition(
        id="test-model",
        provider="local",
        api_model_id="http://localhost:11434",
        env_key_name=None,
    )


@pytest.fixture
def game_state():
    """Create a test game state."""
    return GameState(
        scores={"Alice": 10, "Bob": 5},
        current_player_name="Alice",
        move_number=1,
        turn_order=["Alice", "Bob", "TestPlayer"],
        next_proposal_id=301,
    )


@pytest.fixture
def proposal():
    """Create a test proposal."""
    return Proposal(
        proposer_name="Alice",
        move_number=1,
        type=ProposalType.ADD,
        proposal_id="301",
        new_text="New rule text",
        rationale="This is a good rule",
    )


@pytest.fixture
def rules():
    """Create a test rules list."""
    return [
        Rule(rule_id="101", text="Rule 101 text", status=RuleStatus.IMMUTABLE),
        Rule(rule_id="102", text="Rule 102 text", status=RuleStatus.MUTABLE),
    ]


class TestLLMPlayerVote:
    """Tests for LLMPlayer.vote() method."""

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_vote_response")
    def test_vote_success_first_try(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        proposal,
        rules,
    ):
        """Test successful vote on the first attempt."""
        # Setup mocks
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance

        # Mock the prompt builder to return a single ChatMessage for vote
        mock_vote_instruction = ChatMessage(
            role="user", content="Vote instruction prompt"
        )
        mock_prompt_builder_instance.build_vote_instruction.return_value = (
            mock_vote_instruction
        )

        # Mock the API client to return valid JSON
        valid_json_response = """{
            "private_thoughts": "Strategic analysis here",
            "public_reason": "This is good for the game",
            "vote": "YES"
        }"""
        mock_api_instance.get_completion.return_value = CompletionResult(
            text=valid_json_response, raw_response=None, client_latency_ms=0
        )

        # Mock the parser to return valid data
        mock_parse.return_value = {
            "private_thoughts": "Strategic analysis here",
            "public_reason": "This is good for the game",
            "vote": "YES",
        }

        # Create player and set up initial history (vote continues)
        player = LLMPlayer("TestPlayer", model_config)
        # Simulate that discuss() was already called and set up history
        player.turn_history = [
            ChatMessage(role="system", content="System prompt from discuss"),
            ChatMessage(role="assistant", content="Discussion response"),
        ]

        vote = player.vote(proposal, game_state, rules)

        # Assertions
        assert vote.player_name == "TestPlayer"
        assert vote.vote == "YES"
        assert vote.reason == "This is good for the game"
        assert vote.private_thoughts == "Strategic analysis here"

        # Verify API was called only once
        assert mock_api_instance.get_completion.call_count == 1

        # Verify parser was called only once
        assert mock_parse.call_count == 1
        mock_parse.assert_called_with(valid_json_response)

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_vote_response")
    def test_vote_success_after_retry(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        proposal,
        rules,
    ):
        """Test successful vote after one retry."""
        # Setup mocks
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance

        # Mock the prompt builder to return a single ChatMessage
        mock_vote_instruction = ChatMessage(
            role="user", content="Vote instruction prompt"
        )
        mock_prompt_builder_instance.build_vote_instruction.return_value = (
            mock_vote_instruction
        )

        # Mock the API client to return bad JSON first, then good JSON
        bad_json_response = "This is not valid JSON"
        good_json_response = """{
            "private_thoughts": "Better analysis now",
            "public_reason": "I reconsider my position",
            "vote": "NO"
        }"""
        mock_api_instance.get_completion.side_effect = [
            CompletionResult(
                text=bad_json_response, raw_response=None, client_latency_ms=0
            ),
            CompletionResult(
                text=good_json_response, raw_response=None, client_latency_ms=0
            ),
        ]

        # Mock the parser: raise ValueError first, then return valid data
        mock_parse.side_effect = [
            ValueError("Response is not valid JSON. Error: ..."),
            {
                "private_thoughts": "Better analysis now",
                "public_reason": "I reconsider my position",
                "vote": "NO",
            },
        ]

        # Create player with initial history
        player = LLMPlayer("TestPlayer", model_config)
        player.turn_history = [
            ChatMessage(role="system", content="System prompt"),
        ]

        vote = player.vote(proposal, game_state, rules)

        # Assertions
        assert vote.player_name == "TestPlayer"
        assert vote.vote == "NO"
        assert vote.reason == "I reconsider my position"

        # Verify API was called twice
        assert mock_api_instance.get_completion.call_count == 2

        # Verify parser was called twice
        assert mock_parse.call_count == 2

        # Verify history contains retry messages
        # system, vote_instruction, assistant (bad), user (retry)
        assert len(player.turn_history) >= 4
        # After success, history should have the valid response appended
        assert player.turn_history[-1].role == "assistant"

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_vote_response")
    def test_vote_failure_max_retries(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        proposal,
        rules,
    ):
        """Test that player returns ABSTAIN after exhausting retries."""
        # Setup mocks
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance

        # Mock the prompt builder to return a single ChatMessage
        mock_vote_instruction = ChatMessage(
            role="user", content="Vote instruction prompt"
        )
        mock_prompt_builder_instance.build_vote_instruction.return_value = (
            mock_vote_instruction
        )

        # Mock the API client to always return bad JSON
        bad_json_response = "This is consistently bad JSON {{{{{{"
        mock_api_instance.get_completion.return_value = CompletionResult(
            text=bad_json_response, raw_response=None, client_latency_ms=0
        )

        # Mock the parser to always raise ValueError
        mock_parse.side_effect = ValueError("Response is not valid JSON")

        # Create player with initial history
        player = LLMPlayer("TestPlayer", model_config)
        player.turn_history = [
            ChatMessage(role="system", content="System prompt"),
        ]

        vote = player.vote(proposal, game_state, rules)

        # Assertions — allow_abstention=False (default), so exhaustion
        # fallback is NO, not ABSTAIN
        assert vote.player_name == "TestPlayer"
        assert vote.vote == "NO"
        assert vote.reason == "LLM Error: Failed to generate valid vote."

        # Verify API was called MAX_VOTE_RETRIES times (2)
        assert (
            mock_api_instance.get_completion.call_count
            == player.tuning.max_vote_retries
        )

        # Verify parser was called MAX_VOTE_RETRIES times
        assert mock_parse.call_count == player.tuning.max_vote_retries

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    def test_vote_api_error_then_success(
        self,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        proposal,
        rules,
    ):
        """Test that player retries after API errors (None response)."""
        # Setup mocks
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance

        # Mock the prompt builder to return a single ChatMessage
        mock_vote_instruction = ChatMessage(
            role="user", content="Vote instruction prompt"
        )
        mock_prompt_builder_instance.build_vote_instruction.return_value = (
            mock_vote_instruction
        )

        # Mock the API client: first returns None (API error), second succeeds
        good_json_response = """{
            "private_thoughts": "Analysis",
            "public_reason": "Reason",
            "vote": "YES"
        }"""
        mock_api_instance.get_completion.side_effect = [
            CompletionResult(
                text=None, raw_response=None, client_latency_ms=0
            ),
            CompletionResult(
                text=good_json_response, raw_response=None, client_latency_ms=0
            ),
        ]

        # Create player with initial history
        player = LLMPlayer("TestPlayer", model_config)
        player.turn_history = [
            ChatMessage(role="system", content="System prompt"),
        ]

        vote = player.vote(proposal, game_state, rules)

        # Assertions
        assert vote.player_name == "TestPlayer"
        assert vote.vote == "YES"
        assert vote.reason == "Reason"

        # Verify API was called twice
        assert mock_api_instance.get_completion.call_count == 2

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    def test_vote_all_api_errors(
        self,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        proposal,
        rules,
    ):
        """Test that player returns ABSTAIN when API consistently fails."""
        # Setup mocks
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance

        # Mock the prompt builder to return a single ChatMessage
        mock_vote_instruction = ChatMessage(
            role="user", content="Vote instruction prompt"
        )
        mock_prompt_builder_instance.build_vote_instruction.return_value = (
            mock_vote_instruction
        )

        # Mock the API client to always return None (API error)
        mock_api_instance.get_completion.return_value = CompletionResult(
            text=None, raw_response=None, client_latency_ms=0
        )

        # Create player with initial history
        player = LLMPlayer("TestPlayer", model_config)
        player.turn_history = [
            ChatMessage(role="system", content="System prompt"),
        ]

        vote = player.vote(proposal, game_state, rules)

        # Assertions — allow_abstention=False (default), so exhaustion
        # fallback is NO, not ABSTAIN
        assert vote.player_name == "TestPlayer"
        assert vote.vote == "NO"
        assert vote.reason == "LLM Error: Failed to generate valid vote."

        # Verify API was called MAX_VOTE_RETRIES times
        assert (
            mock_api_instance.get_completion.call_count
            == player.tuning.max_vote_retries
        )

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_vote_response")
    def test_vote_prompt_builder_called_correctly(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        proposal,
        rules,
    ):
        """Test that PromptBuilder is called with correct arguments."""
        # Setup mocks
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance

        # Mock the prompt builder to return a single ChatMessage
        mock_vote_instruction = ChatMessage(
            role="user", content="Vote instruction prompt"
        )
        mock_prompt_builder_instance.build_vote_instruction.return_value = (
            mock_vote_instruction
        )

        # Mock successful API response
        mock_api_instance.get_completion.return_value = CompletionResult(
            text='{"vote":"YES","public_reason":"Good","private_thoughts":"Analysis"}',
            raw_response=None,
            client_latency_ms=0,
        )
        mock_parse.return_value = {
            "vote": "YES",
            "public_reason": "Good",
            "private_thoughts": "Analysis",
        }

        # Create player with initial history
        player = LLMPlayer("TestPlayer", model_config)
        player.turn_history = [
            ChatMessage(role="system", content="System prompt"),
        ]

        discussions = [Discussion(player_name="Alice", text="Good proposal")]
        player.vote(proposal, game_state, rules, discussions=discussions)

        # Verify PromptBuilder.build_vote_instruction was called correctly
        mock_prompt_builder_instance.build_vote_instruction.assert_called_once_with(
            proposal=proposal,
            discussions=discussions,
            rules=rules,
            player_name="TestPlayer",
            personality="friendly",
            game_state=game_state,
        )

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_vote_response")
    def test_vote_abstain_forbidden_retries_then_yes(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        proposal,
        rules,
    ):
        """ABSTAIN when allow_abstention=False triggers retry; YES on 2nd."""
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance
        mock_prompt_builder_instance.build_vote_instruction.return_value = (
            ChatMessage(role="user", content="Vote instruction")
        )

        abstain_response = (
            '{"private_thoughts":"","public_reason":"","vote":"ABSTAIN"}'
        )
        yes_response = (
            '{"private_thoughts":"ok","public_reason":"yes","vote":"YES"}'
        )
        mock_api_instance.get_completion.side_effect = [
            CompletionResult(
                text=abstain_response, raw_response=None, client_latency_ms=0
            ),
            CompletionResult(
                text=yes_response, raw_response=None, client_latency_ms=0
            ),
        ]
        mock_parse.side_effect = [
            {"private_thoughts": "", "public_reason": "", "vote": "ABSTAIN"},
            {"private_thoughts": "ok", "public_reason": "yes", "vote": "YES"},
        ]

        game_state_no_abstain = GameState(
            scores={"Alice": 0},
            current_player_name="Alice",
            move_number=1,
            turn_order=["Alice"],
            next_proposal_id=301,
            flags={"allow_abstention": False},
        )

        player = LLMPlayer("TestPlayer", model_config)
        player.turn_history = [ChatMessage(role="system", content="Sys")]

        vote = player.vote(proposal, game_state_no_abstain, rules)

        assert vote.vote == "YES"
        assert mock_api_instance.get_completion.call_count == 2

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_vote_response")
    def test_vote_abstain_forbidden_exhaustion_returns_no(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        proposal,
        rules,
    ):
        """All retries ABSTAIN when forbidden → NO fallback, no exception."""
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance
        mock_prompt_builder_instance.build_vote_instruction.return_value = (
            ChatMessage(role="user", content="Vote instruction")
        )

        abstain_response = (
            '{"private_thoughts":"","public_reason":"","vote":"ABSTAIN"}'
        )
        mock_api_instance.get_completion.return_value = CompletionResult(
            text=abstain_response, raw_response=None, client_latency_ms=0
        )
        mock_parse.return_value = {
            "private_thoughts": "",
            "public_reason": "",
            "vote": "ABSTAIN",
        }

        game_state_no_abstain = GameState(
            scores={"Alice": 0},
            current_player_name="Alice",
            move_number=1,
            turn_order=["Alice"],
            next_proposal_id=301,
            flags={"allow_abstention": False},
        )

        player = LLMPlayer("TestPlayer", model_config)
        player.turn_history = [ChatMessage(role="system", content="Sys")]

        vote = player.vote(proposal, game_state_no_abstain, rules)

        assert vote.vote == "NO"
        assert vote.reason == "LLM Error: Failed to generate valid vote."
        assert (
            mock_api_instance.get_completion.call_count
            == player.tuning.max_vote_retries
        )

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_vote_response")
    def test_vote_abstain_forbidden_combined_attempt_count(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        proposal,
        rules,
    ):
        """JSON-parse + ABSTAIN failures share the same attempt counter."""
        from src.nomic_engine.data_models import EngineTuningConfig

        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance
        mock_prompt_builder_instance.build_vote_instruction.return_value = (
            ChatMessage(role="user", content="Vote instruction")
        )

        bad_response = "not json"
        abstain_response = (
            '{"private_thoughts":"","public_reason":"","vote":"ABSTAIN"}'
        )
        mock_api_instance.get_completion.side_effect = [
            CompletionResult(
                text=bad_response, raw_response=None, client_latency_ms=0
            ),
            CompletionResult(
                text=abstain_response, raw_response=None, client_latency_ms=0
            ),
            # Third call should never happen because max_vote_retries=2
        ]
        mock_parse.side_effect = [
            ValueError("bad json"),
            {"private_thoughts": "", "public_reason": "", "vote": "ABSTAIN"},
        ]

        game_state_no_abstain = GameState(
            scores={"Alice": 0},
            current_player_name="Alice",
            move_number=1,
            turn_order=["Alice"],
            next_proposal_id=301,
            flags={"allow_abstention": False},
        )

        player = LLMPlayer(
            "TestPlayer",
            model_config,
            tuning=EngineTuningConfig(max_vote_retries=2),
        )
        player.turn_history = [ChatMessage(role="system", content="Sys")]

        vote = player.vote(proposal, game_state_no_abstain, rules)

        # Both failures consumed the 2 attempts — exhaustion fallback NO
        assert vote.vote == "NO"
        assert mock_api_instance.get_completion.call_count == 2

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_vote_response")
    def test_vote_abstain_allowed_accepted_without_retry(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        proposal,
        rules,
    ):
        """When allow_abstention=True, ABSTAIN is accepted on first call."""
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance
        mock_prompt_builder_instance.build_vote_instruction.return_value = (
            ChatMessage(role="user", content="Vote instruction")
        )

        abstain_response = (
            '{"private_thoughts":"","public_reason":"","vote":"ABSTAIN"}'
        )
        mock_api_instance.get_completion.return_value = CompletionResult(
            text=abstain_response, raw_response=None, client_latency_ms=0
        )
        mock_parse.return_value = {
            "private_thoughts": "",
            "public_reason": "",
            "vote": "ABSTAIN",
        }

        game_state_allow_abstain = GameState(
            scores={"Alice": 0},
            current_player_name="Alice",
            move_number=1,
            turn_order=["Alice"],
            next_proposal_id=301,
            flags={"allow_abstention": True},
        )

        player = LLMPlayer("TestPlayer", model_config)
        player.turn_history = [ChatMessage(role="system", content="Sys")]

        vote = player.vote(proposal, game_state_allow_abstain, rules)

        assert vote.vote == "ABSTAIN"
        # ABSTAIN accepted on first attempt — no retry
        assert mock_api_instance.get_completion.call_count == 1

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_vote_response")
    def test_vote_abstain_allowed_exhaustion_returns_abstain(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        proposal,
        rules,
    ):
        """When allow_abstention=True, exhaustion fallback remains ABSTAIN."""
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance
        mock_prompt_builder_instance.build_vote_instruction.return_value = (
            ChatMessage(role="user", content="Vote instruction")
        )

        mock_api_instance.get_completion.return_value = CompletionResult(
            text=None, raw_response=None, client_latency_ms=0
        )

        game_state_allow_abstain = GameState(
            scores={"Alice": 0},
            current_player_name="Alice",
            move_number=1,
            turn_order=["Alice"],
            next_proposal_id=301,
            flags={"allow_abstention": True},
        )

        player = LLMPlayer("TestPlayer", model_config)
        player.turn_history = [ChatMessage(role="system", content="Sys")]

        vote = player.vote(proposal, game_state_allow_abstain, rules)

        assert vote.vote == "ABSTAIN"
        assert vote.reason == "LLM Error: Failed to generate valid vote."
        assert (
            mock_api_instance.get_completion.call_count
            == player.tuning.max_vote_retries
        )


class TestLLMPlayerDiscuss:
    """Tests for LLMPlayer.discuss() method."""

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_discussion_response")
    def test_discuss_success_first_try(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        proposal,
        rules,
    ):
        """Test successful discussion on the first attempt."""
        # Setup mocks
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance

        # Mock the prompt builder to return a single system ChatMessage
        mock_system_message = ChatMessage(
            role="system", content="Discusser system prompt"
        )
        pb = mock_prompt_builder_instance
        pb.build_discusser_system_message.return_value = (
            mock_system_message,
            ChatMessage(role="user", content="Discusser user prompt"),
        )

        # Mock the API client to return valid JSON
        valid_json_response = """{
            "private_thoughts": "Strategic analysis here",
            "discussion_text": "I think this proposal has merit."
        }"""
        mock_api_instance.get_completion.return_value = CompletionResult(
            text=valid_json_response, raw_response=None, client_latency_ms=0
        )

        # Mock the parser to return valid data
        mock_parse.return_value = {
            "private_thoughts": "Strategic analysis here",
            "discussion_text": "I think this proposal has merit.",
        }

        # Create player and discuss
        player = LLMPlayer("TestPlayer", model_config)
        result = player.discuss(proposal, game_state, rules)

        # Assertions - now returns Discussion object
        assert isinstance(result, Discussion)
        assert result.text == "I think this proposal has merit."
        assert result.player_name == "TestPlayer"

        # Verify API was called only once
        assert mock_api_instance.get_completion.call_count == 1

        # Verify parser was called only once
        assert mock_parse.call_count == 1
        mock_parse.assert_called_with(valid_json_response)

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_discussion_response")
    def test_discuss_empty_string_returns_abstain(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        proposal,
        rules,
    ):
        """Test empty discussion_text returns Discussion with empty text."""
        # Setup mocks
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance

        mock_system_message = ChatMessage(
            role="system", content="Discusser system prompt"
        )
        pb = mock_prompt_builder_instance
        pb.build_discusser_system_message.return_value = (
            mock_system_message,
            ChatMessage(role="user", content="Discusser user prompt"),
        )

        mock_api_instance.get_completion.return_value = CompletionResult(
            text="""{
            "private_thoughts": "I prefer to stay silent.",
            "discussion_text": ""
        }""",
            raw_response=None,
            client_latency_ms=0,
        )

        mock_parse.return_value = {
            "private_thoughts": "I prefer to stay silent.",
            "discussion_text": "",
        }

        # Create player and discuss
        player = LLMPlayer("TestPlayer", model_config)
        result = player.discuss(proposal, game_state, rules)

        # Should return Discussion with empty text for abstention
        assert isinstance(result, Discussion)
        assert result.text == ""
        assert result.player_name == "TestPlayer"

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_discussion_response")
    def test_discuss_success_after_retry(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        proposal,
        rules,
    ):
        """Test successful discussion after one retry."""
        # Setup mocks
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance

        mock_system_message = ChatMessage(
            role="system", content="Discusser system prompt"
        )
        pb = mock_prompt_builder_instance
        pb.build_discusser_system_message.return_value = (
            mock_system_message,
            ChatMessage(role="user", content="Discusser user prompt"),
        )

        # Mock the API client to return bad JSON first, then good JSON
        bad_json_response = "This is not valid JSON"
        good_json_response = """{
            "private_thoughts": "Better analysis now",
            "discussion_text": "Let me reconsider..."
        }"""
        mock_api_instance.get_completion.side_effect = [
            CompletionResult(
                text=bad_json_response, raw_response=None, client_latency_ms=0
            ),
            CompletionResult(
                text=good_json_response, raw_response=None, client_latency_ms=0
            ),
        ]

        # Mock the parser: raise ValueError first, then return valid data
        mock_parse.side_effect = [
            ValueError("Response is not valid JSON. Error: ..."),
            {
                "private_thoughts": "Better analysis now",
                "discussion_text": "Let me reconsider...",
            },
        ]

        # Create player and discuss
        player = LLMPlayer("TestPlayer", model_config)
        result = player.discuss(proposal, game_state, rules)

        # Assertions - now returns Discussion object
        assert isinstance(result, Discussion)
        assert result.text == "Let me reconsider..."

        # Verify API was called twice
        assert mock_api_instance.get_completion.call_count == 2

        # Verify parser was called twice
        assert mock_parse.call_count == 2

        # Verify history contains retry messages
        # system, assistant (bad), user (retry), then another call
        assert len(player.turn_history) >= 3

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_discussion_response")
    def test_discuss_failure_max_retries_returns_abstain(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        proposal,
        rules,
    ):
        """Test player returns Discussion with empty text after retries."""
        # Setup mocks
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance

        mock_system_message = ChatMessage(
            role="system", content="Discusser system prompt"
        )
        pb = mock_prompt_builder_instance
        pb.build_discusser_system_message.return_value = (
            mock_system_message,
            ChatMessage(role="user", content="Discusser user prompt"),
        )

        # Mock the API client to always return bad JSON
        bad_json_response = "This is consistently bad JSON {{{{{{"
        mock_api_instance.get_completion.return_value = CompletionResult(
            text=bad_json_response, raw_response=None, client_latency_ms=0
        )

        # Mock the parser to always raise ValueError
        mock_parse.side_effect = ValueError("Response is not valid JSON")

        # Create player and discuss
        player = LLMPlayer("TestPlayer", model_config)
        result = player.discuss(proposal, game_state, rules)

        # Assertions - Discussion with empty text (abstain fallback)
        assert isinstance(result, Discussion)
        assert result.text == ""
        assert result.player_name == "TestPlayer"

        # Verify API was called MAX_DISCUSS_RETRIES times (2)
        assert (
            mock_api_instance.get_completion.call_count
            == player.tuning.max_discuss_retries
        )

        # Verify parser was called MAX_DISCUSS_RETRIES times
        assert mock_parse.call_count == player.tuning.max_discuss_retries

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    def test_discuss_all_api_errors_returns_abstain(
        self,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        proposal,
        rules,
    ):
        """Test player returns Discussion with empty text on API errors."""
        # Setup mocks
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance

        mock_system_message = ChatMessage(
            role="system", content="Discusser system prompt"
        )
        pb = mock_prompt_builder_instance
        pb.build_discusser_system_message.return_value = (
            mock_system_message,
            ChatMessage(role="user", content="Discusser user prompt"),
        )

        # Mock the API client to always return None (API error)
        mock_api_instance.get_completion.return_value = CompletionResult(
            text=None, raw_response=None, client_latency_ms=0
        )

        # Create player and discuss
        player = LLMPlayer("TestPlayer", model_config)
        result = player.discuss(proposal, game_state, rules)

        # Assertions - Discussion with empty text (abstain fallback)
        assert isinstance(result, Discussion)
        assert result.text == ""
        assert result.player_name == "TestPlayer"

        # Verify API was called MAX_DISCUSS_RETRIES times
        assert (
            mock_api_instance.get_completion.call_count
            == player.tuning.max_discuss_retries
        )

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_discussion_response")
    def test_discuss_prompt_builder_called_correctly(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        proposal,
        rules,
    ):
        """Test that begin_discussion_turn() calls PromptBuilder correctly."""
        # Setup mocks
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance

        mock_system_message = ChatMessage(
            role="system", content="Discusser system prompt"
        )
        pb = mock_prompt_builder_instance
        pb.build_discusser_system_message.return_value = (
            mock_system_message,
            ChatMessage(role="user", content="Discusser user prompt"),
        )

        # Create player and call begin_discussion_turn (context initialiser)
        player = LLMPlayer("TestPlayer", model_config)
        player.begin_discussion_turn(proposal, game_state, rules)

        # Verify PromptBuilder.build_discusser_system_message called correctly
        call = mock_prompt_builder_instance.build_discusser_system_message
        call.assert_called_once_with(
            proposal=proposal,
            rules=rules,
            game_state=game_state,
            player_name="TestPlayer",
            personality="friendly",
            memory_content="",
        )


class TestLLMPlayerPropose:
    """Tests for LLMPlayer.propose() method."""

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_proposal_response")
    def test_propose_success_first_try(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        rules,
    ):
        """Test successful proposal on the first attempt."""
        # Setup mocks
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance

        # Mock the prompt builder to return a single system ChatMessage
        mock_system_message = ChatMessage(
            role="system", content="Proposer system prompt"
        )
        pb = mock_prompt_builder_instance
        pb.build_proposer_system_message.return_value = (
            mock_system_message,
            ChatMessage(role="user", content="Proposer user prompt"),
        )

        # Mock the API client to return valid JSON
        valid_json_response = """{
            "private_thoughts": "Strategic analysis here",
            "type": "Add",
            "target_rule_id": null,
            "new_text": "New rule text for testing",
            "rationale": "This is good for the game"
        }"""
        mock_api_instance.get_completion.return_value = CompletionResult(
            text=valid_json_response, raw_response=None, client_latency_ms=0
        )

        # Mock the parser to return valid data
        mock_parse.return_value = {
            "private_thoughts": "Strategic analysis here",
            "type": "Add",
            "target_rule_id": None,
            "new_text": "New rule text for testing",
            "rationale": "This is good for the game",
        }

        # Create player and propose
        player = LLMPlayer("TestPlayer", model_config)
        proposal = player.propose(game_state, rules)

        # Assertions
        assert proposal.proposer_name == "TestPlayer"
        assert proposal.type == ProposalType.ADD
        assert proposal.target_rule_id is None
        assert proposal.new_text == "New rule text for testing"
        assert proposal.rationale == "This is good for the game"
        assert proposal.move_number == game_state.move_number

        # Verify API was called only once
        assert mock_api_instance.get_completion.call_count == 1

        # Verify parser was called only once
        assert mock_parse.call_count == 1
        mock_parse.assert_called_with(valid_json_response)

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_proposal_response")
    def test_propose_success_amend_type(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        rules,
    ):
        """Test successful AMEND proposal."""
        # Setup mocks
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance

        mock_system_message = ChatMessage(
            role="system", content="Proposer system prompt"
        )
        pb = mock_prompt_builder_instance
        pb.build_proposer_system_message.return_value = (
            mock_system_message,
            ChatMessage(role="user", content="Proposer user prompt"),
        )

        mock_api_instance.get_completion.return_value = CompletionResult(
            text="valid json", raw_response=None, client_latency_ms=0
        )

        mock_parse.return_value = {
            "private_thoughts": "Analysis",
            "type": "Amend",
            "target_rule_id": "201",
            "new_text": "Amended rule text",
            "rationale": "This improves the rule",
        }

        # Create player and propose
        player = LLMPlayer("TestPlayer", model_config)
        proposal = player.propose(game_state, rules)

        # Assertions
        assert proposal.type == ProposalType.AMEND
        assert proposal.target_rule_id == "201"
        assert proposal.new_text == "Amended rule text"

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_proposal_response")
    def test_propose_success_after_retry(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        rules,
    ):
        """Test successful proposal after one retry."""
        # Setup mocks
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance

        mock_system_message = ChatMessage(
            role="system", content="Proposer system prompt"
        )
        pb = mock_prompt_builder_instance
        pb.build_proposer_system_message.return_value = (
            mock_system_message,
            ChatMessage(role="user", content="Proposer user prompt"),
        )

        # Mock the API client to return bad JSON first, then good JSON
        bad_json_response = "This is not valid JSON"
        good_json_response = '{"type": "Add", ...}'
        mock_api_instance.get_completion.side_effect = [
            CompletionResult(
                text=bad_json_response, raw_response=None, client_latency_ms=0
            ),
            CompletionResult(
                text=good_json_response, raw_response=None, client_latency_ms=0
            ),
        ]

        # Mock the parser: raise ValueError first, then return valid data
        mock_parse.side_effect = [
            ValueError("Response is not valid JSON. Error: ..."),
            {
                "private_thoughts": "Better analysis now",
                "type": "Add",
                "target_rule_id": None,
                "new_text": "Fixed rule text",
                "rationale": "Better rationale",
            },
        ]

        # Create player and propose
        player = LLMPlayer("TestPlayer", model_config)
        proposal = player.propose(game_state, rules)

        # Assertions
        assert proposal.proposer_name == "TestPlayer"
        assert proposal.type == ProposalType.ADD
        assert proposal.new_text == "Fixed rule text"

        # Verify API was called twice
        assert mock_api_instance.get_completion.call_count == 2

        # Verify parser was called twice
        assert mock_parse.call_count == 2

        # Verify history contains retry messages
        # system, assistant(bad), user(retry), then another call succeeds
        assert len(player.turn_history) >= 3

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_proposal_response")
    def test_propose_failure_max_retries_raises_runtime_error(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        rules,
    ):
        """Test that player raises RuntimeError after exhausting retries."""
        # Setup mocks
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance

        mock_system_message = ChatMessage(
            role="system", content="Proposer system prompt"
        )
        pb = mock_prompt_builder_instance
        pb.build_proposer_system_message.return_value = (
            mock_system_message,
            ChatMessage(role="user", content="Proposer user prompt"),
        )

        # Mock the API client to always return bad JSON
        bad_json_response = "This is consistently bad JSON {{{{{{"
        mock_api_instance.get_completion.return_value = CompletionResult(
            text=bad_json_response, raw_response=None, client_latency_ms=0
        )

        # Mock the parser to always raise ValueError
        mock_parse.side_effect = ValueError("Response is not valid JSON")

        # Create player and propose
        player = LLMPlayer("TestPlayer", model_config)

        # Should raise RuntimeError after exhausting retries
        with pytest.raises(RuntimeError) as exc_info:
            player.propose(game_state, rules)

        assert "LLM failed to generate a valid proposal" in str(exc_info.value)

        # Verify API was called MAX_PROPOSE_RETRIES times (2)
        assert (
            mock_api_instance.get_completion.call_count
            == player.tuning.max_propose_retries
        )

        # Verify parser was called MAX_PROPOSE_RETRIES times
        assert mock_parse.call_count == player.tuning.max_propose_retries

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    def test_propose_api_error_then_success(
        self,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        rules,
    ):
        """Test that player retries after API errors (None response)."""
        # Setup mocks
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance

        mock_system_message = ChatMessage(
            role="system", content="Proposer system prompt"
        )
        pb = mock_prompt_builder_instance
        pb.build_proposer_system_message.return_value = (
            mock_system_message,
            ChatMessage(role="user", content="Proposer user prompt"),
        )

        # Mock the API client: first returns None (API error), second succeeds
        good_json_response = """{
            "private_thoughts": "Analysis",
            "type": "Add",
            "target_rule_id": null,
            "new_text": "New rule",
            "rationale": "Reason"
        }"""
        mock_api_instance.get_completion.side_effect = [
            CompletionResult(
                text=None, raw_response=None, client_latency_ms=0
            ),
            CompletionResult(
                text=good_json_response, raw_response=None, client_latency_ms=0
            ),
        ]

        # Create player and propose
        player = LLMPlayer("TestPlayer", model_config)
        proposal = player.propose(game_state, rules)

        # Assertions
        assert proposal.proposer_name == "TestPlayer"
        assert proposal.type == ProposalType.ADD

        # Verify API was called twice
        assert mock_api_instance.get_completion.call_count == 2

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    def test_propose_all_api_errors_raises_runtime_error(
        self,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        rules,
    ):
        """Test that player raises RuntimeError when API consistently fails."""
        # Setup mocks
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance

        mock_system_message = ChatMessage(
            role="system", content="Proposer system prompt"
        )
        pb = mock_prompt_builder_instance
        pb.build_proposer_system_message.return_value = (
            mock_system_message,
            ChatMessage(role="user", content="Proposer user prompt"),
        )

        # Mock the API client to always return None (API error)
        mock_api_instance.get_completion.return_value = CompletionResult(
            text=None, raw_response=None, client_latency_ms=0
        )

        # Create player and propose
        player = LLMPlayer("TestPlayer", model_config)

        # Should raise RuntimeError
        with pytest.raises(RuntimeError) as exc_info:
            player.propose(game_state, rules)

        assert "LLM failed to generate a valid proposal" in str(exc_info.value)

        # Verify API was called MAX_PROPOSE_RETRIES times
        assert (
            mock_api_instance.get_completion.call_count
            == player.tuning.max_propose_retries
        )

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_proposal_response")
    def test_propose_prompt_builder_called_correctly(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        rules,
    ):
        """Test that PromptBuilder is called with correct arguments."""
        # Setup mocks
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance

        mock_system_message = ChatMessage(
            role="system", content="Proposer system prompt"
        )
        pb = mock_prompt_builder_instance
        pb.build_proposer_system_message.return_value = (
            mock_system_message,
            ChatMessage(role="user", content="Proposer user prompt"),
        )

        # Mock successful API response
        mock_api_instance.get_completion.return_value = CompletionResult(
            text='{"type":"ADD","private_thoughts":"A","target_rule_id":null,"new_text":"text","rationale":"r"}',
            raw_response=None,
            client_latency_ms=0,
        )
        mock_parse.return_value = {
            "type": "Add",
            "private_thoughts": "A",
            "target_rule_id": None,
            "new_text": "text",
            "rationale": "r",
        }

        # Create player and propose
        player = LLMPlayer("TestPlayer", model_config)
        player.propose(game_state, rules)

        # Verify PromptBuilder.build_proposer_system_message called correctly
        call = mock_prompt_builder_instance.build_proposer_system_message
        call.assert_called_once_with(
            rules=rules,
            game_state=game_state,
            player_name="TestPlayer",
            personality="friendly",
            memory_content="",
        )

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_proposal_response")
    def test_propose_retries_on_illegal_proposal(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        rules,
    ):
        """post_parse_validator raises ValueError on first call; player retries
        and succeeds on the second attempt."""
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance
        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance
        pb = mock_prompt_builder_instance
        pb.build_proposer_system_message.return_value = (
            ChatMessage(role="system", content="sys"),
            ChatMessage(role="user", content="usr"),
        )

        good_data = {
            "private_thoughts": "t",
            "type": "Add",
            "target_rule_id": None,
            "new_text": "New rule",
            "rationale": "r",
        }
        r = CompletionResult
        mock_api_instance.get_completion.side_effect = [
            r(text="bad", raw_response=None, client_latency_ms=0),
            r(text="good", raw_response=None, client_latency_ms=0),
        ]
        mock_parse.return_value = good_data

        # Validator: fail on first call, pass on second
        validator_calls: list = []

        def validator(data: dict) -> None:
            validator_calls.append(data)
            if len(validator_calls) == 1:
                raise ValueError("Rule 999 not found.")

        player = LLMPlayer("TestPlayer", model_config)
        proposal_result = player.propose(
            game_state, rules, post_parse_validator=validator
        )

        assert proposal_result.type == ProposalType.ADD
        assert proposal_result.new_text == "New rule"
        assert mock_api_instance.get_completion.call_count == 2
        assert len(validator_calls) == 2

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_proposal_response")
    def test_propose_legality_exhaustion_raises_runtime_error(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        rules,
    ):
        """When all attempts fail legality, RuntimeError is raised."""
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance
        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance
        pb = mock_prompt_builder_instance
        pb.build_proposer_system_message.return_value = (
            ChatMessage(role="system", content="sys"),
            ChatMessage(role="user", content="usr"),
        )

        mock_parse.return_value = {
            "private_thoughts": "t",
            "type": "Add",
            "target_rule_id": None,
            "new_text": "New rule",
            "rationale": "r",
        }
        # Return enough responses to exhaust retries
        max_retries = 3  # default max_propose_retries
        mock_api_instance.get_completion.return_value = CompletionResult(
            text="response", raw_response=None, client_latency_ms=0
        )

        err = ValueError("Cannot amend immutable rule 101.")
        validator = MagicMock(side_effect=err)

        player = LLMPlayer("TestPlayer", model_config)
        # Override tuning to use a small count for test speed
        player.tuning.max_propose_retries = max_retries

        with pytest.raises(RuntimeError):
            player.propose(game_state, rules, post_parse_validator=validator)

        assert mock_api_instance.get_completion.call_count == max_retries
        assert validator.call_count == max_retries

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_proposal_response")
    def test_propose_combined_parse_and_legality_attempt_count(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        rules,
    ):
        """Parse and legality failures share the max_propose_retries budget."""
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance
        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance
        pb = mock_prompt_builder_instance
        pb.build_proposer_system_message.return_value = (
            ChatMessage(role="system", content="sys"),
            ChatMessage(role="user", content="usr"),
        )

        good_data = {
            "private_thoughts": "t",
            "type": "Add",
            "target_rule_id": None,
            "new_text": "New rule",
            "rationale": "r",
        }
        # Attempt 1: parse fails
        # Attempt 2: parse succeeds but validator fails
        # Attempt 3: both succeed
        mock_parse.side_effect = [
            ValueError("bad json"),
            good_data,
            good_data,
        ]
        r = CompletionResult
        mock_api_instance.get_completion.side_effect = [
            r(text="a1", raw_response=None, client_latency_ms=0),
            r(text="a2", raw_response=None, client_latency_ms=0),
            r(text="a3", raw_response=None, client_latency_ms=0),
        ]

        validator_calls: list = []

        def validator(data: dict) -> None:
            validator_calls.append(data)
            if len(validator_calls) == 1:
                raise ValueError("Rule 999 not found.")

        player = LLMPlayer("TestPlayer", model_config)
        player.tuning.max_propose_retries = 3

        proposal_result = player.propose(
            game_state, rules, post_parse_validator=validator
        )

        assert proposal_result.type == ProposalType.ADD
        assert mock_api_instance.get_completion.call_count == 3
        assert len(validator_calls) == 2  # only called on parse successes


class TestLLMPlayerRevise:
    """Tests for LLMPlayer.revise() method."""

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_revision_response")
    def test_revise_withdraw(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        proposal,
        rules,
    ):
        """Test that revise returns None when action is WITHDRAW."""
        # Setup mocks
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance

        # Mock the prompt builder to return a single user ChatMessage
        mock_revision_instruction = ChatMessage(
            role="user", content="Revision instruction prompt"
        )
        pb = mock_prompt_builder_instance
        pb.build_revision_instruction.return_value = mock_revision_instruction

        mock_api_instance.get_completion.return_value = CompletionResult(
            text="""{
            "private_thoughts": "Too much opposition, better to withdraw",
            "action": "WITHDRAW",
            "new_text": null,
            "rationale": null
        }""",
            raw_response=None,
            client_latency_ms=0,
        )

        mock_parse.return_value = {
            "private_thoughts": "Too much opposition, better to withdraw",
            "action": "WITHDRAW",
            "new_text": None,
            "rationale": None,
        }

        # Create player with initial history (from propose)
        player = LLMPlayer("TestPlayer", model_config)
        player.turn_history = [
            ChatMessage(role="system", content="Proposer system prompt"),
            ChatMessage(
                role="assistant", content="Original proposal response"
            ),
        ]

        discussions = [
            Discussion(player_name="Alice", text="I have concerns about this.")
        ]
        result = player.revise(proposal, discussions, game_state, rules)

        # Should return None for withdraw
        assert result is None

        # Verify API was called only once
        assert mock_api_instance.get_completion.call_count == 1

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_revision_response")
    def test_revise_keep(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        proposal,
        rules,
    ):
        """Test that revise returns original proposal when action is KEEP."""
        # Setup mocks
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance

        mock_revision_instruction = ChatMessage(
            role="user", content="Revision instruction prompt"
        )
        pb = mock_prompt_builder_instance
        pb.build_revision_instruction.return_value = mock_revision_instruction

        mock_api_instance.get_completion.return_value = CompletionResult(
            text="""{
            "private_thoughts": "Feedback is positive, keep as is",
            "action": "KEEP",
            "new_text": null,
            "rationale": null
        }""",
            raw_response=None,
            client_latency_ms=0,
        )

        mock_parse.return_value = {
            "private_thoughts": "Feedback is positive, keep as is",
            "action": "KEEP",
            "new_text": None,
            "rationale": None,
        }

        # Create player with initial history (from propose)
        player = LLMPlayer("TestPlayer", model_config)
        player.turn_history = [
            ChatMessage(role="system", content="Proposer system prompt"),
            ChatMessage(
                role="assistant", content="Original proposal response"
            ),
        ]

        discussions = [Discussion(player_name="Alice", text="I support this.")]
        result = player.revise(proposal, discussions, game_state, rules)

        # Should return a proposal with same fields but updated thoughts
        assert result is not None
        assert result.new_text == proposal.new_text
        assert result.rationale == proposal.rationale
        assert result.private_thoughts == "Feedback is positive, keep as is"

        # Verify API was called only once
        assert mock_api_instance.get_completion.call_count == 1

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_revision_response")
    def test_revise_modify(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        proposal,
        rules,
    ):
        """Test revise returns a modified proposal when action is MODIFY."""
        # Setup mocks
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance

        mock_revision_instruction = ChatMessage(
            role="user", content="Revision instruction prompt"
        )
        pb = mock_prompt_builder_instance
        pb.build_revision_instruction.return_value = mock_revision_instruction

        mock_api_instance.get_completion.return_value = CompletionResult(
            text="""{
            "private_thoughts": "Will address the concerns by modifying",
            "action": "MODIFY",
            "type": "Add",
            "new_text": "Modified rule text",
            "rationale": "Improved rationale"
        }""",
            raw_response=None,
            client_latency_ms=0,
        )

        mock_parse.return_value = {
            "private_thoughts": "Will address the concerns by modifying",
            "action": "MODIFY",
            "type": "Add",
            "new_text": "Modified rule text",
            "rationale": "Improved rationale",
        }

        # Create player with initial history (from propose)
        player = LLMPlayer("TestPlayer", model_config)
        player.turn_history = [
            ChatMessage(role="system", content="Proposer system prompt"),
            ChatMessage(
                role="assistant", content="Original proposal response"
            ),
        ]

        discussions = [
            Discussion(player_name="Alice", text="This could be better.")
        ]
        result = player.revise(proposal, discussions, game_state, rules)

        # Should return a new proposal object with updated values
        assert result is not proposal  # Different object
        assert result.new_text == "Modified rule text"
        assert result.rationale == "Improved rationale"
        # Other fields should be the same
        assert result.proposer_name == proposal.proposer_name
        assert result.type == proposal.type

        # Verify API was called only once
        assert mock_api_instance.get_completion.call_count == 1

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_revision_response")
    def test_revise_modify_only_text(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        proposal,
        rules,
    ):
        """Test revise only updates text when only new_text is provided."""
        # Setup mocks
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance

        mock_revision_instruction = ChatMessage(
            role="user", content="Revision instruction prompt"
        )
        pb = mock_prompt_builder_instance
        pb.build_revision_instruction.return_value = mock_revision_instruction

        mock_api_instance.get_completion.return_value = CompletionResult(
            text="valid json", raw_response=None, client_latency_ms=0
        )

        mock_parse.return_value = {
            "private_thoughts": "Only updating the text",
            "action": "MODIFY",
            "type": "Add",
            "new_text": "Only text updated",
            "rationale": None,
        }

        # Create player with initial history (from propose)
        player = LLMPlayer("TestPlayer", model_config)
        player.turn_history = [
            ChatMessage(role="system", content="Proposer system prompt"),
            ChatMessage(
                role="assistant", content="Original proposal response"
            ),
        ]

        result = player.revise(proposal, [], game_state, rules)

        # Should update text but keep original rationale
        assert result is not proposal
        assert result.new_text == "Only text updated"
        assert result.rationale == proposal.rationale

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_revision_response")
    def test_revise_success_after_retry(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        proposal,
        rules,
    ):
        """Test successful revise after one retry."""
        # Setup mocks
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance

        mock_revision_instruction = ChatMessage(
            role="user", content="Revision instruction prompt"
        )
        pb = mock_prompt_builder_instance
        pb.build_revision_instruction.return_value = mock_revision_instruction

        bad_json_response = "This is not valid JSON"
        good_json_response = """{
            "private_thoughts": "Fixed response",
            "action": "KEEP",
            "new_text": null,
            "rationale": null
        }"""
        mock_api_instance.get_completion.side_effect = [
            CompletionResult(
                text=bad_json_response, raw_response=None, client_latency_ms=0
            ),
            CompletionResult(
                text=good_json_response, raw_response=None, client_latency_ms=0
            ),
        ]

        mock_parse.side_effect = [
            ValueError("Response is not valid JSON. Error: ..."),
            {
                "private_thoughts": "Fixed response",
                "action": "KEEP",
                "new_text": None,
                "rationale": None,
            },
        ]

        # Create player with initial history (from propose)
        player = LLMPlayer("TestPlayer", model_config)
        player.turn_history = [
            ChatMessage(role="system", content="Proposer system prompt"),
            ChatMessage(
                role="assistant", content="Original proposal response"
            ),
        ]

        result = player.revise(proposal, [], game_state, rules)

        # Should return a proposal with same fields but updated thoughts
        assert result is not None
        assert result.new_text == proposal.new_text
        assert result.rationale == proposal.rationale
        assert result.private_thoughts == "Fixed response"

        # Verify API was called twice
        assert mock_api_instance.get_completion.call_count == 2

        # Verify retry message was included in history
        assert len(player.turn_history) >= 4

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_revision_response")
    def test_revise_failure_max_retries_returns_original(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        proposal,
        rules,
    ):
        """Test player returns original proposal after exhausting retries."""
        # Setup mocks
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance

        mock_revision_instruction = ChatMessage(
            role="user", content="Revision instruction prompt"
        )
        pb = mock_prompt_builder_instance
        pb.build_revision_instruction.return_value = mock_revision_instruction

        bad_json_response = "This is consistently bad JSON {{{{{{"
        mock_api_instance.get_completion.return_value = CompletionResult(
            text=bad_json_response, raw_response=None, client_latency_ms=0
        )

        mock_parse.side_effect = ValueError("Response is not valid JSON")

        # Create player with initial history (from propose)
        player = LLMPlayer("TestPlayer", model_config)
        player.turn_history = [
            ChatMessage(role="system", content="Proposer system prompt"),
            ChatMessage(
                role="assistant", content="Original proposal response"
            ),
        ]

        result = player.revise(proposal, [], game_state, rules)

        # Should return original proposal as fallback (KEEP)
        assert result is proposal

        # Verify API was called MAX_REVISE_RETRIES times
        assert (
            mock_api_instance.get_completion.call_count
            == player.tuning.max_revise_retries
        )

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    def test_revise_all_api_errors_returns_original(
        self,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        proposal,
        rules,
    ):
        """Test that player returns original proposal when API fails."""
        # Setup mocks
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance

        mock_revision_instruction = ChatMessage(
            role="user", content="Revision instruction prompt"
        )
        pb = mock_prompt_builder_instance
        pb.build_revision_instruction.return_value = mock_revision_instruction

        mock_api_instance.get_completion.return_value = CompletionResult(
            text=None, raw_response=None, client_latency_ms=0
        )

        # Create player with initial history (from propose)
        player = LLMPlayer("TestPlayer", model_config)
        player.turn_history = [
            ChatMessage(role="system", content="Proposer system prompt"),
            ChatMessage(
                role="assistant", content="Original proposal response"
            ),
        ]

        result = player.revise(proposal, [], game_state, rules)

        # Should return original proposal as fallback
        assert result is proposal

        # Verify API was called MAX_REVISE_RETRIES times
        assert (
            mock_api_instance.get_completion.call_count
            == player.tuning.max_revise_retries
        )

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_revision_response")
    def test_revise_prompt_builder_called_correctly(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        proposal,
        rules,
    ):
        """Test that PromptBuilder is called with correct arguments."""
        # Setup mocks
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance

        mock_revision_instruction = ChatMessage(
            role="user", content="Revision instruction prompt"
        )
        pb = mock_prompt_builder_instance
        pb.build_revision_instruction.return_value = mock_revision_instruction

        mock_api_instance.get_completion.return_value = CompletionResult(
            text='{"private_thoughts":"A","action":"KEEP","new_text":null,"rationale":null}',
            raw_response=None,
            client_latency_ms=0,
        )
        mock_parse.return_value = {
            "private_thoughts": "A",
            "action": "KEEP",
            "new_text": None,
            "rationale": None,
        }

        # Create player with initial history (from propose)
        player = LLMPlayer("TestPlayer", model_config)
        player.turn_history = [
            ChatMessage(role="system", content="Proposer system prompt"),
            ChatMessage(
                role="assistant", content="Original proposal response"
            ),
        ]

        discussions = [Discussion(player_name="Alice", text="Good proposal.")]
        player.revise(proposal, discussions, game_state, rules)

        # Verify PromptBuilder.build_revision_instruction called correctly
        call = mock_prompt_builder_instance.build_revision_instruction
        call.assert_called_once_with(
            discussions=discussions,
            personality="friendly",
        )

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_revision_response")
    def test_revise_retries_on_illegal_revised_proposal(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        proposal,
        rules,
    ):
        """Validator raises ValueError on MODIFY; retries and succeeds."""
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance
        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance
        pb = mock_prompt_builder_instance
        pb.build_revision_instruction.return_value = ChatMessage(
            role="user", content="revise instruction"
        )

        good_data = {
            "private_thoughts": "t",
            "action": "MODIFY",
            "type": "Add",
            "new_text": "Fixed rule text",
            "rationale": "better",
        }
        r = CompletionResult
        mock_api_instance.get_completion.side_effect = [
            r(text="bad", raw_response=None, client_latency_ms=0),
            r(text="good", raw_response=None, client_latency_ms=0),
        ]
        mock_parse.return_value = good_data

        validator_calls: list = []

        def validator(data: dict) -> None:
            validator_calls.append(data)
            if data.get("action") == "MODIFY" and len(validator_calls) == 1:
                raise ValueError("Cannot amend immutable rule 101.")

        player = LLMPlayer("TestPlayer", model_config)
        player.turn_history = [ChatMessage(role="system", content="sys")]
        result = player.revise(
            proposal, [], game_state, rules, post_parse_validator=validator
        )

        assert result is not None
        assert result is not proposal  # MODIFY returned new proposal
        assert mock_api_instance.get_completion.call_count == 2
        assert len(validator_calls) == 2

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_revision_response")
    def test_revise_legality_exhaustion_returns_original_proposal(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        proposal,
        rules,
    ):
        """When all MODIFY attempts fail legality, revise() falls back to KEEP
        (returns original proposal)."""
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance
        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance
        pb = mock_prompt_builder_instance
        pb.build_revision_instruction.return_value = ChatMessage(
            role="user", content="revise instruction"
        )

        mock_parse.return_value = {
            "private_thoughts": "t",
            "action": "MODIFY",
            "type": "Add",
            "new_text": "Illegal text",
            "rationale": "r",
        }
        max_retries = 3
        mock_api_instance.get_completion.return_value = CompletionResult(
            text="response", raw_response=None, client_latency_ms=0
        )
        validator = MagicMock(side_effect=ValueError("Rule 999 not found."))

        player = LLMPlayer("TestPlayer", model_config)
        player.tuning.max_revise_retries = max_retries
        player.turn_history = [ChatMessage(role="system", content="sys")]

        result = player.revise(
            proposal, [], game_state, rules, post_parse_validator=validator
        )

        # Exhaustion fallback: return original proposal (KEEP)
        assert result is proposal
        assert mock_api_instance.get_completion.call_count == max_retries

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_revision_response")
    def test_revise_inconsistent_modify_without_validator_keeps_original(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        rules,
    ):
        """An illegal MODIFY with no validator falls back to KEEP.

        The parser accepts AMEND with null text. The consistency check
        then rejects it. Without a post_parse_validator that check runs
        after the retry loop, and revise() returns the original proposal
        instead of raising.
        """
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance
        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance
        pb = mock_prompt_builder_instance
        pb.build_revision_instruction.return_value = ChatMessage(
            role="user", content="revise instruction"
        )
        repeal = Proposal(
            proposer_name="Alice",
            move_number=1,
            type=ProposalType.REPEAL,
            proposal_id="301",
            target_rule_id="206",
            new_text=None,
            rationale="Repeal rule 206",
        )
        mock_parse.return_value = {
            "private_thoughts": "amend instead",
            "action": "MODIFY",
            "type": "Amend",
            "new_text": None,
            "rationale": "Let's amend Rule 206 rather than repeal it.",
        }
        mock_api_instance.get_completion.return_value = CompletionResult(
            text="response", raw_response=None, client_latency_ms=0
        )

        player = LLMPlayer("TestPlayer", model_config)
        player.turn_history = [ChatMessage(role="system", content="sys")]

        result = player.revise(repeal, [], game_state, rules)

        assert result is repeal
        assert result.type == ProposalType.REPEAL
        assert result.new_text is None
        assert mock_api_instance.get_completion.call_count == 1


class TestLLMPlayerStatefulHistory:
    """Tests for stateful conversation history management."""

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_proposal_response")
    def test_propose_initializes_history(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        rules,
    ):
        """propose() initializes turn_history with [System, User, Asst]."""
        # Setup mocks
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance

        mock_system_message = ChatMessage(
            role="system", content="Proposer system prompt"
        )
        pb = mock_prompt_builder_instance
        pb.build_proposer_system_message.return_value = (
            mock_system_message,
            ChatMessage(role="user", content="Proposer user prompt"),
        )

        valid_response = """{
            "private_thoughts": "Analysis",
            "type": "Add",
            "target_rule_id": null,
            "new_text": "New rule",
            "rationale": "Reason"
        }"""
        mock_api_instance.get_completion.return_value = CompletionResult(
            text=valid_response, raw_response=None, client_latency_ms=0
        )

        mock_parse.return_value = {
            "private_thoughts": "Analysis",
            "type": "Add",
            "target_rule_id": None,
            "new_text": "New rule",
            "rationale": "Reason",
        }

        # Create player
        player = LLMPlayer("TestPlayer", model_config)

        # Initially history should be empty
        assert player.turn_history == []

        # Call propose
        player.propose(game_state, rules)

        # After propose, history should have [System, User, Assistant]
        assert len(player.turn_history) == 3
        assert player.turn_history[0].role == "system"
        assert player.turn_history[0].content == "Proposer system prompt"
        assert player.turn_history[1].role == "user"
        assert player.turn_history[2].role == "assistant"
        assert player.turn_history[2].content == valid_response

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_revision_response")
    def test_revise_extends_history(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        proposal,
        rules,
    ):
        """Test that revise() extends the existing history, not replaces it."""
        # Setup mocks
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance

        mock_revision_instruction = ChatMessage(
            role="user", content="Revision instruction with discussions"
        )
        pb = mock_prompt_builder_instance
        pb.build_revision_instruction.return_value = mock_revision_instruction

        revision_response = """{
            "private_thoughts": "I will keep my proposal",
            "action": "KEEP",
            "new_text": null,
            "rationale": null
        }"""
        mock_api_instance.get_completion.return_value = CompletionResult(
            text=revision_response, raw_response=None, client_latency_ms=0
        )

        mock_parse.return_value = {
            "private_thoughts": "I will keep my proposal",
            "action": "KEEP",
            "new_text": None,
            "rationale": None,
        }

        # Create player and manually set up initial history (from propose)
        player = LLMPlayer("TestPlayer", model_config)
        initial_system = ChatMessage(
            role="system", content="Proposer system prompt"
        )
        initial_assistant = ChatMessage(
            role="assistant", content="Original proposal JSON response"
        )
        player.turn_history = [initial_system, initial_assistant]

        # Call revise
        discussions = [Discussion(player_name="Alice", text="Good proposal.")]
        player.revise(proposal, discussions, game_state, rules)

        # After revise, history should have grown:
        # [System, Assistant(prop), User(revision_inst), Assistant(rev)]
        assert len(player.turn_history) == 4
        assert player.turn_history[0].role == "system"
        assert player.turn_history[1].role == "assistant"
        assert player.turn_history[2].role == "user"
        assert (
            player.turn_history[2].content
            == "Revision instruction with discussions"
        )
        assert player.turn_history[3].role == "assistant"
        assert player.turn_history[3].content == revision_response

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_vote_response")
    def test_vote_extends_history(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        proposal,
        rules,
    ):
        """Test that vote() extends the existing history, not replaces it."""
        # Setup mocks
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance

        mock_vote_instruction = ChatMessage(
            role="user", content="Vote instruction with proposal"
        )
        mock_prompt_builder_instance.build_vote_instruction.return_value = (
            mock_vote_instruction
        )

        vote_response = """{
            "private_thoughts": "I will vote yes",
            "public_reason": "Good proposal",
            "vote": "YES"
        }"""
        mock_api_instance.get_completion.return_value = CompletionResult(
            text=vote_response, raw_response=None, client_latency_ms=0
        )

        mock_parse.return_value = {
            "private_thoughts": "I will vote yes",
            "public_reason": "Good proposal",
            "vote": "YES",
        }

        # Create player and manually set up initial history (from discuss)
        player = LLMPlayer("TestPlayer", model_config)
        initial_system = ChatMessage(
            role="system", content="Discusser system prompt"
        )
        initial_assistant = ChatMessage(
            role="assistant", content="Discussion JSON response"
        )
        player.turn_history = [initial_system, initial_assistant]

        # Call vote
        player.vote(proposal, game_state, rules)

        # After vote, history should have grown:
        # [System, Assistant(discuss), User(vote_instruction), Assistant(vote)]
        assert len(player.turn_history) == 4
        assert player.turn_history[0].role == "system"
        assert player.turn_history[1].role == "assistant"
        assert player.turn_history[2].role == "user"
        assert (
            player.turn_history[2].content == "Vote instruction with proposal"
        )
        assert player.turn_history[3].role == "assistant"
        assert player.turn_history[3].content == vote_response

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_discussion_response")
    def test_discuss_initializes_history(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        proposal,
        rules,
    ):
        """Test begin_discussion_turn + discuss() give [System, Assistant]."""
        # Setup mocks
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance

        mock_system_message = ChatMessage(
            role="system", content="Discusser system prompt"
        )
        pb = mock_prompt_builder_instance
        pb.build_discusser_system_message.return_value = (
            mock_system_message,
            ChatMessage(role="user", content="Discusser user prompt"),
        )

        valid_response = """{
            "private_thoughts": "Analysis",
            "discussion_text": "I support this"
        }"""
        mock_api_instance.get_completion.return_value = CompletionResult(
            text=valid_response, raw_response=None, client_latency_ms=0
        )

        mock_parse.return_value = {
            "private_thoughts": "Analysis",
            "discussion_text": "I support this",
        }

        # Create player with existing history
        player = LLMPlayer("TestPlayer", model_config)
        player.turn_history = [
            ChatMessage(role="system", content="Old history"),
            ChatMessage(role="assistant", content="Old response"),
        ]

        # begin_discussion_turn resets history; discuss() appends the response
        player.begin_discussion_turn(proposal, game_state, rules)
        player.discuss(proposal, game_state, rules)

        # After the pair, history should be [System, User, Assistant]
        assert len(player.turn_history) == 3
        assert player.turn_history[0].role == "system"
        assert player.turn_history[0].content == "Discusser system prompt"
        assert player.turn_history[1].role == "user"
        assert player.turn_history[2].role == "assistant"
        assert player.turn_history[2].content == valid_response

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_proposal_response")
    def test_propose_resets_existing_history(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        rules,
    ):
        """Test that propose() resets any existing history."""
        # Setup mocks
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance

        mock_system_message = ChatMessage(
            role="system", content="New proposer system prompt"
        )
        pb = mock_prompt_builder_instance
        pb.build_proposer_system_message.return_value = (
            mock_system_message,
            ChatMessage(role="user", content="Proposer user prompt"),
        )

        mock_api_instance.get_completion.return_value = CompletionResult(
            text='{"type": "Add", ...}', raw_response=None, client_latency_ms=0
        )
        mock_parse.return_value = {
            "private_thoughts": "Analysis",
            "type": "Add",
            "target_rule_id": None,
            "new_text": "New rule",
            "rationale": "Reason",
        }

        # Create player with existing history (should be reset)
        player = LLMPlayer("TestPlayer", model_config)
        player.turn_history = [
            ChatMessage(role="system", content="Old history"),
            ChatMessage(role="assistant", content="Old response"),
            ChatMessage(role="user", content="Old user message"),
        ]

        # Call propose
        player.propose(game_state, rules)

        # After propose, old history should be gone, replaced with new
        assert len(player.turn_history) == 3
        assert player.turn_history[0].role == "system"
        assert player.turn_history[0].content == "New proposer system prompt"
        assert player.turn_history[1].role == "user"

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_proposal_response")
    def test_propose_continue_turn_preserves_history(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        game_state,
        rules,
    ):
        """Test pivot propose keeps history when continue_turn=True."""
        mock_api_instance = MagicMock()
        mock_api_client_class.return_value = mock_api_instance

        mock_prompt_builder_instance = MagicMock()
        mock_prompt_builder_class.return_value = mock_prompt_builder_instance
        proposer_system = ChatMessage(
            role="system", content="Proposer system prompt"
        )
        proposer_user = ChatMessage(
            role="user", content="Proposer user prompt"
        )
        (
            mock_prompt_builder_instance.build_proposer_system_message.return_value
        ) = (proposer_system, proposer_user)

        valid_response = (
            '{"private_thoughts":"p","type":"Add",'
            '"target_rule_id":null,"new_text":"Pivot","rationale":"r"}'
        )
        mock_api_instance.get_completion.return_value = CompletionResult(
            text=valid_response, raw_response=None, client_latency_ms=0
        )
        mock_parse.return_value = {
            "private_thoughts": "p",
            "type": "Add",
            "target_rule_id": None,
            "new_text": "Pivot",
            "rationale": "r",
        }

        player = LLMPlayer("TestPlayer", model_config)
        player.turn_history = [
            ChatMessage(role="system", content="Existing proposer system"),
            ChatMessage(role="assistant", content="First proposal"),
            ChatMessage(role="user", content="Withdrawal pivot instruction"),
        ]

        player.propose(game_state, rules, continue_turn=True)

        assert len(player.turn_history) == 4
        assert player.turn_history[0].content == "Existing proposer system"
        assert player.turn_history[-1].role == "assistant"

    def test_note_withdrawal_for_retry_appends_pivot_instruction(
        self,
        model_config,
    ):
        """Test withdrawal retry hook appends a user pivot message."""
        player = LLMPlayer("TestPlayer", model_config)
        player.turn_history = [ChatMessage(role="system", content="S")]

        player.note_withdrawal_for_retry(
            discussions=[Discussion(player_name="Bob", text="Too vague")],
            withdrawal_attempt=1,
            max_withdrawal_retries=2,
        )

        assert len(player.turn_history) == 2
        assert player.turn_history[-1].role == "user"
        assert "withdrawn" in player.turn_history[-1].content.lower()


# =====================================================================
# REQ-4: No duplicate private-thoughts DEBUG logging
# =====================================================================


class TestNoDuplicatePrivateThoughtsLog:
    """
    REQ-4: Private thoughts must not be emitted as a separate DEBUG log.

    The full LLM response (which contains the private_thoughts field) is
    already logged at INFO level.  The additional logger.debug() calls in
    discuss(), vote(), and revise() were removed to prevent duplication.
    These tests confirm the DEBUG record is absent for each method.
    """

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_discussion_response")
    def test_discuss_does_not_emit_debug_private_thoughts(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        proposal,
        game_state,
        rules,
        caplog,
    ):
        """discuss() must not emit a separate DEBUG log for private_thoughts."""  # noqa: E501
        import logging

        mock_api = mock_api_client_class.return_value
        mock_api.get_completion.return_value = CompletionResult(
            text='{"x":"y"}', raw_response=None, client_latency_ms=0
        )
        mock_parse.return_value = {
            "private_thoughts": "secret strategy",
            "discussion_text": "public comment",
        }

        player = LLMPlayer("Bob", model_config)
        player.turn_history = [ChatMessage(role="system", content="sys")]

        with caplog.at_level(
            logging.DEBUG, logger="src.nomic_engine.players.llm_player"
        ):
            player.discuss(proposal, game_state, rules)

        debug_records = [
            r for r in caplog.records if r.levelno == logging.DEBUG
        ]
        # private_thoughts value must not appear in any DEBUG record
        for record in debug_records:
            assert "secret strategy" not in record.message

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_vote_response")
    def test_vote_does_not_emit_debug_private_thoughts(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        proposal,
        game_state,
        rules,
        caplog,
    ):
        """vote() must not emit a separate DEBUG log for private_thoughts."""
        import logging

        mock_api = mock_api_client_class.return_value
        mock_api.get_completion.return_value = CompletionResult(
            text='{"x":"y"}', raw_response=None, client_latency_ms=0
        )
        mock_pb = mock_prompt_builder_class.return_value
        mock_pb.build_vote_instruction.return_value = ChatMessage(
            role="user", content="vote?"
        )
        mock_parse.return_value = {
            "private_thoughts": "my secret vote reasoning",
            "public_reason": "I agree",
            "vote": "YES",
        }

        player = LLMPlayer("Bob", model_config)
        player.turn_history = [ChatMessage(role="system", content="sys")]

        with caplog.at_level(
            logging.DEBUG, logger="src.nomic_engine.players.llm_player"
        ):
            player.vote(proposal, game_state, rules)

        debug_records = [
            r for r in caplog.records if r.levelno == logging.DEBUG
        ]
        for record in debug_records:
            assert "my secret vote reasoning" not in record.message

    @patch("src.nomic_engine.players.llm_player.PromptBuilder")
    @patch("src.nomic_engine.players.llm_player.create_api_client")
    @patch("src.nomic_engine.players.llm_player.parse_revision_response")
    def test_revise_does_not_emit_debug_private_thoughts(
        self,
        mock_parse,
        mock_api_client_class,
        mock_prompt_builder_class,
        model_config,
        proposal,
        game_state,
        rules,
        caplog,
    ):
        """revise() must not emit a separate DEBUG log for private_thoughts."""
        import logging

        mock_api = mock_api_client_class.return_value
        mock_api.get_completion.return_value = CompletionResult(
            text='{"x":"y"}', raw_response=None, client_latency_ms=0
        )
        mock_pb = mock_prompt_builder_class.return_value
        mock_pb.build_revision_instruction.return_value = ChatMessage(
            role="user", content="revise?"
        )
        mock_parse.return_value = {
            "private_thoughts": "hidden revision thoughts",
            "action": "KEEP",
        }

        player = LLMPlayer("Bob", model_config)
        player.turn_history = [ChatMessage(role="system", content="sys")]

        with caplog.at_level(
            logging.DEBUG, logger="src.nomic_engine.players.llm_player"
        ):
            player.revise(proposal, [], game_state, rules)

        debug_records = [
            r for r in caplog.records if r.levelno == logging.DEBUG
        ]
        for record in debug_records:
            assert "hidden revision thoughts" not in record.message


class TestLLMPlayerMemory:
    """Tests for LLMPlayer memory manager integration."""

    @pytest.fixture
    def model_config(self):
        return ModelDefinition(
            id="test-model",
            provider="local",
            api_model_id="http://localhost:11434",
            env_key_name=None,
        )

    @patch("src.nomic_engine.players.llm_player.create_api_client")
    def test_read_own_memory_returns_empty_when_no_manager(
        self, mock_create_api_client, model_config
    ):
        """_read_own_memory() returns '' when memory_manager is None."""
        mock_create_api_client.return_value = MagicMock()
        player = LLMPlayer("Alice", model_config)
        assert player.memory_manager is None
        assert player._read_own_memory() == ""

    @patch("src.nomic_engine.players.llm_player.create_api_client")
    def test_read_own_memory_delegates_to_manager(
        self, mock_create_api_client, model_config
    ):
        """_read_own_memory() calls memory_manager.read(player_name)."""
        mock_create_api_client.return_value = MagicMock()
        mock_manager = MagicMock()
        mock_manager.read.return_value = "# Alice's Memory\n\nSome notes."

        player = LLMPlayer("Alice", model_config, memory_manager=mock_manager)
        result = player._read_own_memory()

        mock_manager.read.assert_called_once_with("Alice")
        assert result == "# Alice's Memory\n\nSome notes."


@patch("src.nomic_engine.players.llm_player.create_api_client")
def test_vote_seeds_context_when_discussion_was_skipped(
    mock_create_api_client: MagicMock,
    model_config: ModelDefinition,
    game_state: GameState,
    proposal: Proposal,
    rules: list[Rule],
) -> None:
    """A voter with empty history still receives this turn's system context."""
    mock_api = MagicMock()
    mock_create_api_client.return_value = mock_api
    mock_api.get_completion.return_value = CompletionResult(
        text=(
            '{"private_thoughts": "ok", "public_reason": "fine", '
            '"vote": "YES"}'
        ),
        raw_response=None,
        client_latency_ms=0,
    )
    player = LLMPlayer("Bob", model_config)
    assert player.turn_history == []

    vote = player.vote(proposal, game_state, rules)

    assert vote.vote == "YES"
    sent = mock_api.get_completion.call_args[0][0]
    assert sent[0].role == "system"
    assert "ALL CURRENT RULES" in sent[0].content
    assert any(message.role == "user" for message in sent)


@patch("src.nomic_engine.players.llm_player.create_api_client")
def test_continue_discussion_keeps_prior_vote_history(
    mock_create_api_client: MagicMock,
    model_config: ModelDefinition,
    game_state: GameState,
    proposal: Proposal,
    rules: list[Rule],
) -> None:
    """An extra discussion round appends instead of wiping the vote."""
    mock_create_api_client.return_value = MagicMock()
    player = LLMPlayer("Bob", model_config)
    player.turn_history = [
        ChatMessage(role="system", content="System prompt from discuss"),
        ChatMessage(role="user", content="Vote instruction"),
        ChatMessage(role="assistant", content='{"vote": "YES"}'),
    ]

    player.continue_discussion_turn(
        proposal,
        game_state,
        rules,
        step_guidance="Discuss the vote outcome.",
    )

    assert player.turn_history[0].content == "System prompt from discuss"
    assert player.turn_history[1].content == "Vote instruction"
    assert player.turn_history[2].content == '{"vote": "YES"}'
    assert player.turn_history[-1].role == "user"
    assert "Discuss the vote outcome." in player.turn_history[-1].content
