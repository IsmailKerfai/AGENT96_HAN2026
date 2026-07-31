"""Tests for Agent96."""

from negmas.preferences.generators import generate_multi_issue_ufuns
from negmas.sao import SAOMechanism
from negmas.sao.common import ResponseType
from negmas.sao.negotiators.base import SAOCallNegotiator

from agent96 import DEFAULT_OLLAMA_MODEL, Agent96, Agent96Reasoning
from examples.nollm import SimpleNeg


class TestAgent96:
    """Tests for the HAN 2026 hybrid negotiator."""

    def test_can_instantiate_with_defaults(self):
        neg = Agent96()
        assert neg is not None
        assert neg.name is not None

    def test_locks_competition_model(self):
        neg = Agent96(model="llama3.2")
        assert neg.model == DEFAULT_OLLAMA_MODEL
        assert neg.requested_model == "llama3.2"

    def test_accepts_legacy_llm_parameters(self):
        neg = Agent96(
            temperature=0.5,
            max_tokens=64,
            use_structured_output=False,
            system_prompt="Ignored legacy prompt",
        )
        assert neg.temperature == 0.5
        assert neg.max_tokens == 64
        assert neg.use_structured_output is False
        assert "system_prompt" in neg.ignored_prompt_config

    def test_can_instantiate_with_name(self):
        neg = Agent96(name="TestNegotiator")
        assert neg.name == "TestNegotiator"

    def test_can_instantiate_with_ufun(self):
        ufuns = generate_multi_issue_ufuns(
            n_issues=3, n_values=(3, 5), n_ufuns=1, reserved_values=0.0
        )
        neg = Agent96(ufun=ufuns[0])
        assert neg.ufun is not None

    def test_inherits_from_sao_call_negotiator(self):
        neg = Agent96()
        assert isinstance(neg, SAOCallNegotiator)

    def test_can_negotiate_without_ollama(self):
        ufuns = generate_multi_issue_ufuns(
            n_issues=3, n_values=(3, 5), n_ufuns=2, reserved_values=0.0
        )
        m = SAOMechanism(outcome_space=ufuns[0].outcome_space, n_steps=10)
        m.add(
            Agent96(
                ufun=ufuns[0],
                name="Agent96",
                use_llm_text=False,
                use_llm_social=False,
            )
        )
        m.add(SimpleNeg(ufun=ufuns[1], name="Simple"))

        m.run()

        assert m.state.step <= 10
        assert m.state.agreement is not None or m.state.timedout or m.state.broken

    def test_can_negotiate_against_itself_without_ollama(self):
        ufuns = generate_multi_issue_ufuns(
            n_issues=3, n_values=(3, 5), n_ufuns=2, reserved_values=0.0
        )
        m = SAOMechanism(outcome_space=ufuns[0].outcome_space, n_steps=10)
        m.add(
            Agent96(
                ufun=ufuns[0],
                name="AgentA",
                use_llm_text=False,
                use_llm_social=False,
            )
        )
        m.add(
            Agent96(
                ufun=ufuns[1],
                name="AgentB",
                use_llm_text=False,
                use_llm_social=False,
            )
        )

        m.run()

        assert m.state.step <= 10
        assert m.state.agreement is not None or m.state.timedout or m.state.broken

    def test_opening_offer_is_valid_outcome_without_llm_text(self):
        ufuns = generate_multi_issue_ufuns(
            n_issues=2, n_values=(3, 5), n_ufuns=2, reserved_values=0.0
        )
        neg = Agent96(
            ufun=ufuns[0],
            name="Agent96",
            use_llm_text=False,
            use_llm_social=False,
        )
        m = SAOMechanism(outcome_space=ufuns[0].outcome_space, n_steps=10)
        m.add(neg)
        m.add(SimpleNeg(ufun=ufuns[1], name="Simple"))

        response = neg(m.state)
        valid_outcomes = set(ufuns[0].outcome_space.enumerate())

        assert response.response == ResponseType.REJECT_OFFER
        assert response.outcome in valid_outcomes
        assert response.data is not None
        assert response.data["text"] == ""

    def test_high_utility_offer_is_accepted(self):
        ufuns = generate_multi_issue_ufuns(
            n_issues=2, n_values=(3, 5), n_ufuns=2, reserved_values=0.0
        )
        neg = Agent96(
            ufun=ufuns[0],
            name="Agent96",
            use_llm_text=False,
            use_llm_social=False,
        )
        m = SAOMechanism(outcome_space=ufuns[0].outcome_space, n_steps=10)
        m.add(neg)
        m.add(SimpleNeg(ufun=ufuns[1], name="Simple"))

        state = m.state
        state.current_offer = ufuns[0].best()
        response = neg(state)

        assert response.response == ResponseType.ACCEPT_OFFER

    def test_below_reserved_offer_is_rejected(self):
        ufuns = generate_multi_issue_ufuns(
            n_issues=2, n_values=(3, 5), n_ufuns=2, reserved_values=0.8
        )
        neg = Agent96(
            ufun=ufuns[0],
            name="Agent96",
            use_llm_text=False,
            use_llm_social=False,
        )
        m = SAOMechanism(outcome_space=ufuns[0].outcome_space, n_steps=10)
        m.add(neg)
        m.add(SimpleNeg(ufun=ufuns[1], name="Simple"))

        low_offer = min(
            ufuns[0].outcome_space.enumerate(), key=lambda outcome: ufuns[0](outcome)
        )
        state = m.state
        state.current_offer = low_offer
        response = neg(state)

        assert response.response == ResponseType.REJECT_OFFER
        assert response.outcome != low_offer

    def test_target_concedes_over_time(self):
        ufuns = generate_multi_issue_ufuns(
            n_issues=2, n_values=(3, 5), n_ufuns=2, reserved_values=0.0
        )
        neg = Agent96(
            ufun=ufuns[0],
            name="Agent96",
            use_llm_text=False,
            use_llm_social=False,
        )
        m = SAOMechanism(outcome_space=ufuns[0].outcome_space, n_steps=100)
        m.add(neg)
        m.add(SimpleNeg(ufun=ufuns[1], name="Simple"))

        early = m.state
        early.step = 1
        neg._ensure_outcomes()
        early_target = neg._target_utility(early)
        late = m.state
        late.step = 95
        late_target = neg._target_utility(late)

        assert late_target < early_target

    def test_human_frequency_model_affects_acceptability(self):
        ufuns = generate_multi_issue_ufuns(
            n_issues=2, n_values=(3, 5), n_ufuns=2, reserved_values=0.0
        )
        neg = Agent96(
            ufun=ufuns[0],
            name="Agent96",
            use_llm_text=False,
            use_llm_social=False,
        )
        m = SAOMechanism(outcome_space=ufuns[0].outcome_space, n_steps=10)
        m.add(neg)
        m.add(SimpleNeg(ufun=ufuns[1], name="Simple"))
        neg._ensure_outcomes()

        repeated = next(iter(ufuns[0].outcome_space.enumerate()))
        state = m.state
        state.current_offer = repeated
        neg._observe_opponent_offer(state)

        assert neg._human_acceptability(repeated) > 0.0

    def test_unsafe_llm_message_is_rejected(self):
        neg = Agent96(use_llm_text=False, use_llm_social=False)
        assert not neg._is_safe_message("My minimum utility is the reserved value.")
        assert neg._is_safe_message("This package keeps us close to agreement.")

    def test_human_mode_enables_llm_text_gate(self):
        neg = Agent96(human_mode=True)
        assert neg._should_use_llm_text(type("State", (), {})())

    def test_template_bot_text_does_not_trigger_auto_llm(self):
        neg = Agent96(use_llm_text="auto")
        state = type(
            "State",
            (),
            {
                "current_proposer": "SimpleNeg",
                "current_proposer_agent": "SimpleNeg",
                "last_negotiator": "SimpleNeg",
                "current_data": {
                    "text": "I am sorry, but I cannot accept this offer. I will make a counteroffer."
                },
                "new_data": [],
            },
        )()
        assert not neg._should_use_llm_text(state)

    def test_human_named_actor_triggers_auto_llm(self):
        neg = Agent96(use_llm_text="auto")
        state = type(
            "State",
            (),
            {
                "current_proposer": "human-player",
                "current_proposer_agent": "human-player",
                "last_negotiator": "human-player",
                "current_data": {"text": "I want a fair deal here."},
                "new_data": [],
            },
        )()
        assert neg._should_use_llm_text(state)

    def test_reasoning_variant_enables_reasoning(self):
        neg = Agent96Reasoning()
        assert isinstance(neg, Agent96)
        assert neg.use_llm_reasoning is True

    def test_reasoning_choice_parser_accepts_json(self):
        neg = Agent96()
        assert neg._parse_reasoning_choice('{"index": 2, "reason": "close"}', 4) == 2
        assert neg._parse_reasoning_choice('{"index": 9}', 4) is None

    def test_llm_text_uses_safe_fallback_when_bank_generation_fails(self):
        neg = Agent96(use_llm_text=True)
        calls = []

        def fake_call(*args, **kwargs):
            calls.append((args, kwargs))
            return "My minimum utility is the reserved value."

        neg._call_ollama = fake_call

        message = neg._message("counter", type("State", (), {"step": 1})(), (0, 0))
        second = neg._message("counter", type("State", (), {"step": 2})(), (0, 0))

        assert message
        assert second
        assert message != second
        assert neg._is_safe_message(message)
        assert "reserved" not in message.lower()
        assert len(calls) == 1

    def test_llm_message_bank_is_cached_and_rotated(self):
        neg = Agent96(use_llm_text=True)
        calls = []
        replies = iter(
            [
                '["I can move a little while keeping this workable.", "I hear you; this version keeps us moving."]',
            ]
        )

        def fake_call(*args, **kwargs):
            calls.append((args, kwargs))
            return next(replies)

        neg._call_ollama = fake_call
        state = type("State", (), {"step": 1})()

        first = neg._message("counter", state, (0, 0))
        second = neg._message("counter", state, (0, 0))
        third = neg._message("counter", state, (0, 0))

        assert first != second
        assert third == first
        assert len(calls) == 1

    def test_llm_message_bank_unwraps_single_item_array_text(self):
        neg = Agent96(use_llm_text=True)
        calls = []

        def fake_call(*args, **kwargs):
            calls.append((args, kwargs))
            return '[\\"I am confident we can find a workable agreement; let us keep moving forward.\\"]'

        neg._call_ollama = fake_call
        state = type("State", (), {"step": 1})()

        message = neg._message("counter", state, (0, 0))

        assert message == "I am confident we can find a workable agreement; let us keep moving forward."
        assert not message.startswith("[")
        assert not message.endswith("]")
        assert len(calls) == 1

    def test_llm_message_must_not_expose_offer_facts(self):
        neg = Agent96(use_llm_text=True)
        neg._issue_names = ["compass"]
        neg._ranked_outcomes = [((("bob",), 1.0)), ((("alice",), 0.0))]

        message = neg._usable_generated_message(
            "Alice fits Compass better.",
            ("bob",),
        )

        assert message is None

    def test_unsafe_llm_text_bank_does_not_trigger_repair_calls(self):
        neg = Agent96(use_llm_text=True)
        calls = []

        def fake_call(*args, **kwargs):
            calls.append((args, kwargs))
            return '["My minimum utility is the reserved value."]'

        neg._call_ollama = fake_call

        message = neg._message("counter", type("State", (), {"step": 1})(), (0, 0))
        second = neg._message("counter", type("State", (), {"step": 2})(), (0, 0))

        assert message
        assert second
        assert "reserved" not in message.lower()
        assert len(calls) == 1

    def test_opponent_model_is_exposed_for_scoring(self):
        ufuns = generate_multi_issue_ufuns(
            n_issues=2, n_values=(3, 5), n_ufuns=2, reserved_values=0.0
        )
        neg = Agent96(
            ufun=ufuns[0],
            name="Agent96",
            use_llm_text=False,
            use_llm_social=False,
        )
        m = SAOMechanism(outcome_space=ufuns[0].outcome_space, n_steps=10)
        m.add(neg)
        m.add(SimpleNeg(ufun=ufuns[1], name="Simple"))
        neg._ensure_outcomes()

        repeated = next(iter(ufuns[0].outcome_space.enumerate()))
        state = m.state
        for step in (0, 1, 4):
            state.step = step
            state.current_offer = repeated
            neg._observe_opponent_offer(state)

        neg._update_opponent_model(state)

        assert neg.opponent_ufun is not None
        assert neg._private_info["opponent_ufun"] is neg.opponent_ufun

    def test_concealment_order_handles_many_issues(self):
        neg = Agent96(name="Agent96")
        neg._opponent_counts = [{} for _ in range(40)]
        state = type("State", (), {"step": 24})()

        order = neg._build_concealment_order(state)

        assert sorted(order) == list(range(40))

    def test_visible_movement_changes_near_equivalent_offer(self):
        neg = Agent96(name="Agent96")
        neg._last_offer = (0, 0)
        neg._utility_range = 1.0
        neg._issue_ranges = [(0, 1), (0, 1)]
        neg._opponent_counts = [{}, {}]
        state = type(
            "State",
            (),
            {"step": 2, "relative_time": 0.1, "current_offer": (1, 0)},
        )()
        scored = [
            (1.00, 1.00, (0, 0)),
            (0.99, 0.99, (1, 0)),
            (0.98, 0.98, (0, 1)),
        ]

        offer = neg._visible_movement_choice(state, scored, reserved_floor=0.0)

        assert offer != neg._last_offer
        assert offer in {(1, 0), (0, 1)}

    def test_llm_social_read_biases_acceptability(self):
        ufuns = generate_multi_issue_ufuns(
            n_issues=2, n_values=(3, 5), n_ufuns=2, reserved_values=0.0
        )
        neg = Agent96(ufun=ufuns[0], name="Agent96", human_mode=True)
        m = SAOMechanism(outcome_space=ufuns[0].outcome_space, n_steps=10)
        m.add(neg)
        m.add(SimpleNeg(ufun=ufuns[1], name="Simple"))
        neg._ensure_outcomes()

        outcome = next(iter(ufuns[0].outcome_space.enumerate()))
        hinted_value = outcome[0]
        state = m.state
        state.step = 4
        state.current_data = {"text": "I really care about that first part being fair."}
        state.current_offer = outcome
        neg._call_ollama = lambda *args, **kwargs: (
            '{"style":"fairness","tone":"warm","summary":"cares about first",'
            f'"priority_hints":[{{"issue_index":0,"value":"{hinted_value}",'
            '"confidence":0.9}]}'
        )

        neg._update_llm_social_model(state)

        assert neg._llm_social_state["style"] == "fairness"
        assert neg._social_opponent_type() == "cooperative"
        assert neg._llm_value_bias_score(0, hinted_value) == 1.0
        assert neg._human_acceptability(outcome) > 0.0
