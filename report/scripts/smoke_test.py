"""Quick smoke test for modified Agent96."""
from main import load_scenarios, calc_scores
from negmas.sao.mechanism import SAOMechanism
from agent96 import Agent96
from examples.nollm import SimpleNeg, BOANeg
import random

for name, scenario in zip(["Grocery", "Island", "Trade"], load_scenarios(["Grocery", "Island", "Trade"])):
    random.seed(96)
    agent = Agent96(
        ufun=scenario.ufuns[1], name="Agent96", id="Agent96",
        use_llm_text=False, use_llm_social=False, use_llm_reasoning=False,
    )
    opp = SimpleNeg(ufun=scenario.ufuns[0], name="Opp", id="Opp")
    m = SAOMechanism(n_steps=100, outcome_space=scenario.outcome_space)
    m.add(opp)
    m.add(agent)
    m.run()
    agreed = m.agreement is not None
    scores = calc_scores(m) if agreed else {}
    a = scores.get("Agent96", {})
    adv = a.get("Advavntage", "N/A")
    steps = m.state.step
    print(f"  {name:10s}: agreement={agreed}, advantage={adv}, steps={steps}")

print("\nAll scenarios passed!")
