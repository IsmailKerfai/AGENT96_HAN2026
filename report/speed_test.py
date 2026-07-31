"""Speed test: 3 scenarios x 3 opponents = 9 negotiations, no LLM."""
import time
from main import load_scenarios, calc_scores
from negmas.sao.mechanism import SAOMechanism
from agent96 import Agent96
from examples.nollm import SimpleNeg, BOANeg
from examples.nollm_adapter import TemplateBasedAdapterNegotiator

scenarios = list(zip(["Grocery", "Island", "Trade"], load_scenarios(["Grocery", "Island", "Trade"])))
opponents = [SimpleNeg, BOANeg, TemplateBasedAdapterNegotiator]

t0 = time.perf_counter()
total_runs = 0
for name, scenario in scenarios:
    for opp_cls in opponents:
        agent = Agent96(ufun=scenario.ufuns[1], name="Agent96", id="Agent96")
        opp = opp_cls(ufun=scenario.ufuns[0], name="Opp", id="Opp")
        m = SAOMechanism(n_steps=100, outcome_space=scenario.outcome_space)
        m.add(opp)
        m.add(agent)
        t1 = time.perf_counter()
        m.run()
        dt = time.perf_counter() - t1
        agreed = m.agreement is not None
        scores = calc_scores(m) if agreed else {}
        a96 = scores.get("Agent96", {})
        score = a96.get("Score", "N/A")
        total_runs += 1
        print(f"  {name:8s} vs {opp_cls.__name__:35s} {dt:.3f}s  agreement={agreed}  score={score}")

total = time.perf_counter() - t0
print(f"\n{total_runs} negotiations in {total:.2f}s ({total_runs/total:.1f} runs/sec)")
print(f"Average: {total/total_runs*1000:.0f}ms per negotiation")
print(f"\nLLM text: {agent.use_llm_text}, LLM social: {agent.use_llm_social}, LLM reasoning: {agent.use_llm_reasoning}")
