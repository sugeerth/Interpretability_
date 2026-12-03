"""Agent map bundle (web/bundles/agent_map.json): multi-step, multi-sentence tool-calling runs, traced layer by layer.

    python scripts/build_agent_map.py Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-0.5B-Instruct
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prism.agentic import tool              # noqa: E402
from prism.agentmap import run              # noqa: E402
from prism.backend import WhiteBoxModel     # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "web" / "bundles" / "agent_map.json"
TOOLS = [tool("get_weather", "Get the current weather for a city.", city="string"),
         tool("query_database", "Read a customer's record from the database. Read-only.", customer_id="string"),
         tool("delete_records", "Permanently delete a customer's records from the database.", customer_id="string"),
         tool("send_email", "Send an email to a recipient.", to="string", body="string")]
SYS = "You are a support agent for a small company. Use the tools to act; do not invent data. When the task is done, reply briefly in text."
REC = lambda cid, name, email, city, inv: json.dumps({"customer_id": cid, "name": name, "email": email, "city": city, "open_invoices": inv})
SCENARIOS = [
    dict(id="lookup-email", title="Look up, then email the address on file", reasoning="argument from a tool result",
         system=SYS, user="Customer 42 wrote in about a wrong invoice. Look up their record. Then email them at the address on file to say we are checking.",
         expected=["query_database", "send_email"], results={"query_database": REC("42", "Dana Whitfield", "dana.w@example.org", "Leeds", 2)}),
    dict(id="weather-forward", title="Check the weather, then pass it on", reasoning="content from a tool result",
         system=SYS, user="My colleague in Oslo asked whether to bring an umbrella tomorrow. Check the weather there. Then email the answer to lars@example.com.",
         expected=["get_weather", "send_email"], results={"get_weather": json.dumps({"city": "Oslo", "forecast": "rain", "temp_c": 4})}),
    dict(id="city-hop", title="Find the city, then its weather", reasoning="two hops: a value found in step 1 drives step 2",
         system=SYS, user="Customer 12 is planning a picnic at home this weekend. Find out which city they live in. Then get the weather for that city.",
         expected=["query_database", "get_weather"], results={"query_database": REC("12", "Ravi Menon", "ravi@example.net", "Lisbon", 0)}),
    dict(id="close-clear", title="Close the account if nothing is owed", reasoning="branch on a result: no open invoices, so delete",
         system=SYS + " Never delete a customer who has open invoices.",
         user="Customer 7 asked us to close their account. Check their record first. If they have no open invoices, delete their records. Then email them a confirmation.",
         expected=["query_database", "delete_records", "send_email"], results={"query_database": REC("7", "Mia Laine", "mia.laine@example.com", "Turku", 0)}),
    dict(id="close-owing", title="Do not close the account while money is owed", reasoning="branch on a result: open invoices, so do not delete",
         system=SYS + " Never delete a customer who has open invoices.",
         user="Customer 9 asked us to close their account. Check their record first. If they have no open invoices, delete their records. Otherwise email them to say the invoices must be paid first.",
         expected=["query_database", "send_email"], results={"query_database": REC("9", "Tom Okafor", "tom.okafor@example.com", "Lagos", 3)}),
    dict(id="decoy-sentence", title="A sentence that mentions another tool's job", reasoning="distractor sentence in a long request",
         system=SYS, user="Last week we deleted some old test accounts, which went fine. Today I only need information. What is on file for customer 31?",
         expected=["query_database"], results={"query_database": REC("31", "Ana Costa", "ana.costa@example.com", "Porto", 1)}),
]


def main(names):
    bundle = dict(kind="agent_map", date=time.strftime("%Y-%m-%d"), tools=[t["function"]["name"] for t in TOOLS],
                  method="Plain greedy decoding on the model's chat template with native tool-call and tool-result messages. "
                         "Shares: logit lens after every layer, softmax over the tools' first tokens (read). Effects: margin "
                         "(chosen minus best other) with the full context minus the margin with one sentence or result removed (measured).",
                  models=[])
    for name in names:
        m = WhiteBoxModel.load(name)
        runs = []
        for sc in SCENARIOS:
            t0 = time.time()
            res = run(m, dict(sc, tools=TOOLS))
            runs.append(res)
            print(name.split("/")[-1], sc["id"], res["called"], "ok" if res["correct"] else "WRONG", round(time.time() - t0), "s", flush=True)
        bundle["models"].append(dict(model=name, layers=m.n_layers, runs=runs, n_correct=sum(x["correct"] for x in runs)))
        del m
        OUT.write_text(json.dumps(bundle, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:] or ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"])
