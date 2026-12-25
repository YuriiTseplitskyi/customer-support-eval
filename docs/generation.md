# How the ground truth is made

`generate/run.py` first samples a specification, then asks the model to write a dialogue that follows it.
The labels come from the specification. Nobody checked by hand that each dialogue really shows them.
The sampling depends only on the seed; the dialogue text does not repeat from run to run.

## Sampling

| Field | Values |
|---|---|
| `scenario` | tariff question 30 %, payment issue 25 %, technical issue 20 %, account access 15 %, refund request 10 % |
| `sub_scenario` | 6 or 7 per scenario, uniform |
| `complexity` | low 50 % (3-5 messages), medium 35 % (6-9), high 15 % (10-13) |
| `outcome` | resolved 75 %, not resolved 15 %, escalated 10 % |
| `conflict_level` | low 70 %, medium 20 %, high 10 % |
| `agent_tone` | polite 60 %, neutral 40 % |
| `mistakes_present` | 20 % overall; always true when the outcome is `not_resolved` |
| `hidden_dissatisfaction` | 15 % of resolved dialogues, never otherwise |

The agent makes one of 40 detailed mistakes (for example `incorrect_timeframe`). Each maps to one of five main
types, which the judges look for: `ignored_question`, `incorrect_info`, `rude_tone`, `no_resolution`,
`unnecessary_escalation`. Weights, the mapping and the scenario bias are in `generate/config.py`.

Mistakes are sampled again until the specification is consistent:

- a resolved dialogue has no `no_resolution`; an unresolved one has `no_resolution` or `ignored_question`;
- `rude_tone` needs a medium or high conflict level;
- a low-complexity dialogue has at most one mistake, others at most three main types.

## Labels

`satisfaction` starts from the outcome: resolved is satisfied, escalated is neutral, not resolved is unsatisfied.
Hidden dissatisfaction or any mistake except `unnecessary_escalation` lowers it: a resolved dialogue becomes
neutral, any other becomes unsatisfied.

`quality_score` starts from 5 (resolved), 3 (escalated) or 2 (not resolved) and loses:

- 2 for each of `rude_tone`, `incorrect_info`, `no_resolution`;
- 1 for each of `ignored_question`, `unnecessary_escalation`;
- 1 for hidden dissatisfaction;
- 1 when the conflict level is high and the agent was rude or ignored a question.

The result is kept in 1-5, at least 4 for a satisfied client and at most 2 for an unsatisfied one.

## Acceptance of a dialogue

Roles alternate, the client starts, no text is empty, and there are at least as many messages as the
specification asks for. A longer dialogue is accepted. A rejected one is generated again with the same
specification, up to `--max_retries` times, and then listed under `failed_records` in the manifest.
