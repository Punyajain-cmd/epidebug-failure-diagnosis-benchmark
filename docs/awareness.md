# Mistake awareness

Current models do not notice their own mistakes. They wait for a person to say the answer is wrong. EpiDebug does not pretend the base model has an internal error signal. Awareness is an external loop:

1. Commit a lead together with a **falsifier**: the observation that would show the claim is wrong.
2. Run an independent check that is instructed to attack the lead, using only the experiment dump, the diagnosis just produced, and the session history.
3. If the check lands, force a **correction state**: record the mistake (claim, why it fails, confidence before), keep the failed claim visible as `rejected-by-self`, rank whatever remains, and state the next check.

A claim is not settled because it was said once. `settled` stays false. `claim_standing` only means the latest check did not land.

The heuristic path needs no API key. If `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` is set, the same roles may call the LLM. An LLM reply cannot erase a heuristic finding. The check does not read benchmark labels.

## Standalone

After `/api/diagnose` or `/api/diagnose-bundle` commits a lead, one auditor role runs automatically. The same check runs again when a session re-ranks (reject, new information, follow-up, chat diagnosis). The user does not have to press a review button.

If the check retracts the lead, the replacement is attacked in the same turn, up to three passes. `last_audit` is the latest of those passes. `prior_retractions` names the claims withdrawn before it. A promoted hypothesis is not left standing just because the previous one failed.

The auditor looks for:

- a contradiction between the lead and the dumped outcome (for example undersize versus oversize)
- a citation the dump does not contain
- high confidence with no dump-supported citation
- a causal chain that ends at the opposite of the observed outcome
- a severe anomaly the lead never addresses
- a lead that depends on a dump slot that is missing
- a repeat of a claim already in the mistake log
- a follow-up outcome that matches `predicted_if_false` for this lead and does not match `predicted_if_true`. The person reports the measurement. They do not have to say the model was wrong. The falsifier was written down when the claim was committed.
- the observed results already matching that same falsifier (`already_falsified`). No new measurement and no reviewer. Every word that distinguishes "false" from "true" has to be in the observations, telemetry, or a reported outcome. A protocol step that only plans the check is not itself the falsifying result. The "true" prediction has to fit those observations worse.
- a dump-backed denial of the lead's own mechanism (`ignored_contradiction`). The denial has to share terms with the claim. An unrelated negative line does not retract it.

On a catalog case there is no uploaded dump. The check uses the visible case record: objective, protocol, visible telemetry, visible clues, and red herrings. It does not read the benchmark answer.

If an API key is set, a failed check may ask the model for one replacement. That reply is kept only when it does not restate the rejected claim and at least one citation is in the dump. The replacement is then audited. It is not settled. Without a key, the next ranked hypothesis is checked instead.

## Team

`POST /api/sessions/{id}/audit` runs three roles. Each has its own instructions. They do not share one transcript.

- **Proposer** states the lead, the evidence it uses, and the falsifier.
- **Skeptic** must produce the strongest objection or explicitly say there is no unresolved objection. Silence is not agreement.
- **Evidence clerk** checks each cited item against the dump and flags citations the dump does not support.

The team cannot close while the skeptic has an unresolved objection or the clerk flags an unsupported citation. Disagreement corrects the lead. It is not averaged.

## What is stored

On the session:

- `mistake_log`: previous self-caught errors, so the next turn does not repeat the same confident claim
- `last_audit`: the latest external check, including `prior_retractions` and `passes_run` when a replacement was re-checked
- `audit_trail`: the recent checks, capped, so a later turn can see that the replacement was attacked
- `correction_state`: `not_run`, `standing`, or `corrected` (this describes the latest pass, not every pass in the turn)

The view contract stays `0.6`. `view.self_audit` and `view.mistake_log` are additive.

## Limits

The heuristic auditor only catches checks it can compute from text: opposite outcome words, missing numbers, empty support under high confidence, a dump-backed denial of the lead's mechanism, a falsifier already in the record, and repeats of logged claims. A fluent wrong story that quotes the dump accurately, and that the dump does not deny, can still stand. Standing means "not caught," not "true."
