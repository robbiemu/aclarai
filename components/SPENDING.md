# Preparing a later API backfill

No payment or production scope is authorized by this setup. Local follow,
backfill, review and approval never import the paid runner. Service inference
routes are independent.

## Estimate without API calls

With the client installed, print a one-record synthetic example with zero
authorized spend. No server, key or profile is needed.

```sh
aclarai estimate --example
```

Contributors with the adjacent source checkouts can also run
`sh components/preview.sh` from the core repository.

For an authorized scope, make a private copy of
[the sample plan](https://github.com/robbiemu/aclarai/blob/v0.2.0/components/estimate.example.json).
Set the eligibility tag and review the model and budget assumptions. Use the
isolated environment and profile in the workspace guide. The next command reads
only the configured Hindsight broker and initializes a local campaign identity.
It cannot contact OpenAI. Never run it on an unapproved bank.

```sh
aclarai --profile "$PROFILE" estimate --plan "$PLAN"
```

Choose an eligibility tag with the owner. The example selects synthetic
facts only. Every fact in a document must have that tag and pass the local
screen. Inputs are text and conditions, grouped by native source. The model
receives ordinal indexes, no IDs, tags, metadata, note text, inferred links
or search queries. Stock Pages and observation groups are excluded. The
screen filters common links, secret patterns, generated content and oversized
inputs. It cannot establish permission or detect every sensitive field.
Review eligible text locally before approving the exact manifest. Use
`budget.prepare(verified_inventory, plan)` locally for per-request prompt
inspection. Avoid logging or sharing returned prompts.

The illustrative model is GPT-5 mini at standard rates of $0.25 per million
input tokens and $2 per million output tokens. Recheck
[pricing](https://developers.openai.com/api/docs/models/gpt-5-mini) and
[usage semantics](https://developers.openai.com/api/docs/guides/token-counting)
before approving any call. Reprice in budget.py and regenerate the manifest
if needed. The lower scenario assumes roughly three UTF-8 bytes per input
token plus 32, with 384 generated tokens. The reservation scenario uses the
entire prompt byte length plus 1,024 input tokens for framing and the full
1,024 output token cap, including hidden tokens. These are planning figures
for plain text with no tools, without discounts or taxes. The local ceiling
controls dispatch using those rates and bounds. It cannot cap other clients
or a changed provider price. Use a separate limited project and reconcile
its billing independently.

## Release and recovery

1. Verify the stable scope, exclusions, prompt fields, pricing, estimated
   totals, canary request hash, ceiling and access to the campaign ledger.
   Get explicit human approval of scope, egress, model and ceiling. Keep
   approval records private. The manifest itself authorizes zero spend.
2. Only a separately authorized operator may invoke the Python function
   `aclarai.budget.run_approved(profile, reader, plan, approval, key_file, stage)`.
   Use a Profile from Profile.load, its connect context, the same parsed plan,
   and an owner-only external Path supplied at runtime. The approval object
   must contain exactly manifest (the bound digest), stage, fields, scope,
   model, ceiling_usd (the plan string), and screened (true). This is an
   operational sign-off record. The code checks its contents and assumes
   trusted local custody. It is not a signature verifier. Use stage canary
   for one request. Inspect actual usage, semantic quality, provider billing,
   stored drafts and the remaining budget. Obtain separate bulk approval
   before using stage bulk. The same spending ceiling covers both stages.
3. The SQLite ledger reserves integer nanodollars before dispatch, serializes
   in-flight work across processes and persists rate limits. Only explicit
   unbilled rate-limit refusals allow two retries. Each dispatch rechecks the
   authorized snapshot. Successful responses are reused on restart.
   `aclarai stop` with the profile sets STOP. Let any flight settle. Review
   the ledger before clearing STOP with local resume. Reuse the exact original
   approval, private state, profile and plan for the same stage.
4. Inspect jobs locally by ID, state, attempts, input_tokens, output_tokens
   and charge. Never export the result column. Unknown or blocked rows retain
   their full reservation and halt new requests. A missing response, partial
   usage, changed scope, missing ledger, provider refusal or uncertain charge
   requires operator reconciliation. Do not delete the ledger, zero charges,
   or replay a request to discover what happened. Check provider records and
   preserve unresolved reservations against the ceiling. If no reliable
   disposition exists, stop the campaign. A replacement plan requires new
   approval accounting for those charges. Back up the closed ledger securely
   and never resume from an older snapshot that could forget a dispatch.
5. Returned readings pass the same schema and citation-index validation as the
   local synthetic model check. The paid runner also holds duplicate sections
   and test proposals lacking a recognized leading action verb. This can miss
   weak answers or withhold unfamiliar wording. Failed canaries remain accounted
   for and block progression. Outputs remain private candidate drafts.
   Review them against the original facts before any publication. This path
   has no note or graph writer. Local editing stays separate.
