# Optional Hindsight API processing

The local chat workflow never uses this path. This guide is for operators of an explicitly configured Hindsight workspace considering third-party processing of authorized facts.

Local follow, backfill, review and folder delivery can run without an API key.
Service inference routes are independent. Payment requires explicit approval
of a reviewed campaign. Delivery of the resulting drafts is a separate decision.

## Estimate without API calls

With the client installed, print a one-record synthetic example with zero
authorized spend. No server, key or profile is needed.

```sh
aclarai estimate --example
```

Contributors with the adjacent source checkouts can also run
`sh components/preview.sh` from the core repository.

For an authorized scope, make a private copy of
[the sample plan](estimate.example.json).
Set the eligibility tag and review the model and budget assumptions. Use the
isolated environment and profile in the workspace guide. Both commands read only the configured Hindsight broker.
Neither contacts OpenAI. Use only a bank approved for this purpose.

```sh
aclarai --profile "$PROFILE" estimate --summary --plan "$PLAN"
aclarai --profile "$PROFILE" estimate --plan "$PLAN"
```

The first command returns aggregate counts and cost assumptions only. It
requires two matching inventories, opens no API key and creates no ledger.
The second initializes a private campaign and prints the exact approval
manifest, which includes the authorized scope, job hashes and a digest.
Save it privately. A count of held records excludes unresolved evidence from
these estimates. Reconcile holds before dispatch. An estimate can invalidate
a prior approval if you change the policy before the first reservation.

Choose an eligibility tag with the owner. The example selects synthetic
facts only. Every fact in a document must have that tag and pass the local
screen. Inputs are text and conditions, grouped by native source. The model
receives ordinal indexes, no IDs, tags, metadata, note text, inferred links
or search queries. Stock Pages and observation groups are excluded. The
screen filters common links, secret patterns, generated content and oversized
inputs. It cannot establish permission or detect every sensitive field.
Review eligible text locally before approving the exact manifest. To inspect the
prompts, use `budget.prepare(verified_inventory, plan, target=manifest["facts_per_batch"])`
for a new estimate. For a pre-0.6.2 manifest, pass `legacy=True` instead of a target.
Avoid logging or sharing returned prompts.

## Batching and approval

The optional plan field `facts_per_batch` accepts `"auto"` or 1–24. An explicit plan value takes precedence over the private [per-model setting](SYNC.md#how-turns-and-restarts-work). An unset value defaults to automatic sizing. The summary shows the recommended size for a future estimate. It does not authorize work.

An estimate counts every part, including its full output allowance. Each source must pass screening as a whole. A single oversized fact or an unusable part withholds the entire source. Eligible sources alternate in the approved request order. A short final part is allowed. The canary is the first request. A resumed bulk run checks its ledger and reuses completed responses. A group is eligible for reviewed delivery only after all of its parts match.

A private `estimate.lock` covers both inventory scans, the ledger binding and the saved split. If a second estimate reports that another estimate is in progress, wait for the first one to finish and retry. Leave the lock file in place. The operating system releases the lock when the process exits.

Keep `campaign-batch.json` beside the ledger. The manifest digest covers the selected count, job identities, prompt hashes and input bounds. A changed recommendation cannot repartition an approved campaign. An exact pre-0.6.2 campaign keeps its original single-request behavior and exclusions. To replace an unused estimate, change the plan (for example, set `facts_per_batch` to 12), estimate again and review the new digest. Previous approvals become invalid. Once the ledger records a reservation, the client rejects a changed plan. Preserve the original plan, ledger, dispatch receipts and any batch file together. Sync cannot extend an approval or spend money.

`model-statistics.json` stores up to 16 profiles per workspace, separated by model, reasoning effort and simulation. Each profile keeps a count and running statistics for elapsed time, throughput, variation, success and input tokens per fact. The worker updates them from attempted requests, with no extra probes or samples from cache hits. To seed another private workspace for the same model, copy only this owner-only statistics file before estimating. Leave campaign bindings, ledgers, witnesses and credentials in their original workspace.

## Price and request assumptions

The packaged policy assumes `gpt-6.1-terra` at $1 per million input tokens and $5 per million output tokens. These are the values used by the estimator. Confirm availability, pricing and billing terms independently before any approval. The optional plan field `reasoning_effort` accepts
`none` (the default) and `low`. Either change creates a new approval digest.
The model handles at most 24 original facts and 12,000 bytes of serialized
evidence per request. Both settings use the same 1,024 token output cap.
Reasoning and formatting count toward that cap. Truncation can still incur
charges. A short response needs the same evidence and quality checks.

The Responses request uses `store: false`, standard service, no tools and
[explicit caching](https://developers.openai.com/api/docs/guides/prompt-caching)
without breakpoints. The receipt must show no cache writes, cache reads or
additional media charges. Review [provider retention](https://developers.openai.com/api/docs/guides/your-data)
before approving any private content. Check retention and monitoring separately from response storage. Confirm the exact organization, project,
credit balance and permission to transmit the selected material.

Recheck prices at approval. Update `api_policy.py` and regenerate the manifest
when rates, supported models or billing semantics change. The planning
estimate assumes one input token per three UTF-8 bytes, 32 framing tokens
per request and 384 generated tokens. The reservation uses one input token
per byte plus 1,024 for framing and the complete output cap. These figures
assume plain text at the listed rates, before taxes and without discounts.
They do not predict semantic quality. The local ceiling controls dispatch,
including unsettled attempts. Other clients, price changes and external costs
must be monitored separately. Check the [organization billing record](https://help.openai.com/en/articles/10478918-reviewing-api-usage-and-costs)
to distinguish estimated usage from actual charges or credits.

## Release and recovery

1. Verify the stable scope, exclusions, prompt fields, pricing, estimated
   totals, canary request hash, ceiling and access to the campaign ledger.
   Get explicit human approval of scope, egress, model and ceiling. Keep
   approval records private. The manifest itself authorizes zero spend.
2. Only a separately authorized operator may invoke the Python function
   `aclarai.budget.run_approved(profile, reader, plan, approval, key_file, stage)`.
   Use a Profile from Profile.load, its connect context, the same parsed plan,
   and a separate owner-only external Path to a project key supplied at runtime.
   Use a regular private file with one project key, outside the vault and both
   workspace directories. A trusted local application may instead supply
   `ProjectKey(alias, load)`. Use a stable nonsecret alias for one account.
   The callable receives no arguments and resolves the project key in memory
   from an approved credential manager. Never put a key in a plan or pass
   an administrative key. The alias identifies the reference, not the billing
   account. Verify the account independently and reconcile before rotating a key.
   The approval object
   must contain exactly manifest (the bound digest), stage, fields, scope,
   model, ceiling_usd (the plan string), and screened (true). This is an
   operational sign-off record. The code checks its contents and assumes
   trusted local custody. It is not a signature verifier. Use stage canary
   for one request. Inspect actual usage, semantic quality, provider billing,
   stored drafts and the remaining budget. Obtain separate bulk approval
   before using stage bulk. Live bulk approval must also include the exact
   `canary_receipt` returned by the validated canary. A removed or edited
   validated draft stops the run. The same ceiling covers both stages.
3. The SQLite ledger reserves integer nanodollars before dispatch, serializes
   in-flight work across processes and persists rate limits. A live refusal,
   including HTTP 429, stops dispatch without automatic retries. The
   simulation harness alone can exercise two unbilled throttle retries.
   Each dispatch rechecks the approved snapshot and exact prompt. Only
   completed responses with separate, valid provider receipts can settle.
   Successful responses are reused on restart.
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
   approval accounting for those charges. Back up all private state together, including
   `spending.sqlite`, `spending-witnesses/`, `spending-reference` and drafts.
   Independent append-only markers catch a rewind of SQLite alone. Moving
   or copying a ledger to another inode invalidates its binding. Restoring
   an older copy of the entire state directory may erase both records of
   a dispatch. Never resume after restoration without independently reconciling
   the provider records and accounting for the maximum outstanding amount.
5. Returned readings pass the same schema and citation-index validation as the
   local synthetic model check. The paid runner also holds duplicate sections
   and test proposals lacking a recognized leading action verb. This can miss
   weak answers or withhold unfamiliar wording. Failed canaries remain accounted
   for and block progression. Outputs remain private candidate drafts.
   Review them against the original facts before any publication. The spending function has no note or graph writer. Once every approved
   reading validates, the separate [reviewed delivery](README.md#delivery-to-an-existing-vault)
   command can preview the exact pages with `--api-plan`. Local editing stays separate.
