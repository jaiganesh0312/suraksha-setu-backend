# Claims workflow

## Try the workflow

1. Use separate fictional member, reviewer and finance accounts. Sign in through normal portal authentication. The customer needs an enrolled policy with a matching registered wording.
2. An administrator assigns staff duties in PostgreSQL. Use the ID of the intended verified staff account. Never repurpose a customer session or place a role in a request, cookie or browser setting. The application grants no roles on registration. A staff account cannot adjudicate its own policy.
3. Open **Dashboard → Claims → File a claim**. Choose the policy and payment channel, review the notification and document clauses, then enter the hospitalization details and attach supporting files. For cashless requests the network provider still needs to arrange pre-authorisation. An application entry does not authorize treatment.
4. Staff open **Claims → Staff dashboard** or `/review`. Start a review. Compare the uploaded evidence with the enrolled wording and applicable limits. A document request returns to the same reviewer after the claimant responds. Duplicate file and admission signals are leads for manual investigation only.
5. Select a policy clause and explain the approval or rejection. Enter deductions individually for partial approval. The server subtracts them from the bill, locks the policy and caps approvals at the remaining base sum insured. The base balance includes existing approvals and counts settlements only once. Staff must assess exclusions, co-payments, deductibles, admissibility, top-ups and restoration manually. There is no automatic benefit determination.
6. Finance records a unique reference for a transfer already completed outside the app. Approval and confirmed settlement are separate events. Members can close settled claims. No bank, hospital or insurer system is called to execute payments or submit claims.
7. Members see the latest updates on the Claims page and can refresh the timeline, download letters, appeal a rejection with further evidence or open a grievance linked to the support queue. Notifications are in-app. Earlier imported claim rows without workflow records remain read-only.

## Staff administration

For a verified staff account, use a parameterized administrative query equivalent to the following example. Replace the placeholder before use. Inserting a second role for one account fails. Remove the assignment to revoke staff access and use the senior queue to take over open reviews.

```sql
INSERT INTO claim_staff (customer_id, role) VALUES ('<staff-account-id>', 'officer');
-- To revoke later, run separately: DELETE FROM claim_staff WHERE customer_id = '<staff-account-id>';
```

- `officer` handles ordinary cases, requests evidence and can escalate.
- `senior` can take over a review and receives all appeals, escalations and claims at or above `CLAIM_SENIOR_THRESHOLD` (default ₹2,00,000, a configurable demo routing choice).
- `finance` records confirmed external settlements. Its document access is restricted to bank proof and settlement receipts.

Each change records actor, time, action and revision. Stale updates return 409. A request UUID makes filing retries idempotent. The same document cannot be attached twice to one claim. No duplicate signal or AI output can approve or reject a claim.

## Storage and assisted checks

- Configure `CLAIM_BUCKET` with a private S3 bucket with public access blocked and scoped application permissions for GetObject, PutObject and DeleteObject under `claims/`. Objects have random names, are encrypted at rest and are fetched through the authenticated API. No public URLs are returned. Use a separate bucket per environment. Development and test can use PostgreSQL byte storage when the bucket is unset. Other environments fail closed.
- PDF, JPEG and PNG uploads are limited to 3 MiB each, 9 MiB and ten files per submission, 30 files per case. The JSON upload endpoint accepts up to 13,000,000 bytes including base64 encoding. Match the ingress cap. Validate the storage environment, implement malware scanning and reconcile orphaned S3 objects after failed transactions before using anything beyond fictional data. File format checks are not a malware scan.
- Staff can compare local PDF text with the patient, provider and billed amount. The check examines the first three pages of at most five non-bank PDFs. Scans and images need manual verification. No upload, identity, record ID, private note or medical history is sent to Bedrock.
- Set `CLAIM_AI_ENABLED=true` to enable optional paid Bedrock checklist generation on a reviewer's explicit check. Only the public wording is sent. The model selects categories for both channels, the server applies the applicable set locally and the existing member AI budget limits calls. When disabled, throttled or unavailable, the standard checklist remains available.

## Verification

Run `TEST_PGVECTOR=1 uv run python -m pytest -q` against the isolated local test database. The workflow test uses ten synthetic enrollments, simulated staff accounts and a mocked Bedrock response. The S3 contract is checked with a mock. No external funds transfer is part of these tests.

### Live development check

Run `uv run python -m evals.live_claim --live` from the backend directory.
Use a local PostgreSQL database with the published policy index, development
or test mode, mock phone access for the fictional reviewer, email authentication,
SMTP credentials, hosted chat and `CLAIM_AI_ENABLED=true`. The script sends
one real verification email to the configured sender. Enter its code at the
hidden prompt. S3 and hosted inference can incur charges.

Use a dedicated unversioned private development bucket. The test checks public
access blocking, uploads a public fictional policy PDF, compares the downloaded
bytes and verifies deletion. The test principal needs permission to inspect
bucket settings and list the test object prefix. The script creates a fictional
enrollment and reviewer in a rollback-only schema, checks OTP replay, attachment
access, a reviewer document request, a cited chat answer and session revocation.
It does not adjudicate a claim or transfer money. After interruption, check the
development bucket for orphaned uploads.

### Live lifecycle across all ten plans

Use a disposable local PostgreSQL schema with a name starting with
`flow_claims_`. Set the database search path to that schema. Enable email
authentication, disable mock authentication and use the test environment.
Use five distinct fictional accounts. Assign one officer, one senior reviewer
and one finance user. Leave the member and the second customer without staff
roles. Enroll the member once in each current plan, with cover starting at
least two days ago and at least ₹18,500 of remaining base cover per policy.
Use the standard senior threshold above ₹10,000, a private unversioned test
bucket and enabled Bedrock claim checks.

Run `uv run python -m evals.live_claim_lifecycle --live` and supply the five
session tokens at the hidden prompts. The check incurs S3 and Bedrock charges.
It runs three scripted cases per policy.

- Request more evidence, approve a reimbursement in full, record settlement and close.
- Reject a cashless claim, appeal with evidence, partially approve on senior review, record settlement and close.
- Escalate a case, uphold rejection after appeal and open a grievance.

The test uses fictional decisions and transfer references. It checks workflow
permissions, history, letters and cover accounting. It does not assess whether
a real medical expense is covered or send money. Each policy runs in a
rollback transaction. The runner verifies deletion of its test uploads on
exit. After a forced interruption check the bucket for leftover objects.
