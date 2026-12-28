-- Safe to run repeatedly. Existing orders get one full lookup window on upgrade.
ALTER TABLE checkouts ADD COLUMN IF NOT EXISTS wording_version text;
ALTER TABLE checkouts ADD COLUMN IF NOT EXISTS created_at timestamptz NOT NULL DEFAULT now();
ALTER TABLE checkouts ADD COLUMN IF NOT EXISTS reported_at timestamptz;
ALTER TABLE checkouts ADD COLUMN IF NOT EXISTS received_at timestamptz;
ALTER TABLE checkouts ADD COLUMN IF NOT EXISTS checked_at timestamptz;
ALTER TABLE checkouts ADD COLUMN IF NOT EXISTS lookup_failed boolean NOT NULL DEFAULT false;
ALTER TABLE checkouts ADD COLUMN IF NOT EXISTS recovery_ticket text REFERENCES tickets(id);
CREATE INDEX IF NOT EXISTS open_checkout_customer ON checkouts(customer_id,created_at) WHERE NOT paid;
CREATE INDEX IF NOT EXISTS open_checkout_probe ON checkouts(checked_at NULLS FIRST) WHERE NOT paid;

-- Keep funds separate from policy credits. Multiple payment IDs can reference one order.
CREATE TABLE IF NOT EXISTS payment_captures (
    payment_id text PRIMARY KEY,
    checkout_id text REFERENCES checkouts(id),
    gateway_order text NOT NULL,
    amount_minor bigint NOT NULL,
    currency text NOT NULL,
    received_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    status text NOT NULL CHECK(status IN ('received','applied','review','refunded')),
    reason text,
    ticket_id text REFERENCES tickets(id)
);
ALTER TABLE payment_captures ADD COLUMN IF NOT EXISTS method text;
ALTER TABLE payment_captures ADD COLUMN IF NOT EXISTS reported_method text;
CREATE INDEX IF NOT EXISTS capture_checkout ON payment_captures(checkout_id);
CREATE UNIQUE INDEX IF NOT EXISTS applied_once ON payment_captures(checkout_id) WHERE status='applied';

ALTER TABLE tickets ADD COLUMN IF NOT EXISTS topic text;
ALTER TABLE tickets ADD COLUMN IF NOT EXISTS reference text;
ALTER TABLE tickets ADD COLUMN IF NOT EXISTS description text;
UPDATE tickets SET
    topic=split_part(split_part(summary,' — ',1),' · ',1),
    reference=nullif(split_part(split_part(summary,' — ',1),' · ',2),''),
    description=CASE WHEN strpos(summary,' — ')>0 THEN substr(summary,strpos(summary,' — ')+3) END
WHERE topic IS NULL;

CREATE TABLE IF NOT EXISTS otp_limits (
    client_hash bytea PRIMARY KEY,
    window_start timestamptz NOT NULL DEFAULT clock_timestamp(),
    requests integer NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS chat_threads (
    id uuid PRIMARY KEY,
    customer_id text NOT NULL REFERENCES customers(id) ON DELETE CASCADE,
    updated_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    turns jsonb NOT NULL
);
CREATE INDEX IF NOT EXISTS chat_threads_owner ON chat_threads(customer_id, updated_at DESC);
CREATE TABLE IF NOT EXISTS chat_usage (
    bucket bytea PRIMARY KEY,
    window_start timestamptz NOT NULL DEFAULT clock_timestamp(),
    requests integer NOT NULL DEFAULT 1
);

-- Pre-upgrade sessions and challenges have no verified environment. Require fresh login.
ALTER TABLE customer_sessions ADD COLUMN IF NOT EXISTS environment text;
ALTER TABLE customer_sessions ADD COLUMN IF NOT EXISTS created_at timestamptz NOT NULL DEFAULT clock_timestamp();
ALTER TABLE email_challenges ADD COLUMN IF NOT EXISTS environment text;
ALTER TABLE checkouts ADD COLUMN IF NOT EXISTS probe_until timestamptz;
