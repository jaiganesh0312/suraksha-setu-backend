ALTER TABLE customers ALTER COLUMN phone DROP NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS customers_email_unique ON customers(lower(email));
CREATE TABLE IF NOT EXISTS email_challenges (
    email text PRIMARY KEY,
    salt bytea NOT NULL,
    code_hash bytea NOT NULL,
    issued_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    attempts integer NOT NULL DEFAULT 5
);
