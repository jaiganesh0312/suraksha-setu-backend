ALTER TABLE checkouts ADD COLUMN IF NOT EXISTS frequency text NOT NULL DEFAULT 'annual'
    CHECK (frequency IN ('annual','half_yearly','quarterly','monthly'));
